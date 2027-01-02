//! Semantic equivalence and safety tests for per-block dead-old-lane `EXEC`
//! `OpSelect` elision (`analysis/dead_old_lane.rs`).

use super::*;
use crate::io::{Barycentric, Input, Io};
use std::collections::BTreeMap;

const OUT: u64 = 0x1000;
const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const VCC_LO: u32 = 106;
const ALL_ONES: u32 = 193;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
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

const fn smov_lit(sdst: u32, lit: u32) -> [u32; 2] {
    [0xBE80_03FF | (sdst << 16), lit]
}

const fn vmov_lit(vdst: u32, lit: u32) -> [u32; 2] {
    [vop1(0x01, vdst, 255), lit]
}

const fn global_store(vaddr: u32, vdata: u32, saddr: u32) -> [u32; 2] {
    [
        0xDC70_8000,
        ((saddr & 0x7F) << 16) | ((vdata & 0xFF) << 8) | (vaddr & 0xFF),
    ]
}

const fn permlane16(vdst: u32, src0: u32, src1: u32, src2: u32, opsel: u32) -> [u32; 2] {
    [
        0xD400_0000 | (0x377 << 16) | ((opsel & 0xF) << 11) | (vdst & 0xFF),
        ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF),
    ]
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn v_mul_lo_u32(vdst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD569_0000 | vdst, ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)]
}

const fn exp_mrt0_done(v: [u32; 4]) -> [u32; 2] {
    [
        0xF800_080F,
        (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
    ]
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

fn compute_io(program: &Program) -> Io {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0");
    Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn emit_and_run_cs(
    name: &str,
    words: &[u32],
    wave64: bool,
    push_extra: &[u32],
) -> (SpirvModule, BTreeMap<u64, u32>) {
    let lanes: usize = if wave64 { 64 } else { 32 };
    let program = build(words, wave64);
    let io = compute_io(&program);
    let module = emit_compute(&program, &io, 4, [lanes as u32, 1, 1])
        .unwrap_or_else(|e| panic!("{name}: emit failed: {e:?}"));
    let module2 = emit_compute(&program, &io, 4, [lanes as u32, 1, 1])
        .unwrap_or_else(|e| panic!("{name}: second emit failed: {e:?}"));
    assert_eq!(
        module.words, module2.words,
        "{name}: emission must be deterministic"
    );
    validate_vulkan_spirv(name, &module.words);

    let mut push = vec![OUT as u32, 0];
    push.extend_from_slice(push_extra);
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, &push, lanes, &mut mem);
    (module, mem)
}

#[test]
fn positive_masked_chain_elides_selects_and_matches_reference() {
    // Under narrowed EXEC (lane < 12):
    //   v1 = v0 + 7   (temp -> ELIDE)
    //   v2 = v1 * 3   (temp -> ELIDE)
    //   store[OUT + lane*4] = v2   (guarded by same EXEC)
    // Restore EXEC; verify active lanes got (lane + 7) * 3 and inactive lanes untouched.
    let mut words = vec![
        0x3408_0082,                // v_lshlrev_b32 v4, 2, v0 (addr offset)
        vop1(0x01, 1, 0x80 + 11),   // v_mov_b32 v1, 11 (sentinel)
        vop1(0x01, 2, 0x80 + 22),   // v_mov_b32 v2, 22 (sentinel)
        vopc(0xC4, 0x80 + 12, 0),   // v_cmp_gt_u32 vcc, 12, v0
        sop1(0x24, 12, VCC_LO),     // s_and_saveexec_b64 s[12:13], vcc
        vop2(0x25, 1, 0x80 + 7, 0), // v_add_nc_u32 v1, 7, v0
    ];
    words.extend(v_mul_lo_u32(2, 256 + 1, 0x80 + 3)); // v_mul_lo_u32 v2, v1, 3
    words.extend(global_store(4, 2, 0));
    words.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    words.push(S_ENDPGM);

    for wave64 in [false, true] {
        let name = if wave64 {
            "dead_old_pos_chain_w64"
        } else {
            "dead_old_pos_chain_w32"
        };
        let (module, mem) = emit_and_run_cs(name, &words, wave64, &[]);
        assert_eq!(
            count_op(&module.words, OP_SELECT),
            0,
            "{name}: masked chain temps must have zero OpSelects"
        );
        let lanes = if wave64 { 64 } else { 32 };
        for lane in 0..lanes {
            let addr = OUT + u64::from(lane * 4);
            if lane < 12 {
                assert_eq!(
                    mem.get(&addr).copied(),
                    Some((lane + 7) * 3),
                    "{name} lane {lane}"
                );
            } else {
                assert_eq!(
                    mem.get(&addr),
                    None,
                    "{name} inactive lane {lane} must not store"
                );
            }
        }
    }
}

#[test]
fn positive_elides_old_coercion_bitcast_for_dead_f32_to_u32_overwrite() {
    // v1 holds an f32 (1.0), then under narrowed EXEC is overwritten by u32 `v_add_nc_u32`
    // and only consumed by `global_store` under the same EXEC.
    // Both the `OpSelect` AND the `OpBitcast` of old v1 must be elided.
    let mut words = vec![
        0x3408_0082,                // v_lshlrev_b32 v4, 2, v0
        vop2(0x03, 1, 0xF2, 0),     // v_add_f32 v1, 1.0, v0 (Ty::F32 slot, 1 OpBitcast of v0)
        vopc(0xC4, 0x80 + 8, 0),    // v_cmp_gt_u32 vcc, 8, v0
        sop1(0x24, 12, VCC_LO),     // s_and_saveexec_b64 s[12:13], vcc
        vop2(0x25, 1, 0x80 + 5, 0), // v_add_nc_u32 v1, 5, v0 (Ty::U32 overwrite -> dead old)
    ];
    words.extend(global_store(4, 1, 0));
    words.push(sop1(0x04, EXEC_LO, 12));
    words.push(S_ENDPGM);

    let (module, mem) = emit_and_run_cs("dead_old_bitcast_elide", &words, false, &[]);
    assert_eq!(count_op(&module.words, OP_SELECT), 0);
    // Only the initial v_add_f32's operand bitcast of v0 exists; old v1's
    // F32->U32 coercion OpBitcast for OpSelect was elided.
    assert_eq!(count_op(&module.words, OP_BITCAST), 1);

    // Control: when v1 escapes (restored EXEC before store), both OpSelect and
    // old v1's F32->U32 coercion OpBitcast are emitted.
    let mut ctrl = vec![
        0x3408_0082,
        vop2(0x03, 1, 0xF2, 0),
        vopc(0xC4, 0x80 + 8, 0),
        sop1(0x24, 12, VCC_LO),
        vop2(0x25, 1, 0x80 + 5, 0),
        sop1(0x04, EXEC_LO, 12),
    ];
    ctrl.extend(global_store(4, 1, 0));
    ctrl.push(S_ENDPGM);
    let (m_ctrl, _) = emit_and_run_cs("dead_old_bitcast_ctrl", &ctrl, false, &[]);
    assert_eq!(count_op(&m_ctrl.words, OP_SELECT), 1);
    assert_eq!(count_op(&m_ctrl.words, OP_BITCAST), 2);
    for lane in 0..32u32 {
        let addr = OUT + u64::from(lane * 4);
        if lane < 8 {
            assert_eq!(mem.get(&addr).copied(), Some(lane + 5), "lane {lane}");
        } else {
            assert_eq!(mem.get(&addr), None, "inactive lane {lane}");
        }
    }
}

#[test]
fn subset_narrowing_elides_temp_and_preserves_persistent_outer_vgpr() {
    // M1: lane < 20
    //   v1 = v0 + 10 (temp: only read under M2 ⊆ M1 -> ELIDE)
    //   v2 = 0xAA (persistent outer VGPR written under M1, stored under ALL lanes -> KEEP OpSelect!)
    // M2 = M1 & (lane < 10):
    //   v3 = v1 + 1 (temp: only stored under M2 -> ELIDE)
    //   store[OUT + lane*4] = v3 (under M2)
    // Restore to M1, then restore to all-active; store[OUT + 0x200 + lane*4] = v2.
    let mut words = vec![
        0x3408_0082,            // v_lshlrev_b32 v4, 2, v0
        vop2(0x25, 5, 0xFF, 4), // v_add_nc_u32 v5, 0x200, v4
        0x200,
        vop1(0x01, 2, 0x80 + 33), // v_mov_b32 v2, 33 (entry value for persistent v2)
        vopc(0xC4, 0x80 + 20, 0), // v_cmp_gt_u32 vcc, 20, v0
        sop1(0x24, 12, VCC_LO),   // s_and_saveexec_b64 s[12:13], vcc  (M1)
        vop2(0x25, 1, 0x80 + 10, 0), // v_add_nc_u32 v1, 10, v0           (under M1 -> ELIDE)
        vop1(0x01, 2, 0x80 + 55), // v_mov_b32 v2, 55                  (under M1 -> KEEP!)
        vopc(0xC4, 0x80 + 10, 0), // v_cmp_gt_u32 vcc, 10, v0
        sop1(0x24, 14, VCC_LO),   // s_and_saveexec_b64 s[14:15], vcc  (M2 ⊆ M1)
        vop2(0x25, 3, 0x80 + 1, 1), // v_add_nc_u32 v3, 1, v1            (reads v1 under M2 -> ELIDE)
    ];
    words.extend(global_store(4, 3, 0));
    words.push(sop1(0x04, EXEC_LO, 14)); // restore M1
    words.push(sop1(0x04, EXEC_LO, 12)); // restore all-active
    words.extend(global_store(5, 2, 0));
    words.push(S_ENDPGM);

    for wave64 in [false, true] {
        let name = if wave64 {
            "dead_old_subset_w64"
        } else {
            "dead_old_subset_w32"
        };
        let (module, mem) = emit_and_run_cs(name, &words, wave64, &[]);
        // Only v2's masked write should keep an OpSelect.
        assert_eq!(
            count_op(&module.words, OP_SELECT),
            1,
            "{name}: only persistent v2 keeps OpSelect"
        );
        let lanes = if wave64 { 64 } else { 32 };
        for lane in 0..lanes {
            let a1 = OUT + u64::from(lane * 4);
            let a2 = OUT + 0x200 + u64::from(lane * 4);
            if lane < 10 {
                assert_eq!(
                    mem.get(&a1).copied(),
                    Some(lane + 11),
                    "{name} inner lane {lane}"
                );
            } else {
                assert_eq!(mem.get(&a1), None, "{name} inner inactive lane {lane}");
            }
            let want_v2 = if lane < 20 { 55 } else { 33 };
            assert_eq!(
                mem.get(&a2).copied(),
                Some(want_v2),
                "{name} outer v2 lane {lane}"
            );
        }
    }
}

#[test]
fn if_else_xor_preserves_then_temp_and_elides_outer_temp() {
    // M0: lane < 24 (outer non-all-active mask)
    //   v1 = v0 + 100 (written under M0, read in then AND else -> both ⊆ M0 -> ELIDE!)
    //   s_and_saveexec -> M1 = M0 & (lane < 12) (then)
    //   v2 = 0x55 (written under M1 -> read in else (M2 ⊈ M1) -> MUST NOT ELIDE!)
    //   s_xor_b64 exec, exec, s[14:15] -> M2 = M0 & !(lane < 12) (else)
    //   v3 = v1 + v2 (under M2: v3 only stored under M2 -> ELIDE!)
    let mut words = vec![
        0x3408_0082,                  // v_lshlrev_b32 v4, 2, v0
        vop1(0x01, 2, 0x80 + 17),     // v_mov_b32 v2, 17 (old value visible in else!)
        vopc(0xC4, 0x80 + 24, 0),     // v_cmp_gt_u32 vcc, 24, v0
        sop1(0x24, 12, VCC_LO),       // s_and_saveexec_b64 s[12:13], vcc (M0)
        vop2(0x25, 1, 0x80 + 100, 0), // v_add_nc_u32 v1, 100, v0 (Wait: inline 100 is literal)
    ];
    // Fix literal 100 above:
    words.pop();
    words.extend([vop2(0x25, 1, 0xFF, 0), 100]); // v_add_nc_u32 v1, 100, v0 (M0 -> ELIDE)
    words.extend([
        vopc(0xC4, 0x80 + 12, 0), // v_cmp_gt_u32 vcc, 12, v0
        sop1(0x24, 14, VCC_LO),   // s_and_saveexec_b64 s[14:15], vcc (M1, saved=M0)
        vop1(0x01, 2, 0x80 + 55), // v_mov_b32 v2, 55 (under M1 -> MUST KEEP OpSelect!)
    ]);
    words.extend(global_store(4, 1, 0)); // reads v1 in then (M1 ⊆ M0)
    words.push(sop2(0x12, EXEC_LO, EXEC_LO, 14)); // s_xor_b64 exec, exec, s[14:15] (M2 ⊆ M0, NOT ⊆ M1!)
    words.push(vop2(0x25, 3, 256 + 1, 2)); // v_add_nc_u32 v3, v1, v2 (reads v1 & v2 in else)
    words.extend(global_store(4, 3, 0)); // reads v3 in else
    words.push(sop1(0x04, EXEC_LO, 12)); // restore all-active
    words.push(S_ENDPGM);

    let (module, mem) = emit_and_run_cs("dead_old_if_else_xor", &words, false, &[]);
    // Only v2 must keep its OpSelect (v1 and v3 are dead-old-lane!).
    assert_eq!(
        count_op(&module.words, OP_SELECT),
        1,
        "only v2 read in else arm keeps OpSelect"
    );
    for lane in 0..32u32 {
        let addr = OUT + u64::from(lane * 4);
        if lane < 12 {
            assert_eq!(
                mem.get(&addr).copied(),
                Some(lane + 100),
                "then lane {lane}"
            );
        } else if lane < 24 {
            assert_eq!(
                mem.get(&addr).copied(),
                Some(lane + 100 + 17),
                "else lane {lane}"
            );
        } else {
            assert_eq!(mem.get(&addr), None, "inactive lane {lane}");
        }
    }
}

#[test]
fn negative_exec_widening_preserves_old_value() {
    // Test widening via s_mov -1, s_or_b64, s_xor_b64, and s_wqm_b64.
    let wideners: [(&str, Vec<u32>); 4] = [
        ("mov_all_ones", vec![sop1(0x04, EXEC_LO, ALL_ONES)]),
        ("or_saved", vec![sop2(0x10, EXEC_LO, EXEC_LO, 12)]),
        ("xor_saved", vec![sop2(0x12, EXEC_LO, EXEC_LO, 12)]),
        ("wqm_exec", vec![sop1(0x0A, EXEC_LO, EXEC_LO)]),
    ];
    for (label, widen) in wideners {
        let mut words = vec![
            0x3408_0082,              // v_lshlrev_b32 v4, 2, v0
            vop1(0x01, 2, 0x80 + 42), // v_mov_b32 v2, 42 (old value)
            vopc(0xC4, 0x80 + 2, 0),  // v_cmp_gt_u32 vcc, 2, v0 (lanes 0,1)
            sop1(0x24, 12, VCC_LO),   // s_and_saveexec_b64 s[12:13], vcc
            vop1(0x01, 2, 0x80 + 99), // v_mov_b32 v2, 99 -> MUST NOT ELIDE!
        ];
        words.pop();
        words.extend(vmov_lit(2, 99));
        words.extend(widen);
        words.extend(global_store(4, 2, 0));
        words.push(S_ENDPGM);

        let name = format!("dead_old_widen_{label}");
        let (module, mem) = emit_and_run_cs(&name, &words, false, &[]);
        assert!(
            count_op(&module.words, OP_SELECT) >= 1,
            "{name}: widening EXEC must keep OpSelect"
        );
        // Active lanes 0..2 got 99 (except xor_saved which flips them off);
        // widened lanes (lane 2 for wqm, lanes 2..32 for others) kept 42.
        let active_val = if label == "xor_saved" { None } else { Some(99) };
        assert_eq!(mem.get(&OUT).copied(), active_val, "{name} lane 0");
        assert_eq!(mem.get(&(OUT + 4)).copied(), active_val, "{name} lane 1");
        assert_eq!(mem.get(&(OUT + 8)).copied(), Some(42), "{name} lane 2");
    }
}

#[test]
fn negative_cross_lane_consumers_preserve_old_value() {
    // 1. v_readlane_b32 reading inactive lane 5 of masked v2.
    let mut rl = vec![
        0x3408_0082,
        vmov_lit(2, 0xAAAA)[0],
        vmov_lit(2, 0xAAAA)[1],
        vopc(0xC4, 0x80 + 4, 0), // lanes 0..4
        sop1(0x24, 12, VCC_LO),
        vmov_lit(2, 0xBBBB)[0],
        vmov_lit(2, 0xBBBB)[1],
        0xD760_0004, // v_readlane_b32 s4, v2, 5
        (0x85 << 9) | 258,
        vop1(0x01, 3, 4), // v_mov_b32 v3, s4
    ];
    rl.extend(global_store(4, 3, 0));
    rl.push(S_ENDPGM);
    let (m_rl, mem_rl) = emit_and_run_cs("dead_old_readlane", &rl, false, &[]);
    assert!(count_op(&m_rl.words, OP_SELECT) >= 1);
    assert_eq!(mem_rl.get(&OUT).copied(), Some(0xAAAA));

    // 2. v_readfirstlane_b32
    let mut rfl = vec![
        0x3408_0082,
        vmov_lit(2, 0x1234)[0],
        vmov_lit(2, 0x1234)[1],
        vopc(0xC4, 0x80 + 4, 0),
        sop1(0x24, 12, VCC_LO),
        vmov_lit(2, 0x5678)[0],
        vmov_lit(2, 0x5678)[1],
        0x7E08_0502, // v_readfirstlane_b32 s4, v2
        vop1(0x01, 3, 4),
    ];
    rfl.extend(global_store(4, 3, 0));
    rfl.push(S_ENDPGM);
    let (m_rfl, mem_rfl) = emit_and_run_cs("dead_old_readfirstlane", &rfl, false, &[]);
    assert!(count_op(&m_rfl.words, OP_SELECT) >= 1);
    assert_eq!(mem_rfl.get(&OUT).copied(), Some(0x5678));

    // 3. DPP (fi=1) reading inactive neighbor lane.
    let mut dpp = vec![
        0x3408_0082,
        vmov_lit(2, 0x1111)[0],
        vmov_lit(2, 0x1111)[1],
        vopc(0xC4, 0x80 + 2, 0), // lanes 0, 1
        sop1(0x24, 12, VCC_LO),
        vmov_lit(2, 0x2222)[0],
        vmov_lit(2, 0x2222)[1],
        0x7E06_02FA,                                // v_mov_b32_dpp v3, v2
        dpp16_ext(0x101, 0xF, 0xF, false, true, 2), // row_shl:1 fi=1 bc=0 src0=v2
    ];
    dpp.extend(global_store(4, 3, 0));
    dpp.push(S_ENDPGM);
    let (m_dpp, mem_dpp) = emit_and_run_cs("dead_old_dpp", &dpp, false, &[]);
    assert!(count_op(&m_dpp.words, OP_SELECT) >= 1);
    // Lane 0 with row_shr:1 reads lane 1 (0x2222); lane 1 reads lane 2 (0x1111, inactive!).
    assert_eq!(mem_dpp.get(&OUT).copied(), Some(0x2222));
    assert_eq!(mem_dpp.get(&(OUT + 4)).copied(), Some(0x1111));

    // 4. v_permlane16_b32 (fi=1) reading inactive lane.
    let mut pl = vec![
        0x3408_0082,
        vmov_lit(2, 0x3333)[0],
        vmov_lit(2, 0x3333)[1],
        vopc(0xC4, 0x80 + 1, 0), // lane 0 only
        sop1(0x24, 12, VCC_LO),
        vmov_lit(2, 0x4444)[0],
        vmov_lit(2, 0x4444)[1],
    ];
    pl.extend(smov_lit(14, 0x0000_0001)); // lane 0 picks lane 1 (inactive!)
    pl.extend(permlane16(3, 258, 14, 14, 0x1)); // fi=1, bc=0
    pl.extend(global_store(4, 3, 0));
    pl.push(S_ENDPGM);
    let (m_pl, mem_pl) = emit_and_run_cs("dead_old_permlane", &pl, false, &[]);
    assert!(count_op(&m_pl.words, OP_SELECT) >= 1);
    assert_eq!(mem_pl.get(&OUT).copied(), Some(0x3333));

    // 5. ds_swizzle_b32 (xor 1 swaps lanes 0 <-> 1).
    let mut sw = vec![
        0x3408_0082,
        vmov_lit(2, 0x7777)[0],
        vmov_lit(2, 0x7777)[1],
        vopc(0xC4, 0x80 + 1, 0), // lane 0 only
        sop1(0x24, 12, VCC_LO),
        vmov_lit(2, 0x8888)[0],
        vmov_lit(2, 0x8888)[1],
        0xD8D4_041F, // ds_swizzle_b32 v3, v2 offset:0x041F (and=0x1F, or=0, xor=1)
        (3 << 24) | 2,
    ];
    sw.extend(global_store(4, 3, 0));
    sw.push(S_ENDPGM);
    let (m_sw, mem_sw) = emit_and_run_cs("dead_old_ds_swizzle", &sw, false, &[]);
    assert!(count_op(&m_sw.words, OP_SELECT) >= 1);
    // Per RDNA2 ISA, ds_swizzle_b32 returns 0 for an inactive source lane;
    // the important invariant here is that v2's OpSelect is NOT elided.
    assert_eq!(mem_sw.get(&OUT).copied(), Some(0));
}

#[test]
fn negative_cross_block_phi_escape_preserves_old_value() {
    let mut words = vec![
        0x3408_0082,        // 0: v_lshlrev_b32 v4, 2, v0
        vmov_lit(2, 11)[0], // 1..2: v_mov_b32 v2, 11 (old)
        vmov_lit(2, 11)[1],
        vopc(0xC4, 0x80 + 8, 0), // 3: v_cmp_gt_u32 vcc, 8, v0
        sop1(0x24, 12, VCC_LO),  // 4: s_and_saveexec_b64 s[12:13], vcc
        sopc(0x00, 2, 0x80),     // 5: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(3),       // 6: if s2 != 0 goto else (10)
        vmov_lit(2, 77)[0],      // 7..8: then: v_mov_b32 v2, 77 -> MUST NOT ELIDE (flows into phi!)
        vmov_lit(2, 77)[1],
        s_branch(1),             // 9: goto merge (11)
        vop1(0x01, 3, 0x80),     // 10: else: v_mov_b32 v3, 0
        sop1(0x04, EXEC_LO, 12), // 11: merge: s_mov_b64 exec, s[12:13]
    ];
    words.extend(global_store(4, 2, 0));
    words.push(S_ENDPGM);

    let (module, mem) = emit_and_run_cs("dead_old_phi_escape", &words, false, &[]);
    assert!(count_op(&module.words, OP_PHI) >= 1);
    assert!(count_op(&module.words, OP_SELECT) >= 1);
    for lane in 0..32u32 {
        let want = if lane < 8 { 77 } else { 11 };
        assert_eq!(
            mem.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "lane {lane}"
        );
    }
}

#[test]
fn negative_inplace_overwrite_into_escaping_vgpr_preserves_old_value() {
    // M1: lane < 20 -> v2 = 50 (MUST NOT ELIDE because M2 overwrites v2 in-place
    //   and the new v2 escapes after restoring all-active!)
    // M2 = M1 & (lane < 10) -> v2 = v2 + 1
    // Restore all-active -> store v2
    let mut words = vec![
        0x3408_0082,
        vmov_lit(2, 10)[0],
        vmov_lit(2, 10)[1],
        vopc(0xC4, 0x80 + 20, 0),
        sop1(0x24, 12, VCC_LO),
        vmov_lit(2, 50)[0],
        vmov_lit(2, 50)[1],
        vopc(0xC4, 0x80 + 10, 0),
        sop1(0x24, 14, VCC_LO),
        vop2(0x25, 2, 0x80 + 1, 2), // v_add_nc_u32 v2, 1, v2 (in-place under M2)
        sop1(0x04, EXEC_LO, 14),
        sop1(0x04, EXEC_LO, 12),
    ];
    words.extend(global_store(4, 2, 0));
    words.push(S_ENDPGM);

    let (module, mem) = emit_and_run_cs("dead_old_inplace_escape", &words, false, &[]);
    assert!(count_op(&module.words, OP_SELECT) >= 2);
    for lane in 0..32u32 {
        let want = if lane < 10 {
            51
        } else if lane < 20 {
            50
        } else {
            10
        };
        assert_eq!(
            mem.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "lane {lane}"
        );
    }
}

#[test]
fn negative_wave64_split_half_widening_and_positive_narrowing() {
    // Widening / replacing exec_hi via s_mov_b32 MUST preserve OpSelect.
    let mut widen_hi = vec![
        0x3408_0082,
        vmov_lit(2, 123)[0],
        vmov_lit(2, 123)[1],
        sop1(0x03, EXEC_HI, 2), // s_mov_b32 exec_hi, s2 (H1)
        vmov_lit(2, 456)[0],    // written under (L0, H1)
        vmov_lit(2, 456)[1],
        sop1(0x03, EXEC_HI, 3), // s_mov_b32 exec_hi, s3 (H2: NOT ⊆ H1!)
    ];
    widen_hi.extend(global_store(4, 2, 0));
    widen_hi.push(S_ENDPGM);

    let (m_widen, mem_widen) =
        emit_and_run_cs("dead_old_w64_split_widen", &widen_hi, true, &[0x1, 0x3]);
    assert!(count_op(&m_widen.words, OP_SELECT) >= 2);
    // Lane 32 (hi bit 0): written 456. Lane 33 (hi bit 1): inactive during write -> kept 123!
    assert_eq!(mem_widen.get(&(OUT + 32 * 4)).copied(), Some(456));
    assert_eq!(mem_widen.get(&(OUT + 33 * 4)).copied(), Some(123));

    // Narrowing exec_hi via s_and_b32 MUST allow eliding the temp!
    let mut narrow_hi = vec![
        0x3408_0082,
        sop1(0x03, EXEC_HI, 2),          // s_mov_b32 exec_hi, s2 (H1)
        vop2(0x25, 1, 0x80 + 7, 0),      // v1 written under (L0, H1) -> ELIDE!
        sop2(0x0E, EXEC_HI, EXEC_HI, 3), // s_and_b32 exec_hi, exec_hi, s3 (H2 = H1 & s3 ⊆ H1!)
    ];
    narrow_hi.extend(global_store(4, 1, 0));
    narrow_hi.push(S_ENDPGM);

    let (m_narrow, mem_narrow) =
        emit_and_run_cs("dead_old_w64_split_narrow", &narrow_hi, true, &[0x7, 0x3]);
    // Only the 1 exec_hi/exec_lo lane-selection OpSelect remains; zero write OpSelects!
    assert_eq!(count_op(&m_narrow.words, OP_SELECT), 1);
    assert_eq!(mem_narrow.get(&(OUT + 32 * 4)).copied(), Some(32 + 7));
    assert_eq!(mem_narrow.get(&(OUT + 33 * 4)).copied(), Some(33 + 7));
    assert_eq!(mem_narrow.get(&(OUT + 34 * 4)), None);
}

#[test]
fn negative_fragment_efem_and_implicit_lod_sample_preserve_select() {
    // Fragment EFEM shader: dead-old-lane analysis MUST stay disabled under EFEM.
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec (enables uses_exec + EFEM)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vintrp(0, 4, 0, 0, 0),   // v_interp_p1_f32 v4, v0, attr0.x
        vintrp(1, 4, 0, 0, 1),   // v_interp_p2_f32 v4, v1, attr0.x
        vintrp(0, 5, 0, 1, 0),   // v_interp_p1_f32 v5, v0, attr0.y
        vintrp(1, 5, 0, 1, 1),   // v_interp_p2_f32 v5, v1, attr0.y
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
        0xF080_0F00,             // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0604,
    ];
    words.extend(exp_mrt0_done([6, 7, 8, 9]));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: vec![
            (
                program
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == Reg::V(0))
                    .unwrap()
                    .1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                program
                    .inputs
                    .iter()
                    .find(|(r, _)| *r == Reg::V(1))
                    .unwrap()
                    .1,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root layout");
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("emit frag");
    validate_vulkan_spirv("dead_old_frag_implicit_lod", &module.words);
    assert!(
        count_op(&module.words, OP_SELECT) >= 1,
        "Fragment EFEM / implicit-LOD sample must preserve OpSelect"
    );
}

#[test]
fn preserved_old_inplace_accumulator_chain_elides_intermediates_wave32_and_wave64() {
    // Under narrowed EXEC (lane < 12):
    //   v1 = v1 + 7      (elided via preserved_old -> v1_0)
    //   v1 = v1 * 3      (elided via preserved_old -> v1_0)
    //   v1 = v1 + v2*v2  (v_fmac_f32, wait: use u32 v_add_nc_u32 + v_mul_lo_u32 + v_fmac_f32)
    // Restore all-active and store v1.
    // Only the final v1 write should keep an OpSelect, and inactive lanes must keep v1_0!
    let mut words = vec![
        0x3408_0082,               // v_lshlrev_b32 v4, 2, v0
        vop1(0x01, 1, 0xF2),       // v_mov_b32 v1, 1.0 (entry v1_0 = 0x3F80_0000)
        vop1(0x01, 2, 0xF4),       // v_mov_b32 v2, 2.0
        vopc(0xC4, 0x80 + 12, 0),  // v_cmp_gt_u32 vcc, 12, v0
        sop1(0x24, 12, VCC_LO),    // s_and_saveexec_b64 s[12:13], vcc
        vop2(0x03, 1, 0xF2, 1),    // v_add_f32 v1, 1.0, v1  (1 + 1 = 2.0, ELIDE)
        vop2(0x08, 1, 0xF4, 1),    // v_mul_f32 v1, 2.0, v1  (2 * 2 = 4.0, ELIDE)
        vop2(0x2B, 1, 256 + 2, 2), // v_fmac_f32 v1, v2, v2 (4 + 2*2 = 8.0, KEEP -> selects vs v1_0!)
        sop1(0x04, EXEC_LO, 12),   // restore all-active
    ];
    words.extend(global_store(4, 1, 0));
    words.push(S_ENDPGM);

    for wave64 in [false, true] {
        let name = if wave64 {
            "dead_old_fwd_accum_w64"
        } else {
            "dead_old_fwd_accum_w32"
        };
        let (module, mem) = emit_and_run_cs(name, &words, wave64, &[]);
        assert_eq!(
            count_op(&module.words, OP_SELECT),
            1,
            "{name}: intermediate in-place OpSelects must be elided via preserved_old"
        );
        let lanes: u32 = if wave64 { 64 } else { 32 };
        for lane in 0..lanes {
            let want = if lane < 12 {
                8.0f32.to_bits()
            } else {
                1.0f32.to_bits()
            };
            assert_eq!(
                mem.get(&(OUT + u64::from(lane * 4))).copied(),
                Some(want),
                "{name} lane {lane}"
            );
        }
    }
}

#[test]
fn preserved_old_register_reuse_temp_chain_wave32_and_wave64() {
    // Under narrowed EXEC (lane < 10):
    //   v1 = v0 + 5   (temp reusing v1 -> ELIDE via preserved_old -> v1_0)
    //   v2 = v1 + 1   (reads temp v1 -> ELIDE via preserved_old -> v2_0)
    //   v1 = 0x77     (overwrites v1, escaping after restore -> KEEP, selects vs v1_0!)
    // Restore all-active, store v1 and v2.
    let mut words = vec![
        0x3408_0082,            // v_lshlrev_b32 v4, 2, v0
        vop2(0x25, 5, 0xFF, 4), // v_add_nc_u32 v5, 0x200, v4
        0x200,
        vop1(0x01, 1, 0x80 + 13),   // v_mov_b32 v1, 13 (entry v1_0)
        vop1(0x01, 2, 0x80 + 29),   // v_mov_b32 v2, 29 (entry v2_0)
        vopc(0xC4, 0x80 + 10, 0),   // v_cmp_gt_u32 vcc, 10, v0
        sop1(0x24, 12, VCC_LO),     // s_and_saveexec_b64 s[12:13], vcc
        vop2(0x25, 1, 0x80 + 5, 0), // v_add_nc_u32 v1, 5, v0 (ELIDE)
        vop2(0x25, 2, 0x80 + 1, 1), // v_add_nc_u32 v2, 1, v1 (KEEP, selects vs v2_0)
        vop1(0x01, 1, 0x80 + 44),   // v_mov_b32 v1, 44       (KEEP, selects vs v1_0!)
        sop1(0x04, EXEC_LO, 12),    // restore all-active
    ];
    words.extend(global_store(4, 1, 0));
    words.extend(global_store(5, 2, 0));
    words.push(S_ENDPGM);

    for wave64 in [false, true] {
        let name = if wave64 {
            "dead_old_fwd_reuse_w64"
        } else {
            "dead_old_fwd_reuse_w32"
        };
        let (module, mem) = emit_and_run_cs(name, &words, wave64, &[]);
        // Only the two escaping writes (final v1 and v2) keep OpSelect; temp v1 is elided.
        assert_eq!(
            count_op(&module.words, OP_SELECT),
            2,
            "{name}: reused temp v1 must be elided"
        );
        let lanes: u32 = if wave64 { 64 } else { 32 };
        for lane in 0..lanes {
            let want_v1 = if lane < 10 { 44 } else { 13 };
            let want_v2 = if lane < 10 { lane + 6 } else { 29 };
            assert_eq!(
                mem.get(&(OUT + u64::from(lane * 4))).copied(),
                Some(want_v1),
                "{name} v1 lane {lane}"
            );
            assert_eq!(
                mem.get(&(OUT + 0x200 + u64::from(lane * 4))).copied(),
                Some(want_v2),
                "{name} v2 lane {lane}"
            );
        }
    }
}

#[test]
fn negative_preserved_old_rejects_wider_overwrite_and_transitive_narrowing() {
    // Case A: v1 written under M_def (lane < 10), then overwritten+read under
    // wider M_use (lane < 20) where final v1 escapes. M_use ⊄ M_def -> MUST NOT
    // elide v1's OpSelect!
    let mut wider = vec![
        0x3408_0082,
        vop1(0x01, 1, 0x80 + 7),    // v_mov_b32 v1, 7 (entry v1_0)
        vopc(0xC4, 0x80 + 20, 0),   // vcc = lane < 20
        sop1(0x24, 12, VCC_LO),     // M_outer = lane < 20
        vopc(0xC4, 0x80 + 10, 0),   // vcc = lane < 10
        sop1(0x24, 14, VCC_LO),     // M_def = lane < 10
        vop1(0x01, 1, 0x80 + 50),   // v1 = 50 under M_def -> MUST KEEP OpSelect!
        sop1(0x04, EXEC_LO, 14),    // restore M_use = M_outer (⊃ M_def!)
        vop2(0x25, 1, 0x80 + 1, 1), // v1 = v1 + 1 under M_use (reads v1 on 10..20!)
        sop1(0x04, EXEC_LO, 12),    // restore all-active
    ];
    wider.extend(global_store(4, 1, 0));
    wider.push(S_ENDPGM);

    let (m_w, mem_w) = emit_and_run_cs("dead_old_fwd_neg_wider", &wider, false, &[]);
    assert_eq!(count_op(&m_w.words, OP_SELECT), 2);
    for lane in 0..32u32 {
        let want = if lane < 10 {
            51
        } else if lane < 20 {
            8
        } else {
            7
        };
        assert_eq!(
            mem_w.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "wider lane {lane}"
        );
    }

    // Case B: Transitive M1 (lane < 20) -> M2 (lane < 10, elided) -> M3 = M2 (kept, escaping).
    // M3's !M3 includes lanes 10..20 where M1 modified v1!
    // `old_reqs` propagation must stop at M1 so M3 selects against v1_1 (50), NOT v1_0 (7).
    let mut trans = vec![
        0x3408_0082,
        vop1(0x01, 1, 0x80 + 7),    // v_mov_b32 v1, 7 (v1_0)
        vopc(0xC4, 0x80 + 20, 0),   // vcc = lane < 20
        sop1(0x24, 12, VCC_LO),     // M1 = lane < 20
        vop1(0x01, 1, 0x80 + 50),   // v1_1 = 50 under M1 -> MUST KEEP OpSelect!
        vopc(0xC4, 0x80 + 10, 0),   // vcc = lane < 10
        sop1(0x24, 14, VCC_LO),     // M2 = lane < 10 (⊂ M1)
        vop1(0x01, 1, 0x80 + 30),   // v1_2 = 30 under M2 -> ELIDED (forwards v1_1!)
        vop2(0x25, 1, 0x80 + 1, 1), // v1_3 = v1_2 + 1 under M3 = M2 -> KEEP (selects vs v1_1!)
        sop1(0x04, EXEC_LO, 14),
        sop1(0x04, EXEC_LO, 12),
    ];
    trans.extend(global_store(4, 1, 0));
    trans.push(S_ENDPGM);

    let (m_t, mem_t) = emit_and_run_cs("dead_old_fwd_neg_trans", &trans, false, &[]);
    assert_eq!(
        count_op(&m_t.words, OP_SELECT),
        2,
        "v1_2 elided, while v1_1 and v1_3 MUST keep OpSelect"
    );
    for lane in 0..32u32 {
        let want = if lane < 10 {
            31
        } else if lane < 20 {
            50
        } else {
            7
        };
        assert_eq!(
            mem_t.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "transitive lane {lane}"
        );
    }
}

#[test]
fn negative_dpp_old_dst_read_preserves_select() {
    // v2 is written under narrowed EXEC (lane 0), then EXEC widens back to
    // all-active and an in-place DPP writes v2 with `row_mask=0x0` /
    // `bound_ctrl=0` reading v2 ONLY as `old_dst` (src0 is v0, NOT v2).
    // DPP bakes `old_dst` into dest-disabled / failed-fetch lanes before
    // `finish_vector`, so the earlier masked write MUST NOT be elided.
    let mut words = vec![
        0x3408_0082,            // v_lshlrev_b32 v4, 2, v0
        vmov_lit(2, 0x1111)[0], // v2_0 = 0x1111
        vmov_lit(2, 0x1111)[1],
        vopc(0xC4, 0x80 + 1, 0), // lane 0 only
        sop1(0x24, 12, VCC_LO),  // s_and_saveexec_b64 s[12:13], vcc
        vmov_lit(2, 0x2222)[0],  // v2_1 = 0x2222 (MUST NOT be elided!)
        vmov_lit(2, 0x2222)[1],
        sop1(0x04, EXEC_LO, 12),                     // restore all-active
        0x7E04_02FA,                                 // v_mov_b32_dpp v2, v0 (v2 ONLY as old_dst!)
        dpp16_ext(0x101, 0x0, 0xF, false, false, 0), // row_shl:1 row_mask=0 bank_mask=0xF bc=0 fi=0 src0=v0
    ];
    words.extend(global_store(4, 2, 0));
    words.push(S_ENDPGM);

    let (module, mem) = emit_and_run_cs("dead_old_dpp_old_dst", &words, false, &[]);
    assert!(
        count_op(&module.words, OP_SELECT) >= 2,
        "masked v2 write before in-place DPP old_dst read must keep OpSelect"
    );
    assert_eq!(mem.get(&OUT).copied(), Some(0x2222), "lane 0 keeps 0x2222");
    assert_eq!(
        mem.get(&(OUT + 4)).copied(),
        Some(0x1111),
        "lane 1 keeps 0x1111"
    );
}

#[test]
fn negative_wave64_divergent_split_half_b64_mask_preserves_select() {
    // Wave64 split-half masks: s[12:13] assembled via `s_mov_b32` with
    // divergent lo=0 / hi=0x7 must NOT produce unsound `hi` edges on `_b64`
    // ops when `exec_hi` is later widened via `s_mov_b32`.
    let mut words = vec![
        0x3408_0082,
        vmov_lit(2, 42)[0],
        vmov_lit(2, 42)[1],
        sop1(0x03, 12, 0x80),             // s_mov_b32 s12, 0 (lo = 0)
        sop1(0x03, 13, 0x80 + 3),         // s_mov_b32 s13, 3 (hi = lanes 32, 33)
        sop1(0x03, EXEC_HI, 13),          // s_mov_b32 exec_hi, s13 (H1 = 0x3)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (divergent pair!)
        vmov_lit(2, 99)[0],               // written under divergent mask
        vmov_lit(2, 99)[1],
        sop1(0x03, EXEC_HI, 0x80 + 7), // widen exec_hi to 0x7 (lanes 32..34)
        sop1(0x03, EXEC_LO, 0x80),     // exec_lo = 0
    ];
    words.extend(global_store(4, 2, 0));
    words.push(S_ENDPGM);

    let program = build(&words, true);
    let io = compute_io(&program);
    // Divergent split-half `_b64` masks either emit safely preserving `OpSelect`
    // (keeping inactive lane 34's sentinel 42) or are refused by the emitter.
    if let Ok(module) = emit_compute(&program, &io, 4, [64, 1, 1]) {
        validate_vulkan_spirv("dead_old_w64_divergent_split_half", &module.words);
        assert!(
            count_op(&module.words, OP_SELECT) >= 2,
            "wave64 divergent split-half mask must preserve OpSelect"
        );
        let mut mem = BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], 64, &mut mem);
        assert_eq!(
            mem.get(&(OUT + 34 * 4)).copied(),
            Some(42),
            "lane 34 keeps 42"
        );
    }
}

#[test]
fn cross_block_straight_line_elides_select_wave32_and_wave64() {
    // B0: narrow EXEC (lane < 12), compute v1 = v0 + 7 (masked), s_cbranch_execz B2
    // B1: EXEC unchanged (== M_def), compute v2 = v1 * 3, global_store v2
    // B2: restore EXEC
    let mut words = vec![
        0x3408_0082,                // 0: v_lshlrev_b32 v4, 2, v0
        vop1(0x01, 1, 0x80 + 11),   // 1: v_mov_b32 v1, 11 (sentinel)
        vopc(0xC4, 0x80 + 12, 0),   // 2: v_cmp_gt_u32 vcc, 12, v0
        sop1(0x24, 12, VCC_LO),     // 3: s_and_saveexec_b64 s[12:13], vcc
        vop2(0x25, 1, 0x80 + 7, 0), // 4: v_add_nc_u32 v1, 7, v0 -> CROSS-BLOCK DEAD OLD -> ELIDE!
        0xBF88_0004,                // 5: s_cbranch_execz +4 (to word 10)
    ];
    words.extend(v_mul_lo_u32(2, 256 + 1, 0x80 + 3)); // 6..7: v_mul_lo_u32 v2, v1, 3
    words.extend(global_store(4, 2, 0)); // 8..9
    words.push(sop1(0x04, EXEC_LO, 12)); // 10: s_mov_b64 exec, s[12:13]
    words.push(S_ENDPGM); // 11

    for wave64 in [false, true] {
        let name = if wave64 {
            "dead_old_xblk_straight_w64"
        } else {
            "dead_old_xblk_straight_w32"
        };
        let (module, mem) = emit_and_run_cs(name, &words, wave64, &[]);
        assert_eq!(
            count_op(&module.words, OP_SELECT),
            0,
            "{name}: cross-block straight-line temps must elide OpSelect"
        );
        let lanes: u32 = if wave64 { 64 } else { 32 };
        for lane in 0..lanes {
            let addr = OUT + u64::from(lane * 4);
            if lane < 12 {
                assert_eq!(mem.get(&addr).copied(), Some((lane + 7) * 3), "{name} lane {lane}");
            } else {
                assert_eq!(mem.get(&addr), None, "{name} inactive lane {lane}");
            }
        }
    }
}

#[test]
fn cross_block_diamond_and_merge_elide_select_wave32_and_wave64() {
    // B0: narrow EXEC to M0 (lane < 16), compute v1 = v0 + 9 (only used in then/else/merge under ⊆ M0)
    //     branch on uniform s2 == 0:
    // B1 (then): v2 = v1 + 1; store v2
    // B2 (else): v3 = v1 + 2; store v3
    // B3 (merge): EXEC = phi(M0, M0) == M0; store v1 at OUT+0x200+lane*4
    //     restore outer EXEC
    let mut words = vec![
        0x3408_0082,                // 0: v_lshlrev_b32 v4, 2, v0
        vop2(0x25, 5, 0xFF, 4),     // 1..2: v_add_nc_u32 v5, 0x200, v4
        0x200,
        vop1(0x01, 1, 0x80 + 7),    // 3: v_mov_b32 v1, 7 (sentinel)
        vopc(0xC4, 0x80 + 16, 0),   // 4: v_cmp_gt_u32 vcc, 16, v0
        sop1(0x24, 12, VCC_LO),     // 5: s_and_saveexec_b64 s[12:13], vcc (M0)
        vop2(0x25, 1, 0x80 + 9, 0), // 6: v_add_nc_u32 v1, 9, v0 (ELIDE across diamond!)
        sopc(0x00, 2, 0x80),        // 7: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(4),          // 8: if s2 != 0 goto else (13)
        vop2(0x25, 2, 0x80 + 1, 1), // 9: then: v2 = v1 + 1
    ];
    words.extend(global_store(4, 2, 0)); // 10..11
    words.push(s_branch(3)); // 12: goto merge (16)
    words.push(vop2(0x25, 3, 0x80 + 2, 1)); // 13: else: v3 = v1 + 2
    words.extend(global_store(4, 3, 0)); // 14..15
    words.extend(global_store(5, 1, 0)); // 16..17: merge: store v1 under M0
    words.push(sop1(0x04, EXEC_LO, 12)); // 18: restore all-active
    words.push(S_ENDPGM); // 19

    for wave64 in [false, true] {
        for flag in [0u32, 1u32] {
            let name = format!("dead_old_xblk_diamond_w{}_f{flag}", if wave64 { 64 } else { 32 });
            let (module, mem) = emit_and_run_cs(&name, &words, wave64, &[flag]);
            assert_eq!(
                count_op(&module.words, OP_SELECT),
                0,
                "{name}: diamond-used v1 and arm temps must elide OpSelect"
            );
            let lanes: u32 = if wave64 { 64 } else { 32 };
            for lane in 0..lanes {
                let a1 = OUT + u64::from(lane * 4);
                let a2 = OUT + 0x200 + u64::from(lane * 4);
                if lane < 16 {
                    let bonus = if flag == 0 { 1 } else { 2 };
                    assert_eq!(mem.get(&a1).copied(), Some(lane + 9 + bonus), "{name} arm lane {lane}");
                    assert_eq!(mem.get(&a2).copied(), Some(lane + 9), "{name} merge lane {lane}");
                } else {
                    assert_eq!(mem.get(&a1), None, "{name} inactive arm lane {lane}");
                    assert_eq!(mem.get(&a2), None, "{name} inactive merge lane {lane}");
                }
            }
        }
    }
}

#[test]
fn cross_block_diamond_with_narrowing_arm_elides_select() {
    // B0: M0 = lane < 16, v1 = v0 + 5
    // B1 (then): narrow EXEC to M1 = M0 & (lane < 8), store v1
    // B2 (else): keep EXEC = M0
    // B3 (merge): EXEC = phi(M1, M0) ⊆ M0, store v1 at +0x200
    let mut words = vec![
        0x3408_0082,                // 0
        vop2(0x25, 5, 0xFF, 4),     // 1..2: v5 = v4 + 0x200
        0x200,
        vop1(0x01, 1, 0x80 + 3),    // 3: sentinel
        vopc(0xC4, 0x80 + 16, 0),   // 4: M0 = lane < 16
        sop1(0x24, 12, VCC_LO),     // 5: saveexec
        vop2(0x25, 1, 0x80 + 5, 0), // 6: v1 = v0 + 5 (ELIDE!)
        sopc(0x00, 2, 0x80),        // 7: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(5),          // 8: goto else (14)
        vopc(0xC4, 0x80 + 8, 0),    // 9: then: lane < 8
        sop1(0x24, 14, VCC_LO),     // 10: M1 = M0 & (lane < 8)
    ];
    words.extend(global_store(4, 1, 0)); // 11..12
    words.push(s_branch(1)); // 13: goto merge (15)
    words.push(vop1(0x01, 3, 0x80)); // 14: else: v3 = 0
    words.extend(global_store(5, 1, 0)); // 15..16: merge: EXEC = phi(M1, M0) ⊆ M0
    words.push(sop1(0x04, EXEC_LO, 12)); // 17: restore
    words.push(S_ENDPGM); // 18

    let (module, mem) = emit_and_run_cs("dead_old_xblk_narrow_diamond", &words, false, &[0]);
    assert_eq!(count_op(&module.words, OP_SELECT), 0);
    for lane in 0..32u32 {
        let a1 = OUT + u64::from(lane * 4);
        let a2 = OUT + 0x200 + u64::from(lane * 4);
        assert_eq!(mem.get(&a1).copied(), (lane < 8).then_some(lane + 5));
        assert_eq!(mem.get(&a2).copied(), (lane < 8).then_some(lane + 5));
    }
}

#[test]
fn negative_cross_block_exec_restore_and_widening_preserve_select() {
    // B0: v1 = 42, narrow EXEC (lane < 8), v1 = 99 (MUST NOT ELIDE), s_cbranch_scc0 to B2
    // B1: v3 = 0
    // B2 (merge): s_mov_b64 exec, s[12:13] (restored to all-active!), store v1
    let mut words = vec![
        0x3408_0082,              // 0
        vmov_lit(1, 42)[0],       // 1..2: v1 = 42
        vmov_lit(1, 42)[1],
        vopc(0xC4, 0x80 + 8, 0),  // 3: lane < 8
        sop1(0x24, 12, VCC_LO),   // 4: s_and_saveexec s[12:13], vcc
        vmov_lit(1, 99)[0],       // 5..6: v1 = 99 (MUST KEEP OpSelect!)
        vmov_lit(1, 99)[1],
        sopc(0x00, 2, 0x80),      // 7: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(1),        // 8: goto merge (10)
        vop1(0x01, 3, 0x80),      // 9: v3 = 0
        sop1(0x04, EXEC_LO, 12),  // 10: merge: restore all-active
    ];
    words.extend(global_store(4, 1, 0)); // 11..12
    words.push(S_ENDPGM);

    let (module, mem) = emit_and_run_cs("dead_old_xblk_neg_restore", &words, false, &[0]);
    assert!(
        count_op(&module.words, OP_SELECT) >= 1,
        "cross-block EXEC restore must preserve OpSelect"
    );
    for lane in 0..32u32 {
        let want = if lane < 8 { 99 } else { 42 };
        assert_eq!(mem.get(&(OUT + u64::from(lane * 4))).copied(), Some(want));
    }
}

#[test]
fn cross_block_loop_invariant_elides_and_loop_widening_preserves() {
    // 1. Negative: EXEC narrowed before loop, widened via s_or_b64 in loop latch -> MUST KEEP OpSelect!
    let mut widen_loop = vec![
        0x3408_0082,              // 0: v4 = v0 << 2
        vmov_lit(1, 55)[0],       // 1..2: v1 = 55 (old)
        vmov_lit(1, 55)[1],
        vop1(0x01, 6, 0x80 + 2),  // 3: v6 = 2 (trip counter via s10)
        sop1(0x03, 10, 0x80 + 2), // 4: s10 = 2
        vopc(0xC4, 0x80 + 4, 0),  // 5: lanes < 4
        sop1(0x24, 12, VCC_LO),   // 6: M_def = lanes < 4
        vmov_lit(1, 88)[0],       // 7..8: v1 = 88 under M_def -> MUST KEEP OpSelect!
        vmov_lit(1, 88)[1],
        // 9: loop header
    ];
    widen_loop.extend(global_store(4, 1, 0)); // 9..10: reads v1 inside loop (EXEC is loop phi!)
    widen_loop.push(sop2(0x10, EXEC_LO, EXEC_LO, 12)); // 11: s_or_b64 exec, exec, s[12:13] (widen!)
    widen_loop.push(sop2(0x01, 10, 10, 0x80 + 1)); // 12: s_sub_u32 s10, s10, 1
    widen_loop.push(sopc(0x01, 10, 0x80)); // 13: s_cmp_lg_u32 s10, 0
    widen_loop.push(0xBF85_FFFB); // 14: s_cbranch_scc1 -5 (word 10? Wait: target = 15 - 6 = 9)
    *widen_loop.last_mut().unwrap() = 0xBF85_FFFA; // target = 15 - 6 = 9
    widen_loop.push(S_ENDPGM);

    let (m_neg, mem_neg) = emit_and_run_cs("dead_old_xblk_loop_widen_neg", &widen_loop, false, &[]);
    assert!(
        count_op(&m_neg.words, OP_SELECT) >= 1,
        "loop-header EXEC phi widening must preserve OpSelect"
    );
    assert_eq!(mem_neg.get(&OUT).copied(), Some(88));
    assert_eq!(mem_neg.get(&(OUT + 4 * 4)).copied(), Some(55));

    // 2. Positive: EXEC unchanged (loop-invariant M_def) across entire loop -> safely elides!
    let mut inv_loop = vec![
        0x3408_0082,                // 0
        sop1(0x03, 10, 0x80 + 2),   // 1: s10 = 2
        vopc(0xC4, 0x80 + 4, 0),    // 2: lanes < 4
        sop1(0x24, 12, VCC_LO),     // 3: M_def = lanes < 4
        vop2(0x25, 1, 0x80 + 3, 0), // 4: v1 = v0 + 3 (loop-invariant EXEC -> ELIDE!)
        // 5: loop header
    ];
    inv_loop.extend(global_store(4, 1, 0)); // 5..6: uses v1 under same M_def
    inv_loop.push(sop2(0x01, 10, 10, 0x80 + 1)); // 7: s10 -= 1
    inv_loop.push(sopc(0x01, 10, 0x80)); // 8: s10 != 0
    inv_loop.push(0xBF85_FFFB); // 9: target = 10 - 5 = 5
    inv_loop.push(sop1(0x04, EXEC_LO, 12)); // 10: restore
    inv_loop.push(S_ENDPGM);

    let (m_pos, mem_pos) = emit_and_run_cs("dead_old_xblk_loop_inv_pos", &inv_loop, false, &[]);
    assert_eq!(
        count_op(&m_pos.words, OP_SELECT),
        0,
        "loop-invariant EXEC read must elide OpSelect"
    );
    for lane in 0..32u32 {
        assert_eq!(
            mem_pos.get(&(OUT + u64::from(lane * 4))).copied(),
            (lane < 4).then_some(lane + 3)
        );
    }
}

#[test]
fn cross_block_wave64_split_half_exec_safety() {
    // Negative: exec_hi widened in B1 via s_mov_b32 -> MUST preserve OpSelect!
    let mut widen_hi = vec![
        0x3408_0082,              // 0
        vmov_lit(2, 123)[0],      // 1..2: v2 = 123
        vmov_lit(2, 123)[1],
        sop1(0x03, EXEC_HI, 2),   // 3: exec_hi = s2 (H1)
        vmov_lit(2, 456)[0],      // 4..5: v2 = 456 under (L0, H1) -> MUST KEEP!
        vmov_lit(2, 456)[1],
        sopc(0x00, 2, 0x80),      // 6: dummy branch
        s_cbranch_scc0(1),        // 7: -> 9
        vop1(0x01, 3, 0x80),      // 8
        sop1(0x03, EXEC_HI, 3),   // 9: exec_hi = s3 (H2: NOT ⊆ H1!)
    ];
    widen_hi.extend(global_store(4, 2, 0));
    widen_hi.push(S_ENDPGM);
    let (m_w, mem_w) = emit_and_run_cs("dead_old_xblk_w64_split_widen", &widen_hi, true, &[0x1, 0x3]);
    assert!(count_op(&m_w.words, OP_SELECT) >= 2);
    assert_eq!(mem_w.get(&(OUT + 32 * 4)).copied(), Some(456));
    assert_eq!(mem_w.get(&(OUT + 33 * 4)).copied(), Some(123));

    // Positive: exec_hi narrowed in B1 via s_and_b32 -> safely elides temp!
    let mut narrow_hi = vec![
        0x3408_0082,                     // 0
        sop1(0x03, EXEC_HI, 2),          // 1: exec_hi = s2 (H1)
        vop2(0x25, 1, 0x80 + 7, 0),      // 2: v1 = v0 + 7 under (L0, H1) -> ELIDE!
        sopc(0x00, 2, 0x80),             // 3
        s_cbranch_scc0(1),               // 4: -> 6
        vop1(0x01, 3, 0x80),             // 5
        sop2(0x0E, EXEC_HI, EXEC_HI, 3), // 6: exec_hi &= s3 (H2 ⊆ H1!)
    ];
    narrow_hi.extend(global_store(4, 1, 0));
    narrow_hi.push(S_ENDPGM);
    let (m_n, mem_n) =
        emit_and_run_cs("dead_old_xblk_w64_split_narrow", &narrow_hi, true, &[0x7, 0x3]);
    assert_eq!(count_op(&m_n.words, OP_SELECT), 1);
    assert_eq!(mem_n.get(&(OUT + 32 * 4)).copied(), Some(32 + 7));
    assert_eq!(mem_n.get(&(OUT + 33 * 4)).copied(), Some(33 + 7));
    assert_eq!(mem_n.get(&(OUT + 34 * 4)), None);
}

#[test]
fn cross_block_three_overwrite_nested_forwarding_shapes() {
    // Shape (a): M_B (8) ⊆ M_A (12) ⊆ M_keep (20).
    // Both A_val (in B0) and B_first (in B2) must elide, and B_keep's
    // `old_override` must resolve all the way to pre-A (10), NOT elided A_val (20).
    let mut shape_a = vec![
        0x3408_0082,              // 0: v4 = v0 << 2
        vop1(0x01, 1, 0x80 + 10), // 1: v1 = 10 (pre-A)
        vopc(0xC4, 0x80 + 20, 0), // 2: vcc = lane < 20
        sop1(0x24, 12, VCC_LO),   // 3: M_keep = lane < 20, saved12 = all-active
        vopc(0xC4, 0x80 + 12, 0), // 4: vcc = lane < 12
        sop1(0x24, 14, VCC_LO),   // 5: M_A = lane < 12, saved14 = M_keep
        vop1(0x01, 1, 0x80 + 20), // 6: A_val = 20 under M_A -> ELIDE!
        sopc(0x00, 2, 0x80),      // 7: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(1),        // 8: -> B2 (word 10)
        vop1(0x01, 3, 0x80),      // 9: B1: v3 = 0
        vopc(0xC4, 0x80 + 8, 0),  // 10: B2: vcc = lane < 8
        sop1(0x24, 16, VCC_LO),   // 11: M_B = lane < 8, saved16 = M_A
        vop1(0x01, 1, 0x80 + 30), // 12: B_first = 30 under M_B -> ELIDE (forwards to A_val -> pre-A)
        sop1(0x04, EXEC_LO, 14),  // 13: restore M_keep
        vop1(0x01, 1, 0x80 + 40), // 14: B_keep = 40 under M_keep -> KEEP (selects vs pre-A!)
        sop1(0x04, EXEC_LO, 12),  // 15: restore all-active
    ];
    shape_a.extend(global_store(4, 1, 0));
    shape_a.push(S_ENDPGM);

    let (m_a, mem_a) = emit_and_run_cs("dead_old_xblk_3ow_shape_a", &shape_a, false, &[0]);
    assert_eq!(
        count_op(&m_a.words, OP_SELECT),
        2,
        "shape (a): B_first elides while A_val and B_keep keep OpSelect to prevent cross-block old_override"
    );
    for lane in 0..32u32 {
        let want = if lane < 20 { 40 } else { 10 };
        assert_eq!(
            mem_a.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "shape (a) lane {lane}"
        );
    }

    // Shape (b): M_B (8) ⊆ M_keep (12) ⊂ M_A (20) (so M_A ⊈ M_keep).
    // `old_reqs` must survive from B2 back to B0 so A_val is NOT elided, and
    // B_keep's `old_override` must resolve to A_val (20) so lanes 12..20 keep 20
    // and lanes >= 20 keep pre-A (10).
    let mut shape_b = vec![
        0x3408_0082,              // 0: v4 = v0 << 2
        vop1(0x01, 1, 0x80 + 10), // 1: v1 = 10 (pre-A)
        vopc(0xC4, 0x80 + 20, 0), // 2: vcc = lane < 20
        sop1(0x24, 12, VCC_LO),   // 3: M_A = lane < 20, saved12 = all-active
        vop1(0x01, 1, 0x80 + 20), // 4: A_val = 20 under M_A -> MUST KEEP OpSelect!
        sopc(0x00, 2, 0x80),      // 5: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(1),        // 6: -> B2 (word 8)
        vop1(0x01, 3, 0x80),      // 7: B1: v3 = 0
        vopc(0xC4, 0x80 + 12, 0), // 8: B2: vcc = lane < 12
        sop1(0x24, 14, VCC_LO),   // 9: M_keep = lane < 12, saved14 = M_A
        vopc(0xC4, 0x80 + 8, 0),  // 10: vcc = lane < 8
        sop1(0x24, 16, VCC_LO),   // 11: M_B = lane < 8, saved16 = M_keep
        vop1(0x01, 1, 0x80 + 30), // 12: B_first = 30 under M_B -> ELIDE (forwards to A_val)
        sop1(0x04, EXEC_LO, 16),  // 13: restore M_keep
        vop1(0x01, 1, 0x80 + 40), // 14: B_keep = 40 under M_keep -> KEEP (selects vs A_val!)
        sop1(0x04, EXEC_LO, 12),  // 15: restore all-active
    ];
    shape_b.extend(global_store(4, 1, 0));
    shape_b.push(S_ENDPGM);

    let (m_b, mem_b) = emit_and_run_cs("dead_old_xblk_3ow_shape_b", &shape_b, false, &[0]);
    assert_eq!(
        count_op(&m_b.words, OP_SELECT),
        2,
        "shape (b): B_first must elide while A_val and B_keep keep OpSelect"
    );
    for lane in 0..32u32 {
        let want = if lane < 12 {
            40
        } else if lane < 20 {
            20
        } else {
            10
        };
        assert_eq!(
            mem_b.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "shape (b) lane {lane}"
        );
    }
}

#[test]
fn cross_block_old_override_in_ladder_preserves_dominance() {
    // Structurized ladder: B0 -> {B1, B3}, B1 -> {B2, B3}, B2 -> {B3, B4}.
    // B0 (ancestor A) defines old_A (v1 = 10) and V0 (v1 = 20 under M_A = lane < 12).
    // B1 (descendant B) defines V1 (v1 = 30 under M_B = lane < 8) and a kept
    // overwrite v1 = 40 under M_keep = lane < 20 (where M_B ⊆ M_A ⊆ M_keep).
    // Because old_reqs originated in B1 != B0, dead_old_lane MUST NOT elide V0
    // in B0, preventing B1's old_override from referencing unlifted old_A across
    // the ladder step merge.
    let mut words = vec![
        0x3408_0082,              // 0: B0: v4 = v0 << 2
        vop1(0x01, 1, 0x80 + 10), // 1: v1 = 10 (old_A)
        vopc(0xC4, 0x80 + 20, 0), // 2: vcc = lane < 20
        sop1(0x24, 12, VCC_LO),   // 3: M_keep = lane < 20, saved12 = all-active
        vopc(0xC4, 0x80 + 12, 0), // 4: vcc = lane < 12
        sop1(0x24, 14, VCC_LO),   // 5: M_A = lane < 12, saved14 = M_keep
        vop1(0x01, 1, 0x80 + 20), // 6: V0 = 20 under M_A (MUST NOT elide!)
        sopc(0x00, 2, 0x80),      // 7: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(13),       // 8: -> B3 (word 22)
        // B1 (word 9): strictly dominated by B0; exits to B2 (16) or B3 (22)
        vopc(0xC4, 0x80 + 8, 0),  // 9: vcc = lane < 8
        sop1(0x24, 16, VCC_LO),   // 10: M_B = lane < 8, saved16 = M_A
        vop1(0x01, 1, 0x80 + 30), // 11: V1 = 30 under M_B (elides, overrides to V0)
        sop1(0x04, EXEC_LO, 14),  // 12: restore M_keep
        vop1(0x01, 1, 0x80 + 40), // 13: kept overwrite = 40 under M_keep
        sopc(0x00, 3, 0x80),      // 14: s_cmp_eq_u32 s3, 0
        s_cbranch_scc0(6),        // 15: -> B3 (word 22)
        // B2 (word 16): extra ladder exit
        sop1(0x04, EXEC_LO, 12),  // 16: restore all-active
        vop1(0x01, 2, 0x80 + 55), // 17: v2 = 55
    ];
    words.extend(global_store(4, 2, 0)); // 18..19
    words.push(s_branch(3)); // 20: -> B4 (word 24)
    words.push(S_ENDPGM); // 21: padding (unreachable)
    // B3 (word 22): restore all-active, store v1
    words.push(sop1(0x04, EXEC_LO, 12)); // 22
    words.extend(global_store(4, 1, 0)); // 23..24
    // B4 (word 25)
    words.push(S_ENDPGM);
    // Fix exact branch offsets for B0->B3 (22 - 8 - 1 = 13), B1->B3 (22 - 15 - 1 = 6),
    // and B2->B4 (25 - 20 - 1 = 4).
    words[8] = s_cbranch_scc0(13);
    words[15] = s_cbranch_scc0(6);
    words[20] = s_branch(4);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("plan ladder");
    assert!(
        !plan.ladders.is_empty(),
        "test CFG must exercise a structurized ladder, got {plan:?}"
    );
    let io = compute_io(&program);
    let module = emit_compute(&program, &io, 4, [32, 1, 1]).expect("emit ladder");
    validate_vulkan_spirv("dead_old_ladder_dominance", &module.words);

    // s2=0 enters B1, s3=1 makes s_cmp_eq_u32 s3, 0 -> scc=0 so s_cbranch_scc0
    // branches to B3: v1 = 40 for lane < 20, 10 for >= 20.
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, &[OUT as u32, 0, 0, 1], 32, &mut mem);
    for lane in 0..32u32 {
        let want = if lane < 20 { 40 } else { 10 };
        assert_eq!(
            mem.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "ladder lane {lane}"
        );
    }
    // And verify the skipped path s2=1 goes straight from B0 to B3 with V0
    // intact (20 for lane < 12, 10 for >= 12).
    let mut mem_skip = BTreeMap::new();
    eval_spirv_wave(&module.words, &[OUT as u32, 0, 1, 0], 32, &mut mem_skip);
    for lane in 0..32u32 {
        let want = if lane < 12 { 20 } else { 10 };
        assert_eq!(
            mem_skip.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "ladder skip lane {lane}"
        );
    }
}
