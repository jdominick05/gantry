//! The dead-code pruning pass: what it removes, what it preserves, and that a
//! module computes the same with and without it on the lanes a program writes
//! and on those it leaves.

use super::*;
use crate::spirv::prune::{KEEP_DEAD_PHIS, dead_phis};
use std::collections::BTreeMap;

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATION_GROUP: u32 = 73;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_COPY_OBJECT: u32 = 83;
const OP_CONVERT_PTR_TO_U: u32 = 117;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_F_ADD: u32 = 129;
const OP_U_DIV: u32 = 134;
const OP_S_DIV: u32 = 135;
const OP_U_MOD: u32 = 137;
const OP_S_REM: u32 = 138;
const OP_S_MOD: u32 = 139;
const OP_I_ADD_CARRY: u32 = 149;
const OP_SELECT: u32 = 169;
const OP_U_LESS_THAN: u32 = 176;
const OP_PHI: u32 = 245;
const OP_DECORATE_ID: u32 = 332;
const OP_GROUP_NON_UNIFORM_BALLOT: u32 = 333;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;
const STORAGE_FUNCTION: u32 = 7;

fn encode_spirv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn module(instructions: &[(u32, &[u32])]) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, 128, 0];
    for &(op, operands) in instructions {
        words.push((operands.len() as u32 + 1) << 16 | op);
        words.extend_from_slice(operands);
    }
    words
}

fn result_ids(words: &[u32]) -> Vec<u32> {
    instructions(words)
        .into_iter()
        .filter_map(|(op, args)| match op {
            OP_PHI
            | OP_COPY_OBJECT
            | OP_BITCAST
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_ADD_CARRY
            | OP_SELECT
            | OP_U_LESS_THAN
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_VECTOR_SHUFFLE
            | OP_EXT_INST
            | OP_LOAD
            | OP_VARIABLE
            | OP_U_DIV
            | OP_S_DIV
            | OP_U_MOD
            | OP_S_REM
            | OP_S_MOD
            | OP_FUNCTION_CALL
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_ACCESS_CHAIN
            | OP_CONVERT_PTR_TO_U
            | OP_CONVERT_U_TO_PTR => args.get(1).copied(),
            _ => None,
        })
        .collect()
}

#[test]
fn only_phis_that_reach_another_instruction_are_kept() {
    // 10 is stored; 11 reaches it through 10. 20 and 21 only feed each other.
    // 30 is unused, and a constant's literal that equals its id is not a use.
    let kept: [(u32, &[u32]); 6] = [
        (OP_CONSTANT, &[1, 2, 30]),
        (OP_FUNCTION, &[1, 9, 0, 1]),
        (OP_PHI, &[1, 10, 11, 3, 2, 4]),
        (OP_PHI, &[1, 11, 2, 3, 2, 4]),
        (OP_STORE, &[5, 10]),
        (OP_FUNCTION_END, &[]),
    ];
    let all = vec![
        kept[0],
        kept[1],
        kept[2],
        (OP_PHI, &[1, 20, 21, 3, 2, 4][..]),
        kept[3],
        (OP_PHI, &[1, 21, 20, 3, 2, 4][..]),
        (OP_PHI, &[1, 30, 10, 3, 2, 4][..]),
        kept[4],
        kept[5],
    ];
    assert_eq!(dead_phis(module(&all)), module(&kept));
    // Nothing dead: the words come back as they were.
    assert_eq!(dead_phis(module(&kept)), module(&kept));
}

#[test]
fn cascading_dead_add_with_carry_chain_and_phi_are_eliminated() {
    let kept: [(u32, &[u32]); 7] = [
        (OP_CONSTANT, &[1, 2, 7]),
        (OP_CONSTANT, &[1, 3, 0]),
        (OP_CONSTANT, &[1, 4, 1]),
        (OP_FUNCTION, &[1, 9, 0, 1]),
        (OP_I_ADD, &[1, 40, 2, 4]),
        (OP_STORE, &[5, 40]),
        (OP_FUNCTION_END, &[]),
    ];
    let all = vec![
        kept[0],
        kept[1],
        kept[2],
        kept[3],
        // Dead 64-bit add-with-carry chain feeding a dead OpPhi.
        (OP_COPY_OBJECT, &[1, 20, 2][..]),
        (OP_I_ADD, &[1, 21, 20, 4][..]),
        (OP_U_LESS_THAN, &[6, 22, 21, 20][..]),
        (OP_SELECT, &[1, 23, 22, 4, 3][..]),
        (OP_I_ADD, &[1, 24, 2, 3][..]),
        (OP_I_ADD, &[1, 25, 24, 23][..]),
        (OP_I_ADD_CARRY, &[7, 26, 20, 4][..]),
        (OP_COMPOSITE_EXTRACT, &[1, 27, 26, 1][..]),
        (OP_PHI, &[1, 28, 25, 10, 27, 11][..]),
        // Live sibling.
        kept[4],
        kept[5],
        kept[6],
    ];
    let pruned = dead_phis(module(&all));
    assert_eq!(pruned, module(&kept));
    // Determinism: repeat run produces identical words.
    assert_eq!(dead_phis(pruned.clone()), pruned);
}

#[test]
fn cyclic_dead_phi_and_alu_loop_is_eliminated() {
    let kept: [(u32, &[u32]); 5] = [
        (OP_CONSTANT, &[1, 2, 0]),
        (OP_CONSTANT, &[1, 3, 1]),
        (OP_FUNCTION, &[1, 9, 0, 1]),
        (OP_STORE, &[5, 2]),
        (OP_FUNCTION_END, &[]),
    ];
    let all = vec![
        kept[0],
        kept[1],
        kept[2],
        (OP_PHI, &[1, 20, 2, 10, 22, 11][..]),
        (OP_I_ADD, &[1, 21, 20, 3][..]),
        (OP_SELECT, &[1, 22, 4, 21, 20][..]),
        kept[3],
        kept[4],
    ];
    assert_eq!(dead_phis(module(&all)), module(&kept));
}

#[test]
fn literal_operands_do_not_falsely_retain_dead_ids() {
    let mut glsl_import = vec![10];
    glsl_import.extend(encode_spirv_string("GLSL.std.450"));
    let all = [
        (OP_EXT_INST_IMPORT, glsl_import.as_slice()),
        (OP_CONSTANT, &[1, 2, 1][..]),
        (OP_FUNCTION, &[1, 9, 0, 1][..]),
        // Dead instructions whose result ids collide with literal operands below.
        (OP_I_ADD, &[1, 25, 2, 2][..]),
        (OP_I_ADD, &[1, 26, 2, 2][..]),
        (OP_I_ADD, &[1, 27, 2, 2][..]),
        (OP_I_ADD, &[1, 38, 2, 2][..]), // collides with GLSL.std.450 UMin = 38
        // Live instructions whose literal words equal 25, 26, 27, and 38.
        (OP_COMPOSITE_EXTRACT, &[1, 40, 2, 25][..]),
        (OP_COMPOSITE_INSERT, &[1, 41, 2, 2, 26][..]),
        (OP_VECTOR_SHUFFLE, &[1, 42, 2, 2, 27, 25][..]),
        (OP_EXT_INST, &[1, 43, 10, 38, 2, 2][..]), // UMin(2, 2)
        // Store keeps 40..=43 alive; 25, 26, 27, 38 must still be pruned.
        (OP_STORE, &[5, 40][..]),
        (OP_STORE, &[5, 41][..]),
        (OP_STORE, &[5, 42][..]),
        (OP_STORE, &[5, 43][..]),
        // Also verify dead pure bitcast/extract/shuffle/insert/ext-inst chains vanish.
        (OP_BITCAST, &[1, 50, 2][..]),
        (OP_COMPOSITE_EXTRACT, &[1, 51, 50, 25][..]),
        (OP_COMPOSITE_INSERT, &[1, 52, 51, 2, 26][..]),
        (OP_VECTOR_SHUFFLE, &[1, 53, 52, 2, 27, 0][..]),
        (OP_EXT_INST, &[1, 54, 10, 5, 53][..]),        // SAbs
        (OP_EXT_INST, &[1, 55, 10, 38, 54, 2][..]),    // UMin
        (OP_EXT_INST, &[1, 56, 10, 39, 55, 2][..]),    // SMin
        (OP_EXT_INST, &[1, 57, 10, 41, 56, 2][..]),    // UMax
        (OP_EXT_INST, &[1, 58, 10, 42, 57, 2][..]),    // SMax
        (OP_EXT_INST, &[1, 59, 10, 44, 58, 2, 2][..]), // SClamp
        (OP_EXT_INST, &[1, 60, 10, 45, 59, 2, 2][..]), // UClamp
        (OP_EXT_INST, &[1, 61, 10, 73, 60][..]),       // FindILsb
        (OP_EXT_INST, &[1, 62, 10, 74, 61][..]),       // FindSMsb
        (OP_EXT_INST, &[1, 63, 10, 75, 62][..]),       // FindUMsb
        (OP_FUNCTION_END, &[]),
    ];
    let pruned = dead_phis(module(&all));
    let ids = result_ids(&pruned);
    for live in [40, 41, 42, 43] {
        assert!(ids.contains(&live), "expected live id {live} to remain");
    }
    for dead in [
        25, 26, 27, 38, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    ] {
        assert!(!ids.contains(&dead), "expected dead id {dead} to be pruned");
    }
}

#[test]
fn named_and_decorated_pure_ids_are_preserved() {
    let all = [
        (OP_NAME, &[20, 0][..]),
        (OP_MEMBER_NAME, &[21, 0, 0][..]),
        (OP_DECORATE, &[22, 0][..]),
        (OP_MEMBER_DECORATE, &[23, 0, 0][..]),
        (OP_DECORATION_GROUP, &[80][..]),
        (OP_GROUP_DECORATE, &[80, 24][..]),
        (OP_GROUP_MEMBER_DECORATE, &[80, 25, 0][..]),
        (OP_DECORATE_ID, &[26, 0, 27][..]),
        (OP_DECORATE_STRING, &[28, 0, 0][..]),
        (OP_MEMBER_DECORATE_STRING, &[29, 0, 0, 0][..]),
        (OP_CONSTANT, &[1, 2, 1][..]),
        (OP_FUNCTION, &[1, 9, 0, 1][..]),
        // Upstream pure def feeding decorated def 20 must also be kept.
        (OP_I_ADD, &[1, 19, 2, 2][..]),
        (OP_I_ADD, &[1, 20, 19, 2][..]),
        (OP_I_ADD, &[1, 21, 2, 2][..]),
        (OP_I_ADD, &[1, 22, 2, 2][..]),
        (OP_I_ADD, &[1, 23, 2, 2][..]),
        (OP_I_ADD, &[1, 24, 2, 2][..]),
        (OP_I_ADD, &[1, 25, 2, 2][..]),
        (OP_I_ADD, &[1, 26, 2, 2][..]),
        (OP_I_ADD, &[1, 27, 2, 2][..]),
        (OP_I_ADD, &[1, 28, 2, 2][..]),
        (OP_I_ADD, &[1, 29, 2, 2][..]),
        // Named Function variable must also be kept.
        (OP_NAME, &[30, 0][..]),
        (OP_VARIABLE, &[7, 30, STORAGE_FUNCTION][..]),
        // Undecorated dead def must still be removed.
        (OP_I_ADD, &[1, 50, 2, 2][..]),
        (OP_FUNCTION_END, &[]),
    ];
    let pruned = dead_phis(module(&all));
    let ids = result_ids(&pruned);
    for kept_id in [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30] {
        assert!(
            ids.contains(&kept_id),
            "expected protected/upstream id {kept_id} to remain"
        );
    }
    assert!(!ids.contains(&50), "expected undecorated dead id 50 gone");
}

#[test]
fn excluded_and_side_effecting_ops_are_never_eliminated() {
    let mut other_import = vec![11];
    other_import.extend(encode_spirv_string("NonSemantic.DebugPrintf"));
    let mut glsl_import = vec![10];
    glsl_import.extend(encode_spirv_string("GLSL.std.450"));
    let all = [
        (OP_EXT_INST_IMPORT, glsl_import.as_slice()),
        (OP_EXT_INST_IMPORT, other_import.as_slice()),
        // Pure opcode outside OpFunction..OpFunctionEnd must never be deleted.
        (OP_I_ADD, &[1, 19, 2, 2][..]),
        (OP_FUNCTION, &[1, 9, 0, 1][..]),
        (OP_STORE, &[5, 2][..]),
        (OP_LOAD, &[1, 20, 5][..]),
        (OP_U_DIV, &[1, 21, 2, 3][..]),
        (OP_S_DIV, &[1, 22, 2, 3][..]),
        (OP_U_MOD, &[1, 23, 2, 3][..]),
        (OP_S_REM, &[1, 24, 2, 3][..]),
        (OP_S_MOD, &[1, 25, 2, 3][..]),
        (OP_F_ADD, &[1, 26, 2, 3][..]),
        (OP_FUNCTION_CALL, &[1, 27, 9][..]),
        (OP_GROUP_NON_UNIFORM_BALLOT, &[1, 28, 2, 3][..]),
        (OP_ACCESS_CHAIN, &[1, 29, 5, 2][..]),
        (OP_CONVERT_PTR_TO_U, &[1, 30, 5][..]),
        (OP_CONVERT_U_TO_PTR, &[1, 31, 2][..]),
        // GLSL.std.450 float op (FMin = 37) and unknown ext-inst set.
        (OP_EXT_INST, &[1, 32, 10, 37, 2, 3][..]),
        (OP_EXT_INST, &[1, 33, 11, 38, 2, 3][..]),
        (OP_FUNCTION_END, &[]),
    ];
    assert_eq!(dead_phis(module(&all)), module(&all));
}

#[test]
fn dead_pure_function_var_and_feeding_chain_are_eliminated() {
    let kept: [(u32, &[u32]); 4] = [
        (OP_CONSTANT, &[1, 2, 1][..]),
        (OP_FUNCTION, &[1, 9, 0, 1][..]),
        (OP_STORE, &[5, 2][..]),
        (OP_FUNCTION_END, &[]),
    ];
    let all = vec![
        kept[0],
        kept[1],
        (OP_VARIABLE, &[7, 20, STORAGE_FUNCTION][..]),
        (OP_I_ADD, &[1, 21, 2, 2][..]),
        (OP_STORE, &[20, 21][..]),
        (OP_LOAD, &[1, 22, 20][..]),
        (OP_BITCAST, &[1, 23, 22][..]),
        kept[2],
        kept[3],
    ];
    assert_eq!(dead_phis(module(&all)), module(&kept));
}

const fn sop1(op: u32, sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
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

/// A counted loop around two nested `s_cbranch_execz` regions. `v3` and `v5`
/// are read after the loop; `v4` and `v7` are written inside and never read,
/// so the phis that carry them are dead.
fn nested_loop(wave64: bool) -> Vec<u32> {
    let (mov, saveexec) = if wave64 { (0x04, 0x24) } else { (0x03, 0x3C) };
    let zero = |vdst| vop1(0x01, vdst, 128);
    let mut w = vec![0xBE88_0380]; // s_mov_b32 s8, 0
    w.extend([zero(3), zero(4), zero(5), zero(7)]);
    let header = w.len();
    // A merged scalar that only an unread register copies: its phi is dead.
    w.push(0xBE94_0387); // s_mov_b32 s20, 7
    w.push(vopc(0xC4, 130, 0)); // vcc = 2 > v0
    w.push(sop1(saveexec, 16, 106));
    w.push(0xBF88_0001);
    w.push(0xBE94_0389); // s_mov_b32 s20, 9
    w.push(sop1(mov, 126, 16));
    w.push(vop1(0x01, 8, 20)); // v8 = s20, unread
    w.push(sop2(0x00, 9, 8, 130)); // s9 = s8 + 2
    w.push(vopc(0xC4, 9, 0)); // vcc = s9 > v0
    w.push(sop1(saveexec, 12, 106));
    let outer = w.len();
    w.push(0xBF88_0000);
    w.push(vop2(0x25, 3, 256, 3)); // v3 += v0
    w.push(vop2(0x25, 4, 129, 4)); // v4 += 1, dead
    w.push(vop2(0x1B, 6, 129, 0)); // v6 = v0 & 1
    w.push(vopc(0xC2, 129, 6)); // vcc = v6 == 1
    w.push(sop1(saveexec, 14, 106));
    let inner = w.len();
    w.push(0xBF88_0000);
    w.push(vop2(0x25, 5, 129, 5)); // v5 += 1
    w.push(vop2(0x25, 7, 256 + 5, 7)); // v7 += v5, dead
    w[inner] |= (w.len() - inner - 1) as u32;
    w.push(sop1(mov, 126, 14));
    w[outer] |= (w.len() - outer - 1) as u32;
    w.push(sop1(mov, 126, 12));
    w.push(sop2(0x00, 8, 8, 129)); // s8 += 1
    w.push(0xBF0A_0000 | (131 << 8) | 8); // s_cmp_lt_u32 s8, 3
    let back = (header as i32 - w.len() as i32 - 1) as u16;
    w.push(0xBF85_0000 | u32::from(back)); // s_cbranch_scc1 header
    w.push(vop2(0x1A, 9, 131, 0)); // v9 = v0 * 8
    w.extend([0xDC70_8000, (3 << 8) | 9, 0xDC70_8004, (5 << 8) | 9]);
    w.push(0xBF81_0000);
    w
}

#[test]
fn a_loop_with_nested_regions_computes_the_same_without_its_dead_phis() {
    const OUT: u64 = 0x0000_0004_0000_6000;
    let phis = |words: &[u32]| {
        instructions(words)
            .iter()
            .filter(|(op, _)| *op == OP_PHI)
            .count()
    };
    for wave64 in [false, true] {
        let width = if wave64 { 64u32 } else { 32 };
        let program = build(&nested_loop(wave64), wave64);
        let emit =
            || emit_compute(&program, &thread_id_io(&program), 2, [width, 1, 1]).expect("emit");
        let pruned = emit();
        KEEP_DEAD_PHIS.set(true);
        let unpruned = emit();
        KEEP_DEAD_PHIS.set(false);
        assert!(
            phis(&pruned.words) < phis(&unpruned.words),
            "wave64={wave64}: {} phis of {}",
            phis(&pruned.words),
            phis(&unpruned.words)
        );
        let name = format!("dead_phi_nested_loop_wave{width}");
        validate_vulkan_spirv(&name, &pruned.words);
        let push = [OUT as u32, (OUT >> 32) as u32];
        let run = |words: &[u32]| {
            let mut mem = BTreeMap::new();
            eval_spirv_wave(words, &push, width as usize, &mut mem);
            mem
        };
        let mem = run(&pruned.words);
        assert_eq!(mem, run(&unpruned.words), "wave64={wave64}");
        for lane in 0..width {
            let rounds = (0..3).filter(|round| lane < round + 2).count() as u32;
            let base = OUT + 8 * u64::from(lane);
            assert_eq!(mem[&base], lane * rounds, "wave64={wave64} lane {lane}");
            assert_eq!(
                mem[&(base + 4)],
                if lane % 2 == 1 { rounds } else { 0 },
                "wave64={wave64} lane {lane}"
            );
        }
    }
}

#[test]
fn dead_getpc_add_with_carry_gfx10_reduces_words_and_validates() {
    const OUT: u64 = 0x0000_0004_0000_7000;
    let code = vec![
        // Dead `s_getpc_b64 s[10:11] ; s_add_u32 s10, s10, 0x10 ; s_addc_u32 s11, s11, 0`.
        sop1(0x1F, 10, 0),
        sop2(0x00, 10, 10, 144),
        sop2(0x04, 11, 11, 128),
        // Dead scalar 64-bit add-with-carry chain over push-block inputs.
        sop2(0x00, 12, 0, 145),
        sop2(0x04, 13, 1, 128),
        sop2(0x18, 14, 12, 13),
        // Live store of constant 42 at s[0:1] + 0.
        vop1(0x01, 0, 128), // v0 = 0
        vop1(0x01, 1, 170), // v1 = 42
        0xDC70_8000,
        (1 << 8),
        0xBF81_0000,
    ];
    let program = build(&code, false);
    let emit = || emit_compute(&program, &no_io(), 2, [32, 1, 1]).expect("emit");
    let pruned = emit();
    let pruned_again = emit();
    KEEP_DEAD_PHIS.set(true);
    let unpruned = emit();
    KEEP_DEAD_PHIS.set(false);

    assert_eq!(pruned.words, pruned_again.words, "deterministic emission");
    assert!(
        pruned.words.len() < unpruned.words.len(),
        "expected dead s_getpc_b64 + carry chain to shrink module: {} vs {}",
        pruned.words.len(),
        unpruned.words.len()
    );
    validate_vulkan_spirv("dead_getpc_add_carry_dce", &pruned.words);
    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&pruned.words, &push, 32, &mut mem);
    assert_eq!(mem.get(&OUT).copied(), Some(42));
}
