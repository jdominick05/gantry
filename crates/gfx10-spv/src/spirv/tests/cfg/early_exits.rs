//! Chains of early exits to one shared join (`cfg::breaks`): a switch with
//! one case, not a ladder.
//!
//! A program is restructured from `cfg::MIN_EXITS` exits on, so each one here
//! runs behind a chain of that many exits that are never taken, which is the
//! first switch.

use super::*;

/// `v_mov_b32 v0, s5`, store it at `s[2:3]`, end.
const STORE_S5: [u32; 5] = [0x7E00_0205, 0x7E02_0280, 0xDC70_8000, 0x0002_0001, S_ENDPGM];

fn program(body: &[u32]) -> Program {
    let steps = crate::cfg::MIN_EXITS as i16;
    let mut words = Vec::new();
    for step in 0..steps {
        words.push(s_cmp_eq_imm(0, 63));
        words.push(s_cbranch_scc1(3 * (steps - step) - 2)); // -> the body
        words.push(s_add_u32_imm(6, 0, 1));
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&STORE_S5);
    build(&words, false)
}

fn switches(module: &SpirvModule) -> usize {
    let mut at = 5;
    let mut found = 0;
    while at < module.words.len() {
        let word = module.words[at];
        found += usize::from(word & 0xFFFF == 251);
        at += (word >> 16) as usize;
    }
    found
}

#[test]
fn early_exits_to_one_join_become_a_switch() {
    let program = program(&[
        s_mov_imm(5, 0),        // 0
        s_cmp_eq_imm(0, 0),     // 1: H
        s_cbranch_scc1(7),      // 2: -> J
        s_add_u32_imm(5, 5, 1), // 3: C1
        s_cmp_eq_imm(0, 1),     // 4
        s_cbranch_scc1(4),      // 5: -> J
        s_add_u32_imm(5, 5, 2), // 6: C2
        s_cmp_eq_imm(0, 2),     // 7
        s_cbranch_scc1(1),      // 8: -> J
        s_add_u32_imm(5, 5, 4), // 9: C3
    ]);
    let module = emit_split("early_exit_chain", &program);
    assert_eq!(switches(&module), 2);
    for (s0, expected) in [(0, 0), (1, 1), (2, 3), (7, 7)] {
        assert_eq!(run_cfg_shader(&module, s0, 0), Some(expected), "s0={s0}");
    }
}

#[test]
fn a_chain_inside_a_chain_nests_two_switches() {
    let program = program(&[
        s_mov_imm(5, 0),         // 0
        s_cmp_eq_imm(0, 0),      // 1: H
        s_cbranch_scc1(11),      // 2: -> J
        s_add_u32_imm(5, 5, 1),  // 3: C1
        s_cmp_eq_imm(1, 0),      // 4
        s_cbranch_scc1(4),       // 5: -> K
        s_add_u32_imm(5, 5, 2),  // 6: D1
        s_cmp_eq_imm(1, 1),      // 7
        s_cbranch_scc1(1),       // 8: -> K
        s_add_u32_imm(5, 5, 4),  // 9: D2
        s_add_u32_imm(5, 5, 8),  // 10: K
        s_cmp_eq_imm(0, 1),      // 11
        s_cbranch_scc1(1),       // 12: -> J
        s_add_u32_imm(5, 5, 16), // 13: C2
    ]);
    let module = emit_split("early_exit_nested_chains", &program);
    assert_eq!(switches(&module), 3);
    for (s0, s1, expected) in [
        (0, 0, 0),
        (1, 0, 9),
        (1, 1, 11),
        (1, 5, 15),
        (2, 0, 25),
        (2, 1, 27),
        (2, 5, 31),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn an_exit_past_two_joins_still_runs_every_path() {
    let program = program(&[
        s_mov_imm(5, 0),         // 0
        s_cmp_eq_imm(0, 0),      // 1: H
        s_cbranch_scc1(10),      // 2: -> J
        s_add_u32_imm(5, 5, 1),  // 3: C1
        s_cmp_eq_imm(1, 0),      // 4
        s_cbranch_scc1(3),       // 5: -> K
        s_cmp_eq_imm(1, 1),      // 6: D1
        s_cbranch_scc1(5),       // 7: -> J, past K
        s_add_u32_imm(5, 5, 4),  // 8: D2
        s_add_u32_imm(5, 5, 8),  // 9: K
        s_cmp_eq_imm(0, 1),      // 10
        s_cbranch_scc1(1),       // 11: -> J
        s_add_u32_imm(5, 5, 16), // 12: C2
    ]);
    let module = emit_split("early_exit_two_levels", &program);
    for (s0, s1, expected) in [
        (0, 0, 0),
        (1, 0, 9),
        (1, 1, 1),
        (1, 5, 13),
        (2, 0, 25),
        (2, 1, 1),
        (2, 5, 29),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_chain_inside_a_loop_leaves_only_the_switch() {
    let program = program(&[
        s_mov_imm(4, 0),        // 0
        s_mov_imm(5, 0),        // 1
        s_add_u32_imm(5, 5, 0), // 2: loop header
        s_branch(0),            // 3
        s_cmp_eq_imm(0, 0),     // 4: H
        s_cbranch_scc1(4),      // 5: -> J
        s_add_u32_imm(5, 5, 1), // 6: C1
        s_cmp_eq_imm(0, 1),     // 7
        s_cbranch_scc1(1),      // 8: -> J
        s_add_u32_imm(5, 5, 2), // 9: C2
        s_add_u32_imm(4, 4, 1), // 10: J
        s_cmp_lg_imm(4, 2),     // 11
        s_cbranch_scc1(-11),    // 12: -> loop header
    ]);
    let module = emit_split("early_exit_chain_in_loop", &program);
    assert_eq!(switches(&module), 2);
    for (s0, expected) in [(0, 0), (1, 2), (5, 6)] {
        assert_eq!(run_cfg_shader(&module, s0, 0), Some(expected), "s0={s0}");
    }
}

#[test]
fn a_branch_whose_two_arms_both_leave_gets_an_unreachable_merge() {
    let program = program(&[
        s_mov_imm(5, 0),         // 0
        s_cmp_eq_imm(0, 0),      // 1: H
        s_cbranch_scc1(6),       // 2: -> Y, neither arm is the join
        s_add_u32_imm(5, 5, 1),  // 3: X
        s_cmp_eq_imm(1, 0),      // 4
        s_cbranch_scc1(8),       // 5: -> J
        s_add_u32_imm(5, 5, 2),  // 6
        s_cmp_eq_imm(1, 1),      // 7
        s_cbranch_scc1(5),       // 8: Y, -> J
        s_add_u32_imm(5, 5, 4),  // 9: Y
        s_cmp_eq_imm(1, 2),      // 10
        s_cbranch_scc1(2),       // 11: -> J
        s_add_u32_imm(5, 5, 8),  // 12
        s_add_u32_imm(5, 5, 16), // 13
    ]);
    let module = emit_split("early_exit_both_arms", &program);
    assert_eq!(switches(&module), 2);
    for (s0, s1, expected) in [
        (0, 2, 4),
        (0, 0, 28),
        (1, 0, 1),
        (1, 1, 3),
        (1, 2, 7),
        (1, 5, 31),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn an_if_whose_arms_may_both_leave_stays_inside_the_switch() {
    let program = program(&[
        s_mov_imm(5, 0),         // 0
        s_cmp_eq_imm(0, 0),      // 1: H
        s_cbranch_scc1(12),      // 2: -> J
        s_add_u32_imm(5, 5, 1),  // 3: C1
        s_cmp_eq_imm(0, 1),      // 4
        s_cbranch_scc1(5),       // 5: -> B, neither arm is the join
        s_add_u32_imm(5, 5, 2),  // 6: A
        s_cmp_eq_imm(1, 0),      // 7
        s_cbranch_scc1(6),       // 8: -> J
        s_add_u32_imm(5, 5, 4),  // 9
        s_branch(3),             // 10: -> K
        s_add_u32_imm(5, 5, 8),  // 11: B
        s_cmp_eq_imm(1, 1),      // 12
        s_cbranch_scc1(1),       // 13: -> J
        s_add_u32_imm(5, 5, 16), // 14: K
    ]);
    let module = emit_split("early_exit_if_else", &program);
    assert_eq!(switches(&module), 2);
    for (s0, s1, expected) in [(0, 0, 0), (1, 1, 9), (1, 0, 25), (2, 0, 3), (2, 1, 23)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_short_chain_keeps_the_modules_it_had() {
    let program = build(
        &[
            &[
                s_mov_imm(5, 0),        // 0
                s_cmp_eq_imm(0, 0),     // 1: H
                s_cbranch_scc1(4),      // 2: -> J
                s_add_u32_imm(5, 5, 1), // 3: C1
                s_cmp_eq_imm(0, 1),     // 4
                s_cbranch_scc1(1),      // 5: -> J
                s_add_u32_imm(5, 5, 2), // 6: C2
            ][..],
            &STORE_S5,
        ]
        .concat(),
        false,
    );
    let module = emit_split("early_exit_short_chain", &program);
    assert_eq!(switches(&module), 0);
    for (s0, expected) in [(0, 0), (1, 1), (5, 3)] {
        assert_eq!(run_cfg_shader(&module, s0, 0), Some(expected), "s0={s0}");
    }
}
