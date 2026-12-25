//! Selection merges with ladder entries and loop steps (#370), and multi-exit dispatch/ladder combinations (#389).

use super::*;

#[test]
fn a_selection_merge_whose_after_is_a_ladder_entry_executes() {
    // #370 test 1 (entry-only): synthetic selection X (at H) sits in
    // front of M, which is the entry block of a top-level ladder L
    // (`M -> L1 / Y; L1 -> Y / End; Y -> End`), with phis at M from
    // both X (H and T1) and an outside predecessor (entry block 0).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0: s5 = 0
        s_mov_imm(4, 0),         // 1: s4 = 0
        s_cmp_eq_imm(0, 0),      // 2: entry: scc = (s0 == 0)
        s_cbranch_scc1(11),      // 3: -> M (15)
        s_cmp_eq_imm(1, 0),      // 4: LH (synthetic multi-exit loop)
        s_cbranch_scc1(5),       // 5: -> arm (11)
        s_add_u32_imm(5, 5, 2),  // 6: body: s5 += 2
        s_add_u32_imm(4, 4, 1),  // 7
        s_cmp_lg_imm(4, 3),      // 8
        s_cbranch_scc1(-6),      // 9: -> LH (4)
        s_branch(2),             // 10: -> H (13)
        s_add_u32_imm(5, 5, 7),  // 11: arm: s5 += 7
        s_branch(0),             // 12: -> H (13)
        s_cmp_eq_imm(4, 3),      // 13: H: scc = (s4 == 3)
        s_cbranch_scc1(14),      // 14: -> T1 (29)
        s_add_u32_imm(5, 5, 15), // 15: M (L.entry): s5 += 15
        s_cmp_eq_imm(0, 1),      // 16: scc = (s0 == 1)
        s_cbranch_scc1(4),       // 17: -> Y (22)
        s_add_u32_imm(5, 5, 25), // 18: L1: s5 += 25
        s_cmp_eq_imm(1, 1),      // 19: scc = (s1 == 1)
        s_cbranch_scc1(1),       // 20: -> Y (22)
        s_branch(2),             // 21: -> End (24)
        s_add_u32_imm(5, 5, 40), // 22: Y: s5 += 40
        s_branch(0),             // 23: -> End (24)
    ];
    words.extend(STORE_S5); // 24..28
    words.extend([
        S_ENDPGM,                // 28: End
        s_add_u32_imm(5, 5, 10), // 29: T1: s5 += 10
        s_branch(-16),           // 30: -> M (15)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let m_block = at(60);
    assert!(plan.ladder_at[m_block].is_some(), "M is a ladder entry");
    assert!(plan.in_ladder[m_block].is_none(), "M is not a ladder step");
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.after, m_block);
    let module = emit_split("selection_merge_ladder_entry_only", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 40u32),
        ((0, 1), 80),
        ((1, 0), 62),
        ((1, 1), 71),
        ((2, 0), 47),
        ((2, 1), 96),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_inside_a_ladder_loop_step_executes() {
    // #370 test 2 (loop-step only): an outer ladder at block 0 steps
    // through `LadderStep::Loop(0)` (`LH..M_in`), whose body holds a
    // split loop header (`LH -> H / M_in`) and a synthetic selection
    // merge `X` (`H -> T / M_in`). Phis in `M_in` and loop-carried
    // `s5` survive past `C_after` into `E`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(15),      // 3: -> E (19)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(12),      // 6: -> E (19)
        s_cmp_eq_imm(1, 0),      // 7: LH (LadderStep::Loop(0))
        s_cbranch_scc1(1),       // 8: -> H (10)
        s_branch(4),             // 9: -> M_in (14)
        s_cmp_eq_imm(4, 1),      // 10: H
        s_cbranch_scc1(1),       // 11: -> T (13)
        s_branch(1),             // 12: -> M_in (14)
        s_add_u32_imm(5, 5, 10), // 13: T
        s_add_u32_imm(5, 5, 1),  // 14: M_in
        s_add_u32_imm(4, 4, 1),  // 15
        s_cmp_lg_imm(4, 3),      // 16
        s_cbranch_scc1(-11),     // 17: -> LH (7)
        s_add_u32_imm(5, 5, 20), // 18: C_after
        s_add_u32_imm(5, 5, 50), // 19: E
    ];
    words.extend(STORE_S5); // 20..24
    words.push(S_ENDPGM); // 24
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    assert!(
        plan.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(!plan.nodes.contains(&crate::cfg::Node::Merge(merge.node)));
    assert!(plan.loop_nodes[0].contains(&crate::cfg::Node::Merge(merge.node)));
    let module = emit_split("selection_merge_ladder_loop_step_only", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 1), 76),
        ((2, 0), 86),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

/// The `branches` demo's twelfth program (the words are duplicated in
/// `bin/branches.rs`): an outer ladder with `LadderStep::Loop(0)`
/// whose body contains a synthetic selection `X -> M_in` where `M_in`
/// is the entry of an inner ladder `L_inner` inside `loops[0]` (#370).
fn ladder_entry_and_loop_step_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(21),      // 3: -> E (25)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(18),      // 6: -> E (25)
        s_cmp_eq_imm(1, 0),      // 7: LH (LadderStep::Loop(0))
        s_cbranch_scc1(1),       // 8: -> H (10)
        s_branch(4),             // 9: -> M_in (14)
        s_cmp_eq_imm(4, 1),      // 10: H
        s_cbranch_scc1(1),       // 11: -> T (13)
        s_branch(1),             // 12: -> M_in (14)
        s_add_u32_imm(5, 5, 10), // 13: T
        s_add_u32_imm(5, 5, 1),  // 14: M_in (L_inner.entry)
        s_cmp_eq_imm(1, 2),      // 15
        s_cbranch_scc1(4),       // 16: -> Latch (21)
        s_add_u32_imm(5, 5, 20), // 17: S_in
        s_cmp_eq_imm(4, 0),      // 18
        s_cbranch_scc1(1),       // 19: -> Latch (21)
        s_add_u32_imm(5, 5, 40), // 20: Y_in
        s_add_u32_imm(4, 4, 1),  // 21: Latch
        s_cmp_lg_imm(4, 3),      // 22
        s_cbranch_scc1(-17),     // 23: -> LH (7)
        s_add_u32_imm(5, 5, 15), // 24: C_after
        s_add_u32_imm(5, 5, 50), // 25: E
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30
    words
}

#[test]
fn a_selection_merge_in_a_ladder_loop_before_an_inner_ladder_executes() {
    // #370 test 3 (both together): combines the `LadderStep::Loop(0)`
    // enclosure and `M_in` as an inner ladder entry inside `loops[0]`.
    let program = build(&ladder_entry_and_loop_step_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let m_in = at(56);
    assert_eq!(plan.ladders.len(), 2);
    assert!(plan.ladder_at[m_in].is_some());
    assert!(plan.in_ladder[m_in].is_none());
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.after, m_in);
    assert_eq!(
        plan.loop_nodes[0].last(),
        Some(&crate::cfg::Node::Block(at(96)))
    );
    let pos = |node: crate::cfg::Node| {
        plan.loop_nodes[0]
            .iter()
            .position(|&n| n == node)
            .expect("node in loop_nodes")
    };
    assert!(pos(crate::cfg::Node::Merge(merge.node)) < pos(crate::cfg::Node::Block(m_in)));
    let module = emit_split("selection_merge_ladder_entry_and_loop_step", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 2), 71),
        ((2, 1), 211),
        ((2, 0), 221),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn chained_selection_merges_in_a_ladder_loop_before_an_inner_ladder_execute() {
    // #370 test 4: chained #384 synthetic selection merges (`H2 -> X_inner
    // -> X_outer -> M_in`, with `H` owning `X_outer`) inside
    // `LadderStep::Loop(0)` AND in front of `L_inner.entry = M_in`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(26),      // 3: -> E (30)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(23),      // 6: -> E (30)
        s_cmp_eq_imm(1, 0),      // 7: LH
        s_cbranch_scc1(1),       // 8: -> H (10)
        s_branch(9),             // 9: -> M_in (19)
        s_cmp_eq_imm(4, 0),      // 10: H (outer selection_x)
        s_cbranch_scc1(2),       // 11: -> H2 (14)
        s_add_u32_imm(5, 5, 5),  // 12: B_out
        s_branch(5),             // 13: -> M_in (19)
        s_cmp_eq_imm(0, 2),      // 14: H2 (inner selection_x)
        s_cbranch_scc1(1),       // 15: -> T2 (17)
        s_branch(2),             // 16: -> M_in (19)
        s_add_u32_imm(5, 5, 10), // 17: T2
        s_branch(0),             // 18: -> M_in (19)
        s_add_u32_imm(5, 5, 1),  // 19: M_in (L_inner.entry)
        s_cmp_eq_imm(1, 2),      // 20
        s_cbranch_scc1(4),       // 21: -> Latch (26)
        s_add_u32_imm(5, 5, 20), // 22: S_in
        s_cmp_eq_imm(4, 0),      // 23
        s_cbranch_scc1(1),       // 24: -> Latch (26)
        s_add_u32_imm(5, 5, 40), // 25: Y_in
        s_add_u32_imm(4, 4, 1),  // 26: Latch
        s_cmp_lg_imm(4, 3),      // 27
        s_cbranch_scc1(-22),     // 28: -> LH (7)
        s_add_u32_imm(5, 5, 15), // 29: C_after
        s_add_u32_imm(5, 5, 50), // 30: E
    ];
    words.extend(STORE_S5); // 31..35
    words.push(S_ENDPGM); // 35
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let sels: Vec<_> = plan.merges.iter().filter(|m| m.selection_x).collect();
    assert_eq!(sels.len(), 2, "two chained selection_x merges");
    let module = emit_split(
        "selection_merge_ladder_entry_and_loop_step_chained",
        &program,
    );
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 2), 71),
        ((2, 1), 211),
        ((3, 0), 221),
        ((2, 0), 231),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_in_a_ladder_loop_with_entry_preheader_executes() {
    // #370 test 5: block 0 is a loop header (`entry_preheader == true`),
    // and inside that outer loop a ladder steps through inner loop `1`
    // containing a synthetic selection `X`. Exercises `skipped[merge.node]`
    // in `order_nodes` when `entry_preheader` shifts merge node ids.
    let mut words = vec![
        s_mov_imm(4, 0),         // 0: init (removed)
        s_mov_imm(5, 0),         // 1: init
        s_mov_imm(6, 0),         // 2: init
        s_branch(0),             // 3: -> H0 (4)
        s_add_u32_imm(5, 5, 1),  // 4: H0 (becomes block 0)
        s_branch(0),             // 5: -> P0 (6)
        s_cmp_eq_imm(0, 0),      // 6: P0 (L0.entry)
        s_cbranch_scc1(16),      // 7: -> C_outer (24)
        s_mov_imm(4, 0),         // 8: B1
        s_add_u32_imm(5, 5, 3),  // 9
        s_cmp_eq_imm(0, 1),      // 10
        s_cbranch_scc1(12),      // 11: -> C_outer (24)
        s_cmp_eq_imm(1, 0),      // 12: LH (LadderStep::Loop(1))
        s_cbranch_scc1(1),       // 13: -> H (15)
        s_branch(4),             // 14: -> M_in (19)
        s_cmp_eq_imm(4, 1),      // 15: H
        s_cbranch_scc1(1),       // 16: -> T (18)
        s_branch(1),             // 17: -> M_in (19)
        s_add_u32_imm(5, 5, 10), // 18: T
        s_add_u32_imm(5, 5, 1),  // 19: M_in
        s_add_u32_imm(4, 4, 1),  // 20
        s_cmp_lg_imm(4, 3),      // 21
        s_cbranch_scc1(-11),     // 22: -> LH (12)
        s_add_u32_imm(5, 5, 20), // 23: C_in
        s_add_u32_imm(6, 6, 1),  // 24: C_outer
        s_cmp_lg_imm(6, 2),      // 25
        s_cbranch_scc1(-23),     // 26: -> H0 (4)
    ];
    words.extend(STORE_S5); // 27..31
    words.push(S_ENDPGM); // 31
    let mut program = build(&words, false);
    let init = program.blocks.remove(0);
    let s4 = init.insts[0].writes[0].1;
    let s5 = init.insts[1].writes[0].1;
    let s6 = init.insts[2].writes[0].1;
    for block in &mut program.blocks {
        if let Some(at) = block.preds.iter().position(|&pred| pred == 0) {
            for phi in &mut block.phis {
                phi.args.remove(at);
            }
        }
        block.preds = block
            .preds
            .iter()
            .filter(|&&pred| pred != 0)
            .map(|&pred| pred - 1)
            .collect();
        block.exit = match block.exit {
            Exit::Jump(to) => Exit::Jump(to - 1),
            Exit::Branch { taken, not_taken } => Exit::Branch {
                taken: taken - 1,
                not_taken: not_taken - 1,
            },
            other => other,
        };
    }
    program.inputs.push((Reg::S(4), s4));
    program.inputs.push((Reg::S(5), s5));
    program.inputs.push((Reg::S(6), s6));
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.entry_preheader);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(!plan.nodes.contains(&crate::cfg::Node::Merge(merge.node)));
    let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("selection_merge_ladder_loop_entry_preheader", &module.words);
    const BASE: u64 = 0x1000_0000;
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 2u32),
        ((1, 0), 8),
        ((2, 1), 54),
        ((2, 0), 74),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32, 0, 0, 0, 0],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(
            env.memory.get(&BASE).copied(),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_inside_a_nested_loop_of_a_ladder_loop_executes() {
    // #370 test 6: `LadderStep::Loop(0)` contains an ordinary nested
    // loop `1` (`LH_d..M_in`), whose body contains synthetic selection `X`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(21),      // 3: -> E (25)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(18),      // 6: -> E (25)
        s_mov_imm(6, 0),         // 7: LH_c (LadderStep::Loop(0))
        s_branch(0),             // 8: -> LH_d (9)
        s_cmp_eq_imm(1, 0),      // 9: LH_d (ordinary nested loop)
        s_cbranch_scc1(1),       // 10: -> H (12)
        s_branch(4),             // 11: -> M_in (16)
        s_cmp_eq_imm(6, 1),      // 12: H
        s_cbranch_scc1(1),       // 13: -> T (15)
        s_branch(1),             // 14: -> M_in (16)
        s_add_u32_imm(5, 5, 10), // 15: T
        s_add_u32_imm(5, 5, 1),  // 16: M_in
        s_add_u32_imm(6, 6, 1),  // 17
        s_cmp_lg_imm(6, 2),      // 18
        s_cbranch_scc1(-11),     // 19: -> LH_d (9)
        s_add_u32_imm(4, 4, 1),  // 20: Latch_c
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-16),     // 22: -> LH_c (7)
        s_add_u32_imm(5, 5, 20), // 23: C_after
        s_branch(0),             // 24: -> E (25)
        s_add_u32_imm(5, 5, 50), // 25: E
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(plan.loop_nodes[0].contains(&crate::cfg::Node::Merge(merge.node)));
    let module = emit_split("selection_merge_ladder_loop_nested_loop", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 1), 77),
        ((2, 0), 97),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_with_an_arm_loop_before_a_ladder_entry_executes() {
    // #370 test 7: #368 arm loop (synthetic loop exiting straight to
    // M, chained into X) whose `after = M` is the entry of a top-level
    // ladder L.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(8),       // 3: -> M (12)
        s_cmp_eq_imm(1, 0),      // 4: H
        s_cbranch_scc1(2),       // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30), // 6: B
        s_branch(4),             // 7: -> M (12)
        s_add_u32_imm(5, 5, 2),  // 8: LH
        s_add_u32_imm(4, 4, 1),  // 9
        s_cmp_lg_imm(4, 3),      // 10
        s_cbranch_scc1(-4),      // 11: -> LH (8)
        s_add_u32_imm(5, 5, 15), // 12: M (L.entry)
        s_cmp_eq_imm(0, 1),      // 13
        s_cbranch_scc1(4),       // 14: -> Y (19)
        s_add_u32_imm(5, 5, 25), // 15: L1
        s_cmp_eq_imm(1, 1),      // 16
        s_cbranch_scc1(1),       // 17: -> Y (19)
        s_branch(2),             // 18: -> End (21)
        s_add_u32_imm(5, 5, 40), // 19: Y
        s_branch(0),             // 20: -> End (21)
    ];
    words.extend(STORE_S5); // 21..25
    words.push(S_ENDPGM); // 25
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.from_merges, [plan.loops[0].merge]);
    assert!(plan.ladder_at[merge.after].is_some());
    let module = emit_split("selection_merge_arm_loop_ladder_entry", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 40u32),
        ((0, 1), 80),
        ((1, 0), 61),
        ((1, 1), 85),
        ((2, 0), 46),
        ((2, 1), 110),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_nested_ladder_loop_step_with_inner_selection_merge_executes() {
    // #370 test 8: outer ladder steps through `Loop(0)` (`LH_c`), which
    // holds an inner ladder (`P_c -> B_c1 -> Loop(1)` -> `Latch_c`),
    // and `Loop(1)` (`LH_d..M_in`) holds synthetic selection `X`.
    // Exercises both the inner-ladder `Loop(1)` skip set in
    // `order_loop_nodes(0)` and the narrowed `in_loop_step` for `1`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(26),      // 3: -> E (30)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(23),      // 6: -> E (30)
        s_mov_imm(6, 0),         // 7: LH_c (Loop(0))
        s_branch(0),             // 8: -> P_c (9)
        s_cmp_eq_imm(1, 0),      // 9: P_c (inner ladder entry)
        s_cbranch_scc1(15),      // 10: -> Latch_c (26)
        s_add_u32_imm(5, 5, 5),  // 11: B_c1
        s_cmp_eq_imm(1, 1),      // 12
        s_cbranch_scc1(12),      // 13: -> Latch_c (26)
        s_cmp_eq_imm(0, 2),      // 14: LH_d (Loop(1))
        s_cbranch_scc1(1),       // 15: -> H (17)
        s_branch(4),             // 16: -> M_in (21)
        s_cmp_eq_imm(6, 1),      // 17: H
        s_cbranch_scc1(1),       // 18: -> T (20)
        s_branch(1),             // 19: -> M_in (21)
        s_add_u32_imm(5, 5, 10), // 20: T
        s_add_u32_imm(5, 5, 1),  // 21: M_in
        s_add_u32_imm(6, 6, 1),  // 22
        s_cmp_lg_imm(6, 2),      // 23
        s_cbranch_scc1(-11),     // 24: -> LH_d (14)
        s_add_u32_imm(5, 5, 20), // 25: D_after
        s_add_u32_imm(4, 4, 1),  // 26: Latch_c
        s_cmp_lg_imm(4, 2),      // 27
        s_cbranch_scc1(-22),     // 28: -> LH_c (7)
        s_add_u32_imm(5, 5, 40), // 29: C_after
        s_add_u32_imm(5, 5, 50), // 30: E
    ];
    words.extend(STORE_S5); // 31..35
    words.push(S_ENDPGM); // 35
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 2);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(!plan.nodes.contains(&crate::cfg::Node::Merge(merge.node)));
    assert!(
        !plan.loop_nodes[0].contains(&crate::cfg::Node::Merge(merge.node)),
        "skipped in outer loop_nodes(0)"
    );
    assert!(
        plan.loop_nodes[1].contains(&crate::cfg::Node::Merge(merge.node)),
        "emitted in inner loop_nodes(1)"
    );
    let module = emit_split("selection_merge_nested_ladder_loop_step", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 0), 93),
        ((2, 1), 103),
        ((3, 2), 147),
        ((2, 2), 167),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_synthetic_loop_inside_a_ladder_loop_step_executes() {
    // #389 Part 1: a synthetic inner loop (`LH_d`, whose merge `M_in` is
    // bypassed from `LH_c`) wholly inside `LadderStep::Loop(0)` executes
    // across all four paths (skip ladder, B1 exit, LH_c skipping LH_d,
    // LH_c running LH_d 2 iterations).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(15),      // 3: -> E (19)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(12),      // 6: -> E (19)
        s_mov_imm(6, 0),         // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(4),       // 9: -> M_in (14)
        s_add_u32_imm(5, 5, 1),  // 10: LH_d (synthetic inner loop)
        s_add_u32_imm(6, 6, 1),  // 11
        s_cmp_lg_imm(6, 2),      // 12
        s_cbranch_scc1(-4),      // 13: -> LH_d (10); fallthrough to M_in (14)
        s_add_u32_imm(4, 4, 1),  // 14: M_in (Latch_c)
        s_cmp_lg_imm(4, 2),      // 15
        s_cbranch_scc1(-10),     // 16: -> LH_c (7)
        s_add_u32_imm(5, 5, 20), // 17: C_after
        s_branch(0),             // 18: -> E (19)
        s_add_u32_imm(5, 5, 50), // 19: E
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("synthetic_loop_inside_ladder_loop_step", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "skip ladder");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(53), "B1 exit");
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(73),
        "LH_c skipping LH_d"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(77),
        "LH_c running LH_d 2 iterations per outer pass"
    );
}

#[test]
fn a_nested_multi_exit_loop_inside_a_ladder_loop_step_with_carried_value_executes() {
    // #389 Part 1 + Part 2a: a nested multi-exit synthetic loop (`LH_d`)
    // inside `LadderStep::Loop(0)` defines `s8` in its non-header body
    // (`LH_d_body`), used in `C_after` and in `E`'s phi. `multi_merge_block`
    // remaps `s8` to `carried_phi_id`, and `emit_ladder` reads `self.slots`
    // for the `swapped` phi at `h_labels` so SSA dominance holds.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(8, 5),         // 2
        s_cmp_eq_imm(0, 0),      // 3: entry
        s_cbranch_scc1(21),      // 4: -> E (26)
        s_mov_imm(5, 3),         // 5: B1
        s_cmp_eq_imm(0, 1),      // 6
        s_cbranch_scc1(18),      // 7: -> E (26)
        s_mov_imm(6, 0),         // 8: LH_c
        s_add_u32_imm(5, 5, 1),  // 9: LH_d_hdr
        s_branch(0),             // 10: -> LH_d_body (11)
        s_add_u32_imm(8, 4, 10), // 11: LH_d_body (s8 = s4 + 10)
        s_cmp_eq_imm(1, 0),      // 12
        s_cbranch_scc1(5),       // 13: -> D_arm (19)
        s_add_u32_imm(6, 6, 1),  // 14: LH_d_latch
        s_cmp_lg_imm(6, 2),      // 15
        s_cbranch_scc1(-8),      // 16: -> LH_d_hdr (9)
        s_add_u32_imm(5, 5, 20), // 17: J_d
        s_branch(2),             // 18: -> M_in (21)
        s_add_u32_imm(5, 5, 7),  // 19: D_arm
        s_branch(0),             // 20: -> M_in (21)
        s_add_u32_imm(4, 4, 1),  // 21: M_in
        s_cmp_lg_imm(4, 2),      // 22
        s_cbranch_scc1(-16),     // 23: -> LH_c (8)
        0x8005_0805,             // 24: C_after: s_add_u32 s5, s5, s8
        s_branch(0),             // 25: -> E (26)
        0x8005_0805,             // 26: E: s_add_u32 s5, s5, s8
    ];
    words.extend(STORE_S5); // 27..30
    words.push(S_ENDPGM); // 31
    let program = build(&words, false);
    let module = emit_split("part1_nested_multi_exit_carried_in_ladder_step", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(5), "skip ladder");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(8), "B1 exit");
    assert_eq!(run_cfg_shader(&module, 2, 0), Some(41), "LH_d D_arm");
    assert_eq!(run_cfg_shader(&module, 2, 1), Some(69), "LH_d J_d");
}

#[test]
fn a_nested_synthetic_loop_inside_a_ladder_loop_step_exiting_to_outer_merge_executes() {
    // #389 Part 1: nested synthetic loops exiting directly to `lp_c.merge`
    // (`C_after`), testing `next == lp_c.merge` (single-exit) and `push_succ`
    // `retarget` before `orig == lp_c.merge` (multi-exit `dispatch_x`).
    let mut single_words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(17),      // 3: -> E (21)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(14),      // 6: -> E (21)
        s_add_u32_imm(5, 5, 1),  // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(4),       // 9: -> Pre_d (14)
        s_add_u32_imm(4, 4, 1),  // 10: Latch_c
        s_cmp_lg_imm(4, 2),      // 11
        s_cbranch_scc1(-6),      // 12: -> LH_c (7)
        s_branch(6),             // 13: -> C_after (20)
        s_mov_imm(6, 0),         // 14: Pre_d
        s_add_u32_imm(5, 5, 2),  // 15: LH_d
        s_add_u32_imm(6, 6, 1),  // 16
        s_cmp_lg_imm(6, 2),      // 17
        s_cbranch_scc1(-4),      // 18: -> LH_d (15)
        s_branch(0),             // 19: -> C_after (20)
        s_add_u32_imm(5, 5, 20), // 20: C_after (lp_c.merge)
        s_add_u32_imm(5, 5, 50), // 21: E
    ];
    single_words.extend(STORE_S5);
    single_words.push(S_ENDPGM);
    let single_prog = build(&single_words, false);
    let single_mod = emit_split("part1_nested_single_exit_to_outer_merge", &single_prog);
    assert_eq!(run_cfg_shader(&single_mod, 0, 0), Some(50));
    assert_eq!(run_cfg_shader(&single_mod, 1, 0), Some(53));
    assert_eq!(run_cfg_shader(&single_mod, 2, 1), Some(75));
    assert_eq!(run_cfg_shader(&single_mod, 2, 0), Some(78));

    let mut multi_words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(21),      // 3: -> E (25)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(18),      // 6: -> E (25)
        s_add_u32_imm(5, 5, 1),  // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(4),       // 9: -> Pre_d (14)
        s_add_u32_imm(4, 4, 1),  // 10: Latch_c
        s_cmp_lg_imm(4, 2),      // 11
        s_cbranch_scc1(-6),      // 12: -> LH_c (7)
        s_branch(10),            // 13: -> C_after (24)
        s_mov_imm(6, 0),         // 14: Pre_d
        s_add_u32_imm(5, 5, 2),  // 15: LH_d
        s_cmp_eq_imm(0, 2),      // 16
        s_cbranch_scc1(4),       // 17: -> D_arm (22)
        s_add_u32_imm(6, 6, 1),  // 18: LH_d_latch
        s_cmp_lg_imm(6, 2),      // 19
        s_cbranch_scc1(-6),      // 20: -> LH_d (15)
        s_branch(2),             // 21: -> C_after (24)
        s_add_u32_imm(5, 5, 7),  // 22: D_arm
        s_branch(0),             // 23: -> C_after (24)
        s_add_u32_imm(5, 5, 20), // 24: C_after (lp_c.merge)
        s_add_u32_imm(5, 5, 50), // 25: E
    ];
    multi_words.extend(STORE_S5);
    multi_words.push(S_ENDPGM);
    let multi_prog = build(&multi_words, false);
    let multi_mod = emit_split("part1_nested_multi_exit_to_outer_merge", &multi_prog);
    assert_eq!(run_cfg_shader(&multi_mod, 0, 0), Some(50));
    assert_eq!(run_cfg_shader(&multi_mod, 1, 0), Some(53));
    assert_eq!(run_cfg_shader(&multi_mod, 3, 1), Some(75));
    assert_eq!(run_cfg_shader(&multi_mod, 2, 0), Some(83));
    assert_eq!(run_cfg_shader(&multi_mod, 3, 0), Some(78));
}

#[test]
fn a_nested_synthetic_loop_escaping_a_ladder_loop_step_stays_refused_by_name() {
    // Adversarial refusal (#389 Part 1): a nested synthetic loop inside
    // `LadderStep::Loop(0)` that escapes to `E` outside `lp_c.body U {lp_c.merge}`
    // (requiring exits to both `Latch_c` and `E`) stays refused.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(18),      // 3: -> E (22)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(15),      // 6: -> E (22)
        s_mov_imm(6, 0),         // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(7),       // 9: -> Latch_c (17)
        s_add_u32_imm(5, 5, 1),  // 10: LH_d
        s_cmp_eq_imm(1, 2),      // 11
        s_cbranch_scc1(9),       // 12: -> E (22) (escapes lp_c!)
        s_add_u32_imm(6, 6, 1),  // 13: LH_d_latch
        s_cmp_lg_imm(6, 2),      // 14
        s_cbranch_scc1(-6),      // 15: -> LH_d (10)
        s_branch(0),             // 16: -> Latch_c (17)
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_lg_imm(4, 2),      // 18
        s_cbranch_scc1(-12),     // 19: -> LH_c (7)
        s_add_u32_imm(5, 5, 20), // 20: C_after
        s_branch(0),             // 21: -> E (22)
        s_add_u32_imm(5, 5, 50), // 22: E
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_synthetic_ladder_loop_step_is_refused_as_not_dominated() {
    // Defensive invariant (#389 Part 1): `build_region` skips synthetic child
    // loops (`allocate_selection_merge` handles them), so `check_ladder_loop_steps`
    // (`cfg.rs:3400-3413`, called at `cfg.rs:2172`) and `order_loop_nodes` refuse a synthetic `LadderStep::Loop(c)`
    // as `"loop exit not dominated by its header"`.
    let words = [
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(7),       // 3: -> T (11)
        s_cmp_eq_imm(1, 0),      // 4: B1
        s_cbranch_scc1(5),       // 5: -> T (11)
        s_add_u32_imm(4, 4, 1),  // 6: H_c (ordinary loop 0)
        s_cmp_lg_imm(4, 2),      // 7
        s_cbranch_scc1(-3),      // 8: -> H_c (6)
        s_add_u32_imm(5, 5, 10), // 9: M_c
        s_branch(2),             // 10: -> M (13)
        s_add_u32_imm(5, 5, 20), // 11: T
        s_branch(0),             // 12: -> M (13)
        S_ENDPGM,                // 13: M
    ];
    let program = build(&words, false);
    let mut plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    plan.loops[0].synthetic = true;
    match crate::cfg::check_ladder_loop_steps(&plan, &program.blocks, &plan.ladders[0]) {
        Err(ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }) => {}
        other => panic!("expected synthetic ladder loop refusal, got {other:?}"),
    }
    match crate::cfg::order_loop_nodes(&plan, &program.blocks, 0) {
        Err(ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }) => {}
        other => panic!("expected order_loop_nodes synthetic refusal, got {other:?}"),
    }
}

#[test]
fn a_single_exit_nested_synthetic_loop_escaping_ladder_step_is_refused_as_not_dominated() {
    // Defensive invariant (#389 Part 1): in any reducible CFG a single-exit loop
    // inside `lp_c.body` must exit inside `lp_c.body` to reach `lp_c.latch`,
    // and multi-exit escaping subloops are caught earlier by `loop exit dispatch does not nest`;
    // `check_ladder_loop_steps` (`cfg.rs:3400-3439`) guards the containment invariant directly.
    let words = [
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_cmp_eq_imm(0, 0),      // 3: entry
        s_cbranch_scc1(13),      // 4: -> T (18)
        s_cmp_eq_imm(1, 0),      // 5: B1
        s_cbranch_scc1(11),      // 6: -> T (18)
        s_cmp_eq_imm(0, 1),      // 7: H_c (ordinary loop 0)
        s_cbranch_scc1(5),       // 8: -> Latch_c (14)
        s_add_u32_imm(6, 6, 1),  // 9: H_other (nested loop 1)
        s_cmp_lg_imm(6, 2),      // 10
        s_cbranch_scc1(-3),      // 11: -> H_other (9)
        s_add_u32_imm(5, 5, 1),  // 12: M_other
        s_branch(0),             // 13: -> Latch_c (14)
        s_add_u32_imm(4, 4, 1),  // 14: Latch_c
        s_cmp_lg_imm(4, 2),      // 15
        s_cbranch_scc1(-9),      // 16: -> H_c (7)
        s_branch(2),             // 17: -> M (20) (M_c)
        s_add_u32_imm(5, 5, 20), // 18: T
        s_branch(0),             // 19: -> M (20)
        S_ENDPGM,                // 20: M
    ];
    let program = build(&words, false);
    let mut plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let outer = plan
        .ladders[0]
        .steps
        .iter()
        .find_map(|s| match *s {
            crate::cfg::LadderStep::Loop(c) => Some(c),
            _ => None,
        })
        .expect("outer ladder loop");
    let inner = (0..plan.loops.len())
        .find(|&d| d != outer && plan.loops[outer].body[plan.loops[d].header])
        .expect("inner loop");
    let escaping_block = program.blocks.len() - 1;
    let fake_merge = plan.label_count();
    plan.loops[inner].synthetic = true;
    plan.loops[inner].merge = fake_merge;
    plan.loops[inner].after = escaping_block;
    plan.loops[inner].successors = vec![escaping_block];
    plan.merges.push(crate::cfg::MergeBlock {
        which: inner,
        node: fake_merge,
        after: escaping_block,
        next: crate::cfg::Target::Block(escaping_block),
        from_blocks: Vec::new(),
        from_merges: Vec::new(),
        successors: Vec::new(),
        edges: Vec::new(),
        join: None,
        dispatch_targets: Vec::new(),
        dispatch_merge: None,
        dispatch_x: false,
        to_return: false,
        to_unreachable: false,
        from_dispatch: false,
        carried: Vec::new(),
        selection_x: false,
        selection_header: None,
        selection_region: Vec::new(),
    });
    match crate::cfg::check_ladder_loop_steps(&plan, &program.blocks, &plan.ladders[0]) {
        Err(ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }) => {}
        other => panic!("expected escaping nested synthetic refusal, got {other:?}"),
    }
}

#[test]
fn a_loop_body_value_used_at_join_and_post_join_across_iterations_executes() {
    // #389 Part 2a: multi-exit loop defining `s8` in `lp.body` (`def != lp.header`)
    // used directly in `J.insts` and in `PostJ.insts`, across both exits and
    // loop iteration counts 1..=3.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_add_u32_imm(4, 4, 1),  // 2: H
        s_branch(0),             // 3: -> Body (4)
        s_add_u32_imm(8, 4, 10), // 4: Body (s8 = s4 + 10)
        s_cmp_eq_imm(1, 0),      // 5
        s_cbranch_scc1(4),       // 6: -> A (11)
        0xBF0A_0004,             // 7: Latch: s_cmp_lt_u32 s4, s0
        s_cbranch_scc1(-7),      // 8: -> H (2)
        s_add_u32_imm(5, 5, 20), // 9: B
        s_branch(2),             // 10: -> J (13)
        s_add_u32_imm(5, 5, 50), // 11: A
        s_branch(0),             // 12: -> J (13)
        0x8005_0805,             // 13: J: s_add_u32 s5, s5, s8
        s_branch(0),             // 14: -> PostJ (15)
        0x8005_0805,             // 15: PostJ: s_add_u32 s5, s5, s8
    ];
    words.extend(STORE_S5); // 16..19
    words.push(S_ENDPGM); // 20
    let program = build(&words, false);
    let module = emit_split("part2a_body_val_join_and_post_join", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(72), "1 iter, exit A");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(42), "1 iter, exit B");
    assert_eq!(run_cfg_shader(&module, 2, 1), Some(44), "2 iters, exit B");
    assert_eq!(run_cfg_shader(&module, 3, 1), Some(46), "3 iters, exit B");
}

#[test]
fn a_loop_body_phi_use_with_dead_phi_register_reuse_on_other_arm_executes() {
    // #389 Part 2a: `v3` defined in `lp.body` (only when entering body; `H` has a
    // dead phi in `v3` from the implicit old-destination read!) is used in a
    // post-join phi (`DJ`). On the other exit arm (`H -> E1`), `value_at_end`
    // sees the dead phi while `!dominates(def, H)` lets `multi_merge_block` emit `undef`.
    let words = [
        s_mov_imm(4, 0),        // 0
        s_cmp_eq_imm(1, 0),     // 1: H
        s_cbranch_scc1(11),     // 2: -> E1 (14)
        0x7E06_0286,            // 3: Body: v_mov_b32 v3, 6
        s_add_u32_imm(4, 4, 1), // 4
        s_cmp_lg_imm(4, 3),     // 5
        s_cbranch_scc1(-6),     // 6: -> H (1)
        s_cmp_eq_imm(0, 0),     // 7: D1
        s_cbranch_scc1(1),      // 8: -> DA (10)
        s_branch(5),            // 9: DB -> DJ (15)
        0x7E06_02B2,            // 10: DA: v_mov_b32 v3, 50
        s_branch(3),            // 11: -> DJ (15)
        S_ENDPGM,               // 12 (unreachable pad)
        S_ENDPGM,               // 13 (unreachable pad)
        S_ENDPGM,               // 14: E1
        0x7E00_0303,            // 15: DJ: v_mov_b32 v0, v3
        0x7E02_0280,            // 16: v_mov_b32 v1, 0
        0xDC70_8000,            // 17: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 18
        S_ENDPGM,               // 19
    ];
    let program = build(&words, false);
    let module = emit_split("part2a_dead_phi_register_reuse_off_edge", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), None, "early exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(50), "DA overwrite");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "DB carried body v3");
}

#[test]
fn an_arm_region_value_used_directly_in_join_insts_stays_refused_by_name() {
    // Adversarial refusal (#389 Part 2a): a value defined in arm `A`
    // (`region_any`) used directly in `J.insts` (while arm `B` has a terminal
    // sub-branch) stays refused as "loop exit dispatch does not nest".
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(7),      // 3: -> A (11)
        s_add_u32_imm(4, 4, 1), // 4: B_loop
        s_cmp_lg_imm(4, 3),     // 5
        s_cbranch_scc1(-5),     // 6: -> H (2)
        s_cmp_eq_imm(0, 0),     // 7: B
        s_cbranch_scc1(1),      // 8: -> B_end (10)
        s_branch(3),            // 9: -> J (13)
        S_ENDPGM,               // 10: B_end
        s_mov_imm(5, 7),        // 11: A
        s_branch(0),            // 12: -> J (13)
    ];
    words.extend(STORE_S5); // 13..16: J
    words.push(S_ENDPGM); // 17
    let mut program = build(&words, false);
    let a_idx = program
        .blocks
        .iter()
        .position(|b| b.offset == 11 * 4)
        .expect("block A");
    let j_idx = program
        .blocks
        .iter()
        .position(|b| b.offset == 13 * 4)
        .expect("block J");
    let val_a = program.blocks[a_idx].insts[0].writes[0].1;
    program.blocks[j_idx].phis.clear();
    program.blocks[j_idx].insts[0].reads = vec![(Reg::S(5), val_a)];
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_single_target_ladder_exiting_to_dispatch_successor_with_carried_value_executes() {
    // #389 Part 2b: a single-target ladder inside a multi-exit loop `lp`,
    // containing a `LadderStep::Loop(c)` step (`step_L`) that defines `s7`
    // in its body, exiting to `S0` while `H` and `Latch` exit to `S1`.
    // `step_defined_live_after(..., Some(mid))` lifts `s7`, and `S0` / `J`
    // consume both `S0.phis` (`s5`) and `merge.carried` (`s7`).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(7, 0),         // 2
        s_add_u32_imm(4, 4, 1),  // 3: H
        s_cmp_eq_imm(1, 0),      // 4
        s_cbranch_scc1(18),      // 5: -> S1 (24)
        s_cmp_eq_imm(0, 0),      // 6: b0 (ladder entry)
        s_cbranch_scc1(1),       // 7: -> step_A (9)
        s_branch(4),             // 8: -> step_L (13)
        s_add_u32_imm(5, 5, 5),  // 9: step_A
        s_cmp_eq_imm(1, 1),      // 10
        s_cbranch_scc1(1),       // 11: -> step_L (13)
        s_branch(8),             // 12: -> Latch (21)
        s_mov_imm(6, 0),         // 13: step_L preheader
        s_add_u32_imm(7, 4, 30), // 14: step_L_hdr (s7 = s4 + 30)
        s_add_u32_imm(6, 6, 1),  // 15
        s_cmp_lg_imm(6, 2),      // 16
        s_cbranch_scc1(-4),      // 17: -> step_L_hdr (14)
        s_cmp_eq_imm(1, 1),      // 18: step_L_merge (reaches S0 or Latch so step_L is in lp.body)
        s_cbranch_scc1(6),       // 19: -> S0 (26)
        s_branch(0),             // 20: -> Latch (21)
        s_add_u32_imm(5, 5, 1),  // 21: Latch
        s_cmp_lg_imm(4, 2),      // 22
        s_cbranch_scc1(-21),     // 23: -> H (3) -> fallthrough S1 (24)
        s_add_u32_imm(5, 5, 50), // 24: S1
        s_branch(3),             // 25: -> J (29)
        s_branch(0),             // 26: S0 -> J_s0 (27)
        0x8005_0705,             // 27: J_s0: s_add_u32 s5, s5, s7
        s_branch(0),             // 28: -> J (29)
        s_add_u32_imm(5, 5, 0),  // 29: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2b_single_target_ladder_loop_step_carried", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "H -> S1");
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(36),
        "step_A -> step_L -> S0"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(31),
        "b0 -> step_L -> S0"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 2),
        Some(62),
        "2 iters -> Latch -> S1"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(52),
        "b0 -> step_L -> Latch (2 iters) -> S1"
    );
}

#[test]
fn a_multi_target_ladder_with_continue_and_carried_value_executes() {
    // #389 Part 2b: a multi-target ladder inside a multi-exit loop targeting
    // BOTH `S0` and `S1` plus `Target::Continue(lp)`, exercising the `sel_acc`
    // phi, `S0`/`S1` successor phis, and ladder-step-defined `merge.carried`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(8, 0),         // 2
        s_add_u32_imm(4, 4, 1),  // 3: H
        s_branch(0),             // 4: -> b0 (5)
        s_cmp_eq_imm(0, 0),      // 5: b0
        s_cbranch_scc1(1),       // 6: -> step_A (8)
        s_branch(4),             // 7: -> step_B (12)
        s_add_u32_imm(5, 5, 10), // 8: step_A
        s_cmp_eq_imm(1, 0),      // 9
        s_cbranch_scc1(9),       // 10: -> S0 (20)
        s_branch(0),             // 11: -> step_B (12)
        s_add_u32_imm(8, 4, 20), // 12: step_B (s8 = s4 + 20)
        s_cmp_eq_imm(1, 1),      // 13
        s_cbranch_scc1(3),       // 14: -> S1 (18)
        s_add_u32_imm(5, 5, 1),  // 15: Latch
        s_cmp_lg_imm(4, 2),      // 16
        s_cbranch_scc1(-15),     // 17: -> H (3) -> fallthrough S1 (18)
        0x8005_0805,             // 18: S1: s_add_u32 s5, s5, s8
        s_branch(2),             // 19: -> J (22)
        s_add_u32_imm(5, 5, 50), // 20: S0
        s_branch(0),             // 21: -> J (22)
    ];
    words.extend(STORE_S5); // 22..25: J
    words.push(S_ENDPGM); // 26
    let program = build(&words, false);
    let module = emit_split("part2b_multi_target_ladder_continue_carried", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60), "step_A -> S0");
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(31),
        "step_A -> step_B -> S1"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(21),
        "b0 -> step_B -> S1"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(24),
        "2 iters -> Latch -> S1"
    );
}

#[test]
fn two_separate_ladders_inside_one_multi_exit_loop_execute() {
    // #389 Part 2b: two separate ladders inside the same multi-exit loop
    // both exiting to `mid` (two `MultiPred::Ladder` entries in `multi_merge_block`).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_add_u32_imm(4, 4, 1),  // 2: H
        s_cmp_eq_imm(0, 0),      // 3
        s_cbranch_scc1(1),       // 4: -> L1_b0 (6)
        s_branch(8),             // 5: -> L2_b0 (14)
        s_cmp_eq_imm(4, 1),      // 6: L1_b0: s4 == 1 -> L1_A, else L1_B
        s_cbranch_scc1(1),       // 7: -> L1_A (9)
        s_branch(3),             // 8: -> L1_B (12)
        s_add_u32_imm(5, 5, 10), // 9: L1_A
        s_cmp_eq_imm(1, 0),      // 10
        s_cbranch_scc1(13),      // 11: -> S0 (25)
        s_add_u32_imm(5, 5, 20), // 12: L1_B
        s_branch(11),            // 13: -> S0 (25)
        s_cmp_eq_imm(1, 0),      // 14: L2_b0
        s_cbranch_scc1(1),       // 15: -> L2_A (17)
        s_branch(3),             // 16: -> L2_B (20)
        s_add_u32_imm(5, 5, 30), // 17: L2_A
        s_cmp_eq_imm(0, 1),      // 18
        s_cbranch_scc1(3),       // 19: -> S1 (23)
        s_add_u32_imm(5, 5, 40), // 20: L2_B
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-21),     // 22: -> H (2) -> fallthrough S1 (23)
        s_add_u32_imm(5, 5, 60), // 23: S1
        s_branch(2),             // 24: -> J (27)
        s_add_u32_imm(5, 5, 50), // 25: S0
        s_branch(0),             // 26: -> J (27)
    ];
    words.extend(STORE_S5); // 27..30: J
    words.push(S_ENDPGM); // 31
    let program = build(&words, false);
    // Structure invariant: verify both inner branches form ladders (not
    // flattened or bypassed) before checking execution values.
    assert_eq!(
        crate::cfg::plan(&program)
            .expect("structured")
            .ladders
            .len(),
        2
    );
    let module = emit_split("part2b_two_ladders_to_dispatch", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60), "L1_A -> S0");
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(80),
        "L1_A -> L1_B -> S0"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(90), "L2_A -> S1");
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(200),
        "L2_A -> L2_B (2 iters) -> S1"
    );
}

#[test]
fn a_multi_exit_dispatch_arm_escaping_join_via_ladder_stays_refused_by_name() {
    // Adversarial refusal (#389 Part 2b): a multi-exit loop whose successor arm
    // contains a ladder exiting past `join` stays refused as "loop exit dispatch does not nest".
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: pre
        s_cbranch_scc1(13),      // 3: -> Z (17)
        s_add_u32_imm(4, 4, 1),  // 4: H
        s_cmp_eq_imm(1, 0),      // 5
        s_cbranch_scc1(4),       // 6: -> A (11)
        s_cmp_lg_imm(4, 2),      // 7
        s_cbranch_scc1(-5),      // 8: -> H (4)
        s_branch(9),             // 9: -> J (19)
        S_ENDPGM,                // 10: pad
        s_cmp_eq_imm(1, 1),      // 11: A
        s_cbranch_scc1(1),       // 12: -> B (14)
        s_branch(3),             // 13: -> Z (17)
        s_add_u32_imm(5, 5, 10), // 14: B
        s_branch(1),             // 15: -> Z (17)
        S_ENDPGM,                // 16: pad
        s_add_u32_imm(5, 5, 20), // 17: Z
        s_branch(0),             // 18: -> J (19)
        S_ENDPGM,                // 19: J
    ];
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn two_sibling_multi_exit_loops_sharing_a_join_with_phis_execute() {
    // #389 Part 2c: two sibling multi-exit loops (`if (s0 == 0) L1 else L2`)
    // sharing join `J`, with `J`'s `s5` phi receiving distinct values from all
    // 4 arms (`L1.A`, `L1.B`, `L2.A`, `L2.B`).
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc0(11),       // 3: -> L2_H (15)
        s_add_u32_imm(4, 4, 1),   // 4: L1_H
        s_cmp_eq_imm(1, 0),       // 5
        s_cbranch_scc1(4),        // 6: -> L1_A (11)
        s_add_u32_imm(5, 5, 2),   // 7: L1_latch
        s_cmp_lg_imm(4, 2),       // 8
        s_cbranch_scc1(-6),       // 9: -> L1_H (4)
        s_branch(2),              // 10: -> L1_B (13)
        s_add_u32_imm(5, 5, 10),  // 11: L1_A
        s_branch(13),             // 12: -> J (26)
        s_add_u32_imm(5, 5, 20),  // 13: L1_B
        s_branch(11),             // 14: -> J (26)
        s_add_u32_imm(4, 4, 1),   // 15: L2_H
        s_cmp_eq_imm(1, 0),       // 16
        s_cbranch_scc1(4),        // 17: -> L2_A (22)
        s_add_u32_imm(5, 5, 3),   // 18: L2_latch
        s_cmp_lg_imm(4, 2),       // 19
        s_cbranch_scc1(-6),       // 20: -> L2_H (15)
        s_branch(2),              // 21: -> L2_B (24)
        s_add_u32_imm(5, 5, 30),  // 22: L2_A
        s_branch(2),              // 23: -> J (26)
        s_add_u32_imm(5, 5, 40),  // 24: L2_B
        s_branch(0),              // 25: -> J (26)
        s_add_u32_imm(5, 5, 50),  // 26: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2c_two_sibling_dispatches_shared_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60), "L1.A");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(74), "L1.B");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(80), "L2.A");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(96), "L2.B");
}

#[test]
fn nested_chained_dispatches_sharing_a_join_execute() {
    // #389 Part 2c: nested multi-exit dispatches sharing join `J`:
    // `L1` exits to `[L2.header, J]` and `L2` exits to `[A2, J]`.
    // Tests all 3 paths (`L1 -> J`, `L1 -> L2 -> J`, `L1 -> L2 -> A2 -> J`)
    // with `s5` phis in `J` (`X2 -> X1 -> J`).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_cmp_eq_imm(0, 0),      // 3: L1_H
        s_cbranch_scc1(15),      // 4: -> J (20) (with s5 = 0 -> J adds 50 -> 50)
        s_add_u32_imm(5, 5, 2),  // 5: L1_body
        s_add_u32_imm(4, 4, 1),  // 6
        s_cmp_lg_imm(4, 2),      // 7
        s_cbranch_scc1(-6),      // 8: -> L1_H (3)
        s_cmp_eq_imm(1, 0),      // 9: L2_H
        s_cbranch_scc1(7),       // 10: -> A2 (18)
        s_add_u32_imm(5, 5, 3),  // 11: L2_body
        s_add_u32_imm(6, 6, 1),  // 12
        s_cmp_lg_imm(6, 2),      // 13
        s_cbranch_scc1(-6),      // 14: -> L2_H (9)
        s_branch(4),             // 15: -> J (20)
        S_ENDPGM,                // 16: pad
        S_ENDPGM,                // 17: pad
        s_add_u32_imm(5, 5, 30), // 18: A2
        s_branch(0),             // 19: -> J (20)
        s_add_u32_imm(5, 5, 50), // 20: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2c_nested_chained_dispatches_shared_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "L1 -> J");
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(84),
        "L1 -> L2 -> A2 -> J"
    );
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(60), "L1 -> L2 -> J");
}

#[test]
fn selection_wrapped_dispatch_with_nested_inner_dispatch_executes() {
    // #389 Part 2c: `X2 -> X1 -> S_outer -> M`, where `S_outer` wraps `L1`
    // (`join == Some(M)`, `from_dispatch == true`), and `L1`'s arm contains
    // `L2` (`join == Some(M)`, `from_dispatch == true`).
    // entry: `s0 == 0 -> M`; else `H_sel`: `s1 == 0 -> B_sel`, else `L1_H`.
    // L1_H: `s0 == 1 -> L2_H`, else `L1_body` (2 iters -> M).
    // L2_H: `s1 == 1 -> A2` (`s5 += 7 -> M`), else `L2_body` (2 iters -> M).
    let words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_mov_imm(6, 0),          // 2
        s_cmp_eq_imm(0, 0),       // 3: entry
        s_cbranch_scc1(21),       // 4: -> M (26)
        s_cmp_eq_imm(1, 0),       // 5: H_sel
        s_cbranch_scc0(2),        // 6: -> L1_H (9)
        s_add_u32_imm(5, 5, 30),  // 7: B_sel
        s_branch(17),             // 8: -> M (26)
        s_cmp_eq_imm(0, 1),       // 9: L1_H
        s_cbranch_scc1(6),        // 10: -> L2_H (17)
        s_add_u32_imm(5, 5, 2),   // 11: L1_body
        s_add_u32_imm(4, 4, 1),   // 12
        s_cmp_lg_imm(4, 2),       // 13
        s_cbranch_scc1(-6),       // 14: -> L1_H (9)
        s_branch(10),             // 15: -> M (26)
        S_ENDPGM,                 // 16: pad
        s_cmp_eq_imm(1, 1),       // 17: L2_H
        s_cbranch_scc1(5),        // 18: -> A2 (24)
        s_add_u32_imm(5, 5, 5),   // 19: L2_body
        s_add_u32_imm(6, 6, 1),   // 20
        s_cmp_lg_imm(6, 2),       // 21
        s_cbranch_scc1(-6),       // 22: -> L2_H (17)
        s_branch(2),              // 23: -> M (26)
        s_add_u32_imm(5, 5, 7),   // 24: A2
        s_branch(0),              // 25: -> M (26)
        s_add_u32_imm(5, 5, 50),  // 26: M
    ];
    let mut words = words;
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2c_x2_x1_selection_x_chain", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "entry -> M");
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(80),
        "H_sel -> B_sel -> M"
    );
    assert_eq!(run_cfg_shader(&module, 2, 1), Some(54), "L1 latch -> M");
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(57),
        "L1 -> L2 -> A2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(60),
        "L1 -> L2 latch -> M"
    );
}

#[test]
fn a_sibling_ladder_and_multi_exit_dispatch_sharing_a_join_execute() {
    // #389 Part 2c: narrowed sibling-ladder check: inside an ordinary outer
    // loop `Outer` (`Outer.merge = J`), one arm of `Outer` runs a ladder
    // exiting to `Target::Block(J)` and `Target::Continue(Outer)`, while the
    // sibling arm runs a multi-exit loop `L1` whose `join` is also `J`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_add_u32_imm(6, 6, 1),  // 3: Outer_H
        s_cmp_eq_imm(0, 0),      // 4
        s_cbranch_scc0(11),      // 5: -> L1_H (17)
        s_cmp_eq_imm(1, 0),      // 6: ladder_b0
        s_cbranch_scc1(4),       // 7: -> L_B (12)
        s_add_u32_imm(5, 5, 10), // 8: L_A
        s_cmp_eq_imm(1, 1),      // 9
        s_cbranch_scc1(16),      // 10: -> J (27)
        s_branch(0),             // 11: -> L_B (12)
        s_add_u32_imm(5, 5, 20), // 12: L_B
        s_cmp_lg_imm(6, 2),      // 13: Outer_latch
        s_cbranch_scc1(-12),     // 14: -> Outer_H (3)
        s_branch(11),            // 15: -> J (27)
        S_ENDPGM,                // 16: pad
        s_add_u32_imm(4, 4, 1),  // 17: L1_H
        s_cmp_eq_imm(1, 0),      // 18
        s_cbranch_scc1(4),       // 19: -> A1 (24)
        s_add_u32_imm(5, 5, 2),  // 20: L1_latch
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-6),      // 22: -> L1_H (17)
        s_branch(3),             // 23: -> J (27)
        s_add_u32_imm(5, 5, 30), // 24: A1
        s_branch(1),             // 25: -> J (27)
        S_ENDPGM,                // 26: pad
        s_add_u32_imm(5, 5, 50), // 27: J (Outer.merge)
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    // Structure invariant: verify the left arm forms an acyclic ladder
    // sharing join J with the sibling dispatch.
    assert!(
        !crate::cfg::plan(&program)
            .expect("structured")
            .ladders
            .is_empty()
    );
    let module = emit_split("part2c_sibling_ladder_and_dispatch_shared_join", &program);
    assert_eq!(
        run_cfg_shader(&module, 0, 0),
        Some(90),
        "ladder -> L_B (2 outer iters) -> J"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(60),
        "ladder -> L_A -> J"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 2),
        Some(110),
        "ladder -> L_A -> L_B (2 outer iters) -> J"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(80), "L1 -> A1 -> J");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(54), "L1 latch -> J");
}

#[test]
fn part_2c_adversarial_refusals_keep_exact_names() {
    // 1) Multi-exit loop inside a selection_x arm whose join != Some(merge)
    //    and a successor escapes `region` (is `merge`):
    //    0 -> M / 1; 1 -> LH / B; B -> M; LH -> {M, A}; A -> Z; M -> Z; Z -> End.
    //    Here `merge = M` (for selection at 1), `lp.successors = [M, A]`,
    //    `lp.join = Some(Z) != Some(M)` -> refused as "loop exit dispatch does not nest".
    let words_escape = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: 0
        s_cbranch_scc1(12),      // 3: -> M (16)
        s_cmp_eq_imm(1, 0),      // 4: 1
        s_cbranch_scc1(2),       // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30), // 6: B
        s_branch(8),             // 7: -> M (16)
        s_add_u32_imm(5, 5, 2),  // 8: LH
        s_add_u32_imm(4, 4, 1),  // 9
        s_cmp_eq_imm(0, 1),      // 10
        s_cbranch_scc1(7),       // 11: -> A (19)
        s_cmp_lg_imm(4, 3),      // 12: latch
        s_cbranch_scc1(-6),      // 13: -> LH (8)
        s_branch(1),             // 14: -> M (16)
        S_ENDPGM,                // 15: pad
        s_add_u32_imm(5, 5, 50), // 16: M
        s_branch(3),             // 17: -> Z (21)
        S_ENDPGM,                // 18: pad
        s_add_u32_imm(5, 5, 7),  // 19: A
        s_branch(0),             // 20: -> Z (21)
        s_add_u32_imm(5, 5, 1),  // 21: Z
        S_ENDPGM,                // 22
    ];
    let prog_escape = build(&words_escape, false);
    assert_eq!(
        compute_refusal(&prog_escape, 4),
        "loop exit dispatch does not nest"
    );

    // 2) Multi-exit loop inside a `selection_x` arm whose non-join successor `A`
    //    is also branched to directly from `H_sel` outside the loop:
    //    `0 -> {M, 1}`; `1 -> {LH, A}`; `LH -> {A, M}`; `A -> M`.
    //    Pre-SSA tail-splitting (#157) clones `A` for the loop exit so the shape
    //    now plans, emits, and executes cleanly across all paths.
    let mut words_shared_arm_succ = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: 0
        s_cbranch_scc1(11),      // 3: -> M (15)
        s_cmp_eq_imm(1, 0),      // 4: 1 (H_sel)
        s_cbranch_scc1(7),       // 5: -> A (13)
        s_add_u32_imm(5, 5, 2),  // 6: LH
        s_add_u32_imm(4, 4, 1),  // 7
        s_cmp_eq_imm(0, 1),      // 8
        s_cbranch_scc1(3),       // 9: -> A (13)
        s_cmp_lg_imm(4, 3),      // 10: latch
        s_cbranch_scc1(-6),      // 11: -> LH (6)
        s_branch(2),             // 12: -> M (15)
        s_add_u32_imm(5, 5, 7),  // 13: A
        s_branch(0),             // 14: -> M (15)
        s_add_u32_imm(5, 5, 50), // 15: M
    ];
    words_shared_arm_succ.extend(STORE_S5);
    words_shared_arm_succ.push(S_ENDPGM);
    let prog_shared_arm_succ = build(&words_shared_arm_succ, false);
    let module = emit_split("part_2c_shared_arm_succ_split", &prog_shared_arm_succ);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&module, 2, 0), Some(57), "0 -> 1 -> A -> M");
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(59),
        "0 -> 1 -> LH -> A' -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(56),
        "0 -> 1 -> LH*3 -> M"
    );

    // 3) Unclonable variant of (2): `A` roots a 17-block tail exceeding the
    //    pre-SSA tail-split block cap, so it stays refused as
    //    "loop exit successor is shared".
    let mut words_unclonable_shared_arm_succ = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: 0
        s_cbranch_scc1(25),     // 3: -> M (29)
        s_cmp_eq_imm(1, 0),     // 4: 1 (H_sel)
        s_cbranch_scc1(6),      // 5: -> A (12)
        s_add_u32_imm(4, 4, 1), // 6: LH
        s_cmp_eq_imm(0, 1),     // 7
        s_cbranch_scc1(3),      // 8: -> A (12)
        s_cmp_lg_imm(4, 3),     // 9: latch
        s_cbranch_scc1(-5),     // 10: -> LH (6)
        s_branch(17),           // 11: -> M (29)
    ];
    // 12..28: 17 single-instruction jump blocks forming an over-cap tail to M (29).
    for _ in 0..17 {
        words_unclonable_shared_arm_succ.push(s_branch(0));
    }
    words_unclonable_shared_arm_succ.extend([
        s_add_u32_imm(5, 5, 50), // 29: M
        S_ENDPGM,                // 30
    ]);
    let prog_unclonable = build(&words_unclonable_shared_arm_succ, false);
    assert_eq!(
        compute_refusal(&prog_unclonable, 4),
        "loop exit successor is shared"
    );
}
