//! Synthetic loop merges (#342), multi-exit loop dispatch (#349), and in-loop ladders.

use super::*;

// ---------------------------------------------------------------------------
// A loop exit that is not dominated by its header (#342): the block after
// the loop is also reached from before it, so the loop gets a synthetic
// merge block in front of it and a phi there names it for the loop's edges.

#[test]
fn zero_trip_loop_exit_into_a_shared_block_executes() {
    // if (s0 != 0) goto M ; do { s5 += 3 ; s4 += 1 } while (s4 != 3) ; M: s5 += 50
    // M's s5 phi takes the initial 0 from the skip edge and the loop's 9
    // through the synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P: scc = (s0 == 0)
        s_cbranch_scc0(4),       // 3: -> M (8)
        s_add_u32_imm(5, 5, 3),  // 4: H: s5 += 3
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-4),      // 7: -> H (4)
        s_add_u32_imm(5, 5, 50), // 8: M: s5 += 50
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic, "the shared exit gets a synthetic merge");
    assert_eq!(
        plan.target(lp.header, lp.after),
        crate::cfg::Target::Merge(lp.merge)
    );
    let module = emit_split("loop_exit_shared_block", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(59));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
}

#[test]
fn several_loop_exits_into_a_shared_block_execute() {
    // if (s0 != 0) goto M ;
    // do { s5 += 2 ; s4 += 1 ; if (s1 == 0) break ; } while (s4 != 3) ;
    // M: s5 += 50
    // Two edges leave the loop for M (the header's break test and the latch
    // fall-through), so the synthetic merge carries an OpPhi over both. The
    // same words are the fourth program of `bin/branches.rs`.
    let words = [
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(6),       // 3: -> M (10)
        s_add_u32_imm(5, 5, 2),  // 4: H
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_eq_imm(1, 0),      // 6
        s_cbranch_scc1(2),       // 7: -> M (10)
        s_cmp_lg_imm(4, 3),      // 8: L
        s_cbranch_scc1(-6),      // 9: -> H (4)
        s_add_u32_imm(5, 5, 50), // 10: M
        0x7E00_0205,             // 11: v_mov_b32 v0, s5
        0x7E02_0280,             // 12: v_mov_b32 v1, 0
        0xDC70_8000,             // 13: global_store_dword v1, v0, s[2:3]
        0x0002_0001,             // 14
        S_ENDPGM,                // 15
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic);
    assert_eq!(plan.merges[0].from_blocks.len(), 2, "two exiting edges");
    let module = emit_split("loop_exit_several_edges", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(52));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56));
}

#[test]
fn an_in_loop_selection_exit_into_a_shared_block_executes() {
    // if (s0 != 0) goto M ;
    // do { s5 += 2 ; s4 += 1 ; if (s1 == 0) break ; } while (s4 != 3) ;
    // M: s5 += 50
    // The break test is in its own block X inside the loop (the header jumps
    // to it, and it falls through to the latch L after it), so the
    // conditional that leaves the loop is an in-loop selection whose one arm
    // is the loop's synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(8),       // 3: -> M (12)
        s_add_u32_imm(5, 5, 2),  // 4: H
        s_add_u32_imm(4, 4, 1),  // 5
        s_branch(0),             // 6: -> X (7)
        s_cmp_eq_imm(1, 0),      // 7: X
        s_cbranch_scc1(3),       // 8: -> M (12)
        s_branch(0),             // 9: -> L (10)
        s_cmp_lg_imm(4, 3),      // 10: L
        s_cbranch_scc1(-8),      // 11: -> H (4)
        s_add_u32_imm(5, 5, 50), // 12: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic);
    let module = emit_split("loop_exit_in_loop_selection", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(52));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56));
}

#[test]
fn an_inner_loop_exit_to_the_outer_latch_executes() {
    // s7 = 0 ;
    // do {                                  // outer loop, latch J
    //   s4 = 0 ;
    //   if (s0 != 0) goto J ;               // skip the inner loop
    //   do { s5 += 2 ; s4 += 1 } while (s4 != 3) ;
    //   J: s7 += 1
    // } while (s7 != 2) ;
    // M: s5 += 50
    // The inner loop's one outside successor J is also reached from the
    // outer header, so the inner exit goes through a synthetic merge in
    // front of the outer latch.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(7, 0),         // 1
        s_mov_imm(4, 0),         // 2: O
        s_cmp_eq_imm(0, 0),      // 3
        s_cbranch_scc0(4),       // 4: -> J (9)
        s_add_u32_imm(5, 5, 2),  // 5: I
        s_add_u32_imm(4, 4, 1),  // 6
        s_cmp_lg_imm(4, 3),      // 7
        s_cbranch_scc1(-4),      // 8: -> I (5)
        s_add_u32_imm(7, 7, 1),  // 9: J
        s_cmp_lg_imm(7, 2),      // 10
        s_cbranch_scc1(-10),     // 11: -> O (2)
        s_add_u32_imm(5, 5, 50), // 12: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(
        plan.loops.iter().filter(|lp| lp.synthetic).count(),
        1,
        "only the inner loop is synthetic: {:?}",
        plan.loops
    );
    let module = emit_split("loop_exit_inner_to_outer_latch", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(62));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
}

#[test]
fn a_synthetic_outer_loop_around_an_inner_loop_executes() {
    // if (s0 != 0) goto M ;
    // do { s4 = 0 ; do { s5 += 2 ; s4 += 1 } while (s4 != 3) ; s7 += 1 }
    // while (s7 != 2) ;
    // M: s5 += 50
    // The outer loop's exit M is also the skip target from before it, so the
    // outer exit goes through a synthetic merge; the inner loop is ordinary.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(7, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(8),       // 3: -> M (12)
        s_mov_imm(4, 0),         // 4: O
        s_add_u32_imm(5, 5, 2),  // 5: I
        s_add_u32_imm(4, 4, 1),  // 6
        s_cmp_lg_imm(4, 3),      // 7
        s_cbranch_scc1(-4),      // 8: -> I (5)
        s_add_u32_imm(7, 7, 1),  // 9: J
        s_cmp_lg_imm(7, 2),      // 10
        s_cbranch_scc1(-8),      // 11: -> O (4)
        s_add_u32_imm(5, 5, 50), // 12: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(
        plan.loops.iter().filter(|lp| lp.synthetic).count(),
        1,
        "only the outer loop is synthetic: {:?}",
        plan.loops
    );
    let module = emit_split("loop_exit_synthetic_outer", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(62));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
}

#[test]
fn an_exec_guarded_exit_into_a_shared_block_executes() {
    // The EXEC-masking guard (`v_cmpx_eq_u32 s2, v0`, lanes whose thread id
    // is the push key) branches over the loop to X when the mask is empty,
    // and the loop's own exit also reaches X, so X's `v1` phi names the
    // synthetic merge for the loop edge. The masked `v1 = 7` in the body
    // keeps the old value on lanes outside the mask.
    let words = [
        0x3404_0082u32,  // 0: v_lshlrev_b32 v2, 2, v0 (store offset)
        0xBE8C_047E,     // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,     // 2: v_mov_b32 v1, 0
        s_mov_imm(4, 0), // 3: s_mov_b32 s4, 0
        0x7DA4_0002,     // 4: v_cmpx_eq_u32 s2, v0
        0xBF88_0004,     // 5: s_cbranch_execz -> X (10)
        0x7E02_0287,     // 6: body: v_mov_b32 v1, 7
        0x8004_8104,     // 7: s_add_u32 s4, s4, 1
        0xBF07_8404,     // 8: s_cmp_lg_u32 s4, 4
        0xBF85_FFFC,     // 9: s_cbranch_scc1 -> body (6)
        0xBF82_0000,     // 10: X: s_branch -> M (11)
        0xBEFE_040C,     // 11: M: s_mov_b64 exec, s[12:13]
        0xDC70_8000,     // 12: global_store_dword v2, v1, s[0:1]
        0x0000_0102,     // 13
        S_ENDPGM,        // 14
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(
        lp.synthetic,
        "the guarded exit is not dominated by the body"
    );
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("loop_exit_exec_guarded", &module.words);
    for (key, lane7) in [(12u32, 12u32), (1000, u32::MAX)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane as u32 == lane7 { 7 } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} lane {lane}"
            );
        }
    }
}

#[test]
fn a_block_zero_loop_header_with_a_later_synthetic_loop_executes() {
    // Decoded with an init block, then rearranged by hand so the first loop
    // header is block 0 (a machine branch to offset 0 is refused by
    // `ir::build`): the init block goes away and its three registers become
    // program inputs. The second loop's exit M is also reached by skipping
    // it, so it is synthetic and its merge takes a label past the entry's.
    let mut program = build(
        &[
            s_mov_imm(4, 0),         // 0: init
            s_mov_imm(5, 0),         // 1: init
            s_mov_imm(6, 0),         // 2: init
            s_add_u32_imm(4, 4, 1),  // 3: H1
            s_cmp_lg_imm(4, 2),      // 4
            s_cbranch_scc1(-3),      // 5: -> H1 (3)
            s_cmp_eq_imm(0, 0),      // 6: P
            s_cbranch_scc0(4),       // 7: -> M (12)
            s_add_u32_imm(5, 5, 3),  // 8: H2
            s_add_u32_imm(6, 6, 1),  // 9
            s_cmp_lg_imm(6, 2),      // 10
            s_cbranch_scc1(-4),      // 11: -> H2 (8)
            s_add_u32_imm(5, 5, 50), // 12: M
            0x7E00_0205,             // 13
            0x7E02_0280,             // 14
            0xDC70_8000,             // 15
            0x0002_0001,             // 16
            S_ENDPGM,                // 17
        ],
        false,
    );
    assert_eq!(program.blocks.len(), 5);
    let init = program.blocks.remove(0);
    let inputs: Vec<(Reg, Value)> = init
        .insts
        .iter()
        .map(|inst| (inst.writes[0].0, inst.writes[0].1))
        .collect();
    for block in &mut program.blocks {
        let before = block.preds.iter().position(|&pred| pred == 0);
        if let Some(at) = before {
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
    program.inputs.extend(inputs);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.entry_preheader, "block 0 is a loop header");
    assert_eq!(plan.loops.len(), 2);
    assert!(plan.loops.iter().any(|lp| lp.synthetic));
    let module = emit_compute(&program, &no_io(), 7, [1, 1, 1]).expect("emit");
    dump_module("loop_exit_entry_header", &module.words);
    const BASE: u64 = 0x1000_0000;
    for (s0, expected) in [(0u32, 56u32), (1, 50)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, 0, BASE as u32, (BASE >> 32) as u32, 0, 0, 0],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(env.memory.get(&BASE).copied(), Some(expected), "s0={s0}");
    }
}

#[test]
fn two_outside_successors_dispatch_and_execute() {
    // The break arm B is a block of its own, so the loop body (H and the
    // latch L) has two outside successors, B and M (#349): every exit
    // branches to the synthetic merge, whose selector dispatch reaches B
    // or M, and both arms then run M's `s5 += 50`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(1, 0),      // 2: H
        s_cbranch_scc1(10),      // 3: -> B (14)
        s_add_u32_imm(5, 5, 2),  // 4: L
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-6),      // 7: -> H (2)
        s_add_u32_imm(5, 5, 50), // 8: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    words.extend([
        s_add_u32_imm(5, 5, 50), // 14: B
        s_branch(-8),            // 15: -> M (8)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic && lp.successors.len() == 2);
    let module = emit_split("loop_multi_exit_two", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(100), "break arm");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56), "latch exit");
}

#[test]
fn three_outside_successors_dispatch_and_execute() {
    // do { if (s1 == 0) goto A; s5 += 3; s4 += 1; if (s0 == 0) goto B; }
    // while (s4 != 4); J: store s5 ; A: s5 += 60 -> J ; B: s5 += 10 -> J
    // Three outside successors dispatch through the synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),       // 0
        s_mov_imm(4, 0),       // 1
        s_cmp_eq_imm(1, 0),    // 2: H
        s_cbranch_scc1(11),    // 3: -> A (15)
        s_add_u32_imm(5, 5, 3), // 4
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_eq_imm(0, 0),    // 6
        s_cbranch_scc1(9),     // 7: -> B (17)
        s_cmp_lg_imm(4, 4),    // 8
        s_cbranch_scc1(-8),    // 9: -> H (2)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 60), // 15: A
        s_branch(-7),             // 16: -> J (10)
        s_add_u32_imm(5, 5, 10),  // 17: B
        s_branch(-9),             // 18: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 3);
    let module = emit_split("loop_multi_exit_three", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(60), "break arm A");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(13), "break arm B");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(12), "latch exit J");
}

#[test]
fn a_successor_also_reached_from_before_the_loop_dispatches() {
    // if (s0 != 0) goto J ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: s5 += 50 ; store ; A: s5 += 7 -> J
    // Step 3 combined with step 4: the join J is also the pre-loop skip
    // target, so the dispatch merge stands in front of it and the arms
    // break to that merge instead.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc0(6),      // 3: -> J (10)
        s_cmp_eq_imm(1, 0),     // 4: H
        s_cbranch_scc1(10),     // 5: -> A (16)
        s_add_u32_imm(5, 5, 2), // 6
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> H (4)
        s_add_u32_imm(5, 5, 50), // 10: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    words.extend([
        s_add_u32_imm(5, 5, 7), // 16: A
        s_branch(-8),           // 17: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    assert!(
        plan.merges.iter().any(|merge| merge.dispatch_x),
        "the join is already the skip selection's merge: {:?}",
        plan.merges
    );
    let module = emit_split("loop_multi_exit_shared_join", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50), "skip to J");
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(57), "break arm A");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56), "latch exit J");
}

#[test]
fn exits_from_a_nested_loop_dispatch_and_execute() {
    // do { s4 = 0 ; do { s5 += 2 ; s4 += 1 ; if (s1 == 0) goto X ; }
    // while (s4 != 3) ; Y: s7 += 1 } while (s7 != 2) ; store s5 ;
    // X: s5 += 10 -> Y
    // The inner loop's successors X and Y (the outer latch) dispatch
    // inside the outer loop.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_mov_imm(6, 0),        // 3: (dead)
        s_add_u32_imm(5, 5, 2), // 4: I
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_eq_imm(1, 0),     // 6
        s_cbranch_scc1(10),     // 7: -> X (18)
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> I (4)
        s_add_u32_imm(7, 7, 1), // 10: Y
        s_cmp_lg_imm(7, 2),     // 11
        s_cbranch_scc1(-11),    // 12: -> O (2)
    ];
    words.extend(STORE_S5); // 13: M
    words.push(S_ENDPGM); // 17
    words.extend([
        s_add_u32_imm(5, 5, 10), // 18: X
        s_branch(-10),           // 19: -> Y (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert!(
        plan.loops.iter().any(|lp| lp.successors.len() == 2),
        "the inner loop has two successors: {:?}",
        plan.loops
    );
    let module = emit_split("loop_multi_exit_nested", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(24), "inner break arm");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(12), "inner latch exit");
}

#[test]
fn an_exit_from_an_in_loop_selection_dispatches_and_executes() {
    // do { s5 += 2 ; s4 += 1 ; X: if (s1 == 0) goto A ; } while (s4 != 3) ;
    // J: store s5 ; A: s5 += 20 -> J
    // The in-loop selection's break arm leaves for A while the latch
    // leaves for J: two successors, dispatched from the synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_add_u32_imm(5, 5, 2), // 2: H
        s_add_u32_imm(4, 4, 1), // 3
        s_branch(0),            // 4: -> X (5)
        s_cmp_eq_imm(1, 0),     // 5: X
        s_cbranch_scc1(8),      // 6: -> A (15)
        s_branch(0),            // 7: -> L (8)
        s_cmp_lg_imm(4, 3),     // 8: L
        s_cbranch_scc1(-8),     // 9: -> H (2)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 20), // 15: A
        s_branch(-7),            // 16: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    let module = emit_split("loop_multi_exit_in_loop_selection", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(22), "selection break arm");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "latch exit J");
}

#[test]
fn an_exec_guarded_multi_exit_loop_executes() {
    // EXEC guard (`v_cmpx_eq_u32 s2, v0`, lanes whose thread id is the push
    // key) branches over the loop to B, which joins the restore block R;
    // the loop's own exits go to A (s4 == 2) and M (the latch), so the
    // loop has two successors dispatching to R through a merge in front
    // of it. The masked body write keeps the old value outside the mask.
    let words = [
        0x3404_0082u32,  // 0: v_lshlrev_b32 v2, 2, v0 (store offset)
        0xBE8C_047E,     // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,     // 2: v_mov_b32 v1, 0
        s_mov_imm(4, 0), // 3: s_mov_b32 s4, 0
        0x7DA4_0002,     // 4: v_cmpx_eq_u32 s2, v0
        0xBF88_000D,     // 5: s_cbranch_execz -> B (19)
        0x7E02_0287,     // 6: H: v_mov_b32 v1, 7
        0x8004_8104,     // 7: s_add_u32 s4, s4, 1
        s_cmp_eq_imm(4, 2), // 8
        s_cbranch_scc1(8), // 9: -> A (18)
        0xBF07_8404,     // 10: s_cmp_lg_u32 s4, 4
        s_cbranch_scc1(-6), // 11: -> H (6)
        s_mov_imm(6, 6), // 12: M
        s_branch(0),     // 13: -> R (14)
        0xBEFE_040C,     // 14: R: s_mov_b64 exec, s[12:13]
        0xDC70_8000,     // 15: global_store_dword v2, v1, s[0:1]
        0x0000_0102,     // 16
        S_ENDPGM,        // 17
        s_branch(-5),    // 18: A: -> R (14)
        s_branch(-6),    // 19: B: -> R (14)
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    let module =
        emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("loop_multi_exit_exec_guarded", &module.words);
    for (key, lane7) in [(12u32, 12u32), (1000, u32::MAX)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane as u32 == lane7 { 7 } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} lane {lane}"
            );
        }
    }
}

#[test]
fn a_loop_whose_every_exit_ends_the_program_executes() {
    // do { if (s1 == 0) goto E1; s5 += 2; s4 += 1 } while (s4 != 3) ;
    // E2: store s5 ; E1: s5 += 7 ; store s5
    // Both ways out end the program in their own block: the dispatch
    // merge ends the program behind them.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(9),      // 3: -> E1 (13)
        s_add_u32_imm(5, 5, 2), // 4
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_lg_imm(4, 3),     // 6
        s_cbranch_scc1(-6),     // 7: -> H (2)
    ];
    words.extend(STORE_S5); // 8: E2
    words.push(S_ENDPGM); // 12
    words.push(s_add_u32_imm(5, 5, 7)); // 13: E1
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    assert_eq!(plan.merges[0].join, None);
    let module = emit_split("loop_multi_exit_all_end", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(7), "exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "exit E2");
}

#[test]
fn a_loop_value_first_used_after_the_join_executes() {
    // do { if (s1 == 0) goto E1; s5 += 2; s4 += 1 } while (s4 != 3) ;
    // E2: goto S ; S: store s5 ; E1: s5 += 7 ; store s5
    // The second successor E2 is the join and the store block S past it
    // first reads the loop body's s5 value there (#389 Part 2a).
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(10),     // 3: -> E1 (14)
        s_add_u32_imm(5, 5, 2), // 4
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_lg_imm(4, 3),     // 6
        s_cbranch_scc1(-6),     // 7: -> H (2)
        s_branch(0),            // 8: E2 -> S (9)
    ];
    words.extend(STORE_S5); // 9: S
    words.push(S_ENDPGM); // 13
    words.push(s_add_u32_imm(5, 5, 7)); // 14: E1
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("loop_multi_exit_carried_post_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(7), "exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "post-join S");
}

#[test]
fn a_carried_operand_from_a_dead_phi_off_edge_uses_undef_and_executes() {
    // do { if (s1 == 0) goto E1; v3 = 6; s4 += 1 } while (s4 != 3) ;
    // S: store v3 ; E1: end
    // v3 is defined only in the body block (def does not dominate H), so on
    // the early exit edge H -> E1 the carried phi uses undef (#389 Part 2a).
    let words = [
        s_mov_imm(4, 0),        // 0
        s_cmp_eq_imm(1, 0),     // 1: H
        s_cbranch_scc1(9),      // 2: -> E1 (12)
        0x7E06_0286,            // 3: v_mov_b32 v3, 6
        s_add_u32_imm(4, 4, 1), // 4
        s_cmp_lg_imm(4, 3),     // 5
        s_cbranch_scc1(-6),     // 6: -> H (1)
        0x7E00_0303,            // 7: S: v_mov_b32 v0, v3
        0x7E02_0280,            // 8: v_mov_b32 v1, 0
        0xDC70_8000,            // 9: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 10
        S_ENDPGM,               // 11
        S_ENDPGM,               // 12: E1
    ];
    let program = build(&words, false);
    let module = emit_split("loop_multi_exit_dead_phi_off_edge", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), None, "exit E1 stores nothing");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "exit S stores v3");
}

#[test]
fn a_loop_value_used_by_a_phi_after_the_join_executes() {
    // do { if (s1 == 0) goto E1; s5 += 2; s4 += 1 } while (s4 != 3) ;
    // E2: goto D1 ; D1: if (s0 == 0) goto DA ; DB: goto DJ ;
    // DA: s5 += 60 -> DJ ; DJ: store s5 ; E1: end
    // DJ's s5 phi reads the loop body's definition on the DB edge (#389 Part 2a).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(1, 0),      // 2: H
        s_cbranch_scc1(10),      // 3: -> E1 (14)
        s_add_u32_imm(5, 5, 2),  // 4
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-6),      // 7: -> H (2)
        s_branch(0),             // 8: E2 -> D1 (9)
        s_cmp_eq_imm(0, 0),      // 9: D1
        s_cbranch_scc1(1),       // 10: -> DA (12)
        s_branch(3),             // 11: DB -> DJ (15)
        s_add_u32_imm(5, 5, 60), // 12: DA
        s_branch(1),             // 13: -> DJ (15)
        S_ENDPGM,                // 14: E1
    ];
    words.extend(STORE_S5); // 15: DJ
    words.push(S_ENDPGM); // 19
    let program = build(&words, false);
    let module = emit_split("loop_multi_exit_carried_phi_after_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), None, "exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(66), "DA arm");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "DB arm");
}

#[test]
fn a_carried_operand_from_a_dead_scc_stays_refused_by_name() {
    // H: if (s1 == 0) goto A ; do { s4 += 1 } while (execnz H) ;
    // fallthrough: end ; A: s5 = scc ? 1 : 0 ; store s5
    // A's s_cselect reads the header compare's SCC, so that value is
    // carried; on the fallthrough exit the reaching SCC is the body's
    // add flag, which is dead (the back branch tests EXEC, not SCC)
    // and never emitted, so the carried phi would name its reserved
    // but undefined slot (round-4 Codex finding).
    let mut words = vec![
        s_mov_imm(4, 0),     // 0
        s_cmp_eq_imm(1, 0),  // 1: H
        s_cbranch_scc1(3),   // 2: -> A (6)
        s_add_u32_imm(4, 4, 1), // 3: body (writes a dead SCC)
        0xBF89_FFFC,         // 4: s_cbranch_execnz -> H (1)
        S_ENDPGM,            // 5: fallthrough end
        0x8505_8081,         // 6: A: s_cselect_b32 s5, 1, 0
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
fn a_successor_shared_outside_the_join_splits_and_executes() {
    // if (s0 == 0) goto A ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: store ; A: s5 += 7 -> J
    // A is a non-join loop exit successor also reached from before the loop,
    // exiting solely to J: pre-SSA tail-splitting clones A for the loop exit
    // while keeping the pre-loop edge on original A.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc1(11),     // 3: -> A (15)
        s_cmp_eq_imm(1, 0),     // 4: H
        s_cbranch_scc1(9),      // 5: -> A (15)
        s_add_u32_imm(5, 5, 2), // 6
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> H (4)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 7), // 15: A
        s_branch(-7),           // 16: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("tail-split shared successor plans");
    assert_eq!(plan.loops[0].successors.len(), 2);
    let module = emit_split("loop_multi_exit_shared_succ", &program);
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(7), "pre-loop P -> A -> J");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(7), "loop break H -> A' -> J");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "loop latch -> J");
}

#[test]
fn pre_loop_shared_exit_topology_splits_and_executes_all_three_paths() {
    // Observed #157 topology:
    //   b30 -> {b33 (split loop header), b31}
    //   b31 -> b56
    //   b33 -> {b37, b34} -> b39
    //   b39 -> {b32 (latch), b40}
    //   b32 -> {b56, b33}
    //   b40 -> b41 ; b56 -> b41 ; b41: store s5 ; end
    let mut words = vec![
        s_mov_imm(5, 10),        // 0:  b30: s5 = 10
        s_mov_imm(4, 0),         // 1:       s4 = 0
        s_cmp_eq_imm(0, 0),      // 2:       scc = (s0 == 0)
        s_cbranch_scc1(14),      // 3:       -> b31 (18), fallthrough -> b33 (4)
        s_cmp_eq_imm(1, 0),      // 4:  b33: loop header: scc = (s1 == 0)
        s_cbranch_scc1(2),       // 5:       -> b37 (8), fallthrough -> b34 (6)
        s_add_u32_imm(5, 5, 3),  // 6:  b34: s5 += 3
        s_branch(1),             // 7:       -> b39 (9)
        s_add_u32_imm(5, 5, 5),  // 8:  b37: s5 += 5 (falls through to b39 at 9)
        s_add_u32_imm(4, 4, 1),  // 9:  b39: s4 += 1
        s_cmp_eq_imm(0, 1),      // 10:      scc = (s0 == 1)
        s_cbranch_scc1(4),       // 11:      -> b40 (16), fallthrough -> b32 (12)
        s_cmp_lg_imm(4, 3),      // 12: b32: scc = (s4 != 3)
        s_cbranch_scc1(-10),     // 13:      -> b33 (4), fallthrough -> b56 (14)
        s_add_u32_imm(5, 5, 7),  // 14: b56: s5 += 7
        s_branch(4),             // 15:      -> b41 (20)
        s_add_u32_imm(5, 5, 20), // 16: b40: s5 += 20
        s_branch(2),             // 17:      -> b41 (20)
        s_mov_imm(5, 60),        // 18: b31: s5 = 60
        s_branch(-6),            // 19:      -> b56 (14)
    ];
    words.extend(STORE_S5); // 20..23: b41: store s5
    words.push(S_ENDPGM); // 24
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("pre-loop shared exit must plan");
    assert_eq!(plan.loops.len(), 1);
    assert_eq!(plan.loops[0].successors.len(), 2);
    assert!(
        plan.merges.iter().any(|merge| merge.dispatch_x),
        "loop dispatches through a private dispatch_x before b41"
    );
    let module = emit_split("loop_multi_exit_pre_loop_shared_g157", &program);
    assert_split_headers(&module);
    assert_eq!(
        run_cfg_shader(&module, 0, 0),
        Some(67),
        "b31 -> b56 -> b41"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(35),
        "b33 -> b37 -> b39 -> b40 -> b41"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(33),
        "b33 -> b34 -> b39 -> b40 -> b41"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(32),
        "(b33 -> b37 -> b39 -> b32)*3 -> b56' -> b41"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(26),
        "(b33 -> b34 -> b39 -> b32)*3 -> b56' -> b41"
    );
}

#[test]
fn an_unclonable_shared_successor_stays_refused_by_name() {
    // if (s0 == 0) goto A ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: store ; end ; A: do { s5 += 7; s6 += 1 } while (s6 != 2) ; -> J
    // A is itself a loop header (contains a back-edge), so pre-SSA tail-splitting
    // leaves it untouched and cfg::plan refuses it as "loop exit successor is shared".
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_mov_imm(6, 0),        // 2
        s_cmp_eq_imm(0, 0),     // 3: P
        s_cbranch_scc1(11),     // 4: -> A (16)
        s_cmp_eq_imm(1, 0),     // 5: H
        s_cbranch_scc1(9),      // 6: -> A (16)
        s_add_u32_imm(5, 5, 2), // 7
        s_add_u32_imm(4, 4, 1), // 8
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> H (5)
    ];
    words.extend(STORE_S5); // 11..14: J
    words.push(S_ENDPGM); // 15
    words.extend([
        s_add_u32_imm(5, 5, 7), // 16: A (self-loop header)
        s_add_u32_imm(6, 6, 1), // 17
        s_cmp_lg_imm(6, 2),     // 18
        s_cbranch_scc1(-4),     // 19: -> A (16)
        s_branch(-10),          // 20: -> J (11)
    ]);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit successor is shared"
    );
}

#[test]
fn an_arm_exit_past_the_join_stays_refused_by_name() {
    // if (s0 == 0) goto Z ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: store ; A: s5 += 7 -> Z ; Z: s5 += 1 -> J
    // A's arm leaves for Z, which the pre-loop branch also reaches: the
    // arm exit does not nest in the dispatch.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc1(13),     // 3: -> Z (17)
        s_cmp_eq_imm(1, 0),     // 4: H
        s_cbranch_scc1(9),      // 5: -> A (15)
        s_add_u32_imm(5, 5, 2), // 6
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> H (4)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 7), // 15: A -- branch target below fixes layout
        s_branch(0),            // 16: -> Z (17)
        s_add_u32_imm(5, 5, 1), // 17: Z
        s_branch(-9),           // 18: -> J (10)
    ]);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_multi_exit_loop_nested_in_another_loop_dispatches() {
    // Counterexample from the round-2 review: 0 -> O; O branches to E8 or
    // the inner header I; I branches to E6 or its body; the inner latch
    // falls through to J; J -> Y (outer latch) -> O; E6 and E8 end the
    // program in their own blocks after storing s5.
    // Each exit target belongs to the innermost loop its edge leaves:
    // E6 and J are the inner loop's successors, E8 alone is the outer
    // loop's, so the outer loop is ordinary with merge E8 and the inner
    // dispatch merges at J inside the outer loop.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_cmp_eq_imm(7, 2),     // 3
        s_cbranch_scc1(11),     // 4: -> E8 (16)
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(12),     // 8: -> E6 (21)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(5, 5, 1), // 11: J
        s_branch(0),            // 12: -> Y (13)
        s_add_u32_imm(7, 7, 1), // 13: Y
        s_cmp_lg_imm(7, 2),     // 14
        s_cbranch_scc1(-14),    // 15: -> O (2)
    ];
    words.extend(STORE_S5); // 16: E8
    words.push(S_ENDPGM); // 20
    words.push(s_add_u32_imm(5, 5, 10)); // 21: E6
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(
        plan.loops[0].successors.len(),
        1,
        "the outer loop's only attributed successor is E8: {:?}",
        plan.loops
    );
    assert_eq!(plan.loops[1].successors.len(), 2, "inner: E6 and J");
    let module = emit_split("loop_multi_exit_nested_in_multi", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(12), "inner break to E6");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(14), "two outer passes to E8");
}

#[test]
fn a_nested_multi_exit_with_a_phi_at_the_inner_join_executes() {
    // The counterexample above with the inner break arm X branching to
    // the inner join J instead of ending the program: J then has a real
    // s5 phi over the latch edge and the X edge.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_cmp_eq_imm(7, 2),     // 3
        s_cbranch_scc1(11),     // 4: -> E8 (16)
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(12),     // 8: -> X (21)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(5, 5, 1), // 11: J
        s_branch(0),            // 12: -> Y (13)
        s_add_u32_imm(7, 7, 1), // 13: Y
        s_cmp_lg_imm(7, 2),     // 14
        s_cbranch_scc1(-14),    // 15: -> O (2)
    ];
    words.extend(STORE_S5); // 16: E8
    words.push(S_ENDPGM); // 20
    words.extend([
        s_add_u32_imm(5, 5, 10), // 21: X
        s_branch(-12),           // 22: -> J (11)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 1);
    assert_eq!(plan.loops[1].successors.len(), 2);
    let module = emit_split("loop_multi_exit_nested_phi_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(26), "break arm through J's phi");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(14), "latch arm through J's phi");
}

#[test]
fn a_nested_multi_exit_with_a_successor_after_the_outer_merge_executes() {
    // The counterexample above with E8 given a successor: the outer
    // loop's merge is E8, which adds 60 and branches to the store block.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_cmp_eq_imm(7, 2),     // 3
        s_cbranch_scc1(11),     // 4: -> E8 (16)
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(14),     // 8: -> E6 (23)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(5, 5, 1), // 11: J
        s_branch(0),            // 12: -> Y (13)
        s_add_u32_imm(7, 7, 1), // 13: Y
        s_cmp_lg_imm(7, 2),     // 14
        s_cbranch_scc1(-14),    // 15: -> O (2)
        s_add_u32_imm(5, 5, 60), // 16: E8
        s_branch(0),            // 17: -> store (18)
    ];
    words.extend(STORE_S5); // 18: store
    words.push(S_ENDPGM); // 22
    words.push(s_add_u32_imm(5, 5, 10)); // 23: E6
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 1);
    assert!(!plan.loops[0].synthetic, "the outer merge is E8 itself");
    assert_eq!(plan.loops[1].successors.len(), 2);
    let module = emit_split("loop_multi_exit_nested_outer_successor", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(12), "inner break to E6");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(74), "outer merge E8 then store");
}

#[test]
fn a_multi_exit_loop_leaving_a_synthetic_outer_loop_stays_refused() {
    // if (s0 != 0) goto M ; do { s4 = 0 ; do { s5 += 2 ; s4 += 1 ;
    // if (s1 == 0) goto A ; } while (s4 != 3) ; Y: s7 += 1 }
    // while (s7 != 2) ; M: store ; A: s5 += 10 -> M
    // The inner loop's break arm A leaves the synthetic outer loop: the
    // inner dispatch would have to feed the outer loop's merge, which a
    // dispatch merge never does.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc0(10),     // 3: -> M (14)
        s_mov_imm(4, 0),        // 4: O
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(10),     // 8: -> A (19)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(7, 7, 1), // 11: Y
        s_cmp_lg_imm(7, 2),     // 12
        s_cbranch_scc1(-10),    // 13: -> O (4)
    ];
    words.extend(STORE_S5); // 14: M
    words.push(S_ENDPGM); // 18
    words.extend([
        s_add_u32_imm(5, 5, 10), // 19: A
        s_branch(-7),            // 20: -> M (14)
    ]);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn two_multi_exit_loops_sharing_a_join_in_execution_order_execute() {
    // Finding 2's execution-order layout as words: B (executed first)
    // and A share the join T (the store block). B's header dominates T,
    // so B's dispatch merges directly at T; A's dispatch goes through a
    // synthetic merge in front of T, and A's U arm breaks to it.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(6, 0),        // 1
        s_mov_imm(7, 0),        // 2
        s_cmp_eq_imm(6, 2),     // 3: B_H
        s_cbranch_scc1(14),     // 4: -> T (19)
        s_add_u32_imm(5, 5, 1), // 5: B_body
        s_cmp_eq_imm(0, 0),     // 6
        s_cbranch_scc1(18),     // 7: -> V (26)
        s_add_u32_imm(6, 6, 1), // 8: B_L
        s_cmp_lg_imm(6, 2),     // 9
        s_cbranch_scc1(-8),     // 10: -> B_H (3)
        s_cmp_eq_imm(7, 2),     // 11: A_H
        s_cbranch_scc1(6),      // 12: -> T (19)
        s_add_u32_imm(5, 5, 2), // 13: A_body
        s_cmp_eq_imm(1, 0),     // 14
        s_cbranch_scc1(8),      // 15: -> U (24)
        s_add_u32_imm(7, 7, 1), // 16: A_L
        s_cmp_lg_imm(7, 2),     // 17
        s_cbranch_scc1(-8),     // 18: -> A_H (11)
    ];
    words.extend(STORE_S5); // 19: T
    words.push(S_ENDPGM); // 23
    words.extend([
        s_add_u32_imm(5, 5, 10), // 24: U
        s_branch(-7),            // 25: -> T (19)
        s_add_u32_imm(5, 5, 60), // 26: V
        s_branch(-9),            // 27: -> T (19)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert!(plan.loops.iter().all(|lp| lp.successors.len() > 1));
    let module = emit_split("loop_multi_exit_shared_join_execution_order", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(61), "B break arm V");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(14), "A break arm U");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "both latch exits to T");
}

#[test]
fn a_ladder_inside_a_synthetic_loop_to_the_latch_executes() {
    // The reduced shape: block 0 also branches to the after-block 6, so
    // loop 1/5 is synthetic; block 3's arms reconverge at the latch 5,
    // which block 2 also reaches, so block 3 needs a ladder whose exit is
    // the latch. The same words are the sixth program of `bin/branches.rs`.
    //   0: if (s0 != 0) goto 6 ; 1: s5 += 1 ; 2: if (s1 == 0) goto 5 ;
    //   3: if (s4 == 1) goto 4 else goto 5 ; 4: s5 += 10 ; goto 5 ;
    //   5: s4 += 1 ; if (s4 != 3) goto 1 ; 6: store s5
    let words: [u32; 21] = [
        0xBE85_0380, // 0: s_mov_b32 s5, 0
        0xBE84_0380, // 1: s_mov_b32 s4, 0
        0xBF06_8000, // 2: s_cmp_eq_u32 s0, 0
        0xBF84_000C, // 3: s_cbranch_scc0 -> 16 (M)
        0x8005_8105, // 4: H: s_add_u32 s5, s5, 1
        0xBF82_0000, // 5: s_branch -> 6 (B2)
        0xBF06_8001, // 6: s_cmp_eq_u32 s1, 0
        0xBF85_0005, // 7: s_cbranch_scc1 -> 13 (L)
        0xBF06_8104, // 8: s_cmp_eq_u32 s4, 1
        0xBF85_0001, // 9: s_cbranch_scc1 -> 11 (B4)
        0xBF82_0002, // 10: s_branch -> 13 (L)
        0x8005_8A05, // 11: B4: s_add_u32 s5, s5, 10
        0xBF82_0000, // 12: s_branch -> 13 (L)
        0x8004_8104, // 13: L: s_add_u32 s4, s4, 1
        0xBF07_8304, // 14: s_cmp_lg_u32 s4, 3
        0xBF85_FFF4, // 15: s_cbranch_scc1 -> 4 (H)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0xBF81_0000, // 20: s_endpgm
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic, "block 0 reaches the after-block 6");
    assert_eq!(plan.ladders.len(), 1);
    assert_eq!(plan.ladders[0].entry, 2, "block 3 is the ladder entry");
    let module = emit_split("ladder_in_synthetic_loop_to_latch", &program);
    for (s0, s1, expected) in [(0u32, 0u32, 3u32), (0, 1, 13), (1, 0, 0), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_ladder_in_a_synthetic_loop_to_the_synthetic_merge_executes() {
    // The latch-arm ladder with a zero-trip skip to the exit M in front of
    // it, making the loop synthetic: the ladder's exits are the synthetic
    // merge (the break arm A) and the loop continue (the latch arm T), and
    // the value A adds is live into M through the synthetic merge's phi.
    //   if (s0 != 0) goto M ; do { if (s5 == 1) s4 += 10 ;
    //   if (s5 < s0) { s4 += 1 ; s5 += 1 ; continue } ;
    //   if (s5 >= s1) break ; s4 += 1 ; s5 += 1 } while (true) ; M: store s4
    // (with s0 == 0 the s5 < s0 arm is never taken, so the loop breaks when
    // s5 reaches s1; the model below is that loop written out).
    let words = vec![
        s_mov_imm(4, 0),         // 0
        s_mov_imm(5, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(10),      // 3: -> M (14)
        s_cmp_lg_imm(5, 1),      // 4: H
        s_cbranch_scc1(1),       // 5: -> X (7)
        s_add_u32_imm(4, 4, 10), // 6: W
        S_CMP_LT_U32_S5_S0,      // 7: X
        s_cbranch_scc1(2),       // 8: -> T (11)
        S_CMP_GE_U32_S5_S1,      // 9: A
        s_cbranch_scc1(3),       // 10: -> M (14)
        s_add_u32_imm(4, 4, 1),  // 11: T
        s_add_u32_imm(5, 5, 1),  // 12: T
        s_branch(-10),           // 13: -> H (4)
        0x7E00_0204,             // 14: M (STORE_S4)
        0x7E02_0280,             // 15
        0xDC70_8000,             // 16
        0x0002_0001,             // 17
        S_ENDPGM,                // 18
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1);
    assert!(
        plan.ladders[0]
            .exits
            .contains(&crate::cfg::Target::Merge(plan.loops[0].merge)),
        "the break arm exits to the synthetic merge: {:?}",
        plan.ladders[0].exits
    );
    let module = emit_split("ladder_in_synthetic_loop_to_merge", &program);
    let model = |s0: u32, s1: u32| -> u32 {
        if s0 != 0 {
            return 0;
        }
        let (mut s4, mut s5) = (0u32, 0u32);
        loop {
            if s5 == 1 {
                s4 += 10;
            }
            if s5 >= s1 {
                return s4;
            }
            s4 += 1;
            s5 += 1;
        }
    };
    for (s0, s1) in [(0u32, 0u32), (0, 1), (0, 2), (0, 3), (1, 0), (1, 5)] {
        let expected = model(s0, s1);
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_ladder_whose_latch_step_exits_to_the_synthetic_merge_executes() {
    // The latch is a ladder step and branches back or to the after-block,
    // and a step arm branches to the after-block too, so the synthetic
    // merge has two ladder edges to it (one predecessor emitted).
    //   if (s0 != 0) goto M ; do { s5 += 1 ;
    //   if (s5 == 2) { s4 += 10 ; if (s1 == 1) break } ;
    //   s6 += 1 } while (s6 != 3) ; M: store s4
    let words = vec![
        s_mov_imm(4, 0),         // 0
        s_mov_imm(5, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_cmp_eq_imm(0, 0),      // 3: P
        s_cbranch_scc0(10),      // 4: -> M (15)
        s_add_u32_imm(5, 5, 1),  // 5: H
        s_branch(0),             // 6: -> X (7)
        s_cmp_eq_imm(5, 2),      // 7: X
        s_cbranch_scc0(3),       // 8: -> T (12)
        s_add_u32_imm(4, 4, 10), // 9: A
        s_cmp_eq_imm(1, 1),      // 10: A
        s_cbranch_scc1(3),       // 11: -> M (15)
        s_add_u32_imm(6, 6, 1),  // 12: T
        s_cmp_lg_imm(6, 3),      // 13
        s_cbranch_scc1(-10),     // 14: -> H (5)
        0x7E00_0204,             // 15: M (STORE_S4)
        0x7E02_0280,             // 16
        0xDC70_8000,             // 17
        0x0002_0001,             // 18
        S_ENDPGM,                // 19
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1, "{:?}", plan.ladders);
    assert!(
        plan.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Block(4)),
        "the latch block is a ladder step: {:?}",
        plan.ladders[0].steps
    );
    let module = emit_split("ladder_in_synthetic_loop_latch_step", &program);
    for (s0, s1, expected) in [(0u32, 1u32, 10u32), (0, 0, 10), (0, 2, 10), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn nested_failing_branches_in_a_synthetic_loop_share_one_ladder() {
    // Block 2's arm and block 4's arm both reconverge at the latch 7,
    // which blocks 1, 2 and 4 all reach, so the failing branch at 2 is a
    // ladder whose steps contain the failing branch at 4.
    //   if (s0 != 0) goto M ; do { s5 += 1 ;
    //   if (s1 == 0) goto L ; if (s4 == 1) { if (s1 == 1) s5 += 10 } ;
    //   L: s4 += 1 } while (s4 != 3) ; M: store s5
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(15),      // 3: -> M (19)
        s_add_u32_imm(5, 5, 1),  // 4: H
        s_branch(0),             // 5: -> P1 (6)
        s_cmp_eq_imm(1, 0),      // 6: P1
        s_cbranch_scc1(8),       // 7: -> L (16)
        s_cmp_eq_imm(4, 1),      // 8: X
        s_cbranch_scc1(1),       // 9: -> Y (11)
        s_branch(5),             // 10: -> L (16)
        s_cmp_eq_imm(1, 1),      // 11: Y
        s_cbranch_scc1(1),       // 12: -> A (14)
        s_branch(2),             // 13: -> L (16)
        s_add_u32_imm(5, 5, 10), // 14: A
        s_branch(0),             // 15: -> L (16)
        s_add_u32_imm(4, 4, 1),  // 16: L
        s_cmp_lg_imm(4, 3),      // 17
        s_cbranch_scc1(-15),     // 18: -> H (4)
        0x7E00_0205,             // 19: M (STORE_S5)
        0x7E02_0280,             // 20
        0xDC70_8000,             // 21
        0x0002_0001,             // 22
        S_ENDPGM,                // 23
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1, "{:?}", plan.ladders);
    let module = emit_split("ladder_in_synthetic_loop_nested", &program);
    for (s0, s1, expected) in [(0u32, 0u32, 3u32), (0, 1, 13), (1, 0, 0), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn an_exec_guarded_ladder_in_a_synthetic_loop_executes() {
    // The reduced shape with a narrowed EXEC mask: only lanes whose thread
    // id is the push key (s2) write v1 (each iteration adds 1 at H, and
    // the ladder step A sets 17 on the second iteration); the other lanes
    // keep 0. A skipped loop (s3 != 0) stores 0 on every lane. The merge
    // block restores EXEC before the store, as in the demo programs.
    let words: Vec<u32> = vec![
        0x3404_0082,            // 0: v_lshlrev_b32 v2, 2, v0
        0xBE8C_047E,            // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,            // 2: v_mov_b32 v1, 0
        s_mov_imm(5, 0),        // 3: s_mov_b32 s5, 0
        0xBF06_8003,            // 4: s_cmp_eq_u32 s3, 0
        s_cbranch_scc0(13),     // 5: -> R (19)
        0x7DA4_0002,            // 6: H: v_cmpx_eq_u32 s2, v0
        0x4A02_0281,            // 7: v_add_nc_u32 v1, v1, 1
        s_branch(0),            // 8: -> B2 (9)
        s_cmp_eq_imm(5, 0),     // 9: B2
        s_cbranch_scc1(5),      // 10: -> L (16)
        s_cmp_eq_imm(5, 1),     // 11: B3
        s_cbranch_scc1(1),      // 12: -> A (14)
        s_branch(2),            // 13: -> L (16)
        0x7E02_0291,            // 14: A: v_mov_b32 v1, 17
        s_branch(0),            // 15: -> L (16)
        s_add_u32_imm(5, 5, 1), // 16: L
        s_cmp_lg_imm(5, 3),     // 17
        s_cbranch_scc1(-13),    // 18: -> H (6)
        0xBEFE_040C,            // 19: R: s_mov_b64 exec, s[12:13]
        0xDC70_8000,            // 20: global_store_dword v2, v1, s[0:1]
        0x0000_0102,            // 21
        S_ENDPGM,               // 22
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_compute(&program, &thread_id_io(&program), 4, [32, 1, 1]).expect("emit");
    dump_module("ladder_in_synthetic_loop_exec_guarded", &module.words);
    for (key, skip, lane_value) in [(12u32, 0u32, 18u32), (12, 1, 0), (1000, 0, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key, skip], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane as u32 == key { lane_value } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} skip {skip} lane {lane}"
            );
        }
    }
}

#[test]
fn a_ladder_exit_to_a_multi_exit_dispatch_executes() {
    // A loop with two outside successors (M2 from the header, M1 from the
    // ladder step A): the ladder provides the dispatch selector and phi
    // inputs to the multi-exit merge (#389 Part 2b).
    let words = vec![
        s_mov_imm(4, 0),        // 0
        s_mov_imm(5, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(9),      // 3: -> M2 (13)
        s_cmp_eq_imm(5, 2),     // 4: X
        s_cbranch_scc0(2),      // 5: -> T (8)
        s_cmp_eq_imm(1, 1),     // 6: A
        s_cbranch_scc1(3),      // 7: -> M1 (11)
        s_add_u32_imm(4, 4, 1), // 8: T
        s_add_u32_imm(5, 5, 1), // 9: T
        s_branch(-9),           // 10: -> H (2)
        s_add_u32_imm(4, 4, 7), // 11: M1
        s_branch(2),            // 12: -> J (15)
        s_add_u32_imm(4, 4, 3), // 13: M2
        s_branch(0),            // 14: -> J (15)
        0x7E00_0204,            // 15: J (STORE_S4)
        0x7E02_0280,            // 16
        0xDC70_8000,            // 17
        0x0002_0001,            // 18
        S_ENDPGM,               // 19
    ];
    let program = build(&words, false);
    let module = emit_split("ladder_exit_multi_exit_dispatch", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(3), "header exit M2");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(9), "ladder exit M1");
}

#[test]
fn two_sibling_ladders_in_a_synthetic_loop_execute() {
    // Two reduced ladders in series in one synthetic-loop iteration: each
    // selection's arms reconverge at a join the block before it also
    // reaches, so each needs its own ladder (the first adds 10 on the
    // second iteration, the second adds 100 on the third).
    //   if (s0 != 0) goto M ; do { s5 += 1 ;
    //   if (s1 == 0) goto J1 ; if (s4 == 1) s5 += 10 ;
    //   J1: if (s1 == 0) goto J2 ; if (s4 == 2) s5 += 60 ;
    //   J2: s4 += 1 } while (s4 != 3) ; M: store s5
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(20),      // 3: -> M (24)
        s_add_u32_imm(5, 5, 1),  // 4: H
        s_branch(0),             // 5: -> P1 (6)
        s_cmp_eq_imm(1, 0),      // 6: P1
        s_cbranch_scc1(5),       // 7: -> J1 (13)
        s_cmp_eq_imm(4, 1),      // 8: X1
        s_cbranch_scc1(1),       // 9: -> A1 (11)
        s_branch(2),             // 10: -> J1 (13)
        s_add_u32_imm(5, 5, 10), // 11: A1
        s_branch(0),             // 12: -> J1 (13)
        s_branch(0),             // 13: J1 -> P2 (14)
        s_cmp_eq_imm(1, 0),      // 14: P2
        s_cbranch_scc1(5),       // 15: -> J2 (21)
        s_cmp_eq_imm(4, 2),      // 16: X2
        s_cbranch_scc1(1),       // 17: -> A2 (19)
        s_branch(2),             // 18: -> J2 (21)
        s_add_u32_imm(5, 5, 60), // 19: A2
        s_branch(0),             // 20: -> J2 (21)
        s_add_u32_imm(4, 4, 1),  // 21: J2
        s_cmp_lg_imm(4, 3),      // 22
        s_cbranch_scc1(-20),     // 23: -> H (4)
        0x7E00_0205,             // 24: M (STORE_S5)
        0x7E02_0280,             // 25
        0xDC70_8000,             // 26
        0x0002_0001,             // 27
        S_ENDPGM,                // 28
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 2, "{:?}", plan.ladders);
    let module = emit_split("ladder_in_synthetic_loop_siblings", &program);
    for (s0, s1, expected) in [(0u32, 0u32, 3u32), (0, 1, 73), (1, 0, 0), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}
