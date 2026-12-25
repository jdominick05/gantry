//! In-loop all-exit selections and unreachable multi-exit inner loops.

use super::*;

#[test]
fn in_loop_all_exit_selection_with_inner_multi_exit_loop_executes() {
    // Issue #81: all-exit selection inside a synthetic multi-exit outer loop
    // where arm A exits to Continue(outer)/Merge(outer) and arm B contains an
    // inner multi-exit loop whose join exits to Continue(outer)/Merge(outer).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(6, 0),         //  2: s6 = 0 (inner counter)
        s_add_u32_imm(4, 4, 1),  //  3: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E1
        s_cbranch_scc1(22),      //  5: -> E1 (28)
        s_cmp_eq_imm(0, 0),      //  6: SelH: if s0 == 0 goto ArmB else ArmA
        s_cbranch_scc1(4),       //  7: -> ArmB (12)
        s_add_u32_imm(5, 5, 1),  //  8: ArmA: s5 += 1
        s_cmp_eq_imm(1, 0),      //  9: if s1 == 0 goto E1
        s_cbranch_scc1(17),      // 10: -> E1 (28)
        s_branch(-9),            // 11: -> H (3)
        s_mov_imm(6, 0),         // 12: ArmB: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 13: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 14: if s6 == 2 goto I1
        s_cbranch_scc1(4),       // 15: -> I1 (20)
        s_add_u32_imm(5, 5, 10), // 16: IL: s5 += 10
        s_cmp_eq_imm(1, 0),      // 17: if s1 == 0 goto I2
        s_cbranch_scc1(3),       // 18: -> I2 (22)
        s_branch(-7),            // 19: -> IH (13)
        s_add_u32_imm(5, 5, 2),  // 20: I1: s5 += 2
        s_branch(2),             // 21: -> IJ (24)
        s_add_u32_imm(5, 5, 5),  // 22: I2: s5 += 5
        s_branch(0),             // 23: -> IJ (24)
        s_add_u32_imm(5, 5, 3),  // 24: IJ: s5 += 3
        s_cmp_eq_imm(4, 2),      // 25: if s4 == 2 goto E2
        s_cbranch_scc1(3),       // 26: -> E2 (30)
        s_branch(-25),           // 27: -> H (3)
        s_add_u32_imm(5, 5, 40), // 28: E1: s5 += 40
        s_branch(2),             // 29: -> J (32)
        s_add_u32_imm(5, 5, 60), // 30: E2: s5 += 60
        s_branch(0),             // 31: -> J (32)
    ];
    words.extend(STORE_S5); // 32..36
    words.push(S_ENDPGM); // 36
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.merges.iter().any(|m| m.selection_x && m.to_unreachable),
        "expected to_unreachable synthetic selection merge: {:?}",
        plan.merges
    );
    let module = emit_split("in_loop_all_exit_sel_inner_multi_exit", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for synthetic selection merge"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(41));
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(42));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(96));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(90));
}

#[test]
fn in_loop_all_exit_selection_in_ordinary_loop_executes() {
    // Issue #81: all-exit selection inside an ordinary single-exit loop.
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_add_u32_imm(4, 4, 1),  //  2: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  3: if s4 == 3 goto M
        s_cbranch_scc1(8),       //  4: -> M (13)
        s_cmp_eq_imm(0, 0),      //  5: SelH: if s0 == 0 goto ArmB else ArmA
        s_cbranch_scc1(2),       //  6: -> ArmB (9)
        s_add_u32_imm(5, 5, 1),  //  7: ArmA: s5 += 1; continue
        s_branch(-7),            //  8: -> H (2)
        s_add_u32_imm(5, 5, 10), //  9: ArmB: s5 += 10; if s1 == 0 break else continue
        s_cmp_eq_imm(1, 0),      // 10
        s_cbranch_scc1(1),       // 11: -> M (13)
        s_branch(-11),           // 12: -> H (2)
    ];
    words.extend(STORE_S5); // 13..17
    words.push(S_ENDPGM); // 17
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(!plan.loops[0].synthetic, "outer loop must remain ordinary");
    let module = emit_split("in_loop_all_exit_sel_ordinary_loop", &prog);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(2));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(10));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(20));
}

#[test]
fn nested_all_exit_selections_inside_loop_execute() {
    // Issue #81: nested all-exit selections inside a synthetic multi-exit loop.
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_mov_imm(6, 0),         //  2: s6 = 0
        s_add_u32_imm(4, 4, 1),  //  3: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E1
        s_cbranch_scc1(26),      //  5: -> E1 (32)
        s_cmp_eq_imm(0, 0),      //  6: SelOuter: if s0 == 0 goto ArmC else SelInner
        s_cbranch_scc1(20),      //  7: -> ArmC (28)
        s_cmp_eq_imm(1, 0),      //  8: SelInner: if s1 == 0 goto ArmA else ArmB
        s_cbranch_scc1(2),       //  9: -> ArmA (12)
        s_add_u32_imm(5, 5, 1),  // 10: ArmB: s5 += 1; continue H
        s_branch(-9),            // 11: -> H (3)
        s_mov_imm(6, 0),         // 12: ArmA: inner multi-exit loop
        s_add_u32_imm(6, 6, 1),  // 13: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 14: if s6 == 2 goto I1
        s_cbranch_scc1(4),       // 15: -> I1 (20)
        s_add_u32_imm(5, 5, 10), // 16: IL: s5 += 10
        s_cmp_eq_imm(4, 1),      // 17: if s4 == 1 goto I2
        s_cbranch_scc1(3),       // 18: -> I2 (22)
        s_branch(-7),            // 19: -> IH (13)
        s_add_u32_imm(5, 5, 2),  // 20: I1: s5 += 2
        s_branch(2),             // 21: -> IJ (24)
        s_add_u32_imm(5, 5, 5),  // 22: I2: s5 += 5
        s_branch(0),             // 23: -> IJ (24)
        s_add_u32_imm(5, 5, 3),  // 24: IJ: s5 += 3
        s_cmp_eq_imm(4, 2),      // 25: if s4 == 2 goto E2
        s_cbranch_scc1(7),       // 26: -> E2 (34)
        s_branch(-25),           // 27: -> H (3)
        s_add_u32_imm(5, 5, 20), // 28: ArmC: s5 += 20; if s1 == 0 break E1 else continue H
        s_cmp_eq_imm(1, 0),      // 29
        s_cbranch_scc1(1),       // 30: -> E1 (32)
        s_branch(-29),           // 31: -> H (3)
        s_add_u32_imm(5, 5, 40), // 32: E1: s5 += 40
        s_branch(2),             // 33: -> J (36)
        s_add_u32_imm(5, 5, 60), // 34: E2: s5 += 60
        s_branch(0),             // 35: -> J (36)
    ];
    words.extend(STORE_S5); // 36..40
    words.push(S_ENDPGM); // 40
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    let unreach_count = plan
        .merges
        .iter()
        .filter(|m| m.selection_x && m.to_unreachable)
        .count();
    assert_eq!(
        unreach_count, 2,
        "expected both SelOuter and SelInner to get to_unreachable merges: {:?}",
        plan.merges
    );
    let module = emit_split("nested_all_exit_sel_inside_loop", &prog);
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(42));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(93));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(80));
}

#[test]
fn in_loop_multi_exit_inner_in_synthetic_outer_executes() {
    // Issue #82 acceptance test 1: multi-exit inner loop inside a multi-exit
    // synthetic outer loop where both inner dispatch arms branch to BOTH
    // Continue(outer) and Merge(outer), with live SSA values defined in the
    // inner loop body (s7, not inner header) AND in the inner dispatch arms
    // (s5) feeding outer's header phis AND outer's post-loop exit blocks.
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(7, 3),         //  2: s7 = 3 (live value updated in inner body)
        s_add_u32_imm(4, 4, 1),  //  3: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E0
        s_cbranch_scc1(18),      //  5: -> E0 (24)
        s_mov_imm(6, 0),         //  6: B2: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  //  7: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      //  8: if s6 == 2 goto ArmB
        s_cbranch_scc1(4),       //  9: -> ArmB (14)
        s_add_u32(7, 7, 4),      // 10: IL: s7 = s7 + s4 (defined in inner body, NOT IH!)
        s_cmp_eq_imm(0, 0),      // 11: if s0 == 0 goto ArmA
        s_cbranch_scc1(6),       // 12: -> ArmA (19)
        s_branch(-7),            // 13: -> IH (7)
        s_add_u32(5, 5, 7),      // 14: ArmB: s5 = s5 + s7
        s_add_u32_imm(5, 5, 10), // 15: s5 += 10
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto E2
        s_cbranch_scc1(11),      // 17: -> E2 (29)
        s_branch(-16),           // 18: -> OH (3) = Continue(outer)
        s_add_u32(5, 5, 7),      // 19: ArmA: s5 = s5 + s7
        s_add_u32_imm(5, 5, 20), // 20: s5 += 20
        s_cmp_eq_imm(1, 1),      // 21: if s1 == 1 goto E1
        s_cbranch_scc1(3),       // 22: -> E1 (26)
        s_branch(-21),           // 23: -> OH (3) = Continue(outer)
        s_add_u32_imm(5, 5, 40), // 24: E0: s5 += 40
        s_branch(6),             // 25: -> J (32)
        s_add_u32(5, 5, 7),      // 26: E1: s5 = s5 + s7 (uses s7 from IL and s5 from ArmA)
        s_add_u32_imm(5, 5, 55), // 27: s5 += 55
        s_branch(3),             // 28: -> J (32)
        s_add_u32(5, 5, 7),      // 29: E2: s5 = s5 + s7 (uses s7 from IL and s5 from ArmB)
        s_add_u32_imm(5, 5, 60), // 30: s5 += 60
        s_branch(0),             // 31: -> J (32)
    ];
    words.extend(STORE_S5); // 32..36
    words.push(S_ENDPGM); // 36
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.loops.iter().any(|lp| lp.synthetic && lp.successors.len() >= 2),
        "expected synthetic multi-exit outer loop: {:?}",
        plan.loops
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("in_loop_multi_exit_inner_in_synthetic_outer", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_multi_exit_inner_in_synthetic_outer",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [(0, 1, 83), (0, 0, 90), (1, 0, 78), (1, 1, 70)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn in_loop_multi_exit_inner_in_ordinary_outer_executes() {
    // Issue #82 acceptance test 2: multi-exit inner loop inside an ordinary
    // single-exit outer loop where both inner dispatch arms branch to
    // Continue(outer) and Merge(outer).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_mov_imm(7, 3),         //  2: s7 = 3
        s_add_u32_imm(4, 4, 1),  //  3: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto M
        s_cbranch_scc1(18),      //  5: -> M (24)
        s_mov_imm(6, 0),         //  6: B2: s6 = 0
        s_add_u32_imm(6, 6, 1),  //  7: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      //  8: if s6 == 2 goto ArmB
        s_cbranch_scc1(4),       //  9: -> ArmB (14)
        s_add_u32(7, 7, 4),      // 10: IL: s7 = s7 + s4
        s_cmp_eq_imm(0, 0),      // 11: if s0 == 0 goto ArmA
        s_cbranch_scc1(6),       // 12: -> ArmA (19)
        s_branch(-7),            // 13: -> IH (7)
        s_add_u32(5, 5, 7),      // 14: ArmB: s5 = s5 + s7
        s_add_u32_imm(5, 5, 10), // 15: s5 += 10
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto M
        s_cbranch_scc1(6),       // 17: -> M (24)
        s_branch(-16),           // 18: -> OH (3)
        s_add_u32(5, 5, 7),      // 19: ArmA: s5 = s5 + s7
        s_add_u32_imm(5, 5, 20), // 20: s5 += 20
        s_cmp_eq_imm(1, 1),      // 21: if s1 == 1 goto M
        s_cbranch_scc1(1),       // 22: -> M (24)
        s_branch(-21),           // 23: -> OH (3)
        s_add_u32(5, 5, 7),      // 24: M: s5 = s5 + s7
        s_add_u32_imm(5, 5, 40), // 25: s5 += 40
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        !plan.loops[0].synthetic,
        "outer loop must remain ordinary: {:?}",
        plan.loops
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("in_loop_multi_exit_inner_in_ordinary_outer", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_multi_exit_inner_in_ordinary_outer",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [(0, 1, 68), (0, 0, 96), (1, 0, 58), (1, 1, 76)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn outer_selection_x_with_in_loop_multi_exit_inner_executes() {
    // Issue #88: guard chain b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, b3
    // with synthetic selection_x in front of exit, whose b3 body contains a
    // synthetic multi-exit L_outer with an in-loop all-exit L_inner (#82).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: b0: s5 = 0
        s_cmp_eq_imm(0, 1),      //  1: if s0 == 1 goto exit (42)
        s_cbranch_scc1(39),      //  2: -> exit (42)
        s_add_u32_imm(5, 5, 1),  //  3: b1: s5 = 1
        s_cmp_eq_imm(0, 2),      //  4: if s0 == 2 goto exit (42)
        s_cbranch_scc1(36),      //  5: -> exit (42)
        s_add_u32_imm(5, 5, 2),  //  6: b2: s5 = 3
        s_cmp_eq_imm(0, 3),      //  7: if s0 == 3 goto exit (42)
        s_cbranch_scc1(33),      //  8: -> exit (42)
        s_mov_imm(4, 0),         //  9: b3: s4 = 0 (outer counter)
        s_mov_imm(7, 3),         // 10: s7 = 3 (live value updated in inner body)
        s_add_u32_imm(4, 4, 1),  // 11: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      // 12: if s4 == 3 goto E0 (32)
        s_cbranch_scc1(18),      // 13: -> E0 (32)
        s_mov_imm(6, 0),         // 14: B_in: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  // 15: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 16: if s6 == 2 goto ArmB (22)
        s_cbranch_scc1(4),       // 17: -> ArmB (22)
        s_add_u32(7, 7, 4),      // 18: IL: s7 = s7 + s4
        s_cmp_eq_imm(0, 0),      // 19: if s0 == 0 goto ArmA (27)
        s_cbranch_scc1(6),       // 20: -> ArmA (27)
        s_branch(-7),            // 21: -> IH (15)
        s_add_u32(5, 5, 7),      // 22: ArmB: s5 = s5 + s7
        s_add_u32_imm(5, 5, 10), // 23: s5 += 10
        s_cmp_eq_imm(1, 0),      // 24: if s1 == 0 goto E2 (37)
        s_cbranch_scc1(11),      // 25: -> E2 (37)
        s_branch(-16),           // 26: -> OH (11)
        s_add_u32(5, 5, 7),      // 27: ArmA: s5 = s5 + s7
        s_add_u32_imm(5, 5, 20), // 28: s5 += 20
        s_cmp_eq_imm(1, 1),      // 29: if s1 == 1 goto E1 (34)
        s_cbranch_scc1(3),       // 30: -> E1 (34)
        s_branch(-21),           // 31: -> OH (11)
        s_add_u32_imm(5, 5, 40), // 32: E0: s5 += 40
        s_branch(6),             // 33: -> J (40)
        s_add_u32(5, 5, 7),      // 34: E1: s5 = s5 + s7
        s_add_u32_imm(5, 5, 55), // 35: s5 += 55
        s_branch(3),             // 36: -> J (40)
        s_add_u32(5, 5, 7),      // 37: E2: s5 = s5 + s7
        s_add_u32_imm(5, 5, 60), // 38: s5 += 60
        s_branch(0),             // 39: -> J (40)
        s_add_u32_imm(5, 5, 5),  // 40: J: s5 += 5
        s_branch(0),             // 41: -> exit (42)
    ];
    words.extend(STORE_S5); // 42..46
    words.push(S_ENDPGM); // 46
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.merges
            .iter()
            .any(|m| m.selection_x && !m.to_return && !m.to_unreachable),
        "expected non-to_return, non-to_unreachable outer selection_x: {:?}",
        plan.merges
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("outer_selx_in_loop_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv("outer_selx_in_loop_multi_exit_inner", &module.words);
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [
        (1, 0, 0),
        (2, 0, 1),
        (3, 0, 3),
        (0, 1, 91),
        (0, 0, 98),
        (4, 0, 86),
        (4, 1, 78),
    ] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn in_loop_ladder_with_unreachable_multi_exit_inner_executes() {
    // Issue #92 acceptance test 1: synthetic multi-exit L_outer containing an
    // acyclic selection diamond H whose arms share B_done (exits to E1 and
    // Continue(L_outer)) and B_run -> L_inner (to_unreachable multi-exit inner
    // loop), plus an ordinary inner loop in arm B. Diamond steps feed L_inner's
    // header phis (s7, s8), and L_inner + its arms feed L_outer's header phis
    // and exit blocks (E1 shared with B_done, E2).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (acc)
        s_mov_imm(7, 3),         //  2: s7 = 3 (live value updated in diamond & inner)
        s_mov_imm(8, 0),         //  3: s8 = 0 (diamond -> inner header phi)
        s_add_u32_imm(4, 4, 1),  //  4: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  5: if s4 == 3 goto E0 (50)
        s_cbranch_scc1(43),      //  6: -> E0 (50)
        s_cmp_eq_imm(0, 0),      //  7: H: if s0 == 0 goto A (19); else B (9)
        s_cbranch_scc1(10),      //  8: -> A (19)
        s_mov_imm(9, 0),         //  9: B: s9 = 0
        s_add_u32_imm(9, 9, 1),  // 10: OL: s9 += 1
        s_add_u32_imm(7, 7, 1),  // 11: s7 += 1
        s_cmp_eq_imm(9, 2),      // 12: if s9 == 2 goto B_after (15)
        s_cbranch_scc1(1),       // 13: -> B_after (15)
        s_branch(-5),            // 14: -> OL (10)
        s_add_u32_imm(8, 4, 3),  // 15: B_after: s8 = s4 + 3
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto B_run (29); else B_done (24)
        s_cbranch_scc1(11),      // 17: -> B_run (29)
        s_branch(5),             // 18: -> B_done (24)
        s_add_u32_imm(7, 7, 2),  // 19: A: s7 += 2
        s_add_u32_imm(8, 4, 1),  // 20: s8 = s4 + 1
        s_cmp_eq_imm(1, 0),      // 21: if s1 == 0 goto B_run (29); else B_done (24)
        s_cbranch_scc1(6),       // 22: -> B_run (29)
        s_branch(0),             // 23: -> B_done (24)
        s_add_u32(5, 5, 7),      // 24: B_done: s5 += s7
        s_add_u32_imm(5, 5, 5),  // 25: s5 += 5
        s_cmp_eq_imm(0, 0),      // 26: if s0 == 0 goto E1 (52); else OH (4)
        s_cbranch_scc1(24),      // 27: -> E1 (52)
        s_branch(-25),           // 28: -> OH (4)
        s_mov_imm(6, 0),         // 29: B_run: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 30: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 31: if s6 == 2 goto ArmB (38)
        s_cbranch_scc1(5),       // 32: -> ArmB (38)
        s_add_u32(7, 7, 4),      // 33: IL: s7 += s4
        s_add_u32(8, 8, 6),      // 34: s8 += s6
        s_cmp_eq_imm(0, 0),      // 35: if s0 == 0 goto ArmA (44)
        s_cbranch_scc1(7),       // 36: -> ArmA (44)
        s_branch(-8),            // 37: -> IH (30)
        s_add_u32(5, 5, 7),      // 38: ArmB: s5 += s7
        s_add_u32(5, 5, 8),      // 39: s5 += s8
        s_add_u32_imm(5, 5, 10), // 40: s5 += 10
        s_cmp_eq_imm(4, 2),      // 41: if s4 == 2 goto E2 (55)
        s_cbranch_scc1(12),      // 42: -> E2 (55)
        s_branch(-40),           // 43: -> OH (4)
        s_add_u32(5, 5, 7),      // 44: ArmA: s5 += s7
        s_add_u32(5, 5, 8),      // 45: s5 += s8
        s_add_u32_imm(5, 5, 20), // 46: s5 += 20
        s_cmp_eq_imm(4, 2),      // 47: if s4 == 2 goto E1 (52)
        s_cbranch_scc1(3),       // 48: -> E1 (52)
        s_branch(-46),           // 49: -> OH (4)
        s_add_u32_imm(5, 5, 40), // 50: E0: s5 += 40
        s_branch(6),             // 51: -> J (58)
        s_add_u32(5, 5, 7),      // 52: E1: s5 += s7
        s_add_u32_imm(5, 5, 55), // 53: s5 += 55
        s_branch(3),             // 54: -> J (58)
        s_add_u32(5, 5, 7),      // 55: E2: s5 += s7
        s_add_u32_imm(5, 5, 60), // 56: s5 += 60
        s_branch(0),             // 57: -> J (58)
    ];
    words.extend(STORE_S5); // 58..62
    words.push(S_ENDPGM); // 62
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.ladders.iter().any(|l| l
            .steps
            .iter()
            .any(|s| matches!(*s, crate::cfg::LadderStep::Loop(c) if plan.loops[c].synthetic && plan.loops[c].successors.len() > 1))),
        "expected synthetic multi-exit loop as LadderStep::Loop: {:?}",
        plan.ladders
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("in_loop_ladder_with_unreachable_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_ladder_with_unreachable_multi_exit_inner",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [(0, 0, 128), (0, 1, 70), (1, 0, 117), (1, 1, 62)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn in_loop_ladder_sole_path_unreachable_multi_exit_inner_executes() {
    // Issue #92 acceptance test 2: sole-path case where two to_unreachable
    // multi-exit inner loops inside a 0-exit ladder H are the ONLY paths from
    // L_outer reaching Continue(L_outer) / Merge(L_outer).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_mov_imm(7, 3),         //  2: s7 = 3
        s_add_u32_imm(4, 4, 1),  //  3: OH/H: s4 += 1
        s_cmp_eq_imm(0, 0),      //  4: if s0 == 0 goto A (10); else B (6)
        s_cbranch_scc1(4),       //  5: -> A (10)
        s_add_u32_imm(7, 7, 5),  //  6: B: s7 += 5
        s_cmp_eq_imm(1, 0),      //  7: if s1 == 0 goto Run1 (14); else Run2 (32)
        s_cbranch_scc1(5),       //  8: -> Run1 (14)
        s_branch(22),            //  9: -> Run2 (32)
        s_add_u32_imm(7, 7, 2),  // 10: A: s7 += 2
        s_cmp_eq_imm(1, 0),      // 11: if s1 == 0 goto Run1 (14); else Run2 (32)
        s_cbranch_scc1(1),       // 12: -> Run1 (14)
        s_branch(18),            // 13: -> Run2 (32)
        s_mov_imm(6, 0),         // 14: Run1: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 15: IH1: s6 += 1
        s_cmp_eq_imm(6, 2),      // 16: if s6 == 2 goto B1 (22)
        s_cbranch_scc1(4),       // 17: -> B1 (22)
        s_add_u32(7, 7, 4),      // 18: IL1: s7 += s4
        s_cmp_eq_imm(0, 0),      // 19: if s0 == 0 goto A1 (27)
        s_cbranch_scc1(6),       // 20: -> A1 (27)
        s_branch(-7),            // 21: -> IH1 (15)
        s_add_u32(5, 5, 7),      // 22: B1: s5 += s7
        s_add_u32_imm(5, 5, 10), // 23: s5 += 10
        s_cmp_eq_imm(4, 2),      // 24: if s4 == 2 goto E2 (52)
        s_cbranch_scc1(26),      // 25: -> E2 (52)
        s_branch(-24),           // 26: -> OH (3)
        s_add_u32(5, 5, 7),      // 27: A1: s5 += s7
        s_add_u32_imm(5, 5, 20), // 28: s5 += 20
        s_cmp_eq_imm(4, 2),      // 29: if s4 == 2 goto E1 (50)
        s_cbranch_scc1(19),      // 30: -> E1 (50)
        s_branch(-29),           // 31: -> OH (3)
        s_mov_imm(6, 0),         // 32: Run2: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 33: IH2: s6 += 1
        s_cmp_eq_imm(6, 2),      // 34: if s6 == 2 goto B2 (40)
        s_cbranch_scc1(4),       // 35: -> B2 (40)
        s_add_u32(7, 7, 4),      // 36: IL2: s7 += s4
        s_cmp_eq_imm(0, 0),      // 37: if s0 == 0 goto A2 (45)
        s_cbranch_scc1(6),       // 38: -> A2 (45)
        s_branch(-7),            // 39: -> IH2 (33)
        s_add_u32(5, 5, 7),      // 40: B2: s5 += s7
        s_add_u32_imm(5, 5, 30), // 41: s5 += 30
        s_cmp_eq_imm(4, 2),      // 42: if s4 == 2 goto E2 (52)
        s_cbranch_scc1(8),       // 43: -> E2 (52)
        s_branch(-42),           // 44: -> OH (3)
        s_add_u32(5, 5, 7),      // 45: A2: s5 += s7
        s_add_u32_imm(5, 5, 40), // 46: s5 += 40
        s_cmp_eq_imm(4, 2),      // 47: if s4 == 2 goto E1 (50)
        s_cbranch_scc1(1),       // 48: -> E1 (50)
        s_branch(-47),           // 49: -> OH (3)
        s_add_u32_imm(5, 5, 55), // 50: E1: s5 += 55
        s_branch(2),             // 51: -> J (54)
        s_add_u32_imm(5, 5, 60), // 52: E2: s5 += 60
        s_branch(0),             // 53: -> J (54)
    ];
    words.extend(STORE_S5); // 54..58
    words.push(S_ENDPGM); // 58
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.ladders.iter().any(|l| l.exits.is_empty()
            && l.steps
                .iter()
                .any(|s| matches!(*s, crate::cfg::LadderStep::Loop(c) if plan.loops[c].synthetic && plan.loops[c].successors.len() > 1))),
        "expected 0-exit ladder with unreachable multi-exit loop: {:?}",
        plan.ladders
    );
    let module = emit_split("in_loop_ladder_sole_path_unreachable_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_ladder_sole_path_unreachable_multi_exit_inner",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    // (0,0): s4=1: s7=5->6, A1: s5=26; s4=2: s7=8->10, A1: s5=56; E1: 111
    // (0,1): s4=1: s7=5->6, A2: s5=46; s4=2: s7=8->10, A2: s5=96; E1: 151
    // (1,0): s4=1: s7=8->9, B1: s5=19; s4=2: s7=14->16, B1: s5=45; E2: 105
    // (1,1): s4=1: s7=8->9, B2: s5=39; s4=2: s7=14->16, B2: s5=85; E2: 145
    for (s0, s1, expected) in [(0, 0, 111), (0, 1, 151), (1, 0, 105), (1, 1, 145)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn outer_selection_x_with_in_loop_ladder_unreachable_multi_exit_inner_executes() {
    // Issue #118: top-level multi-guard early-return chain
    // (b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, b3) forming outer
    // selection_x regions enclosing L_outer (synthetic multi-exit with join J
    // -> exit), which contains a diamond ladder H with an in-loop
    // to_unreachable multi-exit LadderStep::Loop(L_inner) and exits to
    // Continue(L_outer) / Merge(L_outer).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: b0: s5 = 0
        s_cmp_eq_imm(0, 1),      //  1: if s0 == 1 goto exit (68)
        s_cbranch_scc1(65),      //  2: -> exit (68)
        s_add_u32_imm(5, 5, 1),  //  3: b1: s5 = 1
        s_cmp_eq_imm(0, 2),      //  4: if s0 == 2 goto exit (68)
        s_cbranch_scc1(62),      //  5: -> exit (68)
        s_add_u32_imm(5, 5, 2),  //  6: b2: s5 = 3
        s_cmp_eq_imm(0, 3),      //  7: if s0 == 3 goto exit (68)
        s_cbranch_scc1(59),      //  8: -> exit (68)
        s_mov_imm(4, 0),         //  9: b3: s4 = 0 (outer counter)
        s_mov_imm(7, 3),         // 10: s7 = 3 (live value updated in diamond & inner)
        s_mov_imm(8, 0),         // 11: s8 = 0 (diamond -> inner header phi)
        s_add_u32_imm(4, 4, 1),  // 12: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      // 13: if s4 == 3 goto E0 (58)
        s_cbranch_scc1(43),      // 14: -> E0 (58)
        s_cmp_eq_imm(0, 0),      // 15: H: if s0 == 0 goto A (27); else B (17)
        s_cbranch_scc1(10),      // 16: -> A (27)
        s_mov_imm(9, 0),         // 17: B: s9 = 0
        s_add_u32_imm(9, 9, 1),  // 18: OL: s9 += 1
        s_add_u32_imm(7, 7, 1),  // 19: s7 += 1
        s_cmp_eq_imm(9, 2),      // 20: if s9 == 2 goto B_after (23)
        s_cbranch_scc1(1),       // 21: -> B_after (23)
        s_branch(-5),            // 22: -> OL (18)
        s_add_u32_imm(8, 4, 3),  // 23: B_after: s8 = s4 + 3
        s_cmp_eq_imm(1, 0),      // 24: if s1 == 0 goto B_run (37); else B_done (32)
        s_cbranch_scc1(11),      // 25: -> B_run (37)
        s_branch(5),             // 26: -> B_done (32)
        s_add_u32_imm(7, 7, 2),  // 27: A: s7 += 2
        s_add_u32_imm(8, 4, 1),  // 28: s8 = s4 + 1
        s_cmp_eq_imm(1, 0),      // 29: if s1 == 0 goto B_run (37); else B_done (32)
        s_cbranch_scc1(6),       // 30: -> B_run (37)
        s_branch(0),             // 31: -> B_done (32)
        s_add_u32(5, 5, 7),      // 32: B_done: s5 += s7
        s_add_u32_imm(5, 5, 5),  // 33: s5 += 5
        s_cmp_eq_imm(0, 0),      // 34: if s0 == 0 goto E1 (60); else OH (12)
        s_cbranch_scc1(24),      // 35: -> E1 (60)
        s_branch(-25),           // 36: -> OH (12)
        s_mov_imm(6, 0),         // 37: B_run: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 38: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 39: if s6 == 2 goto ArmB (46)
        s_cbranch_scc1(5),       // 40: -> ArmB (46)
        s_add_u32(7, 7, 4),      // 41: IL: s7 += s4
        s_add_u32(8, 8, 6),      // 42: s8 += s6
        s_cmp_eq_imm(0, 0),      // 43: if s0 == 0 goto ArmA (52)
        s_cbranch_scc1(7),       // 44: -> ArmA (52)
        s_branch(-8),            // 45: -> IH (38)
        s_add_u32(5, 5, 7),      // 46: ArmB: s5 += s7
        s_add_u32(5, 5, 8),      // 47: s5 += s8
        s_add_u32_imm(5, 5, 10), // 48: s5 += 10
        s_cmp_eq_imm(4, 2),      // 49: if s4 == 2 goto E2 (63)
        s_cbranch_scc1(12),      // 50: -> E2 (63)
        s_branch(-40),           // 51: -> OH (12)
        s_add_u32(5, 5, 7),      // 52: ArmA: s5 += s7
        s_add_u32(5, 5, 8),      // 53: s5 += s8
        s_add_u32_imm(5, 5, 20), // 54: s5 += 20
        s_cmp_eq_imm(4, 2),      // 55: if s4 == 2 goto E1 (60)
        s_cbranch_scc1(3),       // 56: -> E1 (60)
        s_branch(-46),           // 57: -> OH (12)
        s_add_u32_imm(5, 5, 40), // 58: E0: s5 += 40
        s_branch(6),             // 59: -> J (66)
        s_add_u32(5, 5, 7),      // 60: E1: s5 += s7
        s_add_u32_imm(5, 5, 55), // 61: s5 += 55
        s_branch(3),             // 62: -> J (66)
        s_add_u32(5, 5, 7),      // 63: E2: s5 += s7
        s_add_u32_imm(5, 5, 60), // 64: s5 += 60
        s_branch(0),             // 65: -> J (66)
        s_add_u32_imm(5, 5, 5),  // 66: J: s5 += 5
        s_branch(0),             // 67: -> exit (68)
    ];
    words.extend(STORE_S5); // 68..72
    words.push(S_ENDPGM); // 72
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.merges
            .iter()
            .filter(|m| m.selection_x && !m.to_return && !m.to_unreachable)
            .count()
            >= 2,
        "expected outer guard chain selection_x merges: {:?}",
        plan.merges
    );
    assert!(
        plan.ladders.iter().any(|l| l
            .steps
            .iter()
            .any(|s| matches!(*s, crate::cfg::LadderStep::Loop(c) if plan.loops[c].synthetic && plan.loops[c].successors.len() > 1))),
        "expected synthetic multi-exit loop as LadderStep::Loop: {:?}",
        plan.ladders
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("outer_selx_in_loop_ladder_unreachable_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "outer_selx_in_loop_ladder_unreachable_multi_exit_inner",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [
        (1, 0, 0),
        (2, 0, 1),
        (3, 0, 3),
        (0, 0, 136),
        (0, 1, 78),
        (4, 0, 125),
        (4, 1, 70),
    ] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}
