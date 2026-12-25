//! Non-live carried VGPRs in ladder steps and selection arm ladders.

use super::*;

#[test]
fn non_live_carried_vgpr_defined_in_ladder_step_executes_and_validates() {
    // Regression (#389 round-3): in a multi-exit loop `L` with a Part 2b
    // ladder, step `B1` writes `v0` (`v_b1`), and `J` (variant 1) or `S0`
    // (variant 2) later overwrites `v0` without `keeps_old`. `cfg::plan` puts
    // `v_b1` into `merge.carried`, while `live_values` excludes it from `live`.
    // `multi_merge_block` must skip non-live carried values instead of naming
    // `%B1`'s unlifted value in `OpPhi` at `%h_last`.
    let j_overwrite = vec![
        s_mov_imm(4, 0),         // 0: entry
        s_mov_imm(5, 0),         // 1
        0x7E00_0280,             // 2: v_mov_b32 v0, 0
        s_cmp_eq_imm(0, 0),      // 3: H_L
        s_cbranch_scc1(10),      // 4: -> S1 (15)
        s_cmp_eq_imm(1, 0),      // 5: b0 (ladder entry)
        s_cbranch_scc1(4),       // 6: -> B2 (11)
        0x7E00_028A,             // 7: B1: v_mov_b32 v0, 10
        s_add_u32_imm(5, 5, 1),  // 8: s5 += 1
        s_cmp_eq_imm(1, 1),      // 9
        s_cbranch_scc1(6),       // 10: -> S0 (17)
        s_add_u32_imm(5, 5, 2),  // 11: B2: s5 += 2
        s_add_u32_imm(4, 4, 1),  // 12: s4 += 1
        s_cmp_lg_imm(4, 2),      // 13
        s_cbranch_scc1(-12),     // 14: -> H_L (3)
        s_add_u32_imm(5, 5, 20), // 15: S1
        s_branch(2),             // 16: -> J (19)
        s_add_u32_imm(5, 5, 10), // 17: S0
        s_branch(0),             // 18: -> J (19)
        0x7E00_0205,             // 19: J: v_mov_b32 v0, s5 (overwrites v0)
        0x7E02_0280,             // 20: v_mov_b32 v1, 0
        0xDC70_8000,             // 21: global_store_dword v1, v0, s[2:3]
        0x0002_0001,             // 22
        S_ENDPGM,                // 23
    ];
    let prog_j = build(&j_overwrite, false);
    let mod_j = emit_split("part2b_non_live_carried_j_overwrite", &prog_j);
    assert_eq!(run_cfg_shader(&mod_j, 0, 0), Some(20), "H_L -> S1");
    assert_eq!(run_cfg_shader(&mod_j, 1, 1), Some(11), "B1 -> S0");
    assert_eq!(
        run_cfg_shader(&mod_j, 1, 0),
        Some(24),
        "b0 -> B2 (2 iters) -> S1"
    );
    assert_eq!(
        run_cfg_shader(&mod_j, 1, 2),
        Some(26),
        "B1 -> B2 (2 iters) -> S1"
    );

    let s0_overwrite = vec![
        s_mov_imm(4, 0),        // 0: entry
        s_mov_imm(5, 0),        // 1
        0x7E00_0285,            // 2: v_mov_b32 v0, 5
        s_cmp_eq_imm(0, 0),     // 3: H_L
        s_cbranch_scc1(8),      // 4: -> S1 (13)
        s_cmp_eq_imm(1, 0),     // 5: b0 (ladder entry)
        s_cbranch_scc1(3),      // 6: -> B2 (10)
        0x7E00_028A,            // 7: B1: v_mov_b32 v0, 10
        s_cmp_eq_imm(1, 1),     // 8
        s_cbranch_scc1(5),      // 9: -> S0 (15)
        s_add_u32_imm(4, 4, 1), // 10: B2: s4 += 1
        s_cmp_lg_imm(4, 2),     // 11
        s_cbranch_scc1(-10),    // 12: -> H_L (3)
        0x7E00_02A8,            // 13: S1: v_mov_b32 v0, 40
        s_branch(2),            // 14: -> J (17)
        0x7E00_029E,            // 15: S0: v_mov_b32 v0, 30 (overwrites v0)
        s_branch(0),            // 16: -> J (17)
        0x7E02_0280,            // 17: J: v_mov_b32 v1, 0
        0xDC70_8000,            // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 19
        S_ENDPGM,               // 20
    ];
    let prog_s0 = build(&s0_overwrite, false);
    let mod_s0 = emit_split("part2b_non_live_carried_s0_overwrite", &prog_s0);
    assert_eq!(run_cfg_shader(&mod_s0, 0, 0), Some(40), "H_L -> S1");
    assert_eq!(run_cfg_shader(&mod_s0, 1, 1), Some(30), "B1 -> S0");
    assert_eq!(
        run_cfg_shader(&mod_s0, 1, 0),
        Some(40),
        "b0 -> B2 (2 iters) -> S1"
    );
    assert_eq!(
        run_cfg_shader(&mod_s0, 1, 2),
        Some(40),
        "B1 -> B2 (2 iters) -> S1"
    );
}

#[test]
fn a_selection_whose_arm_ladder_contains_an_ordinary_loop_executes() {
    // Mirrors `cfg.rs`: `B4` gets a synthetic `selection_x` merge in front
    // of `M`; its arm enters a ladder at `R` wholly inside `selection_region`
    // that steps through an ordinary loop (`L_ord`, merge `M_ord`) and exits
    // to `M2` in `selection_region`.
    let mut words = vec![
        s_mov_imm(5, 0),          //  0
        s_mov_imm(4, 0),          //  1
        s_mov_imm(6, 0),          //  2
        s_cmp_eq_imm(0, 0),       //  3: entry
        s_cbranch_scc1(8),        //  4: -> M (13)
        s_cmp_eq_imm(1, 0),       //  5: LH_multi
        s_cbranch_scc1(12),       //  6: -> arm (19)
        s_add_u32_imm(5, 5, 2),   //  7: body
        s_add_u32_imm(4, 4, 1),   //  8
        s_cmp_lg_imm(4, 3),       //  9
        s_cbranch_scc1(-6),       // 10: -> LH_multi (5)
        s_cmp_eq_imm(4, 3),       // 11: B4 (selection_x)
        s_cbranch_scc1(8),        // 12: -> R (21)
        s_add_u32_imm(5, 5, 50),  // 13: M
    ];
    words.extend(STORE_S5); // 14..17
    words.extend([
        S_ENDPGM,                 // 18
        s_add_u32_imm(5, 5, 7),   // 19: arm
        s_branch(-10),            // 20: -> B4 (11)
        s_cmp_eq_imm(0, 1),       // 21: R (ladder entry)
        s_cbranch_scc1(9),        // 22: -> M2 (32)
        s_add_u32_imm(5, 5, 11),  // 23: F
        s_cmp_eq_imm(1, 1),       // 24
        s_cbranch_scc0(6),        // 25: -> M2 (32)
        s_add_u32_imm(5, 5, 3),   // 26: L_ord
        s_add_u32_imm(6, 6, 1),   // 27
        s_cmp_lg_imm(6, 2),       // 28
        s_cbranch_scc1(-4),       // 29: -> L_ord (26)
        s_add_u32_imm(5, 5, 4),   // 30: M_ord
        s_branch(0),              // 31: -> M2 (32)
        s_add_u32_imm(5, 5, 20),  // 32: M2
        s_branch(-21),            // 33: -> M (13)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.ladders
            .iter()
            .any(|l| l.steps.iter().any(|s| matches!(s, crate::cfg::LadderStep::Loop(_)))),
        "arm ladder steps through ordinary loop: {:?}",
        plan.ladders
    );
    let module = emit_split("selection_arm_ladder_with_ordinary_loop", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(57), "arm -> B4 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 2), Some(76), "R -> M2 -> M");
    assert_eq!(run_cfg_shader(&module, 2, 2), Some(87), "R -> F -> M2 -> M");
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(97),
        "R -> F -> L_ord -> M_ord -> M2 -> M"
    );
}

#[test]
fn a_selection_whose_arm_ordinary_loop_contains_a_ladder_executes() {
    // Variant A: ordinary (non-synthetic) loop inside `selection_region`
    // containing a 2-exit ladder exiting to `Continue` and `Block(lp.merge)`.
    let mut words_two_exit = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: entry
        s_cbranch_scc1(8),       //  4: -> M (13)
        s_cmp_eq_imm(1, 0),      //  5: LH_multi
        s_cbranch_scc1(12),      //  6: -> arm (19)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_add_u32_imm(4, 4, 1),  //  8
        s_cmp_lg_imm(4, 3),      //  9
        s_cbranch_scc1(-6),      // 10: -> LH_multi (5)
        s_cmp_eq_imm(4, 3),      // 11: B4 (selection_x)
        s_cbranch_scc1(8),       // 12: -> L_ord (21)
        s_add_u32_imm(5, 5, 50), // 13: M
    ];
    words_two_exit.extend(STORE_S5); // 14..17
    words_two_exit.extend([
        S_ENDPGM,                 // 18
        s_add_u32_imm(5, 5, 7),   // 19: arm
        s_branch(-10),            // 20: -> B4 (11)
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header
        s_cmp_eq_imm(0, 1),       // 22: scc = (s0 == 1)
        s_cbranch_scc1(1),        // 23: -> Step1 (25)
        s_branch(5),              // 24: -> Step2 (30)
        s_add_u32_imm(5, 5, 10),  // 25: Step1
        s_cmp_eq_imm(1, 1),       // 26
        s_cbranch_scc1(1),        // 27: -> B_body (29)
        s_branch(1),              // 28: -> Step2 (30)
        s_add_u32_imm(5, 5, 3),   // 29: B_body -> fallthrough Step2? No: branch Latch (33)!
    ]);
    // Adjust 29 so B_body branches to Latch (34), Step2 at 31..33, Latch at 34..36, M_ord at 37:
    words_two_exit.truncate(21);
    words_two_exit.extend([
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header (always jumps to b0)
        s_cmp_eq_imm(0, 1),       // 22: b0 (Wait: make 21 jump to 22 so header isn't split!)
    ]);
    words_two_exit.truncate(21);
    words_two_exit.extend([
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header
        s_branch(0),              // 22: -> b0 (23)
        s_cmp_eq_imm(0, 1),       // 23: b0
        s_cbranch_scc1(1),        // 24: -> Step1 (26)
        s_branch(6),              // 25: -> Step2 (32)
        s_add_u32_imm(5, 5, 10),  // 26: Step1
        s_cmp_eq_imm(1, 1),       // 27
        s_cbranch_scc1(1),        // 28: -> B_body (30)
        s_branch(2),              // 29: -> Step2 (32)
        s_add_u32_imm(5, 5, 3),   // 30: B_body
        s_branch(3),              // 31: -> Latch (35)
        s_add_u32_imm(5, 5, 20),  // 32: Step2
        s_cmp_eq_imm(6, 1),       // 33: on iter 1 -> Latch, else -> M_ord
        s_cbranch_scc0(4),        // 34: -> M_ord (39)
        s_add_u32_imm(5, 5, 1),   // 35: Latch
        s_cmp_eq_imm(6, 2),       // 36
        s_cbranch_scc1(1),        // 37: -> M_ord (39)
        s_branch(-18),            // 38: -> L_ord (21)
        s_add_u32_imm(5, 5, 40),  // 39: M_ord
        s_branch(-28),            // 40: -> M (13)
    ]);
    // Fix offsets at 37 (`37+1-17=21`) and 40 (`40+1-28=13`) — exact!
    let prog_two = build(&words_two_exit, false);
    let plan_two = crate::cfg::plan(&prog_two).expect("structured");
    assert!(
        plan_two.ladders.iter().any(|l| {
            l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Continue(_)))
                && l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Block(_)))
        }),
        "2-exit ladder inside ordinary arm loop: {:?}",
        plan_two.ladders
    );
    let mod_two = emit_split("selection_arm_ordinary_loop_two_exit_ladder", &prog_two);
    assert_eq!(run_cfg_shader(&mod_two, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&mod_two, 1, 0), Some(57), "arm -> M");
    assert_eq!(
        run_cfg_shader(&mod_two, 1, 1),
        Some(124),
        "L_ord (Step1->B_body->Latch, then Step1->B_body->Latch->M_ord): 6 + (10+3+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_two, 1, 2),
        Some(157),
        "L_ord (Step1->Step2->Latch, then Step1->Step2->M_ord): 6 + (10+20+1) + (10+20) + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_two, 2, 1),
        Some(137),
        "L_ord (Step2->Latch, then Step2->M_ord): 6 + (20+1) + 20 + 40 + 50"
    );

    // Variant B: ordinary loop inside `selection_region` containing a 1-exit
    // ladder exiting to `Target::Block(B_in_body)` in `lp.body`.
    let mut words_body = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: entry
        s_cbranch_scc1(8),       //  4: -> M (13)
        s_cmp_eq_imm(1, 0),      //  5: LH_multi
        s_cbranch_scc1(12),      //  6: -> arm (19)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_add_u32_imm(4, 4, 1),  //  8
        s_cmp_lg_imm(4, 3),      //  9
        s_cbranch_scc1(-6),      // 10: -> LH_multi (5)
        s_cmp_eq_imm(4, 3),      // 11: B4 (selection_x)
        s_cbranch_scc1(8),       // 12: -> L_ord (21)
        s_add_u32_imm(5, 5, 50), // 13: M
    ];
    words_body.extend(STORE_S5); // 14..17
    words_body.extend([
        S_ENDPGM,                 // 18
        s_add_u32_imm(5, 5, 7),   // 19: arm
        s_branch(-10),            // 20: -> B4 (11)
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header
        s_branch(0),              // 22: -> b0 (23)
        s_cmp_eq_imm(0, 1),       // 23: b0
        s_cbranch_scc1(1),        // 24: -> Step1 (26)
        s_branch(6),              // 25: -> B_in_body (32)
        s_add_u32_imm(5, 5, 10),  // 26: Step1
        s_cmp_eq_imm(1, 1),       // 27
        s_cbranch_scc1(1),        // 28: -> T1 (30)
        s_branch(3),              // 29: -> B_in_body (32)? Wait: 29+1+2 = 32! Let's check!
        s_add_u32_imm(5, 5, 3),   // 30: T1
        s_branch(0),              // 31: -> B_in_body (32)
        s_add_u32_imm(5, 5, 4),   // 32: B_in_body (lp.body exit of ladder)
        s_cmp_lg_imm(6, 2),       // 33: latch
        s_cbranch_scc1(-14),      // 34: -> L_ord (21)? 34+1-14 = 21!
        s_add_u32_imm(5, 5, 40),  // 35: M_ord
        s_branch(-24),            // 36: -> M (13): 36+1-24 = 13!
    ]);
    words_body[29] = s_branch(2); // 29 + 1 + 2 = 32 (B_in_body)
    let prog_body = build(&words_body, false);
    let mod_body = emit_split("selection_arm_ordinary_loop_body_ladder", &prog_body);
    assert_eq!(run_cfg_shader(&mod_body, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&mod_body, 1, 0), Some(57), "arm -> M");
    assert_eq!(
        run_cfg_shader(&mod_body, 2, 1),
        Some(104),
        "b0 -> B_in_body (2 iters): 6 + 4*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_body, 1, 2),
        Some(124),
        "b0 -> Step1 -> B_in_body (2 iters): 6 + 14*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_body, 1, 1),
        Some(130),
        "b0 -> Step1 -> T1 -> B_in_body (2 iters): 6 + 17*2 + 40 + 50"
    );
}

#[test]
fn a_selection_with_multi_exit_b1_loop_and_part2b_ladder_executes() {
    // #389 Part 2c multi-exit B1 loop inside `selection_region` (`join == Some(after)`)
    // containing a #389 Part 2b ladder exiting to `Target::Merge(lp.merge)` (`S0`/`S1`).
    let mut words = vec![
        s_mov_imm(5, 0),          //  0: entry
        s_mov_imm(4, 0),          //  1
        s_mov_imm(8, 5),          //  2
        s_cmp_eq_imm(0, 0),       //  3
        s_cbranch_scc1(21),       //  4: -> M (26)
        s_cmp_eq_imm(0, 1),       //  5: H (selection_x)
        s_cbranch_scc1(19),       //  6: -> ArmB (25)? Wait: 6+1+18 = 25! Wait: let's place ArmB after M!
    ];
    words.truncate(5);
    words.extend([
        s_cmp_eq_imm(0, 1),       //  5: H (selection_x)
        s_cbranch_scc1(24),       //  6: -> ArmB (31)
        s_add_u32_imm(4, 4, 1),   //  7: LH (multi-exit B1 loop)
        s_cmp_eq_imm(0, 2),       //  8
        s_cbranch_scc1(14),       //  9: -> S1 (24)
        s_cmp_eq_imm(1, 0),       // 10: b0 (Part 2b ladder entry)
        s_cbranch_scc1(1),        // 11: -> step_A (13)
        s_branch(4),              // 12: -> step_B (17)
        s_add_u32_imm(5, 5, 10),  // 13: step_A
        s_cmp_eq_imm(0, 3),       // 14
        s_cbranch_scc1(7),        // 15: -> S0 (23)
        s_branch(0),              // 16: -> step_B (17)
        s_add_u32_imm(8, 4, 20),  // 17: step_B
        s_cmp_eq_imm(1, 1),       // 18
        s_cbranch_scc1(5),        // 19: -> S1 (25)? Wait: S1 at 24 -> adjust!
        s_add_u32_imm(5, 5, 1),   // 20: Latch
        s_cmp_lg_imm(4, 2),       // 21
        s_cbranch_scc1(-16),      // 22: -> LH (7)
        s_branch(1),              // 23: -> S1 (25)
        s_add_u32_imm(5, 5, 50),  // 24: S0 (Wait: 15->24 is +8, 23->26 is +2)
    ]);
    // Re-check exact indices for S0 (24), S1 (26), M (28), ArmB (34):
    words.truncate(5);
    words.extend([
        s_cmp_eq_imm(0, 1),       //  5: H (selection_x)
        s_cbranch_scc1(28),       //  6: -> ArmB (35)
        s_add_u32_imm(4, 4, 1),   //  7: LH
        s_cmp_eq_imm(0, 2),       //  8
        s_cbranch_scc1(16),       //  9: -> S1 (26)
        s_cmp_lg_imm(1, 2),       // 10: b0
        s_cbranch_scc1(1),        // 11: -> step_A (13)
        s_branch(4),              // 12: -> step_B (17)
        s_add_u32_imm(5, 5, 10),  // 13: step_A
        s_cmp_eq_imm(0, 3),       // 14
        s_cbranch_scc1(8),        // 15: -> S0 (24)
        s_branch(0),              // 16: -> step_B (17)
        s_add_u32_imm(8, 4, 20),  // 17: step_B
        s_cmp_lg_imm(1, 0),       // 18
        s_cbranch_scc1(6),        // 19: -> S1 (26)
        s_add_u32_imm(5, 5, 1),   // 20: Latch
        s_cmp_eq_imm(4, 2),       // 21
        s_cbranch_scc1(3),        // 22: -> S1 (26)
        s_branch(-17),            // 23: -> LH (7)
        s_add_u32_imm(5, 5, 50),  // 24: S0
        s_branch(2),              // 25: -> M (28): 25+1+2 = 28
        0x8005_0805,              // 26: S1: s_add_u32 s5, s5, s8
        s_branch(0),              // 27: -> M (28): 27+1+0 = 28
        s_add_u32_imm(5, 5, 30),  // 28: M
    ]);
    words[4] = s_cbranch_scc1(23); // 4+1+23 = 28 (M)
    words.extend(STORE_S5); // 29..32
    words.extend([
        S_ENDPGM,                // 33
        s_add_u32_imm(5, 5, 7),  // 34: ArmB
        s_branch(-8),            // 35: -> M (28)? Wait: ArmB is at 34! 34+1-8 = 27!
    ]);
    words[6] = s_cbranch_scc1(27); // 6+1+27 = 34 (ArmB)
    words[35] = s_branch(-8); // 35+1-8 = 28 (M)!
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.merges.iter().any(|m| m.selection_x),
        "H gets selection_x: {:?}",
        plan.merges
    );
    assert!(
        plan.merges.iter().any(|m| m.dispatch_x),
        "LH gets dispatch_x: {:?}",
        plan.merges
    );
    assert!(
        plan.ladders
            .iter()
            .any(|l| l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Merge(_)))),
        "Part 2b ladder exits to Target::Merge: {:?}",
        plan.ladders
    );
    let module = emit_split("selection_b1_multi_exit_with_part2b_ladder", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(30), "0 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(37), "ArmB -> M");
    assert_eq!(run_cfg_shader(&module, 2, 0), Some(35), "LH -> S1 -> M");
    assert_eq!(
        run_cfg_shader(&module, 3, 0),
        Some(90),
        "step_A -> S0 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 1),
        Some(61),
        "step_A -> step_B -> S1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 2),
        Some(51),
        "b0 -> step_B -> S1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 0),
        Some(74),
        "b0 -> step_A -> step_B -> Latch (2 iters) -> S1 -> M"
    );
}

#[test]
fn a_to_return_selection_with_arm_ladders_executes() {
    // Part A: direct arm ladder inside a `to_return` `selection_x` exiting
    // to an `Exit::End` block `M2` in `from_blocks`.
    // 0 -> {B_branch, P}; B_branch -> {SharedEnd, LH}; LH -> SharedEnd;
    // P -> {M2, F}; F -> {T1, T2}; T1, T2 -> M2.
    let mut words_to_end = vec![
        s_mov_imm(5, 0),         //  0: entry (to_return selection_x)
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 2),      //  2
        s_cbranch_scc1(13),      //  3: -> P (17)
        s_cmp_eq_imm(0, 0),      //  4: B_branch
        s_cbranch_scc1(6),       //  5: -> SharedEnd (11)? Wait: 5+1+5 = 11!
        s_add_u32_imm(5, 5, 2),  //  6: LH
        s_add_u32_imm(4, 4, 1),  //  7
        s_cmp_eq_imm(4, 3),      //  8
        s_cbranch_scc1(1),       //  9: -> SharedEnd (11)
        s_branch(-5),            // 10: -> LH (6)
        s_add_u32_imm(5, 5, 50), // 11: SharedEnd
    ];
    words_to_end[5] = s_cbranch_scc1(5); // 5+1+5 = 11 (SharedEnd)
    words_to_end.extend(STORE_S5); // 12..15
    words_to_end.extend([
        S_ENDPGM,                // 16
        s_cmp_eq_imm(1, 0),      // 17: P (ladder entry)
        s_cbranch_scc1(4),       // 18: -> M2 (23)
        s_cmp_eq_imm(1, 1),      // 19: F
        s_cbranch_scc1(8),       // 20: -> T1 (29)
        s_add_u32_imm(5, 5, 30), // 21: T2
        s_branch(0),             // 22: -> M2 (23)
        s_add_u32_imm(5, 5, 25), // 23: M2 (Exit::End in from_blocks)
    ]);
    words_to_end.extend(STORE_S5); // 24..27
    words_to_end.extend([
        S_ENDPGM,                // 28
        s_add_u32_imm(5, 5, 10), // 29: T1
        s_branch(-8),            // 30: -> M2 (23)
    ]);
    let prog_end = build(&words_to_end, false);
    let plan_end = crate::cfg::plan(&prog_end).expect("structured");
    assert!(
        plan_end.merges.iter().any(|m| m.selection_x && m.to_return),
        "entry gets to_return selection_x: {:?}",
        plan_end.merges
    );
    let mod_end = emit_split("to_return_selection_arm_ladder_to_end", &prog_end);
    assert_eq!(run_cfg_shader(&mod_end, 0, 0), Some(50), "0 -> SharedEnd");
    assert_eq!(run_cfg_shader(&mod_end, 1, 0), Some(56), "LH -> SharedEnd");
    assert_eq!(run_cfg_shader(&mod_end, 2, 0), Some(25), "P -> M2");
    assert_eq!(run_cfg_shader(&mod_end, 2, 1), Some(35), "P -> F -> T1 -> M2");
    assert_eq!(run_cfg_shader(&mod_end, 2, 2), Some(55), "P -> F -> T2 -> M2");

    // Part B: arm ladder inside a `to_return` `selection_x`'s multi-exit
    // loop dispatch arm (`join == None`), where no `from_blocks` lies in
    // the ladder or its exit `M2`.
    // 0 -> {B_branch, LH_multi}; B_branch -> {SharedEnd, LH_shared};
    // LH_shared -> SharedEnd; LH_multi -> {S0, S1 (End)}; S0 -> P;
    // P -> {M2, F}; F -> {T1, T2}; T1, T2 -> M2 (End).
    let mut words_dispatch_arm = vec![
        s_mov_imm(5, 0),         //  0: entry (to_return selection_x)
        s_mov_imm(4, 0),         //  1
        0xBF0A_8200,             //  2: s_cmp_lt_u32 s0, 2
        s_cbranch_scc0(13),      //  3: -> LH_multi (17) when s0 >= 2
        s_cmp_eq_imm(0, 0),      //  4: B_branch
        s_cbranch_scc1(5),       //  5: -> SharedEnd (11)
        s_add_u32_imm(5, 5, 2),  //  6: LH_shared
        s_add_u32_imm(4, 4, 1),  //  7
        s_cmp_eq_imm(4, 3),      //  8
        s_cbranch_scc1(1),       //  9: -> SharedEnd (11)
        s_branch(-5),            // 10: -> LH_shared (6)
        s_add_u32_imm(5, 5, 50), // 11: SharedEnd
    ];
    words_dispatch_arm.extend(STORE_S5); // 12..15
    words_dispatch_arm.extend([
        S_ENDPGM,                // 16
        s_add_u32_imm(4, 4, 1),  // 17: LH_multi
        s_cmp_eq_imm(0, 2),      // 18
        s_cbranch_scc1(4),       // 19: -> S1 (24)
        s_cmp_lg_imm(4, 2),      // 20
        s_cbranch_scc1(-5),      // 21: -> LH_multi (17)
        s_add_u32_imm(5, 5, 5),  // 22: S0
        s_branch(6),             // 23: -> P (30)
        s_add_u32_imm(5, 5, 7),  // 24: S1 (Exit::End)
    ]);
    words_dispatch_arm.extend(STORE_S5); // 25..28
    words_dispatch_arm.extend([
        S_ENDPGM,                // 29
        s_cmp_eq_imm(1, 0),      // 30: P (ladder in S0 dispatch arm)
        s_cbranch_scc1(4),       // 31: -> M2 (36)
        s_cmp_eq_imm(1, 1),      // 32: F
        s_cbranch_scc1(8),       // 33: -> T1 (42)
        s_add_u32_imm(5, 5, 30), // 34: T2
        s_branch(0),             // 35: -> M2 (36)
        s_add_u32_imm(5, 5, 25), // 36: M2 (Exit::End)
    ]);
    words_dispatch_arm.extend(STORE_S5); // 37..40
    words_dispatch_arm.extend([
        S_ENDPGM,                // 41
        s_add_u32_imm(5, 5, 10), // 42: T1
        s_branch(-8),            // 43: -> M2 (36)
    ]);
    let prog_dispatch = build(&words_dispatch_arm, false);
    let plan_dispatch = crate::cfg::plan(&prog_dispatch).expect("structured");
    assert!(
        plan_dispatch
            .merges
            .iter()
            .any(|m| m.selection_x && m.to_return),
        "entry gets to_return selection_x: {:?}",
        plan_dispatch.merges
    );
    let mod_dispatch = emit_split("to_return_selection_dispatch_arm_ladder", &prog_dispatch);
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 0, 0),
        Some(50),
        "0 -> SharedEnd"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 1, 0),
        Some(56),
        "B_branch -> LH_shared -> SharedEnd"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 2, 1),
        Some(7),
        "LH_multi -> S1"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 3, 0),
        Some(30),
        "LH_multi -> S0 -> P -> M2"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 3, 1),
        Some(40),
        "LH_multi -> S0 -> P -> F -> T1 -> M2"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 3, 2),
        Some(60),
        "LH_multi -> S0 -> P -> F -> T2 -> M2"
    );
}

#[test]
fn nested_chained_selection_x_and_ladder_loop_selection_x_arm_ladders_execute() {
    // 5a: Nested #375 chained `selection_x` (`H_outer`, `H_inner`) sharing `M`,
    // with an arm ladder inside `H_inner`'s `selection_region`.
    let mut words_chained = vec![
        s_mov_imm(5, 0),         //  0: entry
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2
        s_cbranch_scc1(19),      //  3: -> M (23)
        s_cmp_eq_imm(0, 1),      //  4: H_outer
        s_cbranch_scc1(24),      //  5: -> Arm1 (30)
        s_cmp_eq_imm(0, 2),      //  6: H_inner
        s_cbranch_scc0(6),       //  7: -> P (14)
        s_add_u32_imm(5, 5, 2),  //  8: LH_b1
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 3),      // 10
        s_cbranch_scc1(-4),      // 11: -> LH_b1 (8)
        s_branch(10),            // 12: -> M (23)
        s_branch(0),             // 13: (unused? remove by adjusting offsets!)
    ];
    words_chained.truncate(12);
    words_chained.extend([
        s_branch(9),             // 12: -> M (22)
        s_cmp_eq_imm(1, 0),      // 13: P (ladder entry)
        s_cbranch_scc1(5),       // 14: -> M2 (20)
        s_cmp_eq_imm(1, 1),      // 15: F
        s_cbranch_scc1(14),      // 16: -> T1 (31)
        s_add_u32_imm(5, 5, 30), // 17: T2
        s_branch(1),             // 18: -> M2 (20)
        s_branch(0),             // 19: -> M2 (20)? Let's avoid dead padding!
    ]);
    words_chained.truncate(18);
    words_chained.extend([
        s_branch(0),             // 18: -> M2 (19)
        s_add_u32_imm(5, 5, 20), // 19: M2
        s_branch(0),             // 20: -> M (21)
        s_add_u32_imm(5, 5, 50), // 21: M
    ]);
    words_chained[3] = s_cbranch_scc1(17); // 3+1+17 = 21 (M)
    words_chained[5] = s_cbranch_scc1(21); // 5+1+21 = 27 (Arm1)
    words_chained[7] = s_cbranch_scc0(5);  // 7+1+5 = 13 (P)
    words_chained[12] = s_branch(8);       // 12+1+8 = 21 (M)
    words_chained[14] = s_cbranch_scc1(4); // 14+1+4 = 19 (M2)
    words_chained[16] = s_cbranch_scc1(12); // 16+1+12 = 29 (T1)
    words_chained.extend(STORE_S5); // 22..25
    words_chained.extend([
        S_ENDPGM,                // 26
        s_add_u32_imm(5, 5, 7),  // 27: Arm1
        s_branch(-7),            // 28: -> M (21): 28+1-8 = 21!
        s_add_u32_imm(5, 5, 10), // 29: T1
        s_branch(-11),           // 30: -> M2 (19): 30+1-12 = 19!
    ]);
    words_chained[28] = s_branch(-8);
    words_chained[30] = s_branch(-12);
    let prog_chained = build(&words_chained, false);
    let mod_chained = emit_split("nested_chained_selection_x_arm_ladder", &prog_chained);
    assert_eq!(run_cfg_shader(&mod_chained, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&mod_chained, 1, 0), Some(57), "Arm1 -> M");
    assert_eq!(run_cfg_shader(&mod_chained, 2, 0), Some(56), "LH_b1 -> M");
    assert_eq!(run_cfg_shader(&mod_chained, 3, 0), Some(70), "P -> M2 -> M");
    assert_eq!(
        run_cfg_shader(&mod_chained, 3, 1),
        Some(80),
        "P -> F -> T1 -> M2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_chained, 3, 2),
        Some(100),
        "P -> F -> T2 -> M2 -> M"
    );

    // 5b: #370 `selection_x` with an arm ladder nested inside an outer
    // `LadderStep::Loop(0)`.
    let mut words_in_loop = vec![
        s_mov_imm(5, 0),         //  0: entry (outer ladder)
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2
        s_cbranch_scc1(18),      //  3: -> End (22)
        s_cmp_eq_imm(1, 0),      //  4: B_step
        s_cbranch_scc1(16),      //  5: -> End (22)
        s_cmp_eq_imm(1, 1),      //  6: Loop(0) header
        s_cbranch_scc1(9),       //  7: -> M_in (17)
        s_cmp_eq_imm(0, 1),      //  8: H_sel (selection_x after=M_in)
        s_cbranch_scc1(18),      //  9: -> Arm7 (28)
        s_cmp_eq_imm(1, 2),      // 10: P (inner arm ladder)
        s_cbranch_scc1(4),       // 11: -> M2 (16)
        s_cmp_eq_imm(0, 2),      // 12: F
        s_cbranch_scc1(16),      // 13: -> T1 (30)
        s_add_u32_imm(5, 5, 30), // 14: T2
        s_branch(0),             // 15: -> M2 (16)
        s_add_u32_imm(5, 5, 20), // 16: M2
        s_add_u32_imm(5, 5, 1),  // 17: M_in
        s_add_u32_imm(4, 4, 1),  // 18: Latch
        s_cmp_lg_imm(4, 2),      // 19
        s_cbranch_scc1(-15),     // 20: -> Loop(0) (6)
        s_add_u32_imm(5, 5, 40), // 21: Loop(0) merge
        s_add_u32_imm(5, 5, 50), // 22: End
    ];
    words_in_loop.extend(STORE_S5); // 23..26
    words_in_loop.extend([
        S_ENDPGM,                // 27
        s_add_u32_imm(5, 5, 7),  // 28: Arm7
        s_branch(-13),           // 29: -> M_in (17)
        s_add_u32_imm(5, 5, 10), // 30: T1
        s_branch(-16),           // 31: -> M2 (16)
    ]);
    let prog_in_loop = build(&words_in_loop, false);
    let plan_in_loop = crate::cfg::plan(&prog_in_loop).expect("structured");
    assert!(
        plan_in_loop
            .ladders
            .iter()
            .any(|l| l.steps.iter().any(|s| matches!(s, crate::cfg::LadderStep::Loop(_)))),
        "outer ladder has LadderStep::Loop: {:?}",
        plan_in_loop.ladders
    );
    assert!(
        plan_in_loop.ladders.len() >= 2,
        "both outer and inner arm ladders planned: {:?}",
        plan_in_loop.ladders
    );
    let mod_in_loop = emit_split("selection_x_arm_ladder_in_ladder_step_loop", &prog_in_loop);
    assert_eq!(run_cfg_shader(&mod_in_loop, 0, 0), Some(50), "0 -> End");
    assert_eq!(run_cfg_shader(&mod_in_loop, 1, 0), Some(50), "B_step -> End");
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 1, 1),
        Some(92),
        "Loop -> M_in (2 iters): 2*1 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 1, 2),
        Some(106),
        "Loop -> H_sel -> Arm7 -> M_in (2 iters): (7+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 2, 2),
        Some(132),
        "Loop -> H_sel -> P -> M2 -> M_in (2 iters): (20+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 2, 3),
        Some(152),
        "Loop -> H_sel -> P -> F -> T1 -> M2 -> M_in (2 iters): (10+20+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 3, 3),
        Some(192),
        "Loop -> H_sel -> P -> F -> T2 -> M2 -> M_in (2 iters): (30+20+1)*2 + 40 + 50"
    );
}

#[test]
fn shared_early_exit_guard_tail_seven_paths_validate_and_execute() {
    // Issue #158: two sibling arms of `b0` (`b1 -> b2` and `b5 -> b6 -> b7`)
    // both enter shared guard `b3 -> {b40, b4}`, where `b4 -> b8 -> b9` joins
    // the shared continuation and `b40` is a shared early-exit epilogue also
    // reached from `b9..b38`.
    const S_CMP_GE_U32_S0_2: u32 = 0xBF09_8200;

    // 1. Instruction-bearing `b40` (non-bare shared exit): pre-SSA clones
    //    `b3`, `b4`, and private copies of `b40` (12 -> 16 blocks).
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: b0
        S_CMP_GE_U32_S0_2,       //  1: s0 >= 2
        s_cbranch_scc1(10),      //  2: -> b5 (13)
        s_add_u32_imm(5, 5, 1),  //  3: b1
        s_cmp_eq_imm(0, 0),      //  4
        s_cbranch_scc1(15),      //  5: -> b8 (21)
        s_add_u32_imm(5, 5, 2),  //  6: b2
        s_branch(0),             //  7: -> b3 (8)
        s_add_u32_imm(5, 5, 4),  //  8: b3 (shared guard)
        s_cmp_eq_imm(1, 1),      //  9
        s_cbranch_scc1(21),      // 10: -> b40 (32)
        s_add_u32_imm(5, 5, 8),  // 11: b4 (exclusive continuation)
        s_branch(8),             // 12: -> b8 (21)
        s_add_u32_imm(5, 5, 10), // 13: b5
        s_cmp_eq_imm(0, 2),      // 14
        s_cbranch_scc1(7),       // 15: -> b9 (23)
        s_add_u32_imm(5, 5, 20), // 16: b6
        s_cmp_eq_imm(0, 3),      // 17
        s_cbranch_scc1(2),       // 18: -> b8 (21)
        s_add_u32_imm(5, 5, 30), // 19: b7
        s_branch(-13),           // 20: -> b3 (8)
        s_add_u32_imm(5, 5, 3),  // 21: b8 (shared merge)
        s_branch(0),             // 22: -> b9 (23)
        s_add_u32_imm(5, 5, 5),  // 23: b9 (compressed b9..b38)
        s_cmp_eq_imm(1, 2),      // 24
        s_cbranch_scc1(6),       // 25: -> b40 (32)
        s_add_u32_imm(5, 5, 7),  // 26: b39
    ];
    words.extend(STORE_S5); // 27..30
    words.push(S_ENDPGM); // 31
    words.push(s_add_u32_imm(5, 5, 41)); // 32: b40 (shared early exit)
    words.extend(STORE_S5); // 33..36
    words.push(S_ENDPGM); // 37

    let program = build(&words, false);
    assert_eq!(program.blocks.len(), 16, "pre-SSA split added 4 blocks");
    crate::cfg::plan(&program).expect("structured");
    let module = emit_split("shared_early_exit_guard_tail_seven_paths", &program);
    validate_vulkan_spirv("shared_early_exit_guard_tail_seven_paths", &module.words);

    assert_eq!(
        run_cfg_shader(&module, 0, 0),
        Some(16),
        "b0->b1->b8->b9->b39"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(48),
        "b0->b1->b2->b3->b40"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(30),
        "b0->b1->b2->b3->b4->b8->b9->b39"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(22),
        "b0->b5->b9->b39"
    );
    assert_eq!(
        run_cfg_shader(&module, 3, 0),
        Some(45),
        "b0->b5->b6->b8->b9->b39"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 1),
        Some(105),
        "b0->b5->b6->b7->b3->b40"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 0),
        Some(87),
        "b0->b5->b6->b7->b3->b4->b8->b9->b39"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 2),
        Some(56),
        "b0->b5->b9->b40"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 2),
        Some(50),
        "b0->b1->b8->b9->b40"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(64),
        "b0->b1->b2->b3->b4->b8->b9->b40"
    );

    // 2. Bare `s_endpgm` `b40`: pre-SSA clones only `b3` and `b4` (12 -> 14)
    //    and leaves bare `b40` shared for Tier 1 privatization.
    let mut bare_words = words[..32].to_vec();
    bare_words.push(S_ENDPGM); // 32: bare b40
    let bare_prog = build(&bare_words, false);
    assert_eq!(bare_prog.blocks.len(), 14, "bare exit stays shared");
    crate::cfg::plan(&bare_prog).expect("structured");
    let bare_mod = emit_split("shared_early_exit_guard_tail_bare_end", &bare_prog);
    validate_vulkan_spirv("shared_early_exit_guard_tail_bare_end", &bare_mod.words);

    assert_eq!(
        run_cfg_shader(&bare_mod, 0, 0),
        Some(16),
        "bare: b0->b1->b8->b9"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 1, 1),
        None,
        "bare: b0->b1->b2->b3->b40"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 1, 0),
        Some(30),
        "bare: b0->b1->b2->b3->b4->b8->b9"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 2, 0),
        Some(22),
        "bare: b0->b5->b9"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 3, 0),
        Some(45),
        "bare: b0->b5->b6->b8->b9"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 4, 1),
        None,
        "bare: b0->b5->b6->b7->b3->b40"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 4, 0),
        Some(87),
        "bare: b0->b5->b6->b7->b3->b4->b8->b9"
    );
    assert_eq!(
        run_cfg_shader(&bare_mod, 2, 2),
        None,
        "bare: b0->b5->b9->b40"
    );

    // 3. Non-bare `b40` + multi-exit loop at `b9..b10` exiting to `{b39, b40}`
    //    (would refuse `b3` with `selection merge is shared` without pre-SSA split).
    let mut loop_words = vec![
        s_mov_imm(5, 0),         //  0: b0
        s_mov_imm(4, 0),         //  1
        S_CMP_GE_U32_S0_2,       //  2: s0 >= 2
        s_cbranch_scc1(10),      //  3: -> b5 (14)
        s_add_u32_imm(5, 5, 1),  //  4: b1
        s_cmp_eq_imm(0, 0),      //  5
        s_cbranch_scc1(15),      //  6: -> b8 (22)
        s_add_u32_imm(5, 5, 2),  //  7: b2
        s_branch(0),             //  8: -> b3 (9)
        s_add_u32_imm(5, 5, 4),  //  9: b3 (shared guard)
        s_cmp_eq_imm(1, 1),      // 10
        s_cbranch_scc1(24),      // 11: -> b40 (36)
        s_add_u32_imm(5, 5, 8),  // 12: b4 (exclusive continuation)
        s_branch(8),             // 13: -> b8 (22)
        s_add_u32_imm(5, 5, 10), // 14: b5
        s_cmp_eq_imm(0, 2),      // 15
        s_cbranch_scc1(7),       // 16: -> b9 (24)
        s_add_u32_imm(5, 5, 20), // 17: b6
        s_cmp_eq_imm(0, 3),      // 18
        s_cbranch_scc1(2),       // 19: -> b8 (22)
        s_add_u32_imm(5, 5, 30), // 20: b7
        s_branch(-13),           // 21: -> b3 (9)
        s_add_u32_imm(5, 5, 3),  // 22: b8 (shared merge)
        s_branch(0),             // 23: -> b9 (24)
        s_add_u32_imm(5, 5, 5),  // 24: b9 (multi-exit loop header)
        s_cmp_eq_imm(1, 2),      // 25
        s_cbranch_scc1(9),       // 26: -> b40 (36)
        s_add_u32_imm(4, 4, 1),  // 27: b10 (loop latch)
        s_cmp_lg_imm(4, 2),      // 28
        s_cbranch_scc1(-6),      // 29: -> b9 (24)
        s_add_u32_imm(5, 5, 7),  // 30: b39
    ];
    loop_words.extend(STORE_S5); // 31..34
    loop_words.push(S_ENDPGM); // 35
    loop_words.push(s_add_u32_imm(5, 5, 41)); // 36: b40 (shared early exit)
    loop_words.extend(STORE_S5); // 37..40
    loop_words.push(S_ENDPGM); // 41

    let loop_prog = build(&loop_words, false);
    assert_eq!(loop_prog.blocks.len(), 17, "pre-SSA split added 4 blocks");
    crate::cfg::plan(&loop_prog).expect("structured");
    let loop_mod = emit_split("shared_early_exit_guard_tail_with_loop", &loop_prog);
    validate_vulkan_spirv("shared_early_exit_guard_tail_with_loop", &loop_mod.words);

    assert_eq!(
        run_cfg_shader(&loop_mod, 0, 0),
        Some(21),
        "loop: b0->b1->b8->L->b39"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 1, 1),
        Some(48),
        "loop: b0->b1->b2->b3->b40"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 1, 0),
        Some(35),
        "loop: b0->b1->b2->b3->b4->b8->L->b39"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 2, 0),
        Some(27),
        "loop: b0->b5->L->b39"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 3, 0),
        Some(50),
        "loop: b0->b5->b6->b8->L->b39"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 4, 1),
        Some(105),
        "loop: b0->b5->b6->b7->b3->b40"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 4, 0),
        Some(92),
        "loop: b0->b5->b6->b7->b3->b4->b8->L->b39"
    );
    assert_eq!(
        run_cfg_shader(&loop_mod, 2, 2),
        Some(56),
        "loop: b0->b5->L->b40"
    );
}
