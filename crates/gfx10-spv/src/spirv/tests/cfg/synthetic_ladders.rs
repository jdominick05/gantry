//! S1-S5 synthetic loop/ladder matrix, multi-latch branches demos, and deferred loop headers.

use super::*;

#[test]
fn s1_non_dominated_ladder_and_inside_selection_x_execute() {
    // S1a: 0 -> {M, LH}; LH (multi-exit) -> P; P -> {S, H}; H -> {S, A};
    // S, A -> M with distinct s5 phis at M from 0, S, and A.
    let mut words_s1a = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry
        s_cbranch_scc1(18),      //  3: -> B0_M (22)
        s_add_u32_imm(4, 4, 1),  //  4: LH
        s_cmp_eq_imm(1, 0),      //  5
        s_cbranch_scc1(5),       //  6: -> E1 (12)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_cmp_lg_imm(4, 2),      //  8
        s_cbranch_scc1(-6),      //  9: -> LH (4)
        s_add_u32_imm(5, 5, 1),  // 10: E2
        s_branch(2),             // 11: -> P (14)
        s_add_u32_imm(5, 5, 5),  // 12: E1
        s_branch(0),             // 13: -> P (14)
        s_cmp_eq_imm(0, 1),      // 14: P (non-dominated 1-exit ladder entry)
        s_cbranch_scc1(4),       // 15: -> S (20)
        s_cmp_eq_imm(1, 1),      // 16: H
        s_cbranch_scc1(2),       // 17: -> S (20)
        s_add_u32_imm(5, 5, 30), // 18: A
        s_branch(4),             // 19: -> M (24)
        s_add_u32_imm(5, 5, 10), // 20: S
        s_branch(2),             // 21: -> M (24)
        s_mov_imm(5, 64),        // 22: B0_M
        s_branch(0),             // 23: -> M (24)
        s_add_u32_imm(5, 5, 50), // 24: M
    ];
    words_s1a.extend(STORE_S5);
    words_s1a.push(S_ENDPGM);
    let prog_s1a = build(&words_s1a, false);
    let plan_s1a = crate::cfg::plan(&prog_s1a).expect("S1a must plan");
    assert_eq!(plan_s1a.ladders.len(), 1);
    let mod_s1a = emit_split("s1a_non_dominated_ladder", &prog_s1a);
    assert_eq!(run_cfg_shader(&mod_s1a, 0, 0), Some(114), "0 -> B0_M -> M");
    assert_eq!(
        run_cfg_shader(&mod_s1a, 1, 0),
        Some(65),
        "LH -> E1 -> P -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1a, 2, 0),
        Some(85),
        "LH -> E1 -> P -> H -> A -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1a, 2, 1),
        Some(65),
        "LH -> E2 -> P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1a, 2, 2),
        Some(85),
        "LH -> E2 -> P -> H -> A -> M"
    );

    // S1b: S1 inside an outer `selection_x` arm (`H_outer -> {B_multi_loop, P}`
    // where `L_P` exits to `Target::Merge(X_outer)` -> `M`).
    let mut words_s1b = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry
        s_cbranch_scc1(18),      //  3: -> M (22)
        s_cmp_eq_imm(0, 1),      //  4: H_outer (selection_x)
        s_cbranch_scc1(8),       //  5: -> P (14)
        s_add_u32_imm(4, 4, 1),  //  6: LH_multi
        s_cmp_eq_imm(1, 0),      //  7
        s_cbranch_scc1(13),      //  8: -> M (22)
        s_add_u32_imm(5, 5, 2),  //  9: body
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> LH_multi (6)
        s_add_u32_imm(5, 5, 7),  // 12: B_tail
        s_branch(8),             // 13: -> M (22)
        s_cmp_eq_imm(1, 1),      // 14: P (arm ladder -> Target::Merge(X_outer))
        s_cbranch_scc1(4),       // 15: -> S (20)
        s_cmp_eq_imm(1, 2),      // 16: H
        s_cbranch_scc1(2),       // 17: -> S (20)
        s_add_u32_imm(5, 5, 30), // 18: A
        s_branch(2),             // 19: -> M (22)
        s_add_u32_imm(5, 5, 10), // 20: S
        s_branch(0),             // 21: -> M (22)
        s_add_u32_imm(5, 5, 50), // 22: M
    ];
    words_s1b.extend(STORE_S5);
    words_s1b.push(S_ENDPGM);
    let prog_s1b = build(&words_s1b, false);
    let plan_s1b = crate::cfg::plan(&prog_s1b).expect("S1b must plan");
    assert!(
        plan_s1b.merges.iter().any(|m| m.selection_x),
        "H_outer gets selection_x"
    );
    assert!(
        plan_s1b
            .ladders
            .iter()
            .any(|l| l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Merge(_)))),
        "arm ladder exits to Target::Merge(X_outer): {:?}",
        plan_s1b.ladders
    );
    let mod_s1b = emit_split("s1b_ladder_inside_selection_x", &prog_s1b);
    assert_eq!(run_cfg_shader(&mod_s1b, 0, 0), Some(50), "0 -> M");
    assert_eq!(
        run_cfg_shader(&mod_s1b, 2, 0),
        Some(50),
        "LH_multi -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1b, 2, 1),
        Some(61),
        "LH_multi -> B_tail -> M"
    );
    assert_eq!(run_cfg_shader(&mod_s1b, 1, 1), Some(60), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_s1b, 1, 2),
        Some(60),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1b, 1, 0),
        Some(80),
        "P -> H -> A -> M"
    );
}

#[test]
fn s2_single_exit_synthetic_loop_ladders_execute() {
    // S2a-1: `if (a && b) { for (...) ... } else { S } M:` with phis at M
    // and a ballot edge cast (`v_cmp_eq_u32 s6, 0, v0`) on the loop exit edge.
    let mut words_and = vec![
        0x7E00_0280u32,          //  0: v_mov_b32 v0, 0
        s_mov_imm(5, 0),         //  1
        s_mov_imm(4, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P: if (s0 == 0) goto S else H
        s_cbranch_scc1(10),      //  4: -> S (15)
        s_cmp_eq_imm(1, 0),      //  5: H: if (s1 == 0) goto S else LH
        s_cbranch_scc1(8),       //  6: -> S (15)
        s_add_u32_imm(5, 5, 2),  //  7: LH (synthetic single-exit loop)
        s_add_u32_imm(4, 4, 1),  //  8
        0xD4C2_0006,             //  9: v_cmp_eq_u32_e64 s6, 0, v0 (bool lane mask -> u32 cast at M)
        0x0002_0080,             // 10
        s_cmp_eq_imm(4, 3),      // 11
        s_cbranch_scc1(4),       // 12: -> M (17)
        s_branch(-7),            // 13: -> LH (7)
        s_add_u32_imm(5, 5, 10), // 14: S
        s_mov_imm(6, 7),         // 15: S sets u32 s6 = 7
        s_branch(0),             // 16: -> M (17)
        0x8005_0605,             // 17: M: s_add_u32 s5, s5, s6
        s_add_u32_imm(5, 5, 50), // 18
    ];
    words_and[4] = s_cbranch_scc1(9); // 4+1+9 = 14 (S)
    words_and[6] = s_cbranch_scc1(7); // 6+1+7 = 14 (S)
    words_and.extend(STORE_S5);
    words_and.push(S_ENDPGM);
    let prog_and = build(&words_and, false);
    let plan_and = crate::cfg::plan(&prog_and).expect("S2a && must plan");
    assert!(plan_and.loops[0].synthetic);
    assert!(
        plan_and.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let mod_and = emit_split("s2a_and_synthetic_loop_with_cast", &prog_and);
    assert_eq!(run_cfg_shader(&mod_and, 0, 0), Some(67), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_and, 1, 0),
        Some(67),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_and, 1, 1),
        Some(57),
        "P -> H -> LH (3*2 + ballot(1) + 50) -> M"
    );

    // S2a-2: `if (a || b) { S } else { for (...) ... } M:` with distinct arms
    // `P -> {H, S1}; H -> {LH, S2}; S1, S2, LH -> M`.
    let mut words_or = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(10),      //  3: -> S1 (14)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(10),      //  5: -> S2 (16)
        s_add_u32_imm(5, 5, 2),  //  6: LH
        s_add_u32_imm(4, 4, 1),  //  7
        s_cmp_eq_imm(4, 3),      //  8
        s_cbranch_scc1(6),       //  9: -> M (15)
        s_branch(-5),            // 10: -> LH (6)
    ];
    words_or.extend([
        s_add_u32_imm(5, 5, 10), // 11: S1
        s_branch(3),             // 12: -> M (15)
        s_add_u32_imm(5, 5, 20), // 13: S2
        s_branch(0),             // 14: -> M (15)
        s_add_u32_imm(5, 5, 50), // 15: M
    ]);
    words_or[3] = s_cbranch_scc1(7);  // 3+1+7 = 11 (S1)
    words_or[5] = s_cbranch_scc1(7);  // 5+1+7 = 13 (S2)
    words_or[9] = s_cbranch_scc1(5);  // 9+1+5 = 15 (M)
    words_or[12] = s_branch(2);       // 12+1+2 = 15 (M)
    words_or.extend(STORE_S5);
    words_or.push(S_ENDPGM);
    let prog_or = build(&words_or, false);
    let mod_or = emit_split("s2a_or_synthetic_loop", &prog_or);
    assert_eq!(run_cfg_shader(&mod_or, 0, 0), Some(60), "P -> S1 -> M");
    assert_eq!(
        run_cfg_shader(&mod_or, 1, 0),
        Some(70),
        "P -> H -> S2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_or, 1, 1),
        Some(56),
        "P -> H -> LH -> M"
    );

    // S2b: shared-end + synthetic loop (twin of `cfg.rs`'s 0-exit test).
    // 0 -> {LH, B4}; LH (synthetic, after=End3) -> End3; B4 -> {End3, End5}.
    let mut words_end = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry
        s_cbranch_scc1(6),       //  3: -> B4 (10)
        s_add_u32_imm(5, 5, 2),  //  4: LH
        s_add_u32_imm(4, 4, 1),  //  5
        s_cmp_lg_imm(4, 3),      //  6
        s_cbranch_scc1(-4),      //  7: -> LH (4)
        s_add_u32_imm(5, 5, 50), //  8: End3
    ];
    words_end.extend(STORE_S5); // 9..12
    words_end.push(S_ENDPGM); // 13
    words_end.push(s_cmp_eq_imm(1, 0)); // 14: B4
    words_end.push(s_cbranch_scc1(-7)); // 15: -> End3 (8): 15+1-8 = 8!
    words_end.push(s_add_u32_imm(5, 5, 30)); // 16: End5
    words_end.extend(STORE_S5);
    words_end.push(S_ENDPGM);
    words_end[3] = s_cbranch_scc1(10); // 3+1+10 = 14 (B4)
    words_end[15] = s_cbranch_scc1(-8); // 15+1-8 = 8 (End3)
    let prog_end = build(&words_end, false);
    let mod_end = emit_split("s2b_shared_end_synthetic_loop", &prog_end);
    assert_eq!(run_cfg_shader(&mod_end, 1, 0), Some(56), "0 -> LH -> End3");
    assert_eq!(run_cfg_shader(&mod_end, 0, 0), Some(50), "0 -> B4 -> End3");
    assert_eq!(run_cfg_shader(&mod_end, 0, 1), Some(30), "0 -> B4 -> End5");

    // S2c: nested synthetic loop `d` inside synthetic `LadderStep::Loop(c)`
    // (`LH_c -> Pre_d -> {LH_d, B_after_d} -> B_after_d -> Latch_c -> M_c -> h_i`):
    // `B_after_d` is also reached by skipping `LH_d` from `Pre_d`, making `LH_d`
    // synthetic inside `LH_c` while `S` skips `LH_c` to `M`.
    let mut words_nested = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(18),      //  4: -> S (23)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(16),      //  6: -> S (23)
        s_add_u32_imm(5, 5, 1),  //  7: LH_c (synthetic outer step loop)
        s_mov_imm(6, 0),         //  8: Pre_d
        s_cmp_eq_imm(0, 2),      //  9
        s_cbranch_scc1(5),       // 10: -> B_after_d (16)
        s_add_u32_imm(5, 5, 3),  // 11: LH_d (synthetic inner loop -> B_after_d)
        s_add_u32_imm(6, 6, 1),  // 12
        s_cmp_eq_imm(6, 2),      // 13
        s_cbranch_scc1(1),       // 14: -> B_after_d (16)
        s_branch(-5),            // 15: -> LH_d (11)
        s_add_u32_imm(5, 5, 4),  // 16: B_after_d
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_eq_imm(4, 2),      // 18
        s_cbranch_scc1(4),       // 19: -> M (24)
        s_branch(-14),           // 20: -> LH_c (7)
        s_branch(2),             // 21: (unused padding avoided below)
    ];
    words_nested.truncate(21);
    words_nested.extend([
        s_add_u32_imm(5, 5, 10), // 21: S
        s_branch(1),             // 22: -> M (24)? Wait: 21+1+1 = 23!
        s_add_u32_imm(5, 5, 50), // 23: M
    ]);
    words_nested[4] = s_cbranch_scc1(16);  // 4+1+16 = 21 (S)
    words_nested[6] = s_cbranch_scc1(14);  // 6+1+14 = 21 (S)
    words_nested[19] = s_cbranch_scc1(3);  // 19+1+3 = 23 (M)
    words_nested[22] = s_branch(0);        // 22+1+0 = 23 (M)
    words_nested.extend(STORE_S5);
    words_nested.push(S_ENDPGM);
    let prog_nested = build(&words_nested, false);
    let plan_nested = crate::cfg::plan(&prog_nested).expect("S2c nested must plan");
    assert_eq!(plan_nested.loops.len(), 2);
    assert!(plan_nested.loops[0].synthetic && plan_nested.loops[1].synthetic);
    let mod_nested = emit_split("s2c_nested_synthetic_loop_in_ladder_step", &prog_nested);
    assert_eq!(run_cfg_shader(&mod_nested, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_nested, 1, 0),
        Some(60),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_nested, 2, 1),
        Some(60),
        "LH_c -> B_after_d -> Latch_c (2*(1+4)) -> M (50)"
    );
    assert_eq!(
        run_cfg_shader(&mod_nested, 1, 1),
        Some(72),
        "LH_c -> LH_d -> B_after_d (2*(1+6+4)) -> M (50)"
    );

    // S2d: synthetic `LadderStep::Loop(c1)` feeding a later synthetic
    // `LadderStep::Loop(c2)` in the same ladder (`P -> {H, LH1}; H -> {S, LH2};
    // LH1 -> LH2; LH2 -> M; S -> M`).
    let mut words_chained = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(4),       //  4: -> LH1 (9)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(11),      //  6: -> S (18)
        s_branch(5),             //  7: -> LH2 (13)
        s_branch(4),             //  8: (unused)
    ];
    words_chained.truncate(8);
    words_chained.extend([
        s_add_u32_imm(5, 5, 2),  //  8: LH1 (synthetic, after=LH2)
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-4),      // 11: -> LH1 (8)
        s_add_u32_imm(5, 5, 5),  // 12: LH2 (synthetic, after=M)
        s_add_u32_imm(6, 6, 1),  // 13
        s_cmp_eq_imm(6, 3),      // 14
        s_cbranch_scc1(4),       // 15: -> M (19)
        s_branch(-5),            // 16: -> LH2 (12)
        s_add_u32_imm(5, 5, 10), // 17: S
        s_branch(0),             // 18: -> M (19)
        s_add_u32_imm(5, 5, 50), // 19: M
    ]);
    words_chained[4] = s_cbranch_scc1(3);  // 4+1+3 = 8 (LH1)
    words_chained[6] = s_cbranch_scc1(10); // 6+1+10 = 17 (S)
    words_chained[7] = s_branch(4);        // 7+1+4 = 12 (LH2)
    words_chained[15] = s_cbranch_scc1(3); // 15+1+3 = 19 (M)
    words_chained.extend(STORE_S5);
    words_chained.push(S_ENDPGM);
    let prog_chained = build(&words_chained, false);
    let plan_chained = crate::cfg::plan(&prog_chained).expect("S2d chained must plan");
    assert_eq!(plan_chained.loops.len(), 2);
    assert!(plan_chained.loops[0].synthetic && plan_chained.loops[1].synthetic);
    assert_eq!(plan_chained.ladders.len(), 1);
    let mod_chained = emit_split("s2d_chained_synthetic_loops", &prog_chained);
    assert_eq!(
        run_cfg_shader(&mod_chained, 0, 0),
        Some(69),
        "P -> LH1 (4) -> LH2 (15) -> M (50)"
    );
    assert_eq!(
        run_cfg_shader(&mod_chained, 1, 0),
        Some(60),
        "P -> H -> S (10) -> M (50)"
    );
    assert_eq!(
        run_cfg_shader(&mod_chained, 1, 1),
        Some(65),
        "P -> H -> LH2 (15) -> M (50)"
    );
}

#[test]
fn s3_split_loop_header_ladder_and_inside_outer_loop_execute() {
    // S3a: `do { if (c0 || c1) S else A; M: ... } while (...)` with loop-header
    // phis (`s5`, `s4`) and `M` phis (`s5`).
    let mut words_s3a = vec![
        s_mov_imm(5, 10),        //  0: s5 = 10
        s_mov_imm(4, 0),         //  1: s4 = 0
        s_add_u32_imm(5, 5, 1),  //  2: L_hdr (split loop header + ladder entry)
        s_cmp_eq_imm(0, 0),      //  3
        s_cbranch_scc1(4),       //  4: -> S (9)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(2),       //  6: -> S (9)
        s_add_u32_imm(5, 5, 20), //  7: A
        s_branch(2),             //  8: -> M (11)
        s_add_u32_imm(5, 5, 10), //  9: S
        s_branch(0),             // 10: -> M (11)
        s_add_u32_imm(4, 4, 1),  // 11: M (s5 phi from S/A)
        s_cmp_lg_imm(4, 2),      // 12
        s_cbranch_scc1(-12),     // 13: -> L_hdr (2)
    ];
    words_s3a.extend(STORE_S5);
    words_s3a.push(S_ENDPGM);
    let prog_s3a = build(&words_s3a, false);
    let plan_s3a = crate::cfg::plan(&prog_s3a).expect("S3a must plan");
    assert_eq!(plan_s3a.ladders.len(), 1);
    assert!(plan_s3a.header_body[plan_s3a.ladders[0].entry].is_some());
    let mod_s3a = emit_split("s3a_split_loop_header_ladder", &prog_s3a);
    assert_eq!(
        run_cfg_shader(&mod_s3a, 0, 0),
        Some(32),
        "2*(1+10) + 10 = 32"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3a, 1, 0),
        Some(32),
        "2*(1+10) + 10 = 32"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3a, 1, 1),
        Some(52),
        "2*(1+20) + 10 = 52"
    );

    // S3b: S3 loop itself inside an outer `LadderStep::Loop(0)`.
    let mut words_s3b = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry (outer ladder)
        s_cbranch_scc1(20),      //  3: -> E (24)
        s_add_u32_imm(5, 5, 3),  //  4: B1
        s_cmp_eq_imm(0, 1),      //  5
        s_cbranch_scc1(17),      //  6: -> E (24)
        s_mov_imm(6, 0),         //  7: L_outer header
        s_add_u32_imm(5, 5, 1),  //  8: L_inner_hdr (split header + inner ladder)
        s_cmp_eq_imm(0, 2),      //  9
        s_cbranch_scc1(4),       // 10: -> S_in (15)
        s_cmp_eq_imm(1, 0),      // 11: H_in
        s_cbranch_scc1(2),       // 12: -> S_in (15)
        s_add_u32_imm(5, 5, 20), // 13: A_in
        s_branch(2),             // 14: -> M_in (17)
        s_add_u32_imm(5, 5, 10), // 15: S_in
        s_branch(0),             // 16: -> M_in (17)
        s_add_u32_imm(6, 6, 1),  // 17: M_in
        s_cmp_lg_imm(6, 2),      // 18
        s_cbranch_scc1(-12),     // 19: -> L_inner_hdr (8)
        s_add_u32_imm(4, 4, 1),  // 20: Latch_outer
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-16),     // 22: -> L_outer (7)
        s_add_u32_imm(5, 5, 30), // 23: M_outer
        s_add_u32_imm(5, 5, 50), // 24: E
    ];
    words_s3b.extend(STORE_S5);
    words_s3b.push(S_ENDPGM);
    let prog_s3b = build(&words_s3b, false);
    let plan_s3b = crate::cfg::plan(&prog_s3b).expect("S3b must plan");
    assert_eq!(plan_s3b.ladders.len(), 2);
    let mod_s3b = emit_split("s3b_split_header_ladder_in_outer_ladder_loop", &prog_s3b);
    assert_eq!(run_cfg_shader(&mod_s3b, 0, 0), Some(50), "0 -> E");
    assert_eq!(run_cfg_shader(&mod_s3b, 1, 0), Some(53), "B1 -> E");
    assert_eq!(
        run_cfg_shader(&mod_s3b, 2, 0),
        Some(127),
        "3 + 2*2*(1+10) + 30 + 50 = 127"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3b, 3, 0),
        Some(127),
        "3 + 2*2*(1+10) + 30 + 50 = 127"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3b, 3, 1),
        Some(167),
        "3 + 2*2*(1+20) + 30 + 50 = 167"
    );
}

#[test]
fn s4_early_return_continuing_join_frontier_executes() {
    // S4a (dominated): P -> {S, H}; H -> {S, EarlyRet}; S -> M -> SyntheticLoop.
    let mut words_s4a = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(4),       //  3: -> S (8)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(2),       //  5: -> S (8)
        s_add_u32_imm(5, 5, 30), //  6: EarlyRet (pdom[P] == n)
    ];
    words_s4a.extend(STORE_S5); // 7..10
    words_s4a.push(S_ENDPGM); // 11
    words_s4a.extend([
        s_add_u32_imm(5, 5, 10), // 12: S
        s_cmp_eq_imm(0, 2),      // 13: M (after S; skips or enters synthetic loop)
        s_cbranch_scc1(4),       // 14: -> AfterLoop (19)
        s_add_u32_imm(5, 5, 2),  // 15: LH (synthetic)
        s_add_u32_imm(4, 4, 1),  // 16
        s_cmp_lg_imm(4, 3),      // 17
        s_cbranch_scc1(-4),      // 18: -> LH (15)
        s_add_u32_imm(5, 5, 50), // 19: AfterLoop
    ]);
    words_s4a.extend(STORE_S5);
    words_s4a.push(S_ENDPGM);
    words_s4a[3] = s_cbranch_scc1(8); // 3+1+8 = 12 (S)
    words_s4a[5] = s_cbranch_scc1(6); // 5+1+6 = 12 (S)
    let prog_s4a = build(&words_s4a, false);
    let plan_s4a = crate::cfg::plan(&prog_s4a).expect("S4a must plan");
    assert_eq!(plan_s4a.ladders.len(), 1);
    let mod_s4a = emit_split("s4a_dominated_early_return_frontier", &prog_s4a);
    assert_eq!(run_cfg_shader(&mod_s4a, 0, 0), Some(66), "P -> S -> M -> LH -> After");
    assert_eq!(run_cfg_shader(&mod_s4a, 1, 0), Some(66), "P -> H -> S -> M -> LH -> After");
    assert_eq!(run_cfg_shader(&mod_s4a, 2, 0), Some(60), "P -> H -> S -> M -> After");
    assert_eq!(run_cfg_shader(&mod_s4a, 1, 1), Some(30), "P -> H -> EarlyRet");

    // S4b (non-dominated): 0 -> {M, LH_multi}; LH_multi -> P;
    // P -> {S1, H}; H -> {S2, EarlyRet}; S1, S2 -> M.
    let mut words_s4b = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: 0
        s_cbranch_scc1(19),      //  3: -> M (23)
        s_add_u32_imm(4, 4, 1),  //  4: LH_multi
        s_cmp_eq_imm(1, 2),      //  5
        s_cbranch_scc1(5),       //  6: -> E1 (12)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_cmp_lg_imm(4, 2),      //  8
        s_cbranch_scc1(-6),      //  9: -> LH_multi (4)
        s_add_u32_imm(5, 5, 1),  // 10: E2
        s_branch(2),             // 11: -> P (14)
        s_add_u32_imm(5, 5, 5),  // 12: E1
        s_branch(0),             // 13: -> P (14)
        s_cmp_eq_imm(0, 1),      // 14: P (non-dominated early-return frontier)
        s_cbranch_scc1(9),       // 15: -> S1 (25)
        s_cmp_eq_imm(1, 0),      // 16: H
        s_cbranch_scc1(9),       // 17: -> S2 (27)
        s_add_u32_imm(5, 5, 30), // 18: EarlyRet
    ];
    words_s4b.extend(STORE_S5); // 19..22
    words_s4b.push(S_ENDPGM); // 23
    words_s4b.extend([
        s_add_u32_imm(5, 5, 10), // 24: S1
        s_branch(3),             // 25: -> M (29)
        s_add_u32_imm(5, 5, 20), // 26: S2
        s_branch(1),             // 27: -> M (29)
        s_add_u32_imm(5, 5, 50), // 28: M
    ]);
    words_s4b[3] = s_cbranch_scc1(24);  // 3+1+24 = 28 (M)
    words_s4b[15] = s_cbranch_scc1(8);  // 15+1+8 = 24 (S1)
    words_s4b[17] = s_cbranch_scc1(8);  // 17+1+8 = 26 (S2)
    words_s4b[25] = s_branch(2);        // 25+1+2 = 28 (M)
    words_s4b[27] = s_branch(0);        // 27+1+0 = 28 (M)
    words_s4b.extend(STORE_S5);
    words_s4b.push(S_ENDPGM);
    let prog_s4b = build(&words_s4b, false);
    let plan_s4b = crate::cfg::plan(&prog_s4b).expect("S4b must plan");
    assert_eq!(plan_s4b.ladders.len(), 1);
    let mod_s4b = emit_split("s4b_non_dominated_early_return_frontier", &prog_s4b);
    assert_eq!(run_cfg_shader(&mod_s4b, 0, 0), Some(50), "0 -> M");
    assert_eq!(
        run_cfg_shader(&mod_s4b, 1, 2),
        Some(65),
        "LH -> E1 -> P -> S1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s4b, 2, 0),
        Some(75),
        "LH -> E2 -> P -> H -> S2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s4b, 2, 1),
        Some(35),
        "LH -> E2 -> P -> H -> EarlyRet"
    );
}

#[test]
fn s5_multi_exit_synthetic_loop_in_ladder_executes_and_keeps_s5b_refusal() {
    // S5a: multi-exit synthetic loop inside a shared-arm DAG
    // `if (a && b) { multi_exit_loop } else { S } M:` with phis at `M` and a
    // ballot edge cast (`v_cmp_eq_u32_e64 s6, 0, v0` vs `s_mov_b32 s6, 7`).
    let mut words_s5 = vec![
        0x7E00_0280u32,          //  0: v_mov_b32 v0, 0
        s_mov_imm(5, 0),         //  1
        s_mov_imm(4, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(13),      //  4: -> S (18)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(11),      //  6: -> S (18)
        s_cmp_eq_imm(0, 1),      //  7: LH (multi-exit synthetic loop)
        s_cbranch_scc1(15),      //  8: -> M_cast (24)? adjusted below
        s_add_u32_imm(5, 5, 2),  //  9: body
        s_add_u32_imm(4, 4, 1),  // 10
        s_cmp_eq_imm(1, 1),      // 11
        s_cbranch_scc1(7),       // 12: -> E1 (20)
        s_cmp_lg_imm(4, 2),      // 13
        s_cbranch_scc1(-8),      // 14: -> LH (7)
        0xD4C2_0006,             // 15: latch_exit: v_cmp_eq_u32_e64 s6, 0, v0
        0x0002_0080,             // 16
        s_branch(7),             // 17: -> M (25)
        s_add_u32_imm(5, 5, 10), // 18: S
        s_mov_imm(6, 7),         // 19
        s_branch(4),             // 20: -> M (25)
        s_add_u32_imm(5, 5, 20), // 21: E1
        s_mov_imm(6, 3),         // 22
        s_branch(1),             // 23: -> M (25)
        s_mov_imm(6, 5),         // 24: LH_direct -> M (25)
        0x8005_0605,             // 25: M: s_add_u32 s5, s5, s6
        s_add_u32_imm(5, 5, 50), // 26
    ];
    words_s5[4] = s_cbranch_scc1(13);  // 4+1+13 = 18 (S)
    words_s5[6] = s_cbranch_scc1(11);  // 6+1+11 = 18 (S)
    words_s5[8] = s_cbranch_scc1(15);  // 8+1+15 = 24 (LH_direct)
    words_s5[12] = s_cbranch_scc1(8);  // 12+1+8 = 21 (E1)
    words_s5[14] = s_cbranch_scc1(-8); // 14+1-8 = 7 (LH)
    words_s5[17] = s_branch(7);        // 17+1+7 = 25 (M)
    words_s5[20] = s_branch(4);        // 20+1+4 = 25 (M)
    words_s5[23] = s_branch(1);        // 23+1+1 = 25 (M)
    words_s5.extend(STORE_S5);
    words_s5.push(S_ENDPGM);
    let prog_s5 = build(&words_s5, false);
    let plan_s5 = crate::cfg::plan(&prog_s5).expect("S5a must plan");
    assert_eq!(plan_s5.ladders.len(), 1);
    assert!(
        plan_s5.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let mod_s5 = emit_split("s5a_multi_exit_ladder_with_cast", &prog_s5);
    assert_eq!(run_cfg_shader(&mod_s5, 0, 0), Some(67), "P -> S -> M");
    assert_eq!(run_cfg_shader(&mod_s5, 2, 0), Some(67), "P -> H -> S -> M");
    assert_eq!(run_cfg_shader(&mod_s5, 1, 1), Some(55), "P -> H -> LH -> M");
    assert_eq!(
        run_cfg_shader(&mod_s5, 2, 1),
        Some(75),
        "P -> H -> LH -> E1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s5, 2, 2),
        Some(55),
        "P -> H -> LH (2 iters, ballot cast=1) -> M"
    );

    // S5b: synthetic loop inside an outer synthetic `LadderStep::Loop`
    // escaping to a second target outside `lp_c.body U {lp_c.after}` stays refused.
    let mut words_esc = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(13),      //  4: -> S (18)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(11),      //  6: -> S (18)
        s_add_u32_imm(5, 5, 1),  //  7: LH_c (synthetic outer step)
        s_cmp_eq_imm(0, 2),      //  8
        s_cbranch_scc1(7),       //  9: -> Latch_c (17)
        s_add_u32_imm(5, 5, 2),  // 10: LH_d (escapes to M AND Extra)
        s_cmp_eq_imm(1, 2),      // 11
        s_cbranch_scc1(8),       // 12: -> M (21)
        s_add_u32_imm(6, 6, 1),  // 13
        s_cmp_lg_imm(6, 2),      // 14
        s_cbranch_scc1(-6),      // 15: -> LH_d (10)
        s_branch(0),             // 16: -> Latch_c (17)
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_lg_imm(4, 2),      // 18
        s_cbranch_scc1(-12),     // 19: -> LH_c (7)
        s_branch(0),             // 20: -> M (21)
    ];
    words_esc.truncate(17);
    words_esc.extend([
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_lg_imm(4, 2),      // 18
        s_cbranch_scc1(-13),     // 19: -> LH_c (7)
        s_branch(2),             // 20: -> M (23)
        s_add_u32_imm(5, 5, 10), // 21: S
        s_branch(0),             // 22: -> M (23)
        s_add_u32_imm(5, 5, 50), // 23: M
    ]);
    words_esc[4] = s_cbranch_scc1(16);  // 4+1+16 = 21 (S)
    words_esc[6] = s_cbranch_scc1(14);  // 6+1+14 = 21 (S)
    words_esc[9] = s_cbranch_scc1(7);   // 9+1+7 = 17 (Latch_c)
    words_esc[12] = s_cbranch_scc1(10); // 12+1+10 = 23 (M)
    words_esc.extend(STORE_S5);
    words_esc.push(S_ENDPGM);
    let prog_esc = build(&words_esc, false);
    assert_eq!(
        compute_refusal(&prog_esc, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn multi_latch_branches_demo_and_edge_casts_execute() {
    // 1. Verbatim mirror of `bin/branches.rs` CFG-1 Program 24:
    //    direct early continue `L_early` + tail-duplicated continue ladder
    //    `S -> {L_a, L_b}` -> Continue(0) (2 effective Continue predecessors).
    let branches_multi_latch_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0x8004_8104, //  2: H: s_add_u32 s4, s4, 1
        0x8005_8105, //  3: s_add_u32 s5, s5, 1
        0xBF06_8404, //  4: s_cmp_eq_u32 s4, 4
        0xBF85_000A, //  5: s_cbranch_scc1 -> 16 (M)
        0xBF06_0400, //  6: Body1: s_cmp_eq_u32 s0, s4
        0xBF85_0006, //  7: s_cbranch_scc1 -> 14 (L_early)
        0xBF06_8001, //  8: S: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  9: s_cbranch_scc1 -> 12 (L_a)
        0x8005_9405, // 10: L_b: s_add_u32 s5, s5, 20
        0xBF82_FFF6, // 11: s_branch -> 2 (H)
        0x8005_8A05, // 12: L_a: s_add_u32 s5, s5, 10
        0xBF82_FFF4, // 13: s_branch -> 2 (H)
        0x8005_8505, // 14: L_early: s_add_u32 s5, s5, 5
        0xBF82_FFF2, // 15: s_branch -> 2 (H)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0x7E00_0204, // 20: v_mov_b32 v0, s4
        0x7E02_0284, // 21: v_mov_b32 v1, 4
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let prog_demo = build(&branches_multi_latch_words, false);
    let plan_demo = crate::cfg::plan(&prog_demo).expect("demo multi-latch plans");
    assert_eq!(plan_demo.loops[0].latches.len(), 3);
    assert_eq!(plan_demo.ladders.len(), 1);
    assert_eq!(
        plan_demo.ladders[0].exits,
        [crate::cfg::Target::Continue(0)]
    );
    let mod_demo = emit_split("branches_demo_multi_latch", &prog_demo);
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, exp_s5, exp_s4) in [(0, 0, 34, 4), (0, 1, 64, 4), (1, 0, 29, 4), (1, 1, 49, 4)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&mod_demo.words, &mut env);
        assert_eq!(
            (
                env.memory.get(&BASE).copied(),
                env.memory.get(&(BASE + 4)).copied()
            ),
            (Some(exp_s5), Some(exp_s4)),
            "branches demo multi-latch s0={s0}, s1={s1}"
        );
    }

    // 2. Pure 1-predecessor Continue OpPhi: all latches (`L_a`, `L_b`) are
    //    collapsed inside one ladder (`S -> {L_a, L_b}; L_a -> H; L_b -> H`),
    //    emitting a legal 1-pair OpPhi in Continue(0).
    let mut words_1pred = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_add_u32_imm(4, 4, 1),  //  2: H
        s_cmp_eq_imm(4, 3),      //  3
        s_cbranch_scc1(7),       //  4: -> M (12)
        s_cmp_eq_imm(0, 0),      //  5: S (ladder entry)
        s_cbranch_scc1(2),       //  6: -> L_a (9)
        s_add_u32_imm(5, 5, 20), //  7: L_b
        s_branch(-7),            //  8: -> H (2)
        s_add_u32_imm(5, 5, 10), //  9: L_a
        s_branch(-9),            // 10: -> H (2)
        S_ENDPGM,                // 11: unreachable? No! Put M at 11!
    ];
    words_1pred.pop();
    words_1pred[4] = s_cbranch_scc1(6); // 4+1+6 = 11 (M)
    words_1pred.extend(STORE_S5);
    words_1pred.push(S_ENDPGM);
    let prog_1pred = build(&words_1pred, false);
    let mod_1pred = emit_split("multi_latch_1pred_ladder_continue", &prog_1pred);
    assert_eq!(run_cfg_shader(&mod_1pred, 0, 0), Some(20), "L_a x 2 = 20");
    assert_eq!(run_cfg_shader(&mod_1pred, 1, 0), Some(40), "L_b x 2 = 40");

    // 3a. Direct multi-latch with f32/u32 bitcast edge cast on one latch only.
    let words_cast = vec![
        s_mov_imm(4, 0),        //  0: s4 = 0
        0x7E04_0280,            //  1: v_mov_b32 v2, 0 (Ty::U32)
        0x7E06_02FF,            //  2: v_mov_b32 v3, 0.5f32
        0x3F00_0000,            //  3
        s_add_u32_imm(4, 4, 1), //  4: H
        s_cmp_eq_imm(4, 2),     //  5
        s_cbranch_scc1(6),      //  6: -> Exit (13)
        s_cmp_eq_imm(0, 0),     //  7
        s_cbranch_scc1(2),      //  8: -> LatchF32 (11)
        0x7E04_02AA,            //  9: LatchU32: v_mov_b32 v2, 42 (Ty::U32)
        s_branch(-7),           // 10: -> H (4)
        0x0604_06F2,            // 11: LatchF32: v_add_f32 v2, 1.0, v3 (Ty::F32 -> 1.5)
        s_branch(-9),           // 12: -> H (4)
        0x7E02_0280,            // 13: Exit: v_mov_b32 v1, 0
        0xDC70_8000,            // 14: global_store_dword v1, v2, s[2:3]
        0x0002_0201,            // 15
        S_ENDPGM,               // 16
    ];
    let prog_cast = build(&words_cast, false);
    let mod_cast = emit_split("multi_latch_f32_u32_edge_cast", &prog_cast);
    assert!(
        opcodes(&mod_cast.words).contains(&OP_BITCAST),
        "latch 1 needs f32->u32 bitcast"
    );
    let mut mem_c0 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_cast.words,
        &[0, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_c0,
    );
    assert_eq!(
        mem_c0.get(&BASE).copied(),
        Some(1.5f32.to_bits()),
        "f32 latch bitcast"
    );
    let mut mem_c1 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_cast.words,
        &[1, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_c1,
    );
    assert_eq!(mem_c1.get(&BASE).copied(), Some(42), "u32 latch");

    // 3b. Verify `prog_cast` lowered block 7 (`S`) as a ladder exiting to Continue(0).
    assert_eq!(crate::cfg::plan(&prog_cast).unwrap().ladders.len(), 1);

    // 3c. Non-ladder direct multi-latch f32/u32 edge cast (2 effective preds in Continue(0)):
    //     H -> {LatchF32, Exit}; LatchF32 -> {H, LatchU32}; LatchU32 -> H (0 ladders).
    let words_direct_cast = [
        s_mov_imm(4, 0),        //  0
        0x7E04_0280,            //  1: v_mov_b32 v2, 0
        0x7E06_02FF,            //  2: v_mov_b32 v3, 0.5f32
        0x3F00_0000,            //  3
        s_add_u32_imm(4, 4, 1), //  4: H
        s_cmp_eq_imm(4, 2),     //  5
        s_cbranch_scc1(5),      //  6: -> Exit (12)
        0x0604_06F2,            //  7: LatchF32: v_add_f32 v2, 1.0, v3
        s_cmp_eq_imm(0, 0),     //  8
        s_cbranch_scc1(-6),     //  9: -> H (4)
        0x7E04_02AA,            // 10: LatchU32: v_mov_b32 v2, 42
        s_branch(-8),           // 11: -> H (4)
        0x7E02_0280,            // 12: Exit
        0xDC70_8000,            // 13
        0x0002_0201,            // 14
        S_ENDPGM,               // 15
    ];
    let prog_dc = build(&words_direct_cast, false);
    assert!(crate::cfg::plan(&prog_dc).unwrap().ladders.is_empty());
    let mod_dc = emit_split("multi_latch_direct_f32_u32_edge_cast", &prog_dc);
    assert!(opcodes(&mod_dc.words).contains(&OP_BITCAST));
    let mut mem_dc0 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_dc.words,
        &[0, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_dc0,
    );
    assert_eq!(mem_dc0.get(&BASE).copied(), Some(1.5f32.to_bits()));
    let mut mem_dc1 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_dc.words,
        &[1, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_dc1,
    );
    assert_eq!(mem_dc1.get(&BASE).copied(), Some(42));

    // 3d. Mask-ballot (`put_mask_ballot`) edge cast on one latch of a multi-latch loop.
    //     s2 == 0 -> v_cmp_lt_u32 s5, v0, 4 (Ty::Bool -> ballot 0xF);
    //     s2 != 0 -> s_mov_b32 s5, 42 (Ty::U32).
    let words_ballot = [
        s_mov_imm(4, 0),        //  0: s4 = 0
        s_mov_imm(5, 0),        //  1: s5 = 0 (Ty::U32)
        s_add_u32_imm(4, 4, 1), //  2: H: s4 += 1
        s_cmp_eq_imm(4, 3),     //  3
        s_cbranch_scc1(7),      //  4: -> Exit (12)
        s_cmp_eq_imm(2, 0),     //  5: s2 == 0?
        s_cbranch_scc1(2),      //  6: -> LatchBallot (9)
        s_mov_imm(5, 42),       //  7: LatchU32: s5 = 42
        s_branch(-7),           //  8: -> H (2)
        0xD4C1_0005,            //  9: LatchBallot: v_cmp_lt_u32 s5, v0, 4 (Ty::Bool)
        (132 << 9) | 256,       // 10
        s_branch(-10),          // 11: -> H (2)
        0x7E00_0205,            // 12: Exit: v_mov_b32 v0, s5
        0x7E02_0280,            // 13: v_mov_b32 v1, 0
        0xDC70_8000,            // 14: global_store_dword v1, v0, s[0:1]
        0x0000_0001,            // 15
        S_ENDPGM,               // 16
    ];
    let prog_ballot = build(&words_ballot, false);
    let mod_ballot = emit_compute(&prog_ballot, &thread_id_io(&prog_ballot), 3, [32, 1, 1])
        .expect("emit ballot multi-latch");
    dump_module("multi_latch_mask_ballot_edge_cast", &mod_ballot.words);
    assert!(
        opcodes(&mod_ballot.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "mask-ballot edge cast emits OpGroupNonUniformBallot"
    );
    let mut mem_b0 = std::collections::BTreeMap::new();
    eval_spirv_wave(&mod_ballot.words, &[0x1000, 0, 0], 32, &mut mem_b0);
    assert_eq!(mem_b0.get(&0x1000), Some(&0xF));
    let mut mem_b1 = std::collections::BTreeMap::new();
    eval_spirv_wave(&mod_ballot.words, &[0x1000, 0, 1], 32, &mut mem_b1);
    assert_eq!(mem_b1.get(&0x1000), Some(&42));

    // 4. Multi-latch + multi-exit loop with non-header `carried` value (`s6`).
    //    2 continues (L_early, L_bot) and 2 outside exits (ExitA -> M, M).
    let mut words_me = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_add_u32_imm(4, 4, 1),  //  3: H
        s_mov_imm(6, 7),         //  4: carried s6 defined in body
        s_cmp_eq_imm(4, 3),      //  5
        s_cbranch_scc1(10),      //  6: -> M (17)
        s_cmp_eq_imm(0, 0),      //  7
        s_cbranch_scc1(6),       //  8: -> L_early (15)
        s_cmp_eq_imm(1, 0),      //  9
        s_cbranch_scc1(4),       // 10: -> ExitA (15? adjust below)
        s_add_u32_imm(5, 5, 20), // 11: L_bot
        s_branch(-10),           // 12: -> H (3)
        s_add_u32_imm(5, 5, 10), // 13: L_early
        s_branch(-12),           // 14: -> H (3)
        s_add_u32_imm(6, 6, 30), // 15: ExitA (reads carried s6!)
        0x8005_0605,             // 16: s_add_u32 s5, s5, s6
        s_add_u32_imm(5, 5, 1),  // 17: M
        0x8005_0605,             // 18: s_add_u32 s5, s5, s6 (also reads s6!)
    ];
    words_me[6] = s_cbranch_scc1(10); // 6+1+10 = 17 (M)
    words_me[8] = s_cbranch_scc1(4); // 8+1+4 = 13 (L_early)
    words_me[10] = s_cbranch_scc1(4); // 10+1+4 = 15 (ExitA)
    words_me.extend(STORE_S5);
    words_me.push(S_ENDPGM);
    let prog_me = build(&words_me, false);
    let plan_me = crate::cfg::plan(&prog_me).expect("multi-latch multi-exit");
    assert_eq!(plan_me.loops[0].latches.len(), 2);
    assert_eq!(plan_me.loops[0].successors.len(), 2);
    let mod_me = emit_split("multi_latch_multi_exit_carried", &prog_me);
    assert_eq!(
        run_cfg_shader(&mod_me, 0, 0),
        Some(28),
        "L_early x 2 -> M: 20 + 1 + 7"
    );
    assert_eq!(
        run_cfg_shader(&mod_me, 1, 0),
        Some(75),
        "ExitA -> M: (7+30) + 1 + 37"
    );
    assert_eq!(
        run_cfg_shader(&mod_me, 1, 1),
        Some(48),
        "L_bot x 2 -> M: 40 + 1 + 7"
    );

    // 5. Multi-latch loop as `LadderStep::Loop(0)` inside an outer S2 ladder:
    //    P -> {S, H}; H -> {L_sub, S}; L_sub (multi-latch) -> M; S -> M.
    let mut words_step = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(11),      //  3: -> S (15)
        s_cmp_eq_imm(0, 1),      //  4: H
        s_cbranch_scc1(9),       //  5: -> S (15)
        s_add_u32_imm(4, 4, 1),  //  6: L_sub (multi-latch LadderStep::Loop!)
        s_cmp_eq_imm(4, 3),      //  7
        s_cbranch_scc1(8),       //  8: -> M (17)
        s_cmp_eq_imm(1, 0),      //  9
        s_cbranch_scc1(2),       // 10: -> L_sub_early (13)
        s_add_u32_imm(5, 5, 20), // 11: L_sub_bot
        s_branch(-7),            // 12: -> L_sub (6)
        s_add_u32_imm(5, 5, 10), // 13: L_sub_early
        s_branch(-9),            // 14: -> L_sub (6)
        s_add_u32_imm(5, 5, 10), // 15: S
        s_branch(0),             // 16: -> M (17)
        s_add_u32_imm(5, 5, 50), // 17: M
    ];
    words_step[3] = s_cbranch_scc1(11);
    words_step[5] = s_cbranch_scc1(9);
    words_step[8] = s_cbranch_scc1(8);
    words_step.extend(STORE_S5);
    words_step.push(S_ENDPGM);
    let prog_step = build(&words_step, false);
    let plan_step = crate::cfg::plan(&prog_step).expect("multi-latch LadderStep::Loop");
    assert_eq!(plan_step.loops[0].latches.len(), 2);
    assert!(plan_step.loops[0].synthetic);
    assert!(
        plan_step
            .ladders
            .iter()
            .any(|l| l.steps.contains(&crate::cfg::LadderStep::Loop(0))),
        "outer ladder steps through multi-latch Loop(0): {:?}",
        plan_step.ladders
    );
    let mod_step = emit_split("multi_latch_ladder_step_loop", &prog_step);
    assert_eq!(run_cfg_shader(&mod_step, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_step, 1, 0),
        Some(60),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_step, 2, 0),
        Some(70),
        "P -> H -> L_sub(early) -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_step, 2, 1),
        Some(90),
        "P -> H -> L_sub(bot) -> M"
    );

    // 6. Verbatim mirror of `bin/execwave.rs` W20 (EXEC-masked multi-continue
    //    loop) in both wave32 and wave64.
    let w20_words: [u32; 25] = [
        0x3400_0082, //  0: v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, //  1: v_mov_b32 v1, 0
        0xBE8C_047E, //  2: s_mov_b64 s[12:13], exec
        0x7D88_0090, //  3: v_cmp_gt_u32 vcc, 16, v0 (lanes 0..4)
        0xBE8E_246A, //  4: s_and_saveexec_b64 s[14:15], vcc
        0xBE84_0380, //  5: s_mov_b32 s4, 0
        0x8004_8104, //  6: H: s_add_u32 s4, s4, 1
        0xBF06_8404, //  7: s_cmp_eq_u32 s4, 4
        0xBF85_000C, //  8: s_cbranch_scc1 -> 21 (Exit)
        0x4A02_0281, //  9: v_add_nc_u32 v1, 1, v1
        0xBE8E_047E, // 10: s_mov_b64 s[14:15], exec
        0xBF06_8104, // 11: s_cmp_eq_u32 s4, 1
        0xBF84_0001, // 12: s_cbranch_scc0 -> 14
        0x7DA8_0080, // 13: v_cmpx_gt_u32 0, v0 (exec = 0)
        0xBF88_0003, // 14: s_cbranch_execz -> 18 (EarlyContinue)
        0x7DA8_0088, // 15: v_cmpx_gt_u32 8, v0 (lanes 0, 1)
        0x4A02_028A, // 16: v_add_nc_u32 v1, 10, v1
        0xBF82_FFF4, // 17: s_branch -> 6 (H)
        0xBEFE_040E, // 18: EarlyContinue: s_mov_b64 exec, s[14:15]
        0x4A02_0285, // 19: v_add_nc_u32 v1, 5, v1
        0xBF82_FFF1, // 20: s_branch -> 6 (H)
        0xBEFE_040C, // 21: Exit: s_mov_b64 exec, s[12:13]
        0xDC70_8000, // 22: global_store_dword v0, v1, s[0:1]
        0x0000_0100, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    for (wave64, lanes, dump_name) in [
        (false, 32usize, "exec_wave32_multi_continue_w20"),
        (true, 64usize, "exec_wave64_multi_continue_w20"),
    ] {
        let prog_w20 = build(&w20_words, wave64);
        let mod_w20 = emit_compute(&prog_w20, &thread_id_io(&prog_w20), 2, [lanes as u32, 1, 1])
            .expect("emit W20");
        dump_module(dump_name, &mod_w20.words);
        assert_eq!(mod_w20.required_subgroup_size, Some(lanes as u32));
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_w20.words, &[0x1000, 0], lanes, &mut mem);
        for lane in 0..lanes as u64 {
            let expected = match lane {
                0 | 1 => 28,
                2 | 3 => 7,
                _ => 0,
            };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "wave64={wave64} lane={lane}"
            );
        }
    }

    // 7. Two-level outer continue from nested loop now emits valid SPIR-V (#164),
    //    while a 3-level nested continue stays refused fail-closed.
    let nested_continue_words = [
        s_mov_imm(4, 0),        //  0
        s_mov_imm(5, 0),        //  1
        s_add_u32_imm(4, 4, 1), //  2: outer header
        s_cmp_eq_imm(4, 3),     //  3
        s_cbranch_scc1(7),      //  4: -> Exit (12)
        s_add_u32_imm(5, 5, 1), //  5: inner header
        s_cmp_eq_imm(0, 0),     //  6
        s_cbranch_scc1(3),      //  7: -> inner_exit (11)
        s_cmp_eq_imm(5, 2),     //  8: inner_latch
        s_cbranch_scc1(-8),     //  9: -> outer header (2)
        s_branch(-6),           // 10: -> inner header (5)
        s_branch(-10),          // 11: inner_exit -> outer header (2)
        S_ENDPGM,               // 12: Exit
    ];
    let prog_nested_ok = build(&nested_continue_words, false);
    let mod_nested_ok = emit_compute(&prog_nested_ok, &no_io(), 2, [1, 1, 1])
        .expect("2-level nested continue emits");
    dump_module("nested_continue_two_level_ok", &mod_nested_ok.words);

    let three_level_continue_words = [
        s_mov_imm(4, 0),        //  0
        s_mov_imm(5, 0),        //  1
        s_mov_imm(6, 0),        //  2
        s_add_u32_imm(4, 4, 1), //  3: outer header
        s_cmp_eq_imm(4, 3),     //  4
        s_cbranch_scc1(11),     //  5: -> Exit (17)
        s_add_u32_imm(5, 5, 1), //  6: mid header
        s_cmp_eq_imm(5, 3),     //  7
        s_cbranch_scc1(7),      //  8: -> mid_exit (16)
        s_add_u32_imm(6, 6, 1), //  9: inner header
        s_cmp_eq_imm(0, 0),     // 10
        s_cbranch_scc1(3),      // 11: -> inner_exit (15)
        s_cmp_eq_imm(6, 2),     // 12: inner_latch
        s_cbranch_scc1(-11),    // 13: -> outer header (3)
        s_branch(-6),           // 14: -> inner header (9)
        s_branch(-10),          // 15: inner_exit -> mid header (6)
        s_branch(-14),          // 16: mid_exit -> outer header (3)
        S_ENDPGM,               // 17: Exit
    ];
    let prog_nested_refuse = build(&three_level_continue_words, false);
    assert_eq!(
        compute_refusal(&prog_nested_refuse, 2),
        "loop continue from nested loop"
    );
}

#[test]
fn s5_variants_and_carried_value_execute() {
    // S5-v2: two non-join arms (E1 -> M, E2 -> M).
    let mut words_v2 = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(11),      //  3: -> S (15)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(9),       //  5: -> S (15)
        s_cmp_eq_imm(0, 1),      //  6: LH
        s_cbranch_scc1(10),      //  7: -> E1 (18)
        s_add_u32_imm(5, 5, 2),  //  8: body
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> LH (6)
        s_add_u32_imm(5, 5, 30), // 12: E2
        s_branch(7),             // 13: -> M (21)? Wait: 13+1+6 = 20 (M)!
        S_ENDPGM,                // 14: pad
        s_add_u32_imm(5, 5, 10), // 15: S
        s_branch(3),             // 16: -> M (20)
        S_ENDPGM,                // 17: pad
        s_add_u32_imm(5, 5, 20), // 18: E1
        s_branch(0),             // 19: -> M (20)
        s_add_u32_imm(5, 5, 50), // 20: M
    ];
    words_v2[13] = s_branch(6); // 13+1+6 = 20 (M)
    words_v2.extend(STORE_S5);
    words_v2.push(S_ENDPGM);
    let prog_v2 = build(&words_v2, false);
    let mod_v2 = emit_split("s5_v2_two_non_join_arms", &prog_v2);
    assert_eq!(run_cfg_shader(&mod_v2, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(run_cfg_shader(&mod_v2, 2, 0), Some(60), "P -> H -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_v2, 1, 1),
        Some(70),
        "P -> H -> LH -> E1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_v2, 2, 1),
        Some(84),
        "P -> H -> LH (2 iters) -> E2 -> M"
    );

    // S5-v3: internal join `J` dominated by `LH` with a non-header `carried`
    // value (`s8` defined in `body`) read directly in `J` alongside `s5` phi,
    // feeding `After -> M`.
    let mut words_v3 = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(8, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(17),      //  4: -> S (22)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(15),      //  6: -> S (22)
        s_add_u32_imm(4, 4, 1),  //  7: LH
        s_branch(0),             //  8: -> body (9)
        0x8008_9404,             //  9: body: s_add_u32 s8, s4, 20 (carried!)
        s_cmp_eq_imm(1, 1),      // 10
        s_cbranch_scc1(4),       // 11: -> E1 (16)
        s_add_u32_imm(5, 5, 2),  // 12: body2
        s_cmp_lg_imm(4, 2),      // 13
        s_cbranch_scc1(-8),      // 14: -> LH (7)
        s_branch(2),             // 15: -> J (18)
        s_add_u32_imm(5, 5, 30), // 16: E1
        s_branch(0),             // 17: -> J (18)
        0x8005_0805,             // 18: J: s_add_u32 s5, s5, s8 (uses carried s8)
        s_add_u32_imm(5, 5, 5),  // 19: After
        s_branch(3),             // 20: -> M (24)
        S_ENDPGM,                // 21: pad
        s_add_u32_imm(5, 5, 10), // 22: S
        s_branch(0),             // 23: -> M (24)
        s_add_u32_imm(5, 5, 50), // 24: M
    ];
    words_v3[4] = s_cbranch_scc1(17); // 4+1+17 = 22 (S)
    words_v3[6] = s_cbranch_scc1(15); // 6+1+15 = 22 (S)
    words_v3.extend(STORE_S5);
    words_v3.push(S_ENDPGM);
    let prog_v3 = build(&words_v3, false);
    let plan_v3 = crate::cfg::plan(&prog_v3).expect("S5-v3 must plan");
    assert!(
        plan_v3
            .merges
            .iter()
            .any(|m| !m.carried.is_empty()),
        "S5-v3 carries non-header body value into J: {:?}",
        plan_v3.merges
    );
    let mod_v3 = emit_split("s5_v3_internal_join_carried", &prog_v3);
    assert_eq!(run_cfg_shader(&mod_v3, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(run_cfg_shader(&mod_v3, 1, 0), Some(60), "P -> H -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_v3, 1, 1),
        Some(106),
        "P -> H -> LH -> body(s8=21) -> E1(30) -> J(51) -> After(56) -> M(106)"
    );
    assert_eq!(
        run_cfg_shader(&mod_v3, 1, 2),
        Some(81),
        "P -> H -> LH (2 iters, s8=22, s5=4) -> J(26) -> After(31) -> M(81)"
    );

    // S5 `to_return` (`join == None`): all arms end on their own `s_endpgm`.
    let mut words_ret = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(9),       //  3: -> S (13)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(7),       //  5: -> S (13)
        s_cmp_eq_imm(0, 1),      //  6: LH
        s_cbranch_scc1(12),      //  7: -> E1 (20)? adjusted below
        s_add_u32_imm(5, 5, 2),  //  8: body
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> LH (6)
        s_add_u32_imm(5, 5, 30), // 12: E2
    ];
    words_ret.extend(STORE_S5); // 13..16
    words_ret.push(S_ENDPGM); // 17
    let s_idx = words_ret.len(); // 18
    words_ret.push(s_add_u32_imm(5, 5, 10)); // S
    words_ret.extend(STORE_S5);
    words_ret.push(S_ENDPGM);
    let e1_idx = words_ret.len();
    words_ret.push(s_add_u32_imm(5, 5, 20)); // E1
    words_ret.extend(STORE_S5);
    words_ret.push(S_ENDPGM);
    words_ret[3] = s_cbranch_scc1((s_idx as i16) - 4);
    words_ret[5] = s_cbranch_scc1((s_idx as i16) - 6);
    words_ret[7] = s_cbranch_scc1((e1_idx as i16) - 8);
    let prog_ret = build(&words_ret, false);
    let plan_ret = crate::cfg::plan(&prog_ret).expect("S5 to_return must plan");
    assert!(plan_ret.merges.iter().any(|m| m.dispatch_x && m.to_return));
    let mod_ret = emit_split("s5_to_return_multi_exit_ladder", &prog_ret);
    assert_eq!(run_cfg_shader(&mod_ret, 0, 0), Some(10), "P -> S");
    assert_eq!(run_cfg_shader(&mod_ret, 2, 0), Some(10), "P -> H -> S");
    assert_eq!(
        run_cfg_shader(&mod_ret, 1, 1),
        Some(20),
        "P -> H -> LH -> E1"
    );
    assert_eq!(
        run_cfg_shader(&mod_ret, 2, 1),
        Some(34),
        "P -> H -> LH (2 iters) -> E2"
    );
}

#[test]
fn branches_s5_multi_exit_ladder_shaders_execute() {
    // Mirrors the S5-v1 and S5-v3 shaders in `crates/gantry-host/src/bin/branches.rs`
    // verbatim.
    let s5_v1_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_000B, //  3: s_cbranch_scc1 -> S (15)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0009, //  5: s_cbranch_scc1 -> S (15)
        0xBF06_8100, //  6: LH: s_cmp_eq_u32 s0, 1
        0xBF85_000B, //  7: s_cbranch_scc1 -> M (19)
        0x8005_8205, //  8: body: s_add_u32 s5, s5, 2
        0x8004_8104, //  9: s_add_u32 s4, s4, 1
        0xBF06_8101, // 10: s_cmp_eq_u32 s1, 1
        0xBF85_0005, // 11: s_cbranch_scc1 -> E1 (17)
        0xBF07_8204, // 12: s_cmp_lg_u32 s4, 2
        0xBF85_FFF8, // 13: s_cbranch_scc1 -> LH (6)
        0xBF82_0004, // 14: s_branch -> M (19)
        0x8005_8A05, // 15: S: s_add_u32 s5, s5, 10
        0xBF82_0002, // 16: s_branch -> M (19)
        0x8005_9405, // 17: E1: s_add_u32 s5, s5, 20
        0xBF82_0000, // 18: s_branch -> M (19)
        0x8005_B205, // 19: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 20: v_mov_b32 v0, s5
        0x7E02_0280, // 21: v_mov_b32 v1, 0
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let prog_v1 = build(&s5_v1_words, false);
    let mod_v1 = emit_split("branches_s5_v1", &prog_v1);
    assert_eq!(run_cfg_shader(&mod_v1, 0, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v1, 2, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v1, 1, 1), Some(50));
    assert_eq!(run_cfg_shader(&mod_v1, 2, 1), Some(72));
    assert_eq!(run_cfg_shader(&mod_v1, 2, 2), Some(54));

    let s5_v3_words: [u32; 28] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBE88_0380, //  2: s_mov_b32 s8, 0
        0xBF06_8000, //  3: P: s_cmp_eq_u32 s0, 0
        0xBF85_000F, //  4: s_cbranch_scc1 -> S (20)
        0xBF06_8001, //  5: H: s_cmp_eq_u32 s1, 0
        0xBF85_000D, //  6: s_cbranch_scc1 -> S (20)
        0x8004_8104, //  7: LH: s_add_u32 s4, s4, 1
        0xBF82_0000, //  8: s_branch -> body (9)
        0x8008_9404, //  9: body: s_add_u32 s8, s4, 20 (carried!)
        0xBF06_8101, // 10: s_cmp_eq_u32 s1, 1
        0xBF85_0004, // 11: s_cbranch_scc1 -> E1 (16)
        0x8005_8205, // 12: body2: s_add_u32 s5, s5, 2
        0xBF07_8204, // 13: s_cmp_lg_u32 s4, 2
        0xBF85_FFF8, // 14: s_cbranch_scc1 -> LH (7)
        0xBF82_0002, // 15: s_branch -> J (18)
        0x8005_9E05, // 16: E1: s_add_u32 s5, s5, 30
        0xBF82_0000, // 17: s_branch -> J (18)
        0x8005_0805, // 18: J: s_add_u32 s5, s5, s8
        0xBF82_0002, // 19: s_branch -> M (22)
        0x8005_8A05, // 20: S: s_add_u32 s5, s5, 10
        0xBF82_0000, // 21: s_branch -> M (22)
        0x8005_B205, // 22: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 23: v_mov_b32 v0, s5
        0x7E02_0280, // 24: v_mov_b32 v1, 0
        0xDC70_8000, // 25: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 26
        0xBF81_0000, // 27: s_endpgm
    ];
    let prog_v3 = build(&s5_v3_words, false);
    let mod_v3 = emit_split("branches_s5_v3_carried", &prog_v3);
    assert_eq!(run_cfg_shader(&mod_v3, 0, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v3, 1, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v3, 1, 1), Some(101));
    assert_eq!(run_cfg_shader(&mod_v3, 1, 2), Some(76));
}

#[test]
fn deferred_loop_header_and_shared_bare_end_execute() {
    const BASE: u64 = 0x1000_0000;

    // 1. Verbatim mirror of `bin/branches.rs` CFG-3 Program 27:
    //    deferred breaking loop header with unconditional latch `T`.
    let deferred_hdr_words: [u32; 25] = [
        0xBE84_0380, //  0: s_mov_b32 s4, 0
        0xBE85_0380, //  1: s_mov_b32 s5, 0
        0xBF0A_8204, //  2: H: s_cmp_lt_u32 s4, 2
        0xBF85_0007, //  3: s_cbranch_scc1 -> B (11)
        0xBF06_8000, //  4: A: s_cmp_eq_u32 s0, 0
        0xBF85_000A, //  5: s_cbranch_scc1 -> M (16)
        0x8005_8505, //  6: A2: s_add_u32 s5, s5, 5
        0xBF06_8304, //  7: s_cmp_eq_u32 s4, 3
        0xBF85_0007, //  8: s_cbranch_scc1 -> M (16)
        0x8004_8104, //  9: T: s_add_u32 s4, s4, 1 (unconditional latch)
        0xBF82_FFF7, // 10: s_branch -> H (2)
        0x8005_8A05, // 11: B: s_add_u32 s5, s5, 10
        0xBF06_8001, // 12: s_cmp_eq_u32 s1, 0
        0xBF85_FFFB, // 13: s_cbranch_scc1 -> T (9)
        0x8005_0105, // 14: B2: s_add_u32 s5, s5, s1
        0xBF82_FFF9, // 15: s_branch -> T (9)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0x7E00_0204, // 20: v_mov_b32 v0, s4
        0x7E02_0284, // 21: v_mov_b32 v1, 4
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let prog_hdr = build(&deferred_hdr_words, false);
    let plan_hdr = crate::cfg::plan(&prog_hdr).expect("deferred breaking loop header");
    let h = plan_hdr.loops[0].header;
    assert!(plan_hdr.header_body[h].is_some());
    assert!(plan_hdr.ladder_at[h].is_some());
    let mod_hdr = emit_split("branches_demo_deferred_header", &prog_hdr);
    assert_split_headers(&mod_hdr);
    for (s0, s1, exp_s5, exp_s4) in [(0, 0, 20, 2), (0, 3, 26, 2), (1, 0, 30, 3), (1, 3, 36, 3)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&mod_hdr.words, &mut env);
        assert_eq!(
            (
                env.memory.get(&BASE).copied(),
                env.memory.get(&(BASE + 4)).copied()
            ),
            (Some(exp_s5), Some(exp_s4)),
            "deferred header s0={s0}, s1={s1}"
        );
    }

    // 2. Multi-exit deferred loop header whose arms meet only at the virtual
    //    exit (`0 -> H; H -> {B2, B5}; B2 -> {B6, B3}; B3 -> {B4, B7}; B4 -> H; B5 -> B4`).
    let multi_exit_hdr_words = [
        s_mov_imm(4, 0),          //  0: s4 = 0
        s_mov_imm(5, 0),          //  1: s5 = 0
        0xBF06_0400,              //  2: H: s_cmp_eq_u32 s0, s4
        s_cbranch_scc1(8),        //  3: -> B5 (12)
        s_add_u32_imm(5, 5, 10),  //  4: B2: s5 += 10
        s_cmp_eq_imm(1, 0),       //  5
        s_cbranch_scc1(7),        //  6: -> B6 (14)
        s_add_u32_imm(5, 5, 2),   //  7: B3: s5 += 2
        0xBF09_8104,              //  8: s_cmp_ge_u32 s4, 1
        s_cbranch_scc1(10),       //  9: -> B7 (20)
        s_add_u32_imm(4, 4, 1),   // 10: B4: s4 += 1
        s_branch(-10),            // 11: -> H (2)
        s_add_u32_imm(5, 5, 30),  // 12: B5: s5 += 30
        s_branch(-4),             // 13: -> B4 (10)
        s_add_u32_imm(5, 5, 1),   // 14: B6 (End1): s5 += 1
        STORE_S5[0],              // 15
        STORE_S5[1],              // 16
        STORE_S5[2],              // 17
        STORE_S5[3],              // 18
        S_ENDPGM,                 // 19
        s_add_u32_imm(5, 5, 5),   // 20: B7 (End2): s5 += 5
        STORE_S5[0],              // 21
        STORE_S5[1],              // 22
        STORE_S5[2],              // 23
        STORE_S5[3],              // 24
        S_ENDPGM,                 // 25
    ];
    let prog_me_hdr = build(&multi_exit_hdr_words, false);
    let plan_me_hdr = crate::cfg::plan(&prog_me_hdr).expect("multi-exit deferred header");
    assert!(plan_me_hdr.header_body[plan_me_hdr.loops[0].header].is_some());
    assert!(plan_me_hdr.ladder_at[plan_me_hdr.loops[0].header].is_some());
    let mod_me_hdr = emit_split("deferred_loop_header_multi_exit", &prog_me_hdr);
    assert_split_headers(&mod_me_hdr);
    assert_eq!(run_cfg_shader(&mod_me_hdr, 0, 0), Some(41), "B5 -> B4 -> B2 -> B6");
    assert_eq!(run_cfg_shader(&mod_me_hdr, 0, 1), Some(47), "B5 -> B4 -> B2 -> B3 -> B7");
    assert_eq!(run_cfg_shader(&mod_me_hdr, 1, 0), Some(11), "B2 -> B6");
    assert_eq!(run_cfg_shader(&mod_me_hdr, 1, 1), Some(59), "B2 -> B3 -> B4 -> B5 -> B4 -> B2 -> B3 -> B7");

    // 3. EXEC-branch deferred loop header tested across all 32 wave lanes.
    let exec_hdr_words = [
        0x3404_0082,              //  0: v_lshlrev_b32 v2, 2, v0
        0x7E02_0280,              //  1: v_mov_b32 v1, 0
        0xBE8C_047E,              //  2: s_mov_b64 s[12:13], exec
        s_mov_imm(4, 0),          //  3: s4 = 0
        0xBE8E_047E,              //  4: H: s_mov_b64 s[14:15], exec
        0x7DA4_0002,              //  5: v_cmpx_eq_u32 s2, v0
        0xBF88_0006,              //  6: s_cbranch_execz -> B_none (13)
        s_cmp_eq_imm(4, 3),       //  7: A: if (s4 == 3) break
        s_cbranch_scc1(9),        //  8: -> Exit (18)
        0x4A02_028A,              //  9: v_add_nc_u32 v1, 10, v1
        0xBEFE_040E,              // 10: s_mov_b64 exec, s[14:15]
        s_add_u32_imm(4, 4, 1),   // 11: L: s4 += 1
        s_branch(-9),             // 12: -> H (4)
        0xBEFE_040E,              // 13: B_none: s_mov_b64 exec, s[14:15]
        s_cmp_eq_imm(4, 2),       // 14: if (s4 == 2) break
        s_cbranch_scc1(2),        // 15: -> Exit (18)
        0x4A02_0281,              // 16: v_add_nc_u32 v1, 1, v1
        s_branch(-7),             // 17: -> L (11)
        0xBEFE_040C,              // 18: Exit: s_mov_b64 exec, s[12:13]
        0xDC70_8000,              // 19: global_store_dword v2, v1, s[0:1]
        0x0000_0102,              // 20
        S_ENDPGM,                 // 21
    ];
    let prog_exec_hdr = build(&exec_hdr_words, false);
    let plan_exec_hdr = crate::cfg::plan(&prog_exec_hdr).expect("exec deferred header");
    assert!(plan_exec_hdr.header_body[plan_exec_hdr.loops[0].header].is_some());
    let mod_exec_hdr =
        emit_compute(&prog_exec_hdr, &thread_id_io(&prog_exec_hdr), 3, [32, 1, 1])
            .expect("emit exec deferred header");
    dump_module("deferred_loop_header_exec_wave", &mod_exec_hdr.words);
    assert_eq!(mod_exec_hdr.required_subgroup_size, Some(32));
    assert_split_headers(&mod_exec_hdr);
    for (key, lane12, other) in [(12u32, 30u32, 0u32), (1000, 2, 2)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_exec_hdr.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane == 12 { lane12 } else { other };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "exec deferred header key={key} lane={lane}"
            );
        }
    }

    // 4. Verbatim mirror of `bin/branches.rs` CFG-3 Program 28:
    //    two separated short-circuit early-return ladders across a synthetic
    //    loop sharing one bare `s_endpgm`.
    let shared_end_words: [u32; 41] = [
        0xBE84_0380, //  0: s_mov_b32 s4, 0
        0xBE85_0380, //  1: s_mov_b32 s5, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_0006, //  3: s_cbranch_scc1 -> SynthHdr (10)
        0x8005_8A05, //  4: L1_a: s_add_u32 s5, s5, 10
        0xBF06_8001, //  5: s_cmp_eq_u32 s1, 0
        0xBF85_0021, //  6: s_cbranch_scc1 -> E_ret (40)
        0x8005_9405, //  7: L1_b: s_add_u32 s5, s5, 20
        0xBF06_8100, //  8: s_cmp_eq_u32 s0, 1
        0xBF85_001E, //  9: s_cbranch_scc1 -> E_ret (40)
        0x8004_8104, // 10: SynthHdr: s_add_u32 s4, s4, 1
        0xBF07_8204, // 11: s_cmp_lg_u32 s4, 2
        0xBF85_0002, // 12: s_cbranch_scc1 -> Latch (15)
        0x8004_8004, // 13: ExitA: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0005, // 14: s_branch -> L2_a (20)
        0xBF06_8200, // 15: Latch: s_cmp_eq_u32 s0, 2
        0xBF85_0001, // 16: s_cbranch_scc1 -> ExitB (18)
        0xBF82_FFF8, // 17: Back: s_branch -> SynthHdr (10)
        0x8004_8004, // 18: ExitB: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0000, // 19: s_branch -> L2_a (20)
        0x8005_8105, // 20: L2_a: s_add_u32 s5, s5, 1
        0xBF06_8101, // 21: s_cmp_eq_u32 s1, 1
        0xBF85_0011, // 22: s_cbranch_scc1 -> E_ret (40)
        0x8005_8205, // 23: L2_b: s_add_u32 s5, s5, 2
        0xBF06_8200, // 24: s_cmp_eq_u32 s0, 2
        0xBF85_000E, // 25: s_cbranch_scc1 -> E_ret (40)
        0xBF06_8301, // 26: M_end: s_cmp_eq_u32 s1, 3
        0xBF85_0002, // 27: s_cbranch_scc1 -> ArmA (30)
        0x8005_A805, // 28: ArmB: s_add_u32 s5, s5, 40
        0xBF82_0001, // 29: s_branch -> End2 (31)
        0x8005_B205, // 30: ArmA: s_add_u32 s5, s5, 50
        0x7E00_0205, // 31: End2: v_mov_b32 v0, s5
        0x7E02_0280, // 32: v_mov_b32 v1, 0
        0xDC70_8000, // 33: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 34
        0x7E00_0204, // 35: v_mov_b32 v0, s4
        0x7E02_0284, // 36: v_mov_b32 v1, 4
        0xDC70_8000, // 37: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 38
        0xBF81_0000, // 39: s_endpgm
        0xBF81_0000, // 40: E_ret: s_endpgm
    ];
    let prog_shared = build(&shared_end_words, false);
    let plan_shared = crate::cfg::plan(&prog_shared).expect("shared bare end");
    let e_ret = prog_shared
        .blocks
        .iter()
        .position(|b| b.offset == 40 * 4)
        .expect("E_ret block");
    assert_eq!(plan_shared.in_ladder[e_ret], None);
    assert!(
        plan_shared
            .ladders
            .iter()
            .filter(|l| l.steps.contains(&crate::cfg::LadderStep::Return(e_ret)))
            .count()
            == 2
    );
    let mod_shared = emit_split("branches_demo_shared_bare_end", &prog_shared);
    for (s0, s1, exp) in [
        (0, 0, Some((43, 2))),
        (0, 3, Some((53, 2))),
        (0, 1, None),
        (2, 0, None),
        (3, 0, None),
        (1, 2, None),
        (3, 2, Some((73, 2))),
        (3, 3, Some((83, 2))),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&mod_shared.words, &mut env);
        let got = env
            .memory
            .get(&BASE)
            .copied()
            .zip(env.memory.get(&(BASE + 4)).copied());
        assert_eq!(got, exp, "shared bare end s0={s0}, s1={s1}");
    }

    // 5. Non-empty shared epilogue closure expansion (`S4` `while m < n`).
    let mut epi_words = vec![
        s_mov_imm(5, 0),          //  0
        s_cmp_eq_imm(0, 0),       //  1: P
        s_cbranch_scc1(10),       //  2: -> Epi (13)
        s_add_u32_imm(5, 5, 10),  //  3: B1
        s_cmp_eq_imm(1, 0),       //  4
        s_cbranch_scc1(13),       //  5: -> End_early (19)
        s_add_u32_imm(5, 5, 40),  //  6: M: s5 += 40
        s_cmp_eq_imm(1, 1),       //  7
        s_cbranch_scc1(3),        //  8: -> ArmA (12)
        s_add_u32_imm(5, 5, 30),  //  9: ArmB
        s_branch(2),              // 10: -> Epi (13)
        s_add_u32_imm(5, 5, 20),  // 11: ArmA (adjusted below)
    ];
    epi_words[11] = s_add_u32_imm(5, 5, 20);
    epi_words[8] = s_cbranch_scc1(2); // 8+1+2 = 11 (ArmA)
    epi_words[10] = s_branch(1); // 10+1+1 = 12 (Epi)
    epi_words[2] = s_cbranch_scc1(9); // 2+1+9 = 12 (Epi)
    epi_words[5] = s_cbranch_scc1(12); // 5+1+12 = 18 (End_early)
    epi_words.extend([s_add_u32_imm(5, 5, 1)]); // 12: Epi
    epi_words.extend(STORE_S5); // 13..16
    epi_words.push(S_ENDPGM); // 17
    epi_words.push(s_add_u32_imm(5, 5, 7)); // 18: End_early
    epi_words.extend(STORE_S5); // 19..22
    epi_words.push(S_ENDPGM); // 23
    let prog_epi = build(&epi_words, false);
    let mod_epi = emit_split("s4_non_empty_shared_epilogue_closure", &prog_epi);
    assert_eq!(run_cfg_shader(&mod_epi, 0, 0), Some(1), "P -> Epi");
    assert_eq!(run_cfg_shader(&mod_epi, 1, 0), Some(17), "B1 -> End_early");
    assert_eq!(run_cfg_shader(&mod_epi, 1, 1), Some(71), "B1 -> M -> ArmA -> Epi");
    assert_eq!(run_cfg_shader(&mod_epi, 1, 2), Some(81), "B1 -> M -> ArmB -> Epi");

    // 6. Kept refusal: deferred header whose body contains an unallowed
    //    multi-exit inner synthetic loop stays `"selection in a loop header"`.
    let unladderable_hdr_words = [
        s_cmp_eq_imm(0, 0), //  0: 0 -> {H (2), End (14)}
        s_cbranch_scc1(12), //  1: -> End (14)
        s_cmp_eq_imm(1, 0), //  2: H (1) -> {2 (4), 3 (7)}
        s_cbranch_scc1(3),  //  3: -> 3 (7)
        s_cmp_eq_imm(0, 1), //  4: 2 -> {6 (13), End (14)}
        s_cbranch_scc1(8),  //  5: -> End (14)
        s_branch(6),        //  6: -> 6 (13)
        s_cmp_eq_imm(1, 1), //  7: 3 (inner H) -> {4 (9), 5 (12)}
        s_cbranch_scc1(3),  //  8: -> 5 (12)
        s_cmp_eq_imm(0, 2), //  9: 4 (inner latch) -> {End (14), 3 (7)}
        s_cbranch_scc1(3),  // 10: -> End (14)
        s_branch(-5),       // 11: -> 3 (7)
        s_branch(0),        // 12: 5 -> 6 (13)
        s_branch(-12),      // 13: 6 -> H (2)
        S_ENDPGM,           // 14: End
    ];
    let prog_h_refuse = build(&unladderable_hdr_words, false);
    assert_eq!(
        compute_refusal(&prog_h_refuse, 2),
        "loop exit dispatch does not nest"
    );
}
