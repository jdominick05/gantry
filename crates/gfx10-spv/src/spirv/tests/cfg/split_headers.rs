//! Split loop headers (#336) and latch-arm merge checks.

use super::*;

// ---------------------------------------------------------------------------
// A selection in a loop header (#336): the header's conditional chooses
// between two blocks of the body, so the header is split into a loop header
// and a selection header.

#[test]
fn a_diamond_in_a_loop_header_is_split_and_executes() {
    // s4 = 0 ; s5 = 0 ;
    // do { if (s0 == 0) s5 += 1 else s5 += 2 ; s4 += 1 } while (s4 != 3)
    // The header (word 2) branches to two body blocks that rejoin at the
    // latch, so it is both a loop header and a selection header.
    let mut words = vec![
        s_mov_imm(4, 0),        // 0
        s_mov_imm(5, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: H: scc = (s0 == 0)
        s_cbranch_scc1(2),      // 3: -> B (word 6)
        s_add_u32_imm(5, 5, 2), // 4: A: s5 += 2
        s_branch(1),            // 5: -> L (word 7)
        s_add_u32_imm(5, 5, 1), // 6: B: s5 += 1
        s_add_u32_imm(4, 4, 1), // 7: L: s4 += 1
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-8),     // 9: -> H (word 2)
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(plan.header_body[lp.header].is_some());
    assert!(plan.selection[lp.header].is_some());
    let module = emit_split("loop_header_diamond", &program);
    assert_split_headers(&module);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(3));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(6));
}

#[test]
fn an_if_then_in_a_loop_header_names_the_body_label_in_its_phi() {
    // do { if (s0 != 0) s5 += 10 ; s4 += 1 } while (s4 != 3)
    // The header is a direct predecessor of the latch (the skipped arm), so
    // the latch's phi for s5 must name the label that holds the conditional
    // branch, not the loop header's.
    let mut words = vec![
        s_mov_imm(4, 0),         // 0
        s_mov_imm(5, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: H: scc = (s0 == 0)
        s_cbranch_scc1(1),       // 3: -> L (word 5)
        s_add_u32_imm(5, 5, 10), // 4: A: s5 += 10
        s_add_u32_imm(4, 4, 1),  // 5: L: s4 += 1
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-6),      // 7: -> H (word 2)
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("loop_header_if_then", &program);
    assert_split_headers(&module);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(0));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(30));

    // The same shape with the arms swapped (`scc0`): the skipped side is the
    // fall-through of the other polarity.
    let mut inverted = words.clone();
    inverted[3] = s_cbranch_scc0(1);
    let program = build(&inverted, false);
    let module = emit_split("loop_header_if_then_inverted", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(30));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(0));
}

#[test]
fn nested_loops_with_selections_in_both_headers_execute() {
    // s5 = 0 ; s6 = 0 ;
    // do {                                  // outer header O
    //   if (s0 != 0) s6 += 32 ;
    //   s4 = 0 ;
    //   do { if (s1 != 0) s6 += 1 ; s4 += 1 } while (s4 != 2) ;  // inner header I
    //   s5 += 1
    // } while (s5 != 3)
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(6, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: O: scc = (s0 == 0)
        s_cbranch_scc1(1),       // 3: -> P (word 5)
        s_add_u32_imm(6, 6, 32), // 4: Oa
        s_mov_imm(4, 0),         // 5: P
        s_cmp_eq_imm(1, 0),      // 6: I: scc = (s1 == 0)
        s_cbranch_scc1(1),       // 7: -> Q (word 9)
        s_add_u32_imm(6, 6, 1),  // 8: Ia
        s_add_u32_imm(4, 4, 1),  // 9: Q: s4 += 1
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> I (word 6)
        s_add_u32_imm(5, 5, 1),  // 12: R: s5 += 1
        s_cmp_lg_imm(5, 3),      // 13
        s_cbranch_scc1(-13),     // 14: -> O (word 2)
        0x7E00_0206,             // 15: v_mov_b32 v0, s6
        0x7E02_0280,             // 16: v_mov_b32 v1, 0
        0xDC70_8000,             // 17: global_store_dword v1, v0, s[2:3]
        0x0002_0001,             // 18
        S_ENDPGM,                // 19
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(plan.header_body.iter().flatten().count(), 2);
    let module = emit_split("nested_loop_headers", &program);
    assert_split_headers(&module);
    for (s0, s1) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let expected = (if s0 != 0 { 96 } else { 0 }) + (if s1 != 0 { 6 } else { 0 });
        assert_eq!(run_cfg_shader(&module, s0, s1), Some(expected), "{s0} {s1}");
    }
}

#[test]
fn the_branches_demo_loop_header_program_matches_a_model() {
    // Exact mirror of the loop-header program in `bin/branches.rs`: an outer
    // header that is a diamond around an inner loop whose header is an
    // if-then, and two stored dwords (the outer and the inner count).
    let words: [u32; 27] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE86_0380, //  1: s_mov_b32 s6, 0
        0xBE87_0380, //  2: s_mov_b32 s7, 0
        0xBF06_8000, //  3: O: s_cmp_eq_u32 s0, 0 (outer header: a diamond)
        0xBF85_0002, //  4: s_cbranch_scc1 -> OB (7)
        0x8005_8205, //  5: OA: s_add_u32 s5, s5, 2
        0xBF82_0001, //  6: s_branch -> P (8)
        0x8005_8105, //  7: OB: s_add_u32 s5, s5, 1
        0xBE84_0380, //  8: P: s_mov_b32 s4, 0
        0xBF06_8001, //  9: I: s_cmp_eq_u32 s1, 0 (inner header: an if-then)
        0xBF85_0001, // 10: s_cbranch_scc1 -> Q (12)
        0x8006_8106, // 11: Ia: s_add_u32 s6, s6, 1
        0x8004_8104, // 12: Q: s_add_u32 s4, s4, 1
        0xBF07_8204, // 13: s_cmp_lg_u32 s4, 2
        0xBF85_FFFA, // 14: s_cbranch_scc1 -> I (9)
        0x8007_8107, // 15: R: s_add_u32 s7, s7, 1
        0xBF07_8307, // 16: s_cmp_lg_u32 s7, 3
        0xBF85_FFF1, // 17: s_cbranch_scc1 -> O (3)
        0x7E00_0205, // 18: v_mov_b32 v0, s5
        0x7E02_0280, // 19: v_mov_b32 v1, 0
        0xDC70_8000, // 20: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 21
        0x7E00_0206, // 22: v_mov_b32 v0, s6
        0x7E02_0284, // 23: v_mov_b32 v1, 4
        0xDC70_8000, // 24: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 25
        0xBF81_0000, // 26: s_endpgm
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(plan.header_body.iter().flatten().count(), 2);
    let module = emit_split("branches_demo_loop_headers", &program);
    assert_split_headers(&module);

    const BASE: u64 = 0x3000_0000;
    // Three outer passes add 1 (s0 == 0) or 2 to the first dword; the inner
    // loop adds 1 to the second dword on each of its two passes when s1 != 0.
    for (s0, s1, expected) in [
        (0, 0, [3, 0]),
        (0, 1, [3, 6]),
        (1, 0, [6, 0]),
        (1, 1, [6, 6]),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(
            (
                env.memory.get(&BASE).copied(),
                env.memory.get(&(BASE + 4)).copied()
            ),
            (Some(expected[0]), Some(expected[1])),
            "s0={s0}, s1={s1}"
        );
    }
}

#[test]
fn an_exec_branch_in_a_loop_header_is_split_and_executes() {
    // The header ballots EXEC: lanes whose `v0` equals s2 stay active (`v2 =
    // v0 << 2` is only the store address) and run the arm (a scalar add,
    // which the whole wave shares), and an empty mask skips it. EXEC is
    // restored before the store, so every lane reads the scalar: 40 when a
    // lane matched in all four iterations, else 0.
    let mut words = vec![
        0x3404_0082,             // 0: v_lshlrev_b32 v2, 2, v0
        0xBE8C_047E,             // 1: s_mov_b64 s[12:13], exec
        s_mov_imm(5, 0),         // 2
        s_mov_imm(4, 0),         // 3
        0x7DA4_0002,             // 4: H: v_cmpx_eq_u32 s2, v0
        0xBF88_0001,             // 5: s_cbranch_execz -> L (word 7)
        s_add_u32_imm(5, 5, 10), // 6: A: s5 += 10
        s_add_u32_imm(4, 4, 1),  // 7: L: s4 += 1
        s_cmp_lg_imm(4, 4),      // 8
        s_cbranch_scc1(-6),      // 9: -> H (word 4)
        0xBEFE_040C,             // 10: s_mov_b64 exec, s[12:13]
        0x7E02_0205,             // 11: v_mov_b32 v1, s5
        0xDC70_8000,             // 12: global_store_dword v2, v1, s[0:1]
        0x0000_0102,             // 13
        S_ENDPGM,                // 14
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let header = plan.loops[0].header;
    assert!(plan.header_body[header].is_some());
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("loop_header_exec_branch", &module.words);
    assert_wave_branch(&module);
    assert_split_headers(&module);
    for (key, expected) in [(12u32, 40u32), (1000, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} lane {lane}"
            );
        }
    }
    words[5] = 0xBF89_0001; // s_cbranch_execnz: the arm runs on an empty mask
    let program = build(&words, false);
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("loop_header_execnz_branch", &module.words);
    for (key, expected) in [(12u32, 0u32), (1000, 40)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} lane {lane}"
            );
        }
    }
}

#[test]
fn a_loop_header_selection_reaching_the_loop_exit_executes() {
    // do { if (s0 == 0) { if (s1 == 0) break ; s5 += 10 ; goto L }
    //      else s5 += 1 ; L: s4 += 1 } while (s4 != 3)
    // The header's arm X can leave the loop, so its arms reconverge only
    // at the loop's merge; the header is deferred and lowered as a split
    // loop-header ladder.
    let program = build(
        &[
            s_mov_imm(4, 0),         //  0
            s_mov_imm(5, 0),         //  1
            s_cmp_eq_imm(0, 0),      //  2: H: scc = (s0 == 0)
            s_cbranch_scc1(5),       //  3: -> X (word 9)
            s_add_u32_imm(5, 5, 1),  //  4: A: s5 += 1
            s_add_u32_imm(4, 4, 1),  //  5: L: s4 += 1
            s_cmp_lg_imm(4, 3),      //  6
            s_cbranch_scc1(-6),      //  7: -> H (word 2)
            s_branch(4),             //  8: -> M (word 13)
            s_cmp_eq_imm(1, 0),      //  9: X: scc = (s1 == 0)
            s_cbranch_scc1(2),       // 10: -> M (word 13)
            s_add_u32_imm(5, 5, 10), // 11: s5 += 10
            s_branch(-8),            // 12: -> L (word 5)
            STORE_S5[0],             // 13: M
            STORE_S5[1],
            STORE_S5[2],
            STORE_S5[3],
            S_ENDPGM,
        ],
        false,
    );
    let plan = crate::cfg::plan(&program).expect("deferred breaking loop header");
    let h = plan.loops[0].header;
    assert!(plan.header_body[h].is_some());
    assert!(plan.ladder_at[h].is_some());
    let module = emit_split("deferred_loop_header_breaking", &program);
    assert_split_headers(&module);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(3), "A x 3");
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(0), "immediate break");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(30), "X -> L x 3");

    // A header whose taken arm is the loop's merge itself is not a selection
    // in the header: its conditional is the loop's own exit test.
    let program = build(
        &[
            s_mov_imm(4, 0),        // 0
            s_cmp_eq_imm(0, 0),     // 1: H
            s_cbranch_scc1(3),      // 2: -> M (word 6)
            s_add_u32_imm(4, 4, 1), // 3: s4 += 1
            s_cmp_lg_imm(4, 3),     // 4
            s_cbranch_scc1(-5),     // 5: -> H (word 1)
            S_ENDPGM,               // 6: M
        ],
        false,
    );
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.header_body.iter().all(Option::is_none));
    assert_eq!(plan.label_count(), program.blocks.len() + 1);
}

#[test]
fn an_entry_block_that_is_a_split_loop_header_emits_and_executes() {
    // The loop starts at offset 0, which no machine word can branch to, so
    // the decoded program is rearranged by hand (as `entry_loop_program`
    // does): the init block goes away and its two registers become program
    // inputs, the push constants s4 and s5.
    //   do { if (s0 == 0) skip ; s4 += 10 ; L: s5 += 1 } while (s5 != 3)
    let mut program = build(
        &[
            s_mov_imm(4, 0),         // 0: init
            s_mov_imm(5, 0),         // 1: init
            s_cmp_eq_imm(0, 0),      // 2: H: scc = (s0 == 0)
            s_cbranch_scc1(1),       // 3: -> L (word 5)
            s_add_u32_imm(4, 4, 10), // 4: X: s4 += 10
            s_add_u32_imm(5, 5, 1),  // 5: L: s5 += 1
            s_cmp_lg_imm(5, 3),      // 6
            s_cbranch_scc1(-6),      // 7: -> H (word 2)
            0x7E00_0204,             // 8: E: v_mov_b32 v0, s4
            0x7E02_0280,             // 9: v_mov_b32 v1, 0
            0xDC70_8000,             // 10: global_store_dword v1, v0, s[2:3]
            0x0002_0001,             // 11
            S_ENDPGM,                // 12
        ],
        false,
    );
    assert_eq!(program.blocks.len(), 5);
    let init = program.blocks.remove(0);
    let s4 = init.insts[0].writes[0].1;
    let s5 = init.insts[1].writes[0].1;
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
    program.inputs.push((Reg::S(4), s4));
    program.inputs.push((Reg::S(5), s5));
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.entry_preheader);
    assert!(plan.header_body[0].is_some(), "block 0 is a split header");
    let module = emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("entry_loop_header_selection", &module.words);
    assert_split_headers(&module);
    const BASE: u64 = 0x1000_0000;
    for (s0, s4_in, s5_in, expected) in [(0, 7, 1, 7), (1, 7, 1, 27), (1, 5, 2, 15)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, 0, BASE as u32, (BASE >> 32) as u32, s4_in, s5_in],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(
            env.memory.get(&BASE).copied(),
            Some(expected),
            "{s0} {s4_in} {s5_in}"
        );
    }
}

// ---------------------------------------------------------------------------
// A selection whose merge is the post-dominator but whose arms are entered
// from that merge or reach the back edge first is not a construct that nests
// in its loop, in a header or not (#336, second review).

#[test]
fn a_selection_whose_merge_branches_back_into_an_arm_is_not_given_that_merge() {
    // for (;;) { if (s5 == 1) s4 += 10 ; if (s5 >= s0) { if (s5 >= s1) break } ;
    //            s4 += 1 ; s5 += 1 }
    // Blocks: 0 init, 1 H, 2 W, 3 X, 4 A, 5 T (the latch), 6 M. X branches to
    // A and T, and A branches to T or breaks, so the common post-dominator of
    // X's arms is A and T would be an arm entered from the merge: the
    // construct would be entered from outside, which spirv-val rejects.
    let plan = check_latch_arm("latch_arm_entered_from_merge", false);
    let x = 3;
    assert!(
        plan.selection[x].is_none(),
        "X has no selection merge of its own"
    );
}

#[test]
fn the_same_shape_after_an_inner_loop_is_not_given_that_merge_either() {
    // The shape that was already accepted on main before the header
    // selections: H -> I, I -> {I, X}, X -> {A, T}, A -> {M, T}, T -> H, with
    // I a self-loop that adds 10 twice per outer iteration.
    let plan = check_latch_arm("latch_arm_after_inner_loop", true);
    let x = 3;
    assert!(plan.selection[x].is_none());
}
