use super::*;

#[test]
fn s5_canonical_multi_exit_loop_in_shared_arm_dag_plans_via_tier_3() {
    // 0(P) -> {1(H), 5(S)}; 1(H) -> {2(LH), 5(S)};
    // 2(LH) -> {6(M), 3(body)}; 3(body) -> {2(LH), 4(E1)};
    // 4(E1) -> 6(M); 5(S) -> 6(M); 6 end.
    let g = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Jump(6),
        Exit::Jump(6),
        Exit::End,
    ]);
    let p = plan(&g).expect("S5a must plan");
    assert_eq!(p.ladders.len(), 1);
    assert_eq!(p.ladders[0].entry, 0);
    assert!(p.ladders[0].steps.contains(&LadderStep::Loop(0)));
    assert_eq!(p.ladders[0].exits, [Target::Block(6)]);
    assert_eq!(
        p.loop_dispatch_arms(0),
        [false, false, false, false, true, false, false]
    );
    let m_c = p.loops[0].merge;
    let Some(Target::Merge(x_c)) = p.merge_block(m_c).dispatch_merge else {
        panic!("expected dispatch_x for S5a: {:?}", p.merges);
    };
    assert!(p.merge_block(x_c).dispatch_x);
    assert!(p.merge_block(x_c).from_dispatch);
    assert_eq!(p.merge_block(x_c).next, Target::Block(6));

    let lnodes = &p.loop_nodes[0];
    let pos = |node: Node| {
        lnodes
            .iter()
            .position(|&n| n == node)
            .expect("node in loop_nodes")
    };
    assert_eq!(lnodes.first(), Some(&Node::Block(2)));
    assert!(pos(Node::Continue(0)) < pos(Node::Merge(m_c)));
    assert!(pos(Node::Merge(m_c)) < pos(Node::Block(4)));
    assert_eq!(lnodes.last(), Some(&Node::Merge(x_c)));

    assert!(!p.nodes.contains(&Node::Block(1)));
    assert!(!p.nodes.contains(&Node::Block(2)));
    assert!(!p.nodes.contains(&Node::Block(3)));
    assert!(!p.nodes.contains(&Node::Block(4)));
    assert!(!p.nodes.contains(&Node::Block(5)));
    assert!(!p.nodes.contains(&Node::Continue(0)));
    assert!(!p.nodes.contains(&Node::Merge(m_c)));
    assert!(!p.nodes.contains(&Node::Merge(x_c)));
    assert!(p.nodes.contains(&Node::Block(0)));
    assert!(p.nodes.contains(&Node::Block(6)));
    assert_eq!(p.ladder_at[0], Some(0));
    assert_eq!(p.in_ladder[1], Some(0));
    assert_eq!(p.in_ladder[5], Some(0));
}

#[test]
fn s5_v2_two_non_join_arms_plans_with_dispatch_x() {
    // 0(P) -> {1(H), 6(S)}; 1(H) -> {2(LH), 6(S)};
    // 2(LH) -> {4(E1), 3(body)}; 3(body) -> {2(LH), 5(E2)};
    // 4(E1) -> 7(M); 5(E2) -> 7(M); 6(S) -> 7(M); 7 end.
    let g = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Jump(7),
        Exit::Jump(7),
        Exit::Jump(7),
        Exit::End,
    ]);
    let p = plan(&g).expect("S5-v2 must plan");
    assert_eq!(p.ladders.len(), 1);
    assert!(p.ladders[0].steps.contains(&LadderStep::Loop(0)));
    assert_eq!(p.ladders[0].exits, [Target::Block(7)]);
    assert_eq!(
        p.loop_dispatch_arms(0),
        [false, false, false, false, true, true, false, false]
    );
    let m_c = p.loops[0].merge;
    let Some(Target::Merge(x_c)) = p.merge_block(m_c).dispatch_merge else {
        panic!("expected dispatch_x for S5-v2");
    };
    let xm = p.merge_block(x_c);
    assert!(xm.dispatch_x);
    assert!(!xm.from_dispatch);
    assert_eq!(xm.after, 7);
    assert_eq!(xm.from_blocks, [4, 5]);
    assert_eq!(p.loop_nodes[0].last(), Some(&Node::Merge(x_c)));
    assert!(p.loop_nodes[0].contains(&Node::Block(4)));
    assert!(p.loop_nodes[0].contains(&Node::Block(5)));
}

#[test]
fn s5_v3_internal_join_dominated_by_loop_forces_private_dispatch_x() {
    // 0(P) -> {1(H), 6(S)}; 1(H) -> {2(LH), 6(S)};
    // 2(LH) -> {7(J), 3(body)}; 3(body) -> {2(LH), 4(E1)};
    // 4(E1) -> 5(E1b); 5(E1b) -> 7(J);
    // 6(S) -> 9(M); 7(J) -> 8(After); 8(After) -> 9(M); 9 end.
    let g = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Jump(5),
        Exit::Jump(7),
        Exit::Jump(9),
        Exit::Jump(8),
        Exit::Jump(9),
        Exit::End,
    ]);
    let p = plan(&g).expect("S5-v3 must plan");
    assert_eq!(p.ladders.len(), 1);
    assert_eq!(p.ladders[0].exits, [Target::Block(9)]);
    let step_pos = |s: LadderStep| {
        p.ladders[0]
            .steps
            .iter()
            .position(|&x| x == s)
            .expect("step in ladder")
    };
    assert!(step_pos(LadderStep::Loop(0)) < step_pos(LadderStep::Block(7)));
    assert!(step_pos(LadderStep::Block(7)) < step_pos(LadderStep::Block(8)));

    // Even though LH(2) dominates J(7), `direct` is forced false for `LadderStep::Loop(0)`.
    let m_c = p.loops[0].merge;
    let Some(Target::Merge(x_c)) = p.merge_block(m_c).dispatch_merge else {
        panic!("expected private dispatch_x even when LH dominates J");
    };
    assert!(p.merge_block(x_c).dispatch_x);
    assert_eq!(p.merge_block(x_c).next, Target::Block(7));
    assert_eq!(
        p.loop_dispatch_arms(0),
        [
            false, false, false, false, true, true, false, false, false, false
        ]
    );
    assert_eq!(p.loop_nodes[0].last(), Some(&Node::Merge(x_c)));
}

#[test]
fn s5_v4a_non_dominated_merge_s1_plus_s5_plans() {
    // 0(Outer) -> {7(M), 1(P)}; 1(P) -> {2(H), 6(S)}; 2(H) -> {3(LH), 6(S)};
    // 3(LH) -> {7(M), 4(body)}; 4(body) -> {3(LH), 5(E1)};
    // 5(E1) -> 7(M); 6(S) -> 7(M); 7 end.
    let g = graph(&[
        Exit::Branch {
            taken: 7,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::Jump(7),
        Exit::Jump(7),
        Exit::End,
    ]);
    let p = plan(&g).expect("S5-v4a must plan");
    assert_eq!(p.ladders.len(), 1);
    assert_eq!(p.ladders[0].entry, 0);
    assert_eq!(p.ladders[0].exits, [Target::Block(7)]);
    assert!(p.ladders[0].steps.contains(&LadderStep::Loop(0)));
    assert!(p.nodes.contains(&Node::Block(0)));
    assert!(p.nodes.contains(&Node::Block(7)));
    assert!(!p.nodes.contains(&Node::Block(3)));
    assert!(!p.nodes.contains(&Node::Block(4)));
    assert!(!p.nodes.contains(&Node::Block(5)));
}

#[test]
fn s5_v4b_to_return_multi_exit_loop_in_shared_arm_dag_plans() {
    // Variant 1: all paths end (`join == None`), 0-exit ladder with `Loop(0)`.
    // 0(P) -> {1(H), 6(S)}; 1(H) -> {2(LH), 6(S)};
    // 2(LH) -> {4(E1), 3(body)}; 3(body) -> {2(LH), 5(E2)};
    // 4(E1) end; 5(E2) end; 6(S) -> 7(End); 7 end.
    let all_end = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::End,
        Exit::End,
        Exit::Jump(7),
        Exit::End,
    ]);
    let p1 = plan(&all_end).expect("S5-v4b all-end must plan");
    assert_eq!(p1.ladders.len(), 1);
    assert!(p1.ladders[0].exits.is_empty());
    assert!(p1.ladders[0].steps.contains(&LadderStep::Loop(0)));
    let Some(Target::Merge(x1)) = p1.merge_block(p1.loops[0].merge).dispatch_merge else {
        panic!("expected dispatch_x for S5-v4b all-end");
    };
    assert!(p1.merge_block(x1).to_return);
    assert_eq!(p1.loop_nodes[0].last(), Some(&Node::Merge(x1)));

    // Variant 2: S4 continuing-join frontier (`0 -> {8(EarlyRet), 1(P)}`) where
    // `P -> {H, S}`, `H -> {LH, S}`, `LH` is terminal (`to_return`), and `S -> 7(M)`.
    let s4_s5 = graph(&[
        Exit::Branch {
            taken: 8,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::End,
        Exit::Branch {
            taken: 3,
            not_taken: 9,
        },
        Exit::Jump(7),
        Exit::End,
        Exit::End,
        Exit::End,
    ]);
    let p2 = plan(&s4_s5).expect("S4+S5 to_return must plan");
    assert_eq!(p2.ladders.len(), 1);
    assert_eq!(p2.ladders[0].entry, 1);
    assert!(p2.ladders[0].exits.is_empty());
    assert!(p2.ladders[0].steps.contains(&LadderStep::Loop(0)));
    let Some(Target::Merge(x2)) = p2.merge_block(p2.loops[0].merge).dispatch_merge else {
        panic!("expected dispatch_x for S4+S5 to_return");
    };
    assert!(p2.merge_block(x2).to_return);
}

#[test]
fn s5_arm_internal_ladder_not_exiting_to_join_is_allowed() {
    // 0(P) -> {1(H), 9(S)}; 1(H) -> {2(LH), 9(S)};
    // 2(LH) -> {10(M), 3(body)}; 3(body) -> {2(LH), 4(E1)};
    // 4(E1) -> {5(A), 7(B)}; 5(A) -> {7(B), 6(C)};
    // 6(C) -> 8(E1_join); 7(B) -> 8(E1_join); 8(E1_join) -> 10(M);
    // 9(S) -> 10(M); 10 end.
    let g = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 9,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 9,
        },
        Exit::Branch {
            taken: 10,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 6,
        },
        Exit::Jump(8),
        Exit::Jump(8),
        Exit::Jump(10),
        Exit::Jump(10),
        Exit::End,
    ]);
    let p = plan(&g).expect("arm-internal ladder not exiting to join must plan");
    assert_eq!(p.ladders.len(), 2);
    assert!(p.ladders[0].steps.contains(&LadderStep::Loop(0)));
    assert_eq!(p.ladder_at[4], Some(1));
    assert_eq!(p.ladders[1].exits, [Target::Block(8)]);
    let arms = p.loop_dispatch_arms(0);
    assert!(arms[4] && arms[5] && arms[6] && arms[7] && arms[8]);
    assert!(p.loop_nodes[0].contains(&Node::Block(4)));
    assert!(p.loop_nodes[0].contains(&Node::Block(8)));
    assert!(!p.loop_nodes[0].contains(&Node::Block(5)));
    assert!(!p.loop_nodes[0].contains(&Node::Block(6)));
    assert!(!p.loop_nodes[0].contains(&Node::Block(7)));
}

#[test]
fn s5_adversarial_refusals_keep_exact_names() {
    // 1) Shared dispatch successor (`H` also branches to `E1`).
    // 0(P) -> {1(H), 5(S)}; 1(H) -> {2(LH), 4(E1)};
    // 2(LH) -> {6(M), 3(body)}; 3(body) -> {2(LH), 4(E1)};
    // 4(E1) -> 6(M); 5(S) -> 6(M); 6 end.
    // On a hand-built unsplit `Program`, `cfg::plan` keeps its invariant guard;
    // once `ir::split_shared_loop_exits` privatizes `E1`, the same graph plans.
    let shared_succ = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Jump(6),
        Exit::Jump(6),
        Exit::End,
    ]);
    assert_eq!(refusal(&shared_succ), "loop exit successor is shared");
    let mut split_shared = shared_succ.clone();
    crate::ir::split_shared_loop_exits(&mut split_shared.blocks);
    assert_eq!(split_shared.blocks.len(), 8);
    let split_plan = plan(&split_shared).expect("split shared successor must plan");
    assert_eq!(split_plan.loops[0].successors.len(), 2);

    // 2) Arm ladder exiting directly to `J == M`.
    let arm_ladder_to_m = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 9,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 6,
        },
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::End,
    ]);
    assert_eq!(
        refusal(&arm_ladder_to_m),
        "loop exit dispatch does not nest"
    );

    // 3) Arm ladder exiting directly to internal `J != M`.
    let arm_ladder_to_j = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 9,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 6,
        },
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::Jump(10),
        Exit::Jump(10),
        Exit::End,
    ]);
    assert_eq!(
        refusal(&arm_ladder_to_j),
        "loop exit dispatch does not nest"
    );

    // 4) Direct `check_ladder_loop_steps` and `order_loop_nodes` checks for
    //    escaping nested synthetic loops (`"loop exit not dominated by its header"`).
    //    0(P) -> {1(H), 6(S)}; 1(H) -> {2(LH_c), 6(S)};
    //    2(LH_c) -> {4(E1), 3(body_c)}; 3(body_c) -> {2(LH_c), 7(M)};
    //    4(E1) -> {5(LH_d), 7(M)}; 5(LH_d) -> {5(LH_d), 8(Extra)};
    //    6(S) -> 7(M); 7(M) -> 8(Extra); 8 end.
    let g_esc = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 8,
        },
        Exit::Jump(7),
        Exit::Jump(8),
        Exit::End,
    ]);
    let mut p_esc = plan(&graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Jump(5),
        Exit::Jump(7),
        Exit::Jump(7),
        Exit::Jump(8),
        Exit::End,
    ]))
    .expect("base plan");
    p_esc.loops.push(Loop {
        header: 5,
        latches: vec![5],
        merge: p_esc.node_count(),
        after: 8,
        successors: vec![8],
        synthetic: true,
        continue_node: p_esc.enclosing.len() + 1,
        body: vec![false, false, false, false, false, true, false, false, false],
    });
    let d_merge = p_esc.loops[1].merge;
    p_esc.merges.push(MergeBlock {
        which: 1,
        node: d_merge,
        after: 8,
        next: Target::Block(8),
        from_blocks: vec![5],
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
    // Force `4` into `loop_dispatch_arms(0)` via `p_esc` (it already dominates `4`,
    // and `5` is dominated by `4` with `join = 7`, so `loop_dispatch_arms(0)[5]` is true).
    let err = check_ladder_loop_steps(&p_esc, &g_esc.blocks, &p_esc.ladders[0])
        .expect_err("escaping synthetic loop inside arm must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "loop exit not dominated by its header",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn s5_loop_step_owns_block_matches_dispatch_arms_and_scales_on_long_arm() {
    // Canonical S5 graph extended with a 1,600-block straight-line private
    // dispatch arm: 0(P)->{1(H), M+1}, 1(H)->{2(LH), M+1}, 2(LH)->{M, 3},
    // 3->{2, 4}, 4->5->...->M-1->M, M end, M+1(S)->M.
    const ARM_LEN: usize = 1_600;
    let join = 4 + ARM_LEN;
    let shared = join + 1;
    let mut exits = Vec::with_capacity(shared + 1);
    exits.push(Exit::Branch {
        taken: 1,
        not_taken: shared,
    });
    exits.push(Exit::Branch {
        taken: 2,
        not_taken: shared,
    });
    exits.push(Exit::Branch {
        taken: join,
        not_taken: 3,
    });
    exits.push(Exit::Branch {
        taken: 2,
        not_taken: 4,
    });
    for i in 0..ARM_LEN {
        let next = if i + 1 < ARM_LEN { 4 + i + 1 } else { join };
        exits.push(Exit::Jump(next));
    }
    exits.push(Exit::End);
    exits.push(Exit::Jump(join));
    let g = graph(&exits);
    let p = plan(&g).expect("long-arm S5 must plan without quadratic blowup");
    assert_eq!(p.ladders.len(), 1);
    assert!(p.ladders[0].steps.contains(&LadderStep::Loop(0)));

    let arms = p.loop_dispatch_arms(0);
    for b in 0..p.enclosing.len() {
        assert_eq!(
            p.loop_step_owns_block(0, b),
            p.loops[0].body[b] || arms[b],
            "ownership mismatch at block {b}"
        );
    }
    assert!(p.loop_step_owns_block(0, 4));
    assert!(p.loop_step_owns_block(0, join - 1));
    assert!(!p.loop_step_owns_block(0, join));
    assert!(!p.loop_step_owns_block(0, shared));
}

#[test]
fn in_loop_ladder_with_unreachable_multi_exit_inner_plans() {
    // Test 1 (#92): synthetic multi-exit L_outer containing a diamond H whose
    // arms share B_done (exits to E1 and Continue(L_outer)) and B_run -> L_inner
    // (to_unreachable multi-exit inner loop). Arm B also contains an ordinary
    // inner loop OL.
    // 0(entry) -> 1(OH); 1(OH) -> {12(E0), 2(H)};
    // 2(H) -> {6(A), 3(B)}; 3(B) -> 4(OL); 4(OL) -> {5(B_after), 4(OL)};
    // 5(B_after) -> {8(B_run), 7(B_done)};
    // 6(A) -> {8(B_run), 7(B_done)};
    // 7(B_done) -> {13(E1), 1(OH)};
    // 8(B_run) -> 9(IH); 9(IH) -> {11(ArmB), 10(IL)};
    // 10(IL) -> {12(ArmA), 9(IH)}; 11(ArmB) -> {15(E2), 1(OH)};
    // 12(ArmA) -> {14(E1), 1(OH)}; 13(E0), 14(E1), 15(E2) -> 16(J).
    let g = graph(&[
        Exit::Jump(1), // 0 entry
        Exit::Branch {
            taken: 13,
            not_taken: 2,
        }, // 1 OH (L_outer header)
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        }, // 2 H (ladder entry)
        Exit::Jump(4), // 3 B
        Exit::Branch {
            taken: 5,
            not_taken: 4,
        }, // 4 OL (ordinary inner loop)
        Exit::Branch {
            taken: 8,
            not_taken: 7,
        }, // 5 B_after
        Exit::Branch {
            taken: 8,
            not_taken: 7,
        }, // 6 A
        Exit::Branch {
            taken: 14,
            not_taken: 1,
        }, // 7 B_done -> {E1, Continue(L_outer)}
        Exit::Jump(9), // 8 B_run
        Exit::Branch {
            taken: 11,
            not_taken: 10,
        }, // 9 IH (L_inner header)
        Exit::Branch {
            taken: 12,
            not_taken: 9,
        }, // 10 IL
        Exit::Branch {
            taken: 15,
            not_taken: 1,
        }, // 11 ArmB -> {E2, Continue(L_outer)}
        Exit::Branch {
            taken: 14,
            not_taken: 1,
        }, // 12 ArmA -> {E1, Continue(L_outer)}
        Exit::Jump(16), // 13 E0
        Exit::Jump(16), // 14 E1
        Exit::Jump(16), // 15 E2
        Exit::End,      // 16 J
    ]);
    let p = plan(&g).expect("in-loop ladder with unreachable multi-exit inner must plan");
    let l_outer = p
        .loops
        .iter()
        .position(|lp| lp.header == 1)
        .expect("outer loop");
    let l_inner = p
        .loops
        .iter()
        .position(|lp| lp.header == 9)
        .expect("inner loop");
    let l_ord = p
        .loops
        .iter()
        .position(|lp| lp.header == 4)
        .expect("ordinary inner loop");
    assert!(p.loops[l_outer].synthetic && p.loops[l_outer].successors.len() > 1);
    assert!(p.loops[l_inner].synthetic && p.loops[l_inner].successors.len() > 1);
    assert!(!p.loops[l_ord].synthetic);
    let inner_m = p.merge_block(p.loops[l_inner].merge);
    assert!(inner_m.join.is_none() && inner_m.to_unreachable && !inner_m.to_return);
    let Some(Target::Merge(x_in)) = inner_m.dispatch_merge else {
        panic!("expected dispatch_x for L_inner");
    };
    let inner_xm = p.merge_block(x_in);
    assert!(inner_xm.dispatch_x && inner_xm.to_unreachable && !inner_xm.to_return);
    let ladder = p
        .ladder_at[2]
        .map(|i| &p.ladders[i])
        .expect("ladder rooted at H(2)");
    assert!(ladder.steps.contains(&LadderStep::Loop(l_inner)));
    assert!(ladder.steps.contains(&LadderStep::Loop(l_ord)));
    // L_inner's loop_nodes must NOT leak Continue(L_outer) or Merge(L_outer).
    let in_nodes = &p.loop_nodes[l_inner];
    assert!(!in_nodes.contains(&Node::Continue(l_outer)));
    assert!(!in_nodes.contains(&Node::Merge(p.loops[l_outer].merge)));
    assert!(!in_nodes.contains(&Node::Block(13)));
    assert!(!in_nodes.contains(&Node::Block(14)));
    assert!(!in_nodes.contains(&Node::Block(15)));
    assert!(in_nodes.contains(&Node::Block(11)));
    assert!(in_nodes.contains(&Node::Block(12)));
    assert_eq!(in_nodes.last(), Some(&Node::Merge(x_in)));
}

#[test]
fn in_loop_ladder_sole_path_unreachable_multi_exit_inner_plans() {
    // Test 2 (#92): sole-path case where two `to_unreachable` multi-exit inner
    // loops (`L_in1`, `L_in2`) inside a 0-exit ladder `H` are the ONLY paths
    // reaching `Continue(L_outer)` and `Merge(L_outer)`.
    // 0(entry)->1(OH)->2(H); 2(H)->{4(A),3(B)};
    // 3(B)->{6(Run2),5(Run1)}; 4(A)->{6(Run2),5(Run1)};
    // 5(Run1)->7(IH1); 7(IH1)->{9(B1),8(IL1)}; 8(IL1)->{10(A1),7(IH1)};
    // 9(B1)->{16(E2),1(OH)}; 10(A1)->{15(E1),1(OH)};
    // 6(Run2)->11(IH2); 11(IH2)->{13(B2),12(IL2)}; 12(IL2)->{14(A2),11(IH2)};
    // 13(B2)->{16(E2),1(OH)}; 14(A2)->{15(E1),1(OH)};
    // 15(E1),16(E2)->17(J).
    let g = graph(&[
        Exit::Jump(1), // 0 entry
        Exit::Jump(2), // 1 OH (L_outer header)
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        }, // 2 H (ladder entry)
        Exit::Branch {
            taken: 6,
            not_taken: 5,
        }, // 3 B
        Exit::Branch {
            taken: 6,
            not_taken: 5,
        }, // 4 A
        Exit::Jump(7),  // 5 Run1
        Exit::Jump(11), // 6 Run2
        Exit::Branch {
            taken: 9,
            not_taken: 8,
        }, // 7 IH1
        Exit::Branch {
            taken: 10,
            not_taken: 7,
        }, // 8 IL1
        Exit::Branch {
            taken: 16,
            not_taken: 1,
        }, // 9 B1 -> {E2, Continue(L_outer)}
        Exit::Branch {
            taken: 15,
            not_taken: 1,
        }, // 10 A1 -> {E1, Continue(L_outer)}
        Exit::Branch {
            taken: 13,
            not_taken: 12,
        }, // 11 IH2
        Exit::Branch {
            taken: 14,
            not_taken: 11,
        }, // 12 IL2
        Exit::Branch {
            taken: 16,
            not_taken: 1,
        }, // 13 B2 -> {E2, Continue(L_outer)}
        Exit::Branch {
            taken: 15,
            not_taken: 1,
        }, // 14 A2 -> {E1, Continue(L_outer)}
        Exit::Jump(17), // 15 E1
        Exit::Jump(17), // 16 E2
        Exit::End,      // 17 J
    ]);
    let p = plan(&g).expect("sole-path unreachable multi-exit inner must plan");
    let l_outer = p
        .loops
        .iter()
        .position(|lp| lp.header == 1)
        .expect("outer loop");
    let l_in1 = p
        .loops
        .iter()
        .position(|lp| lp.header == 7)
        .expect("inner loop 1");
    let l_in2 = p
        .loops
        .iter()
        .position(|lp| lp.header == 11)
        .expect("inner loop 2");
    let ladder = p
        .ladder_at[2]
        .map(|i| &p.ladders[i])
        .expect("ladder rooted at H(2)");
    assert!(ladder.exits.is_empty());
    assert!(ladder.steps.contains(&LadderStep::Loop(l_in1)));
    assert!(ladder.steps.contains(&LadderStep::Loop(l_in2)));
    // order_nodes must still include Continue(L_outer) and Merge(L_outer).
    assert!(p.nodes.contains(&Node::Continue(l_outer)));
    assert!(p.nodes.contains(&Node::Merge(p.loops[l_outer].merge)));
    // And inner loops' loop_nodes must NOT leak them.
    for l_in in [l_in1, l_in2] {
        let in_nodes = &p.loop_nodes[l_in];
        assert!(!in_nodes.contains(&Node::Continue(l_outer)));
        assert!(!in_nodes.contains(&Node::Merge(p.loops[l_outer].merge)));
    }
}

#[test]
fn in_loop_ladder_rejects_mismatched_scope_and_non_unreachable_joinless_loop() {
    // Test 3 (#92 negative):
    // (a) A `to_unreachable` multi-exit loop whose immediate enclosing loop is
    //     NOT `scope_loop` stays refused by `check_ladder_loop_steps`.
    // (b) A non-`to_unreachable` (`to_return == true`, `join == None`) multi-exit
    //     loop inside a loop scope stays refused by `check_ladder_loop_steps`.
    let g = graph(&[
        Exit::Jump(1), // 0 entry
        Exit::Branch {
            taken: 13,
            not_taken: 2,
        }, // 1 OH
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        }, // 2 H
        Exit::Jump(4), // 3 B
        Exit::Branch {
            taken: 5,
            not_taken: 4,
        }, // 4 OL
        Exit::Branch {
            taken: 8,
            not_taken: 7,
        }, // 5 B_after
        Exit::Branch {
            taken: 8,
            not_taken: 7,
        }, // 6 A
        Exit::Branch {
            taken: 14,
            not_taken: 1,
        }, // 7 B_done
        Exit::Jump(9), // 8 B_run
        Exit::Branch {
            taken: 11,
            not_taken: 10,
        }, // 9 IH
        Exit::Branch {
            taken: 12,
            not_taken: 9,
        }, // 10 IL
        Exit::Branch {
            taken: 15,
            not_taken: 1,
        }, // 11 ArmB
        Exit::Branch {
            taken: 14,
            not_taken: 1,
        }, // 12 ArmA
        Exit::Jump(16), // 13 E0
        Exit::Jump(16), // 14 E1
        Exit::Jump(16), // 15 E2
        Exit::End,      // 16 J
    ]);
    let base = plan(&g).expect("base plan");
    let l_inner = base
        .loops
        .iter()
        .position(|lp| lp.header == 9)
        .expect("inner loop");
    let l_ord = base
        .loops
        .iter()
        .position(|lp| lp.header == 4)
        .expect("ordinary inner loop");
    let ladder = base
        .ladder_at[2]
        .map(|i| &base.ladders[i])
        .expect("ladder at H(2)");

    // (a) Make a fake mismatch where L_inner's immediate enclosing loop is l_ord
    //     rather than scope_loop (l_outer).
    let mut mismatched = plan(&g).expect("mismatched plan");
    let insert_at = mismatched.enclosing[9].len() - 1;
    mismatched.enclosing[9].insert(insert_at, l_ord);
    let err = check_ladder_loop_steps(&mismatched, &g.blocks, ladder)
        .expect_err("mismatched enclosing loop must be refused");
    assert!(matches!(
        err,
        ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }
    ));

    // (b) Flip L_inner to non-`to_unreachable` (`to_return == true`, `join == None`).
    let mut to_ret = plan(&g).expect("to_ret plan");
    let m_node = to_ret.loops[l_inner].merge;
    if let Some(m) = to_ret.merges.iter_mut().find(|m| m.node == m_node) {
        m.to_unreachable = false;
        m.to_return = true;
    }
    let err = check_ladder_loop_steps(&to_ret, &g.blocks, ladder)
        .expect_err("non-to_unreachable joinless loop in loop scope must be refused");
    assert!(matches!(
        err,
        ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }
    ));
}
