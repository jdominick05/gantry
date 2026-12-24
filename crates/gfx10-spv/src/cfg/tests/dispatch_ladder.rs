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
