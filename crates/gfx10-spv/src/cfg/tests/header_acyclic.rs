use super::super::*;
use super::{graph, program, refusal};

fn non_empty_inst() -> crate::ir::Inst {
    program(&[0xBE84_0380, 0xBF81_0000]).blocks[0].insts[0].clone()
}

#[test]
fn deferred_split_header_supports_entry_zero_and_outer_ladder_loop() {
    // 1. Entry block 0 as a deferred split header (`entry_preheader == true`)
    //    with an unconditional latch: 0 (H) -> {1, 2}; 1 -> {3 (M), 2};
    //    2 -> 0 (unconditional latch); 3 -> End.
    let entry_zero = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Jump(0),
        Exit::End,
    ]);
    let structured = plan(&entry_zero).expect("entry 0 deferred split header");
    assert!(structured.entry_preheader);
    assert_eq!(structured.loops[0].header, 0);
    assert!(structured.header_body[0].is_some());
    assert!(structured.ladder_at[0].is_some());
    assert_eq!(structured.selection[0], None);
    assert_eq!(structured.nodes[0], Node::Entry);
    assert_eq!(structured.nodes[1], Node::Block(0));

    // 2. Deferred split header inside an outer `LadderStep::Loop(0)`:
    //    0 -> {1, 7}; 1 -> {2 (H), 7}; 2 (H) -> {3, 4}; 3 -> {6 (M_in), 5};
    //    4 -> 5; 5 -> {2, 6}; 6 -> 8 (M_out); 7 -> 8; 8 -> End.
    let nested_step = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 5,
        },
        Exit::Jump(5),
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Jump(8),
        Exit::Jump(8),
        Exit::End,
    ]);
    let structured = plan(&nested_step).expect("deferred split header in LadderStep::Loop");
    assert!(structured.header_body[2].is_some());
    assert!(structured.ladder_at[2].is_some());
    assert!(
        structured
            .ladders
            .iter()
            .any(|l| l.steps.contains(&LadderStep::Loop(0))),
        "{:?}",
        structured.ladders
    );
    assert_eq!(structured.loop_nodes[0][0], Node::Block(2));
    assert!(structured.loop_nodes[0].contains(&Node::Continue(0)));
}

#[test]
fn deferred_split_header_supports_multi_latch_and_nested_synthetic_loop() {
    // 1. Multi-latch deferred split header (CFG-1 + CFG-3):
    //    0 -> 1 (H); 1 -> {2, 3}; 2 -> {5 (M), 1 (latch 1)};
    //    3 -> 4; 4 -> {1 (latch 2), 5 (M)}; 5 -> End.
    let multi_latch = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 1,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 1,
            not_taken: 5,
        },
        Exit::End,
    ]);
    let structured = plan(&multi_latch).expect("multi-latch deferred header");
    assert_eq!(structured.loops[0].latches, vec![2, 4]);
    assert!(structured.header_body[1].is_some());
    assert!(structured.ladder_at[1].is_some());
    let pos = |node: Node| structured.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos(Node::Block(1)) < pos(Node::Continue(0)));
    assert!(pos(Node::Continue(0)) < pos(Node::Block(5)));

    // 2. Deferred split header enclosing a single-exit synthetic inner loop
    //    (requires Tier 2 escalation):
    //    0 -> 1 (H); 1 -> {2, 3}; 2 -> {6 (M), 4 (L_in)}; 3 -> {4, 5};
    //    4 (L_in) -> {4, 5}; 5 -> {1, 6 (M)}; 6 -> End.
    let nested_synth = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::End,
    ]);
    let structured = plan(&nested_synth).expect("deferred header with synthetic inner loop");
    let outer_h = structured.loops[0].header;
    assert!(structured.header_body[outer_h].is_some());
    let l_idx = structured.ladder_at[outer_h].expect("outer header ladder");
    assert!(
        structured.ladders[l_idx]
            .steps
            .contains(&LadderStep::Loop(1)),
        "{:?}",
        structured.ladders[l_idx]
    );
}

#[test]
fn separated_s4_ladders_sharing_bare_end_use_private_return_steps() {
    // 1. All callers of shared bare `Exit::End` (block 10) are inside two
    //    separated S4 ladders (`1` before the loop `3`, `4` after `3`). Both
    //    emit `LadderStep::Return(10)`, `in_ladder[10]` remains `None`, and
    //    `order_nodes` retires block 10.
    let mut retired = graph(&[
        Exit::Branch {
            taken: 3,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 13,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 13,
            not_taken: 3,
        },
        // Synthetic single-exit/multi-exit loop `3..=6` joining at `L2_a (7)`,
        // blocking Tier 1 from swallowing `L1 + Loop + L2` at `0`.
        Exit::Branch {
            taken: 5,
            not_taken: 4,
        },
        Exit::Jump(7), // 4: ExitA -> L2_a
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Jump(7), // 6: ExitB -> L2_a
        Exit::Branch {
            taken: 13,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 13,
            not_taken: 9,
        },
        Exit::Branch {
            taken: 10,
            not_taken: 11,
        },
        Exit::Jump(12),
        Exit::Jump(12),
        Exit::End, // 12: End2 (non-empty)
        Exit::End, // 13: bare E_ret
    ]);
    let inst = non_empty_inst();
    for b in 0..=12usize {
        retired.blocks[b].insts.push(inst.clone());
    }
    let structured = plan(&retired).expect("separated S4 ladders sharing bare end");
    assert_eq!(structured.in_ladder[13], None);
    let l1 = structured.ladder_at[1].expect("L1");
    let l2 = structured.ladder_at[7].expect("L2");
    assert!(
        structured.ladders[l1]
            .steps
            .contains(&LadderStep::Return(13))
    );
    assert!(
        structured.ladders[l2]
            .steps
            .contains(&LadderStep::Return(13))
    );
    assert!(!structured.ladders[l1].blocks[13]);
    assert!(!structured.ladders[l2].blocks[13]);
    assert!(!structured.nodes.contains(&Node::Block(13)));

    // 2. Partially retained: a non-ladder caller (`0 -> 11` alongside a
    //    `SynthLoop (1..=4)` -> `L1 (5..=6)` -> `M_end (7..=10)` chain) also
    //    branches to bare `Exit::End` (11), so `L1` emits
    //    `LadderStep::Return(11)` while `Node::Block(11)` remains in
    //    `structured.nodes`.
    let mut retained = graph(&[
        Exit::Branch {
            taken: 11,
            not_taken: 1,
        }, // 0: non-ladder caller -> bare E_ret (11) or SynthHdr (1)
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        }, // 1: SynthHdr -> {Latch (2), ExitA (3)}
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        }, // 2: SynthLatch -> {SynthHdr (1), ExitB (4)}
        Exit::Jump(5), // 3: ExitA -> L1_a (5)
        Exit::Jump(5), // 4: ExitB -> L1_a (5)
        Exit::Branch {
            taken: 11,
            not_taken: 6,
        }, // 5: L1_a -> {E_ret (11), L1_b (6)}
        Exit::Branch {
            taken: 11,
            not_taken: 7,
        }, // 6: L1_b -> {E_ret (11), M_end (7)}
        Exit::Branch {
            taken: 8,
            not_taken: 9,
        }, // 7: M_end
        Exit::Jump(10), // 8: ArmA
        Exit::Jump(10), // 9: ArmB
        Exit::End,     // 10: End2 (non-empty)
        Exit::End,     // 11: bare E_ret
    ]);
    for b in 0..=10usize {
        retained.blocks[b].insts.push(inst.clone());
    }
    let structured = plan(&retained).expect("partially retained shared bare end");
    assert_eq!(structured.in_ladder[11], None);
    let l1 = structured.ladder_at[5].expect("L1");
    assert!(
        structured.ladders[l1]
            .steps
            .contains(&LadderStep::Return(11))
    );
    assert!(structured.nodes.contains(&Node::Block(11)));
}

#[test]
fn non_empty_shared_epilogue_and_s1_pdom_walk_enforce_closure() {
    // 1. Non-empty shared epilogue block 6 has predecessors both before (`0`, `1`)
    //    and after (`4`, `5`) continuing join `2`. Single-entry closure
    //    rejects `merge = Some(2)`, so S4's `pdom` walk climbs to `6` and
    //    encloses `{0..=5}` in one ladder exiting to `6`.
    let mut epi = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Jump(3),
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Jump(6),
        Exit::Jump(6),
        Exit::End,
    ]);
    let inst = non_empty_inst();
    for b in 0..=6 {
        epi.blocks[b].insts.push(inst.clone());
    }
    let structured = plan(&epi).expect("closure expansion across non-empty shared epilogue");
    assert_eq!(structured.in_ladder[6], None);
    let l0 = structured.ladder_at[0].expect("ladder at 0");
    assert_eq!(structured.ladders[l0].exits, vec![Target::Block(6)]);

    // 2. S1 non-dominated merge across a synthetic loop guard: `0` skips
    //    `SynthLoop (1..=4)` to `10`, preventing `5` (`S1`) from climbing to
    //    `0`; `S1` finds `pdom[5] = 10` without dominating `10`.
    let mut s1_walk = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 10,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Jump(5),
        Exit::Jump(5),
        Exit::Branch {
            taken: 6,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 9,
        },
        Exit::Jump(8),
        Exit::Branch {
            taken: 9,
            not_taken: 10,
        },
        Exit::Jump(10),
        Exit::End,
    ]);
    for b in 0..=10 {
        s1_walk.blocks[b].insts.push(inst.clone());
    }
    let structured = plan(&s1_walk).expect("S1 pdom walk");
    assert_eq!(structured.in_ladder[10], None);
    let l5 = structured.ladder_at[5].expect("ladder at 5");
    assert_eq!(structured.ladders[l5].exits, vec![Target::Block(10)]);
}

#[test]
fn loop_header_and_unstructured_safety_refusals_keep_exact_names() {
    // 1. Two-level inner header continuing to its immediate enclosing outer
    //    header now plans cleanly (#164), while a 3-level nested header
    //    continuing to the outermost header stays refused by the loops pass
    //    (`"loop continue from nested loop"`).
    let site_h2 = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let site_h2_plan = plan(&site_h2).expect("2-level inner header continue plans");
    assert_eq!(
        site_h2_plan
            .merge_block(site_h2_plan.loops[1].merge)
            .dispatch_targets,
        [Target::Continue(0), Target::Block(4)]
    );
    let site_h2_three_level = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::Jump(2),
        Exit::Jump(1),
        Exit::End,
    ]);
    assert_eq!(
        refusal(&site_h2_three_level),
        "loop continue from nested loop"
    );

    // 2. Site H1: `allocate_selection_merge` directly refuses a loop header.
    let site_h1 = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Jump(4),
        Exit::Jump(4),
        Exit::Branch {
            taken: 1,
            not_taken: 5,
        },
        Exit::End,
    ]);
    let blocks = &site_h1.blocks;
    let n = blocks.len();
    let pdom = super::super::dom::post_dominators(blocks).expect("pdom");
    let order = crate::ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = crate::ir::idoms(blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let parent = idom[b];
        if parent == b || parent == usize::MAX {
            return false;
        }
        b = parent;
    };
    let mut fake_plan = Plan {
        loop_dispatch_in_selection: false,
        nodes: Vec::new(),
        loops: vec![Loop {
            header: 1,
            latches: vec![4],
            merge: 5,
            after: 5,
            successors: vec![5],
            synthetic: false,
            continue_node: n,
            body: vec![false, true, true, true, true, false],
        }],
        entry_preheader: false,
        selection: vec![None; n],
        header_body: vec![None; n],
        switch_merge: vec![None; n],
        switch_exit: vec![false; n],
        dead_end: vec![false; n],
        ladders: Vec::new(),
        ladder_at: vec![None; n],
        in_ladder: vec![None; n],
        loop_nodes: Vec::new(),
        back: HashMap::new(),
        cross_back: HashMap::new(),
        enclosing: vec![vec![], vec![0], vec![0], vec![0], vec![0], vec![]],
        exit: HashMap::new(),
        exit_parent: HashMap::new(),
        merges: Vec::new(),
        retarget: HashMap::new(),
        idom: idom.clone(),
    };
    match super::super::selection::allocate_selection_merge(
        &mut fake_plan,
        blocks,
        &pdom,
        &dominates,
        1,
    ) {
        Err(ShaderError::Unsupported {
            what: "selection in a loop header",
            ..
        }) => {}
        other => panic!("expected Site H1 refusal, got {other:?}"),
    }

    // 3. Deferred header whose body contains an unallowed multi-exit inner
    //    synthetic loop (escaping directly to outer loop's `merge`) stays
    //    refused as `"selection in a loop header"` across all tiers.
    let unladderable_hdr = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 7,
        }, // 0 -> {1 (H), 7 (End)}
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        }, // 1 (H) -> {2, 3 (inner loop)}
        Exit::Branch {
            taken: 6,
            not_taken: 7,
        }, // 2 -> {6 (latch), 7 (End)}
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        }, // 3 (inner H) -> {4 (inner latch), 5}
        Exit::Branch {
            taken: 3,
            not_taken: 7,
        }, // 4 (inner latch) -> {3, 7 (outer End!)}
        Exit::Jump(6), // 5 -> 6 (outer latch)
        Exit::Jump(1), // 6 -> 1 (H)
        Exit::End,     // 7
    ]);
    assert_eq!(refusal(&unladderable_hdr), "selection in a loop header");

    // 4. Irreducible control flow stays refused by exact name.
    let irreducible = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::Jump(2),
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::End,
    ]);
    assert_eq!(refusal(&irreducible), "irreducible control flow");
}

#[test]
fn allocate_selection_merge_accepts_loop_header_entry_and_continue_and_refuses_invalid_shapes() {
    let build_ctx = |p: &Program| {
        let blocks = &p.blocks;
        let n = blocks.len();
        let pdom = super::super::dom::post_dominators(blocks).expect("pdom");
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let idom = crate::ir::idoms(blocks, &order, &index);
        let dominates = move |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            let parent = idom[b];
            if parent == b || parent == usize::MAX {
                return false;
            }
            b = parent;
        };
        let disc = super::super::loops::discover_loops(blocks, false, &index, &dominates)
            .expect("discover_loops");
        let st = Plan {
            loop_dispatch_in_selection: false,
            nodes: Vec::new(),
            loops: disc.loops,
            entry_preheader: false,
            selection: vec![None; n],
            header_body: vec![None; n],
            switch_merge: vec![None; n],
            switch_exit: vec![false; n],
            dead_end: vec![false; n],
            ladders: Vec::new(),
            ladder_at: vec![None; n],
            in_ladder: vec![None; n],
            loop_nodes: Vec::new(),
            back: disc.back,
            cross_back: disc.cross_back,
            enclosing: disc.enclosing,
            exit: disc.exit,
            exit_parent: disc.exit_parent,
            merges: disc.merges,
            retarget: HashMap::new(),
            idom: crate::ir::idoms(blocks, &order, &index),
        };
        (pdom, dominates, st)
    };

    // 1. Accepted Case A: `header` outside loop 3 merges at loop header 3 via
    //    `Target::Block(3)`.
    let case_a = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        }, // 0 -> {1 (sel), 3 (H)}
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        }, // 1 -> {2, 3 (H)}
        Exit::Jump(3), // 2 -> H
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        }, // 3 (H) -> {3, 4}
        Exit::End,     // 4
    ]);
    let (pdom, dominates, mut st) = build_ctx(&case_a);
    super::super::selection::allocate_selection_merge(&mut st, &case_a.blocks, &pdom, &dominates, 1)
        .expect("Case A entry-edge synthetic merge must succeed");
    let sel_a = st.merges.iter().find(|m| m.selection_x).expect("sel_a");
    assert_eq!(sel_a.after, 3);
    assert_eq!(sel_a.next, Target::Block(3));
    assert_eq!(sel_a.from_blocks, vec![1, 2]);

    // 2. Accepted Case B (direct Continue arm): `header` directly inside loop 0
    //    branches to `Target::Continue(0)` and `body -> Target::Continue(0)`.
    let case_b_direct = graph(&[
        Exit::Jump(1), // 0 -> 1 (H)
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        }, // 1 (H) -> {2 (sel), 4}
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        }, // 2 (sel) -> {1 (Continue(0)), 3}
        Exit::Jump(1), // 3 -> 1 (Continue(0))
        Exit::End,     // 4
    ]);
    let (pdom, dominates, mut st) = build_ctx(&case_b_direct);
    super::super::selection::allocate_selection_merge(
        &mut st,
        &case_b_direct.blocks,
        &pdom,
        &dominates,
        2,
    )
    .expect("Case B direct-continue synthetic merge must succeed");
    let sel_b = st.merges.iter().find(|m| m.selection_x).expect("sel_b");
    assert_eq!(sel_b.after, 1);
    assert_eq!(sel_b.next, Target::Continue(0));
    assert_eq!(sel_b.from_blocks, vec![2, 3]);

    // 3. Refused negative control: shared arm entered from outside `header`
    //    while merging at a loop header.
    let shared_arm = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        }, // 0 -> {1 (sel), 2 (arm entered directly!)}
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        }, // 1 -> {2, 3 (H)}
        Exit::Jump(3), // 2 -> H
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        }, // 3 (H) -> {3, 4}
        Exit::End,     // 4
    ]);
    let (pdom, dominates, mut st) = build_ctx(&shared_arm);
    match super::super::selection::allocate_selection_merge(
        &mut st,
        &shared_arm.blocks,
        &pdom,
        &dominates,
        1,
    ) {
        Err(ShaderError::Unsupported {
            what: "selection merge is shared",
            ..
        }) => {}
        other => panic!("expected shared refusal, got {other:?}"),
    }

    // 4. Refused negative control: synthetic plan where an arm enters a loop
    //    body whose header sits outside `header` (would enter the outer loop
    //    past its header).
    let enter_outer_past_header = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        }, // 0 -> {1 (sel), 3}
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        }, // 1 -> {2, 4}
        Exit::Jump(4), // 2 -> 4
        Exit::Jump(4), // 3 -> 4
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        }, // 4 -> {4, 5}
        Exit::End,     // 5
    ]);
    let blocks = &enter_outer_past_header.blocks;
    let n = blocks.len();
    let pdom = super::super::dom::post_dominators(blocks).expect("pdom");
    let order = crate::ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = crate::ir::idoms(blocks, &order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let parent = idom[b];
        if parent == b || parent == usize::MAX {
            return false;
        }
        b = parent;
    };
    let mut fake_plan = Plan {
        loop_dispatch_in_selection: false,
        nodes: Vec::new(),
        loops: vec![Loop {
            header: 3,
            latches: vec![4],
            merge: 5,
            after: 5,
            successors: vec![5],
            synthetic: false,
            continue_node: n,
            // Pretend block 4 (the selection merge) lies strictly inside loop
            // 3 while selection header 1 lies outside loop 3.
            body: vec![false, false, false, true, true, false],
        }],
        entry_preheader: false,
        selection: vec![None; n],
        header_body: vec![None; n],
        switch_merge: vec![None; n],
        switch_exit: vec![false; n],
        dead_end: vec![false; n],
        ladders: Vec::new(),
        ladder_at: vec![None; n],
        in_ladder: vec![None; n],
        loop_nodes: Vec::new(),
        back: HashMap::new(),
        cross_back: HashMap::new(),
        enclosing: vec![vec![], vec![], vec![], vec![0], vec![0], vec![]],
        exit: HashMap::new(),
        exit_parent: HashMap::new(),
        merges: Vec::new(),
        retarget: HashMap::new(),
        idom: idom.clone(),
    };
    match super::super::selection::allocate_selection_merge(
        &mut fake_plan,
        blocks,
        &pdom,
        &dominates,
        1,
    ) {
        Err(ShaderError::Unsupported {
            what: "selection merge does not nest",
            ..
        }) => {}
        other => panic!("expected does-not-nest refusal, got {other:?}"),
    }

    // 5. Refused negative control: selection nested strictly inside an inner
    //    loop (`enclosing[header].last() != Some(&outer)`) cannot target
    //    `outer`'s header directly with a synthetic continue merge.
    let nested_inner_to_outer = graph(&[
        Exit::Jump(1), // 0 -> 1 (outer H)
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        }, // 1 -> {2 (inner H), 6}
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        }, // 2 -> {3 (sel inside inner), 4}
        Exit::Branch {
            taken: 1,
            not_taken: 5,
        }, // 3 -> {1 (outer H, leaves inner!), 5}
        Exit::Jump(2), // 4 -> 2 (inner latch)
        Exit::Branch {
            taken: 2,
            not_taken: 1,
        }, // 5 -> {2 (inner latch!), 1 (outer H)}
        Exit::End,     // 6
    ]);
    let (pdom, dominates, mut st) = build_ctx(&nested_inner_to_outer);
    assert_eq!(st.enclosing[3].len(), 2, "block 3 must sit inside inner loop");
    match super::super::selection::allocate_selection_merge(
        &mut st,
        &nested_inner_to_outer.blocks,
        &pdom,
        &dominates,
        3,
    ) {
        Err(ShaderError::Unsupported {
            what: "selection merge does not nest",
            ..
        }) => {}
        other => panic!("expected does-not-nest refusal, got {other:?}"),
    }
}
