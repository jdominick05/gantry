use super::super::*;
use super::{graph, refusal};

#[test]
fn the_reduced_selection_merge_shape_gets_a_synthetic_merge() {
    // The #355 reduced shape: 0 -> 5/1; 1 -> 2/3; 2 -> 4;
    // 3 -> 1/4; 4 -> 6/5; 5 end; 6 -> 5. The loop at 1 has the
    // outside successors 2 and 4 (dispatched from its synthetic
    // merge to their join 4); 4's selection merges at 5, which 0
    // also reaches directly, and no ladder structures it. The
    // structural assertions here are the invariant itself (the
    // synthetic merge dominates its arms' edges and precedes 5 in
    // emission order); the values are asserted in
    // `spirv/tests/cfg.rs` on the machine-code form.
    let p = graph(&[
        Exit::Branch {
            taken: 5,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 5,
        },
        Exit::End,
        Exit::Jump(5),
    ]);
    let structured = plan(&p).expect("structured");
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(4));
    assert_eq!(merge.after, 5);
    assert_eq!(merge.from_blocks, [4, 6]);
    assert_eq!(structured.selection[4], Some(merge.node));
    assert_eq!(structured.retarget.get(&(4, 5)), Some(&merge.node));
    assert_eq!(structured.retarget.get(&(6, 5)), Some(&merge.node));
    assert_eq!(structured.loops[0].successors.len(), 2);
    let position = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&n| n == node)
            .expect("an emitted node")
    };
    assert!(position(Node::Block(6)) < position(Node::Merge(merge.node)));
    assert!(position(Node::Merge(merge.node)) < position(Node::Block(5)));
}

#[test]
fn a_selection_whose_arm_contains_a_synthetic_loop_exiting_to_the_merge_chains_it() {
    // 0 -> 4/1; 1 -> 2/4; 2 -> 3/4; 3 -> 2; 4 end. Block 1's
    // post-dominator is 4 (also reached directly from 0), and one
    // arm is the synthetic loop at 2, whose successor is 4
    // itself (#368 B1): the loop merge stands in front of 4 and
    // is chained into the synthetic selection merge in front of
    // it, so 4's phis name the selection merge for both edges.
    let p = graph(&[
        Exit::Branch {
            taken: 4,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(2),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let loop_merge = structured.loops[0].merge;
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(1));
    assert_eq!(merge.after, 4);
    assert_eq!(merge.from_blocks, [1]);
    assert_eq!(merge.from_merges, [loop_merge]);
    assert_eq!(structured.selection[1], Some(merge.node));
    assert_eq!(structured.retarget.get(&(1, 4)), Some(&merge.node));
    assert_eq!(structured.exit_parent.get(&(2, 4)), Some(&merge.node));
    let chained = structured.merge_block(loop_merge);
    assert_eq!(chained.next, Target::Merge(merge.node));
    let position = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&n| n == node)
            .expect("an emitted node")
    };
    assert!(position(Node::Merge(loop_merge)) < position(Node::Merge(merge.node)));
    assert!(position(Node::Merge(merge.node)) < position(Node::Block(4)));
}

#[test]
fn a_selection_whose_arm_contains_a_synthetic_loop_exiting_inside_the_arm_nests() {
    // 0 -> 6/1; 1 -> 2/5; 2 -> 3/4; 3 -> 3/4; 4 -> 6; 5 -> 6;
    // 6 end. Block 1's post-dominator is 6 (also reached from
    // 0); one arm enters the synthetic loop at 3 (block 2 also
    // reaches its successor 4, so the loop merge stands in front
    // of 4), and 4 is inside the arm (#368 B2): the loop keeps
    // its own merge and 4 takes the arm edge to the merge.
    let p = graph(&[
        Exit::Branch {
            taken: 6,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(6),
        Exit::Jump(6),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    assert!(structured.loops[0].synthetic);
    assert_eq!(structured.loops[0].successors, [4]);
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(1));
    assert_eq!(merge.after, 6);
    assert_eq!(merge.from_blocks, [4, 5]);
    assert!(merge.from_merges.is_empty(), "{merge:?}");
    assert_eq!(structured.selection[1], Some(merge.node));
    assert_eq!(structured.retarget.get(&(4, 6)), Some(&merge.node));
    let loop_merge = structured.merge_block(structured.loops[0].merge);
    assert_eq!(loop_merge.next, Target::Block(4));
}

#[test]
fn a_selection_whose_arm_loop_dispatches_to_the_merge_chains_into_selection_x() {
    // 0 -> 6/1; 1 -> 2/5; 2 -> 6/3; 3 -> 2/4; 4 -> 6; 5 -> 6;
    // 6 end. The multi-exit loop at 2 in block 1's arm has the two
    // outside successors 6 (the selection's merge) and 4: its
    // dispatch_x X1 replaces the placeholder in S.from_merges and
    // chains X1.next = Merge(S) (#389 Part 2c).
    let p = graph(&[
        Exit::Branch {
            taken: 6,
            not_taken: 1,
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
    let structured = plan(&p).expect("structured");
    let sel = structured
        .merges
        .iter()
        .find(|m| m.selection_x)
        .expect("selection_x");
    let x1 = structured
        .merges
        .iter()
        .find(|m| m.dispatch_x)
        .expect("dispatch_x");
    assert_eq!(x1.next, Target::Merge(sel.node));
    assert_eq!(sel.from_merges, vec![x1.node]);
}

#[test]
fn a_selection_whose_arm_loop_is_entered_from_outside_ladders_from_shared_entry() {
    // 0 -> 3/1; 1 -> 2/5; 2 -> 3/4; 3 -> 3/4; 4 -> 6; 5 -> 6;
    // 6 end. The single-exit synthetic loop at 3 is entered from
    // block 0 as well as from block 1's arm (block 2); Tier 2
    // structures block 0 as a 1-exit ladder stepping through
    // `LadderStep::Loop(0)` to block 6 (#435 S2).
    let p = graph(&[
        Exit::Branch {
            taken: 3,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(6),
        Exit::Jump(6),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    assert!(structured.loops[0].synthetic);
    assert_eq!(structured.ladders.len(), 1);
    assert_eq!(structured.ladders[0].entry, 0);
    assert!(structured.ladders[0].steps.contains(&LadderStep::Loop(0)));
    assert_eq!(structured.ladders[0].exits, [Target::Block(6)]);
}

#[test]
fn nested_selections_sharing_an_arm_exit_chain_their_merges() {
    // 0 -> 9/1; 1 -> 8/2 (loop header); 2 -> 1/3 (latch);
    // 3 -> 4/5 (outer selection); 4 -> 6/7 (inner selection in
    // 3's arm); 5, 6, 7 -> 9; 8 -> 3 (the loop's break arm);
    // 9 end. Both selections merge at 9, which 0 reaches
    // directly, and the inner selection's arm exits are the outer
    // selection's arm exits too (#375): the inner synthetic merge
    // goes in front of the outer one, the inner edges move to it,
    // and the outer merge gains it in `from_merges`.
    let p = graph(&[
        Exit::Branch {
            taken: 9,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 7,
        },
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::Jump(3),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let node_of = |header: usize| {
        structured
            .merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (outer, inner) = (node_of(3), node_of(4));
    let outer_merge = structured.merge_block(outer);
    let inner_merge = structured.merge_block(inner);
    assert_eq!(outer_merge.from_blocks, [5]);
    assert_eq!(outer_merge.from_merges, [inner]);
    assert_eq!(inner_merge.from_blocks, [6, 7]);
    assert!(inner_merge.from_merges.is_empty(), "{inner_merge:?}");
    let outer = outer_merge.node;
    let inner = inner_merge.node;
    assert_eq!(inner_merge.next, Target::Merge(outer));
    assert_eq!(outer_merge.next, Target::Block(9));
    assert_eq!(structured.selection[3], Some(outer));
    assert_eq!(structured.selection[4], Some(inner));
    assert_eq!(structured.retarget.get(&(6, 9)), Some(&inner));
    assert_eq!(structured.retarget.get(&(5, 9)), Some(&outer));
    assert_eq!(structured.exit_parent.get(&(6, 9)), Some(&outer));
    let position = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&n| n == node)
            .expect("an emitted node")
    };
    assert!(position(Node::Merge(inner)) < position(Node::Merge(outer)));
    assert!(position(Node::Merge(outer)) < position(Node::Block(9)));
}

#[test]
fn nested_selections_over_a_loop_exiting_to_the_shared_merge_chain_both_ways() {
    // Outer allocated first (descendant B1 through #375): the
    // loop in the inner arm exits straight to the shared merge,
    // the outer allocation chains its loop merge, and the inner
    // allocation then moves the loop merge into its own
    // `from_merges` in front of the outer merge.
    //   0 -> 9/1; 1 -> 8/2 (loop); 2 -> 1/3 (latch);
    //   3 -> 4/6 (outer); 4 -> 5/7 (inner); 5 -> 5/9 (inner
    //   loop); 6, 7 -> 9; 8 -> 3 (break arm); 9 end.
    let descendant = graph(&[
        Exit::Branch {
            taken: 9,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 9,
        },
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::Jump(3),
        Exit::End,
    ]);
    let structured = plan(&descendant).expect("structured");
    let node_of = |plan: &Plan, header: usize| {
        plan.merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (outer, inner) = (node_of(&structured, 3), node_of(&structured, 4));
    let loop_merge = structured.loops[1].merge;
    assert_eq!(
        structured.merge_block(loop_merge).next,
        Target::Merge(inner)
    );
    assert_eq!(structured.merge_block(inner).next, Target::Merge(outer));
    assert_eq!(structured.merge_block(inner).from_merges, [loop_merge]);
    assert_eq!(structured.merge_block(inner).from_blocks, [7]);
    assert_eq!(structured.merge_block(outer).from_blocks, [6]);
    assert_eq!(structured.merge_block(outer).from_merges, [inner]);
    assert_eq!(structured.exit_parent.get(&(5, 9)), Some(&outer));
    // Ancestor B1 (#375 ancestor insertion): the inner header
    // (3) precedes the outer (6) in block order, so the inner
    // allocation chains the loop merge first and the outer
    // allocation inserts its merge after that chain.
    //   0 -> 9/1; 1 -> 7/2 (loop); 2 -> 1/6 (latch);
    //   3 -> 4/5 (inner); 4 -> 4/9 (inner loop); 5 -> 9;
    //   6 -> 3/8 (outer); 7 -> 6 (break arm); 8 -> 9; 9 end.
    let ancestor = graph(&[
        Exit::Branch {
            taken: 9,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 9,
        },
        Exit::Jump(9),
        Exit::Branch {
            taken: 3,
            not_taken: 8,
        },
        Exit::Jump(6),
        Exit::Jump(9),
        Exit::End,
    ]);
    let structured = plan(&ancestor).expect("structured");
    let (outer, inner) = (node_of(&structured, 6), node_of(&structured, 3));
    let loop_merge = structured.loops[1].merge;
    assert_eq!(
        structured.merge_block(loop_merge).next,
        Target::Merge(inner)
    );
    assert_eq!(structured.merge_block(inner).next, Target::Merge(outer));
    assert_eq!(structured.merge_block(inner).from_merges, [loop_merge]);
    assert_eq!(structured.merge_block(inner).from_blocks, [5]);
    assert_eq!(structured.merge_block(outer).from_blocks, [8]);
    assert_eq!(structured.merge_block(outer).from_merges, [inner]);
    assert_eq!(structured.exit_parent.get(&(4, 9)), Some(&outer));
}

#[test]
fn a_selection_with_a_loop_exiting_to_the_merge_in_both_arms_chains_both() {
    // 0 -> 4/1; 1 -> 2/3; 2 -> 2/4; 3 -> 3/4; 4 end. Each arm is
    // a synthetic loop exiting straight to the shared merge:
    // both loop merges chain into the one selection merge, which
    // has no direct arm blocks at all.
    let p = graph(&[
        Exit::Branch {
            taken: 4,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(1));
    assert!(merge.from_blocks.is_empty(), "{merge:?}");
    let mut loop_merges: Vec<usize> = structured.loops.iter().map(|lp| lp.merge).collect();
    loop_merges.sort_unstable();
    assert_eq!(merge.from_merges, loop_merges);
    for &loop_merge in &loop_merges {
        assert_eq!(
            structured.merge_block(loop_merge).next,
            Target::Merge(merge.node)
        );
    }
}

#[test]
fn a_selection_whose_arm_multi_exit_loop_joins_at_a_declared_merge_nests() {
    // 0 -> 8/1; 1 -> 2/7; 2 -> 3/6; 3 -> 6/4; 4 -> 3/5;
    // 5 -> 6; 6 -> 8; 7 -> 8; 8 end. The multi-exit loop in
    // block 1's arm has successors 6 (its join) and 5; block 2
    // also declares 6 as its selection merge, so the dispatch
    // uses a dispatch merge in front of 6, the join takes the
    // arm edge to 8, and block 1's selection merge stands in
    // front of 8 (#368 B2 through #349's dispatch merge).
    let p = graph(&[
        Exit::Branch {
            taken: 8,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::Jump(6),
        Exit::Jump(8),
        Exit::Jump(8),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x && merge.selection_header == Some(1))
        .expect("block 1's synthetic selection merge");
    let mut from_blocks = merge.from_blocks.clone();
    from_blocks.sort_unstable();
    assert_eq!(from_blocks, [6, 7]);
    assert!(merge.from_merges.is_empty(), "{merge:?}");
    assert!(
        structured
            .merges
            .iter()
            .any(|merge| merge.dispatch_x && merge.after == 6),
        "a dispatch merge in front of the declared join: {:?}",
        structured.merges
    );
}

#[test]
fn three_nested_selections_in_middle_last_block_order_chain() {
    // Round-1 permuted layout: block order H3 < H1 < H2, so the
    // ladder retry's first refused header is H1 and a plain
    // block-order allocation would allocate H3, then H1, then
    // H2 last -- a merge that must go between X3 and X1. The
    // retry allocates deepest-first instead (H3, H2, H1).
    //   0 -> 12/1 (P, entry to M); 1 -> 2/4 (LH multi-exit loop);
    //   2 -> 3 (body); 3 -> 1/5 (latch); 4 -> 5 (A, the loop's
    //   other successor, joining at H1); 5 -> 6/7 (H1);
    //   6 -> 8/9 (H2); 7 -> 12 (B1); 8 -> 10/11 (H3);
    //   9 -> 12 (B2); 10, 11 -> 12 (T1, T2); 12 end.
    let p = graph(&[
        Exit::Branch {
            taken: 12,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Jump(3),
        Exit::Branch {
            taken: 1,
            not_taken: 5,
        },
        Exit::Jump(5),
        Exit::Branch {
            taken: 6,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 9,
        },
        Exit::Jump(12),
        Exit::Branch {
            taken: 10,
            not_taken: 11,
        },
        Exit::Jump(12),
        Exit::Jump(12),
        Exit::Jump(12),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let node_of = |header: usize| {
        structured
            .merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (x1, x2, x3) = (node_of(5), node_of(6), node_of(8));
    assert_eq!(structured.merge_block(x3).next, Target::Merge(x2));
    assert_eq!(structured.merge_block(x2).next, Target::Merge(x1));
    assert_eq!(structured.merge_block(x1).next, Target::Block(12));
    assert_eq!(structured.merge_block(x1).from_merges, [x2]);
    assert_eq!(structured.merge_block(x2).from_merges, [x3]);
    assert_eq!(structured.merge_block(x3).from_blocks, [10, 11]);
    assert_eq!(structured.merge_block(x2).from_blocks, [9]);
    assert_eq!(structured.merge_block(x1).from_blocks, [7]);
    assert_eq!(structured.exit_parent.get(&(10, 12)), Some(&x1));
    assert_eq!(structured.exit_parent.get(&(9, 12)), Some(&x1));
}

#[test]
fn nested_selections_with_two_inner_arms_chain_innermost_first() {
    // Codex P1 shape (round 1): an outer selection whose first
    // arm contains a middle selection, both middle arms
    // containing inner selections, behind a multi-exit loop, all
    // sharing merge 14 (also reached from 0). Mixed allocation
    // order (outer, then inners, then middle) used to append the
    // middle merge after the outer one (`inners -> outer ->
    // middle -> M`), letting the outer's other arm reach the
    // middle merge without passing its header. Innermost-first
    // allocation within the merge group builds `inners ->
    // middle -> outer -> M`, and `chain_descends_from` refuses
    // any residual mixed-order claim by name.
    //   0 -> 14/1; 1 -> 3/2 (LH); 2 -> 1/4 (latch);
    //   3 -> 4 (break arm); 4 -> 5/8 (outer);
    //   5 -> 6/7 (middle); 6 -> 10/11 (inner 1);
    //   7 -> 12/13 (inner 2); 8 -> 9 -> 14; 10,11,12,13 -> 14.
    let p = graph(&[
        Exit::Branch {
            taken: 14,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 5,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 10,
            not_taken: 11,
        },
        Exit::Branch {
            taken: 12,
            not_taken: 13,
        },
        Exit::Jump(9),
        Exit::Jump(14),
        Exit::Jump(14),
        Exit::Jump(14),
        Exit::Jump(14),
        Exit::Jump(14),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let node_of = |header: usize| {
        structured
            .merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (outer, middle, inner1, inner2) = (node_of(4), node_of(5), node_of(6), node_of(7));
    assert_eq!(structured.merge_block(inner1).next, Target::Merge(middle));
    assert_eq!(structured.merge_block(inner2).next, Target::Merge(middle));
    assert_eq!(structured.merge_block(middle).next, Target::Merge(outer));
    assert_eq!(structured.merge_block(outer).next, Target::Block(14));
    assert_eq!(structured.merge_block(middle).from_merges, [inner1, inner2]);
    assert_eq!(structured.merge_block(outer).from_merges, [middle]);
    assert!(structured.merge_block(middle).from_blocks.is_empty());
    assert_eq!(structured.merge_block(inner1).from_blocks, [10, 11]);
    assert_eq!(structured.merge_block(inner2).from_blocks, [12, 13]);
    assert_eq!(structured.merge_block(outer).from_blocks, [9]);
    assert_eq!(structured.exit_parent.get(&(10, 14)), Some(&outer));
    assert_eq!(structured.exit_parent.get(&(12, 14)), Some(&outer));
}

#[test]
fn a_synthetic_selection_merge_inside_a_ladder_loop_is_ordered() {
    // 0 -> 10/1; 1 -> 2/5 (the loop header, also a selection);
    // 2 -> 3; 3 -> 7/4 (a selection inside the loop merging at
    // 5, which 1 also reaches directly); 4 -> 5; 5 -> 6;
    // 6 -> 1/8; 7 -> 5; 8 -> 9/10; 9 -> 10; 10 end. The top-level
    // ladder for 8 steps through the whole loop, so a synthetic
    // selection merge for 3 is emitted inside loop_nodes[0] and
    // skipped in order_nodes (#370).
    let p = graph(&[
        Exit::Branch {
            taken: 10,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Jump(3),
        Exit::Branch {
            taken: 7,
            not_taken: 4,
        },
        Exit::Jump(5),
        Exit::Jump(6),
        Exit::Branch {
            taken: 1,
            not_taken: 8,
        },
        Exit::Jump(5),
        Exit::Branch {
            taken: 9,
            not_taken: 10,
        },
        Exit::Jump(10),
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(3));
    assert_eq!(merge.after, 5);
    assert!(
        !structured.nodes.contains(&Node::Merge(merge.node)),
        "skipped in top-level order_nodes"
    );
    assert_eq!(structured.loop_nodes[0].last(), Some(&Node::Block(8)));
    let position = |node: Node| {
        structured.loop_nodes[0]
            .iter()
            .position(|&n| n == node)
            .expect("a node in loop_nodes")
    };
    assert!(position(Node::Block(4)) < position(Node::Merge(merge.node)));
    assert!(position(Node::Block(7)) < position(Node::Merge(merge.node)));
    assert!(position(Node::Merge(merge.node)) < position(Node::Block(5)));
}

#[test]
fn a_synthetic_selection_with_arm_ladder_containing_ordinary_loop_is_planned() {
    // 0 -> 11/1; 1 -> 2/3; 2 -> 1/4; 3 -> 4 (multi-exit synthetic
    // loop joining at 4); 4 -> 5/11 (H: selection_x merging at 11);
    // 5 -> 12/10; 12 -> 6/10 (ladder entered at 5 wholly inside
    // H's selection_region, stepping through ordinary loop 6..=8
    // with merge 9 and exiting to 10 in selection_region); 6 -> 7;
    // 7 -> 8; 8 -> 6/9; 9 -> 10; 10 -> 11; 11 end.
    let p = graph(&[
        Exit::Branch {
            taken: 11,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 5,
            not_taken: 11,
        },
        Exit::Branch {
            taken: 12,
            not_taken: 10,
        },
        Exit::Jump(7),
        Exit::Jump(8),
        Exit::Branch {
            taken: 6,
            not_taken: 9,
        },
        Exit::Jump(10),
        Exit::Jump(11),
        Exit::End,
        Exit::Branch {
            taken: 6,
            not_taken: 10,
        },
    ]);
    let structured = plan(&p).expect("structured");
    let sel = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(4))
        .expect("selection_x at 4");
    assert_eq!(sel.after, 11);
    assert_eq!(structured.ladders.len(), 1);
    let ladder = &structured.ladders[0];
    assert_eq!(ladder.entry, 5);
    assert_eq!(ladder.exits, [Target::Block(10)]);
    assert!(
        ladder
            .steps
            .iter()
            .any(|step| matches!(step, LadderStep::Loop(_))),
        "expected LadderStep::Loop inside arm ladder: {:?}",
        ladder.steps
    );
}

#[test]
fn arm_ladder_retargeted_to_selection_x_and_kept_refusals_in_cfg() {
    // Direct unit coverage for #434:
    // (a) `build_region` retargets ladder exits matching `plan.retarget`
    // to `Target::Merge(x)`, and `exempt` + Term 5 accept an arm ladder
    // exiting to `Target::Merge(merge.node)` when `!merge.to_return`.
    // (b) Kept `"selection merge is a ladder step"` refusals:
    //     - `in_ladder[merge.after]` (`merge.after < n`)
    //     - `to_return` `from_blocks` inside an arm ladder
    let p_retarget = graph(&[
        Exit::Branch {
            taken: 7,
            not_taken: 1,
        }, // 0 -> M (7) / 1
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        }, // 1 (H) -> arm (2) / P (3)
        Exit::Jump(7), // 2 -> M (7)
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        }, // 3 (P) -> S (4) / H2 (5)
        Exit::Jump(7), // 4 (S) -> M (7)
        Exit::Branch {
            taken: 4,
            not_taken: 6,
        }, // 5 (H2) -> S (4) / A (6)
        Exit::Jump(7), // 6 (A) -> M (7)
        Exit::End,     // 7 (M)
    ]);
    let n = p_retarget.blocks.len();
    let blocks = &p_retarget.blocks;
    let _pdom = post_dominators(blocks).expect("pdom");
    let order = ir::reverse_postorder(blocks);
    let mut idx = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        idx[b] = i;
    }
    let idom = ir::idoms(blocks, &order, &idx);
    let mut fake_plan = Plan {
        loop_dispatch_in_selection: false,
        nodes: Vec::new(),
        loops: Vec::new(),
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
        enclosing: vec![Vec::new(); n],
        exit: HashMap::new(),
        exit_parent: HashMap::new(),
        merges: Vec::new(),
        retarget: HashMap::new(),
        idom: idom.clone(),
    };
    let x_node = fake_plan.label_count();
    fake_plan.merges.push(MergeBlock {
        which: usize::MAX,
        node: x_node,
        after: 7,
        next: Target::Block(7),
        from_blocks: vec![2, 4, 6],
        from_merges: Vec::new(),
        successors: Vec::new(),
        edges: Vec::new(),
        join: Some(7),
        dispatch_targets: Vec::new(),
        dispatch_merge: None,
        dispatch_x: false,
        to_return: false,
        to_unreachable: false,
        from_dispatch: false,
        carried: Vec::new(),
        selection_x: true,
        selection_header: Some(1),
        selection_region: vec![2, 3, 4, 5, 6],
    });
    fake_plan.selection[0] = Some(7);
    fake_plan.selection[1] = Some(x_node);
    fake_plan.retarget.insert((2, 7), x_node);
    fake_plan.retarget.insert((4, 7), x_node);
    fake_plan.retarget.insert((6, 7), x_node);
    // Directly construct the retargeted ladder and verify `check_selection_merges`
    // accepts `Target::Merge(x_node)` via `exempt` + narrowed Term 5, and
    // refuses `to_return`, `in_ladder[after]`, and outside-loop crossing by name.
    fake_plan.ladder_at[3] = Some(0);
    fake_plan.in_ladder[4] = Some(0);
    fake_plan.in_ladder[5] = Some(0);
    fake_plan.in_ladder[6] = Some(0);
    fake_plan.ladders.push(Ladder {
        entry: 3,
        steps: vec![
            LadderStep::Block(5),
            LadderStep::Block(4),
            LadderStep::Block(6),
        ],
        exits: vec![Target::Merge(x_node)],
        blocks: vec![false, false, false, true, true, true, true, false],
    });
    check_selection_merges(&fake_plan, blocks)
        .expect("arm ladder exiting to Target::Merge(selection_x) is exempt");

    // 0-exit arm ladder inside `selection_region` with no `from_blocks`
    // in the ladder is exempt.
    fake_plan.merges[0].from_blocks = vec![2];
    fake_plan.ladders[0].exits = Vec::new();
    check_selection_merges(&fake_plan, blocks)
        .expect("0-exit arm ladder inside selection_region is exempt");
    fake_plan.merges[0].from_blocks = vec![2, 4, 6];
    fake_plan.ladders[0].exits = vec![Target::Merge(x_node)];

    // Kept refusal 1: `to_return` `from_blocks` inside a ladder (Term 5).
    fake_plan.merges[0].to_return = true;
    let err = check_selection_merges(&fake_plan, blocks).expect_err("to_return must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is a ladder step",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );
    fake_plan.merges[0].to_return = false;

    // Kept refusal 2: `merge.after` in `in_ladder` (Term 3).
    fake_plan.in_ladder[7] = Some(0);
    let err = check_selection_merges(&fake_plan, blocks).expect_err("in_ladder[after] must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is a ladder step",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );
    fake_plan.in_ladder[7] = None;

    // Kept refusal 3: `LadderStep::Loop(c)` whose body contains `selection_x`
    // escaping `lp_c.body` (Term 6b).
    fake_plan.loops.push(Loop {
        header: 1,
        latches: vec![6],
        merge: 7,
        after: 7,
        successors: vec![7],
        synthetic: false,
        continue_node: n,
        body: vec![false, true, true, true, true, true, true, false],
    });
    fake_plan.ladders[0].steps.push(LadderStep::Loop(0));
    fake_plan.ladders[0].blocks = vec![true, true, true, true, true, true, true, false];
    let err = check_selection_merges(&fake_plan, blocks)
        .expect_err("selection_x escaping LadderStep::Loop must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is a ladder step",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // Kept refusal 4: `Term 6c` — non-exempt ladder outside `selection_region`
    // with `LadderStep::Loop(c)` overlapping `selection_region`.
    fake_plan.loops[0].body = vec![false, false, true, true, true, true, true, false];
    fake_plan.loops[0].header = 2;
    fake_plan.ladders[0].entry = 0;
    fake_plan.ladders[0].blocks = vec![true, false, true, true, true, true, true, false];
    let err = check_selection_merges(&fake_plan, blocks)
        .expect_err("outside LadderStep::Loop overlapping selection_region must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is a ladder step",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // Kept refusal 5: `in_step(header)` (Term 2).
    fake_plan.ladders[0].steps = vec![LadderStep::Block(1)];
    fake_plan.in_ladder[1] = Some(0);
    let err = check_selection_merges(&fake_plan, blocks).expect_err("in_step(header) must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is a ladder step",
                ..
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn a_selection_whose_merge_is_the_virtual_exit_gets_a_returning_merge() {
    // #369: 0 -> 4/1; 1 -> 6/2; 2 -> 5/3; 3 -> 2; 4 -> 5; 5, 6 end.
    // Block 0's arms never reconverge at a real block (their
    // common post-dominator is the virtual exit 7): one arm
    // branches (at 1, whose other successor is its merge 2) to a
    // one-successor synthetic loop exiting to the shared end 5
    // or to its own end 6, the other arm jumps straight to 5, so
    // no ladder structures 0 (every ladder would step through
    // the synthetic loop). The shared region end block 5 branches
    // to a synthetic selection merge in front of the virtual
    // exit, which returns; the own end 6 keeps its own return.
    let p = graph(&[
        Exit::Branch {
            taken: 4,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 3,
        },
        Exit::Jump(2),
        Exit::Jump(5),
        Exit::End,
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(merge.to_return);
    assert_eq!(merge.selection_header, Some(0));
    assert_eq!(merge.after, 7, "the virtual exit is not a block");
    assert_eq!(merge.join, None);
    // Only the shared end 5 branches to it: the own end 6 sits in
    // block 1's arm, whose merge is block 2, so it keeps its own
    // return (an outer selection's merge is no structured exit
    // from block 1's selection).
    assert_eq!(merge.from_blocks, [5]);
    assert_eq!(merge.selection_region, [1, 2, 3, 4, 5, 6]);
    assert_eq!(structured.selection[0], Some(merge.node));
    assert_eq!(structured.selection[1], Some(2), "block 1's plain merge");
    assert_eq!(structured.return_merge(5), Some(merge.node));
    assert_eq!(structured.return_merge(6), None);
    assert_eq!(structured.return_merge(4), None);
    assert_eq!(structured.return_merge(0), None);
    assert!(structured.ladders.is_empty(), "{:?}", structured.ladders);
    assert_eq!(structured.loops[0].successors, [5], "the loop in the arm");
    assert!(structured.loops[0].synthetic, "its exit 5 is shared");
    let position = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&n| n == node)
            .expect("an emitted node")
    };
    assert!(position(Node::Block(5)) < position(Node::Merge(merge.node)));
}

#[test]
fn a_virtual_exit_merge_whose_ends_are_dispatch_arms_is_refused() {
    // #369 shape with the direct edge kept: 0 -> 3/1; 1 -> 2/4;
    // 2 -> 1/3; 3, 4 end. Block 0's arms never reconverge, but
    // both region end blocks are arms of the multi-exit loop's
    // dispatch (successors 3 reached also directly from 0, and
    // 4), so neither may branch to a returning merge for block
    // 0 - an outer selection's merge is no structured exit from
    // the dispatch - and no end block is left to branch to it:
    // refused by name.
    let p = graph(&[
        Exit::Branch {
            taken: 3,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::End,
        Exit::End,
    ]);
    assert_eq!(refusal(&p), "selection merge does not nest");
}

#[test]
fn a_virtual_exit_merge_never_retargets_a_dispatch_arm() {
    // 0 -> 4/1; 1 -> 5/2; 2 -> 9/3; 3 -> 2; 4 -> 6; 6 -> 7/8;
    // 7 -> 6/10; 5, 8, 9, 10 end. Block 0's arms never reconverge:
    // one arm reaches the shared end 9 through its loop (block
    // 1's plain merge is 2), the other arm is a multi-exit loop
    // dispatching to ends 8 and 10. Block 0 gets a returning
    // merge, and only the shared end 9 branches to it: the
    // dispatch arms 8 and 10 (and the own end 5 in block 1's arm)
    // keep their own returns, never retargeted.
    let p = graph(&[
        Exit::Branch {
            taken: 4,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 9,
            not_taken: 3,
        },
        Exit::Jump(2),
        Exit::Jump(6),
        Exit::End,
        Exit::Branch {
            taken: 7,
            not_taken: 8,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 10,
        },
        Exit::End,
        Exit::End,
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    let merge = structured
        .merges
        .iter()
        .find(|merge| merge.selection_x && merge.to_return)
        .expect("a returning synthetic selection merge");
    assert_eq!(merge.from_blocks, [9], "only the shared end branches to it");
    assert_eq!(structured.return_merge(9), Some(merge.node));
    assert_eq!(
        structured.return_merge(8),
        None,
        "dispatch arm keeps its return"
    );
    assert_eq!(
        structured.return_merge(10),
        None,
        "dispatch arm keeps its return"
    );
    assert_eq!(
        structured.return_merge(5),
        None,
        "block 1's arm keeps its return"
    );
}

#[test]
fn a_virtual_exit_selection_with_synthetic_loop_and_shared_end_ladders() {
    // 0 -> 1/4; 1 -> 2/3; 2 -> 1; 4 -> 3/5; 3, 5 end. Block 0
    // dominates both the single-exit synthetic loop at 1 (after=3)
    // and block 4 -> {3, 5}, so Tier 2 structures block 0 as a
    // 0-exit ladder stepping through `LadderStep::Loop(0)`, 4, 3,
    // and 5 (#435 S2).
    let p = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Jump(1),
        Exit::End,
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    assert!(structured.loops[0].synthetic);
    assert!(
        !structured.merges.iter().any(|m| m.selection_x),
        "no selection_x needed: {:?}",
        structured.merges
    );
    assert_eq!(structured.ladders.len(), 1);
    assert_eq!(structured.ladders[0].entry, 0);
    assert!(structured.ladders[0].exits.is_empty());
    assert_eq!(
        structured.ladders[0].steps,
        [
            LadderStep::Loop(0),
            LadderStep::Block(4),
            LadderStep::Block(3),
            LadderStep::Block(5),
        ]
    );
}

#[test]
fn extended_shared_merge_ladders_s1_to_s4_and_kept_s5_refusals() {
    // S1: non-dominated 1-exit ladder behind a multi-exit loop.
    // 0 -> {9(M), 1(LH)}; 1 -> {2, 3(E1)}; 2 -> {1, 4(E2)};
    // 3 -> 5(P); 4 -> 5(P); 5(P) -> {7(S), 6(H)};
    // 6(H) -> {7(S), 8(A)}; 7 -> 9; 8 -> 9; 9 end.
    let s1 = graph(&[
        Exit::Branch {
            taken: 9,
            not_taken: 1,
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
            taken: 7,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 8,
        },
        Exit::Jump(9),
        Exit::Jump(9),
        Exit::End,
    ]);
    let s1_plan = plan(&s1).expect("S1 must plan");
    assert_eq!(s1_plan.ladders.len(), 1);
    assert_eq!(s1_plan.ladders[0].entry, 5);
    assert_eq!(s1_plan.ladders[0].exits, [Target::Block(9)]);

    // S3: split loop header starting a short-circuit DAG.
    // 0 -> 1(L_hdr); 1 -> {3(S), 2(H)}; 2 -> {3(S), 4(A)};
    // 3 -> 5(M); 4 -> 5(M); 5 -> {1, 6}; 6 end.
    let s3 = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(5),
        Exit::Jump(5),
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::End,
    ]);
    let s3_plan = plan(&s3).expect("S3 must plan");
    assert_eq!(s3_plan.ladders.len(), 1);
    assert_eq!(s3_plan.ladders[0].entry, 1);
    assert!(s3_plan.header_body[1].is_some());
    assert_eq!(s3_plan.ladders[0].exits, [Target::Block(5)]);

    // S4: early-return continuing-join frontier (non-dominated).
    // 0 -> {8(M), 1(LH)}; 1 -> {2, 3(E1)}; 2 -> {1, 4(E2)};
    // 3 -> 5(P); 4 -> 5(P); 5(P) -> {6(S1), 7(H)};
    // 7(H) -> {9(S2), 10(EarlyRet)}; 6 -> 8; 9 -> 8; 8, 10 end.
    let s4 = graph(&[
        Exit::Branch {
            taken: 8,
            not_taken: 1,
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
        Exit::Jump(8),
        Exit::Branch {
            taken: 9,
            not_taken: 10,
        },
        Exit::End,
        Exit::Jump(8),
        Exit::End,
    ]);
    let s4_plan = plan(&s4).expect("S4 must plan");
    assert_eq!(s4_plan.ladders.len(), 1);
    assert_eq!(s4_plan.ladders[0].entry, 5);
    assert_eq!(s4_plan.ladders[0].exits, [Target::Block(8)]);

    // S5a: multi-exit synthetic loop inside a shared-arm DAG plans via Tier 3.
    // 0(P) -> {1(H), 5(S)}; 1(H) -> {2(LH), 5(S)};
    // 2(LH) -> {6(M), 3(body)}; 3(body) -> {2(LH), 4(E1)};
    // 4(E1) -> 6(M); 5(S) -> 6(M); 6 end.
    let s5 = graph(&[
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
    let s5_plan = plan(&s5).expect("S5 must plan");
    assert_eq!(s5_plan.ladders.len(), 1);
    assert!(s5_plan.ladders[0].steps.contains(&LadderStep::Loop(0)));
    assert_eq!(s5_plan.ladders[0].exits, [Target::Block(6)]);
    assert!(matches!(
        s5_plan.loop_nodes[0].last(),
        Some(&Node::Merge(x)) if s5_plan.merge_block(x).dispatch_x
    ));
}

#[test]
fn a_loop_header_whose_arms_meet_only_at_the_virtual_exit_uses_a_ladder() {
    // 0 -> 1; 1 -> 2/5 (loop header); 2 -> 6/3; 3 -> 4/7; 4 -> 1 (latch);
    // 5 -> 4; 6, 7 end. Multi-exit loop whose header's arms only meet at
    // the virtual exit: deferred and lowered as a split loop-header ladder.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 7,
        },
        Exit::Jump(1),
        Exit::Jump(4),
        Exit::End,
        Exit::End,
    ]);
    let structured = plan(&p).expect("multi-exit deferred header");
    assert!(structured.header_body[1].is_some(), "{structured:?}");
    assert!(structured.ladder_at[1].is_some(), "{structured:?}");
    assert_eq!(structured.selection[1], None);
}

#[test]
fn a_loop_header_whose_arms_never_reconverge_uses_a_ladder() {
    // 0 -> 1; 1 -> 5/2 (loop header, also a selection); 2 -> 3;
    // 3 -> 1/6 (latch or own end); 5 -> 4/3; 4, 6 end.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 5,
            not_taken: 2,
        },
        Exit::Jump(3),
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::End,
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::End,
    ]);
    let structured = plan(&p).expect("non-reconverging multi-exit deferred header");
    assert!(structured.header_body[1].is_some(), "{structured:?}");
    assert!(structured.ladder_at[1].is_some(), "{structured:?}");
    assert_eq!(structured.selection[1], None);
}

#[test]
fn allocate_refuses_a_virtual_exit_merge_for_a_header_inside_a_loop() {
    // The allocator's own guard (#369): a header inside a loop
    // whose arms meet only at the virtual exit gets no returning
    // merge. Graph shapes inside a loop are retargeted to the
    // loop's merge first, so this shapes the allocator directly
    // with a fabricated plan whose enclosing list puts block 0 in
    // a loop it does not head.
    let program = graph(&[
        Exit::Branch {
            taken: 3,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::End,
        Exit::End,
    ]);
    let blocks = &program.blocks;
    let n = blocks.len();
    let pdom = post_dominators(blocks).expect("post-dominators");
    let order = ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &block) in order.iter().enumerate() {
        index[block] = i;
    }
    let idom = ir::idoms(blocks, &order, &index);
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
    let mut plan = Plan {
        loop_dispatch_in_selection: false,
        nodes: Vec::new(),
        loops: vec![Loop {
            header: 1,
            latches: vec![2],
            merge: 3,
            after: 3,
            successors: vec![3, 4],
            synthetic: true,
            continue_node: n,
            body: vec![true, true, true, false, false],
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
        enclosing: vec![vec![0], vec![0], vec![0], vec![], vec![]],
        exit: HashMap::new(),
        exit_parent: HashMap::new(),
        merges: Vec::new(),
        retarget: HashMap::new(),
        idom: Vec::new(),
    };
    match allocate_selection_merge(&mut plan, blocks, &pdom, &dominates, 0) {
        Err(crate::ShaderError::Unsupported {
            what: "selection merge does not nest",
            ..
        }) => {}
        other => panic!("expected the nest refusal, got {other:?}"),
    }
    assert!(plan.merges.is_empty(), "nothing was allocated");
}

#[test]
fn in_loop_all_exit_selection_with_inner_multi_exit_loop_plans() {
    // Issue #81 acceptance test 1:
    // Outer synthetic multi-exit loop L (header = 1, latches = [3, 7],
    // successors = [8, 9], join = 10).
    // Selection header 2 inside L.body branches to 4 and 3:
    // - 3 exits to Continue(L) (1) or Merge(L) (8)
    // - 4 enters inner multi-exit loop 5..6 (exits 11, 12 -> join 7 inside L.body),
    //   and 7 exits to Continue(L) (1) or Merge(L) (9).
    let p = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: outer loop header L
            taken: 2,
            not_taken: 8,
        },
        Exit::Branch {
            // 2: selection header H inside L.body
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            // 3: arm A -> Continue(L) or Merge(L)
            taken: 1,
            not_taken: 8,
        },
        Exit::Jump(5), // 4: arm B -> inner loop header
        Exit::Branch {
            // 5: inner multi-exit loop header
            taken: 6,
            not_taken: 11,
        },
        Exit::Branch {
            // 6: inner multi-exit loop latch
            taken: 5,
            not_taken: 12,
        },
        Exit::Branch {
            // 7: inner loop join (still in L.body) -> Continue(L) or Merge(L)
            taken: 1,
            not_taken: 9,
        },
        Exit::Jump(10), // 8: outer exit 1
        Exit::Jump(10), // 9: outer exit 2
        Exit::End,      // 10: outer join
        Exit::Jump(7),  // 11: inner exit 1
        Exit::Jump(7),  // 12: inner exit 2
    ]);
    let n = p.blocks.len();
    let structured = plan(&p).expect("in-loop all-exit selection must plan");
    let merge = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(2))
        .expect("selection header 2 gets a synthetic merge");
    assert!(merge.to_unreachable, "expected to_unreachable: {merge:?}");
    assert!(!merge.to_return);
    assert_eq!(merge.after, n);
    assert_eq!(merge.join, None);
    assert!(merge.from_blocks.is_empty());
    assert!(merge.from_merges.is_empty());
    assert_eq!(structured.selection[2], Some(merge.node));
    let outer = structured.loops.iter().find(|lp| lp.header == 1).expect("outer loop");
    assert!(outer.synthetic);
    let pos = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&x| x == node)
            .unwrap_or_else(|| panic!("node {node:?} missing from {:?}", structured.nodes))
    };
    let h_pos = pos(Node::Block(2));
    let m_pos = pos(Node::Merge(merge.node));
    assert!(h_pos < m_pos, "header precedes unreachable merge");
    for &b in &merge.selection_region {
        let b_pos = pos(Node::Block(b));
        assert!(
            h_pos < b_pos && b_pos < m_pos,
            "region block {b} should lie between header and merge"
        );
    }
    assert!(
        m_pos < pos(Node::Continue(0)),
        "unreachable merge precedes outer continue"
    );
    assert!(
        m_pos < pos(Node::Merge(outer.merge)),
        "unreachable merge precedes outer merge"
    );
}

#[test]
fn in_loop_all_exit_selection_in_ordinary_loop_plans() {
    // Issue #81 acceptance test 2:
    // Ordinary single-exit outer loop L (header = 1, single exit = 5).
    // Selection header 2 inside L.body:
    //   arm 3 -> Continue(L) (1)
    //   arm 4 -> Continue(L) (1) or Merge(L) (5)
    let p = graph(&[
        Exit::Jump(1), // 0
        Exit::Branch {
            // 1: ordinary outer loop header
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            // 2: selection header H
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(1), // 3: continue L
        Exit::Branch {
            // 4: continue L or break L (stays inside L.body)
            taken: 1,
            not_taken: 5,
        },
        Exit::End, // 5: outer merge (single exit)
    ]);
    let structured = plan(&p).expect("ordinary-loop all-exit selection must plan");
    let outer = &structured.loops[0];
    assert!(!outer.synthetic, "outer loop must stay ordinary");
    assert_eq!(outer.merge, 5);
}

#[test]
fn in_loop_all_exit_selection_in_ordinary_loop_allocates_unreachable_merge() {
    // Ordinary single-exit outer loop L (header = 1, single exit = 9)
    // where selection header 2 has an inner multi-exit loop in arm 3
    // and arm 8 continues L. Both arms leave L.body; H gets a
    // `to_unreachable` synthetic merge.
    let p = graph(&[
        Exit::Jump(1), // 0
        Exit::Branch {
            // 1: ordinary outer loop header
            taken: 2,
            not_taken: 9,
        },
        Exit::Branch {
            // 2: selection header H
            taken: 3,
            not_taken: 8,
        },
        Exit::Branch {
            // 3: inner multi-exit loop header
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            // 4: inner multi-exit loop latch
            taken: 3,
            not_taken: 6,
        },
        Exit::Jump(7), // 5: inner exit 1
        Exit::Jump(7), // 6: inner exit 2
        Exit::Branch {
            // 7: inner join in L.body -> Continue(L) or Merge(L)
            taken: 1,
            not_taken: 9,
        },
        Exit::Jump(1), // 8: arm B -> Continue(L)
        Exit::End,     // 9: ordinary outer loop merge
    ]);
    let n = p.blocks.len();
    let structured = plan(&p).expect("ordinary-loop all-exit selection must plan");
    let outer = &structured.loops[0];
    assert!(!outer.synthetic, "outer loop stays ordinary");
    assert_eq!(outer.merge, 9);
    let merge = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(2))
        .expect("selection header 2 gets a synthetic merge");
    assert!(merge.to_unreachable);
    assert_eq!(merge.after, n);
    let pos = |node: Node| structured.nodes.iter().position(|&x| x == node).unwrap();
    assert!(pos(Node::Block(2)) < pos(Node::Merge(merge.node)));
    assert!(pos(Node::Merge(merge.node)) < pos(Node::Continue(0)));
    assert!(pos(Node::Merge(merge.node)) < pos(Node::Block(9)));
}

#[test]
fn nested_all_exit_selections_inside_loop_plan() {
    // Issue #81 acceptance test 3:
    // Outer synthetic multi-exit loop L (header = 1, successors = [11, 12], join = 13).
    // H_outer (2) -> H_inner (3), arm_c (10 -> Continue(L) or Merge(L)).
    // H_inner (3) -> arm_b (4 -> Continue(L)), arm_a (5 -> inner multi-exit loop 6..7
    //   exiting to 8, 9 -> join 14 inside L.body -> Continue(L) or Merge(L)).
    let p = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: outer loop header L
            taken: 2,
            not_taken: 11,
        },
        Exit::Branch {
            // 2: H_outer
            taken: 3,
            not_taken: 10,
        },
        Exit::Branch {
            // 3: H_inner
            taken: 4,
            not_taken: 5,
        },
        Exit::Jump(1), // 4: arm_b -> Continue(L)
        Exit::Jump(6), // 5: arm_a -> inner multi-exit loop
        Exit::Branch {
            // 6: inner loop header
            taken: 7,
            not_taken: 8,
        },
        Exit::Branch {
            // 7: inner loop latch
            taken: 6,
            not_taken: 9,
        },
        Exit::Jump(14), // 8: inner exit 1
        Exit::Jump(14), // 9: inner exit 2
        Exit::Branch {
            // 10: arm_c -> Continue(L) or Merge(L)
            taken: 1,
            not_taken: 11,
        },
        Exit::Jump(13), // 11: outer exit 1
        Exit::Jump(13), // 12: outer exit 2
        Exit::End,      // 13: outer join
        Exit::Branch {
            // 14: inner join inside L.body -> Continue(L) or Merge(L)
            taken: 1,
            not_taken: 12,
        },
    ]);
    let structured = plan(&p).expect("nested all-exit selections must plan");
    let m_outer = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(2))
        .expect("H_outer gets to_unreachable merge");
    let m_inner = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(3))
        .expect("H_inner gets to_unreachable merge");
    assert!(m_outer.to_unreachable && m_inner.to_unreachable);
    let outer = structured.loops.iter().find(|lp| lp.header == 1).unwrap();
    let pos = |node: Node| structured.nodes.iter().position(|&x| x == node).unwrap();
    assert!(pos(Node::Block(2)) < pos(Node::Block(3)));
    assert!(pos(Node::Block(3)) < pos(Node::Merge(m_inner.node)));
    assert!(pos(Node::Merge(m_inner.node)) < pos(Node::Merge(m_outer.node)));
    assert!(pos(Node::Merge(m_outer.node)) < pos(Node::Continue(0)));
    assert!(pos(Node::Merge(m_outer.node)) < pos(Node::Merge(outer.merge)));
}

#[test]
fn in_loop_all_exit_selection_refuses_shared_arm_and_escaping_inner_loop() {
    // Issue #81 acceptance test 4 (negative):
    // (a) Shared arm: block 1 branches to H (2) and to arm_a (3) directly,
    //     so arm_a is entered from outside H.
    let shared = graph(&[
        Exit::Jump(1), // 0
        Exit::Branch {
            // 1: outer loop header
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            // 2: H inside L
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            // 3: shared arm (inner loop header)
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            // 4: continue L or break L (so pdom(3, 5) == 7, outside L.body)
            taken: 1,
            not_taken: 7,
        },
        Exit::Branch {
            // 5: arm_b (inner loop header)
            taken: 5,
            not_taken: 6,
        },
        Exit::Branch {
            // 6: continue L or break L (stays in L.body)
            taken: 1,
            not_taken: 7,
        },
        Exit::End, // 7: outer merge
    ]);
    let blocks = &shared.blocks;
    let n = blocks.len();
    let pdom = post_dominators(blocks).expect("pdom");
    let order = ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = ir::idoms(blocks, &order, &index);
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
    let loops::DiscoveredLoops {
        loops,
        enclosing,
        back,
        cross_back,
        exit,
        exit_parent,
        merges,
    } = loops::discover_loops(blocks, false, &index, &dominates).expect("loops");
    let mut shared_plan = Plan {
        loop_dispatch_in_selection: false,
        nodes: Vec::new(),
        loops,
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
        back,
        cross_back,
        enclosing,
        exit,
        exit_parent,
        merges,
        retarget: HashMap::new(),
        idom: idom.clone(),
    };
    let err = allocate_selection_merge(&mut shared_plan, blocks, &pdom, &dominates, 2)
        .expect_err("shared arm must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is shared",
                ..
            }
        ),
        "unexpected error for shared arm: {err:?}"
    );

    // (b) Escaping inner loop: H (2) inside outer loop L (1) enters inner
    //     loop (3..4) that exits directly to 7 (outside L.body) while 5
    //     continues L.
    let escaping = graph(&[
        Exit::Jump(1), // 0
        Exit::Branch {
            // 1: outer loop header L
            taken: 2,
            not_taken: 7,
        },
        Exit::Branch {
            // 2: H inside L
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            // 3: inner loop header (exits straight to 7 outside L.body)
            taken: 4,
            not_taken: 7,
        },
        Exit::Jump(3), // 4: inner loop latch
        Exit::Branch {
            // 5: arm_b
            taken: 5,
            not_taken: 6,
        },
        Exit::Jump(1), // 6: continue L
        Exit::End,     // 7: outer merge
    ]);
    let blocks = &escaping.blocks;
    let n = blocks.len();
    let pdom = post_dominators(blocks).expect("pdom");
    let order = ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = ir::idoms(blocks, &order, &index);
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
    let loops::DiscoveredLoops {
        loops,
        enclosing,
        back,
        cross_back,
        exit,
        exit_parent,
        merges,
    } = loops::discover_loops(blocks, false, &index, &dominates).expect("loops");
    let mut esc_plan = Plan {
        loop_dispatch_in_selection: false,
        nodes: Vec::new(),
        loops,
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
        back,
        cross_back,
        enclosing,
        exit,
        exit_parent,
        merges,
        retarget: HashMap::new(),
        idom: idom.clone(),
    };
    let err = allocate_selection_merge(&mut esc_plan, blocks, &pdom, &dominates, 2)
        .expect_err("escaping inner loop must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge does not nest",
                ..
            }
        ),
        "unexpected error for escaping inner loop: {err:?}"
    );
}

#[test]
fn outer_selection_x_contains_in_loop_unreachable_multi_exit_loop() {
    // Issue #88 acceptance test 1:
    // Guard chain b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, b3 with a
    // synthetic selection_x in front of exit, whose b3 body contains a
    // synthetic multi-exit L_outer (header 4) with an in-loop all-exit
    // multi-exit L_inner (header 5) marked to_unreachable by #82.
    let p = graph(&[
        Exit::Branch {
            // 0 (b0) -> exit (13) or b1 (1)
            taken: 13,
            not_taken: 1,
        },
        Exit::Branch {
            // 1 (b1) -> exit (13) or b2 (2)
            taken: 13,
            not_taken: 2,
        },
        Exit::Branch {
            // 2 (b2) -> exit (13) or b3 (3)
            taken: 13,
            not_taken: 3,
        },
        Exit::Jump(4), // 3 (b3) -> L_outer header (4)
        Exit::Branch {
            // 4 (OH): L_outer header -> E0 (9) or IH (5)
            taken: 9,
            not_taken: 5,
        },
        Exit::Branch {
            // 5 (IH): L_inner header -> IL (6) or ArmB (7)
            taken: 6,
            not_taken: 7,
        },
        Exit::Branch {
            // 6 (IL): L_inner latch -> IH (5) or ArmA (8)
            taken: 5,
            not_taken: 8,
        },
        Exit::Branch {
            // 7 (ArmB): -> E2 (11) or Continue(L_outer) (4)
            taken: 11,
            not_taken: 4,
        },
        Exit::Branch {
            // 8 (ArmA): -> E1 (10) or Continue(L_outer) (4)
            taken: 10,
            not_taken: 4,
        },
        Exit::Jump(12), // 9 (E0) -> J (12)
        Exit::Jump(12), // 10 (E1) -> J (12)
        Exit::Jump(12), // 11 (E2) -> J (12)
        Exit::Jump(13), // 12 (J) -> exit (13)
        Exit::End,      // 13 (exit)
    ]);
    let structured = plan(&p).expect("outer selection_x containing #82 loop must plan");
    let sel_x = structured
        .merges
        .iter()
        .find(|m| {
            m.selection_x
                && m.selection_header == Some(2)
                && !m.to_return
                && !m.to_unreachable
        })
        .expect("b2 gets a non-to_return, non-to_unreachable selection_x merge");
    assert_eq!(sel_x.after, 13);
    let inner_dispatch = structured
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("L_inner gets a to_unreachable dispatch_x merge");
    assert!(!inner_dispatch.to_return);
    assert_eq!(inner_dispatch.join, None);
    let outer_loop = structured
        .loops
        .iter()
        .find(|lp| lp.header == 4)
        .expect("L_outer");
    assert!(outer_loop.synthetic);
    let pos = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&x| x == node)
            .unwrap_or_else(|| panic!("node {node:?} missing from {:?}", structured.nodes))
    };
    assert!(pos(Node::Merge(inner_dispatch.node)) < pos(Node::Merge(outer_loop.merge)));
    assert!(pos(Node::Merge(outer_loop.merge)) < pos(Node::Merge(sel_x.node)));
    assert!(pos(Node::Merge(sel_x.node)) < pos(Node::Block(13)));
}

#[test]
fn outer_selection_x_refuses_to_return_and_same_outer_unreachable_loops() {
    // Issue #88 negative tests:
    // (a) A `to_return` join-less multi-exit loop inside a non-`to_return`
    //     `selection_x` region is refused with "selection merge does not nest".
    // (b) A `to_unreachable` inner loop whose enclosing loop also encloses
    //     the selection header is refused with "selection merge does not nest".
    let build_plan = |p: &Program| {
        let blocks = &p.blocks;
        let n = blocks.len();
        let order = ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let idom = ir::idoms(blocks, &order, &index);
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
        let loops::DiscoveredLoops {
            loops,
            enclosing,
            back,
            cross_back,
            exit,
            exit_parent,
            merges,
        } = loops::discover_loops(blocks, false, &index, &dominates).expect("loops");
        let idom = ir::idoms(blocks, &order, &index);
        let plan = Plan {
            loop_dispatch_in_selection: false,
            nodes: Vec::new(),
            loops,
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
            back,
            cross_back,
            enclosing,
            exit,
            exit_parent,
            merges,
            retarget: HashMap::new(),
            idom,
        };
        plan
    };

    // (a) `to_return` join-less multi-exit loop inside non-`to_return` selection_x.
    // Route exits through intermediate blocks 6, 7 so M (9) is not in successors.
    let to_ret_prog = graph(&[
        Exit::Branch {
            // 0 -> M (9) or H (1)
            taken: 9,
            not_taken: 1,
        },
        Exit::Branch {
            // 1 (H) -> LH (2) or arm B (8)
            taken: 2,
            not_taken: 8,
        },
        Exit::Branch {
            // 2 (LH) -> latch (3) or succ 1 (4)
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            // 3 (latch) -> LH (2) or succ 2 (5)
            taken: 2,
            not_taken: 5,
        },
        Exit::Jump(6), // 4: succ 1 -> 6
        Exit::Jump(7), // 5: succ 2 -> 7
        Exit::Jump(9), // 6 -> M (9)
        Exit::Jump(9), // 7 -> M (9)
        Exit::Jump(9), // 8: arm B -> M (9)
        Exit::End,     // 9 (M)
    ]);
    let mut to_ret_plan = build_plan(&to_ret_prog);
    let lp_idx = to_ret_plan
        .loops
        .iter()
        .position(|lp| lp.header == 2)
        .expect("multi-exit loop at 2");
    assert!(to_ret_plan.loops[lp_idx].synthetic);
    let lp_merge_node = to_ret_plan.loops[lp_idx].merge;
    let mb = to_ret_plan
        .merges
        .iter_mut()
        .find(|m| m.node == lp_merge_node)
        .expect("loop merge");
    mb.join = None;
    mb.to_return = true;
    mb.to_unreachable = false;
    let pdom_a = post_dominators(&to_ret_prog.blocks).expect("pdom");
    let order = ir::reverse_postorder(&to_ret_prog.blocks);
    let mut index = vec![usize::MAX; to_ret_prog.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom_a = ir::idoms(&to_ret_prog.blocks, &order, &index);
    let dominates_a = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let parent = idom_a[b];
        if parent == b || parent == usize::MAX {
            return false;
        }
        b = parent;
    };
    let err = allocate_selection_merge(&mut to_ret_plan, &to_ret_prog.blocks, &pdom_a, &dominates_a, 1)
        .expect_err("to_return join-less loop inside non-to_return selection_x must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge does not nest",
                ..
            }
        ),
        "unexpected error for to_return loop: {err:?}"
    );

    // (b) `to_unreachable` inner loop whose enclosing loop also encloses selection header 2.
    let same_outer_prog = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1 (OH): enclosing outer loop header -> H (2) or outer exit (10)
            taken: 2,
            not_taken: 10,
        },
        Exit::Branch {
            // 2 (H): selection header inside OH -> IH (3) or arm B (8)
            taken: 3,
            not_taken: 8,
        },
        Exit::Branch {
            // 3 (IH): inner multi-exit loop header -> IL (4) or succ 1 (5)
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            // 4 (IL): inner multi-exit loop latch -> IH (3) or succ 2 (6)
            taken: 3,
            not_taken: 6,
        },
        Exit::Jump(7), // 5: succ 1 -> 7
        Exit::Jump(7), // 6: succ 2 -> 7
        Exit::Jump(9), // 7 -> M (9)
        Exit::Jump(9), // 8: arm B -> M (9)
        Exit::Jump(1), // 9 (M): inside OH, continues OH
        Exit::End,     // 10: outer exit
    ]);
    let mut same_outer_plan = build_plan(&same_outer_prog);
    let inner_idx = same_outer_plan
        .loops
        .iter()
        .position(|lp| lp.header == 3)
        .expect("inner multi-exit loop at 3");
    assert!(same_outer_plan.loops[inner_idx].synthetic);
    let outer_idx = same_outer_plan
        .loops
        .iter()
        .position(|lp| lp.header == 1)
        .expect("outer loop at 1");
    assert!(same_outer_plan.loops[outer_idx].body[2]);
    let inner_merge_node = same_outer_plan.loops[inner_idx].merge;
    let mb = same_outer_plan
        .merges
        .iter_mut()
        .find(|m| m.node == inner_merge_node)
        .expect("inner loop merge");
    mb.join = None;
    mb.to_unreachable = true;
    mb.to_return = false;
    let pdom_b = post_dominators(&same_outer_prog.blocks).expect("pdom");
    let order = ir::reverse_postorder(&same_outer_prog.blocks);
    let mut index = vec![usize::MAX; same_outer_prog.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom_b = ir::idoms(&same_outer_prog.blocks, &order, &index);
    let dominates_b = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let parent = idom_b[b];
        if parent == b || parent == usize::MAX {
            return false;
        }
        b = parent;
    };
    let err = allocate_selection_merge(
        &mut same_outer_plan,
        &same_outer_prog.blocks,
        &pdom_b,
        &dominates_b,
        2,
    )
    .expect_err("to_unreachable inner loop sharing enclosing loop with header must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge does not nest",
                ..
            }
        ),
        "unexpected error for same-outer unreachable inner loop: {err:?}"
    );
}

#[test]
fn check_selection_merges_refuses_partial_outer_for_unreachable_inner_loop() {
    // Pullfrog amendment #2: in check_selection_merges, a to_unreachable inner
    // multi-exit loop inside selection_region is accepted when its enclosing
    // loop is wholly inside selection_region, and refused when the enclosing
    // loop only partially lies in selection_region (e.g. its header is in
    // selection_region, but its join block is outside selection_region).
    let p = graph(&[
        Exit::Branch {
            // 0 -> exit (13) or b1 (1)
            taken: 13,
            not_taken: 1,
        },
        Exit::Branch {
            // 1 (H) -> exit (13) or OH (2)
            taken: 13,
            not_taken: 2,
        },
        Exit::Branch {
            // 2 (OH): L_outer header -> E0 (7) or IH (3)
            taken: 7,
            not_taken: 3,
        },
        Exit::Branch {
            // 3 (IH): L_inner header -> IL (4) or ArmB (5)
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            // 4 (IL): L_inner latch -> IH (3) or ArmA (6)
            taken: 3,
            not_taken: 6,
        },
        Exit::Branch {
            // 5 (ArmB): -> E2 (9) or OH (2)
            taken: 9,
            not_taken: 2,
        },
        Exit::Branch {
            // 6 (ArmA): -> E1 (8) or OH (2)
            taken: 8,
            not_taken: 2,
        },
        Exit::Jump(10), // 7 (E0) -> J (10)
        Exit::Jump(10), // 8 (E1) -> J (10)
        Exit::Jump(10), // 9 (E2) -> J (10)
        Exit::Jump(11), // 10 (J) -> ladder entry (11)
        Exit::Jump(12), // 11 -> 12
        Exit::Jump(13), // 12 -> exit (13)
        Exit::End,      // 13 (exit)
    ]);
    let mut base = plan(&p).expect("plan");
    let inner_idx = base
        .loops
        .iter()
        .position(|lp| lp.header == 3)
        .expect("inner loop");
    let inner_merge = base.loops[inner_idx].merge;
    assert!(base.merge_block(inner_merge).to_unreachable);
    let sel_x_node = base.label_count();
    base.selection[1] = Some(sel_x_node);
    // Attach a synthetic ladder inside selection_region that exits to Target::Merge(inner_merge)
    // so `check_selection_merges` evaluates `loop_in_region(inner_idx)`.
    let mut lad_blocks = vec![false; p.blocks.len()];
    lad_blocks[11] = true;
    base.ladders.push(Ladder {
        entry: 11,
        steps: vec![LadderStep::Block(11)],
        exits: vec![Target::Merge(inner_merge)],
        blocks: lad_blocks,
    });
    base.ladder_at[11] = Some(0);
    base.merges.push(MergeBlock {
        which: usize::MAX,
        node: sel_x_node,
        after: 13,
        next: Target::Block(13),
        from_blocks: vec![1, 12],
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
        selection_x: true,
        selection_header: Some(1),
        selection_region: (2..=12).collect(),
    });
    check_selection_merges(&base, &p.blocks)
        .expect("wholly-contained outer loop for to_unreachable inner loop must pass");

    // Drop outer loop's join block (10) from selection_region: outer header 2
    // is still in selection_region, but loop_in_region(outer) is now false.
    let sel_mb = base
        .merges
        .iter_mut()
        .find(|m| m.node == sel_x_node)
        .unwrap();
    sel_mb.selection_region.retain(|&b| b != 10);
    let err = check_selection_merges(&base, &p.blocks)
        .expect_err("partially-outside outer loop must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "selection merge is a ladder step",
                ..
            }
        ),
        "unexpected error for partial outer loop: {err:?}"
    );
}

#[test]
fn outer_selection_x_chain_exempts_in_loop_ladder_with_unreachable_multi_exit_inner() {
    // Issue #118: top-level multi-guard early-return chain
    // (b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, OH) forming outer
    // selection_x regions enclosing L_outer (header 3, synthetic multi-exit
    // with join 16 -> exit 17), which contains a ladder at H (4) stepping
    // through an in-loop to_unreachable multi-exit LadderStep::Loop(L_inner)
    // (header 9) and exiting to Continue(L_outer) / Merge(L_outer).
    let p = graph(&[
        Exit::Branch {
            // 0 (b0) -> exit (17) or b1 (1)
            taken: 17,
            not_taken: 1,
        },
        Exit::Branch {
            // 1 (b1) -> exit (17) or b2 (2)
            taken: 17,
            not_taken: 2,
        },
        Exit::Branch {
            // 2 (b2) -> exit (17) or OH (3)
            taken: 17,
            not_taken: 3,
        },
        Exit::Branch {
            // 3 (OH): L_outer header -> E0 (13) or H (4)
            taken: 13,
            not_taken: 4,
        },
        Exit::Branch {
            // 4 (H): ladder diamond entry -> A (5) or B (6)
            taken: 5,
            not_taken: 6,
        },
        Exit::Branch {
            // 5 (A) -> B_run (8) or B_done (7)
            taken: 8,
            not_taken: 7,
        },
        Exit::Branch {
            // 6 (B) -> B_run (8) or B_done (7)
            taken: 8,
            not_taken: 7,
        },
        Exit::Branch {
            // 7 (B_done) -> E1 (14) or OH (3)
            taken: 14,
            not_taken: 3,
        },
        Exit::Jump(9), // 8 (B_run) -> IH (9)
        Exit::Branch {
            // 9 (IH): L_inner header -> ArmB (11) or IL (10)
            taken: 11,
            not_taken: 10,
        },
        Exit::Branch {
            // 10 (IL): L_inner latch -> ArmA (12) or IH (9)
            taken: 12,
            not_taken: 9,
        },
        Exit::Branch {
            // 11 (ArmB) -> E2 (15) or OH (3)
            taken: 15,
            not_taken: 3,
        },
        Exit::Branch {
            // 12 (ArmA) -> E1 (14) or OH (3)
            taken: 14,
            not_taken: 3,
        },
        Exit::Jump(16), // 13 (E0) -> J (16)
        Exit::Jump(16), // 14 (E1) -> J (16)
        Exit::Jump(16), // 15 (E2) -> J (16)
        Exit::Jump(17), // 16 (J) -> exit (17)
        Exit::End,      // 17 (exit)
    ]);
    let structured = plan(&p).expect("outer selection_x chain enclosing in-loop ladder must plan");
    for header in [1usize, 2] {
        assert!(
            structured.merges.iter().any(|m| m.selection_x
                && m.selection_header == Some(header)
                && !m.to_return
                && !m.to_unreachable),
            "expected outer non-to_return selection_x for header {header}: {:?}",
            structured.merges
        );
    }
    let outer_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 3)
        .expect("L_outer at 3");
    let inner_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 9)
        .expect("L_inner at 9");
    let inner_lp = &structured.loops[inner_idx];
    assert!(inner_lp.synthetic && inner_lp.successors.len() > 1);
    let inner_mb = structured.merge_block(inner_lp.merge);
    assert!(inner_mb.join.is_none() && inner_mb.to_unreachable && !inner_mb.to_return);
    let ladder = structured
        .ladders
        .iter()
        .find(|l| l.steps.contains(&LadderStep::Loop(inner_idx)))
        .expect("ladder containing LadderStep::Loop(L_inner)");
    assert!(
        ladder.exits.contains(&Target::Continue(outer_idx))
            && ladder
                .exits
                .contains(&Target::Merge(structured.loops[outer_idx].merge)),
        "expected ladder exits to target L_outer continue and merge: {:?}",
        ladder.exits
    );
}

#[test]
fn check_selection_merges_refuses_non_exempt_in_loop_ladder_loop_step() {
    // Issue #118 negative tests:
    // (a) outer selection_x whose selection_region only partially contains L_outer
    //     (header in region, join block 16 omitted) stays refused, for BOTH
    //     non-to_return and to_return (no_after short-circuit) outer selection_x.
    // (b) LadderStep::Loop(L_inner) whose merge is join.is_none() but NOT
    //     (to_unreachable && !to_return) stays refused, even when L_outer is
    //     wholly in selection_region and outer selection_x has to_return = true.
    let p = graph(&[
        Exit::Branch {
            taken: 17,
            not_taken: 1,
        },
        Exit::Branch {
            taken: 17,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 17,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 13,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 14,
            not_taken: 3,
        },
        Exit::Jump(9),
        Exit::Branch {
            taken: 11,
            not_taken: 10,
        },
        Exit::Branch {
            taken: 12,
            not_taken: 9,
        },
        Exit::Branch {
            taken: 15,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 14,
            not_taken: 3,
        },
        Exit::Jump(16),
        Exit::Jump(16),
        Exit::Jump(16),
        Exit::Jump(17),
        Exit::End,
    ]);
    let make_base = || plan(&p).expect("baseline plan");
    let make_to_ret_sel = || {
        let mut pl = make_base();
        pl.merges
            .iter_mut()
            .find(|m| m.selection_x && m.selection_header == Some(2))
            .expect("selection_x at 2")
            .to_return = true;
        pl
    };
    let base = make_base();
    check_selection_merges(&base, &p.blocks).expect("baseline must pass");
    let inner_idx = base
        .loops
        .iter()
        .position(|lp| lp.header == 9)
        .expect("L_inner");
    let inner_merge = base.loops[inner_idx].merge;
    assert!(
        base.ladders
            .iter()
            .any(|l| l.steps.contains(&LadderStep::Loop(inner_idx)))
    );

    let assert_refused = |candidate: &Plan, label: &str| {
        let err = check_selection_merges(candidate, &p.blocks)
            .expect_err(&format!("{label} must refuse"));
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "selection merge is a ladder step",
                    ..
                }
            ),
            "{label}: unexpected error: {err:?}"
        );
    };

    // (a1) Partial L_outer containment on ordinary (!no_after) selection_x:
    // drop L_outer's join block (16) from header 2's selection_region.
    let mut partial_ordinary = make_base();
    partial_ordinary
        .merges
        .iter_mut()
        .find(|m| m.selection_x && m.selection_header == Some(2))
        .expect("selection_x at 2")
        .selection_region
        .retain(|&b| b != 16);
    assert_refused(&partial_ordinary, "partial L_outer (!no_after)");

    // Baseline sanity: turning header 2's selection_x into to_return while
    // keeping L_outer wholly contained still passes when L_inner is to_unreachable.
    let to_ret_sel_base = make_to_ret_sel();
    check_selection_merges(&to_ret_sel_base, &p.blocks)
        .expect("to_return outer selection_x with wholly-contained L_outer must pass");

    // (a2) Partial L_outer containment on to_return (no_after = true) selection_x:
    // loop_in_region(inner) short-circuits on no_after, so the explicit
    // loop_in_region(outer) check in exempt must still refuse.
    let mut partial_to_ret = make_to_ret_sel();
    partial_to_ret
        .merges
        .iter_mut()
        .find(|m| m.selection_x && m.selection_header == Some(2))
        .expect("selection_x at 2")
        .selection_region
        .retain(|&b| b != 16);
    assert_refused(&partial_to_ret, "partial L_outer (to_return outer)");

    // (b1) L_inner with join.is_none() and to_return = true (not to_unreachable)
    // inside ordinary (!no_after) selection_x.
    let mut inner_to_ret = make_base();
    let mb = inner_to_ret
        .merges
        .iter_mut()
        .find(|m| m.node == inner_merge)
        .expect("inner merge");
    mb.to_return = true;
    mb.to_unreachable = false;
    assert_refused(&inner_to_ret, "to_return L_inner (!no_after outer)");

    // (b2) Same to_return L_inner inside to_return outer selection_x (where
    // loop_in_region(inner) passes via no_after).
    let mut inner_to_ret_in_to_ret_sel = make_to_ret_sel();
    let mb = inner_to_ret_in_to_ret_sel
        .merges
        .iter_mut()
        .find(|m| m.node == inner_merge)
        .expect("inner merge");
    mb.to_return = true;
    mb.to_unreachable = false;
    assert_refused(&inner_to_ret_in_to_ret_sel, "to_return L_inner (to_return outer)");

    // (b3) L_inner with join.is_none() and both to_unreachable and to_return false
    // inside to_return outer selection_x.
    let mut inner_plain = make_to_ret_sel();
    let mb = inner_plain
        .merges
        .iter_mut()
        .find(|m| m.node == inner_merge)
        .expect("inner merge");
    mb.to_return = false;
    mb.to_unreachable = false;
    assert_refused(&inner_plain, "plain join-less L_inner (to_return outer)");
}

#[test]
fn shared_early_exit_guard_tail_plans_after_pre_ssa_split_and_caps_safely() {
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let dummy_inst = || -> crate::ir::Inst {
        let words = [0xBE80_0380u32, 0xBF81_0000u32]; // s_mov_b32 s0, 0; s_endpgm
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let machine = crate::gfx10::decode(&code).expect("decode").remove(0);
        let fields = machine.fields(false);
        crate::ir::Inst {
            machine,
            fields,
            reads: Vec::new(),
            writes: Vec::new(),
        }
    };

    // 1. Reduced issue #158 graph compressing `b9..b38` into one block (`9`):
    //    b0->{b5,b1}, b1->{b8,b2}, b2->b3, b3->{b40,b4}, b4->b8,
    //    b5->{b9,b6}, b6->{b8,b7}, b7->b3, b8->b9, b9->{b40,b39},
    //    b39->end, b40->end.
    let reduced = graph(&[
        branch(5, 1),   // 0: b0
        branch(8, 2),   // 1: b1
        Exit::Jump(3),  // 2: b2
        branch(11, 4),  // 3: b3 (shared guard)
        Exit::Jump(8),  // 4: b4
        branch(9, 6),   // 5: b5
        branch(8, 7),   // 6: b6
        Exit::Jump(3),  // 7: b7
        Exit::Jump(9),  // 8: b8
        branch(11, 10), // 9: compressed b9..b38
        Exit::End,      // 10: b39
        Exit::End,      // 11: b40
    ]);
    let mut reduced_bare = reduced.clone();
    crate::ir::split_shared_selection_guards(&mut reduced_bare.blocks);
    assert_eq!(reduced_bare.blocks.len(), 14);
    plan(&reduced_bare).expect("reduced bare-end shared guard must plan");

    let mut reduced_insts = reduced;
    reduced_insts.blocks[11].insts.push(dummy_inst());
    crate::ir::split_shared_selection_guards(&mut reduced_insts.blocks);
    assert_eq!(reduced_insts.blocks.len(), 16);
    plan(&reduced_insts).expect("reduced instruction-bearing exit shared guard must plan");

    // 2. Observed shape with non-bare `b40` AND a multi-exit loop in `b9..b38`
    //    that also exits to `b40`: unsplit `cfg::plan` refuses `b3` with
    //    `selection merge is shared`; pre-SSA splitting unlocks planning while
    //    keeping `cfg/selection.rs` refusal guards intact.
    let mut with_loop = graph(&[
        branch(5, 1),   // 0: b0
        branch(8, 2),   // 1: b1
        Exit::Jump(3),  // 2: b2
        branch(12, 4),  // 3: b3 (shared guard)
        Exit::Jump(8),  // 4: b4
        branch(9, 6),   // 5: b5
        branch(8, 7),   // 6: b6
        Exit::Jump(3),  // 7: b7
        Exit::Jump(9),  // 8: b8
        branch(12, 10), // 9: loop header exiting to b40(12) or latch(10)
        branch(9, 11),  // 10: loop latch -> header(9) or b39(11)
        Exit::End,      // 11: b39
        Exit::End,      // 12: b40 (shared early exit)
    ]);
    with_loop.blocks[12].insts.push(dummy_inst());
    assert_eq!(refusal(&with_loop), "selection merge is shared");

    let mut split_loop = with_loop.clone();
    crate::ir::split_shared_selection_guards(&mut split_loop.blocks);
    assert_eq!(split_loop.blocks.len(), 17);
    plan(&split_loop).expect("split shared guard with post-merge loop must plan");

    // 3. Fail-closed over cap: 17-block continuation chain exceeds per-guard cap,
    //    so the pre-SSA pass leaves it untouched and `cfg::plan` keeps its
    //    `selection merge is shared` refusal.
    let mut over_cap_exits = vec![
        branch(5, 1),  // 0: b0
        branch(24, 2), // 1: b1
        Exit::Jump(3), // 2: b2
        branch(28, 4), // 3: b3 (shared guard)
        Exit::Jump(8), // 4: cont[0]
        branch(25, 6), // 5: b5
        branch(24, 7), // 6: b6
        Exit::Jump(3), // 7: b7
    ];
    for i in 8..24 {
        over_cap_exits.push(Exit::Jump(i + 1)); // cont[1..=16] -> 24 (17 blocks)
    }
    over_cap_exits.push(Exit::Jump(25)); // 24: b8
    over_cap_exits.push(branch(28, 26)); // 25: loop header
    over_cap_exits.push(branch(25, 27)); // 26: loop latch
    over_cap_exits.push(Exit::End); // 27: b39
    over_cap_exits.push(Exit::End); // 28: b40
    let mut over_cap = graph(&over_cap_exits);
    over_cap.blocks[28].insts.push(dummy_inst());
    let before_len = over_cap.blocks.len();
    crate::ir::split_shared_selection_guards(&mut over_cap.blocks);
    assert_eq!(over_cap.blocks.len(), before_len);
    assert_eq!(refusal(&over_cap), "selection merge is shared");
}

#[test]
fn mirrored_latch_multi_exit_loop_dispatch_nests_in_selection() {
    // gantry#201: 18-block mirrored-latch CFG after irreducible-loop splitting.
    // b0->15,1; b1->12,2; b2->5,3; b3->16; b4->11,5; b5->10,6; b6->10,7;
    // b7->10,8; b8->10,9; b9->10; b10->11; b11->4,12; b12->14,13; b13->14;
    // b14->15; b15->end; b16->17,12; b17->16,5.
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let p = graph(&[
        branch(15, 1),  // 0
        branch(12, 2),  // 1
        branch(5, 3),   // 2
        Exit::Jump(16), // 3
        branch(11, 5),  // 4
        branch(10, 6),  // 5
        branch(10, 7),  // 6
        branch(10, 8),  // 7
        branch(10, 9),  // 8
        Exit::Jump(10), // 9
        Exit::Jump(11), // 10
        branch(4, 12),  // 11
        branch(14, 13), // 12
        Exit::Jump(14), // 13
        Exit::Jump(15), // 14
        Exit::End,      // 15
        branch(17, 12), // 16
        branch(16, 5),  // 17
    ]);
    let structured = plan(&p);
    assert_eq!(
        structured.unwrap_err().to_string(),
        "GFX10 code at 0x40: loop exit successor is shared is not supported"
    );

    // Same shape with `b5..b11, b4` privatized for `b17 -> b5'` so `b16`'s
    // exit successor is no longer shared with `b2 -> b5`: exercises the
    // full `to_unreachable` inner-loop dispatch chaining through `b2`'s
    // synthetic selection merge all the way through `order_nodes`.
    let p_priv = graph(&[
        branch(15, 1),  // 0
        branch(12, 2),  // 1
        branch(5, 3),   // 2
        Exit::Jump(16), // 3
        branch(11, 5),  // 4
        branch(10, 6),  // 5
        branch(10, 7),  // 6
        branch(10, 8),  // 7
        branch(10, 9),  // 8
        Exit::Jump(10), // 9
        Exit::Jump(11), // 10
        branch(4, 12),  // 11
        branch(14, 13), // 12
        Exit::Jump(14), // 13
        Exit::Jump(15), // 14
        Exit::End,      // 15
        branch(17, 12), // 16
        branch(16, 18), // 17 -> private copy b5' (18)
        Exit::Jump(19), // 18: b5' -> b11'
        branch(20, 12), // 19: b11' -> {b4', b12}
        branch(19, 18), // 20: b4' -> {b11', b5'}
    ]);
    let structured = plan(&p_priv).expect("privatized structured");
    let sel = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(2) && m.after == 12)
        .expect("expected synthetic selection merge at b2 with after=b12");
    let outer_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 5)
        .expect("outer loop at b5");
    let inner_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 11)
        .expect("inner loop at b11");
    let outer_merge = structured.loops[outer_idx].merge;
    let inner_merge = structured.loops[inner_idx].merge;
    assert!(sel.from_merges.contains(&outer_merge));
    assert!(!sel.from_merges.contains(&inner_merge));
    assert_eq!(
        structured.merge_block(outer_merge).next,
        Target::Merge(sel.node)
    );
    assert!(
        structured
            .merge_block(outer_merge)
            .from_merges
            .contains(&inner_merge)
    );
    assert_eq!(structured.exit_parent.get(&(11, 12)), Some(&sel.node));
}

#[test]
fn to_unreachable_dispatch_in_selection_negative_controls() {
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };

    // 1. Multi-exit outer loop (`outer.successors.len() > 1`) -> refused.
    let multi_exit_outer = graph(&[
        branch(7, 1),  // 0: -> end(7), 1
        branch(6, 2),  // 1: -> merge(6), sel(2)
        branch(3, 6),  // 2: sel header -> outer(3), merge(6)
        branch(4, 8),  // 3: outer header -> inner(4), extra exit(8)
        branch(5, 6),  // 4: inner header -> latch(5), merge(6)
        branch(4, 3),  // 5: inner latch -> inner(4), outer(3)
        Exit::Jump(7), // 6: merge
        Exit::End,     // 7: end
        Exit::Jump(6), // 8: extra outer exit -> merge(6)
    ]);
    assert_eq!(refusal(&multi_exit_outer), "loop exit dispatch does not nest");

    // 2. Inner loop exiting past `outer` to a block outside `region` (b8):
    //    `loops.rs` rejects it even earlier as `"loop exit owned by a nested loop"`
    //    (see `to_unreachable_dispatch_guard_predicates_fail_closed` below for
    //    direct pinning of `selection.rs`'s `b1_dispatch_via_outer` guards).
    let outside_succ = graph(&[
        branch(8, 1),  // 0: -> end(8), 1
        branch(6, 2),  // 1: -> merge(6), sel(2)
        branch(3, 6),  // 2: sel header -> outer(3), merge(6)
        Exit::Jump(4), // 3: outer header -> inner(4)
        branch(5, 6),  // 4: inner header -> latch(5), merge(6)
        branch(7, 3),  // 5: inner latch -> sub(7), outer(3)
        Exit::Jump(8), // 6: merge -> end(8)
        branch(4, 8),  // 7: inner sub -> inner(4), end(8) (outside region)
        Exit::End,     // 8: end
    ]);
    assert_eq!(refusal(&outside_succ), "loop exit owned by a nested loop");

    // 3. Multi-exit outer loop reaching both merge(6) and block(7) -> refused.
    let outer_two_exits = graph(&[
        branch(8, 1),  // 0: -> end(8), 1
        branch(6, 2),  // 1: -> merge(6), sel(2)
        branch(3, 6),  // 2: sel header -> outer(3), merge(6)
        branch(4, 7),  // 3: outer header -> inner(4), 7
        branch(5, 6),  // 4: inner header -> latch(5), merge(6)
        branch(4, 3),  // 5: inner latch -> inner(4), outer(3)
        Exit::Jump(8), // 6: merge -> end(8)
        Exit::Jump(8), // 7: outer other exit -> end(8)
        Exit::End,     // 8: end
    ]);
    assert_eq!(
        refusal(&outer_two_exits),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn to_unreachable_dispatch_guard_predicates_fail_closed() {
    // Directly pin each predicate in `allocate_selection_merge`'s
    // `b1_dispatch_via_outer` guard (some of which are also enforced earlier by
    // `loops.rs` / `dispatch.rs` for full `plan()` runs).
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let p_priv = graph(&[
        branch(15, 1),  // 0
        branch(12, 2),  // 1
        branch(5, 3),   // 2: selection header (merge = 12)
        Exit::Jump(16), // 3
        branch(11, 5),  // 4
        branch(10, 6),  // 5: outer loop header (after = 12)
        branch(10, 7),  // 6
        branch(10, 8),  // 7
        branch(10, 9),  // 8
        Exit::Jump(10), // 9
        Exit::Jump(11), // 10
        branch(4, 12),  // 11: inner to_unreachable dispatch header
        branch(14, 13), // 12: merge
        Exit::Jump(14), // 13: outside selection region
        Exit::Jump(15), // 14
        Exit::End,      // 15
        branch(17, 12), // 16
        branch(16, 18), // 17
        Exit::Jump(19), // 18
        branch(20, 12), // 19
        branch(19, 18), // 20
    ]);
    let blocks = &p_priv.blocks;
    let n = blocks.len();
    let order = ir::reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = ir::idoms(blocks, &order, &index);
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
    let pdom = post_dominators(blocks).expect("pdom");
    let depth = depths(&pdom, n);
    let lca = |mut a: usize, mut b: usize| {
        while a != b {
            if depth[a] >= depth[b] {
                a = pdom[a];
            } else {
                b = pdom[b];
            }
        }
        a
    };
    let build_state = || {
        let loops::DiscoveredLoops {
            loops,
            enclosing,
            back,
            cross_back,
            exit,
            exit_parent,
            mut merges,
        } = loops::discover_loops(blocks, false, &index, &dominates).expect("loops");
        dispatch::analyze_multi_exit_loops(
            blocks,
            &loops,
            &enclosing,
            &mut merges,
            &dominates,
            &lca,
        )
        .expect("dispatch analysis");
        let mut st = Plan {
            loop_dispatch_in_selection: false,
            nodes: Vec::new(),
            loops,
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
            back,
            cross_back,
            enclosing,
            exit,
            exit_parent,
            merges,
            retarget: HashMap::new(),
            idom: idom.clone(),
        };
        selection::plan_plain_selections(&mut st, blocks, &dominates, &lca)
            .expect("plain selections");
        let outer_idx = st.loops.iter().position(|lp| lp.header == 5).expect("outer");
        let inner_idx = st.loops.iter().position(|lp| lp.header == 11).expect("inner");
        (st, outer_idx, inner_idx)
    };

    // Baseline passes `allocate_selection_merge` at b2.
    let (mut baseline, _, _) = build_state();
    selection::allocate_selection_merge(&mut baseline, blocks, &pdom, &dominates, 2)
        .expect("baseline allocates selection merge");

    // Guard 1: outer loop with several successors (passing `b1_dispatch_loops`
    // with `join = Some(12)` so evaluation reaches `inner`) -> refused at
    // `selection.rs:637`.
    let (mut multi_outer, outer_idx, _) = build_state();
    multi_outer.loops[outer_idx].successors.push(10);
    let outer_merge = multi_outer.loops[outer_idx].merge;
    if let Some(mb) = multi_outer.merges.iter_mut().find(|m| m.node == outer_merge) {
        mb.join = Some(12);
    }
    assert_eq!(
        selection::allocate_selection_merge(&mut multi_outer, blocks, &pdom, &dominates, 2)
            .unwrap_err()
            .to_string(),
        "GFX10 code at 0x8: loop exit dispatch does not nest is not supported"
    );

    // Guard 2: outer loop `after != merge` -> refused (at `outer` itself, since
    // `outer.successors.len() == 1 && outer.after != merge` and `outer` precedes
    // `inner` in `loops`).
    let (mut wrong_after, outer_idx, _) = build_state();
    wrong_after.loops[outer_idx].after = 13;
    assert_eq!(
        selection::allocate_selection_merge(&mut wrong_after, blocks, &pdom, &dominates, 2)
            .unwrap_err()
            .to_string(),
        "GFX10 code at 0x8: selection merge does not nest is not supported"
    );

    // Guard 3: inner dispatch successor outside region, != merge, != outer.header,
    // != outer.after -> refused at `selection.rs:646`.
    let (mut bad_succ, _, inner_idx) = build_state();
    bad_succ.loops[inner_idx].successors.push(13);
    assert_eq!(
        selection::allocate_selection_merge(&mut bad_succ, blocks, &pdom, &dominates, 2)
            .unwrap_err()
            .to_string(),
        "GFX10 code at 0x8: loop exit dispatch does not nest is not supported"
    );
}

#[test]
fn selection_merge_targeting_loop_header_b47_74_shape() {
    // Issue #202: observed b47..b74 shape (remapped 0..=20):
    // b47->50,48; b48->end; b49->73,50; b50->73,51; b51->60,52; b52->59,53;
    // b53->55,54; b54->55; b55->60,56; b56->57; b57->57,58; b58->60; b59->60;
    // *b60->73,61; b61->62; b62->71,63; b63->71; b71->62,72; b72->73;
    // b73->49,74; b74->end.
    //
    // Classification:
    // - loop 0: header=3(b50), latches=[2(b49)], after=20(b74), synthetic=false
    // - loop 1: header=10(b57), latches=[10(b57)], after=11(b58), synthetic=false
    // - loop 2: header=15(b62), latches=[17(b71)], after=19(b73), synthetic=true
    // - loop 3: header=19(b73), latches=[2(b49)], after=3(b50), succs=[3, 20], synthetic=true
    // - enclosing[b60] = [0], enclosing[b73] = [0, 3], enclosing[b49] = [0, 3]
    // - b60 -> b73 and b72 -> b73 are Target::Block(19) entries into loop 3's header
    //   (Case A relative to loop 3, inside enclosing loop 0).
    let b47_74 = graph(&[
        Exit::Branch { taken: 3, not_taken: 1 },   // 0: b47 -> 50, 48
        Exit::End,                                  // 1: b48 -> end
        Exit::Branch { taken: 19, not_taken: 3 },  // 2: b49 -> 73, 50
        Exit::Branch { taken: 19, not_taken: 4 },  // 3: b50 -> 73, 51
        Exit::Branch { taken: 13, not_taken: 5 },  // 4: b51 -> 60, 52
        Exit::Branch { taken: 12, not_taken: 6 },  // 5: b52 -> 59, 53
        Exit::Branch { taken: 8, not_taken: 7 },   // 6: b53 -> 55, 54
        Exit::Jump(8),                              // 7: b54 -> 55
        Exit::Branch { taken: 13, not_taken: 9 },  // 8: b55 -> 60, 56
        Exit::Jump(10),                             // 9: b56 -> 57
        Exit::Branch { taken: 10, not_taken: 11 }, // 10: b57 -> 57, 58
        Exit::Jump(13),                             // 11: b58 -> 60
        Exit::Jump(13),                             // 12: b59 -> 60
        Exit::Branch { taken: 19, not_taken: 14 }, // 13: b60 -> 73, 61
        Exit::Jump(15),                             // 14: b61 -> 62
        Exit::Branch { taken: 17, not_taken: 16 }, // 15: b62 -> 71, 63
        Exit::Jump(17),                             // 16: b63 -> 71
        Exit::Branch { taken: 15, not_taken: 18 }, // 17: b71 -> 62, 72
        Exit::Jump(19),                             // 18: b72 -> 73
        Exit::Branch { taken: 2, not_taken: 20 },  // 19: b73 -> 49, 74
        Exit::End,                                  // 20: b74 -> end
    ]);
    let structured = plan(&b47_74).expect("b47..b74 shape must plan");
    let loop_73 = structured
        .loops
        .iter()
        .position(|lp| lp.header == 19)
        .expect("loop headed at b73");
    let loop_50 = structured
        .loops
        .iter()
        .position(|lp| lp.header == 3)
        .expect("outer loop headed at b50");
    assert_eq!(structured.target(13, 19), Target::Block(19));
    assert_eq!(structured.target(18, 19), Target::Block(19));
    assert_eq!(structured.cross_back_loop(2, 3), Some(loop_50));
    assert_eq!(structured.back_loop(2, 19), Some(loop_73));
    let sel = structured
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(13))
        .expect("b60 gets synthetic selection merge in front of b73");
    assert_eq!(sel.after, 19);
    assert_eq!(sel.next, Target::Block(19));
    assert_eq!(structured.selection[13], Some(sel.node));
    assert_eq!(structured.retarget.get(&(13, 19)), Some(&sel.node));
    assert_eq!(structured.exit_merge(13, 19), Some(sel.node));
    assert_eq!(structured.retarget.get(&(18, 19)), Some(&sel.node));
    assert_eq!(structured.exit_merge(18, 19), Some(sel.node));
    let pos = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&x| x == node)
            .expect("emitted node")
    };
    assert!(pos(Node::Block(3)) < pos(Node::Block(13)));
    assert!(pos(Node::Block(13)) < pos(Node::Merge(sel.node)));
    assert!(pos(Node::Block(18)) < pos(Node::Merge(sel.node)));
    assert!(pos(Node::Merge(sel.node)) < pos(Node::Block(19)));
    assert!(pos(Node::Block(19)) < pos(Node::Continue(loop_73)));
    assert!(pos(Node::Continue(loop_73)) < pos(Node::Continue(loop_50)));

    // Also verify the variant where b62..b71 is multi-exit joining at b73.
    let b47_74_me = graph(&[
        Exit::Branch { taken: 3, not_taken: 1 },   // 0: b47 -> 50, 48
        Exit::End,                                  // 1: b48 -> end
        Exit::Branch { taken: 19, not_taken: 3 },  // 2: b49 -> 73, 50
        Exit::Branch { taken: 19, not_taken: 4 },  // 3: b50 -> 73, 51
        Exit::Branch { taken: 13, not_taken: 5 },  // 4: b51 -> 60, 52
        Exit::Branch { taken: 12, not_taken: 6 },  // 5: b52 -> 59, 53
        Exit::Branch { taken: 8, not_taken: 7 },   // 6: b53 -> 55, 54
        Exit::Jump(8),                              // 7: b54 -> 55
        Exit::Branch { taken: 13, not_taken: 9 },  // 8: b55 -> 60, 56
        Exit::Jump(10),                             // 9: b56 -> 57
        Exit::Branch { taken: 10, not_taken: 11 }, // 10: b57 -> 57, 58
        Exit::Jump(13),                             // 11: b58 -> 60
        Exit::Jump(13),                             // 12: b59 -> 60
        Exit::Branch { taken: 19, not_taken: 14 }, // 13: b60 -> 73, 61
        Exit::Jump(15),                             // 14: b61 -> 62
        Exit::Branch { taken: 17, not_taken: 16 }, // 15: b62 -> 71, 63
        Exit::Branch { taken: 17, not_taken: 19 }, // 16: b63 -> 71, 73
        Exit::Branch { taken: 15, not_taken: 18 }, // 17: b71 -> 62, 72
        Exit::Jump(19),                             // 18: b72 -> 73
        Exit::Branch { taken: 2, not_taken: 20 },  // 19: b73 -> 49, 74
        Exit::End,                                  // 20: b74 -> end
    ]);
    let structured_me = plan(&b47_74_me).expect("b47..b74 multi-exit variant must plan");
    let sel_me = structured_me
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(13))
        .expect("b60 gets synthetic selection merge in multi-exit variant");
    assert_eq!(sel_me.after, 19);
    assert_eq!(sel_me.next, Target::Block(19));
}

#[test]
fn selection_merge_targeting_loop_header_case_a_and_case_b() {
    // Minimal Case A: selection outside loop 6 merging at loop header 6 via
    // Target::Block(6). Block 0 also enters 6 directly so 1 does not dominate 6,
    // and the multi-exit inner loop 2..3 prevents a ladder from structuring 1.
    let case_a = graph(&[
        Exit::Branch { taken: 1, not_taken: 6 }, // 0 -> {1 (sel), 6 (H)}
        Exit::Branch { taken: 2, not_taken: 6 }, // 1 -> {2 (in H), 6 (H)}
        Exit::Branch { taken: 3, not_taken: 4 }, // 2 -> {3 (latch), 4 (exit1)}
        Exit::Branch { taken: 2, not_taken: 5 }, // 3 -> {2, 5 (exit2)}
        Exit::Jump(6),                           // 4 -> H
        Exit::Jump(6),                           // 5 -> H
        Exit::Branch { taken: 6, not_taken: 7 }, // 6 (H) -> {6, 7}
        Exit::End,                               // 7
    ]);
    let plan_a = plan(&case_a).expect("minimal Case A must plan");
    let sel_a = plan_a
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(1))
        .expect("Case A synthetic selection merge");
    assert_eq!(sel_a.after, 6);
    assert_eq!(sel_a.next, Target::Block(6));
    assert_eq!(plan_a.target(1, 6), Target::Block(6));
    assert_eq!(plan_a.retarget.get(&(1, 6)), Some(&sel_a.node));
    assert_eq!(plan_a.exit_merge(1, 6), Some(sel_a.node));
    let pos_a = |node: Node| plan_a.nodes.iter().position(|&x| x == node).unwrap();
    assert!(pos_a(Node::Block(1)) < pos_a(Node::Merge(sel_a.node)));
    assert!(pos_a(Node::Merge(sel_a.node)) < pos_a(Node::Block(6)));

    // Minimal Case B: selection directly inside loop 0 (header 1) whose arms
    // converge at enclosing loop header 1 via backedges (Target::Continue(0)).
    // Both indirect-block arms (3 -> 1, 5 -> 1) and an inner single-exit loop
    // arm exiting to 1 (4 -> {4, 1}) route through `next = Target::Continue(0)`.
    let case_b = graph(&[
        Exit::Jump(1),                           // 0 -> 1 (H)
        Exit::Branch { taken: 2, not_taken: 5 }, // 1 -> {2 (sel), 5}
        Exit::Branch { taken: 3, not_taken: 4 }, // 2 -> {3, 4 (in H)}
        Exit::Jump(1),                           // 3 -> H (direct latch)
        Exit::Branch { taken: 4, not_taken: 1 }, // 4 -> {4, H} (inner loop exiting to H)
        Exit::End,                               // 5
    ]);
    let plan_b = plan(&case_b).expect("minimal Case B must plan");
    let inner_b = plan_b
        .loops
        .iter()
        .position(|lp| lp.header == 4)
        .expect("inner loop at 4");
    assert_eq!(plan_b.target(3, 1), Target::Continue(0));
    assert_eq!(plan_b.target(4, 1), Target::Merge(plan_b.loops[inner_b].merge));
    let sel_b = plan_b
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(2))
        .expect("Case B synthetic selection merge");
    assert_eq!(sel_b.after, 1);
    assert_eq!(sel_b.next, Target::Continue(0));
    assert_eq!(plan_b.retarget.get(&(3, 1)), Some(&sel_b.node));
    assert_eq!(plan_b.exit_merge(3, 1), Some(sel_b.node));
    assert_eq!(plan_b.exit_merge(4, 1), Some(sel_b.node));
    assert_eq!(
        plan_b.merge_block(plan_b.loops[inner_b].merge).next,
        Target::Merge(sel_b.node)
    );
    let pos_b = |node: Node| plan_b.nodes.iter().position(|&x| x == node).unwrap();
    assert!(pos_b(Node::Block(1)) < pos_b(Node::Block(2)));
    assert!(pos_b(Node::Block(2)) < pos_b(Node::Merge(sel_b.node)));
    assert!(pos_b(Node::Merge(sel_b.node)) < pos_b(Node::Continue(0)));
}
