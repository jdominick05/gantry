mod dispatch_ladder;
mod header_acyclic;
mod selection;

use super::*;

fn program(words: &[u32]) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::ir::build(&code, false, 256).expect("decode")
}

#[test]
fn a_diamond_gets_a_selection_merge() {
    let p = program(&[
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBF06_0201, // s_cmp_eq_u32 s1, s2
        0xBF85_0002, // s_cbranch_scc1 -> 20
        0xBE80_0381, // s_mov_b32 s0, 1
        0xBF82_0001, // s_branch -> 24
        0xBE80_0382, // s_mov_b32 s0, 2
        0xBF81_0000, // s_endpgm
    ]);
    let plan = plan(&p).expect("structured");
    assert!(plan.loops.is_empty());
    assert_eq!(plan.selection[0], Some(3));
    assert_eq!(
        plan.nodes,
        [
            Node::Block(0),
            Node::Block(1),
            Node::Block(2),
            Node::Block(3)
        ]
    );
}

#[test]
fn a_loop_gets_a_continue_block_and_one_exit() {
    let p = program(&[
        0xBE80_0380, // s_mov_b32 s0, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0xBF07_8400, // s_cmp_lg_u32 s0, 4
        0xBF85_FFFD, // s_cbranch_scc1 -> 4
        0xBF81_0000, // s_endpgm
    ]);
    let plan = plan(&p).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert_eq!(lp.latches, [1]);
    assert_eq!((lp.header, lp.merge), (1, 2));
    assert_eq!(lp.continue_node, 3);
    assert_eq!(plan.selection[1], None);
    assert_eq!(plan.target(1, 1), Target::Continue(0));
    assert_eq!(plan.target(1, 2), Target::Block(2));
    assert_eq!(
        plan.nodes,
        [
            Node::Block(0),
            Node::Block(1),
            Node::Continue(0),
            Node::Block(2)
        ]
    );
    assert_eq!(plan.phi_parent(1, 1), 3);
    assert_eq!(plan.phi_parent(0, 1), 0);
}

#[test]
fn a_loop_with_two_continues_uses_one_continue_block() {
    // 0 -> 1 (header); 1 branches to itself or 2; 2 branches back to 1 or
    // to 3 (the exit). Both back edges retarget to one synthetic continue
    // block after all latches.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert_eq!((lp.header, lp.merge), (1, 3));
    assert_eq!(lp.latches, [1, 2]);
    assert_eq!(lp.continue_node, 4);
    assert_eq!(plan.back_loop(1, 1), Some(0));
    assert_eq!(plan.back_loop(2, 1), Some(0));
    assert_eq!(plan.target(1, 1), Target::Continue(0));
    assert_eq!(plan.target(2, 1), Target::Continue(0));
    assert_eq!(plan.phi_parent(1, 1), lp.continue_node);
    assert_eq!(plan.phi_parent(2, 1), lp.continue_node);
    let position = |node: Node| plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(position(Node::Block(1)) < position(Node::Continue(0)));
    assert!(position(Node::Block(2)) < position(Node::Continue(0)));
}

#[test]
fn nested_loops_get_their_own_continue_blocks() {
    // 0 -> 1 (outer header); 1 -> 2 (inner header) or 4 (outer exit);
    // 2 -> itself or 3; 3 -> 1 (outer latch); 4 ends.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    let [outer, inner] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert_eq!((outer.header, outer.merge), (1, 4));
    assert_eq!((inner.header, inner.merge), (2, 3));
    assert!(outer.body[1] && outer.body[2] && outer.body[3]);
    assert!(inner.body[2] && !inner.body[1] && !inner.body[3]);
    let position = |node: Node| plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(position(Node::Continue(1)) < position(Node::Block(3)));
    assert!(position(Node::Block(3)) < position(Node::Continue(0)));
    assert!(position(Node::Continue(0)) < position(Node::Block(4)));
    assert_eq!(plan.phi_parent(3, 1), Node::Continue(0).id(5, 2));
    assert_eq!(plan.phi_parent(2, 2), Node::Continue(1).id(5, 2));
}

#[test]
fn an_if_then_that_rejoins_at_the_end_uses_the_join() {
    // 0 -> 1; 1 -> 3 (end) or 2; 2 -> 3. The common post-dominator is 3,
    // not the then-arm 2: 3 is reachable from 2, so 2 cannot be the merge.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Jump(3),
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    assert_eq!(plan.selection[1], Some(3));
}

#[test]
fn an_exclusive_return_arm_uses_the_other_successor() {
    // 0 -> 1; 1 -> 2 (return) or 3; 3 -> 4 (end). The return arm is
    // exclusive, so 3 is the merge (glslang's `if (c) return; rest`).
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::End,
        Exit::Jump(4),
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    assert_eq!(plan.selection[1], Some(3));
}

#[test]
fn a_terminal_merge_reached_from_outside_the_selection_uses_a_ladder() {
    // 0 -> 1; 1 -> 3 (end) or 2; 2 -> 4 (end) or 3. J=3 is reached from
    // both 1 and 2, so the planner structures 1's DAG as a ladder.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::End,
        Exit::End,
    ]);
    let structured = plan(&p).expect("structured");
    assert_eq!(structured.ladders.len(), 1);
    assert_eq!(structured.ladders[0].entry, 1);
    assert!(structured.ladders[0].exits.is_empty());
}

fn refusal(p: &Program) -> &'static str {
    match plan(p) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_loop_header_that_ends_in_a_selection_is_split() {
    // do { if (s0 == 0) s4 += 2; else s4 += 1; } while (s4 != 8)
    // The header (1) branches to two blocks of the loop that rejoin at
    // the latch (4), so it is a loop header and a selection header at
    // once: it gets a second label for the conditional, and a phi in the
    // latch names that label for the arm that comes straight from it.
    let diamond = program(&[
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBF06_8000, // 4: s_cmp_eq_u32 s0, 0
        0xBF85_0002, // 8: s_cbranch_scc1 -> 20
        0x8004_8104, // 12: s_add_u32 s4, s4, 1
        0xBF82_0001, // 16: s_branch -> 24
        0x8004_8204, // 20: s_add_u32 s4, s4, 2
        0xBF07_8804, // 24: s_cmp_lg_u32 s4, 8
        0xBF85_FFF9, // 28: s_cbranch_scc1 -> 4
        0xBF81_0000, // 32: s_endpgm
    ]);
    let split = plan(&diamond).expect("structured");
    assert_eq!(split.loops[0].header, 1);
    assert_eq!(split.selection[1], Some(4));
    // Nodes: 6 blocks + 1 continue block, then the header's body label.
    assert_eq!(split.header_body[1], Some(7));
    assert_eq!(split.label_count(), 8);
    assert_eq!(split.phi_parent(1, 2), 7);
    assert_eq!(split.phi_parent(1, 3), 7);
    assert_eq!(split.phi_parent(2, 4), 2);
    // The header's own predecessors still name the header's label.
    assert_eq!(split.phi_parent(0, 1), 0);
    assert_eq!(split.phi_parent(4, 1), 6);
    // do { if (s0 != 0) s4 += 1; s4 += 1; } while (s4 != 8)
    // An if-then from the header into the latch block: the merge is the
    // arm that skips, so the latch's phi names the body label.
    let if_then = program(&[
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBF06_8000, // 4: s_cmp_eq_u32 s0, 0
        0xBF85_0001, // 8: s_cbranch_scc1 -> 16
        0x8004_8104, // 12: s_add_u32 s4, s4, 1
        0x8004_8104, // 16: s_add_u32 s4, s4, 1
        0xBF07_8804, // 20: s_cmp_lg_u32 s4, 8
        0xBF85_FFFA, // 24: s_cbranch_scc1 -> 4
        0xBF81_0000, // 28: s_endpgm
    ]);
    let split = plan(&if_then).expect("structured");
    assert_eq!(split.selection[1], Some(3));
    assert_eq!(split.phi_parent(1, 3), split.header_body[1].unwrap());
    // A loop header that is not a selection keeps one label per node.
    let counted = program(&[
        0xBE80_0380, // s_mov_b32 s0, 0
        0x8000_8100, // 4: s_add_u32 s0, s0, 1
        0xBF07_8400, // 8: s_cmp_lg_u32 s0, 4
        0xBF85_FFFD, // 12: s_cbranch_scc1 -> 4
        0xBF81_0000, // 16: s_endpgm
    ]);
    let plain = plan(&counted).expect("structured");
    assert_eq!(plain.header_body, [None, None, None]);
    assert_eq!(plain.label_count(), 4);
}

#[test]
fn a_loop_header_selection_that_reaches_the_loop_exit_uses_a_ladder() {
    // do { if (s0 != 0) { if (s1 == 0) break; } else s4 += 1; } while (..)
    // The header's arm X (word 28) can leave the loop, so its arms
    // reconverge only at the loop's merge and the header has no plain
    // selection merge inside the loop; it is deferred and lowered as a
    // split loop-header ladder.
    let breaking = program(&[
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBF06_8000, // 4: s_cmp_eq_u32 s0, 0
        0xBF85_0004, // 8: s_cbranch_scc1 -> 28
        0x8004_8104, // 12: s_add_u32 s4, s4, 1
        0xBF07_8304, // 16: s_cmp_lg_u32 s4, 3
        0xBF85_FFFB, // 20: s_cbranch_scc1 -> 4
        0xBF81_0000, // 24: s_endpgm
        0xBF06_8001, // 28: s_cmp_eq_u32 s1, 0
        0xBF85_FFFD, // 32: s_cbranch_scc1 -> 24
        0xBF82_FFFA, // 36: s_branch -> 16
    ]);
    let structured = plan(&breaking).expect("deferred breaking loop header");
    let h = structured.loops[0].header;
    assert!(structured.header_body[h].is_some(), "{structured:?}");
    assert!(structured.ladder_at[h].is_some(), "{structured:?}");
    assert_eq!(structured.selection[h], None);
}

#[test]
fn a_loop_header_selection_whose_arm_breaks_round_an_unconditional_latch_uses_a_ladder() {
    // for (;;) { if (s0 != 0) { if (s1 == 0) break; } s4 += 1; }
    // The latch jumps back unconditionally, so every path from the
    // header to the end of the program goes through the arm A that can
    // break. Neither arm has a contained plain selection merge inside
    // the loop, so the header is split and structured as a ladder.
    let if_then = program(&[
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBF06_8000, // 4: H: s_cmp_eq_u32 s0, 0
        0xBF85_0002, // 8: s_cbranch_scc1 -> T (20)
        0xBF06_8001, // 12: A: s_cmp_eq_u32 s1, 0
        0xBF85_0002, // 16: s_cbranch_scc1 -> M (28)
        0x8004_8104, // 20: T: s_add_u32 s4, s4, 1
        0xBF82_FFFA, // 24: s_branch -> H (4)
        0xBF81_0000, // 28: M: s_endpgm
    ]);
    let structured = plan(&if_then).expect("deferred unconditional-latch if_then");
    let h = structured.loops[0].header;
    assert!(structured.header_body[h].is_some(), "{structured:?}");
    assert!(structured.ladder_at[h].is_some(), "{structured:?}");
    assert_eq!(structured.selection[h], None);
    // The same with a diamond: the header's other arm B joins T.
    let diamond = program(&[
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBF06_8000, // 4: H: s_cmp_eq_u32 s0, 0
        0xBF85_0003, // 8: s_cbranch_scc1 -> B (24)
        0xBF06_8001, // 12: A: s_cmp_eq_u32 s1, 0
        0xBF85_0004, // 16: s_cbranch_scc1 -> M (36)
        0xBF82_0001, // 20: s_branch -> T (28)
        0x8004_8104, // 24: B: s_add_u32 s4, s4, 1
        0x8004_8104, // 28: T: s_add_u32 s4, s4, 1
        0xBF82_FFF8, // 32: s_branch -> H (4)
        0xBF81_0000, // 36: M: s_endpgm
    ]);
    let structured = plan(&diamond).expect("deferred unconditional-latch diamond");
    let h = structured.loops[0].header;
    assert!(structured.header_body[h].is_some(), "{structured:?}");
    assert!(structured.ladder_at[h].is_some(), "{structured:?}");
    assert_eq!(structured.selection[h], None);
}

#[test]
fn early_returns_that_share_an_end_block_use_a_ladder() {
    // if (s0 == 0) return; if (s1 == 0) return; store 5
    // Both branches jump to the one `s_endpgm` at 36. The planner
    // structures this acyclic DAG as a ladder so both paths share 36.
    let p = program(&[
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0007, // 4: s_cbranch_scc1 -> 36
        0xBF06_8001, // 8: s_cmp_eq_u32 s1, 0
        0xBF85_0005, // 12: s_cbranch_scc1 -> 36
        0x7E00_0285, // 16: v_mov_b32 v0, 5
        0x7E02_0280, // 20: v_mov_b32 v1, 0
        0xDC70_8000, // 24: global_store_dword v1, v0, s[2:3]
        0x0002_0001,
        0xBF81_0000, // 32: s_endpgm
        0xBF81_0000, // 36: s_endpgm (the shared early return)
    ]);
    let structured = plan(&p).expect("structured");
    assert_eq!(structured.ladders.len(), 1);
    assert_eq!(structured.ladders[0].entry, 0);
    let module = crate::spirv::emit_compute(&p, &empty_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("shared_early_returns_ladder", &module.words);
    // Two arms that each end the program, and are each reached only from
    // the branch, still plan as a plain selection: the second is the merge.
    let both_end = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::End,
        Exit::End,
    ]);
    assert_eq!(plan(&both_end).expect("structured").selection[0], Some(2));
}

#[test]
fn three_deep_nested_loops_get_their_own_continues() {
    // 0 -> 1 (outer header) -> 2 (middle) -> 3 (inner) or 4 (inner exit);
    // 4 -> 2; 5 -> 1 (outer latch); 6 ends. Each loop has one latch and
    // one outside successor, so the planner nests all three.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(2),
        Exit::Jump(1),
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    let n = p.blocks.len();
    let [outer, middle, inner] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert_eq!(outer.latches, [5]);
    assert_eq!((outer.header, outer.merge), (1, 6));
    assert_eq!(middle.latches, [4]);
    assert_eq!((middle.header, middle.merge), (2, 5));
    assert_eq!(inner.latches, [3]);
    assert_eq!((inner.header, inner.merge), (3, 4));
    assert_eq!(
        (
            outer.continue_node,
            middle.continue_node,
            inner.continue_node
        ),
        (7, 8, 9)
    );
    assert_eq!(plan.phi_parent(5, 1), n);
    assert_eq!(plan.phi_parent(4, 2), n + 1);
    assert_eq!(plan.phi_parent(3, 3), n + 2);
    let position = |node: Node| plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(position(Node::Continue(2)) < position(Node::Block(4)));
    assert!(position(Node::Block(4)) < position(Node::Continue(1)));
    assert!(position(Node::Continue(1)) < position(Node::Block(5)));
    assert!(position(Node::Block(5)) < position(Node::Continue(0)));
    assert!(position(Node::Continue(0)) < position(Node::Block(6)));
}

#[test]
fn a_loop_whose_header_is_the_entry_gets_an_entry_preheader() {
    // do { } while (c) at offset 0: the back edge targets the first block,
    // which spirv-val rejects ("First block ... is targeted by block").
    // `ir::build` refuses a machine branch to offset 0, but a hand-built
    // Program can start with its loop header; the plan emits one synthetic
    // entry block that branches to the original header (block 0).
    let p = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::Jump(0),
        Exit::End,
    ]);
    let entry_plan = plan(&p).expect("structured");
    let [lp] = &entry_plan.loops[..] else {
        panic!("{:?}", entry_plan.loops)
    };
    assert_eq!(lp.latches, [1]);
    assert_eq!((lp.header, lp.merge), (0, 2));
    assert_eq!(lp.continue_node, 3);
    assert!(entry_plan.entry_preheader);
    assert_eq!(
        entry_plan.nodes,
        [
            Node::Entry,
            Node::Block(0),
            Node::Block(1),
            Node::Continue(0),
            Node::Block(2)
        ]
    );
    assert_eq!(entry_plan.target(1, 0), Target::Continue(0));
    assert_eq!(Node::Entry.id(3, 1), 4);
    assert_eq!(entry_plan.nodes[0].id(3, 1), 4);

    // A self-loop at the entry is the same shape: the branch back to
    // block 0 is retargeted to the synthetic continue block.
    let self_loop = graph(&[
        Exit::Branch {
            taken: 0,
            not_taken: 1,
        },
        Exit::End,
    ]);
    let self_plan = plan(&self_loop).expect("structured");
    let [lp] = &self_plan.loops[..] else {
        panic!("{:?}", self_plan.loops)
    };
    assert_eq!(lp.latches, [0]);
    assert_eq!((lp.header, lp.merge), (0, 1));
    assert_eq!(
        self_plan.nodes,
        [
            Node::Entry,
            Node::Block(0),
            Node::Continue(0),
            Node::Block(1)
        ]
    );
    assert_eq!(self_plan.target(0, 0), Target::Continue(0));
}

#[test]
fn an_entry_loop_header_phi_keeps_the_plan() {
    // A header phi does not change the structure: the emitter adds the
    // synthetic entry as an extra predecessor (the register's value
    // before the loop) when it writes the OpPhi.
    let mut p = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::Jump(0),
        Exit::End,
    ]);
    p.blocks[0].phis.push(crate::ir::Phi {
        reg: crate::ir::Reg::S(4),
        value: crate::ir::Value(0),
        args: vec![crate::ir::Value(1)],
    });
    let entry_plan = plan(&p).expect("structured");
    assert!(entry_plan.entry_preheader);
    assert_eq!(entry_plan.loops[0].header, 0);
    assert_eq!(entry_plan.nodes[0], Node::Entry);
}

#[test]
fn an_irreducible_cycle_is_refused() {
    // 0 -> 1 or 2; 1 -> 2; 2 -> 1 or 3. The cycle 1 <-> 2 has two
    // entries, so no block dominates it and there is no loop header. An
    // unguarded branch back to 1 is not a loop back edge; refuse instead
    // of emitting a branch to an earlier block with no OpLoopMerge.
    let p = graph(&[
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
    let error = plan(&p).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                offset: 8,
                what: "irreducible control flow",
            }
        ),
        "{error:?}"
    );
}

#[test]
fn multi_latch_loops_and_exits_plan_correctly() {
    // Two latches (early continue 2 and bottom latch 3) share Continue(0)
    // ordered strictly after all latches and before lp.merge.
    let several_latches = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let several_plan = plan(&several_latches).expect("multi-latch loop");
    let [lp] = &several_plan.loops[..] else {
        panic!("{:?}", several_plan.loops)
    };
    assert_eq!((lp.header, lp.merge), (1, 4));
    assert_eq!(lp.latches, [2, 3]);
    assert_eq!(several_plan.back_loop(2, 1), Some(0));
    assert_eq!(several_plan.back_loop(3, 1), Some(0));
    assert_eq!(several_plan.phi_parent(2, 1), lp.continue_node);
    assert_eq!(several_plan.phi_parent(3, 1), lp.continue_node);
    let pos = |node: Node| several_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos(Node::Block(2)) < pos(Node::Continue(0)));
    assert!(pos(Node::Block(3)) < pos(Node::Continue(0)));
    assert!(pos(Node::Continue(0)) < pos(Node::Block(4)));

    // 3-latch loop (if/else-if/else continues: 2 -> {1, 3}; 3 -> {1, 4}; 4 -> 1).
    let three_latches = graph(&[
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
            taken: 1,
            not_taken: 4,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let three_plan = plan(&three_latches).expect("3-latch loop");
    assert_eq!(three_plan.loops[0].latches, [2, 3, 4]);
    assert_eq!(
        three_plan.loops[0].body,
        [false, true, true, true, true, false]
    );
    let pos3 = |node: Node| three_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos3(Node::Block(2)) < pos3(Node::Continue(0)));
    assert!(pos3(Node::Block(3)) < pos3(Node::Continue(0)));
    assert!(pos3(Node::Block(4)) < pos3(Node::Continue(0)));
    assert!(pos3(Node::Continue(0)) < pos3(Node::Block(5)));

    // Tail-duplicated latch: S (2) -> {A (3), B (4)}; A -> H (1); B -> H (1),
    // lowered via a ladder exiting to Continue(0).
    let ladder_latch = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(1),
        Exit::Jump(1),
        Exit::End,
    ]);
    let ladder_plan = plan(&ladder_latch).expect("ladder continue");
    assert_eq!(ladder_plan.loops[0].latches, [3, 4]);
    assert_eq!(ladder_plan.ladders.len(), 1);
    assert_eq!(ladder_plan.ladders[0].entry, 2);
    assert_eq!(ladder_plan.ladders[0].exits, [Target::Continue(0)]);
    let pos_l = |node: Node| ladder_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos_l(Node::Block(2)) < pos_l(Node::Continue(0)));
    assert!(pos_l(Node::Continue(0)) < pos_l(Node::Block(5)));

    // Nested multi-latch loops: outer (1) has latches [2, 6], inner (3) has [4, 5].
    let nested_multi = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 7,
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
            taken: 3,
            not_taken: 5,
        },
        Exit::Jump(3),
        Exit::Jump(1),
        Exit::End,
    ]);
    let nested_plan = plan(&nested_multi).expect("nested multi-latch");
    let [outer, inner] = &nested_plan.loops[..] else {
        panic!("{:?}", nested_plan.loops)
    };
    assert_eq!(outer.latches, [2, 6]);
    assert_eq!(inner.latches, [4, 5]);
    assert_eq!(nested_plan.back_loop(2, 1), Some(0));
    assert_eq!(nested_plan.back_loop(6, 1), Some(0));
    assert_eq!(nested_plan.back_loop(4, 3), Some(1));
    assert_eq!(nested_plan.back_loop(5, 3), Some(1));
    let pos_n = |node: Node| nested_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos_n(Node::Block(4)) < pos_n(Node::Continue(1)));
    assert!(pos_n(Node::Block(5)) < pos_n(Node::Continue(1)));
    assert!(pos_n(Node::Continue(1)) < pos_n(Node::Block(6)));
    assert!(pos_n(Node::Block(2)) < pos_n(Node::Continue(0)));
    assert!(pos_n(Node::Block(6)) < pos_n(Node::Continue(0)));
    assert!(pos_n(Node::Continue(0)) < pos_n(Node::Block(7)));

    // Multi-latch + multi-exit loop: latches [2, 4], outside exits [6, 5].
    let multi_exit = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Jump(1),
        Exit::Jump(6),
        Exit::End,
    ]);
    let me_plan = plan(&multi_exit).expect("multi-latch multi-exit");
    assert_eq!(me_plan.loops[0].latches, [2, 4]);
    assert!(me_plan.loops[0].synthetic);
    assert_eq!(me_plan.loops[0].successors, [6, 5]);
    let pos_me = |node: Node| me_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos_me(Node::Block(2)) < pos_me(Node::Continue(0)));
    assert!(pos_me(Node::Block(4)) < pos_me(Node::Continue(0)));
    assert!(pos_me(Node::Continue(0)) < pos_me(Node::Merge(me_plan.loops[0].merge)));

    // Entry-header (block 0) multi-latch loop.
    let entry_multi = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 0,
            not_taken: 2,
        },
        Exit::Jump(0),
        Exit::End,
    ]);
    let entry_plan = plan(&entry_multi).expect("entry-header multi-latch");
    assert!(entry_plan.entry_preheader);
    assert_eq!(entry_plan.loops[0].header, 0);
    assert_eq!(entry_plan.loops[0].latches, [1, 2]);
    assert_eq!(entry_plan.nodes[0], Node::Entry);
    assert_eq!(entry_plan.nodes[1], Node::Block(0));
    let pos_e = |node: Node| entry_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos_e(Node::Block(1)) < pos_e(Node::Continue(0)));
    assert!(pos_e(Node::Block(2)) < pos_e(Node::Continue(0)));
    assert!(pos_e(Node::Continue(0)) < pos_e(Node::Block(3)));

    // Two-level nested continue (#164): block 3 sits in inner loop 2 and
    // continues directly to outer header 1, while block 2 exits normally to 4
    // (direct outer latch). Inner loop 2 gets a synthetic multi-exit merge
    // routing 4 -> Block(4) and 1 -> Continue(0), with direct join at 4.
    let nested_continue = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 1,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let nc_plan = plan(&nested_continue).expect("2-level nested continue plans");
    assert_eq!(nc_plan.loops.len(), 2);
    assert_eq!(nc_plan.loops[0].header, 1);
    assert_eq!(nc_plan.loops[0].latches, [3, 4]);
    assert!(nc_plan.needs_continue_phis(0));
    assert_eq!(nc_plan.cross_back_loop(3, 1), Some(0));
    assert_eq!(nc_plan.back_loop(4, 1), Some(0));
    assert!(nc_plan.loops[1].synthetic);
    assert_eq!(nc_plan.loops[1].successors, [4, 1]);
    let inner_merge = nc_plan.loops[1].merge;
    assert_eq!(nc_plan.target(3, 1), Target::Merge(inner_merge));
    assert_eq!(nc_plan.exit_merge(3, 1), Some(inner_merge));
    let mb = nc_plan.merge_block(inner_merge);
    assert_eq!(mb.dispatch_targets, [Target::Block(4), Target::Continue(0)]);
    assert_eq!(mb.dispatch_merge, Some(Target::Block(4)));
    let pos_nc = |node: Node| nc_plan.nodes.iter().position(|&n| n == node).unwrap();
    assert!(pos_nc(Node::Merge(inner_merge)) < pos_nc(Node::Block(4)));
    assert!(pos_nc(Node::Block(4)) < pos_nc(Node::Continue(0)));
    assert!(pos_nc(Node::Continue(0)) < pos_nc(Node::Block(5)));

    // Single-exit inner loop whose sole exit is the immediate enclosing loop's
    // header: single synthetic merge routes `next = Target::Continue(0)` and
    // outer's single cross latch still allocates continue phis.
    let single_exit_nested_continue = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 1,
        },
        Exit::Jump(2),
        Exit::End,
    ]);
    let se_plan = plan(&single_exit_nested_continue).expect("single-exit nested continue plans");
    assert_eq!(se_plan.loops[0].latches, [2]);
    assert!(se_plan.needs_continue_phis(0));
    assert_eq!(se_plan.cross_back_loop(2, 1), Some(0));
    assert!(se_plan.loops[1].synthetic);
    assert_eq!(se_plan.loops[1].successors, [1]);
    let se_merge = se_plan.merge_block(se_plan.loops[1].merge);
    assert_eq!(se_merge.next, Target::Continue(0));
    assert_eq!(
        se_plan.nodes,
        vec![
            Node::Block(0),
            Node::Block(1),
            Node::Block(2),
            Node::Block(3),
            Node::Continue(1),
            Node::Merge(se_plan.loops[1].merge),
            Node::Continue(0),
            Node::Block(4),
        ]
    );

    // Entry-preheader (`outer.header == 0`) with single-exit inner continue.
    let entry_nested_continue = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 0,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let enc_plan = plan(&entry_nested_continue).expect("entry-preheader nested continue plans");
    assert!(enc_plan.entry_preheader);
    assert_eq!(enc_plan.loops[0].header, 0);
    assert_eq!(enc_plan.loops[0].latches, [1]);
    assert!(enc_plan.needs_continue_phis(0));
    assert_eq!(
        enc_plan.merge_block(enc_plan.loops[1].merge).next,
        Target::Continue(0)
    );

    // Split outer header (`header_body[1].is_some()`) with nested continue.
    let split_outer_nested_continue = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Jump(4),
        Exit::Jump(4),
        Exit::Branch {
            taken: 5,
            not_taken: 7,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 1,
        },
        Exit::Jump(5),
        Exit::End,
    ]);
    let sonc_plan =
        plan(&split_outer_nested_continue).expect("split outer header nested continue plans");
    assert!(sonc_plan.header_body[1].is_some());
    assert!(sonc_plan.needs_continue_phis(0));
    assert_eq!(
        sonc_plan.merge_block(sonc_plan.loops[1].merge).next,
        Target::Continue(0)
    );

    // Kept refusal: cross latch inside a ladder step stays fail-closed (#164).
    // Here block 4 is inside inner loop 2's ladder and continues to outer header 1.
    let nested_continue_size_inv = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(5),
        Exit::Branch {
            taken: 5,
            not_taken: 1,
        },
        Exit::Jump(2),
        Exit::End,
    ]);
    assert_eq!(
        refusal(&nested_continue_size_inv),
        "loop continue from nested loop"
    );

    // Kept refusal: >2-level nested continue (inner loop 3 nested inside mid
    // loop 2 nested inside outer loop 1, continuing directly to outer header 1)
    // stays fail-closed (#164).
    let three_level_continue = graph(&[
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
            taken: 4,
            not_taken: 1,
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
        refusal(&three_level_continue),
        "loop continue from nested loop"
    );

    // Two outside successors, both ending the program (#349): the loop
    // gets a synthetic merge whose dispatch ends the program.
    let two_exits = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::Jump(1),
        Exit::End,
        Exit::End,
    ]);
    let two_plan = plan(&two_exits).expect("structured");
    let [lp] = &two_plan.loops[..] else {
        panic!("{:?}", two_plan.loops)
    };
    assert!(lp.synthetic);
    assert_eq!(lp.successors, [4, 5]);
    // No outside successor at all: 1 -> 2 -> 1 never reaches an end.
    let no_exit = graph(&[Exit::Jump(1), Exit::Jump(2), Exit::Jump(1)]);
    assert_eq!(refusal(&no_exit), "loop without one exit");
}

#[test]
fn one_block_branching_to_several_successors_is_refused() {
    // 0 -> 1 (header); 1 -> {2, 3}; 2 -> {4, 5}; 3 -> 1 (latch); 4, 5 end.
    // Block 2 is in the loop only through the latch's predecessor
    // list (hand-built below, edge 2 -> 3 itself goes to neither
    // successor), so both of block 2's exits leave the loop: the
    // selector phi in the synthetic merge would need two operands
    // from one predecessor block (#349 round 2).
    let mut p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Jump(1),
        Exit::End,
        Exit::End,
    ]);
    p.blocks[3].preds = vec![2];
    assert_eq!(
        refusal(&p),
        "loop exit from one block to several successors"
    );
}

#[test]
fn an_arm_tail_that_is_another_loops_exit_chains_into_dispatch_x() {
    // 0 -> 1 (P, selection merge 8 = T); 2 is the multi-exit loop L
    // (successors T and 5); 5 is the nested single-exit synthetic
    // loop N whose exits to T go through N's own synthetic merge.
    // L's dispatch_x takes N's synthetic merge in `from_merges`
    // and chains N's merge to X1 (#389 Part 2c).
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 9,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 3,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 6,
        },
        Exit::Jump(7),
        Exit::Branch {
            taken: 5,
            not_taken: 8,
        },
        Exit::End,
        Exit::Jump(8),
    ]);
    let structured = plan(&p).expect("structured");
    let n_merge = structured.loops[1].merge;
    let x1 = structured
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.which == 0)
        .expect("dispatch_x");
    assert_eq!(structured.merge_block(n_merge).next, Target::Merge(x1.node));
    assert_eq!(x1.from_merges, vec![n_merge]);
}

#[test]
fn sequential_inner_loops_exiting_enclosing_loop_plan_while_multi_exit_outer_stays_refused() {
    // Two sequential inner loops L (header 2) and N (header 5) inside an
    // ordinary single-exit enclosing loop Lp (merge T = 8) now plan cleanly
    // under #188: both route their outer exit directly to Lp.merge (8).
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 8,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 3,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 6,
        },
        Exit::Jump(7),
        Exit::Branch {
            taken: 5,
            not_taken: 9,
        },
        Exit::End,
        Exit::Jump(1),
    ]);
    let structured = plan(&p).expect("sequential 2-level outer-exit loops plan");
    assert_eq!(structured.loops.len(), 3);
    assert_eq!(
        structured
            .merge_block(structured.loops[1].merge)
            .dispatch_targets,
        vec![Target::Block(8), Target::Block(5)]
    );
    assert_eq!(
        structured
            .merge_block(structured.loops[2].merge)
            .dispatch_targets,
        vec![Target::Block(8), Target::Block(9)]
    );

    // Multi-exit synthetic enclosing loop stays refused fail-closed when an
    // inner loop escapes directly to one of the outer loop's exits.
    let multi_exit_outer = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 10,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 3,
        },
        Exit::Jump(4),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 8,
            not_taken: 6,
        },
        Exit::Jump(7),
        Exit::Branch {
            taken: 5,
            not_taken: 9,
        },
        Exit::End,
        Exit::Branch {
            taken: 1,
            not_taken: 8,
        },
        Exit::End,
    ]);
    assert_eq!(
        refusal(&multi_exit_outer),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn two_multi_exit_loops_sharing_a_join_nest_with_inner_dispatch_x() {
    // Loops A (header 1) and B (header 5) share the join T = 8, and
    // B falls through to A (7 -> 1). B's header dominates T, while
    // A's header does not, so A allocates a synthetic dispatch_x in
    // front of T and B declares T directly (#389 Part 2c).
    let p = graph(&[
        Exit::Jump(5),
        Exit::Branch {
            taken: 8,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 8,
        },
        Exit::Jump(8),
        Exit::Branch {
            taken: 8,
            not_taken: 6,
        },
        Exit::Branch {
            taken: 7,
            not_taken: 9,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 1,
        },
        Exit::End,
        Exit::Jump(8),
    ]);
    let structured = plan(&p).expect("structured");
    let x_a = structured
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.which == 0)
        .expect("inner dispatch_x");
    assert_eq!(x_a.next, Target::Block(8));
    assert_eq!(
        structured
            .merge_block(structured.loops[1].merge)
            .dispatch_merge,
        Some(Target::Block(8))
    );
}

#[test]
fn a_2_level_loop_whose_sole_exit_is_owned_by_an_inner_loop_plans() {
    // 0 -> 1 (outer header) -> 2 (inner header); 2 -> {4 end, 3};
    // 3 (inner latch) -> {2 back, 5}; 5 -> 1 (outer latch). The
    // outer loop's only raw exit (2 -> 4) originates in an immediate
    // child loop and targets one unique outside block `4`.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Jump(2),
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::End,
        Exit::Jump(1),
    ]);
    let structured = plan(&p).expect("2-level nested exit must plan");
    assert_eq!(structured.loops.len(), 2);
    let outer = &structured.loops[0];
    let inner = &structured.loops[1];
    assert_eq!(outer.header, 1);
    assert!(!outer.synthetic);
    assert_eq!(outer.merge, 4);
    assert_eq!(outer.after, 4);
    assert_eq!(outer.successors, vec![4]);
    assert_eq!(inner.header, 2);
    assert!(inner.synthetic);
    assert_eq!(inner.successors, vec![4, 5]);
    let inner_merge = structured.merge_block(inner.merge);
    assert_eq!(
        inner_merge.dispatch_targets,
        vec![Target::Block(4), Target::Block(5)]
    );
}

#[test]
fn a_3_level_loop_whose_exit_is_owned_by_a_depth_3_inner_loop_is_refused() {
    // 0 -> 1 (L0) -> 2 (L1) -> 3 (L2); 3 -> {5 (End), 4}; 4 -> {3, 6};
    // 6 -> {2, 7}; 7 -> 1. L0's sole raw exit (3 -> 5) originates at
    // depth 3 (not an immediate child of L0) and must stay fail-closed.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Jump(2),
        Exit::Jump(3),
        Exit::Branch {
            taken: 5,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 6,
        },
        Exit::End,
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Jump(1),
    ]);
    assert_eq!(refusal(&p), "loop exit owned by a nested loop");
}

#[test]
fn a_2_level_loop_with_multiple_inherited_exits_is_refused() {
    // 0 -> 1 (outer) -> 2 (inner); 2 -> {4 (End), 3}; 3 -> {5 (End), 6};
    // 6 -> {2, 7}; 7 -> 1. Both raw outer exits originate in L_inner but
    // target two distinct outside blocks (4 and 5) -> fail-closed.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Jump(2),
        Exit::Branch {
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 5,
            not_taken: 6,
        },
        Exit::End,
        Exit::End,
        Exit::Branch {
            taken: 2,
            not_taken: 7,
        },
        Exit::Jump(1),
    ]);
    assert_eq!(refusal(&p), "loop exit owned by a nested loop");
}

#[test]
fn an_infinite_nested_loop_without_exits_is_refused_as_no_exit() {
    // 0 -> 1 (outer) -> 2 (inner); 2 -> {2, 3}; 3 -> 1. Zero raw exits.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Jump(2),
        Exit::Branch {
            taken: 2,
            not_taken: 3,
        },
        Exit::Jump(1),
    ]);
    assert_eq!(refusal(&p), "loop without one exit");
}

#[test]
fn escaping_inner_loop_in_in_loop_selection_plans_with_unreachable_selection_merge() {
    // Shape 1B: 0 -> 1 (outer) -> 2 (gate) -> {3 (inner), 5 (outer latch)};
    // 3 -> {6 (End), 4}; 4 -> {3 (inner back), 7 (inner done)};
    // 7 -> 1 (outer latch); 5 -> 1 (outer latch); 6: End.
    // L_inner is nested inside L_outer.body inside gate's arm, owns L_outer's
    // sole raw exit (3 -> 6), and gets a synthetic merge distinct from L_outer's.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Jump(2),
        Exit::Branch {
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 7,
        },
        Exit::Jump(1),
        Exit::End,
        Exit::Jump(1),
    ]);
    let structured = plan(&p).expect("Shape 1B must plan");
    assert_eq!(structured.loops.len(), 2);
    let outer = &structured.loops[0];
    let inner = &structured.loops[1];
    assert_eq!(outer.header, 1);
    assert!(!outer.synthetic);
    assert_eq!(outer.merge, 6);
    assert!(outer.body[3] && outer.body[4]);
    assert_eq!(inner.header, 3);
    assert!(inner.synthetic);
    assert_ne!(inner.merge, outer.merge);
    assert_eq!(inner.successors, vec![6, 7]);
    let sel_node = structured.selection[2].expect("gate needs selection merge");
    assert!(structured.merge_block(sel_node).to_unreachable);
}

#[test]
fn single_successor_escaping_inner_loop_is_forced_synthetic_and_wired() {
    // Any 2-level natural inner loop inside `L_outer.body` must have a path back
    // to `L_outer`'s latch, so a single-successor escaping inner loop arises
    // only when a depth-3 child loop owns that back-path while `L_inner` owns
    // the sole edge `(2, 6)` leaving `L_outer`. Test `discover_loops` directly
    // to pin the forced `inner.synthetic = true` guard (`VUID-StandaloneSpirv-
    // OpLoopMerge-04651`) and `next`/`from_merges`/`exit_parent` wiring for
    // both ordinary and preheader-bypass synthetic outer loops.
    let discover = |p: &Program| {
        let blocks = &p.blocks;
        let n = blocks.len();
        let entry_preheader = blocks.iter().any(|b| b.exit.successors().contains(&0));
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
        loops::discover_loops(blocks, entry_preheader, &index, &dominates)
            .expect("discover_loops must succeed")
    };

    // 1. Ordinary outer loop (header 1, merge 6) enclosing single-successor
    //    inner loop (header 2, sole attributed exit 6, dominates(2, 6) == true).
    let ordinary = graph(&[
        Exit::Jump(1),
        Exit::Jump(2),
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let disc = discover(&ordinary);
    assert_eq!(disc.loops.len(), 3);
    let outer = &disc.loops[0];
    let inner = &disc.loops[1];
    assert_eq!(outer.header, 1);
    assert!(!outer.synthetic);
    assert_eq!(outer.merge, 6);
    assert_eq!(outer.successors, vec![6]);
    assert_eq!(inner.header, 2);
    assert_eq!(inner.successors, vec![6]);
    assert!(inner.synthetic, "single-exit escaping inner must be forced synthetic");
    assert_ne!(inner.merge, outer.merge);
    let s_inner = disc
        .merges
        .iter()
        .find(|m| m.node == inner.merge)
        .expect("S_inner merge");
    assert_eq!(s_inner.next, Target::Block(6));
    assert_eq!(disc.exit_parent.get(&(2, 6)), Some(&inner.merge));

    // 2. Preheader-bypass synthetic single-exit outer loop (`0 -> {1, 6}`):
    //    `S_inner.next` chains into `Target::Merge(S_outer)`, `S_outer.from_merges`
    //    contains `S_inner`, and `exit_parent[(2, 6)]` resolves to `S_outer`.
    let synthetic_outer = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::Jump(2),
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Jump(1),
        Exit::End,
    ]);
    let disc_syn = discover(&synthetic_outer);
    let outer_syn = &disc_syn.loops[0];
    let inner_syn = &disc_syn.loops[1];
    assert!(outer_syn.synthetic);
    assert_eq!(outer_syn.successors, vec![6]);
    assert!(inner_syn.synthetic);
    assert_eq!(inner_syn.successors, vec![6]);
    assert_ne!(inner_syn.merge, outer_syn.merge);
    let s_outer = disc_syn
        .merges
        .iter()
        .find(|m| m.node == outer_syn.merge)
        .expect("S_outer merge");
    let s_inner_syn = disc_syn
        .merges
        .iter()
        .find(|m| m.node == inner_syn.merge)
        .expect("S_inner merge");
    assert_eq!(s_inner_syn.next, Target::Merge(outer_syn.merge));
    assert_eq!(s_outer.from_merges, vec![inner_syn.merge]);
    assert_eq!(disc_syn.exit_parent.get(&(2, 6)), Some(&outer_syn.merge));
}

#[test]
fn single_successor_escaping_inner_under_multi_exit_outer_is_refused() {
    // Multi-exit outer loop (header 1, exits [7, 6]) enclosing a single-
    // successor inner loop (header 2, sole attributed exit [6], dominates(2, 6)
    // == true): `discover_loops` forces `L_inner.synthetic = true` and wires
    // `S_inner` into `S_outer.from_merges`, and `analyze_multi_exit_loops`
    // refuses `S_outer` at header 1 (offset 4) as `"loop exit dispatch does not nest"`.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 7,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 6,
            not_taken: 3,
        },
        Exit::Branch {
            taken: 4,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 2,
        },
        Exit::Branch {
            taken: 1,
            not_taken: 6,
        },
        Exit::End,
        Exit::End,
    ]);
    let blocks = &p.blocks;
    let n = blocks.len();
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
    let disc = loops::discover_loops(blocks, false, &index, &dominates)
        .expect("discover_loops succeeds before dispatch refusal");
    assert!(disc.loops[0].synthetic);
    assert_eq!(disc.loops[0].successors, vec![7, 6]);
    assert!(disc.loops[1].synthetic);
    assert_eq!(disc.loops[1].successors, vec![6]);
    let s_outer = disc
        .merges
        .iter()
        .find(|m| m.node == disc.loops[0].merge)
        .expect("S_outer");
    assert_eq!(s_outer.from_merges, vec![disc.loops[1].merge]);

    let err = plan(&p).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                offset: 4,
                what: "loop exit dispatch does not nest",
            }
        ),
        "expected S_outer (offset 4) refusal, got {err:?}"
    );
}

#[test]
fn in_loop_multi_exit_inner_in_synthetic_outer_plans() {
    // Issue #82 acceptance test 1:
    // Outer loop L_outer (header = 1, synthetic multi-exit to [9, 6, 8] -> join = 10).
    // Inner loop L_inner (header = 3, latch = 4, successors = [7, 5] both in L_outer.body).
    // Both dispatch arms (5, 7) branch to Continue(outer) (1) or Merge(outer) (6 / 8).
    let p = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: outer loop header
            taken: 2,
            not_taken: 9,
        },
        Exit::Branch {
            // 2: outer body -> Continue(outer) or inner header 3
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            // 3: inner loop header -> inner exit 7 or inner latch 4
            taken: 7,
            not_taken: 4,
        },
        Exit::Branch {
            // 4: inner loop latch -> Continue(inner) or inner exit 5
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            // 5: inner dispatch arm A -> Continue(outer) or outer exit 6
            taken: 1,
            not_taken: 6,
        },
        Exit::Jump(10), // 6: outer exit -> outer join 10
        Exit::Branch {
            // 7: inner dispatch arm B -> Continue(outer) or outer exit 8
            taken: 1,
            not_taken: 8,
        },
        Exit::Jump(10), // 8: outer exit -> outer join 10
        Exit::Jump(10), // 9: outer exit -> outer join 10
        Exit::End,      // 10: outer join
    ]);
    let n = p.blocks.len();
    let structured = plan(&p).expect("in-loop multi-exit inner loop must plan");
    let outer_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 1)
        .expect("outer loop");
    let inner_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 3)
        .expect("inner loop");
    let outer = &structured.loops[outer_idx];
    let inner = &structured.loops[inner_idx];
    assert!(outer.synthetic);
    assert_eq!(outer.successors.len(), 3);
    assert!(inner.synthetic);
    assert_eq!(inner.successors, [7, 5]);
    let inner_merge = structured.merge_block(inner.merge);
    assert!(inner_merge.to_unreachable);
    assert_eq!(inner_merge.join, None);
    let Some(Target::Merge(x_inner)) = inner_merge.dispatch_merge else {
        panic!("expected unreachable dispatch_x: {inner_merge:?}");
    };
    let xm = structured.merge_block(x_inner);
    assert!(xm.dispatch_x);
    assert!(xm.to_unreachable);
    assert!(!xm.to_return);
    assert_eq!(xm.join, None);
    assert_eq!(xm.after, n);

    let arms = structured.loop_dispatch_arms(inner_idx);
    assert!(arms[5] && arms[7]);
    assert!(!arms[6] && !arms[8] && !arms[9] && !arms[10]);
    for b in 0..n {
        assert_eq!(
            structured.block_in_loop_dispatch_arms(inner_idx, b),
            arms[b],
            "arm membership mismatch at block {b}"
        );
    }

    let pos = |node: Node| {
        structured
            .nodes
            .iter()
            .position(|&x| x == node)
            .unwrap_or_else(|| panic!("node {node:?} missing from {:?}", structured.nodes))
    };
    assert!(pos(Node::Merge(inner.merge)) < pos(Node::Block(5)));
    assert!(pos(Node::Merge(inner.merge)) < pos(Node::Block(7)));
    assert!(pos(Node::Block(5)) < pos(Node::Merge(x_inner)));
    assert!(pos(Node::Block(7)) < pos(Node::Merge(x_inner)));
    assert!(pos(Node::Merge(x_inner)) < pos(Node::Continue(outer_idx)));
    assert!(pos(Node::Merge(x_inner)) < pos(Node::Merge(outer.merge)));
    assert!(pos(Node::Merge(outer.merge)) < pos(Node::Block(6)));
    assert!(pos(Node::Merge(outer.merge)) < pos(Node::Block(8)));
    assert!(pos(Node::Merge(outer.merge)) < pos(Node::Block(9)));
    assert!(pos(Node::Block(6)) < pos(Node::Block(10)));
}

#[test]
fn in_loop_multi_exit_inner_in_ordinary_outer_plans() {
    // Issue #82 acceptance test 2:
    // Ordinary single-exit outer loop (header = 1, merge = 6).
    // Inner multi-exit loop (header = 2, latch = 3, successors = [4, 5]).
    let p = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: ordinary outer header
            taken: 2,
            not_taken: 6,
        },
        Exit::Branch {
            // 2: inner header
            taken: 4,
            not_taken: 3,
        },
        Exit::Branch {
            // 3: inner latch
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            // 4: arm A -> Continue(outer) or Merge(outer)
            taken: 1,
            not_taken: 6,
        },
        Exit::Branch {
            // 5: arm B -> Continue(outer) or Merge(outer)
            taken: 1,
            not_taken: 6,
        },
        Exit::End, // 6: ordinary outer merge
    ]);
    let n = p.blocks.len();
    let structured = plan(&p).expect("ordinary outer with all-exit inner must plan");
    let outer_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 1)
        .expect("outer loop");
    let inner_idx = structured
        .loops
        .iter()
        .position(|lp| lp.header == 2)
        .expect("inner loop");
    assert!(!structured.loops[outer_idx].synthetic);
    assert_eq!(structured.loops[outer_idx].merge, 6);
    let inner_merge = structured.merge_block(structured.loops[inner_idx].merge);
    assert!(inner_merge.to_unreachable);
    let Some(Target::Merge(x_inner)) = inner_merge.dispatch_merge else {
        panic!("expected unreachable dispatch_x: {inner_merge:?}");
    };
    let xm = structured.merge_block(x_inner);
    assert!(xm.dispatch_x && xm.to_unreachable && !xm.to_return);
    assert_eq!(xm.join, None);
    assert_eq!(xm.after, n);
    let pos = |node: Node| structured.nodes.iter().position(|&x| x == node).unwrap();
    assert!(pos(Node::Block(4)) < pos(Node::Merge(x_inner)));
    assert!(pos(Node::Block(5)) < pos(Node::Merge(x_inner)));
    assert!(pos(Node::Merge(x_inner)) < pos(Node::Continue(outer_idx)));
    assert!(pos(Node::Merge(x_inner)) < pos(Node::Block(6)));
}

#[test]
fn in_loop_multi_exit_inner_refuses_bad_arm_exit_and_non_enclosing_escape() {
    // Issue #82 negative test (a): inner dispatch arm branches to an unrelated
    // block (9) inside outer.body (not outer.header, not in region, not exit).
    let unrelated_in_body = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: outer header
            taken: 2,
            not_taken: 8,
        },
        Exit::Branch {
            // 2: outer body -> inner header 3 or unrelated block 9
            taken: 3,
            not_taken: 9,
        },
        Exit::Branch {
            // 3: inner header
            taken: 7,
            not_taken: 4,
        },
        Exit::Branch {
            // 4: inner latch
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            // 5: arm A -> Continue(outer) or unrelated block 9 inside outer.body
            taken: 1,
            not_taken: 9,
        },
        Exit::Jump(10), // 6: outer exit
        Exit::Branch {
            // 7: arm B -> Continue(outer) or outer exit 6
            taken: 1,
            not_taken: 6,
        },
        Exit::Jump(10), // 8: outer exit
        Exit::Jump(1),  // 9: unrelated block in outer.body (shared with 2 and 5)
        Exit::End,      // 10: outer join
    ]);
    assert_eq!(refusal(&unrelated_in_body), "loop exit dispatch does not nest");

    // Issue #82 negative test (b): inner dispatch arm contains a nested loop
    // (6..=7) inside outer.body, and a block inside that nested loop escapes
    // directly out of outer.body (leaving the non-enclosing loop boundary 6).
    let escaping_nested = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: outer header
            taken: 2,
            not_taken: 9,
        },
        Exit::Branch {
            // 2: outer body -> Continue(outer) or inner header 3
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            // 3: inner header
            taken: 5,
            not_taken: 4,
        },
        Exit::Branch {
            // 4: inner latch
            taken: 3,
            not_taken: 8,
        },
        Exit::Jump(6), // 5: arm A enters nested loop 6..=7
        Exit::Branch {
            // 6: nested loop header (leaves directly to 10 outside outer.body!)
            taken: 7,
            not_taken: 10,
        },
        Exit::Branch {
            // 7: nested loop latch -> 6 or 10 (outside outer.body)
            taken: 6,
            not_taken: 10,
        },
        Exit::Branch {
            // 8: arm B -> Continue(outer) or outer exit 9
            taken: 1,
            not_taken: 9,
        },
        Exit::Jump(11), // 9: outer exit
        Exit::Jump(11), // 10: outer exit
        Exit::End,      // 11: outer join
    ]);
    assert_eq!(refusal(&escaping_nested), "loop exit dispatch does not nest");

    // Issue #82 negative test (c): a value defined in an inner dispatch arm
    // (block 5) is used in an unrelated block inside outer.body (block 1 =
    // outer header instruction read, not a phi arg for a region_any pred).
    let mut bad_liveness = graph(&[
        Exit::Jump(1), // 0: entry
        Exit::Branch {
            // 1: outer header (reads v_arm directly!)
            taken: 2,
            not_taken: 8,
        },
        Exit::Branch {
            // 2: outer body -> Continue(outer) or inner header 3
            taken: 1,
            not_taken: 3,
        },
        Exit::Branch {
            // 3: inner header
            taken: 7,
            not_taken: 4,
        },
        Exit::Branch {
            // 4: inner latch
            taken: 3,
            not_taken: 5,
        },
        Exit::Branch {
            // 5: arm A defines Value(10)
            taken: 1,
            not_taken: 6,
        },
        Exit::Jump(9), // 6: outer exit
        Exit::Branch {
            // 7: arm B -> Continue(outer) or outer exit 8
            taken: 1,
            not_taken: 8,
        },
        Exit::Jump(9), // 8: outer exit
        Exit::End,     // 9: outer join
    ]);
    let v_arm = Value(10);
    let mut def_inst = program(&[0xBE85_0380, 0xBF81_0000]).blocks[0].insts[0].clone();
    def_inst.reads.clear();
    def_inst.writes = vec![(Reg::S(5), v_arm)];
    bad_liveness.blocks[5].insts.push(def_inst);
    let mut use_inst = program(&[0xBE85_0305, 0xBF81_0000]).blocks[0].insts[0].clone();
    use_inst.reads = vec![(Reg::S(5), v_arm)];
    use_inst.writes.clear();
    bad_liveness.blocks[1].insts.push(use_inst);
    assert_eq!(refusal(&bad_liveness), "loop exit dispatch does not nest");
}

#[test]
fn a_zero_trip_preheader_that_bypasses_the_header_gets_a_synthetic_merge() {
    // 0 tests the loop before entering it (1) and jumps straight to the
    // block after it (4). That leaves 1 not dominating 4, which
    // OpLoopMerge needs, so the loop's merge is a synthetic block in
    // front of 4: the header's exit branches there and it branches on.
    let p = graph(&[
        Exit::Branch {
            taken: 1,
            not_taken: 4,
        },
        Exit::Branch {
            taken: 2,
            not_taken: 4,
        },
        Exit::Jump(3),
        Exit::Jump(1),
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic);
    assert_eq!(lp.after, 4);
    assert_eq!(plan.target(1, 4), Target::Merge(lp.merge));
    assert_eq!(plan.phi_parent(1, 4), lp.merge);
    assert_eq!(plan.target(0, 4), Target::Block(4));
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].after, 4);
    assert_eq!(plan.merges[0].next, Target::Block(4));
    assert_eq!(plan.merges[0].from_blocks, [1]);
}

#[test]
fn a_break_arm_that_leaves_the_loop_is_a_second_exit() {
    // 1 branches to 2 or 5 (the loop merge); 2 branches to 3 (break) or
    // 4 (latch); 3 -> 5; 4 -> 1. The break arm is outside the natural
    // loop (it cannot reach the latch), so the loop has two outside
    // successors, 5 (the join) and 3 (#349): the dispatch in the
    // synthetic merge reaches either, and 3 falls through to 5.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 2,
            not_taken: 5,
        },
        Exit::Branch {
            taken: 3,
            not_taken: 4,
        },
        Exit::Jump(5),
        Exit::Jump(1),
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert_eq!(lp.successors, [5, 3]);
    assert_eq!(plan.merges[0].join, Some(5));
}

#[test]
fn a_loop_header_may_branch_to_continue_and_merge() {
    // do { } while (c): the header is its own latch, so one arm is the
    // synthetic continue and the other is the merge. No selection merge
    // is needed; OpLoopMerge covers the conditional.
    let p = graph(&[
        Exit::Jump(1),
        Exit::Branch {
            taken: 1,
            not_taken: 2,
        },
        Exit::End,
    ]);
    let plan = plan(&p).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert_eq!(lp.latches, [1]);
    assert_eq!((lp.header, lp.merge), (1, 2));
    assert_eq!(plan.selection[1], None);
    assert_eq!(plan.target(1, 1), Target::Continue(0));
    assert_eq!(plan.target(1, 2), Target::Block(2));
}

#[test]
fn empty_blocks_form_a_chain_and_unreachable_blocks_are_refused() {
    let p = graph(&[Exit::Jump(1), Exit::Jump(2), Exit::End]);
    let structured = plan(&p).expect("structured");
    assert_eq!(
        structured.nodes,
        [Node::Block(0), Node::Block(1), Node::Block(2)]
    );
    let module = crate::spirv::emit_compute(&p, &empty_io(), 0, [1, 1, 1]).expect("emit");
    let labels = opcode_count(&module.words, 248);
    let branches = opcode_count(&module.words, 249);
    assert_eq!((labels, branches), (3, 2));
    dump_module("empty_block_chain", &module.words);

    // 0 -> 1 (end); 2 has no predecessors and can never execute.
    let unreachable = graph(&[Exit::Jump(1), Exit::End, Exit::End]);
    let error = plan(&unreachable).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                offset: 0,
                what: "unreachable block",
            }
        ),
        "{error:?}"
    );
}

fn empty_io() -> crate::io::Io {
    crate::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn opcode_count(words: &[u32], opcode: u32) -> usize {
    let mut count = 0;
    let mut index = 5;
    while index < words.len() {
        let word = words[index];
        let length = (word >> 16) as usize;
        if word & 0xffff == opcode {
            count += 1;
        }
        index += length;
    }
    count
}

/// Write an emitted module for the local `spirv-val` pass. CI has no
/// Vulkan SDK, so this is opt-in through the environment; the tests
/// themselves assert the structure and refusals.
fn dump_module(name: &str, words: &[u32]) {
    // One dump name per emitted module in this process: writing the same
    // name with different words races the parallel test runner, so fail
    // at once and name the collision. Rewriting the same words under the
    // same name is the same module, already dumped, and is skipped.
    enum Seen {
        Fresh,
        Same,
        Different,
    }
    let seen = {
        static SEEN: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>> =
            std::sync::Mutex::new(std::collections::BTreeMap::new());
        let mut seen = SEEN.lock().expect("dump seen");
        match seen.get(name) {
            Some(previous) if previous.as_slice() == words => Seen::Same,
            Some(_) => Seen::Different,
            None => {
                seen.insert(name.to_string(), words.to_vec());
                Seen::Fresh
            }
        }
    };
    match seen {
        Seen::Same => return,
        Seen::Different => panic!(
            "SPIR-V dump name `{name}.spv` written twice with different modules in one process; \
             make the dump name unique per emitted module"
        ),
        Seen::Fresh => {}
    }
    let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("dump directory");
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
    std::fs::write(path, bytes).expect("dump module");
}

fn graph(exits: &[Exit]) -> Program {
    let mut blocks: Vec<Block> = exits
        .iter()
        .enumerate()
        .map(|(b, &exit)| Block {
            offset: b * 4,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit,
        })
        .collect();
    for block in 0..blocks.len() {
        for successor in blocks[block].exit.successors() {
            blocks[successor].preds.push(block);
        }
    }
    Program {
        wave64: false,
        vgprs: 256,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks,
        inputs: Vec::new(),
    }
}
