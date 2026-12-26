//! Synthetic selection merges (#355, #375, #368, #369) and virtual-exit selections.

use super::*;

/// The `branches` demo's sixth program (the words are duplicated in
/// `bin/branches.rs`): the reduced shape of #355 with values on every
/// edge. `s5` is live into the merge `M` from the direct outside edge
/// (`s0 == 0`, the initial value), from the selection at `B4` (the
/// break arm's value) and from its other arm `B6`.
fn selection_merge_demo_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_imm(5, 0),          // 0: s5 = 0
        s_mov_imm(4, 0),          // 1: s4 = 0
        s_cmp_eq_imm(0, 0),       // 2: B0: scc = (s0 == 0)
        s_cbranch_scc1(8),        // 3: -> M (12)
        s_cmp_eq_imm(1, 0),       // 4: H: scc = (s1 == 0)
        s_cbranch_scc1(12),       // 5: -> arm (18)
        s_add_u32_imm(5, 5, 2),   // 6: body: s5 += 2
        s_add_u32_imm(4, 4, 1),   // 7: s4 += 1
        s_cmp_lg_imm(4, 3),       // 8: scc = (s4 != 3)
        s_cbranch_scc1(-6),       // 9: -> H (4); falls through to B4
        s_cmp_eq_imm(4, 3),       // 10: B4: scc = (s4 == 3)
        s_cbranch_scc1(8),        // 11: -> B6 (20)
        s_add_u32_imm(5, 5, 50),  // 12: M: s5 += 50
    ];
    words.extend(STORE_S5);
    words.extend([
        S_ENDPGM,                // 17
        s_add_u32_imm(5, 5, 7),  // 18: arm: s5 += 7
        s_branch(-10),           // 19: -> B4 (10)
        s_add_u32_imm(5, 5, 30), // 20: B6: s5 += 30
        s_branch(-10),           // 21: -> M (12)
    ]);
    words
}

#[test]
fn a_selection_merge_in_front_of_a_shared_merge_after_a_multi_exit_loop_executes() {
    // #355 reduced shape: the loop (H/body) has the two outside
    // successors `arm` and `B4`, dispatched from its synthetic merge;
    // `B4`'s selection merges at `M`, which the entry branch also
    // reaches directly, so `B4` does not dominate `M` and no ladder
    // structures it (every ladder entry would step through the
    // synthetic dispatch). The synthetic selection merge in front of
    // `M` is the only new structure; it is dominated by `B4` and its
    // phis carry `s5` over `B4`'s two edges to `M`.
    let program = build(&selection_merge_demo_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let (header, m_block, arm6) = (at(40), at(48), at(80));
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(header));
    assert_eq!(merge.after, m_block);
    assert_eq!(merge.from_blocks, [header, arm6]);
    assert_eq!(plan.selection[header], Some(merge.node));
    assert!(plan.ladders.is_empty(), "no ladder structures it: {:?}", plan.ladders);
    assert_eq!(plan.loops[0].successors.len(), 2, "the multi-exit loop");
    let module = emit_split("selection_merge_multi_exit", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "direct outside edge");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(57), "break arm, direct edge");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(86), "latch exit through B6");
    assert_eq!(run_cfg_shader(&module, 3, 1), Some(86), "latch exit, s0 other");
}

#[test]
fn the_same_selection_without_the_loop_keeps_its_ladder_and_executes() {
    // The reduced shape with the back edge removed: a ladder already
    // structures this DAG, so #355 must not change its words (no
    // synthetic selection merge is allocated).
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_cmp_eq_imm(0, 0),       // 1: B0
        s_cbranch_scc1(8),        // 2: -> M (11)
        s_cmp_eq_imm(1, 0),       // 3: B1
        s_cbranch_scc1(2),        // 4: -> arm (7)
        s_add_u32_imm(5, 5, 2),   // 5: body arm
        s_branch(2),              // 6: -> B4 (9)
        s_add_u32_imm(5, 5, 7),   // 7: arm
        s_branch(0),              // 8: -> B4 (9)
        s_cmp_eq_imm(1, 1),       // 9: B4: scc = (s1 == 1)
        s_cbranch_scc1(6),        // 10: -> B6 (17)
        s_add_u32_imm(5, 5, 50),  // 11: M
    ];
    words.extend(STORE_S5);
    words.extend([
        S_ENDPGM,                // 16
        s_add_u32_imm(5, 5, 30), // 17: B6
        s_branch(-8),            // 18: -> M (11)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        !plan.merges.iter().any(|merge| merge.selection_x),
        "the ladder path is unchanged: {:?}",
        plan.merges
    );
    assert!(!plan.ladders.is_empty(), "a ladder structures it");
    let module = emit_split("selection_merge_no_loop_ladder", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "direct outside edge");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(57), "arm, direct edge");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(82), "body through B6");
    assert_eq!(run_cfg_shader(&module, 1, 2), Some(52), "body, direct edge");
}

#[test]
fn the_same_selection_after_a_one_successor_loop_keeps_its_ladder_and_executes() {
    // The reduced shape with a one-successor loop: the ladder steps
    // through the ordinary loop, so no synthetic selection merge is
    // allocated and the words are the ladder's.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: B0
        s_cbranch_scc1(6),        // 3: -> M (10)
        s_add_u32_imm(5, 5, 2),   // 4: H/body
        s_add_u32_imm(4, 4, 1),   // 5
        s_cmp_lg_imm(4, 3),       // 6
        s_cbranch_scc1(-4),       // 7: -> H (4)
        s_cmp_eq_imm(4, 3),       // 8: B4 (the loop's one successor)
        s_cbranch_scc1(6),        // 9: -> B6 (16)
        s_add_u32_imm(5, 5, 50),  // 10: M
    ];
    words.extend(STORE_S5);
    words.extend([
        S_ENDPGM,                // 15
        s_add_u32_imm(5, 5, 30), // 16: B6
        s_branch(-8),            // 17: -> M (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 1);
    assert!(!plan.loops[0].synthetic, "the one successor is dominated");
    assert!(
        !plan.merges.iter().any(|merge| merge.selection_x),
        "the ladder path is unchanged: {:?}",
        plan.merges
    );
    let module = emit_split("selection_merge_one_successor_ladder", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "direct outside edge");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(86), "loop exit through B6");
}

#[test]
fn a_selection_merge_after_a_synthetic_loop_merge_executes() {
    // #342's synthetic loop merge in front of the selection header:
    // `Pre` branches straight to `B4` and the loop also exits there,
    // so the loop's merge is synthetic and branches on to `B4`;
    // `B4`'s selection merges at `M`, which the entry branch reaches
    // directly. No ladder structures `B4` (every entry steps through
    // the synthetic loop), so it gets the synthetic selection merge.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: B0
        s_cbranch_scc1(9),        // 3: -> M (13)
        s_cmp_eq_imm(1, 0),       // 4: Pre
        s_cbranch_scc1(4),        // 5: -> B4 (10)
        s_add_u32_imm(5, 5, 2),   // 6: loop
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_lg_imm(4, 3),       // 8
        s_cbranch_scc1(-4),       // 9: -> loop (6)
        s_add_u32_imm(5, 5, 1),   // 10: B4: s5 += 1
        s_cmp_eq_imm(4, 3),       // 11
        s_cbranch_scc1(6),        // 12: -> B6 (19)
        s_add_u32_imm(5, 5, 50),  // 13: M
    ];
    words.extend(STORE_S5);
    words.extend([
        S_ENDPGM,                // 18
        s_add_u32_imm(5, 5, 30), // 19: B6
        s_branch(-8),            // 20: -> M (13)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.loops.iter().any(|lp| lp.synthetic && lp.successors.len() == 1),
        "the one-successor loop's merge is synthetic: {:?}",
        plan.loops
    );
    assert!(
        plan.merges.iter().any(|merge| merge.selection_x),
        "B4 gets a synthetic selection merge: {:?}",
        plan.merges
    );
    let module = emit_split("selection_merge_synthetic_loop", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "direct outside edge");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(51), "Pre straight to B4");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(87), "loop exit through B6");
}

#[test]
fn an_exec_guarded_selection_merge_after_a_multi_exit_loop_executes() {
    // The reduced shape with an EXEC guard in front of it: the guard
    // (`v_cmpx_eq_u32 s2, v0`, lanes whose thread id is the push key)
    // branches over the multi-exit loop straight to the shared merge
    // `M` when the mask is empty. Inside, `v1` writes are masked to
    // the key lane, the loop dispatches to its break arm or to `B4`,
    // and `B4`'s selection merges at `M` through the synthetic
    // selection merge; `M` restores EXEC before the store. `s3` is
    // the break condition.
    let words = [
        0x3404_0082u32,      // 0: v_lshlrev_b32 v2, 2, v0 (store offset)
        0xBE8C_047E,         // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,         // 2: v_mov_b32 v1, 0
        s_mov_imm(4, 0),     // 3: s_mov_b32 s4, 0
        0x7DA4_0002,         // 4: v_cmpx_eq_u32 s2, v0
        0xBF88_0008,         // 5: s_cbranch_execz -> M (14)
        0x7E02_0287,         // 6: H: v_mov_b32 v1, 7
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_eq_imm(3, 1),  // 8: scc = (s3 == 1)
        s_cbranch_scc1(8),   // 9: -> arm (18)
        s_cmp_lg_imm(4, 4),  // 10: latch: scc = (s4 != 4)
        s_cbranch_scc1(-6),  // 11: -> H (6)
        s_cmp_eq_imm(4, 4),  // 12: B4: scc = (s4 == 4)
        s_cbranch_scc1(6),   // 13: -> B6 (20)
        0xBEFE_040C,         // 14: M: s_mov_b64 exec, s[12:13]
        0xDC70_8000,         // 15: global_store_dword v2, v1, s[0:1]
        0x0000_0102,         // 16
        S_ENDPGM,            // 17
        0x7E02_0289,         // 18: arm: v_mov_b32 v1, 9
        s_branch(-8),        // 19: -> B4 (12)
        0x7E02_028B,         // 20: B6: v_mov_b32 v1, 11
        s_branch(-8),        // 21: -> M (14)
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.merges.iter().any(|merge| merge.selection_x),
        "B4 gets a synthetic selection merge: {:?}",
        plan.merges
    );
    let module = emit_compute(&program, &thread_id_io(&program), 4, [32, 1, 1]).expect("emit");
    dump_module("selection_merge_exec_guarded", &module.words);
    for (key, cond, lane_value) in [(12u32, 1u32, 9u32), (12, 0, 11), (1000, 1, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key, cond], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if key == 12 && lane == 12 { lane_value } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} cond {cond} lane {lane}"
            );
        }
    }
}

/// The `branches` demo's tenth program (the words are duplicated in
/// `bin/branches.rs`): two nested selections behind a multi-exit
/// loop sharing one merge `M` (#375). Entry reaches `M` directly;
/// the loop dispatches to its arm or to `Pre`; `Pre` -> `Mid` / `B`;
/// `Mid` (in `Pre`'s arm) -> `T1` / `T2`; `B`, `T1` and `T2` branch
/// to `M`. Both selections' post-dominator is `M` and neither
/// dominates it, and no ladder structures either (every entry would
/// step through the synthetic dispatch), so each gets a synthetic
/// merge, chained: `Mid`'s in front of `Pre`'s.
fn nested_selection_merge_demo_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(10),       // 3: -> M (14)
        s_cmp_eq_imm(1, 0),       // 4: LH
        s_cbranch_scc1(14),       // 5: -> arm (20)
        s_add_u32_imm(5, 5, 2),   // 6: body
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_lg_imm(4, 3),       // 8
        s_cbranch_scc1(-6),       // 9: -> LH (4); falls through to Pre
        s_cmp_eq_imm(4, 3),       // 10: Pre
        s_cbranch_scc1(10),       // 11: -> Mid (22)
        s_add_u32_imm(5, 5, 3),   // 12: B
        s_branch(0),              // 13: -> M (14)
        s_add_u32_imm(5, 5, 50),  // 14: M
    ];
    words.extend(STORE_S5); // 15..18
    words.extend([
        S_ENDPGM,                // 19
        s_add_u32_imm(5, 5, 7),  // 20: arm
        s_branch(-12),           // 21: -> Pre (10)
        s_cmp_eq_imm(0, 1),      // 22: Mid: scc = (s0 == 1), independent of Pre's s4 test
        s_cbranch_scc1(2),       // 23: -> T1 (26)
        s_add_u32_imm(5, 5, 20), // 24: T2
        s_branch(-12),           // 25: -> M (14)
        s_add_u32_imm(5, 5, 10), // 26: T1
        s_branch(-14),           // 27: -> M (14)
    ]);
    words
}

#[test]
fn nested_selections_sharing_an_arm_exit_chain_merges_and_execute() {
    let program = build(&nested_selection_merge_demo_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let (pre, mid, m_block, b_block, t1_block, t2_block) =
        (at(40), at(88), at(56), at(48), at(104), at(96));
    let node_of = |header: usize| {
        plan.merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (outer, inner) = (node_of(pre), node_of(mid));
    let outer_merge = plan.merge_block(outer);
    let inner_merge = plan.merge_block(inner);
    assert_eq!(outer_merge.after, m_block);
    assert_eq!(outer_merge.from_blocks, [b_block]);
    assert_eq!(outer_merge.from_merges, [inner]);
    assert_eq!(inner_merge.next, crate::cfg::Target::Merge(outer));
    let mut inner_from = inner_merge.from_blocks.clone();
    inner_from.sort_unstable();
    assert_eq!(inner_from, [t2_block, t1_block]);
    assert_eq!(plan.retarget.get(&(t1_block, m_block)), Some(&inner));
    assert_eq!(plan.exit_merge(t1_block, m_block), Some(outer));
    assert_eq!(plan.loops[0].successors.len(), 2, "the multi-exit loop");
    let module = emit_split("nested_selection_merges_chained", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 60),
        ((2, 0), 60),
        ((1, 1), 66),
        ((2, 1), 76),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn nested_selections_allocated_inner_first_chain_and_execute() {
    // The ancestor order of #375: Mid's block precedes Pre's in the
    // program, so the ladder retry allocates Mid's synthetic merge
    // first (fresh, in front of M). Pre's allocation then inserts
    // its merge after Mid's chain: Mid's merge branches to Pre's,
    // Pre's merge gains Mid's in `from_merges`, and M's phis name
    // Pre's merge for Mid's edges. Same values as the two-level
    // shape above (the break arm exits before the loop body).
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(7),        // 3: -> M (11)
        s_cmp_eq_imm(1, 0),       // 4: LH
        s_cbranch_scc1(11),       // 5: -> arm (17)
        s_add_u32_imm(5, 5, 2),   // 6: body
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_lg_imm(4, 3),       // 8
        s_cbranch_scc1(-6),       // 9: -> LH (4); fallthrough latch jump
        s_branch(14),             // 10: -> Pre (25)
        s_add_u32_imm(5, 5, 50),  // 11: M
    ];
    words.extend(STORE_S5); // 12..16
    words.extend([
        S_ENDPGM,                // 16
        s_add_u32_imm(5, 5, 7),  // 17: arm
        s_branch(6),             // 18: -> Pre (25)
        s_cmp_eq_imm(0, 1),      // 19: Mid: scc = (s0 == 1), independent of Pre's s4 test
        s_cbranch_scc1(2),       // 20: -> T1 (23)
        s_add_u32_imm(5, 5, 20), // 21: T2
        s_branch(-12),           // 22: -> M (11)
        s_add_u32_imm(5, 5, 10), // 23: T1
        s_branch(-14),           // 24: -> M (11)
        s_cmp_eq_imm(4, 3),      // 25: Pre
        s_cbranch_scc1(-8),      // 26: -> Mid (19)
        s_add_u32_imm(5, 5, 3),  // 27: B
        s_branch(-18),           // 28: -> M (11)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let node_of = |offset: usize| {
        let header = program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset");
        plan.merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (outer, inner) = (node_of(100), node_of(76));
    assert_eq!(
        plan.merge_block(inner).next,
        crate::cfg::Target::Merge(outer),
        "the inner merge was allocated first and now branches to the outer"
    );
    assert_eq!(plan.merge_block(outer).from_merges, [inner]);
    assert_eq!(plan.merge_block(outer).from_blocks.len(), 1, "only B");
    assert_eq!(plan.merge_block(inner).from_blocks.len(), 2, "T1 and T2");
    let t1 = program
        .blocks
        .iter()
        .position(|block| block.offset == 92)
        .expect("T1 at word 23");
    let m_block = program
        .blocks
        .iter()
        .position(|block| block.offset == 44)
        .expect("M at word 11");
    assert_eq!(plan.exit_merge(t1, m_block), Some(outer));
    let module = emit_split("nested_selection_merges_inner_first", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 60),
        ((2, 0), 60),
        ((1, 1), 66),
        ((2, 1), 76),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn three_nested_selections_sharing_a_merge_chain_and_execute() {
    // #375, three deep: entry -> M / multi-exit loop; the loop
    // dispatches to its break arm (s5 += 7, s4 = 0) or to L1 after
    // three passes (s5 = 6, s4 = 3). L1 -> L2 / B1 (+3); L2 (only on
    // the latch path) -> L3 / B2 (+20) on s0; L3 -> T1 (+10) / T2
    // (+30) on s1 (each level's condition is independent, so every
    // tail arm executes with a distinct value). Every level
    // merges at M, reached directly from the entry, and no ladder
    // structures any of them (every entry steps through the
    // dispatch), so the three synthetic merges chain innermost
    // first in emission order: L3's -> L2's -> L1's -> M.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(10),       // 3: -> M (14)
        s_cmp_eq_imm(1, 0),       // 4: LH
        s_cbranch_scc1(14),       // 5: -> arm (20)
        s_add_u32_imm(5, 5, 2),   // 6: body
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_lg_imm(4, 3),       // 8
        s_cbranch_scc1(-6),       // 9: -> LH (4); fallthrough to L1
        s_cmp_eq_imm(4, 3),       // 10: L1
        s_cbranch_scc1(10),       // 11: -> L2 (22)
        s_add_u32_imm(5, 5, 3),   // 12: B1
        s_branch(0),              // 13: -> M (14)
        s_add_u32_imm(5, 5, 50),  // 14: M
    ];
    words.extend(STORE_S5); // 15..19
    words.extend([
        S_ENDPGM,                // 19
        s_add_u32_imm(5, 5, 7),  // 20: arm
        s_branch(-12),           // 21: -> L1 (10)
        s_cmp_eq_imm(0, 1),      // 22: L2
        s_cbranch_scc1(2),       // 23: -> L3 (26)
        s_add_u32_imm(5, 5, 20), // 24: B2
        s_branch(-12),           // 25: -> M (14)
        s_cmp_eq_imm(1, 1),      // 26: L3: scc = (s1 == 1), independent of L2's s0 test
        s_cbranch_scc1(2),       // 27: -> T1 (30)
        s_add_u32_imm(5, 5, 30), // 28: T2
        s_branch(-16),           // 29: -> M (14)
        s_add_u32_imm(5, 5, 10), // 30: T1
        s_branch(-18),           // 31: -> M (14)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let node_of = |offset: usize| {
        let header = program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset");
        plan.merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (x1, x2, x3) = (node_of(40), node_of(88), node_of(104));
    assert_eq!(plan.merge_block(x3).next, crate::cfg::Target::Merge(x2));
    assert_eq!(plan.merge_block(x2).next, crate::cfg::Target::Merge(x1));
    assert_eq!(plan.merge_block(x1).from_merges, [x2]);
    assert_eq!(plan.merge_block(x2).from_merges, [x3]);
    let module = emit_split("nested_selection_merges_chained_three", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 60),
        ((2, 0), 60),
        ((2, 1), 76),
        ((1, 1), 66),
        ((1, 2), 86),
        ((3, 1), 76),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_whose_arm_the_dispatch_merge_takes_executes() {
    // The pre-loop branch declares J as its selection merge, so the
    // multi-exit loop's dispatch merge X1 stands in front of J. The
    // break arm A is itself a selection merging at J via S_A, which
    // chains into X1 (S_A -> X1 -> J) (#389 Part 2c).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(6),       // 3: -> J (10)
        s_cmp_eq_imm(1, 0),      // 4: H
        s_cbranch_scc1(10),      // 5: -> A (16)
        s_add_u32_imm(5, 5, 2),  // 6
        s_add_u32_imm(4, 4, 1),  // 7
        s_cmp_lg_imm(4, 3),      // 8
        s_cbranch_scc1(-6),      // 9: -> H (4)
        s_add_u32_imm(5, 5, 50), // 10: J
    ];
    words.extend(STORE_S5); // 11..14
    words.push(S_ENDPGM); // 15
    words.extend([
        s_cmp_eq_imm(4, 1),      // 16: A (selection header)
        s_cbranch_scc1(2),       // 17: -> T (20)
        s_add_u32_imm(5, 5, 20), // 18: A2
        s_branch(-10),           // 19: -> J (10)
        s_add_u32_imm(5, 5, 7),  // 20: T
        s_branch(-12),           // 21: -> J (10)
    ]);
    let program = build(&words, false);
    let module = emit_split("selection_arm_chained_into_dispatch_x", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50), "direct J");
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(70), "break arm A2");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56), "latch to J");
}

#[test]
fn a_selection_merge_inside_a_synthetic_loop_executes() {
    // #355 inside #354's scope: the loop is synthetic (the entry
    // branch skips straight to the block after it), its header also
    // branches straight to the inner selection's merge `Msel`, and
    // the inner selection at `Hsel` merges there too, so no ladder
    // in the loop scope structures it (every candidate either does
    // not dominate `Msel` or is the excluded header). The synthetic
    // selection merge inside the loop body carries `s5` over `Hsel`'s
    // two arm edges; the loop header's own split selection above it
    // is untouched.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0: s5 = 0
        s_mov_imm(4, 0),          // 1: s4 = 0
        s_cmp_eq_imm(0, 0),       // 2: entry: scc = (s0 == 0)
        s_cbranch_scc0(12),       // 3: -> After (16)
        s_add_u32_imm(5, 5, 1),   // 4: LH: s5 += 1
        s_cmp_eq_imm(1, 0),       // 5: scc = (s1 == 0)
        s_cbranch_scc1(6),        // 6: -> Msel (13)
        s_add_u32_imm(5, 5, 2),   // 7: LPre: s5 += 2
        s_branch(0),              // 8: -> Hsel (9)
        s_cmp_eq_imm(4, 0),       // 9: Hsel: scc = (s4 == 0)
        s_cbranch_scc1(11),       // 10: -> NArm (22)
        s_add_u32_imm(5, 5, 10),  // 11: Bsel: s5 += 10
        s_branch(0),              // 12: -> Msel (13)
        s_add_u32_imm(4, 4, 1),   // 13: Msel: s4 += 1
        s_cmp_lg_imm(4, 3),       // 14: scc = (s4 != 3)
        s_cbranch_scc1(-12),      // 15: -> LH (4)
        s_add_u32_imm(5, 5, 50),  // 16: After: s5 += 50
    ];
    words.extend(STORE_S5); // 17..20
    words.extend([
        S_ENDPGM,                // 21
        s_add_u32_imm(5, 5, 30), // 22: NArm: s5 += 30
        s_branch(-11),           // 23: -> Msel (13)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.loops[0].synthetic && plan.loops[0].successors.len() == 1,
        "the loop's merge is synthetic: {:?}",
        plan.loops
    );
    let header = program
        .blocks
        .iter()
        .position(|block| block.offset == 36)
        .expect("Hsel at word 9");
    assert!(
        plan.merges.iter().any(|merge| merge.selection_x
            && merge.selection_header == Some(header)),
        "Hsel gets a synthetic selection merge: {:?}",
        plan.merges
    );
    let module = emit_split("selection_merge_in_synthetic_loop", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50), "skip the loop");
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(53), "header straight to Msel");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(109), "through Hsel's arms");
}

#[test]
fn a_selection_merge_whose_arm_contains_a_direct_ladder_executes() {
    // `B4` (the multi-exit loop's join) gets a synthetic selection_x
    // merge in front of `M`, and its arm reaches `M` through `R` -> `M2`,
    // where `R -> {M2, F}; F -> {T1, T2}; T1, T2 -> M2` is a direct
    // ladder wholly inside `B4`'s `selection_region`.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(8),        // 3: -> M (12)
        s_cmp_eq_imm(1, 0),       // 4: LH
        s_cbranch_scc1(12),       // 5: -> arm (18)
        s_add_u32_imm(5, 5, 2),   // 6: body
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_lg_imm(4, 3),       // 8
        s_cbranch_scc1(-6),       // 9: -> LH (4); falls through to B4
        s_cmp_eq_imm(4, 3),       // 10: B4
        s_cbranch_scc1(8),        // 11: -> R (20)
        s_add_u32_imm(5, 5, 50),  // 12: M
    ];
    words.extend(STORE_S5); // 13..16
    words.extend([
        S_ENDPGM,                // 17
        s_add_u32_imm(5, 5, 7),  // 18: arm
        s_branch(-10),           // 19: -> B4 (10)
        s_cmp_eq_imm(1, 1),      // 20: R: scc = (s1 == 1)
        s_cbranch_scc0(4),       // 21: -> M2 (26)
        s_cmp_eq_imm(0, 2),      // 22: F: scc = (s0 == 2)
        s_cbranch_scc1(4),       // 23: -> T1 (28)
        s_add_u32_imm(5, 5, 30), // 24: T2
        s_branch(0),             // 25: -> M2 (26)
        s_add_u32_imm(5, 5, 20), // 26: M2
        s_branch(-16),           // 27: -> M (12)
        s_add_u32_imm(5, 5, 10), // 28: T1
        s_branch(-4),            // 29: -> M2 (26)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let b4 = program
        .blocks
        .iter()
        .position(|b| b.offset == 40)
        .expect("B4");
    let r = program
        .blocks
        .iter()
        .position(|b| b.offset == 80)
        .expect("R");
    let m2 = program
        .blocks
        .iter()
        .position(|b| b.offset == 104)
        .expect("M2");
    assert!(
        plan.merges
            .iter()
            .any(|m| m.selection_x && m.selection_header == Some(b4)),
        "B4 gets selection_x: {:?}",
        plan.merges
    );
    assert!(
        plan.ladders
            .iter()
            .any(|l| l.entry == r && l.exits == [crate::cfg::Target::Block(m2)]),
        "direct arm ladder at R exiting to M2: {:?}",
        plan.ladders
    );
    let module = emit_split("selection_arm_direct_ladder", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(57), "arm -> B4 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 2), Some(76), "R -> M2 -> M");
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(86),
        "R -> F -> T1 -> M2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(106),
        "R -> F -> T2 -> M2 -> M"
    );
}

/// The `branches` demo's eighth program (the words are duplicated in
/// `bin/branches.rs`): a selection whose arm is a synthetic loop
/// exiting straight to the selection's shared merge `M` (#368 B1).
/// `s5` is live into `M` from the direct outside edge (50), from the
/// loop arm (three passes of 2, then 50) and from the other arm (30,
/// then 50).
fn selection_arm_loop_to_merge_words() -> Vec<u32> {
    vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(8),        // 3: -> M (12)
        s_cmp_eq_imm(1, 0),       // 4: H: scc = (s1 == 0)
        s_cbranch_scc1(2),        // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30),  // 6: B: s5 += 30
        s_branch(4),              // 7: -> M (12)
        s_add_u32_imm(5, 5, 2),   // 8: LH: s5 += 2
        s_add_u32_imm(4, 4, 1),   // 9
        s_cmp_lg_imm(4, 3),       // 10
        s_cbranch_scc1(-4),       // 11: -> LH (8); fallthrough to M
        s_add_u32_imm(5, 5, 50),  // 12: M: s5 += 50
        0x7E00_0205,              // 13: STORE_S5
        0x7E02_0280,
        0xDC70_8000,
        0x0002_0001,
        S_ENDPGM, // 17
    ]
}

#[test]
fn a_selection_whose_arm_loop_exits_to_the_merge_executes() {
    // #368 B1: the loop in H's arm is synthetic (M is also reached
    // from the entry branch and from B), and its successor is M
    // itself. The loop merge chains into the synthetic selection
    // merge in front of M: the loop merge's `next` is the selection
    // merge, whose `from_merges` carries it, and M's phis name the
    // selection merge for the loop, B and header edges alike.
    let program = build(&selection_arm_loop_to_merge_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let (header, m_block, b_arm) = (at(16), at(48), at(24));
    assert!(
        plan.loops[0].synthetic && plan.loops[0].successors == [m_block],
        "the arm loop is synthetic with successor M: {:?}",
        plan.loops
    );
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(header));
    assert_eq!(merge.after, m_block);
    assert_eq!(merge.from_blocks, [b_arm]);
    assert_eq!(merge.from_merges, [plan.loops[0].merge]);
    assert_eq!(plan.selection[header], Some(merge.node));
    assert_eq!(
        plan.merge_block(plan.loops[0].merge).next,
        crate::cfg::Target::Merge(merge.node)
    );
    assert!(
        plan.ladders.is_empty(),
        "no ladder structures it: {:?}",
        plan.ladders
    );
    let module = emit_split("selection_nested_loop_to_merge", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 56),
        ((2, 0), 56),
        ((1, 1), 80),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

/// The `branches` demo's ninth program (the words are duplicated in
/// `bin/branches.rs`): a selection whose arm contains a synthetic
/// loop exiting to a block inside the arm (#368 B2). The loop is
/// synthetic because its successor `A` is also reached by skipping
/// the loop from `Pre`; `A` then takes the arm edge to the shared
/// merge `M`.
fn selection_arm_loop_inside_words() -> Vec<u32> {
    vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(12),       // 3: -> M (16)
        s_cmp_eq_imm(1, 0),       // 4: H: scc = (s1 == 0)
        s_cbranch_scc1(2),        // 5: -> Pre (8)
        s_add_u32_imm(5, 5, 30),  // 6: B: s5 += 30
        s_branch(8),              // 7: -> M (16)
        s_cmp_eq_imm(0, 1),       // 8: Pre: scc = (s0 == 1)
        s_cbranch_scc0(4),        // 9: -> A (14) when not taken
        s_add_u32_imm(5, 5, 2),   // 10: LH: s5 += 2
        s_add_u32_imm(4, 4, 1),   // 11
        s_cmp_lg_imm(4, 3),       // 12
        s_cbranch_scc1(-4),       // 13: -> LH (10); fallthrough to A
        s_add_u32_imm(5, 5, 10),  // 14: A: s5 += 10
        s_branch(0),              // 15: -> M (16)
        s_add_u32_imm(5, 5, 50),  // 16: M: s5 += 50
        0x7E00_0205,              // 17: STORE_S5
        0x7E02_0280,
        0xDC70_8000,
        0x0002_0001,
        S_ENDPGM, // 21
    ]
}

#[test]
fn a_selection_whose_arm_loop_exits_inside_the_arm_executes() {
    // #368 B2, one successor: the synthetic loop wholly inside H's
    // arm keeps its own merge (branching to A), and A takes the
    // direct arm edge to M through the synthetic selection merge.
    let program = build(&selection_arm_loop_inside_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let (header, m_block, a_block, b_block) = (at(16), at(64), at(56), at(24));
    assert!(
        plan.loops[0].synthetic && plan.loops[0].successors == [a_block],
        "the arm loop is synthetic with successor A: {:?}",
        plan.loops
    );
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.selection_header, Some(header));
    assert_eq!(merge.after, m_block);
    let mut from_blocks = merge.from_blocks.clone();
    from_blocks.sort_unstable();
    assert_eq!(from_blocks, [b_block, a_block]);
    assert!(merge.from_merges.is_empty(), "B2 chains nothing: {merge:?}");
    assert_eq!(
        plan.merge_block(plan.loops[0].merge).next,
        crate::cfg::Target::Block(a_block)
    );
    let module = emit_split("selection_nested_loop_inside_arm", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 66),
        ((2, 0), 60),
        ((1, 1), 80),
        ((2, 1), 80),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_whose_arm_multi_exit_loop_joins_inside_the_arm_executes() {
    // #368 B2, several successors: the loop in H's arm breaks to S1
    // (s0 == 1) or falls out to S2 at the latch, and both arms join
    // at J inside the arm, which takes the arm edge to M. The
    // dispatch selection stays inside the arm; only J -> M is
    // retargeted through the synthetic selection merge.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(14),       // 3: -> M (18)
        s_cmp_eq_imm(1, 0),       // 4: H
        s_cbranch_scc1(2),        // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30),  // 6: B
        s_branch(10),             // 7: -> M (18)
        s_add_u32_imm(5, 5, 2),   // 8: LH: s5 += 2
        s_add_u32_imm(4, 4, 1),   // 9
        s_cmp_eq_imm(0, 1),       // 10
        s_cbranch_scc1(12),       // 11: -> S1 (24)
        s_cmp_lg_imm(4, 3),       // 12: LH2
        s_cbranch_scc1(-6),       // 13: -> LH (8); fallthrough to S2
        s_add_u32_imm(5, 5, 10),  // 14: S2: s5 += 10
        s_branch(0),              // 15: -> J (16)
        s_add_u32_imm(5, 5, 5),   // 16: J: s5 += 5
        s_branch(0),              // 17: -> M (18)
        s_add_u32_imm(5, 5, 50),  // 18: M: s5 += 50
    ];
    words.extend(STORE_S5); // 19..23
    words.extend([
        S_ENDPGM,                // 23
        s_add_u32_imm(5, 5, 20), // 24: S1: s5 += 20
        s_branch(-10),           // 25: -> J (16)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2, "the multi-exit loop");
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(merge.from_merges.is_empty(), "B2 chains nothing: {merge:?}");
    let module = emit_split("selection_nested_loop_multi_inside_arm", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 1), 80),
        ((1, 0), 77),
        ((2, 0), 71),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_whose_arm_loop_contains_a_ladder_executes() {
    // #368 with #354 inside it: H's arm is a synthetic loop exiting
    // to M (B1), and the loop body carries the reduced ladder whose
    // arms reconverge at the latch. The ladder's edges reach the
    // selection merge through the loop merge's phis (the ladder
    // preds the loop merge carries), so the ladder is not a step of
    // the selection itself.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(16),       // 3: -> M (20)
        s_cmp_eq_imm(0, 1),       // 4: H: scc = (s0 == 1)
        s_cbranch_scc1(2),        // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30),  // 6: B
        s_branch(12),             // 7: -> M (20)
        s_add_u32_imm(5, 5, 1),   // 8: LH: s5 += 1
        s_branch(0),              // 9: -> B2 (10)
        s_cmp_eq_imm(1, 0),       // 10: B2
        s_cbranch_scc1(5),        // 11: -> L (17)
        s_cmp_eq_imm(4, 1),       // 12: X
        s_cbranch_scc1(1),        // 13: -> B4 (15)
        s_branch(2),              // 14: -> L (17)
        s_add_u32_imm(5, 5, 10),  // 15: B4: s5 += 10
        s_branch(0),              // 16: -> L (17)
        s_add_u32_imm(4, 4, 1),   // 17: L: s4 += 1
        s_cmp_lg_imm(4, 3),       // 18
        s_cbranch_scc1(-12),      // 19: -> LH (8); fallthrough to M
        s_add_u32_imm(5, 5, 50),  // 20: M: s5 += 50
    ];
    words.extend(STORE_S5); // 21..25
    words.push(S_ENDPGM); // 25
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic, "the loop merge is synthetic");
    assert_eq!(
        plan.ladders.len(),
        1,
        "the ladder in the loop body: {:?}",
        plan.ladders
    );
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.from_merges, [plan.loops[0].merge]);
    let module = emit_split("selection_nested_loop_ladder", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((2, 0), 80),
        ((2, 1), 80),
        ((1, 0), 53),
        ((1, 1), 63),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn nested_selections_a_loop_in_the_inner_arm_execute() {
    // Nested arms (#368): the outer selection's taken arm holds an
    // inner selection (entered from Pre, which also bypasses it
    // straight to the inner merge J), and the inner selection's
    // taken arm is a synthetic loop exiting to J (B1 for the inner
    // selection). The inner loop merge chains into the inner
    // selection merge in front of J, and J takes the outer arm edge
    // to M through the outer selection merge. Hin's condition reads
    // the extra push register s4 -- independent of Pre's s0 test
    // (round-1 finding 2), so Tin executes too; the loop counter is
    // s6 and the accumulator s7, stored through s[2:3] as usual.
    let mut words = vec![
        s_mov_imm(7, 0),          // 0: s7 = 0
        s_mov_imm(6, 0),          // 1: s6 = 0
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(16),       // 3: -> M (20)
        s_cmp_eq_imm(1, 0),       // 4: Hout
        s_cbranch_scc1(2),        // 5: -> Pre (8)
        s_add_u32_imm(7, 7, 30),  // 6: Bout
        s_branch(12),             // 7: -> M (20)
        s_cmp_eq_imm(0, 1),       // 8: Pre
        s_cbranch_scc0(8),        // 9: -> J (18) when not taken
        s_cmp_eq_imm(4, 1),       // 10: Hin: scc = (s4 == 1)
        s_cbranch_scc1(2),        // 11: -> LH (14)
        s_add_u32_imm(7, 7, 15),  // 12: Tin
        s_branch(4),              // 13: -> J (18)
        s_add_u32_imm(7, 7, 2),   // 14: LH: s7 += 2
        s_add_u32_imm(6, 6, 1),   // 15
        s_cmp_lg_imm(6, 3),       // 16
        s_cbranch_scc1(-4),       // 17: -> LH (14); fallthrough to J
        s_add_u32_imm(7, 7, 5),   // 18: J: s7 += 5
        s_branch(0),              // 19: -> M (20)
        s_add_u32_imm(7, 7, 50),  // 20: M: s7 += 50
    ];
    words.extend([0x7E00_0207, 0x7E02_0280, 0xDC70_8000, 0x0002_0001]); // STORE_S7
    words.push(S_ENDPGM); // 25
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let selections: Vec<_> = plan
        .merges
        .iter()
        .filter(|merge| merge.selection_x)
        .collect();
    assert_eq!(
        selections.len(),
        2,
        "inner and outer synthetic merges: {selections:?}"
    );
    assert!(
        selections
            .iter()
            .any(|merge| merge.from_merges == [plan.loops[0].merge]),
        "the inner selection chains the loop merge: {selections:?}"
    );
    let module = emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("selection_nested_loop_nested_arms", &module.words);
    const BASE: u64 = 0x1000_0000;
    for ((s0, s1, extra), expected) in [
        ((0u32, 0u32, 0u32), 50u32),
        ((0, 1, 1), 50),
        ((1, 1, 1), 80),
        ((2, 1, 0), 80),
        ((2, 0, 0), 55),
        ((1, 0, 0), 70),
        ((1, 0, 1), 61),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32, extra, 0],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(
            env.memory.get(&BASE).copied(),
            Some(expected),
            "s0={s0} s1={s1} extra={extra}"
        );
    }
}

#[test]
fn a_selection_whose_arm_loop_dispatches_to_the_merge_executes() {
    // B1 with a multi-successor dispatch: the loop in H's arm breaks
    // straight to M and otherwise falls out to S2 (which also
    // reaches M). Its dispatch_x chains into S_outer -> M (#389 Part 2c).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(12),      // 3: -> M (16)
        s_cmp_eq_imm(1, 0),      // 4: H
        s_cbranch_scc1(2),       // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30), // 6: B
        s_branch(8),             // 7: -> M (16)
        s_add_u32_imm(5, 5, 2),  // 8: LH
        s_add_u32_imm(4, 4, 1),  // 9
        s_cmp_eq_imm(0, 1),      // 10
        s_cbranch_scc1(4),       // 11: -> M (16)
        s_cmp_lg_imm(4, 3),      // 12: LH2
        s_cbranch_scc1(-6),      // 13: -> LH (8); fallthrough to S2
        s_add_u32_imm(5, 5, 10), // 14: S2
        s_branch(0),             // 15: -> M (16)
        s_add_u32_imm(5, 5, 50), // 16: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("selection_arm_loop_dispatches_to_merge", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "direct M");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(80), "other arm B");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(52), "dispatch break to M");
    assert_eq!(run_cfg_shader(&module, 2, 0), Some(66), "dispatch latch to S2");
}

#[test]
fn a_selection_whose_arm_loop_is_entered_from_outside_executes() {
    // The B2 program with the entry branch entering the arm loop
    // directly (word 3 retargeted from M to LH): Tier 2 structures
    // block 0 as a 1-exit ladder stepping through the shared-entry
    // single-exit synthetic loop to M (#435 S2).
    let mut words = selection_arm_loop_inside_words();
    words[3] = s_cbranch_scc1(6); // -> LH (10)
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    assert!(plan.loops[0].synthetic);
    let module = emit_split("selection_arm_loop_shared_entry", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(66), "0 -> LH -> A -> M");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(66), "0 -> LH -> A -> M");
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(80),
        "0 -> H -> B -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(66),
        "0 -> H -> Pre -> LH -> A -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(60),
        "0 -> H -> Pre -> A -> M"
    );
}

/// The `branches` demo's eleventh program (the words are duplicated in
/// `bin/branches.rs`): a selection whose arms never reconverge at a
/// real block (#369). `if (s0 == 0) goto B5; if (s1 == 0) goto Own;
/// do { s5 += 2; s4 += 1; } while (s4 != 3); Shared/ Own: store s5`
/// with the shared end also reached from `B5` (`s5 += 7`). The loop
/// is synthetic (its exit is the shared end), so no ladder structures
/// the header; the region end blocks branch to a returning synthetic
/// selection merge instead of returning themselves.
fn virtual_exit_demo_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_imm(5, 0),          // 0: s5 = 0
        s_mov_imm(4, 0),          // 1: s4 = 0
        s_cmp_eq_imm(0, 0),       // 2: B0: scc = (s0 == 0)
        s_cbranch_scc1(7),        // 3: -> B5 (11)
        s_cmp_eq_imm(1, 0),       // 4: P: scc = (s1 == 0)
        s_cbranch_scc1(13),       // 5: -> Own (19)
        s_add_u32_imm(5, 5, 2),   // 6: LH: s5 += 2
        s_add_u32_imm(4, 4, 1),   // 7: s4 += 1
        s_cmp_eq_imm(4, 3),       // 8: scc = (s4 == 3)
        s_cbranch_scc1(3),        // 9: -> Shared (13)
        s_branch(-5),             // 10: latch: -> LH (6)
        s_add_u32_imm(5, 5, 7),   // 11: B5: s5 += 7
        s_branch(0),              // 12: -> Shared (13)
        s_add_u32_imm(5, 5, 50),  // 13: Shared: s5 += 50
    ];
    words.extend(STORE_S5); // 14..18
    words.push(S_ENDPGM); // 18
    words.push(s_add_u32_imm(5, 5, 30)); // 19: Own: s5 += 30
    words.extend(STORE_S5); // 20..24
    words.push(S_ENDPGM); // 24
    words
}

#[test]
fn a_selection_whose_merge_is_the_virtual_exit_executes() {
    // Block 0's arms meet only at the virtual exit: the shared end
    // (reached from the synthetic loop in one arm and from the jump
    // arm) and the own end (block 1's other successor). Block 1's
    // own selection merges at the loop header, as a plain selection;
    // block 0 gets the returning synthetic merge, and each end
    // block's store stays in that block, before its branch to it.
    let program = build(&virtual_exit_demo_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x && merge.to_return)
        .expect("a returning synthetic selection merge");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    assert_eq!(merge.selection_header, Some(at(0)));
    // Only Shared branches to it: Own sits in block 1's arm (whose
    // merge is the loop header), so it keeps its own return.
    assert_eq!(merge.from_blocks, [at(52)], "Shared only");
    assert_eq!(plan.return_merge(at(52)), Some(merge.node));
    assert_eq!(plan.return_merge(at(76)), None, "Own keeps its return");
    assert!(plan.ladders.is_empty(), "no ladder: {:?}", plan.ladders);
    let module = emit_split("virtual_exit_selection_merge", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(57), "B5 arm to Shared");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(57), "B5 arm, s1 other");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(30), "block 1 to Own");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(56), "loop exit to Shared");
}

#[test]
fn a_selection_with_a_loop_exiting_to_the_merge_in_both_arms_executes() {
    // Round-1 finding 2 (emitted + executed form of the both-arms
    // graph test): each arm is a synthetic loop exiting straight to
    // the shared merge M, so the selection merge has no direct arm
    // blocks and both loop merges chain into it.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(7),        // 3: -> M (11)
        s_cmp_eq_imm(1, 0),       // 4: H
        s_cbranch_scc1(1),        // 5: -> LH1 (7)
        s_branch(10),             // 6: -> LH2 (17)
        s_add_u32_imm(5, 5, 2),   // 7: LH1: s5 += 2
        s_add_u32_imm(4, 4, 1),   // 8
        s_cmp_lg_imm(4, 3),       // 9
        s_cbranch_scc1(-4),       // 10: -> LH1 (7); fallthrough to M
        s_add_u32_imm(5, 5, 50),  // 11: M: s5 += 50
    ];
    words.extend(STORE_S5); // 12..16
    words.extend([
        S_ENDPGM,                 // 16
        s_add_u32_imm(5, 5, 10),  // 17: LH2: s5 += 10
        s_add_u32_imm(4, 4, 1),   // 18
        s_cmp_eq_imm(4, 3),       // 19
        s_cbranch_scc1(-10),      // 20: -> M (11) when done (direct exit edge)
        s_branch(-5),             // 21: latch -> LH2 (17)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2, "one loop per arm: {:?}", plan.loops);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x && !merge.to_return)
        .expect("a synthetic selection merge");
    assert!(merge.from_blocks.is_empty(), "no direct arm blocks: {merge:?}");
    let mut loop_merges: Vec<usize> = plan.loops.iter().map(|lp| lp.merge).collect();
    loop_merges.sort_unstable();
    assert_eq!(merge.from_merges, loop_merges);
    let module = emit_split("selection_nested_loop_both_arms", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 56),
        ((1, 1), 80),
        ((2, 1), 80),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn nested_selections_in_middle_last_block_order_execute() {
    // Round-1 finding 1, value form: three nested selections sharing
    // M behind a multi-exit loop, laid out H3 < H1 < H2 in block
    // order (H3's block at word 19 precedes H1 at 25 and H2 at 29),
    // with independent conditions per level (L1 on s4, L2 on s0, L3
    // on s1) so every tail arm executes.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(7),        // 3: -> M (11)
        s_cmp_eq_imm(1, 0),       // 4: LH
        s_cbranch_scc1(11),       // 5: -> arm (17)
        s_add_u32_imm(5, 5, 2),   // 6: body
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_lg_imm(4, 3),       // 8
        s_cbranch_scc1(-6),       // 9: -> LH (4); fallthrough latch jump
        s_branch(14),             // 10: -> H1 (25)
        s_add_u32_imm(5, 5, 50),  // 11: M
    ];
    words.extend(STORE_S5); // 12..16
    words.extend([
        S_ENDPGM,                // 16
        s_add_u32_imm(5, 5, 7),  // 17: arm
        s_branch(6),             // 18: -> H1 (25)
        s_cmp_eq_imm(1, 1),      // 19: H3: scc = (s1 == 1)
        s_cbranch_scc1(2),       // 20: -> T1 (23)
        s_add_u32_imm(5, 5, 30), // 21: T2
        s_branch(-12),           // 22: -> M (11)
        s_add_u32_imm(5, 5, 10), // 23: T1
        s_branch(-14),           // 24: -> M (11)
        s_cmp_eq_imm(4, 3),      // 25: H1
        s_cbranch_scc1(2),       // 26: -> H2 (29)
        s_add_u32_imm(5, 5, 3),  // 27: B1
        s_branch(-18),           // 28: -> M (11)
        s_cmp_eq_imm(0, 1),      // 29: H2
        s_cbranch_scc1(-12),     // 30: -> H3 (19)
        s_add_u32_imm(5, 5, 20), // 31: B2
        s_branch(-22),           // 32: -> M (11)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let node_of = |offset: usize| {
        let header = program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset");
        plan.merges
            .iter()
            .find(|merge| merge.selection_header == Some(header))
            .expect("a synthetic selection merge")
            .node
    };
    let (x1, x2, x3) = (node_of(100), node_of(116), node_of(76));
    assert_eq!(plan.merge_block(x3).next, crate::cfg::Target::Merge(x2));
    assert_eq!(plan.merge_block(x2).next, crate::cfg::Target::Merge(x1));
    assert_eq!(plan.merge_block(x1).from_merges, [x2]);
    let module = emit_split("nested_selection_merges_middle_last", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((0, 1), 50),
        ((1, 0), 60),
        ((2, 0), 60),
        ((2, 1), 76),
        ((1, 1), 66),
        ((1, 2), 86),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_virtual_exit_selection_with_a_multi_exit_loop_in_its_arm_executes() {
    // Reconcile (#376 x #368): the returning merge is allocated with
    // the #368 loop scan on the !to_return path only -- here the arm
    // loop is multi-exit B2 (successors S1/S2 and their join J all
    // in the region), so its dispatch nests in the arm, J branches
    // to the shared end block, and Shared branches to the returning
    // merge while Own (inside P's arm) keeps its own return.
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc1(16),       // 3: -> B5 (20)
        s_cmp_eq_imm(1, 0),       // 4: P
        s_cbranch_scc1(16),       // 5: -> Own (22)
        s_add_u32_imm(5, 5, 3),   // 6: LH: s5 += 3
        s_add_u32_imm(4, 4, 1),   // 7
        s_cmp_eq_imm(0, 1),       // 8
        s_cbranch_scc1(18),       // 9: -> S1 (28)
        s_cmp_lg_imm(4, 3),       // 10: latch test
        s_cbranch_scc1(-6),       // 11: -> LH (6); fallthrough to S2
        s_add_u32_imm(5, 5, 10),  // 12: S2: s5 += 10
        s_branch(16),             // 13: -> J (30)
        s_add_u32_imm(5, 5, 40),  // 14: Shared: s5 += 40
    ];
    words.extend(STORE_S5); // 15..19
    words.extend([
        S_ENDPGM,                // 19
        s_add_u32_imm(5, 5, 7),  // 20: B5
        s_branch(-8),            // 21: -> Shared (14)
        s_add_u32_imm(5, 5, 30), // 22: Own
    ]);
    words.extend(STORE_S5); // 23..27
    words.extend([
        S_ENDPGM,                 // 27
        s_add_u32_imm(5, 5, 20),  // 28: S1
        s_branch(0),              // 29: -> J (30)
        s_branch(-17),            // 30: J -> Shared (14)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x && merge.to_return)
        .expect("a returning synthetic selection merge");
    assert_eq!(merge.selection_header, Some(at(0)));
    assert_eq!(merge.from_blocks, [at(56)], "Shared only");
    assert_eq!(plan.loops[0].successors.len(), 2, "the multi-exit loop");
    let module = emit_split("virtual_exit_selection_multi_loop", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 47u32),
        ((0, 1), 47),
        ((1, 0), 30),
        ((1, 1), 63),
        ((2, 1), 59),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn mirrored_latch_unsplit_machine_code_executes_all_paths() {
    // gantry#201: unsplit 16-block CFG (b4 == b17, b11 == b16 before
    // `ir::split_irreducible`). With the cyclic-latch avoidance heuristic in
    // `split_irreducible`, the acyclic b5..b10 path is cloned instead of
    // {b11, b4}, producing one single-exit loop at b11 and valid SPIR-V.
    const S_CMP_LT_U32_S7_S1: u32 = 0xBF0A_0107;
    let mut words: Vec<u32> = Vec::new();
    let mut marks: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut patches: Vec<(usize, &'static str, fn(i16) -> u32)> = Vec::new();
    let emit_br = |words: &mut Vec<u32>,
                   patches: &mut Vec<(usize, &'static str, fn(i16) -> u32)>,
                   label: &'static str,
                   enc: fn(i16) -> u32| {
        let pos = words.len();
        words.push(0);
        patches.push((pos, label, enc));
    };

    // b0: init s5=0, s6=0, s7=0; if s0 == 0 -> b15
    marks.insert("b0", words.len());
    words.extend([
        s_mov_imm(5, 0),
        s_mov_imm(6, 0),
        s_mov_imm(7, 0),
        s_cmp_eq_imm(0, 0),
    ]);
    emit_br(&mut words, &mut patches, "b15", s_cbranch_scc1);

    // b1: s5 += 1; if s0 == 1 -> b12
    marks.insert("b1", words.len());
    words.extend([s_add_u32_imm(5, 5, 1), s_cmp_eq_imm(0, 1)]);
    emit_br(&mut words, &mut patches, "b12", s_cbranch_scc1);

    // b2: if s0 == 2 -> b5 (direct outer body)
    marks.insert("b2", words.len());
    words.push(s_cmp_eq_imm(0, 2));
    emit_br(&mut words, &mut patches, "b5", s_cbranch_scc1);

    // b3: s5 += 4; -> b11
    marks.insert("b3", words.len());
    words.push(s_add_u32_imm(5, 5, 4));
    emit_br(&mut words, &mut patches, "b11", s_branch);

    // b4: s7 += 1; s5 += 10; if s7 == 1 -> b11; else -> b5
    marks.insert("b4", words.len());
    words.extend([
        s_add_u32_imm(7, 7, 1),
        s_add_u32_imm(5, 5, 10),
        s_cmp_eq_imm(7, 1),
    ]);
    emit_br(&mut words, &mut patches, "b11", s_cbranch_scc1);
    emit_br(&mut words, &mut patches, "b5", s_branch);

    // b5..b9 -> b10 -> b11 (matching the issue's 5-block chain topology)
    marks.insert("b5", words.len());
    words.extend([s_add_u32_imm(6, 6, 1), s_cmp_eq_imm(6, 1)]);
    emit_br(&mut words, &mut patches, "b10", s_cbranch_scc1);
    marks.insert("b6", words.len());
    words.extend([s_add_u32_imm(5, 5, 2), s_cmp_eq_imm(6, 2)]);
    emit_br(&mut words, &mut patches, "b10", s_cbranch_scc1);
    marks.insert("b7", words.len());
    words.extend([s_add_u32_imm(5, 5, 3), s_cmp_eq_imm(6, 3)]);
    emit_br(&mut words, &mut patches, "b10", s_cbranch_scc1);
    marks.insert("b8", words.len());
    words.extend([s_add_u32_imm(5, 5, 5), s_cmp_eq_imm(6, 4)]);
    emit_br(&mut words, &mut patches, "b10", s_cbranch_scc1);
    marks.insert("b9", words.len());
    words.push(s_add_u32_imm(5, 5, 7));
    emit_br(&mut words, &mut patches, "b10", s_branch);

    // b10: s5 += 1; -> b11
    marks.insert("b10", words.len());
    words.push(s_add_u32_imm(5, 5, 1));
    emit_br(&mut words, &mut patches, "b11", s_branch);

    // b11: if s7 < s1 -> b4; else -> b12
    marks.insert("b11", words.len());
    words.push(S_CMP_LT_U32_S7_S1);
    emit_br(&mut words, &mut patches, "b4", s_cbranch_scc1);

    // b12: if s0 == 3 -> b13 (s5 += 100); else -> b14
    marks.insert("b12", words.len());
    words.push(s_cmp_lg_imm(0, 3));
    emit_br(&mut words, &mut patches, "b14", s_cbranch_scc1);

    marks.insert("b13", words.len());
    words.push(s_add_u32_imm(5, 5, 50));

    marks.insert("b14", words.len());
    words.push(s_add_u32_imm(5, 5, 0));

    marks.insert("b15", words.len());
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    for (pos, label, enc) in patches {
        let target = marks[label] as i16;
        words[pos] = enc(target - (pos as i16 + 1));
    }

    let model = |s0: u32, s1: u32| -> u32 {
        let (mut s5, mut s6, mut s7) = (0u32, 0u32, 0u32);
        if s0 == 0 {
            return s5;
        }
        s5 += 1;
        if s0 == 1 {
            return s5;
        }
        let mut go_b5 = s0 == 2;
        if !go_b5 {
            s5 += 4;
        }
        loop {
            if go_b5 {
                s6 += 1;
                if s6 != 1 {
                    s5 += 2;
                    if s6 != 2 {
                        s5 += 3;
                        if s6 != 3 {
                            s5 += 5;
                            if s6 != 4 {
                                s5 += 7;
                            }
                        }
                    }
                }
                s5 += 1;
                go_b5 = false;
            }
            if s7 < s1 {
                s7 += 1;
                s5 += 10;
                if s7 == 1 {
                    continue;
                }
                go_b5 = true;
                continue;
            }
            break;
        }
        if s0 == 3 {
            s5 += 50;
        }
        s5
    };

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 1, "single-exit natural loop at b11");
    let module = emit_split("mirrored_latch_unsplit_g201", &program);
    validate_vulkan_spirv("mirrored_latch_unsplit_g201", &module.words);
    for (s0, s1) in [
        (0u32, 0u32),
        (1, 0),
        (2, 0), // b2 -> b5 -> ... -> b11 -> b12
        (2, 1), // b2 -> b5 -> ... -> b11 -> b4 -> b11 -> b12
        (2, 2), // b2 -> b5 -> ... -> b11 -> b4 -> b5 -> ... -> b12
        (3, 0), // b2 -> b3 -> b11 -> b12
        (3, 1), // b2 -> b3 -> b11 -> b4 -> b11 -> b12
        (3, 2), // b2 -> b3 -> b11 -> b4 -> b5 -> ... -> b11 -> b12
        (3, 3), // b2 -> b3 -> b11 -> b4 -> b11 -> b4 -> b5 -> ... -> b4 -> b5 -> ... -> b12
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(model(s0, s1)),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn to_unreachable_inner_dispatch_via_outer_b1_executes_all_paths() {
    // Directly exercises the `cfg/selection.rs` `b1_dispatch_via_outer` path
    // and `cfg/dispatch.rs` `exit_parent` chain walk: `b2`'s selection region
    // contains a single-exit synthetic outer loop `b5` (`after == b12`) wrapping
    // a `to_unreachable` multi-exit inner loop `b11` (`successors = [b5, b12]`),
    // plus a mirrored multi-exit loop `b16` whose second exit enters a private
    // copy `b5'` of the same outer/inner loop pair.
    const S_CMP_LT_U32_S7_S1: u32 = 0xBF0A_0107;
    let mut words: Vec<u32> = Vec::new();
    let mut marks: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut patches: Vec<(usize, &'static str, fn(i16) -> u32)> = Vec::new();
    let emit_br = |words: &mut Vec<u32>,
                   patches: &mut Vec<(usize, &'static str, fn(i16) -> u32)>,
                   label: &'static str,
                   enc: fn(i16) -> u32| {
        let pos = words.len();
        words.push(0);
        patches.push((pos, label, enc));
    };

    // b0: init s5=0, s6=0, s7=0; if s0 == 0 -> b15
    words.extend([
        s_mov_imm(5, 0),
        s_mov_imm(6, 0),
        s_mov_imm(7, 0),
        s_cmp_eq_imm(0, 0),
    ]);
    emit_br(&mut words, &mut patches, "b15", s_cbranch_scc1);

    // b1: s5 += 1; if s0 == 1 -> b12
    words.extend([s_add_u32_imm(5, 5, 1), s_cmp_eq_imm(0, 1)]);
    emit_br(&mut words, &mut patches, "b12", s_cbranch_scc1);

    // b2: if s0 == 2 -> b5, else b3
    marks.insert("b2", words.len());
    words.push(s_cmp_eq_imm(0, 2));
    emit_br(&mut words, &mut patches, "b5", s_cbranch_scc1);

    // b3: s5 += 4; -> b16
    words.push(s_add_u32_imm(5, 5, 4));
    emit_br(&mut words, &mut patches, "b16", s_branch);

    // b4: s7 += 1; s5 += 10; if s7 == 1 -> b11; fallthrough -> b5
    marks.insert("b4", words.len());
    words.extend([
        s_add_u32_imm(7, 7, 1),
        s_add_u32_imm(5, 5, 10),
        s_cmp_eq_imm(7, 1),
    ]);
    emit_br(&mut words, &mut patches, "b11", s_cbranch_scc1);

    // b5 (outer loop 1): s6 += 1; s5 += 3; -> b11
    marks.insert("b5", words.len());
    words.extend([s_add_u32_imm(6, 6, 1), s_add_u32_imm(5, 5, 3)]);
    emit_br(&mut words, &mut patches, "b11", s_branch);

    // b16 (mirrored loop): if !(s7 < s1) -> b12; fallthrough -> b17
    marks.insert("b16", words.len());
    words.push(S_CMP_LT_U32_S7_S1);
    emit_br(&mut words, &mut patches, "b12", s_cbranch_scc0);

    // b17: s7 += 1; s5 += 10; if s7 == 1 -> b16; fallthrough -> b5_priv
    marks.insert("b17", words.len());
    words.extend([
        s_add_u32_imm(7, 7, 1),
        s_add_u32_imm(5, 5, 10),
        s_cmp_eq_imm(7, 1),
    ]);
    emit_br(&mut words, &mut patches, "b16", s_cbranch_scc1);

    // b5_priv (private outer loop): s6 += 1; s5 += 3; -> b11_priv
    marks.insert("b5_priv", words.len());
    words.extend([s_add_u32_imm(6, 6, 1), s_add_u32_imm(5, 5, 3)]);
    emit_br(&mut words, &mut patches, "b11_priv", s_branch);

    // b11_priv: if !(s7 < s1) -> b12; fallthrough -> b4_priv
    marks.insert("b11_priv", words.len());
    words.push(S_CMP_LT_U32_S7_S1);
    emit_br(&mut words, &mut patches, "b12", s_cbranch_scc0);

    // b4_priv: s7 += 1; s5 += 10; -> b5_priv (since s7 >= 2 after b17)
    marks.insert("b4_priv", words.len());
    words.extend([s_add_u32_imm(7, 7, 1), s_add_u32_imm(5, 5, 10)]);
    emit_br(&mut words, &mut patches, "b5_priv", s_branch);

    // b11 (to_unreachable inner loop 1): if s7 < s1 -> b4; fallthrough -> b12
    marks.insert("b11", words.len());
    words.push(S_CMP_LT_U32_S7_S1);
    emit_br(&mut words, &mut patches, "b4", s_cbranch_scc1);

    // b12: if s0 == 3 -> b13 (s5 += 50); else -> b14 -> b15
    marks.insert("b12", words.len());
    words.push(s_cmp_lg_imm(0, 3));
    emit_br(&mut words, &mut patches, "b14", s_cbranch_scc1);
    words.push(s_add_u32_imm(5, 5, 50));

    marks.insert("b14", words.len());
    words.push(s_add_u32_imm(5, 5, 0));

    marks.insert("b15", words.len());
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    for (pos, label, enc) in patches {
        let target = marks[label] as i16;
        words[pos] = enc(target - (pos as i16 + 1));
    }

    let model = |s0: u32, s1: u32| -> u32 {
        let (mut s5, mut s7) = (0u32, 0u32);
        if s0 == 0 {
            return s5;
        }
        s5 += 1;
        if s0 == 1 {
            return s5;
        }
        let mut go_b5 = s0 == 2;
        if !go_b5 {
            s5 += 4;
        }
        loop {
            if go_b5 {
                s5 += 3;
                go_b5 = false;
            }
            if s7 < s1 {
                s7 += 1;
                s5 += 10;
                if s7 == 1 {
                    continue;
                }
                go_b5 = true;
                continue;
            }
            break;
        }
        if s0 == 3 {
            s5 += 50;
        }
        s5
    };

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |byte_off: usize| {
        program
            .blocks
            .iter()
            .position(|b| b.offset == byte_off)
            .expect("block offset")
    };
    let b2 = at(marks["b2"] * 4);
    let b5 = at(marks["b5"] * 4);
    let b11 = at(marks["b11"] * 4);
    let b12 = at(marks["b12"] * 4);
    let sel = plan
        .merges
        .iter()
        .find(|m| m.selection_x && m.selection_header == Some(b2) && m.after == b12)
        .expect("synthetic selection merge at b2");
    let outer_merge = plan
        .loops
        .iter()
        .find(|lp| lp.header == b5)
        .expect("outer")
        .merge;
    let inner_merge = plan
        .loops
        .iter()
        .find(|lp| lp.header == b11)
        .expect("inner")
        .merge;
    assert!(plan.merge_block(inner_merge).to_unreachable);
    assert!(sel.from_merges.contains(&outer_merge));
    assert!(!sel.from_merges.contains(&inner_merge));
    assert_eq!(
        plan.merge_block(outer_merge).next,
        crate::cfg::Target::Merge(sel.node)
    );
    assert!(
        plan.merge_block(outer_merge)
            .from_merges
            .contains(&inner_merge)
    );
    assert_eq!(plan.exit_merge(b11, b12), Some(sel.node));

    let module = emit_split("to_unreachable_inner_dispatch_via_outer_b1", &program);
    validate_vulkan_spirv("to_unreachable_inner_dispatch_via_outer_b1", &module.words);
    for (s0, s1) in [
        (0u32, 0u32),
        (1, 0),
        (2, 0), // b2 -> b5 -> b11 -> b12
        (2, 1), // b2 -> b5 -> b11 -> b4 -> b11 -> b12
        (2, 2), // b2 -> b5 -> b11 -> b4 -> b5 -> b11 -> b12
        (3, 0), // b2 -> b3 -> b16 -> b12
        (3, 1), // b2 -> b3 -> b16 -> b17 -> b16 -> b12
        (3, 2), // b2 -> b3 -> b16 -> b17 -> b5_priv -> b11_priv -> b12
        (3, 3), // b2 -> b3 -> b16 -> b17 -> b5_priv -> b11_priv -> b4_priv -> b5_priv -> ... -> b12
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(model(s0, s1)),
            "s0={s0} s1={s1}"
        );
    }
}

/// Tiny two-pass assembler for clean-room CFG tests with branch labels.
struct Asm {
    words: Vec<u32>,
    labels: std::collections::HashMap<&'static str, usize>,
    fixups: Vec<(usize, &'static str, fn(i16) -> u32)>,
}

impl Asm {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            labels: std::collections::HashMap::new(),
            fixups: Vec::new(),
        }
    }
    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.words.len());
    }
    fn push(&mut self, word: u32) {
        self.words.push(word);
    }
    fn extend(&mut self, words: &[u32]) {
        self.words.extend_from_slice(words);
    }
    fn branch(&mut self, target: &'static str, enc: fn(i16) -> u32) {
        self.fixups.push((self.words.len(), target, enc));
        self.words.push(0);
    }
    fn finish(mut self) -> Vec<u32> {
        for (idx, target, enc) in self.fixups {
            let dst = self.labels[target] as isize;
            let rel = dst - (idx as isize + 1);
            let simm16 = i16::try_from(rel).expect("branch offset fits i16");
            self.words[idx] = enc(simm16);
        }
        self.words
    }
}

#[test]
fn selection_merge_targeting_loop_header_case_a_validates_and_executes() {
    // Issue #202 Case A: selection at B1 outside loop H merges at H via
    // Target::Block(H). B0 also branches directly to H so B1 does not dominate
    // H, and multi-exit inner loop B2..B3 forces the synthetic selection merge
    // path in front of H with live distinct `s5` values on every incoming path.
    let mut a = Asm::new();
    a.push(s_mov_imm(5, 0)); // s5 = 0
    a.push(s_mov_imm(4, 0)); // s4 = 0 (inner loop counter)
    a.push(s_mov_imm(6, 0)); // s6 = 0 (target loop counter)
    a.push(s_cmp_eq_imm(0, 0)); // B0: if s0 == 0 -> H (direct outside entry)
    a.branch("h", s_cbranch_scc1);
    a.label("b1");
    a.push(s_add_u32_imm(5, 5, 10)); // B1: selection header
    a.push(s_cmp_eq_imm(1, 0)); // if s1 == 0 -> H (direct arm)
    a.branch("h", s_cbranch_scc1);
    a.label("b2");
    a.push(s_cmp_eq_imm(1, 1)); // B2: inner multi-exit loop header
    a.branch("e1", s_cbranch_scc1);
    a.push(s_add_u32_imm(5, 5, 3)); // B3: latch
    a.push(s_add_u32_imm(4, 4, 1));
    a.push(s_cmp_lg_imm(4, 2));
    a.branch("b2", s_cbranch_scc1);
    a.branch("e2", s_branch);
    a.label("e1");
    a.push(s_add_u32_imm(5, 5, 20));
    a.branch("h", s_branch);
    a.label("e2");
    a.push(s_add_u32_imm(5, 5, 30));
    a.branch("h", s_branch);
    a.label("h");
    a.push(s_add_u32_imm(5, 5, 1)); // target loop header H
    a.push(s_add_u32_imm(6, 6, 1));
    a.push(s_cmp_lg_imm(6, 2));
    a.branch("h", s_cbranch_scc1);
    a.extend(&STORE_S5);
    a.push(S_ENDPGM);

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s5 = 0u32;
        if s0 != 0 {
            s5 += 10;
            if s1 == 1 {
                s5 += 20;
            } else if s1 != 0 {
                s5 += 6 + 30;
            }
        }
        s5 + 2
    };

    let program = build(&a.finish(), false);
    let plan = crate::cfg::plan(&program).expect("Case A plans");
    let sel = plan
        .merges
        .iter()
        .find(|m| m.selection_x)
        .expect("Case A gets synthetic selection merge");
    assert_eq!(sel.next, crate::cfg::Target::Block(sel.after));
    assert!(
        plan.loops.iter().any(|lp| lp.header == sel.after),
        "synthetic selection merge targets a loop header"
    );
    let module = emit_split("g202_case_a_loop_header", &program);
    validate_vulkan_spirv("g202_case_a_loop_header", &module.words);
    for (s0, s1) in [(0, 0), (1, 0), (1, 1), (1, 2)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(model(s0, s1)),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn selection_merge_targeting_loop_header_case_b_validates_and_executes() {
    // Issue #202 Case B: selection directly inside loop H merges at H via
    // `next = Target::Continue(0)`. One arm is a direct latch, the other runs
    // an inner single-exit loop exiting to H; both carry distinct live `s5`
    // and `s4` values through the synthetic selection merge into `continue`.
    let mut b = Asm::new();
    b.push(s_mov_imm(5, 0));
    b.push(s_mov_imm(4, 0));
    b.label("h");
    b.push(s_cmp_eq_imm(4, 3));
    b.branch("end", s_cbranch_scc1);
    b.push(s_cmp_eq_imm(0, 0)); // if s0 == 0 -> inner loop arm
    b.branch("arm_b", s_cbranch_scc1);
    b.push(s_add_u32_imm(5, 5, 10)); // ARM_A
    b.push(s_add_u32_imm(4, 4, 1));
    b.branch("h", s_branch);
    b.label("arm_b");
    b.push(s_mov_imm(6, 0));
    b.push(s_add_u32_imm(4, 4, 1));
    b.label("inner");
    b.push(s_add_u32_imm(5, 5, 7));
    b.push(s_add_u32_imm(6, 6, 1));
    b.push(s_cmp_lg_imm(6, 2));
    b.branch("h", s_cbranch_scc0);
    b.branch("inner", s_branch);
    b.label("end");
    b.extend(&STORE_S5);
    b.push(S_ENDPGM);

    let program = build(&b.finish(), false);
    let plan = crate::cfg::plan(&program).expect("Case B plans");
    let sel = plan
        .merges
        .iter()
        .find(|m| m.selection_x)
        .expect("Case B gets synthetic selection merge");
    assert_eq!(sel.next, crate::cfg::Target::Continue(0));
    assert_eq!(sel.after, plan.loops[0].header);
    let module = emit_split("g202_case_b_continue_header", &program);
    validate_vulkan_spirv("g202_case_b_continue_header", &module.words);
    assert_eq!(
        run_cfg_shader(&module, 0, 0),
        Some(3 * 14),
        "inner loop arm"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(3 * 10), "direct arm");
}

#[test]
fn selection_merge_targeting_loop_header_b47_74_validates_and_executes() {
    // Issue #202: exact b47..b74 CFG in machine code with distinct prime
    // increments in every block so any misrouted edge or phi fails immediately.
    let mut a = Asm::new();
    // b47: s4 = 0 (outer iter count), s5 = 0 (accumulator)
    a.push(s_mov_imm(4, 0));
    a.push(s_mov_imm(5, 0));
    a.push(s_cmp_eq_imm(0, 0));
    a.branch("b48", s_cbranch_scc1);
    a.branch("b50", s_branch);
    // b48 -> end
    a.label("b48");
    a.push(s_add_u32_imm(5, 5, 1));
    a.extend(&STORE_S5);
    a.push(S_ENDPGM);
    // b49 -> 73, 50 (falls through directly to b50 so no extra jump block sits
    // between loop(b73) and loop(b50)).
    a.label("b49");
    a.push(s_add_u32_imm(5, 5, 2));
    a.push(s_cmp_eq_imm(4, 2));
    a.branch("b73", s_cbranch_scc1);
    // b50 -> 73, 51
    a.label("b50");
    a.push(s_add_u32_imm(5, 5, 3));
    a.push(s_add_u32_imm(4, 4, 1));
    a.push(s_cmp_eq_imm(0, 1));
    a.branch("b73", s_cbranch_scc1);
    // b51 -> 60, 52
    a.label("b51");
    a.push(s_add_u32_imm(5, 5, 5));
    a.push(s_cmp_eq_imm(0, 2));
    a.branch("b60", s_cbranch_scc1);
    // b52 -> 59, 53
    a.label("b52");
    a.push(s_add_u32_imm(5, 5, 7));
    a.push(s_cmp_eq_imm(0, 3));
    a.branch("b59", s_cbranch_scc1);
    // b53 -> 55, 54
    a.label("b53");
    a.push(s_add_u32_imm(5, 5, 11));
    a.push(s_cmp_eq_imm(0, 4));
    a.branch("b55", s_cbranch_scc1);
    // b54 -> 55
    a.label("b54");
    a.push(s_add_u32_imm(5, 5, 13));
    // b55 -> 60, 56
    a.label("b55");
    a.push(s_add_u32_imm(5, 5, 17));
    a.push(s_cmp_eq_imm(0, 5));
    a.branch("b60", s_cbranch_scc1);
    // b56 -> 57
    a.label("b56");
    a.push(s_add_u32_imm(5, 5, 19));
    a.push(s_mov_imm(6, 0));
    // b57 -> 57, 58
    a.label("b57");
    a.push(s_add_u32_imm(5, 5, 23));
    a.push(s_add_u32_imm(6, 6, 1));
    a.push(s_cmp_lg_imm(6, 2));
    a.branch("b57", s_cbranch_scc1);
    // b58 -> 60
    a.label("b58");
    a.push(s_add_u32_imm(5, 5, 29));
    a.branch("b60", s_branch);
    // b59 -> 60
    a.label("b59");
    a.push(s_add_u32_imm(5, 5, 31));
    // b60 -> 73, 61
    a.label("b60");
    a.push(s_add_u32_imm(5, 5, 37));
    a.push(s_cmp_eq_imm(1, 0));
    a.branch("b73", s_cbranch_scc1);
    // b61 -> 62
    a.label("b61");
    a.push(s_add_u32_imm(5, 5, 41));
    a.push(s_mov_imm(7, 0));
    // b62 -> 71, 63
    a.label("b62");
    a.push(s_add_u32_imm(5, 5, 43));
    a.push(s_cmp_eq_imm(1, 1));
    a.branch("b71", s_cbranch_scc1);
    // b63 -> 71
    a.label("b63");
    a.push(s_add_u32_imm(5, 5, 47));
    // b71 -> 62, 72
    a.label("b71");
    a.push(s_add_u32_imm(5, 5, 53));
    a.push(s_add_u32_imm(7, 7, 1));
    a.push(s_cmp_lg_imm(7, 2));
    a.branch("b62", s_cbranch_scc1);
    // b72 -> 73
    a.label("b72");
    a.push(s_add_u32_imm(5, 5, 59));
    // b73 -> 49, 74
    a.label("b73");
    a.push(s_add_u32_imm(5, 5, 61));
    a.push(s_cmp_lg_imm(4, 2));
    a.branch("b49", s_cbranch_scc1);
    // b74 -> end
    a.label("b74");
    a.extend(&STORE_S5);
    a.push(S_ENDPGM);

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        if s0 == 0 {
            return 1;
        }
        enum State {
            B50,
            B73,
        }
        let mut st = State::B50;
        loop {
            match st {
                State::B50 => {
                    s5 += 3;
                    s4 += 1;
                    if s0 == 1 {
                        st = State::B73;
                        continue;
                    }
                    s5 += 5;
                    if s0 != 2 {
                        s5 += 7;
                        if s0 == 3 {
                            s5 += 31;
                        } else {
                            s5 += 11;
                            if s0 != 4 {
                                s5 += 13;
                            }
                            s5 += 17;
                            if s0 != 5 {
                                s5 += 19;
                                for _ in 0..2 {
                                    s5 += 23;
                                }
                                s5 += 29;
                            }
                        }
                    }
                    s5 += 37;
                    if s1 != 0 {
                        s5 += 41;
                        for _ in 0..2 {
                            s5 += 43;
                            if s1 != 1 {
                                s5 += 47;
                            }
                            s5 += 53;
                        }
                        s5 += 59;
                    }
                    st = State::B73;
                }
                State::B73 => {
                    s5 += 61;
                    if s4 != 2 {
                        s5 += 2;
                        st = if s4 == 2 { State::B73 } else { State::B50 };
                    } else {
                        return s5;
                    }
                }
            }
        }
    };

    let program = build(&a.finish(), false);
    let plan = crate::cfg::plan(&program).expect("b47..b74 plans");
    assert!(
        plan.merges
            .iter()
            .any(|m| m.selection_x && m.next == crate::cfg::Target::Block(m.after)),
        "b60 gets synthetic selection merge targeting b73"
    );
    let module = emit_split("g202_b47_74_shape", &program);
    validate_vulkan_spirv("g202_b47_74_shape", &module.words);
    for s0 in 0..=6 {
        for s1 in 0..=2 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0} s1={s1}"
            );
        }
    }
}
