//! #188: 2-level nested loops whose sole outer exit is owned by an inner loop.

use super::*;

const fn s_cmp_eq_s(src0: u8, src1: u8) -> u32 {
    0xBF06_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_cmp_ge_u32_s(src0: u8, src1: u8) -> u32 {
    0xBF09_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_add_u32_s(dst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

#[test]
fn shape_1a_two_way_ordinary_outer_executes_wave32_and_wave64() {
    // 2-way Shape 1A (ordinary L_outer, OpBranchConditional dispatch):
    //   outer_header: s4 += 1; s6 = 0
    //   inner_header: s5 += 3; if s5 >= s0 -> exit_blk (exits BOTH loops)
    //   inner_latch:  s6 += 1; if s6 != s1 -> inner_header
    //   outer_step:   s5 += 10; -> outer_header
    //   exit_blk:     s5 = s5 + s4; store s5
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_add_u32_imm(4, 4, 1),  //  2: outer_header: s4 += 1
        s_mov_imm(6, 0),         //  3: s6 = 0 (inner counter)
        s_add_u32_imm(5, 5, 3),  //  4: inner_header: s5 += 3
        s_cmp_ge_u32_s(5, 0),    //  5: s5 >= s0?
        s_cbranch_scc1(5),       //  6: -> exit_blk (12) [exits BOTH loops]
        s_add_u32_imm(6, 6, 1),  //  7: inner_latch: s6 += 1
        s_cmp_eq_s(6, 1),        //  8: s6 == s1?
        s_cbranch_scc0(-6),      //  9: -> inner_header (4)
        s_add_u32_imm(5, 5, 10), // 10: outer_step: s5 += 10
        s_branch(-10),           // 11: -> outer_header (2)
        s_add_u32_s(5, 5, 4),    // 12: exit_blk: s5 += s4
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        'outer: loop {
            s4 += 1;
            let mut s6 = 0u32;
            loop {
                s5 += 3;
                if s5 >= s0 {
                    break 'outer;
                }
                s6 += 1;
                if s6 == s1 {
                    break;
                }
            }
            s5 += 10;
        }
        s5 + s4
    };

    for (wave64, name) in [
        (false, "nested_exit_shape_1a_ordinary_wave32"),
        (true, "nested_exit_shape_1a_ordinary_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("Shape 1A ordinary plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(!plan.loops[0].synthetic);
        assert!(plan.loops[1].synthetic);
        assert_eq!(plan.loops[1].successors.len(), 2);
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        for (s0, s1) in [(1, 1), (3, 2), (10, 2), (25, 3), (50, 4)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn shape_1a_preheader_bypass_synthetic_outer_executes_wave32_and_wave64() {
    // Preheader-bypass Shape 1A (single-exit synthetic S_outer):
    //   entry: if s0 == 0 -> exit_blk (non-dominated exit_blk -> S_outer synthetic!)
    //   outer_header: s4 += 1; s6 = 0
    //   inner_header: s5 += 3; if s5 >= s0 -> exit_blk (exits BOTH loops)
    //   inner_latch:  s6 += 1; if s6 != s1 -> inner_header
    //   outer_step:   s5 += 10; -> outer_header
    //   exit_blk:     phi(s5: entry -> 0, inner -> s5); store s5
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: s5 = 0
        s_cmp_eq_imm(0, 0),      //  1: s0 == 0?
        s_cbranch_scc1(11),      //  2: -> exit_blk (14) [preheader bypass]
        s_mov_imm(4, 0),         //  3: s4 = 0
        s_add_u32_imm(4, 4, 1),  //  4: outer_header: s4 += 1
        s_mov_imm(6, 0),         //  5: s6 = 0
        s_add_u32_imm(5, 5, 3),  //  6: inner_header: s5 += 3
        s_cmp_ge_u32_s(5, 0),    //  7: s5 >= s0?
        s_cbranch_scc1(5),       //  8: -> exit_blk (14) [exits BOTH loops]
        s_add_u32_imm(6, 6, 1),  //  9: inner_latch: s6 += 1
        s_cmp_eq_s(6, 1),        // 10: s6 == s1?
        s_cbranch_scc0(-6),      // 11: -> inner_header (6)
        s_add_u32_imm(5, 5, 10), // 12: outer_step: s5 += 10
        s_branch(-10),           // 13: -> outer_header (4)
    ];
    words.extend(STORE_S5); // 14..18
    words.push(S_ENDPGM); // 18

    let model = |s0: u32, s1: u32| -> u32 {
        if s0 == 0 {
            return 0;
        }
        let mut s5 = 0u32;
        'outer: loop {
            let mut s6 = 0u32;
            loop {
                s5 += 3;
                if s5 >= s0 {
                    break 'outer;
                }
                s6 += 1;
                if s6 == s1 {
                    break;
                }
            }
            s5 += 10;
        }
        s5
    };

    for (wave64, name) in [
        (false, "nested_exit_shape_1a_synthetic_outer_wave32"),
        (true, "nested_exit_shape_1a_synthetic_outer_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("Shape 1A synthetic outer plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(plan.loops[0].synthetic);
        assert_eq!(plan.loops[0].successors.len(), 1);
        assert!(plan.loops[1].synthetic);
        let s_outer = plan.merge_block(plan.loops[0].merge);
        assert!(
            s_outer.from_merges.contains(&plan.loops[1].merge),
            "S_outer.from_merges must contain S_inner"
        );
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        for (s0, s1) in [(0, 2), (1, 1), (10, 2), (25, 3), (40, 2)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn shape_1a_three_way_switch_ordinary_outer_and_cross_latch_wave32_and_wave64() {
    // 3-way OpSwitch Shape 1A (ordinary L_outer):
    //   inner exits to:
    //     1) exit_blk (outside L_outer -> exit trampoline!)
    //     2) arm_a (s5 += 1 -> outer_header)
    //     3) outer_header (cross-latch Target::Continue(0) -> continue trampoline!)
    // Also exercises carried value defined in non-header inner block (inner_mid).
    let mut words = vec![
        s_mov_imm(4, 0),        //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),        //  1: s5 = 0 (accumulator)
        s_add_u32_imm(4, 4, 1), //  2: outer_header: s4 += 1
        s_mov_imm(6, 0),        //  3: s6 = 0
        s_add_u32_imm(6, 6, 1), //  4: inner_header: s6 += 1
        s_add_u32_imm(5, 5, 3), //  5: s5 += 3
        s_cmp_ge_u32_s(5, 0),   //  6: s5 >= s0?
        s_cbranch_scc1(11),     //  7: -> exit_blk (19) [direct outer exit]
        s_cmp_eq_s(4, 1),       //  8: inner_mid: s4 == s1?
        s_cbranch_scc1(-8),     //  9: -> outer_header (2) [cross-latch Continue(0)]
        s_cmp_eq_imm(6, 2),     // 10: inner_check: s6 == 2?
        s_cbranch_scc1(5),      // 11: -> arm_a (17)
        s_add_u32_imm(5, 5, 5), // 12: inner_body: s5 += 5
        s_cmp_ge_u32_s(5, 0),   // 13: s5 >= s0? (second exit edge to exit_blk from non-header!)
        s_cbranch_scc1(4),      // 14: -> exit_blk (19)
        s_add_u32_imm(5, 5, 2), // 15: inner_latch: s5 += 2
        s_branch(-13),          // 16: -> inner_header (4)
        s_add_u32_imm(5, 5, 1), // 17: arm_a: s5 += 1
        s_branch(-17),          // 18: -> outer_header (2)
    ];
    words.extend(STORE_S5); // 19..23
    words.push(S_ENDPGM); // 23

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        'outer: loop {
            s4 += 1;
            let mut s6 = 0u32;
            loop {
                s6 += 1;
                s5 += 3;
                if s5 >= s0 {
                    break 'outer;
                }
                if s4 == s1 {
                    continue 'outer;
                }
                if s6 == 2 {
                    s5 += 1;
                    continue 'outer;
                }
                s5 += 5;
                if s5 >= s0 {
                    break 'outer;
                }
                s5 += 2;
            }
        }
        s5
    };

    for (wave64, name) in [
        (false, "nested_exit_three_way_ordinary_cross_latch_wave32"),
        (true, "nested_exit_three_way_ordinary_cross_latch_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("3-way ordinary + cross-latch plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(!plan.loops[0].synthetic);
        assert!(plan.has_cross_latches(0));
        assert_eq!(plan.loops[1].successors.len(), 3);
        let inner_merge = plan.merge_block(plan.loops[1].merge);
        assert!(
            inner_merge
                .dispatch_targets
                .contains(&crate::cfg::Target::Continue(0))
        );
        assert!(
            inner_merge
                .dispatch_targets
                .contains(&crate::cfg::Target::Block(plan.loops[0].after))
        );
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        assert!(opcodes(&module.words).contains(&OP_SWITCH));
        for (s0, s1) in [(3, 9), (7, 9), (15, 1), (20, 2), (35, 3)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn shape_1a_three_way_switch_unreachable_and_synthetic_outer_wave32_and_wave64() {
    // 3-way OpSwitch Shape 1A with preheader-bypass synthetic S_outer AND
    // two non-reconverging in-outer arms (arm_a -> outer_header, arm_b -> outer_header)
    // plus exit_blk (Target::Merge(S_outer)), forcing:
    //   - in_loop_all_exit == true (unreachable dispatch_x)
    //   - OpSwitch exit trampoline into S_outer
    //   - S_outer OpPhi predecessor rewrite to trampoline label!
    let mut words = vec![
        s_mov_imm(5, 0),        //  0: s5 = 0
        s_cmp_eq_imm(0, 0),     //  1: s0 == 0?
        s_cbranch_scc1(19),     //  2: -> exit_blk (22) [preheader bypass]
        s_mov_imm(4, 0),        //  3: s4 = 0
        s_add_u32_imm(4, 4, 1), //  4: outer_header: s4 += 1
        s_mov_imm(6, 0),        //  5: s6 = 0
        s_add_u32_imm(6, 6, 1), //  6: inner_header: s6 += 1
        s_add_u32_imm(5, 5, 3), //  7: s5 += 3
        s_cmp_ge_u32_s(5, 0),   //  8: s5 >= s0?
        s_cbranch_scc1(12),     //  9: -> exit_blk (22) [Target::Merge(S_outer)]
        s_cmp_eq_s(4, 1),       // 10: inner_mid: s4 == s1?
        s_cbranch_scc1(6),      // 11: -> arm_a (18)
        s_cmp_eq_imm(6, 2),     // 12: inner_check: s6 == 2?
        s_cbranch_scc1(6),      // 13: -> arm_b (20)
        s_add_u32_imm(5, 5, 4), // 14: inner_body: s5 += 4
        s_cmp_ge_u32_s(5, 0),   // 15: s5 >= s0?
        s_cbranch_scc1(5),      // 16: -> exit_blk (22)
        s_branch(-12),          // 17: inner_latch -> inner_header (6)
        s_add_u32_imm(5, 5, 1), // 18: arm_a: s5 += 1
        s_branch(-16),          // 19: -> outer_header (4)
        s_add_u32_imm(5, 5, 7), // 20: arm_b: s5 += 7
        s_branch(-18),          // 21: -> outer_header (4)
    ];
    words.extend(STORE_S5); // 22..26
    words.push(S_ENDPGM); // 26

    let model = |s0: u32, s1: u32| -> u32 {
        if s0 == 0 {
            return 0;
        }
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        'outer: loop {
            s4 += 1;
            let mut s6 = 0u32;
            loop {
                s6 += 1;
                s5 += 3;
                if s5 >= s0 {
                    break 'outer;
                }
                if s4 == s1 {
                    s5 += 1;
                    break;
                }
                if s6 == 2 {
                    s5 += 7;
                    break;
                }
                s5 += 4;
                if s5 >= s0 {
                    break 'outer;
                }
            }
        }
        s5
    };

    for (wave64, name) in [
        (false, "nested_exit_three_way_synthetic_unreach_wave32"),
        (true, "nested_exit_three_way_synthetic_unreach_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("3-way synthetic unreachable plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(plan.loops[0].synthetic);
        assert!(plan.loops[1].synthetic);
        let inner_merge = plan.merge_block(plan.loops[1].merge);
        assert!(inner_merge.to_unreachable);
        assert!(
            inner_merge
                .dispatch_targets
                .contains(&crate::cfg::Target::Merge(plan.loops[0].merge))
        );
        let s_outer = plan.merge_block(plan.loops[0].merge);
        assert!(s_outer.from_merges.contains(&plan.loops[1].merge));
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        assert!(opcodes(&module.words).contains(&OP_SWITCH));
        assert!(opcodes(&module.words).contains(&OP_UNREACHABLE));
        for (s0, s1) in [(0, 1), (3, 1), (6, 1), (15, 2), (25, 1), (35, 3)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn shape_1b_escaping_inner_in_selection_with_wave_exec_wave32_and_wave64() {
    // Shape 1B (escaping inner loop nested inside an outer selection arm) +
    // wave EXEC per-lane VGPR accumulation:
    //   outer_header: restore full exec; s4 += 1
    //   inner_gate:   if s4 == 1 -> outer_step else inner_pre
    //   inner_pre:    s6 = 0; narrow exec to lanes 0..4
    //   inner_header: v1 += 3; s5 += 1; s6 += 1; if s5 == 5 -> exit_blk (ONLY exit of L_outer!)
    //   inner_latch:  if s6 == 3 -> inner_done else (v1 += 1; -> inner_header)
    //   inner_done:   v1 += 2 (lanes 0..4); -> outer_header
    //   outer_step:   v1 += 10 (all lanes); -> outer_header
    //   exit_blk:     restore full exec; global_store_dword v0, v1, s[0:1]
    let words: [u32; 30] = [
        0x3400_0082,            //  0: v_lshlrev_b32 v0, 2, v0 (lane * 4)
        0x7E02_0280,            //  1: v_mov_b32 v1, 0 (per-lane sum)
        s_mov_imm(4, 0),        //  2: s4 = 0 (outer counter)
        s_mov_imm(5, 0),        //  3: s5 = 0 (total inner header trips)
        0xBE8C_047E,            //  4: s_mov_b64 s[12:13], exec (save full exec)
        0xBEFE_040C,            //  5: outer_header: s_mov_b64 exec, s[12:13]
        s_add_u32_imm(4, 4, 1), //  6: s4 += 1
        s_branch(0),            //  7: -> inner_gate (8) [separate block from outer_header]
        s_cmp_eq_imm(4, 1),     //  8: inner_gate: s4 == 1?
        s_cbranch_scc1(14),     //  9: -> outer_step (24)
        s_mov_imm(6, 0),        // 10: inner_pre: s6 = 0
        0x7D88_0090,            // 11: v_cmp_gt_u32 vcc, 16, v0 (lanes 0..4)
        0xBE8E_246A,            // 12: s_and_saveexec_b64 s[14:15], vcc
        0x4A02_0283,            // 13: inner_header: v_add_nc_u32 v1, 3, v1 (lanes 0..4 += 3)
        s_add_u32_imm(5, 5, 1), // 14: s5 += 1
        s_add_u32_imm(6, 6, 1), // 15: s6 += 1
        s_cmp_eq_imm(5, 5),     // 16: s5 == 5?
        s_cbranch_scc1(8),      // 17: -> exit_blk (26) [sole exit of L_outer!]
        s_cmp_eq_imm(6, 3),     // 18: inner_latch: s6 == 3?
        s_cbranch_scc1(2),      // 19: -> inner_done (22)
        0x4A02_0281,            // 20: inner_back: v_add_nc_u32 v1, 1, v1 (lanes 0..4 += 1)
        s_branch(-9),           // 21: -> inner_header (13)
        0x4A02_0282,            // 22: inner_done: v_add_nc_u32 v1, 2, v1 (lanes 0..4 += 2)
        s_branch(-19),          // 23: -> outer_header (5)
        0x4A02_028A,            // 24: outer_step: v_add_nc_u32 v1, 10, v1 (all lanes += 10)
        s_branch(-21),          // 25: -> outer_header (5)
        0xBEFE_040C,            // 26: exit_blk: s_mov_b64 exec, s[12:13] (restore full exec)
        0xDC70_8000,            // 27: global_store_dword v0, v1, s[0:1]
        0x0000_0100,            // 28
        S_ENDPGM,               // 29
    ];

    for (wave64, lanes, name) in [
        (false, 32usize, "nested_exit_shape_1b_exec_wave32"),
        (true, 64usize, "nested_exit_shape_1b_exec_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("Shape 1B exec plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(!plan.loops[0].synthetic);
        assert!(plan.loops[1].synthetic);
        assert!(
            plan.loops[0].body[plan.loops[1].header],
            "L_inner must be nested inside L_outer.body"
        );
        assert_ne!(plan.loops[1].merge, plan.loops[0].merge);
        assert!(
            plan.merges
                .iter()
                .any(|m| m.selection_x && m.to_unreachable),
            "inner_gate must get an in-loop unreachable selection merge"
        );
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [lanes as u32, 1, 1])
            .expect("emit Shape 1B exec");
        dump_module(name, &module.words);
        validate_vulkan_spirv(name, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0], lanes, &mut mem);
        // s4 = 1: outer_step -> all lanes += 10 (all lanes = 10)
        // s4 = 2: inner runs s5=1 (+3,+1), s5=2 (+3,+1), s5=3 (+3, inner_done +2)
        //         -> active lanes 0..4 += 13 (total 23); inactive lanes stay 10.
        // s4 = 3: inner runs s5=4 (+3,+1), s5=5 (+3, breaks to exit_blk)
        //         -> active lanes 0..4 += 7 (total 30); inactive lanes stay 10.
        for lane in 0..lanes as u64 {
            let expected = if lane < 4 { 30 } else { 10 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "wave64={wave64} lane={lane}"
            );
        }
    }
}

#[test]
fn shape_1a_carried_value_from_non_header_inner_block_wave32_and_wave64() {
    // Non-header inner block (`inner_mid`, strictly inside `L_inner.body` and
    // NOT dominating `S_inner` because `inner_header -> outer_step` exits
    // before it) defines `s7 = s5 + 11` and exits to `exit_blk` (the sole exit
    // of both loops), where `exit_blk` reads `s7` directly without a phi
    // (`merge.carried` carries `s7` across `S_inner`).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_add_u32_imm(4, 4, 1),  //  2: outer_header: s4 += 1
        s_mov_imm(6, 0),         //  3: s6 = 0
        s_add_u32_imm(5, 5, 3),  //  4: inner_header: s5 += 3
        s_cmp_eq_s(6, 1),        //  5: s6 == s1?
        s_cbranch_scc1(5),       //  6: -> outer_step (12) [exits L_inner]
        s_add_u32_imm(7, 5, 11), //  7: inner_mid: s7 = s5 + 11 (def != inner_header)
        s_cmp_ge_u32_s(5, 0),    //  8: s5 >= s0?
        s_cbranch_scc1(4),       //  9: -> exit_blk (14) [sole exit of L_outer!]
        s_add_u32_imm(6, 6, 1),  // 10: inner_latch: s6 += 1
        s_branch(-8),            // 11: -> inner_header (4)
        s_add_u32_imm(5, 5, 10), // 12: outer_step: s5 += 10
        s_branch(-12),           // 13: -> outer_header (2)
        s_add_u32_s(5, 7, 4),    // 14: exit_blk: s5 = s7 + s4 (reads carried s7!)
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        let s7;
        'outer: loop {
            s4 += 1;
            let mut s6 = 0u32;
            loop {
                s5 += 3;
                if s6 == s1 {
                    break;
                }
                let cand = s5 + 11;
                if s5 >= s0 {
                    s7 = cand;
                    break 'outer;
                }
                s6 += 1;
            }
            s5 += 10;
        }
        s7 + s4
    };

    for (wave64, name) in [
        (false, "nested_exit_carried_non_header_wave32"),
        (true, "nested_exit_carried_non_header_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("carried non-header plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(
            !plan.merge_block(plan.loops[1].merge).carried.is_empty(),
            "s7 defined in inner_mid must be carried across S_inner"
        );
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        for (s0, s1) in [(1, 1), (10, 2), (25, 3)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn negative_controls_three_level_and_ladder_escaping_inner_stay_refused() {
    // 1. 3-level nested loop whose sole outer exit originates at depth 3 stays
    //    refused fail-closed with `"loop exit owned by a nested loop"`.
    let three_level_words = [
        s_mov_imm(4, 0),        //  0
        s_mov_imm(5, 0),        //  1
        s_mov_imm(6, 0),        //  2
        s_add_u32_imm(4, 4, 1), //  3: L0 header
        s_add_u32_imm(5, 5, 1), //  4: L1 header
        s_add_u32_imm(6, 6, 1), //  5: L2 header
        s_cmp_eq_s(6, 0),       //  6: s6 == s0?
        s_cbranch_scc1(7),      //  7: -> Exit (15) [exits L2, L1, L0!]
        s_cmp_eq_s(6, 1),       //  8: L2 latch
        s_cbranch_scc0(-4),     //  9: -> L2 header (5)
        s_cmp_eq_imm(5, 3),     // 10: L1 latch
        s_cbranch_scc0(-7),     // 11: -> L1 header (4)
        s_add_u32_imm(4, 4, 1), // 12: L0 latch
        s_branch(-11),          // 13: -> L0 header (3)
        s_branch(0),            // 14: fallthrough
        S_ENDPGM,               // 15: Exit
    ];
    for wave64 in [false, true] {
        let prog = build(&three_level_words, wave64);
        assert_eq!(
            compute_refusal(&prog, 2),
            "loop exit owned by a nested loop",
            "wave64={wave64}"
        );
    }

    // 2. Escaping inner loop containing a short-circuit ladder stays refused
    //    fail-closed outside ladders (mirroring #164).
    let ladder_in_escaping_inner = [
        s_mov_imm(4, 0),        //  0
        s_mov_imm(5, 0),        //  1
        s_add_u32_imm(4, 4, 1), //  2: outer_header
        s_mov_imm(6, 0),        //  3
        s_add_u32_imm(6, 6, 1), //  4: inner_header (starts short-circuit && ladder)
        s_cmp_eq_s(4, 0),       //  5: s4 == s0?
        s_cbranch_scc0(2),      //  6: -> inner_latch (9)
        s_cmp_eq_s(6, 1),       //  7: s6 == s1?
        s_cbranch_scc1(5),      //  8: -> Exit (14) [escapes outer from ladder!]
        s_cmp_eq_imm(6, 3),     //  9: inner_latch
        s_cbranch_scc0(-6),     // 10: -> inner_header (4)
        s_add_u32_imm(5, 5, 1), // 11: outer_step
        s_branch(-11),          // 12: -> outer_header (2)
        s_branch(0),            // 13
        S_ENDPGM,               // 14: Exit
    ];
    for wave64 in [false, true] {
        let prog = build(&ladder_in_escaping_inner, wave64);
        assert_eq!(
            compute_refusal(&prog, 2),
            "loop exit owned by a nested loop",
            "wave64={wave64}"
        );
    }
}
