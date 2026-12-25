//! #164: 2-level outer-loop continue from inside a nested loop.

use super::*;

const fn s_cmp_eq_s(src0: u8, src1: u8) -> u32 {
    0xBF06_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

#[test]
fn single_exit_inner_continue_to_outer_header_executes_wave32_and_wave64() {
    // Outer loop: s4 in 0..s0; inner loop runs s1 iterations, adding 3 to s5 in
    // inner_header and 1 in inner_body, and exits straight to outer_header from
    // inside inner_header (inner loop's sole exit is outer_header).
    let mut words = vec![
        s_mov_imm(4, 0),        //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),        //  1: s5 = 0 (accumulator)
        s_cmp_eq_s(4, 0),       //  2: outer_header: s4 == s0?
        s_cbranch_scc1(8),      //  3: -> Exit (12)
        s_add_u32_imm(4, 4, 1), //  4: s4 += 1
        s_mov_imm(6, 0),        //  5: s6 = 0 (inner counter)
        s_add_u32_imm(5, 5, 3), //  6: inner_header: s5 += 3
        s_add_u32_imm(6, 6, 1), //  7: s6 += 1
        s_cmp_eq_s(6, 1),       //  8: s6 == s1?
        s_cbranch_scc1(-8),     //  9: -> outer_header (2) [cross latch]
        s_add_u32_imm(5, 5, 1), // 10: inner_body: s5 += 1
        s_branch(-6),           // 11: inner_latch -> inner_header (6)
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    for (wave64, name) in [
        (false, "nested_continue_single_exit_wave32"),
        (true, "nested_continue_single_exit_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("single-exit nested continue plans");
        assert_eq!(plan.loops.len(), 2);
        assert_eq!(plan.loops[0].latches.len(), 1);
        assert!(plan.has_cross_latches(0));
        assert!(plan.needs_continue_phis(0));
        assert!(plan.loops[1].synthetic);
        assert_eq!(plan.loops[1].successors.len(), 1);
        assert_eq!(
            plan.merge_block(plan.loops[1].merge).next,
            crate::cfg::Target::Continue(0)
        );
        let module = emit_split(name, &prog);
        for (s0, s1, expected) in [(0, 2, 0), (1, 1, 3), (3, 4, 45), (4, 2, 28)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(expected),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn multi_exit_inner_normal_exit_and_outer_continue_executes_wave32_and_wave64() {
    // Outer loop runs s4 = 1..=4, accumulating s5.
    // Inner loop increments s6; if s6 == s0 it breaks to `normal_exit` (which
    // adds 1 to s5 and branches to outer_header as a direct outer latch).
    // Otherwise `inner_body` updates outer loop-carried s5 += 10 and, when
    // s4 == s1, executes `continue 'outer` directly (skipping `inner_latch`
    // and `normal_exit`).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_add_u32_imm(4, 4, 1),  //  2: outer_header: s4 += 1
        s_cmp_eq_imm(4, 5),      //  3: s4 == 5?
        s_cbranch_scc1(11),      //  4: -> Exit (16)
        s_mov_imm(6, 0),         //  5: s6 = 0
        s_add_u32_imm(6, 6, 1),  //  6: inner_header: s6 += 1
        s_cmp_eq_s(6, 0),        //  7: s6 == s0?
        s_cbranch_scc1(5),       //  8: -> normal_exit (14)
        s_add_u32_imm(5, 5, 10), //  9: inner_body: s5 += 10
        s_cmp_eq_s(4, 1),        // 10: s4 == s1?
        s_cbranch_scc1(-10),     // 11: -> outer_header (2) [cross latch]
        s_add_u32_imm(5, 5, 2),  // 12: inner_latch: s5 += 2
        s_branch(-8),            // 13: -> inner_header (6)
        s_add_u32_imm(5, 5, 1),  // 14: normal_exit: s5 += 1
        s_branch(-14),           // 15: -> outer_header (2) [direct outer latch]
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        'outer: loop {
            s4 += 1;
            if s4 == 5 {
                break;
            }
            let mut s6 = 0u32;
            loop {
                s6 += 1;
                if s6 == s0 {
                    break;
                }
                s5 += 10;
                if s4 == s1 {
                    continue 'outer;
                }
                s5 += 2;
            }
            s5 += 1;
        }
        s5
    };

    for (wave64, name) in [
        (false, "nested_continue_multi_exit_wave32"),
        (true, "nested_continue_multi_exit_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("multi-exit nested continue plans");
        assert_eq!(plan.loops.len(), 2);
        assert_eq!(plan.loops[0].latches.len(), 2);
        assert!(plan.has_cross_latches(0));
        assert!(plan.loops[1].synthetic);
        assert_eq!(plan.loops[1].successors.len(), 2);
        let mb = plan.merge_block(plan.loops[1].merge);
        assert!(
            mb.dispatch_targets
                .contains(&crate::cfg::Target::Continue(0))
        );
        assert_eq!(
            mb.dispatch_targets.last(),
            Some(&crate::cfg::Target::Continue(0)),
            "existing 3-way test exercises Target::Continue(0) in the default slot"
        );
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        for (s0, s1) in [(1, 1), (3, 9), (3, 2), (4, 1), (4, 4)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn multi_exit_three_way_switch_and_cross_latch_edge_cast_execute_wave32_and_wave64() {
    // Inner loop has 3 attributed successors: two normal exits `arm_a` and
    // `arm_b` joining at `join_blk -> outer_header`, PLUS `outer_header`
    // (`Target::Continue(0)`), exercising 3-way `OpSwitch` dispatch alongside
    // an f32->u32 bitcast edge cast on the cross-latch edge `(latch, outer_header)`.
    let words: [u32; 25] = [
        s_mov_imm(4, 0),        //  0: s4 = 0
        0x7E04_0280,            //  1: v_mov_b32 v2, 0 (Ty::U32)
        0x7E06_02FF,            //  2: v_mov_b32 v3, 0.5f32
        0x3F00_0000,            //  3
        s_add_u32_imm(4, 4, 1), //  4: outer_header: s4 += 1
        s_cmp_eq_imm(4, 3),     //  5: s4 == 3?
        s_cbranch_scc1(14),     //  6: -> Exit (21)
        s_mov_imm(6, 0),        //  7: s6 = 0
        s_add_u32_imm(6, 6, 1), //  8: inner_header: s6 += 1
        s_cmp_eq_imm(0, 1),     //  9: s0 == 1?
        s_cbranch_scc1(6),      // 10: -> arm_a (17)
        s_cmp_eq_imm(0, 2),     // 11: inner_mid: s0 == 2?
        s_cbranch_scc1(6),      // 12: -> arm_b (19)
        0x0604_06F2,            // 13: inner_body: v_add_f32 v2, 1.0, v3 (Ty::F32 -> 1.5)
        s_cmp_eq_imm(6, 2),     // 14: s6 == 2?
        s_cbranch_scc1(-12),    // 15: -> outer_header (4) [cross latch with f32->u32 cast]
        s_branch(-9),           // 16: inner_latch -> inner_header (8)
        0x7E04_028B,            // 17: arm_a: v_mov_b32 v2, 11
        s_branch(1),            // 18: -> join_blk (20)
        0x7E04_0296,            // 19: arm_b: v_mov_b32 v2, 22
        s_branch(-17),          // 20: join_blk -> outer_header (4)
        0x7E02_0280,            // 21: Exit: v_mov_b32 v1, 0
        0xDC70_8000,            // 22: global_store_dword v1, v2, s[2:3]
        0x0002_0201,            // 23
        S_ENDPGM,               // 24
    ];

    const BASE: u64 = 0x1000_0000;
    for (wave64, name) in [
        (false, "nested_continue_three_way_cast_wave32"),
        (true, "nested_continue_three_way_cast_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("3-way nested continue plans");
        assert!(plan.has_cross_latches(0));
        assert_eq!(plan.loops[1].successors.len(), 3);
        let mb = plan.merge_block(plan.loops[1].merge);
        assert!(
            mb.dispatch_targets
                .contains(&crate::cfg::Target::Continue(0))
        );
        assert_eq!(
            mb.dispatch_targets.last(),
            Some(&crate::cfg::Target::Continue(0)),
            "existing 3-way test exercises Target::Continue(0) in the default slot"
        );
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        assert!(
            opcodes(&module.words).contains(&OP_BITCAST),
            "cross-latch f32->u32 edge cast must emit OpBitcast"
        );
        assert!(
            opcodes(&module.words).contains(&OP_SWITCH),
            "3-way inner dispatch must emit OpSwitch"
        );
        for (s0, expected) in [(0, 1.5f32.to_bits()), (1, 11), (2, 22)] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &module.words,
                &[s0, 0, BASE as u32, (BASE >> 32) as u32],
                &mut mem,
            );
            assert_eq!(
                mem.get(&BASE).copied(),
                Some(expected),
                "wave64={wave64} s0={s0}"
            );
        }
    }
}

#[test]
fn split_outer_header_and_entry_preheader_nested_continue_execute_wave32_and_wave64() {
    // 1. Split outer header: outer_header chooses between arm_a (s5 += 2) and
    //    arm_b (s5 += 5) reconverging at mid_join, which either exits or enters
    //    a single-exit inner loop whose header continues directly to outer_header.
    let mut split_words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_cmp_eq_imm(0, 0),      //  2: outer_header (split!): s0 == 0?
        s_cbranch_scc1(2),       //  3: -> arm_b (6)
        s_add_u32_imm(5, 5, 2),  //  4: arm_a: s5 += 2
        s_branch(1),             //  5: -> mid_join (7)
        s_add_u32_imm(5, 5, 5),  //  6: arm_b: s5 += 5
        s_add_u32_imm(4, 4, 1),  //  7: mid_join: s4 += 1
        s_cmp_eq_imm(4, 4),      //  8: s4 == 4?
        s_cbranch_scc1(6),       //  9: -> Exit (16)
        s_mov_imm(6, 0),         // 10: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 11: inner_header: s6 += 1
        s_add_u32_imm(5, 5, 10), // 12: s5 += 10
        s_cmp_eq_imm(6, 2),      // 13: s6 == 2?
        s_cbranch_scc1(-13),     // 14: -> outer_header (2) [cross latch]
        s_branch(-5),            // 15: inner_latch -> inner_header (11)
    ];
    split_words.extend(STORE_S5);
    split_words.push(S_ENDPGM);

    for (wave64, name) in [
        (false, "nested_continue_split_outer_header_wave32"),
        (true, "nested_continue_split_outer_header_wave64"),
    ] {
        let prog = build(&split_words, wave64);
        let plan = crate::cfg::plan(&prog).expect("split outer header nested continue plans");
        assert!(plan.header_body[plan.loops[0].header].is_some());
        assert!(plan.has_cross_latches(0));
        let module = emit_split(name, &prog);
        // s0 == 0: 4 entries of arm_b (+5 each = 20) + 3 outer iters * 2 inner iters * 10 (60) = 80
        assert_eq!(run_cfg_shader(&module, 0, 0), Some(80), "wave64={wave64}");
        // s0 == 1: 4 entries of arm_a (+2 each = 8) + 60 = 68
        assert_eq!(run_cfg_shader(&module, 1, 0), Some(68), "wave64={wave64}");
    }

    // 2. Entry preheader (`outer.header == 0`): strip a dummy preheader so the
    //    outer loop header becomes block 0, reading push inputs s0 (counter)
    //    and s1 (accumulator), with a single-exit inner loop continuing to 0.
    for (wave64, name) in [
        (false, "nested_continue_entry_preheader_wave32"),
        (true, "nested_continue_entry_preheader_wave64"),
    ] {
        let mut clean_words = vec![
            s_mov_imm(7, 0),         //  0: dummy preheader (dropped below; s7 unused)
            s_cmp_eq_imm(0, 3),      //  1: outer_header (becomes block 0): s0 == 3?
            s_cbranch_scc1(7),       //  2: -> Exit (10)
            s_add_u32_imm(0, 0, 1),  //  3: s0 += 1
            s_mov_imm(6, 0),         //  4: s6 = 0
            s_add_u32_imm(1, 1, 10), //  5: inner_header: s1 += 10
            s_add_u32_imm(6, 6, 1),  //  6: s6 += 1
            s_cmp_eq_imm(6, 2),      //  7: s6 == 2?
            s_cbranch_scc1(-8),      //  8: -> outer_header (1) [cross latch]
            s_branch(-5),            //  9: inner_latch -> inner_header (5)
        ];
        clean_words.extend([0x7E00_0201, 0x7E02_0280, 0xDC70_8000, 0x0002_0001, S_ENDPGM]);
        let mut prog = build(&clean_words, wave64);
        let pre_pos = prog.blocks[1].preds.iter().position(|&p| p == 0).unwrap();
        prog.blocks[1].preds.remove(pre_pos);
        for phi in &mut prog.blocks[1].phis {
            phi.args.remove(pre_pos);
        }
        prog.blocks.remove(0);
        for block in &mut prog.blocks {
            for pred in &mut block.preds {
                *pred -= 1;
            }
            block.exit = match block.exit {
                Exit::Jump(t) => Exit::Jump(t - 1),
                Exit::Branch { taken, not_taken } => Exit::Branch {
                    taken: taken - 1,
                    not_taken: not_taken - 1,
                },
                other => other,
            };
        }
        let plan = crate::cfg::plan(&prog).expect("entry_preheader nested continue plans");
        assert!(plan.entry_preheader);
        assert_eq!(plan.loops[0].header, 0);
        assert!(plan.has_cross_latches(0));
        assert!(plan.needs_continue_phis(0));
        let module = emit_split(name, &prog);
        // s0=1, s1=5 -> 2 outer iters * 2 inner iters * 10 = +40 -> 45
        assert_eq!(run_cfg_shader(&module, 1, 5), Some(45), "wave64={wave64}");
        // s0=3, s1=7 -> 0 outer iters -> 7
        assert_eq!(run_cfg_shader(&module, 3, 7), Some(7), "wave64={wave64}");
    }
}

#[test]
fn wave_exec_nested_continue_executes_wave32_and_wave64() {
    // Per-lane EXEC-predicated work inside a 2-level nested loop where the
    // inner loop continues directly to outer_header on s4 == 2 and exits
    // normally on s5 == 3, validating both wave32 (32 lanes) and wave64 (64
    // lanes) with `spirv-val` + `eval_spirv_wave`.
    let words: [u32; 23] = [
        0x3400_0082,            //  0: v_lshlrev_b32 v0, 2, v0 (byte offset = lane * 4)
        0x7E02_0280,            //  1: v_mov_b32 v1, 0 (per-lane sum)
        s_mov_imm(4, 0),        //  2: s4 = 0 (outer counter)
        0xBE8C_047E,            //  3: s_mov_b64 s[12:13], exec (save full exec)
        0xBEFE_040C,            //  4: outer_header: s_mov_b64 exec, s[12:13]
        s_add_u32_imm(4, 4, 1), //  5: s4 += 1
        s_cmp_eq_imm(4, 4),     //  6: s4 == 4? (runs s4 = 1, 2, 3)
        s_cbranch_scc1(12),     //  7: -> Exit (20)
        s_mov_imm(5, 0),        //  8: s5 = 0 (inner counter)
        0x7D88_0090,            //  9: v_cmp_gt_u32 vcc, 16, v0 (lanes 0..4)
        0xBE8E_246A,            // 10: s_and_saveexec_b64 s[14:15], vcc
        s_add_u32_imm(5, 5, 1), // 11: inner_header: s5 += 1
        0x4A02_0281,            // 12: v_add_nc_u32 v1, 1, v1 (lanes 0..4 += 1)
        s_cmp_eq_imm(5, 3),     // 13: s5 == 3?
        s_cbranch_scc1(4),      // 14: -> normal_exit (19)
        s_cmp_eq_imm(4, 2),     // 15: inner_body: s4 == 2?
        s_cbranch_scc1(-13),    // 16: -> outer_header (4) [cross latch]
        0x4A02_028A,            // 17: inner_latch: v_add_nc_u32 v1, 10, v1 (lanes 0..4 += 10)
        s_branch(-8),           // 18: -> inner_header (11)
        s_branch(-16),          // 19: normal_exit -> outer_header (4)
        0xDC70_8000,            // 20: Exit: global_store_dword v0, v1, s[0:1]
        0x0000_0100,            // 21
        S_ENDPGM,               // 22
    ];

    for (wave64, lanes, name) in [
        (false, 32usize, "nested_continue_exec_wave32"),
        (true, 64usize, "nested_continue_exec_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("exec nested continue plans");
        assert!(plan.has_cross_latches(0));
        assert_eq!(plan.loops[1].successors.len(), 2);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [lanes as u32, 1, 1])
            .expect("emit exec nested continue");
        dump_module(name, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0], lanes, &mut mem);
        // Active lanes 0..4:
        //   s4 = 1: inner runs 3 headers (+3) and 2 latches (+20) -> 23
        //   s4 = 2: inner runs 1 header (+1), continues outer -> 24
        //   s4 = 3: inner runs 3 headers (+3) and 2 latches (+20) -> 47
        // Inactive lanes 4..lanes: 0
        for lane in 0..lanes as u64 {
            let expected = if lane < 4 { 47 } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "wave64={wave64} lane={lane}"
            );
        }
    }
}

#[test]
fn multi_exit_three_way_switch_continue_in_literal_slot_wave32_and_wave64() {
    // 3-way `OpSwitch` inner dispatch where `Target::Continue(0)` lands in a
    // literal case slot (`dispatch_targets[0]`) rather than the default slot,
    // verifying the continue-case trampoline and `OpPhi` predecessor rewrite
    // under `spirv-val --target-env vulkan1.3` on wave32 and wave64.
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_add_u32_imm(4, 4, 1),  //  2: outer_header: s4 += 1
        s_cmp_eq_imm(4, 4),      //  3: s4 == 4? (runs s4 = 1, 2, 3)
        s_cbranch_scc1(16),      //  4: -> Exit (21)
        s_mov_imm(6, 0),         //  5: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  //  6: inner_header: s6 += 1
        s_add_u32_imm(5, 5, 10), //  7: s5 += 10
        s_cmp_eq_s(4, 1),        //  8: s4 == s1?
        s_cbranch_scc1(-8),      //  9: -> outer_header (2) [cross latch FIRST -> literal slot 0]
        s_cmp_eq_imm(0, 1),      // 10: inner_mid: s0 == 1?
        s_cbranch_scc1(4),       // 11: -> arm_a (16)
        s_cmp_eq_imm(6, 2),      // 12: inner_body: s6 == 2?
        s_cbranch_scc1(4),       // 13: -> arm_b (18)
        s_add_u32_imm(5, 5, 2),  // 14: inner_latch: s5 += 2
        s_branch(-10),           // 15: -> inner_header (6)
        s_add_u32_imm(5, 5, 1),  // 16: arm_a: s5 += 1
        s_branch(1),             // 17: -> join_blk (19)
        s_add_u32_imm(5, 5, 3),  // 18: arm_b: s5 += 3 (falls through to join_blk)
        s_add_u32_imm(5, 5, 5),  // 19: join_blk: s5 += 5
        s_branch(-19),           // 20: -> outer_header (2)
    ];
    words.extend(STORE_S5); // 21..25
    words.push(S_ENDPGM); // 25

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        'outer: loop {
            s4 += 1;
            if s4 == 4 {
                break;
            }
            let mut s6 = 0u32;
            loop {
                s6 += 1;
                s5 += 10;
                if s4 == s1 {
                    continue 'outer;
                }
                if s0 == 1 {
                    s5 += 1;
                    break;
                }
                if s6 == 2 {
                    s5 += 3;
                    break;
                }
                s5 += 2;
            }
            s5 += 5;
        }
        s5
    };

    for (wave64, name) in [
        (false, "nested_continue_three_way_literal_slot_wave32"),
        (true, "nested_continue_three_way_literal_slot_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("literal-slot 3-way nested continue plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(plan.has_cross_latches(0));
        assert_eq!(plan.loops[1].successors.len(), 3);
        let mb = plan.merge_block(plan.loops[1].merge);
        assert_eq!(mb.dispatch_targets.len(), 3);
        assert_eq!(
            mb.dispatch_targets[0],
            crate::cfg::Target::Continue(0),
            "Target::Continue(0) must occupy literal case slot 0"
        );
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        assert!(
            opcodes(&module.words).contains(&OP_SWITCH),
            "3-way inner dispatch must emit OpSwitch"
        );
        for (s0, s1) in [(1, 9), (0, 9), (1, 2), (0, 1)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn in_loop_all_exit_three_way_switch_with_preceding_direct_latch_wave32_and_wave64() {
    // Outer loop has a direct latch (`outer_header` continuing directly to
    // itself on `s4 == 1`) visited before the inner multi-exit loop, while the
    // inner loop has 3 attributed successors inside `outer.body` whose join is
    // `Exit` outside `outer.body` (`in_loop_all_exit` -> unreachable
    // `dispatch_x` + 3-way `OpSwitch` with `Target::Continue(0)`).
    // Verifies `header .. continue .. merge` ordering in `cfg/order.rs` and
    // `spirv-val --target-env vulkan1.3` on both wave32 and wave64.
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_add_u32_imm(4, 4, 1),  //  2: outer_header: s4 += 1
        s_add_u32_imm(5, 5, 1),  //  3: s5 += 1
        s_cmp_eq_imm(4, 1),      //  4: s4 == 1?
        s_cbranch_scc1(-4),      //  5: -> outer_header (2) [preceding direct outer latch]
        s_mov_imm(6, 0),         //  6: inner_pre: s6 = 0
        s_add_u32_imm(6, 6, 1),  //  7: inner_header: s6 += 1
        s_cmp_eq_imm(0, 1),      //  8: s0 == 1?
        s_cbranch_scc1(8),       //  9: -> arm_a (18)
        s_cmp_eq_imm(0, 2),      // 10: inner_mid: s0 == 2?
        s_cbranch_scc1(10),      // 11: -> arm_b (22)
        s_add_u32_imm(5, 5, 10), // 12: inner_body: s5 += 10
        s_cmp_eq_s(4, 1),        // 13: s4 == s1?
        s_cbranch_scc1(-13),     // 14: -> outer_header (2) [cross latch]
        s_cmp_eq_imm(6, 2),      // 15: inner_check: s6 == 2?
        s_cbranch_scc1(1),       // 16: -> arm_a (18)
        s_branch(-11),           // 17: inner_latch: -> inner_header (7)
        s_add_u32_imm(5, 5, 20), // 18: arm_a: s5 += 20
        s_cmp_eq_imm(4, 4),      // 19: s4 == 4?
        s_cbranch_scc1(5),       // 20: -> Exit (26)
        s_branch(-20),           // 21: -> outer_header (2)
        s_add_u32_imm(5, 5, 40), // 22: arm_b: s5 += 40
        s_cmp_eq_imm(4, 4),      // 23: s4 == 4?
        s_cbranch_scc1(1),       // 24: -> Exit (26)
        s_branch(-24),           // 25: -> outer_header (2)
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        'outer: loop {
            s4 += 1;
            s5 += 1;
            if s4 == 1 {
                continue 'outer;
            }
            let mut s6 = 0u32;
            loop {
                s6 += 1;
                if s0 == 1 {
                    s5 += 20;
                    if s4 == 4 {
                        break 'outer;
                    }
                    continue 'outer;
                }
                if s0 == 2 {
                    s5 += 40;
                    if s4 == 4 {
                        break 'outer;
                    }
                    continue 'outer;
                }
                s5 += 10;
                if s4 == s1 {
                    continue 'outer;
                }
                if s6 == 2 {
                    s5 += 20;
                    if s4 == 4 {
                        break 'outer;
                    }
                    continue 'outer;
                }
            }
        }
        s5
    };

    for (wave64, name) in [
        (
            false,
            "nested_continue_in_loop_all_exit_direct_latch_wave32",
        ),
        (true, "nested_continue_in_loop_all_exit_direct_latch_wave64"),
    ] {
        let prog = build(&words, wave64);
        let plan = crate::cfg::plan(&prog).expect("in_loop_all_exit nested continue plans");
        assert_eq!(plan.loops.len(), 2);
        assert!(plan.has_cross_latches(0));
        assert_eq!(plan.loops[1].successors.len(), 3);
        let inner_merge = plan.merge_block(plan.loops[1].merge);
        assert!(inner_merge.to_unreachable);
        assert!(
            inner_merge
                .dispatch_targets
                .contains(&crate::cfg::Target::Continue(0))
        );
        assert!(
            plan.merges.iter().any(|m| m.dispatch_x && m.to_unreachable),
            "expected unreachable dispatch_x merge"
        );
        let n = prog.blocks.len();
        let loops = plan.loops.len();
        let pos = |id: usize| {
            plan.nodes
                .iter()
                .position(|node| node.id(n, loops) == id)
                .expect("node in plan.nodes")
        };
        for lp in &plan.loops {
            assert!(
                pos(lp.header) < pos(lp.continue_node) && pos(lp.continue_node) < pos(lp.merge),
                "header .. continue .. merge violated for loop {lp:?}"
            );
        }
        let module = emit_split(name, &prog);
        validate_vulkan_spirv(name, &module.words);
        assert!(opcodes(&module.words).contains(&OP_SWITCH));
        assert!(opcodes(&module.words).contains(&OP_UNREACHABLE));
        for (s0, s1) in [(0, 2), (0, 3), (1, 9), (2, 9)] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "wave64={wave64} s0={s0} s1={s1}"
            );
        }
    }
}
