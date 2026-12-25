//! Non-dominated acyclic merges, short-circuit chains, and irreducible cycle refusal.

use super::*;

#[test]
fn short_circuit_and_or_with_phis_at_y_and_m_emits_and_executes() {
    // B0: s4 = 10 ; if (s0 == 0) goto B1 else goto Y
    // B1: s4 = 20 ; if (s1 == 0) goto X else goto Y
    // X:  s5 = 60 ; goto M
    // Y:  s5 = s4 + 1 ; goto M    (phi s4 = [B0:10, B1:20])
    // M:  s6 = s5 + 7 ; store s6  (phi s5 = [X:60, Y:s4+1])
    let words = [
        s_mov_imm(4, 10),     // 0: s4 = 10
        s_cmp_eq_imm(0, 0),   // 1: scc = (s0 == 0)
        s_cbranch_scc0(4),    // 2: if !scc -> Y (word 7)
        s_mov_imm(4, 20),     // 3: B1: s4 = 20
        s_cmp_eq_imm(1, 0),   // 4: scc = (s1 == 0)
        s_cbranch_scc0(1),    // 5: if !scc -> Y (word 7)
        s_branch(2),          // 6: goto X (word 9) -- Wait: let's put X at 7? No, B1 falls through to X if inverted!
        // Let's keep Y at word 7, X at word 9:
        s_add_u32_imm(5, 4, 1), // 7: Y: s5 = s4 + 1
        s_branch(1),          // 8: goto M (word 10)
        s_mov_imm(5, 60),     // 9: X: s5 = 60
        s_add_u32_imm(6, 5, 7), // 10: M: s6 = s5 + 7
        0x7E00_0206,          // 11: v_mov_b32 v0, s6
        0x7E02_0280,          // 12: v_mov_b32 v1, 0
        0xDC70_8000,          // 13: global_store_dword v1, v0, s[2:3]
        0x0002_0001,          // 14
        S_ENDPGM,             // 15
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("short_circuit_and_or_phis", &module.words);

    assert_eq!(run_cfg_shader(&module, 0, 0), Some(67)); // B0 -> B1 -> X -> M: 60 + 7
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(28)); // B0 -> B1 -> Y -> M: 20 + 1 + 7
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(18)); // B0 -> Y -> M: 10 + 1 + 7
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(18)); // B0 -> Y -> M: 10 + 1 + 7
}

#[test]
fn shared_tail_diamond_with_phis_at_t_and_m_emits_and_executes() {
    // B0 -> B1 | B2
    // B1 -> T | M  (sets s4 = 10; if s1==0 goto T else s5=100; goto M)
    // B2 -> T | M  (sets s4 = 20; if s1==1 goto T else s5=200; goto M)
    // T  -> M      (phi s4 = [B1:10, B2:20]; s5 = s4 + 3)
    // M  -> store s5 (phi s5 = [B1:50, B2:60, T:s4+3])
    let words = [
        s_cmp_eq_imm(0, 0),     // 0: scc = (s0 == 0)
        s_cbranch_scc0(4),      // 1: if !scc -> B2 (word 6)
        s_mov_imm(4, 10),       // 2: B1: s4 = 10
        s_cmp_eq_imm(1, 0),     // 3: scc = (s1 == 0)
        s_cbranch_scc1(6),      // 4: if scc -> T (word 11)
        s_mov_imm(5, 50),       // 5: s5 = 50; goto M? Wait: jump over B2 & T!
        s_branch(7),            // 6: goto M (word 14) -- shift B2 to 7!
        // Let's index carefully:
        // 0: cmp s0==0
        // 1: cbranch_scc0 -> B2 (word 7) -> rel = 7 - 2 = 5
        // 2: B1: s4 = 10
        // 3: cmp s1==0
        // 4: cbranch_scc1 -> T (word 12) -> rel = 12 - 5 = 7
        // 5: s5 = 50
        // 6: branch -> M (word 14) -> rel = 14 - 7 = 7
        // 7: B2: s4 = 20
        // 8: cmp s1==1
        // 9: cbranch_scc1 -> T (word 12) -> rel = 12 - 10 = 2
        // 10: s5 = 60
        // 11: branch -> M (word 14) -> rel = 14 - 12 = 2
        // 12: T: s5 = s4 + 3
        // 13: branch -> M (word 14) -> rel = 0
        // 14: M: store s5
        S_ENDPGM,
    ];
    let _ = words;
    let diamond_words = [
        s_cmp_eq_imm(0, 0),     // 0
        s_cbranch_scc0(5),      // 1 -> 7
        s_mov_imm(4, 10),       // 2: B1
        s_cmp_eq_imm(1, 0),     // 3
        s_cbranch_scc1(7),      // 4 -> 12 (T)
        s_mov_imm(5, 50),       // 5: B1_M
        s_branch(7),            // 6 -> 14 (M)
        s_mov_imm(4, 20),       // 7: B2
        s_cmp_eq_imm(1, 1),     // 8
        s_cbranch_scc1(2),      // 9 -> 12 (T)
        s_mov_imm(5, 60),       // 10: B2_M
        s_branch(2),            // 11 -> 14 (M)
        s_add_u32_imm(5, 4, 3), // 12: T
        s_branch(0),            // 13 -> 14 (M)
        0x7E00_0205,            // 14: M: v_mov_b32 v0, s5
        0x7E02_0280,            // 15: v_mov_b32 v1, 0
        0xDC70_8000,            // 16: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 17
        S_ENDPGM,               // 18
    ];
    let program = build(&diamond_words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("shared_tail_diamond_phis", &module.words);

    assert_eq!(run_cfg_shader(&module, 0, 0), Some(13)); // B0 -> B1 -> T -> M: 10 + 3
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(50)); // B0 -> B1 -> B1_M -> M: 50
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(23)); // B0 -> B2 -> T -> M: 20 + 3
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(60)); // B0 -> B2 -> B2_M -> M: 60
}

#[test]
fn deep_acyclic_short_circuit_chain_is_strictly_linear_and_executes() {
    // 28 sequential short-circuit branches:
    // B_k (k = 0..28):
    //   s4 = k + 1
    //   if (s0 == k) goto Y  (short-circuit exit with phi s4 = k + 1)
    //   else goto B_{k+1}
    // B_28 (X): s5 = 63 ; goto M
    // Y: s5 = s4 + 10 ; goto M
    // M: store s5
    const STAGES: usize = 28;
    let mut words = Vec::new();
    let stride = 3usize; // s_mov_imm, s_cmp_eq_imm, s_cbranch_scc1
    let y_idx = STAGES * stride + 2; // after X (s_mov_imm + s_branch)
    for k in 0..STAGES {
        let cur = words.len();
        words.push(s_mov_imm(4, (k + 1) as u8));
        words.push(s_cmp_eq_imm(0, k as u8));
        let rel = (y_idx as isize) - ((cur + 3) as isize);
        words.push(s_cbranch_scc1(rel as i16));
    }
    // X:
    words.push(s_mov_imm(5, 63));
    words.push(s_branch(2)); // skip Y (2 words) -> M
    // Y:
    assert_eq!(words.len(), y_idx);
    words.push(s_add_u32_imm(5, 4, 10));
    words.push(s_branch(0)); // -> M
    // M:
    words.extend([0x7E00_0205, 0x7E02_0280, 0xDC70_8000, 0x0002_0001, S_ENDPGM]);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("deep_short_circuit_28", &module.words);

    // Strictly linear O(N): ~25-40 words per stage, nowhere near exponential.
    assert!(
        module.words.len() < 3000,
        "expected linear SPIR-V size, got {} words",
        module.words.len()
    );
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(11)); // stage 0 -> Y: 1 + 10
    assert_eq!(run_cfg_shader(&module, 15, 0), Some(26)); // stage 15 -> Y: 16 + 10
    assert_eq!(run_cfg_shader(&module, 27, 0), Some(38)); // stage 27 -> Y: 28 + 10
    assert_eq!(run_cfg_shader(&module, 99, 0), Some(63)); // fell through to X: 63
}

#[test]
fn mixed_vcc_exec_and_mask_ops_across_non_dominated_merges() {
    // B0: v1 = 5; vcc = (8 > v0); saved = exec; exec &= vcc; if (!exec) goto Y
    // B1: v1 = 7; vcc = (4 == v0); s_and_b64 s[14:15], s[12:13], vcc; s_cbranch_vccnz -> X else Y
    // X:  v1 = 9; exec = saved; goto M
    // Y:  exec = saved; goto M     (EXEC phi across B0 & B1; v1 phi across B0 & B1)
    // M:  global_store_dword v2, v1, s[2:3]  (predicated by restored EXEC phi!)
    let words = [
        0x7E02_0285, // 0: v_mov_b32 v1, 5
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0x7D88_0088, // 2: v_cmp_gt_u32 vcc, 8, v0
        0xBE8C_246A, // 3: s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0007, // 4: s_cbranch_execz -> Y (word 12)
        0x7E02_0287, // 5: B1: v_mov_b32 v1, 7
        0x7D84_0084, // 6: v_cmp_eq_u32 vcc, 4, v0
        0x878E_6A0C, // 7: s_and_b64 s[14:15], s[12:13], vcc
        0xBF87_0005, // 8: s_cbranch_vccnz -> X (word 14)
        0xBF82_0002, // 9: s_branch -> Y (word 12)
        0xBF80_0000, // 10: s_nop
        0xBF80_0000, // 11: s_nop
        0xBEFE_040C, // 12: Y: s_mov_b64 exec, s[12:13]
        0xBF82_0002, // 13: s_branch -> M (word 16)
        0x7E02_0289, // 14: X: v_mov_b32 v1, 9
        0xBEFE_040C, // 15: s_mov_b64 exec, s[12:13]
        0xDC70_8000, // 16: M: global_store_dword v2, v1, s[2:3]
        0x0002_0102, // 17
        S_ENDPGM,    // 18
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("thread id");
    let io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        ..no_io()
    };
    let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit");
    dump_module("mixed_vcc_exec_non_dominated", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));

    const BASE: u64 = 0x2000_0000;
    // Empty EXEC ballot (0), v0=9 -> B0 -> Y -> M: lane keeps v1 = 5
    let mut env0 = cfg_interp::Env {
        push: vec![0, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [9, 0, 0],
        ballot_bits: 0,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env0);
    assert_eq!(env0.memory.get(&BASE).copied(), Some(5));

    // Active EXEC ballot (1), v0=0 -> B0 -> B1 -> Y (vccnz=0) -> M: v1 = 7
    let mut env1 = cfg_interp::Env {
        push: vec![0, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [0, 0, 0],
        ballot_bits: 1,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env1);
    assert_eq!(env1.memory.get(&BASE).copied(), Some(7));

    // Active EXEC ballot (1), v0=4 -> B0 -> B1 -> X (vccnz=1) -> M: v1 = 9
    let mut env2 = cfg_interp::Env {
        push: vec![0, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [4, 0, 0],
        ballot_bits: 1,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env2);
    assert_eq!(env2.memory.get(&BASE).copied(), Some(9));
}

#[test]
fn non_dominated_selection_inside_loop_body_and_with_break_executes() {
    // Case A: non-dominated short-circuit inside a loop body that rejoins at latch:
    //   s4 = 0 ; s5 = 0 ;
    //   loop:
    //     s4 += 1 ; goto B0
    //     B0: if (s4 == 1) goto B1 else goto Y
    //     B1: if (s0 == 0) goto X else goto Y
    //     X: s5 += 10 ; goto latch
    //     Y: s5 += 20 ; goto latch
    //   latch: while (s4 != 3) ; store s5
    let loop_body_dag = [
        s_mov_imm(4, 0),         // 0: s4 = 0
        s_mov_imm(5, 0),         // 1: s5 = 0
        s_add_u32_imm(4, 4, 1),  // 2: H: s4 += 1
        s_branch(0),             // 3: -> B0 (word 4)
        s_cmp_eq_imm(4, 1),      // 4: B0: scc = (s4 == 1)
        s_cbranch_scc0(4),       // 5: if !scc -> Y (word 10)
        s_cmp_eq_imm(0, 0),      // 6: B1: scc = (s0 == 0)
        s_cbranch_scc0(2),       // 7: if !scc -> Y (word 10)
        s_add_u32_imm(5, 5, 10), // 8: X: s5 += 10
        s_branch(1),             // 9: -> latch (word 11)
        s_add_u32_imm(5, 5, 20), // 10: Y: s5 += 20
        s_cmp_lg_imm(4, 3),      // 11: latch: scc = (s4 != 3)
        s_cbranch_scc1(-11),     // 12: if scc -> H (word 2)
        0x7E00_0205,             // 13: v_mov_b32 v0, s5
        0x7E02_0280,             // 14: v_mov_b32 v1, 0
        0xDC70_8000,             // 15: global_store_dword v1, v0, s[2:3]
        0x0002_0001,             // 16
        S_ENDPGM,                // 17
    ];
    let prog_a = build(&loop_body_dag, false);
    let plan_a = crate::cfg::plan(&prog_a).expect("structured");
    assert_eq!(plan_a.loops.len(), 1);
    assert_eq!(plan_a.ladders.len(), 1);
    let mod_a = emit_compute(&prog_a, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("loop_with_non_dominated_body", &mod_a.words);
    // s0 == 0: iter1 takes X (+10), iter2 takes Y (+20), iter3 takes Y (+20) => 50
    assert_eq!(run_cfg_shader(&mod_a, 0, 0), Some(50));
    // s0 == 1: iter1..3 all take Y (+20 each) => 60
    assert_eq!(run_cfg_shader(&mod_a, 1, 0), Some(60));

    // Case B: non-dominated short-circuit inside a loop with a `break` to loop merge:
    //   s4 = 0 ; s5 = 0 ;
    //   loop:
    //     s4 += 1 ; goto B0
    //     B0: if (s4 == 2) goto B1 else goto Y
    //     B1: if (s0 == 0) break else goto Y
    //     Y: s5 += 1
    //   while (s4 != 4) ; store s5
    let loop_break_dag = [
        s_mov_imm(4, 0),        // 0
        s_mov_imm(5, 0),        // 1
        s_add_u32_imm(4, 4, 1), // 2: H
        s_branch(0),            // 3 -> B0 (word 4)
        s_cmp_eq_imm(4, 2),     // 4: B0
        s_cbranch_scc0(2),      // 5 -> Y (word 8)
        s_cmp_eq_imm(0, 0),     // 6: B1
        s_cbranch_scc1(3),      // 7 -> M (break directly to M, word 11)
        s_add_u32_imm(5, 5, 1), // 8: Y: s5 += 1
        s_cmp_lg_imm(4, 4),     // 9: latch
        s_cbranch_scc1(-9),     // 10 -> H (word 2), else fallthrough -> M (word 11)
        0x7E00_0205,            // 11: M: store s5
        0x7E02_0280,            // 12
        0xDC70_8000,            // 13
        0x0002_0001,            // 14
        S_ENDPGM,               // 15
    ];
    let prog_b = build(&loop_break_dag, false);
    let plan_b = crate::cfg::plan(&prog_b).expect("structured");
    assert_eq!(plan_b.loops.len(), 1);
    assert_eq!(plan_b.ladders.len(), 1);
    let mod_b = emit_compute(&prog_b, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("loop_with_non_dominated_break", &mod_b.words);
    // s0 == 0: iter1 (+1), iter2 breaks => s5 = 1
    assert_eq!(run_cfg_shader(&mod_b, 0, 0), Some(1));
    // s0 == 1: runs all 4 iters => s5 = 4
    assert_eq!(run_cfg_shader(&mod_b, 1, 0), Some(4));
}

#[test]
fn shared_early_returns_and_subloop_inside_non_dominated_dag_execute() {
    // 1. Shared early returns (`early_returns_that_share_an_end_block`):
    let early_ret_words = [
        s_cmp_eq_imm(0, 0), // 0: if (s0 == 0) return
        s_cbranch_scc1(7),  // 1 -> 9 (End)
        s_cmp_eq_imm(1, 0), // 2: if (s1 == 0) return
        s_cbranch_scc1(5),  // 3 -> 9 (End)
        0x7E00_0285,        // 4: v_mov_b32 v0, 5
        0x7E02_0280,        // 5: v_mov_b32 v1, 0
        0xDC70_8000,        // 6: global_store_dword v1, v0, s[2:3]
        0x0002_0001,        // 7
        S_ENDPGM,           // 8
        S_ENDPGM,           // 9
    ];
    let early_prog = build(&early_ret_words, false);
    let early_mod = emit_compute(&early_prog, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("shared_early_returns_exec", &early_mod.words);
    assert_eq!(run_cfg_shader(&early_mod, 0, 1), None);
    assert_eq!(run_cfg_shader(&early_mod, 1, 0), None);
    assert_eq!(run_cfg_shader(&early_mod, 0, 0), None);
    assert_eq!(run_cfg_shader(&early_mod, 1, 1), Some(5));

    // 2. Sub-loop inside a non-dominated DAG:
    //    B0: s4 = 1 ; if (s0 == 0) goto B1 else goto Y
    //    B1: s4 = 2 ; if (s1 == 0) goto L else goto Y
    //    L:  do { s4 += 10 } while (s4 < 22) ; s5 = s4 ; goto M
    //    Y:  s5 = s4 + 1 ; goto M
    //    M:  store s5
    let subloop_words = [
        s_mov_imm(4, 1),        // 0: B0
        s_cmp_eq_imm(0, 0),     // 1
        s_cbranch_scc0(6),      // 2 -> Y (word 9)
        s_mov_imm(4, 2),        // 3: B1
        s_cmp_eq_imm(1, 0),     // 4
        s_cbranch_scc0(3),      // 5 -> Y (word 9)
        // L:
        s_add_u32_imm(4, 4, 10), // 6: s4 += 10 (2 -> 12 -> 22)
        s_cmp_lg_imm(4, 22),    // 7
        s_cbranch_scc1(-3),     // 8 -> 6
        s_mov_imm(5, 0),        // 9: l.merge? No, put s5 = s4 + 0 -> 0x8005_8004!
        // Let's shift Y to 11 so l.merge is word 9..10:
        S_ENDPGM,
    ];
    let _ = subloop_words;
    let subloop_dag = [
        s_mov_imm(4, 1),         // 0: B0
        s_cmp_eq_imm(0, 0),      // 1
        s_cbranch_scc0(8),       // 2 -> Y (word 11)
        s_mov_imm(4, 2),         // 3: B1
        s_cmp_eq_imm(1, 0),      // 4
        s_cbranch_scc0(5),       // 5 -> Y (word 11)
        s_add_u32_imm(4, 4, 10), // 6: L.header: s4 += 10
        s_cmp_lg_imm(4, 22),     // 7
        s_cbranch_scc1(-3),      // 8 -> 6
        s_add_u32_imm(5, 4, 0),  // 9: L.merge: s5 = s4 (22)
        s_branch(2),             // 10 -> M (word 13)
        s_add_u32_imm(5, 4, 1),  // 11: Y: s5 = s4 + 1
        s_branch(0),             // 12 -> M (word 13)
        0x7E00_0205,             // 13: M: store s5
        0x7E02_0280,             // 14
        0xDC70_8000,             // 15
        0x0002_0001,             // 16
        S_ENDPGM,                // 17
    ];
    let sub_prog = build(&subloop_dag, false);
    let sub_plan = crate::cfg::plan(&sub_prog).expect("structured");
    assert_eq!(sub_plan.loops.len(), 1);
    assert_eq!(sub_plan.ladders.len(), 1);
    let sub_mod = emit_compute(&sub_prog, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("subloop_inside_non_dominated_dag", &sub_mod.words);
    assert_eq!(run_cfg_shader(&sub_mod, 0, 0), Some(22));
    assert_eq!(run_cfg_shader(&sub_mod, 0, 1), Some(3));
    assert_eq!(run_cfg_shader(&sub_mod, 1, 0), Some(2));
}

#[test]
fn truly_irreducible_multi_entry_cycle_is_still_refused() {
    let p = program(vec![
        empty_block(
            0,
            Exit::Branch {
                taken: 1,
                not_taken: 2,
            },
        ),
        empty_block(4, Exit::Jump(2)),
        empty_block(
            8,
            Exit::Branch {
                taken: 1,
                not_taken: 3,
            },
        ),
        empty_block(12, Exit::End),
    ]);
    let mut p = p;
    for b in 0..p.blocks.len() {
        for s in p.blocks[b].exit.successors() {
            p.blocks[s].preds.push(b);
        }
    }
    assert_eq!(compute_refusal(&p, 0), "irreducible control flow");
}

#[test]
fn branches_demo_non_dominated_shader_emits_and_executes() {
    // Exact mirror of the non-dominated short-circuit + shared-tail shader in
    // `bin/branches.rs`: two consecutive non-dominated regions with phis at Y,
    // M, T, and Z.
    let words: [u32; 34] = [
        0xBE84_038A, //  0: B0: s_mov_b32 s4, 10
        0xBF06_8000, //  1: s_cmp_eq_u32 s0, 0
        0xBF84_0004, //  2: s_cbranch_scc0 -> Y (7)
        0xBE84_0394, //  3: B1: s_mov_b32 s4, 20
        0xBF06_8001, //  4: s_cmp_eq_u32 s1, 0
        0xBF84_0001, //  5: s_cbranch_scc0 -> Y (7)
        0xBF82_0002, //  6: s_branch -> X (9)
        0x8005_8104, //  7: Y: s_add_u32 s5, s4, 1
        0xBF82_0001, //  8: s_branch -> M (10)
        0xBE85_03BC, //  9: X: s_mov_b32 s5, 60
        0x8006_8705, // 10: M: s_add_u32 s6, s5, 7
        0xBF06_8000, // 11: s_cmp_eq_u32 s0, 0
        0xBF84_0005, // 12: s_cbranch_scc0 -> B (18)
        0xBE88_038A, // 13: A: s_mov_b32 s8, 10
        0xBF06_8001, // 14: s_cmp_eq_u32 s1, 0
        0xBF85_0007, // 15: s_cbranch_scc1 -> T (23)
        0xBE87_03B2, // 16: s_mov_b32 s7, 50
        0xBF82_0007, // 17: s_branch -> Z (25)
        0xBE88_0394, // 18: B: s_mov_b32 s8, 20
        0xBF06_8101, // 19: s_cmp_eq_u32 s1, 1
        0xBF85_0002, // 20: s_cbranch_scc1 -> T (23)
        0xBE87_03BC, // 21: s_mov_b32 s7, 60
        0xBF82_0002, // 22: s_branch -> Z (25)
        0x8007_8308, // 23: T: s_add_u32 s7, s8, 3
        0xBF82_0000, // 24: s_branch -> Z (25)
        0x7E00_0206, // 25: Z: v_mov_b32 v0, s6
        0x7E02_0280, // 26: v_mov_b32 v1, 0
        0xDC70_8000, // 27: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 28
        0x7E00_0207, // 29: v_mov_b32 v0, s7
        0x7E02_0284, // 30: v_mov_b32 v1, 4
        0xDC70_8000, // 31: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 32
        0xBF81_0000, // 33: s_endpgm
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 2);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("branches_demo_non_dominated", &module.words);

    const BASE: u64 = 0x3000_0000;
    for (s0, s1, exp_s6, exp_s7) in [
        (0, 0, 67, 13),
        (0, 1, 28, 50),
        (1, 0, 18, 60),
        (1, 1, 18, 23),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(
            (env.memory.get(&BASE).copied(), env.memory.get(&(BASE + 4)).copied()),
            (Some(exp_s6), Some(exp_s7)),
            "s0={s0}, s1={s1}"
        );
    }
}
