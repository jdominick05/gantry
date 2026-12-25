//! Control flow: branches, loops, phis, and EXEC/VCC control flow.

use super::*;

#[test]
fn a_diamond_emits_a_selection_and_a_phi() {
    // s4 = 7 ; if (s0 == 0) s4 = 9 else s4 = 5 ;
    // v0 = s4 ; global_store_dword v1, v0, s[2:3]
    let words = [
        0xBE84_0387u32, // s_mov_b32 s4, 7
        0xBF06_8000,    // s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // s_cbranch_scc1 -> 20
        0xBE84_0385,    // s_mov_b32 s4, 5
        0xBF82_0001,    // s_branch -> 24
        0xBE84_0389,    // s_mov_b32 s4, 9
        0x7E00_0204,    // 24: v_mov_b32 v0, s4
        0x7E02_0280,    // v_mov_b32 v1, 0
        0xDC70_8000,    // global_store_dword v1, v0, s[2:3]
        0x0002_0001,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_SELECTION_MERGE), "OpSelectionMerge");
    assert!(ops.contains(&OP_BRANCH_CONDITIONAL), "OpBranchConditional");
    assert!(ops.contains(&OP_PHI), "OpPhi");
    assert_eq!(ops.iter().filter(|&&op| op == OP_LABEL).count(), 4);
}

#[test]
fn the_branches_demo_program_is_structured() {
    // The exact words of `bin/branches.rs`:
    //   if (s0 == 0) s4 = 9 else s4 = 5 ;           diamond, join phi
    //   s5 = 0 ; do { v2 = 1 ; s5 += 1 } while (s5 != s4) ;  loop phi
    //   store s5, v2 ; if (s0 != 1) v0 = 7 ;        terminal if/then
    // The final if/then (72-88) rejoins at `s_endpgm`, so that end block
    // is the merge. v2's loop phi is only its EXEC-masked old value and
    // v0's join phi is never read, so two phis remain: s4 and s5.
    let program = build(
        &[
            0xBE84_0387, // s_mov_b32 s4, 7 (dead on both paths)
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF85_0002, // s_cbranch_scc1 -> 20
            0xBE84_0385, // s_mov_b32 s4, 5
            0xBF82_0001, // s_branch -> 24
            0xBE84_0389, // 20: s_mov_b32 s4, 9
            0xBE85_0380, // 24: s_mov_b32 s5, 0
            0x7E04_0281, // 28: v_mov_b32 v2, 1
            0x8005_8105, // 32: s_add_u32 s5, s5, 1
            0xBF07_0405, // 36: s_cmp_lg_u32 s5, s4
            0xBF85_FFFC, // 40: s_cbranch_scc1 -> 28
            0x7E00_0205, // 44: v_mov_b32 v0, s5
            0x7E02_0280, // 48: v_mov_b32 v1, 0
            0xDC70_8000, // 52: global_store_dword v1, v0, s[2:3]
            0x0002_0001,
            0x7E02_0284, // 60: v_mov_b32 v1, 4
            0xDC70_8000, // 64: global_store_dword v1, v2, s[2:3]
            0x0002_0201,
            0xBF06_8100, // 72: s_cmp_eq_u32 s0, 1
            0xBF85_0002, // 76: s_cbranch_scc1 -> 88
            0x7E00_0287, // 80: v_mov_b32 v0, 7
            0xBF82_0000, // 84: s_branch -> 88
            0xBF81_0000, // 88: s_endpgm (the join of the final if/then)
        ],
        false,
    );
    let plan = crate::cfg::plan(&program).expect("structured");
    let last = program.blocks.len() - 1;
    assert_eq!(program.blocks[last].offset, 88);
    let terminal_if = program
        .blocks
        .iter()
        .position(|block| block.offset == 44)
        .expect("block at 44");
    assert_eq!(plan.selection[terminal_if], Some(last));
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    let count = |op: u32| ops.iter().filter(|&&found| found == op).count();
    assert_eq!(count(OP_SELECTION_MERGE), 2, "the diamond and the if/then");
    assert_eq!(count(OP_LOOP_MERGE), 1);
    assert_eq!(count(OP_LABEL), 9, "eight blocks and one continue block");
    assert_eq!(count(OP_PHI), 2, "s4 at the join, s5 in the loop");
}

#[test]
fn a_loop_emits_a_merge_and_a_continue_block() {
    // s4 = 0 ; do s4 += 1 while (s4 != 4) ; store s4
    let words = [
        0xBE84_0380u32, // s_mov_b32 s4, 0
        0x8004_8104,    // 4: s_add_u32 s4, s4, 1
        0xBF07_8404,    // s_cmp_lg_u32 s4, 4
        0xBF85_FFFD,    // s_cbranch_scc1 -> 4
        0x7E00_0204,    // v_mov_b32 v0, s4
        0x7E02_0280,    // v_mov_b32 v1, 0
        0xDC70_8000,    // global_store_dword v1, v0, s[2:3]
        0x0002_0001,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_LOOP_MERGE), "OpLoopMerge");
    assert!(ops.contains(&OP_BRANCH_CONDITIONAL), "OpBranchConditional");
    assert!(ops.contains(&OP_PHI), "OpPhi");
    assert_eq!(ops.iter().filter(|&&op| op == OP_LABEL).count(), 4);
}

#[test]
fn a_vector_write_in_a_loop_does_not_emit_a_dead_phi() {
    // s0 = 0 ; loop: v0 = 1 ; s0 += 1 ; scc = (s0 != 4) ; if (scc) goto loop
    // The old v0 is only the EXEC-masked value of the write. With no EXEC
    // model it is not read, so the loop-carried v0 phi must not be emitted:
    // it would name the undefined implicit v0 input.
    let words = [
        0xBE80_0380u32, // s_mov_b32 s0, 0
        0x7E00_0281,    // 4: v_mov_b32 v0, 1
        0x8000_8100,    // 8: s_add_u32 s0, s0, 1
        0xBF07_8400,    // 12: s_cmp_lg_u32 s0, 4
        0xBF85_FFFC,    // 16: s_cbranch_scc1 -> 4
        0xBF81_0000,    // 20: s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 0, [1, 1, 1]).expect("emit");
    // The loop counter still needs its phi; v0's EXEC-masked old value
    // does not.
    let phis = opcodes(&module.words)
        .iter()
        .filter(|&&op| op == OP_PHI)
        .count();
    assert_eq!(phis, 1, "only the s0 loop phi should remain");
}

#[test]
fn the_execguard_demo_program_is_translated() {
    // The exact words of `bin/execguard.rs`:
    //   v0 = tid * 4 ; v1 = 0 ; vcc = (v0 < 8) ;
    //   saved = exec ; exec &= vcc ; if (!exec) skip ;
    //   v1 = 7 ; exec &= (v0 == 0) ; v1 = 9 ;
    //   exec &= (v0 == 4) ; v1 = 11 ; exec = saved ;
    //   store v1 at s[0:1] + v0
    // Every VGPR write is under the mask, so inactive lanes keep their old
    // value (`[9, 7, 0, 0]` across lanes 0..4). The saved pair restores EXEC;
    // the branch is the ballot zero test, and the store at the merge is
    // predicated on the EXEC phi of the arm the wave took.
    let program = build(
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz -> 44
            0x7E02_0287, // 20: v_mov_b32 v1, 7
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0x7E02_0289, // v_mov_b32 v1, 9
            0x7DA4_0084, // v_cmpx_eq_u32 4, v0
            0x7E02_028B, // v_mov_b32 v1, 11
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
        ],
        false,
    );
    let names: Vec<_> = program
        .blocks
        .iter()
        .flat_map(|block| block.insts.iter().map(Inst::name))
        .collect();
    assert_eq!(
        names,
        [
            "v_lshlrev_b32",
            "v_mov_b32",
            "v_cmp_gt_u32",
            "s_and_saveexec_b64",
            "s_cbranch_execz",
            "v_mov_b32",
            "v_cmpx_eq_u32",
            "v_mov_b32",
            "v_cmpx_eq_u32",
            "v_mov_b32",
            "s_mov_b64",
            "global_store_dword",
            "s_endpgm",
        ]
    );
    let plan = crate::cfg::plan(&program).expect("structured");
    let branch = program
        .blocks
        .iter()
        .position(|block| matches!(block.exit, Exit::Branch { .. }))
        .expect("branch block");
    let merge = plan.selection[branch].expect("selection merge");
    assert_eq!(program.blocks[merge].offset, 44);
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("thread id");
    let io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [4, 1, 1]).expect("emit");
    dump_module("execguard_demo", &module.words);
    let insts = instructions(&module.words);
    let ops = opcodes(&module.words);
    let count = |op: u32| ops.iter().filter(|&&found| found == op).count();
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, &[0x1000, 0], 4, &mut mem);
    let got: Vec<u32> = (0..4).map(|lane| mem[&(0x1000 + lane * 4)]).collect();
    assert_eq!(got, [9, 7, 0, 0]);
    assert_eq!(
        count(OP_BRANCH_CONDITIONAL),
        2,
        "the ballot branch in main and the guarded store helper"
    );
    assert_eq!(module.required_subgroup_size, Some(32));
    assert_wave_branch(&module);
    // The store sits at the merge and reads the EXEC phi: the branch is
    // uniform, so every invocation took the body and the phi is the restored
    // mask. S4c predicates the store on it.
    assert_eq!(count(OP_FUNCTION), 2, "the guarded-store helper and main");
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store call");
    assert!(
        defined_by(&insts, OP_PHI, calls[0][5]).is_some(),
        "the store is predicated on the merge's EXEC phi"
    );
    assert_eq!(count(OP_STORE), 1, "the store lives in the helper");
}

#[test]
fn exec_branches_test_the_mask() {
    // v_cmpx_eq_u32 0, v0 ; s_cbranch_exec{z,nz} +1 ; s_endpgm ; s_endpgm
    for word in [0xBF88_0001, 0xBF89_0001] {
        let program = build(&[0x7DA4_0080, word, 0xBF81_0000, 0xBF81_0000], false);
        let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
        assert_eq!(module.required_subgroup_size, Some(32), "{word:#010x}");
        assert_wave_branch(&module);
        assert_eq!(
            opcodes(&module.words)
                .iter()
                .filter(|&&op| op == OP_GROUP_NON_UNIFORM_BALLOT)
                .count(),
            1,
            "one ballot per branch"
        );
    }
}

#[test]
fn a_loop_before_the_guard_does_not_hide_the_scalar_write() {
    // A scalar counting loop first, then the guarded s4 write. The loop
    // adds a synthetic continue node, so the selection merge must be read
    // as a block id, not as an emission-order index.
    let program = build(
        &[
            0xBE80_0380, // s_mov_b32 s0, 0
            0x8000_8100, // 4: s_add_u32 s0, s0, 1
            0xBF07_8400, // 8: s_cmp_lg_u32 s0, 4
            0xBF85_FFFD, // 12: s_cbranch_scc1 -> 4
            0xBE8C_047E, // 16: s_mov_b64 s[12:13], exec
            0xBE84_0387, // 20: s_mov_b32 s4, 7
            0x7DA4_0080, // 24: v_cmpx_eq_u32 0, v0
            0xBF88_0001, // 28: s_cbranch_execz -> 36
            0xBE84_0389, // 32: s_mov_b32 s4, 9
            0xBEFE_040C, // 36: s_mov_b64 exec, s[12:13]
            0x7E02_0204, // v_mov_b32 v1, s4
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    dump_module("exec_loop_before_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_PHI && operands[0] == u32_type),
        "the guard's merge carries the s4 phi"
    );
}

#[test]
fn a_scalar_write_in_an_exec_loop_emits() {
    // saved = exec ; s4 = 7 ; exec = (v0 == 0) ;
    // while (exec) { s4 = 9 } ; exec = saved ; v1 = s4
    // The header phi carries s4 out of the loop; the uniform branch makes the
    // scalar write and the loop trip count the same for the whole wave.
    let program = build(
        &[
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xBE84_0387, // 4: s_mov_b32 s4, 7
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF89_0001, // 12: s_cbranch_execnz -> 20
            0xBF82_0002, // 16: s_branch -> 28
            0xBE84_0389, // 20: s_mov_b32 s4, 9
            0xBF82_FFFC, // 24: s_branch -> 12
            0xBEFE_040C, // 28: s_mov_b64 exec, s[12:13]
            0x7E02_0204, // v_mov_b32 v1, s4
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    dump_module("exec_scalar_in_exec_loop", &module.words);
    assert_wave_branch(&module);
    assert_eq!(
        opcodes(&module.words)
            .iter()
            .filter(|&&op| op == OP_LOOP_MERGE)
            .count(),
        1,
        "the mask loop stays structured"
    );
}

#[test]
fn a_break_and_continue_under_a_mask_structure() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
    //   s4 = 0 ; do { v1 = 7 ; s4++ ; if (s4 != 4) { v1 = 9 ; continue } }
    //   while (s4 != 4) ;
    //   exec = saved ; store v1
    // The break leaves through the loop merge and the back edge is the
    // continue; neither leaves the guarded selection, and the restore sits at
    // the outer merge, where every invocation runs it. The store is then
    // guarded by the restored (entry) mask.
    let module = emitted(
        "exec_break_continue",
        &[
            0x7E02_0280, // 0: v_mov_b32 v1, 0
            0x7D88_0088, // 4: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 8: s_and_saveexec_b64 s[12:13], vcc
            0xBF88_000A, // 12: s_cbranch_execz -> 56
            0xBE84_0380, // 16: s_mov_b32 s4, 0
            0x7E02_0287, // 20: v_mov_b32 v1, 7
            0x8004_8104, // 24: s_add_u32 s4, s4, 1
            0xBF07_8404, // 28: s_cmp_lg_u32 s4, 4
            0xBF85_0003, // 32: s_cbranch_scc1 -> 48
            0x7E02_0289, // 36: v_mov_b32 v1, 9
            0xBF82_FFFA, // 40: s_branch -> 20
            0xBF80_0000, // 44: s_nop
            0xBF82_0001, // 48: s_branch -> 56
            0xBF80_0000, // 52: s_nop
            0xBEFE_040C, // 56: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 60: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 68: s_endpgm
        ],
        1,
        2,
    );
    let ops = opcodes(&module.words);
    assert_eq!(ops.iter().filter(|&&op| op == OP_LOOP_MERGE).count(), 1);
    assert!(
        ops.iter().filter(|&&op| op == OP_SELECT).count() >= 3,
        "the loop-carried v1 and the two masked writes"
    );
    // The loop-carried v1 phi and the loop counter phi.
    assert_eq!(ops.iter().filter(|&&op| op == OP_PHI).count(), 3);
}

#[test]
fn a_reconverging_selection_under_a_mask_structures() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
    //   if (s0 == 0) v1 = 7 else v1 = 9 ; v1 = 11 ;
    //   exec = saved ; store v1
    // The diamond reconverges inside the guarded region; its own selection
    // merge is dominated by the outer one, and the restore is outside both.
    let module = emitted(
        "exec_diamond_under_mask",
        &[
            0x7E02_0280, // 0: v_mov_b32 v1, 0
            0x7D88_0088, // 4: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 8: s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // 12: s_cbranch_execz -> 40
            0xBF06_8000, // 16: s_cmp_eq_u32 s0, 0
            0xBF85_0002, // 20: s_cbranch_scc1 -> 32
            0x7E02_0287, // 24: v_mov_b32 v1, 7
            0xBF82_0001, // 28: s_branch -> 36
            0x7E02_0289, // 32: v_mov_b32 v1, 9
            0x7E02_028B, // 36: v_mov_b32 v1, 11
            0xBEFE_040C, // 40: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
        ],
        0,
        3,
    );
    let ops = opcodes(&module.words);
    assert_eq!(
        ops.iter().filter(|&&op| op == OP_SELECTION_MERGE).count(),
        3
    );
    // v1 is live across the diamond's merge and the outer merge.
    assert_eq!(ops.iter().filter(|&&op| op == OP_PHI).count(), 2);
}

#[test]
fn an_early_return_after_a_restore_structures() {
    // saved = exec ; exec &= (v0 < 8) ; exec &= (v0 == 0) ;
    // narrow = exec ; exec = saved ; exec = narrow ; if (!exec) return ;
    // v1 = 9 ; store v1
    // The last restore is a narrow saved mask, so lanes 1-3 take the early
    // out and lane 0 runs the tail. Both restores run in straight-line code
    // before the branch, so the per-invocation branch is the wave's mask.
    let words = [
        0x3400_0082, // 0: v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, // 4: v_mov_b32 v1, 0
        0x7D88_0088, // 8: v_cmp_gt_u32 vcc, 8, v0
        0xBE8C_246A, // 12: s_and_saveexec_b64 s[12:13], vcc
        0x7DA4_0080, // 16: v_cmpx_eq_u32 0, v0
        0xBE8E_047E, // 20: s_mov_b64 s[14:15], exec
        0xBEFE_040C, // 24: s_mov_b64 exec, s[12:13]
        0xBEFE_040E, // 28: s_mov_b64 exec, s[14:15]
        0xBF88_0002, // 32: s_cbranch_execz -> 44
        0x7E02_0289, // 36: v_mov_b32 v1, 9
        0xBF82_0001, // 40: s_branch -> 48
        0xBF81_0000, // 44: s_endpgm
        0xDC70_8000, // 48: global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // 56: s_endpgm
    ];
    let module = emitted("exec_early_out_after_restore", &words, 0, 2);
    let ops = opcodes(&module.words);
    assert_eq!(ops.iter().filter(|&&op| op == OP_STORE).count(), 1);
    let prog = build(&words, false);
    let eval_mod = emit_compute(&prog, &thread_id_io(&prog), 2, [32, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&eval_mod.words, &[0x1000, 0], 4, &mut mem);
    assert_eq!(mem.get(&0x1000), Some(&9));
    assert_eq!(mem.get(&0x1004), None);
    assert_eq!(mem.get(&0x1008), None);
    assert_eq!(mem.get(&0x100C), None);
}

#[test]
fn an_exec_narrowing_loop_under_a_guard_structures() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
    //   s4 = 0 ; do { exec &= (v0 == 0) ; v1 = 7 ; s4++ } while (s4 != 4) ;
    //   exec = saved ; store v1
    // The loop narrows EXEC every iteration and carries it in a header phi;
    // no EXEC branch is inside it, so the per-invocation phi is the wave's
    // mask and the store after the restore is guarded by the saved entry mask.
    let words = [
        0x3400_0082, // 0: v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, // 4: v_mov_b32 v1, 0
        0x7D88_0088, // 8: v_cmp_gt_u32 vcc, 8, v0
        0xBE8C_246A, // 12: s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0007, // 16: s_cbranch_execz -> 48
        0xBE84_0380, // 20: s_mov_b32 s4, 0
        0x7DA4_0080, // 24: v_cmpx_eq_u32 0, v0
        0x7E02_0287, // 28: v_mov_b32 v1, 7
        0x8004_8104, // 32: s_add_u32 s4, s4, 1
        0xBF07_8404, // 36: s_cmp_lg_u32 s4, 4
        0xBF85_FFFB, // 40: s_cbranch_scc1 -> 24
        0xBF82_0000, // 44: s_branch -> 48
        0xBEFE_040C, // 48: s_mov_b64 exec, s[12:13]
        0xDC70_8000, // 52: global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // 60: s_endpgm
    ];
    let module = emitted("exec_narrowing_loop_under_guard", &words, 1, 2);
    let ops = opcodes(&module.words);
    assert_eq!(ops.iter().filter(|&&op| op == OP_LOOP_MERGE).count(), 1);
    // The header's EXEC, s4 and v1 phis, and the merge's v1 phi.
    assert_eq!(ops.iter().filter(|&&op| op == OP_PHI).count(), 4);
    let prog = build(&words, false);
    let eval_mod = emit_compute(&prog, &thread_id_io(&prog), 2, [32, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&eval_mod.words, &[0x1000, 0], 4, &mut mem);
    let got: Vec<u32> = (0..4).map(|lane| mem[&(0x1000 + lane * 4)]).collect();
    assert_eq!(got, [7, 0, 0, 0]);
}

#[test]
fn a_wave64_mask_round_trip_structures() {
    // The narrow/widen/narrow program in wave64: every mask instruction
    // writes exec_lo and exec_hi, and the saved pair restores both.
    let words = [
        0x3400_0082, // 0: v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, // 4: v_mov_b32 v1, 0
        0x7D88_0088, // 8: v_cmp_gt_u32 vcc, 8, v0
        0xBE8C_246A, // 12: s_and_saveexec_b64 s[12:13], vcc
        0x7DA4_0080, // 16: v_cmpx_eq_u32 0, v0
        0x7E02_0287, // 20: v_mov_b32 v1, 7
        0xBEFE_040C, // 24: s_mov_b64 exec, s[12:13]
        0x7DA4_0084, // 28: v_cmpx_eq_u32 4, v0
        0x7E02_0289, // 32: v_mov_b32 v1, 9
        0xDC70_8000, // 36: global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // 44: s_endpgm
    ];
    let program = build(&words, true);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [64, 1, 1]).expect("emit");
    dump_module("exec_wave64_round_trip", &module.words);
    let ops = opcodes(&module.words);
    assert_eq!(ops.iter().filter(|&&op| op == OP_STORE).count(), 1);
    assert_eq!(ops.iter().filter(|&&op| op == OP_FUNCTION).count(), 2);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, &[0x1000, 0], 4, &mut mem);
    assert_eq!(mem.get(&0x1000), None);
    assert_eq!(mem.get(&0x1004), Some(&9));
    assert_eq!(mem.get(&0x1008), None);
    assert_eq!(mem.get(&0x100C), None);
}

#[test]
fn vcc_branches_test_the_mask() {
    // v_mov_b32 v0, 0 ; v_cmp_eq_u32 vcc, 0, v0 ;
    // s_cbranch_vcc{z,nz} +1 ; s_endpgm ; s_endpgm
    // S6b: the branch ballots the VCC lane bit and uses the same zero test as
    // the EXEC branch, not this invocation's boolean.
    for word in [0xBF86_0001, 0xBF87_0001] {
        let program = build(
            &[0x7E00_0280, 0x7D84_0080, word, 0xBF81_0000, 0xBF81_0000],
            false,
        );
        let module = emit_compute(&program, &no_io(), 0, [1, 1, 1])
            .unwrap_or_else(|error| panic!("{word:#010x}: {error:?}"));
        dump_module(&format!("vcc_branch_{word:08x}"), &module.words);
        assert_eq!(module.required_subgroup_size, Some(32), "{word:#010x}");
        assert_wave_branch(&module);
        let insts = instructions(&module.words);
        let ballots: Vec<_> = insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
            .collect();
        assert_eq!(ballots.len(), 1, "{word:#010x}: one ballot per branch");
        let compare = insts
            .iter()
            .find(|(op, _)| *op == OP_I_EQUAL)
            .map(|(_, operands)| operands[1])
            .expect("the VCC compare");
        assert_eq!(
            copy_source(&insts, ballots[0].1[3]),
            compare,
            "{word:#010x}: the ballot consumes the VCC lane bit"
        );
    }

    // A wave64 program reads the VCC pair but still ballots one lane bit.
    let program = build(
        &[
            0x7E00_0280,
            0x7D84_0080,
            0xBF87_0001,
            0xBF81_0000,
            0xBF81_0000,
        ],
        true,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    assert_eq!(module.required_subgroup_size, Some(64));
    assert_wave_branch(&module);
}

#[test]
fn nested_loops_two_and_three_deep_are_structured() {
    // i: do { j: do { j++ ; sum += j } while (j != 3) ; i++ } while (i != 3)
    emitted(
        "nested_loops_2",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBE85_0380, // s_mov_b32 s5, 0
            0x8004_8104, // 8: s_add_u32 s4, s4, 1
            0xBE86_0380, // 12: s_mov_b32 s6, 0
            0x8006_8106, // 16: s_add_u32 s6, s6, 1
            0x8005_0506, // 20: s_add_u32 s5, s5, s6
            0xBF07_8306, // 24: s_cmp_lg_u32 s6, 3
            0xBF85_FFFC, // 28: s_cbranch_scc1 -> 16
            0xBF07_8304, // 32: s_cmp_lg_u32 s4, 3
            0xBF85_FFF8, // 36: s_cbranch_scc1 -> 8
            0x7E00_0205, // 40: v_mov_b32 v0, s5
            0x7E02_0280, // 44: v_mov_b32 v1, 0
            0xDC70_8000, // 48: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 56: s_endpgm
        ],
        2,
        0,
    );
    // Three counters, each a do-while around the next, with one sum.
    emitted(
        "nested_loops_3",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBE87_0380, // s_mov_b32 s7, 0
            0x8004_8104, // 16: s_add_u32 s4, s4, 1
            0xBE85_0380, // 20: s_mov_b32 s5, 0
            0x8005_8105, // 24: s_add_u32 s5, s5, 1
            0xBE86_0380, // 28: s_mov_b32 s6, 0
            0x8006_8106, // 32: s_add_u32 s6, s6, 1
            0x8007_0706, // 36: s_add_u32 s7, s7, s6
            0xBF07_8206, // 40: s_cmp_lg_u32 s6, 2
            0xBF85_FFFC, // 44: s_cbranch_scc1 -> 32
            0xBF07_8205, // 48: s_cmp_lg_u32 s5, 2
            0xBF85_FFF8, // 52: s_cbranch_scc1 -> 24
            0xBF07_8204, // 56: s_cmp_lg_u32 s4, 2
            0xBF85_FFF4, // 60: s_cbranch_scc1 -> 16
            0x7E00_0207, // 64: v_mov_b32 v0, s7
            0x7E02_0280, // 68: v_mov_b32 v1, 0
            0xDC70_8000, // 72: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 80: s_endpgm
        ],
        3,
        0,
    );
}

#[test]
fn a_diamond_in_a_loop_body_gets_its_own_selection() {
    // i: do { i++ ; if (s0 == 0) sum += 2 else sum += 3 } while (i != 4)
    // The diamond joins at the latch, which is inside the loop and before
    // the synthetic continue block.
    let module = emitted(
        "loop_body_diamond",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBE85_0380, // s_mov_b32 s5, 0
            0x8004_8104, // 8: s_add_u32 s4, s4, 1
            0xBF82_0000, // 12: s_branch -> 16
            0xBF06_8000, // 16: s_cmp_eq_u32 s0, 0
            0xBF85_0002, // 20: s_cbranch_scc1 -> 32
            0x8005_8205, // 24: s_add_u32 s5, s5, 2
            0xBF82_0001, // 28: s_branch -> 36
            0x8005_8305, // 32: s_add_u32 s5, s5, 3
            0xBF07_8404, // 36: s_cmp_lg_u32 s4, 4
            0xBF85_FFF7, // 40: s_cbranch_scc1 -> 8
            0x7E00_0205, // 44: v_mov_b32 v0, s5
            0x7E02_0280, // 48: v_mov_b32 v1, 0
            0xDC70_8000, // 52: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 60: s_endpgm
        ],
        1,
        1,
    );
    assert!(
        opcodes(&module.words).contains(&OP_PHI),
        "the diamond's join phi survives"
    );
}

#[test]
fn a_zero_trip_loop_has_a_header_test_and_one_merge() {
    // while (s0 == 1) s4++ ; store s4. The header is the entry to the
    // loop, so it dominates the merge even when it exits on the first
    // test; nothing branches to offset 0.
    emitted(
        "zero_trip_loop",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF06_8100, // 4: s_cmp_eq_u32 s0, 1
            0xBF85_0002, // 8: s_cbranch_scc1 -> 20
            0x8004_8104, // 12: s_add_u32 s4, s4, 1
            0xBF82_FFFC, // 16: s_branch -> 4
            0x7E00_0204, // 20: v_mov_b32 v0, s4
            0x7E02_0280, // 24: v_mov_b32 v1, 0
            0xDC70_8000, // 28: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
        1,
        0,
    );
}

#[test]
fn a_loop_header_may_branch_to_continue_and_merge() {
    // do { s4++ } while (s4 != 4): one block is the header and the latch,
    // so its conditional names the synthetic continue and the merge.
    emitted(
        "loop_header_continue_merge",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // 4: s_add_u32 s4, s4, 1
            0xBF07_8404, // 8: s_cmp_lg_u32 s4, 4
            0xBF85_FFFD, // 12: s_cbranch_scc1 -> 4
            0x7E00_0204, // 16: v_mov_b32 v0, s4
            0x7E02_0280, // 20: v_mov_b32 v1, 0
            0xDC70_8000, // 24: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 32: s_endpgm
        ],
        1,
        0,
    );
}

#[test]
fn a_loop_break_branches_directly_to_the_merge() {
    // i: do { i++ ; if (s0 == 0) break } while (i != 3). The body's
    // conditional is a continue/break pair: one way is the synthetic
    // continue, the other the loop merge, so it needs no selection.
    let module = emitted(
        "loop_break",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // 4: s_add_u32 s4, s4, 1
            0xBF07_8304, // 8: s_cmp_lg_u32 s4, 3
            0xBF84_0002, // 12: s_cbranch_scc0 -> 24
            0xBF06_8000, // 16: s_cmp_eq_u32 s0, 0
            0xBF85_FFFB, // 20: s_cbranch_scc1 -> 4
            0x7E00_0204, // 24: v_mov_b32 v0, s4
            0x7E02_0280, // 28: v_mov_b32 v1, 0
            0xDC70_8000, // 32: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 40: s_endpgm
        ],
        1,
        0,
    );
    // s4 is live across the loop and merged where the break and the
    // header test join.
    assert!(opcodes(&module.words).contains(&OP_PHI));
}

#[test]
fn a_selection_merge_may_be_the_loop_header() {
    // if (s0 == 0) { } while (s4 != 2) s4++ ; both ways of the first
    // branch join at the loop header, which is the selection merge.
    emitted(
        "selection_merge_loop_header",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF06_8000, // 4: s_cmp_eq_u32 s0, 0
            0xBF85_0001, // 8: s_cbranch_scc1 -> 16
            0xBF82_0000, // 12: s_branch -> 16
            0x8004_8104, // 16: s_add_u32 s4, s4, 1
            0xBF07_8204, // 20: s_cmp_lg_u32 s4, 2
            0xBF85_FFFD, // 24: s_cbranch_scc1 -> 16
            0x7E00_0204, // 28: v_mov_b32 v0, s4
            0x7E02_0280, // 32: v_mov_b32 v1, 0
            0xDC70_8000, // 36: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 44: s_endpgm
        ],
        1,
        1,
    );
}

#[test]
fn both_arms_that_end_the_program_use_one_as_the_merge() {
    // if (s0 == 0) { s4++ } else { s4 += 2 } with an s_endpgm in each
    // arm. The arms never reconverge, so the second terminal block is the
    // selection merge; both arms return.
    let module = emitted(
        "both_arms_end",
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF06_8000, // 4: s_cmp_eq_u32 s0, 0
            0xBF85_0002, // 8: s_cbranch_scc1 -> 20
            0x8004_8104, // 12: s_add_u32 s4, s4, 1
            0xBF81_0000, // 16: s_endpgm
            0x8004_8204, // 20: s_add_u32 s4, s4, 2
            0xBF81_0000, // 24: s_endpgm
        ],
        0,
        1,
    );
    let returns = opcodes(&module.words)
        .iter()
        .filter(|&&op| op == OP_RETURN)
        .count();
    assert_eq!(returns, 2);
}

#[test]
fn a_join_block_with_only_a_phi_still_emits_the_phi() {
    // if (s4 == 0) s5 = 5 else s5 = 9 ; branch to the block that stores
    // s5. The join at 24 holds only the s5 phi and its terminator.
    let program = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF06_8004, // 4: s_cmp_eq_u32 s4, 0
            0xBF85_0002, // 8: s_cbranch_scc1 -> 20
            0xBE85_0385, // 12: s_mov_b32 s5, 5
            0xBF82_0001, // 16: s_branch -> 24
            0xBE85_0389, // 20: s_mov_b32 s5, 9
            0xBF82_0000, // 24: s_branch -> 28
            0x7E00_0205, // 28: v_mov_b32 v0, s5
            0x7E02_0280, // 32: v_mov_b32 v1, 0
            0xDC70_8000, // 36: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 44: s_endpgm
        ],
        false,
    );
    let join = program
        .blocks
        .iter()
        .find(|block| block.offset == 24)
        .expect("join block");
    assert_eq!(
        join.insts
            .iter()
            .map(|inst| inst.name())
            .collect::<Vec<_>>(),
        ["s_branch"]
    );
    assert_eq!(join.phis.len(), 1);
    let module = emit_checked("phi_only_join", &program, 0, 1);
    assert!(opcodes(&module.words).contains(&OP_PHI));
}

#[test]
fn loop_refusals_name_the_shape() {
    // Two latches: 1 (self) and 3 (bottom) both branch back to the header (1).
    let several_latches = build(
        &[
            s_mov_imm(4, 0),         //  0: s4 = 0
            s_mov_imm(5, 0),         //  1: s5 = 0
            s_add_u32_imm(4, 4, 1),  //  2: H: s4 += 1
            0xBF0A_8204,             //  3: s_cmp_lt_u32 s4, 2
            s_cbranch_scc1(-3),      //  4: self-loop latch -> 2
            s_add_u32_imm(5, 5, 10), //  5: bottom block: s5 += 10
            s_cmp_eq_imm(0, 0),      //  6: s0 == 0?
            s_cbranch_scc0(2),       //  7: -> 10 (Exit)
            0xBF0A_8304,             //  8: s_cmp_lt_u32 s4, 3
            s_cbranch_scc1(-8),      //  9: bottom latch -> 2
            0x8005_0405,             // 10: Exit: s_add_u32 s5, s5, s4
            STORE_S5[0],
            STORE_S5[1],
            STORE_S5[2],
            STORE_S5[3],
            S_ENDPGM,
        ],
        false,
    );
    let several_mod = emit_split("several_latches_multi_continue", &several_latches);
    assert_eq!(
        run_cfg_shader(&several_mod, 1, 0),
        Some(12),
        "self latch only: 10 + 2"
    );
    assert_eq!(
        run_cfg_shader(&several_mod, 0, 0),
        Some(23),
        "self latch + bottom latch: 20 + 3"
    );
    // The header exits to 16 and the body exits to 32: two merges.
    let two_exits = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // 4: s_add_u32 s4, s4, 1
            0xBF07_8204, // 8: s_cmp_lg_u32 s4, 2
            0xBF85_0001, // 12: s_cbranch_scc1 -> 20
            0xBF82_0004, // 16: s_branch -> 36
            0xBF06_8000, // 20: s_cmp_eq_u32 s0, 0
            0xBF85_0001, // 24: s_cbranch_scc1 -> 32
            0xBF82_FFF9, // 28: s_branch -> 4
            0xBF81_0000, // 32: s_endpgm
            0xBF81_0000, // 36: s_endpgm
        ],
        false,
    );
    // Two outside successors, both ending the program (#349): the header
    // exits to 16 and the body exits to 32, and the synthetic merge's
    // dispatch ends the program behind them.
    let two_plan = crate::cfg::plan(&two_exits).expect("structured");
    assert_eq!(two_plan.loops[0].successors.len(), 2);
    let two_module = emit_compute(&two_exits, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("loop_two_terminal_exits", &two_module.words);
    // An infinite loop never reaches an end, so it has no outside block.
    let no_exit = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // 4: s_add_u32 s4, s4, 1
            0xBF82_FFFE, // 8: s_branch -> 4
        ],
        false,
    );
    assert_eq!(compute_refusal(&no_exit, 2), "loop without one exit");
}

#[test]
fn an_exec_masked_loop_structures_and_validates() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
    //   s4 = 0 ; do { v1 = 7 ; s4++ } while (s4 != 4) ; store v1
    // The loop never widens EXEC, so the per-invocation mask stays valid;
    // v1's write inside it is an OpSelect. The store after the merge reads
    // the saved narrowed mask (the loop body never changes EXEC, so no phi
    // merges it), so S4c gives it a guarded-store helper: the extra
    // OpSelectionMerge is that helper's block.
    let module = emitted(
        "exec_masked_loop",
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // 8: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 12: s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // 16: s_cbranch_execz -> 44
            0xBE84_0380, // 20: s_mov_b32 s4, 0
            0x7E02_0287, // 24: v_mov_b32 v1, 7
            0x8004_8104, // 28: s_add_u32 s4, s4, 1
            0xBF07_8404, // 32: s_cmp_lg_u32 s4, 4
            0xBF85_FFFC, // 36: s_cbranch_scc1 -> 24
            0xBF82_0000, // 40: s_branch -> 44
            0xDC70_8000, // 44: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
        ],
        1,
        2,
    );
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_SELECT), "the masked v1 write");
    assert_eq!(
        ops.iter().filter(|&&op| op == OP_STORE).count(),
        1,
        "the store lives in the guard helper"
    );
}

#[test]
fn an_exec_narrowing_loop_carries_the_mask_as_a_phi() {
    // do { v_cmpx (0 == v0) ; v1 = 7 ; s4++ } while (s4 != 4) ; store v1
    // EXEC is written in the loop and read by the next iteration, so the
    // header needs a boolean phi. The loop exit has one predecessor, so
    // the store reads the last compare's mask directly and S4c gives it a
    // guarded-store helper (the extra OpSelectionMerge).
    let module = emitted(
        "exec_narrowing_loop",
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE84_0380, // 4: s_mov_b32 s4, 0
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0x7E02_0287, // 12: v_mov_b32 v1, 7
            0x8004_8104, // 16: s_add_u32 s4, s4, 1
            0xBF07_8404, // 20: s_cmp_lg_u32 s4, 4
            0xBF85_FFFB, // 24: s_cbranch_scc1 -> 8
            0xDC70_8000, // 28: global_store_dword v1, v0, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
        1,
        1,
    );
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_PHI), "the EXEC loop phi");
    assert!(ops.contains(&OP_SELECT), "the masked v1 write");
    assert_eq!(
        ops.iter().filter(|&&op| op == OP_STORE).count(),
        1,
        "the store lives in the guard helper"
    );
}

#[test]
fn a_loop_whose_header_is_the_entry_gets_an_entry_preheader() {
    // The same loop starting at offset 0 cannot come from machine words:
    // the decoder refuses the back edge to the program entry.
    let code: Vec<u8> = [
        0xBF07_8404u32, // s_cmp_lg_u32 s4, 4
        0xBF85_0001,    // s_cbranch_scc1 -> 12
        0xBF81_0000,    // s_endpgm
        0x8004_8104,    // s_add_u32 s4, s4, 1
        0xBF82_FFFB,    // s_branch -> 0
    ]
    .iter()
    .flat_map(|word| word.to_le_bytes())
    .collect();
    assert!(
        crate::ir::build(&code, false, 256).is_err(),
        "a machine branch to offset 0 is refused"
    );

    let module = emit_compute(&entry_loop_program(true), &no_io(), 5, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    let count = |op: u32| ops.iter().filter(|&&found| found == op).count();
    assert_eq!(count(OP_LOOP_MERGE), 1);
    assert_eq!(count(OP_PHI), 1, "the loop-carried s4 phi");
    assert_eq!(
        count(OP_LABEL),
        5,
        "entry, header, exit, latch and continue"
    );
    // The function starts with the synthetic entry block: its label is
    // the first one, and its last instruction is one unconditional branch
    // to block 0, so the first block is never a branch target. Block 0
    // then carries the phi and the OpLoopMerge.
    let function = ops
        .iter()
        .position(|&op| op == OP_FUNCTION)
        .expect("function");
    assert_eq!(ops[function + 1], OP_LABEL);
    let next_label = ops[function + 2..]
        .iter()
        .position(|&op| op == OP_LABEL)
        .map(|i| function + 2 + i)
        .expect("block 0's label");
    assert_eq!(ops[next_label - 1], OP_BRANCH);
    assert_eq!(ops[next_label + 1], OP_PHI);
    assert!(ops[next_label..].contains(&OP_LOOP_MERGE));
    dump_module("entry_loop_program", &module.words);
}

#[test]
fn an_entry_loop_phi_without_an_input_gets_an_undef() {
    // No program input names s4, so the value before the loop is
    // unspecified on the hardware; the entry preheader writes OpUndef and
    // the header phi takes it on that edge.
    let module = emit_compute(&entry_loop_program(false), &no_io(), 5, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    assert_eq!(ops.iter().filter(|&&op| op == OP_UNDEF).count(), 1);
    assert_eq!(ops.iter().filter(|&&op| op == OP_PHI).count(), 1);
    dump_module("entry_loop_undef", &module.words);
}

#[test]
fn an_exec_guard_that_carries_a_loop_scalar_emits() {
    // s4 starts before the guard, the guarded loop increments it, and the
    // merge reads it. The branch is uniform, so the wave runs the same
    // number of iterations and the merge's s4 phi is the wave's value.
    let program = build(
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // 8: v_cmp_gt_u32 vcc, 8, v0
            0xBE84_0380, // 12: s_mov_b32 s4, 0
            0xBE8C_246A, // 16: s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005, // 20: s_cbranch_execz -> 44
            0x7E02_0287, // 24: v_mov_b32 v1, 7
            0x8004_8104, // 28: s_add_u32 s4, s4, 1
            0xBF07_8404, // 32: s_cmp_lg_u32 s4, 4
            0xBF85_FFFC, // 36: s_cbranch_scc1 -> 24
            0xBF82_0000, // 40: s_branch -> 44
            0x7E04_0204, // 44: v_mov_b32 v2, s4
            0xDC70_8000, // 48: global_store_dword v1, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // 56: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_guard_loop_scalar", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_LOOP_MERGE).count(),
        1,
        "the guarded loop stays structured"
    );
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "the store after the guard is predicated");
}

#[test]
fn an_exec_guard_that_restores_the_mask_in_its_loop_emits() {
    // The guarded loop restores EXEC from the saved pair and then makes a
    // VGPR write consume it. The uniform guard and the per-invocation
    // lane-bit restore keep the loop's mask exact.
    let program = build(
        &[
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE8C_246A, // 4: s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0008, // 8: s_cbranch_execz -> 44
            0xBE84_0380, // 12: s_mov_b32 s4, 0
            0x7E02_0287, // 16: v_mov_b32 v1, 7
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x7E04_0289, // 24: v_mov_b32 v2, 9
            0x8004_8104, // 28: s_add_u32 s4, s4, 1
            0xBF07_8404, // 32: s_cmp_lg_u32 s4, 4
            0xBF85_FFFA, // 36: s_cbranch_scc1 -> 16
            0xBF82_0000, // 40: s_branch -> 44
            0xDC70_8000, // 44: global_store_dword v1, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_guard_loop_restore", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_LOOP_MERGE).count(),
        1,
        "the restoring loop stays structured"
    );
    assert_eq!(
        function_calls(&insts).len(),
        1,
        "the store after the loop is predicated"
    );
}

// ---------------------------------------------------------------------------
// Local SPIR-V interpreter for executing non-dominated CFG modules.

mod cfg_interp {
    use super::*;
    use std::collections::HashMap;

    #[derive(Clone, Debug)]
    enum Type {
        Void,
        Bool,
        Int(u32),
        Float,
        Vector(u32, u32),
        Struct(Vec<u32>),
        Pointer(u32),
    }

    #[derive(Clone, Debug)]
    enum Ptr {
        Var(u32, Vec<u32>),
        Phys(u64),
    }

    #[derive(Clone, Debug)]
    enum Val {
        Bool(bool),
        Bits(u64, u32),
        Comp(Vec<Val>),
        Ptr(Ptr),
    }

    impl Val {
        fn u32(&self) -> u32 {
            match *self {
                Val::Bits(b, _) => b as u32,
                ref other => panic!("expected Bits, got {other:?}"),
            }
        }
        fn u64(&self) -> u64 {
            match *self {
                Val::Bits(b, _) => b,
                ref other => panic!("expected Bits, got {other:?}"),
            }
        }
        fn bool(&self) -> bool {
            match *self {
                Val::Bool(b) => b,
                ref other => panic!("expected Bool, got {other:?}"),
            }
        }
    }

    pub(super) struct Env {
        pub push: Vec<u32>,
        pub local_id: [u32; 3],
        pub ballot_bits: u64,
        pub memory: HashMap<u64, u32>,
    }

    impl Default for Env {
        fn default() -> Self {
            Self {
                push: Vec::new(),
                local_id: [0, 0, 0],
                ballot_bits: 1,
                memory: HashMap::new(),
            }
        }
    }

    pub(super) fn run(words: &[u32], env: &mut Env) {
        let insts = instructions(words);
        let mut types: HashMap<u32, Type> = HashMap::new();
        let mut globals: HashMap<u32, Val> = HashMap::new();
        let mut vars: HashMap<u32, Val> = HashMap::new();
        let mut builtins: HashMap<u32, u32> = HashMap::new();
        let mut entry = 0u32;
        let mut funcs: HashMap<u32, usize> = HashMap::new();

        let default_of = |types: &HashMap<u32, Type>, ty: u32| -> Val {
            fn build_def(types: &HashMap<u32, Type>, ty: u32) -> Val {
                match &types[&ty] {
                    Type::Bool => Val::Bool(false),
                    Type::Int(w) => Val::Bits(0, *w),
                    Type::Float => Val::Bits(0, 32),
                    Type::Vector(el, cnt) => {
                        Val::Comp((0..*cnt).map(|_| build_def(types, *el)).collect())
                    }
                    Type::Struct(mems) => {
                        Val::Comp(mems.iter().map(|m| build_def(types, *m)).collect())
                    }
                    Type::Pointer(_) => Val::Ptr(Ptr::Phys(0)),
                    Type::Void => Val::Comp(Vec::new()),
                }
            }
            build_def(types, ty)
        };

        let mut i = 0;
        while i < insts.len() {
            let (op, a) = &insts[i];
            match *op {
                15 => entry = a[1],
                71 if a[1] == 11 => {
                    builtins.insert(a[0], a[2]);
                }
                19 => _ = types.insert(a[0], Type::Void),
                20 => _ = types.insert(a[0], Type::Bool),
                21 => _ = types.insert(a[0], Type::Int(a[1])),
                22 => _ = types.insert(a[0], Type::Float),
                23 => _ = types.insert(a[0], Type::Vector(a[1], a[2])),
                30 => _ = types.insert(a[0], Type::Struct(a[1..].to_vec())),
                32 => _ = types.insert(a[0], Type::Pointer(a[2])),
                41 => _ = globals.insert(a[1], Val::Bool(true)),
                42 => _ = globals.insert(a[1], Val::Bool(false)),
                43 => {
                    let val = match &types[&a[0]] {
                        Type::Int(64) => Val::Bits(u64::from(a[2]) | (u64::from(a[3]) << 32), 64),
                        Type::Int(w) => Val::Bits(u64::from(a[2]), *w),
                        Type::Float => Val::Bits(u64::from(a[2]), 32),
                        other => panic!("unexpected OpConstant type {other:?}"),
                    };
                    globals.insert(a[1], val);
                }
                1 => {
                    globals.insert(a[1], default_of(&types, a[0]));
                }
                59 if !funcs.values().any(|_| false) && i < insts.iter().position(|(o, _)| *o == 54).unwrap_or(insts.len()) => {
                    let Type::Pointer(pointee) = types[&a[0]] else {
                        panic!("OpVariable pointer");
                    };
                    let val = if builtins.get(&a[1]) == Some(&27) {
                        Val::Comp(
                            env.local_id
                                .iter()
                                .map(|&x| Val::Bits(u64::from(x), 32))
                                .collect(),
                        )
                    } else if a[2] == 9 {
                        // PushConstant struct
                        let mut next = 0usize;
                        fn fill_push(
                            types: &HashMap<u32, Type>,
                            ty: u32,
                            push: &[u32],
                            next: &mut usize,
                        ) -> Val {
                            match &types[&ty] {
                                Type::Int(32) => {
                                    let v = push.get(*next).copied().unwrap_or(0);
                                    *next += 1;
                                    Val::Bits(u64::from(v), 32)
                                }
                                Type::Vector(el, cnt) => Val::Comp(
                                    (0..*cnt)
                                        .map(|_| fill_push(types, *el, push, next))
                                        .collect(),
                                ),
                                Type::Struct(mems) => Val::Comp(
                                    mems.iter()
                                        .map(|m| fill_push(types, *m, push, next))
                                        .collect(),
                                ),
                                other => panic!("push member {other:?}"),
                            }
                        }
                        fill_push(&types, pointee, &env.push, &mut next)
                    } else {
                        default_of(&types, pointee)
                    };
                    vars.insert(a[1], val);
                    globals.insert(a[1], Val::Ptr(Ptr::Var(a[1], Vec::new())));
                }
                54 => {
                    funcs.insert(a[1], i);
                }
                _ => {}
            }
            i += 1;
        }

        fn call(
            func_id: u32,
            args: Vec<Val>,
            insts: &[(u32, &[u32])],
            types: &HashMap<u32, Type>,
            globals: &HashMap<u32, Val>,
            vars: &mut HashMap<u32, Val>,
            funcs: &HashMap<u32, usize>,
            env: &mut Env,
            steps: &mut usize,
        ) -> Option<Val> {
            let start = funcs[&func_id];
            let mut locals: HashMap<u32, Val> = HashMap::new();
            let mut labels: HashMap<u32, usize> = HashMap::new();
            let mut first = None;
            let mut arg_iter = args.into_iter();
            let mut k = start + 1;
            while insts[k].0 != 56 {
                let (op, a) = &insts[k];
                match *op {
                    55 => _ = locals.insert(a[1], arg_iter.next().expect("fn arg")),
                    248 => {
                        labels.insert(a[0], k);
                        first.get_or_insert(a[0]);
                    }
                    _ => {}
                }
                k += 1;
            }
            let get = |locals: &HashMap<u32, Val>, id: u32| -> Val {
                locals
                    .get(&id)
                    .or_else(|| globals.get(&id))
                    .unwrap_or_else(|| panic!("missing id {id}"))
                    .clone()
            };
            let mut block = first.expect("entry label");
            let mut prev = 0u32;
            loop {
                let mut pc = labels[&block] + 1;
                let mut phis = Vec::new();
                while insts[pc].0 == 245 {
                    let a = insts[pc].1;
                    let pair = a[2..]
                        .chunks(2)
                        .find(|p| p[1] == prev)
                        .unwrap_or_else(|| panic!("phi pred {prev} missing in block {block}"));
                    phis.push((a[1], get(&locals, pair[0])));
                    pc += 1;
                }
                locals.extend(phis);
                loop {
                    *steps += 1;
                    assert!(*steps < 500_000, "cfg_interp step limit");
                    let (op, a) = &insts[pc];
                    match *op {
                        246 | 247 => {} // OpLoopMerge / OpSelectionMerge
                        249 => {
                            prev = block;
                            block = a[0];
                            break;
                        }
                        250 => {
                            let cond = get(&locals, a[0]).bool();
                            prev = block;
                            block = if cond { a[1] } else { a[2] };
                            break;
                        }
                        251 => {
                            let sel = get(&locals, a[0]).u32();
                            let mut target = a[1];
                            for pair in a[2..].chunks(2) {
                                if pair[0] == sel {
                                    target = pair[1];
                                    break;
                                }
                            }
                            prev = block;
                            block = target;
                            break;
                        }
                        253 => return None,
                        254 => return Some(get(&locals, a[0])),
                        57 => {
                            let sub_args = a[3..].iter().map(|&id| get(&locals, id)).collect();
                            let ret = call(a[2], sub_args, insts, types, globals, vars, funcs, env, steps);
                            if let Some(v) = ret {
                                locals.insert(a[1], v);
                            }
                        }
                        61 => {
                            let val = match get(&locals, a[2]) {
                                Val::Ptr(Ptr::Var(v, path)) => {
                                    let mut cur = &vars[&v];
                                    for &idx in &path {
                                        let Val::Comp(parts) = cur else { panic!("load path") };
                                        cur = &parts[idx as usize];
                                    }
                                    cur.clone()
                                }
                                Val::Ptr(Ptr::Phys(addr)) => {
                                    let Type::Int(w) = types[&a[0]] else { panic!("phys load ty") };
                                    let lo = u64::from(env.memory.get(&addr).copied().unwrap_or(0));
                                    if w == 64 {
                                        let hi = u64::from(env.memory.get(&(addr + 4)).copied().unwrap_or(0));
                                        Val::Bits(lo | (hi << 32), 64)
                                    } else {
                                        Val::Bits(lo, w)
                                    }
                                }
                                other => panic!("OpLoad ptr {other:?}"),
                            };
                            locals.insert(a[1], val);
                        }
                        62 => {
                            let Val::Ptr(Ptr::Phys(addr)) = get(&locals, a[0]) else {
                                panic!("OpStore phys ptr");
                            };
                            let val = get(&locals, a[1]).u64();
                            let bits = val as u32;
                            env.memory.insert(addr, bits);
                        }
                        65 => {
                            let Val::Ptr(Ptr::Var(v, mut path)) = get(&locals, a[2]) else {
                                panic!("OpAccessChain var");
                            };
                            for &idx in &a[3..] {
                                path.push(get(&locals, idx).u32());
                            }
                            locals.insert(a[1], Val::Ptr(Ptr::Var(v, path)));
                        }
                        81 => {
                            let mut val = get(&locals, a[2]);
                            for &idx in &a[3..] {
                                let Val::Comp(parts) = val else { panic!("extract") };
                                val = parts[idx as usize].clone();
                            }
                            locals.insert(a[1], val);
                        }
                        83 => _ = locals.insert(a[1], get(&locals, a[2])),
                        113 => {
                            let Type::Int(w) = types[&a[0]] else { panic!("uconvert") };
                            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                            locals.insert(a[1], Val::Bits(get(&locals, a[2]).u64() & mask, w));
                        }
                        120 => _ = locals.insert(a[1], Val::Ptr(Ptr::Phys(get(&locals, a[2]).u64()))),
                        124 => {
                            let w = match types[&a[0]] {
                                Type::Int(w) => w,
                                _ => 32,
                            };
                            locals.insert(a[1], Val::Bits(get(&locals, a[2]).u64(), w));
                        }
                        128 => {
                            let Type::Int(w) = types[&a[0]] else { panic!("iadd") };
                            let sum = get(&locals, a[2]).u64().wrapping_add(get(&locals, a[3]).u64());
                            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                            locals.insert(a[1], Val::Bits(sum & mask, w));
                        }
                        165 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).bool() != get(&locals, a[3]).bool())),
                        166 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).bool() || get(&locals, a[3]).bool())),
                        167 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).bool() && get(&locals, a[3]).bool())),
                        168 => _ = locals.insert(a[1], Val::Bool(!get(&locals, a[2]).bool())),
                        169 => {
                            let c = get(&locals, a[2]).bool();
                            let chosen = if c { get(&locals, a[3]) } else { get(&locals, a[4]) };
                            locals.insert(a[1], chosen);
                        }
                        170 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).u32() == get(&locals, a[3]).u32())),
                        171 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).u32() != get(&locals, a[3]).u32())),
                        172 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).u32() > get(&locals, a[3]).u32())),
                        174 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).u32() >= get(&locals, a[3]).u32())),
                        176 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).u32() < get(&locals, a[3]).u32())),
                        178 => _ = locals.insert(a[1], Val::Bool(get(&locals, a[2]).u32() <= get(&locals, a[3]).u32())),
                        196 => {
                            let Type::Int(w) = types[&a[0]] else { panic!("shl") };
                            let v = get(&locals, a[2]).u64() << get(&locals, a[3]).u64();
                            let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                            locals.insert(a[1], Val::Bits(v & mask, w));
                        }
                        197 => {
                            let Type::Int(w) = types[&a[0]] else { panic!("or") };
                            locals.insert(a[1], Val::Bits(get(&locals, a[2]).u64() | get(&locals, a[3]).u64(), w));
                        }
                        199 => {
                            let Type::Int(w) = types[&a[0]] else { panic!("and") };
                            locals.insert(a[1], Val::Bits(get(&locals, a[2]).u64() & get(&locals, a[3]).u64(), w));
                        }
                        339 => {
                            let pred = get(&locals, a[3]).bool();
                            let bits = if pred { env.ballot_bits } else { 0 };
                            locals.insert(
                                a[1],
                                Val::Comp(vec![
                                    Val::Bits(bits & 0xFFFF_FFFF, 32),
                                    Val::Bits(bits >> 32, 32),
                                    Val::Bits(0, 32),
                                    Val::Bits(0, 32),
                                ]),
                            );
                        }
                        other => panic!("cfg_interp: unsupported op {other}"),
                    }
                    pc += 1;
                }
            }
        }

        let mut steps = 0usize;
        call(entry, Vec::new(), &insts, &types, &globals, &mut vars, &funcs, env, &mut steps);
    }
}

const S_ENDPGM: u32 = 0xBF81_0000;
const fn s_mov_imm(dst: u8, imm: u8) -> u32 {
    0xBE80_0380 | ((dst as u32) << 16) | (imm as u32)
}
const fn s_add_u32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8000_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}
const fn s_cmp_eq_imm(src: u8, imm: u8) -> u32 {
    0xBF06_0000 | ((128 + imm as u32) << 8) | (src as u32)
}
const fn s_cmp_lg_imm(src: u8, imm: u8) -> u32 {
    0xBF07_0000 | ((128 + imm as u32) << 8) | (src as u32)
}
const fn s_branch(simm16: i16) -> u32 {
    0xBF82_0000 | (simm16 as u16 as u32)
}
const fn s_cbranch_scc0(simm16: i16) -> u32 {
    0xBF84_0000 | (simm16 as u16 as u32)
}
const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | (simm16 as u16 as u32)
}

fn run_cfg_shader(module: &SpirvModule, s0: u32, s1: u32) -> Option<u32> {
    const BASE: u64 = 0x1000_0000;
    let mut env = cfg_interp::Env {
        push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
        ..Default::default()
    };
    cfg_interp::run(&module.words, &mut env);
    env.memory.get(&BASE).copied()
}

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

// ---------------------------------------------------------------------------
// A selection in a loop header (#336): the header's conditional chooses
// between two blocks of the body, so the header is split into a loop header
// and a selection header.

/// `v_mov_b32 v0, s5 ; v_mov_b32 v1, 0 ; global_store_dword v1, v0, s[2:3]`.
const STORE_S5: [u32; 4] = [0x7E00_0205, 0x7E02_0280, 0xDC70_8000, 0x0002_0001];

/// Emit `program` as a compute shader with a four-dword push block (`s0`,
/// `s1`, the store address) and dump it for the local validator.
fn emit_split(name: &str, program: &Program) -> SpirvModule {
    let module = emit_compute(program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module(name, &module.words);
    module
}

/// Assert the one structural invariant of a split header: a loop header's
/// block ends in an unconditional branch right after its `OpLoopMerge`, so no
/// block is both a loop header and a selection header (SPIR-V forbids it).
/// Nothing else about the emitted blocks is pinned; the values are checked on
/// the interpreter.
fn assert_split_headers(module: &SpirvModule) {
    let insts = instructions(&module.words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    for (index, (op, _)) in insts[main..].iter().enumerate() {
        if *op == OP_LOOP_MERGE {
            assert_eq!(
                insts[main + index + 1].0,
                OP_BRANCH,
                "a loop header ends in an unconditional branch"
            );
        }
    }
}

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

const STORE_S4: [u32; 4] = [0x7E00_0204, 0x7E02_0280, 0xDC70_8000, 0x0002_0001];
const S_CMP_LT_U32_S5_S0: u32 = 0xBF0A_0005;
const S_CMP_GE_U32_S5_S1: u32 = 0xBF09_0105;

/// `s4 = 0 ; s5 = 0 ; for (;;) { [inner] if (s5 == 1) s4 += 10 ; if (s5 >= s0)
/// { if (s5 >= s1) break } ; s4 += 1 ; s5 += 1 } ; store s4`, where `inner` is
/// `s6 = 0 ; do { s4 += 10 ; s6 += 1 } while (s6 != 2)` for the nested form.
fn latch_arm_model(s0: u32, s1: u32, inner: bool) -> u32 {
    let (mut s4, mut s5) = (0u32, 0u32);
    loop {
        if inner {
            s4 += 20;
        } else if s5 == 1 {
            s4 += 10;
        }
        if s5 >= s0 && s5 >= s1 {
            return s4;
        }
        s4 += 1;
        s5 += 1;
    }
}

fn latch_arm_program(inner: bool) -> Program {
    let mut words = vec![
        s_mov_imm(4, 0), // 0
        s_mov_imm(5, 0), // 1
    ];
    let h = words.len() as i16;
    if inner {
        words.extend([
            s_mov_imm(6, 0),         // H: s6 = 0
            s_add_u32_imm(4, 4, 10), // I: s4 += 10
            s_add_u32_imm(6, 6, 1),
            s_cmp_lg_imm(6, 2),
            s_cbranch_scc1(-4), // -> I
        ]);
    } else {
        words.extend([
            s_cmp_lg_imm(5, 1),      // H: scc = (s5 != 1)
            s_cbranch_scc1(1),       // -> X
            s_add_u32_imm(4, 4, 10), // W: s4 += 10
        ]);
    }
    // X: skip the inner test while s5 < s0 ; A: break once s5 >= s1.
    words.extend([
        S_CMP_LT_U32_S5_S0,
        s_cbranch_scc1(2), // -> T
        S_CMP_GE_U32_S5_S1,
        s_cbranch_scc1(3),      // -> M
        s_add_u32_imm(4, 4, 1), // T
        s_add_u32_imm(5, 5, 1),
    ]);
    let branch_at = words.len() as i16;
    words.push(s_branch(h - (branch_at + 1))); // -> H
    words.extend(STORE_S4);
    words.push(S_ENDPGM);
    build(&words, false)
}

/// Emit `program`, check its values against the model over a grid, and
/// return the plan.
fn check_latch_arm(name: &str, inner: bool) -> crate::cfg::Plan {
    let program = latch_arm_program(inner);
    let plan = crate::cfg::plan(&program).expect("structured");
    let module = emit_split(name, &program);
    for s0 in 0..5 {
        for s1 in 0..5 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(latch_arm_model(s0, s1, inner)),
                "{name} {s0} {s1}"
            );
        }
    }
    plan
}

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

// ---------------------------------------------------------------------------
// A loop exit that is not dominated by its header (#342): the block after
// the loop is also reached from before it, so the loop gets a synthetic
// merge block in front of it and a phi there names it for the loop's edges.

#[test]
fn zero_trip_loop_exit_into_a_shared_block_executes() {
    // if (s0 != 0) goto M ; do { s5 += 3 ; s4 += 1 } while (s4 != 3) ; M: s5 += 50
    // M's s5 phi takes the initial 0 from the skip edge and the loop's 9
    // through the synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P: scc = (s0 == 0)
        s_cbranch_scc0(4),       // 3: -> M (8)
        s_add_u32_imm(5, 5, 3),  // 4: H: s5 += 3
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-4),      // 7: -> H (4)
        s_add_u32_imm(5, 5, 50), // 8: M: s5 += 50
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic, "the shared exit gets a synthetic merge");
    assert_eq!(
        plan.target(lp.header, lp.after),
        crate::cfg::Target::Merge(lp.merge)
    );
    let module = emit_split("loop_exit_shared_block", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(59));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
}

#[test]
fn several_loop_exits_into_a_shared_block_execute() {
    // if (s0 != 0) goto M ;
    // do { s5 += 2 ; s4 += 1 ; if (s1 == 0) break ; } while (s4 != 3) ;
    // M: s5 += 50
    // Two edges leave the loop for M (the header's break test and the latch
    // fall-through), so the synthetic merge carries an OpPhi over both. The
    // same words are the fourth program of `bin/branches.rs`.
    let words = [
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(6),       // 3: -> M (10)
        s_add_u32_imm(5, 5, 2),  // 4: H
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_eq_imm(1, 0),      // 6
        s_cbranch_scc1(2),       // 7: -> M (10)
        s_cmp_lg_imm(4, 3),      // 8: L
        s_cbranch_scc1(-6),      // 9: -> H (4)
        s_add_u32_imm(5, 5, 50), // 10: M
        0x7E00_0205,             // 11: v_mov_b32 v0, s5
        0x7E02_0280,             // 12: v_mov_b32 v1, 0
        0xDC70_8000,             // 13: global_store_dword v1, v0, s[2:3]
        0x0002_0001,             // 14
        S_ENDPGM,                // 15
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic);
    assert_eq!(plan.merges[0].from_blocks.len(), 2, "two exiting edges");
    let module = emit_split("loop_exit_several_edges", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(52));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56));
}

#[test]
fn an_in_loop_selection_exit_into_a_shared_block_executes() {
    // if (s0 != 0) goto M ;
    // do { s5 += 2 ; s4 += 1 ; if (s1 == 0) break ; } while (s4 != 3) ;
    // M: s5 += 50
    // The break test is in its own block X inside the loop (the header jumps
    // to it, and it falls through to the latch L after it), so the
    // conditional that leaves the loop is an in-loop selection whose one arm
    // is the loop's synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(8),       // 3: -> M (12)
        s_add_u32_imm(5, 5, 2),  // 4: H
        s_add_u32_imm(4, 4, 1),  // 5
        s_branch(0),             // 6: -> X (7)
        s_cmp_eq_imm(1, 0),      // 7: X
        s_cbranch_scc1(3),       // 8: -> M (12)
        s_branch(0),             // 9: -> L (10)
        s_cmp_lg_imm(4, 3),      // 10: L
        s_cbranch_scc1(-8),      // 11: -> H (4)
        s_add_u32_imm(5, 5, 50), // 12: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic);
    let module = emit_split("loop_exit_in_loop_selection", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(52));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56));
}

#[test]
fn an_inner_loop_exit_to_the_outer_latch_executes() {
    // s7 = 0 ;
    // do {                                  // outer loop, latch J
    //   s4 = 0 ;
    //   if (s0 != 0) goto J ;               // skip the inner loop
    //   do { s5 += 2 ; s4 += 1 } while (s4 != 3) ;
    //   J: s7 += 1
    // } while (s7 != 2) ;
    // M: s5 += 50
    // The inner loop's one outside successor J is also reached from the
    // outer header, so the inner exit goes through a synthetic merge in
    // front of the outer latch.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(7, 0),         // 1
        s_mov_imm(4, 0),         // 2: O
        s_cmp_eq_imm(0, 0),      // 3
        s_cbranch_scc0(4),       // 4: -> J (9)
        s_add_u32_imm(5, 5, 2),  // 5: I
        s_add_u32_imm(4, 4, 1),  // 6
        s_cmp_lg_imm(4, 3),      // 7
        s_cbranch_scc1(-4),      // 8: -> I (5)
        s_add_u32_imm(7, 7, 1),  // 9: J
        s_cmp_lg_imm(7, 2),      // 10
        s_cbranch_scc1(-10),     // 11: -> O (2)
        s_add_u32_imm(5, 5, 50), // 12: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(
        plan.loops.iter().filter(|lp| lp.synthetic).count(),
        1,
        "only the inner loop is synthetic: {:?}",
        plan.loops
    );
    let module = emit_split("loop_exit_inner_to_outer_latch", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(62));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
}

#[test]
fn a_synthetic_outer_loop_around_an_inner_loop_executes() {
    // if (s0 != 0) goto M ;
    // do { s4 = 0 ; do { s5 += 2 ; s4 += 1 } while (s4 != 3) ; s7 += 1 }
    // while (s7 != 2) ;
    // M: s5 += 50
    // The outer loop's exit M is also the skip target from before it, so the
    // outer exit goes through a synthetic merge; the inner loop is ordinary.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(7, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(8),       // 3: -> M (12)
        s_mov_imm(4, 0),         // 4: O
        s_add_u32_imm(5, 5, 2),  // 5: I
        s_add_u32_imm(4, 4, 1),  // 6
        s_cmp_lg_imm(4, 3),      // 7
        s_cbranch_scc1(-4),      // 8: -> I (5)
        s_add_u32_imm(7, 7, 1),  // 9: J
        s_cmp_lg_imm(7, 2),      // 10
        s_cbranch_scc1(-8),      // 11: -> O (4)
        s_add_u32_imm(5, 5, 50), // 12: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(
        plan.loops.iter().filter(|lp| lp.synthetic).count(),
        1,
        "only the outer loop is synthetic: {:?}",
        plan.loops
    );
    let module = emit_split("loop_exit_synthetic_outer", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(62));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50));
}

#[test]
fn an_exec_guarded_exit_into_a_shared_block_executes() {
    // The EXEC-masking guard (`v_cmpx_eq_u32 s2, v0`, lanes whose thread id
    // is the push key) branches over the loop to X when the mask is empty,
    // and the loop's own exit also reaches X, so X's `v1` phi names the
    // synthetic merge for the loop edge. The masked `v1 = 7` in the body
    // keeps the old value on lanes outside the mask.
    let words = [
        0x3404_0082u32,  // 0: v_lshlrev_b32 v2, 2, v0 (store offset)
        0xBE8C_047E,     // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,     // 2: v_mov_b32 v1, 0
        s_mov_imm(4, 0), // 3: s_mov_b32 s4, 0
        0x7DA4_0002,     // 4: v_cmpx_eq_u32 s2, v0
        0xBF88_0004,     // 5: s_cbranch_execz -> X (10)
        0x7E02_0287,     // 6: body: v_mov_b32 v1, 7
        0x8004_8104,     // 7: s_add_u32 s4, s4, 1
        0xBF07_8404,     // 8: s_cmp_lg_u32 s4, 4
        0xBF85_FFFC,     // 9: s_cbranch_scc1 -> body (6)
        0xBF82_0000,     // 10: X: s_branch -> M (11)
        0xBEFE_040C,     // 11: M: s_mov_b64 exec, s[12:13]
        0xDC70_8000,     // 12: global_store_dword v2, v1, s[0:1]
        0x0000_0102,     // 13
        S_ENDPGM,        // 14
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(
        lp.synthetic,
        "the guarded exit is not dominated by the body"
    );
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("loop_exit_exec_guarded", &module.words);
    for (key, lane7) in [(12u32, 12u32), (1000, u32::MAX)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane as u32 == lane7 { 7 } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} lane {lane}"
            );
        }
    }
}

#[test]
fn a_block_zero_loop_header_with_a_later_synthetic_loop_executes() {
    // Decoded with an init block, then rearranged by hand so the first loop
    // header is block 0 (a machine branch to offset 0 is refused by
    // `ir::build`): the init block goes away and its three registers become
    // program inputs. The second loop's exit M is also reached by skipping
    // it, so it is synthetic and its merge takes a label past the entry's.
    let mut program = build(
        &[
            s_mov_imm(4, 0),         // 0: init
            s_mov_imm(5, 0),         // 1: init
            s_mov_imm(6, 0),         // 2: init
            s_add_u32_imm(4, 4, 1),  // 3: H1
            s_cmp_lg_imm(4, 2),      // 4
            s_cbranch_scc1(-3),      // 5: -> H1 (3)
            s_cmp_eq_imm(0, 0),      // 6: P
            s_cbranch_scc0(4),       // 7: -> M (12)
            s_add_u32_imm(5, 5, 3),  // 8: H2
            s_add_u32_imm(6, 6, 1),  // 9
            s_cmp_lg_imm(6, 2),      // 10
            s_cbranch_scc1(-4),      // 11: -> H2 (8)
            s_add_u32_imm(5, 5, 50), // 12: M
            0x7E00_0205,             // 13
            0x7E02_0280,             // 14
            0xDC70_8000,             // 15
            0x0002_0001,             // 16
            S_ENDPGM,                // 17
        ],
        false,
    );
    assert_eq!(program.blocks.len(), 5);
    let init = program.blocks.remove(0);
    let inputs: Vec<(Reg, Value)> = init
        .insts
        .iter()
        .map(|inst| (inst.writes[0].0, inst.writes[0].1))
        .collect();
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
    program.inputs.extend(inputs);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.entry_preheader, "block 0 is a loop header");
    assert_eq!(plan.loops.len(), 2);
    assert!(plan.loops.iter().any(|lp| lp.synthetic));
    let module = emit_compute(&program, &no_io(), 7, [1, 1, 1]).expect("emit");
    dump_module("loop_exit_entry_header", &module.words);
    const BASE: u64 = 0x1000_0000;
    for (s0, expected) in [(0u32, 56u32), (1, 50)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, 0, BASE as u32, (BASE >> 32) as u32, 0, 0, 0],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(env.memory.get(&BASE).copied(), Some(expected), "s0={s0}");
    }
}

#[test]
fn two_outside_successors_dispatch_and_execute() {
    // The break arm B is a block of its own, so the loop body (H and the
    // latch L) has two outside successors, B and M (#349): every exit
    // branches to the synthetic merge, whose selector dispatch reaches B
    // or M, and both arms then run M's `s5 += 50`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(1, 0),      // 2: H
        s_cbranch_scc1(10),      // 3: -> B (14)
        s_add_u32_imm(5, 5, 2),  // 4: L
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-6),      // 7: -> H (2)
        s_add_u32_imm(5, 5, 50), // 8: M
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    words.extend([
        s_add_u32_imm(5, 5, 50), // 14: B
        s_branch(-8),            // 15: -> M (8)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic && lp.successors.len() == 2);
    let module = emit_split("loop_multi_exit_two", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(100), "break arm");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56), "latch exit");
}

#[test]
fn three_outside_successors_dispatch_and_execute() {
    // do { if (s1 == 0) goto A; s5 += 3; s4 += 1; if (s0 == 0) goto B; }
    // while (s4 != 4); J: store s5 ; A: s5 += 60 -> J ; B: s5 += 10 -> J
    // Three outside successors dispatch through the synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),       // 0
        s_mov_imm(4, 0),       // 1
        s_cmp_eq_imm(1, 0),    // 2: H
        s_cbranch_scc1(11),    // 3: -> A (15)
        s_add_u32_imm(5, 5, 3), // 4
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_eq_imm(0, 0),    // 6
        s_cbranch_scc1(9),     // 7: -> B (17)
        s_cmp_lg_imm(4, 4),    // 8
        s_cbranch_scc1(-8),    // 9: -> H (2)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 60), // 15: A
        s_branch(-7),             // 16: -> J (10)
        s_add_u32_imm(5, 5, 10),  // 17: B
        s_branch(-9),             // 18: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 3);
    let module = emit_split("loop_multi_exit_three", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(60), "break arm A");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(13), "break arm B");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(12), "latch exit J");
}

#[test]
fn a_successor_also_reached_from_before_the_loop_dispatches() {
    // if (s0 != 0) goto J ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: s5 += 50 ; store ; A: s5 += 7 -> J
    // Step 3 combined with step 4: the join J is also the pre-loop skip
    // target, so the dispatch merge stands in front of it and the arms
    // break to that merge instead.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc0(6),      // 3: -> J (10)
        s_cmp_eq_imm(1, 0),     // 4: H
        s_cbranch_scc1(10),     // 5: -> A (16)
        s_add_u32_imm(5, 5, 2), // 6
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> H (4)
        s_add_u32_imm(5, 5, 50), // 10: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    words.extend([
        s_add_u32_imm(5, 5, 7), // 16: A
        s_branch(-8),           // 17: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    assert!(
        plan.merges.iter().any(|merge| merge.dispatch_x),
        "the join is already the skip selection's merge: {:?}",
        plan.merges
    );
    let module = emit_split("loop_multi_exit_shared_join", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(50), "skip to J");
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(57), "break arm A");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(56), "latch exit J");
}

#[test]
fn exits_from_a_nested_loop_dispatch_and_execute() {
    // do { s4 = 0 ; do { s5 += 2 ; s4 += 1 ; if (s1 == 0) goto X ; }
    // while (s4 != 3) ; Y: s7 += 1 } while (s7 != 2) ; store s5 ;
    // X: s5 += 10 -> Y
    // The inner loop's successors X and Y (the outer latch) dispatch
    // inside the outer loop.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_mov_imm(6, 0),        // 3: (dead)
        s_add_u32_imm(5, 5, 2), // 4: I
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_eq_imm(1, 0),     // 6
        s_cbranch_scc1(10),     // 7: -> X (18)
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> I (4)
        s_add_u32_imm(7, 7, 1), // 10: Y
        s_cmp_lg_imm(7, 2),     // 11
        s_cbranch_scc1(-11),    // 12: -> O (2)
    ];
    words.extend(STORE_S5); // 13: M
    words.push(S_ENDPGM); // 17
    words.extend([
        s_add_u32_imm(5, 5, 10), // 18: X
        s_branch(-10),           // 19: -> Y (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert!(
        plan.loops.iter().any(|lp| lp.successors.len() == 2),
        "the inner loop has two successors: {:?}",
        plan.loops
    );
    let module = emit_split("loop_multi_exit_nested", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(24), "inner break arm");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(12), "inner latch exit");
}

#[test]
fn an_exit_from_an_in_loop_selection_dispatches_and_executes() {
    // do { s5 += 2 ; s4 += 1 ; X: if (s1 == 0) goto A ; } while (s4 != 3) ;
    // J: store s5 ; A: s5 += 20 -> J
    // The in-loop selection's break arm leaves for A while the latch
    // leaves for J: two successors, dispatched from the synthetic merge.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_add_u32_imm(5, 5, 2), // 2: H
        s_add_u32_imm(4, 4, 1), // 3
        s_branch(0),            // 4: -> X (5)
        s_cmp_eq_imm(1, 0),     // 5: X
        s_cbranch_scc1(8),      // 6: -> A (15)
        s_branch(0),            // 7: -> L (8)
        s_cmp_lg_imm(4, 3),     // 8: L
        s_cbranch_scc1(-8),     // 9: -> H (2)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 20), // 15: A
        s_branch(-7),            // 16: -> J (10)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    let module = emit_split("loop_multi_exit_in_loop_selection", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(22), "selection break arm");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "latch exit J");
}

#[test]
fn an_exec_guarded_multi_exit_loop_executes() {
    // EXEC guard (`v_cmpx_eq_u32 s2, v0`, lanes whose thread id is the push
    // key) branches over the loop to B, which joins the restore block R;
    // the loop's own exits go to A (s4 == 2) and M (the latch), so the
    // loop has two successors dispatching to R through a merge in front
    // of it. The masked body write keeps the old value outside the mask.
    let words = [
        0x3404_0082u32,  // 0: v_lshlrev_b32 v2, 2, v0 (store offset)
        0xBE8C_047E,     // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,     // 2: v_mov_b32 v1, 0
        s_mov_imm(4, 0), // 3: s_mov_b32 s4, 0
        0x7DA4_0002,     // 4: v_cmpx_eq_u32 s2, v0
        0xBF88_000D,     // 5: s_cbranch_execz -> B (19)
        0x7E02_0287,     // 6: H: v_mov_b32 v1, 7
        0x8004_8104,     // 7: s_add_u32 s4, s4, 1
        s_cmp_eq_imm(4, 2), // 8
        s_cbranch_scc1(8), // 9: -> A (18)
        0xBF07_8404,     // 10: s_cmp_lg_u32 s4, 4
        s_cbranch_scc1(-6), // 11: -> H (6)
        s_mov_imm(6, 6), // 12: M
        s_branch(0),     // 13: -> R (14)
        0xBEFE_040C,     // 14: R: s_mov_b64 exec, s[12:13]
        0xDC70_8000,     // 15: global_store_dword v2, v1, s[0:1]
        0x0000_0102,     // 16
        S_ENDPGM,        // 17
        s_branch(-5),    // 18: A: -> R (14)
        s_branch(-6),    // 19: B: -> R (14)
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    let module =
        emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1]).expect("emit");
    dump_module("loop_multi_exit_exec_guarded", &module.words);
    for (key, lane7) in [(12u32, 12u32), (1000, u32::MAX)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane as u32 == lane7 { 7 } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} lane {lane}"
            );
        }
    }
}

#[test]
fn a_loop_whose_every_exit_ends_the_program_executes() {
    // do { if (s1 == 0) goto E1; s5 += 2; s4 += 1 } while (s4 != 3) ;
    // E2: store s5 ; E1: s5 += 7 ; store s5
    // Both ways out end the program in their own block: the dispatch
    // merge ends the program behind them.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(9),      // 3: -> E1 (13)
        s_add_u32_imm(5, 5, 2), // 4
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_lg_imm(4, 3),     // 6
        s_cbranch_scc1(-6),     // 7: -> H (2)
    ];
    words.extend(STORE_S5); // 8: E2
    words.push(S_ENDPGM); // 12
    words.push(s_add_u32_imm(5, 5, 7)); // 13: E1
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 2);
    assert_eq!(plan.merges[0].join, None);
    let module = emit_split("loop_multi_exit_all_end", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(7), "exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "exit E2");
}

#[test]
fn a_loop_value_first_used_after_the_join_executes() {
    // do { if (s1 == 0) goto E1; s5 += 2; s4 += 1 } while (s4 != 3) ;
    // E2: goto S ; S: store s5 ; E1: s5 += 7 ; store s5
    // The second successor E2 is the join and the store block S past it
    // first reads the loop body's s5 value there (#389 Part 2a).
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(10),     // 3: -> E1 (14)
        s_add_u32_imm(5, 5, 2), // 4
        s_add_u32_imm(4, 4, 1), // 5
        s_cmp_lg_imm(4, 3),     // 6
        s_cbranch_scc1(-6),     // 7: -> H (2)
        s_branch(0),            // 8: E2 -> S (9)
    ];
    words.extend(STORE_S5); // 9: S
    words.push(S_ENDPGM); // 13
    words.push(s_add_u32_imm(5, 5, 7)); // 14: E1
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("loop_multi_exit_carried_post_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(7), "exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "post-join S");
}

#[test]
fn a_carried_operand_from_a_dead_phi_off_edge_uses_undef_and_executes() {
    // do { if (s1 == 0) goto E1; v3 = 6; s4 += 1 } while (s4 != 3) ;
    // S: store v3 ; E1: end
    // v3 is defined only in the body block (def does not dominate H), so on
    // the early exit edge H -> E1 the carried phi uses undef (#389 Part 2a).
    let words = [
        s_mov_imm(4, 0),        // 0
        s_cmp_eq_imm(1, 0),     // 1: H
        s_cbranch_scc1(9),      // 2: -> E1 (12)
        0x7E06_0286,            // 3: v_mov_b32 v3, 6
        s_add_u32_imm(4, 4, 1), // 4
        s_cmp_lg_imm(4, 3),     // 5
        s_cbranch_scc1(-6),     // 6: -> H (1)
        0x7E00_0303,            // 7: S: v_mov_b32 v0, v3
        0x7E02_0280,            // 8: v_mov_b32 v1, 0
        0xDC70_8000,            // 9: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 10
        S_ENDPGM,               // 11
        S_ENDPGM,               // 12: E1
    ];
    let program = build(&words, false);
    let module = emit_split("loop_multi_exit_dead_phi_off_edge", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), None, "exit E1 stores nothing");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(6), "exit S stores v3");
}

#[test]
fn a_loop_value_used_by_a_phi_after_the_join_executes() {
    // do { if (s1 == 0) goto E1; s5 += 2; s4 += 1 } while (s4 != 3) ;
    // E2: goto D1 ; D1: if (s0 == 0) goto DA ; DB: goto DJ ;
    // DA: s5 += 60 -> DJ ; DJ: store s5 ; E1: end
    // DJ's s5 phi reads the loop body's definition on the DB edge (#389 Part 2a).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(1, 0),      // 2: H
        s_cbranch_scc1(10),      // 3: -> E1 (14)
        s_add_u32_imm(5, 5, 2),  // 4
        s_add_u32_imm(4, 4, 1),  // 5
        s_cmp_lg_imm(4, 3),      // 6
        s_cbranch_scc1(-6),      // 7: -> H (2)
        s_branch(0),             // 8: E2 -> D1 (9)
        s_cmp_eq_imm(0, 0),      // 9: D1
        s_cbranch_scc1(1),       // 10: -> DA (12)
        s_branch(3),             // 11: DB -> DJ (15)
        s_add_u32_imm(5, 5, 60), // 12: DA
        s_branch(1),             // 13: -> DJ (15)
        S_ENDPGM,                // 14: E1
    ];
    words.extend(STORE_S5); // 15: DJ
    words.push(S_ENDPGM); // 19
    let program = build(&words, false);
    let module = emit_split("loop_multi_exit_carried_phi_after_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), None, "exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(66), "DA arm");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "DB arm");
}

#[test]
fn a_carried_operand_from_a_dead_scc_stays_refused_by_name() {
    // H: if (s1 == 0) goto A ; do { s4 += 1 } while (execnz H) ;
    // fallthrough: end ; A: s5 = scc ? 1 : 0 ; store s5
    // A's s_cselect reads the header compare's SCC, so that value is
    // carried; on the fallthrough exit the reaching SCC is the body's
    // add flag, which is dead (the back branch tests EXEC, not SCC)
    // and never emitted, so the carried phi would name its reserved
    // but undefined slot (round-4 Codex finding).
    let mut words = vec![
        s_mov_imm(4, 0),     // 0
        s_cmp_eq_imm(1, 0),  // 1: H
        s_cbranch_scc1(3),   // 2: -> A (6)
        s_add_u32_imm(4, 4, 1), // 3: body (writes a dead SCC)
        0xBF89_FFFC,         // 4: s_cbranch_execnz -> H (1)
        S_ENDPGM,            // 5: fallthrough end
        0x8505_8081,         // 6: A: s_cselect_b32 s5, 1, 0
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_successor_shared_outside_the_join_stays_refused_by_name() {
    // if (s0 == 0) goto A ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: store ; A: s5 += 7 -> J
    // A is a successor and is also reached from before the loop, but A is
    // not the join: the dispatch cannot own it.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc1(11),     // 3: -> A (15)
        s_cmp_eq_imm(1, 0),     // 4: H
        s_cbranch_scc1(9),      // 5: -> A (15)
        s_add_u32_imm(5, 5, 2), // 6
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> H (4)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 7), // 15: A
        s_branch(-7),           // 16: -> J (10)
    ]);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit successor is shared"
    );
}

#[test]
fn an_arm_exit_past_the_join_stays_refused_by_name() {
    // if (s0 == 0) goto Z ; do { if (s1 == 0) goto A; s5 += 2; s4 += 1 }
    // while (s4 != 3) ; J: store ; A: s5 += 7 -> Z ; Z: s5 += 1 -> J
    // A's arm leaves for Z, which the pre-loop branch also reaches: the
    // arm exit does not nest in the dispatch.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc1(13),     // 3: -> Z (17)
        s_cmp_eq_imm(1, 0),     // 4: H
        s_cbranch_scc1(9),      // 5: -> A (15)
        s_add_u32_imm(5, 5, 2), // 6
        s_add_u32_imm(4, 4, 1), // 7
        s_cmp_lg_imm(4, 3),     // 8
        s_cbranch_scc1(-6),     // 9: -> H (4)
    ];
    words.extend(STORE_S5); // 10: J
    words.push(S_ENDPGM); // 14
    words.extend([
        s_add_u32_imm(5, 5, 7), // 15: A -- branch target below fixes layout
        s_branch(0),            // 16: -> Z (17)
        s_add_u32_imm(5, 5, 1), // 17: Z
        s_branch(-9),           // 18: -> J (10)
    ]);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_multi_exit_loop_nested_in_another_loop_dispatches() {
    // Counterexample from the round-2 review: 0 -> O; O branches to E8 or
    // the inner header I; I branches to E6 or its body; the inner latch
    // falls through to J; J -> Y (outer latch) -> O; E6 and E8 end the
    // program in their own blocks after storing s5.
    // Each exit target belongs to the innermost loop its edge leaves:
    // E6 and J are the inner loop's successors, E8 alone is the outer
    // loop's, so the outer loop is ordinary with merge E8 and the inner
    // dispatch merges at J inside the outer loop.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_cmp_eq_imm(7, 2),     // 3
        s_cbranch_scc1(11),     // 4: -> E8 (16)
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(12),     // 8: -> E6 (21)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(5, 5, 1), // 11: J
        s_branch(0),            // 12: -> Y (13)
        s_add_u32_imm(7, 7, 1), // 13: Y
        s_cmp_lg_imm(7, 2),     // 14
        s_cbranch_scc1(-14),    // 15: -> O (2)
    ];
    words.extend(STORE_S5); // 16: E8
    words.push(S_ENDPGM); // 20
    words.push(s_add_u32_imm(5, 5, 10)); // 21: E6
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert_eq!(
        plan.loops[0].successors.len(),
        1,
        "the outer loop's only attributed successor is E8: {:?}",
        plan.loops
    );
    assert_eq!(plan.loops[1].successors.len(), 2, "inner: E6 and J");
    let module = emit_split("loop_multi_exit_nested_in_multi", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(12), "inner break to E6");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(14), "two outer passes to E8");
}

#[test]
fn a_nested_multi_exit_with_a_phi_at_the_inner_join_executes() {
    // The counterexample above with the inner break arm X branching to
    // the inner join J instead of ending the program: J then has a real
    // s5 phi over the latch edge and the X edge.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_cmp_eq_imm(7, 2),     // 3
        s_cbranch_scc1(11),     // 4: -> E8 (16)
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(12),     // 8: -> X (21)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(5, 5, 1), // 11: J
        s_branch(0),            // 12: -> Y (13)
        s_add_u32_imm(7, 7, 1), // 13: Y
        s_cmp_lg_imm(7, 2),     // 14
        s_cbranch_scc1(-14),    // 15: -> O (2)
    ];
    words.extend(STORE_S5); // 16: E8
    words.push(S_ENDPGM); // 20
    words.extend([
        s_add_u32_imm(5, 5, 10), // 21: X
        s_branch(-12),           // 22: -> J (11)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 1);
    assert_eq!(plan.loops[1].successors.len(), 2);
    let module = emit_split("loop_multi_exit_nested_phi_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(26), "break arm through J's phi");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(14), "latch arm through J's phi");
}

#[test]
fn a_nested_multi_exit_with_a_successor_after_the_outer_merge_executes() {
    // The counterexample above with E8 given a successor: the outer
    // loop's merge is E8, which adds 60 and branches to the store block.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_mov_imm(4, 0),        // 2: O
        s_cmp_eq_imm(7, 2),     // 3
        s_cbranch_scc1(11),     // 4: -> E8 (16)
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(14),     // 8: -> E6 (23)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(5, 5, 1), // 11: J
        s_branch(0),            // 12: -> Y (13)
        s_add_u32_imm(7, 7, 1), // 13: Y
        s_cmp_lg_imm(7, 2),     // 14
        s_cbranch_scc1(-14),    // 15: -> O (2)
        s_add_u32_imm(5, 5, 60), // 16: E8
        s_branch(0),            // 17: -> store (18)
    ];
    words.extend(STORE_S5); // 18: store
    words.push(S_ENDPGM); // 22
    words.push(s_add_u32_imm(5, 5, 10)); // 23: E6
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops[0].successors.len(), 1);
    assert!(!plan.loops[0].synthetic, "the outer merge is E8 itself");
    assert_eq!(plan.loops[1].successors.len(), 2);
    let module = emit_split("loop_multi_exit_nested_outer_successor", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(12), "inner break to E6");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(74), "outer merge E8 then store");
}

#[test]
fn a_multi_exit_loop_leaving_a_synthetic_outer_loop_stays_refused() {
    // if (s0 != 0) goto M ; do { s4 = 0 ; do { s5 += 2 ; s4 += 1 ;
    // if (s1 == 0) goto A ; } while (s4 != 3) ; Y: s7 += 1 }
    // while (s7 != 2) ; M: store ; A: s5 += 10 -> M
    // The inner loop's break arm A leaves the synthetic outer loop: the
    // inner dispatch would have to feed the outer loop's merge, which a
    // dispatch merge never does.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(7, 0),        // 1
        s_cmp_eq_imm(0, 0),     // 2: P
        s_cbranch_scc0(10),     // 3: -> M (14)
        s_mov_imm(4, 0),        // 4: O
        s_add_u32_imm(5, 5, 2), // 5: I
        s_add_u32_imm(4, 4, 1), // 6
        s_cmp_eq_imm(1, 0),     // 7
        s_cbranch_scc1(10),     // 8: -> A (19)
        s_cmp_lg_imm(4, 3),     // 9
        s_cbranch_scc1(-6),     // 10: -> I (5)
        s_add_u32_imm(7, 7, 1), // 11: Y
        s_cmp_lg_imm(7, 2),     // 12
        s_cbranch_scc1(-10),    // 13: -> O (4)
    ];
    words.extend(STORE_S5); // 14: M
    words.push(S_ENDPGM); // 18
    words.extend([
        s_add_u32_imm(5, 5, 10), // 19: A
        s_branch(-7),            // 20: -> M (14)
    ]);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn two_multi_exit_loops_sharing_a_join_in_execution_order_execute() {
    // Finding 2's execution-order layout as words: B (executed first)
    // and A share the join T (the store block). B's header dominates T,
    // so B's dispatch merges directly at T; A's dispatch goes through a
    // synthetic merge in front of T, and A's U arm breaks to it.
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(6, 0),        // 1
        s_mov_imm(7, 0),        // 2
        s_cmp_eq_imm(6, 2),     // 3: B_H
        s_cbranch_scc1(14),     // 4: -> T (19)
        s_add_u32_imm(5, 5, 1), // 5: B_body
        s_cmp_eq_imm(0, 0),     // 6
        s_cbranch_scc1(18),     // 7: -> V (26)
        s_add_u32_imm(6, 6, 1), // 8: B_L
        s_cmp_lg_imm(6, 2),     // 9
        s_cbranch_scc1(-8),     // 10: -> B_H (3)
        s_cmp_eq_imm(7, 2),     // 11: A_H
        s_cbranch_scc1(6),      // 12: -> T (19)
        s_add_u32_imm(5, 5, 2), // 13: A_body
        s_cmp_eq_imm(1, 0),     // 14
        s_cbranch_scc1(8),      // 15: -> U (24)
        s_add_u32_imm(7, 7, 1), // 16: A_L
        s_cmp_lg_imm(7, 2),     // 17
        s_cbranch_scc1(-8),     // 18: -> A_H (11)
    ];
    words.extend(STORE_S5); // 19: T
    words.push(S_ENDPGM); // 23
    words.extend([
        s_add_u32_imm(5, 5, 10), // 24: U
        s_branch(-7),            // 25: -> T (19)
        s_add_u32_imm(5, 5, 60), // 26: V
        s_branch(-9),            // 27: -> T (19)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 2);
    assert!(plan.loops.iter().all(|lp| lp.successors.len() > 1));
    let module = emit_split("loop_multi_exit_shared_join_execution_order", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(61), "B break arm V");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(14), "A break arm U");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "both latch exits to T");
}

#[test]
fn a_ladder_inside_a_synthetic_loop_to_the_latch_executes() {
    // The reduced shape: block 0 also branches to the after-block 6, so
    // loop 1/5 is synthetic; block 3's arms reconverge at the latch 5,
    // which block 2 also reaches, so block 3 needs a ladder whose exit is
    // the latch. The same words are the sixth program of `bin/branches.rs`.
    //   0: if (s0 != 0) goto 6 ; 1: s5 += 1 ; 2: if (s1 == 0) goto 5 ;
    //   3: if (s4 == 1) goto 4 else goto 5 ; 4: s5 += 10 ; goto 5 ;
    //   5: s4 += 1 ; if (s4 != 3) goto 1 ; 6: store s5
    let words: [u32; 21] = [
        0xBE85_0380, // 0: s_mov_b32 s5, 0
        0xBE84_0380, // 1: s_mov_b32 s4, 0
        0xBF06_8000, // 2: s_cmp_eq_u32 s0, 0
        0xBF84_000C, // 3: s_cbranch_scc0 -> 16 (M)
        0x8005_8105, // 4: H: s_add_u32 s5, s5, 1
        0xBF82_0000, // 5: s_branch -> 6 (B2)
        0xBF06_8001, // 6: s_cmp_eq_u32 s1, 0
        0xBF85_0005, // 7: s_cbranch_scc1 -> 13 (L)
        0xBF06_8104, // 8: s_cmp_eq_u32 s4, 1
        0xBF85_0001, // 9: s_cbranch_scc1 -> 11 (B4)
        0xBF82_0002, // 10: s_branch -> 13 (L)
        0x8005_8A05, // 11: B4: s_add_u32 s5, s5, 10
        0xBF82_0000, // 12: s_branch -> 13 (L)
        0x8004_8104, // 13: L: s_add_u32 s4, s4, 1
        0xBF07_8304, // 14: s_cmp_lg_u32 s4, 3
        0xBF85_FFF4, // 15: s_cbranch_scc1 -> 4 (H)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0xBF81_0000, // 20: s_endpgm
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let [lp] = &plan.loops[..] else {
        panic!("{:?}", plan.loops)
    };
    assert!(lp.synthetic, "block 0 reaches the after-block 6");
    assert_eq!(plan.ladders.len(), 1);
    assert_eq!(plan.ladders[0].entry, 2, "block 3 is the ladder entry");
    let module = emit_split("ladder_in_synthetic_loop_to_latch", &program);
    for (s0, s1, expected) in [(0u32, 0u32, 3u32), (0, 1, 13), (1, 0, 0), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_ladder_in_a_synthetic_loop_to_the_synthetic_merge_executes() {
    // The latch-arm ladder with a zero-trip skip to the exit M in front of
    // it, making the loop synthetic: the ladder's exits are the synthetic
    // merge (the break arm A) and the loop continue (the latch arm T), and
    // the value A adds is live into M through the synthetic merge's phi.
    //   if (s0 != 0) goto M ; do { if (s5 == 1) s4 += 10 ;
    //   if (s5 < s0) { s4 += 1 ; s5 += 1 ; continue } ;
    //   if (s5 >= s1) break ; s4 += 1 ; s5 += 1 } while (true) ; M: store s4
    // (with s0 == 0 the s5 < s0 arm is never taken, so the loop breaks when
    // s5 reaches s1; the model below is that loop written out).
    let words = vec![
        s_mov_imm(4, 0),         // 0
        s_mov_imm(5, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(10),      // 3: -> M (14)
        s_cmp_lg_imm(5, 1),      // 4: H
        s_cbranch_scc1(1),       // 5: -> X (7)
        s_add_u32_imm(4, 4, 10), // 6: W
        S_CMP_LT_U32_S5_S0,      // 7: X
        s_cbranch_scc1(2),       // 8: -> T (11)
        S_CMP_GE_U32_S5_S1,      // 9: A
        s_cbranch_scc1(3),       // 10: -> M (14)
        s_add_u32_imm(4, 4, 1),  // 11: T
        s_add_u32_imm(5, 5, 1),  // 12: T
        s_branch(-10),           // 13: -> H (4)
        0x7E00_0204,             // 14: M (STORE_S4)
        0x7E02_0280,             // 15
        0xDC70_8000,             // 16
        0x0002_0001,             // 17
        S_ENDPGM,                // 18
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1);
    assert!(
        plan.ladders[0]
            .exits
            .contains(&crate::cfg::Target::Merge(plan.loops[0].merge)),
        "the break arm exits to the synthetic merge: {:?}",
        plan.ladders[0].exits
    );
    let module = emit_split("ladder_in_synthetic_loop_to_merge", &program);
    let model = |s0: u32, s1: u32| -> u32 {
        if s0 != 0 {
            return 0;
        }
        let (mut s4, mut s5) = (0u32, 0u32);
        loop {
            if s5 == 1 {
                s4 += 10;
            }
            if s5 >= s1 {
                return s4;
            }
            s4 += 1;
            s5 += 1;
        }
    };
    for (s0, s1) in [(0u32, 0u32), (0, 1), (0, 2), (0, 3), (1, 0), (1, 5)] {
        let expected = model(s0, s1);
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_ladder_whose_latch_step_exits_to_the_synthetic_merge_executes() {
    // The latch is a ladder step and branches back or to the after-block,
    // and a step arm branches to the after-block too, so the synthetic
    // merge has two ladder edges to it (one predecessor emitted).
    //   if (s0 != 0) goto M ; do { s5 += 1 ;
    //   if (s5 == 2) { s4 += 10 ; if (s1 == 1) break } ;
    //   s6 += 1 } while (s6 != 3) ; M: store s4
    let words = vec![
        s_mov_imm(4, 0),         // 0
        s_mov_imm(5, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_cmp_eq_imm(0, 0),      // 3: P
        s_cbranch_scc0(10),      // 4: -> M (15)
        s_add_u32_imm(5, 5, 1),  // 5: H
        s_branch(0),             // 6: -> X (7)
        s_cmp_eq_imm(5, 2),      // 7: X
        s_cbranch_scc0(3),       // 8: -> T (12)
        s_add_u32_imm(4, 4, 10), // 9: A
        s_cmp_eq_imm(1, 1),      // 10: A
        s_cbranch_scc1(3),       // 11: -> M (15)
        s_add_u32_imm(6, 6, 1),  // 12: T
        s_cmp_lg_imm(6, 3),      // 13
        s_cbranch_scc1(-10),     // 14: -> H (5)
        0x7E00_0204,             // 15: M (STORE_S4)
        0x7E02_0280,             // 16
        0xDC70_8000,             // 17
        0x0002_0001,             // 18
        S_ENDPGM,                // 19
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1, "{:?}", plan.ladders);
    assert!(
        plan.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Block(4)),
        "the latch block is a ladder step: {:?}",
        plan.ladders[0].steps
    );
    let module = emit_split("ladder_in_synthetic_loop_latch_step", &program);
    for (s0, s1, expected) in [(0u32, 1u32, 10u32), (0, 0, 10), (0, 2, 10), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn nested_failing_branches_in_a_synthetic_loop_share_one_ladder() {
    // Block 2's arm and block 4's arm both reconverge at the latch 7,
    // which blocks 1, 2 and 4 all reach, so the failing branch at 2 is a
    // ladder whose steps contain the failing branch at 4.
    //   if (s0 != 0) goto M ; do { s5 += 1 ;
    //   if (s1 == 0) goto L ; if (s4 == 1) { if (s1 == 1) s5 += 10 } ;
    //   L: s4 += 1 } while (s4 != 3) ; M: store s5
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(15),      // 3: -> M (19)
        s_add_u32_imm(5, 5, 1),  // 4: H
        s_branch(0),             // 5: -> P1 (6)
        s_cmp_eq_imm(1, 0),      // 6: P1
        s_cbranch_scc1(8),       // 7: -> L (16)
        s_cmp_eq_imm(4, 1),      // 8: X
        s_cbranch_scc1(1),       // 9: -> Y (11)
        s_branch(5),             // 10: -> L (16)
        s_cmp_eq_imm(1, 1),      // 11: Y
        s_cbranch_scc1(1),       // 12: -> A (14)
        s_branch(2),             // 13: -> L (16)
        s_add_u32_imm(5, 5, 10), // 14: A
        s_branch(0),             // 15: -> L (16)
        s_add_u32_imm(4, 4, 1),  // 16: L
        s_cmp_lg_imm(4, 3),      // 17
        s_cbranch_scc1(-15),     // 18: -> H (4)
        0x7E00_0205,             // 19: M (STORE_S5)
        0x7E02_0280,             // 20
        0xDC70_8000,             // 21
        0x0002_0001,             // 22
        S_ENDPGM,                // 23
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1, "{:?}", plan.ladders);
    let module = emit_split("ladder_in_synthetic_loop_nested", &program);
    for (s0, s1, expected) in [(0u32, 0u32, 3u32), (0, 1, 13), (1, 0, 0), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn an_exec_guarded_ladder_in_a_synthetic_loop_executes() {
    // The reduced shape with a narrowed EXEC mask: only lanes whose thread
    // id is the push key (s2) write v1 (each iteration adds 1 at H, and
    // the ladder step A sets 17 on the second iteration); the other lanes
    // keep 0. A skipped loop (s3 != 0) stores 0 on every lane. The merge
    // block restores EXEC before the store, as in the demo programs.
    let words: Vec<u32> = vec![
        0x3404_0082,            // 0: v_lshlrev_b32 v2, 2, v0
        0xBE8C_047E,            // 1: s_mov_b64 s[12:13], exec
        0x7E02_0280,            // 2: v_mov_b32 v1, 0
        s_mov_imm(5, 0),        // 3: s_mov_b32 s5, 0
        0xBF06_8003,            // 4: s_cmp_eq_u32 s3, 0
        s_cbranch_scc0(13),     // 5: -> R (19)
        0x7DA4_0002,            // 6: H: v_cmpx_eq_u32 s2, v0
        0x4A02_0281,            // 7: v_add_nc_u32 v1, v1, 1
        s_branch(0),            // 8: -> B2 (9)
        s_cmp_eq_imm(5, 0),     // 9: B2
        s_cbranch_scc1(5),      // 10: -> L (16)
        s_cmp_eq_imm(5, 1),     // 11: B3
        s_cbranch_scc1(1),      // 12: -> A (14)
        s_branch(2),            // 13: -> L (16)
        0x7E02_0291,            // 14: A: v_mov_b32 v1, 17
        s_branch(0),            // 15: -> L (16)
        s_add_u32_imm(5, 5, 1), // 16: L
        s_cmp_lg_imm(5, 3),     // 17
        s_cbranch_scc1(-13),    // 18: -> H (6)
        0xBEFE_040C,            // 19: R: s_mov_b64 exec, s[12:13]
        0xDC70_8000,            // 20: global_store_dword v2, v1, s[0:1]
        0x0000_0102,            // 21
        S_ENDPGM,               // 22
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_compute(&program, &thread_id_io(&program), 4, [32, 1, 1]).expect("emit");
    dump_module("ladder_in_synthetic_loop_exec_guarded", &module.words);
    for (key, skip, lane_value) in [(12u32, 0u32, 18u32), (12, 1, 0), (1000, 0, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, key, skip], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane as u32 == key { lane_value } else { 0 };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "key {key} skip {skip} lane {lane}"
            );
        }
    }
}

#[test]
fn a_ladder_exit_to_a_multi_exit_dispatch_executes() {
    // A loop with two outside successors (M2 from the header, M1 from the
    // ladder step A): the ladder provides the dispatch selector and phi
    // inputs to the multi-exit merge (#389 Part 2b).
    let words = vec![
        s_mov_imm(4, 0),        // 0
        s_mov_imm(5, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(9),      // 3: -> M2 (13)
        s_cmp_eq_imm(5, 2),     // 4: X
        s_cbranch_scc0(2),      // 5: -> T (8)
        s_cmp_eq_imm(1, 1),     // 6: A
        s_cbranch_scc1(3),      // 7: -> M1 (11)
        s_add_u32_imm(4, 4, 1), // 8: T
        s_add_u32_imm(5, 5, 1), // 9: T
        s_branch(-9),           // 10: -> H (2)
        s_add_u32_imm(4, 4, 7), // 11: M1
        s_branch(2),            // 12: -> J (15)
        s_add_u32_imm(4, 4, 3), // 13: M2
        s_branch(0),            // 14: -> J (15)
        0x7E00_0204,            // 15: J (STORE_S4)
        0x7E02_0280,            // 16
        0xDC70_8000,            // 17
        0x0002_0001,            // 18
        S_ENDPGM,               // 19
    ];
    let program = build(&words, false);
    let module = emit_split("ladder_exit_multi_exit_dispatch", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(3), "header exit M2");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(9), "ladder exit M1");
}

#[test]
fn two_sibling_ladders_in_a_synthetic_loop_execute() {
    // Two reduced ladders in series in one synthetic-loop iteration: each
    // selection's arms reconverge at a join the block before it also
    // reaches, so each needs its own ladder (the first adds 10 on the
    // second iteration, the second adds 100 on the third).
    //   if (s0 != 0) goto M ; do { s5 += 1 ;
    //   if (s1 == 0) goto J1 ; if (s4 == 1) s5 += 10 ;
    //   J1: if (s1 == 0) goto J2 ; if (s4 == 2) s5 += 60 ;
    //   J2: s4 += 1 } while (s4 != 3) ; M: store s5
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: P
        s_cbranch_scc0(20),      // 3: -> M (24)
        s_add_u32_imm(5, 5, 1),  // 4: H
        s_branch(0),             // 5: -> P1 (6)
        s_cmp_eq_imm(1, 0),      // 6: P1
        s_cbranch_scc1(5),       // 7: -> J1 (13)
        s_cmp_eq_imm(4, 1),      // 8: X1
        s_cbranch_scc1(1),       // 9: -> A1 (11)
        s_branch(2),             // 10: -> J1 (13)
        s_add_u32_imm(5, 5, 10), // 11: A1
        s_branch(0),             // 12: -> J1 (13)
        s_branch(0),             // 13: J1 -> P2 (14)
        s_cmp_eq_imm(1, 0),      // 14: P2
        s_cbranch_scc1(5),       // 15: -> J2 (21)
        s_cmp_eq_imm(4, 2),      // 16: X2
        s_cbranch_scc1(1),       // 17: -> A2 (19)
        s_branch(2),             // 18: -> J2 (21)
        s_add_u32_imm(5, 5, 60), // 19: A2
        s_branch(0),             // 20: -> J2 (21)
        s_add_u32_imm(4, 4, 1),  // 21: J2
        s_cmp_lg_imm(4, 3),      // 22
        s_cbranch_scc1(-20),     // 23: -> H (4)
        0x7E00_0205,             // 24: M (STORE_S5)
        0x7E02_0280,             // 25
        0xDC70_8000,             // 26
        0x0002_0001,             // 27
        S_ENDPGM,                // 28
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.loops[0].synthetic);
    assert_eq!(plan.ladders.len(), 2, "{:?}", plan.ladders);
    let module = emit_split("ladder_in_synthetic_loop_siblings", &program);
    for (s0, s1, expected) in [(0u32, 0u32, 3u32), (0, 1, 73), (1, 0, 0), (1, 1, 0)] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}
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
fn a_selection_merge_whose_after_is_a_ladder_entry_executes() {
    // #370 test 1 (entry-only): synthetic selection X (at H) sits in
    // front of M, which is the entry block of a top-level ladder L
    // (`M -> L1 / Y; L1 -> Y / End; Y -> End`), with phis at M from
    // both X (H and T1) and an outside predecessor (entry block 0).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0: s5 = 0
        s_mov_imm(4, 0),         // 1: s4 = 0
        s_cmp_eq_imm(0, 0),      // 2: entry: scc = (s0 == 0)
        s_cbranch_scc1(11),      // 3: -> M (15)
        s_cmp_eq_imm(1, 0),      // 4: LH (synthetic multi-exit loop)
        s_cbranch_scc1(5),       // 5: -> arm (11)
        s_add_u32_imm(5, 5, 2),  // 6: body: s5 += 2
        s_add_u32_imm(4, 4, 1),  // 7
        s_cmp_lg_imm(4, 3),      // 8
        s_cbranch_scc1(-6),      // 9: -> LH (4)
        s_branch(2),             // 10: -> H (13)
        s_add_u32_imm(5, 5, 7),  // 11: arm: s5 += 7
        s_branch(0),             // 12: -> H (13)
        s_cmp_eq_imm(4, 3),      // 13: H: scc = (s4 == 3)
        s_cbranch_scc1(14),      // 14: -> T1 (29)
        s_add_u32_imm(5, 5, 15), // 15: M (L.entry): s5 += 15
        s_cmp_eq_imm(0, 1),      // 16: scc = (s0 == 1)
        s_cbranch_scc1(4),       // 17: -> Y (22)
        s_add_u32_imm(5, 5, 25), // 18: L1: s5 += 25
        s_cmp_eq_imm(1, 1),      // 19: scc = (s1 == 1)
        s_cbranch_scc1(1),       // 20: -> Y (22)
        s_branch(2),             // 21: -> End (24)
        s_add_u32_imm(5, 5, 40), // 22: Y: s5 += 40
        s_branch(0),             // 23: -> End (24)
    ];
    words.extend(STORE_S5); // 24..28
    words.extend([
        S_ENDPGM,                // 28: End
        s_add_u32_imm(5, 5, 10), // 29: T1: s5 += 10
        s_branch(-16),           // 30: -> M (15)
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
    let m_block = at(60);
    assert!(plan.ladder_at[m_block].is_some(), "M is a ladder entry");
    assert!(plan.in_ladder[m_block].is_none(), "M is not a ladder step");
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.after, m_block);
    let module = emit_split("selection_merge_ladder_entry_only", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 40u32),
        ((0, 1), 80),
        ((1, 0), 62),
        ((1, 1), 71),
        ((2, 0), 47),
        ((2, 1), 96),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_inside_a_ladder_loop_step_executes() {
    // #370 test 2 (loop-step only): an outer ladder at block 0 steps
    // through `LadderStep::Loop(0)` (`LH..M_in`), whose body holds a
    // split loop header (`LH -> H / M_in`) and a synthetic selection
    // merge `X` (`H -> T / M_in`). Phis in `M_in` and loop-carried
    // `s5` survive past `C_after` into `E`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(15),      // 3: -> E (19)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(12),      // 6: -> E (19)
        s_cmp_eq_imm(1, 0),      // 7: LH (LadderStep::Loop(0))
        s_cbranch_scc1(1),       // 8: -> H (10)
        s_branch(4),             // 9: -> M_in (14)
        s_cmp_eq_imm(4, 1),      // 10: H
        s_cbranch_scc1(1),       // 11: -> T (13)
        s_branch(1),             // 12: -> M_in (14)
        s_add_u32_imm(5, 5, 10), // 13: T
        s_add_u32_imm(5, 5, 1),  // 14: M_in
        s_add_u32_imm(4, 4, 1),  // 15
        s_cmp_lg_imm(4, 3),      // 16
        s_cbranch_scc1(-11),     // 17: -> LH (7)
        s_add_u32_imm(5, 5, 20), // 18: C_after
        s_add_u32_imm(5, 5, 50), // 19: E
    ];
    words.extend(STORE_S5); // 20..24
    words.push(S_ENDPGM); // 24
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    assert!(
        plan.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(!plan.nodes.contains(&crate::cfg::Node::Merge(merge.node)));
    assert!(plan.loop_nodes[0].contains(&crate::cfg::Node::Merge(merge.node)));
    let module = emit_split("selection_merge_ladder_loop_step_only", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 1), 76),
        ((2, 0), 86),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

/// The `branches` demo's twelfth program (the words are duplicated in
/// `bin/branches.rs`): an outer ladder with `LadderStep::Loop(0)`
/// whose body contains a synthetic selection `X -> M_in` where `M_in`
/// is the entry of an inner ladder `L_inner` inside `loops[0]` (#370).
fn ladder_entry_and_loop_step_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(21),      // 3: -> E (25)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(18),      // 6: -> E (25)
        s_cmp_eq_imm(1, 0),      // 7: LH (LadderStep::Loop(0))
        s_cbranch_scc1(1),       // 8: -> H (10)
        s_branch(4),             // 9: -> M_in (14)
        s_cmp_eq_imm(4, 1),      // 10: H
        s_cbranch_scc1(1),       // 11: -> T (13)
        s_branch(1),             // 12: -> M_in (14)
        s_add_u32_imm(5, 5, 10), // 13: T
        s_add_u32_imm(5, 5, 1),  // 14: M_in (L_inner.entry)
        s_cmp_eq_imm(1, 2),      // 15
        s_cbranch_scc1(4),       // 16: -> Latch (21)
        s_add_u32_imm(5, 5, 20), // 17: S_in
        s_cmp_eq_imm(4, 0),      // 18
        s_cbranch_scc1(1),       // 19: -> Latch (21)
        s_add_u32_imm(5, 5, 40), // 20: Y_in
        s_add_u32_imm(4, 4, 1),  // 21: Latch
        s_cmp_lg_imm(4, 3),      // 22
        s_cbranch_scc1(-17),     // 23: -> LH (7)
        s_add_u32_imm(5, 5, 15), // 24: C_after
        s_add_u32_imm(5, 5, 50), // 25: E
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30
    words
}

#[test]
fn a_selection_merge_in_a_ladder_loop_before_an_inner_ladder_executes() {
    // #370 test 3 (both together): combines the `LadderStep::Loop(0)`
    // enclosure and `M_in` as an inner ladder entry inside `loops[0]`.
    let program = build(&ladder_entry_and_loop_step_words(), false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let at = |offset: usize| {
        program
            .blocks
            .iter()
            .position(|block| block.offset == offset)
            .expect("a block offset")
    };
    let m_in = at(56);
    assert_eq!(plan.ladders.len(), 2);
    assert!(plan.ladder_at[m_in].is_some());
    assert!(plan.in_ladder[m_in].is_none());
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.after, m_in);
    assert_eq!(
        plan.loop_nodes[0].last(),
        Some(&crate::cfg::Node::Block(at(96)))
    );
    let pos = |node: crate::cfg::Node| {
        plan.loop_nodes[0]
            .iter()
            .position(|&n| n == node)
            .expect("node in loop_nodes")
    };
    assert!(pos(crate::cfg::Node::Merge(merge.node)) < pos(crate::cfg::Node::Block(m_in)));
    let module = emit_split("selection_merge_ladder_entry_and_loop_step", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 2), 71),
        ((2, 1), 211),
        ((2, 0), 221),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn chained_selection_merges_in_a_ladder_loop_before_an_inner_ladder_execute() {
    // #370 test 4: chained #384 synthetic selection merges (`H2 -> X_inner
    // -> X_outer -> M_in`, with `H` owning `X_outer`) inside
    // `LadderStep::Loop(0)` AND in front of `L_inner.entry = M_in`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(26),      // 3: -> E (30)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(23),      // 6: -> E (30)
        s_cmp_eq_imm(1, 0),      // 7: LH
        s_cbranch_scc1(1),       // 8: -> H (10)
        s_branch(9),             // 9: -> M_in (19)
        s_cmp_eq_imm(4, 0),      // 10: H (outer selection_x)
        s_cbranch_scc1(2),       // 11: -> H2 (14)
        s_add_u32_imm(5, 5, 5),  // 12: B_out
        s_branch(5),             // 13: -> M_in (19)
        s_cmp_eq_imm(0, 2),      // 14: H2 (inner selection_x)
        s_cbranch_scc1(1),       // 15: -> T2 (17)
        s_branch(2),             // 16: -> M_in (19)
        s_add_u32_imm(5, 5, 10), // 17: T2
        s_branch(0),             // 18: -> M_in (19)
        s_add_u32_imm(5, 5, 1),  // 19: M_in (L_inner.entry)
        s_cmp_eq_imm(1, 2),      // 20
        s_cbranch_scc1(4),       // 21: -> Latch (26)
        s_add_u32_imm(5, 5, 20), // 22: S_in
        s_cmp_eq_imm(4, 0),      // 23
        s_cbranch_scc1(1),       // 24: -> Latch (26)
        s_add_u32_imm(5, 5, 40), // 25: Y_in
        s_add_u32_imm(4, 4, 1),  // 26: Latch
        s_cmp_lg_imm(4, 3),      // 27
        s_cbranch_scc1(-22),     // 28: -> LH (7)
        s_add_u32_imm(5, 5, 15), // 29: C_after
        s_add_u32_imm(5, 5, 50), // 30: E
    ];
    words.extend(STORE_S5); // 31..35
    words.push(S_ENDPGM); // 35
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    let sels: Vec<_> = plan.merges.iter().filter(|m| m.selection_x).collect();
    assert_eq!(sels.len(), 2, "two chained selection_x merges");
    let module = emit_split(
        "selection_merge_ladder_entry_and_loop_step_chained",
        &program,
    );
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 2), 71),
        ((2, 1), 211),
        ((3, 0), 221),
        ((2, 0), 231),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_in_a_ladder_loop_with_entry_preheader_executes() {
    // #370 test 5: block 0 is a loop header (`entry_preheader == true`),
    // and inside that outer loop a ladder steps through inner loop `1`
    // containing a synthetic selection `X`. Exercises `skipped[merge.node]`
    // in `order_nodes` when `entry_preheader` shifts merge node ids.
    let mut words = vec![
        s_mov_imm(4, 0),         // 0: init (removed)
        s_mov_imm(5, 0),         // 1: init
        s_mov_imm(6, 0),         // 2: init
        s_branch(0),             // 3: -> H0 (4)
        s_add_u32_imm(5, 5, 1),  // 4: H0 (becomes block 0)
        s_branch(0),             // 5: -> P0 (6)
        s_cmp_eq_imm(0, 0),      // 6: P0 (L0.entry)
        s_cbranch_scc1(16),      // 7: -> C_outer (24)
        s_mov_imm(4, 0),         // 8: B1
        s_add_u32_imm(5, 5, 3),  // 9
        s_cmp_eq_imm(0, 1),      // 10
        s_cbranch_scc1(12),      // 11: -> C_outer (24)
        s_cmp_eq_imm(1, 0),      // 12: LH (LadderStep::Loop(1))
        s_cbranch_scc1(1),       // 13: -> H (15)
        s_branch(4),             // 14: -> M_in (19)
        s_cmp_eq_imm(4, 1),      // 15: H
        s_cbranch_scc1(1),       // 16: -> T (18)
        s_branch(1),             // 17: -> M_in (19)
        s_add_u32_imm(5, 5, 10), // 18: T
        s_add_u32_imm(5, 5, 1),  // 19: M_in
        s_add_u32_imm(4, 4, 1),  // 20
        s_cmp_lg_imm(4, 3),      // 21
        s_cbranch_scc1(-11),     // 22: -> LH (12)
        s_add_u32_imm(5, 5, 20), // 23: C_in
        s_add_u32_imm(6, 6, 1),  // 24: C_outer
        s_cmp_lg_imm(6, 2),      // 25
        s_cbranch_scc1(-23),     // 26: -> H0 (4)
    ];
    words.extend(STORE_S5); // 27..31
    words.push(S_ENDPGM); // 31
    let mut program = build(&words, false);
    let init = program.blocks.remove(0);
    let s4 = init.insts[0].writes[0].1;
    let s5 = init.insts[1].writes[0].1;
    let s6 = init.insts[2].writes[0].1;
    for block in &mut program.blocks {
        if let Some(at) = block.preds.iter().position(|&pred| pred == 0) {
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
    program.inputs.push((Reg::S(6), s6));
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(plan.entry_preheader);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(!plan.nodes.contains(&crate::cfg::Node::Merge(merge.node)));
    let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("selection_merge_ladder_loop_entry_preheader", &module.words);
    const BASE: u64 = 0x1000_0000;
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 2u32),
        ((1, 0), 8),
        ((2, 1), 54),
        ((2, 0), 74),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32, 0, 0, 0, 0],
            ..Default::default()
        };
        cfg_interp::run(&module.words, &mut env);
        assert_eq!(
            env.memory.get(&BASE).copied(),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_merge_inside_a_nested_loop_of_a_ladder_loop_executes() {
    // #370 test 6: `LadderStep::Loop(0)` contains an ordinary nested
    // loop `1` (`LH_d..M_in`), whose body contains synthetic selection `X`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(21),      // 3: -> E (25)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(18),      // 6: -> E (25)
        s_mov_imm(6, 0),         // 7: LH_c (LadderStep::Loop(0))
        s_branch(0),             // 8: -> LH_d (9)
        s_cmp_eq_imm(1, 0),      // 9: LH_d (ordinary nested loop)
        s_cbranch_scc1(1),       // 10: -> H (12)
        s_branch(4),             // 11: -> M_in (16)
        s_cmp_eq_imm(6, 1),      // 12: H
        s_cbranch_scc1(1),       // 13: -> T (15)
        s_branch(1),             // 14: -> M_in (16)
        s_add_u32_imm(5, 5, 10), // 15: T
        s_add_u32_imm(5, 5, 1),  // 16: M_in
        s_add_u32_imm(6, 6, 1),  // 17
        s_cmp_lg_imm(6, 2),      // 18
        s_cbranch_scc1(-11),     // 19: -> LH_d (9)
        s_add_u32_imm(4, 4, 1),  // 20: Latch_c
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-16),     // 22: -> LH_c (7)
        s_add_u32_imm(5, 5, 20), // 23: C_after
        s_branch(0),             // 24: -> E (25)
        s_add_u32_imm(5, 5, 50), // 25: E
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(plan.loop_nodes[0].contains(&crate::cfg::Node::Merge(merge.node)));
    let module = emit_split("selection_merge_ladder_loop_nested_loop", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 1), 77),
        ((2, 0), 97),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_selection_with_an_arm_loop_before_a_ladder_entry_executes() {
    // #370 test 7: #368 arm loop (synthetic loop exiting straight to
    // M, chained into X) whose `after = M` is the entry of a top-level
    // ladder L.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(8),       // 3: -> M (12)
        s_cmp_eq_imm(1, 0),      // 4: H
        s_cbranch_scc1(2),       // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30), // 6: B
        s_branch(4),             // 7: -> M (12)
        s_add_u32_imm(5, 5, 2),  // 8: LH
        s_add_u32_imm(4, 4, 1),  // 9
        s_cmp_lg_imm(4, 3),      // 10
        s_cbranch_scc1(-4),      // 11: -> LH (8)
        s_add_u32_imm(5, 5, 15), // 12: M (L.entry)
        s_cmp_eq_imm(0, 1),      // 13
        s_cbranch_scc1(4),       // 14: -> Y (19)
        s_add_u32_imm(5, 5, 25), // 15: L1
        s_cmp_eq_imm(1, 1),      // 16
        s_cbranch_scc1(1),       // 17: -> Y (19)
        s_branch(2),             // 18: -> End (21)
        s_add_u32_imm(5, 5, 40), // 19: Y
        s_branch(0),             // 20: -> End (21)
    ];
    words.extend(STORE_S5); // 21..25
    words.push(S_ENDPGM); // 25
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert_eq!(merge.from_merges, [plan.loops[0].merge]);
    assert!(plan.ladder_at[merge.after].is_some());
    let module = emit_split("selection_merge_arm_loop_ladder_entry", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 40u32),
        ((0, 1), 80),
        ((1, 0), 61),
        ((1, 1), 85),
        ((2, 0), 46),
        ((2, 1), 110),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_nested_ladder_loop_step_with_inner_selection_merge_executes() {
    // #370 test 8: outer ladder steps through `Loop(0)` (`LH_c`), which
    // holds an inner ladder (`P_c -> B_c1 -> Loop(1)` -> `Latch_c`),
    // and `Loop(1)` (`LH_d..M_in`) holds synthetic selection `X`.
    // Exercises both the inner-ladder `Loop(1)` skip set in
    // `order_loop_nodes(0)` and the narrowed `in_loop_step` for `1`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(26),      // 3: -> E (30)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(23),      // 6: -> E (30)
        s_mov_imm(6, 0),         // 7: LH_c (Loop(0))
        s_branch(0),             // 8: -> P_c (9)
        s_cmp_eq_imm(1, 0),      // 9: P_c (inner ladder entry)
        s_cbranch_scc1(15),      // 10: -> Latch_c (26)
        s_add_u32_imm(5, 5, 5),  // 11: B_c1
        s_cmp_eq_imm(1, 1),      // 12
        s_cbranch_scc1(12),      // 13: -> Latch_c (26)
        s_cmp_eq_imm(0, 2),      // 14: LH_d (Loop(1))
        s_cbranch_scc1(1),       // 15: -> H (17)
        s_branch(4),             // 16: -> M_in (21)
        s_cmp_eq_imm(6, 1),      // 17: H
        s_cbranch_scc1(1),       // 18: -> T (20)
        s_branch(1),             // 19: -> M_in (21)
        s_add_u32_imm(5, 5, 10), // 20: T
        s_add_u32_imm(5, 5, 1),  // 21: M_in
        s_add_u32_imm(6, 6, 1),  // 22
        s_cmp_lg_imm(6, 2),      // 23
        s_cbranch_scc1(-11),     // 24: -> LH_d (14)
        s_add_u32_imm(5, 5, 20), // 25: D_after
        s_add_u32_imm(4, 4, 1),  // 26: Latch_c
        s_cmp_lg_imm(4, 2),      // 27
        s_cbranch_scc1(-22),     // 28: -> LH_c (7)
        s_add_u32_imm(5, 5, 40), // 29: C_after
        s_add_u32_imm(5, 5, 50), // 30: E
    ];
    words.extend(STORE_S5); // 31..35
    words.push(S_ENDPGM); // 35
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 2);
    let merge = plan
        .merges
        .iter()
        .find(|merge| merge.selection_x)
        .expect("a synthetic selection merge");
    assert!(!plan.nodes.contains(&crate::cfg::Node::Merge(merge.node)));
    assert!(
        !plan.loop_nodes[0].contains(&crate::cfg::Node::Merge(merge.node)),
        "skipped in outer loop_nodes(0)"
    );
    assert!(
        plan.loop_nodes[1].contains(&crate::cfg::Node::Merge(merge.node)),
        "emitted in inner loop_nodes(1)"
    );
    let module = emit_split("selection_merge_nested_ladder_loop_step", &program);
    for ((s0, s1), expected) in [
        ((0u32, 0u32), 50u32),
        ((1, 0), 53),
        ((2, 0), 93),
        ((2, 1), 103),
        ((3, 2), 147),
        ((2, 2), 167),
    ] {
        assert_eq!(
            run_cfg_shader(&module, s0, s1),
            Some(expected),
            "s0={s0} s1={s1}"
        );
    }
}

#[test]
fn a_synthetic_loop_inside_a_ladder_loop_step_executes() {
    // #389 Part 1: a synthetic inner loop (`LH_d`, whose merge `M_in` is
    // bypassed from `LH_c`) wholly inside `LadderStep::Loop(0)` executes
    // across all four paths (skip ladder, B1 exit, LH_c skipping LH_d,
    // LH_c running LH_d 2 iterations).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(15),      // 3: -> E (19)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(12),      // 6: -> E (19)
        s_mov_imm(6, 0),         // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(4),       // 9: -> M_in (14)
        s_add_u32_imm(5, 5, 1),  // 10: LH_d (synthetic inner loop)
        s_add_u32_imm(6, 6, 1),  // 11
        s_cmp_lg_imm(6, 2),      // 12
        s_cbranch_scc1(-4),      // 13: -> LH_d (10); fallthrough to M_in (14)
        s_add_u32_imm(4, 4, 1),  // 14: M_in (Latch_c)
        s_cmp_lg_imm(4, 2),      // 15
        s_cbranch_scc1(-10),     // 16: -> LH_c (7)
        s_add_u32_imm(5, 5, 20), // 17: C_after
        s_branch(0),             // 18: -> E (19)
        s_add_u32_imm(5, 5, 50), // 19: E
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("synthetic_loop_inside_ladder_loop_step", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "skip ladder");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(53), "B1 exit");
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(73),
        "LH_c skipping LH_d"
    );
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(77),
        "LH_c running LH_d 2 iterations per outer pass"
    );
}

#[test]
fn a_nested_multi_exit_loop_inside_a_ladder_loop_step_with_carried_value_executes() {
    // #389 Part 1 + Part 2a: a nested multi-exit synthetic loop (`LH_d`)
    // inside `LadderStep::Loop(0)` defines `s8` in its non-header body
    // (`LH_d_body`), used in `C_after` and in `E`'s phi. `multi_merge_block`
    // remaps `s8` to `carried_phi_id`, and `emit_ladder` reads `self.slots`
    // for the `swapped` phi at `h_labels` so SSA dominance holds.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(8, 5),         // 2
        s_cmp_eq_imm(0, 0),      // 3: entry
        s_cbranch_scc1(21),      // 4: -> E (26)
        s_mov_imm(5, 3),         // 5: B1
        s_cmp_eq_imm(0, 1),      // 6
        s_cbranch_scc1(18),      // 7: -> E (26)
        s_mov_imm(6, 0),         // 8: LH_c
        s_add_u32_imm(5, 5, 1),  // 9: LH_d_hdr
        s_branch(0),             // 10: -> LH_d_body (11)
        s_add_u32_imm(8, 4, 10), // 11: LH_d_body (s8 = s4 + 10)
        s_cmp_eq_imm(1, 0),      // 12
        s_cbranch_scc1(5),       // 13: -> D_arm (19)
        s_add_u32_imm(6, 6, 1),  // 14: LH_d_latch
        s_cmp_lg_imm(6, 2),      // 15
        s_cbranch_scc1(-8),      // 16: -> LH_d_hdr (9)
        s_add_u32_imm(5, 5, 20), // 17: J_d
        s_branch(2),             // 18: -> M_in (21)
        s_add_u32_imm(5, 5, 7),  // 19: D_arm
        s_branch(0),             // 20: -> M_in (21)
        s_add_u32_imm(4, 4, 1),  // 21: M_in
        s_cmp_lg_imm(4, 2),      // 22
        s_cbranch_scc1(-16),     // 23: -> LH_c (8)
        0x8005_0805,             // 24: C_after: s_add_u32 s5, s5, s8
        s_branch(0),             // 25: -> E (26)
        0x8005_0805,             // 26: E: s_add_u32 s5, s5, s8
    ];
    words.extend(STORE_S5); // 27..30
    words.push(S_ENDPGM); // 31
    let program = build(&words, false);
    let module = emit_split("part1_nested_multi_exit_carried_in_ladder_step", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(5), "skip ladder");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(8), "B1 exit");
    assert_eq!(run_cfg_shader(&module, 2, 0), Some(41), "LH_d D_arm");
    assert_eq!(run_cfg_shader(&module, 2, 1), Some(69), "LH_d J_d");
}

#[test]
fn a_nested_synthetic_loop_inside_a_ladder_loop_step_exiting_to_outer_merge_executes() {
    // #389 Part 1: nested synthetic loops exiting directly to `lp_c.merge`
    // (`C_after`), testing `next == lp_c.merge` (single-exit) and `push_succ`
    // `retarget` before `orig == lp_c.merge` (multi-exit `dispatch_x`).
    let mut single_words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(17),      // 3: -> E (21)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(14),      // 6: -> E (21)
        s_add_u32_imm(5, 5, 1),  // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(4),       // 9: -> Pre_d (14)
        s_add_u32_imm(4, 4, 1),  // 10: Latch_c
        s_cmp_lg_imm(4, 2),      // 11
        s_cbranch_scc1(-6),      // 12: -> LH_c (7)
        s_branch(6),             // 13: -> C_after (20)
        s_mov_imm(6, 0),         // 14: Pre_d
        s_add_u32_imm(5, 5, 2),  // 15: LH_d
        s_add_u32_imm(6, 6, 1),  // 16
        s_cmp_lg_imm(6, 2),      // 17
        s_cbranch_scc1(-4),      // 18: -> LH_d (15)
        s_branch(0),             // 19: -> C_after (20)
        s_add_u32_imm(5, 5, 20), // 20: C_after (lp_c.merge)
        s_add_u32_imm(5, 5, 50), // 21: E
    ];
    single_words.extend(STORE_S5);
    single_words.push(S_ENDPGM);
    let single_prog = build(&single_words, false);
    let single_mod = emit_split("part1_nested_single_exit_to_outer_merge", &single_prog);
    assert_eq!(run_cfg_shader(&single_mod, 0, 0), Some(50));
    assert_eq!(run_cfg_shader(&single_mod, 1, 0), Some(53));
    assert_eq!(run_cfg_shader(&single_mod, 2, 1), Some(75));
    assert_eq!(run_cfg_shader(&single_mod, 2, 0), Some(78));

    let mut multi_words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(21),      // 3: -> E (25)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(18),      // 6: -> E (25)
        s_add_u32_imm(5, 5, 1),  // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(4),       // 9: -> Pre_d (14)
        s_add_u32_imm(4, 4, 1),  // 10: Latch_c
        s_cmp_lg_imm(4, 2),      // 11
        s_cbranch_scc1(-6),      // 12: -> LH_c (7)
        s_branch(10),            // 13: -> C_after (24)
        s_mov_imm(6, 0),         // 14: Pre_d
        s_add_u32_imm(5, 5, 2),  // 15: LH_d
        s_cmp_eq_imm(0, 2),      // 16
        s_cbranch_scc1(4),       // 17: -> D_arm (22)
        s_add_u32_imm(6, 6, 1),  // 18: LH_d_latch
        s_cmp_lg_imm(6, 2),      // 19
        s_cbranch_scc1(-6),      // 20: -> LH_d (15)
        s_branch(2),             // 21: -> C_after (24)
        s_add_u32_imm(5, 5, 7),  // 22: D_arm
        s_branch(0),             // 23: -> C_after (24)
        s_add_u32_imm(5, 5, 20), // 24: C_after (lp_c.merge)
        s_add_u32_imm(5, 5, 50), // 25: E
    ];
    multi_words.extend(STORE_S5);
    multi_words.push(S_ENDPGM);
    let multi_prog = build(&multi_words, false);
    let multi_mod = emit_split("part1_nested_multi_exit_to_outer_merge", &multi_prog);
    assert_eq!(run_cfg_shader(&multi_mod, 0, 0), Some(50));
    assert_eq!(run_cfg_shader(&multi_mod, 1, 0), Some(53));
    assert_eq!(run_cfg_shader(&multi_mod, 3, 1), Some(75));
    assert_eq!(run_cfg_shader(&multi_mod, 2, 0), Some(83));
    assert_eq!(run_cfg_shader(&multi_mod, 3, 0), Some(78));
}

#[test]
fn a_nested_synthetic_loop_escaping_a_ladder_loop_step_stays_refused_by_name() {
    // Adversarial refusal (#389 Part 1): a nested synthetic loop inside
    // `LadderStep::Loop(0)` that escapes to `E` outside `lp_c.body U {lp_c.merge}`
    // (requiring exits to both `Latch_c` and `E`) stays refused.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(18),      // 3: -> E (22)
        s_mov_imm(5, 3),         // 4: B1
        s_cmp_eq_imm(0, 1),      // 5
        s_cbranch_scc1(15),      // 6: -> E (22)
        s_mov_imm(6, 0),         // 7: LH_c
        s_cmp_eq_imm(1, 0),      // 8
        s_cbranch_scc1(7),       // 9: -> Latch_c (17)
        s_add_u32_imm(5, 5, 1),  // 10: LH_d
        s_cmp_eq_imm(1, 2),      // 11
        s_cbranch_scc1(9),       // 12: -> E (22) (escapes lp_c!)
        s_add_u32_imm(6, 6, 1),  // 13: LH_d_latch
        s_cmp_lg_imm(6, 2),      // 14
        s_cbranch_scc1(-6),      // 15: -> LH_d (10)
        s_branch(0),             // 16: -> Latch_c (17)
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_lg_imm(4, 2),      // 18
        s_cbranch_scc1(-12),     // 19: -> LH_c (7)
        s_add_u32_imm(5, 5, 20), // 20: C_after
        s_branch(0),             // 21: -> E (22)
        s_add_u32_imm(5, 5, 50), // 22: E
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_synthetic_ladder_loop_step_is_refused_as_not_dominated() {
    // Defensive invariant (#389 Part 1): `build_region` skips synthetic child
    // loops (`allocate_selection_merge` handles them), so `check_ladder_loop_steps`
    // (`cfg.rs:3400-3413`, called at `cfg.rs:2172`) and `order_loop_nodes` refuse a synthetic `LadderStep::Loop(c)`
    // as `"loop exit not dominated by its header"`.
    let words = [
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: entry
        s_cbranch_scc1(7),       // 3: -> T (11)
        s_cmp_eq_imm(1, 0),      // 4: B1
        s_cbranch_scc1(5),       // 5: -> T (11)
        s_add_u32_imm(4, 4, 1),  // 6: H_c (ordinary loop 0)
        s_cmp_lg_imm(4, 2),      // 7
        s_cbranch_scc1(-3),      // 8: -> H_c (6)
        s_add_u32_imm(5, 5, 10), // 9: M_c
        s_branch(2),             // 10: -> M (13)
        s_add_u32_imm(5, 5, 20), // 11: T
        s_branch(0),             // 12: -> M (13)
        S_ENDPGM,                // 13: M
    ];
    let program = build(&words, false);
    let mut plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    plan.loops[0].synthetic = true;
    match crate::cfg::check_ladder_loop_steps(&plan, &program.blocks, &plan.ladders[0]) {
        Err(ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }) => {}
        other => panic!("expected synthetic ladder loop refusal, got {other:?}"),
    }
    match crate::cfg::order_loop_nodes(&plan, &program.blocks, 0) {
        Err(ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }) => {}
        other => panic!("expected order_loop_nodes synthetic refusal, got {other:?}"),
    }
}

#[test]
fn a_single_exit_nested_synthetic_loop_escaping_ladder_step_is_refused_as_not_dominated() {
    // Defensive invariant (#389 Part 1): in any reducible CFG a single-exit loop
    // inside `lp_c.body` must exit inside `lp_c.body` to reach `lp_c.latch`,
    // and multi-exit escaping subloops are caught earlier by `loop exit dispatch does not nest`;
    // `check_ladder_loop_steps` (`cfg.rs:3400-3439`) guards the containment invariant directly.
    let words = [
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_cmp_eq_imm(0, 0),      // 3: entry
        s_cbranch_scc1(13),      // 4: -> T (18)
        s_cmp_eq_imm(1, 0),      // 5: B1
        s_cbranch_scc1(11),      // 6: -> T (18)
        s_cmp_eq_imm(0, 1),      // 7: H_c (ordinary loop 0)
        s_cbranch_scc1(5),       // 8: -> Latch_c (14)
        s_add_u32_imm(6, 6, 1),  // 9: H_other (nested loop 1)
        s_cmp_lg_imm(6, 2),      // 10
        s_cbranch_scc1(-3),      // 11: -> H_other (9)
        s_add_u32_imm(5, 5, 1),  // 12: M_other
        s_branch(0),             // 13: -> Latch_c (14)
        s_add_u32_imm(4, 4, 1),  // 14: Latch_c
        s_cmp_lg_imm(4, 2),      // 15
        s_cbranch_scc1(-9),      // 16: -> H_c (7)
        s_branch(2),             // 17: -> M (20) (M_c)
        s_add_u32_imm(5, 5, 20), // 18: T
        s_branch(0),             // 19: -> M (20)
        S_ENDPGM,                // 20: M
    ];
    let program = build(&words, false);
    let mut plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let outer = plan
        .ladders[0]
        .steps
        .iter()
        .find_map(|s| match *s {
            crate::cfg::LadderStep::Loop(c) => Some(c),
            _ => None,
        })
        .expect("outer ladder loop");
    let inner = (0..plan.loops.len())
        .find(|&d| d != outer && plan.loops[outer].body[plan.loops[d].header])
        .expect("inner loop");
    let escaping_block = program.blocks.len() - 1;
    let fake_merge = plan.label_count();
    plan.loops[inner].synthetic = true;
    plan.loops[inner].merge = fake_merge;
    plan.loops[inner].after = escaping_block;
    plan.loops[inner].successors = vec![escaping_block];
    plan.merges.push(crate::cfg::MergeBlock {
        which: inner,
        node: fake_merge,
        after: escaping_block,
        next: crate::cfg::Target::Block(escaping_block),
        from_blocks: Vec::new(),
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
    match crate::cfg::check_ladder_loop_steps(&plan, &program.blocks, &plan.ladders[0]) {
        Err(ShaderError::Unsupported {
            what: "loop exit not dominated by its header",
            ..
        }) => {}
        other => panic!("expected escaping nested synthetic refusal, got {other:?}"),
    }
}

#[test]
fn a_loop_body_value_used_at_join_and_post_join_across_iterations_executes() {
    // #389 Part 2a: multi-exit loop defining `s8` in `lp.body` (`def != lp.header`)
    // used directly in `J.insts` and in `PostJ.insts`, across both exits and
    // loop iteration counts 1..=3.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_add_u32_imm(4, 4, 1),  // 2: H
        s_branch(0),             // 3: -> Body (4)
        s_add_u32_imm(8, 4, 10), // 4: Body (s8 = s4 + 10)
        s_cmp_eq_imm(1, 0),      // 5
        s_cbranch_scc1(4),       // 6: -> A (11)
        0xBF0A_0004,             // 7: Latch: s_cmp_lt_u32 s4, s0
        s_cbranch_scc1(-7),      // 8: -> H (2)
        s_add_u32_imm(5, 5, 20), // 9: B
        s_branch(2),             // 10: -> J (13)
        s_add_u32_imm(5, 5, 50), // 11: A
        s_branch(0),             // 12: -> J (13)
        0x8005_0805,             // 13: J: s_add_u32 s5, s5, s8
        s_branch(0),             // 14: -> PostJ (15)
        0x8005_0805,             // 15: PostJ: s_add_u32 s5, s5, s8
    ];
    words.extend(STORE_S5); // 16..19
    words.push(S_ENDPGM); // 20
    let program = build(&words, false);
    let module = emit_split("part2a_body_val_join_and_post_join", &program);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(72), "1 iter, exit A");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(42), "1 iter, exit B");
    assert_eq!(run_cfg_shader(&module, 2, 1), Some(44), "2 iters, exit B");
    assert_eq!(run_cfg_shader(&module, 3, 1), Some(46), "3 iters, exit B");
}

#[test]
fn a_loop_body_phi_use_with_dead_phi_register_reuse_on_other_arm_executes() {
    // #389 Part 2a: `v3` defined in `lp.body` (only when entering body; `H` has a
    // dead phi in `v3` from the implicit old-destination read!) is used in a
    // post-join phi (`DJ`). On the other exit arm (`H -> E1`), `value_at_end`
    // sees the dead phi while `!dominates(def, H)` lets `multi_merge_block` emit `undef`.
    let words = [
        s_mov_imm(4, 0),        // 0
        s_cmp_eq_imm(1, 0),     // 1: H
        s_cbranch_scc1(11),     // 2: -> E1 (14)
        0x7E06_0286,            // 3: Body: v_mov_b32 v3, 6
        s_add_u32_imm(4, 4, 1), // 4
        s_cmp_lg_imm(4, 3),     // 5
        s_cbranch_scc1(-6),     // 6: -> H (1)
        s_cmp_eq_imm(0, 0),     // 7: D1
        s_cbranch_scc1(1),      // 8: -> DA (10)
        s_branch(5),            // 9: DB -> DJ (15)
        0x7E06_02B2,            // 10: DA: v_mov_b32 v3, 50
        s_branch(3),            // 11: -> DJ (15)
        S_ENDPGM,               // 12 (unreachable pad)
        S_ENDPGM,               // 13 (unreachable pad)
        S_ENDPGM,               // 14: E1
        0x7E00_0303,            // 15: DJ: v_mov_b32 v0, v3
        0x7E02_0280,            // 16: v_mov_b32 v1, 0
        0xDC70_8000,            // 17: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 18
        S_ENDPGM,               // 19
    ];
    let program = build(&words, false);
    let module = emit_split("part2a_dead_phi_register_reuse_off_edge", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), None, "early exit E1");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(50), "DA overwrite");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(6), "DB carried body v3");
}

#[test]
fn an_arm_region_value_used_directly_in_join_insts_stays_refused_by_name() {
    // Adversarial refusal (#389 Part 2a): a value defined in arm `A`
    // (`region_any`) used directly in `J.insts` (while arm `B` has a terminal
    // sub-branch) stays refused as "loop exit dispatch does not nest".
    let mut words = vec![
        s_mov_imm(5, 0),        // 0
        s_mov_imm(4, 0),        // 1
        s_cmp_eq_imm(1, 0),     // 2: H
        s_cbranch_scc1(7),      // 3: -> A (11)
        s_add_u32_imm(4, 4, 1), // 4: B_loop
        s_cmp_lg_imm(4, 3),     // 5
        s_cbranch_scc1(-5),     // 6: -> H (2)
        s_cmp_eq_imm(0, 0),     // 7: B
        s_cbranch_scc1(1),      // 8: -> B_end (10)
        s_branch(3),            // 9: -> J (13)
        S_ENDPGM,               // 10: B_end
        s_mov_imm(5, 7),        // 11: A
        s_branch(0),            // 12: -> J (13)
    ];
    words.extend(STORE_S5); // 13..16: J
    words.push(S_ENDPGM); // 17
    let mut program = build(&words, false);
    let a_idx = program
        .blocks
        .iter()
        .position(|b| b.offset == 11 * 4)
        .expect("block A");
    let j_idx = program
        .blocks
        .iter()
        .position(|b| b.offset == 13 * 4)
        .expect("block J");
    let val_a = program.blocks[a_idx].insts[0].writes[0].1;
    program.blocks[j_idx].phis.clear();
    program.blocks[j_idx].insts[0].reads = vec![(Reg::S(5), val_a)];
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn a_single_target_ladder_exiting_to_dispatch_successor_with_carried_value_executes() {
    // #389 Part 2b: a single-target ladder inside a multi-exit loop `lp`,
    // containing a `LadderStep::Loop(c)` step (`step_L`) that defines `s7`
    // in its body, exiting to `S0` while `H` and `Latch` exit to `S1`.
    // `step_defined_live_after(..., Some(mid))` lifts `s7`, and `S0` / `J`
    // consume both `S0.phis` (`s5`) and `merge.carried` (`s7`).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(7, 0),         // 2
        s_add_u32_imm(4, 4, 1),  // 3: H
        s_cmp_eq_imm(1, 0),      // 4
        s_cbranch_scc1(18),      // 5: -> S1 (24)
        s_cmp_eq_imm(0, 0),      // 6: b0 (ladder entry)
        s_cbranch_scc1(1),       // 7: -> step_A (9)
        s_branch(4),             // 8: -> step_L (13)
        s_add_u32_imm(5, 5, 5),  // 9: step_A
        s_cmp_eq_imm(1, 1),      // 10
        s_cbranch_scc1(1),       // 11: -> step_L (13)
        s_branch(8),             // 12: -> Latch (21)
        s_mov_imm(6, 0),         // 13: step_L preheader
        s_add_u32_imm(7, 4, 30), // 14: step_L_hdr (s7 = s4 + 30)
        s_add_u32_imm(6, 6, 1),  // 15
        s_cmp_lg_imm(6, 2),      // 16
        s_cbranch_scc1(-4),      // 17: -> step_L_hdr (14)
        s_cmp_eq_imm(1, 1),      // 18: step_L_merge (reaches S0 or Latch so step_L is in lp.body)
        s_cbranch_scc1(6),       // 19: -> S0 (26)
        s_branch(0),             // 20: -> Latch (21)
        s_add_u32_imm(5, 5, 1),  // 21: Latch
        s_cmp_lg_imm(4, 2),      // 22
        s_cbranch_scc1(-21),     // 23: -> H (3) -> fallthrough S1 (24)
        s_add_u32_imm(5, 5, 50), // 24: S1
        s_branch(3),             // 25: -> J (29)
        s_branch(0),             // 26: S0 -> J_s0 (27)
        0x8005_0705,             // 27: J_s0: s_add_u32 s5, s5, s7
        s_branch(0),             // 28: -> J (29)
        s_add_u32_imm(5, 5, 0),  // 29: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2b_single_target_ladder_loop_step_carried", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "H -> S1");
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(36),
        "step_A -> step_L -> S0"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(31),
        "b0 -> step_L -> S0"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 2),
        Some(62),
        "2 iters -> Latch -> S1"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(52),
        "b0 -> step_L -> Latch (2 iters) -> S1"
    );
}

#[test]
fn a_multi_target_ladder_with_continue_and_carried_value_executes() {
    // #389 Part 2b: a multi-target ladder inside a multi-exit loop targeting
    // BOTH `S0` and `S1` plus `Target::Continue(lp)`, exercising the `sel_acc`
    // phi, `S0`/`S1` successor phis, and ladder-step-defined `merge.carried`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(8, 0),         // 2
        s_add_u32_imm(4, 4, 1),  // 3: H
        s_branch(0),             // 4: -> b0 (5)
        s_cmp_eq_imm(0, 0),      // 5: b0
        s_cbranch_scc1(1),       // 6: -> step_A (8)
        s_branch(4),             // 7: -> step_B (12)
        s_add_u32_imm(5, 5, 10), // 8: step_A
        s_cmp_eq_imm(1, 0),      // 9
        s_cbranch_scc1(9),       // 10: -> S0 (20)
        s_branch(0),             // 11: -> step_B (12)
        s_add_u32_imm(8, 4, 20), // 12: step_B (s8 = s4 + 20)
        s_cmp_eq_imm(1, 1),      // 13
        s_cbranch_scc1(3),       // 14: -> S1 (18)
        s_add_u32_imm(5, 5, 1),  // 15: Latch
        s_cmp_lg_imm(4, 2),      // 16
        s_cbranch_scc1(-15),     // 17: -> H (3) -> fallthrough S1 (18)
        0x8005_0805,             // 18: S1: s_add_u32 s5, s5, s8
        s_branch(2),             // 19: -> J (22)
        s_add_u32_imm(5, 5, 50), // 20: S0
        s_branch(0),             // 21: -> J (22)
    ];
    words.extend(STORE_S5); // 22..25: J
    words.push(S_ENDPGM); // 26
    let program = build(&words, false);
    let module = emit_split("part2b_multi_target_ladder_continue_carried", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60), "step_A -> S0");
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(31),
        "step_A -> step_B -> S1"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(21),
        "b0 -> step_B -> S1"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(24),
        "2 iters -> Latch -> S1"
    );
}

#[test]
fn two_separate_ladders_inside_one_multi_exit_loop_execute() {
    // #389 Part 2b: two separate ladders inside the same multi-exit loop
    // both exiting to `mid` (two `MultiPred::Ladder` entries in `multi_merge_block`).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_add_u32_imm(4, 4, 1),  // 2: H
        s_cmp_eq_imm(0, 0),      // 3
        s_cbranch_scc1(1),       // 4: -> L1_b0 (6)
        s_branch(8),             // 5: -> L2_b0 (14)
        s_cmp_eq_imm(4, 1),      // 6: L1_b0: s4 == 1 -> L1_A, else L1_B
        s_cbranch_scc1(1),       // 7: -> L1_A (9)
        s_branch(3),             // 8: -> L1_B (12)
        s_add_u32_imm(5, 5, 10), // 9: L1_A
        s_cmp_eq_imm(1, 0),      // 10
        s_cbranch_scc1(13),      // 11: -> S0 (25)
        s_add_u32_imm(5, 5, 20), // 12: L1_B
        s_branch(11),            // 13: -> S0 (25)
        s_cmp_eq_imm(1, 0),      // 14: L2_b0
        s_cbranch_scc1(1),       // 15: -> L2_A (17)
        s_branch(3),             // 16: -> L2_B (20)
        s_add_u32_imm(5, 5, 30), // 17: L2_A
        s_cmp_eq_imm(0, 1),      // 18
        s_cbranch_scc1(3),       // 19: -> S1 (23)
        s_add_u32_imm(5, 5, 40), // 20: L2_B
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-21),     // 22: -> H (2) -> fallthrough S1 (23)
        s_add_u32_imm(5, 5, 60), // 23: S1
        s_branch(2),             // 24: -> J (27)
        s_add_u32_imm(5, 5, 50), // 25: S0
        s_branch(0),             // 26: -> J (27)
    ];
    words.extend(STORE_S5); // 27..30: J
    words.push(S_ENDPGM); // 31
    let program = build(&words, false);
    // Structure invariant: verify both inner branches form ladders (not
    // flattened or bypassed) before checking execution values.
    assert_eq!(
        crate::cfg::plan(&program)
            .expect("structured")
            .ladders
            .len(),
        2
    );
    let module = emit_split("part2b_two_ladders_to_dispatch", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60), "L1_A -> S0");
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(80),
        "L1_A -> L1_B -> S0"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(90), "L2_A -> S1");
    assert_eq!(
        run_cfg_shader(&module, 2, 0),
        Some(200),
        "L2_A -> L2_B (2 iters) -> S1"
    );
}

#[test]
fn a_multi_exit_dispatch_arm_escaping_join_via_ladder_stays_refused_by_name() {
    // Adversarial refusal (#389 Part 2b): a multi-exit loop whose successor arm
    // contains a ladder exiting past `join` stays refused as "loop exit dispatch does not nest".
    let words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: pre
        s_cbranch_scc1(13),      // 3: -> Z (17)
        s_add_u32_imm(4, 4, 1),  // 4: H
        s_cmp_eq_imm(1, 0),      // 5
        s_cbranch_scc1(4),       // 6: -> A (11)
        s_cmp_lg_imm(4, 2),      // 7
        s_cbranch_scc1(-5),      // 8: -> H (4)
        s_branch(9),             // 9: -> J (19)
        S_ENDPGM,                // 10: pad
        s_cmp_eq_imm(1, 1),      // 11: A
        s_cbranch_scc1(1),       // 12: -> B (14)
        s_branch(3),             // 13: -> Z (17)
        s_add_u32_imm(5, 5, 10), // 14: B
        s_branch(1),             // 15: -> Z (17)
        S_ENDPGM,                // 16: pad
        s_add_u32_imm(5, 5, 20), // 17: Z
        s_branch(0),             // 18: -> J (19)
        S_ENDPGM,                // 19: J
    ];
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn two_sibling_multi_exit_loops_sharing_a_join_with_phis_execute() {
    // #389 Part 2c: two sibling multi-exit loops (`if (s0 == 0) L1 else L2`)
    // sharing join `J`, with `J`'s `s5` phi receiving distinct values from all
    // 4 arms (`L1.A`, `L1.B`, `L2.A`, `L2.B`).
    let mut words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_cmp_eq_imm(0, 0),       // 2: entry
        s_cbranch_scc0(11),       // 3: -> L2_H (15)
        s_add_u32_imm(4, 4, 1),   // 4: L1_H
        s_cmp_eq_imm(1, 0),       // 5
        s_cbranch_scc1(4),        // 6: -> L1_A (11)
        s_add_u32_imm(5, 5, 2),   // 7: L1_latch
        s_cmp_lg_imm(4, 2),       // 8
        s_cbranch_scc1(-6),       // 9: -> L1_H (4)
        s_branch(2),              // 10: -> L1_B (13)
        s_add_u32_imm(5, 5, 10),  // 11: L1_A
        s_branch(13),             // 12: -> J (26)
        s_add_u32_imm(5, 5, 20),  // 13: L1_B
        s_branch(11),             // 14: -> J (26)
        s_add_u32_imm(4, 4, 1),   // 15: L2_H
        s_cmp_eq_imm(1, 0),       // 16
        s_cbranch_scc1(4),        // 17: -> L2_A (22)
        s_add_u32_imm(5, 5, 3),   // 18: L2_latch
        s_cmp_lg_imm(4, 2),       // 19
        s_cbranch_scc1(-6),       // 20: -> L2_H (15)
        s_branch(2),              // 21: -> L2_B (24)
        s_add_u32_imm(5, 5, 30),  // 22: L2_A
        s_branch(2),              // 23: -> J (26)
        s_add_u32_imm(5, 5, 40),  // 24: L2_B
        s_branch(0),              // 25: -> J (26)
        s_add_u32_imm(5, 5, 50),  // 26: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2c_two_sibling_dispatches_shared_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60), "L1.A");
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(74), "L1.B");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(80), "L2.A");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(96), "L2.B");
}

#[test]
fn nested_chained_dispatches_sharing_a_join_execute() {
    // #389 Part 2c: nested multi-exit dispatches sharing join `J`:
    // `L1` exits to `[L2.header, J]` and `L2` exits to `[A2, J]`.
    // Tests all 3 paths (`L1 -> J`, `L1 -> L2 -> J`, `L1 -> L2 -> A2 -> J`)
    // with `s5` phis in `J` (`X2 -> X1 -> J`).
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_cmp_eq_imm(0, 0),      // 3: L1_H
        s_cbranch_scc1(15),      // 4: -> J (20) (with s5 = 0 -> J adds 50 -> 50)
        s_add_u32_imm(5, 5, 2),  // 5: L1_body
        s_add_u32_imm(4, 4, 1),  // 6
        s_cmp_lg_imm(4, 2),      // 7
        s_cbranch_scc1(-6),      // 8: -> L1_H (3)
        s_cmp_eq_imm(1, 0),      // 9: L2_H
        s_cbranch_scc1(7),       // 10: -> A2 (18)
        s_add_u32_imm(5, 5, 3),  // 11: L2_body
        s_add_u32_imm(6, 6, 1),  // 12
        s_cmp_lg_imm(6, 2),      // 13
        s_cbranch_scc1(-6),      // 14: -> L2_H (9)
        s_branch(4),             // 15: -> J (20)
        S_ENDPGM,                // 16: pad
        S_ENDPGM,                // 17: pad
        s_add_u32_imm(5, 5, 30), // 18: A2
        s_branch(0),             // 19: -> J (20)
        s_add_u32_imm(5, 5, 50), // 20: J
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2c_nested_chained_dispatches_shared_join", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "L1 -> J");
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(84),
        "L1 -> L2 -> A2 -> J"
    );
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(60), "L1 -> L2 -> J");
}

#[test]
fn selection_wrapped_dispatch_with_nested_inner_dispatch_executes() {
    // #389 Part 2c: `X2 -> X1 -> S_outer -> M`, where `S_outer` wraps `L1`
    // (`join == Some(M)`, `from_dispatch == true`), and `L1`'s arm contains
    // `L2` (`join == Some(M)`, `from_dispatch == true`).
    // entry: `s0 == 0 -> M`; else `H_sel`: `s1 == 0 -> B_sel`, else `L1_H`.
    // L1_H: `s0 == 1 -> L2_H`, else `L1_body` (2 iters -> M).
    // L2_H: `s1 == 1 -> A2` (`s5 += 7 -> M`), else `L2_body` (2 iters -> M).
    let words = vec![
        s_mov_imm(5, 0),          // 0
        s_mov_imm(4, 0),          // 1
        s_mov_imm(6, 0),          // 2
        s_cmp_eq_imm(0, 0),       // 3: entry
        s_cbranch_scc1(21),       // 4: -> M (26)
        s_cmp_eq_imm(1, 0),       // 5: H_sel
        s_cbranch_scc0(2),        // 6: -> L1_H (9)
        s_add_u32_imm(5, 5, 30),  // 7: B_sel
        s_branch(17),             // 8: -> M (26)
        s_cmp_eq_imm(0, 1),       // 9: L1_H
        s_cbranch_scc1(6),        // 10: -> L2_H (17)
        s_add_u32_imm(5, 5, 2),   // 11: L1_body
        s_add_u32_imm(4, 4, 1),   // 12
        s_cmp_lg_imm(4, 2),       // 13
        s_cbranch_scc1(-6),       // 14: -> L1_H (9)
        s_branch(10),             // 15: -> M (26)
        S_ENDPGM,                 // 16: pad
        s_cmp_eq_imm(1, 1),       // 17: L2_H
        s_cbranch_scc1(5),        // 18: -> A2 (24)
        s_add_u32_imm(5, 5, 5),   // 19: L2_body
        s_add_u32_imm(6, 6, 1),   // 20
        s_cmp_lg_imm(6, 2),       // 21
        s_cbranch_scc1(-6),       // 22: -> L2_H (17)
        s_branch(2),              // 23: -> M (26)
        s_add_u32_imm(5, 5, 7),   // 24: A2
        s_branch(0),              // 25: -> M (26)
        s_add_u32_imm(5, 5, 50),  // 26: M
    ];
    let mut words = words;
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_split("part2c_x2_x1_selection_x_chain", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "entry -> M");
    assert_eq!(
        run_cfg_shader(&module, 1, 0),
        Some(80),
        "H_sel -> B_sel -> M"
    );
    assert_eq!(run_cfg_shader(&module, 2, 1), Some(54), "L1 latch -> M");
    assert_eq!(
        run_cfg_shader(&module, 1, 1),
        Some(57),
        "L1 -> L2 -> A2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 1, 2),
        Some(60),
        "L1 -> L2 latch -> M"
    );
}

#[test]
fn a_sibling_ladder_and_multi_exit_dispatch_sharing_a_join_execute() {
    // #389 Part 2c: narrowed sibling-ladder check: inside an ordinary outer
    // loop `Outer` (`Outer.merge = J`), one arm of `Outer` runs a ladder
    // exiting to `Target::Block(J)` and `Target::Continue(Outer)`, while the
    // sibling arm runs a multi-exit loop `L1` whose `join` is also `J`.
    let mut words = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_mov_imm(6, 0),         // 2
        s_add_u32_imm(6, 6, 1),  // 3: Outer_H
        s_cmp_eq_imm(0, 0),      // 4
        s_cbranch_scc0(11),      // 5: -> L1_H (17)
        s_cmp_eq_imm(1, 0),      // 6: ladder_b0
        s_cbranch_scc1(4),       // 7: -> L_B (12)
        s_add_u32_imm(5, 5, 10), // 8: L_A
        s_cmp_eq_imm(1, 1),      // 9
        s_cbranch_scc1(16),      // 10: -> J (27)
        s_branch(0),             // 11: -> L_B (12)
        s_add_u32_imm(5, 5, 20), // 12: L_B
        s_cmp_lg_imm(6, 2),      // 13: Outer_latch
        s_cbranch_scc1(-12),     // 14: -> Outer_H (3)
        s_branch(11),            // 15: -> J (27)
        S_ENDPGM,                // 16: pad
        s_add_u32_imm(4, 4, 1),  // 17: L1_H
        s_cmp_eq_imm(1, 0),      // 18
        s_cbranch_scc1(4),       // 19: -> A1 (24)
        s_add_u32_imm(5, 5, 2),  // 20: L1_latch
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-6),      // 22: -> L1_H (17)
        s_branch(3),             // 23: -> J (27)
        s_add_u32_imm(5, 5, 30), // 24: A1
        s_branch(1),             // 25: -> J (27)
        S_ENDPGM,                // 26: pad
        s_add_u32_imm(5, 5, 50), // 27: J (Outer.merge)
    ];
    words.extend(STORE_S5);
    words.push(S_ENDPGM);
    let program = build(&words, false);
    // Structure invariant: verify the left arm forms an acyclic ladder
    // sharing join J with the sibling dispatch.
    assert!(
        !crate::cfg::plan(&program)
            .expect("structured")
            .ladders
            .is_empty()
    );
    let module = emit_split("part2c_sibling_ladder_and_dispatch_shared_join", &program);
    assert_eq!(
        run_cfg_shader(&module, 0, 0),
        Some(90),
        "ladder -> L_B (2 outer iters) -> J"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 1),
        Some(60),
        "ladder -> L_A -> J"
    );
    assert_eq!(
        run_cfg_shader(&module, 0, 2),
        Some(110),
        "ladder -> L_A -> L_B (2 outer iters) -> J"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(80), "L1 -> A1 -> J");
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(54), "L1 latch -> J");
}

#[test]
fn part_2c_adversarial_refusals_keep_exact_names() {
    // 1) Multi-exit loop inside a selection_x arm whose join != Some(merge)
    //    and a successor escapes `region` (is `merge`):
    //    0 -> M / 1; 1 -> LH / B; B -> M; LH -> {M, A}; A -> Z; M -> Z; Z -> End.
    //    Here `merge = M` (for selection at 1), `lp.successors = [M, A]`,
    //    `lp.join = Some(Z) != Some(M)` -> refused as "loop exit dispatch does not nest".
    let words_escape = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: 0
        s_cbranch_scc1(12),      // 3: -> M (16)
        s_cmp_eq_imm(1, 0),      // 4: 1
        s_cbranch_scc1(2),       // 5: -> LH (8)
        s_add_u32_imm(5, 5, 30), // 6: B
        s_branch(8),             // 7: -> M (16)
        s_add_u32_imm(5, 5, 2),  // 8: LH
        s_add_u32_imm(4, 4, 1),  // 9
        s_cmp_eq_imm(0, 1),      // 10
        s_cbranch_scc1(7),       // 11: -> A (19)
        s_cmp_lg_imm(4, 3),      // 12: latch
        s_cbranch_scc1(-6),      // 13: -> LH (8)
        s_branch(1),             // 14: -> M (16)
        S_ENDPGM,                // 15: pad
        s_add_u32_imm(5, 5, 50), // 16: M
        s_branch(3),             // 17: -> Z (21)
        S_ENDPGM,                // 18: pad
        s_add_u32_imm(5, 5, 7),  // 19: A
        s_branch(0),             // 20: -> Z (21)
        s_add_u32_imm(5, 5, 1),  // 21: Z
        S_ENDPGM,                // 22
    ];
    let prog_escape = build(&words_escape, false);
    assert_eq!(
        compute_refusal(&prog_escape, 4),
        "loop exit dispatch does not nest"
    );

    // 2) Multi-exit loop inside a `selection_x` arm whose non-join successor `A`
    //    is also branched to directly from `H_sel` outside the loop:
    //    `0 -> {M, 1}`; `1 -> {LH, A}`; `LH -> {A, M}`; `A -> M`.
    //    (Note: `record_outer_sel`'s mixed-`outer_sel` mismatch in `cfg.rs` is an
    //    internal defensive invariant unreachable in a reducible CFG without
    //    hitting `"selection merge is shared"`.)
    let words_shared_arm_succ = vec![
        s_mov_imm(5, 0),         // 0
        s_mov_imm(4, 0),         // 1
        s_cmp_eq_imm(0, 0),      // 2: 0
        s_cbranch_scc1(10),      // 3: -> M (14)
        s_cmp_eq_imm(1, 0),      // 4: 1 (H_sel)
        s_cbranch_scc1(6),       // 5: -> A (12)
        s_add_u32_imm(4, 4, 1),  // 6: LH
        s_cmp_eq_imm(0, 1),      // 7
        s_cbranch_scc1(3),       // 8: -> A (12)
        s_cmp_lg_imm(4, 3),      // 9: latch
        s_cbranch_scc1(-5),      // 10: -> LH (6)
        s_branch(2),             // 11: -> M (14)
        s_add_u32_imm(5, 5, 7),  // 12: A
        s_branch(0),             // 13: -> M (14)
        s_add_u32_imm(5, 5, 50), // 14: M
        S_ENDPGM,                // 15
    ];
    let prog_shared_arm_succ = build(&words_shared_arm_succ, false);
    assert_eq!(
        compute_refusal(&prog_shared_arm_succ, 4),
        "loop exit successor is shared"
    );
}

#[test]
fn non_live_carried_vgpr_defined_in_ladder_step_executes_and_validates() {
    // Regression (#389 round-3): in a multi-exit loop `L` with a Part 2b
    // ladder, step `B1` writes `v0` (`v_b1`), and `J` (variant 1) or `S0`
    // (variant 2) later overwrites `v0` without `keeps_old`. `cfg::plan` puts
    // `v_b1` into `merge.carried`, while `live_values` excludes it from `live`.
    // `multi_merge_block` must skip non-live carried values instead of naming
    // `%B1`'s unlifted value in `OpPhi` at `%h_last`.
    let j_overwrite = vec![
        s_mov_imm(4, 0),         // 0: entry
        s_mov_imm(5, 0),         // 1
        0x7E00_0280,             // 2: v_mov_b32 v0, 0
        s_cmp_eq_imm(0, 0),      // 3: H_L
        s_cbranch_scc1(10),      // 4: -> S1 (15)
        s_cmp_eq_imm(1, 0),      // 5: b0 (ladder entry)
        s_cbranch_scc1(4),       // 6: -> B2 (11)
        0x7E00_028A,             // 7: B1: v_mov_b32 v0, 10
        s_add_u32_imm(5, 5, 1),  // 8: s5 += 1
        s_cmp_eq_imm(1, 1),      // 9
        s_cbranch_scc1(6),       // 10: -> S0 (17)
        s_add_u32_imm(5, 5, 2),  // 11: B2: s5 += 2
        s_add_u32_imm(4, 4, 1),  // 12: s4 += 1
        s_cmp_lg_imm(4, 2),      // 13
        s_cbranch_scc1(-12),     // 14: -> H_L (3)
        s_add_u32_imm(5, 5, 20), // 15: S1
        s_branch(2),             // 16: -> J (19)
        s_add_u32_imm(5, 5, 10), // 17: S0
        s_branch(0),             // 18: -> J (19)
        0x7E00_0205,             // 19: J: v_mov_b32 v0, s5 (overwrites v0)
        0x7E02_0280,             // 20: v_mov_b32 v1, 0
        0xDC70_8000,             // 21: global_store_dword v1, v0, s[2:3]
        0x0002_0001,             // 22
        S_ENDPGM,                // 23
    ];
    let prog_j = build(&j_overwrite, false);
    let mod_j = emit_split("part2b_non_live_carried_j_overwrite", &prog_j);
    assert_eq!(run_cfg_shader(&mod_j, 0, 0), Some(20), "H_L -> S1");
    assert_eq!(run_cfg_shader(&mod_j, 1, 1), Some(11), "B1 -> S0");
    assert_eq!(
        run_cfg_shader(&mod_j, 1, 0),
        Some(24),
        "b0 -> B2 (2 iters) -> S1"
    );
    assert_eq!(
        run_cfg_shader(&mod_j, 1, 2),
        Some(26),
        "B1 -> B2 (2 iters) -> S1"
    );

    let s0_overwrite = vec![
        s_mov_imm(4, 0),        // 0: entry
        s_mov_imm(5, 0),        // 1
        0x7E00_0285,            // 2: v_mov_b32 v0, 5
        s_cmp_eq_imm(0, 0),     // 3: H_L
        s_cbranch_scc1(8),      // 4: -> S1 (13)
        s_cmp_eq_imm(1, 0),     // 5: b0 (ladder entry)
        s_cbranch_scc1(3),      // 6: -> B2 (10)
        0x7E00_028A,            // 7: B1: v_mov_b32 v0, 10
        s_cmp_eq_imm(1, 1),     // 8
        s_cbranch_scc1(5),      // 9: -> S0 (15)
        s_add_u32_imm(4, 4, 1), // 10: B2: s4 += 1
        s_cmp_lg_imm(4, 2),     // 11
        s_cbranch_scc1(-10),    // 12: -> H_L (3)
        0x7E00_02A8,            // 13: S1: v_mov_b32 v0, 40
        s_branch(2),            // 14: -> J (17)
        0x7E00_029E,            // 15: S0: v_mov_b32 v0, 30 (overwrites v0)
        s_branch(0),            // 16: -> J (17)
        0x7E02_0280,            // 17: J: v_mov_b32 v1, 0
        0xDC70_8000,            // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 19
        S_ENDPGM,               // 20
    ];
    let prog_s0 = build(&s0_overwrite, false);
    let mod_s0 = emit_split("part2b_non_live_carried_s0_overwrite", &prog_s0);
    assert_eq!(run_cfg_shader(&mod_s0, 0, 0), Some(40), "H_L -> S1");
    assert_eq!(run_cfg_shader(&mod_s0, 1, 1), Some(30), "B1 -> S0");
    assert_eq!(
        run_cfg_shader(&mod_s0, 1, 0),
        Some(40),
        "b0 -> B2 (2 iters) -> S1"
    );
    assert_eq!(
        run_cfg_shader(&mod_s0, 1, 2),
        Some(40),
        "B1 -> B2 (2 iters) -> S1"
    );
}

#[test]
fn a_selection_whose_arm_ladder_contains_an_ordinary_loop_executes() {
    // Mirrors `cfg.rs`: `B4` gets a synthetic `selection_x` merge in front
    // of `M`; its arm enters a ladder at `R` wholly inside `selection_region`
    // that steps through an ordinary loop (`L_ord`, merge `M_ord`) and exits
    // to `M2` in `selection_region`.
    let mut words = vec![
        s_mov_imm(5, 0),          //  0
        s_mov_imm(4, 0),          //  1
        s_mov_imm(6, 0),          //  2
        s_cmp_eq_imm(0, 0),       //  3: entry
        s_cbranch_scc1(8),        //  4: -> M (13)
        s_cmp_eq_imm(1, 0),       //  5: LH_multi
        s_cbranch_scc1(12),       //  6: -> arm (19)
        s_add_u32_imm(5, 5, 2),   //  7: body
        s_add_u32_imm(4, 4, 1),   //  8
        s_cmp_lg_imm(4, 3),       //  9
        s_cbranch_scc1(-6),       // 10: -> LH_multi (5)
        s_cmp_eq_imm(4, 3),       // 11: B4 (selection_x)
        s_cbranch_scc1(8),        // 12: -> R (21)
        s_add_u32_imm(5, 5, 50),  // 13: M
    ];
    words.extend(STORE_S5); // 14..17
    words.extend([
        S_ENDPGM,                 // 18
        s_add_u32_imm(5, 5, 7),   // 19: arm
        s_branch(-10),            // 20: -> B4 (11)
        s_cmp_eq_imm(0, 1),       // 21: R (ladder entry)
        s_cbranch_scc1(9),        // 22: -> M2 (32)
        s_add_u32_imm(5, 5, 11),  // 23: F
        s_cmp_eq_imm(1, 1),       // 24
        s_cbranch_scc0(6),        // 25: -> M2 (32)
        s_add_u32_imm(5, 5, 3),   // 26: L_ord
        s_add_u32_imm(6, 6, 1),   // 27
        s_cmp_lg_imm(6, 2),       // 28
        s_cbranch_scc1(-4),       // 29: -> L_ord (26)
        s_add_u32_imm(5, 5, 4),   // 30: M_ord
        s_branch(0),              // 31: -> M2 (32)
        s_add_u32_imm(5, 5, 20),  // 32: M2
        s_branch(-21),            // 33: -> M (13)
    ]);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.ladders
            .iter()
            .any(|l| l.steps.iter().any(|s| matches!(s, crate::cfg::LadderStep::Loop(_)))),
        "arm ladder steps through ordinary loop: {:?}",
        plan.ladders
    );
    let module = emit_split("selection_arm_ladder_with_ordinary_loop", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(57), "arm -> B4 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 2), Some(76), "R -> M2 -> M");
    assert_eq!(run_cfg_shader(&module, 2, 2), Some(87), "R -> F -> M2 -> M");
    assert_eq!(
        run_cfg_shader(&module, 2, 1),
        Some(97),
        "R -> F -> L_ord -> M_ord -> M2 -> M"
    );
}

#[test]
fn a_selection_whose_arm_ordinary_loop_contains_a_ladder_executes() {
    // Variant A: ordinary (non-synthetic) loop inside `selection_region`
    // containing a 2-exit ladder exiting to `Continue` and `Block(lp.merge)`.
    let mut words_two_exit = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: entry
        s_cbranch_scc1(8),       //  4: -> M (13)
        s_cmp_eq_imm(1, 0),      //  5: LH_multi
        s_cbranch_scc1(12),      //  6: -> arm (19)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_add_u32_imm(4, 4, 1),  //  8
        s_cmp_lg_imm(4, 3),      //  9
        s_cbranch_scc1(-6),      // 10: -> LH_multi (5)
        s_cmp_eq_imm(4, 3),      // 11: B4 (selection_x)
        s_cbranch_scc1(8),       // 12: -> L_ord (21)
        s_add_u32_imm(5, 5, 50), // 13: M
    ];
    words_two_exit.extend(STORE_S5); // 14..17
    words_two_exit.extend([
        S_ENDPGM,                 // 18
        s_add_u32_imm(5, 5, 7),   // 19: arm
        s_branch(-10),            // 20: -> B4 (11)
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header
        s_cmp_eq_imm(0, 1),       // 22: scc = (s0 == 1)
        s_cbranch_scc1(1),        // 23: -> Step1 (25)
        s_branch(5),              // 24: -> Step2 (30)
        s_add_u32_imm(5, 5, 10),  // 25: Step1
        s_cmp_eq_imm(1, 1),       // 26
        s_cbranch_scc1(1),        // 27: -> B_body (29)
        s_branch(1),              // 28: -> Step2 (30)
        s_add_u32_imm(5, 5, 3),   // 29: B_body -> fallthrough Step2? No: branch Latch (33)!
    ]);
    // Adjust 29 so B_body branches to Latch (34), Step2 at 31..33, Latch at 34..36, M_ord at 37:
    words_two_exit.truncate(21);
    words_two_exit.extend([
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header (always jumps to b0)
        s_cmp_eq_imm(0, 1),       // 22: b0 (Wait: make 21 jump to 22 so header isn't split!)
    ]);
    words_two_exit.truncate(21);
    words_two_exit.extend([
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header
        s_branch(0),              // 22: -> b0 (23)
        s_cmp_eq_imm(0, 1),       // 23: b0
        s_cbranch_scc1(1),        // 24: -> Step1 (26)
        s_branch(6),              // 25: -> Step2 (32)
        s_add_u32_imm(5, 5, 10),  // 26: Step1
        s_cmp_eq_imm(1, 1),       // 27
        s_cbranch_scc1(1),        // 28: -> B_body (30)
        s_branch(2),              // 29: -> Step2 (32)
        s_add_u32_imm(5, 5, 3),   // 30: B_body
        s_branch(3),              // 31: -> Latch (35)
        s_add_u32_imm(5, 5, 20),  // 32: Step2
        s_cmp_eq_imm(6, 1),       // 33: on iter 1 -> Latch, else -> M_ord
        s_cbranch_scc0(4),        // 34: -> M_ord (39)
        s_add_u32_imm(5, 5, 1),   // 35: Latch
        s_cmp_eq_imm(6, 2),       // 36
        s_cbranch_scc1(1),        // 37: -> M_ord (39)
        s_branch(-18),            // 38: -> L_ord (21)
        s_add_u32_imm(5, 5, 40),  // 39: M_ord
        s_branch(-28),            // 40: -> M (13)
    ]);
    // Fix offsets at 37 (`37+1-17=21`) and 40 (`40+1-28=13`) — exact!
    let prog_two = build(&words_two_exit, false);
    let plan_two = crate::cfg::plan(&prog_two).expect("structured");
    assert!(
        plan_two.ladders.iter().any(|l| {
            l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Continue(_)))
                && l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Block(_)))
        }),
        "2-exit ladder inside ordinary arm loop: {:?}",
        plan_two.ladders
    );
    let mod_two = emit_split("selection_arm_ordinary_loop_two_exit_ladder", &prog_two);
    assert_eq!(run_cfg_shader(&mod_two, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&mod_two, 1, 0), Some(57), "arm -> M");
    assert_eq!(
        run_cfg_shader(&mod_two, 1, 1),
        Some(124),
        "L_ord (Step1->B_body->Latch, then Step1->B_body->Latch->M_ord): 6 + (10+3+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_two, 1, 2),
        Some(157),
        "L_ord (Step1->Step2->Latch, then Step1->Step2->M_ord): 6 + (10+20+1) + (10+20) + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_two, 2, 1),
        Some(137),
        "L_ord (Step2->Latch, then Step2->M_ord): 6 + (20+1) + 20 + 40 + 50"
    );

    // Variant B: ordinary loop inside `selection_region` containing a 1-exit
    // ladder exiting to `Target::Block(B_in_body)` in `lp.body`.
    let mut words_body = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: entry
        s_cbranch_scc1(8),       //  4: -> M (13)
        s_cmp_eq_imm(1, 0),      //  5: LH_multi
        s_cbranch_scc1(12),      //  6: -> arm (19)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_add_u32_imm(4, 4, 1),  //  8
        s_cmp_lg_imm(4, 3),      //  9
        s_cbranch_scc1(-6),      // 10: -> LH_multi (5)
        s_cmp_eq_imm(4, 3),      // 11: B4 (selection_x)
        s_cbranch_scc1(8),       // 12: -> L_ord (21)
        s_add_u32_imm(5, 5, 50), // 13: M
    ];
    words_body.extend(STORE_S5); // 14..17
    words_body.extend([
        S_ENDPGM,                 // 18
        s_add_u32_imm(5, 5, 7),   // 19: arm
        s_branch(-10),            // 20: -> B4 (11)
        s_add_u32_imm(6, 6, 1),   // 21: L_ord header
        s_branch(0),              // 22: -> b0 (23)
        s_cmp_eq_imm(0, 1),       // 23: b0
        s_cbranch_scc1(1),        // 24: -> Step1 (26)
        s_branch(6),              // 25: -> B_in_body (32)
        s_add_u32_imm(5, 5, 10),  // 26: Step1
        s_cmp_eq_imm(1, 1),       // 27
        s_cbranch_scc1(1),        // 28: -> T1 (30)
        s_branch(3),              // 29: -> B_in_body (32)? Wait: 29+1+2 = 32! Let's check!
        s_add_u32_imm(5, 5, 3),   // 30: T1
        s_branch(0),              // 31: -> B_in_body (32)
        s_add_u32_imm(5, 5, 4),   // 32: B_in_body (lp.body exit of ladder)
        s_cmp_lg_imm(6, 2),       // 33: latch
        s_cbranch_scc1(-14),      // 34: -> L_ord (21)? 34+1-14 = 21!
        s_add_u32_imm(5, 5, 40),  // 35: M_ord
        s_branch(-24),            // 36: -> M (13): 36+1-24 = 13!
    ]);
    words_body[29] = s_branch(2); // 29 + 1 + 2 = 32 (B_in_body)
    let prog_body = build(&words_body, false);
    let mod_body = emit_split("selection_arm_ordinary_loop_body_ladder", &prog_body);
    assert_eq!(run_cfg_shader(&mod_body, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&mod_body, 1, 0), Some(57), "arm -> M");
    assert_eq!(
        run_cfg_shader(&mod_body, 2, 1),
        Some(104),
        "b0 -> B_in_body (2 iters): 6 + 4*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_body, 1, 2),
        Some(124),
        "b0 -> Step1 -> B_in_body (2 iters): 6 + 14*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_body, 1, 1),
        Some(130),
        "b0 -> Step1 -> T1 -> B_in_body (2 iters): 6 + 17*2 + 40 + 50"
    );
}

#[test]
fn a_selection_with_multi_exit_b1_loop_and_part2b_ladder_executes() {
    // #389 Part 2c multi-exit B1 loop inside `selection_region` (`join == Some(after)`)
    // containing a #389 Part 2b ladder exiting to `Target::Merge(lp.merge)` (`S0`/`S1`).
    let mut words = vec![
        s_mov_imm(5, 0),          //  0: entry
        s_mov_imm(4, 0),          //  1
        s_mov_imm(8, 5),          //  2
        s_cmp_eq_imm(0, 0),       //  3
        s_cbranch_scc1(21),       //  4: -> M (26)
        s_cmp_eq_imm(0, 1),       //  5: H (selection_x)
        s_cbranch_scc1(19),       //  6: -> ArmB (25)? Wait: 6+1+18 = 25! Wait: let's place ArmB after M!
    ];
    words.truncate(5);
    words.extend([
        s_cmp_eq_imm(0, 1),       //  5: H (selection_x)
        s_cbranch_scc1(24),       //  6: -> ArmB (31)
        s_add_u32_imm(4, 4, 1),   //  7: LH (multi-exit B1 loop)
        s_cmp_eq_imm(0, 2),       //  8
        s_cbranch_scc1(14),       //  9: -> S1 (24)
        s_cmp_eq_imm(1, 0),       // 10: b0 (Part 2b ladder entry)
        s_cbranch_scc1(1),        // 11: -> step_A (13)
        s_branch(4),              // 12: -> step_B (17)
        s_add_u32_imm(5, 5, 10),  // 13: step_A
        s_cmp_eq_imm(0, 3),       // 14
        s_cbranch_scc1(7),        // 15: -> S0 (23)
        s_branch(0),              // 16: -> step_B (17)
        s_add_u32_imm(8, 4, 20),  // 17: step_B
        s_cmp_eq_imm(1, 1),       // 18
        s_cbranch_scc1(5),        // 19: -> S1 (25)? Wait: S1 at 24 -> adjust!
        s_add_u32_imm(5, 5, 1),   // 20: Latch
        s_cmp_lg_imm(4, 2),       // 21
        s_cbranch_scc1(-16),      // 22: -> LH (7)
        s_branch(1),              // 23: -> S1 (25)
        s_add_u32_imm(5, 5, 50),  // 24: S0 (Wait: 15->24 is +8, 23->26 is +2)
    ]);
    // Re-check exact indices for S0 (24), S1 (26), M (28), ArmB (34):
    words.truncate(5);
    words.extend([
        s_cmp_eq_imm(0, 1),       //  5: H (selection_x)
        s_cbranch_scc1(28),       //  6: -> ArmB (35)
        s_add_u32_imm(4, 4, 1),   //  7: LH
        s_cmp_eq_imm(0, 2),       //  8
        s_cbranch_scc1(16),       //  9: -> S1 (26)
        s_cmp_lg_imm(1, 2),       // 10: b0
        s_cbranch_scc1(1),        // 11: -> step_A (13)
        s_branch(4),              // 12: -> step_B (17)
        s_add_u32_imm(5, 5, 10),  // 13: step_A
        s_cmp_eq_imm(0, 3),       // 14
        s_cbranch_scc1(8),        // 15: -> S0 (24)
        s_branch(0),              // 16: -> step_B (17)
        s_add_u32_imm(8, 4, 20),  // 17: step_B
        s_cmp_lg_imm(1, 0),       // 18
        s_cbranch_scc1(6),        // 19: -> S1 (26)
        s_add_u32_imm(5, 5, 1),   // 20: Latch
        s_cmp_eq_imm(4, 2),       // 21
        s_cbranch_scc1(3),        // 22: -> S1 (26)
        s_branch(-17),            // 23: -> LH (7)
        s_add_u32_imm(5, 5, 50),  // 24: S0
        s_branch(2),              // 25: -> M (28): 25+1+2 = 28
        0x8005_0805,              // 26: S1: s_add_u32 s5, s5, s8
        s_branch(0),              // 27: -> M (28): 27+1+0 = 28
        s_add_u32_imm(5, 5, 30),  // 28: M
    ]);
    words[4] = s_cbranch_scc1(23); // 4+1+23 = 28 (M)
    words.extend(STORE_S5); // 29..32
    words.extend([
        S_ENDPGM,                // 33
        s_add_u32_imm(5, 5, 7),  // 34: ArmB
        s_branch(-8),            // 35: -> M (28)? Wait: ArmB is at 34! 34+1-8 = 27!
    ]);
    words[6] = s_cbranch_scc1(27); // 6+1+27 = 34 (ArmB)
    words[35] = s_branch(-8); // 35+1-8 = 28 (M)!
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(
        plan.merges.iter().any(|m| m.selection_x),
        "H gets selection_x: {:?}",
        plan.merges
    );
    assert!(
        plan.merges.iter().any(|m| m.dispatch_x),
        "LH gets dispatch_x: {:?}",
        plan.merges
    );
    assert!(
        plan.ladders
            .iter()
            .any(|l| l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Merge(_)))),
        "Part 2b ladder exits to Target::Merge: {:?}",
        plan.ladders
    );
    let module = emit_split("selection_b1_multi_exit_with_part2b_ladder", &program);
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(30), "0 -> M");
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(37), "ArmB -> M");
    assert_eq!(run_cfg_shader(&module, 2, 0), Some(35), "LH -> S1 -> M");
    assert_eq!(
        run_cfg_shader(&module, 3, 0),
        Some(90),
        "step_A -> S0 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 1),
        Some(61),
        "step_A -> step_B -> S1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 2),
        Some(51),
        "b0 -> step_B -> S1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&module, 4, 0),
        Some(74),
        "b0 -> step_A -> step_B -> Latch (2 iters) -> S1 -> M"
    );
}

#[test]
fn a_to_return_selection_with_arm_ladders_executes() {
    // Part A: direct arm ladder inside a `to_return` `selection_x` exiting
    // to an `Exit::End` block `M2` in `from_blocks`.
    // 0 -> {B_branch, P}; B_branch -> {SharedEnd, LH}; LH -> SharedEnd;
    // P -> {M2, F}; F -> {T1, T2}; T1, T2 -> M2.
    let mut words_to_end = vec![
        s_mov_imm(5, 0),         //  0: entry (to_return selection_x)
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 2),      //  2
        s_cbranch_scc1(13),      //  3: -> P (17)
        s_cmp_eq_imm(0, 0),      //  4: B_branch
        s_cbranch_scc1(6),       //  5: -> SharedEnd (11)? Wait: 5+1+5 = 11!
        s_add_u32_imm(5, 5, 2),  //  6: LH
        s_add_u32_imm(4, 4, 1),  //  7
        s_cmp_eq_imm(4, 3),      //  8
        s_cbranch_scc1(1),       //  9: -> SharedEnd (11)
        s_branch(-5),            // 10: -> LH (6)
        s_add_u32_imm(5, 5, 50), // 11: SharedEnd
    ];
    words_to_end[5] = s_cbranch_scc1(5); // 5+1+5 = 11 (SharedEnd)
    words_to_end.extend(STORE_S5); // 12..15
    words_to_end.extend([
        S_ENDPGM,                // 16
        s_cmp_eq_imm(1, 0),      // 17: P (ladder entry)
        s_cbranch_scc1(4),       // 18: -> M2 (23)
        s_cmp_eq_imm(1, 1),      // 19: F
        s_cbranch_scc1(8),       // 20: -> T1 (29)
        s_add_u32_imm(5, 5, 30), // 21: T2
        s_branch(0),             // 22: -> M2 (23)
        s_add_u32_imm(5, 5, 25), // 23: M2 (Exit::End in from_blocks)
    ]);
    words_to_end.extend(STORE_S5); // 24..27
    words_to_end.extend([
        S_ENDPGM,                // 28
        s_add_u32_imm(5, 5, 10), // 29: T1
        s_branch(-8),            // 30: -> M2 (23)
    ]);
    let prog_end = build(&words_to_end, false);
    let plan_end = crate::cfg::plan(&prog_end).expect("structured");
    assert!(
        plan_end.merges.iter().any(|m| m.selection_x && m.to_return),
        "entry gets to_return selection_x: {:?}",
        plan_end.merges
    );
    let mod_end = emit_split("to_return_selection_arm_ladder_to_end", &prog_end);
    assert_eq!(run_cfg_shader(&mod_end, 0, 0), Some(50), "0 -> SharedEnd");
    assert_eq!(run_cfg_shader(&mod_end, 1, 0), Some(56), "LH -> SharedEnd");
    assert_eq!(run_cfg_shader(&mod_end, 2, 0), Some(25), "P -> M2");
    assert_eq!(run_cfg_shader(&mod_end, 2, 1), Some(35), "P -> F -> T1 -> M2");
    assert_eq!(run_cfg_shader(&mod_end, 2, 2), Some(55), "P -> F -> T2 -> M2");

    // Part B: arm ladder inside a `to_return` `selection_x`'s multi-exit
    // loop dispatch arm (`join == None`), where no `from_blocks` lies in
    // the ladder or its exit `M2`.
    // 0 -> {B_branch, LH_multi}; B_branch -> {SharedEnd, LH_shared};
    // LH_shared -> SharedEnd; LH_multi -> {S0, S1 (End)}; S0 -> P;
    // P -> {M2, F}; F -> {T1, T2}; T1, T2 -> M2 (End).
    let mut words_dispatch_arm = vec![
        s_mov_imm(5, 0),         //  0: entry (to_return selection_x)
        s_mov_imm(4, 0),         //  1
        0xBF0A_8200,             //  2: s_cmp_lt_u32 s0, 2
        s_cbranch_scc0(13),      //  3: -> LH_multi (17) when s0 >= 2
        s_cmp_eq_imm(0, 0),      //  4: B_branch
        s_cbranch_scc1(5),       //  5: -> SharedEnd (11)
        s_add_u32_imm(5, 5, 2),  //  6: LH_shared
        s_add_u32_imm(4, 4, 1),  //  7
        s_cmp_eq_imm(4, 3),      //  8
        s_cbranch_scc1(1),       //  9: -> SharedEnd (11)
        s_branch(-5),            // 10: -> LH_shared (6)
        s_add_u32_imm(5, 5, 50), // 11: SharedEnd
    ];
    words_dispatch_arm.extend(STORE_S5); // 12..15
    words_dispatch_arm.extend([
        S_ENDPGM,                // 16
        s_add_u32_imm(4, 4, 1),  // 17: LH_multi
        s_cmp_eq_imm(0, 2),      // 18
        s_cbranch_scc1(4),       // 19: -> S1 (24)
        s_cmp_lg_imm(4, 2),      // 20
        s_cbranch_scc1(-5),      // 21: -> LH_multi (17)
        s_add_u32_imm(5, 5, 5),  // 22: S0
        s_branch(6),             // 23: -> P (30)
        s_add_u32_imm(5, 5, 7),  // 24: S1 (Exit::End)
    ]);
    words_dispatch_arm.extend(STORE_S5); // 25..28
    words_dispatch_arm.extend([
        S_ENDPGM,                // 29
        s_cmp_eq_imm(1, 0),      // 30: P (ladder in S0 dispatch arm)
        s_cbranch_scc1(4),       // 31: -> M2 (36)
        s_cmp_eq_imm(1, 1),      // 32: F
        s_cbranch_scc1(8),       // 33: -> T1 (42)
        s_add_u32_imm(5, 5, 30), // 34: T2
        s_branch(0),             // 35: -> M2 (36)
        s_add_u32_imm(5, 5, 25), // 36: M2 (Exit::End)
    ]);
    words_dispatch_arm.extend(STORE_S5); // 37..40
    words_dispatch_arm.extend([
        S_ENDPGM,                // 41
        s_add_u32_imm(5, 5, 10), // 42: T1
        s_branch(-8),            // 43: -> M2 (36)
    ]);
    let prog_dispatch = build(&words_dispatch_arm, false);
    let plan_dispatch = crate::cfg::plan(&prog_dispatch).expect("structured");
    assert!(
        plan_dispatch
            .merges
            .iter()
            .any(|m| m.selection_x && m.to_return),
        "entry gets to_return selection_x: {:?}",
        plan_dispatch.merges
    );
    let mod_dispatch = emit_split("to_return_selection_dispatch_arm_ladder", &prog_dispatch);
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 0, 0),
        Some(50),
        "0 -> SharedEnd"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 1, 0),
        Some(56),
        "B_branch -> LH_shared -> SharedEnd"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 2, 1),
        Some(7),
        "LH_multi -> S1"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 3, 0),
        Some(30),
        "LH_multi -> S0 -> P -> M2"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 3, 1),
        Some(40),
        "LH_multi -> S0 -> P -> F -> T1 -> M2"
    );
    assert_eq!(
        run_cfg_shader(&mod_dispatch, 3, 2),
        Some(60),
        "LH_multi -> S0 -> P -> F -> T2 -> M2"
    );
}

#[test]
fn nested_chained_selection_x_and_ladder_loop_selection_x_arm_ladders_execute() {
    // 5a: Nested #375 chained `selection_x` (`H_outer`, `H_inner`) sharing `M`,
    // with an arm ladder inside `H_inner`'s `selection_region`.
    let mut words_chained = vec![
        s_mov_imm(5, 0),         //  0: entry
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2
        s_cbranch_scc1(19),      //  3: -> M (23)
        s_cmp_eq_imm(0, 1),      //  4: H_outer
        s_cbranch_scc1(24),      //  5: -> Arm1 (30)
        s_cmp_eq_imm(0, 2),      //  6: H_inner
        s_cbranch_scc0(6),       //  7: -> P (14)
        s_add_u32_imm(5, 5, 2),  //  8: LH_b1
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 3),      // 10
        s_cbranch_scc1(-4),      // 11: -> LH_b1 (8)
        s_branch(10),            // 12: -> M (23)
        s_branch(0),             // 13: (unused? remove by adjusting offsets!)
    ];
    words_chained.truncate(12);
    words_chained.extend([
        s_branch(9),             // 12: -> M (22)
        s_cmp_eq_imm(1, 0),      // 13: P (ladder entry)
        s_cbranch_scc1(5),       // 14: -> M2 (20)
        s_cmp_eq_imm(1, 1),      // 15: F
        s_cbranch_scc1(14),      // 16: -> T1 (31)
        s_add_u32_imm(5, 5, 30), // 17: T2
        s_branch(1),             // 18: -> M2 (20)
        s_branch(0),             // 19: -> M2 (20)? Let's avoid dead padding!
    ]);
    words_chained.truncate(18);
    words_chained.extend([
        s_branch(0),             // 18: -> M2 (19)
        s_add_u32_imm(5, 5, 20), // 19: M2
        s_branch(0),             // 20: -> M (21)
        s_add_u32_imm(5, 5, 50), // 21: M
    ]);
    words_chained[3] = s_cbranch_scc1(17); // 3+1+17 = 21 (M)
    words_chained[5] = s_cbranch_scc1(21); // 5+1+21 = 27 (Arm1)
    words_chained[7] = s_cbranch_scc0(5);  // 7+1+5 = 13 (P)
    words_chained[12] = s_branch(8);       // 12+1+8 = 21 (M)
    words_chained[14] = s_cbranch_scc1(4); // 14+1+4 = 19 (M2)
    words_chained[16] = s_cbranch_scc1(12); // 16+1+12 = 29 (T1)
    words_chained.extend(STORE_S5); // 22..25
    words_chained.extend([
        S_ENDPGM,                // 26
        s_add_u32_imm(5, 5, 7),  // 27: Arm1
        s_branch(-7),            // 28: -> M (21): 28+1-8 = 21!
        s_add_u32_imm(5, 5, 10), // 29: T1
        s_branch(-11),           // 30: -> M2 (19): 30+1-12 = 19!
    ]);
    words_chained[28] = s_branch(-8);
    words_chained[30] = s_branch(-12);
    let prog_chained = build(&words_chained, false);
    let mod_chained = emit_split("nested_chained_selection_x_arm_ladder", &prog_chained);
    assert_eq!(run_cfg_shader(&mod_chained, 0, 0), Some(50), "0 -> M");
    assert_eq!(run_cfg_shader(&mod_chained, 1, 0), Some(57), "Arm1 -> M");
    assert_eq!(run_cfg_shader(&mod_chained, 2, 0), Some(56), "LH_b1 -> M");
    assert_eq!(run_cfg_shader(&mod_chained, 3, 0), Some(70), "P -> M2 -> M");
    assert_eq!(
        run_cfg_shader(&mod_chained, 3, 1),
        Some(80),
        "P -> F -> T1 -> M2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_chained, 3, 2),
        Some(100),
        "P -> F -> T2 -> M2 -> M"
    );

    // 5b: #370 `selection_x` with an arm ladder nested inside an outer
    // `LadderStep::Loop(0)`.
    let mut words_in_loop = vec![
        s_mov_imm(5, 0),         //  0: entry (outer ladder)
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2
        s_cbranch_scc1(18),      //  3: -> End (22)
        s_cmp_eq_imm(1, 0),      //  4: B_step
        s_cbranch_scc1(16),      //  5: -> End (22)
        s_cmp_eq_imm(1, 1),      //  6: Loop(0) header
        s_cbranch_scc1(9),       //  7: -> M_in (17)
        s_cmp_eq_imm(0, 1),      //  8: H_sel (selection_x after=M_in)
        s_cbranch_scc1(18),      //  9: -> Arm7 (28)
        s_cmp_eq_imm(1, 2),      // 10: P (inner arm ladder)
        s_cbranch_scc1(4),       // 11: -> M2 (16)
        s_cmp_eq_imm(0, 2),      // 12: F
        s_cbranch_scc1(16),      // 13: -> T1 (30)
        s_add_u32_imm(5, 5, 30), // 14: T2
        s_branch(0),             // 15: -> M2 (16)
        s_add_u32_imm(5, 5, 20), // 16: M2
        s_add_u32_imm(5, 5, 1),  // 17: M_in
        s_add_u32_imm(4, 4, 1),  // 18: Latch
        s_cmp_lg_imm(4, 2),      // 19
        s_cbranch_scc1(-15),     // 20: -> Loop(0) (6)
        s_add_u32_imm(5, 5, 40), // 21: Loop(0) merge
        s_add_u32_imm(5, 5, 50), // 22: End
    ];
    words_in_loop.extend(STORE_S5); // 23..26
    words_in_loop.extend([
        S_ENDPGM,                // 27
        s_add_u32_imm(5, 5, 7),  // 28: Arm7
        s_branch(-13),           // 29: -> M_in (17)
        s_add_u32_imm(5, 5, 10), // 30: T1
        s_branch(-16),           // 31: -> M2 (16)
    ]);
    let prog_in_loop = build(&words_in_loop, false);
    let plan_in_loop = crate::cfg::plan(&prog_in_loop).expect("structured");
    assert!(
        plan_in_loop
            .ladders
            .iter()
            .any(|l| l.steps.iter().any(|s| matches!(s, crate::cfg::LadderStep::Loop(_)))),
        "outer ladder has LadderStep::Loop: {:?}",
        plan_in_loop.ladders
    );
    assert!(
        plan_in_loop.ladders.len() >= 2,
        "both outer and inner arm ladders planned: {:?}",
        plan_in_loop.ladders
    );
    let mod_in_loop = emit_split("selection_x_arm_ladder_in_ladder_step_loop", &prog_in_loop);
    assert_eq!(run_cfg_shader(&mod_in_loop, 0, 0), Some(50), "0 -> End");
    assert_eq!(run_cfg_shader(&mod_in_loop, 1, 0), Some(50), "B_step -> End");
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 1, 1),
        Some(92),
        "Loop -> M_in (2 iters): 2*1 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 1, 2),
        Some(106),
        "Loop -> H_sel -> Arm7 -> M_in (2 iters): (7+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 2, 2),
        Some(132),
        "Loop -> H_sel -> P -> M2 -> M_in (2 iters): (20+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 2, 3),
        Some(152),
        "Loop -> H_sel -> P -> F -> T1 -> M2 -> M_in (2 iters): (10+20+1)*2 + 40 + 50"
    );
    assert_eq!(
        run_cfg_shader(&mod_in_loop, 3, 3),
        Some(192),
        "Loop -> H_sel -> P -> F -> T2 -> M2 -> M_in (2 iters): (30+20+1)*2 + 40 + 50"
    );
}

#[test]
fn s1_non_dominated_ladder_and_inside_selection_x_execute() {
    // S1a: 0 -> {M, LH}; LH (multi-exit) -> P; P -> {S, H}; H -> {S, A};
    // S, A -> M with distinct s5 phis at M from 0, S, and A.
    let mut words_s1a = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry
        s_cbranch_scc1(18),      //  3: -> B0_M (22)
        s_add_u32_imm(4, 4, 1),  //  4: LH
        s_cmp_eq_imm(1, 0),      //  5
        s_cbranch_scc1(5),       //  6: -> E1 (12)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_cmp_lg_imm(4, 2),      //  8
        s_cbranch_scc1(-6),      //  9: -> LH (4)
        s_add_u32_imm(5, 5, 1),  // 10: E2
        s_branch(2),             // 11: -> P (14)
        s_add_u32_imm(5, 5, 5),  // 12: E1
        s_branch(0),             // 13: -> P (14)
        s_cmp_eq_imm(0, 1),      // 14: P (non-dominated 1-exit ladder entry)
        s_cbranch_scc1(4),       // 15: -> S (20)
        s_cmp_eq_imm(1, 1),      // 16: H
        s_cbranch_scc1(2),       // 17: -> S (20)
        s_add_u32_imm(5, 5, 30), // 18: A
        s_branch(4),             // 19: -> M (24)
        s_add_u32_imm(5, 5, 10), // 20: S
        s_branch(2),             // 21: -> M (24)
        s_mov_imm(5, 64),        // 22: B0_M
        s_branch(0),             // 23: -> M (24)
        s_add_u32_imm(5, 5, 50), // 24: M
    ];
    words_s1a.extend(STORE_S5);
    words_s1a.push(S_ENDPGM);
    let prog_s1a = build(&words_s1a, false);
    let plan_s1a = crate::cfg::plan(&prog_s1a).expect("S1a must plan");
    assert_eq!(plan_s1a.ladders.len(), 1);
    let mod_s1a = emit_split("s1a_non_dominated_ladder", &prog_s1a);
    assert_eq!(run_cfg_shader(&mod_s1a, 0, 0), Some(114), "0 -> B0_M -> M");
    assert_eq!(
        run_cfg_shader(&mod_s1a, 1, 0),
        Some(65),
        "LH -> E1 -> P -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1a, 2, 0),
        Some(85),
        "LH -> E1 -> P -> H -> A -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1a, 2, 1),
        Some(65),
        "LH -> E2 -> P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1a, 2, 2),
        Some(85),
        "LH -> E2 -> P -> H -> A -> M"
    );

    // S1b: S1 inside an outer `selection_x` arm (`H_outer -> {B_multi_loop, P}`
    // where `L_P` exits to `Target::Merge(X_outer)` -> `M`).
    let mut words_s1b = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry
        s_cbranch_scc1(18),      //  3: -> M (22)
        s_cmp_eq_imm(0, 1),      //  4: H_outer (selection_x)
        s_cbranch_scc1(8),       //  5: -> P (14)
        s_add_u32_imm(4, 4, 1),  //  6: LH_multi
        s_cmp_eq_imm(1, 0),      //  7
        s_cbranch_scc1(13),      //  8: -> M (22)
        s_add_u32_imm(5, 5, 2),  //  9: body
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> LH_multi (6)
        s_add_u32_imm(5, 5, 7),  // 12: B_tail
        s_branch(8),             // 13: -> M (22)
        s_cmp_eq_imm(1, 1),      // 14: P (arm ladder -> Target::Merge(X_outer))
        s_cbranch_scc1(4),       // 15: -> S (20)
        s_cmp_eq_imm(1, 2),      // 16: H
        s_cbranch_scc1(2),       // 17: -> S (20)
        s_add_u32_imm(5, 5, 30), // 18: A
        s_branch(2),             // 19: -> M (22)
        s_add_u32_imm(5, 5, 10), // 20: S
        s_branch(0),             // 21: -> M (22)
        s_add_u32_imm(5, 5, 50), // 22: M
    ];
    words_s1b.extend(STORE_S5);
    words_s1b.push(S_ENDPGM);
    let prog_s1b = build(&words_s1b, false);
    let plan_s1b = crate::cfg::plan(&prog_s1b).expect("S1b must plan");
    assert!(
        plan_s1b.merges.iter().any(|m| m.selection_x),
        "H_outer gets selection_x"
    );
    assert!(
        plan_s1b
            .ladders
            .iter()
            .any(|l| l.exits.iter().any(|e| matches!(e, crate::cfg::Target::Merge(_)))),
        "arm ladder exits to Target::Merge(X_outer): {:?}",
        plan_s1b.ladders
    );
    let mod_s1b = emit_split("s1b_ladder_inside_selection_x", &prog_s1b);
    assert_eq!(run_cfg_shader(&mod_s1b, 0, 0), Some(50), "0 -> M");
    assert_eq!(
        run_cfg_shader(&mod_s1b, 2, 0),
        Some(50),
        "LH_multi -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1b, 2, 1),
        Some(61),
        "LH_multi -> B_tail -> M"
    );
    assert_eq!(run_cfg_shader(&mod_s1b, 1, 1), Some(60), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_s1b, 1, 2),
        Some(60),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s1b, 1, 0),
        Some(80),
        "P -> H -> A -> M"
    );
}

#[test]
fn s2_single_exit_synthetic_loop_ladders_execute() {
    // S2a-1: `if (a && b) { for (...) ... } else { S } M:` with phis at M
    // and a ballot edge cast (`v_cmp_eq_u32 s6, 0, v0`) on the loop exit edge.
    let mut words_and = vec![
        0x7E00_0280u32,          //  0: v_mov_b32 v0, 0
        s_mov_imm(5, 0),         //  1
        s_mov_imm(4, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P: if (s0 == 0) goto S else H
        s_cbranch_scc1(10),      //  4: -> S (15)
        s_cmp_eq_imm(1, 0),      //  5: H: if (s1 == 0) goto S else LH
        s_cbranch_scc1(8),       //  6: -> S (15)
        s_add_u32_imm(5, 5, 2),  //  7: LH (synthetic single-exit loop)
        s_add_u32_imm(4, 4, 1),  //  8
        0xD4C2_0006,             //  9: v_cmp_eq_u32_e64 s6, 0, v0 (bool lane mask -> u32 cast at M)
        0x0002_0080,             // 10
        s_cmp_eq_imm(4, 3),      // 11
        s_cbranch_scc1(4),       // 12: -> M (17)
        s_branch(-7),            // 13: -> LH (7)
        s_add_u32_imm(5, 5, 10), // 14: S
        s_mov_imm(6, 7),         // 15: S sets u32 s6 = 7
        s_branch(0),             // 16: -> M (17)
        0x8005_0605,             // 17: M: s_add_u32 s5, s5, s6
        s_add_u32_imm(5, 5, 50), // 18
    ];
    words_and[4] = s_cbranch_scc1(9); // 4+1+9 = 14 (S)
    words_and[6] = s_cbranch_scc1(7); // 6+1+7 = 14 (S)
    words_and.extend(STORE_S5);
    words_and.push(S_ENDPGM);
    let prog_and = build(&words_and, false);
    let plan_and = crate::cfg::plan(&prog_and).expect("S2a && must plan");
    assert!(plan_and.loops[0].synthetic);
    assert!(
        plan_and.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let mod_and = emit_split("s2a_and_synthetic_loop_with_cast", &prog_and);
    assert_eq!(run_cfg_shader(&mod_and, 0, 0), Some(67), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_and, 1, 0),
        Some(67),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_and, 1, 1),
        Some(57),
        "P -> H -> LH (3*2 + ballot(1) + 50) -> M"
    );

    // S2a-2: `if (a || b) { S } else { for (...) ... } M:` with distinct arms
    // `P -> {H, S1}; H -> {LH, S2}; S1, S2, LH -> M`.
    let mut words_or = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(10),      //  3: -> S1 (14)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(10),      //  5: -> S2 (16)
        s_add_u32_imm(5, 5, 2),  //  6: LH
        s_add_u32_imm(4, 4, 1),  //  7
        s_cmp_eq_imm(4, 3),      //  8
        s_cbranch_scc1(6),       //  9: -> M (15)
        s_branch(-5),            // 10: -> LH (6)
    ];
    words_or.extend([
        s_add_u32_imm(5, 5, 10), // 11: S1
        s_branch(3),             // 12: -> M (15)
        s_add_u32_imm(5, 5, 20), // 13: S2
        s_branch(0),             // 14: -> M (15)
        s_add_u32_imm(5, 5, 50), // 15: M
    ]);
    words_or[3] = s_cbranch_scc1(7);  // 3+1+7 = 11 (S1)
    words_or[5] = s_cbranch_scc1(7);  // 5+1+7 = 13 (S2)
    words_or[9] = s_cbranch_scc1(5);  // 9+1+5 = 15 (M)
    words_or[12] = s_branch(2);       // 12+1+2 = 15 (M)
    words_or.extend(STORE_S5);
    words_or.push(S_ENDPGM);
    let prog_or = build(&words_or, false);
    let mod_or = emit_split("s2a_or_synthetic_loop", &prog_or);
    assert_eq!(run_cfg_shader(&mod_or, 0, 0), Some(60), "P -> S1 -> M");
    assert_eq!(
        run_cfg_shader(&mod_or, 1, 0),
        Some(70),
        "P -> H -> S2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_or, 1, 1),
        Some(56),
        "P -> H -> LH -> M"
    );

    // S2b: shared-end + synthetic loop (twin of `cfg.rs`'s 0-exit test).
    // 0 -> {LH, B4}; LH (synthetic, after=End3) -> End3; B4 -> {End3, End5}.
    let mut words_end = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry
        s_cbranch_scc1(6),       //  3: -> B4 (10)
        s_add_u32_imm(5, 5, 2),  //  4: LH
        s_add_u32_imm(4, 4, 1),  //  5
        s_cmp_lg_imm(4, 3),      //  6
        s_cbranch_scc1(-4),      //  7: -> LH (4)
        s_add_u32_imm(5, 5, 50), //  8: End3
    ];
    words_end.extend(STORE_S5); // 9..12
    words_end.push(S_ENDPGM); // 13
    words_end.push(s_cmp_eq_imm(1, 0)); // 14: B4
    words_end.push(s_cbranch_scc1(-7)); // 15: -> End3 (8): 15+1-8 = 8!
    words_end.push(s_add_u32_imm(5, 5, 30)); // 16: End5
    words_end.extend(STORE_S5);
    words_end.push(S_ENDPGM);
    words_end[3] = s_cbranch_scc1(10); // 3+1+10 = 14 (B4)
    words_end[15] = s_cbranch_scc1(-8); // 15+1-8 = 8 (End3)
    let prog_end = build(&words_end, false);
    let mod_end = emit_split("s2b_shared_end_synthetic_loop", &prog_end);
    assert_eq!(run_cfg_shader(&mod_end, 1, 0), Some(56), "0 -> LH -> End3");
    assert_eq!(run_cfg_shader(&mod_end, 0, 0), Some(50), "0 -> B4 -> End3");
    assert_eq!(run_cfg_shader(&mod_end, 0, 1), Some(30), "0 -> B4 -> End5");

    // S2c: nested synthetic loop `d` inside synthetic `LadderStep::Loop(c)`
    // (`LH_c -> Pre_d -> {LH_d, B_after_d} -> B_after_d -> Latch_c -> M_c -> h_i`):
    // `B_after_d` is also reached by skipping `LH_d` from `Pre_d`, making `LH_d`
    // synthetic inside `LH_c` while `S` skips `LH_c` to `M`.
    let mut words_nested = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(18),      //  4: -> S (23)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(16),      //  6: -> S (23)
        s_add_u32_imm(5, 5, 1),  //  7: LH_c (synthetic outer step loop)
        s_mov_imm(6, 0),         //  8: Pre_d
        s_cmp_eq_imm(0, 2),      //  9
        s_cbranch_scc1(5),       // 10: -> B_after_d (16)
        s_add_u32_imm(5, 5, 3),  // 11: LH_d (synthetic inner loop -> B_after_d)
        s_add_u32_imm(6, 6, 1),  // 12
        s_cmp_eq_imm(6, 2),      // 13
        s_cbranch_scc1(1),       // 14: -> B_after_d (16)
        s_branch(-5),            // 15: -> LH_d (11)
        s_add_u32_imm(5, 5, 4),  // 16: B_after_d
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_eq_imm(4, 2),      // 18
        s_cbranch_scc1(4),       // 19: -> M (24)
        s_branch(-14),           // 20: -> LH_c (7)
        s_branch(2),             // 21: (unused padding avoided below)
    ];
    words_nested.truncate(21);
    words_nested.extend([
        s_add_u32_imm(5, 5, 10), // 21: S
        s_branch(1),             // 22: -> M (24)? Wait: 21+1+1 = 23!
        s_add_u32_imm(5, 5, 50), // 23: M
    ]);
    words_nested[4] = s_cbranch_scc1(16);  // 4+1+16 = 21 (S)
    words_nested[6] = s_cbranch_scc1(14);  // 6+1+14 = 21 (S)
    words_nested[19] = s_cbranch_scc1(3);  // 19+1+3 = 23 (M)
    words_nested[22] = s_branch(0);        // 22+1+0 = 23 (M)
    words_nested.extend(STORE_S5);
    words_nested.push(S_ENDPGM);
    let prog_nested = build(&words_nested, false);
    let plan_nested = crate::cfg::plan(&prog_nested).expect("S2c nested must plan");
    assert_eq!(plan_nested.loops.len(), 2);
    assert!(plan_nested.loops[0].synthetic && plan_nested.loops[1].synthetic);
    let mod_nested = emit_split("s2c_nested_synthetic_loop_in_ladder_step", &prog_nested);
    assert_eq!(run_cfg_shader(&mod_nested, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_nested, 1, 0),
        Some(60),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_nested, 2, 1),
        Some(60),
        "LH_c -> B_after_d -> Latch_c (2*(1+4)) -> M (50)"
    );
    assert_eq!(
        run_cfg_shader(&mod_nested, 1, 1),
        Some(72),
        "LH_c -> LH_d -> B_after_d (2*(1+6+4)) -> M (50)"
    );

    // S2d: synthetic `LadderStep::Loop(c1)` feeding a later synthetic
    // `LadderStep::Loop(c2)` in the same ladder (`P -> {H, LH1}; H -> {S, LH2};
    // LH1 -> LH2; LH2 -> M; S -> M`).
    let mut words_chained = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(4),       //  4: -> LH1 (9)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(11),      //  6: -> S (18)
        s_branch(5),             //  7: -> LH2 (13)
        s_branch(4),             //  8: (unused)
    ];
    words_chained.truncate(8);
    words_chained.extend([
        s_add_u32_imm(5, 5, 2),  //  8: LH1 (synthetic, after=LH2)
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-4),      // 11: -> LH1 (8)
        s_add_u32_imm(5, 5, 5),  // 12: LH2 (synthetic, after=M)
        s_add_u32_imm(6, 6, 1),  // 13
        s_cmp_eq_imm(6, 3),      // 14
        s_cbranch_scc1(4),       // 15: -> M (19)
        s_branch(-5),            // 16: -> LH2 (12)
        s_add_u32_imm(5, 5, 10), // 17: S
        s_branch(0),             // 18: -> M (19)
        s_add_u32_imm(5, 5, 50), // 19: M
    ]);
    words_chained[4] = s_cbranch_scc1(3);  // 4+1+3 = 8 (LH1)
    words_chained[6] = s_cbranch_scc1(10); // 6+1+10 = 17 (S)
    words_chained[7] = s_branch(4);        // 7+1+4 = 12 (LH2)
    words_chained[15] = s_cbranch_scc1(3); // 15+1+3 = 19 (M)
    words_chained.extend(STORE_S5);
    words_chained.push(S_ENDPGM);
    let prog_chained = build(&words_chained, false);
    let plan_chained = crate::cfg::plan(&prog_chained).expect("S2d chained must plan");
    assert_eq!(plan_chained.loops.len(), 2);
    assert!(plan_chained.loops[0].synthetic && plan_chained.loops[1].synthetic);
    assert_eq!(plan_chained.ladders.len(), 1);
    let mod_chained = emit_split("s2d_chained_synthetic_loops", &prog_chained);
    assert_eq!(
        run_cfg_shader(&mod_chained, 0, 0),
        Some(69),
        "P -> LH1 (4) -> LH2 (15) -> M (50)"
    );
    assert_eq!(
        run_cfg_shader(&mod_chained, 1, 0),
        Some(60),
        "P -> H -> S (10) -> M (50)"
    );
    assert_eq!(
        run_cfg_shader(&mod_chained, 1, 1),
        Some(65),
        "P -> H -> LH2 (15) -> M (50)"
    );
}

#[test]
fn s3_split_loop_header_ladder_and_inside_outer_loop_execute() {
    // S3a: `do { if (c0 || c1) S else A; M: ... } while (...)` with loop-header
    // phis (`s5`, `s4`) and `M` phis (`s5`).
    let mut words_s3a = vec![
        s_mov_imm(5, 10),        //  0: s5 = 10
        s_mov_imm(4, 0),         //  1: s4 = 0
        s_add_u32_imm(5, 5, 1),  //  2: L_hdr (split loop header + ladder entry)
        s_cmp_eq_imm(0, 0),      //  3
        s_cbranch_scc1(4),       //  4: -> S (9)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(2),       //  6: -> S (9)
        s_add_u32_imm(5, 5, 20), //  7: A
        s_branch(2),             //  8: -> M (11)
        s_add_u32_imm(5, 5, 10), //  9: S
        s_branch(0),             // 10: -> M (11)
        s_add_u32_imm(4, 4, 1),  // 11: M (s5 phi from S/A)
        s_cmp_lg_imm(4, 2),      // 12
        s_cbranch_scc1(-12),     // 13: -> L_hdr (2)
    ];
    words_s3a.extend(STORE_S5);
    words_s3a.push(S_ENDPGM);
    let prog_s3a = build(&words_s3a, false);
    let plan_s3a = crate::cfg::plan(&prog_s3a).expect("S3a must plan");
    assert_eq!(plan_s3a.ladders.len(), 1);
    assert!(plan_s3a.header_body[plan_s3a.ladders[0].entry].is_some());
    let mod_s3a = emit_split("s3a_split_loop_header_ladder", &prog_s3a);
    assert_eq!(
        run_cfg_shader(&mod_s3a, 0, 0),
        Some(32),
        "2*(1+10) + 10 = 32"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3a, 1, 0),
        Some(32),
        "2*(1+10) + 10 = 32"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3a, 1, 1),
        Some(52),
        "2*(1+20) + 10 = 52"
    );

    // S3b: S3 loop itself inside an outer `LadderStep::Loop(0)`.
    let mut words_s3b = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: entry (outer ladder)
        s_cbranch_scc1(20),      //  3: -> E (24)
        s_add_u32_imm(5, 5, 3),  //  4: B1
        s_cmp_eq_imm(0, 1),      //  5
        s_cbranch_scc1(17),      //  6: -> E (24)
        s_mov_imm(6, 0),         //  7: L_outer header
        s_add_u32_imm(5, 5, 1),  //  8: L_inner_hdr (split header + inner ladder)
        s_cmp_eq_imm(0, 2),      //  9
        s_cbranch_scc1(4),       // 10: -> S_in (15)
        s_cmp_eq_imm(1, 0),      // 11: H_in
        s_cbranch_scc1(2),       // 12: -> S_in (15)
        s_add_u32_imm(5, 5, 20), // 13: A_in
        s_branch(2),             // 14: -> M_in (17)
        s_add_u32_imm(5, 5, 10), // 15: S_in
        s_branch(0),             // 16: -> M_in (17)
        s_add_u32_imm(6, 6, 1),  // 17: M_in
        s_cmp_lg_imm(6, 2),      // 18
        s_cbranch_scc1(-12),     // 19: -> L_inner_hdr (8)
        s_add_u32_imm(4, 4, 1),  // 20: Latch_outer
        s_cmp_lg_imm(4, 2),      // 21
        s_cbranch_scc1(-16),     // 22: -> L_outer (7)
        s_add_u32_imm(5, 5, 30), // 23: M_outer
        s_add_u32_imm(5, 5, 50), // 24: E
    ];
    words_s3b.extend(STORE_S5);
    words_s3b.push(S_ENDPGM);
    let prog_s3b = build(&words_s3b, false);
    let plan_s3b = crate::cfg::plan(&prog_s3b).expect("S3b must plan");
    assert_eq!(plan_s3b.ladders.len(), 2);
    let mod_s3b = emit_split("s3b_split_header_ladder_in_outer_ladder_loop", &prog_s3b);
    assert_eq!(run_cfg_shader(&mod_s3b, 0, 0), Some(50), "0 -> E");
    assert_eq!(run_cfg_shader(&mod_s3b, 1, 0), Some(53), "B1 -> E");
    assert_eq!(
        run_cfg_shader(&mod_s3b, 2, 0),
        Some(127),
        "3 + 2*2*(1+10) + 30 + 50 = 127"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3b, 3, 0),
        Some(127),
        "3 + 2*2*(1+10) + 30 + 50 = 127"
    );
    assert_eq!(
        run_cfg_shader(&mod_s3b, 3, 1),
        Some(167),
        "3 + 2*2*(1+20) + 30 + 50 = 167"
    );
}

#[test]
fn s4_early_return_continuing_join_frontier_executes() {
    // S4a (dominated): P -> {S, H}; H -> {S, EarlyRet}; S -> M -> SyntheticLoop.
    let mut words_s4a = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(4),       //  3: -> S (8)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(2),       //  5: -> S (8)
        s_add_u32_imm(5, 5, 30), //  6: EarlyRet (pdom[P] == n)
    ];
    words_s4a.extend(STORE_S5); // 7..10
    words_s4a.push(S_ENDPGM); // 11
    words_s4a.extend([
        s_add_u32_imm(5, 5, 10), // 12: S
        s_cmp_eq_imm(0, 2),      // 13: M (after S; skips or enters synthetic loop)
        s_cbranch_scc1(4),       // 14: -> AfterLoop (19)
        s_add_u32_imm(5, 5, 2),  // 15: LH (synthetic)
        s_add_u32_imm(4, 4, 1),  // 16
        s_cmp_lg_imm(4, 3),      // 17
        s_cbranch_scc1(-4),      // 18: -> LH (15)
        s_add_u32_imm(5, 5, 50), // 19: AfterLoop
    ]);
    words_s4a.extend(STORE_S5);
    words_s4a.push(S_ENDPGM);
    words_s4a[3] = s_cbranch_scc1(8); // 3+1+8 = 12 (S)
    words_s4a[5] = s_cbranch_scc1(6); // 5+1+6 = 12 (S)
    let prog_s4a = build(&words_s4a, false);
    let plan_s4a = crate::cfg::plan(&prog_s4a).expect("S4a must plan");
    assert_eq!(plan_s4a.ladders.len(), 1);
    let mod_s4a = emit_split("s4a_dominated_early_return_frontier", &prog_s4a);
    assert_eq!(run_cfg_shader(&mod_s4a, 0, 0), Some(66), "P -> S -> M -> LH -> After");
    assert_eq!(run_cfg_shader(&mod_s4a, 1, 0), Some(66), "P -> H -> S -> M -> LH -> After");
    assert_eq!(run_cfg_shader(&mod_s4a, 2, 0), Some(60), "P -> H -> S -> M -> After");
    assert_eq!(run_cfg_shader(&mod_s4a, 1, 1), Some(30), "P -> H -> EarlyRet");

    // S4b (non-dominated): 0 -> {M, LH_multi}; LH_multi -> P;
    // P -> {S1, H}; H -> {S2, EarlyRet}; S1, S2 -> M.
    let mut words_s4b = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: 0
        s_cbranch_scc1(19),      //  3: -> M (23)
        s_add_u32_imm(4, 4, 1),  //  4: LH_multi
        s_cmp_eq_imm(1, 2),      //  5
        s_cbranch_scc1(5),       //  6: -> E1 (12)
        s_add_u32_imm(5, 5, 2),  //  7: body
        s_cmp_lg_imm(4, 2),      //  8
        s_cbranch_scc1(-6),      //  9: -> LH_multi (4)
        s_add_u32_imm(5, 5, 1),  // 10: E2
        s_branch(2),             // 11: -> P (14)
        s_add_u32_imm(5, 5, 5),  // 12: E1
        s_branch(0),             // 13: -> P (14)
        s_cmp_eq_imm(0, 1),      // 14: P (non-dominated early-return frontier)
        s_cbranch_scc1(9),       // 15: -> S1 (25)
        s_cmp_eq_imm(1, 0),      // 16: H
        s_cbranch_scc1(9),       // 17: -> S2 (27)
        s_add_u32_imm(5, 5, 30), // 18: EarlyRet
    ];
    words_s4b.extend(STORE_S5); // 19..22
    words_s4b.push(S_ENDPGM); // 23
    words_s4b.extend([
        s_add_u32_imm(5, 5, 10), // 24: S1
        s_branch(3),             // 25: -> M (29)
        s_add_u32_imm(5, 5, 20), // 26: S2
        s_branch(1),             // 27: -> M (29)
        s_add_u32_imm(5, 5, 50), // 28: M
    ]);
    words_s4b[3] = s_cbranch_scc1(24);  // 3+1+24 = 28 (M)
    words_s4b[15] = s_cbranch_scc1(8);  // 15+1+8 = 24 (S1)
    words_s4b[17] = s_cbranch_scc1(8);  // 17+1+8 = 26 (S2)
    words_s4b[25] = s_branch(2);        // 25+1+2 = 28 (M)
    words_s4b[27] = s_branch(0);        // 27+1+0 = 28 (M)
    words_s4b.extend(STORE_S5);
    words_s4b.push(S_ENDPGM);
    let prog_s4b = build(&words_s4b, false);
    let plan_s4b = crate::cfg::plan(&prog_s4b).expect("S4b must plan");
    assert_eq!(plan_s4b.ladders.len(), 1);
    let mod_s4b = emit_split("s4b_non_dominated_early_return_frontier", &prog_s4b);
    assert_eq!(run_cfg_shader(&mod_s4b, 0, 0), Some(50), "0 -> M");
    assert_eq!(
        run_cfg_shader(&mod_s4b, 1, 2),
        Some(65),
        "LH -> E1 -> P -> S1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s4b, 2, 0),
        Some(75),
        "LH -> E2 -> P -> H -> S2 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s4b, 2, 1),
        Some(35),
        "LH -> E2 -> P -> H -> EarlyRet"
    );
}

#[test]
fn s5_multi_exit_synthetic_loop_in_ladder_executes_and_keeps_s5b_refusal() {
    // S5a: multi-exit synthetic loop inside a shared-arm DAG
    // `if (a && b) { multi_exit_loop } else { S } M:` with phis at `M` and a
    // ballot edge cast (`v_cmp_eq_u32_e64 s6, 0, v0` vs `s_mov_b32 s6, 7`).
    let mut words_s5 = vec![
        0x7E00_0280u32,          //  0: v_mov_b32 v0, 0
        s_mov_imm(5, 0),         //  1
        s_mov_imm(4, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(13),      //  4: -> S (18)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(11),      //  6: -> S (18)
        s_cmp_eq_imm(0, 1),      //  7: LH (multi-exit synthetic loop)
        s_cbranch_scc1(15),      //  8: -> M_cast (24)? adjusted below
        s_add_u32_imm(5, 5, 2),  //  9: body
        s_add_u32_imm(4, 4, 1),  // 10
        s_cmp_eq_imm(1, 1),      // 11
        s_cbranch_scc1(7),       // 12: -> E1 (20)
        s_cmp_lg_imm(4, 2),      // 13
        s_cbranch_scc1(-8),      // 14: -> LH (7)
        0xD4C2_0006,             // 15: latch_exit: v_cmp_eq_u32_e64 s6, 0, v0
        0x0002_0080,             // 16
        s_branch(7),             // 17: -> M (25)
        s_add_u32_imm(5, 5, 10), // 18: S
        s_mov_imm(6, 7),         // 19
        s_branch(4),             // 20: -> M (25)
        s_add_u32_imm(5, 5, 20), // 21: E1
        s_mov_imm(6, 3),         // 22
        s_branch(1),             // 23: -> M (25)
        s_mov_imm(6, 5),         // 24: LH_direct -> M (25)
        0x8005_0605,             // 25: M: s_add_u32 s5, s5, s6
        s_add_u32_imm(5, 5, 50), // 26
    ];
    words_s5[4] = s_cbranch_scc1(13);  // 4+1+13 = 18 (S)
    words_s5[6] = s_cbranch_scc1(11);  // 6+1+11 = 18 (S)
    words_s5[8] = s_cbranch_scc1(15);  // 8+1+15 = 24 (LH_direct)
    words_s5[12] = s_cbranch_scc1(8);  // 12+1+8 = 21 (E1)
    words_s5[14] = s_cbranch_scc1(-8); // 14+1-8 = 7 (LH)
    words_s5[17] = s_branch(7);        // 17+1+7 = 25 (M)
    words_s5[20] = s_branch(4);        // 20+1+4 = 25 (M)
    words_s5[23] = s_branch(1);        // 23+1+1 = 25 (M)
    words_s5.extend(STORE_S5);
    words_s5.push(S_ENDPGM);
    let prog_s5 = build(&words_s5, false);
    let plan_s5 = crate::cfg::plan(&prog_s5).expect("S5a must plan");
    assert_eq!(plan_s5.ladders.len(), 1);
    assert!(
        plan_s5.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let mod_s5 = emit_split("s5a_multi_exit_ladder_with_cast", &prog_s5);
    assert_eq!(run_cfg_shader(&mod_s5, 0, 0), Some(67), "P -> S -> M");
    assert_eq!(run_cfg_shader(&mod_s5, 2, 0), Some(67), "P -> H -> S -> M");
    assert_eq!(run_cfg_shader(&mod_s5, 1, 1), Some(55), "P -> H -> LH -> M");
    assert_eq!(
        run_cfg_shader(&mod_s5, 2, 1),
        Some(75),
        "P -> H -> LH -> E1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_s5, 2, 2),
        Some(55),
        "P -> H -> LH (2 iters, ballot cast=1) -> M"
    );

    // S5b: synthetic loop inside an outer synthetic `LadderStep::Loop`
    // escaping to a second target outside `lp_c.body U {lp_c.after}` stays refused.
    let mut words_esc = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(13),      //  4: -> S (18)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(11),      //  6: -> S (18)
        s_add_u32_imm(5, 5, 1),  //  7: LH_c (synthetic outer step)
        s_cmp_eq_imm(0, 2),      //  8
        s_cbranch_scc1(7),       //  9: -> Latch_c (17)
        s_add_u32_imm(5, 5, 2),  // 10: LH_d (escapes to M AND Extra)
        s_cmp_eq_imm(1, 2),      // 11
        s_cbranch_scc1(8),       // 12: -> M (21)
        s_add_u32_imm(6, 6, 1),  // 13
        s_cmp_lg_imm(6, 2),      // 14
        s_cbranch_scc1(-6),      // 15: -> LH_d (10)
        s_branch(0),             // 16: -> Latch_c (17)
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_lg_imm(4, 2),      // 18
        s_cbranch_scc1(-12),     // 19: -> LH_c (7)
        s_branch(0),             // 20: -> M (21)
    ];
    words_esc.truncate(17);
    words_esc.extend([
        s_add_u32_imm(4, 4, 1),  // 17: Latch_c
        s_cmp_lg_imm(4, 2),      // 18
        s_cbranch_scc1(-13),     // 19: -> LH_c (7)
        s_branch(2),             // 20: -> M (23)
        s_add_u32_imm(5, 5, 10), // 21: S
        s_branch(0),             // 22: -> M (23)
        s_add_u32_imm(5, 5, 50), // 23: M
    ]);
    words_esc[4] = s_cbranch_scc1(16);  // 4+1+16 = 21 (S)
    words_esc[6] = s_cbranch_scc1(14);  // 6+1+14 = 21 (S)
    words_esc[9] = s_cbranch_scc1(7);   // 9+1+7 = 17 (Latch_c)
    words_esc[12] = s_cbranch_scc1(10); // 12+1+10 = 23 (M)
    words_esc.extend(STORE_S5);
    words_esc.push(S_ENDPGM);
    let prog_esc = build(&words_esc, false);
    assert_eq!(
        compute_refusal(&prog_esc, 4),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn multi_latch_branches_demo_and_edge_casts_execute() {
    // 1. Verbatim mirror of `bin/branches.rs` CFG-1 Program 24:
    //    direct early continue `L_early` + tail-duplicated continue ladder
    //    `S -> {L_a, L_b}` -> Continue(0) (2 effective Continue predecessors).
    let branches_multi_latch_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0x8004_8104, //  2: H: s_add_u32 s4, s4, 1
        0x8005_8105, //  3: s_add_u32 s5, s5, 1
        0xBF06_8404, //  4: s_cmp_eq_u32 s4, 4
        0xBF85_000A, //  5: s_cbranch_scc1 -> 16 (M)
        0xBF06_0400, //  6: Body1: s_cmp_eq_u32 s0, s4
        0xBF85_0006, //  7: s_cbranch_scc1 -> 14 (L_early)
        0xBF06_8001, //  8: S: s_cmp_eq_u32 s1, 0
        0xBF85_0002, //  9: s_cbranch_scc1 -> 12 (L_a)
        0x8005_9405, // 10: L_b: s_add_u32 s5, s5, 20
        0xBF82_FFF6, // 11: s_branch -> 2 (H)
        0x8005_8A05, // 12: L_a: s_add_u32 s5, s5, 10
        0xBF82_FFF4, // 13: s_branch -> 2 (H)
        0x8005_8505, // 14: L_early: s_add_u32 s5, s5, 5
        0xBF82_FFF2, // 15: s_branch -> 2 (H)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0x7E00_0204, // 20: v_mov_b32 v0, s4
        0x7E02_0284, // 21: v_mov_b32 v1, 4
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let prog_demo = build(&branches_multi_latch_words, false);
    let plan_demo = crate::cfg::plan(&prog_demo).expect("demo multi-latch plans");
    assert_eq!(plan_demo.loops[0].latches.len(), 3);
    assert_eq!(plan_demo.ladders.len(), 1);
    assert_eq!(
        plan_demo.ladders[0].exits,
        [crate::cfg::Target::Continue(0)]
    );
    let mod_demo = emit_split("branches_demo_multi_latch", &prog_demo);
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, exp_s5, exp_s4) in [(0, 0, 34, 4), (0, 1, 64, 4), (1, 0, 29, 4), (1, 1, 49, 4)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&mod_demo.words, &mut env);
        assert_eq!(
            (
                env.memory.get(&BASE).copied(),
                env.memory.get(&(BASE + 4)).copied()
            ),
            (Some(exp_s5), Some(exp_s4)),
            "branches demo multi-latch s0={s0}, s1={s1}"
        );
    }

    // 2. Pure 1-predecessor Continue OpPhi: all latches (`L_a`, `L_b`) are
    //    collapsed inside one ladder (`S -> {L_a, L_b}; L_a -> H; L_b -> H`),
    //    emitting a legal 1-pair OpPhi in Continue(0).
    let mut words_1pred = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_add_u32_imm(4, 4, 1),  //  2: H
        s_cmp_eq_imm(4, 3),      //  3
        s_cbranch_scc1(7),       //  4: -> M (12)
        s_cmp_eq_imm(0, 0),      //  5: S (ladder entry)
        s_cbranch_scc1(2),       //  6: -> L_a (9)
        s_add_u32_imm(5, 5, 20), //  7: L_b
        s_branch(-7),            //  8: -> H (2)
        s_add_u32_imm(5, 5, 10), //  9: L_a
        s_branch(-9),            // 10: -> H (2)
        S_ENDPGM,                // 11: unreachable? No! Put M at 11!
    ];
    words_1pred.pop();
    words_1pred[4] = s_cbranch_scc1(6); // 4+1+6 = 11 (M)
    words_1pred.extend(STORE_S5);
    words_1pred.push(S_ENDPGM);
    let prog_1pred = build(&words_1pred, false);
    let mod_1pred = emit_split("multi_latch_1pred_ladder_continue", &prog_1pred);
    assert_eq!(run_cfg_shader(&mod_1pred, 0, 0), Some(20), "L_a x 2 = 20");
    assert_eq!(run_cfg_shader(&mod_1pred, 1, 0), Some(40), "L_b x 2 = 40");

    // 3a. Direct multi-latch with f32/u32 bitcast edge cast on one latch only.
    let words_cast = vec![
        s_mov_imm(4, 0),        //  0: s4 = 0
        0x7E04_0280,            //  1: v_mov_b32 v2, 0 (Ty::U32)
        0x7E06_02FF,            //  2: v_mov_b32 v3, 0.5f32
        0x3F00_0000,            //  3
        s_add_u32_imm(4, 4, 1), //  4: H
        s_cmp_eq_imm(4, 2),     //  5
        s_cbranch_scc1(6),      //  6: -> Exit (13)
        s_cmp_eq_imm(0, 0),     //  7
        s_cbranch_scc1(2),      //  8: -> LatchF32 (11)
        0x7E04_02AA,            //  9: LatchU32: v_mov_b32 v2, 42 (Ty::U32)
        s_branch(-7),           // 10: -> H (4)
        0x0604_06F2,            // 11: LatchF32: v_add_f32 v2, 1.0, v3 (Ty::F32 -> 1.5)
        s_branch(-9),           // 12: -> H (4)
        0x7E02_0280,            // 13: Exit: v_mov_b32 v1, 0
        0xDC70_8000,            // 14: global_store_dword v1, v2, s[2:3]
        0x0002_0201,            // 15
        S_ENDPGM,               // 16
    ];
    let prog_cast = build(&words_cast, false);
    let mod_cast = emit_split("multi_latch_f32_u32_edge_cast", &prog_cast);
    assert!(
        opcodes(&mod_cast.words).contains(&OP_BITCAST),
        "latch 1 needs f32->u32 bitcast"
    );
    let mut mem_c0 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_cast.words,
        &[0, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_c0,
    );
    assert_eq!(
        mem_c0.get(&BASE).copied(),
        Some(1.5f32.to_bits()),
        "f32 latch bitcast"
    );
    let mut mem_c1 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_cast.words,
        &[1, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_c1,
    );
    assert_eq!(mem_c1.get(&BASE).copied(), Some(42), "u32 latch");

    // 3b. Verify `prog_cast` lowered block 7 (`S`) as a ladder exiting to Continue(0).
    assert_eq!(crate::cfg::plan(&prog_cast).unwrap().ladders.len(), 1);

    // 3c. Non-ladder direct multi-latch f32/u32 edge cast (2 effective preds in Continue(0)):
    //     H -> {LatchF32, Exit}; LatchF32 -> {H, LatchU32}; LatchU32 -> H (0 ladders).
    let words_direct_cast = [
        s_mov_imm(4, 0),        //  0
        0x7E04_0280,            //  1: v_mov_b32 v2, 0
        0x7E06_02FF,            //  2: v_mov_b32 v3, 0.5f32
        0x3F00_0000,            //  3
        s_add_u32_imm(4, 4, 1), //  4: H
        s_cmp_eq_imm(4, 2),     //  5
        s_cbranch_scc1(5),      //  6: -> Exit (12)
        0x0604_06F2,            //  7: LatchF32: v_add_f32 v2, 1.0, v3
        s_cmp_eq_imm(0, 0),     //  8
        s_cbranch_scc1(-6),     //  9: -> H (4)
        0x7E04_02AA,            // 10: LatchU32: v_mov_b32 v2, 42
        s_branch(-8),           // 11: -> H (4)
        0x7E02_0280,            // 12: Exit
        0xDC70_8000,            // 13
        0x0002_0201,            // 14
        S_ENDPGM,               // 15
    ];
    let prog_dc = build(&words_direct_cast, false);
    assert!(crate::cfg::plan(&prog_dc).unwrap().ladders.is_empty());
    let mod_dc = emit_split("multi_latch_direct_f32_u32_edge_cast", &prog_dc);
    assert!(opcodes(&mod_dc.words).contains(&OP_BITCAST));
    let mut mem_dc0 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_dc.words,
        &[0, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_dc0,
    );
    assert_eq!(mem_dc0.get(&BASE).copied(), Some(1.5f32.to_bits()));
    let mut mem_dc1 = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_dc.words,
        &[1, 0, BASE as u32, (BASE >> 32) as u32],
        &mut mem_dc1,
    );
    assert_eq!(mem_dc1.get(&BASE).copied(), Some(42));

    // 3d. Mask-ballot (`put_mask_ballot`) edge cast on one latch of a multi-latch loop.
    //     s2 == 0 -> v_cmp_lt_u32 s5, v0, 4 (Ty::Bool -> ballot 0xF);
    //     s2 != 0 -> s_mov_b32 s5, 42 (Ty::U32).
    let words_ballot = [
        s_mov_imm(4, 0),        //  0: s4 = 0
        s_mov_imm(5, 0),        //  1: s5 = 0 (Ty::U32)
        s_add_u32_imm(4, 4, 1), //  2: H: s4 += 1
        s_cmp_eq_imm(4, 3),     //  3
        s_cbranch_scc1(7),      //  4: -> Exit (12)
        s_cmp_eq_imm(2, 0),     //  5: s2 == 0?
        s_cbranch_scc1(2),      //  6: -> LatchBallot (9)
        s_mov_imm(5, 42),       //  7: LatchU32: s5 = 42
        s_branch(-7),           //  8: -> H (2)
        0xD4C1_0005,            //  9: LatchBallot: v_cmp_lt_u32 s5, v0, 4 (Ty::Bool)
        (132 << 9) | 256,       // 10
        s_branch(-10),          // 11: -> H (2)
        0x7E00_0205,            // 12: Exit: v_mov_b32 v0, s5
        0x7E02_0280,            // 13: v_mov_b32 v1, 0
        0xDC70_8000,            // 14: global_store_dword v1, v0, s[0:1]
        0x0000_0001,            // 15
        S_ENDPGM,               // 16
    ];
    let prog_ballot = build(&words_ballot, false);
    let mod_ballot = emit_compute(&prog_ballot, &thread_id_io(&prog_ballot), 3, [32, 1, 1])
        .expect("emit ballot multi-latch");
    dump_module("multi_latch_mask_ballot_edge_cast", &mod_ballot.words);
    assert!(
        opcodes(&mod_ballot.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "mask-ballot edge cast emits OpGroupNonUniformBallot"
    );
    let mut mem_b0 = std::collections::BTreeMap::new();
    eval_spirv_wave(&mod_ballot.words, &[0x1000, 0, 0], 32, &mut mem_b0);
    assert_eq!(mem_b0.get(&0x1000), Some(&0xF));
    let mut mem_b1 = std::collections::BTreeMap::new();
    eval_spirv_wave(&mod_ballot.words, &[0x1000, 0, 1], 32, &mut mem_b1);
    assert_eq!(mem_b1.get(&0x1000), Some(&42));

    // 4. Multi-latch + multi-exit loop with non-header `carried` value (`s6`).
    //    2 continues (L_early, L_bot) and 2 outside exits (ExitA -> M, M).
    let mut words_me = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(6, 0),         //  2
        s_add_u32_imm(4, 4, 1),  //  3: H
        s_mov_imm(6, 7),         //  4: carried s6 defined in body
        s_cmp_eq_imm(4, 3),      //  5
        s_cbranch_scc1(10),      //  6: -> M (17)
        s_cmp_eq_imm(0, 0),      //  7
        s_cbranch_scc1(6),       //  8: -> L_early (15)
        s_cmp_eq_imm(1, 0),      //  9
        s_cbranch_scc1(4),       // 10: -> ExitA (15? adjust below)
        s_add_u32_imm(5, 5, 20), // 11: L_bot
        s_branch(-10),           // 12: -> H (3)
        s_add_u32_imm(5, 5, 10), // 13: L_early
        s_branch(-12),           // 14: -> H (3)
        s_add_u32_imm(6, 6, 30), // 15: ExitA (reads carried s6!)
        0x8005_0605,             // 16: s_add_u32 s5, s5, s6
        s_add_u32_imm(5, 5, 1),  // 17: M
        0x8005_0605,             // 18: s_add_u32 s5, s5, s6 (also reads s6!)
    ];
    words_me[6] = s_cbranch_scc1(10); // 6+1+10 = 17 (M)
    words_me[8] = s_cbranch_scc1(4); // 8+1+4 = 13 (L_early)
    words_me[10] = s_cbranch_scc1(4); // 10+1+4 = 15 (ExitA)
    words_me.extend(STORE_S5);
    words_me.push(S_ENDPGM);
    let prog_me = build(&words_me, false);
    let plan_me = crate::cfg::plan(&prog_me).expect("multi-latch multi-exit");
    assert_eq!(plan_me.loops[0].latches.len(), 2);
    assert_eq!(plan_me.loops[0].successors.len(), 2);
    let mod_me = emit_split("multi_latch_multi_exit_carried", &prog_me);
    assert_eq!(
        run_cfg_shader(&mod_me, 0, 0),
        Some(28),
        "L_early x 2 -> M: 20 + 1 + 7"
    );
    assert_eq!(
        run_cfg_shader(&mod_me, 1, 0),
        Some(75),
        "ExitA -> M: (7+30) + 1 + 37"
    );
    assert_eq!(
        run_cfg_shader(&mod_me, 1, 1),
        Some(48),
        "L_bot x 2 -> M: 40 + 1 + 7"
    );

    // 5. Multi-latch loop as `LadderStep::Loop(0)` inside an outer S2 ladder:
    //    P -> {S, H}; H -> {L_sub, S}; L_sub (multi-latch) -> M; S -> M.
    let mut words_step = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(11),      //  3: -> S (15)
        s_cmp_eq_imm(0, 1),      //  4: H
        s_cbranch_scc1(9),       //  5: -> S (15)
        s_add_u32_imm(4, 4, 1),  //  6: L_sub (multi-latch LadderStep::Loop!)
        s_cmp_eq_imm(4, 3),      //  7
        s_cbranch_scc1(8),       //  8: -> M (17)
        s_cmp_eq_imm(1, 0),      //  9
        s_cbranch_scc1(2),       // 10: -> L_sub_early (13)
        s_add_u32_imm(5, 5, 20), // 11: L_sub_bot
        s_branch(-7),            // 12: -> L_sub (6)
        s_add_u32_imm(5, 5, 10), // 13: L_sub_early
        s_branch(-9),            // 14: -> L_sub (6)
        s_add_u32_imm(5, 5, 10), // 15: S
        s_branch(0),             // 16: -> M (17)
        s_add_u32_imm(5, 5, 50), // 17: M
    ];
    words_step[3] = s_cbranch_scc1(11);
    words_step[5] = s_cbranch_scc1(9);
    words_step[8] = s_cbranch_scc1(8);
    words_step.extend(STORE_S5);
    words_step.push(S_ENDPGM);
    let prog_step = build(&words_step, false);
    let plan_step = crate::cfg::plan(&prog_step).expect("multi-latch LadderStep::Loop");
    assert_eq!(plan_step.loops[0].latches.len(), 2);
    assert!(plan_step.loops[0].synthetic);
    assert!(
        plan_step
            .ladders
            .iter()
            .any(|l| l.steps.contains(&crate::cfg::LadderStep::Loop(0))),
        "outer ladder steps through multi-latch Loop(0): {:?}",
        plan_step.ladders
    );
    let mod_step = emit_split("multi_latch_ladder_step_loop", &prog_step);
    assert_eq!(run_cfg_shader(&mod_step, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_step, 1, 0),
        Some(60),
        "P -> H -> S -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_step, 2, 0),
        Some(70),
        "P -> H -> L_sub(early) -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_step, 2, 1),
        Some(90),
        "P -> H -> L_sub(bot) -> M"
    );

    // 6. Verbatim mirror of `bin/execwave.rs` W20 (EXEC-masked multi-continue
    //    loop) in both wave32 and wave64.
    let w20_words: [u32; 25] = [
        0x3400_0082, //  0: v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, //  1: v_mov_b32 v1, 0
        0xBE8C_047E, //  2: s_mov_b64 s[12:13], exec
        0x7D88_0090, //  3: v_cmp_gt_u32 vcc, 16, v0 (lanes 0..4)
        0xBE8E_246A, //  4: s_and_saveexec_b64 s[14:15], vcc
        0xBE84_0380, //  5: s_mov_b32 s4, 0
        0x8004_8104, //  6: H: s_add_u32 s4, s4, 1
        0xBF06_8404, //  7: s_cmp_eq_u32 s4, 4
        0xBF85_000C, //  8: s_cbranch_scc1 -> 21 (Exit)
        0x4A02_0281, //  9: v_add_nc_u32 v1, 1, v1
        0xBE8E_047E, // 10: s_mov_b64 s[14:15], exec
        0xBF06_8104, // 11: s_cmp_eq_u32 s4, 1
        0xBF84_0001, // 12: s_cbranch_scc0 -> 14
        0x7DA8_0080, // 13: v_cmpx_gt_u32 0, v0 (exec = 0)
        0xBF88_0003, // 14: s_cbranch_execz -> 18 (EarlyContinue)
        0x7DA8_0088, // 15: v_cmpx_gt_u32 8, v0 (lanes 0, 1)
        0x4A02_028A, // 16: v_add_nc_u32 v1, 10, v1
        0xBF82_FFF4, // 17: s_branch -> 6 (H)
        0xBEFE_040E, // 18: EarlyContinue: s_mov_b64 exec, s[14:15]
        0x4A02_0285, // 19: v_add_nc_u32 v1, 5, v1
        0xBF82_FFF1, // 20: s_branch -> 6 (H)
        0xBEFE_040C, // 21: Exit: s_mov_b64 exec, s[12:13]
        0xDC70_8000, // 22: global_store_dword v0, v1, s[0:1]
        0x0000_0100, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    for (wave64, lanes, dump_name) in [
        (false, 32usize, "exec_wave32_multi_continue_w20"),
        (true, 64usize, "exec_wave64_multi_continue_w20"),
    ] {
        let prog_w20 = build(&w20_words, wave64);
        let mod_w20 = emit_compute(&prog_w20, &thread_id_io(&prog_w20), 2, [lanes as u32, 1, 1])
            .expect("emit W20");
        dump_module(dump_name, &mod_w20.words);
        assert_eq!(mod_w20.required_subgroup_size, Some(lanes as u32));
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_w20.words, &[0x1000, 0], lanes, &mut mem);
        for lane in 0..lanes as u64 {
            let expected = match lane {
                0 | 1 => 28,
                2 | 3 => 7,
                _ => 0,
            };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "wave64={wave64} lane={lane}"
            );
        }
    }

    // 7. Kept refusal: continuing an outer loop from inside a nested loop.
    let nested_continue_words = [
        s_mov_imm(4, 0),        //  0
        s_mov_imm(5, 0),        //  1
        s_add_u32_imm(4, 4, 1), //  2: outer header
        s_cmp_eq_imm(4, 3),     //  3
        s_cbranch_scc1(7),      //  4: -> Exit (12)
        s_add_u32_imm(5, 5, 1), //  5: inner header
        s_cmp_eq_imm(0, 0),     //  6
        s_cbranch_scc1(3),      //  7: -> inner_exit (11)
        s_cmp_eq_imm(5, 2),     //  8: inner_latch
        s_cbranch_scc1(-8),     //  9: -> outer header (2)
        s_branch(-6),           // 10: -> inner header (5)
        s_branch(-10),          // 11: inner_exit -> outer header (2)
        S_ENDPGM,               // 12: Exit
    ];
    let prog_nested_refuse = build(&nested_continue_words, false);
    assert_eq!(
        compute_refusal(&prog_nested_refuse, 2),
        "loop continue from nested loop"
    );
}

#[test]
fn s5_variants_and_carried_value_execute() {
    // S5-v2: two non-join arms (E1 -> M, E2 -> M).
    let mut words_v2 = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(11),      //  3: -> S (15)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(9),       //  5: -> S (15)
        s_cmp_eq_imm(0, 1),      //  6: LH
        s_cbranch_scc1(10),      //  7: -> E1 (18)
        s_add_u32_imm(5, 5, 2),  //  8: body
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> LH (6)
        s_add_u32_imm(5, 5, 30), // 12: E2
        s_branch(7),             // 13: -> M (21)? Wait: 13+1+6 = 20 (M)!
        S_ENDPGM,                // 14: pad
        s_add_u32_imm(5, 5, 10), // 15: S
        s_branch(3),             // 16: -> M (20)
        S_ENDPGM,                // 17: pad
        s_add_u32_imm(5, 5, 20), // 18: E1
        s_branch(0),             // 19: -> M (20)
        s_add_u32_imm(5, 5, 50), // 20: M
    ];
    words_v2[13] = s_branch(6); // 13+1+6 = 20 (M)
    words_v2.extend(STORE_S5);
    words_v2.push(S_ENDPGM);
    let prog_v2 = build(&words_v2, false);
    let mod_v2 = emit_split("s5_v2_two_non_join_arms", &prog_v2);
    assert_eq!(run_cfg_shader(&mod_v2, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(run_cfg_shader(&mod_v2, 2, 0), Some(60), "P -> H -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_v2, 1, 1),
        Some(70),
        "P -> H -> LH -> E1 -> M"
    );
    assert_eq!(
        run_cfg_shader(&mod_v2, 2, 1),
        Some(84),
        "P -> H -> LH (2 iters) -> E2 -> M"
    );

    // S5-v3: internal join `J` dominated by `LH` with a non-header `carried`
    // value (`s8` defined in `body`) read directly in `J` alongside `s5` phi,
    // feeding `After -> M`.
    let mut words_v3 = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_mov_imm(8, 0),         //  2
        s_cmp_eq_imm(0, 0),      //  3: P
        s_cbranch_scc1(17),      //  4: -> S (22)
        s_cmp_eq_imm(1, 0),      //  5: H
        s_cbranch_scc1(15),      //  6: -> S (22)
        s_add_u32_imm(4, 4, 1),  //  7: LH
        s_branch(0),             //  8: -> body (9)
        0x8008_9404,             //  9: body: s_add_u32 s8, s4, 20 (carried!)
        s_cmp_eq_imm(1, 1),      // 10
        s_cbranch_scc1(4),       // 11: -> E1 (16)
        s_add_u32_imm(5, 5, 2),  // 12: body2
        s_cmp_lg_imm(4, 2),      // 13
        s_cbranch_scc1(-8),      // 14: -> LH (7)
        s_branch(2),             // 15: -> J (18)
        s_add_u32_imm(5, 5, 30), // 16: E1
        s_branch(0),             // 17: -> J (18)
        0x8005_0805,             // 18: J: s_add_u32 s5, s5, s8 (uses carried s8)
        s_add_u32_imm(5, 5, 5),  // 19: After
        s_branch(3),             // 20: -> M (24)
        S_ENDPGM,                // 21: pad
        s_add_u32_imm(5, 5, 10), // 22: S
        s_branch(0),             // 23: -> M (24)
        s_add_u32_imm(5, 5, 50), // 24: M
    ];
    words_v3[4] = s_cbranch_scc1(17); // 4+1+17 = 22 (S)
    words_v3[6] = s_cbranch_scc1(15); // 6+1+15 = 22 (S)
    words_v3.extend(STORE_S5);
    words_v3.push(S_ENDPGM);
    let prog_v3 = build(&words_v3, false);
    let plan_v3 = crate::cfg::plan(&prog_v3).expect("S5-v3 must plan");
    assert!(
        plan_v3
            .merges
            .iter()
            .any(|m| !m.carried.is_empty()),
        "S5-v3 carries non-header body value into J: {:?}",
        plan_v3.merges
    );
    let mod_v3 = emit_split("s5_v3_internal_join_carried", &prog_v3);
    assert_eq!(run_cfg_shader(&mod_v3, 0, 0), Some(60), "P -> S -> M");
    assert_eq!(run_cfg_shader(&mod_v3, 1, 0), Some(60), "P -> H -> S -> M");
    assert_eq!(
        run_cfg_shader(&mod_v3, 1, 1),
        Some(106),
        "P -> H -> LH -> body(s8=21) -> E1(30) -> J(51) -> After(56) -> M(106)"
    );
    assert_eq!(
        run_cfg_shader(&mod_v3, 1, 2),
        Some(81),
        "P -> H -> LH (2 iters, s8=22, s5=4) -> J(26) -> After(31) -> M(81)"
    );

    // S5 `to_return` (`join == None`): all arms end on their own `s_endpgm`.
    let mut words_ret = vec![
        s_mov_imm(5, 0),         //  0
        s_mov_imm(4, 0),         //  1
        s_cmp_eq_imm(0, 0),      //  2: P
        s_cbranch_scc1(9),       //  3: -> S (13)
        s_cmp_eq_imm(1, 0),      //  4: H
        s_cbranch_scc1(7),       //  5: -> S (13)
        s_cmp_eq_imm(0, 1),      //  6: LH
        s_cbranch_scc1(12),      //  7: -> E1 (20)? adjusted below
        s_add_u32_imm(5, 5, 2),  //  8: body
        s_add_u32_imm(4, 4, 1),  //  9
        s_cmp_lg_imm(4, 2),      // 10
        s_cbranch_scc1(-6),      // 11: -> LH (6)
        s_add_u32_imm(5, 5, 30), // 12: E2
    ];
    words_ret.extend(STORE_S5); // 13..16
    words_ret.push(S_ENDPGM); // 17
    let s_idx = words_ret.len(); // 18
    words_ret.push(s_add_u32_imm(5, 5, 10)); // S
    words_ret.extend(STORE_S5);
    words_ret.push(S_ENDPGM);
    let e1_idx = words_ret.len();
    words_ret.push(s_add_u32_imm(5, 5, 20)); // E1
    words_ret.extend(STORE_S5);
    words_ret.push(S_ENDPGM);
    words_ret[3] = s_cbranch_scc1((s_idx as i16) - 4);
    words_ret[5] = s_cbranch_scc1((s_idx as i16) - 6);
    words_ret[7] = s_cbranch_scc1((e1_idx as i16) - 8);
    let prog_ret = build(&words_ret, false);
    let plan_ret = crate::cfg::plan(&prog_ret).expect("S5 to_return must plan");
    assert!(plan_ret.merges.iter().any(|m| m.dispatch_x && m.to_return));
    let mod_ret = emit_split("s5_to_return_multi_exit_ladder", &prog_ret);
    assert_eq!(run_cfg_shader(&mod_ret, 0, 0), Some(10), "P -> S");
    assert_eq!(run_cfg_shader(&mod_ret, 2, 0), Some(10), "P -> H -> S");
    assert_eq!(
        run_cfg_shader(&mod_ret, 1, 1),
        Some(20),
        "P -> H -> LH -> E1"
    );
    assert_eq!(
        run_cfg_shader(&mod_ret, 2, 1),
        Some(34),
        "P -> H -> LH (2 iters) -> E2"
    );
}

#[test]
fn branches_s5_multi_exit_ladder_shaders_execute() {
    // Mirrors the S5-v1 and S5-v3 shaders in `crates/gantry-host/src/bin/branches.rs`
    // verbatim.
    let s5_v1_words: [u32; 25] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_000B, //  3: s_cbranch_scc1 -> S (15)
        0xBF06_8001, //  4: H: s_cmp_eq_u32 s1, 0
        0xBF85_0009, //  5: s_cbranch_scc1 -> S (15)
        0xBF06_8100, //  6: LH: s_cmp_eq_u32 s0, 1
        0xBF85_000B, //  7: s_cbranch_scc1 -> M (19)
        0x8005_8205, //  8: body: s_add_u32 s5, s5, 2
        0x8004_8104, //  9: s_add_u32 s4, s4, 1
        0xBF06_8101, // 10: s_cmp_eq_u32 s1, 1
        0xBF85_0005, // 11: s_cbranch_scc1 -> E1 (17)
        0xBF07_8204, // 12: s_cmp_lg_u32 s4, 2
        0xBF85_FFF8, // 13: s_cbranch_scc1 -> LH (6)
        0xBF82_0004, // 14: s_branch -> M (19)
        0x8005_8A05, // 15: S: s_add_u32 s5, s5, 10
        0xBF82_0002, // 16: s_branch -> M (19)
        0x8005_9405, // 17: E1: s_add_u32 s5, s5, 20
        0xBF82_0000, // 18: s_branch -> M (19)
        0x8005_B205, // 19: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 20: v_mov_b32 v0, s5
        0x7E02_0280, // 21: v_mov_b32 v1, 0
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let prog_v1 = build(&s5_v1_words, false);
    let mod_v1 = emit_split("branches_s5_v1", &prog_v1);
    assert_eq!(run_cfg_shader(&mod_v1, 0, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v1, 2, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v1, 1, 1), Some(50));
    assert_eq!(run_cfg_shader(&mod_v1, 2, 1), Some(72));
    assert_eq!(run_cfg_shader(&mod_v1, 2, 2), Some(54));

    let s5_v3_words: [u32; 28] = [
        0xBE85_0380, //  0: s_mov_b32 s5, 0
        0xBE84_0380, //  1: s_mov_b32 s4, 0
        0xBE88_0380, //  2: s_mov_b32 s8, 0
        0xBF06_8000, //  3: P: s_cmp_eq_u32 s0, 0
        0xBF85_000F, //  4: s_cbranch_scc1 -> S (20)
        0xBF06_8001, //  5: H: s_cmp_eq_u32 s1, 0
        0xBF85_000D, //  6: s_cbranch_scc1 -> S (20)
        0x8004_8104, //  7: LH: s_add_u32 s4, s4, 1
        0xBF82_0000, //  8: s_branch -> body (9)
        0x8008_9404, //  9: body: s_add_u32 s8, s4, 20 (carried!)
        0xBF06_8101, // 10: s_cmp_eq_u32 s1, 1
        0xBF85_0004, // 11: s_cbranch_scc1 -> E1 (16)
        0x8005_8205, // 12: body2: s_add_u32 s5, s5, 2
        0xBF07_8204, // 13: s_cmp_lg_u32 s4, 2
        0xBF85_FFF8, // 14: s_cbranch_scc1 -> LH (7)
        0xBF82_0002, // 15: s_branch -> J (18)
        0x8005_9E05, // 16: E1: s_add_u32 s5, s5, 30
        0xBF82_0000, // 17: s_branch -> J (18)
        0x8005_0805, // 18: J: s_add_u32 s5, s5, s8
        0xBF82_0002, // 19: s_branch -> M (22)
        0x8005_8A05, // 20: S: s_add_u32 s5, s5, 10
        0xBF82_0000, // 21: s_branch -> M (22)
        0x8005_B205, // 22: M: s_add_u32 s5, s5, 50
        0x7E00_0205, // 23: v_mov_b32 v0, s5
        0x7E02_0280, // 24: v_mov_b32 v1, 0
        0xDC70_8000, // 25: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 26
        0xBF81_0000, // 27: s_endpgm
    ];
    let prog_v3 = build(&s5_v3_words, false);
    let mod_v3 = emit_split("branches_s5_v3_carried", &prog_v3);
    assert_eq!(run_cfg_shader(&mod_v3, 0, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v3, 1, 0), Some(60));
    assert_eq!(run_cfg_shader(&mod_v3, 1, 1), Some(101));
    assert_eq!(run_cfg_shader(&mod_v3, 1, 2), Some(76));
}

#[test]
fn deferred_loop_header_and_shared_bare_end_execute() {
    const BASE: u64 = 0x1000_0000;

    // 1. Verbatim mirror of `bin/branches.rs` CFG-3 Program 27:
    //    deferred breaking loop header with unconditional latch `T`.
    let deferred_hdr_words: [u32; 25] = [
        0xBE84_0380, //  0: s_mov_b32 s4, 0
        0xBE85_0380, //  1: s_mov_b32 s5, 0
        0xBF0A_8204, //  2: H: s_cmp_lt_u32 s4, 2
        0xBF85_0007, //  3: s_cbranch_scc1 -> B (11)
        0xBF06_8000, //  4: A: s_cmp_eq_u32 s0, 0
        0xBF85_000A, //  5: s_cbranch_scc1 -> M (16)
        0x8005_8505, //  6: A2: s_add_u32 s5, s5, 5
        0xBF06_8304, //  7: s_cmp_eq_u32 s4, 3
        0xBF85_0007, //  8: s_cbranch_scc1 -> M (16)
        0x8004_8104, //  9: T: s_add_u32 s4, s4, 1 (unconditional latch)
        0xBF82_FFF7, // 10: s_branch -> H (2)
        0x8005_8A05, // 11: B: s_add_u32 s5, s5, 10
        0xBF06_8001, // 12: s_cmp_eq_u32 s1, 0
        0xBF85_FFFB, // 13: s_cbranch_scc1 -> T (9)
        0x8005_0105, // 14: B2: s_add_u32 s5, s5, s1
        0xBF82_FFF9, // 15: s_branch -> T (9)
        0x7E00_0205, // 16: M: v_mov_b32 v0, s5
        0x7E02_0280, // 17: v_mov_b32 v1, 0
        0xDC70_8000, // 18: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 19
        0x7E00_0204, // 20: v_mov_b32 v0, s4
        0x7E02_0284, // 21: v_mov_b32 v1, 4
        0xDC70_8000, // 22: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 23
        0xBF81_0000, // 24: s_endpgm
    ];
    let prog_hdr = build(&deferred_hdr_words, false);
    let plan_hdr = crate::cfg::plan(&prog_hdr).expect("deferred breaking loop header");
    let h = plan_hdr.loops[0].header;
    assert!(plan_hdr.header_body[h].is_some());
    assert!(plan_hdr.ladder_at[h].is_some());
    let mod_hdr = emit_split("branches_demo_deferred_header", &prog_hdr);
    assert_split_headers(&mod_hdr);
    for (s0, s1, exp_s5, exp_s4) in [(0, 0, 20, 2), (0, 3, 26, 2), (1, 0, 30, 3), (1, 3, 36, 3)] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&mod_hdr.words, &mut env);
        assert_eq!(
            (
                env.memory.get(&BASE).copied(),
                env.memory.get(&(BASE + 4)).copied()
            ),
            (Some(exp_s5), Some(exp_s4)),
            "deferred header s0={s0}, s1={s1}"
        );
    }

    // 2. Multi-exit deferred loop header whose arms meet only at the virtual
    //    exit (`0 -> H; H -> {B2, B5}; B2 -> {B6, B3}; B3 -> {B4, B7}; B4 -> H; B5 -> B4`).
    let multi_exit_hdr_words = [
        s_mov_imm(4, 0),          //  0: s4 = 0
        s_mov_imm(5, 0),          //  1: s5 = 0
        0xBF06_0400,              //  2: H: s_cmp_eq_u32 s0, s4
        s_cbranch_scc1(8),        //  3: -> B5 (12)
        s_add_u32_imm(5, 5, 10),  //  4: B2: s5 += 10
        s_cmp_eq_imm(1, 0),       //  5
        s_cbranch_scc1(7),        //  6: -> B6 (14)
        s_add_u32_imm(5, 5, 2),   //  7: B3: s5 += 2
        0xBF09_8104,              //  8: s_cmp_ge_u32 s4, 1
        s_cbranch_scc1(10),       //  9: -> B7 (20)
        s_add_u32_imm(4, 4, 1),   // 10: B4: s4 += 1
        s_branch(-10),            // 11: -> H (2)
        s_add_u32_imm(5, 5, 30),  // 12: B5: s5 += 30
        s_branch(-4),             // 13: -> B4 (10)
        s_add_u32_imm(5, 5, 1),   // 14: B6 (End1): s5 += 1
        STORE_S5[0],              // 15
        STORE_S5[1],              // 16
        STORE_S5[2],              // 17
        STORE_S5[3],              // 18
        S_ENDPGM,                 // 19
        s_add_u32_imm(5, 5, 5),   // 20: B7 (End2): s5 += 5
        STORE_S5[0],              // 21
        STORE_S5[1],              // 22
        STORE_S5[2],              // 23
        STORE_S5[3],              // 24
        S_ENDPGM,                 // 25
    ];
    let prog_me_hdr = build(&multi_exit_hdr_words, false);
    let plan_me_hdr = crate::cfg::plan(&prog_me_hdr).expect("multi-exit deferred header");
    assert!(plan_me_hdr.header_body[plan_me_hdr.loops[0].header].is_some());
    assert!(plan_me_hdr.ladder_at[plan_me_hdr.loops[0].header].is_some());
    let mod_me_hdr = emit_split("deferred_loop_header_multi_exit", &prog_me_hdr);
    assert_split_headers(&mod_me_hdr);
    assert_eq!(run_cfg_shader(&mod_me_hdr, 0, 0), Some(41), "B5 -> B4 -> B2 -> B6");
    assert_eq!(run_cfg_shader(&mod_me_hdr, 0, 1), Some(47), "B5 -> B4 -> B2 -> B3 -> B7");
    assert_eq!(run_cfg_shader(&mod_me_hdr, 1, 0), Some(11), "B2 -> B6");
    assert_eq!(run_cfg_shader(&mod_me_hdr, 1, 1), Some(59), "B2 -> B3 -> B4 -> B5 -> B4 -> B2 -> B3 -> B7");

    // 3. EXEC-branch deferred loop header tested across all 32 wave lanes.
    let exec_hdr_words = [
        0x3404_0082,              //  0: v_lshlrev_b32 v2, 2, v0
        0x7E02_0280,              //  1: v_mov_b32 v1, 0
        0xBE8C_047E,              //  2: s_mov_b64 s[12:13], exec
        s_mov_imm(4, 0),          //  3: s4 = 0
        0xBE8E_047E,              //  4: H: s_mov_b64 s[14:15], exec
        0x7DA4_0002,              //  5: v_cmpx_eq_u32 s2, v0
        0xBF88_0006,              //  6: s_cbranch_execz -> B_none (13)
        s_cmp_eq_imm(4, 3),       //  7: A: if (s4 == 3) break
        s_cbranch_scc1(9),        //  8: -> Exit (18)
        0x4A02_028A,              //  9: v_add_nc_u32 v1, 10, v1
        0xBEFE_040E,              // 10: s_mov_b64 exec, s[14:15]
        s_add_u32_imm(4, 4, 1),   // 11: L: s4 += 1
        s_branch(-9),             // 12: -> H (4)
        0xBEFE_040E,              // 13: B_none: s_mov_b64 exec, s[14:15]
        s_cmp_eq_imm(4, 2),       // 14: if (s4 == 2) break
        s_cbranch_scc1(2),        // 15: -> Exit (18)
        0x4A02_0281,              // 16: v_add_nc_u32 v1, 1, v1
        s_branch(-7),             // 17: -> L (11)
        0xBEFE_040C,              // 18: Exit: s_mov_b64 exec, s[12:13]
        0xDC70_8000,              // 19: global_store_dword v2, v1, s[0:1]
        0x0000_0102,              // 20
        S_ENDPGM,                 // 21
    ];
    let prog_exec_hdr = build(&exec_hdr_words, false);
    let plan_exec_hdr = crate::cfg::plan(&prog_exec_hdr).expect("exec deferred header");
    assert!(plan_exec_hdr.header_body[plan_exec_hdr.loops[0].header].is_some());
    let mod_exec_hdr =
        emit_compute(&prog_exec_hdr, &thread_id_io(&prog_exec_hdr), 3, [32, 1, 1])
            .expect("emit exec deferred header");
    dump_module("deferred_loop_header_exec_wave", &mod_exec_hdr.words);
    assert_eq!(mod_exec_hdr.required_subgroup_size, Some(32));
    assert_split_headers(&mod_exec_hdr);
    for (key, lane12, other) in [(12u32, 30u32, 0u32), (1000, 2, 2)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_exec_hdr.words, &[0x1000, 0, key], 32, &mut mem);
        for lane in 0..32u64 {
            let expected = if lane == 12 { lane12 } else { other };
            assert_eq!(
                mem.get(&(0x1000 + lane * 4)),
                Some(&expected),
                "exec deferred header key={key} lane={lane}"
            );
        }
    }

    // 4. Verbatim mirror of `bin/branches.rs` CFG-3 Program 28:
    //    two separated short-circuit early-return ladders across a synthetic
    //    loop sharing one bare `s_endpgm`.
    let shared_end_words: [u32; 41] = [
        0xBE84_0380, //  0: s_mov_b32 s4, 0
        0xBE85_0380, //  1: s_mov_b32 s5, 0
        0xBF06_8000, //  2: P: s_cmp_eq_u32 s0, 0
        0xBF85_0006, //  3: s_cbranch_scc1 -> SynthHdr (10)
        0x8005_8A05, //  4: L1_a: s_add_u32 s5, s5, 10
        0xBF06_8001, //  5: s_cmp_eq_u32 s1, 0
        0xBF85_0021, //  6: s_cbranch_scc1 -> E_ret (40)
        0x8005_9405, //  7: L1_b: s_add_u32 s5, s5, 20
        0xBF06_8100, //  8: s_cmp_eq_u32 s0, 1
        0xBF85_001E, //  9: s_cbranch_scc1 -> E_ret (40)
        0x8004_8104, // 10: SynthHdr: s_add_u32 s4, s4, 1
        0xBF07_8204, // 11: s_cmp_lg_u32 s4, 2
        0xBF85_0002, // 12: s_cbranch_scc1 -> Latch (15)
        0x8004_8004, // 13: ExitA: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0005, // 14: s_branch -> L2_a (20)
        0xBF06_8200, // 15: Latch: s_cmp_eq_u32 s0, 2
        0xBF85_0001, // 16: s_cbranch_scc1 -> ExitB (18)
        0xBF82_FFF8, // 17: Back: s_branch -> SynthHdr (10)
        0x8004_8004, // 18: ExitB: s_add_u32 s4, s4, 0 (non-empty exit block)
        0xBF82_0000, // 19: s_branch -> L2_a (20)
        0x8005_8105, // 20: L2_a: s_add_u32 s5, s5, 1
        0xBF06_8101, // 21: s_cmp_eq_u32 s1, 1
        0xBF85_0011, // 22: s_cbranch_scc1 -> E_ret (40)
        0x8005_8205, // 23: L2_b: s_add_u32 s5, s5, 2
        0xBF06_8200, // 24: s_cmp_eq_u32 s0, 2
        0xBF85_000E, // 25: s_cbranch_scc1 -> E_ret (40)
        0xBF06_8301, // 26: M_end: s_cmp_eq_u32 s1, 3
        0xBF85_0002, // 27: s_cbranch_scc1 -> ArmA (30)
        0x8005_A805, // 28: ArmB: s_add_u32 s5, s5, 40
        0xBF82_0001, // 29: s_branch -> End2 (31)
        0x8005_B205, // 30: ArmA: s_add_u32 s5, s5, 50
        0x7E00_0205, // 31: End2: v_mov_b32 v0, s5
        0x7E02_0280, // 32: v_mov_b32 v1, 0
        0xDC70_8000, // 33: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 34
        0x7E00_0204, // 35: v_mov_b32 v0, s4
        0x7E02_0284, // 36: v_mov_b32 v1, 4
        0xDC70_8000, // 37: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 38
        0xBF81_0000, // 39: s_endpgm
        0xBF81_0000, // 40: E_ret: s_endpgm
    ];
    let prog_shared = build(&shared_end_words, false);
    let plan_shared = crate::cfg::plan(&prog_shared).expect("shared bare end");
    let e_ret = prog_shared
        .blocks
        .iter()
        .position(|b| b.offset == 40 * 4)
        .expect("E_ret block");
    assert_eq!(plan_shared.in_ladder[e_ret], None);
    assert!(
        plan_shared
            .ladders
            .iter()
            .filter(|l| l.steps.contains(&crate::cfg::LadderStep::Return(e_ret)))
            .count()
            == 2
    );
    let mod_shared = emit_split("branches_demo_shared_bare_end", &prog_shared);
    for (s0, s1, exp) in [
        (0, 0, Some((43, 2))),
        (0, 3, Some((53, 2))),
        (0, 1, None),
        (2, 0, None),
        (3, 0, None),
        (1, 2, None),
        (3, 2, Some((73, 2))),
        (3, 3, Some((83, 2))),
    ] {
        let mut env = cfg_interp::Env {
            push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
            ..Default::default()
        };
        cfg_interp::run(&mod_shared.words, &mut env);
        let got = env
            .memory
            .get(&BASE)
            .copied()
            .zip(env.memory.get(&(BASE + 4)).copied());
        assert_eq!(got, exp, "shared bare end s0={s0}, s1={s1}");
    }

    // 5. Non-empty shared epilogue closure expansion (`S4` `while m < n`).
    let mut epi_words = vec![
        s_mov_imm(5, 0),          //  0
        s_cmp_eq_imm(0, 0),       //  1: P
        s_cbranch_scc1(10),       //  2: -> Epi (13)
        s_add_u32_imm(5, 5, 10),  //  3: B1
        s_cmp_eq_imm(1, 0),       //  4
        s_cbranch_scc1(13),       //  5: -> End_early (19)
        s_add_u32_imm(5, 5, 40),  //  6: M: s5 += 40
        s_cmp_eq_imm(1, 1),       //  7
        s_cbranch_scc1(3),        //  8: -> ArmA (12)
        s_add_u32_imm(5, 5, 30),  //  9: ArmB
        s_branch(2),              // 10: -> Epi (13)
        s_add_u32_imm(5, 5, 20),  // 11: ArmA (adjusted below)
    ];
    epi_words[11] = s_add_u32_imm(5, 5, 20);
    epi_words[8] = s_cbranch_scc1(2); // 8+1+2 = 11 (ArmA)
    epi_words[10] = s_branch(1); // 10+1+1 = 12 (Epi)
    epi_words[2] = s_cbranch_scc1(9); // 2+1+9 = 12 (Epi)
    epi_words[5] = s_cbranch_scc1(12); // 5+1+12 = 18 (End_early)
    epi_words.extend([s_add_u32_imm(5, 5, 1)]); // 12: Epi
    epi_words.extend(STORE_S5); // 13..16
    epi_words.push(S_ENDPGM); // 17
    epi_words.push(s_add_u32_imm(5, 5, 7)); // 18: End_early
    epi_words.extend(STORE_S5); // 19..22
    epi_words.push(S_ENDPGM); // 23
    let prog_epi = build(&epi_words, false);
    let mod_epi = emit_split("s4_non_empty_shared_epilogue_closure", &prog_epi);
    assert_eq!(run_cfg_shader(&mod_epi, 0, 0), Some(1), "P -> Epi");
    assert_eq!(run_cfg_shader(&mod_epi, 1, 0), Some(17), "B1 -> End_early");
    assert_eq!(run_cfg_shader(&mod_epi, 1, 1), Some(71), "B1 -> M -> ArmA -> Epi");
    assert_eq!(run_cfg_shader(&mod_epi, 1, 2), Some(81), "B1 -> M -> ArmB -> Epi");

    // 6. Kept refusal: deferred header whose body contains an unallowed
    //    multi-exit inner synthetic loop stays `"selection in a loop header"`.
    let unladderable_hdr_words = [
        s_cmp_eq_imm(0, 0), //  0: 0 -> {H (2), End (14)}
        s_cbranch_scc1(12), //  1: -> End (14)
        s_cmp_eq_imm(1, 0), //  2: H (1) -> {2 (4), 3 (7)}
        s_cbranch_scc1(3),  //  3: -> 3 (7)
        s_cmp_eq_imm(0, 1), //  4: 2 -> {6 (13), End (14)}
        s_cbranch_scc1(8),  //  5: -> End (14)
        s_branch(6),        //  6: -> 6 (13)
        s_cmp_eq_imm(1, 1), //  7: 3 (inner H) -> {4 (9), 5 (12)}
        s_cbranch_scc1(3),  //  8: -> 5 (12)
        s_cmp_eq_imm(0, 2), //  9: 4 (inner latch) -> {End (14), 3 (7)}
        s_cbranch_scc1(3),  // 10: -> End (14)
        s_branch(-5),       // 11: -> 3 (7)
        s_branch(0),        // 12: 5 -> 6 (13)
        s_branch(-12),      // 13: 6 -> H (2)
        S_ENDPGM,           // 14: End
    ];
    let prog_h_refuse = build(&unladderable_hdr_words, false);
    assert_eq!(
        compute_refusal(&prog_h_refuse, 2),
        "loop exit dispatch does not nest"
    );
}

#[test]
fn uninit_entry_input_phi_arms_translate_and_refuse_masks() {
    // 1. Compute correlated conditional-init SGPR (`s4`) and VGPR (`v2`) phi
    //    when `!keeps_old`: arm 1 skips writing both so `ir::build` puts the
    //    uninitialized entry `program.inputs` values in the merge phi.
    let compute_words = [
        0x3402_0082u32, //  0: v_lshlrev_b32 v1, 2, v0
        0xBF06_8002,    //  1: s_cmp_eq_u32 s2, 0
        0xBF85_0004,    //  2: s_cbranch_scc1 -> 7
        0xBE84_03AA,    //  3: s_mov_b32 s4, 42
        0x7E04_028D,    //  4: v_mov_b32 v2, 13
        0xBE85_0381,    //  5: s_mov_b32 s5, 1
        0xBF82_0001,    //  6: s_branch -> 8
        0xBE85_0380,    //  7: s_mov_b32 s5, 0 (s4, v2 uninit entry arm)
        0xBF06_8005,    //  8: s_cmp_eq_u32 s5, 0
        0x8506_0489,    //  9: s_cselect_b32 s6, 9, s4
        0xBF85_0002,    // 10: s_cbranch_scc1 -> 13
        0x4A06_0406,    // 11: v_add_nc_u32 v3, s6, v2
        0xBF82_0001,    // 12: s_branch -> 14
        0x7E06_0206,    // 13: v_mov_b32 v3, s6
        0xDC70_8000,    // 14: global_store_dword v1, v3, s[0:1]
        0x0000_0301,    // 15
        S_ENDPGM,       // 16
    ];
    let prog_c = build(&compute_words, false);
    assert!(
        prog_c
            .inputs
            .iter()
            .any(|&(r, _)| r == crate::ir::Reg::S(4)),
        "expected uninit entry s4 input"
    );
    assert!(
        prog_c
            .inputs
            .iter()
            .any(|&(r, _)| r == crate::ir::Reg::V(2)),
        "expected uninit entry v2 input"
    );
    let mod_c = emit_compute(&prog_c, &thread_id_io(&prog_c), 3, [4, 1, 1])
        .expect("compute uninit entry SGPR/VGPR phi translates");
    dump_module("uninit_entry_phi_compute", &mod_c.words);
    for (key, expected) in [(0u32, 9u32), (1, 55)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_c.words, &[0x1000, 0, key], 4, &mut mem);
        let got: Vec<u32> = (0..4u64).map(|l| mem[&(0x1000 + l * 4)]).collect();
        assert_eq!(got, [expected; 4], "compute uninit entry phi key={key}");
    }

    // 2. Fragment correlated conditional-init SGPR (`s4`: `4.0f` literal bits
    //    on arm 1 vs uninit `Ty::U32` entry arm) lowers to `0u` on arm 2.
    let frag_words = [
        0xBF06_8000u32, // 0: s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // 1: s_cbranch_scc1 -> 4
        0xBE84_03F6,    // 2: s_mov_b32 s4, 4.0
        0xBF82_0001,    // 3: s_branch -> 5
        0xBE85_0380,    // 4: s_mov_b32 s5, 0 (s4 uninit entry arm)
        0x7E00_0204,    // 5: v_mov_b32 v0, s4
        0xF800_180F,    // 6: exp mrt0 v0, v0, v0, v0 done vm
        0x0000_0000,    // 7
        S_ENDPGM,       // 8
    ];
    let prog_f = build(&frag_words, false);
    let root1 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(1)], false)
        .expect("root1");
    let bind1 = [(
        0u8,
        crate::spirv::SgprBinding::Constant { field: 0, dword: 0 },
    )];
    let mod_f = emit_fragment_root(&prog_f, &no_io(), &root1, &bind1)
        .expect("fragment uninit entry SGPR phi translates");
    dump_module("uninit_entry_phi_fragment", &mod_f.words);
    for (s0, expected) in [(0u32, 0u32), (1, 4.0f32.to_bits())] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave(&mod_f.words, &[s0], 4, &mut mem, &[]);
        assert_eq!(out[&(30, 0)], vec![expected; 4], "fragment s0={s0}");
    }

    // 3. Ladder (`ladder.rs`) short-circuit CFG with uninitialized entry `s4` arm.
    let ladder_words = [
        s_cmp_eq_imm(0, 0),     //  0: B0 -> {B1 (2), Y (6)} (`s4` uninit!)
        s_cbranch_scc0(4),      //  1 -> 6 (Y)
        s_mov_imm(4, 20),       //  2: B1: s4 = 20
        s_cmp_eq_imm(1, 0),     //  3
        s_cbranch_scc0(1),      //  4 -> 6 (Y)
        s_branch(2),            //  5 -> 8 (X)
        s_add_u32_imm(5, 4, 1), //  6: Y: s5 = s4 + 1 (phi s4 = [B0:entry, B1:20])
        s_branch(1),            //  7 -> 9 (M)
        s_mov_imm(5, 60),       //  8: X: s5 = 60
        s_add_u32_imm(6, 5, 7), //  9: M: s6 = s5 + 7
        0x7E00_0206,            // 10: v_mov_b32 v0, s6
        0x7E02_0280,            // 11: v_mov_b32 v1, 0
        0xDC70_8000,            // 12: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 13
        S_ENDPGM,               // 14
    ];
    let prog_l = build(&ladder_words, false);
    let plan_l = crate::cfg::plan(&prog_l).expect("structured ladder");
    assert_eq!(plan_l.ladders.len(), 1);
    let mod_l = emit_compute(&prog_l, &no_io(), 4, [1, 1, 1]).expect("ladder uninit phi");
    dump_module("uninit_entry_phi_ladder", &mod_l.words);
    assert_eq!(run_cfg_shader(&mod_l, 0, 0), Some(67));
    assert_eq!(run_cfg_shader(&mod_l, 0, 1), Some(28));
    assert_eq!(run_cfg_shader(&mod_l, 1, 0), Some(8));

    // 4. Negative: non-entry undefined phi argument still refuses.
    let mut bad_non_entry = build(
        &[
            0xBF06_8000,
            0xBF85_0002,
            0xBE84_0385,
            0xBF82_0001,
            0xBE84_0389,
            0x7E00_0204,
            0x7E02_0280,
            0xDC70_8000,
            0x0002_0001,
            S_ENDPGM,
        ],
        false,
    );
    let join_idx = bad_non_entry
        .blocks
        .iter()
        .position(|b| !b.phis.is_empty())
        .expect("join phi");
    bad_non_entry.blocks[join_idx].phis[0].args[0] = crate::ir::Value(999_999);
    assert_eq!(
        compute_refusal(&bad_non_entry, 4),
        "phi argument is undefined"
    );

    // 5. Negative: `Ty::Bool` mask phi (`vcc_lo` without `keeps_old`) with an
    //    uninitialized entry arm refuses.
    let vcc_mask_phi_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0xBF06_8000,    // s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // s_cbranch_scc1 -> skip vcc_lo
        0x7D84_0080,    // v_cmp_eq_u32 vcc_lo, 0, v0
        0xBF82_0001,    // s_branch -> join
        0xBE85_0380,    // s_mov_b32 s5, 0
        0x7E02_0281,    // v_mov_b32 v1, 1
        0x7E04_0282,    // v_mov_b32 v2, 2
        0x0206_0501,    // v_cndmask_b32 v3, v1, v2, vcc
        0x7E08_0280,    // v_mov_b32 v4, 0
        0xDC70_8000,    // global_store_dword v4, v3, s[2:3]
        0x0002_0304,
        S_ENDPGM,
    ];
    let prog_vcc_mask = build(&vcc_mask_phi_words, false);
    assert_eq!(
        compute_refusal(&prog_vcc_mask, 4),
        "phi argument is undefined"
    );

    // 6. Negative: promoted `Ty::Bool` ordinary-SGPR mask phi (`s4`) with an
    //    uninitialized entry arm refuses in Fragment.
    let sgpr_mask_phi_words = [
        0xBF06_8000u32, // s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // s_cbranch_scc1 -> skip s4
        0x8704_C17E,    // s_and_b32 s4, exec_lo, -1 (Ty::Bool)
        0xBF82_0001,    // s_branch -> join
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xBE86_3C04,    // s_and_saveexec_b32 s6, s4 (promotes phi(s4) -> Ty::Bool)
        0x7E00_02F2,    // v_mov_b32 v0, 1.0
        0xF800_180F,    // exp mrt0 v0, v0, v0, v0 done vm
        0x0000_0000,
        S_ENDPGM,
    ];
    let prog_sgpr_mask = build(&sgpr_mask_phi_words, false);
    let err_sgpr_mask = emit_fragment_root(&prog_sgpr_mask, &no_io(), &root1, &bind1)
        .expect_err("Ty::Bool promoted SGPR phi with uninit entry arm must refuse");
    assert!(
        matches!(
            err_sgpr_mask,
            ShaderError::Unsupported {
                what: "phi argument is undefined" | "phi argument is not defined" | "phi mask",
                ..
            }
        ),
        "unexpected error for Ty::Bool uninit entry phi: {err_sgpr_mask:?}"
    );
}

#[test]
fn wave64_fragment_vcc_lo_scratch_and_mask_refusal() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let root1 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(1)], false)
        .expect("root1");
    let bind1 = [(
        0u8,
        crate::spirv::SgprBinding::Constant { field: 0, dword: 0 },
    )];

    // 1. Wave64 Fragment shader: `s_add_i32 vcc_lo, s0, 0x4c` and `s_or_b32
    //    vcc_lo, vcc_lo, 3` as ordinary 32-bit integer scratch feeding
    //    `quad_perm:[1,1,1,1] fi:1`.
    let dpp_words = [
        sop1(0x04, 12, 126),           // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126),          // s_wqm_b64 exec, exec
        sop2(0x02, 106, 0, 255),       // s_add_i32 vcc_lo, s0, 0x4c
        0x4C,                          // literal 0x4c
        sop2(0x10, 106, 106, 128 + 3), // s_or_b32 vcc_lo, vcc_lo, 3
        vop1(0x01, 2, 106),            // v_mov_b32 v2, vcc_lo
        0x7E06_02FA,                   // v_mov_b32_dpp v3, v2 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 2),
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xF800_180F,              // exp mrt0 v3, v3, v3, v3 done vm
        0x0303_0303,
        S_ENDPGM,
    ];
    let prog_dpp = build(&dpp_words, true);
    let mod_dpp = emit_fragment_root(&prog_dpp, &no_io(), &root1, &bind1)
        .expect("wave64 vcc_lo scalar scratch into quad_perm translates");
    dump_module("wave64_vcc_lo_scratch_quad_perm", &mod_dpp.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage_wave(&mod_dpp.words, &[0x100], 4, &mut mem, &[]);
    assert_eq!(out[&(30, 0)], vec![0x14F; 4]);

    // 2. Wave64 Fragment shader: `s_add_i32 vcc_lo, s16, 0x4c` + `s_or_b32`
    //    feeding a narrowed implicit `image_sample`.
    let root20 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(20)], false)
        .expect("root20");
    let bind20: Vec<(u8, crate::spirv::SgprBinding)> = (0..20)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let sample_words = [
        sop1(0x04, 12, 126),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126),     // s_wqm_b64 exec, exec
        sop2(0x02, 106, 16, 255), // s_add_i32 vcc_lo, s16, 0x4c
        0x4C,
        sop2(0x10, 106, 106, 128 + 3), // s_or_b32 vcc_lo, vcc_lo, 3
        vop1(0x06, 4, 106),            // v_cvt_f32_u32 v4, vcc_lo
        vop1(0x01, 5, 240),            // v_mov_b32 v5, 0.5
        vopc(0x14, 255, 4),            // v_cmpx_gt_f32 1000.0, v4 (narrow EXEC)
        1000.0f32.to_bits(),
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        0x0040_0604,
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xF800_180F,              // exp mrt0 v6, v6, v6, v6 done vm
        0x0606_0606,
        S_ENDPGM,
    ];
    let prog_sample = build(&sample_words, true);
    let mod_sample = emit_fragment_root(&prog_sample, &no_io(), &root20, &bind20)
        .expect("wave64 vcc_lo scalar scratch into masked image_sample translates");
    dump_module("wave64_vcc_lo_scratch_image_sample", &mod_sample.words);

    // 3. Negative: genuine `Ty::Bool` VCC mask write (`s_and_b64 vcc, vcc, exec`)
    //    from an unfaithful compare (`v_mbcnt_lo`) still refuses `dpp helper lane`.
    let bad_vcc_mask_words = [
        sop1(0x04, 12, 126),  // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126), // s_wqm_b64 exec, exec
        0xD765_0000,          // v_mbcnt_lo_u32_b32 v0, -1, 0 (unfaithful)
        0x0001_00C1,
        vopc(0xC2, 128, 0), // v_cmp_eq_u32 vcc, 0, v0 (unfaithful Ty::Bool vcc)
        sop2(0x0F, 106, 106, 126), // s_and_b64 vcc, vcc, exec (genuine mask SOP)
        vop1(0x01, 1, 128 + 1), // v_mov_b32 v1, 1
        vop1(0x01, 3, 128 + 2), // v_mov_b32 v3, 2
        0x0204_0701,        // v_cndmask_b32 v2, v1, v3, vcc
        0x7E08_02FA,        // v_mov_b32_dpp v4, v2 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 2),
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xF800_180F,
        0x0404_0404,
        S_ENDPGM,
    ];
    let prog_bad = build(&bad_vcc_mask_words, true);
    let err_bad = emit_fragment_root(&prog_bad, &no_io(), &root1, &bind1)
        .expect_err("unfaithful Ty::Bool VCC mask must refuse DPP");
    assert_eq!(
        err_bad,
        ShaderError::Unsupported {
            offset: 36,
            what: "dpp helper lane",
        }
    );
}

#[test]
fn fragment_wqm_waterfall_grant_feeds_masked_image_sample() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let s_cbranch_execz = |rel: i32| 0xBF88_0000 | ((rel as u32) & 0xFFFF);
    let s_cbranch_execnz = |rel: i32| 0xBF89_0000 | ((rel as u32) & 0xFFFF);

    const OUT: u64 = 0x2000;
    const OLD_BITS: u32 = 7.0f32.to_bits();
    const COORDS: [f32; 8] = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75];
    const LEVEL_WORD: [u32; 3] = [111, 222, 333];

    let root20 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(20)], false)
        .expect("root20");
    let bind20: Vec<(u8, crate::spirv::SgprBinding)> = (0..20)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let bary_io = |p: &Program| -> Io {
        let mut inputs = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == crate::ir::Reg::V(reg)) {
                inputs.push((
                    v,
                    crate::io::Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: reg,
                    },
                ));
            }
        }
        Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        }
    };

    #[derive(Clone, Copy)]
    enum WaterfallSampleMode {
        Wide,
        ScopedQ,
        RefuseInLoop,
        RefuseUnsubsumedQ,
    }

    let build_waterfall_sample = |mode: WaterfallSampleMode| -> Vec<u32> {
        let narrow_q = matches!(
            mode,
            WaterfallSampleMode::ScopedQ | WaterfallSampleMode::RefuseUnsubsumedQ
        );
        let mut w = vec![
            sop1(0x04, 12, 126),   // s_mov_b64 s[12:13], exec
            sop1(0x0A, 126, 126),  // s_wqm_b64 exec, exec (WqmWide)
            vintrp(0, 4, 0, 0, 0), // v_interp_p1_f32 v4, v0, attr0.x
            vintrp(1, 4, 0, 0, 1), // v_interp_p2_f32 v4, v1, attr0.x
            vintrp(0, 5, 0, 1, 0), // v_interp_p1_f32 v5, v0, attr0.y
            vintrp(1, 5, 0, 1, 1), // v_interp_p2_f32 v5, v1, attr0.y
            vop2(0x08, 6, 255, 4), // v_mul_f32 v6, 4.0, v4
            4.0f32.to_bits(),
            vop1(0x07, 6, 256 + 6), // v_cvt_u32_f32 v6, v6 (per-lane waterfall key)
            vop1(0x01, 10, 255),    // v_mov_b32 v10, OLD_BITS
            OLD_BITS,
            vop1(0x01, 9, 256 + 5), // v_mov_b32 v9, v5
        ];
        let mut skip_execz_idx = None;
        if narrow_q {
            w.extend([
                sop1(0x04, 18, 126),     // s_mov_b64 s[18:19], exec (WqmWide)
                vopc(0x04, 242, 4),      // v_cmp_gt_f32 vcc, 1.0, v4 (quad 0)
                sop1(0x0A, 20, 106),     // s_wqm_b64 s[20:21], vcc (Q)
                sop2(0x0F, 20, 20, 126), // s_and_b64 s[20:21], s[20:21], exec (Q_and)
                sop1(0x04, 126, 20),     // s_mov_b64 exec, s[20:21]
            ]);
            skip_execz_idx = Some(w.len());
            w.push(0); // patched below to `s_cbranch_execz` -> restore entry EXEC
        } else {
            w.push(sop1(0x04, 20, 126)); // s_mov_b64 s[20:21], exec (WqmWide)
        }
        let loop_start = w.len();
        w.extend([
            vop1(0x02, 24, 256 + 6), // v_readfirstlane_b32 s24, v6
            vopc(0xC2, 24, 6),       // v_cmp_eq_u32 vcc, s24, v6
            sop1(0x24, 22, 106),     // s_and_saveexec_b64 s[22:23], vcc (M_iter)
            vop2(0x03, 8, 128, 4),   // v_add_f32 v8, 0.0, v4 (uninitialized before loop!)
        ]);
        if matches!(mode, WaterfallSampleMode::RefuseInLoop) {
            w.extend([
                0xF080_0F08, // image_sample inside loop_blocks under M_iter!
                0x0040_0A08,
            ]);
        }
        w.push(sop2(0x15, 126, 22, 126)); // s_andn2_b64 exec, s[22:23], exec
        let rel = (loop_start as i32) - (w.len() as i32) - 1;
        w.push(s_cbranch_execnz(rel));
        if !matches!(mode, WaterfallSampleMode::RefuseInLoop) {
            let post_restore = if matches!(mode, WaterfallSampleMode::RefuseUnsubsumedQ) {
                18 // WqmWide (wider than grant_scope Q_and in s[20:21])
            } else {
                20 // WqmWide or Q_and
            };
            w.extend([
                sop1(0x04, 126, post_restore),
                vopc(0x14, 255, 4), // v_cmpx_gt_f32 0.1, v4 (lane 0 only!)
                0.1f32.to_bits(),
                0xF080_0F08, // image_sample v[10:13], v[8:9], s[0:7], s[8:11]
                0x0040_0A08,
            ]);
        }
        let restore_entry_idx = w.len();
        if let Some(br_idx) = skip_execz_idx {
            w[br_idx] = s_cbranch_execz((restore_entry_idx - br_idx - 1) as i32);
        }
        w.extend([
            sop1(0x04, 126, 12),    // s_mov_b64 exec, s[12:13]
            vop2(0x08, 14, 255, 4), // v_mul_f32 v14, 64.0, v4
            64.0f32.to_bits(),
            vop1(0x07, 14, 256 + 14), // v_cvt_u32_f32 v14, v14
            0xDC70_8000,              // global_store_dword v14, v10, s[16:17]
            (16 << 16) | (10 << 8) | 14,
            S_ENDPGM,
        ]);
        w
    };

    for (label, mode) in [
        ("wqm_waterfall_image_sample_wide", WaterfallSampleMode::Wide),
        (
            "wqm_waterfall_image_sample_scoped_q",
            WaterfallSampleMode::ScopedQ,
        ),
    ] {
        let words = build_waterfall_sample(mode);
        let prog = build(&words, false);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root20, &bind20)
            .unwrap_or_else(|e| panic!("{label}: expected translation, got {e:?}"));
        dump_module(label, &module.words);
        let mut images = WaveImages::default();
        images.sampled_2d_mips.insert(
            1,
            vec![
                (64, 64, vec![[LEVEL_WORD[0], 0, 0, 0]; 64 * 64]),
                (32, 32, vec![[LEVEL_WORD[1], 0, 0, 0]; 32 * 32]),
                (16, 16, vec![[LEVEL_WORD[2], 0, 0, 0]; 16 * 16]),
            ],
        );
        let mut push = [0u32; 20];
        push[0] = 1;
        push[8] = 1;
        push[16] = OUT as u32;
        push[17] = (OUT >> 32) as u32;
        push[18] = 4096;
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = COORDS
            .iter()
            .map(|&u| vec![(30, 0, [u.to_bits(), u.to_bits(), 0, 0])])
            .collect();
        let mut memory = std::collections::BTreeMap::new();
        eval_spirv_stage_wave_images(&module.words, &push, &mut memory, &lane_inputs, &mut images);
        let got: Vec<u32> = (0..8u64)
            .map(|lane| {
                memory
                    .get(&(OUT + lane * 16))
                    .copied()
                    .unwrap_or(0xDEAD_BEEF)
            })
            .collect();
        let mut expected = vec![OLD_BITS; 8];
        expected[0] = LEVEL_WORD[2];
        assert_eq!(got, expected, "{label}");
    }

    for (label, mode) in [
        ("in_loop_masked_sample", WaterfallSampleMode::RefuseInLoop),
        (
            "unsubsumed_quad_masked_sample",
            WaterfallSampleMode::RefuseUnsubsumedQ,
        ),
    ] {
        let words = build_waterfall_sample(mode);
        let prog = build(&words, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root20, &bind20)
            .expect_err(&format!("{label}: must refuse"));
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "masked image sample helper lane",
                    ..
                }
            ),
            "{label}: unexpected error {err:?}"
        );
    }
}

#[test]
fn in_loop_all_exit_selection_with_inner_multi_exit_loop_executes() {
    // Issue #81: all-exit selection inside a synthetic multi-exit outer loop
    // where arm A exits to Continue(outer)/Merge(outer) and arm B contains an
    // inner multi-exit loop whose join exits to Continue(outer)/Merge(outer).
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(6, 0),         //  2: s6 = 0 (inner counter)
        s_add_u32_imm(4, 4, 1),  //  3: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E1
        s_cbranch_scc1(22),      //  5: -> E1 (28)
        s_cmp_eq_imm(0, 0),      //  6: SelH: if s0 == 0 goto ArmB else ArmA
        s_cbranch_scc1(4),       //  7: -> ArmB (12)
        s_add_u32_imm(5, 5, 1),  //  8: ArmA: s5 += 1
        s_cmp_eq_imm(1, 0),      //  9: if s1 == 0 goto E1
        s_cbranch_scc1(17),      // 10: -> E1 (28)
        s_branch(-9),            // 11: -> H (3)
        s_mov_imm(6, 0),         // 12: ArmB: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 13: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 14: if s6 == 2 goto I1
        s_cbranch_scc1(4),       // 15: -> I1 (20)
        s_add_u32_imm(5, 5, 10), // 16: IL: s5 += 10
        s_cmp_eq_imm(1, 0),      // 17: if s1 == 0 goto I2
        s_cbranch_scc1(3),       // 18: -> I2 (22)
        s_branch(-7),            // 19: -> IH (13)
        s_add_u32_imm(5, 5, 2),  // 20: I1: s5 += 2
        s_branch(2),             // 21: -> IJ (24)
        s_add_u32_imm(5, 5, 5),  // 22: I2: s5 += 5
        s_branch(0),             // 23: -> IJ (24)
        s_add_u32_imm(5, 5, 3),  // 24: IJ: s5 += 3
        s_cmp_eq_imm(4, 2),      // 25: if s4 == 2 goto E2
        s_cbranch_scc1(3),       // 26: -> E2 (30)
        s_branch(-25),           // 27: -> H (3)
        s_add_u32_imm(5, 5, 40), // 28: E1: s5 += 40
        s_branch(2),             // 29: -> J (32)
        s_add_u32_imm(5, 5, 60), // 30: E2: s5 += 60
        s_branch(0),             // 31: -> J (32)
    ];
    words.extend(STORE_S5); // 32..36
    words.push(S_ENDPGM); // 36
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.merges.iter().any(|m| m.selection_x && m.to_unreachable),
        "expected to_unreachable synthetic selection merge: {:?}",
        plan.merges
    );
    let module = emit_split("in_loop_all_exit_sel_inner_multi_exit", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for synthetic selection merge"
    );
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(41));
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(42));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(96));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(90));
}

#[test]
fn in_loop_all_exit_selection_in_ordinary_loop_executes() {
    // Issue #81: all-exit selection inside an ordinary single-exit loop.
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_add_u32_imm(4, 4, 1),  //  2: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  3: if s4 == 3 goto M
        s_cbranch_scc1(8),       //  4: -> M (13)
        s_cmp_eq_imm(0, 0),      //  5: SelH: if s0 == 0 goto ArmB else ArmA
        s_cbranch_scc1(2),       //  6: -> ArmB (9)
        s_add_u32_imm(5, 5, 1),  //  7: ArmA: s5 += 1; continue
        s_branch(-7),            //  8: -> H (2)
        s_add_u32_imm(5, 5, 10), //  9: ArmB: s5 += 10; if s1 == 0 break else continue
        s_cmp_eq_imm(1, 0),      // 10
        s_cbranch_scc1(1),       // 11: -> M (13)
        s_branch(-11),           // 12: -> H (2)
    ];
    words.extend(STORE_S5); // 13..17
    words.push(S_ENDPGM); // 17
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(!plan.loops[0].synthetic, "outer loop must remain ordinary");
    let module = emit_split("in_loop_all_exit_sel_ordinary_loop", &prog);
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(2));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(10));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(20));
}

#[test]
fn nested_all_exit_selections_inside_loop_execute() {
    // Issue #81: nested all-exit selections inside a synthetic multi-exit loop.
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_mov_imm(6, 0),         //  2: s6 = 0
        s_add_u32_imm(4, 4, 1),  //  3: H: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E1
        s_cbranch_scc1(26),      //  5: -> E1 (32)
        s_cmp_eq_imm(0, 0),      //  6: SelOuter: if s0 == 0 goto ArmC else SelInner
        s_cbranch_scc1(20),      //  7: -> ArmC (28)
        s_cmp_eq_imm(1, 0),      //  8: SelInner: if s1 == 0 goto ArmA else ArmB
        s_cbranch_scc1(2),       //  9: -> ArmA (12)
        s_add_u32_imm(5, 5, 1),  // 10: ArmB: s5 += 1; continue H
        s_branch(-9),            // 11: -> H (3)
        s_mov_imm(6, 0),         // 12: ArmA: inner multi-exit loop
        s_add_u32_imm(6, 6, 1),  // 13: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 14: if s6 == 2 goto I1
        s_cbranch_scc1(4),       // 15: -> I1 (20)
        s_add_u32_imm(5, 5, 10), // 16: IL: s5 += 10
        s_cmp_eq_imm(4, 1),      // 17: if s4 == 1 goto I2
        s_cbranch_scc1(3),       // 18: -> I2 (22)
        s_branch(-7),            // 19: -> IH (13)
        s_add_u32_imm(5, 5, 2),  // 20: I1: s5 += 2
        s_branch(2),             // 21: -> IJ (24)
        s_add_u32_imm(5, 5, 5),  // 22: I2: s5 += 5
        s_branch(0),             // 23: -> IJ (24)
        s_add_u32_imm(5, 5, 3),  // 24: IJ: s5 += 3
        s_cmp_eq_imm(4, 2),      // 25: if s4 == 2 goto E2
        s_cbranch_scc1(7),       // 26: -> E2 (34)
        s_branch(-25),           // 27: -> H (3)
        s_add_u32_imm(5, 5, 20), // 28: ArmC: s5 += 20; if s1 == 0 break E1 else continue H
        s_cmp_eq_imm(1, 0),      // 29
        s_cbranch_scc1(1),       // 30: -> E1 (32)
        s_branch(-29),           // 31: -> H (3)
        s_add_u32_imm(5, 5, 40), // 32: E1: s5 += 40
        s_branch(2),             // 33: -> J (36)
        s_add_u32_imm(5, 5, 60), // 34: E2: s5 += 60
        s_branch(0),             // 35: -> J (36)
    ];
    words.extend(STORE_S5); // 36..40
    words.push(S_ENDPGM); // 40
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    let unreach_count = plan
        .merges
        .iter()
        .filter(|m| m.selection_x && m.to_unreachable)
        .count();
    assert_eq!(
        unreach_count, 2,
        "expected both SelOuter and SelInner to get to_unreachable merges: {:?}",
        plan.merges
    );
    let module = emit_split("nested_all_exit_sel_inside_loop", &prog);
    assert_eq!(run_cfg_shader(&module, 1, 1), Some(42));
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(93));
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(60));
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(80));
}

#[test]
fn in_loop_multi_exit_inner_in_synthetic_outer_executes() {
    // Issue #82 acceptance test 1: multi-exit inner loop inside a multi-exit
    // synthetic outer loop where both inner dispatch arms branch to BOTH
    // Continue(outer) and Merge(outer), with live SSA values defined in the
    // inner loop body (s7, not inner header) AND in the inner dispatch arms
    // (s5) feeding outer's header phis AND outer's post-loop exit blocks.
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (accumulator)
        s_mov_imm(7, 3),         //  2: s7 = 3 (live value updated in inner body)
        s_add_u32_imm(4, 4, 1),  //  3: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto E0
        s_cbranch_scc1(18),      //  5: -> E0 (24)
        s_mov_imm(6, 0),         //  6: B2: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  //  7: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      //  8: if s6 == 2 goto ArmB
        s_cbranch_scc1(4),       //  9: -> ArmB (14)
        s_add_u32(7, 7, 4),      // 10: IL: s7 = s7 + s4 (defined in inner body, NOT IH!)
        s_cmp_eq_imm(0, 0),      // 11: if s0 == 0 goto ArmA
        s_cbranch_scc1(6),       // 12: -> ArmA (19)
        s_branch(-7),            // 13: -> IH (7)
        s_add_u32(5, 5, 7),      // 14: ArmB: s5 = s5 + s7
        s_add_u32_imm(5, 5, 10), // 15: s5 += 10
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto E2
        s_cbranch_scc1(11),      // 17: -> E2 (29)
        s_branch(-16),           // 18: -> OH (3) = Continue(outer)
        s_add_u32(5, 5, 7),      // 19: ArmA: s5 = s5 + s7
        s_add_u32_imm(5, 5, 20), // 20: s5 += 20
        s_cmp_eq_imm(1, 1),      // 21: if s1 == 1 goto E1
        s_cbranch_scc1(3),       // 22: -> E1 (26)
        s_branch(-21),           // 23: -> OH (3) = Continue(outer)
        s_add_u32_imm(5, 5, 40), // 24: E0: s5 += 40
        s_branch(6),             // 25: -> J (32)
        s_add_u32(5, 5, 7),      // 26: E1: s5 = s5 + s7 (uses s7 from IL and s5 from ArmA)
        s_add_u32_imm(5, 5, 55), // 27: s5 += 55
        s_branch(3),             // 28: -> J (32)
        s_add_u32(5, 5, 7),      // 29: E2: s5 = s5 + s7 (uses s7 from IL and s5 from ArmB)
        s_add_u32_imm(5, 5, 60), // 30: s5 += 60
        s_branch(0),             // 31: -> J (32)
    ];
    words.extend(STORE_S5); // 32..36
    words.push(S_ENDPGM); // 36
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.loops.iter().any(|lp| lp.synthetic && lp.successors.len() >= 2),
        "expected synthetic multi-exit outer loop: {:?}",
        plan.loops
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("in_loop_multi_exit_inner_in_synthetic_outer", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_multi_exit_inner_in_synthetic_outer",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [(0, 1, 83), (0, 0, 90), (1, 0, 78), (1, 1, 70)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn in_loop_multi_exit_inner_in_ordinary_outer_executes() {
    // Issue #82 acceptance test 2: multi-exit inner loop inside an ordinary
    // single-exit outer loop where both inner dispatch arms branch to
    // Continue(outer) and Merge(outer).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_mov_imm(7, 3),         //  2: s7 = 3
        s_add_u32_imm(4, 4, 1),  //  3: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  4: if s4 == 3 goto M
        s_cbranch_scc1(18),      //  5: -> M (24)
        s_mov_imm(6, 0),         //  6: B2: s6 = 0
        s_add_u32_imm(6, 6, 1),  //  7: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      //  8: if s6 == 2 goto ArmB
        s_cbranch_scc1(4),       //  9: -> ArmB (14)
        s_add_u32(7, 7, 4),      // 10: IL: s7 = s7 + s4
        s_cmp_eq_imm(0, 0),      // 11: if s0 == 0 goto ArmA
        s_cbranch_scc1(6),       // 12: -> ArmA (19)
        s_branch(-7),            // 13: -> IH (7)
        s_add_u32(5, 5, 7),      // 14: ArmB: s5 = s5 + s7
        s_add_u32_imm(5, 5, 10), // 15: s5 += 10
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto M
        s_cbranch_scc1(6),       // 17: -> M (24)
        s_branch(-16),           // 18: -> OH (3)
        s_add_u32(5, 5, 7),      // 19: ArmA: s5 = s5 + s7
        s_add_u32_imm(5, 5, 20), // 20: s5 += 20
        s_cmp_eq_imm(1, 1),      // 21: if s1 == 1 goto M
        s_cbranch_scc1(1),       // 22: -> M (24)
        s_branch(-21),           // 23: -> OH (3)
        s_add_u32(5, 5, 7),      // 24: M: s5 = s5 + s7
        s_add_u32_imm(5, 5, 40), // 25: s5 += 40
    ];
    words.extend(STORE_S5); // 26..30
    words.push(S_ENDPGM); // 30
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        !plan.loops[0].synthetic,
        "outer loop must remain ordinary: {:?}",
        plan.loops
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("in_loop_multi_exit_inner_in_ordinary_outer", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_multi_exit_inner_in_ordinary_outer",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [(0, 1, 68), (0, 0, 96), (1, 0, 58), (1, 1, 76)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn outer_selection_x_with_in_loop_multi_exit_inner_executes() {
    // Issue #88: guard chain b0 -> exit, b1; b1 -> exit, b2; b2 -> exit, b3
    // with synthetic selection_x in front of exit, whose b3 body contains a
    // synthetic multi-exit L_outer with an in-loop all-exit L_inner (#82).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(5, 0),         //  0: b0: s5 = 0
        s_cmp_eq_imm(0, 1),      //  1: if s0 == 1 goto exit (42)
        s_cbranch_scc1(39),      //  2: -> exit (42)
        s_add_u32_imm(5, 5, 1),  //  3: b1: s5 = 1
        s_cmp_eq_imm(0, 2),      //  4: if s0 == 2 goto exit (42)
        s_cbranch_scc1(36),      //  5: -> exit (42)
        s_add_u32_imm(5, 5, 2),  //  6: b2: s5 = 3
        s_cmp_eq_imm(0, 3),      //  7: if s0 == 3 goto exit (42)
        s_cbranch_scc1(33),      //  8: -> exit (42)
        s_mov_imm(4, 0),         //  9: b3: s4 = 0 (outer counter)
        s_mov_imm(7, 3),         // 10: s7 = 3 (live value updated in inner body)
        s_add_u32_imm(4, 4, 1),  // 11: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      // 12: if s4 == 3 goto E0 (32)
        s_cbranch_scc1(18),      // 13: -> E0 (32)
        s_mov_imm(6, 0),         // 14: B_in: s6 = 0 (inner counter)
        s_add_u32_imm(6, 6, 1),  // 15: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 16: if s6 == 2 goto ArmB (22)
        s_cbranch_scc1(4),       // 17: -> ArmB (22)
        s_add_u32(7, 7, 4),      // 18: IL: s7 = s7 + s4
        s_cmp_eq_imm(0, 0),      // 19: if s0 == 0 goto ArmA (27)
        s_cbranch_scc1(6),       // 20: -> ArmA (27)
        s_branch(-7),            // 21: -> IH (15)
        s_add_u32(5, 5, 7),      // 22: ArmB: s5 = s5 + s7
        s_add_u32_imm(5, 5, 10), // 23: s5 += 10
        s_cmp_eq_imm(1, 0),      // 24: if s1 == 0 goto E2 (37)
        s_cbranch_scc1(11),      // 25: -> E2 (37)
        s_branch(-16),           // 26: -> OH (11)
        s_add_u32(5, 5, 7),      // 27: ArmA: s5 = s5 + s7
        s_add_u32_imm(5, 5, 20), // 28: s5 += 20
        s_cmp_eq_imm(1, 1),      // 29: if s1 == 1 goto E1 (34)
        s_cbranch_scc1(3),       // 30: -> E1 (34)
        s_branch(-21),           // 31: -> OH (11)
        s_add_u32_imm(5, 5, 40), // 32: E0: s5 += 40
        s_branch(6),             // 33: -> J (40)
        s_add_u32(5, 5, 7),      // 34: E1: s5 = s5 + s7
        s_add_u32_imm(5, 5, 55), // 35: s5 += 55
        s_branch(3),             // 36: -> J (40)
        s_add_u32(5, 5, 7),      // 37: E2: s5 = s5 + s7
        s_add_u32_imm(5, 5, 60), // 38: s5 += 60
        s_branch(0),             // 39: -> J (40)
        s_add_u32_imm(5, 5, 5),  // 40: J: s5 += 5
        s_branch(0),             // 41: -> exit (42)
    ];
    words.extend(STORE_S5); // 42..46
    words.push(S_ENDPGM); // 46
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.merges
            .iter()
            .any(|m| m.selection_x && !m.to_return && !m.to_unreachable),
        "expected non-to_return, non-to_unreachable outer selection_x: {:?}",
        plan.merges
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("outer_selx_in_loop_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv("outer_selx_in_loop_multi_exit_inner", &module.words);
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [
        (1, 0, 0),
        (2, 0, 1),
        (3, 0, 3),
        (0, 1, 91),
        (0, 0, 98),
        (4, 0, 86),
        (4, 1, 78),
    ] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn in_loop_ladder_with_unreachable_multi_exit_inner_executes() {
    // Issue #92 acceptance test 1: synthetic multi-exit L_outer containing an
    // acyclic selection diamond H whose arms share B_done (exits to E1 and
    // Continue(L_outer)) and B_run -> L_inner (to_unreachable multi-exit inner
    // loop), plus an ordinary inner loop in arm B. Diamond steps feed L_inner's
    // header phis (s7, s8), and L_inner + its arms feed L_outer's header phis
    // and exit blocks (E1 shared with B_done, E2).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0 (outer counter)
        s_mov_imm(5, 0),         //  1: s5 = 0 (acc)
        s_mov_imm(7, 3),         //  2: s7 = 3 (live value updated in diamond & inner)
        s_mov_imm(8, 0),         //  3: s8 = 0 (diamond -> inner header phi)
        s_add_u32_imm(4, 4, 1),  //  4: OH: s4 += 1
        s_cmp_eq_imm(4, 3),      //  5: if s4 == 3 goto E0 (50)
        s_cbranch_scc1(43),      //  6: -> E0 (50)
        s_cmp_eq_imm(0, 0),      //  7: H: if s0 == 0 goto A (19); else B (9)
        s_cbranch_scc1(10),      //  8: -> A (19)
        s_mov_imm(9, 0),         //  9: B: s9 = 0
        s_add_u32_imm(9, 9, 1),  // 10: OL: s9 += 1
        s_add_u32_imm(7, 7, 1),  // 11: s7 += 1
        s_cmp_eq_imm(9, 2),      // 12: if s9 == 2 goto B_after (15)
        s_cbranch_scc1(1),       // 13: -> B_after (15)
        s_branch(-5),            // 14: -> OL (10)
        s_add_u32_imm(8, 4, 3),  // 15: B_after: s8 = s4 + 3
        s_cmp_eq_imm(1, 0),      // 16: if s1 == 0 goto B_run (29); else B_done (24)
        s_cbranch_scc1(11),      // 17: -> B_run (29)
        s_branch(5),             // 18: -> B_done (24)
        s_add_u32_imm(7, 7, 2),  // 19: A: s7 += 2
        s_add_u32_imm(8, 4, 1),  // 20: s8 = s4 + 1
        s_cmp_eq_imm(1, 0),      // 21: if s1 == 0 goto B_run (29); else B_done (24)
        s_cbranch_scc1(6),       // 22: -> B_run (29)
        s_branch(0),             // 23: -> B_done (24)
        s_add_u32(5, 5, 7),      // 24: B_done: s5 += s7
        s_add_u32_imm(5, 5, 5),  // 25: s5 += 5
        s_cmp_eq_imm(0, 0),      // 26: if s0 == 0 goto E1 (52); else OH (4)
        s_cbranch_scc1(24),      // 27: -> E1 (52)
        s_branch(-25),           // 28: -> OH (4)
        s_mov_imm(6, 0),         // 29: B_run: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 30: IH: s6 += 1
        s_cmp_eq_imm(6, 2),      // 31: if s6 == 2 goto ArmB (38)
        s_cbranch_scc1(5),       // 32: -> ArmB (38)
        s_add_u32(7, 7, 4),      // 33: IL: s7 += s4
        s_add_u32(8, 8, 6),      // 34: s8 += s6
        s_cmp_eq_imm(0, 0),      // 35: if s0 == 0 goto ArmA (44)
        s_cbranch_scc1(7),       // 36: -> ArmA (44)
        s_branch(-8),            // 37: -> IH (30)
        s_add_u32(5, 5, 7),      // 38: ArmB: s5 += s7
        s_add_u32(5, 5, 8),      // 39: s5 += s8
        s_add_u32_imm(5, 5, 10), // 40: s5 += 10
        s_cmp_eq_imm(4, 2),      // 41: if s4 == 2 goto E2 (55)
        s_cbranch_scc1(12),      // 42: -> E2 (55)
        s_branch(-40),           // 43: -> OH (4)
        s_add_u32(5, 5, 7),      // 44: ArmA: s5 += s7
        s_add_u32(5, 5, 8),      // 45: s5 += s8
        s_add_u32_imm(5, 5, 20), // 46: s5 += 20
        s_cmp_eq_imm(4, 2),      // 47: if s4 == 2 goto E1 (52)
        s_cbranch_scc1(3),       // 48: -> E1 (52)
        s_branch(-46),           // 49: -> OH (4)
        s_add_u32_imm(5, 5, 40), // 50: E0: s5 += 40
        s_branch(6),             // 51: -> J (58)
        s_add_u32(5, 5, 7),      // 52: E1: s5 += s7
        s_add_u32_imm(5, 5, 55), // 53: s5 += 55
        s_branch(3),             // 54: -> J (58)
        s_add_u32(5, 5, 7),      // 55: E2: s5 += s7
        s_add_u32_imm(5, 5, 60), // 56: s5 += 60
        s_branch(0),             // 57: -> J (58)
    ];
    words.extend(STORE_S5); // 58..62
    words.push(S_ENDPGM); // 62
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.ladders.iter().any(|l| l
            .steps
            .iter()
            .any(|s| matches!(*s, crate::cfg::LadderStep::Loop(c) if plan.loops[c].synthetic && plan.loops[c].successors.len() > 1))),
        "expected synthetic multi-exit loop as LadderStep::Loop: {:?}",
        plan.ladders
    );
    let dispatch_unreach = plan
        .merges
        .iter()
        .find(|m| m.dispatch_x && m.to_unreachable)
        .expect("expected to_unreachable dispatch_x");
    assert!(!dispatch_unreach.to_return);
    assert_eq!(dispatch_unreach.join, None);
    let module = emit_split("in_loop_ladder_with_unreachable_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_ladder_with_unreachable_multi_exit_inner",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    for (s0, s1, expected) in [(0, 0, 128), (0, 1, 70), (1, 0, 117), (1, 1, 62)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}

#[test]
fn in_loop_ladder_sole_path_unreachable_multi_exit_inner_executes() {
    // Issue #92 acceptance test 2: sole-path case where two to_unreachable
    // multi-exit inner loops inside a 0-exit ladder H are the ONLY paths from
    // L_outer reaching Continue(L_outer) / Merge(L_outer).
    const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
    }
    let mut words = vec![
        s_mov_imm(4, 0),         //  0: entry: s4 = 0
        s_mov_imm(5, 0),         //  1: s5 = 0
        s_mov_imm(7, 3),         //  2: s7 = 3
        s_add_u32_imm(4, 4, 1),  //  3: OH/H: s4 += 1
        s_cmp_eq_imm(0, 0),      //  4: if s0 == 0 goto A (10); else B (6)
        s_cbranch_scc1(4),       //  5: -> A (10)
        s_add_u32_imm(7, 7, 5),  //  6: B: s7 += 5
        s_cmp_eq_imm(1, 0),      //  7: if s1 == 0 goto Run1 (14); else Run2 (32)
        s_cbranch_scc1(5),       //  8: -> Run1 (14)
        s_branch(22),            //  9: -> Run2 (32)
        s_add_u32_imm(7, 7, 2),  // 10: A: s7 += 2
        s_cmp_eq_imm(1, 0),      // 11: if s1 == 0 goto Run1 (14); else Run2 (32)
        s_cbranch_scc1(1),       // 12: -> Run1 (14)
        s_branch(18),            // 13: -> Run2 (32)
        s_mov_imm(6, 0),         // 14: Run1: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 15: IH1: s6 += 1
        s_cmp_eq_imm(6, 2),      // 16: if s6 == 2 goto B1 (22)
        s_cbranch_scc1(4),       // 17: -> B1 (22)
        s_add_u32(7, 7, 4),      // 18: IL1: s7 += s4
        s_cmp_eq_imm(0, 0),      // 19: if s0 == 0 goto A1 (27)
        s_cbranch_scc1(6),       // 20: -> A1 (27)
        s_branch(-7),            // 21: -> IH1 (15)
        s_add_u32(5, 5, 7),      // 22: B1: s5 += s7
        s_add_u32_imm(5, 5, 10), // 23: s5 += 10
        s_cmp_eq_imm(4, 2),      // 24: if s4 == 2 goto E2 (52)
        s_cbranch_scc1(26),      // 25: -> E2 (52)
        s_branch(-24),           // 26: -> OH (3)
        s_add_u32(5, 5, 7),      // 27: A1: s5 += s7
        s_add_u32_imm(5, 5, 20), // 28: s5 += 20
        s_cmp_eq_imm(4, 2),      // 29: if s4 == 2 goto E1 (50)
        s_cbranch_scc1(19),      // 30: -> E1 (50)
        s_branch(-29),           // 31: -> OH (3)
        s_mov_imm(6, 0),         // 32: Run2: s6 = 0
        s_add_u32_imm(6, 6, 1),  // 33: IH2: s6 += 1
        s_cmp_eq_imm(6, 2),      // 34: if s6 == 2 goto B2 (40)
        s_cbranch_scc1(4),       // 35: -> B2 (40)
        s_add_u32(7, 7, 4),      // 36: IL2: s7 += s4
        s_cmp_eq_imm(0, 0),      // 37: if s0 == 0 goto A2 (45)
        s_cbranch_scc1(6),       // 38: -> A2 (45)
        s_branch(-7),            // 39: -> IH2 (33)
        s_add_u32(5, 5, 7),      // 40: B2: s5 += s7
        s_add_u32_imm(5, 5, 30), // 41: s5 += 30
        s_cmp_eq_imm(4, 2),      // 42: if s4 == 2 goto E2 (52)
        s_cbranch_scc1(8),       // 43: -> E2 (52)
        s_branch(-42),           // 44: -> OH (3)
        s_add_u32(5, 5, 7),      // 45: A2: s5 += s7
        s_add_u32_imm(5, 5, 40), // 46: s5 += 40
        s_cmp_eq_imm(4, 2),      // 47: if s4 == 2 goto E1 (50)
        s_cbranch_scc1(1),       // 48: -> E1 (50)
        s_branch(-47),           // 49: -> OH (3)
        s_add_u32_imm(5, 5, 55), // 50: E1: s5 += 55
        s_branch(2),             // 51: -> J (54)
        s_add_u32_imm(5, 5, 60), // 52: E2: s5 += 60
        s_branch(0),             // 53: -> J (54)
    ];
    words.extend(STORE_S5); // 54..58
    words.push(S_ENDPGM); // 58
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("plan must succeed");
    assert!(
        plan.ladders.iter().any(|l| l.exits.is_empty()
            && l.steps
                .iter()
                .any(|s| matches!(*s, crate::cfg::LadderStep::Loop(c) if plan.loops[c].synthetic && plan.loops[c].successors.len() > 1))),
        "expected 0-exit ladder with unreachable multi-exit loop: {:?}",
        plan.ladders
    );
    let module = emit_split("in_loop_ladder_sole_path_unreachable_multi_exit_inner", &prog);
    assert!(
        opcodes(&module.words).contains(&OP_UNREACHABLE),
        "expected OpUnreachable for unreachable dispatch_x merge"
    );
    validate_vulkan_spirv(
        "in_loop_ladder_sole_path_unreachable_multi_exit_inner",
        &module.words,
    );
    const BASE: u64 = 0x1000_0000;
    // (0,0): s4=1: s7=5->6, A1: s5=26; s4=2: s7=8->10, A1: s5=56; E1: 111
    // (0,1): s4=1: s7=5->6, A2: s5=46; s4=2: s7=8->10, A2: s5=96; E1: 151
    // (1,0): s4=1: s7=8->9, B1: s5=19; s4=2: s7=14->16, B1: s5=45; E2: 105
    // (1,1): s4=1: s7=8->9, B2: s5=39; s4=2: s7=14->16, B2: s5=85; E2: 145
    for (s0, s1, expected) in [(0, 0, 111), (0, 1, 151), (1, 0, 105), (1, 1, 145)] {
        let mut memory = std::collections::BTreeMap::new();
        let push = [s0, s1, BASE as u32, (BASE >> 32) as u32];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&BASE).copied(),
            Some(expected),
            "wave result mismatch for s0={s0} s1={s1}"
        );
    }
}
