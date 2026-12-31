//! Basic structured selections, loops, phis, EXEC/VCC guards, and entry preheaders.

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
                .filter(|&&op| op == OP_GROUP_NON_UNIFORM_ANY)
                .count(),
            1,
            "one subgroup any per branch"
        );
        assert_eq!(
            opcodes(&module.words)
                .iter()
                .filter(|&&op| op == OP_GROUP_NON_UNIFORM_BALLOT)
                .count(),
            0,
            "branch zero test needs no ballot"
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
        ops.iter().filter(|&&op| op == OP_SELECT).count() >= 2,
        "the two masked writes under the narrowed EXEC mask (entry v1 = 0 elides OpSelect)"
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
        let votes: Vec<_> = insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ANY)
            .collect();
        assert_eq!(votes.len(), 1, "{word:#010x}: one subgroup any per branch");
        let compare = insts
            .iter()
            .find(|(op, _)| *op == OP_I_EQUAL)
            .map(|(_, operands)| operands[1])
            .expect("the VCC compare");
        assert_eq!(
            copy_source(&insts, votes[0].1[3]),
            compare,
            "{word:#010x}: the subgroup any consumes the VCC lane bit"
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
