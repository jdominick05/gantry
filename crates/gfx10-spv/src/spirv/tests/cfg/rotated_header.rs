//! 2-entry rotated loop header trampoline lowering (`ir::cfg::split_irreducible`).

use super::*;

const fn s_nop(imm: u16) -> u32 {
    0xBF80_0000 | (imm as u32)
}

const fn s_cbranch_vccz(simm16: i16) -> u32 {
    0xBF86_0000 | (simm16 as u16 as u32)
}

const fn s_cbranch_vccnz(simm16: i16) -> u32 {
    0xBF87_0000 | (simm16 as u16 as u32)
}

const fn s_cbranch_execz(simm16: i16) -> u32 {
    0xBF88_0000 | (simm16 as u16 as u32)
}

const fn s_mov_b32(dst: u8, src: u8) -> u32 {
    0xBE80_0300 | ((dst as u32) << 16) | (src as u32)
}

const fn s_and_saveexec_b32(dst: u8, src: u8) -> u32 {
    0xBE80_3C00 | ((dst as u32) << 16) | (src as u32)
}

const fn s_and_b32(dst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x00e << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_lshr_b32(dst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x020 << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_add_u32(dst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_mul_i32(dst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x026 << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_cselect_b32(dst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x00a << 23) | ((dst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_cmp_ge_u32(src0: u8, src1: u8) -> u32 {
    0xBF09_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_cmp_lg_u32(src0: u8, src1: u8) -> u32 {
    0xBF07_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

fn loop_merge_count(module: &SpirvModule) -> usize {
    instructions(&module.words)
        .iter()
        .filter(|(op, _)| *op == OP_LOOP_MERGE)
        .count()
}

fn branch_rel(from: usize, to: usize) -> i16 {
    (to as i64 - from as i64 - 1) as i16
}

fn patch_branch(words: &mut [u32], at: usize, target: usize, make: fn(i16) -> u32) {
    words[at] = make(branch_rel(at, target));
}

#[test]
fn rotated_header_single_level_with_divergent_body_executes_and_validates() {
    // outside_entry:
    //   s4 = 0, s5 = 0, s6 = s0
    //   s7 = s6 & 1; s6 >>= 1; vcc_lo = exec_lo & s7
    //   s_cbranch_vccnz -> B
    //   s_branch -> A
    // A: s4 = s4 * 31 + 1; s_branch -> join
    // B: s4 = s4 * 31 + 2
    // join:
    //   saveexec(s8, vcc_lo_init); s_cbranch_execz -> after_div
    //   s4 = s4 * 31 + 3
    //   s_mov_b32 exec_lo, s8
    // after_div:
    //   s5 += 1
    //   if s5 >= s1 goto exit
    // T (back-edge trampoline inside SCC):
    //   s_and_b32 exec_lo, s8, s8
    //   s7 = s6 & 1; s6 >>= 1; s_and_b32 vcc_lo, exec_lo, s7
    //   s_cbranch_vccnz -> B
    //   s_branch -> A
    let mut w = Vec::new();
    w.extend([
        s_mov_imm(4, 0),
        s_mov_imm(5, 0),
        s_mov_b32(6, 0),
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let entry_br_b = w.len();
    w.push(0); // s_cbranch_vccnz -> B
    let entry_br_a = w.len();
    w.push(0); // s_branch -> A

    let a_idx = w.len();
    w.extend([s_mul_i32(4, 4, 128 + 31), s_add_u32_imm(4, 4, 1)]);
    let a_br_join = w.len();
    w.push(0); // s_branch -> join

    let b_idx = w.len();
    w.extend([s_mul_i32(4, 4, 128 + 31), s_add_u32_imm(4, 4, 2)]);

    let join_idx = w.len();
    w.extend([
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        s_and_saveexec_b32(8, crate::ir::VCC),
    ]);
    let div_skip = w.len();
    w.push(0); // s_cbranch_execz -> after_div
    w.extend([
        s_mul_i32(4, 4, 128 + 31),
        s_add_u32_imm(4, 4, 3),
        s_mov_b32(crate::ir::EXEC, 8),
    ]);

    let after_div_idx = w.len();
    w.extend([s_add_u32_imm(5, 5, 1), s_cmp_ge_u32(5, 1)]);
    let exit_br = w.len();
    w.push(0); // s_cbranch_scc1 -> exit

    // Trampoline T
    w.extend([
        s_and_b32(crate::ir::EXEC, 8, 8),
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let t_br_b = w.len();
    w.push(0); // s_cbranch_vccnz -> B
    let t_br_a = w.len();
    w.push(0); // s_branch -> A

    let exit_idx = w.len();
    w.extend(STORE_S4);
    w.push(S_ENDPGM);

    patch_branch(&mut w, entry_br_b, b_idx, s_cbranch_vccnz);
    patch_branch(&mut w, entry_br_a, a_idx, s_branch);
    patch_branch(&mut w, a_br_join, join_idx, s_branch);
    patch_branch(&mut w, div_skip, after_div_idx, s_cbranch_execz);
    patch_branch(&mut w, exit_br, exit_idx, s_cbranch_scc1);
    patch_branch(&mut w, t_br_b, b_idx, s_cbranch_vccnz);
    patch_branch(&mut w, t_br_a, a_idx, s_branch);

    let program = build(&w, false);
    let module = emit_split("rotated_header_single_level", &program);
    validate_vulkan_spirv("rotated_header_single_level", &module.words);
    assert_split_headers(&module);
    assert_eq!(loop_merge_count(&module), 1, "single loop, no cloning");

    let model = |mut s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        let mut take_b = (s0 & 1) != 0;
        s0 >>= 1;
        loop {
            s4 = s4.wrapping_mul(31).wrapping_add(if take_b { 2 } else { 1 });
            s4 = s4.wrapping_mul(31).wrapping_add(3);
            s5 += 1;
            if s5 >= s1 {
                return s4;
            }
            take_b = (s0 & 1) != 0;
            s0 >>= 1;
        }
    };
    for s1 in 1..=5 {
        for s0 in 0..32u32 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0:#x} s1={s1}"
            );
        }
    }
}

#[test]
fn rotated_header_nested_with_inner_loop_and_nop_bridge_executes_and_validates() {
    // Same outer rotated-header trampoline, with:
    // - an inner do-while loop in the outer body (verifies inner loop is NOT cloned),
    // - an explicit `s_nop 0` fallthrough bridge on `T -> A`.
    let mut w = Vec::new();
    w.extend([
        s_mov_imm(4, 0),
        s_mov_imm(5, 0),
        s_mov_b32(6, 0),
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let entry_br_b = w.len();
    w.push(0); // s_cbranch_vccnz -> B
    let entry_br_a = w.len();
    w.push(0); // s_branch -> A

    let a_idx = w.len();
    w.extend([s_mul_i32(4, 4, 128 + 31), s_add_u32_imm(4, 4, 1)]);
    let a_br_join = w.len();
    w.push(0); // s_branch -> join

    let b_idx = w.len();
    w.extend([s_mul_i32(4, 4, 128 + 31), s_add_u32_imm(4, 4, 2)]);

    let join_idx = w.len();
    w.push(s_mov_imm(9, 0));
    let inner_hdr = w.len();
    w.extend([
        s_mul_i32(4, 4, 128 + 31),
        s_add_u32_imm(4, 4, 5),
        s_add_u32_imm(9, 9, 1),
        s_cmp_lg_imm(9, 2),
    ]);
    let inner_back = w.len();
    w.push(0); // s_cbranch_scc1 -> inner_hdr

    w.extend([s_add_u32_imm(5, 5, 1), s_cmp_ge_u32(5, 1)]);
    let exit_br = w.len();
    w.push(0); // s_cbranch_scc1 -> exit

    // Trampoline T with s_nop bridge on fallthrough to A
    w.extend([
        s_and_b32(crate::ir::EXEC, crate::ir::EXEC, crate::ir::EXEC),
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let t_br_b = w.len();
    w.push(0); // s_cbranch_vccnz -> B
    // Explicit s_nop bridge -> A
    w.push(s_nop(0));
    let bridge_br_a = w.len();
    w.push(0); // s_branch -> A

    let exit_idx = w.len();
    w.extend(STORE_S4);
    w.push(S_ENDPGM);

    patch_branch(&mut w, entry_br_b, b_idx, s_cbranch_vccnz);
    patch_branch(&mut w, entry_br_a, a_idx, s_branch);
    patch_branch(&mut w, a_br_join, join_idx, s_branch);
    patch_branch(&mut w, inner_back, inner_hdr, s_cbranch_scc1);
    patch_branch(&mut w, exit_br, exit_idx, s_cbranch_scc1);
    patch_branch(&mut w, t_br_b, b_idx, s_cbranch_vccnz);
    patch_branch(&mut w, bridge_br_a, a_idx, s_branch);

    let program = build(&w, false);
    let module = emit_split("rotated_header_nested_inner_loop", &program);
    validate_vulkan_spirv("rotated_header_nested_inner_loop", &module.words);
    assert_eq!(
        loop_merge_count(&module),
        2,
        "outer + inner loops must not be duplicated"
    );

    let model = |mut s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        let mut take_b = (s0 & 1) != 0;
        s0 >>= 1;
        loop {
            s4 = s4.wrapping_mul(31).wrapping_add(if take_b { 2 } else { 1 });
            for _ in 0..2 {
                s4 = s4.wrapping_mul(31).wrapping_add(5);
            }
            s5 += 1;
            if s5 >= s1 {
                return s4;
            }
            take_b = (s0 & 1) != 0;
            s0 >>= 1;
        }
    };
    for s1 in 1..=5 {
        for s0 in 0..32u32 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0:#x} s1={s1}"
            );
        }
    }
}

#[test]
fn rotated_header_preserves_live_scc_vcc_and_sgprs_across_header() {
    // Both outside_entry and T compute a live SCC value via `s_and_b32` (nonzero -> SCC=1)
    // and branch via `s_cbranch_vccz`/`s_cbranch_vccnz`. Both A and B read SCC directly
    // via `s_cselect_b32` BEFORE overwriting SCC, plus accumulate a live SGPR (s11).
    let mut w = Vec::new();
    w.extend([
        s_mov_imm(4, 0),
        s_mov_imm(5, 0),
        s_mov_b32(6, 0),
        s_mov_imm(11, 7),
        // bit 0 chooses A/B; s_and_b32 sets SCC = (vcc != 0), i.e. SCC == take_b on initial entry.
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let entry_br_b = w.len();
    w.push(0); // s_cbranch_vccnz -> B
    let entry_br_a = w.len();
    w.push(0); // s_branch -> A

    let a_idx = w.len();
    w.extend([
        s_cselect_b32(10, 128 + 11, 128 + 3),
        s_mul_i32(4, 4, 128 + 31),
        s_add_u32(4, 4, 10),
        s_add_u32(4, 4, 11),
    ]);
    let a_br_join = w.len();
    w.push(0); // s_branch -> join

    let b_idx = w.len();
    w.extend([
        s_cselect_b32(10, 128 + 13, 128 + 5),
        s_mul_i32(4, 4, 128 + 31),
        s_add_u32(4, 4, 10),
        s_add_u32(4, 4, 11),
    ]);

    let join_idx = w.len();
    w.extend([
        s_add_u32_imm(11, 11, 1),
        s_add_u32_imm(5, 5, 1),
        s_cmp_ge_u32(5, 1),
    ]);
    let exit_br = w.len();
    w.push(0); // s_cbranch_scc1 -> exit

    // Trampoline T: compute SCC independently from take_b (via s_cmp_lg_u32 s5, 1)
    // and branch via vcc (s_cbranch_vccnz -> B, fallthrough -> A).
    w.extend([
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
        s_cmp_lg_u32(5, 128 + 1), // SCC = (s5 != 1), independent of vcc!
    ]);
    let t_br_b = w.len();
    w.push(0); // s_cbranch_vccnz -> B
    let t_br_a = w.len();
    w.push(0); // s_branch -> A

    let exit_idx = w.len();
    w.extend(STORE_S4);
    w.push(S_ENDPGM);

    patch_branch(&mut w, entry_br_b, b_idx, s_cbranch_vccnz);
    patch_branch(&mut w, entry_br_a, a_idx, s_branch);
    patch_branch(&mut w, a_br_join, join_idx, s_branch);
    patch_branch(&mut w, exit_br, exit_idx, s_cbranch_scc1);
    patch_branch(&mut w, t_br_b, b_idx, s_cbranch_vccnz);
    patch_branch(&mut w, t_br_a, a_idx, s_branch);

    let program = build(&w, false);
    assert!(
        program.blocks.iter().any(|b| b.insts.iter().any(|i| {
            i.name() == "s_cselect_b32"
                && i.writes
                    .iter()
                    .any(|&(r, _)| matches!(r, Reg::S(c) if c >= crate::ir::PARKED))
        })),
        "expected synthetic SCC save via s_cselect_b32 into PARKED register"
    );
    let module = emit_split("rotated_header_preserve_scc", &program);
    validate_vulkan_spirv("rotated_header_preserve_scc", &module.words);
    assert_split_headers(&module);
    assert_eq!(loop_merge_count(&module), 1, "single loop, no cloning");

    let model = |mut s0: u32, s1: u32| -> u32 {
        let mut s4 = 0u32;
        let mut s5 = 0u32;
        let mut s11 = 7u32;
        let mut take_b = (s0 & 1) != 0;
        s0 >>= 1;
        let mut scc = take_b;
        loop {
            let pick = if take_b {
                if scc { 13 } else { 5 }
            } else if scc {
                11
            } else {
                3
            };
            s4 = s4.wrapping_mul(31).wrapping_add(pick).wrapping_add(s11);
            s11 += 1;
            s5 += 1;
            if s5 >= s1 {
                return s4;
            }
            take_b = (s0 & 1) != 0;
            s0 >>= 1;
            scc = s5 != 1;
        }
    };
    for s1 in 1..=5 {
        for s0 in 0..32u32 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0:#x} s1={s1}"
            );
        }
    }
}

#[test]
fn rotated_header_preserves_live_vcc_vgpr_and_exec_with_vccz() {
    // Both outside_entry and T compute `vcc_lo` and branch via `s_cbranch_vccz -> A`
    // (fallthrough/branch -> B), keeping `v2` and `vcc_lo` live across the synthetic header.
    // A and B consume `vcc_lo` via `v_cndmask_b32_e64 v3, 1, 2, vcc_lo` and fold into `v2`.
    let mut w = Vec::new();
    w.extend([
        0x7E04_0280, // v_mov_b32 v2, 0
        s_mov_imm(5, 0),
        s_mov_b32(6, 0),
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let entry_br_a = w.len();
    w.push(0); // s_cbranch_vccz -> A
    let entry_br_b = w.len();
    w.push(0); // s_branch -> B

    let a_idx = w.len();
    w.extend([
        // v_cndmask_b32_e64 v3, 1, 2, vcc_lo
        0xD501_0003,
        ((crate::ir::VCC as u32) << 18) | ((128 + 2) << 9) | (128 + 1),
        // v_add_u32 v2, v2, v3 (VOP2 opcode 0x25 -> 0x4A00_0000)
        0x4A04_0702,
        // v_add_u32 v2, 10, v2 (adds 10 for arm A)
        0x4A04_048A,
    ]);
    let a_br_join = w.len();
    w.push(0); // s_branch -> join

    let b_idx = w.len();
    w.extend([
        // v_cndmask_b32_e64 v3, 1, 2, vcc_lo
        0xD501_0003,
        ((crate::ir::VCC as u32) << 18) | ((128 + 2) << 9) | (128 + 1),
        // v_add_u32 v2, v2, v3
        0x4A04_0702,
        // v_add_u32 v2, 20, v2 (adds 20 for arm B)
        0x4A04_0494,
    ]);

    let join_idx = w.len();
    w.extend([s_add_u32_imm(5, 5, 1), s_cmp_ge_u32(5, 1)]);
    let exit_br = w.len();
    w.push(0); // s_cbranch_scc1 -> exit

    // Trampoline T: update EXEC (no-op mask preservation), compute next vcc, branch via vccz.
    w.extend([
        s_and_b32(crate::ir::EXEC, crate::ir::EXEC, crate::ir::EXEC),
        s_and_b32(7, 6, 128 + 1),
        s_lshr_b32(6, 6, 128 + 1),
        s_and_b32(crate::ir::VCC, crate::ir::EXEC, 7),
    ]);
    let t_br_a = w.len();
    w.push(0); // s_cbranch_vccz -> A
    let t_br_b = w.len();
    w.push(0); // s_branch -> B

    let exit_idx = w.len();
    w.extend([
        0x7E02_0280, // v_mov_b32 v1, 0
        0xDC70_8000, // global_store_dword v1, v2, s[2:3]
        0x0002_0201,
        S_ENDPGM,
    ]);

    patch_branch(&mut w, entry_br_a, a_idx, s_cbranch_vccz);
    patch_branch(&mut w, entry_br_b, b_idx, s_branch);
    patch_branch(&mut w, a_br_join, join_idx, s_branch);
    patch_branch(&mut w, exit_br, exit_idx, s_cbranch_scc1);
    patch_branch(&mut w, t_br_a, a_idx, s_cbranch_vccz);
    patch_branch(&mut w, t_br_b, b_idx, s_branch);

    let program = build(&w, false);
    let module = emit_split("rotated_header_vccz_live_vcc_vgpr", &program);
    validate_vulkan_spirv("rotated_header_vccz_live_vcc_vgpr", &module.words);
    assert_split_headers(&module);
    assert_eq!(loop_merge_count(&module), 1, "single loop, no cloning");

    let model = |mut s0: u32, s1: u32| -> u32 {
        let mut v2 = 0u32;
        let mut s5 = 0u32;
        let mut bit = (s0 & 1) != 0;
        s0 >>= 1;
        loop {
            let sel = if bit { 2 } else { 1 };
            let arm = if bit { 20 } else { 10 };
            v2 = v2.wrapping_add(sel).wrapping_add(arm);
            s5 += 1;
            if s5 >= s1 {
                return v2;
            }
            bit = (s0 & 1) != 0;
            s0 >>= 1;
        }
    };
    for s1 in 1..=5 {
        for s0 in 0..32u32 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0:#x} s1={s1}"
            );
        }
    }
}
