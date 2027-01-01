//! Control flow: branches, loops, phis, and EXEC/VCC control flow.

mod all_exit;
mod basic;
mod cfg_interp;
mod early_exits;
mod ladder_compact;
mod ladder_loops;
mod masks_and_wqm;
mod multi_exit;
mod nested_continue;
mod nested_exit;
mod non_dominated;
mod reduced_shapes;
mod rotated_header;
mod selection_ladders;
mod selection_merges;
mod split_headers;
mod synthetic_ladders;

use super::*;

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

thread_local! {
    /// What `emit_split` emitted, with the same program's words as they were
    /// before the dead-phi pass.
    static UNPRUNED: std::cell::RefCell<std::collections::HashMap<Vec<u32>, Vec<u32>>> =
        Default::default();
}

/// Run a module, and check that the module with its dead phis computes the
/// same.
fn run_cfg_shader(module: &SpirvModule, s0: u32, s1: u32) -> Option<u32> {
    let result = run_cfg_words(&module.words, s0, s1);
    if let Some(unpruned) = UNPRUNED.with_borrow(|map| map.get(&module.words).cloned()) {
        assert_eq!(run_cfg_words(&unpruned, s0, s1), result, "s0={s0} s1={s1}");
    }
    result
}

fn run_cfg_words(words: &[u32], s0: u32, s1: u32) -> Option<u32> {
    const BASE: u64 = 0x1000_0000;
    let mut env = cfg_interp::Env {
        push: vec![s0, s1, BASE as u32, (BASE >> 32) as u32],
        ..Default::default()
    };
    cfg_interp::run(words, &mut env);
    env.memory.get(&BASE).copied()
}

/// `v_mov_b32 v0, s5 ; v_mov_b32 v1, 0 ; global_store_dword v1, v0, s[2:3]`.
const STORE_S5: [u32; 4] = [0x7E00_0205, 0x7E02_0280, 0xDC70_8000, 0x0002_0001];

/// Emit `program` as a compute shader with a four-dword push block (`s0`,
/// `s1`, the store address) and dump it for the local validator.
fn emit_split(name: &str, program: &Program) -> SpirvModule {
    let emit = || emit_compute(program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let module = emit();
    crate::spirv::prune::KEEP_DEAD_PHIS.set(true);
    let unpruned = emit();
    crate::spirv::prune::KEEP_DEAD_PHIS.set(false);
    UNPRUNED.with_borrow_mut(|map| map.insert(module.words.clone(), unpruned.words));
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
