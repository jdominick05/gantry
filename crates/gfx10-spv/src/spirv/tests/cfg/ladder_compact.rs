//! Semantic equivalence and structural tests for empty-step folding and
//! pure-SSA linear emission of acyclic selection ladders.

use super::*;
use std::collections::{HashMap, HashSet};

/// `s_mov_b32 dst, lit` (2-word SOP1 with 32-bit literal `0xFF`).
fn s_mov_lit(dst: u8, lit: u32) -> [u32; 2] {
    [0xBE80_03FF | ((dst as u32) << 16), lit]
}

/// `s_cmp_eq_u32 src, lit` (2-word SOPC with 32-bit literal `0xFF`).
fn s_cmp_eq_lit(src: u8, lit: u32) -> [u32; 2] {
    [0xBF06_FF00 | (src as u32), lit]
}

/// Count occurrences of selected control-flow opcodes inside a module's main function.
fn main_cf_stats(words: &[u32]) -> (usize, usize, usize, usize, usize) {
    let insts = instructions(words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    let mut labels = 0usize;
    let mut loops = 0usize;
    let mut switches = 0usize;
    let mut iequals = 0usize;
    let mut sel_merges = 0usize;
    for &(op, _) in &insts[main..] {
        match op {
            OP_LABEL => labels += 1,
            OP_LOOP_MERGE => loops += 1,
            OP_SWITCH => switches += 1,
            OP_I_EQUAL => iequals += 1,
            OP_SELECTION_MERGE => sel_merges += 1,
            _ => {}
        }
    }
    (labels, loops, switches, iequals, sel_merges)
}

/// Count `Function`-storage `OpVariable` instructions inside `main` and
/// `OpTypePointer Function` declarations in the module.
fn fn_var_and_ptr_counts(words: &[u32]) -> (usize, usize) {
    let insts = instructions(words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    let fn_vars = insts[main..]
        .iter()
        .filter(|&&(op, args)| op == OP_VARIABLE && args.get(2).copied() == Some(STORAGE_FUNCTION))
        .count();
    let fn_ptrs = insts
        .iter()
        .filter(|&&(op, args)| {
            op == OP_TYPE_POINTER && args.get(1).copied() == Some(STORAGE_FUNCTION)
        })
        .count();
    (fn_vars, fn_ptrs)
}

/// Verify strict SPIR-V 1.6 function invariants on `main`:
/// 1. Every `OpVariable` with `Function` storage class lives in the entry block.
/// 2. Every non-phi operand defined inside `main` strictly dominates its use block.
/// 3. Every `OpPhi` operand defined inside `main` dominates its incoming predecessor block.
/// 4. Every `OpLoopMerge` header ends with `OpBranch` or `OpBranchConditional` (never `OpSwitch`).
fn assert_spirv_dominance_and_structure(words: &[u32], name: &str) {
    let insts = instructions(words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    let main_end = insts[main..]
        .iter()
        .position(|(op, _)| *op == OP_FUNCTION_END)
        .map(|off| main + off)
        .expect("OpFunctionEnd");

    // Collect basic blocks in emission order.
    let mut blocks: Vec<(u32, Vec<(u32, &[u32])>)> = Vec::new();
    let mut cur: Option<(u32, Vec<(u32, &[u32])>)> = None;
    for &(op, args) in &insts[main..main_end] {
        if op == OP_LABEL {
            cur = Some((args[0], Vec::new()));
        } else if let Some((_, ref mut body)) = cur {
            body.push((op, args));
            if matches!(
                op,
                OP_BRANCH
                    | OP_BRANCH_CONDITIONAL
                    | OP_SWITCH
                    | OP_RETURN
                    | OP_RETURN_VALUE
                    | OP_UNREACHABLE
            ) {
                blocks.push(cur.take().unwrap());
            }
        }
    }
    assert!(!blocks.is_empty(), "{name}: empty main function");

    // 1. Function OpVariables must appear only at the top of block 0.
    for (bi, (lbl, body)) in blocks.iter().enumerate() {
        let mut saw_non_var = false;
        for &(op, args) in body {
            if op == OP_VARIABLE && args.get(2).copied() == Some(STORAGE_FUNCTION) {
                assert_eq!(
                    bi, 0,
                    "{name}: Function OpVariable %{} in non-entry block %{lbl}",
                    args[1]
                );
                assert!(
                    !saw_non_var,
                    "{name}: Function OpVariable %{} after non-variable in entry block",
                    args[1]
                );
            } else {
                saw_non_var = true;
            }
        }
    }

    // Build CFG successors/predecessors.
    let lbl_to_idx: HashMap<u32, usize> = blocks
        .iter()
        .enumerate()
        .map(|(i, &(lbl, _))| (lbl, i))
        .collect();
    let nb = blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, &(_, ref body)) in blocks.iter().enumerate() {
        let (term_op, term_args) = body.last().copied().expect("terminator");
        // 4. OpLoopMerge must be followed by OpBranch or OpBranchConditional.
        if let Some(lm_pos) = body.iter().position(|&(op, _)| op == OP_LOOP_MERGE) {
            assert_eq!(
                lm_pos,
                body.len() - 2,
                "{name}: OpLoopMerge not immediately before terminator in block {bi}"
            );
            assert!(
                matches!(term_op, OP_BRANCH | OP_BRANCH_CONDITIONAL),
                "{name}: OpLoopMerge followed by op {term_op} in block {bi}"
            );
        }
        let mut add = |tgt: u32| {
            let si = lbl_to_idx[&tgt];
            if !succs[bi].contains(&si) {
                succs[bi].push(si);
                preds[si].push(bi);
            }
        };
        match term_op {
            OP_BRANCH => add(term_args[0]),
            OP_BRANCH_CONDITIONAL => {
                add(term_args[1]);
                add(term_args[2]);
            }
            OP_SWITCH => {
                add(term_args[1]);
                for pair in term_args[2..].chunks_exact(2) {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }

    // Compute reachability from entry block 0.
    let mut reach = vec![false; nb];
    let mut stack = vec![0usize];
    reach[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if !reach[v] {
                reach[v] = true;
                stack.push(v);
            }
        }
    }

    // Iterative dominators over reachable blocks (using bitsets).
    let words_per = nb.div_ceil(64);
    let mut dom: Vec<Vec<u64>> = (0..nb)
        .map(|i| {
            if i == 0 {
                let mut v = vec![0u64; words_per];
                v[0] = 1;
                v
            } else {
                vec![u64::MAX; words_per]
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..nb {
            if !reach[b] {
                continue;
            }
            let rpreds: Vec<usize> = preds[b].iter().copied().filter(|&p| reach[p]).collect();
            if rpreds.is_empty() {
                continue;
            }
            let mut next = dom[rpreds[0]].clone();
            for &p in &rpreds[1..] {
                for w in 0..words_per {
                    next[w] &= dom[p][w];
                }
            }
            next[b / 64] |= 1u64 << (b % 64);
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, b: usize| -> bool { (dom[b][a / 64] & (1u64 << (a % 64))) != 0 };

    // Map each SSA id defined in `main` to its defining block index.
    let has_result_id = |op: u32| -> bool {
        !matches!(
            op,
            OP_STORE
                | OP_LOOP_MERGE
                | OP_SELECTION_MERGE
                | OP_BRANCH
                | OP_BRANCH_CONDITIONAL
                | OP_SWITCH
                | OP_RETURN
                | OP_RETURN_VALUE
                | OP_UNREACHABLE
                | 224 // OpControlBarrier
        )
    };
    let mut def_block: HashMap<u32, usize> = HashMap::new();
    for (bi, &(_, ref body)) in blocks.iter().enumerate() {
        for &(op, args) in body {
            if has_result_id(op) && args.len() >= 2 {
                let res = if op == OP_VARIABLE { args[1] } else { args[1] };
                def_block.insert(res, bi);
            }
        }
    }

    // 2 & 3. Verify dominance for every use in reachable blocks.
    let mut checked_uses = 0usize;
    for (bi, &(lbl, ref body)) in blocks.iter().enumerate() {
        if !reach[bi] {
            continue;
        }
        let mut seen_here: HashSet<u32> = HashSet::new();
        for &(op, args) in body {
            if op == OP_PHI {
                let res = args[1];
                for pair in args[2..].chunks_exact(2) {
                    let val = pair[0];
                    let pred_lbl = pair[1];
                    let pred_bi = *lbl_to_idx
                        .get(&pred_lbl)
                        .unwrap_or_else(|| panic!("{name}: phi pred label %{pred_lbl} missing"));
                    assert!(
                        preds[bi].contains(&pred_bi),
                        "{name}: phi %{res} in %{lbl} lists non-predecessor %{pred_lbl}"
                    );
                    if reach[pred_bi]
                        && let Some(&db) = def_block.get(&val)
                    {
                        assert!(
                            dominates(db, pred_bi),
                            "{name}: phi %{res} in %{lbl}: operand %{val} (block {db}) does not dominate pred {pred_bi} (%{pred_lbl})"
                        );
                        checked_uses += 1;
                    }
                }
                seen_here.insert(res);
                continue;
            }
            let skip = match op {
                OP_BRANCH | OP_LOOP_MERGE | OP_SELECTION_MERGE | OP_RETURN | OP_UNREACHABLE => {
                    continue;
                }
                OP_BRANCH_CONDITIONAL => {
                    let cond = args[0];
                    if let Some(&db) = def_block.get(&cond) {
                        assert!(
                            db == bi && seen_here.contains(&cond)
                                || (db != bi && dominates(db, bi)),
                            "{name}: cond %{cond} (block {db}) does not dominate block {bi} (%{lbl})"
                        );
                        checked_uses += 1;
                    }
                    continue;
                }
                OP_SWITCH => {
                    let sel = args[0];
                    if let Some(&db) = def_block.get(&sel) {
                        assert!(
                            db == bi && seen_here.contains(&sel) || (db != bi && dominates(db, bi)),
                            "{name}: switch sel %{sel} (block {db}) does not dominate block {bi} (%{lbl})"
                        );
                        checked_uses += 1;
                    }
                    continue;
                }
                OP_STORE | OP_RETURN_VALUE => 0,
                _ => 2,
            };
            let op_args = if op == OP_VARIABLE {
                &[]
            } else {
                &args[skip.min(args.len())..]
            };
            for &id in op_args {
                if let Some(&db) = def_block.get(&id) {
                    assert!(
                        (db == bi && seen_here.contains(&id)) || (db != bi && dominates(db, bi)),
                        "{name}: op {op} in block {bi} (%{lbl}) uses %{id} defined in block {db} without dominance"
                    );
                    checked_uses += 1;
                }
            }
            if has_result_id(op) && args.len() >= 2 {
                seen_here.insert(args[1]);
            }
        }
    }
    assert!(checked_uses > 0, "{name}: expected non-trivial SSA checks");
}

#[test]
fn below_threshold_ladder_stays_linear_and_matches_model() {
    // 20-step short-circuit ladder emitted as pure-SSA linear headers.
    const STAGES: usize = 20;
    let mut words = Vec::new();
    let stride = 3usize;
    let y_idx = STAGES * stride + 2;
    for k in 0..STAGES {
        let cur = words.len();
        words.push(s_mov_imm(4, (k + 1) as u8));
        words.push(s_cmp_eq_imm(0, k as u8));
        let rel = (y_idx as isize) - ((cur + 3) as isize);
        words.push(s_cbranch_scc1(rel as i16));
    }
    words.push(s_mov_imm(5, 63));
    words.push(s_branch(2));
    assert_eq!(words.len(), y_idx);
    words.push(s_add_u32_imm(5, 4, 10));
    words.push(s_branch(0));
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_split("ladder_below_threshold_linear", &program);
    let (_, loops, switches, _, _) = main_cf_stats(&module.words);
    assert_eq!(loops, 0, "ladder should stay linear");
    assert_eq!(switches, 0, "ladder should not emit OpSwitch");
    assert_eq!(
        fn_var_and_ptr_counts(&module.words),
        (0, 0),
        "linear ladder must emit no Function OpVariables or OpTypePointer Function"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_below_threshold_linear");

    for s0 in 0..22 {
        let expected = if s0 < STAGES as u32 { s0 + 1 + 10 } else { 63 };
        assert_eq!(run_cfg_shader(&module, s0, 0), Some(expected), "s0={s0}");
    }
}

#[test]
fn empty_jump_steps_fold_without_changing_semantics() {
    // A small non-dominated ladder containing consecutive empty `s_branch`
    // forwarding blocks targeting a phi-free tail block (`T` jumps to `M`).
    //   B0: if (s0 == 0) goto B1 else goto E1
    //   B1: s5 = s1 + 3 ; goto M
    //   E1: goto E2              (empty jump #1)
    //   E2: goto T               (empty jump #2)
    //   T:  s5 = s1 + 9 ; goto M
    //   M:  store s5
    // Notice E1 and E2 feed T (which has NO phis!) so both E1 and E2 fold away.
    // Wait: to force a ladder, give B1 a second branch to T!
    //   B0: if (s0 == 0) goto B1 else goto E1
    //   B1: if (s1 == 0) goto M else goto T
    //   E1: goto E2              (empty jump #1 -> folds to T)
    //   E2: goto T               (empty jump #2 -> folds to T)
    //   T:  s5 = 42 ; goto M
    //   M:  store s5 (Wait: B1 sets s5=11? No, keep M phi-free to test pure folding!)
    let words = [
        s_mov_imm(5, 11),   // 0: s5 = 11
        s_cmp_eq_imm(0, 0), // 1: scc = (s0 == 0)
        s_cbranch_scc0(3),  // 2: -> E1 (word 6)
        s_cmp_eq_imm(1, 0), // 3: B1: scc = (s1 == 0)
        s_cbranch_scc1(4),  // 4: -> M (word 9)
        s_branch(2),        // 5: -> T (word 8)
        s_branch(0),        // 6: E1: -> E2 (word 7)
        s_branch(0),        // 7: E2: -> T (word 8)
        s_mov_imm(5, 42),   // 8: T: s5 = 42
        0x7E00_0205,        // 9: M: store s5
        0x7E02_0280,        // 10
        0xDC70_8000,        // 11
        0x0002_0001,        // 12
        S_ENDPGM,           // 13
    ];
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1, "expected ladder");
    let module = emit_split("ladder_empty_jump_fold", &program);
    assert_spirv_dominance_and_structure(&module.words, "ladder_empty_jump_fold");
    // Both empty `s_branch` blocks (E1, E2) must fold away into T, leaving no
    // redundant header blocks or `OpIEqual` comparisons for them.
    let (labels, _, _, iequals, _) = main_cf_stats(&module.words);
    assert!(
        iequals <= 4,
        "expected empty s_branch steps E1/E2 to fold away, got {iequals} OpIEqual / {labels} labels"
    );
    // Determinism across repeated emissions.
    let module2 = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit2");
    assert_eq!(module.words, module2.words);

    for s0 in 0..3 {
        for s1 in 0..3 {
            let expected = if s0 == 0 && s1 == 0 { 11 } else { 42 };
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(expected),
                "s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn large_linear_ladder_64_steps_with_empty_and_skip_ahead_matches_model() {
    // 64-step acyclic ladder emitted in pure SSA without Function variables:
    // - entry sets s6 = s1 + 7 (live-in)
    // - step k (k = 0..64):
    //   - if k % 8 == 3: empty `s_branch` forwarding to step k + 1 (consecutive pair at 3,4)
    //   - if k % 8 == 4: empty `s_branch` forwarding to step k + 1
    //   - otherwise: s4 = k + 1 ; if (s0 == k) goto Y (exit phi on s4)
    //   - step 0 jumps ahead to step 5 when s1 == 5 (non-adjacent forward jump!)
    //   - step 10 defines s7 = s6 + 3 used at X (live-across-steps swapped value)
    // - X: s5 = 200 ; goto M
    // - Y: s5 = s4 + 10 ; goto M
    // - M: store s5
    const STAGES: usize = 64;
    let mut words = Vec::new();
    let mut stage_pc = vec![0usize; STAGES];
    let mut patches: Vec<(usize, usize, bool)> = Vec::new(); // (branch_word_idx, target_stage_or_special, is_eq)

    // Pre-reserve header: s_add_u32 s6, s1, 7 (1 word), s_cmp_eq_imm s1, 5 (1 word), s_cbranch_scc1 -> 5
    words.push(s_add_u32_imm(6, 1, 7));
    words.push(s_cmp_eq_imm(1, 5));
    let skip_br = words.len();
    words.push(0); // patch -> stage 5

    for k in 0..STAGES {
        stage_pc[k] = words.len();
        if k % 8 == 3 || k % 8 == 4 {
            // Empty jump step forwarding to k + 1.
            let br = words.len();
            words.push(0);
            patches.push((br, k + 1, false));
        } else if k == 10 {
            // Mutate s7 from s6 (live across steps), then test exit.
            words.push(s_add_u32_imm(7, 6, 3));
            words.push(s_add_u32_imm(4, 7, 1));
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0);
            patches.push((br, STAGES + 1, true)); // -> Y
        } else {
            words.push(s_mov_imm(4, (k + 1) as u8));
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0);
            patches.push((br, STAGES + 1, true)); // -> Y
        }
    }
    let x_pc = words.len();
    words.extend(s_mov_lit(5, 200));
    words.push(s_branch(2)); // -> M
    let y_pc = words.len();
    words.push(s_add_u32_imm(5, 4, 10));
    words.push(s_branch(0)); // -> M
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let target_pc = |t: usize| -> usize {
        if t < STAGES {
            stage_pc[t]
        } else if t == STAGES {
            x_pc
        } else {
            y_pc
        }
    };
    words[skip_br] = s_cbranch_scc1((stage_pc[5] as isize - (skip_br + 1) as isize) as i16);
    for (br, tgt, is_cbranch) in patches {
        let rel = (target_pc(tgt) as isize - (br + 1) as isize) as i16;
        words[br] = if is_cbranch {
            s_cbranch_scc1(rel)
        } else {
            s_branch(rel)
        };
    }

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_split("ladder_linear_64_empty_skip", &program);
    let module2 = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit2");
    assert_eq!(module.words, module2.words, "non-deterministic emission");

    let (_, loops, switches, _, sel_merges) = main_cf_stats(&module.words);
    assert_eq!(
        loops, 0,
        "large linear ladder must emit 0 synthetic OpLoopMerge, got {loops}"
    );
    assert_eq!(
        switches, 0,
        "large linear ladder must emit 0 OpSwitch, got {switches}"
    );
    assert!(
        sel_merges < STAGES,
        "expected empty-step folding and predication to reduce OpSelectionMerge below {STAGES}, got {sel_merges}"
    );
    assert_eq!(
        fn_var_and_ptr_counts(&module.words),
        (0, 0),
        "large linear ladder must emit 0 Function OpVariables and 0 OpTypePointer Function"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_linear_64_empty_skip");

    // Exhaustive check across all 64 stages + fallthrough + skip-ahead!
    for s1 in [0u32, 5u32, 9u32] {
        for s0 in 0..=66u32 {
            let start = if s1 == 5 { 5u32 } else { 0u32 };
            let mut expected = 200u32;
            for k in start..STAGES as u32 {
                if k % 8 == 3 || k % 8 == 4 {
                    continue;
                }
                let s4 = if k == 10 { s1 + 7 + 3 + 1 } else { k + 1 };
                if s0 == k {
                    expected = s4 + 10;
                    break;
                }
            }
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(expected),
                "s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn large_linear_ladder_160_steps_with_live_values_and_skip_ahead_matches_model() {
    // 160-step ladder with empty steps, live cross-step values, and long skip-ahead:
    // - step 0 computes s6 = s1 + 5 (live-in mutated in chunk 0)
    // - step 20 updates s7 = s6 + 11 (read in chunk 0 at step 40 AND chunk 1 at step 135!)
    // - when s1 == 77, step 0 skips directly across chunk boundary to step 135!
    //   (wait: keep s7 defined on all paths to step 135 by defining s6 in b0 -> step 20 -> step 135)
    // - step 135 writes s4 = s7 + 2 (reads chunk-0 value in chunk 1!)
    // - steps 0..160 also have short-circuit exits to Y (phi on s4) and fallthrough to X
    const STAGES: usize = 160;
    let mut words = Vec::new();
    let mut stage_pc = vec![0usize; STAGES];
    let mut patches: Vec<(usize, usize, u8)> = Vec::new(); // 0=branch, 1=scc1

    // Entry (b0): s6 = s1 + 5; if s1 == 99 -> step 140 (skip whole chunk 0!)
    words.push(s_add_u32_imm(6, 1, 5));
    words.extend(s_cmp_eq_lit(1, 99));
    let skip_chunk0 = words.len();
    words.push(0);

    for k in 0..STAGES {
        stage_pc[k] = words.len();
        if k == 20 {
            // Chunk 0 definition used in BOTH chunk 0 (step 40) and chunk 1 (step 135).
            words.push(s_add_u32_imm(7, 6, 11));
            words.push(s_add_u32_imm(4, 7, 1));
            words.extend(s_cmp_eq_lit(0, k as u32));
            let br = words.len();
            words.push(0);
            patches.push((br, STAGES + 1, 1)); // -> Y
        } else if k == 40 {
            // Same-chunk consumer of s7.
            words.push(s_add_u32_imm(4, 7, 3));
            words.extend(s_cmp_eq_lit(0, k as u32));
            let br = words.len();
            words.push(0);
            patches.push((br, STAGES + 1, 1)); // -> Y
        } else if k == 135 {
            // Cross-chunk consumer of s7 (defined at step 20 in chunk 0!).
            words.push(s_add_u32_imm(4, 7, 2));
            words.extend(s_cmp_eq_lit(0, k as u32));
            let br = words.len();
            words.push(0);
            patches.push((br, STAGES + 1, 1)); // -> Y
        } else if k % 16 == 7 {
            // Interleaved empty jump step.
            let br = words.len();
            words.push(0);
            patches.push((br, k + 1, 0));
        } else {
            words.push(s_mov_imm(4, (k & 0x3F) as u8));
            words.extend(s_cmp_eq_lit(0, k as u32));
            let br = words.len();
            words.push(0);
            patches.push((br, STAGES + 1, 1)); // -> Y
        }
    }
    let x_pc = words.len();
    words.extend(s_mov_lit(5, 250));
    words.push(s_branch(2)); // -> M
    let y_pc = words.len();
    words.push(s_add_u32_imm(5, 4, 10));
    words.push(s_branch(0)); // -> M
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let target_pc = |t: usize| -> usize {
        if t < STAGES {
            stage_pc[t]
        } else if t == STAGES {
            x_pc
        } else {
            y_pc
        }
    };
    words[skip_chunk0] =
        s_cbranch_scc1((stage_pc[140] as isize - (skip_chunk0 + 1) as isize) as i16);
    for (br, tgt, kind) in patches {
        let rel = (target_pc(tgt) as isize - (br + 1) as isize) as i16;
        words[br] = if kind == 1 {
            s_cbranch_scc1(rel)
        } else {
            s_branch(rel)
        };
    }

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_split("ladder_linear_160_live_values", &program);
    let (_, loops, switches, _, sel_merges) = main_cf_stats(&module.words);
    assert_eq!(
        loops, 0,
        "large linear ladder must emit 0 synthetic OpLoopMerge, got {loops}"
    );
    assert_eq!(
        switches, 0,
        "large linear ladder must emit 0 OpSwitch, got {switches}"
    );
    assert!(
        sel_merges < STAGES,
        "expected empty-step folding and predication to reduce OpSelectionMerge below {STAGES}, got {sel_merges}"
    );
    assert_eq!(
        fn_var_and_ptr_counts(&module.words),
        (0, 0),
        "large linear ladder must emit 0 Function OpVariables and 0 OpTypePointer Function"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_linear_160_live_values");

    let model = |s0: u32, s1: u32| -> u32 {
        let s6 = s1 + 5;
        let mut s7 = 0u32;
        let start = if s1 == 99 { 140u32 } else { 0u32 };
        for k in start..STAGES as u32 {
            let s4 = if k == 20 {
                s7 = s6 + 11;
                s7 + 1
            } else if k == 40 {
                s7 + 3
            } else if k == 135 {
                s7 + 2
            } else if k % 16 == 7 {
                continue;
            } else {
                k & 0x3F
            };
            if s0 == k {
                return s4 + 10;
            }
        }
        250
    };

    for s1 in [0u32, 4u32, 99u32] {
        for s0 in [0u32, 7, 8, 20, 40, 127, 128, 135, 140, 159, 200] {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn linear_ladder_with_divergent_exec_mask_preserves_lane_values() {
    // 40-step ladder with divergent EXEC masking inside step 0 and exit restore:
    //   B0: v1 = 5; vcc = (8 > v0); saved = exec; exec &= vcc; if (!exec) goto Y
    //   B1..B39: short-circuit ladder mutating v1 = k under active EXEC
    //   X: v1 = 63; exec = saved; goto M
    //   Y: exec = saved; goto M
    //   M: store v1 (predicated by restored EXEC!)
    const STAGES: usize = 36;
    let mut words = vec![
        0x7E02_0285, // 0: v_mov_b32 v1, 5
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0x7D88_0088, // 2: v_cmp_gt_u32 vcc, 8, v0
        0xBE8C_246A, // 3: s_and_saveexec_b64 s[12:13], vcc
    ];
    let execz_br = words.len();
    words.push(0); // patch -> Y

    let mut y_patches = Vec::new();
    for k in 0..STAGES {
        words.push(0x7E02_0200 | (128 + (k as u32 + 1))); // v_mov_b32 v1, k+1
        words.push(s_cmp_eq_imm(0, k as u8));
        let br = words.len();
        words.push(0);
        y_patches.push(br);
    }
    words.push(0x7E02_02BF); // X: v_mov_b32 v1, 63
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let x_br = words.len();
    words.push(0); // -> M

    let y_pc = words.len();
    words.push(0xBEFE_040C); // Y: s_mov_b64 exec, s[12:13]
    let y_br = words.len();
    words.push(0); // -> M

    let m_pc = words.len();
    words.extend([0xDC70_8000, 0x0002_0102, S_ENDPGM]);

    words[execz_br] =
        0xBF88_0000 | (((y_pc as isize - (execz_br + 1) as isize) as i16) as u16 as u32);
    for br in y_patches {
        words[br] = s_cbranch_scc1((y_pc as isize - (br + 1) as isize) as i16);
    }
    words[x_br] = s_branch((m_pc as isize - (x_br + 1) as isize) as i16);
    words[y_br] = s_branch((m_pc as isize - (y_br + 1) as isize) as i16);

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
    dump_module("ladder_linear_exec_mask", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));
    let (_, loops, switches, _, _) = main_cf_stats(&module.words);
    assert_eq!(loops, 0, "linear ladder must emit 0 OpLoopMerge");
    assert_eq!(switches, 0, "linear ladder must emit 0 OpSwitch");
    assert_eq!(
        fn_var_and_ptr_counts(&module.words),
        (0, 0),
        "linear ladder must emit 0 Function OpVariables and 0 OpTypePointer Function"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_linear_exec_mask");

    const BASE: u64 = 0x3000_0000;
    // Empty EXEC ballot -> B0 -> Y -> M: lane keeps v1 = 5
    let mut env0 = cfg_interp::Env {
        push: vec![0, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [9, 0, 0],
        ballot_bits: 0,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env0);
    assert_eq!(env0.memory.get(&BASE).copied(), Some(5));

    // Active lane exits at step 12 -> v1 = 13
    let mut env1 = cfg_interp::Env {
        push: vec![12, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [0, 0, 0],
        ballot_bits: 0b0101,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env1);
    assert_eq!(env1.memory.get(&BASE).copied(), Some(13));

    // Active lane falls through all 36 steps -> X: v1 = 63
    let mut env2 = cfg_interp::Env {
        push: vec![99, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [3, 0, 0],
        ballot_bits: 0b1010,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env2);
    assert_eq!(env2.memory.get(&BASE).copied(), Some(63));
}

#[test]
fn linear_ladder_with_nested_loop_step_matches_model() {
    // 40-step linear ladder whose step 12 is an ordinary inner loop that
    // mutates s4 = s4 + 2 three times before resuming the ladder!
    const STAGES: usize = 40;
    let mut words = Vec::new();
    let mut y_patches = Vec::new();
    for k in 0..STAGES {
        if k == 12 {
            // Inner loop: s6 = 0; do { s4 += 2; s6 += 1; } while (s6 != 3);
            words.push(s_mov_imm(6, 0));
            let lh = words.len();
            words.push(s_add_u32_imm(4, 4, 2));
            words.push(s_add_u32_imm(6, 6, 1));
            words.push(s_cmp_lg_imm(6, 3));
            let back = words.len();
            words.push(s_cbranch_scc1((lh as isize - (back + 1) as isize) as i16));
            // Then short-circuit check at exit of loop step:
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0);
            y_patches.push(br);
        } else {
            words.push(s_mov_imm(4, (k + 1) as u8));
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0);
            y_patches.push(br);
        }
    }
    words.push(s_mov_imm(5, 63));
    words.push(s_branch(2)); // -> M
    let y_pc = words.len();
    words.push(s_add_u32_imm(5, 4, 10));
    words.push(s_branch(0)); // -> M
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    for br in y_patches {
        words[br] = s_cbranch_scc1((y_pc as isize - (br + 1) as isize) as i16);
    }

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_split("ladder_linear_nested_loop", &program);
    let (_, loops, switches, _, _) = main_cf_stats(&module.words);
    assert_eq!(
        loops, 1,
        "expected only the inner step loop (0 synthetic outer loops), got {loops}"
    );
    assert_eq!(switches, 0, "linear ladder must emit 0 OpSwitch");
    assert_eq!(
        fn_var_and_ptr_counts(&module.words),
        (0, 0),
        "linear ladder must emit 0 Function OpVariables and 0 OpTypePointer Function"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_linear_nested_loop");

    for s0 in [0u32, 11, 12, 13, 39, 99] {
        let expected = match s0 {
            12 => (12 + 6) + 10, // step 11 set s4=12, loop added 6 -> 18, Y added 10 -> 28
            k if k < STAGES as u32 => k + 1 + 10,
            _ => 63,
        };
        assert_eq!(run_cfg_shader(&module, s0, 0), Some(expected), "s0={s0}");
    }
}

#[test]
fn raw_32_plus_ladder_folding_below_threshold_emits_no_fn_ptrs() {
    // 34 raw steps = 28 real short-circuit steps + 6 empty `s_branch` steps
    // forwarding to the next real step (which has no phis). Empty steps fold
    // away and linear emission produces no `Function` variables or pointers.
    const TOTAL_RAW: usize = 34;
    let is_empty = |k: usize| matches!(k, 2 | 6 | 10 | 14 | 18 | 22);
    let mut words = Vec::new();
    let mut stage_pc = vec![0usize; TOTAL_RAW];
    let mut patches: Vec<(usize, usize, bool)> = Vec::new();

    for k in 0..TOTAL_RAW {
        stage_pc[k] = words.len();
        if is_empty(k) {
            let br = words.len();
            words.push(0);
            patches.push((br, k + 1, false));
        } else {
            words.push(s_mov_imm(4, (k + 1) as u8));
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0);
            patches.push((br, TOTAL_RAW + 1, true)); // -> Y
        }
    }
    let x_pc = words.len();
    words.push(s_mov_imm(5, 63));
    words.push(s_branch(2)); // -> M
    let y_pc = words.len();
    words.push(s_add_u32_imm(5, 4, 10));
    words.push(s_branch(0)); // -> M
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let target_pc = |t: usize| -> usize {
        if t < TOTAL_RAW {
            stage_pc[t]
        } else if t == TOTAL_RAW {
            x_pc
        } else {
            y_pc
        }
    };
    for (br, tgt, is_cbranch) in patches {
        let rel = (target_pc(tgt) as isize - (br + 1) as isize) as i16;
        words[br] = if is_cbranch {
            s_cbranch_scc1(rel)
        } else {
            s_branch(rel)
        };
    }

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    assert!(
        plan.ladders[0].steps.len() >= 32,
        "expected raw step count >= 32, got {}",
        plan.ladders[0].steps.len()
    );
    let module = emit_split("ladder_fold_below_threshold_no_fn_ptrs", &program);
    let (_, loops, switches, _, _) = main_cf_stats(&module.words);
    assert_eq!(loops, 0, "folded ladder below 32 must stay linear");
    assert_eq!(switches, 0, "folded ladder below 32 must not emit OpSwitch");
    let (fn_var_count, fn_ptr_count) = fn_var_and_ptr_counts(&module.words);
    assert_eq!(
        fn_var_count, 0,
        "folded ladder must emit no Function OpVariable declarations"
    );
    assert_eq!(
        fn_ptr_count, 0,
        "folded ladder must emit no OpTypePointer Function declarations"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_fold_below_threshold_no_fn_ptrs");

    for s0 in 0..=(TOTAL_RAW as u32 + 1) {
        let expected = if s0 < TOTAL_RAW as u32 && !is_empty(s0 as usize) {
            s0 + 1 + 10
        } else {
            63
        };
        assert_eq!(run_cfg_shader(&module, s0, 0), Some(expected), "s0={s0}");
    }
}

#[test]
fn linear_ladder_multi_acc_phis_are_deterministic() {
    // 36-step linear ladder where `b0` and steps 0 & 10 jump directly to
    // step 20 (`tb`), which consumes four distinct live phis (`s4`, `s5`, `s6`,
    // `s7`). Verifies emission is deterministic and matches reference execution
    // across every path.
    const STAGES: usize = 36;
    let mut words = Vec::new();
    let mut stage_pc = vec![0usize; STAGES];
    let mut patches: Vec<(usize, usize, bool)> = Vec::new();

    // Entry (b0): initialize s4..s7; if s1 == 1 jump to step 20.
    words.push(s_mov_imm(4, 1));
    words.push(s_mov_imm(5, 2));
    words.push(s_mov_imm(6, 3));
    words.push(s_mov_imm(7, 4));
    words.push(s_cmp_eq_imm(1, 1));
    let b0_br = words.len();
    words.push(0); // -> 20

    for k in 0..STAGES {
        stage_pc[k] = words.len();
        if k == 0 {
            words.push(s_mov_imm(4, 10));
            words.push(s_mov_imm(5, 20));
            words.push(s_mov_imm(6, 30));
            words.push(s_mov_imm(7, 40));
            words.push(s_cmp_eq_imm(1, 2));
            let br = words.len();
            words.push(0); // -> 20
            patches.push((br, 20, true));
        } else if k == 10 {
            words.push(s_mov_imm(4, 11));
            words.push(s_mov_imm(5, 22));
            words.push(s_mov_imm(6, 33));
            words.push(s_mov_imm(7, 44));
            words.push(s_cmp_eq_imm(1, 3));
            let br = words.len();
            words.push(0); // -> 20
            patches.push((br, 20, true));
        } else if k == 20 {
            // Consume all four live phis s4, s5, s6, s7.
            words.push(s_add_u32_imm(4, 4, 0));
            let s_add = |dst: u8, a: u8, b: u8| {
                0x8000_0000 | ((dst as u32) << 16) | ((b as u32) << 8) | (a as u32)
            };
            words.push(s_add(4, 4, 5));
            words.push(s_add(4, 4, 6));
            words.push(s_add(4, 4, 7));
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0); // -> Y
            patches.push((br, STAGES + 1, true));
        } else {
            words.push(s_mov_imm(4, (k + 1) as u8));
            words.push(s_cmp_eq_imm(0, k as u8));
            let br = words.len();
            words.push(0); // -> Y
            patches.push((br, STAGES + 1, true));
        }
    }
    let x_pc = words.len();
    words.push(s_mov_imm(5, 63));
    words.push(s_branch(2)); // -> M
    let y_pc = words.len();
    words.push(s_add_u32_imm(5, 4, 5));
    words.push(s_branch(0)); // -> M
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    let target_pc = |t: usize| -> usize {
        if t < STAGES {
            stage_pc[t]
        } else if t == STAGES {
            x_pc
        } else {
            y_pc
        }
    };
    words[b0_br] = s_cbranch_scc1((stage_pc[20] as isize - (b0_br + 1) as isize) as i16);
    for (br, tgt, is_cbranch) in patches {
        let rel = (target_pc(tgt) as isize - (br + 1) as isize) as i16;
        words[br] = if is_cbranch {
            s_cbranch_scc1(rel)
        } else {
            s_branch(rel)
        };
    }

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1);
    let module = emit_split("ladder_linear_multi_acc_det", &program);
    let module2 = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit2");
    assert_eq!(module.words, module2.words, "non-deterministic emission");
    let (_, loops, switches, _, _) = main_cf_stats(&module.words);
    assert_eq!(loops, 0, "linear ladder must emit 0 OpLoopMerge");
    assert_eq!(switches, 0, "linear ladder must emit 0 OpSwitch");
    assert_eq!(
        fn_var_and_ptr_counts(&module.words),
        (0, 0),
        "linear ladder must emit 0 Function OpVariables and 0 OpTypePointer Function"
    );
    assert_spirv_dominance_and_structure(&module.words, "ladder_linear_multi_acc_det");

    assert_eq!(run_cfg_shader(&module, 20, 1), Some(1 + 2 + 3 + 4 + 5));
    assert_eq!(run_cfg_shader(&module, 20, 2), Some(10 + 20 + 30 + 40 + 5));
    assert_eq!(run_cfg_shader(&module, 20, 3), Some(11 + 22 + 33 + 44 + 5));
    assert_eq!(run_cfg_shader(&module, 99, 0), Some(63));
}

fn count_main_op(words: &[u32], target_op: u32) -> usize {
    let insts = instructions(words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    insts[main..]
        .iter()
        .filter(|&&(op, _)| op == target_op)
        .count()
}

fn s_getpc_b64(dst_lo: u8) -> u32 {
    0xBE80_1F00 | ((dst_lo as u32) << 16)
}

fn s_setpc_b64(src_lo: u8) -> u32 {
    0xBE80_2000 | (src_lo as u32)
}

fn s_addc_u32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8200_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

fn s_sub_u32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8080_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

fn s_and_b32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8700_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

fn s_or_b32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8800_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

fn s_xor_b32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8900_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

fn s_lshl_b32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8F00_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

fn s_add_u32_lit(dst: u8, src: u8, lit: u32) -> [u32; 2] {
    [0x8000_FF00 | ((dst as u32) << 16) | (src as u32), lit]
}

#[test]
fn dead_only_jump_steps_fold_with_getpc_and_setpc() {
    // Part A: dead `s_getpc_b64 + s_add_u32 + s_addc_u32` before `s_branch`.
    //   B0: s5 = 11; if (s0 == 0) goto B1 else goto D1
    //   B1: if (s1 == 0) goto M else goto T
    //   D1: s_getpc_b64 s[8:9]; s_add_u32 s8, s8, 12; s_addc_u32 s9, s9, 0; s_branch T
    //   T:  s5 = 42
    //   M:  store s5; end
    let words_branch = [
        s_mov_imm(5, 11),        // 0
        s_cmp_eq_imm(0, 0),      // 1
        s_cbranch_scc0(3),       // 2 -> D1 (word 6)
        s_cmp_eq_imm(1, 0),      // 3: B1
        s_cbranch_scc1(7),       // 4 -> M (word 12)
        s_branch(5),             // 5 -> T (word 11)
        s_getpc_b64(8),          // 6: D1 (dead getpc chain)
        s_add_u32_imm(8, 8, 12), // 7
        s_addc_u32_imm(9, 9, 0), // 8
        s_add_u32_imm(10, 0, 1), // 9 (dead, reads defined input s0)
        s_branch(0),             // 10 -> T (word 11)
        s_mov_imm(5, 42),        // 11: T
        0x7E00_0205,             // 12: M: store s5
        0x7E02_0280,             // 13
        0xDC70_8000,             // 14
        0x0002_0001,             // 15
        S_ENDPGM,                // 16
    ];
    let prog_b = build(&words_branch, false);
    let plan_b = crate::cfg::plan(&prog_b).expect("structured");
    assert_eq!(plan_b.ladders.len(), 1);
    let mod_b = emit_split("ladder_dead_only_getpc_branch", &prog_b);
    assert_spirv_dominance_and_structure(&mod_b.words, "ladder_dead_only_getpc_branch");
    assert_eq!(fn_var_and_ptr_counts(&mod_b.words), (0, 0));
    assert_eq!(count_main_op(&mod_b.words, OP_LOOP_MERGE), 0);
    assert_eq!(
        count_main_op(&mod_b.words, OP_SELECTION_MERGE),
        0,
        "dead-only getpc jump step + pure steps should leave 0 OpSelectionMerge"
    );
    for s0 in 0..3 {
        for s1 in 0..3 {
            let expected = if s0 == 0 && s1 == 0 { 11 } else { 42 };
            assert_eq!(
                run_cfg_shader(&mod_b, s0, s1),
                Some(expected),
                "branch s0={s0} s1={s1}"
            );
        }
    }

    // Part B: resolved far-jump trampoline `s_getpc_b64 + s_add_u32 + s_addc_u32 + s_setpc_b64`.
    let mut words_setpc = vec![
        s_mov_imm(5, 17),        // 0
        s_cmp_eq_imm(0, 0),      // 1
        s_cbranch_scc0(3),       // 2 -> D1 (word 6)
        s_cmp_eq_imm(1, 0),      // 3: B1
        0,                       // 4 -> M (patched)
        0,                       // 5 -> T (patched)
        s_getpc_b64(8),          // 6: D1: pc4 = 7 * 4 = 28
        0,                       // 7: s_add_u32 s8, s8, lit (patched)
        0,                       // 8: lit (patched)
        s_addc_u32_imm(9, 9, 0), // 9
        s_setpc_b64(8),          // 10 -> T
    ];
    let t_pc = words_setpc.len(); // 11
    words_setpc.push(s_mov_imm(5, 55)); // 11: T
    let m_pc = words_setpc.len(); // 12
    words_setpc.extend(STORE_S5);
    words_setpc.push(S_ENDPGM);
    words_setpc[4] = s_cbranch_scc1((m_pc as isize - 5) as i16);
    words_setpc[5] = s_branch((t_pc as isize - 6) as i16);
    let delta = ((t_pc - 7) * 4) as u32;
    let [add_op, add_lit] = s_add_u32_lit(8, 8, delta);
    words_setpc[7] = add_op;
    words_setpc[8] = add_lit;

    let prog_s = build(&words_setpc, false);
    let plan_s = crate::cfg::plan(&prog_s).expect("structured");
    assert_eq!(plan_s.ladders.len(), 1);
    let mod_s = emit_split("ladder_dead_only_setpc", &prog_s);
    assert_spirv_dominance_and_structure(&mod_s.words, "ladder_dead_only_setpc");
    assert_eq!(fn_var_and_ptr_counts(&mod_s.words), (0, 0));
    assert_eq!(count_main_op(&mod_s.words, OP_LOOP_MERGE), 0);
    assert_eq!(
        count_main_op(&mod_s.words, OP_SELECTION_MERGE),
        0,
        "resolved s_setpc_b64 jump step should fold away cleanly"
    );
    for s0 in 0..3 {
        for s1 in 0..3 {
            let expected = if s0 == 0 && s1 == 0 { 17 } else { 55 };
            assert_eq!(
                run_cfg_shader(&mod_s, s0, s1),
                Some(expected),
                "setpc s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn pure_alu_linear_ladder_predication_reduces_blocks_and_matches_model() {
    // Pure-ALU ladder exercising:
    //   - `Exit::Jump` pure-ALU step
    //   - `Exit::Branch` with both `s_cbranch_scc0` and `s_cbranch_scc1`
    //   - multiple phis (`s4`, `s5`)
    //   - `step_defined_live_after` value (`s6`) read in a later step AND at exit
    //   - pure integer/bitwise ops (`add`, `sub`, `and`, `or`, `xor`, `lshl`, `cselect`)
    let mut words = Vec::new();
    // b0: s4 = s1 + 1; s6 = s1 ^ 3; if (s0 == 0) goto S1 else goto S2
    words.push(s_add_u32_imm(4, 1, 1));
    words.push(s_xor_b32_imm(6, 1, 3));
    words.push(s_cmp_eq_imm(0, 0));
    let b0_br = words.len();
    words.push(0); // -> S2 (scc0)

    // S1: s4 = s4 + 5; s6 = (s6 << 1) | 1; if (s0 != 0) goto S3 (scc1) else goto S2
    let _s1_pc = words.len();
    words.push(s_add_u32_imm(4, 4, 5));
    words.push(s_lshl_b32_imm(6, 6, 1));
    words.push(s_or_b32_imm(6, 6, 1));
    words.push(s_cmp_eq_imm(1, 0));
    let s1_br = words.len();
    words.push(0); // -> S3 (scc1)

    // S2: s4 = (s4 - 1) & 15; s5 = s4 + s6; if (s1 == 2) goto EXIT (scc1) else goto S3
    let s2_pc = words.len();
    words.push(s_sub_u32_imm(4, 4, 1));
    words.push(s_and_b32_imm(4, 4, 15));
    words.push(0x8005_0604); // s_add_u32 s5, s4, s6
    words.push(s_cmp_eq_imm(1, 2));
    let s2_br = words.len();
    words.push(0); // -> EXIT (scc1)

    // S3 (Jump): s4 = s4 ^ 7; s5 = s4 + s6; goto EXIT
    let s3_pc = words.len();
    words.push(s_xor_b32_imm(4, 4, 7));
    words.push(0x8005_0604); // s_add_u32 s5, s4, s6
    let s3_br = words.len();
    words.push(0); // -> EXIT

    // EXIT: store s5; end
    let exit_pc = words.len();
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    words[b0_br] = s_cbranch_scc0((s2_pc as isize - (b0_br + 1) as isize) as i16);
    words[s1_br] = s_cbranch_scc1((s3_pc as isize - (s1_br + 1) as isize) as i16);
    words[s2_br] = s_cbranch_scc1((exit_pc as isize - (s2_br + 1) as isize) as i16);
    words[s3_br] = s_branch((exit_pc as isize - (s3_br + 1) as isize) as i16);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1, "expected ladder");
    let module = emit_split("ladder_pure_alu_predicated", &program);
    assert_spirv_dominance_and_structure(&module.words, "ladder_pure_alu_predicated");

    let (labels, loops, switches, _, sel_merges) = main_cf_stats(&module.words);
    assert_eq!(fn_var_and_ptr_counts(&module.words), (0, 0));
    assert_eq!(loops, 0);
    assert_eq!(switches, 0);
    assert_eq!(
        sel_merges, 0,
        "all pure-ALU steps should be predicated (0 OpSelectionMerge)"
    );
    assert_eq!(
        count_main_op(&module.words, OP_PHI),
        0,
        "fully predicated ladder should emit 0 OpPhi"
    );
    assert!(
        labels <= 2,
        "fully predicated single-exit ladder should collapse into <=2 blocks, got {labels}"
    );

    let model = |s0: u32, s1: u32| -> u32 {
        let mut s4 = s1.wrapping_add(1);
        let mut s6 = s1 ^ 3;
        if s0 == 0 {
            s4 = s4.wrapping_add(5);
            s6 = (s6 << 1) | 1;
            if s1 == 0 {
                // S3
                s4 ^= 7;
                return s4.wrapping_add(s6);
            }
        }
        // S2
        s4 = s4.wrapping_sub(1) & 15;
        let s5 = s4.wrapping_add(s6);
        if s1 == 2 {
            return s5;
        }
        // S3
        s4 ^= 7;
        s4.wrapping_add(s6)
    };
    for s0 in 0..3 {
        for s1 in 0..6 {
            assert_eq!(
                run_cfg_shader(&module, s0, s1),
                Some(model(s0, s1)),
                "s0={s0} s1={s1}"
            );
        }
    }
}

#[test]
fn pure_alu_multi_exit_ladder_predication_updates_selector_and_matches_model() {
    // Loop whose body contains a pure-ALU ladder with two distinct exits
    // leaving the loop to `E0` (s5 = s4 + 100) and `E1` (s5 = s4 + 200).
    let mut words = Vec::new();
    words.push(s_mov_imm(4, 0)); // 0: s4 = 0
    // L: loop header
    let l_pc = words.len();
    words.push(s_add_u32_imm(4, 4, 1));
    words.push(s_cmp_eq_imm(0, 0));
    let b0_br = words.len();
    words.push(0); // -> B2 (scc0)

    // B1: s4 += 10; if (s1 == 1) goto E0 else goto B2
    let b1_pc = words.len();
    words.push(s_add_u32_imm(4, 4, 10));
    words.push(s_cmp_eq_imm(1, 1));
    let b1_br = words.len();
    words.push(0); // -> E0

    // B2: s4 += 20; if (s1 == 2) goto E1 else goto B3
    let b2_pc = words.len();
    words.push(s_add_u32_imm(4, 4, 20));
    words.push(s_cmp_eq_imm(1, 2));
    let b2_br = words.len();
    words.push(0); // -> E1

    // B3: if (s0 == 9) goto L else goto E0
    let _b3_pc = words.len();
    words.push(s_cmp_eq_imm(0, 9)); // false unless s0 == 9
    let b3_br = words.len();
    words.push(0); // -> L (scc1)
    let b3_fall = words.len();
    words.push(0); // -> E0

    // E0: s5 = s4 + 100; goto M
    let e0_pc = words.len();
    words.extend(s_add_u32_lit(5, 4, 100));
    let e0_br = words.len();
    words.push(0); // -> M

    // E1: s5 = s4 + 200; goto M
    let e1_pc = words.len();
    words.extend(s_add_u32_lit(5, 4, 200));
    let e1_br = words.len();
    words.push(0); // -> M

    // M: store s5; end
    let m_pc = words.len();
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    words[b0_br] = s_cbranch_scc0((b2_pc as isize - (b0_br + 1) as isize) as i16);
    words[b1_br] = s_cbranch_scc1((e0_pc as isize - (b1_br + 1) as isize) as i16);
    words[b2_br] = s_cbranch_scc1((e1_pc as isize - (b2_br + 1) as isize) as i16);
    words[b3_br] = s_cbranch_scc1((l_pc as isize - (b3_br + 1) as isize) as i16);
    words[b3_fall] = s_branch((e0_pc as isize - (b3_fall + 1) as isize) as i16);
    words[e0_br] = s_branch((m_pc as isize - (e0_br + 1) as isize) as i16);
    words[e1_br] = s_branch((m_pc as isize - (e1_br + 1) as isize) as i16);
    let _ = b1_pc;

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert!(!plan.ladders.is_empty(), "expected multi-exit ladder");
    let module = emit_split("ladder_pure_alu_multi_exit", &program);
    assert_spirv_dominance_and_structure(&module.words, "ladder_pure_alu_multi_exit");
    assert_eq!(fn_var_and_ptr_counts(&module.words), (0, 0));

    // Only the multi-exit dispatch / loop merge should remain, NOT per-step OpSelectionMerge.
    let sel_merges = count_main_op(&module.words, OP_SELECTION_MERGE);
    assert!(
        sel_merges <= 2,
        "expected pure-ALU multi-exit ladder steps to predicate, got {sel_merges} OpSelectionMerge"
    );

    // s0=0, s1=1 -> L: s4=1 -> B1: s4=11 -> E0: 111
    assert_eq!(run_cfg_shader(&module, 0, 1), Some(111));
    // s0=0, s1=2 -> L: s4=1 -> B1: s4=11 -> B2: s4=31 -> E1: 231
    assert_eq!(run_cfg_shader(&module, 0, 2), Some(231));
    // s0=0, s1=0 -> L: s4=1 -> B1: s4=11 -> B2: s4=31 -> B3 -> E0: 131
    assert_eq!(run_cfg_shader(&module, 0, 0), Some(131));
    // s0=1, s1=2 -> L: s4=1 -> B2: s4=21 -> E1: 221
    assert_eq!(run_cfg_shader(&module, 1, 2), Some(221));
    // s0=1, s1=0 -> L: s4=1 -> B2: s4=21 -> B3 -> E0: 121
    assert_eq!(run_cfg_shader(&module, 1, 0), Some(121));
}

#[test]
fn mixed_pure_and_non_pure_ladder_keeps_valid_phi_predecessors() {
    // Ladder mixing pure-ALU steps BEFORE and AFTER non-pure steps:
    //   - S0 (pure): s4 = s1 + 1; if s0 == 0 goto Y else goto S1
    //   - S1 (non-pure: s_barrier): s_barrier; s4 += 2; if s0 == 1 goto Y else goto S2
    //   - S2 (pure): s4 += 4; if s0 == 2 goto Y else goto S3
    //   - S3 (non-pure: v_add_f32): v1 = 1.0 + 1.0; s4 += 8; if s0 == 3 goto Y else goto S4
    //   - S4 (non-pure: s_load_dword): s6 = load(s[2:3]); s4 += 16; if s0 == 4 goto Y else goto S5
    //   - S5 (pure): s4 += 32; if s0 == 5 goto Y else goto X
    //   - X: s5 = 99; goto M
    //   - Y: s5 = s4 + 100; goto M
    //   - M: store s5; end
    let mut words = Vec::new();
    let mut y_patches = Vec::new();

    // Entry (b0): s4 = 0; v3 = 1.0; if s0 == 10 goto S2 (skip S0, S1)
    words.push(s_mov_imm(4, 0));
    words.push(0x7E06_02F2); // v_mov_b32 v3, 1.0
    words.push(s_cmp_eq_imm(0, 10));
    let skip_br = words.len();
    words.push(0); // -> S2 (scc1)

    // S0 (pure)
    words.push(s_add_u32_imm(4, 1, 1));
    words.push(s_cmp_eq_imm(0, 0));
    let br0 = words.len();
    words.push(0);
    y_patches.push(br0);

    // S1 (non-pure: s_barrier)
    words.push(0xBF8A_0000); // s_barrier
    words.push(s_add_u32_imm(4, 4, 2));
    words.push(s_cmp_eq_imm(0, 1));
    let br1 = words.len();
    words.push(0);
    y_patches.push(br1);

    // S2 (pure, AFTER non-pure S1)
    let s2_pc = words.len();
    words.push(s_add_u32_imm(4, 4, 4));
    words.push(s_cmp_eq_imm(0, 2));
    let br2 = words.len();
    words.push(0);
    y_patches.push(br2);

    // S3 (non-pure: v_add_f32)
    words.push(0x0604_06F2); // v_add_f32 v2, 1.0, v3
    words.push(s_add_u32_imm(4, 4, 8));
    words.push(s_cmp_eq_imm(0, 3));
    let br3 = words.len();
    words.push(0);
    y_patches.push(br3);

    // S4 (non-pure: s_load_dword)
    words.push(0xF400_0181); // s_load_dword s6, s[2:3], null (0)
    words.push(0xFA00_0000);
    words.push(s_add_u32_imm(4, 4, 16));
    words.push(s_cmp_eq_imm(0, 4));
    let br4 = words.len();
    words.push(0);
    y_patches.push(br4);

    // S5 (pure, AFTER non-pure S4)
    words.push(s_add_u32_imm(4, 4, 32));
    words.push(s_cmp_eq_imm(0, 5));
    let br5 = words.len();
    words.push(0);
    y_patches.push(br5);

    // X: s5 = 99; goto M
    words.extend(s_mov_lit(5, 99));
    let x_br = words.len();
    words.push(0); // -> M

    // Y: s5 = s4 + 100; goto M
    let y_pc = words.len();
    words.extend(s_add_u32_lit(5, 4, 100));
    let y_br = words.len();
    words.push(0); // -> M

    let m_pc = words.len();
    words.extend(STORE_S5);
    words.push(S_ENDPGM);

    words[skip_br] = s_cbranch_scc1((s2_pc as isize - (skip_br + 1) as isize) as i16);
    for br in y_patches {
        words[br] = s_cbranch_scc1((y_pc as isize - (br + 1) as isize) as i16);
    }
    words[x_br] = s_branch((m_pc as isize - (x_br + 1) as isize) as i16);
    words[y_br] = s_branch((m_pc as isize - (y_br + 1) as isize) as i16);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.ladders.len(), 1, "expected ladder");
    let module = emit_split("ladder_mixed_pure_and_non_pure", &program);
    assert_spirv_dominance_and_structure(&module.words, "ladder_mixed_pure_and_non_pure");
    assert_eq!(fn_var_and_ptr_counts(&module.words), (0, 0));
    assert_eq!(count_main_op(&module.words, OP_LOOP_MERGE), 0);

    // Non-pure steps (S1 barrier, S3 float add, S4 s_load_dword) MUST remain unpredicated.
    assert_eq!(
        count_main_op(&module.words, 224), // OpControlBarrier
        1,
        "s_barrier must stay inside its guarded block"
    );
    let sel_merges = count_main_op(&module.words, OP_SELECTION_MERGE);
    assert!(
        sel_merges >= 3 && sel_merges < 6,
        "expected non-pure steps (barrier, float, smem) to keep OpSelectionMerge and pure steps to predicate, got {sel_merges}"
    );
    // Ensure OpControlBarrier is NOT in the entry block (block 0).
    let insts = instructions(&module.words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main");
    let mut cur_block = 0usize;
    let mut first_label_seen = false;
    for &(op, _) in &insts[main..] {
        if op == OP_LABEL {
            if first_label_seen {
                cur_block += 1;
            }
            first_label_seen = true;
        } else if op == 224 {
            assert!(
                cur_block > 0,
                "s_barrier must not be hoisted into the entry block"
            );
        }
    }

    assert_eq!(run_cfg_shader(&module, 0, 5), Some(6 + 100));
    assert_eq!(run_cfg_shader(&module, 1, 5), Some(6 + 2 + 100));
    assert_eq!(run_cfg_shader(&module, 2, 5), Some(6 + 2 + 4 + 100));
    assert_eq!(
        run_cfg_shader(&module, 5, 5),
        Some(6 + 2 + 4 + 8 + 16 + 32 + 100)
    );
    assert_eq!(run_cfg_shader(&module, 10, 5), Some(99));
}

#[test]
fn pure_alu_predication_with_divergent_exec_mask() {
    // Small ladder where `s_cbranch_execz` is NOT predicated, while the pure-ALU
    // steps under divergent EXEC ARE predicated!
    let mut words = vec![
        0x7E02_0285, // 0: v_mov_b32 v1, 5
        0x7E04_0280, // 1: v_mov_b32 v2, 0
        0x7D88_0088, // 2: v_cmp_gt_u32 vcc, 8, v0
        0xBE8C_246A, // 3: s_and_saveexec_b64 s[12:13], vcc
    ];
    let execz_br = words.len();
    words.push(0); // -> Y (execz)

    let mut y_patches = Vec::new();
    for k in 0..4u8 {
        words.push(0x7E02_0200 | (128 + (k as u32 + 1))); // v_mov_b32 v1, k+1
        words.push(s_cmp_eq_imm(0, k));
        let br = words.len();
        words.push(0);
        y_patches.push(br);
    }
    words.push(0x7E02_02BF); // X: v_mov_b32 v1, 63
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let x_br = words.len();
    words.push(0); // -> M

    let y_pc = words.len();
    words.push(0xBEFE_040C); // Y: s_mov_b64 exec, s[12:13]
    let y_br = words.len();
    words.push(0); // -> M

    let m_pc = words.len();
    words.extend([0xDC70_8000, 0x0002_0102, S_ENDPGM]);

    words[execz_br] =
        0xBF88_0000 | (((y_pc as isize - (execz_br + 1) as isize) as i16) as u16 as u32);
    for br in y_patches {
        words[br] = s_cbranch_scc1((y_pc as isize - (br + 1) as isize) as i16);
    }
    words[x_br] = s_branch((m_pc as isize - (x_br + 1) as isize) as i16);
    words[y_br] = s_branch((m_pc as isize - (y_br + 1) as isize) as i16);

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
    dump_module("ladder_pure_pred_exec_mask", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));
    assert_eq!(fn_var_and_ptr_counts(&module.words), (0, 0));
    assert_eq!(count_main_op(&module.words, OP_LOOP_MERGE), 0);
    assert_spirv_dominance_and_structure(&module.words, "ladder_pure_pred_exec_mask");

    const BASE: u64 = 0x3000_0000;
    let mut env0 = cfg_interp::Env {
        push: vec![0, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [9, 0, 0],
        ballot_bits: 0,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env0);
    assert_eq!(env0.memory.get(&BASE).copied(), Some(5));

    let mut env1 = cfg_interp::Env {
        push: vec![2, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [0, 0, 0],
        ballot_bits: 0b0101,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env1);
    assert_eq!(env1.memory.get(&BASE).copied(), Some(3));

    let mut env2 = cfg_interp::Env {
        push: vec![99, 0, BASE as u32, (BASE >> 32) as u32],
        local_id: [3, 0, 0],
        ballot_bits: 0b1010,
        memory: HashMap::new(),
    };
    cfg_interp::run(&module.words, &mut env2);
    assert_eq!(env2.memory.get(&BASE).copied(), Some(63));
}
