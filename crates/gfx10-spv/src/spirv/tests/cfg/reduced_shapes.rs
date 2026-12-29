//! Small control-flow graphs that were once refused. Each runs against a walk
//! of the graph itself: every block folds its index into `s5`, and every
//! branch takes the next bit of `s0`, so a wrong edge, a skipped block or a
//! wrong phi changes the stored value.

use super::*;

/// The program's end; `[t, n]` is a branch, `[t, t]` a jump.
const END: usize = usize::MAX;
const EXIT: [usize; 2] = [END, END];

/// Longest walk an input may take to be compared.
const STEPS: u32 = 200;

fn sop2(op: u32, dst: u32, first: u32, second: u32) -> u32 {
    0x8000_0000 | (op << 23) | (dst << 16) | (second << 8) | first
}

/// The words of `graph`, whose block 0 nothing targets, with an `s_barrier`
/// in block `barrier`.
fn words(graph: &[[usize; 2]], barrier: Option<usize>) -> Vec<u32> {
    let body = |b: usize| {
        let mut words = Vec::new();
        if b == 0 {
            words.extend([s_mov_imm(4, 0), s_mov_imm(5, 0)]);
        }
        words.extend([
            sop2(0x26, 5, 5, 128 + 31),       // s_mul_i32 s5, s5, 31
            sop2(0x00, 5, 5, 128 + b as u32), // s_add_u32 s5, s5, b
        ]);
        if barrier == Some(b) {
            words.push(0xBF8A_0000);
        }
        let [taken, not_taken] = graph[b];
        if taken == END {
            words.extend(STORE_S5);
        } else if taken != not_taken {
            words.extend([
                sop2(0x20, 6, 0, 4),       // s_lshr_b32 s6, s0, s4
                sop2(0x0E, 6, 6, 128 + 1), // s_and_b32 s6, s6, 1
                s_add_u32_imm(4, 4, 1),
                s_cmp_lg_imm(6, 0),
            ]);
        }
        words
    };
    let size = |b: usize| {
        let [taken, not_taken] = graph[b];
        body(b).len()
            + if taken != END && taken != not_taken {
                2
            } else {
                1
            }
    };
    let mut at = vec![0];
    for b in 0..graph.len() {
        at.push(at[b] + size(b));
    }
    let mut out = Vec::new();
    for (b, &[taken, not_taken]) in graph.iter().enumerate() {
        out.extend(body(b));
        let offset = |target: usize, from: usize| (at[target] as i64 - from as i64 - 1) as i16;
        if taken == END {
            out.push(S_ENDPGM);
        } else if taken == not_taken {
            out.push(s_branch(offset(taken, out.len())));
        } else {
            out.push(s_cbranch_scc1(offset(taken, out.len())));
            out.push(s_branch(offset(not_taken, out.len())));
        }
    }
    out
}

/// What the graph itself stores for `s0`, unless it runs too long.
fn walk(graph: &[[usize; 2]], s0: u32) -> Option<u32> {
    let (mut b, mut bit, mut s5) = (0, 0u32, 0u32);
    for _ in 0..STEPS {
        s5 = s5.wrapping_mul(31).wrapping_add(b as u32);
        let [taken, not_taken] = graph[b];
        if taken == END {
            return Some(s5);
        }
        b = if taken == not_taken || (s0 >> (bit & 31)) & 1 != 0 {
            taken
        } else {
            not_taken
        };
        if taken != not_taken {
            bit += 1;
        }
    }
    None
}

/// Build, validate and run `graph` on every input that ends.
fn check(name: &str, graph: &[[usize; 2]]) {
    let program = build(&words(graph, None), false);
    let module = emit_split(name, &program);
    validate_vulkan_spirv(name, &module.words);
    let mut random = 0x9E37_79B9u32;
    let inputs = (0..256u32).chain(std::iter::repeat_with(move || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    }));
    let mut compared = 0;
    for s0 in inputs.take(2048) {
        if let Some(expected) = walk(graph, s0) {
            compared += 1;
            assert_eq!(
                run_cfg_shader(&module, s0, 0),
                Some(expected),
                "{name} s0={s0:#x}"
            );
        }
    }
    assert!(compared >= 256, "{name}: only {compared} inputs end");
}

/// A multi-exit loop inside a ladder, inside the region of a synthetic
/// selection merge, under an outer loop.
const LADDER_LOOP_IN_SELECTION: [[usize; 2]; 11] = [
    [1, 1],
    [10, 2],
    [4, 3],
    [2, 4],
    [10, 5],
    [7, 6],
    [9, 7],
    [9, 8],
    [7, 9],
    [5, 10],
    EXIT,
];

/// The same with the inner loop left through its own second exit.
const LADDER_LOOP_IN_SELECTION_EARLY: [[usize; 2]; 10] = [
    [1, 1],
    [9, 2],
    [9, 3],
    [5, 4],
    [7, 5],
    [7, 6],
    [5, 7],
    [3, 8],
    [9, 8],
    EXIT,
];

#[test]
fn a_multi_exit_loop_in_a_ladder_inside_a_selection_runs_like_its_graph() {
    check("ladder_loop_in_selection", &LADDER_LOOP_IN_SELECTION);
    check(
        "ladder_loop_in_selection_early",
        &LADDER_LOOP_IN_SELECTION_EARLY,
    );
}

/// A successor of a loop is also entered from before it, and no path from
/// either successor meets the other again.
const SHARED_SUCCESSOR: [[usize; 2]; 6] = [[1, 1], [4, 2], EXIT, EXIT, [5, 3], [2, 4]];

#[test]
fn a_shared_loop_successor_that_ends_the_program_is_copied() {
    check("shared_successor", &SHARED_SUCCESSOR);
}

#[test]
fn a_shared_loop_successor_with_a_barrier_stays_refused_by_name() {
    // A workgroup barrier is one instruction, so it is not copied.
    let program = build(&words(&SHARED_SUCCESSOR, Some(2)), false);
    assert_eq!(
        compute_refusal(&program, 4),
        "loop exit successor is shared"
    );
}
