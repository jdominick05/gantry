//! Work that has to stay linear in the size of a program, counted rather than timed.

use super::*;
use crate::spirv::work_count::{self, Work};

const S_ENDPGM: u32 = 0xBF81_0000;

/// `if (v0 >= 2) v5 = 0;` through EXEC, in wave32: three instructions and a skip branch.
const EXEC_IF: [u32; 5] = [
    0x7D86_0082, // v_cmp_le_u32 vcc, 2, v0
    0xBE92_3C6A, // s_and_saveexec_b32 s18, vcc_lo
    0xBF88_0001, // s_cbranch_execz +1
    0x7E0A_0280, // v_mov_b32 v5, 0
    0xBEFE_0312, // s_mov_b32 exec_lo, s18
];

#[test]
fn edge_sets_ask_only_the_predecessors_of_a_block() {
    // `s_getpc_b64` selects the PC-relative analysis, which proves EXEC non-empty.
    let mut words = vec![0xBE8A_1F00]; // s_getpc_b64 s[10:11]
    for _ in 0..200 {
        words.extend(EXEC_IF);
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let blocks = program.blocks.len() as u64;
    assert!(blocks >= 400, "{blocks} blocks");

    work_count::take(Work::EdgeSetLookups);
    emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    let lookups = work_count::take(Work::EdgeSetLookups);
    assert!(lookups > 0, "the analysis did not run");
    assert!(
        lookups <= 16 * blocks,
        "{lookups} lookups for {blocks} blocks"
    );
}

/// `buffer_load_format_x v2, v1, s[0:3], null offen`.
const LOAD_FORMAT_X: [u32; 2] = [0xE000_1000, 0x7D00_0201];

#[test]
fn format_loads_share_one_map_of_scalar_definitions() {
    // The descriptor is in push constants, so no load can read its fourth word as a
    // constant, and each one asks where that value was written.
    let mut words = vec![0x7E02_0280]; // v_mov_b32 v1, 0
    for _ in 0..64 {
        words.extend(LOAD_FORMAT_X);
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);

    work_count::take(Work::ScalarDefMaps);
    emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    let maps = work_count::take(Work::ScalarDefMaps);
    // One for the module's inputs and one for its body.
    assert!((1..=2).contains(&maps), "{maps} maps for 64 loads");
}

/// A chain of `exits` early ways out, by turns to one end and to the one that
/// falls into it, which stores how far the chain came. Two ends in one chain
/// are what the ladder pass still has to structure.
fn early_exits(exits: u32) -> Vec<u32> {
    let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
    let mut branches = Vec::new();
    for i in 0..exits {
        words.push(0x8005_8105); // s_add_u32 s5, s5, 1
        words.push(0xBF06_8000 | ((i % 64) << 8)); // s_cmp_eq_u32 s0, i % 64
        branches.push(words.len());
        words.push(0xBF85_0000); // s_cbranch_scc1 end
    }
    let end = words.len();
    for (n, at) in branches.into_iter().enumerate() {
        words[at] |= (end + n % 2 - at - 1) as u32;
    }
    words.extend([
        0x8005_8105, // s_add_u32 s5, s5, 1
        0x7E00_0205, // v_mov_b32 v0, s5
        0x7E02_0280, // v_mov_b32 v1, 0
        0xDC70_8000, // global_store_dword v1, v0, s[2:3]
        0x0002_0001,
        S_ENDPGM,
    ]);
    words
}

#[test]
fn a_ladder_checks_the_arms_of_a_phi_once() {
    let program = build(&early_exits(200), false);
    let plan = crate::cfg::plan(&program).expect("plan");
    let steps: usize = plan.ladders.iter().map(|ladder| ladder.steps.len()).sum();
    assert!(steps >= 100, "{steps} ladder steps");
    let arms: usize = program
        .blocks
        .iter()
        .flat_map(|block| &block.phis)
        .map(|phi| phi.args.len())
        .sum();

    work_count::take(Work::PhiArmChecks);
    emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    let checks = work_count::take(Work::PhiArmChecks);
    assert!(checks > 0, "no ladder phi was checked");
    assert!(checks <= arms as u64, "{checks} checks for {arms} arms");
}

#[test]
fn mask_operations_share_one_set_of_read_values() {
    // Each `s_and_b64` of two masks writes SCC, which nothing reads, so whether the
    // program decides anything across the wave has to be asked for all of them.
    let mut words = vec![0x8784_7E7E; 200]; // s_and_b64 s[4:5], exec, exec
    words.push(S_ENDPGM);
    let program = build(&words, true);

    work_count::take(Work::ProgramReadWalks);
    emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    let walks = work_count::take(Work::ProgramReadWalks);
    assert!(
        (1..=4).contains(&walks),
        "{walks} walks for 200 mask operations"
    );
}
