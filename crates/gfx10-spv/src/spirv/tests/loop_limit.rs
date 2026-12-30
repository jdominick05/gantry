//! General per-entry compute loop bounds (`EmitOptions::with_loop_limit`) and
//! optional hit telemetry (`EmitOptions::with_loop_limit_report`).

use super::*;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};

const OUT_BASE: u64 = 0x0000_0003_0000_0000;
const IN_BASE: u64 = 0x0000_0004_0000_0000;
const TELEM_BASE: u64 = 0x0000_0005_0000_0000;
const REPORT_WORD_OFFSET: u32 = 20;
const UNWRITTEN: u32 = 0x5555_5555;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const S_BRANCH: u32 = 0xBF82_0000;
const S_CBRANCH_SCC0: u32 = 0xBF84_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;

const fn s_mov_imm(dst: u8, imm: u8) -> u32 {
    0xBE80_0380 | ((dst as u32) << 16) | (imm as u32)
}

const fn s_add_u32_imm(dst: u8, src: u8, imm: u8) -> u32 {
    0x8000_0000 | ((dst as u32) << 16) | ((128 + imm as u32) << 8) | (src as u32)
}

const fn s_cmp_eq_imm(src: u8, imm: u8) -> u32 {
    0xBF06_0000 | ((128 + imm as u32) << 8) | (src as u32)
}

const fn s_cmp_lt_u32(src0: u8, src1: u8) -> u32 {
    0xBF0A_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_load_dword(sdst: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | ((sdst as u32) << 6) | ((sbase as u32) >> 1),
        0xFA00_0000 | (offset & 0x1F_FFFF),
    ]
}

const fn v_mov_imm(vdst: u8, imm: u8) -> u32 {
    0x7E00_0280 | ((vdst as u32) << 17) | (imm as u32)
}

const fn v_mov_sgpr(vdst: u8, ssrc: u8) -> u32 {
    0x7E00_0200 | ((vdst as u32) << 17) | (ssrc as u32)
}

const fn v_add_nc_u32_imm1(vdst: u8, vsrc: u8) -> u32 {
    0x4A00_0081 | ((vdst as u32) << 17) | ((vsrc as u32) << 9)
}

const fn global_store_dword(vaddr: u8, vdata: u8, saddr: u8, offset: u16) -> [u32; 2] {
    [
        0xDC70_8000 | ((offset & 0x0FFF) as u32),
        ((saddr as u32) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

fn branch(words: &mut Vec<u32>, opcode: u32, target: usize) {
    let rel = (target as i32 - (words.len() as i32 + 1)) as u16 as u32;
    words.push(opcode | rel);
}

fn limit(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).expect("non-zero loop limit")
}

fn report() -> LoopLimitReport {
    LoopLimitReport {
        field: 1,
        lo_dword: 0,
        word_offset: REPORT_WORD_OFFSET,
    }
}

/// Field 0: `s[0:1]` = `OUT_BASE`, `s[2:3]` = `IN_BASE`.
/// Field 1: 64-bit telemetry BDA (unbound to SGPRs).
fn root_with_telemetry() -> (RootBlock, Vec<(u8, SgprBinding)>) {
    let root = RootBlock::layout(&[RootShape::Constants(4), RootShape::Constants(2)], false)
        .expect("root");
    let bindings = (0..4u32)
        .map(|d| (d as u8, SgprBinding::Constant { field: 0, dword: d }))
        .collect();
    (root, bindings)
}

fn emit_root(words: &[u32], options: EmitOptions) -> SpirvModule {
    let program = build(words, false);
    let (root, bindings) = root_with_telemetry();
    let module = emit_compute_root_with(
        &program,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        options,
    )
    .expect("emit");
    static MODULES: AtomicUsize = AtomicUsize::new(0);
    let name = format!("loop_limit_{}", MODULES.fetch_add(1, Ordering::Relaxed));
    validate_vulkan_spirv(&name, &module.words);
    module
}

fn run_with_inputs(
    words: &[u32],
    inputs: &[u32],
    telem_bda: u64,
    lanes: usize,
    options: EmitOptions,
) -> (SpirvModule, BTreeMap<u64, u32>) {
    let module = emit_root(words, options);
    let mut mem = BTreeMap::new();
    for (i, &val) in inputs.iter().enumerate() {
        mem.insert(IN_BASE + 4 * i as u64, val);
    }
    mem.insert(OUT_BASE, UNWRITTEN);
    mem.insert(OUT_BASE + 4, UNWRITTEN);
    for i in 0..32u64 {
        mem.insert(TELEM_BASE + 4 * i, 0);
    }
    let push = vec![
        OUT_BASE as u32,
        (OUT_BASE >> 32) as u32,
        IN_BASE as u32,
        (IN_BASE >> 32) as u32,
        telem_bda as u32,
        (telem_bda >> 32) as u32,
    ];
    if lanes == 1 {
        eval_spirv(&module.words, &push, &mut mem);
    } else {
        eval_spirv_wave(&module.words, &push, lanes, &mut mem);
    }
    (module, mem)
}

/// Read `N = mem[IN_BASE + 0]` into `s4`, loop `s5` from `0` while `s5 < s4`,
/// storing the running iteration count to `OUT_BASE + 0` each iteration and
/// storing the final count to `OUT_BASE + 4` after the loop (with optional
/// `s_barrier`).
fn memory_counted_loop(barrier: bool) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(s_load_dword(4, 2, 0));
    w.push(s_mov_imm(5, 0));
    w.push(v_mov_imm(0, 0));
    w.push(v_mov_imm(1, 0));
    let top = w.len();
    w.push(s_cmp_lt_u32(5, 4));
    let exit_branch = w.len();
    w.push(0);
    w.push(v_add_nc_u32_imm1(1, 1));
    w.extend(global_store_dword(0, 1, 0, 0));
    w.push(s_add_u32_imm(5, 5, 1));
    branch(&mut w, S_BRANCH, top);
    let exit = w.len();
    let rel = (exit as i32 - (exit_branch as i32 + 1)) as u16 as u32;
    w[exit_branch] = S_CBRANCH_SCC0 | rel;
    if barrier {
        w.push(S_BARRIER);
    }
    w.extend(global_store_dword(0, 1, 0, 4));
    w.push(S_ENDPGM);
    w
}

/// Outer loop `0..mem[IN_BASE + 0]` (ordinal 0) around inner loop
/// `0..mem[IN_BASE + 4]` (ordinal 1), incrementing `v1` and storing it to
/// `OUT_BASE + 0` on each inner iteration, then to `OUT_BASE + 4` after the
/// outer loop.
fn nested_memory_loops() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(s_load_dword(4, 2, 0)); // s4 = outer_n
    w.extend(s_load_dword(5, 2, 4)); // s5 = inner_n
    w.push(s_mov_imm(6, 0)); // s6 = outer_i
    w.push(v_mov_imm(0, 0));
    w.push(v_mov_imm(1, 0));

    let outer_top = w.len();
    w.push(s_cmp_lt_u32(6, 4));
    let outer_exit_br = w.len();
    w.push(0);

    w.push(s_mov_imm(7, 0)); // s7 = inner_i
    let inner_top = w.len();
    w.push(s_cmp_lt_u32(7, 5));
    let inner_exit_br = w.len();
    w.push(0);
    w.push(v_add_nc_u32_imm1(1, 1));
    w.extend(global_store_dword(0, 1, 0, 0));
    w.push(s_add_u32_imm(7, 7, 1));
    branch(&mut w, S_BRANCH, inner_top);

    let inner_exit = w.len();
    let rel_in = (inner_exit as i32 - (inner_exit_br as i32 + 1)) as u16 as u32;
    w[inner_exit_br] = S_CBRANCH_SCC0 | rel_in;
    w.push(s_add_u32_imm(6, 6, 1));
    branch(&mut w, S_BRANCH, outer_top);

    let outer_exit = w.len();
    let rel_out = (outer_exit as i32 - (outer_exit_br as i32 + 1)) as u16 as u32;
    w[outer_exit_br] = S_CBRANCH_SCC0 | rel_out;
    w.extend(global_store_dword(0, 1, 0, 4));
    w.push(S_ENDPGM);
    w
}

/// Two sequential loops: loop 0 runs `mem[IN_BASE + 0]` times, loop 1 runs
/// `mem[IN_BASE + 4]` times, accumulating into `v1`.
fn two_sequential_loops() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(s_load_dword(4, 2, 0)); // n0
    w.extend(s_load_dword(5, 2, 4)); // n1
    w.push(v_mov_imm(0, 0));
    w.push(v_mov_imm(1, 0));

    w.push(s_mov_imm(6, 0));
    let top0 = w.len();
    w.push(s_cmp_lt_u32(6, 4));
    let exit0_br = w.len();
    w.push(0);
    w.push(v_add_nc_u32_imm1(1, 1));
    w.extend(global_store_dword(0, 1, 0, 0));
    w.push(s_add_u32_imm(6, 6, 1));
    branch(&mut w, S_BRANCH, top0);
    let after0 = w.len();
    w[exit0_br] = S_CBRANCH_SCC0 | ((after0 as i32 - (exit0_br as i32 + 1)) as u16 as u32);

    w.push(s_mov_imm(7, 0));
    let top1 = w.len();
    w.push(s_cmp_lt_u32(7, 5));
    let exit1_br = w.len();
    w.push(0);
    w.push(v_add_nc_u32_imm1(1, 1));
    w.extend(global_store_dword(0, 1, 0, 0));
    w.push(s_add_u32_imm(7, 7, 1));
    branch(&mut w, S_BRANCH, top1);
    let after1 = w.len();
    w[exit1_br] = S_CBRANCH_SCC0 | ((after1 as i32 - (exit1_br as i32 + 1)) as u16 as u32);

    w.extend(global_store_dword(0, 1, 0, 4));
    w.push(S_ENDPGM);
    w
}

/// Loop whose header is also the entry of a selection ladder (`ladder_at[hdr]`).
fn split_header_ladder_loop() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(s_load_dword(6, 2, 0)); // 0..2: s6 = N
    w.push(s_mov_imm(7, 0)); // 2
    w.push(s_mov_imm(8, 1)); // 3
    w.push(s_mov_imm(4, 0)); // 4: iter
    w.push(s_mov_imm(5, 0)); // 5: accum
    w.push(v_mov_imm(0, 0)); // 6
    let hdr = w.len(); // 7: loop header + ladder entry
    w.push(s_add_u32_imm(5, 5, 1)); // 7
    w.push(s_cmp_eq_imm(7, 0)); // 8
    w.push(S_CBRANCH_SCC1 | 4); // 9: -> S (14)
    w.push(s_cmp_eq_imm(8, 0)); // 10: H
    w.push(S_CBRANCH_SCC1 | 2); // 11: -> S (14)
    w.push(s_add_u32_imm(5, 5, 20)); // 12: A
    w.push(S_BRANCH | 2); // 13: -> M (16)
    w.push(s_add_u32_imm(5, 5, 10)); // 14: S
    w.push(S_BRANCH); // 15: -> M (16)
    w.push(v_mov_sgpr(1, 5)); // 16: M
    w.extend(global_store_dword(0, 1, 0, 0)); // 17..19
    w.push(s_add_u32_imm(4, 4, 1)); // 19
    w.push(s_cmp_lt_u32(4, 6)); // 20
    branch(&mut w, S_CBRANCH_SCC1, hdr); // 21: -> hdr (7)
    w.extend(global_store_dword(0, 1, 0, 4)); // 22..24
    w.push(S_ENDPGM); // 24
    w
}

/// Outer selection ladder containing `LadderStep::Loop(0)` whose round count is
/// read from `mem[IN_BASE + 0]` (`mem[IN_BASE + 4] == 2` enters the loop).
fn loop_step_inside_ladder() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(s_load_dword(7, 2, 0)); // s7 = N
    w.extend(s_load_dword(6, 2, 4)); // s6 = selector
    w.push(s_mov_imm(4, 0));
    w.push(s_mov_imm(5, 0));
    w.push(v_mov_imm(0, 0));
    w.push(s_cmp_eq_imm(6, 0));
    let br_e0 = w.len();
    w.push(0);
    w.push(s_mov_imm(5, 3));
    w.push(s_cmp_eq_imm(6, 1));
    let br_e1 = w.len();
    w.push(0);
    let lh = w.len();
    w.push(s_add_u32_imm(5, 5, 1));
    w.push(v_mov_sgpr(1, 5));
    w.extend(global_store_dword(0, 1, 0, 0));
    w.push(s_add_u32_imm(4, 4, 1));
    w.push(s_cmp_lt_u32(4, 7));
    branch(&mut w, S_CBRANCH_SCC1, lh);
    w.push(s_add_u32_imm(5, 5, 20));
    let e = w.len();
    w.push(s_add_u32_imm(5, 5, 50));
    w.push(v_mov_sgpr(1, 5));
    w.extend(global_store_dword(0, 1, 0, 4));
    w.push(S_ENDPGM);
    w[br_e0] = S_CBRANCH_SCC1 | ((e as i32 - (br_e0 as i32 + 1)) as u16 as u32);
    w[br_e1] = S_CBRANCH_SCC1 | ((e as i32 - (br_e1 as i32 + 1)) as u16 as u32);
    w
}

#[test]
fn memory_count_max_u32_ends_at_limit_plus_one() {
    let code = memory_counted_loop(false);
    for bound in [1, 8, 32] {
        let options = EmitOptions::default()
            .with_loop_limit(limit(bound))
            .with_loop_limit_report(report());
        let (module, mem) = run_with_inputs(&code, &[u32::MAX], TELEM_BASE, 1, options);
        assert_eq!(module.loop_bound, LoopBound::Loops(1));
        assert_eq!(
            mem[&OUT_BASE], bound,
            "body executes `limit` iterations; header entry `limit + 1` leaves"
        );
        assert_eq!(
            mem[&(OUT_BASE + 4)], UNWRITTEN,
            "store after the loop is skipped on return"
        );
        assert_eq!(mem[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))], 1);
        assert_eq!(
            mem[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
            1,
            "loop ordinal 0 recorded as 1-based umax"
        );
    }

    // Zero telemetry BDA still stops the loop without writing memory at 0.
    let (_, zero_bda_mem) = run_with_inputs(
        &code,
        &[u32::MAX],
        0,
        1,
        EmitOptions::default()
            .with_loop_limit(limit(4))
            .with_loop_limit_report(report()),
    );
    assert_eq!(zero_bda_mem[&OUT_BASE], 4);
    assert_eq!(zero_bda_mem[&(OUT_BASE + 4)], UNWRITTEN);
    assert!(!zero_bda_mem.contains_key(&0));
}

#[test]
fn loop_below_limit_matches_unbounded_result() {
    let code = memory_counted_loop(false);
    let (_, unbounded) = run_with_inputs(&code, &[5], TELEM_BASE, 1, EmitOptions::default());
    let (module, bounded) = run_with_inputs(
        &code,
        &[5],
        TELEM_BASE,
        1,
        EmitOptions::default()
            .with_loop_limit(limit(16))
            .with_loop_limit_report(report()),
    );
    assert_eq!(module.loop_bound, LoopBound::Loops(1));
    assert_eq!(bounded, unbounded);
    assert_eq!(bounded[&OUT_BASE], 5);
    assert_eq!(bounded[&(OUT_BASE + 4)], 5);
    assert_eq!(bounded[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))], 0);
    assert_eq!(
        bounded[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        0
    );
}

#[test]
fn nested_loops_count_independently_per_entry() {
    let code = nested_memory_loops();
    let options = EmitOptions::default()
        .with_loop_limit(limit(6))
        .with_loop_limit_report(report());

    // 4 outer * 4 inner = 16 > 6 total, yet neither loop reaches limit 6.
    let (module, mem) = run_with_inputs(&code, &[4, 4], TELEM_BASE, 1, options.clone());
    assert_eq!(module.loop_bound, LoopBound::Loops(2));
    assert_eq!(mem[&OUT_BASE], 16);
    assert_eq!(mem[&(OUT_BASE + 4)], 16);
    assert_eq!(mem[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))], 0);
    assert_eq!(
        mem[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        0
    );

    // Inner loop (ordinal 1) hangs: stops at 6 inner iterations, reports ordinal 2.
    let (_, mem_in) = run_with_inputs(&code, &[4, u32::MAX], TELEM_BASE, 1, options.clone());
    assert_eq!(mem_in[&OUT_BASE], 6);
    assert_eq!(mem_in[&(OUT_BASE + 4)], UNWRITTEN);
    assert_eq!(mem_in[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))], 1);
    assert_eq!(
        mem_in[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        2
    );

    // Outer loop (ordinal 0) hangs with short inner (2): runs 6 * 2 = 12, reports ordinal 1.
    let (_, mem_out) = run_with_inputs(&code, &[u32::MAX, 2], TELEM_BASE, 1, options);
    assert_eq!(mem_out[&OUT_BASE], 12);
    assert_eq!(mem_out[&(OUT_BASE + 4)], UNWRITTEN);
    assert_eq!(
        mem_out[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))],
        1
    );
    assert_eq!(
        mem_out[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        1
    );
}

#[test]
fn loop_entered_twice_and_sequential_loops_reset_counter() {
    let options = EmitOptions::default()
        .with_loop_limit(limit(6))
        .with_loop_limit_report(report());

    // Same inner loop entered twice (outer = 2, inner = 5): 10 > 6 total, completes.
    let (_, mem_twice) = run_with_inputs(
        &nested_memory_loops(),
        &[2, 5],
        TELEM_BASE,
        1,
        options.clone(),
    );
    assert_eq!(mem_twice[&OUT_BASE], 10);
    assert_eq!(mem_twice[&(OUT_BASE + 4)], 10);
    assert_eq!(
        mem_twice[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))],
        0
    );

    // Two sequential loops of 4 iterations each (total 8 > 6): both complete.
    let seq = two_sequential_loops();
    let (module, mem_seq) = run_with_inputs(&seq, &[4, 4], TELEM_BASE, 1, options.clone());
    assert_eq!(module.loop_bound, LoopBound::Loops(2));
    assert_eq!(mem_seq[&OUT_BASE], 8);
    assert_eq!(mem_seq[&(OUT_BASE + 4)], 8);
    assert_eq!(
        mem_seq[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))],
        0
    );

    // Loop 0 finishes (4), loop 1 (ordinal 1) hangs: runs 4 + 6 = 10, reports ordinal 2.
    let (_, mem_second) = run_with_inputs(&seq, &[4, u32::MAX], TELEM_BASE, 1, options);
    assert_eq!(mem_second[&OUT_BASE], 10);
    assert_eq!(mem_second[&(OUT_BASE + 4)], UNWRITTEN);
    assert_eq!(
        mem_second[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))],
        1
    );
    assert_eq!(
        mem_second[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        2
    );
}

#[test]
fn loops_in_selection_ladders_are_bounded() {
    let options = EmitOptions::default()
        .with_loop_limit(limit(5))
        .with_loop_limit_report(report());

    // 1. Loop whose header is `ladder.entry`.
    let hdr_ladder = split_header_ladder_loop();
    let plan_hdr = crate::cfg::plan(&build(&hdr_ladder, false)).expect("plan");
    assert_eq!(plan_hdr.ladders.len(), 1);
    let (mod_ok, mem_ok) = run_with_inputs(&hdr_ladder, &[3], TELEM_BASE, 1, options.clone());
    assert_eq!(mod_ok.loop_bound, LoopBound::Loops(1));
    assert_eq!(mem_ok[&OUT_BASE], 33);
    assert_eq!(mem_ok[&(OUT_BASE + 4)], 33);
    assert_eq!(mem_ok[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))], 0);

    let (_, mem_stop) = run_with_inputs(&hdr_ladder, &[u32::MAX], TELEM_BASE, 1, options.clone());
    assert_eq!(mem_stop[&OUT_BASE], 55);
    assert_eq!(mem_stop[&(OUT_BASE + 4)], UNWRITTEN);
    assert_eq!(
        mem_stop[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))],
        1
    );
    assert_eq!(
        mem_stop[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        1
    );

    // 2. `LadderStep::Loop(0)` inside an outer selection ladder.
    let step_ladder = loop_step_inside_ladder();
    let plan_step = crate::cfg::plan(&build(&step_ladder, false)).expect("plan");
    assert_eq!(plan_step.ladders.len(), 1);
    assert!(
        plan_step.ladders[0]
            .steps
            .contains(&crate::cfg::LadderStep::Loop(0))
    );
    let (_, mem_step_ok) = run_with_inputs(&step_ladder, &[3, 2], TELEM_BASE, 1, options.clone());
    assert_eq!(mem_step_ok[&OUT_BASE], 6);
    assert_eq!(mem_step_ok[&(OUT_BASE + 4)], 76);

    let (_, mem_step_stop) = run_with_inputs(&step_ladder, &[u32::MAX, 2], TELEM_BASE, 1, options);
    assert_eq!(mem_step_stop[&OUT_BASE], 8);
    assert_eq!(mem_step_stop[&(OUT_BASE + 4)], UNWRITTEN);
    assert_eq!(
        mem_step_stop[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))],
        1
    );
    assert_eq!(
        mem_step_stop[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        1
    );
}

#[test]
fn barrier_and_non_compute_are_refused_by_name_with_identical_words() {
    let barrier_code = memory_counted_loop(true);
    let plain = emit_root(&barrier_code, EmitOptions::default());
    let bounded = emit_root(
        &barrier_code,
        EmitOptions::default()
            .with_loop_limit(limit(8))
            .with_loop_limit_report(report()),
    );
    assert_eq!(plain.loop_bound, LoopBound::Off);
    assert_eq!(
        bounded.loop_bound,
        LoopBound::Refused("loop bound with a barrier")
    );
    assert_eq!(plain.words, bounded.words);

    // Non-compute (vertex) stage refuses by name and leaves words untouched.
    let vs_words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0xF800_08CF,    // exp pos0, done
        0x0000_0000,
        S_ENDPGM,
    ];
    let vs_prog = build(&vs_words, false);
    let empty_root = RootBlock::layout(&[], false).expect("root");
    let vs_plain = emit_vertex_root_with_options(
        &vs_prog,
        &no_io(),
        &empty_root,
        &[],
        VertexOptions::default(),
        &ParamWidths::default(),
        EmitOptions::default(),
    )
    .expect("vertex plain");
    let vs_bounded = emit_vertex_root_with_options(
        &vs_prog,
        &no_io(),
        &empty_root,
        &[],
        VertexOptions::default(),
        &ParamWidths::default(),
        EmitOptions::default().with_loop_limit(limit(8)),
    )
    .expect("vertex bounded");
    assert_eq!(vs_plain.loop_bound, LoopBound::Off);
    assert_eq!(
        vs_bounded.loop_bound,
        LoopBound::Refused("loop bound outside compute")
    );
    assert_eq!(vs_plain.words, vs_bounded.words);
}

#[test]
fn off_by_default_and_loopless_modules_emit_identical_words() {
    let code = memory_counted_loop(false);
    let program = build(&code, false);
    let (root, bindings) = root_with_telemetry();
    let baseline = emit_compute_root(&program, &no_io(), &root, &bindings, [32, 1, 1], 0)
        .expect("baseline");
    let default_opts = emit_compute_root_with(
        &program,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default(),
    )
    .expect("default");
    let report_only = emit_compute_root_with(
        &program,
        &no_io(),
        &root,
        &bindings,
        [32, 1, 1],
        0,
        EmitOptions::default().with_loop_limit_report(report()),
    )
    .expect("report only");
    assert_eq!(baseline.loop_bound, LoopBound::Off);
    assert_eq!(baseline.words, default_opts.words);
    assert_eq!(baseline.words, report_only.words);

    // Loopless compute shader stays word-identical even with the option on.
    let loopless = [v_mov_imm(0, 0), v_mov_imm(1, 7), S_ENDPGM];
    let ll_off = emit_root(&loopless, EmitOptions::default());
    let ll_on = emit_root(&loopless, EmitOptions::default().with_loop_limit(limit(8)));
    assert_eq!(ll_on.loop_bound, LoopBound::Loops(0));
    assert_eq!(ll_off.words, ll_on.words);
}

#[test]
fn report_counts_multiple_invocations_and_validates_target() {
    let code = memory_counted_loop(false);
    let options = EmitOptions::default()
        .with_loop_limit(limit(4))
        .with_loop_limit_report(report());
    let (_, mem) = run_with_inputs(&code, &[u32::MAX], TELEM_BASE, 4, options.clone());
    assert_eq!(mem[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET))], 4);
    assert_eq!(
        mem[&(TELEM_BASE + 4 * u64::from(REPORT_WORD_OFFSET + 1))],
        1
    );

    // u32::MAX limit validates and leaves a short loop untouched.
    let (_, mem_max) = run_with_inputs(
        &code,
        &[3],
        TELEM_BASE,
        1,
        EmitOptions::default().with_loop_limit(limit(u32::MAX)),
    );
    assert_eq!(mem_max[&OUT_BASE], 3);
    assert_eq!(mem_max[&(OUT_BASE + 4)], 3);

    // Legacy root mode and invalid constant fields refuse cleanly.
    let program = build(&code, false);
    assert_eq!(
        emit_compute_with_options(&program, &no_io(), 4, [32, 1, 1], 0, options).unwrap_err(),
        ShaderError::Unsupported {
            offset: 0,
            what: "loop limit report"
        }
    );
    let (root, bindings) = root_with_telemetry();
    let bad_field = EmitOptions::default()
        .with_loop_limit(limit(4))
        .with_loop_limit_report(LoopLimitReport {
            field: 9,
            lo_dword: 0,
            word_offset: 0,
        });
    assert_eq!(
        emit_compute_root_with(&program, &no_io(), &root, &bindings, [32, 1, 1], 0, bad_field)
            .unwrap_err(),
        ShaderError::Unsupported {
            offset: 0,
            what: "loop limit report"
        }
    );
}
