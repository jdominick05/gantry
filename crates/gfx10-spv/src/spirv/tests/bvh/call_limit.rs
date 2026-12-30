//! The two bounds that end a traversal which an unsound structure keeps fed:
//! `BvhCallLimit` on node tests and the loop bound on iterations.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

const BVH_BASE: u64 = 0x0000_0002_0000_0000;
const OUT_BASE: u64 = 0x0000_0003_0000_0000;
const TELEM_BASE: u64 = 0x0000_0004_0000_0000;
const LIMIT_COUNTER_OFFSET: u32 = 80;
const BOX32_TESTS_SLOT: u64 = 1;
const INVALID_NODES_SLOT: u64 = 5;
const UNWRITTEN: u32 = 0x5555_5555;

/// A loop that tests the node in `v1` and descends into the first child it is
/// given, until it is given none. It stores the four result words and then
/// the number of tests it ran to the address in `s[0:1]`.
fn descend_loop() -> Vec<u32> {
    let mut words = Vec::new();
    init_tsharp_s4_to_7(&mut words, make_bvh_tsharp(BVH_BASE, 15, 0, false, 8));
    let ray = TestRay::from_f32(100.0, [0.0, 0.0, 0.0], [0.1, 0.1, 1.0]);
    let inputs = [
        5, // the box32 node at granule 0
        ray.extent,
        ray.orig[0],
        ray.orig[1],
        ray.orig[2],
        ray.dir[0],
        ray.dir[1],
        ray.dir[2],
        ray.inv[0],
        ray.inv[1],
        ray.inv[2],
    ];
    for (i, value) in inputs.into_iter().enumerate() {
        words.push(0x7E00_02FF | ((i as u32 + 1) << 17)); // v_mov_b32 v, lit
        words.push(value);
    }
    words.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let loop_top = words.len();
    words.push(0x800C_810C); // s_add_u32 s12, s12, 1
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    words.push(0x7E02_030C); // v_mov_b32 v1, v12
    words.push(0x7D8A_02C1); // v_cmp_ne_u32 vcc, -1, v1
    let rel = (loop_top as i32 - (words.len() as i32 + 1)) as u16 as u32;
    words.push(0xBF87_0000 | rel); // s_cbranch_vccnz loop_top
    words.push(0x7E20_020C); // v_mov_b32 v16, s12
    words.push(0x7E00_0280); // v_mov_b32 v0, 0
    global_store_x4(&mut words, 0, 12);
    words.push(0xDC70_8010);
    words.push(0x0000_1000); // global_store_dword v0, v16, s[0:1] offset:16
    words.push(0xBF81_0000);
    words
}

/// Run the loop over a box whose only child is `child`. Returns the stored
/// words and the memory after the run.
fn run_over(child: u32, options: EmitOptions) -> ([u32; 5], BTreeMap<u64, u32>) {
    let mem = run(&descend_loop(), child, options);
    let out = std::array::from_fn(|i| mem[&(OUT_BASE + 4 * i as u64)]);
    (out, mem)
}

fn emit(code: &[u32], options: EmitOptions) -> SpirvModule {
    let program = build(code);
    let (root, bindings) = build_telemetry_root();
    emit_compute_root_with(&program, &no_io(), &root, &bindings, [32, 1, 1], 0, options)
        .expect("emit")
}

/// Run `code` with a box node at granule 0 whose only child is `child`. The
/// words at the output address start as `UNWRITTEN`.
fn run(code: &[u32], child: u32, options: EmitOptions) -> BTreeMap<u64, u32> {
    let module = emit(code, options);
    // Tests run at once and the validator takes a file, so each needs its own.
    static MODULES: AtomicUsize = AtomicUsize::new(0);
    let name = format!("bvh_call_limit_{}", MODULES.fetch_add(1, Ordering::Relaxed));
    validate_vulkan_spirv(&name, &module.words);

    let mut mem = BTreeMap::new();
    let none = u32::MAX;
    write_box32(
        &mut mem,
        BVH_BASE,
        0,
        [child, none, none, none],
        [f32_aabb([-10.0, -10.0, 1.0], [10.0, 10.0, 2.0]); 4],
    );
    for i in 0..32u64 {
        mem.insert(TELEM_BASE + 4 * i, 0);
    }
    for i in 0..5u64 {
        mem.insert(OUT_BASE + 4 * i, UNWRITTEN);
    }
    let mut push = vec![0u32; 19];
    push[0] = OUT_BASE as u32;
    push[1] = (OUT_BASE >> 32) as u32;
    push.push(TELEM_BASE as u32);
    push.push((TELEM_BASE >> 32) as u32);
    let mut env = Env::new(push, [0, 0, 0], mem);
    run_spirv(&module.words, &mut env);
    env.memory
}

fn limited(calls: u32) -> EmitOptions {
    software_options(BvhSpec::rdna2_public_spec()).with_bvh_call_limit(BvhCallLimit {
        calls: std::num::NonZeroU32::new(calls).expect("limit"),
        counter_offset: Some(LIMIT_COUNTER_OFFSET),
    })
}

fn counted() -> BvhTelemetry {
    BvhTelemetry::CountersAt {
        field: 1,
        lo_dword: 0,
    }
}

#[test]
fn call_limit_ends_a_loop_over_a_box_that_is_its_own_child() {
    for calls in [1, 4, 64] {
        for float_mode in [
            BvhFloatMode::CheckedPortable,
            BvhFloatMode::NativeFloatPreserve,
        ] {
            let options = limited(calls)
                .with_bvh_float_mode(float_mode)
                .with_bvh_telemetry(counted());
            let (out, mem) = run_over(5, options);
            assert_eq!(&out[..4], &[u32::MAX; 4], "the refused test hits nothing");
            assert_eq!(out[4], calls + 1, "one refused test ends the loop");
            let slot = |i: u64| mem[&(TELEM_BASE + 4 * i)];
            assert_eq!(slot(BOX32_TESTS_SLOT), calls, "no node is read past it");
            assert_eq!(slot(INVALID_NODES_SLOT), 0);
            assert_eq!(mem[&(TELEM_BASE + u64::from(LIMIT_COUNTER_OFFSET))], 1);
        }
        let (out, mem) = run_over(5, limited(calls));
        assert_eq!(out[4], calls + 1, "the bound does not need telemetry");
        assert_eq!(mem[&(TELEM_BASE + u64::from(LIMIT_COUNTER_OFFSET))], 0);
    }
}

#[test]
fn call_limit_leaves_a_sound_traversal_alone() {
    let (out, mem) = run_over(u32::MAX, limited(1).with_bvh_telemetry(counted()));
    assert_eq!(&out[..4], &[u32::MAX; 4]);
    assert_eq!(out[4], 1);
    assert_eq!(mem[&(TELEM_BASE + u64::from(LIMIT_COUNTER_OFFSET))], 0);
}

#[test]
fn call_limit_changes_no_module_without_the_software_helper() {
    let program = build(&descend_loop());
    let (root, bindings) = build_telemetry_root();
    let words = |options: EmitOptions| {
        emit_compute_root_with(&program, &no_io(), &root, &bindings, [32, 1, 1], 0, options)
            .expect("emit")
            .words
    };
    let limit = BvhCallLimit {
        calls: std::num::NonZeroU32::MIN,
        counter_offset: None,
    };
    assert_eq!(
        words(stub_options()),
        words(stub_options().with_bvh_call_limit(limit))
    );
}

/// `v_mov_b32` of the eleven address registers of one ray at the box node,
/// behind the descriptor, with `v0` and the counter `v17` at zero.
fn ray_at_the_box() -> Vec<u32> {
    let mut words = descend_loop();
    let loop_top = words
        .iter()
        .position(|&word| word == 0x800C_810C)
        .expect("the loop counter");
    words.truncate(loop_top);
    words.push(0x7E00_0280); // v_mov_b32 v0, 0
    words.push(0x7E22_0280); // v_mov_b32 v17, 0
    words
}

/// `v17 += 1`, then store it at the fifth output word.
fn count_and_store(words: &mut Vec<u32>) {
    words.push(0x4A22_2281); // v_add_nc_u32 v17, 1, v17
    words.push(0xDC70_8010);
    words.push(0x0000_1100); // global_store_dword v0, v17, s[0:1] offset:16
}

fn branch(words: &mut Vec<u32>, opcode: u32, target: usize) {
    let rel = (target as i32 - (words.len() as i32 + 1)) as u16 as u32;
    words.push(opcode | rel);
}

const S_CBRANCH_SCC1: u32 = 0xBF85_0000;

/// The node in `v1` is tested again and again, whatever comes back: the shape
/// of a climb whose way up never ends.
fn same_node_for_ever() -> Vec<u32> {
    let mut words = ray_at_the_box();
    let top = words.len();
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    count_and_store(&mut words);
    words.push(0x7D8A_02C1); // v_cmp_ne_u32 vcc, -1, v1
    branch(&mut words, 0xBF87_0000, top); // s_cbranch_vccnz
    global_store_x4(&mut words, 0, 12);
    words.push(0xBF81_0000);
    words
}

/// A loop with no way out that tests a node in its first iteration only.
fn one_test_then_none() -> Vec<u32> {
    let mut words = ray_at_the_box();
    words.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let top = words.len();
    words.push(0x800C_810C); // s_add_u32 s12, s12, 1
    words.push(0xBF06_810C); // s_cmp_eq_u32 s12, 1
    words.push(0xBF84_0002); // s_cbranch_scc0 over the test
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    count_and_store(&mut words);
    words.push(0xBF07_800C); // s_cmp_lg_u32 s12, 0
    branch(&mut words, S_CBRANCH_SCC1, top);
    words.push(0xBF81_0000);
    words
}

/// An endless loop around a loop of three tests, so that the outer header
/// falls through into the inner one.
fn nested_loops() -> Vec<u32> {
    let mut words = ray_at_the_box();
    words.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let outer = words.len();
    words.push(0x800C_810C); // s_add_u32 s12, s12, 1
    words.push(0xBE8D_0380); // s_mov_b32 s13, 0
    let inner = words.len();
    words.push(0x800D_810D); // s_add_u32 s13, s13, 1
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    count_and_store(&mut words);
    words.push(0xBF0A_830D); // s_cmp_lt_u32 s13, 3
    branch(&mut words, S_CBRANCH_SCC1, inner);
    words.push(0xBF07_800C); // s_cmp_lg_u32 s12, 0
    branch(&mut words, S_CBRANCH_SCC1, outer);
    words.push(0xBF81_0000);
    words
}

fn loop_bound(iterations: u32) -> std::num::NonZeroU32 {
    std::num::NonZeroU32::new(iterations).expect("bound")
}

#[test]
fn loop_bound_ends_what_the_call_limit_does_not() {
    // Every test past the first is refused, and the loop goes on all the same.
    let options = limited(1).with_bvh_loop_limit(loop_bound(32));
    let code = same_node_for_ever();
    assert_eq!(
        emit(&code, options.clone()).bvh_loop_bound,
        BvhLoopBound::Loops(1)
    );
    let mem = run(&code, 5, options.clone());
    assert_eq!(mem[&(OUT_BASE + 16)], 32, "iterations before the return");
    let counted_mem = run(&code, 5, options.with_bvh_telemetry(counted()));
    assert_eq!(
        counted_mem[&(TELEM_BASE + u64::from(LIMIT_COUNTER_OFFSET))],
        1,
        "31 tests are refused and the invocation counts once"
    );
    assert_eq!(
        mem[&OUT_BASE], UNWRITTEN,
        "the store behind the loop is gone"
    );
}

#[test]
fn both_bounds_take_the_largest_number() {
    let options = limited(u32::MAX).with_bvh_loop_limit(loop_bound(u32::MAX));
    let mem = run(&three_tests(false), u32::MAX, options);
    assert_eq!(mem[&(OUT_BASE + 16)], 3);
    assert_ne!(mem[&OUT_BASE], UNWRITTEN);
}

#[test]
fn loop_bound_counts_iterations_that_test_nothing() {
    let options =
        software_options(BvhSpec::rdna2_public_spec()).with_bvh_loop_limit(loop_bound(16));
    let mem = run(&one_test_then_none(), 5, options);
    assert_eq!(mem[&(OUT_BASE + 16)], 16);
}

#[test]
fn loop_bound_is_shared_by_nested_loops() {
    // Four counted iterations for each round of the outer loop.
    let options =
        software_options(BvhSpec::rdna2_public_spec()).with_bvh_loop_limit(loop_bound(16));
    let code = nested_loops();
    assert_eq!(
        emit(&code, options.clone()).bvh_loop_bound,
        BvhLoopBound::Loops(2)
    );
    let mem = run(&code, 5, options);
    assert_eq!(mem[&(OUT_BASE + 16)], 12);
}

/// Three tests in a loop, then the store behind it. `barrier` puts an
/// `s_barrier` behind the loop.
fn three_tests(barrier: bool) -> Vec<u32> {
    let mut words = ray_at_the_box();
    words.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let top = words.len();
    words.push(0x800C_810C); // s_add_u32 s12, s12, 1
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    count_and_store(&mut words);
    words.push(0xBF0A_830C); // s_cmp_lt_u32 s12, 3
    branch(&mut words, S_CBRANCH_SCC1, top);
    if barrier {
        words.push(0xBF8A_0000); // s_barrier
    }
    global_store_x4(&mut words, 0, 12);
    words.push(0xBF81_0000);
    words
}

#[test]
fn loop_bound_leaves_a_loop_that_ends_by_itself_alone() {
    let spec = BvhSpec::rdna2_public_spec();
    let bounded = software_options(spec).with_bvh_loop_limit(loop_bound(8));
    let code = three_tests(false);
    assert_eq!(
        emit(&code, bounded.clone()).bvh_loop_bound,
        BvhLoopBound::Loops(1)
    );
    for child in [5, u32::MAX] {
        let with = run(&code, child, bounded.clone());
        let without = run(&code, child, software_options(spec));
        assert_eq!(with, without);
        assert_eq!(with[&(OUT_BASE + 16)], 3);
        assert_ne!(with[&OUT_BASE], UNWRITTEN, "the store behind the loop");
    }
}

#[test]
fn loop_bound_is_refused_by_name_beside_a_barrier() {
    let spec = BvhSpec::rdna2_public_spec();
    let code = three_tests(true);
    let plain = emit(&code, software_options(spec));
    let bounded = emit(
        &code,
        software_options(spec).with_bvh_loop_limit(loop_bound(8)),
    );
    assert_eq!(plain.bvh_loop_bound, BvhLoopBound::Off);
    assert_eq!(
        bounded.bvh_loop_bound,
        BvhLoopBound::Refused("bvh loop bound with a barrier")
    );
    assert_eq!(plain.words, bounded.words);
}

#[test]
fn loop_bound_changes_no_module_without_a_test_in_a_loop() {
    let mut words = ray_at_the_box();
    words.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    words.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let top = words.len();
    words.push(0x800C_810C); // s_add_u32 s12, s12, 1
    words.push(0xBF0A_830C); // s_cmp_lt_u32 s12, 3
    branch(&mut words, S_CBRANCH_SCC1, top);
    words.push(0xBF81_0000);

    let program = build(&words);
    let (root, bindings) = build_telemetry_root();
    let emit = |options: EmitOptions| {
        emit_compute_root_with(&program, &no_io(), &root, &bindings, [32, 1, 1], 0, options)
            .expect("emit")
            .words
    };
    let spec = BvhSpec::rdna2_public_spec();
    assert_eq!(
        emit(software_options(spec)),
        emit(software_options(spec).with_bvh_loop_limit(loop_bound(1)))
    );
}

#[test]
fn both_bvh_and_general_loop_limits_work_and_neither_counts_twice() {
    let spec = BvhSpec::rdna2_public_spec();
    let code = same_node_for_ever();

    // 1. BVH limit <= general limit: BVH counter stops at 16 (not 8).
    let opts_bvh_tighter = software_options(spec)
        .with_bvh_loop_limit(loop_bound(16))
        .with_loop_limit(loop_bound(32));
    let m1 = emit(&code, opts_bvh_tighter.clone());
    assert_eq!(m1.bvh_loop_bound, BvhLoopBound::Loops(1));
    assert_eq!(m1.loop_bound, LoopBound::Loops(1));
    let mem1 = run(&code, 5, opts_bvh_tighter);
    assert_eq!(mem1[&(OUT_BASE + 16)], 16);
    assert_eq!(mem1[&OUT_BASE], UNWRITTEN);

    // 2. General limit < BVH limit: per-entry counter stops at 16 (not 8).
    let opts_gen_tighter = software_options(spec)
        .with_bvh_loop_limit(loop_bound(32))
        .with_loop_limit(loop_bound(16));
    let m2 = emit(&code, opts_gen_tighter.clone());
    assert_eq!(m2.bvh_loop_bound, BvhLoopBound::Loops(1));
    assert_eq!(m2.loop_bound, LoopBound::Loops(1));
    let mem2 = run(&code, 5, opts_gen_tighter);
    assert_eq!(mem2[&(OUT_BASE + 16)], 16);
    assert_eq!(mem2[&OUT_BASE], UNWRITTEN);

    // 3. Equal limits on nested traversal loops: shared BVH budget of 16 runs
    //    4 outer rounds * 3 inner tests = 12 (never halved by double counting).
    let nested = nested_loops();
    let opts_equal = software_options(spec)
        .with_bvh_loop_limit(loop_bound(16))
        .with_loop_limit(loop_bound(16));
    let m3 = emit(&nested, opts_equal.clone());
    assert_eq!(m3.bvh_loop_bound, BvhLoopBound::Loops(2));
    assert_eq!(m3.loop_bound, LoopBound::Loops(2));
    let mem3 = run(&nested, 5, opts_equal);
    assert_eq!(mem3[&(OUT_BASE + 16)], 12);

    // 4. BVH loop (2 tests) followed by an endless non-BVH loop: both bounds on
    //    lets the traversal finish and stops the non-BVH loop at the general limit.
    let mut mixed = ray_at_the_box();
    mixed.push(0xBE8C_0380); // s_mov_b32 s12, 0
    let bvh_top = mixed.len();
    mixed.push(0x800C_810C); // s_add_u32 s12, s12, 1
    mixed.extend(mimg_bvh(BVH_OP, 12, 1, 4, false));
    mixed.push(0xBF0A_820C); // s_cmp_lt_u32 s12, 2
    branch(&mut mixed, S_CBRANCH_SCC1, bvh_top);
    let spin_top = mixed.len();
    count_and_store(&mut mixed);
    mixed.push(0xBF07_800C); // s_cmp_lg_u32 s12, 0 (always true: s12 == 2)
    branch(&mut mixed, S_CBRANCH_SCC1, spin_top);
    global_store_x4(&mut mixed, 0, 12);
    mixed.push(0xBF81_0000);

    let opts_mixed = software_options(spec)
        .with_bvh_loop_limit(loop_bound(8))
        .with_loop_limit(loop_bound(10));
    let m4 = emit(&mixed, opts_mixed.clone());
    assert_eq!(m4.bvh_loop_bound, BvhLoopBound::Loops(1));
    assert_eq!(m4.loop_bound, LoopBound::Loops(2));
    let mem4 = run(&mixed, 5, opts_mixed);
    assert_eq!(mem4[&(OUT_BASE + 16)], 10);
    assert_eq!(mem4[&OUT_BASE], UNWRITTEN);
}
