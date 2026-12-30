//! `BvhCallLimit` ends a traversal that an unsound structure keeps fed.

use super::*;

const BVH_BASE: u64 = 0x0000_0002_0000_0000;
const OUT_BASE: u64 = 0x0000_0003_0000_0000;
const TELEM_BASE: u64 = 0x0000_0004_0000_0000;
const LIMIT_COUNTER_OFFSET: u32 = 80;
const BOX32_TESTS_SLOT: u64 = 1;
const INVALID_NODES_SLOT: u64 = 5;

/// A loop that tests the node in `v1` and descends into the first child it is
/// given, until it is given none. It stores the four result words and then
/// the number of tests it ran to the address in `s[0:1]`.
fn descend_loop() -> Vec<u32> {
    let mut words = Vec::new();
    init_tsharp_s4_to_7(
        &mut words,
        make_bvh_tsharp(BVH_BASE, 15, 0, false, 8),
    );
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
    let program = build(&descend_loop());
    let (root, bindings) = build_telemetry_root();
    let module =
        emit_compute_root_with(&program, &no_io(), &root, &bindings, [32, 1, 1], 0, options)
            .expect("emit");
    validate_vulkan_spirv("bvh_call_limit", &module.words);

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
    let mut push = vec![0u32; 19];
    push[0] = OUT_BASE as u32;
    push[1] = (OUT_BASE >> 32) as u32;
    push.push(TELEM_BASE as u32);
    push.push((TELEM_BASE >> 32) as u32);
    let mut env = Env::new(push, [0, 0, 0], mem);
    run_spirv(&module.words, &mut env);
    let out = std::array::from_fn(|i| env.memory[&(OUT_BASE + 4 * i as u64)]);
    (out, env.memory)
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
