//! Tests for CAS-lowered storage-image atomics: `image_atomic_inc`,
//! `image_atomic_dec`, `image_atomic_fcmpswap`, `image_atomic_fmin`, and
//! `image_atomic_fmax` (both 32-bit `R32ui` and 64-bit `R64ui`).
//!
//! Verifies emitted SPIR-V words and capabilities (no `Float64`, no
//! `Int64Atomics`/`Int64ImageEXT` for 32-bit, `Int64Atomics`+`Int64ImageEXT`
//! without `Float64` for 64-bit), exact wrap and IEEE-754 edge semantics in
//! `interp::run`, multi-lane `EXEC`-masked execution in `eval_spirv_wave_images`,
//! and 64-bit returning-atomic Fragment WQM checking.

use super::image::{
    assert_no_16bit_caps, interp, mimg_word0_op, mimg_word1, push_root_constants,
    store_dwords_to_buf,
};
use super::*;

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([0x7E00_02FF | (vreg << 17), lit]);
}

fn refusal_what(err: ShaderError) -> &'static str {
    match err {
        ShaderError::Unsupported { what, .. } => what,
        other => panic!("expected ShaderError::Unsupported, got {other:?}"),
    }
}

const CAS_ATOMIC_OPS: &[(u32, &str, bool)] = &[
    // (opcode, mnemonic, is_cmpswap)
    (0x01b, "image_atomic_inc", false),
    (0x01c, "image_atomic_dec", false),
    (0x01d, "image_atomic_fcmpswap", true),
    (0x01e, "image_atomic_fmin", false),
    (0x01f, "image_atomic_fmax", false),
];

#[test]
fn image_atomic_cas_ops_32bit_spirv_words_and_capabilities() {
    let (root, bindings) = push_root_constants(10);
    for &(opcode, name, is_cmp) in CAS_ATOMIC_OPS {
        let dmask = if is_cmp { 0x3 } else { 0x1 };
        for dim in [0u32, 1, 2, 4, 5] {
            for (glc, a16) in [(false, false), (true, false), (true, true)] {
                let mut w = Vec::new();
                for r in 0..5u32 {
                    mov_lit(&mut w, r, 1);
                }
                let glc_bit = if glc { 1 << 13 } else { 0 };
                w.extend([
                    mimg_word0_op(opcode, dim, dmask, true) | glc_bit,
                    mimg_word1(3, 0, 0, a16),
                ]);
                if glc {
                    mov_lit(&mut w, 6, 0x6000);
                    store_dwords_to_buf(&mut w, 6, 3, 1, 8);
                }
                w.push(0xBF81_0000);
                let module =
                    emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
                        .unwrap_or_else(|e| {
                            panic!("{name} 32b dim={dim} glc={glc} a16={a16} failed: {e:?}")
                        });
                assert_no_16bit_caps(&module.words);
                let ops = opcodes(&module.words);
                assert!(ops.contains(&OP_IMAGE_TEXEL_POINTER), "{name} texel ptr");
                assert!(ops.contains(&OP_ATOMIC_LOAD), "{name} atomic load");
                assert!(ops.contains(&OP_ATOMIC_COMPARE_EXCHANGE), "{name} CAS");
                assert!(ops.contains(&OP_LOOP_MERGE), "{name} loop merge");
                let insts = instructions(&module.words);
                for forbidden in [
                    CAPABILITY_INT64_ATOMICS,
                    CAPABILITY_INT64_IMAGE_EXT,
                    CAPABILITY_FLOAT64,
                ] {
                    assert!(
                        !insts
                            .iter()
                            .any(|(op, a)| *op == OP_CAPABILITY && a.first() == Some(&forbidden)),
                        "{name} 32b must not declare capability {forbidden}"
                    );
                }
            }
        }
    }
}

#[test]
fn image_atomic_cas_ops_64bit_spirv_words_and_capabilities() {
    let (root, bindings) = push_root_constants(10);
    for &(opcode, name, is_cmp) in CAS_ATOMIC_OPS {
        let dmask = if is_cmp { 0xF } else { 0x3 };
        for dim in [0u32, 1, 2, 4, 5] {
            let mut w = Vec::new();
            for r in 0..8u32 {
                mov_lit(&mut w, r, 1);
            }
            w.extend([
                mimg_word0_op(opcode, dim, dmask, true) | (1 << 13),
                mimg_word1(4, 0, 0, false),
            ]);
            mov_lit(&mut w, 10, 0x6000);
            store_dwords_to_buf(&mut w, 10, 4, 2, 8);
            w.push(0xBF81_0000);
            let module =
                emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
                    .unwrap_or_else(|e| panic!("{name} 64b dim={dim} failed: {e:?}"));
            assert_no_16bit_caps(&module.words);
            let insts = instructions(&module.words);
            for required in [CAPABILITY_INT64_ATOMICS, CAPABILITY_INT64_IMAGE_EXT] {
                assert!(
                    insts
                        .iter()
                        .any(|(op, a)| *op == OP_CAPABILITY && a.first() == Some(&required)),
                    "{name} 64b must declare capability {required}"
                );
            }
            assert!(
                !insts
                    .iter()
                    .any(|(op, a)| *op == OP_CAPABILITY && a.first() == Some(&CAPABILITY_FLOAT64)),
                "{name} 64b must not require Float64"
            );
            assert!(
                insts
                    .iter()
                    .any(|(op, a)| *op == OP_TYPE_IMAGE && a.get(7) == Some(&IMAGE_FORMAT_R64UI)),
                "{name} 64b must declare R64ui image"
            );
        }
    }
}

#[test]
fn image_atomic_inc_dec_32bit_and_64bit_execute_wrap_edges() {
    let (root, bindings) = push_root_constants(10);

    // 32-bit inc and dec across every wrap boundary + glc=0 + null-slot guard.
    let run_u32_op = |opcode: u32, glc: bool, slot: u32, init: u32, limit: u32| -> (u32, u32) {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 2); // x=2
        mov_lit(&mut w, 1, 1); // y=1
        mov_lit(&mut w, 2, limit);
        w.extend([
            mimg_word0_op(opcode, 1, 0x1, true) | if glc { 1 << 13 } else { 0 },
            mimg_word1(2, 0, 0, false),
        ]);
        mov_lit(&mut w, 4, 0x6000);
        store_dwords_to_buf(&mut w, 4, 2, 1, 8);
        w.push(0xBF81_0000);
        let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("emit u32 inc/dec");
        validate_vulkan_spirv("image_atomic_extra_1", &module.words);
        let mut env = interp::Env {
            push: vec![slot, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 0, 0],
            storage_atomic: HashMap::from([((1, vec![2, 1]), init)]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        (env.memory[&0x6000], env.storage_atomic[&(1, vec![2, 1])])
    };

    // image_atomic_inc (0x01b): (old >= limit) ? 0 : old + 1
    assert_eq!(run_u32_op(0x01b, true, 1, 3, 5), (3, 4));
    assert_eq!(run_u32_op(0x01b, true, 1, 5, 5), (5, 0));
    assert_eq!(run_u32_op(0x01b, true, 1, 9, 5), (9, 0));
    assert_eq!(run_u32_op(0x01b, true, 1, 0, 0), (0, 0));
    assert_eq!(run_u32_op(0x01b, false, 1, 3, 5), (5, 4)); // glc=0 keeps vdata=limit
    assert_eq!(run_u32_op(0x01b, true, 0, 7, 5), (0, 7)); // slot=0 guard

    // image_atomic_dec (0x01c): (old == 0 || old > limit) ? limit : old - 1
    assert_eq!(run_u32_op(0x01c, true, 1, 4, 5), (4, 3));
    assert_eq!(run_u32_op(0x01c, true, 1, 0, 5), (0, 5));
    assert_eq!(run_u32_op(0x01c, true, 1, 9, 5), (9, 5));
    assert_eq!(run_u32_op(0x01c, true, 1, 0, 0), (0, 0));
    assert_eq!(run_u32_op(0x01c, false, 1, 4, 5), (5, 3));
    assert_eq!(run_u32_op(0x01c, true, 0, 7, 5), (0, 7));

    // 64-bit inc and dec (carry / borrow across 32-bit boundary + wrap).
    let run_u64_op = |opcode: u32, init: u64, limit: u64| -> (u64, u64) {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 1); // 1D x=1
        mov_lit(&mut w, 2, limit as u32);
        mov_lit(&mut w, 3, (limit >> 32) as u32);
        w.extend([
            mimg_word0_op(opcode, 0, 0x3, true) | (1 << 13),
            mimg_word1(2, 0, 0, false),
        ]);
        mov_lit(&mut w, 4, 0x6000);
        store_dwords_to_buf(&mut w, 4, 2, 2, 8);
        w.push(0xBF81_0000);
        let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("emit u64 inc/dec");
        validate_vulkan_spirv("image_atomic_extra_2", &module.words);
        // Word 0 = base slot (1), word 7 = R64ui slot (2).
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 2, 0, 0],
            storage_atomic64: HashMap::from([((2, vec![1]), init)]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let ret = u64::from(env.memory[&0x6000]) | (u64::from(env.memory[&0x6004]) << 32);
        (ret, env.storage_atomic64[&(2, vec![1])])
    };

    assert_eq!(
        run_u64_op(0x01b, 0x0000_0001_FFFF_FFFF, 0x0000_0005_0000_0000),
        (0x0000_0001_FFFF_FFFF, 0x0000_0002_0000_0000)
    );
    assert_eq!(
        run_u64_op(0x01b, 0x0000_0005_0000_0000, 0x0000_0005_0000_0000),
        (0x0000_0005_0000_0000, 0)
    );
    assert_eq!(
        run_u64_op(0x01c, 0x0000_0002_0000_0000, 0x0000_0005_0000_0000),
        (0x0000_0002_0000_0000, 0x0000_0001_FFFF_FFFF)
    );
    assert_eq!(
        run_u64_op(0x01c, 0, 0x0000_0005_0000_0000),
        (0, 0x0000_0005_0000_0000)
    );
}

#[test]
fn image_atomic_fcmpswap_fmin_fmax_32bit_and_64bit_execute_ieee_edges() {
    let (root, bindings) = push_root_constants(10);

    // 32-bit float atomics.
    let run_f32 = |opcode: u32, init: u32, src: u32, cmp: Option<u32>| -> (u32, u32) {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0);
        mov_lit(&mut w, 1, 0);
        mov_lit(&mut w, 2, src);
        let dmask = if let Some(c) = cmp {
            mov_lit(&mut w, 3, c);
            0x3
        } else {
            0x1
        };
        w.extend([
            mimg_word0_op(opcode, 1, dmask, true) | (1 << 13),
            mimg_word1(2, 0, 0, false),
        ]);
        mov_lit(&mut w, 4, 0x6000);
        store_dwords_to_buf(&mut w, 4, 2, 1, 8);
        w.push(0xBF81_0000);
        let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("emit f32 atomic");
        validate_vulkan_spirv("image_atomic_extra_3", &module.words);
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 0, 0],
            storage_atomic: HashMap::from([((1, vec![0, 0]), init)]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        (env.memory[&0x6000], env.storage_atomic[&(1, vec![0, 0])])
    };

    // fcmpswap (0x01d): -0.0 == +0.0 swaps; NaN != NaN does not swap.
    let pos0 = 0.0f32.to_bits();
    let neg0 = (-0.0f32).to_bits();
    let nan32 = 0x7FC0_0000u32;
    let two = 2.0f32.to_bits();
    let five = 5.0f32.to_bits();
    assert_eq!(run_f32(0x01d, two, five, Some(two)), (two, five));
    assert_eq!(run_f32(0x01d, two, five, Some(five)), (two, two));
    assert_eq!(run_f32(0x01d, neg0, five, Some(pos0)), (neg0, five));
    assert_eq!(run_f32(0x01d, nan32, five, Some(nan32)), (nan32, nan32));

    // fmin (0x01e): ordered `<` across negatives, -Inf, signed zeros, NaNs.
    let m5 = (-5.0f32).to_bits();
    let m2 = (-2.0f32).to_bits();
    let ninf = f32::NEG_INFINITY.to_bits();
    let pinf = f32::INFINITY.to_bits();
    assert_eq!(run_f32(0x01e, five, two, None), (five, two));
    assert_eq!(run_f32(0x01e, two, five, None), (two, two));
    assert_eq!(run_f32(0x01e, m2, m5, None), (m2, m5));
    assert_eq!(run_f32(0x01e, m5, m2, None), (m5, m5));
    assert_eq!(run_f32(0x01e, m2, ninf, None), (m2, ninf));
    assert_eq!(run_f32(0x01e, pos0, neg0, None), (pos0, pos0)); // neither <
    assert_eq!(run_f32(0x01e, two, nan32, None), (two, two));
    assert_eq!(run_f32(0x01e, nan32, two, None), (nan32, nan32));

    // fmax (0x01f): ordered `>` across negatives, +Inf, signed zeros, NaNs.
    assert_eq!(run_f32(0x01f, two, five, None), (two, five));
    assert_eq!(run_f32(0x01f, five, two, None), (five, five));
    assert_eq!(run_f32(0x01f, m5, m2, None), (m5, m2));
    assert_eq!(run_f32(0x01f, m2, m5, None), (m2, m2));
    assert_eq!(run_f32(0x01f, five, pinf, None), (five, pinf));
    assert_eq!(run_f32(0x01f, neg0, pos0, None), (neg0, neg0)); // neither >
    assert_eq!(run_f32(0x01f, two, nan32, None), (two, two));
    assert_eq!(run_f32(0x01f, nan32, two, None), (nan32, nan32));

    // 64-bit float atomics (`f64` bit patterns over `R64ui` without `Float64`).
    let run_f64 = |opcode: u32, init: u64, src: u64, cmp: Option<u64>| -> (u64, u64) {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0); // 1D x=0
        mov_lit(&mut w, 2, src as u32);
        mov_lit(&mut w, 3, (src >> 32) as u32);
        let dmask = if let Some(c) = cmp {
            mov_lit(&mut w, 4, c as u32);
            mov_lit(&mut w, 5, (c >> 32) as u32);
            0xF
        } else {
            0x3
        };
        w.extend([
            mimg_word0_op(opcode, 0, dmask, true) | (1 << 13),
            mimg_word1(2, 0, 0, false),
        ]);
        mov_lit(&mut w, 6, 0x6000);
        store_dwords_to_buf(&mut w, 6, 2, 2, 8);
        w.push(0xBF81_0000);
        let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("emit f64 atomic");
        validate_vulkan_spirv("image_atomic_extra_4", &module.words);
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 2, 0, 0],
            storage_atomic64: HashMap::from([((2, vec![0]), init)]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let ret = u64::from(env.memory[&0x6000]) | (u64::from(env.memory[&0x6004]) << 32);
        (ret, env.storage_atomic64[&(2, vec![0])])
    };

    let d_pos0 = 0.0f64.to_bits();
    let d_neg0 = (-0.0f64).to_bits();
    let d_nan = 0x7FF8_0000_0000_0000u64;
    let d_m3 = (-3.5f64).to_bits();
    let d_m1 = (-1.25f64).to_bits();
    let d_7 = 7.25f64.to_bits();
    assert_eq!(run_f64(0x01d, d_neg0, d_7, Some(d_pos0)), (d_neg0, d_7));
    assert_eq!(run_f64(0x01d, d_nan, d_7, Some(d_nan)), (d_nan, d_nan));
    assert_eq!(run_f64(0x01e, d_m1, d_m3, None), (d_m1, d_m3));
    assert_eq!(run_f64(0x01e, d_m3, d_nan, None), (d_m3, d_m3));
    assert_eq!(run_f64(0x01f, d_m3, d_m1, None), (d_m3, d_m1));
    assert_eq!(run_f64(0x01f, d_7, d_nan, None), (d_7, d_7));
}

#[test]
fn image_atomic_cas_wave_exec_mask_and_fragment_wqm_64bit_check() {
    // 1. Multi-lane EXEC-masked execution in `eval_spirv_wave_images`:
    //    4 lanes (`v0 = ThreadIdInGroup(0)`); only lanes 0 and 2 are active
    //    (`(v0 & 1) == 0`). Both execute `image_atomic_inc` with `limit = 2`
    //    on `(1, 1)` starting at `1`: lane 0 sees 1 -> writes 2; lane 2 sees 2
    //    -> wraps to 0; inactive lanes 1 and 3 keep sentinel `0xDEAD`.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, 1); // x=1
    mov_lit(&mut w, 2, 1); // y=1
    mov_lit(&mut w, 4, 0xDEAD); // sentinel for inactive lanes
    // v5 = v0 & 1
    w.push(0x360A_0081); // v_and_b32 v5, 1, v0
    w.push(0xBE8A_047E); // s_mov_b64 s[10:11], exec
    w.push(0x7DA4_0A80); // v_cmpx_eq_u32 0, v5 (lanes 0 and 2 active)
    mov_lit(&mut w, 4, 2); // active lanes set v4=2 (limit); inactive keep 0xDEAD
    w.extend([
        mimg_word0_op(0x01b, 1, 0x1, true) | (1 << 13), // image_atomic_inc glc=1
        mimg_word1(4, 1, 0, false),
    ]);
    w.push(0xBEFE_040A); // s_mov_b64 exec, s[10:11]
    // Store v4 to s[8:9] + v0*4
    w.push(0x340C_0082); // v_lshlrev_b32 v6, 2, v0
    store_dwords_to_buf(&mut w, 6, 4, 1, 8);
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let tid0 = prog
        .inputs
        .iter()
        .find(|(r, _)| *r == crate::ir::Reg::V(0))
        .expect("v0 input")
        .1;
    let io = Io {
        inputs: vec![(tid0, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let (root, bindings) = push_root_constants(10);
    let module = emit_compute_root(&prog, &io, &root, &bindings, [4, 1, 1], 0)
        .expect("emit wave EXEC image_atomic_inc");
    validate_vulkan_spirv("image_atomic_extra_5", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let mut imgs = WaveImages::default();
    imgs.storage_2d.insert(1, (2, 2, vec![0, 0, 0, 1])); // (1, 1) = 1
    eval_spirv_wave_images(
        &module.words,
        &[1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 0x2000, 0],
        4,
        &mut mem,
        &mut imgs,
    );
    assert_eq!(mem[&0x2000], 1, "lane 0 sees 1 -> writes 2");
    assert_eq!(mem[&0x2004], 0xDEAD, "inactive lane 1 keeps old VGPR");
    assert_eq!(mem[&0x2008], 2, "lane 2 sees 2 -> wraps to 0");
    assert_eq!(mem[&0x200C], 0xDEAD, "inactive lane 3 keeps old VGPR");
    assert_eq!(imgs.storage_2d[&1].2[3], 0, "final texel wrapped to 0");

    // 2. Regression test for 64-bit returning atomic in Fragment WQM:
    //    `image_atomic_inc` 64-bit (`dmask=0x3`, `glc=1`) writes `v[4:5]` inside
    //    a widened WQM region where `v4` (low dword) is dead, while `v5` (high
    //    dword) feeds an implicit-LOD `image_sample`. WQM must check ALL VGPR
    //    writes and refuse `"side effect in wqm"`.
    let (froot, fbinds) = push_root_constants(14);
    let mut fw = Vec::new();
    fw.extend([
        0xBE8E_047Eu32, // s_mov_b64 s[14:15], exec
        0x7E00_0280,    // v_mov_b32 v0, 0
        0x7DA4_0080,    // v_cmpx_eq_u32 0, v0 (narrow exact EXEC)
        0xBE8E_047E,    // s_mov_b64 s[14:15], exec (save narrowed exact)
        0xBEFE_0A7E,    // s_wqm_b64 exec, exec (widen EXEC from narrowed exact!)
    ]);
    mov_lit(&mut fw, 1, 0); // 1D coord x=0
    mov_lit(&mut fw, 4, 5); // limit lo
    mov_lit(&mut fw, 5, 0); // limit hi
    fw.extend([
        // 64-bit image_atomic_inc glc=1 writes v[4:5] under widened WQM EXEC
        mimg_word0_op(0x01b, 0, 0x3, true) | (1 << 13),
        mimg_word1(4, 1, 0, false),
        // Implicit-LOD 1D image_sample reads v5 (high dword only; v4 is dead!)
        mimg_word0_op(0x020, 0, 0x1, false),
        mimg_word1(6, 5, 0, false) | (2 << 21),
        0xBEFE_040E, // restore exact EXEC
        0xF800_000F,
        (6 << 24) | (6 << 16) | (6 << 8) | 6,
        0xBF81_0000,
    ]);
    let err = emit_fragment_root(&build(&fw, false), &no_io(), &froot, &fbinds)
        .expect_err("64-bit returning atomic whose high dword feeds implicit sample must refuse");
    assert_eq!(refusal_what(err), "side effect in wqm");
}
