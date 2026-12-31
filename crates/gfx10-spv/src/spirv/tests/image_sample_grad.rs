//! Tests for `image_sample[_c]_cd[_cl][_o]`, `image_sample[_c]_d[_cl][_o]_g16`,
//! and `image_sample[_c]_cd[_cl][_o]_g16`: opcode coverage across dimensions and
//! stages, helper deduplication, `unorm`/`d16`/`CubeArray` execution, `half_live`,
//! and Fragment helper-lane faithfulness (including `image_load_mip a16=1`).

use super::image::{
    assert_no_16bit_caps, interp, mimg_word0_op, mimg_word1, push_root_constants,
    store_dwords_to_buf,
};
use super::*;
use crate::gfx10::decode;

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([0x7E00_02FF | (vreg << 17), lit]);
}

fn refusal_what(err: ShaderError) -> &'static str {
    match err {
        ShaderError::Unsupported { what, .. } => what,
        other => panic!("expected ShaderError::Unsupported, got {other:?}"),
    }
}

const fn pack16(lo: u16, hi: u16) -> u32 {
    (lo as u32) | ((hi as u32) << 16)
}

const ALL_24_GRAD_OPS: &[(u32, &str, bool, bool, bool)] = &[
    // (opcode, mnemonic, is_compare, is_clamp, is_offset)
    (0x068, "image_sample_cd", false, false, false),
    (0x069, "image_sample_cd_cl", false, true, false),
    (0x06a, "image_sample_c_cd", true, false, false),
    (0x06b, "image_sample_c_cd_cl", true, true, false),
    (0x06c, "image_sample_cd_o", false, false, true),
    (0x06d, "image_sample_cd_cl_o", false, true, true),
    (0x06e, "image_sample_c_cd_o", true, false, true),
    (0x06f, "image_sample_c_cd_cl_o", true, true, true),
    (0x0a2, "image_sample_d_g16", false, false, false),
    (0x0a3, "image_sample_d_cl_g16", false, true, false),
    (0x0aa, "image_sample_c_d_g16", true, false, false),
    (0x0ab, "image_sample_c_d_cl_g16", true, true, false),
    (0x0b2, "image_sample_d_o_g16", false, false, true),
    (0x0b3, "image_sample_d_cl_o_g16", false, true, true),
    (0x0ba, "image_sample_c_d_o_g16", true, false, true),
    (0x0bb, "image_sample_c_d_cl_o_g16", true, true, true),
    (0x0e8, "image_sample_cd_g16", false, false, false),
    (0x0e9, "image_sample_cd_cl_g16", false, true, false),
    (0x0ea, "image_sample_c_cd_g16", true, false, false),
    (0x0eb, "image_sample_c_cd_cl_g16", true, true, false),
    (0x0ec, "image_sample_cd_o_g16", false, false, true),
    (0x0ed, "image_sample_cd_cl_o_g16", false, true, true),
    (0x0ee, "image_sample_c_cd_o_g16", true, false, true),
    (0x0ef, "image_sample_c_cd_cl_o_g16", true, true, true),
];

#[test]
fn all_24_cd_and_g16_opcodes_decode_and_emit_across_dims_and_stages() {
    let (root, bindings) = push_root_constants(14);
    for &(opcode, expected_name, is_compare, is_clamp, is_offset) in ALL_24_GRAD_OPS {
        // Verify exact AMD RDNA2 mnemonic decoding.
        let sample_pair = [
            mimg_word0_op(opcode, 1, 0x1, false),
            mimg_word1(20, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ];
        let bytes: Vec<u8> = sample_pair.iter().flat_map(|w| w.to_le_bytes()).collect();
        let decoded = decode(&bytes).expect("decode MIMG").remove(0);
        assert_eq!(decoded.name(), Some(expected_name), "opcode {opcode:#x}");

        // Emit on every legal dimension in Compute, Vertex, and Fragment.
        for dim in [0u32, 1, 2, 3, 4, 5] {
            let mut w = Vec::new();
            // Define v[0:11] with zero (valid const offset 0, float 0.0, f16 0.0).
            for r in 0..12u32 {
                mov_lit(&mut w, r, 0);
            }
            w.extend([
                mimg_word0_op(opcode, dim, 0x1, false),
                mimg_word1(20, 0, 0, false) | (2 << 21),
            ]);

            // Compute program.
            let mut cw = w.clone();
            mov_lit(&mut cw, 21, 0x6000);
            store_dwords_to_buf(&mut cw, 21, 20, 1, 12);
            cw.push(0xBF81_0000);
            let comp_res =
                emit_compute_root(&build(&cw, false), &no_io(), &root, &bindings, [1, 1, 1], 0);
            if is_compare && dim == 2 {
                assert_eq!(
                    comp_res.unwrap_err(),
                    ShaderError::Unsupported {
                        offset: 96,
                        what: "image_sample_c 3d",
                    },
                    "{expected_name} 3D must refuse"
                );
                continue;
            }
            if is_offset && dim == 3 {
                assert_eq!(
                    comp_res.unwrap_err(),
                    ShaderError::Unsupported {
                        offset: 96,
                        what: "cube image offset",
                    },
                    "{expected_name} Cube offset must refuse"
                );
                continue;
            }
            let comp_mod = comp_res.unwrap_or_else(|e| {
                panic!("{expected_name} dim={dim} compute failed: {e:?}");
            });
            assert_no_16bit_caps(&comp_mod.words);
            let ops = opcodes(&comp_mod.words);
            let want_sample_op = if is_compare {
                OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            } else {
                OP_IMAGE_SAMPLE_EXPLICIT_LOD
            };
            assert!(
                ops.contains(&want_sample_op),
                "{expected_name} dim={dim} missing explicit-lod sample op"
            );
            let insts = instructions(&comp_mod.words);
            let has_min_lod_cap = insts
                .iter()
                .any(|(op, a)| *op == OP_CAPABILITY && a.first() == Some(&CAPABILITY_MIN_LOD));
            assert_eq!(
                has_min_lod_cap, is_clamp,
                "{expected_name} dim={dim} MinLod capability mismatch"
            );
            let sample_inst = insts
                .iter()
                .find(|(op, _)| *op == want_sample_op)
                .expect("sample inst");
            let mask_idx = if is_compare { 5 } else { 4 };
            let img_mask = sample_inst.1[mask_idx];
            assert_ne!(
                img_mask & IMAGE_OPERAND_GRAD,
                0,
                "{expected_name} missing Grad"
            );
            assert_eq!(
                (img_mask & IMAGE_OPERAND_MIN_LOD) != 0,
                is_clamp,
                "{expected_name} MinLod operand mismatch"
            );
            assert_eq!(
                (img_mask & IMAGE_OPERAND_CONST_OFFSET) != 0,
                is_offset,
                "{expected_name} ConstOffset operand mismatch"
            );

            // Spot-check Vertex and Fragment on 2D for every one of the 24 opcodes.
            if dim == 1 {
                let mut vw = w.clone();
                vw.extend([
                    0xF800_08CF,
                    (20 << 24) | (20 << 16) | (20 << 8) | 20,
                    0xBF81_0000,
                ]);
                emit_vertex_root(
                    &build(&vw, false),
                    &no_io(),
                    &root,
                    &bindings,
                    VertexOptions { flip_y: false },
                )
                .unwrap_or_else(|e| panic!("{expected_name} vertex failed: {e:?}"));

                let mut fw = w.clone();
                fw.extend([
                    0xF800_000F,
                    (20 << 24) | (20 << 16) | (20 << 8) | 20,
                    0xBF81_0000,
                ]);
                emit_fragment_root(&build(&fw, false), &no_io(), &root, &bindings)
                    .unwrap_or_else(|e| panic!("{expected_name} fragment failed: {e:?}"));
            }
        }
    }
}

#[test]
fn cd_and_g16_variants_share_deduplicated_sample_helper_with_d() {
    let (root, bindings) = push_root_constants(14);
    let mut w = Vec::new();
    // 32-bit gradient + coord block at v[0:5] for _d (0x022) and _cd (0x068):
    mov_lit(&mut w, 0, 0.25f32.to_bits());
    mov_lit(&mut w, 1, 0.5f32.to_bits());
    mov_lit(&mut w, 2, 0.75f32.to_bits());
    mov_lit(&mut w, 3, 1.0f32.to_bits());
    mov_lit(&mut w, 4, 0.75f32.to_bits()); // u -> x=1
    mov_lit(&mut w, 5, 0.25f32.to_bits()); // v -> y=0
    // 16-bit gradient + 32-bit coord block at v[6:9] for _d_g16 (0x0a2) and _cd_g16 (0x0e8):
    mov_lit(&mut w, 6, pack16(0x3400, 0x3800)); // (0.25, 0.5)
    mov_lit(&mut w, 7, pack16(0x3A00, 0x3C00)); // (0.75, 1.0)
    mov_lit(&mut w, 8, 0.75f32.to_bits());
    mov_lit(&mut w, 9, 0.25f32.to_bits());

    w.extend([
        mimg_word0_op(0x022, 1, 0x1, false),
        mimg_word1(20, 0, 0, false) | (2 << 21),
        mimg_word0_op(0x068, 1, 0x1, false),
        mimg_word1(21, 0, 0, false) | (2 << 21),
        mimg_word0_op(0x0a2, 1, 0x1, false),
        mimg_word1(22, 6, 0, false) | (2 << 21),
        mimg_word0_op(0x0e8, 1, 0x1, false),
        mimg_word1(23, 6, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut w, 30, 0x6000);
    store_dwords_to_buf(&mut w, 30, 20, 4, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit dedup _d/_cd/_d_g16/_cd_g16");
    validate_vulkan_spirv("image_sample_grad_1", &module.words);
    let insts = instructions(&module.words);
    // All 4 sample calls must target the EXACT same deduplicated helper function.
    let sample_callees: Vec<u32> = insts
        .iter()
        .filter(|(op, a)| *op == OP_FUNCTION_CALL && a.len() == 11)
        .map(|(_, a)| a[2])
        .collect();
    assert_eq!(sample_callees.len(), 4, "expected 4 gradient sample calls");
    assert!(
        sample_callees.iter().all(|&f| f == sample_callees[0]),
        "_d, _cd, _d_g16, and _cd_g16 must share one sample helper"
    );

    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_2d: HashMap::from([(1, (2, 2, vec![[1; 4], [42; 4], [3; 4], [4; 4]]))]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    for off in [0x6000u64, 0x6004, 0x6008, 0x600C] {
        assert_eq!(env.memory[&off], 42);
    }
    assert_eq!(env.last_grad, Some((vec![0.25, 0.5], vec![0.75, 1.0])));
}

#[test]
fn cd_and_g16_execute_with_unorm_d16_cube_and_arrays() {
    let (root, bindings) = push_root_constants(14);
    let mut w = Vec::new();

    // 1. 2D image_sample_cd_g16 with unorm=1 on 4x2 image:
    //    grads (2.0, 1.0) / (4, 2) = (0.5, 0.5); (1.0, 0.5) / (4, 2) = (0.25, 0.25)
    //    coords (2.5, 1.5) / (4, 2) = (0.625, 0.75) -> texel (2, 1)
    mov_lit(&mut w, 0, pack16(0x4000, 0x3C00)); // ddx=(2.0, 1.0)
    mov_lit(&mut w, 1, pack16(0x3C00, 0x3800)); // ddy=(1.0, 0.5)
    mov_lit(&mut w, 2, 2.5f32.to_bits());
    mov_lit(&mut w, 3, 1.5f32.to_bits());
    w.extend([
        mimg_word0_op(0x0e8, 1, 0x1, true), // unorm=1
        mimg_word1(20, 0, 0, false) | (2 << 21),
    ]);

    // 2. 2DArray image_sample_cd_cl_g16 with d16=1 and a16=1:
    //    v4=(ddx 0.5,0.25), v5=(ddy 0.25,0.5), v6=(u=0.25, v=0.75), v7=(slice=1.0, clamp=0.5)
    mov_lit(&mut w, 4, pack16(0x3800, 0x3400));
    mov_lit(&mut w, 5, pack16(0x3400, 0x3800));
    mov_lit(&mut w, 6, pack16(0x3400, 0x3A00));
    mov_lit(&mut w, 7, pack16(0x3C00, 0x3800));
    w.extend([
        mimg_word0_op(0x0e9, 5, 0x3, false),
        mimg_word1(21, 4, 0, true) | (2 << 21) | (1 << 31), // a16=1, d16=1 -> 1 VGPR
    ]);

    // 3. CubeArray image_sample_c_cd_cl_g16 with a16=0:
    //    v8=dref(0.25), v9=(ds/dh=0.25, dt/dh=0.5), v10=(ds/dv=0.5, dt/dv=0.25),
    //    v11=s(1.5), v12=t(1.5), v13=face_id(8*1 + 2 = 10.0), v14=clamp(1.0)
    mov_lit(&mut w, 8, 0.25f32.to_bits());
    mov_lit(&mut w, 9, pack16(0x3400, 0x3800));
    mov_lit(&mut w, 10, pack16(0x3800, 0x3400));
    mov_lit(&mut w, 11, 1.5f32.to_bits());
    mov_lit(&mut w, 12, 1.5f32.to_bits());
    mov_lit(&mut w, 13, 10.0f32.to_bits());
    mov_lit(&mut w, 14, 1.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x0eb, 3, 0x1, false),
        mimg_word1(22, 8, 0, false) | (2 << 21),
    ]);

    mov_lit(&mut w, 30, 0x6000);
    store_dwords_to_buf(&mut w, 30, 20, 3, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit unorm/d16/cubearray cd_g16");
    validate_vulkan_spirv("image_sample_grad_2", &module.words);
    assert_no_16bit_caps(&module.words);

    let mut tex2d = vec![[0u32; 4]; 8]; // 4x2
    tex2d[1 * 4 + 2] = [888, 0, 0, 0];
    let mut tex2da = vec![[0u32; 4]; 8]; // 2x2x2
    tex2da[1 * 4 + 1 * 2 + 0] = [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0];
    let mut cube_arr = vec![[0u32; 4]; 12]; // 2 cubes * 6 faces * 1x1
    cube_arr[1 * 6 + 2] = [0.75f32.to_bits(), 0, 0, 0]; // slice 1, face 2: 0.25 < 0.75 -> 1.0
    let mut env = interp::Env {
        // RSRC word 3 [31:28] = 13 (TYPE 2DArray/CubeArray, bit 31 set, [30:28] = 5).
        push: vec![1, 0, 0, 13 << 28, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_2d: HashMap::from([(1, (4, 2, tex2d))]),
        sampled_2d_array: HashMap::from([(1, (2, 2, 2, tex2da))]),
        sampled_cube_array: HashMap::from([(1, (1, 2, 1, cube_arr))]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x6000], 888, "2D unorm cd_g16");
    assert_eq!(
        env.memory[&0x6004],
        pack16(0x3C00, 0x4000),
        "2DArray d16 cd_cl_g16 -> (1.0f16, 2.0f16)"
    );
    assert_eq!(
        env.memory[&0x6008],
        1.0f32.to_bits(),
        "CubeArray c_cd_cl_g16"
    );
    assert_eq!(env.last_min_lod, Some(1.0));
}

#[test]
fn g16_and_load_mip_a16_half_live_and_fragment_helper_lane_faithfulness() {
    let (root, bindings) = push_root_constants(14);

    // Helper prologue that puts `v0` in `HalfFaithful::LO` ONLY (faithful low
    // 16 bits = 0, unfaithful high 16 bits from narrowed-EXEC `v8`) under WQM.
    let lo_only_v0_prologue: [u32; 10] = [
        0xBE8E_047E, // s_mov_b64 s[14:15], exec (save exact)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1 (narrow EXEC)
        0x7E10_0281, // v_mov_b32 v8, 1 (HalfFaithful::NONE)
        0xBEFE_040E, // s_mov_b64 exec, s[14:15] (restore exact)
        0xBEFE_0A7E, // s_wqm_b64 exec, exec (enter WQM-wide)
        0x3600_10FF,
        0xFFFF_0000, // v_and_b32 v0, 0xFFFF_0000, v8 -> LO faithful, HI unfaithful!
        0x7E06_02FF,
        0x0000_3800, // v3 = (0.5f16, 0) FULL faithful
    ];

    // 1. Regression test for `image_load_mip` with `a16=1` on 1D (`coords=1`,
    //    so `v0 = (x | mip<<16)` needs FULL faithfulness, not LO-only!).
    let mut bad_mip = lo_only_v0_prologue.to_vec();
    bad_mip.extend([
        // image_load_mip v4, v0, s[0:7] dim:1D dmask:0x1 a16:1 (reads mip in HI of v0!)
        mimg_word0_op(0x001, 0, 0x1, true),
        mimg_word1(4, 0, 0, true),
        0xBEFE_040E, // restore exact
        0x7DA4_0280, // narrow EXEC
        // Masked implicit-LOD 1D image_sample v5, v4 -> must refuse because v4 is unfaithful!
        mimg_word0_op(0x020, 0, 0x1, false),
        mimg_word1(5, 4, 0, false) | (2 << 21),
        0xBEFE_040E,
        0xF800_000F,
        (5 << 24) | (5 << 16) | (5 << 8) | 5,
        0xBF81_0000,
    ]);
    let err = emit_fragment_root(&build(&bad_mip, false), &no_io(), &root, &bindings)
        .expect_err("unfaithful high-half mip in image_load_mip a16=1 must be refused");
    assert_eq!(refusal_what(err), "masked image sample helper lane");

    // Contrast: when v0 is FULL-faithful under WQM, `image_load_mip a16=1`
    // produces a faithful `v4` and the masked implicit `image_sample` succeeds.
    let good_mip = [
        0xBE8E_047Eu32,
        0xBEFE_0A7E,
        0x7E00_02FF,
        0x0001_0000, // v0 = (x=0, mip=1) FULL-faithful
        mimg_word0_op(0x001, 0, 0x1, true),
        mimg_word1(4, 0, 0, true),
        0xBEFE_040E,
        0x7E02_0280,
        0x7DA4_0280,
        mimg_word0_op(0x020, 0, 0x1, false),
        mimg_word1(5, 4, 0, false) | (2 << 21),
        0xBEFE_040E,
        0xF800_000F,
        (5 << 24) | (5 << 16) | (5 << 8) | 5,
        0xBF81_0000,
    ];
    emit_fragment_root(&build(&good_mip, false), &no_io(), &root, &bindings)
        .expect("full-faithful image_load_mip a16=1 must succeed");

    // 2. `image_sample_d_g16` on 1D (`a16=0`): gradient VGPRs only need `LO`
    //    faithfulness (`v0` is LO-only, `v1`/`v2` are FULL-faithful under WQM),
    //    so `v4` is faithful and feeds a masked implicit `image_sample`.
    let mut g16_lo_ok = lo_only_v0_prologue.to_vec();
    g16_lo_ok.extend([
        0x7E02_02FF,
        0x0000_3800, // v1 = (ddy=0.5f16, 0) FULL faithful under WQM
        0x7E04_02FF,
        0.5f32.to_bits(), // v2 = u FULL faithful under WQM
        // image_sample_d_g16 1D a16=0: v[0:2] = [ddx_f16 (LO-only), ddy_f16, u_f32] -> v4
        mimg_word0_op(0x0a2, 0, 0x1, false),
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xBEFE_040E,
        0x7DA4_0680, // v_cmpx_eq_u32 0, v3 (narrow EXEC)
        mimg_word0_op(0x020, 0, 0x1, false),
        mimg_word1(5, 4, 0, false) | (2 << 21),
        0xBEFE_040E,
        0xF800_000F,
        (5 << 24) | (5 << 16) | (5 << 8) | 5,
        0xBF81_0000,
    ]);
    emit_fragment_root(&build(&g16_lo_ok, false), &no_io(), &root, &bindings)
        .expect("1D image_sample_d_g16 ignores unused high half of gradient VGPRs");

    // 3. `image_get_resinfo` with `a16=1`: reads only low 16 bits of `v0` (`LO`),
    //    so LO-only `v0` produces a faithful `v4` feeding a masked implicit sample.
    let mut resinfo_lo_ok = lo_only_v0_prologue.to_vec();
    resinfo_lo_ok.extend([
        mimg_word0_op(0x00e, 0, 0x1, true),
        mimg_word1(4, 0, 0, true),
        0xBEFE_040E,
        0x7DA4_0680,
        mimg_word0_op(0x020, 0, 0x1, false),
        mimg_word1(5, 4, 0, false) | (2 << 21),
        0xBEFE_040E,
        0xF800_000F,
        (5 << 24) | (5 << 16) | (5 << 8) | 5,
        0xBF81_0000,
    ]);
    emit_fragment_root(&build(&resinfo_lo_ok, false), &no_io(), &root, &bindings)
        .expect("image_get_resinfo a16=1 only requires LO half faithfulness");
}
