//! Modifier matrix (`dmask`, `unorm`, `glc`, `slc`, `dlc`, `r128`, `tfe`,
//! `lwe`, `d16`, `a16`), `image_get_resinfo a16=1`, `tfe`/`lwe` IR register
//! effects, and clean by-name refusals for unsupported MIMG opcodes and forms.

use super::image::{
    assert_no_16bit_caps, interp, mimg_word0_op, mimg_word1, push_root_constants,
    store_dwords_to_buf,
};
use super::*;
use crate::gfx10::{Fields, Operand, decode};
use crate::ir::Reg;

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([0x7E00_02FF | (vreg << 17), lit]);
}

fn refusal_what(err: ShaderError) -> &'static str {
    match err {
        ShaderError::Unsupported { what, .. } => what,
        other => panic!("expected ShaderError::Unsupported, got {other:?}"),
    }
}

#[test]
fn image_slc_refused_across_every_mimg_family_and_dlc_accepted() {
    let (root, bindings) = push_root_constants(14);
    let slc_bit = 1u32 << 25;
    let dlc_bit = 1u32 << 7;

    // Every emitted MIMG family must refuse `slc=1` as `"image slc"`.
    let compute_cases: &[(u32, u32, u32, bool, bool)] = &[
        // (opcode, dim, dmask, unorm, has_sampler)
        (0x000, 1, 0xF, true, false), // image_load
        (0x001, 1, 0xF, true, false), // image_load_mip
        (0x008, 1, 0xF, true, false), // image_store
        (0x009, 1, 0xF, true, false), // image_store_mip
        (0x00e, 1, 0xF, true, false), // image_get_resinfo
        (0x011, 1, 0x1, true, false), // image_atomic_add
        (0x01b, 1, 0x1, true, false), // image_atomic_inc
        (0x027, 1, 0xF, false, true), // image_sample_lz
        (0x0a2, 1, 0xF, false, true), // image_sample_d_g16
        (0x047, 1, 0x1, false, true), // image_gather4_lz
    ];
    for &(opcode, dim, dmask, unorm, has_sampler) in compute_cases {
        let mut w = Vec::new();
        for r in 0..8u32 {
            mov_lit(&mut w, r, 0);
        }
        let s = if has_sampler { 2 << 21 } else { 0 };
        w.extend([
            mimg_word0_op(opcode, dim, dmask, unorm) | slc_bit,
            mimg_word1(8, 0, 0, false) | s,
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect_err("slc=1 must be refused");
        assert_eq!(refusal_what(err), "image slc", "opcode {opcode:#x}");
    }

    // Fragment `image_get_lod` with `slc=1` must also refuse `"image slc"`.
    let mut lod_w = Vec::new();
    mov_lit(&mut lod_w, 0, 0);
    mov_lit(&mut lod_w, 1, 0);
    lod_w.extend([
        mimg_word0_op(0x060, 1, 0x3, false) | slc_bit,
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xF800_000F,
        (5 << 24) | (4 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    let err = emit_fragment_root(&build(&lod_w, false), &no_io(), &root, &bindings)
        .expect_err("image_get_lod slc=1 must refuse");
    assert_eq!(refusal_what(err), "image slc");

    // `dlc=1` is a cache-hierarchy hint with identical emitted SPIR-V words.
    for &(opcode, dim, dmask, unorm, has_sampler) in &[
        (0x000u32, 1u32, 0xFu32, true, false),
        (0x008, 1, 0xF, true, false),
        (0x027, 1, 0xF, false, true),
        (0x011, 1, 0x1, true, false),
    ] {
        let make = |extra: u32| {
            let mut w = Vec::new();
            for r in 0..8u32 {
                mov_lit(&mut w, r, 0);
            }
            let s = if has_sampler { 2 << 21 } else { 0 };
            w.extend([
                mimg_word0_op(opcode, dim, dmask, unorm) | extra,
                mimg_word1(4, 0, 0, false) | s,
                0xBF81_0000,
            ]);
            emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
                .expect("emit dlc check")
                .words
        };
        assert_eq!(
            make(0),
            make(dlc_bit),
            "dlc=1 must emit identical SPIR-V words for opcode {opcode:#x}"
        );
    }
}

#[test]
fn image_tfe_lwe_ir_effects_and_clean_refusals() {
    let tfe_bit = 1u32 << 16;
    let lwe_bit = 1u32 << 17;
    let glc_bit = 1u32 << 13;

    // 1. `image_store` with `dmask=0x3` and `tfe=1`: reads v[10:11] ONLY,
    //    writes trailing residency status VGPR v12 (NOT read!).
    let mut store_w = Vec::new();
    for r in [0u32, 1, 10, 11] {
        mov_lit(&mut store_w, r, 0);
    }
    store_w.extend([
        mimg_word0_op(0x008, 1, 0x3, true) | tfe_bit,
        mimg_word1(10, 0, 0, false),
        0xBF81_0000,
    ]);
    let store_prog = build(&store_w, false);
    let store_inst = store_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "image_store")
        .expect("image_store");
    assert!(store_inst.read(Reg::V(10)).is_some());
    assert!(store_inst.read(Reg::V(11)).is_some());
    assert_eq!(
        store_inst
            .writes
            .iter()
            .map(|(r, _)| *r)
            .collect::<Vec<_>>(),
        vec![Reg::V(12)],
        "image_store tfe=1 writes only trailing status VGPR v12"
    );

    // 2. `image_atomic_cmpswap` with `dmask=0x3`, `glc=1`, `tfe=1`:
    //    reads payload v[10:11] (src, cmp); writes v10 (old) + v11 (status).
    let mut cmp_w = Vec::new();
    for r in [0u32, 1, 10, 11] {
        mov_lit(&mut cmp_w, r, 0);
    }
    cmp_w.extend([
        mimg_word0_op(0x010, 1, 0x3, true) | glc_bit | tfe_bit,
        mimg_word1(10, 0, 0, false),
        0xBF81_0000,
    ]);
    let cmp_prog = build(&cmp_w, false);
    let cmp_inst = cmp_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "image_atomic_cmpswap")
        .expect("image_atomic_cmpswap");
    assert!(cmp_inst.read(Reg::V(10)).is_some());
    assert!(cmp_inst.read(Reg::V(11)).is_some());
    assert_eq!(
        cmp_inst.writes.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
        vec![Reg::V(10), Reg::V(11)],
        "image_atomic_cmpswap glc=1 tfe=1 writes return v10 + status v11"
    );

    // 3. Both `tfe=1` and `lwe=1` are cleanly refused by name across MIMG ops.
    let (root, bindings) = push_root_constants(14);
    for (flag, expected) in [(tfe_bit, "image tfe"), (lwe_bit, "image lwe")] {
        for &(opcode, dmask, unorm, has_sampler) in &[
            (0x000u32, 0xFu32, true, false),
            (0x008, 0xF, true, false),
            (0x00e, 0xF, true, false),
            (0x011, 0x1, true, false),
            (0x027, 0xF, false, true),
            (0x047, 0x1, false, true),
        ] {
            let mut w = Vec::new();
            for r in 0..8u32 {
                mov_lit(&mut w, r, 0);
            }
            let s = if has_sampler { 2 << 21 } else { 0 };
            w.extend([
                mimg_word0_op(opcode, 1, dmask, unorm) | flag,
                mimg_word1(4, 0, 0, false) | s,
                0xBF81_0000,
            ]);
            let err =
                emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
                    .expect_err("tfe/lwe must refuse");
            assert_eq!(refusal_what(err), expected, "opcode {opcode:#x}");
        }
    }
}

#[test]
fn image_get_resinfo_a16_emits_executes_and_masks_high_half() {
    let (root, bindings) = push_root_constants(10);

    // Load v0 = (0xBEEF << 16) | 1: garbage high 16 bits, low 16 bits = mip 1!
    // Query 1D, 1DArray, 2D, 2DArray, 3D, Cube, and CubeArray with a16=1.
    let mut w = Vec::new();
    mov_lit(&mut w, 0, 0xBEEF_0001);
    for (idx, dim) in [0u32, 4, 1, 5, 2, 3].into_iter().enumerate() {
        let dst = 10 + (idx as u8) * 4;
        w.extend([
            mimg_word0_op(0x00e, dim, 0xF, true),
            mimg_word1(dst, 0, 0, true),
        ]);
        mov_lit(&mut w, 40, 0x6000 + (idx as u32) * 16);
        store_dwords_to_buf(&mut w, 40, u32::from(dst), 4, 8);
    }
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit image_get_resinfo a16=1");
    validate_vulkan_spirv("image_modifiers_1", &module.words);
    assert_no_16bit_caps(&module.words);

    let mut env = interp::Env {
        // RSRC word 3 [31:28] = 13 (bit 31 set, [30:28] = 5 selects CubeArray for dim=3).
        push: vec![1, 0, 0, 13 << 28, 0, 0, 0, 0, 0, 0],
        sampled_1d: HashMap::from([(1, (16, vec![[0; 4]; 16]))]),
        sampled_1d_array: HashMap::from([(1, (16, 3, vec![[0; 4]; 48]))]),
        sampled_2d: HashMap::from([(1, (16, 8, vec![[0; 4]; 128]))]),
        sampled_2d_array: HashMap::from([(1, (16, 8, 5, vec![[0; 4]; 640]))]),
        sampled_3d: HashMap::from([(1, (16, 8, 4, vec![[0; 4]; 512]))]),
        sampled_cube_array: HashMap::from([(1, (32, 2, 4, vec![[0; 4]; 12]))]),
        mip_levels: HashMap::from([(1, 4)]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);

    // Mip 1 spatial extents are halved; array layer count and mip count stay intact.
    assert_eq!(
        [
            env.memory[&0x6000],
            env.memory[&0x6004],
            env.memory[&0x6008],
            env.memory[&0x600C],
        ],
        [8, 0, 0, 4],
        "1D resinfo a16=1 mip=1"
    );
    assert_eq!(
        [
            env.memory[&0x6010],
            env.memory[&0x6014],
            env.memory[&0x6018],
            env.memory[&0x601C],
        ],
        [8, 3, 0, 4],
        "1DArray resinfo a16=1 mip=1"
    );
    assert_eq!(
        [
            env.memory[&0x6020],
            env.memory[&0x6024],
            env.memory[&0x6028],
            env.memory[&0x602C],
        ],
        [8, 4, 0, 4],
        "2D resinfo a16=1 mip=1"
    );
    assert_eq!(
        [
            env.memory[&0x6030],
            env.memory[&0x6034],
            env.memory[&0x6038],
            env.memory[&0x603C],
        ],
        [8, 4, 5, 4],
        "2DArray resinfo a16=1 mip=1"
    );
    assert_eq!(
        [
            env.memory[&0x6040],
            env.memory[&0x6044],
            env.memory[&0x6048],
            env.memory[&0x604C],
        ],
        [8, 4, 2, 4],
        "3D resinfo a16=1 mip=1"
    );
    assert_eq!(
        [
            env.memory[&0x6050],
            env.memory[&0x6054],
            env.memory[&0x6058],
            env.memory[&0x605C],
        ],
        [16, 16, 12, 4],
        "CubeArray resinfo a16=1 mip=1 (2 cubes * 6 faces = 12)"
    );
}

#[test]
fn unsupported_mimg_opcodes_and_modifiers_refused_by_name() {
    let (root, bindings) = push_root_constants(14);

    // 1. Verify `image_msaa_load` (0x080) decodes with 4 data VGPRs (2 if d16=1)
    //    even with 1-bit `dmask=0x1` (AMD RDNA2 ISA §12.16).
    for (d16, want_data) in [(false, 4u8), (true, 2u8)] {
        let pair = [
            mimg_word0_op(0x080, 6, 0x1, true),
            mimg_word1(8, 0, 0, false) | if d16 { 1 << 31 } else { 0 },
            0xBF81_0000,
        ];
        let bytes: Vec<u8> = pair.iter().flat_map(|w| w.to_le_bytes()).collect();
        let inst = decode(&bytes).expect("decode image_msaa_load").remove(0);
        assert_eq!(inst.name(), Some("image_msaa_load"));
        let Fields::Image {
            data: Operand::Vector { dwords, .. },
            ..
        } = inst.fields(false)
        else {
            panic!("expected Fields::Image");
        };
        assert_eq!(dwords, want_data, "image_msaa_load d16={d16}");
    }

    // 2. Verify `image_gather4h` (0x061) decodes and refuses by name.
    let g4h_pair = [
        mimg_word0_op(0x061, 1, 0x1, false),
        mimg_word1(8, 0, 0, false) | (2 << 21),
        0xBF81_0000,
    ];
    let g4h_bytes: Vec<u8> = g4h_pair.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(
        decode(&g4h_bytes).expect("decode gather4h")[0].name(),
        Some("image_gather4h")
    );

    // 3. Unemitted opcodes refuse by their exact ISA mnemonic.
    for &(opcode, dim, dmask, has_sampler, expected) in &[
        (0x002u32, 1u32, 0xFu32, false, "image_load_pck"),
        (0x003, 1, 0xF, false, "image_load_pck_sgn"),
        (0x004, 1, 0xF, false, "image_load_mip_pck"),
        (0x005, 1, 0xF, false, "image_load_mip_pck_sgn"),
        (0x00a, 1, 0xF, false, "image_store_pck"),
        (0x00b, 1, 0xF, false, "image_store_mip_pck"),
        (0x061, 1, 0x1, true, "image_gather4h"),
        (0x080, 6, 0x1, false, "image_msaa_load"),
    ] {
        let mut w = Vec::new();
        for r in 0..8u32 {
            mov_lit(&mut w, r, 0);
        }
        let s = if has_sampler { 2 << 21 } else { 0 };
        w.extend([
            mimg_word0_op(opcode, dim, dmask, true),
            mimg_word1(8, 0, 0, false) | s,
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect_err("unsupported opcode must refuse");
        assert_eq!(refusal_what(err), expected, "opcode {opcode:#x}");
    }

    // 4. Unsupported gather4 modifiers (`_b`, `_cl`, `_b_cl` and `_c`/`_o` forms).
    for opcode in [
        0x041u32, 0x045, 0x046, 0x049, 0x04d, 0x04e, 0x051, 0x055, 0x056, 0x059, 0x05d, 0x05e,
    ] {
        let mut w = Vec::new();
        for r in 0..8u32 {
            mov_lit(&mut w, r, 0);
        }
        w.extend([
            mimg_word0_op(opcode, 1, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect_err("unsupported gather4 lod modifier must refuse");
        assert_eq!(
            refusal_what(err),
            "image_gather4 lod modifier",
            "gather4 opcode {opcode:#x}"
        );
    }

    // 5. MSAA dims (`dim=6`, `dim=7`) refused across load, store, sample, resinfo, atomic.
    for &(opcode, dmask, has_sampler) in &[
        (0x000u32, 0xFu32, false),
        (0x008, 0xF, false),
        (0x00e, 0xF, false),
        (0x011, 0x1, false),
        (0x027, 0xF, true),
    ] {
        for (dim, expected) in [(6u32, "2D MSAA image"), (7, "2D MSAA array image")] {
            let mut w = Vec::new();
            for r in 0..8u32 {
                mov_lit(&mut w, r, 0);
            }
            let s = if has_sampler { 2 << 21 } else { 0 };
            w.extend([
                mimg_word0_op(opcode, dim, dmask, false),
                mimg_word1(8, 0, 0, false) | s,
                0xBF81_0000,
            ]);
            let err =
                emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
                    .expect_err("MSAA dim must refuse");
            assert_eq!(refusal_what(err), expected, "opcode {opcode:#x} dim={dim}");
        }
    }

    // 6. Atomics refuse Cube (`dim=3`), `d16=1`, `r128=1`, and invalid `dmask`.
    for &(opcode, dim, dmask, flags, d16, expected) in &[
        (0x01b, 3, 0x1, 0u32, false, "cube image"),
        (0x01e, 1, 0x1, 0, true, "image d16"),
        (0x01c, 1, 0x1, 1 << 15, false, "image r128"),
        (0x01b, 1, 0x5, 0, false, "image dmask"),
        (0x01d, 1, 0x1, 0, false, "image dmask"),
    ] {
        let mut w = Vec::new();
        for r in 0..8u32 {
            mov_lit(&mut w, r, 0);
        }
        w.extend([
            mimg_word0_op(opcode, dim, dmask, true) | flags,
            mimg_word1(4, 0, 0, false) | if d16 { 1 << 31 } else { 0 },
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect_err("invalid atomic form must refuse");
        assert_eq!(refusal_what(err), expected, "atomic {opcode:#x}");
    }

    // 7. `image_store_mip` refuses non-zero mip (32-bit, packed low half, packed high half).
    for (dim, a16, v1_val, v2_val) in [
        (1u32, false, 0u32, 1u32), // 2D a16=0: mip in v2
        (1, true, 1, 0),           // 2D a16=1: total=3, mip in low half of v1
        (5, true, 1 << 16, 0),     // 2DArray a16=1: total=4, mip in high half of v1
    ] {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0);
        mov_lit(&mut w, 1, v1_val);
        mov_lit(&mut w, 2, v2_val);
        for r in 4..8u32 {
            mov_lit(&mut w, r, 0);
        }
        w.extend([
            mimg_word0_op(0x009, dim, 0xF, true),
            mimg_word1(4, 0, 0, a16),
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect_err("non-zero mip image_store_mip must refuse");
        assert_eq!(
            refusal_what(err),
            "non-zero mip image store",
            "store_mip dim={dim} a16={a16}"
        );
    }
}
