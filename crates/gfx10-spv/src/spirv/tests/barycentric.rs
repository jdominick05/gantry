//! Value-based interpreter tests and named refusals for issue #373
//! (raw reads of perspective-centre barycentrics `(i, j)` via `BaryCoordKHR`).

use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const CAPABILITY_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
const BUILTIN_BARY_COORD_KHR: u32 = 5286;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], done: bool, vm: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing program input {reg:?}"))
}

fn has_extension(insts: &[(u32, &[u32])], name: &str) -> bool {
    insts.iter().any(|(op, ops)| {
        if *op != 10 {
            return false;
        }
        let bytes: Vec<u8> = ops.iter().flat_map(|w| w.to_le_bytes()).collect();
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        bytes[..end] == *name.as_bytes()
    })
}

fn has_barycentric_header(words: &[u32]) -> bool {
    let insts = instructions(words);
    let cap = insts
        .iter()
        .any(|(op, ops)| *op == OP_CAPABILITY && ops == &[CAPABILITY_FRAGMENT_BARYCENTRIC_KHR]);
    let ext = has_extension(&insts, "SPV_KHR_fragment_shader_barycentric");
    let builtin = insts.iter().any(|(op, ops)| {
        *op == OP_DECORATE && ops.get(1) == Some(&11) && ops.get(2) == Some(&BUILTIN_BARY_COORD_KHR)
    });
    cap && ext && builtin
}

fn bary_io(program: &Program, entries: &[(u8, Barycentric, u8)]) -> Io {
    Io {
        inputs: entries
            .iter()
            .map(|&(reg, kind, index)| {
                (
                    input_of(program, Reg::V(reg)),
                    Input::Barycentric { kind, index },
                )
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn bary_in(i: f32, j: f32) -> (u32, u32, [u32; 4]) {
    let w0 = 1.0 - i - j;
    (
        11,
        BUILTIN_BARY_COORD_KHR,
        [w0.to_bits(), i.to_bits(), j.to_bits(), 0],
    )
}

#[test]
fn raw_i_only_j_only_and_both_lower_to_bary_coord_components() {
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..3)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let enabled = ParamWidths::default().with_raw_barycentrics(true);

    // 1. Raw i only: v2 = v0 * s0 ; exp mrt0 v2, v0, v2, v0 done.
    let mut i_only = vec![vop2(0x08, 2, 0, 0)]; // v_mul_f32 v2, s0, v0 (Wait: src0=0 is s0!)
    i_only.extend_from_slice(&exp_inst(0, 0xF, [2, 0, 2, 0], true, true));
    i_only.push(S_ENDPGM);
    let prog_i = build(&i_only, false);
    assert_eq!(prog_i.blocks[0].insts[0].name(), "v_mul_f32");
    let io_i = bary_io(&prog_i, &[(0, Barycentric::PerspectiveCenter, 0)]);
    assert_eq!(
        match emit_fragment_root(&prog_i, &io_i, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected refusal, got {other:?}"),
        },
        "raw barycentric read"
    );
    let mod_i =
        emit_fragment_root_with(&prog_i, &io_i, &root, &bindings, &enabled).expect("i only");
    dump_module("fs_bary_raw_i_only", &mod_i.words);
    assert!(has_barycentric_header(&mod_i.words));
    let mut mem = std::collections::BTreeMap::new();
    let out_i = eval_spirv_stage(
        &mod_i.words,
        &[3.0f32.to_bits(), 0, 0],
        &mut mem,
        &[bary_in(0.25, 0.5)],
    );
    assert_eq!(
        out_i[&(30, 0)],
        vec![
            0.75f32.to_bits(),
            0.25f32.to_bits(),
            0.75f32.to_bits(),
            0.25f32.to_bits(),
        ]
    );

    // 2. Raw j only (v1 declared as index 1): v2 = v1 * s0 ; exp mrt0 v2, v1, v2, v1 done.
    let mut j_only = vec![vop2(0x08, 2, 0, 1)]; // v_mul_f32 v2, s0, v1
    j_only.extend_from_slice(&exp_inst(0, 0xF, [2, 1, 2, 1], true, true));
    j_only.push(S_ENDPGM);
    let prog_j = build(&j_only, false);
    let io_j = bary_io(&prog_j, &[(1, Barycentric::PerspectiveCenter, 1)]);
    let mod_j =
        emit_fragment_root_with(&prog_j, &io_j, &root, &bindings, &enabled).expect("j only");
    dump_module("fs_bary_raw_j_only", &mod_j.words);
    assert!(has_barycentric_header(&mod_j.words));
    let out_j = eval_spirv_stage(
        &mod_j.words,
        &[2.5f32.to_bits(), 0, 0],
        &mut mem,
        &[bary_in(0.25, 0.375)],
    );
    assert_eq!(
        out_j[&(30, 0)],
        vec![
            (2.5 * 0.375f32).to_bits(),
            0.375f32.to_bits(),
            (2.5 * 0.375f32).to_bits(),
            0.375f32.to_bits(),
        ]
    );

    // 3. Both (i, j): manual P0 + i*(P1-P0) + j*(P2-P0) from s0, s1, s2.
    let mut both = vec![
        vop1(0x01, 2, 0),    // v2 = s0 (P0)
        vop2(0x2B, 2, 1, 0), // v_fmac_f32 v2, s1, v0 (+ (P1-P0)*i)
        vop2(0x2B, 2, 2, 1), // v_fmac_f32 v2, s2, v1 (+ (P2-P0)*j)
    ];
    both.extend_from_slice(&exp_inst(0, 0xF, [2, 0, 1, 2], true, true));
    both.push(S_ENDPGM);
    let prog_both = build(&both, false);
    assert_eq!(prog_both.blocks[0].insts[1].name(), "v_fmac_f32");
    let io_both = bary_io(
        &prog_both,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let mod_both =
        emit_fragment_root_with(&prog_both, &io_both, &root, &bindings, &enabled).expect("both");
    dump_module("fs_bary_raw_both", &mod_both.words);
    let out_both = eval_spirv_stage(
        &mod_both.words,
        &[1.0f32.to_bits(), 3.0f32.to_bits(), 8.0f32.to_bits()],
        &mut mem,
        &[bary_in(0.25, 0.5)],
    );
    let want = 1.0f32 + 0.25 * 3.0 + 0.5 * 8.0; // 5.75
    assert_eq!(
        out_both[&(30, 0)],
        vec![
            want.to_bits(),
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            want.to_bits(),
        ]
    );
}

#[test]
fn raw_barycentric_reader_classes_execute_against_exact_values() {
    let root = RootBlock::layout(&[RootShape::Constants(8)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..8)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let enabled = ParamWidths::default().with_raw_barycentrics(true);
    let mut mem = std::collections::BTreeMap::new();

    // 1. Add, subtract, bitwise, shift, min/max, and accumulate (into v0!).
    //   v2 = 1.0 - v0 - v1        (subrev / sub: third weight w0)
    //   v3 = (v0 >> 23) & 0xff    (shift + bitwise)
    //   v4 = min(max(v0, 0.25), 0.75) (min/max)
    //   v0 = v0 + 2.0 * v1        (v_fmac_f32 accumulating directly into v0!)
    let mut alu_words = vec![
        vop2(0x05, 2, 242, 0), // v_subrev_f32 v2, 1.0, v0 (v0 - 1.0? wait: subrev is src1 - src0: v0 - 1.0 -> use v_sub_f32)
    ];
    alu_words[0] = vop2(0x04, 2, 242, 0); // v_sub_f32 v2, 1.0, v0 (1.0 - i)
    alu_words.push(vop2(0x04, 2, 256 + 2, 1)); // v_sub_f32 v2, v2, v1 (1.0 - i - j)
    alu_words.push(vop2(0x16, 3, 128 + 23, 0)); // v_lshrrev_b32 v3, 23, v0 (i_bits >> 23)
    alu_words.push(vop2(0x1B, 3, 255, 3)); // v_and_b32 v3, 0xff, v3
    alu_words.push(0xFF);
    alu_words.push(vop2(0x10, 4, 255, 0)); // v_max_f32 v4, 0.25, v0
    alu_words.push(0.25f32.to_bits());
    alu_words.push(vop2(0x0F, 4, 255, 4)); // v_min_f32 v4, 0.75, v4
    alu_words.push(0.75f32.to_bits());
    alu_words.push(vop2(0x2B, 0, 244, 1)); // v_fmac_f32 v0, 2.0, v1 (v0 += 2.0 * j)
    alu_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 0], true, true));
    alu_words.push(S_ENDPGM);

    let alu_prog = build(&alu_words, false);
    assert_eq!(alu_prog.blocks[0].insts[0].name(), "v_sub_f32");
    assert_eq!(alu_prog.blocks[0].insts[2].name(), "v_lshrrev_b32");
    assert_eq!(alu_prog.blocks[0].insts[3].name(), "v_and_b32");
    assert_eq!(alu_prog.blocks[0].insts[4].name(), "v_max_f32");
    assert_eq!(alu_prog.blocks[0].insts[5].name(), "v_min_f32");
    assert_eq!(alu_prog.blocks[0].insts[6].name(), "v_fmac_f32");
    let alu_io = bary_io(
        &alu_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let alu_mod = emit_fragment_root_with(&alu_prog, &alu_io, &root, &bindings, &enabled)
        .expect("alu classes");
    dump_module("fs_bary_reader_classes_alu", &alu_mod.words);
    let (i_val, j_val) = (0.125f32, 0.375f32);
    let alu_out = eval_spirv_stage(&alu_mod.words, &[], &mut mem, &[bary_in(i_val, j_val)]);
    assert_eq!(
        alu_out[&(30, 0)],
        vec![
            (1.0 - i_val - j_val).to_bits(),
            (i_val.to_bits() >> 23) & 0xFF,
            0.25f32.to_bits(), // max(0.125, 0.25) = 0.25
            (i_val + 2.0 * j_val).to_bits(),
        ]
    );

    // 2. Packed-half mixes (`v_cvt_pkrtz_f16_f32` and `v_fma_mix_f32` on raw i, j).
    //   v2 = v_cvt_pkrtz_f16_f32(v0, v1)
    //   v3 = v_fma_mix_f32(v2.lo, v2.hi, v0)   ; i_half * j_half + i
    let mut mix_words = vec![
        vop2(0x2F, 2, 256 + 0, 1), // v_cvt_pkrtz_f16_f32 v2, v0, v1
        0xCC20_1003,               // v_fma_mix_f32 v3, v2, v2.hi, v0 (opsel=0b010, opsel_hi=0b011)
        0x1C02_0502,
    ];
    mix_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 2, 3], true, true));
    mix_words.push(S_ENDPGM);
    let mix_prog = build(&mix_words, false);
    assert_eq!(mix_prog.blocks[0].insts[0].name(), "v_cvt_pkrtz_f16_f32");
    assert_eq!(mix_prog.blocks[0].insts[1].name(), "v_fma_mix_f32");
    let mix_io = bary_io(
        &mix_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let mix_mod =
        emit_fragment_root_with(&mix_prog, &mix_io, &root, &bindings, &enabled).expect("mix");
    dump_module("fs_bary_reader_packed_mix", &mix_mod.words);
    let mix_out = eval_spirv_stage(&mix_mod.words, &[], &mut mem, &[bary_in(0.5, 0.25)]);
    // 0.5f16 = 0x3800, 0.25f16 = 0x3400; 0.5 * 0.25 + 0.5 = 0.625.
    assert_eq!(
        mix_out[&(30, 0)],
        vec![
            0x3400_3800,
            0.625f32.to_bits(),
            0x3400_3800,
            0.625f32.to_bits(),
        ]
    );

    // 3. Image-load coordinate from raw (i, j):
    //   v2 = v_cvt_u32_f32(v0 * 4.0) ; v3 = v_cvt_u32_f32(v1 * 4.0)
    //   image_load v[4:7], v[2:3], s[0:7] dmask:0xf dim:2D
    let mut img_words = vec![
        vop2(0x08, 2, 246, 0),  // v_mul_f32 v2, 4.0, v0
        vop2(0x08, 3, 246, 1),  // v_mul_f32 v3, 4.0, v1
        vop1(0x07, 2, 256 + 2), // v_cvt_u32_f32 v2, v2
        vop1(0x07, 3, 256 + 3), // v_cvt_u32_f32 v3, v3
        0xF000_0F08,            // image_load v[4:7], v[2:3], s[0:7] dmask:0xf dim:2D
        0x0000_0402,
    ];
    img_words.extend_from_slice(&exp_inst(0, 0xF, [4, 5, 6, 7], true, true));
    img_words.push(S_ENDPGM);
    let img_prog = build(&img_words, false);
    assert_eq!(img_prog.blocks[0].insts[4].name(), "image_load");
    let img_io = bary_io(
        &img_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let img_mod = emit_fragment_root_with(&img_prog, &img_io, &root, &bindings, &enabled)
        .expect("image load");
    dump_module("fs_bary_reader_image_load", &img_mod.words);
    let mut images = WaveImages::default();
    let texels: Vec<[u32; 4]> = (0..16u32)
        .map(|idx| [idx + 1, idx + 100, idx + 200, 0x3F80_0000])
        .collect();
    images.sampled_2d.insert(7, (4, 4, texels));
    // T# word0 = slot 7, word1 = 0, word2 = (3) | (3 << 14) -> 4x4 extent, word3 = 2D T#.
    let push = [7u32, 0, 3 | (3 << 14), 0x9000_0FAC, 0, 0, 0, 0];
    // (i, j) = (0.5, 0.25) -> coord (2, 1) -> texel index 1*4 + 2 = 6.
    let lane_inputs = vec![vec![bary_in(0.5, 0.25)]];
    let img_out =
        eval_spirv_stage_wave_images(&img_mod.words, &push, &mut mem, &lane_inputs, &mut images);
    assert_eq!(images.fetches, vec![(0, 7, 2, 1)]);
    assert_eq!(img_out[&(30, 0)], vec![7, 106, 206, 0x3F80_0000]);
}

#[test]
fn manual_interpolation_combines_with_v_interp_mov_and_hardware_interp() {
    // Combines:
    // - v_interp_p1_f32 / v_interp_p2_f32 on attr0.x -> v2 (hardware interp)
    // - v_interp_mov_f32 p0 on attr1.x,y,z -> v3, v4, v5 (P0, P1-P0, P2-P0)
    // - raw i (v0) and raw j (v1) -> v6 = v3 + v0 * v4 + v1 * v5
    // Exports (v6, v2, v0, v1) to mrt0.
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0),     // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1),     // v_interp_p2_f32 v2, v1, attr0.x
        vintrp(2, 3, 1, 0, 2),     // v_interp_mov_f32 v3, p0, attr1.x (P0)
        vintrp(2, 4, 1, 1, 2),     // v_interp_mov_f32 v4, p0, attr1.y (P1 - P0)
        vintrp(2, 5, 1, 2, 2),     // v_interp_mov_f32 v5, p0, attr1.z (P2 - P0)
        vop1(0x01, 6, 256 + 3),    // v6 = v3
        vop2(0x2B, 6, 256 + 0, 4), // v_fmac_f32 v6, v0, v4
        vop2(0x2B, 6, 256 + 1, 5), // v_fmac_f32 v6, v1, v5
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [6, 2, 0, 1], true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = bary_io(
        &program,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let root = RootBlock::layout(&[], false).expect("empty root");
    let enabled = ParamWidths::default().with_raw_barycentrics(true);
    let module = emit_fragment_root_with(&program, &io, &root, &[], &enabled).expect("emit");
    dump_module("fs_bary_manual_with_mov_and_p2", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let (p0, p10, p20) = (2.0f32, 4.0f32, -6.0f32);
    let (i, j) = (0.25f32, 0.5f32);
    let expected = p0 + i * p10 + j * p20; // 2 + 1 - 3 = 0.0
    let outs = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            bary_in(i, j),
            (30, 0, [expected.to_bits(), 0, 0, 0]),
            (30, 1, [p0.to_bits(), p10.to_bits(), p20.to_bits(), 0]),
        ],
    );
    assert_eq!(
        outs[&(30, 0)],
        vec![
            expected.to_bits(),
            expected.to_bits(),
            i.to_bits(),
            j.to_bits(),
        ]
    );
}

#[test]
fn non_center_kinds_other_eval_points_and_disabled_flag_refuse_and_existing_modules_stay_identical()
{
    let root = RootBlock::layout(&[], false).expect("empty root");
    let enabled = ParamWidths::default().with_raw_barycentrics(true);
    let disabled = ParamWidths::default();

    // 1. Existing v_interp_p1/p2 + v_interp_mov module stays word-identical when flag is off or on!
    let mut existing_words = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(2, 3, 1, 0, 2),
    ];
    existing_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 2, 3], true, true));
    existing_words.push(S_ENDPGM);
    let existing_prog = build(&existing_words, false);
    let existing_io = bary_io(
        &existing_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let m_default = emit_fragment_root(&existing_prog, &existing_io, &root, &[]).expect("default");
    let m_disabled =
        emit_fragment_root_with(&existing_prog, &existing_io, &root, &[], &disabled).expect("off");
    let m_enabled =
        emit_fragment_root_with(&existing_prog, &existing_io, &root, &[], &enabled).expect("on");
    assert_eq!(m_default.words, m_disabled.words);
    assert_eq!(
        m_default.words, m_enabled.words,
        "unused raw barycentrics must not alter existing module words"
    );
    assert!(!has_barycentric_header(&m_enabled.words));
    dump_module("fs_bary_existing_interp_unchanged", &m_enabled.words);

    // 2. Non-PerspectiveCenter barycentric kinds stay refused as "raw barycentric read" even when enabled.
    let mut raw_v0 = vec![vop2(0x03, 2, 242, 0)]; // v_add_f32 v2, 1.0, v0
    raw_v0.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    raw_v0.push(S_ENDPGM);
    let raw_prog = build(&raw_v0, false);

    for kind in [
        Barycentric::LinearCenter,
        Barycentric::LinearCentroid,
        Barycentric::LinearSample,
        Barycentric::PerspectiveCentroid,
        Barycentric::PerspectiveSample,
    ] {
        let io = bary_io(&raw_prog, &[(0, kind, 0)]);
        match emit_fragment_root_with(&raw_prog, &io, &root, &[], &enabled) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(what, "raw barycentric read", "kind {kind:?}");
            }
            other => panic!("expected raw barycentric read for {kind:?}, got {other:?}"),
        }
    }

    // Pull-model and index >= 2 keep their own named refusals.
    let pull_io = bary_io(&raw_prog, &[(0, Barycentric::PerspectivePullModel, 0)]);
    match emit_fragment_root_with(&raw_prog, &pull_io, &root, &[], &enabled) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "pull model barycentric"),
        other => panic!("expected pull model barycentric, got {other:?}"),
    }
    let idx2_io = bary_io(&raw_prog, &[(0, Barycentric::PerspectiveCenter, 2)]);
    match emit_fragment_root_with(&raw_prog, &idx2_io, &root, &[], &enabled) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "barycentric index"),
        other => panic!("expected barycentric index, got {other:?}"),
    }

    // 3. Disabled flag refuses raw PerspectiveCenter read as "raw barycentric read".
    let persp_io = bary_io(&raw_prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    match emit_fragment_root_with(&raw_prog, &persp_io, &root, &[], &disabled) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "raw barycentric read"),
        other => panic!("expected raw barycentric read when disabled, got {other:?}"),
    }

    // 4. Non-p0 v_interp_mov_f32 (p10/p20) stays refused as "interp mov vertex" even when enabled.
    let mut mov_p10 = vec![vintrp(2, 2, 0, 0, 0)]; // p10 = 0
    mov_p10.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    mov_p10.push(S_ENDPGM);
    let mov_prog = build(&mov_p10, false);
    match emit_fragment_root_with(&mov_prog, &no_io(), &root, &[], &enabled) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "interp mov vertex"),
        other => panic!("expected interp mov vertex, got {other:?}"),
    }

    // 5. Mixing PerspectiveCenter (i) and LinearCenter (j) in a phi still refuses as "raw barycentric read".
    let branch_root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let branch_bind = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];
    let mut mix_phi_words = vec![
        0xBF06_8000,            // s_cmp_eq_u32 s0, 0
        0xBF84_0001,            // s_cbranch_scc0 +1 -> exp
        vop1(0x01, 0, 256 + 1), // v0 = v1 (LinearCenter!)
    ];
    mix_phi_words.extend_from_slice(&exp_inst(0, 0xF, [0, 0, 0, 0], true, true));
    mix_phi_words.push(S_ENDPGM);
    let mix_phi_prog = build(&mix_phi_words, false);
    let mix_phi_io = bary_io(
        &mix_phi_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::LinearCenter, 1),
        ],
    );
    match emit_fragment_root_with(
        &mix_phi_prog,
        &mix_phi_io,
        &branch_root,
        &branch_bind,
        &enabled,
    ) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, "raw barycentric read"),
        other => panic!("expected raw barycentric read on mixed phi, got {other:?}"),
    }

    // 6. Narrowed-EXEC overwrite of raw v0 preserves BaryCoordKHR.y in inactive lanes when enabled,
    // and preserves #352's "raw barycentric read" when disabled!
    let mut exec_over = vec![
        sop1(0x04, 12, EXEC_LO),
        vopc(0x11, 240, 2), // v_cmpx_lt_f32 0.5, v2 (v2 = FragCoord.x)
        vop1(0x01, 0, 240), // v_mov_b32 v0, 0.5 (under narrowed EXEC)
        sop1(0x04, EXEC_LO, 12),
    ];
    exec_over.extend_from_slice(&exp_inst(0, 0xF, [0, 0, 0, 0], true, true));
    exec_over.push(S_ENDPGM);
    let eo_prog = build(&exec_over, false);
    let mut eo_io = bary_io(&eo_prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    eo_io
        .inputs
        .push((input_of(&eo_prog, Reg::V(2)), Input::Position(0)));
    assert_eq!(
        match emit_fragment_root_with(&eo_prog, &eo_io, &root, &[], &disabled) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected refusal, got {other:?}"),
        },
        "raw barycentric read"
    );
    let eo_mod = emit_fragment_root_with(&eo_prog, &eo_io, &root, &[], &enabled)
        .expect("narrowed overwrite");
    dump_module("fs_bary_narrowed_exec_preserve", &eo_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let taken = eval_spirv_stage(
        &eo_mod.words,
        &[],
        &mut mem,
        &[bary_in(0.3, 0.4), (11, 15, [1.0f32.to_bits(), 0, 0, 0])],
    );
    assert_eq!(taken[&(30, 0)], vec![0.5f32.to_bits(); 4]);
    let skipped = eval_spirv_stage(
        &eo_mod.words,
        &[],
        &mut mem,
        &[bary_in(0.3, 0.4), (11, 15, [0.25f32.to_bits(), 0, 0, 0])],
    );
    assert_eq!(skipped[&(30, 0)], vec![0.3f32.to_bits(); 4]);
}

#[test]
fn p2_f16_kept_half_and_helper_lane_guards_with_raw_barycentrics() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let p1ll = |vdst: u32, attr: u32, chan: u32, word: u32, vi: u32| -> [u32; 2] {
        [
            0xD742_0000 | vdst,
            (attr | chan << 6 | word << 8) | (256 + vi) << 9,
        ]
    };
    let p2h =
        |vdst: u32, attr: u32, chan: u32, word: u32, vj: u32, vp1: u32, high: bool| -> [u32; 2] {
            [
                0xD75A_0000 | (u32::from(high) << 14) | vdst,
                (attr | chan << 6 | word << 8) | (256 + vj) << 9 | (256 + vp1) << 18,
            ]
        };

    // 1. v_interp_p2_f16 keeping the low half of raw v0 (PerspectiveCenter i):
    // disabled -> "old value is not defined" (#352 preserved)
    // enabled -> low half keeps i_bits & 0xffff, high half receives interpolated f16!
    let mut words = p1ll(4, 0, 0, 0, 0).to_vec();
    words.extend(p2h(0, 0, 0, 0, 1, 4, true));
    words.extend_from_slice(&exp_inst(0, 0xF, [0, 0, 0, 0], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let disabled = ParamWidths::with_half_rows([0]);
    assert_eq!(
        match emit_fragment_root_with(&prog, &io, &root, &[], &disabled) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected old value is not defined, got {other:?}"),
        },
        "old value is not defined"
    );
    let enabled = ParamWidths::with_half_rows([0]).with_raw_barycentrics(true);
    let module = emit_fragment_root_with(&prog, &io, &root, &[], &enabled).expect("f16 kept half");
    dump_module("fs_bary_p2_f16_kept_half", &module.words);
    let i_val = f32::from_bits(0x3E80_1234); // low 16 bits = 0x1234
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[bary_in(i_val, 0.25), (30, 0, [1.5f32.to_bits(), 0, 0, 0])],
    );
    // 1.5f16 = 0x3E00 in high half, 0x1234 kept from i_val in low half.
    assert_eq!(out[&(30, 0)], vec![0x3E00_1234; 4]);

    // 2. With opt-in raw barycentrics enabled (#468 empirical check), declared
    // raw PerspectiveCenter v0 is faithful via BaryCoordKHR; an undeclared input
    // VGPR (v2) still refuses as "dpp helper lane", and raw_off refuses as
    // "raw barycentric read".
    let mut dpp_words = vec![
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        0x7E04_02FA, // v_mov_b32_dpp v2, v0 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 0),
        sop1(0x04, EXEC_LO, 12),
    ];
    dpp_words.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    dpp_words.push(S_ENDPGM);
    let dpp_prog = build(&dpp_words, false);
    let dpp_io = bary_io(&dpp_prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let dpp_mod = emit_fragment_root_with(&dpp_prog, &dpp_io, &root, &[], &raw_on)
        .expect("opt-in raw BaryCoordKHR is helper-faithful");
    let mut dpp_mem = std::collections::BTreeMap::new();
    let mut dpp_imgs = WaveImages::default();
    let dpp_lanes = [0.25f32, 0.75, 0.25, 0.75]
        .into_iter()
        .map(|i| vec![bary_in(i, 0.25)])
        .collect::<Vec<_>>();
    let dpp_out = eval_spirv_stage_wave_images_with(
        &dpp_mod.words,
        &[],
        &mut dpp_mem,
        &dpp_lanes,
        &mut dpp_imgs,
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(dpp_out[&(30, 0)], vec![0.75f32.to_bits(); 4]);

    let mut undecl_words = vec![
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        0x7E04_02FA, // v_mov_b32_dpp v2, v3 quad_perm:[1,1,1,1] fi:1 (undeclared v3)
        dpp16_ext(0x55, 0xF, 0xF, false, true, 3),
        sop1(0x04, EXEC_LO, 12),
    ];
    undecl_words.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    undecl_words.push(S_ENDPGM);
    let undecl_prog = build(&undecl_words, false);
    let undecl_io = bary_io(&undecl_prog, &[]);
    assert_eq!(
        match emit_fragment_root_with(&undecl_prog, &undecl_io, &root, &[], &raw_on) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected dpp helper lane, got {other:?}"),
        },
        "dpp helper lane"
    );
}

const DECORATION_LOCATION: u32 = 30;
const DECORATION_PER_VERTEX_KHR: u32 = 5285;

fn pv_p1lv(vdst: u32, attr: u32, chan: u32, word: u32, vi: u32, vs2: u32) -> [u32; 2] {
    [
        0xD743_0000 | vdst,
        (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9) | ((256 + vs2) << 18),
    ]
}

fn pv_p2h(vdst: u32, attr: u32, chan: u32, word: u32, vj: u32, vp1: u32, high: bool) -> [u32; 2] {
    [
        0xD75A_0000 | (u32::from(high) << 14) | vdst,
        (attr | (chan << 6) | (word << 8)) | ((256 + vj) << 9) | ((256 + vp1) << 18),
    ]
}

fn per_vertex_locations(words: &[u32]) -> std::collections::BTreeSet<u32> {
    let insts = instructions(words);
    let loc_of = |var_id: u32| {
        insts.iter().find_map(|&(op, ops)| {
            (op == OP_DECORATE
                && ops.len() == 3
                && ops[0] == var_id
                && ops[1] == DECORATION_LOCATION)
                .then(|| ops[2])
        })
    };
    insts
        .iter()
        .filter_map(|&(op, ops)| {
            (op == OP_DECORATE && ops.len() == 2 && ops[1] == DECORATION_PER_VERTEX_KHR)
                .then(|| loc_of(ops[0]))
                .flatten()
        })
        .collect()
}

fn emit_refusal(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    widths: &ParamWidths,
) -> &'static str {
    match emit_fragment_root_with(program, io, root, &[], widths) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Ok(_) => panic!("expected refusal, got Ok"),
        Err(other) => panic!("expected Unsupported refusal, got {other:?}"),
    }
}

#[test]
fn per_vertex_direct_f32_p1_and_mov_p0_lower_when_raw_barycentrics_enabled() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let raw_off = ParamWidths::default();

    let mut words = vec![vintrp(0, 4, 0, 0, 0)];
    words.extend_from_slice(&exp_inst(0, 0xF, [4, 4, 4, 4], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io_persp = bary_io(&prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    assert_eq!(
        emit_refusal(&prog, &io_persp, &root, &raw_off),
        "unpaired interp p1"
    );
    let io_lin = bary_io(&prog, &[(0, Barycentric::LinearCenter, 0)]);
    assert_eq!(
        emit_refusal(&prog, &io_lin, &root, &raw_on),
        "unpaired interp p1"
    );

    let module = emit_fragment_root_with(&prog, &io_persp, &root, &[], &raw_on)
        .expect("direct f32 p1 with raw_barycentrics");
    dump_module("fs_per_vertex_direct_f32_p1", &module.words);
    assert!(has_barycentric_header(&module.words));
    assert_eq!(
        per_vertex_locations(&module.words),
        [0].into_iter().collect()
    );

    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            bary_in(0.5, 0.25),
            (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    // 1.0 + (5.0 - 1.0) * 0.5 = 3.0
    assert_eq!(out[&(30, 0)], vec![3.0f32.to_bits(); 4]);

    // Also cover `v_interp_mov_f32 p0` on the promoted PerVertexKHR location.
    let mut mov_words = vec![vintrp(0, 4, 0, 0, 0), vintrp(2, 5, 0, 1, 2)];
    mov_words.extend_from_slice(&exp_inst(0, 0xF, [4, 5, 4, 5], true, true));
    mov_words.push(S_ENDPGM);
    let mov_prog = build(&mov_words, false);
    let mov_io = bary_io(&mov_prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    let mov_mod = emit_fragment_root_with(&mov_prog, &mov_io, &root, &[], &raw_on)
        .expect("p1 + mov_p0 on promoted loc");
    dump_module("fs_per_vertex_p1_and_mov_p0", &mov_mod.words);
    let mut mem2 = std::collections::BTreeMap::new();
    let out2 = eval_spirv_stage(
        &mov_mod.words,
        &[],
        &mut mem2,
        &[
            bary_in(0.5, 0.25),
            (30, 0, [1.0f32.to_bits(), 7.0f32.to_bits(), 0, 0]),
            (30, 0, [5.0f32.to_bits(), 2.0f32.to_bits(), 0, 0]),
            (30, 0, [9.0f32.to_bits(), 4.0f32.to_bits(), 0, 0]),
        ],
    );
    assert_eq!(
        out2[&(30, 0)],
        vec![
            3.0f32.to_bits(),
            7.0f32.to_bits(),
            3.0f32.to_bits(),
            7.0f32.to_bits()
        ]
    );
}

#[test]
fn per_vertex_intervening_alu_between_p1_and_p2_f32() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        vintrp(0, 4, 0, 0, 0),
        vop2(0x08, 4, 244, 4), // v_mul_f32 v4, 2.0, v4
        vintrp(1, 4, 0, 0, 1),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [4, 4, 4, 4], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    assert_eq!(
        emit_refusal(&prog, &io, &root, &ParamWidths::default()),
        "unpaired interp p1"
    );
    let module = emit_fragment_root_with(&prog, &io, &root, &[], &raw_on).expect("intervening alu");
    dump_module("fs_per_vertex_intervening_alu", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            bary_in(0.5, 0.25),
            (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    // (1.0 + 4.0 * 0.5) * 2.0 + 8.0 * 0.25 = 8.0
    assert_eq!(out[&(30, 0)], vec![8.0f32.to_bits(); 4]);
}

#[test]
fn per_vertex_live_mixed_phi_into_p2_f32() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = vec![(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0002, // s_cbranch_scc1 +2
        vintrp(0, 4, 0, 0, 0),
        0xBF82_0001, // s_branch +1
        vop1(0x01, 4, 128),
        vintrp(1, 4, 0, 0, 1),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [4, 4, 4, 4], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    assert!(matches!(
        emit_fragment_root_with(&prog, &io, &root, &bindings, &ParamWidths::default()),
        Err(ShaderError::Unsupported {
            what: "unpaired interp p1" | "unpaired interp p2",
            ..
        })
    ));
    let module =
        emit_fragment_root_with(&prog, &io, &root, &bindings, &raw_on).expect("live mixed phi");
    dump_module("fs_per_vertex_live_mixed_phi", &module.words);
    let inputs = [
        bary_in(0.5, 0.25),
        (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
    ];
    let mut mem_p1 = std::collections::BTreeMap::new();
    let out_p1 = eval_spirv_stage(&module.words, &[1], &mut mem_p1, &inputs);
    assert_eq!(out_p1[&(30, 0)], vec![5.0f32.to_bits(); 4]);
    let mut mem_zero = std::collections::BTreeMap::new();
    let out_zero = eval_spirv_stage(&module.words, &[0], &mut mem_zero, &inputs);
    assert_eq!(out_zero[&(30, 0)], vec![2.0f32.to_bits(); 4]);
}

#[test]
fn per_vertex_loop_accumulating_p2_f32() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        vintrp(0, 4, 0, 0, 0),
        sop1(0x03, 0, 128), // s_mov_b32 s0, 0
        vintrp(1, 4, 0, 0, 1),
        0x8000_8100, // s_add_u32 s0, s0, 1
        0xBF0A_8200, // s_cmp_lt_u32 s0, 2
        0xBF85_FFFC, // s_cbranch_scc1 -4 (to loop header p2)
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [4, 4, 4, 4], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let module =
        emit_fragment_root_with(&prog, &io, &root, &[], &raw_on).expect("loop accumulating p2");
    dump_module("fs_per_vertex_loop_accumulating_p2", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            bary_in(0.5, 0.25),
            (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    // P0 + P10*I + 2*P20*J = 1.0 + 2.0 + 4.0 = 7.0
    assert_eq!(out[&(30, 0)], vec![7.0f32.to_bits(); 4]);
}

#[test]
fn per_vertex_p1lv_f16_word0_and_word1_and_refusals() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let half0_off = ParamWidths::with_half_rows([0]);
    let half0_on = half0_off.clone().with_raw_barycentrics(true);

    for (word, expected_hex, dump_name) in [
        (0u32, 0x4500u32, "fs_per_vertex_p1lv_f16_w0"),
        (1u32, 0x4700u32, "fs_per_vertex_p1lv_f16_w1"),
    ] {
        let mut words = vec![
            vop1(0x01, 7, 255),
            0x4200_3C00, // v7 = { lo: 1.0h (0x3C00), hi: 3.0h (0x4200) }
        ];
        words.extend_from_slice(&pv_p1lv(4, 0, 0, word, 0, 7));
        words.extend_from_slice(&pv_p2h(4, 0, 0, word, 1, 4, false));
        words.extend_from_slice(&exp_inst(0, 0xF, [4, 4, 4, 4], true, true));
        words.push(S_ENDPGM);
        let prog = build(&words, false);
        let io_persp = bary_io(
            &prog,
            &[
                (0, Barycentric::PerspectiveCenter, 0),
                (1, Barycentric::PerspectiveCenter, 1),
            ],
        );
        assert_eq!(
            emit_refusal(&prog, &io_persp, &root, &half0_off),
            "interp p1lv"
        );
        let io_lin = bary_io(
            &prog,
            &[
                (0, Barycentric::LinearCenter, 0),
                (1, Barycentric::LinearCenter, 1),
            ],
        );
        assert_eq!(
            emit_refusal(&prog, &io_lin, &root, &half0_on),
            "interp p1lv"
        );
        let module = emit_fragment_root_with(&prog, &io_persp, &root, &[], &half0_on)
            .expect("p1lv lowered via PerVertexKHR");
        dump_module(dump_name, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        let row = |v: f32| {
            let mut arr = [99.0f32.to_bits(), 99.0f32.to_bits(), 0, 0];
            arr[word as usize] = v.to_bits();
            (30, 0, arr)
        };
        let out = eval_spirv_stage(
            &module.words,
            &[],
            &mut mem,
            &[bary_in(0.5, 0.25), row(2.0), row(6.0), row(10.0)],
        );
        // word0: (6-2)*0.5 + 1.0 + (10-2)*0.25 = 5.0 (0x4500)
        // word1: (6-2)*0.5 + 3.0 + (10-2)*0.25 = 7.0 (0x4700)
        assert_eq!(out[&(30, 0)][0] & 0xFFFF, expected_hex);
    }
}

#[test]
fn per_vertex_selectively_promotes_only_unpaired_location() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vintrp(0, 5, 1, 0, 0), // unpaired p1 on attr1.x
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [4, 5, 4, 5], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let module =
        emit_fragment_root_with(&prog, &io, &root, &[], &raw_on).expect("selective promotion");
    dump_module("fs_per_vertex_selective_promotion", &module.words);
    assert_eq!(
        per_vertex_locations(&module.words),
        [1].into_iter().collect()
    );
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &module.words,
        &[],
        &mut mem,
        &[
            bary_in(0.5, 0.25),
            (30, 0, [0.75f32.to_bits(), 0, 0, 0]),
            (30, 1, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(
        out[&(30, 0)],
        vec![
            0.75f32.to_bits(),
            3.0f32.to_bits(),
            0.75f32.to_bits(),
            3.0f32.to_bits()
        ]
    );
}

#[test]
fn per_vertex_dpp_helper_checks_p2_old_dst_exactness() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        vintrp(0, 4, 0, 0, 0),        // runs under HelperOff entry EXEC
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
        vintrp(1, 4, 0, 0, 1),        // PerVertexKHR p2 in WqmWide reading HelperOff v4
        0x7E0A_02FA,                  // v_mov_b32_dpp v5, v4 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 4),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [5, 5, 5, 5], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    assert_eq!(emit_refusal(&prog, &io, &root, &raw_on), "dpp helper lane");
}

#[test]
fn per_vertex_demo_shaders_match_interpreter() {
    let widths = ParamWidths::with_half_rows([1]).with_raw_barycentrics(true);
    let empty_root = RootBlock::layout(&[], false).expect("empty");

    // Word-for-word mirror of `compile_per_vertex_vertex` in `gfxstage/barycentric.rs`.
    let mut vs_words = vec![
        vop1(0x01, 10, 128), // v10 = 0.0
        vop1(0x01, 11, 242), // v11 = 1.0
    ];
    vs_words.extend_from_slice(&exp_inst(32, 0xF, [2, 3, 4, 5], false, false));
    vs_words.extend_from_slice(&[0xF800_0400 | (33 << 4) | 0xF, 6]);
    vs_words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 10, 11], true, false));
    vs_words.push(S_ENDPGM);
    let vs_prog = build(&vs_words, false);
    let vs_io = Io {
        inputs: [
            (0, 0, 0),
            (1, 0, 1),
            (2, 1, 0),
            (3, 1, 1),
            (4, 1, 2),
            (5, 1, 3),
            (6, 2, 0),
        ]
        .into_iter()
        .map(|(r, row, channel)| {
            (
                input_of(&vs_prog, Reg::V(r)),
                Input::Attribute { row, channel },
            )
        })
        .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let vs_mod = emit_vertex_root_with(
        &vs_prog,
        &vs_io,
        &empty_root,
        &[],
        VertexOptions::default(),
        &widths,
    )
    .expect("per_vertex demo vertex shader");
    dump_module("vs_gfxstage_barycentric_per_vertex", &vs_mod.words);
    let mut vs_mem = std::collections::BTreeMap::new();
    let vs_out = eval_spirv_stage(
        &vs_mod.words,
        &[],
        &mut vs_mem,
        &[
            (30, 0, [(-0.5f32).to_bits(), 0.25f32.to_bits(), 0, 0]),
            (30, 1, [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0]),
            (30, 2, [0x3F80_4500, 0, 0, 0]), // low 16 bits = 5.0h (normal f32 carrier)
        ],
    );
    assert_eq!(vs_out[&(30, 0)][0..2], [1.0f32.to_bits(), 2.0f32.to_bits()]);
    assert_eq!(vs_out[&(30, 1)][0], 5.0f32.to_bits());

    // Word-for-word mirror of `per_vertex_fragment_program_and_io` in `gfxstage/barycentric.rs`.
    let mut fs_words = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(0, 3, 0, 1, 0),
        vop2(0x03, 3, 255, 3),
        0x3E80_0000,
        vintrp(1, 3, 0, 1, 1),
        vop1(0x01, 7, 255),
        0x3800_3800,
    ];
    fs_words.extend_from_slice(&pv_p1lv(4, 1, 0, 0, 0, 7));
    fs_words.extend_from_slice(&pv_p2h(4, 1, 0, 0, 1, 4, false));
    fs_words.push(vop1(0x0B, 4, 256 + 4));
    fs_words.push(vop1(0x01, 5, 242));
    fs_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 5], true, true));
    fs_words.push(S_ENDPGM);
    let fs_prog = build(&fs_words, false);
    let fs_io = bary_io(
        &fs_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    assert!(matches!(
        emit_fragment_root(&fs_prog, &fs_io, &empty_root, &[]),
        Err(ShaderError::Unsupported {
            what: "unpaired interp p1" | "interp p1lv" | "raw barycentric read",
            ..
        })
    ));
    let fs_mod = emit_fragment_root_with(&fs_prog, &fs_io, &empty_root, &[], &widths)
        .expect("per_vertex demo fragment shader");
    dump_module("fs_gfxstage_barycentric_per_vertex", &fs_mod.words);
    let mut fs_mem = std::collections::BTreeMap::new();
    let fs_out = eval_spirv_stage(
        &fs_mod.words,
        &[],
        &mut fs_mem,
        &[
            bary_in(0.25, 0.25),
            (30, 0, [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0]),
            (30, 0, [5.0f32.to_bits(), 6.0f32.to_bits(), 0, 0]),
            (30, 0, [9.0f32.to_bits(), 10.0f32.to_bits(), 0, 0]),
            (30, 1, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    // R = 1 + 4*0.25 = 2.0, G = 2 + 4*0.25 + 0.25 + 8*0.25 = 5.25, B = 4*0.25 + 0.5 + 8*0.25 = 3.5, A = 1.0
    assert_eq!(
        fs_out[&(30, 0)],
        vec![
            2.0f32.to_bits(),
            5.25f32.to_bits(),
            3.5f32.to_bits(),
            1.0f32.to_bits(),
        ]
    );
}

#[test]
fn tail1_demo_shaders_match_interpreter() {
    let empty_root = RootBlock::layout(&[], false).expect("empty");
    let widths_half1 = ParamWidths::with_half_rows([1]);
    let widths_raw = widths_half1.clone().with_raw_barycentrics(true);

    // 1. Word-for-word mirror of `copied_barycentric_fragment_program_and_io` in `gfxstage/barycentric.rs`.
    let mut copy_words = vec![
        vop1(0x01, 8, 256 + 0), // v_mov_b32 v8, v0
        vop1(0x01, 9, 256 + 1), // v_mov_b32 v9, v1
        vintrp(0, 2, 0, 0, 8),  // v_interp_p1_f32 v2, v8, attr0.x
        vintrp(1, 2, 0, 0, 9),  // v_interp_p2_f32 v2, v9, attr0.x
        vintrp(0, 3, 0, 1, 8),  // v_interp_p1_f32 v3, v8, attr0.y
        vintrp(1, 3, 0, 1, 9),  // v_interp_p2_f32 v3, v9, attr0.y
        vop1(0x01, 4, 128),     // v4 = 0.0
        vop1(0x01, 5, 242),     // v5 = 1.0
    ];
    copy_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 5], true, true));
    copy_words.push(S_ENDPGM);
    let copy_prog = build(&copy_words, false);
    let copy_io = bary_io(
        &copy_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let copy_mod = emit_fragment_root(&copy_prog, &copy_io, &empty_root, &[])
        .expect("copied barycentrics lower without raw_barycentrics");
    assert!(
        !has_barycentric_header(&copy_mod.words),
        "copied entry barycentrics must emit ZERO FragmentBarycentricKHR capability"
    );
    dump_module("fs_gfxstage_barycentric_copy", &copy_mod.words);
    let mut copy_mem = std::collections::BTreeMap::new();
    let copy_out = eval_spirv_stage(
        &copy_mod.words,
        &[],
        &mut copy_mem,
        &[(30, 0, [2.5f32.to_bits(), (-1.25f32).to_bits(), 0, 0])],
    );
    assert_eq!(
        copy_out[&(30, 0)],
        vec![2.5f32.to_bits(), (-1.25f32).to_bits(), 0, 1.0f32.to_bits()]
    );

    // 2. Word-for-word mirror of `custom_weights_fragment_program_and_io` in `gfxstage/barycentric.rs`.
    let mut custom_words = vec![
        vop2(0x08, 8, 240, 0), // v_mul_f32 v8, 0.5, v0
        vop2(0x03, 8, 255, 8), // v_add_f32 v8, 0.125, v8
        0x3E00_0000,
        vop2(0x08, 9, 240, 1), // v_mul_f32 v9, 0.5, v1
        vop2(0x03, 9, 255, 9), // v_add_f32 v9, 0.25, v9
        0x3E80_0000,
        vintrp(0, 2, 0, 0, 8), // R: p1(attr0.x) with I'
        vintrp(1, 2, 0, 0, 9), // R: p2(attr0.x) with J'
        vintrp(0, 3, 0, 1, 1), // G: p1(attr0.y) with J
        vintrp(1, 3, 0, 1, 0), // G: p2(attr0.y) with I
    ];
    custom_words.extend_from_slice(&[
        0xD742_0004,
        1 | ((256 + 8) << 9),
        0xD75A_0004,
        1 | ((256 + 9) << 9) | ((256 + 4) << 18),
    ]);
    custom_words.push(vop1(0x0B, 4, 256 + 4)); // B: v_cvt_f32_f16
    custom_words.push(vop1(0x01, 5, 242)); // A: 1.0
    custom_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 4, 5], true, true));
    custom_words.push(S_ENDPGM);
    let custom_prog = build(&custom_words, false);
    let custom_io = bary_io(
        &custom_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    assert_eq!(
        emit_refusal(&custom_prog, &custom_io, &empty_root, &widths_half1),
        "interp p1 barycentric"
    );
    let custom_mod =
        emit_fragment_root_with(&custom_prog, &custom_io, &empty_root, &[], &widths_raw)
            .expect("custom PerVertexKHR weights lower with raw_barycentrics");
    dump_module("fs_gfxstage_barycentric_custom", &custom_mod.words);
    let mut custom_mem = std::collections::BTreeMap::new();
    let custom_out = eval_spirv_stage(
        &custom_mod.words,
        &[],
        &mut custom_mem,
        &[
            bary_in(0.25, 0.5),
            (30, 0, [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0]),
            (30, 0, [5.0f32.to_bits(), 6.0f32.to_bits(), 0, 0]),
            (30, 0, [9.0f32.to_bits(), 10.0f32.to_bits(), 0, 0]),
            (30, 1, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 1, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    // i=0.25, j=0.5 -> I' = 0.25, J' = 0.5
    // R = 1 + 4*0.25 + 8*0.5 = 6.0, G = 2 + 4*0.5 + 8*0.25 = 6.0, B = 6.0, A = 1.0
    assert_eq!(
        custom_out[&(30, 0)],
        vec![
            6.0f32.to_bits(),
            6.0f32.to_bits(),
            6.0f32.to_bits(),
            1.0f32.to_bits()
        ]
    );
}

#[test]
fn transparent_barycentric_copies_preserve_capability_and_refusals() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];
    let empty_root = RootBlock::layout(&[], false).expect("empty");

    // 1. Phi + homogeneous v_cndmask_b32 of entry I/J with `raw_barycentrics == false`
    //    -> emits cleanly with ZERO FragmentBarycentricKHR capability!
    let mut phi_cnd_words = vec![
        0xBF06_8000,               // 0: s_cmp_eq_u32 s0, 0
        0xBF85_0002,               // 1: s_cbranch_scc1 +2 -> 4
        vop1(0x01, 4, 256 + 0),    // 2: v_mov_b32 v4, v0
        0xBF82_0001,               // 3: s_branch +1 -> 5
        vop1(0x01, 4, 256 + 0),    // 4: v_mov_b32 v4, v0
        vop1(0x01, 5, 256 + 0),    // 5: v_mov_b32 v5, v0
        vopc(0x01, 240, 2),        // 6: v_cmp_lt_f32 vcc, 0.5, v2 (Position.x)
        vop2(0x01, 6, 256 + 4, 5), // 7: v_cndmask_b32 v6, v4, v5, vcc
        vintrp(0, 3, 0, 0, 6),     // 8: v_interp_p1_f32 v3, v6, attr0.x
        vintrp(1, 3, 0, 0, 1),     // 9: v_interp_p2_f32 v3, v1, attr0.x
    ];
    phi_cnd_words.extend_from_slice(&exp_inst(0, 0xF, [3, 3, 3, 3], true, true));
    phi_cnd_words.push(S_ENDPGM);
    let phi_cnd_prog = build(&phi_cnd_words, false);
    let mut phi_cnd_io = bary_io(
        &phi_cnd_prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    phi_cnd_io
        .inputs
        .push((input_of(&phi_cnd_prog, Reg::V(2)), Input::Position(0)));
    let phi_cnd_mod = emit_fragment_root(&phi_cnd_prog, &phi_cnd_io, &root, &bindings)
        .expect("Phi + homogeneous v_cndmask_b32 barycentric copy lowers without capability");
    assert!(
        !has_barycentric_header(&phi_cnd_mod.words),
        "Phi + v_cndmask_b32 barycentric copy must not emit FragmentBarycentricKHR"
    );
    dump_module("fs_bary_copy_phi_cndmask", &phi_cnd_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    assert_eq!(
        eval_spirv_stage(
            &phi_cnd_mod.words,
            &[0],
            &mut mem,
            &[
                (30, 0, [7.5f32.to_bits(), 0, 0, 0]),
                (11, 15, [1.0f32.to_bits(), 0, 0, 0])
            ],
        )[&(30, 0)],
        vec![7.5f32.to_bits(); 4]
    );

    // 2. Copied entry barycentric feeding a non-interp ALU consumer when `raw_barycentrics == false`
    //    must STILL refuse `"raw barycentric read"`.
    let mut alu_words = vec![
        vop1(0x01, 4, 256 + 0), // v_mov_b32 v4, v0
        vop2(0x03, 5, 242, 4),  // v_add_f32 v5, 1.0, v4
    ];
    alu_words.extend_from_slice(&exp_inst(0, 0xF, [5, 5, 5, 5], true, true));
    alu_words.push(S_ENDPGM);
    let alu_prog = build(&alu_words, false);
    let alu_io = bary_io(&alu_prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    assert_eq!(
        emit_refusal(&alu_prog, &alu_io, &empty_root, &ParamWidths::default()),
        "raw barycentric read"
    );

    // 3. Copied entry barycentric feeding unpaired `v_interp_p1_f32` with `raw_barycentrics == true`
    //    loads `BaryCoordKHR.y` and evaluates `P0 + i * (P1 - P0)`.
    let mut copy_pv_words = vec![vop1(0x01, 4, 256 + 0), vintrp(0, 2, 0, 0, 4)];
    copy_pv_words.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    copy_pv_words.push(S_ENDPGM);
    let copy_pv_prog = build(&copy_pv_words, false);
    let copy_pv_io = bary_io(&copy_pv_prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let copy_pv_mod =
        emit_fragment_root_with(&copy_pv_prog, &copy_pv_io, &empty_root, &[], &raw_on)
            .expect("copied barycentric into promoted PerVertexKHR loads BaryCoordKHR");
    assert!(has_barycentric_header(&copy_pv_mod.words));
    let mut pv_mem = std::collections::BTreeMap::new();
    let pv_out = eval_spirv_stage(
        &copy_pv_mod.words,
        &[],
        &mut pv_mem,
        &[
            bary_in(0.25, 0.5),
            (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
            (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
        ],
    );
    assert_eq!(pv_out[&(30, 0)], vec![2.0f32.to_bits(); 4]);
}

#[test]
fn per_vertex_vop3_literal_weights_split_rows_and_refusals() {
    let empty_root = RootBlock::layout(&[], false).expect("empty");
    let widths_half0 = ParamWidths::with_half_rows([0]);
    let widths_raw0 = widths_half0.clone().with_raw_barycentrics(true);

    // 1. VOP3 inline/literal `f.ij` on `v_interp_p1ll_f16` (0.5) and `v_interp_p2_f16` (0.25 literal),
    //    plus `v_interp_p1lv_f16` with inline/literal operands.
    let mut lit_words = vec![
        0xD742_0004,
        0 | (240 << 9), // v_interp_p1ll_f16 v4, 0.5, attr0.x
        0xD75A_0004,
        0 | (255 << 9) | ((256 + 4) << 18), // v_interp_p2_f16 v4, 0.25, attr0.x, v4
        0x3E80_0000,
        vop1(0x0B, 5, 256 + 4), // v_cvt_f32_f16 v5, v4
        0xD743_0006,
        (0 | (1 << 8)) | (240 << 9) | (255 << 18), // v_interp_p1lv_f16 v6, 0.5, attr0.x.hi, 0x3C00 (1.0h)
        0x3C00_3C00,
        0xD75A_0006,
        (0 | (1 << 8)) | (255 << 9) | ((256 + 6) << 18), // v_interp_p2_f16 v6, 0.25, attr0.x.hi, v6
        0x3E80_0000,
        vop1(0x0B, 7, 256 + 6), // v_cvt_f32_f16 v7, v6
    ];
    lit_words.extend_from_slice(&exp_inst(0, 0xF, [5, 7, 5, 7], true, true));
    lit_words.push(S_ENDPGM);
    let lit_prog = build(&lit_words, false);
    let lit_io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    assert_eq!(
        emit_refusal(&lit_prog, &lit_io, &empty_root, &widths_half0),
        "interp p1 barycentric"
    );
    let lit_mod = emit_fragment_root_with(&lit_prog, &lit_io, &empty_root, &[], &widths_raw0)
        .expect("VOP3 inline/literal f.ij weights lower via PerVertexKHR");
    dump_module("fs_per_vertex_vop3_literal_ij", &lit_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(
        &lit_mod.words,
        &[],
        &mut mem,
        &[
            (30, 0, [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0]),
            (30, 0, [5.0f32.to_bits(), 6.0f32.to_bits(), 0, 0]),
            (30, 0, [9.0f32.to_bits(), 10.0f32.to_bits(), 0, 0]),
        ],
    );
    // ch0: 1 + 0.5*4 + 0.25*8 = 5.0
    // ch1 (p1lv src2=1.0h): 1 + 0.5*(6-2) + 0.25*(10-2) = 5.0
    assert_eq!(
        out[&(30, 0)],
        vec![
            5.0f32.to_bits(),
            5.0f32.to_bits(),
            5.0f32.to_bits(),
            5.0f32.to_bits()
        ]
    );

    // 2. Non-PerspectiveCenter (LinearCenter) copied via v_mov_b32 into promoted PerVertexKHR
    //    must stay refused ("conflicting interpolation mode" or "raw barycentric read").
    let mut lin_words = vec![
        vop1(0x01, 4, 256 + 0), // v_mov_b32 v4, v0 (LinearCenter I)
        vintrp(0, 2, 0, 0, 4),  // v_interp_p1_f32 v2, v4, attr0.x
        vintrp(1, 2, 0, 0, 6),  // v_interp_p2_f32 v2, v6, attr0.x (paired LinearCenter J)
        vop2(0x03, 5, 240, 1),  // v_add_f32 v5, 0.5, v1 (custom weight from PerspectiveCenter)
        vintrp(0, 3, 0, 1, 5),  // v_interp_p1_f32 v3, v5, attr0.y -> promotes Loc 0
    ];
    lin_words.extend_from_slice(&exp_inst(0, 0xF, [2, 3, 2, 3], true, true));
    lin_words.push(S_ENDPGM);
    let lin_prog = build(&lin_words, false);
    let lin_io = bary_io(
        &lin_prog,
        &[
            (0, Barycentric::LinearCenter, 0),
            (6, Barycentric::LinearCenter, 1),
            (1, Barycentric::PerspectiveCenter, 0),
        ],
    );
    let lin_err = emit_refusal(
        &lin_prog,
        &lin_io,
        &empty_root,
        &ParamWidths::default().with_raw_barycentrics(true),
    );
    assert!(
        matches!(
            lin_err,
            "conflicting interpolation mode" | "raw barycentric read"
        ),
        "unexpected non-PerspectiveCenter promotion result: {lin_err}"
    );

    // 3. Undeclared VGPR input used as barycentric weight stays refused even with raw_barycentrics.
    let mut undef_words = vec![vintrp(0, 2, 0, 0, 7)];
    undef_words.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], true, true));
    undef_words.push(S_ENDPGM);
    let undef_prog = build(&undef_words, false);
    assert_eq!(
        emit_refusal(
            &undef_prog,
            &lit_io,
            &empty_root,
            &ParamWidths::default().with_raw_barycentrics(true)
        ),
        "interp p1 barycentric"
    );
}

#[test]
fn per_vertex_p1lv_invalidates_when_src2_promoted_p2_is_bad() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let widths = ParamWidths::with_half_rows([0]).with_raw_barycentrics(true);
    let mut words = vec![
        vintrp(0, 4, 1, 0, 0),        // HelperOff p1 on attr1.x -> v4
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo -> WqmWide
        vintrp(1, 4, 1, 0, 1),        // promoted p2_f32 under WqmWide -> bad
    ];
    words.extend_from_slice(&pv_p1lv(5, 0, 0, 0, 0, 4)); // WqmWide p1lv reading bad v4
    words.extend_from_slice(&pv_p2h(5, 0, 0, 0, 1, 5, false));
    words.extend_from_slice(&[
        0x7E0C_02FA, // v_mov_b32_dpp v6, v5 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 5),
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [6, 6, 6, 6], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    assert_eq!(emit_refusal(&prog, &io, &root, &widths), "dpp helper lane");
}

#[test]
fn per_vertex_non_exact_promoted_p2_refuses_masked_implicit_sample() {
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let build_shader = |p1_before_wqm: bool| {
        let mut words = vec![sop1(0x04, 12, EXEC_LO)]; // s_mov_b64 s[12:13], exec
        if p1_before_wqm {
            words.push(vintrp(0, 4, 0, 0, 0)); // HelperOff p1 on attr0.x -> v4
        }
        words.push(sop1(0x0A, EXEC_LO, EXEC_LO)); // s_wqm_b64 exec, exec
        if !p1_before_wqm {
            words.push(vintrp(0, 4, 0, 0, 0)); // WqmWide p1 on attr0.x -> v4
        }
        words.extend_from_slice(&[
            vintrp(1, 4, 0, 0, 1), // promoted p2_f32 v4
            vintrp(0, 5, 0, 1, 0), // WqmWide p1 v5
            vintrp(1, 5, 0, 1, 1), // promoted p2_f32 v5
            0x87FE_0C7E,           // s_and_b64 exec, exec, s[12:13]
            vopc(0x14, 240, 5),    // v_cmpx_gt_f32 0.5, v5 (narrows EXEC)
            0xF080_0F08,           // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
            0x0040_0604,
            sop1(0x04, EXEC_LO, 12), // restore EXEC
        ]);
        words.extend_from_slice(&exp_inst(0, 0xF, [6, 7, 8, 9], true, true));
        words.push(S_ENDPGM);
        let prog = build(&words, false);
        let io = bary_io(
            &prog,
            &[
                (0, Barycentric::PerspectiveCenter, 0),
                (1, Barycentric::PerspectiveCenter, 1),
            ],
        );
        emit_fragment_root_with(&prog, &io, &root, &bindings, &raw_on)
    };

    assert_eq!(
        match build_shader(true) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected masked image sample helper lane, got {other:?}"),
        },
        "masked image sample helper lane"
    );
    let ok_mod = build_shader(false).expect("WQM-wide promoted p1+p2 coords pass masked sample");
    dump_module("fs_per_vertex_wqm_masked_sample", &ok_mod.words);
}

#[test]
fn per_vertex_wqm_promoted_p1_feeds_dpp_fi1() {
    let root = RootBlock::layout(&[], false).expect("empty");
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vintrp(0, 4, 0, 0, 0),        // WQM promoted v_interp_p1_f32 v4, v0, attr0.x
        0x7E0A_02FA,                  // v_mov_b32_dpp v5, v4 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 4),
        sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [5, 5, 5, 5], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(&prog, &[(0, Barycentric::PerspectiveCenter, 0)]);
    let module = emit_fragment_root_with(&prog, &io, &root, &[], &raw_on)
        .expect("WQM promoted p1 feeds fi=1 DPP cleanly");
    dump_module("fs_per_vertex_wqm_p1_dpp_fi1", &module.words);

    let pv_attrs = [
        (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
    ];
    let lane_inputs = [0.25f32, 0.5f32, 0.75f32, 0.0f32]
        .into_iter()
        .map(|i| {
            let mut v = vec![bary_in(i, 0.25)];
            v.extend_from_slice(&pv_attrs);
            v
        })
        .collect::<Vec<_>>();
    let mut mem = std::collections::BTreeMap::new();
    let mut images = WaveImages::default();
    let out = eval_spirv_stage_wave_images(&module.words, &[], &mut mem, &lane_inputs, &mut images);
    // Lane 0 reads lane 1's p1 value: 1.0 + (5.0 - 1.0) * 0.5 = 3.0.
    assert_eq!(out[&(30, 0)], vec![3.0f32.to_bits(); 4]);
}

#[test]
fn per_vertex_wqm_promoted_p1_alu_phi_p2_feeds_dpp_fi1() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = vec![(0, SgprBinding::Constant { field: 0, dword: 0 })];
    let raw_on = ParamWidths::default().with_raw_barycentrics(true);
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec -> WqmWide
        0xBF06_8000,                  // s_cmp_eq_u32 s0, 0
        0xBF85_0003,                  // s_cbranch_scc1 +3
        vintrp(0, 4, 0, 0, 0),        // promoted v_interp_p1_f32 v4, v0, attr0.x
        vop2(0x03, 4, 240, 4),        // v_add_f32 v4, 0.5, v4 (intervening ALU)
        0xBF82_0001,                  // s_branch +1
        vop1(0x01, 4, 242),           // v_mov_b32 v4, 1.0
        vintrp(1, 4, 0, 0, 1),        // promoted v_interp_p2_f32 v4, v1, attr0.x over Phi
        0x7E0A_02FA,                  // v_mov_b32_dpp v5, v4 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 4),
        sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, [5, 5, 5, 5], true, true));
    words.push(S_ENDPGM);
    let prog = build(&words, false);
    let io = bary_io(
        &prog,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let module = emit_fragment_root_with(&prog, &io, &root, &bindings, &raw_on)
        .expect("WQM promoted p1 -> ALU -> Phi -> p2 -> fi=1 DPP emits cleanly");
    dump_module("fs_per_vertex_wqm_p1_alu_phi_p2_dpp", &module.words);

    let pv_attrs = [
        (30, 0, [1.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [5.0f32.to_bits(), 0, 0, 0]),
        (30, 0, [9.0f32.to_bits(), 0, 0, 0]),
    ];
    let lane_inputs = [0.25f32, 0.5f32, 0.75f32, 0.0f32]
        .into_iter()
        .map(|i| {
            let mut v = vec![bary_in(i, 0.25)];
            v.extend_from_slice(&pv_attrs);
            v
        })
        .collect::<Vec<_>>();
    // s0 = 1 -> arm A: (1 + 4*0.5 + 0.5) + 8*0.25 = 5.5 on lane 1 -> read by lane 0.
    let mut mem = std::collections::BTreeMap::new();
    let mut images = WaveImages::default();
    let out =
        eval_spirv_stage_wave_images(&module.words, &[1], &mut mem, &lane_inputs, &mut images);
    assert_eq!(out[&(30, 0)], vec![5.5f32.to_bits(); 4]);
    // s0 = 0 -> arm B: 1.0 + 8*0.25 = 3.0 on lane 1 -> read by lane 0.
    let mut mem0 = std::collections::BTreeMap::new();
    let mut images0 = WaveImages::default();
    let out0 =
        eval_spirv_stage_wave_images(&module.words, &[0], &mut mem0, &lane_inputs, &mut images0);
    assert_eq!(out0[&(30, 0)], vec![3.0f32.to_bits(); 4]);
}

#[test]
fn promoted_p2_f16_aliased_unfaithful_src2_is_refused() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::with_half_rows([0]).with_raw_barycentrics(true);

    // 1. Promoted `v_interp_p2_f16 v4, v1, attr0.x, v4` where `src2` (`v4`)
    //    is unfaithful (`v_mbcnt`) AND aliases `dst` (`v4`): must REFUSE!
    let mut bad_words = vec![
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        0xD765_0004, // v_mbcnt_lo_u32_b32 v4, -1, 0 (unfaithful!)
        0x0001_00C1,
    ];
    bad_words.extend(pv_p2h(4, 0, 0, 0, 1, 4, false)); // src2 == v4 (unfaithful!)
    bad_words.extend([
        vop1(0x0B, 5, 256 + 4), // v_cvt_f32_f16 v5, v4.lo
        0x7E0A_02FA,            // v_mov_b32_dpp v5, v5 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 5),
        sop1(0x04, EXEC_LO, 12),
    ]);
    bad_words.extend_from_slice(&exp_inst(0, 0xF, [5, 5, 5, 5], true, true));
    bad_words.push(S_ENDPGM);
    let bad_prog = build(&bad_words, false);
    let bad_io = bary_io(&bad_prog, &[(1, Barycentric::PerspectiveCenter, 1)]);
    assert_eq!(
        match emit_fragment_root_with(&bad_prog, &bad_io, &root, &[], &widths) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected dpp helper lane refusal, got {other:?}"),
        },
        "dpp helper lane"
    );

    // 2. Promoted `v_interp_p2_f16 v4, v1, attr0.x, v4` with faithful aliased
    //    `src2` (`1.0f32` under WQM, whose upper half is also kept faithful) -> ACCEPTED!
    let mut ok_words = vec![
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vop1(0x01, 4, 242), // v4 = 1.0f32 (faithful src2 & kept HI half!)
    ];
    ok_words.extend(pv_p2h(4, 0, 0, 0, 1, 4, false));
    ok_words.extend([
        0x7E0A_02FA, // v_mov_b32_dpp v5, v4 quad_perm:[1,1,1,1] fi:1 (requires FULL)
        dpp16_ext(0x55, 0xF, 0xF, false, true, 4),
        sop1(0x04, EXEC_LO, 12),
    ]);
    ok_words.extend_from_slice(&exp_inst(0, 0xF, [5, 5, 5, 5], true, true));
    ok_words.push(S_ENDPGM);
    let ok_prog = build(&ok_words, false);
    let ok_io = bary_io(&ok_prog, &[(1, Barycentric::PerspectiveCenter, 1)]);
    emit_fragment_root_with(&ok_prog, &ok_io, &root, &[], &widths)
        .expect("promoted v_interp_p2_f16 with faithful aliased src2 accepts");
}

#[test]
fn per_vertex_khr_p1_to_fresh_vgpr_p2_packs_and_reads_single_half() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::with_half_rows([0])
        .with_raw_barycentrics(true)
        .with_hardware_vgprs(4);

    // Unpaired PerVertexKHR p1 -> p2 packing into fresh v5.lo + v5.hi (no prior v_mov),
    // plus single-half p2 into fresh v6.lo read via v_cvt_f32_f16 -> ACCEPTED & exact!
    let mut words = Vec::new();
    words.extend(super::half_interp::p1ll(4, 0, 0, 0, 0)); // v4 = p1(attr0.x.lo)
    words.extend(super::half_interp::p1ll(7, 0, 0, 1, 0)); // v7 = p1(attr0.x.hi)
    words.push(vop2(0x03, 4, 128, 4)); // v_add_f32 v4, 0.0, v4 -> promote InLoc(0) to PerVertexKHR
    words.extend(pv_p2h(5, 0, 0, 0, 1, 4, false)); // v5.lo = p2 (fresh!)
    words.extend(pv_p2h(5, 0, 0, 1, 1, 7, true)); // v5.hi = p2
    words.extend(pv_p2h(6, 0, 0, 0, 1, 4, false)); // v6.lo = p2 (v6.hi never written!)
    words.push(vop1(0x0B, 8, 256 + 6)); // v_cvt_f32_f16 v8, v6.lo
    words.extend_from_slice(&exp_inst(0, 0xF, [5, 8, 5, 5], false, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = bary_io(
        &program,
        &[
            (0, Barycentric::PerspectiveCenter, 0),
            (1, Barycentric::PerspectiveCenter, 1),
        ],
    );
    let module = emit_fragment_root_with(&program, &io, &root, &[], &widths)
        .expect("PerVertexKHR p2 into fresh VGPRs accepts");
    dump_module("per_vertex_p2_fresh_vgpr_ok", &module.words);

    // P0=(1.0, 2.0), P1=(3.0, 4.0), P2=(5.0, 6.0) as widened f32 half-row components
    // At i=0.25, j=0.5: lo = 1 + 0.25*2 + 0.5*4 = 3.5h (0x4300), hi = 2 + 0.25*2 + 0.5*4 = 4.5h (0x4480).
    let pv_attrs = [
        (30, 0, [1.0f32.to_bits(), 2.0f32.to_bits(), 0, 0]),
        (30, 0, [3.0f32.to_bits(), 4.0f32.to_bits(), 0, 0]),
        (30, 0, [5.0f32.to_bits(), 6.0f32.to_bits(), 0, 0]),
    ];
    let mut inputs = vec![bary_in(0.25, 0.5)];
    inputs.extend_from_slice(&pv_attrs);
    let mut mem = std::collections::BTreeMap::new();
    let mut images = WaveImages::default();
    let out = eval_spirv_stage_wave_images(&module.words, &[], &mut mem, &[inputs], &mut images);
    assert_eq!(out[&(30, 0)][0], 0x4480_4300);
    assert_eq!(out[&(30, 0)][1], 3.5f32.to_bits());

    // Promoted aliased src2 == dst (`v_interp_p2_f16 v2, v1, attr0.x, v2` where
    // v2 < hardware_vgprs(4) is undefined!): src2 reads all 32 bits as f32 addend,
    // even if v2.hi is later overwritten -> must STILL refuse!
    let mut bad_words = Vec::new();
    bad_words.extend(pv_p2h(2, 0, 0, 0, 1, 2, false)); // src2 == v2 (undefined input!)
    bad_words.extend(pv_p2h(2, 0, 0, 1, 1, 4, true)); // overwrite v2.hi later (too late: src2 was read!)
    bad_words.extend_from_slice(&exp_inst(0, 0xF, [2, 2, 2, 2], false, true));
    bad_words.push(S_ENDPGM);
    let bad_prog = build(&bad_words, false);
    let bad_io = bary_io(&bad_prog, &[(1, Barycentric::PerspectiveCenter, 1)]);
    assert!(emit_fragment_root_with(&bad_prog, &bad_io, &root, &[], &widths).is_err());
}
