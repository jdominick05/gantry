//! Exact Fragment Entry-EXEC Mode (EFEM), WQM `quad_any` ballots, and
//! helper-lane simulation tests (issue #466, Slice 2).

use super::*;
use crate::io::{Barycentric, Input, Io};
use std::collections::BTreeMap;

const OUT: u64 = 0x1_0000_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E;
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C;
const S_MOV_B64_S14_EXEC: u32 = 0xBE8E_047E;
const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E;
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E;
const S_AND_B64_EXEC_EXEC_S12: u32 = 0x87FE_0C7E;
const QUAD_LANE_1: u32 = 0x055;
const OLD: f32 = 9.0;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn mov_dpp(vdst: u32) -> u32 {
    vop1(0x01, vdst, 0xFA)
}

const fn dpp_word(ctrl: u32, bound_ctrl: bool, fi: bool, src: u32) -> u32 {
    (0xFF << 24) | ((bound_ctrl as u32) << 19) | ((fi as u32) << 18) | (ctrl << 8) | src
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], compr: bool, done: bool) -> [u32; 2] {
    let w0 = 0xF800_0000
        | ((done as u32) << 11)
        | ((compr as u32) << 10)
        | ((target & 0x3F) << 4)
        | (en & 0xF);
    let w1 = (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0];
    [w0, w1]
}

const fn s_cbranch_execz(rel_dwords: i32) -> u32 {
    0xBF88_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_vccz(rel_dwords: i32) -> u32 {
    0xBF86_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn permlane16(vdst: u32, src0: u32, src1: u32, src2: u32, opsel: u32) -> [u32; 2] {
    [
        0xD400_0000 | (0x377 << 16) | ((opsel & 0xF) << 11) | (vdst & 0xFF),
        ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF),
    ]
}

fn bary_io(program: &Program) -> Io {
    let mut inputs = Vec::new();
    for (reg, index) in [(0, 0), (1, 1)] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((
                *value,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn has_decoration(words: &[u32], dec: u32, extra: Option<u32>) -> bool {
    instructions(words).iter().any(|(op, a)| {
        *op == OP_DECORATE && a.get(1) == Some(&dec) && extra.is_none_or(|e| a.get(2) == Some(&e))
    })
}

fn root_const_layout(dwords: u32) -> (RootBlock, Vec<(u8, SgprBinding)>) {
    let mut shapes = Vec::new();
    let mut bindings = Vec::new();
    if dwords > 0 {
        shapes.push(RootShape::Constants(dwords));
        for i in 0..dwords {
            bindings.push((i as u8, SgprBinding::Constant { field: 0, dword: i }));
        }
    }
    let root = RootBlock::layout(&shapes, false).expect("root layout");
    (root, bindings)
}

fn emit_frag(words: &[u32], root_dwords: u32) -> SpirvModule {
    let mut full = words.to_vec();
    if full.last().copied() != Some(S_ENDPGM) {
        full.push(S_ENDPGM);
    }
    let program = build(&full, false);
    let (root, bindings) = root_const_layout(root_dwords);
    emit_fragment_root(&program, &bary_io(&program), &root, &bindings).expect("emit fragment")
}

/// Mirror of `gfxstage/dppinactive.rs::lone_right_triangle_words()` (word-for-word).
fn demo_lone_right_triangle_words() -> Vec<u32> {
    let mut w = vec![
        vop1(0x01, 14, 0), // v_mov_b32 v14, s0 (entry EXEC -> undef/poisoned on helpers)
        vop1(0x01, 15, 1), // v_mov_b32 v15, s1
        0xDC30_8000,       // global_load_dword v16, v[14:15], off (entry EXEC guard)
        0x107D_000E,
        S_MOV_B64_S12_EXEC,    // save entry EXEC (HelperOff)
        S_WQM_B64_EXEC_EXEC,   // enter WqmWide
        S_MOV_B64_S14_EXEC,    // save WqmWide EXEC
        vintrp(0, 2, 0, 0, 0), // v2 = attr0.x
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0), // v3 = attr0.y
        vintrp(1, 3, 0, 1, 1),
        vop1(0x07, 4, 256 + 2), // v_cvt_u32_f32 v4, v2
        vop1(0x07, 5, 256 + 3), // v_cvt_u32_f32 v5, v3
        vop1(0x01, 6, 255),     // v6 = 111.0
        111.0f32.to_bits(),
        vop1(0x01, 7, 255), // v7 = OLD (9.0)
        OLD.to_bits(),
        vop2(0x1D, 12, 128 + 13, 4),  // v_xor_b32 v12, 13, v4
        vop2(0x1D, 13, 128 + 8, 5),   // v_xor_b32 v13, 8, v5
        vop2(0x1C, 12, 256 + 12, 13), // v_or_b32 v12, v12, v13
        vopc(0xD2, 128, 12),          // v_cmpx_eq_u32 0, v12 (ONLY helper lane 1 active!)
        s_cbranch_execz(3),           // quad_any must keep helper lane 1's branch alive
        S_MOV_B64_EXEC_S14,           // restore WqmWide inside taken block
        vop2(0x03, 6, 255, 2),        // v_add_f32 v6, 100.0, v2
        100.0f32.to_bits(),
        S_MOV_B64_EXEC_S12, // restore entry EXEC (HelperOff)
        mov_dpp(7),         // v_mov_b32_dpp v7, v6 quad_perm:[1,1,1,1] fi:1 bound_ctrl:0
        dpp_word(QUAD_LANE_1, false, true, 6),
    ];
    w.extend(exp_inst(0, 0xF, [7, 16, 2, 3], false, true));
    w
}

#[test]
fn helper_invocation_emitted_with_exec_and_omitted_without_exec() {
    // 1. With `uses_exec = true`: single BuiltIn HelperInvocation (23) + Volatile (21).
    let with_exec = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 2, 242),
        S_AND_B64_EXEC_EXEC_S12,
        exp_inst(0, 0xF, [2, 2, 2, 2], false, true)[0],
        exp_inst(0, 0xF, [2, 2, 2, 2], false, true)[1],
    ];
    let m_exec = emit_frag(&with_exec, 0);
    dump_module("efem_with_exec", &m_exec.words);
    let insts = instructions(&m_exec.words);
    let helper_decs: Vec<u32> = insts
        .iter()
        .filter(|(op, a)| *op == OP_DECORATE && a.len() >= 3 && a[1] == 11 && a[2] == 23)
        .map(|(_, a)| a[0])
        .collect();
    assert_eq!(
        helper_decs.len(),
        1,
        "exactly one HelperInvocation variable"
    );
    let helper_var = helper_decs[0];
    assert!(
        insts
            .iter()
            .any(|(op, a)| *op == OP_DECORATE && a == &[helper_var, 21]),
        "HelperInvocation must be Volatile"
    );
    assert!(
        insts
            .iter()
            .any(|(op, a)| *op == OP_LOAD && a.len() >= 4 && a[2] == helper_var && (a[3] & 1) != 0),
        "entry must Volatile-load HelperInvocation"
    );

    // 2. Straight-line Fragment shader without EXEC ops or fi=0 cross-lane: omits HelperInvocation
    //    and keeps direct unguarded global load.
    let no_exec = [
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x01, 4, 0),
        vop1(0x01, 5, 1),
        0xDC30_8000,
        0x067D_0004, // global_load_dword v6, v[4:5], off
        exp_inst(0, 0xF, [2, 6, 2, 2], false, true)[0],
        exp_inst(0, 0xF, [2, 6, 2, 2], false, true)[1],
    ];
    let m_plain = emit_frag(&no_exec, 2);
    dump_module("efem_straight_line_no_exec", &m_plain.words);
    assert!(
        !has_decoration(&m_plain.words, 11, Some(23)),
        "straight-line no-EXEC fragment must omit HelperInvocation"
    );
    let mut plain_mem = BTreeMap::from([(OUT, 77)]);
    let plain_out = eval_spirv_stage_wave_with(
        &m_plain.words,
        &[OUT as u32, (OUT >> 32) as u32],
        1,
        &mut plain_mem,
        &[(30, 0, [1.5f32.to_bits(), 0, 0, 0])],
        FragmentSimConfig::default(),
    );
    assert_eq!(plain_out[&(30, 0)][1], 77);

    // 3. `uses_exec = false` WITH `fi = 0` DPP activates EFEM (HelperInvocation + Volatile).
    let fi0_no_exec = [
        vop1(0x01, 2, 242),
        vop1(0x01, 3, 244),
        mov_dpp(3),
        dpp_word(QUAD_LANE_1, false, false, 2),
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
    ];
    let m_fi0 = emit_frag(&fi0_no_exec, 0);
    dump_module("efem_fi0_no_exec", &m_fi0.words);
    assert!(has_decoration(&m_fi0.words, 11, Some(23)));
    assert!(has_decoration(&m_fi0.words, 21, None));
}

#[test]
fn entry_exec_load_and_store_skip_poisoned_helper_addresses() {
    // Variant A: `uses_exec = true` with entry-EXEC global_load + global_store.
    // Variant B: `uses_exec = false` with `fi = 0` DPP (activating EFEM) + entry-EXEC load/store.
    // Helper lanes 1..3 keep OpUndef (`0xDEAD_BEEF`) in v[4:5] (unaligned!), which would panic
    // in `eval_spirv` if EFEM did not guard entry-EXEC memory accesses.
    let uses_exec_words = [
        vop1(0x01, 4, 0), // v_mov_b32 v4, s0 (covered lane 0 only!)
        vop1(0x01, 5, 1), // v_mov_b32 v5, s1
        0xDC30_8000,      // global_load_dword v6, v[4:5], off
        0x067D_0004,
        vop2(0x25, 6, 138, 6), // v_add_nc_u32 v6, 10, v6
        0xDC70_8004,           // global_store_dword v[4:5], v6, off offset:4
        0x007D_0604,
        S_MOV_B64_S12_EXEC, // touch EXEC so `uses_exec = true`
        S_WQM_B64_EXEC_EXEC,
        S_AND_B64_EXEC_EXEC_S12,
        exp_inst(0, 0xF, [6, 6, 6, 6], false, true)[0],
        exp_inst(0, 0xF, [6, 6, 6, 6], false, true)[1],
    ];
    let fi0_no_exec_words = [
        vop1(0x01, 4, 0),
        vop1(0x01, 5, 1),
        0xDC30_8000, // global_load_dword v6, v[4:5], off
        0x067D_0004,
        vop2(0x25, 6, 138, 6), // v_add_nc_u32 v6, 10, v6
        0xDC70_8004,           // global_store_dword v[4:5], v6, off offset:4
        0x007D_0604,
        mov_dpp(6),
        dpp_word(0x0E4, false, false, 6), // identity fi:0 DPP activates EFEM with uses_exec=false
        exp_inst(0, 0xF, [6, 6, 6, 6], false, true)[0],
        exp_inst(0, 0xF, [6, 6, 6, 6], false, true)[1],
    ];
    for (label, words) in [
        ("efem_mem_guard_uses_exec", uses_exec_words.as_slice()),
        ("efem_mem_guard_fi0_no_exec", fi0_no_exec_words.as_slice()),
    ] {
        let m = emit_frag(words, 2);
        dump_module(label, &m.words);
        for exclude in [false, true] {
            let mut mem = BTreeMap::new();
            mem.insert(OUT, 123);
            let out = eval_spirv_stage_wave_with(
                &m.words,
                &[OUT as u32, (OUT >> 32) as u32],
                4,
                &mut mem,
                &[],
                FragmentSimConfig {
                    helper_mask: 0b1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                mem.get(&(OUT + 4)).copied(),
                Some(133),
                "{label} exclude={exclude}"
            );
            assert_eq!(mem.len(), 2, "{label}: no spurious helper writes");
            assert_eq!(out[&(30, 0)], vec![133; 4], "{label} output");
        }
    }
}

#[test]
fn narrowed_s_wqm_on_dead_quad_does_not_wake_helpers() {
    // Covered lane 0 has attr0.x = 12.5 (`v4 = 12`), helper lane 1 has attr0.x = 0.5 (`v4 = 0`).
    // Under EFEM, `entry_exec = [true, false, false, false]`.
    // `v_cmpx_eq_u32 0, v4` discards covered lane 0 (and keeps helpers false -> dead quad!).
    // `s_wqm_b64 exec, exec` MUST NOT wake the dead quad from helper lane 1!
    // `s_cbranch_execz` skips the taken block so `v6` stays `111.0` (not `999.0`).
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2), // v4 = u32(attr0.x)
        vop1(0x01, 6, 255),
        111.0f32.to_bits(),
        S_MOV_B64_EXEC_S12,  // restore entry EXEC = [1, 0, 0, 0]
        vopc(0xD2, 128, 4),  // v_cmpx_eq_u32 0, v4 -> false on lane 0, still false on helper 1
        S_WQM_B64_EXEC_EXEC, // narrowed s_wqm on dead quad -> must stay [0, 0, 0, 0]
        s_cbranch_execz(2),  // skip next 2 dwords
        vop1(0x01, 6, 255),
        999.0f32.to_bits(),
        S_MOV_B64_EXEC_S12,
        exp_inst(0, 0xF, [6, 6, 6, 6], false, true)[0],
        exp_inst(0, 0xF, [6, 6, 6, 6], false, true)[1],
    ];
    let m = emit_frag(&words, 0);
    dump_module("efem_dead_quad_wqm", &m.words);
    let lane_inputs = vec![
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    for exclude in [false, true] {
        let mut images = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m.words,
            &[],
            &mut BTreeMap::new(),
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            111.0,
            "dead quad must not wake up under narrowed s_wqm (exclude={exclude})"
        );
    }
}

#[test]
fn narrowed_wqm_cbranch_execz_and_vccz_with_helper_only_match_and_demo_mirror() {
    // 1. Word-for-word mirror of `gfxstage --dpp-pixel` Draw 3 (`lone_right_triangle_words`):
    //    tests entry-EXEC global_load with poisoned helper addresses + `s_cbranch_execz`
    //    inside narrowed WQM where ONLY helper lane 1 has P = true + `quad_perm:[1,1,1,1]`.
    let m_demo = emit_frag(&demo_lone_right_triangle_words(), 2);
    dump_module("efem_lone_right_triangle_demo", &m_demo.words);
    let quad_inputs = vec![
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    for exclude in [false, true] {
        let mut mem = BTreeMap::new();
        mem.insert(OUT, 42.0f32.to_bits());
        let mut images = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo.words,
            &[OUT as u32, (OUT >> 32) as u32],
            &mut mem,
            &quad_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let got: Vec<f32> = out[&(30, 0)].iter().copied().map(f32::from_bits).collect();
        assert_eq!(
            got,
            vec![113.5, 42.0, 12.5, 8.5],
            "demo mirror exclude={exclude}"
        );
    }

    // 2. `s_cbranch_vccz` inside narrowed WQM where ONLY helper lane 1 matches `P = (px == 13)`:
    let vccz_words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        S_MOV_B64_S14_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        vop1(0x01, 6, 255),
        111.0f32.to_bits(),
        vopc(0xC2, 128 + 13, 4), // v_cmp_eq_u32 vcc, 13, v4 (true ONLY on helper lanes 1, 3)
        s_cbranch_vccz(2),       // quad_any must keep branch entered even when helpers excluded
        vop1(0x01, 6, 255),
        222.0f32.to_bits(),
        S_MOV_B64_EXEC_S12,
        mov_dpp(7),
        dpp_word(QUAD_LANE_1, false, true, 6),
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[1],
    ];
    let m_vccz = emit_frag(&vccz_words, 0);
    dump_module("efem_wqm_vccz_quad_any", &m_vccz.words);
    assert!(
        instructions(&m_vccz.words)
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 68),
        "GroupNonUniformQuad declared"
    );
    assert!(
        opcodes(&m_vccz.words).contains(&366),
        "quad_any QuadSwap emitted"
    );
    for exclude in [false, true] {
        let mut images = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_vccz.words,
            &[],
            &mut BTreeMap::new(),
            &quad_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            222.0,
            "vccz exclude={exclude}"
        );
    }
}

#[test]
fn fi0_dpp_and_permlane_under_helper_off_exclude_helpers() {
    // Under HelperOff entry EXEC, helper lane 1 computes `v6 = 99.0` inside WQM, while covered
    // lane 0 has `v6 = 10.0`. Back under HelperOff entry EXEC:
    // - `v_mov_b32_dpp v7, v6 quad_perm:[1,1,1,1] fi:0 bound_ctrl:0` (old v7 = 7.0)
    // - `v_permlane16_b32 v8, v6, 0x1111_1111, 0x1111_1111` (fi:0, bc:0, old v8 = 8.0)
    // Even with `exclude_helpers_from_ballot_shuffle = false`, EFEM `!HelperInvocation` keeps
    // helper lane 1's EXEC bit 0 in `Ballot(EXEC)`, so covered lane 0 keeps 7.0 and 8.0!
    let mut words = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 6, 255),
        99.0f32.to_bits(), // helper lanes 1..3 hold 99.0
        S_MOV_B64_EXEC_S12,
        vop1(0x01, 6, 255),
        10.0f32.to_bits(), // covered lane 0 overwrites v6 = 10.0
        vop1(0x01, 7, 255),
        7.0f32.to_bits(),
        vop1(0x01, 8, 255),
        8.0f32.to_bits(),
        mov_dpp(7),
        dpp_word(QUAD_LANE_1, false, false, 6),
    ];
    words.extend([sop1(0x03, 4, 255), 0x1111_1111]); // s_mov_b32 s4, 0x1111_1111
    words.extend(permlane16(8, 256 + 6, 4, 4, 0)); // fi=0, bc=0
    words.extend(exp_inst(0, 0xF, [7, 8, 6, 6], false, true));

    let m = emit_frag(&words, 0);
    dump_module("efem_fi0_helper_off_exclude", &m.words);
    for exclude in [false, true] {
        let mut mem = BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &m.words,
            &[],
            4,
            &mut mem,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let got: Vec<f32> = out[&(30, 0)].iter().copied().map(f32::from_bits).collect();
        assert_eq!(got, vec![7.0, 8.0, 10.0, 10.0], "exclude={exclude}");
    }

    // Also test `uses_exec = false` (no EXEC writes/reads; EFEM activated solely by fi=0
    // cross-lane): `dpp_exec_lane` uses entry `!HelperInvocation` so helper lane 1's 99.0
    // is still excluded even when `exclude_helpers_from_ballot_shuffle = false`.
    let mut no_exec_words = vec![
        vintrp(0, 6, 0, 0, 0),
        vintrp(1, 6, 0, 0, 1),
        vop1(0x01, 7, 255),
        7.0f32.to_bits(),
        vop1(0x01, 8, 255),
        8.0f32.to_bits(),
        mov_dpp(7),
        dpp_word(QUAD_LANE_1, false, false, 6),
        sop1(0x03, 4, 255),
        0x1111_1111,
    ];
    no_exec_words.extend(permlane16(8, 256 + 6, 4, 4, 0));
    no_exec_words.extend(exp_inst(0, 0xF, [7, 8, 6, 6], false, true));
    let m_no_exec = emit_frag(&no_exec_words, 0);
    dump_module("efem_fi0_no_exec_exclude", &m_no_exec.words);
    let lane_inputs = vec![
        vec![(30, 0, [10.0f32.to_bits(), 0, 0, 0])],
        vec![(30, 0, [99.0f32.to_bits(), 0, 0, 0])],
        vec![(30, 0, [99.0f32.to_bits(), 0, 0, 0])],
        vec![(30, 0, [99.0f32.to_bits(), 0, 0, 0])],
    ];
    for exclude in [false, true] {
        let mut images = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_no_exec.words,
            &[],
            &mut BTreeMap::new(),
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let got: Vec<f32> = out[&(30, 0)].iter().copied().map(f32::from_bits).collect();
        assert_eq!(got, vec![7.0, 8.0, 10.0, 10.0], "no_exec exclude={exclude}");
    }
}

#[test]
fn pure_helper_off_branch_stays_ballot_only_and_maskedsample_shapes_emit() {
    // Pure HelperOff `s_cbranch_execz` and `s_cbranch_vccz` must NOT emit GroupNonUniformQuad.
    let helper_off_execz = [
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vopc(0xD2, 128, 2), // v_cmpx_eq_u32 0, v2 (HelperOff)
        s_cbranch_execz(1),
        vop1(0x01, 3, 244),
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
    ];
    let helper_off_vccz = [
        vop1(0x01, 2, 128),
        vop1(0x01, 3, 242),
        vopc(0xC2, 128, 2), // v_cmp_eq_u32 vcc, 0, v2 (HelperOff)
        s_cbranch_vccz(1),
        vop1(0x01, 3, 244),
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
    ];
    for (label, words) in [
        ("efem_helper_off_execz", helper_off_execz.as_slice()),
        ("efem_helper_off_vccz", helper_off_vccz.as_slice()),
    ] {
        let m = emit_frag(words, 0);
        dump_module(label, &m.words);
        let insts = instructions(&m.words);
        assert!(
            !insts
                .iter()
                .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 68),
            "{label}: must not declare GroupNonUniformQuad"
        );
        assert!(
            !opcodes(&m.words).contains(&366),
            "{label}: must not emit OpGroupNonUniformQuadSwap"
        );
        for exclude in [false, true] {
            let out = eval_spirv_stage_wave_with(
                &m.words,
                &[],
                4,
                &mut BTreeMap::new(),
                &[],
                FragmentSimConfig {
                    helper_mask: 0b1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                f32::from_bits(out[&(30, 0)][0]),
                2.0,
                "{label} exclude={exclude}"
            );
        }
    }

    // Verify `maskedsample.rs:290` `entry` and `exact_wqm` shapes still compile cleanly.
    let coords = [
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vintrp(0, 5, 0, 1, 0),
        vintrp(1, 5, 0, 1, 1),
        vop1(0x01, 6, 255),
        0x3F00_0000,
    ];
    let sample = [0xF080_0F08, 0x0040_0604];
    let mut entry = coords.to_vec();
    entry.extend(sample);
    let mut exact_wqm = coords.to_vec();
    exact_wqm.push(S_WQM_B64_EXEC_EXEC);
    exact_wqm.extend(sample);
    for (label, words) in [
        ("efem_maskedsample_entry", entry),
        ("efem_maskedsample_exact_wqm", exact_wqm),
    ] {
        let mut full = words;
        full.push(S_ENDPGM);
        let prog = build(&full, false);
        let (root, bindings) = root_const_layout(20);
        let m = emit_fragment_root(&prog, &bary_io(&prog), &root, &bindings).expect(label);
        dump_module(label, &m.words);
    }
}

#[test]
fn efem_helper_off_readfirstlane_no_quad_and_wqm_helper_only_no_hang() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let s_cbranch_execnz = |rel: i32| 0xBF89_0000 | ((rel as u32) & 0xFFFF);

    // 1. `HelperOff` `v_readfirstlane_b32` (both `!uses_exec` and `uses_exec`) preserves zero-`GroupNonUniformQuad`!
    let helper_off_rf_no_exec = [
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x02, 4, 256 + 2), // v_readfirstlane_b32 s4, v2 (straight-line HelperOff)
        vop1(0x01, 3, 4),
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
    ];
    let helper_off_rf_with_exec = [
        S_MOV_B64_S12_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x02, 4, 256 + 2), // v_readfirstlane_b32 s4, v2 under saved HelperOff
        vop1(0x01, 3, 4),
        S_MOV_B64_EXEC_S12,
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[0],
        exp_inst(0, 0xF, [3, 3, 3, 3], false, true)[1],
    ];
    let attrs = [
        vec![(30, 0, [10.0f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [20.0f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [30.0f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [40.0f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    for (label, words) in [
        ("efem_rf_no_exec", helper_off_rf_no_exec.as_slice()),
        ("efem_rf_with_exec", helper_off_rf_with_exec.as_slice()),
    ] {
        let m = emit_frag(words, 0);
        let insts = instructions(&m.words);
        assert!(
            !insts
                .iter()
                .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 68),
            "{label}: HelperOff readfirstlane must not declare GroupNonUniformQuad"
        );
        let ops = opcodes(&m.words);
        assert!(
            !ops.contains(&365) && !ops.contains(&366),
            "{label}: HelperOff readfirstlane must not emit QuadBroadcast/QuadSwap"
        );
        for exclude in [false, true] {
            let out = eval_spirv_stage_wave_images_with(
                &m.words,
                &[],
                &mut BTreeMap::new(),
                &attrs,
                &mut WaveImages::default(),
                FragmentSimConfig {
                    helper_mask: 0b1101, // only lane 1 is covered; lane 0 is a helper!
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                f32::from_bits(out[&(30, 0)][1]),
                20.0,
                "{label} must pick covered lane 1 (20.0) under exclude={exclude}"
            );
        }
    }

    // 2. WQM waterfall `v_readfirstlane_b32` with helper-only remaining lanes terminates without
    //    hang under BOTH `exclude_helpers_from_ballot_shuffle = false` AND `true`.
    let mut wf = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),  // v2 = 10, 20, 30, 40
        vop1(0x07, 4, 256 + 2), // v4 = u32(v2)
        sop1(0x04, 16, 126),
    ];
    let ls = wf.len();
    wf.extend([
        vop1(0x02, 4, 256 + 4),
        vopc(0xC2, 4, 4),
        sop1(0x24, 14, 106),
        vop1(0x06, 5, 4),
        sop2(0x15, 126, 14, 126),
    ]);
    let rel = (ls as i32) - (wf.len() as i32) - 1;
    wf.extend([
        s_cbranch_execnz(rel),
        sop1(0x04, 126, 16),
        S_MOV_B64_EXEC_S12,
        exp_inst(0, 0xF, [5, 5, 5, 5], false, true)[0],
        exp_inst(0, 0xF, [5, 5, 5, 5], false, true)[1],
    ]);
    let m_wf = emit_frag(&wf, 0);
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_images_with(
            &m_wf.words,
            &[],
            &mut BTreeMap::new(),
            &attrs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1110, // covered lane 0 finishes in iter 1, helpers {1,2,3} finish without hang!
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            10.0,
            "WQM helper-only waterfall exclude={exclude}"
        );
    }
}
