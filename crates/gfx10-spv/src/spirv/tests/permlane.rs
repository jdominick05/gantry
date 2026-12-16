//! `v_permlane16_b32` and `v_permlanex16_b32` (#425, #430), value-verified on
//! the wave interpreter for wave32/wave64, Compute/Mesh/Vertex/Fragment,
//! `fi`, `bound_ctrl`, partial waves, WQM/helper-lane rules, and all named refusals.

use super::*;
use crate::io::{Input, Io};
use std::collections::BTreeMap;

const OUT: u64 = 0x1000;
const FILL: u32 = u32::MAX;
const S_ENDPGM: u32 = 0xBF81_0000;
const V_LSHLREV_V4_2_V0: u32 = 0x3408_0082; // v_lshlrev_b32 v4, 2, v0
const V_MOV_V2_FILL: u32 = 0x7E04_02C1; // v_mov_b32 v2, -1
const GLOBAL_STORE_V4_V2: [u32; 2] = [0xDC70_8000, 0x0000_0204];
const S_MOV_B64_S14_EXEC: u32 = 0xBE8E_047E; // s_mov_b64 s[14:15], exec
const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E; // s_mov_b64 exec, s[14:15]
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E; // s_wqm_b64 exec, exec
const S_AND_B64_EXEC_EXEC_S14: u32 = 0x87FE_0E7E; // s_and_b64 exec, exec, s[14:15]
const S_NOT_B64_EXEC_EXEC: u32 = 0xBEFE_087E; // s_not_b64 exec, exec
const V_CMP_GT_U32_VCC_20_V0: u32 = 0x7D88_0094; // v_cmp_gt_u32 vcc, 20, v0
const V_CMPX_EQ_U32_0_V0: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 0, v0
const S_AND_SAVEEXEC_B64_S14_VCC: u32 = 0xBE8E_246A; // s_and_saveexec_b64 s[14:15], vcc
const V_MBCNT_LO_V0: [u32; 2] = [0xD765_0000, (128 << 9) | 193]; // v_mbcnt_lo_u32_b32 v0, -1, 0
const V_MBCNT_HI_V0: [u32; 2] = [0xD766_0000, (256 << 9) | 193]; // v_mbcnt_hi_u32_b32 v0, -1, v0

const fn smov_lit(sdst: u32, lit: u32) -> [u32; 2] {
    [0xBE80_03FF | (sdst << 16), lit]
}

const fn permlane(ex: bool, vdst: u32, src0: u32, src1: u32, src2: u32, opsel: u32) -> [u32; 2] {
    let op = if ex { 0x378 } else { 0x377 };
    [
        0xD400_0000 | (op << 16) | ((opsel & 0xF) << 11) | (vdst & 0xFF),
        ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF),
    ]
}

fn permlane_lit(
    ex: bool,
    vdst: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    opsel: u32,
    lit: u32,
) -> [u32; 3] {
    let [w0, w1] = permlane(ex, vdst, src0, src1, src2, opsel);
    [w0, w1, lit]
}

fn compute_io(program: &Program) -> Io {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0");
    Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn run_compute(name: &str, words: &[u32], wave64: bool, lanes: u32) -> (SpirvModule, Vec<u32>) {
    let program = build(words, wave64);
    let module = emit_compute(&program, &compute_io(&program), 2, [lanes, 1, 1])
        .unwrap_or_else(|e| panic!("{name}: emit failed: {e:?}"));
    dump_module(name, &module.words);
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, &[OUT as u32, 0], lanes as usize, &mut mem);
    let stored = (0..lanes)
        .map(|lane| mem[&(OUT + u64::from(lane * 4))])
        .collect();
    (module, stored)
}

#[test]
fn permlane16_selectors_sgpr_literal_inline_and_null() {
    // Part A: SGPR src1 = 0x7654_3210 (identity on 0..7), literal src2 = 0x0123_4567 (reverse on 8..15).
    let mut words_a = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
    words_a.extend(smov_lit(12, 0x7654_3210));
    words_a.extend(permlane_lit(false, 2, 256, 12, 255, 2, 0x0123_4567));
    words_a.extend(GLOBAL_STORE_V4_V2);
    words_a.push(S_ENDPGM);

    let (mod_a, got_a) = run_compute("permlane16_sgpr_lit", &words_a, false, 32);
    assert_eq!(mod_a.required_subgroup_size, Some(32));
    assert!(mod_a.uses_subgroup_shuffle);
    assert!(mod_a.uses_subgroup_ballot);
    for lane in 0..32u32 {
        let row = lane & !15;
        let in_row = lane & 15;
        let want = if in_row < 8 {
            row | in_row
        } else {
            row | (15 - in_row)
        };
        assert_eq!(got_a[lane as usize], want, "sgpr+lit lane {lane}");
    }

    // Part B: inline constant 1 (code 129 -> nibble 0 = 1, nibbles 1..7 = 0) and NULL (code 125 -> 0).
    let mut words_b = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
    words_b.extend(permlane(false, 2, 256, 129, 125, 2));
    words_b.extend(GLOBAL_STORE_V4_V2);
    words_b.push(S_ENDPGM);

    let (_, got_b) = run_compute("permlane16_inline_null", &words_b, false, 32);
    for lane in 0..32u32 {
        let row = lane & !15;
        let in_row = lane & 15;
        let want = row | u32::from(in_row == 0);
        assert_eq!(got_b[lane as usize], want, "inline+null lane {lane}");
    }
}

#[test]
fn permlanex16_butterfly_swap_wave32_and_wave64() {
    let mut words = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
    words.extend(smov_lit(12, 0x7654_3210));
    words.extend(smov_lit(13, 0xFEDC_BA98));
    words.extend(permlane(true, 2, 256, 12, 13, 2));
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);

    for (wave64, lanes, tag) in [
        (false, 32, "permlanex16_wave32"),
        (true, 64, "permlanex16_wave64"),
    ] {
        let (module, got) = run_compute(tag, &words, wave64, lanes);
        assert_eq!(module.required_subgroup_size, Some(lanes));
        for lane in 0..lanes {
            assert_eq!(got[lane as usize], lane ^ 16, "{tag} lane {lane}");
        }
    }
}

#[test]
fn permlane_narrowed_exec_fi0_and_fi1() {
    let make_words = |opsel: u32| -> Vec<u32> {
        let mut w = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
        w.extend(smov_lit(12, 0x7654_3210));
        w.extend(smov_lit(13, 0xFEDC_BA98));
        w.push(V_CMP_GT_U32_VCC_20_V0);
        w.push(S_AND_SAVEEXEC_B64_S14_VCC);
        w.extend(permlane(true, 2, 256, 12, 13, opsel));
        w.push(S_MOV_B64_EXEC_S14);
        w.extend(GLOBAL_STORE_V4_V2);
        w.push(S_ENDPGM);
        w
    };

    // fi=0, bound_ctrl=1: inactive source returns 0, inactive dst keeps FILL.
    let (_, got_bc1) = run_compute("permlane_fi0_bc1", &make_words(2), false, 32);
    for lane in 0..32u32 {
        let want = if lane < 4 {
            lane ^ 16
        } else if lane < 16 {
            0
        } else if lane < 20 {
            lane ^ 16
        } else {
            FILL
        };
        assert_eq!(got_bc1[lane as usize], want, "fi=0 bc=1 lane {lane}");
    }

    // fi=0, bound_ctrl=0: inactive source preserves old_dst (FILL), not 0.
    let (_, got_bc0) = run_compute("permlane_fi0_bc0", &make_words(0), false, 32);
    for lane in 0..32u32 {
        let want = if lane < 4 || (16..20).contains(&lane) {
            lane ^ 16
        } else {
            FILL
        };
        assert_eq!(got_bc0[lane as usize], want, "fi=0 bc=0 lane {lane}");
    }

    // fi=1 on whole-wave Compute: active lane reads inactive source lane's src0.
    // Also verify fi=1-only module declares GroupNonUniformShuffle without GroupNonUniformBallot.
    let mut fi1_only_words = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
    fi1_only_words.extend(smov_lit(12, 0x7654_3210));
    fi1_only_words.extend(smov_lit(13, 0xFEDC_BA98));
    fi1_only_words.extend(permlane(true, 2, 256, 12, 13, 1));
    fi1_only_words.extend(GLOBAL_STORE_V4_V2);
    fi1_only_words.push(S_ENDPGM);
    let (mod_fi1_only, got_fi1_only) = run_compute("permlane_fi1_only", &fi1_only_words, false, 32);
    assert!(mod_fi1_only.uses_subgroup_shuffle);
    assert!(!mod_fi1_only.uses_subgroup_ballot);
    assert!(!opcodes(&mod_fi1_only.words).contains(&339)); // OpGroupNonUniformBallot
    for lane in 0..32u32 {
        assert_eq!(
            got_fi1_only[lane as usize],
            lane ^ 16,
            "fi=1 only lane {lane}"
        );
    }

    let (_, got_fi1_narrow) = run_compute("permlane_fi1_narrow", &make_words(1), false, 32);
    for lane in 0..32u32 {
        let want = if lane < 20 { lane ^ 16 } else { FILL };
        assert_eq!(
            got_fi1_narrow[lane as usize], want,
            "fi=1 narrow lane {lane}"
        );
    }
}

#[test]
fn permlane_partial_compute_wave_and_uninitialized_compute_dst() {
    // Partial Compute wave [20, 1, 1] with fi=0, bound_ctrl=1: lanes 4..15 read >= 20 -> 0.
    let mut words = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
    words.extend(smov_lit(12, 0x7654_3210));
    words.extend(smov_lit(13, 0xFEDC_BA98));
    words.extend(permlane(true, 2, 256, 12, 13, 2));
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);
    let (_, got) = run_compute("permlane_partial_20", &words, false, 20);
    for lane in 0..20u32 {
        let want = if lane < 4 || lane >= 16 { lane ^ 16 } else { 0 };
        assert_eq!(got[lane as usize], want, "partial[20] lane {lane}");
    }

    // Compute without hardware_vgprs and fi=0, bound_ctrl=0 on uninitialized v2: succeeds via OpUndef.
    let mut undef_words = vec![V_LSHLREV_V4_2_V0];
    undef_words.extend(smov_lit(12, 0x7654_3210));
    undef_words.extend(smov_lit(13, 0xFEDC_BA98));
    undef_words.extend(permlane(false, 2, 256, 12, 13, 0));
    undef_words.extend(GLOBAL_STORE_V4_V2);
    undef_words.push(S_ENDPGM);
    let (_, got_undef) = run_compute("permlane_compute_undef_dst", &undef_words, false, 32);
    for lane in 0..32u32 {
        assert_eq!(got_undef[lane as usize], lane, "undef dst lane {lane}");
    }
}

#[test]
fn permlane_in_mesh_stage_is_accepted_and_value_verified() {
    // s_mov_b32 m0, s2 ; s_sendmsg 9 ; v_mbcnt_lo_u32_b32 v1, -1, 0
    // v_permlanex16_b32 v5, v1, 0x76543210, 0xFEDCBA98 bound_ctrl:1
    // export pos0 = (float(v5), 2.0, 0.0, 1.0), prim = (0, 1, 2)
    let mut w = vec![
        0xBE80_0302u32 | (124 << 16), // s_mov_b32 m0, s2
        0xBF90_0009,                  // s_sendmsg 9
        0xD765_0001,                  // v_mbcnt_lo_u32_b32 v1, -1, 0
        (128 << 9) | 193,
    ];
    w.extend(smov_lit(12, 0x7654_3210));
    w.extend(smov_lit(13, 0xFEDC_BA98));
    w.extend(permlane(true, 5, 256 + 1, 12, 13, 2));
    w.extend([
        0x7E04_0D05, // v_cvt_f32_u32 v2, v5
        0x7E06_02F4, // v_mov_b32 v3, 2.0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E10_02F2, // v_mov_b32 v8, 1.0
        0x7E1C_0280, // v_mov_b32 v14, 0 (prim)
        0xF800_00CF, // exp pos0, v2, v3, v4, v8
        0x0804_0302,
        0xF800_0141, // exp prim, v14
        0x0000_000E,
        S_ENDPGM,
    ]);
    let program = build(&w, false);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(2, SgprBinding::Constant { field: 0, dword: 0 })];
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 32,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let module = emit_mesh_root(
        &program,
        &io,
        &root,
        &bindings,
        shape,
        MeshOptions::default(),
    )
    .expect("mesh permlane emit");
    dump_module("permlane_mesh_wave32", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));
    assert!(module.uses_subgroup_shuffle);

    let out = eval_mesh_group_subgroups(
        &module.words,
        &[32 | (1 << 12)],
        32,
        &[],
        0,
        SubgroupLayout {
            width: 32,
            reversed: false,
        },
    );
    let pos = &out[&(11, 0)];
    for lane in 0..32usize {
        let got_x = f32::from_bits(pos[lane * 4]);
        let want_x = (lane as u32 ^ 16) as f32;
        assert_eq!(got_x, want_x, "mesh vertex {lane} pos.x");
    }
}

fn graphics_root() -> (RootBlock, [(u8, SgprBinding); 2]) {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    (root, bindings)
}

fn run_graphics_stage(
    name: &str,
    is_vertex: bool,
    words: &[u32],
    wave64: bool,
    lanes: u32,
) -> (SpirvModule, Vec<u32>) {
    let program = build(words, wave64);
    let (root, bindings) = graphics_root();
    let module = if is_vertex {
        emit_vertex_root(
            &program,
            &no_io(),
            &root,
            &bindings,
            VertexOptions::default(),
        )
    } else {
        emit_fragment_root(&program, &no_io(), &root, &bindings)
    }
    .unwrap_or_else(|e| panic!("{name}: emit failed: {e:?}"));
    dump_module(name, &module.words);
    let mut mem = BTreeMap::new();
    eval_spirv_stage_wave(
        &module.words,
        &[OUT as u32, 0],
        lanes as usize,
        &mut mem,
        &[],
    );
    let stored = (0..lanes)
        .map(|lane| mem[&(OUT + u64::from(lane * 4))])
        .collect();
    (module, stored)
}

fn lane_prologue(wave64: bool) -> Vec<u32> {
    let mut w = Vec::from(V_MBCNT_LO_V0);
    if wave64 {
        w.extend(V_MBCNT_HI_V0);
    }
    w.push(V_LSHLREV_V4_2_V0);
    w.push(V_MOV_V2_FILL);
    w
}

fn graphics_epilogue(is_vertex: bool) -> [u32; 3] {
    if is_vertex {
        [0xF800_08CF, 0x0202_0202, S_ENDPGM] // exp pos0, v2, v2, v2, v2 done
    } else {
        [0xF800_180F, 0x0202_0202, S_ENDPGM] // exp mrt0, v2, v2, v2, v2 done vm
    }
}

#[test]
fn permlane_in_vertex_and_fragment_wave32_and_wave64() {
    for is_vertex in [false, true] {
        let stage = if is_vertex { "vs" } else { "fs" };
        for (wave64, lanes) in [(false, 32u32), (true, 64u32)] {
            // 1. v_permlane16_b32 with SGPR src1 (identity 0..7) and literal src2 (reverse 8..15), bound_ctrl = 1.
            let mut w16 = lane_prologue(wave64);
            w16.extend(smov_lit(12, 0x7654_3210));
            w16.extend(permlane_lit(false, 2, 256, 12, 255, 2, 0x0123_4567));
            w16.extend(GLOBAL_STORE_V4_V2);
            w16.extend(graphics_epilogue(is_vertex));
            let (m16, got16) = run_graphics_stage(
                &format!("permlane16_{stage}_w{lanes}"),
                is_vertex,
                &w16,
                wave64,
                lanes,
            );
            assert_eq!(m16.required_subgroup_size, Some(lanes), "{stage} w{lanes}");
            assert!(m16.uses_subgroup_shuffle, "{stage} w{lanes}");
            assert!(m16.uses_subgroup_ballot, "{stage} w{lanes}");
            assert_eq!(m16.lds_array_bytes, 0, "{stage} w{lanes}");
            if !is_vertex {
                let insts = instructions(&m16.words);
                let lane_var = subgroup_lane_variable(&insts).expect("subgroup lane var");
                assert!(
                    insts
                        .iter()
                        .any(|&(op, ops)| op == OP_DECORATE && ops == [lane_var, 14]),
                    "{stage} w{lanes}: SubgroupLocalInvocationId must carry Flat decoration"
                );
            }
            for lane in 0..lanes {
                let row = lane & !15;
                let in_row = lane & 15;
                let want = if in_row < 8 {
                    row | in_row
                } else {
                    row | (15 - in_row)
                };
                assert_eq!(
                    got16[lane as usize], want,
                    "{stage} w{lanes} p16 lane {lane}"
                );
            }

            // 2. v_permlanex16_b32 butterfly swap, bound_ctrl = 1.
            let mut wx16 = lane_prologue(wave64);
            wx16.extend(smov_lit(12, 0x7654_3210));
            wx16.extend(smov_lit(13, 0xFEDC_BA98));
            wx16.extend(permlane(true, 2, 256, 12, 13, 2));
            wx16.extend(GLOBAL_STORE_V4_V2);
            wx16.extend(graphics_epilogue(is_vertex));
            let (mx16, gotx16) = run_graphics_stage(
                &format!("permlanex16_{stage}_w{lanes}"),
                is_vertex,
                &wx16,
                wave64,
                lanes,
            );
            assert_eq!(mx16.required_subgroup_size, Some(lanes));
            assert!(mx16.uses_subgroup_shuffle);
            assert!(mx16.uses_subgroup_ballot);
            assert_eq!(mx16.lds_array_bytes, 0);
            for lane in 0..lanes {
                assert_eq!(
                    gotx16[lane as usize],
                    lane ^ 16,
                    "{stage} w{lanes} px16 lane {lane}"
                );
            }
        }

        // 3. Inline constant and NULL selectors in graphics stages.
        let mut w_null = lane_prologue(false);
        w_null.extend(permlane(false, 2, 256, 129, 125, 2)); // 1 and NULL
        w_null.extend(GLOBAL_STORE_V4_V2);
        w_null.extend(graphics_epilogue(is_vertex));
        let (_, got_null) = run_graphics_stage(
            &format!("permlane16_{stage}_inline_null"),
            is_vertex,
            &w_null,
            false,
            32,
        );
        for lane in 0..32u32 {
            let row = lane & !15;
            let in_row = lane & 15;
            let want = row | u32::from(in_row == 0);
            assert_eq!(
                got_null[lane as usize], want,
                "{stage} inline+null lane {lane}"
            );
        }

        // 4. Partial 20-lane wave (launched 0..20) with bound_ctrl = 1 and bound_ctrl = 0.
        for (opsel, label) in [(2, "bc1"), (0, "bc0")] {
            let mut w_part = lane_prologue(false);
            w_part.extend(smov_lit(12, 0x7654_3210));
            w_part.extend(smov_lit(13, 0xFEDC_BA98));
            w_part.extend(permlane(true, 2, 256, 12, 13, opsel));
            w_part.extend(GLOBAL_STORE_V4_V2);
            w_part.extend(graphics_epilogue(is_vertex));
            let (_, got_part) = run_graphics_stage(
                &format!("permlanex16_{stage}_partial20_{label}"),
                is_vertex,
                &w_part,
                false,
                20,
            );
            for lane in 0..20u32 {
                let want = if lane < 4 || lane >= 16 {
                    lane ^ 16
                } else if opsel == 2 {
                    0
                } else {
                    FILL
                };
                assert_eq!(
                    got_part[lane as usize], want,
                    "{stage} partial20 {label} lane {lane}"
                );
            }
        }

        // 5. Narrowed EXEC (lane < 20) with bound_ctrl = 0 (preserves FILL) and bound_ctrl = 1 (0).
        for (opsel, label) in [(0, "bc0"), (2, "bc1")] {
            let mut w_narrow = lane_prologue(false);
            w_narrow.extend(smov_lit(12, 0x7654_3210));
            w_narrow.extend(smov_lit(13, 0xFEDC_BA98));
            w_narrow.push(V_CMP_GT_U32_VCC_20_V0);
            w_narrow.push(S_AND_SAVEEXEC_B64_S14_VCC);
            w_narrow.extend(permlane(true, 2, 256, 12, 13, opsel));
            w_narrow.push(S_MOV_B64_EXEC_S14);
            w_narrow.extend(GLOBAL_STORE_V4_V2);
            w_narrow.extend(graphics_epilogue(is_vertex));
            let (_, got_narrow) = run_graphics_stage(
                &format!("permlanex16_{stage}_narrow_{label}"),
                is_vertex,
                &w_narrow,
                false,
                32,
            );
            for lane in 0..32u32 {
                let want = if lane < 4 || (16..20).contains(&lane) {
                    lane ^ 16
                } else if opsel == 2 && lane < 20 {
                    0
                } else {
                    FILL
                };
                assert_eq!(
                    got_narrow[lane as usize], want,
                    "{stage} narrow {label} lane {lane}"
                );
            }
        }
    }
}

#[test]
fn permlane_in_fragment_after_wqm_exact_restore_is_accepted_and_value_verified() {
    for (restore_inst, tag) in [
        (S_MOV_B64_EXEC_S14, "mov_restore"),
        (S_AND_B64_EXEC_EXEC_S14, "and_restore"),
    ] {
        let mut w = lane_prologue(false);
        w.extend(smov_lit(12, 0x7654_3210));
        w.extend(smov_lit(13, 0x0123_4567));
        w.push(S_MOV_B64_S14_EXEC);
        w.push(S_WQM_B64_EXEC_EXEC);
        w.push(0x7E06_0281); // v_mov_b32 v3, 1 (work inside WQM)
        w.push(restore_inst);
        w.extend(permlane(false, 2, 256, 12, 13, 2));
        w.extend(GLOBAL_STORE_V4_V2);
        w.extend(graphics_epilogue(false));
        let (module, got) =
            run_graphics_stage(&format!("permlane16_fs_wqm_{tag}"), false, &w, false, 32);
        assert_eq!(module.required_subgroup_size, Some(32));
        assert!(module.uses_subgroup_shuffle);
        assert!(module.uses_subgroup_ballot);
        for lane in 0..32u32 {
            let row = lane & !15;
            let in_row = lane & 15;
            let want = if in_row < 8 {
                row | in_row
            } else {
                row | (15 - in_row)
            };
            assert_eq!(got[lane as usize], want, "fs wqm {tag} lane {lane}");
        }
    }
}

#[test]
fn permlane_refusals_by_exact_name() {
    let assert_refused =
        |res: Result<SpirvModule, ShaderError>, expected: &str, label: &str| match res {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected, "{label}"),
            other => panic!("{label}: expected Unsupported({expected}), got {other:?}"),
        };

    // 1. Graphics stages (Vertex & Fragment):
    //    - Vertex fi = 1 without unlaunched writes now lifts via P1 (tested below)
    //    - Vertex & Fragment fi = 1 with s_not_b64 exec, exec -> "permlane unlaunched lane"
    //    - Fragment fi = 1 cross-quad (s1=0, s2=0, helper_uniform=None) -> "permlane helper lane"
    //    - fi = 0 under s_not_b64 exec, exec / s_mov_b32 exec_lo, -1 -> "permlane unlaunched lane"
    //    - Fragment fi = 0 inside s_wqm_b64 exec, exec and v_cmpx inside s_wqm -> "permlane helper lane"
    //    - Fragment & Vertex fi = 0, bound_ctrl = 0 targeting undeclared v5 -> "undefined input register"
    //    - Modifier precedence (abs = 1 inside s_wqm) -> "valu modifier"
    let root = RootBlock::layout(&[], false).expect("root");
    let emit_gfx = |is_vertex: bool, w: &[u32], widths: &ParamWidths| {
        let p = build(w, false);
        if is_vertex {
            emit_vertex_root_with(&p, &no_io(), &root, &[], VertexOptions::default(), widths)
        } else {
            emit_fragment_root_with(&p, &no_io(), &root, &[], widths)
        }
    };
    let default_widths = ParamWidths::default();

    for is_vertex in [false, true] {
        let stage = if is_vertex { "vertex" } else { "fragment" };

        let mut fi1_not_exec = Vec::from(V_MBCNT_LO_V0);
        fi1_not_exec.push(S_NOT_B64_EXEC_EXEC);
        fi1_not_exec.extend(permlane(false, 2, 256, 128, 128, 1));
        fi1_not_exec.extend(graphics_epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &fi1_not_exec, &default_widths),
            "permlane unlaunched lane",
            &format!("{stage} fi=1 s_not_b64 exec"),
        );

        let mut not_exec_words = Vec::from(V_MBCNT_LO_V0);
        not_exec_words.push(S_NOT_B64_EXEC_EXEC);
        not_exec_words.extend(permlane(false, 2, 256, 128, 128, 2));
        not_exec_words.extend(graphics_epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &not_exec_words, &default_widths),
            "permlane unlaunched lane",
            &format!("{stage} fi=0 s_not_b64 exec"),
        );

        let mut mov_exec_words = Vec::from(V_MBCNT_LO_V0);
        mov_exec_words.push(0xBEFE_03C1); // s_mov_b32 exec_lo, -1
        mov_exec_words.extend(permlane(false, 2, 256, 128, 128, 2));
        mov_exec_words.extend(graphics_epilogue(is_vertex));
        assert_refused(
            emit_gfx(is_vertex, &mov_exec_words, &default_widths),
            "permlane unlaunched lane",
            &format!("{stage} fi=0 s_mov_b32 exec_lo, -1"),
        );

        let mut undef_vgpr = Vec::from(V_MBCNT_LO_V0);
        undef_vgpr.extend(permlane(false, 5, 256, 128, 128, 0));
        undef_vgpr.extend([0xF800_08CF, 0x0505_0505, S_ENDPGM]);
        if !is_vertex {
            undef_vgpr.splice(undef_vgpr.len() - 3.., graphics_epilogue(false));
            // Export v5 so v5 is read, though permlane itself reads old v5 under bc=0.
            let len = undef_vgpr.len();
            undef_vgpr[len - 2] = 0x0505_0505;
        }
        let hw6 = ParamWidths::default().with_hardware_vgprs(6);
        assert_refused(
            emit_gfx(is_vertex, &undef_vgpr, &hw6),
            "undefined input register",
            &format!("{stage} undeclared v5 fi=0 bc=0"),
        );
    }

    // Fragment fi = 1 cross-quad (entry EXEC and inside s_wqm) with non-uniform src0
    // routes to "permlane helper lane" (not "permlane unlaunched lane").
    let mut fs_fi1_cross = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_cross.extend(permlane(false, 2, 256, 128, 128, 1));
    fs_fi1_cross.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi1_cross, &default_widths),
        "permlane helper lane",
        "fragment fi=1 cross-quad entry",
    );

    let mut fs_fi1_wqm = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_wqm.push(S_WQM_B64_EXEC_EXEC);
    fs_fi1_wqm.extend(permlane(false, 2, 256, 128, 128, 1));
    fs_fi1_wqm.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi1_wqm, &default_widths),
        "permlane helper lane",
        "fragment fi=1 inside s_wqm cross-quad",
    );

    // Fragment quad-local fi = 1 with non-faithful src0 (v_mbcnt under HelperOff) -> "permlane helper lane".
    let mut fs_fi1_quad_nonfaithful = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_quad_nonfaithful.extend(permlane_lit(false, 2, 256, 255, 255, 1, 0x7654_1032));
    let [q0, q1] = permlane(false, 2, 256, 12, 13, 1);
    let mut fs_fi1_quad_nonfaithful_sgpr = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_quad_nonfaithful_sgpr.extend(smov_lit(12, 0x7654_1032));
    fs_fi1_quad_nonfaithful_sgpr.extend(smov_lit(13, 0xFEDC_98BA));
    fs_fi1_quad_nonfaithful_sgpr.extend([q0, q1]);
    fs_fi1_quad_nonfaithful_sgpr.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi1_quad_nonfaithful_sgpr, &default_widths),
        "permlane helper lane",
        "fragment fi=1 quad-local non-faithful src0",
    );
    let _ = fs_fi1_quad_nonfaithful;

    // Fragment dynamic SGPR s1/s2 inside WQM with non-uniform src0 -> "permlane helper lane".
    let dyn_root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let dyn_bindings = [(12u8, SgprBinding::Constant { field: 0, dword: 0 })];
    let mut fs_dyn_sel = Vec::from(V_MBCNT_LO_V0);
    fs_dyn_sel.push(S_WQM_B64_EXEC_EXEC);
    fs_dyn_sel.extend(permlane(false, 2, 256, 12, 12, 1));
    fs_dyn_sel.extend(graphics_epilogue(false));
    let p_dyn = build(&fs_dyn_sel, false);
    assert_refused(
        emit_fragment_root(&p_dyn, &no_io(), &dyn_root, &dyn_bindings),
        "permlane helper lane",
        "fragment dynamic sgpr selector fi=1",
    );

    // Fragment quad-local fi = 0 under narrowed WQM (Unsafe EXEC) -> "permlane helper lane".
    let mut fs_fi0_quad_unsafe = Vec::from(V_MBCNT_LO_V0);
    fs_fi0_quad_unsafe.push(S_MOV_B64_S14_EXEC);
    fs_fi0_quad_unsafe.push(S_WQM_B64_EXEC_EXEC);
    fs_fi0_quad_unsafe.push(V_CMPX_EQ_U32_0_V0);
    fs_fi0_quad_unsafe.extend(smov_lit(12, 0x7654_1032));
    fs_fi0_quad_unsafe.extend(smov_lit(13, 0xFEDC_98BA));
    fs_fi0_quad_unsafe.extend(permlane(false, 2, 256, 12, 13, 2));
    fs_fi0_quad_unsafe.push(S_MOV_B64_EXEC_S14);
    fs_fi0_quad_unsafe.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi0_quad_unsafe, &default_widths),
        "permlane helper lane",
        "fragment fi=0 quad-local unsafe EXEC",
    );

    // Fragment cross-quad fi = 1 with v_permlanex16_b32 and non-uniform src0 -> "permlane helper lane".
    let mut fs_fi1_x16 = Vec::from(V_MBCNT_LO_V0);
    fs_fi1_x16.push(S_WQM_B64_EXEC_EXEC);
    fs_fi1_x16.push(0x7E06_0281); // v_mov_b32 v3, 1
    fs_fi1_x16.push(0x0606_0700); // v_add_f32 v3, v0, v3 (not helper_uniform)
    fs_fi1_x16.extend(smov_lit(12, 0x7654_3210));
    fs_fi1_x16.extend(smov_lit(13, 0xFEDC_BA98));
    fs_fi1_x16.extend(permlane(true, 2, 256 + 3, 12, 13, 1));
    fs_fi1_x16.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_fi1_x16, &default_widths),
        "permlane helper lane",
        "fragment fi=1 permlanex16 non-uniform src0",
    );

    // Fragment fi = 0 inside s_wqm -> "permlane helper lane".
    let mut fs_wqm = Vec::from(V_MBCNT_LO_V0);
    fs_wqm.push(S_MOV_B64_S14_EXEC);
    fs_wqm.push(S_WQM_B64_EXEC_EXEC);
    fs_wqm.extend(permlane(false, 2, 256, 128, 128, 2));
    fs_wqm.push(S_MOV_B64_EXEC_S14);
    fs_wqm.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_wqm, &default_widths),
        "permlane helper lane",
        "fragment fi=0 inside s_wqm",
    );

    // Fragment fi = 0 under v_cmpx inside s_wqm -> "permlane helper lane".
    let mut fs_wqm_cmpx = Vec::from(V_MBCNT_LO_V0);
    fs_wqm_cmpx.push(S_MOV_B64_S14_EXEC);
    fs_wqm_cmpx.push(S_WQM_B64_EXEC_EXEC);
    fs_wqm_cmpx.push(V_CMPX_EQ_U32_0_V0);
    fs_wqm_cmpx.extend(permlane(false, 2, 256, 128, 128, 2));
    fs_wqm_cmpx.push(S_MOV_B64_EXEC_S14);
    fs_wqm_cmpx.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_wqm_cmpx, &default_widths),
        "permlane helper lane",
        "fragment fi=0 v_cmpx inside s_wqm",
    );

    // Modifier precedence inside s_wqm: abs = 1 must still report "valu modifier".
    let [w0, w1] = permlane(false, 2, 256, 128, 128, 2);
    let mut fs_wqm_abs = Vec::from(V_MBCNT_LO_V0);
    fs_wqm_abs.push(S_MOV_B64_S14_EXEC);
    fs_wqm_abs.push(S_WQM_B64_EXEC_EXEC);
    fs_wqm_abs.extend([w0 | (1 << 8), w1]);
    fs_wqm_abs.push(S_MOV_B64_EXEC_S14);
    fs_wqm_abs.extend(graphics_epilogue(false));
    assert_refused(
        emit_gfx(false, &fs_wqm_abs, &default_widths),
        "valu modifier",
        "fragment abs=1 inside s_wqm",
    );

    // 2. Unsupported modifiers: abs, neg, clamp, omod (unused op_sel[3:2] is ignored)
    let base_mod = |w0_or: u32, w1_or: u32, label: &str| {
        let [w0, w1] = permlane(false, 2, 256, 128, 128, 0);
        let mut w = vec![0x7E00_0280u32, w0 | w0_or, w1 | w1_or];
        w.extend([V_LSHLREV_V4_2_V0]);
        w.extend(GLOBAL_STORE_V4_V2);
        w.push(S_ENDPGM);
        let p = build(&w, false);
        assert_refused(
            emit_compute(&p, &compute_io(&p), 2, [32, 1, 1]),
            "valu modifier",
            label,
        );
    };
    base_mod(1 << 8, 0, "abs");
    base_mod(0, 1 << 29, "neg");
    base_mod(1 << 15, 0, "clamp");
    base_mod(0, 1 << 27, "omod");

    // 3. Non-VGPR src0 -> "permlane operand"; VGPR src1 / src2 -> "permlane selector"
    let mut bad_src0 = vec![V_LSHLREV_V4_2_V0];
    bad_src0.extend(permlane(false, 2, 128, 128, 128, 2));
    bad_src0.extend(GLOBAL_STORE_V4_V2);
    bad_src0.push(S_ENDPGM);
    let p_src0 = build(&bad_src0, false);
    assert_refused(
        emit_compute(&p_src0, &compute_io(&p_src0), 2, [32, 1, 1]),
        "permlane operand",
        "non-vgpr src0",
    );

    for (s1, s2, label) in [(256, 128, "vgpr src1"), (128, 256, "vgpr src2")] {
        let mut bad_sel = vec![V_LSHLREV_V4_2_V0];
        bad_sel.extend(permlane(false, 2, 256, s1, s2, 2));
        bad_sel.extend(GLOBAL_STORE_V4_V2);
        bad_sel.push(S_ENDPGM);
        let p_sel = build(&bad_sel, false);
        assert_refused(
            emit_compute(&p_sel, &compute_io(&p_sel), 2, [32, 1, 1]),
            "permlane selector",
            label,
        );
    }

    // 4. fi=1 on partial Compute [16, 1, 1] with s_or_saveexec -1 -> "permlane unlaunched lane"
    //    (clean partial Compute [16, 1, 1] without unlaunched writes lifts via P1, tested below).
    let mut fi1_partial = vec![V_LSHLREV_V4_2_V0, 0xBE8E_25C1u32]; // s_or_saveexec_b64 s[14:15], -1
    fi1_partial.extend(permlane(false, 2, 256, 128, 128, 1));
    fi1_partial.extend(GLOBAL_STORE_V4_V2);
    fi1_partial.push(S_ENDPGM);
    let p_fi1 = build(&fi1_partial, false);
    assert_refused(
        emit_compute(&p_fi1, &compute_io(&p_fi1), 2, [16, 1, 1]),
        "permlane unlaunched lane",
        "fi=1 partial compute with s_or_saveexec -1",
    );

    // 5. fi=0 under s_mov_b32 exec_lo, -1 on partial Compute [16, 1, 1] -> "permlane unlaunched lane"
    let mut fi0_unlaunched = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL, 0xBEFE_03C1u32]; // s_mov_b32 exec_lo, -1
    fi0_unlaunched.extend(permlane(false, 2, 256, 128, 128, 2));
    fi0_unlaunched.extend(GLOBAL_STORE_V4_V2);
    fi0_unlaunched.push(S_ENDPGM);
    let p_fi0 = build(&fi0_unlaunched, false);
    assert_refused(
        emit_compute(&p_fi0, &compute_io(&p_fi0), 2, [16, 1, 1]),
        "permlane unlaunched lane",
        "fi=0 exec=-1 partial compute",
    );

    // 6. Stage::Mesh with hardware_vgprs = Some(6) + fi=0, bound_ctrl=0 targeting undeclared v5 -> "undefined input register"
    let mut mesh_undef = vec![
        0xBE80_0302u32 | (124 << 16), // s_mov_b32 m0, s2
        0xBF90_0009,                  // s_sendmsg 9
        0xD765_0001,                  // v_mbcnt_lo_u32_b32 v1, -1, 0
        (128 << 9) | 193,
    ];
    mesh_undef.extend(permlane(false, 5, 256 + 1, 128, 128, 0));
    mesh_undef.extend([
        0x7E04_0D05, // v_cvt_f32_u32 v2, v5
        0xF800_00CF, // exp pos0, v2, v2, v2, v2
        0x0202_0202,
        S_ENDPGM,
    ]);
    let p_mesh = build(&mesh_undef, false);
    let mesh_root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let mesh_bindings = [(2, SgprBinding::Constant { field: 0, dword: 0 })];
    let mesh_shape = MeshShape {
        group_size: 32,
        max_vertices: 32,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let widths = ParamWidths::default().with_hardware_vgprs(6);
    assert_refused(
        emit_mesh_root_with(
            &p_mesh,
            &no_io(),
            &mesh_root,
            &mesh_bindings,
            mesh_shape,
            MeshOptions::default(),
            &widths,
        ),
        "undefined input register",
        "mesh undeclared v5 fi=0 bc=0",
    );

    // 7. Undefined src0 -> "shuffle source is not defined"
    let mut undef_src0 = vec![V_LSHLREV_V4_2_V0];
    undef_src0.extend(permlane(false, 2, 256 + 3, 128, 128, 1));
    undef_src0.extend(GLOBAL_STORE_V4_V2);
    undef_src0.push(S_ENDPGM);
    let p_undef_src0 = build(&undef_src0, false);
    assert_refused(
        emit_compute(&p_undef_src0, &compute_io(&p_undef_src0), 2, [32, 1, 1]),
        "shuffle source is not defined",
        "undefined src0",
    );
}

fn fragment_exec_words_with_s_b32(
    words: &[u32],
    wave64: bool,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
) -> Result<SpirvModule, ShaderError> {
    let p = build(words, wave64);
    emit_fragment_root(&p, &no_io(), root, bindings)
}

#[test]
fn permlane_p1_partial_compute_and_vertex_fi1() {
    // P1 Compute [5, 1, 1], [17, 1, 1], and wave64 [35, 1, 1] with fi = 1
    // (including bc = 0 on uninitialized v5 -> 0 without reading old_dst).
    for (wave64, lanes, tag) in [
        (false, 5u32, "p1_cs_5"),
        (false, 17u32, "p1_cs_17"),
        (true, 35u32, "p1_cs_35_w64"),
    ] {
        // v1 = v0 + 100
        // v2 = v_permlane16_b32 v1, 0x3210_0123, 0x3210_3210 fi:1 bc:0 (reads launched + unlaunched >= lanes -> 0)
        // v3 = v_permlanex16_b32 v1, 0x7654_3210, 0xFEDC_BA98 fi:1 bc:1 (reads lane ^ 16)
        let mut w = vec![
            0x3408_0084u32, // v_lshlrev_b32 v4, 4, v0 (lane * 16)
            0x4A02_00FF,
            100, // v_add_nc_u32 v1, 100, v0
        ];
        w.extend(smov_lit(12, 0x3210_0123));
        w.extend(smov_lit(13, 0x3210_3210));
        w.extend(permlane(false, 2, 256 + 1, 12, 13, 1)); // fi=1, bc=0
        w.extend(smov_lit(14, 0x7654_3210));
        w.extend(smov_lit(15, 0xFEDC_BA98));
        w.extend(permlane(true, 3, 256 + 1, 14, 15, 3)); // fi=1, bc=1
        w.extend([0xDC70_8000, 0x0000_0204]); // store v2 at +0
        w.extend([0xDC70_8004, 0x0000_0304]); // store v3 at +4
        w.push(S_ENDPGM);

        let program = build(&w, wave64);
        let module = emit_compute(&program, &compute_io(&program), 2, [lanes, 1, 1])
            .unwrap_or_else(|e| panic!("{tag}: emit failed: {e:?}"));
        dump_module(tag, &module.words);
        assert_eq!(
            module.required_subgroup_size,
            Some(if wave64 { 64 } else { 32 })
        );
        assert!(module.uses_subgroup_shuffle);
        assert!(module.uses_subgroup_ballot);

        let mut mem = BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], lanes as usize, &mut mem);
        for lane in 0..lanes {
            let row = lane & !15;
            let in_row = lane & 15;
            let src_p16 = if in_row < 4 {
                row | (3 - in_row)
            } else {
                row | (in_row & 3)
            };
            let want_p16 = if src_p16 < lanes { 100 + src_p16 } else { 0 };
            let src_px16 = lane ^ 16;
            let want_px16 = if src_px16 < lanes { 100 + src_px16 } else { 0 };
            let base = OUT + u64::from(lane * 16);
            assert_eq!(mem[&base], want_p16, "{tag} p16 lane {lane}");
            assert_eq!(mem[&(base + 4)], want_px16, "{tag} px16 lane {lane}");
        }
    }

    // P1 Vertex fi = 1 (wave32 & wave64, 5 and 20 vertices):
    for (wave64, lanes, tag) in [
        (false, 5u32, "p1_vs_5"),
        (false, 20u32, "p1_vs_20"),
        (true, 20u32, "p1_vs_20_w64"),
    ] {
        let mut w = lane_prologue(wave64);
        w.push(0x4A02_00FF);
        w.push(100); // v_add_nc_u32 v1, 100, v0 (Wait: v0 is lane, v1 = lane + 100)
        w.extend(smov_lit(12, 0x7654_3210));
        w.extend(smov_lit(13, 0xFEDC_BA98));
        w.extend(permlane(true, 2, 256 + 1, 12, 13, 1)); // v2 = px16(v1) fi:1
        w.extend(GLOBAL_STORE_V4_V2);
        w.extend(graphics_epilogue(true));
        let (module, got) = run_graphics_stage(tag, true, &w, wave64, lanes);
        assert_eq!(
            module.required_subgroup_size,
            Some(if wave64 { 64 } else { 32 })
        );
        assert!(module.uses_subgroup_shuffle);
        assert!(module.uses_subgroup_ballot);
        for lane in 0..lanes {
            let src = lane ^ 16;
            let want = if src < lanes { 100 + src } else { 0 };
            assert_eq!(got[lane as usize], want, "{tag} lane {lane}");
        }
    }
}

#[test]
fn permlane_p2_fragment_quad_local_fi0_and_fi1_both_exclude_modes() {
    let (root, bindings) = graphics_root();

    // 1. Quad-uniform v_permlane16_b32 (0x1032_1032, fi=1) inside WQM:
    //    must declare GroupNonUniformQuad (68), zero Shuffle/Ballot, required_subgroup_size == None!
    let mut w_unif = vec![
        S_WQM_B64_EXEC_EXEC,
        0xD765_0000, // v_mbcnt_lo_u32_b32 v0, -1, 0
        (128 << 9) | 193,
    ];
    // Compute helper-exact per-lane value from v_interp_mov_f32 / push constant + lane?
    // Wait: v_mbcnt is NOT helper-exact; use v_interp_p2_f32 under WqmWide!
    w_unif.clear();
    w_unif.extend([
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC80C_0100, // v_interp_p1_f32 v3, v0, attr0.y
        0xC80D_0101, // v_interp_p2_f32 v3, v1, attr0.y
    ]);
    w_unif.extend(smov_lit(12, 0x5476_1032));
    w_unif.extend(smov_lit(13, 0xDCFE_98BA));
    w_unif.extend(permlane(false, 4, 256 + 2, 12, 13, 1)); // v4 = p16(v2, [2,3,0,1] per quad) fi:1
    w_unif.extend(smov_lit(12, 0x5555_1111));
    w_unif.extend(smov_lit(13, 0xDDDD_9999));
    w_unif.extend(permlane(false, 5, 256 + 3, 12, 13, 1)); // v5 = lane 1 of each quad (quad-uniform!)
    w_unif.push(S_MOV_B64_EXEC_S14);
    w_unif.extend([0xF800_180F, 0x0504_0302, S_ENDPGM]); // exp mrt0, v2, v3, v4, v5 done vm

    let p_unif = build(&w_unif, false);
    let mut bary_io = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1u8, 1u8)] {
        if let Some((_, val)) = p_unif.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            bary_io.push((
                *val,
                Input::Barycentric {
                    kind: crate::io::Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    let io_bary = Io {
        inputs: bary_io,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let m_unif = emit_fragment_root(&p_unif, &io_bary, &root, &bindings).expect("p2 quad_uniform");
    dump_module("permlane_p2_quad_uniform", &m_unif.words);
    assert_eq!(m_unif.required_subgroup_size, None);
    assert!(!m_unif.uses_subgroup_shuffle);
    assert!(!m_unif.uses_subgroup_ballot);
    let ops = opcodes(&m_unif.words);
    assert!(
        instructions(&m_unif.words)
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 68),
        "must declare GroupNonUniformQuad"
    );
    assert!(
        ops.contains(&365),
        "must emit OpGroupNonUniformQuadBroadcast"
    );
    assert!(
        !ops.contains(&345),
        "must NOT emit OpGroupNonUniformShuffle"
    );
    assert!(!ops.contains(&339), "must NOT emit OpGroupNonUniformBallot");

    // 2 quads (8 lanes): quad 0 lane 0 covered (helpers 1,2,3); quad 1 lanes 4,5 covered (helpers 6,7).
    let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = (0..8u32)
        .map(|lane| {
            let x = (10.0 + lane as f32).to_bits();
            let y = (20.0 + lane as f32).to_bits();
            vec![(30, 0, [x, y, 0, 0])]
        })
        .collect();
    for exclude in [false, true] {
        for (lane, want_v4, want_v5) in
            [(0usize, 12.0f32, 21.0f32), (4, 16.0, 25.0), (5, 17.0, 25.0)]
        {
            let mut images = WaveImages::default();
            let out = eval_spirv_stage_wave_images_with(
                &m_unif.words,
                &[],
                &mut BTreeMap::new(),
                &lane_inputs,
                &mut images,
                FragmentSimConfig {
                    helper_mask: !(1u64 << lane),
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            // Covered target lane exports exact swapped/quad-broadcast helper values!
            let mrt = &out[&(30, 0)];
            assert_eq!(
                f32::from_bits(mrt[2]),
                want_v4,
                "exclude={exclude} lane{lane} v4"
            );
            assert_eq!(
                f32::from_bits(mrt[3]),
                want_v5,
                "exclude={exclude} lane{lane} v5"
            );
        }
        let mut images = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_unif.words,
            &[],
            &mut BTreeMap::new(),
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1100_1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let mrt = &out[&(30, 0)];
        assert_eq!(
            f32::from_bits(mrt[2]),
            17.0,
            "exclude={exclude} multi last5 v4"
        );
        assert_eq!(
            f32::from_bits(mrt[3]),
            25.0,
            "exclude={exclude} multi last5 v5"
        );
    }

    // 2. Quad-distinct v_permlane16_b32 (s1 = 0x7654_1032, s2 = 0xFEDC_98BA, fi=1 & fi=0 inside WQM)
    //    plus fi=0 under HelperOff with uses_exec=false (unfaithful src0, bc=0 and bc=1)!
    let mut w_dist = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
    ];
    w_dist.extend(smov_lit(12, 0x7654_1032)); // quad 0: [2,3,0,1], quad 1: [4,5,6,7]
    w_dist.extend(smov_lit(13, 0xFEDC_98BA)); // quad 2: [10,11,8,9], quad 3: [12,13,14,15]
    w_dist.extend(permlane(false, 4, 256 + 2, 12, 13, 1)); // v4 = fi:1 quad-distinct
    w_dist.extend(permlane(false, 5, 256 + 2, 12, 13, 2)); // v5 = fi:0 inside WQM (reads helpers!)
    w_dist.push(S_MOV_B64_EXEC_S14);
    // HelperOff fi=0 on unfaithful v6 = 999.0 (written under HelperOff), old v7 = 77.0, old v8 = 88.0:
    w_dist.extend([0x7E0C_02FF, 999.0f32.to_bits()]); // v_mov_b32 v6, 999.0
    w_dist.extend([0x7E0E_02FF, 77.0f32.to_bits()]); // v_mov_b32 v7, 77.0
    w_dist.extend([0x7E10_02FF, 88.0f32.to_bits()]); // v_mov_b32 v8, 88.0
    w_dist.extend(permlane(false, 7, 256 + 6, 12, 13, 0)); // fi=0 bc=0 -> keeps 77.0 when source is helper!
    w_dist.extend(permlane(false, 8, 256 + 6, 12, 13, 2)); // fi=0 bc=1 -> selects 0.0 when source is helper!
    w_dist.extend([0xF800_180F, 0x0807_0504, S_ENDPGM]);

    let p_dist = build(&w_dist, false);
    let mut bary_dist = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1u8, 1u8)] {
        if let Some((_, val)) = p_dist.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            bary_dist.push((
                *val,
                Input::Barycentric {
                    kind: crate::io::Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    let io_dist = Io {
        inputs: bary_dist,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let m_dist = emit_fragment_root(&p_dist, &io_dist, &root, &bindings).expect("p2 quad_distinct");
    dump_module("permlane_p2_quad_distinct", &m_dist.words);
    assert_eq!(m_dist.required_subgroup_size, Some(32));
    assert!(!m_dist.uses_subgroup_shuffle);
    assert!(!m_dist.uses_subgroup_ballot);

    for exclude in [false, true] {
        // Lane 0 (quad 0, helpers 1,2,3): reads helper lane 2 -> v4=12.0, v5=12.0, v7=77.0, v8=0.0.
        let out0 = eval_spirv_stage_wave_images_with(
            &m_dist.words,
            &[],
            &mut BTreeMap::new(),
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: !(1u64 << 0),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let mrt0 = &out0[&(30, 0)];
        assert_eq!(f32::from_bits(mrt0[0]), 12.0, "exclude={exclude} lane0 v4");
        assert_eq!(f32::from_bits(mrt0[1]), 12.0, "exclude={exclude} lane0 v5");
        assert_eq!(f32::from_bits(mrt0[2]), 77.0, "exclude={exclude} lane0 v7");
        assert_eq!(f32::from_bits(mrt0[3]), 0.0, "exclude={exclude} lane0 v8");

        // Lane 4 (quad 1, identity, helpers 5,6,7): reads lane 4 -> v4=14.0, v5=14.0, v7=999.0, v8=999.0.
        let out4 = eval_spirv_stage_wave_images_with(
            &m_dist.words,
            &[],
            &mut BTreeMap::new(),
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: !(1u64 << 4),
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let mrt4 = &out4[&(30, 0)];
        assert_eq!(f32::from_bits(mrt4[0]), 14.0, "exclude={exclude} lane4 v4");
        assert_eq!(f32::from_bits(mrt4[1]), 14.0, "exclude={exclude} lane4 v5");
        assert_eq!(f32::from_bits(mrt4[2]), 999.0, "exclude={exclude} lane4 v7");
        assert_eq!(f32::from_bits(mrt4[3]), 999.0, "exclude={exclude} lane4 v8");
    }

    // 3. Straight-line Fragment (`uses_exec = false`) quad-local fi = 0 with EFEM:
    let mut w_no_exec = vec![
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0x7E08_02FF,
        55.0f32.to_bits(), // v4 = 55.0
    ];
    w_no_exec.extend(smov_lit(12, 0x5476_1032));
    w_no_exec.extend(smov_lit(13, 0xDCFE_98BA));
    w_no_exec.extend(permlane(false, 4, 256 + 2, 12, 13, 0)); // fi=0, bc=0
    w_no_exec.extend([0xF800_180F, 0x0404_0404, S_ENDPGM]);
    let p_no_exec = build(&w_no_exec, false);
    let mut bary_ne = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1u8, 1u8)] {
        if let Some((_, val)) = p_no_exec.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            bary_ne.push((
                *val,
                Input::Barycentric {
                    kind: crate::io::Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    let m_no_exec = emit_fragment_root(
        &p_no_exec,
        &Io {
            inputs: bary_ne,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        },
        &root,
        &bindings,
    )
    .expect("p2 straight-line fi=0");
    dump_module("permlane_p2_no_exec_fi0", &m_no_exec.words);
    assert_eq!(m_no_exec.required_subgroup_size, None);
    assert!(!m_no_exec.uses_subgroup_shuffle);
    assert!(!m_no_exec.uses_subgroup_ballot);
    for exclude in [false, true] {
        for (lane, label) in [(0usize, "lane0"), (4usize, "lane4")] {
            let mut images = WaveImages::default();
            let out = eval_spirv_stage_wave_images_with(
                &m_no_exec.words,
                &[],
                &mut BTreeMap::new(),
                &lane_inputs,
                &mut images,
                FragmentSimConfig {
                    helper_mask: !(1u64 << lane),
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            let mrt = &out[&(30, 0)];
            assert_eq!(
                f32::from_bits(mrt[0]),
                55.0,
                "no_exec exclude={exclude} {label}"
            );
        }
    }
}

#[test]
fn permlane_p3_helper_uniform_const_and_sgpr_both_exclude_modes() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];

    // 1. Constant K = 42.0 under WqmWide, followed by HelperOff write (v_mov v6, v0)
    //    and cross-quad v_permlanex16_b32 + cross-quad v_permlane16_b32 (fi = 1).
    let mut w_const = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E0C_02FF,
        42.0f32.to_bits(), // v_mov_b32 v6, 42.0 (under WqmWide -> helper_uniform = Const(42.0))
        S_MOV_B64_EXEC_S14, // restore HelperOff
        0xD765_0000,
        (128 << 9) | 193, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0x7E0C_0D00,      // v_cvt_f32_u32 v6, v0 (HelperOff -> helpers keep 42.0!)
    ];
    w_const.extend(smov_lit(12, 0x7654_3210));
    w_const.extend(smov_lit(13, 0xFEDC_BA98));
    w_const.extend(permlane(true, 7, 256 + 6, 12, 13, 1)); // v7 = px16(v6) fi:1 (unlaunched -> 42.0)
    w_const.extend(smov_lit(10, 0x1111_1111));
    w_const.extend(permlane(false, 8, 256 + 6, 10, 10, 1)); // v8 = p16(v6, lane 1) fi:1 (helper -> 42.0)
    w_const.extend(permlane(false, 9, 256 + 6, 128, 128, 1)); // v9 = p16(v6, lane 0) fi:1 (covered -> 0.0)
    w_const.extend([0xF800_180F, 0x0908_0706, S_ENDPGM]);

    let p_const = build(&w_const, false);
    let m_const = emit_fragment_root(&p_const, &no_io(), &root, &bindings).expect("p3 const");
    dump_module("permlane_p3_const", &m_const.words);
    assert_eq!(m_const.required_subgroup_size, Some(32));
    assert!(m_const.uses_subgroup_shuffle);
    assert!(m_const.uses_subgroup_ballot);

    for exclude in [false, true] {
        for (lane, want_v6, want_v9) in [(0usize, 0.0f32, 0.0f32), (4usize, 4.0f32, 0.0f32)] {
            // Covered target lane in an 8-lane wave (other lanes helpers): v7 (unlaunched)=42.0,
            // v8 (helper lane 1)=42.0, v9 (covered lane 0)=0.0 (only covered when lane==0, else helper=42.0!).
            let helper_mask = if lane == 4 { 0b1110_1110 } else { !(1u64 << 0) };
            let out = eval_spirv_stage_wave_with(
                &m_const.words,
                &[99.0f32.to_bits()],
                8,
                &mut BTreeMap::new(),
                &[],
                FragmentSimConfig {
                    helper_mask,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            let mrt = &out[&(30, 0)];
            assert_eq!(
                f32::from_bits(mrt[0]),
                want_v6,
                "const exclude={exclude} l{lane} v6"
            );
            assert_eq!(
                f32::from_bits(mrt[1]),
                42.0,
                "const exclude={exclude} l{lane} v7"
            );
            assert_eq!(
                f32::from_bits(mrt[2]),
                42.0,
                "const exclude={exclude} l{lane} v8"
            );
            assert_eq!(
                f32::from_bits(mrt[3]),
                want_v9,
                "const exclude={exclude} l{lane} v9"
            );
        }
    }

    // 2. Uniform SGPR K (push constant s0) under WqmWide + HelperOff loop phi preservation:
    //    B0: s_mov s14, exec ; s_wqm exec, exec ; v_mov v6, s0 ; s_mov exec, s14 ; s_mov s12, 0
    //    B1 (loop): v_add_f32 v6, v6, 1.0 (HelperOff!) ; s_addk_i32 s12, 1 ; s_cmp_lt_u32 s12, 2 ; s_cbranch_scc1 B1
    //    B2: v_permlane16_b32 v8, v6, 0x1111_1111, 0x1111_1111 fi:1 ; exp
    let mut w_sgpr = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E0C_0200,        // v_mov_b32 v6, s0 (uniform SGPR SSA K!)
        S_MOV_B64_EXEC_S14, // HelperOff
        0xBE8C_0380,        // s_mov_b32 s12, 0
        // loop header (word 5):
        0x060C_0CF2, // v_add_f32 v6, 1.0, v6 (HelperOff -> helpers stay s0!)
        0xB78C_0001, // s_addk_i32 s12, 1
        0xBF0A_820C, // s_cmp_lt_u32 s12, 2
        0xBF85_FFFC, // s_cbranch_scc1 -> word 5 (-4)
    ];
    w_sgpr.extend(smov_lit(10, 0x1111_1111));
    w_sgpr.extend(permlane(false, 8, 256 + 6, 10, 10, 1)); // reads helper lane 1 -> s0!
    w_sgpr.extend(permlane(false, 9, 256 + 6, 128, 128, 1)); // reads covered lane 0 -> s0 + 2.0!
    w_sgpr.extend([0xF800_180F, 0x0908_0806, S_ENDPGM]);

    let p_sgpr = build(&w_sgpr, false);
    let m_sgpr = emit_fragment_root(&p_sgpr, &no_io(), &root, &bindings).expect("p3 sgpr loop");
    dump_module("permlane_p3_sgpr_loop", &m_sgpr.words);
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_with(
            &m_sgpr.words,
            &[15.0f32.to_bits()],
            4,
            &mut BTreeMap::new(),
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let mrt = &out[&(30, 0)];
        assert_eq!(f32::from_bits(mrt[0]), 17.0, "sgpr exclude={exclude} v6");
        assert_eq!(f32::from_bits(mrt[1]), 15.0, "sgpr exclude={exclude} v8");
        assert_eq!(f32::from_bits(mrt[3]), 17.0, "sgpr exclude={exclude} v9");
    }
}

#[test]
fn permlane_exec_classes_wave32_and_s_andn2_wrexec_parity() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];

    // 1. Wave32 WqmWide parity: s_cselect_b32, s_and_b32(..., -1), s_xor_b32(..., 0),
    //    s_andn2_b32(..., 0) preserve WqmWide so quad-local fi:1 v_permlane16_b32 translates;
    //    s_or_b32(..., -1), s_xor_b32(..., -1), s_cselect_b32(wqm, -1) become Unsafe -> "permlane helper lane".
    let sop1 =
        |op: u32, sdst: u32, ssrc0: u32| -> u32 { 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0 };
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| -> u32 {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    for (label, sop_op, const_code, ok) in [
        ("b32_and_m1", 0x0Eu32, 193u32, true),
        ("b32_xor_0", 0x12, 128, true),
        ("b32_andn2_0", 0x14, 128, true),
        ("b32_cselect_self", 0x0A, 126, true),
        ("b32_and_s0", 0x0E, 0, false),
        ("b32_andn2_s0", 0x14, 0, false),
        ("b32_cselect_s14", 0x0A, 14, false),
    ] {
        let mut w = vec![sop1(0x03, 14, 126), sop1(0x09, 126, 126)]; // s_mov s14, exec_lo; s_wqm_b32 exec_lo, exec_lo
        if sop_op == 0x0A {
            w.push(0xBF01_8000); // s_cmp_lg_u32 s0, 0
        }
        w.push(sop2(sop_op, 126, 126, const_code));
        w.extend([0x7E04_02F4]); // v_mov_b32 v2, 2.0
        w.extend(smov_lit(12, 0x5476_1032));
        w.extend(smov_lit(13, 0xDCFE_98BA));
        w.extend(permlane(false, 3, 256 + 2, 12, 13, 1)); // quad-local fi:1
        w.extend(graphics_epilogue(false));
        let res = fragment_exec_words_with_s_b32(&w, false, &root, &bindings);
        if ok {
            let m = res.unwrap_or_else(|e| panic!("wave32 WqmWide {label}: {e:?}"));
            dump_module(&format!("permlane_w32_wqm_{label}"), &m.words);
        } else {
            match res {
                Err(ShaderError::Unsupported { what, .. }) => {
                    assert_eq!(what, "permlane helper lane", "{label}");
                }
                other => panic!("{label}: expected permlane helper lane, got {other:?}"),
            }
        }
    }

    // 2. HelperOff parity:
    //    - wave32: s_andn2_b32(exec_lo, s0), s_and_b32(s0, 0), s_cselect_b32(exec_lo, 0),
    //      s_andn1_wrexec_b32(s0), s_andn2_wrexec_b32(exec_lo) preserve HelperOff
    //    - wave64: s_andn2_b64(exec, s[0:1]) (non-zero src1!), s_andn1_wrexec_b64(s[0:1]),
    //      s_andn2_wrexec_b64(exec) preserve HelperOff
    //    Proved by cross-quad fi=0 v_permlanex16_b32 (allowed ONLY under HelperOff!).
    for (label, wave64, prep) in [
        (
            "w32_andn2_nonzero",
            false,
            vec![sop2(0x14, 126, 126, 0)], // s_andn2_b32 exec_lo, exec_lo, s0
        ),
        (
            "w32_and_zero",
            false,
            vec![sop2(0x0E, 126, 0, 128)], // s_and_b32 exec_lo, s0, 0
        ),
        (
            "w32_cselect_zero",
            false,
            vec![0xBF01_8000, sop2(0x0A, 126, 126, 128)], // s_cselect_b32 exec_lo, exec_lo, 0
        ),
        (
            "w32_andn1_wrexec",
            false,
            vec![sop1(0x09, 14, 126), sop1(0x46, 15, 14)], // s_wqm_b32 s14, exec_lo; s_andn1_wrexec_b32 s15, s14
        ),
        (
            "w32_andn2_wrexec",
            false,
            vec![
                sop1(0x03, 14, 126),  // s_mov_b32 s14, exec_lo (HelperOff)
                sop1(0x09, 126, 126), // s_wqm_b32 exec_lo, exec_lo (WqmWide)
                sop1(0x47, 15, 14),   // s_andn2_wrexec_b32 s15, s14 (s14 in HelperOff!)
            ],
        ),
        (
            "w64_andn2_nonzero",
            true,
            vec![sop1(0x0A, 14, 126), sop2(0x15, 126, 126, 14)], // s_wqm_b64 s[14:15], exec; s_andn2_b64 exec, exec, s[14:15]
        ),
        (
            "w64_andn1_wrexec",
            true,
            vec![sop1(0x0A, 14, 126), sop1(0x39, 16, 14)], // s_wqm_b64 s[14:15], exec; s_andn1_wrexec_b64 s[16:17], s[14:15]
        ),
        (
            "w64_andn2_wrexec",
            true,
            vec![
                S_MOV_B64_S14_EXEC,
                S_WQM_B64_EXEC_EXEC,
                sop1(0x3A, 16, 14), // s_andn2_wrexec_b64 s[16:17], s[14:15] (s14 in HelperOff!)
            ],
        ),
    ] {
        let mut w = vec![0x7E04_02F2u32]; // v_mov_b32 v2, 1.0
        w.extend(prep);
        w.extend(smov_lit(12, 0x7654_3210));
        w.extend(smov_lit(13, 0xFEDC_BA98));
        w.extend(permlane(true, 3, 256 + 2, 12, 13, 2)); // cross-quad fi:0 (requires HelperOff!)
        w.extend(graphics_epilogue(false));
        let m = fragment_exec_words_with_s_b32(&w, wave64, &root, &bindings)
            .unwrap_or_else(|e| panic!("HelperOff {label}: {e:?}"));
        dump_module(&format!("permlane_helper_off_{label}"), &m.words);
    }
}

#[test]
fn demo_permlane_shaders_mirror_and_verify() {
    // Mirror of every new hand-encoded shader in gfxstage/permlane.rs:
    // 1. Compute [5, 1, 1] P1
    let mut cs_w = vec![0x3408_0084u32, 0x4A02_00FF, 100];
    cs_w.extend(smov_lit(12, 0x3210_0123));
    cs_w.extend(smov_lit(13, 0x3210_3210));
    cs_w.extend(permlane(false, 2, 256 + 1, 12, 13, 1));
    cs_w.extend(smov_lit(14, 0x7654_3210));
    cs_w.extend(smov_lit(15, 0xFEDC_BA98));
    cs_w.extend(permlane(true, 3, 256 + 1, 14, 15, 1));
    cs_w.extend(smov_lit(10, 0x3210_5555));
    cs_w.extend(permlane(false, 5, 256 + 1, 10, 13, 1));
    cs_w.extend([
        0xDC70_8000,
        0x0000_0204,
        0xDC70_8004,
        0x0000_0304,
        0xDC70_8008,
        0x0000_0504,
        S_ENDPGM,
    ]);
    let cs_prog = build(&cs_w, false);
    let cs_mod = emit_compute(&cs_prog, &compute_io(&cs_prog), 2, [5, 1, 1]).expect("demo cs p1");
    dump_module("demo_permlane_cs_p1", &cs_mod.words);
    let mut cs_mem = BTreeMap::new();
    eval_spirv_wave(&cs_mod.words, &[OUT as u32, 0], 5, &mut cs_mem);
    for lane in 0..5u32 {
        let base = OUT + u64::from(lane * 16);
        let want_v2 = if lane < 4 { 100 + (3 - lane) } else { 100 };
        let want_v5 = if lane < 4 { 0 } else { 100 };
        assert_eq!(cs_mem[&base], want_v2);
        assert_eq!(cs_mem[&(base + 4)], 0);
        assert_eq!(cs_mem[&(base + 8)], want_v5);
    }

    // 2. Vertex P1
    let mut vs_w = vec![0x7E0C_0280u32, 0x7E0E_02F2]; // v6 = 0.0, v7 = 1.0
    vs_w.extend(smov_lit(12, 0x0000_0111));
    vs_w.extend(smov_lit(13, 0x0000_0333));
    vs_w.extend(permlane(false, 4, 256 + 2, 12, 128, 1)); // v4 = px[1]
    vs_w.extend(permlane(false, 5, 256 + 2, 13, 128, 1)); // v5 = px[3] -> 0.0
    vs_w.extend([
        0xF800_00CF,
        0x0706_0100, // exp pos0, v0, v1, v6, v7
        0xF800_020F,
        0x0606_0302, // exp param0, v2, v3, v6, v6
        0xF800_0A1F,
        0x0606_0504, // exp param1, v4, v5, v6, v6 done
        S_ENDPGM,
    ]);
    let vs_prog = build(&vs_w, false);
    let mut vs_inputs = Vec::new();
    for (r, row, chan) in [(0u8, 0u8, 0u8), (1, 0, 1), (2, 1, 0), (3, 1, 1)] {
        if let Some((_, val)) = vs_prog.inputs.iter().find(|(reg, _)| *reg == Reg::V(r)) {
            vs_inputs.push((*val, Input::Attribute { row, channel: chan }));
        }
    }
    let vs_io = Io {
        inputs: vs_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let empty_root = RootBlock::layout(&[], false).expect("root");
    let vs_mod = emit_vertex_root(&vs_prog, &vs_io, &empty_root, &[], VertexOptions::default())
        .expect("demo vs p1");
    dump_module("demo_permlane_vs_p1", &vs_mod.words);
    assert!(vs_mod.uses_subgroup_shuffle && vs_mod.uses_subgroup_ballot);
    let vs_lane_inputs = vec![
        vec![
            (30, 0, [0, 0, 0, 0]),
            (30, 1, [12.1f32.to_bits(), 8.1f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [0, 0, 0, 0]),
            (30, 1, [12.95f32.to_bits(), 8.1f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [0, 0, 0, 0]),
            (30, 1, [12.1f32.to_bits(), 8.95f32.to_bits(), 0, 0]),
        ],
    ];
    let vs_out = eval_spirv_stage_wave_images_with(
        &vs_mod.words,
        &[],
        &mut BTreeMap::new(),
        &vs_lane_inputs,
        &mut WaveImages::default(),
        FragmentSimConfig::default(),
    );
    assert_eq!(f32::from_bits(vs_out[&(30, 1)][0]), 12.95);
    assert_eq!(f32::from_bits(vs_out[&(30, 1)][1]), 0.0);

    // 3. Fragment quad-uniform P2 (Draw 3) + Fragment P2-distinct + P3 (Draw 4)
    let mut fs_p2_w = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v2 = px
        0xC809_0001,
        0xC80C_0100, // v3 = py
        0xC80D_0101,
        0xC812_0402, // v_interp_mov_f32 v4, attr1.x, p0
        0xC816_0502, // v_interp_mov_f32 v5, attr1.y, p0
    ];
    fs_p2_w.extend(smov_lit(12, 0x5555_1111));
    fs_p2_w.extend(smov_lit(13, 0xDDDD_9999));
    fs_p2_w.extend(permlane(false, 6, 256 + 2, 12, 13, 1)); // v6 = px[1] = 13.5
    fs_p2_w.extend(smov_lit(12, 0x6666_2222));
    fs_p2_w.extend(smov_lit(13, 0xEEEE_AAAA));
    fs_p2_w.extend(permlane(false, 7, 256 + 3, 12, 13, 2)); // v7 = py[2] = 9.5 (fi:0 in WQM)
    fs_p2_w.push(S_MOV_B64_EXEC_S14);
    fs_p2_w.extend([0xF800_180F, 0x0504_0706, S_ENDPGM]);
    let fs_p2_prog = build(&fs_p2_w, false);
    let fs_p2_io = Io {
        inputs: fs_p2_prog
            .inputs
            .iter()
            .filter_map(|&(r, val)| match r {
                Reg::V(0) => Some((
                    val,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                )),
                Reg::V(1) => Some((
                    val,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                )),
                _ => None,
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fs_p2_mod =
        emit_fragment_root(&fs_p2_prog, &fs_p2_io, &empty_root, &[]).expect("demo fs p2");
    dump_module("demo_permlane_fs_p2", &fs_p2_mod.words);
    assert_eq!(fs_p2_mod.required_subgroup_size, None);
    assert!(!fs_p2_mod.uses_subgroup_shuffle);
    assert!(!fs_p2_mod.uses_subgroup_ballot);

    let fs_lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = (0..4u32)
        .map(|l| {
            let px = (12.5 + (l & 1) as f32).to_bits();
            let py = (8.5 + (l >> 1) as f32).to_bits();
            vec![
                (30, 0, [px, py, 0, 0]),
                (30, 1, [12.95f32.to_bits(), 0.0f32.to_bits(), 0, 0]),
            ]
        })
        .collect();
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_images_with(
            &fs_p2_mod.words,
            &[],
            &mut BTreeMap::new(),
            &fs_lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let mrt = &out[&(30, 0)];
        assert_eq!(f32::from_bits(mrt[0]), 13.5);
        assert_eq!(f32::from_bits(mrt[1]), 9.5);
        assert_eq!(f32::from_bits(mrt[2]), 12.95);
        assert_eq!(f32::from_bits(mrt[3]), 0.0);
    }

    // 4. Fragment P2 quad-distinct + P3 helper_uniform(42.0) (Draw 4)
    let mut fs_p3_w = vec![
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v2 = px
        0xC809_0001,
        0x7E0A_02FF,
        42.0f32.to_bits(), // v5 = 42.0 under WqmWide
    ];
    fs_p3_w.extend(smov_lit(12, 0x7654_2301));
    fs_p3_w.extend(smov_lit(13, 0xFEDC_98BA));
    fs_p3_w.extend(permlane(false, 6, 256 + 2, 12, 13, 1)); // quad-distinct P2 -> 13.5
    fs_p3_w.push(S_MOV_B64_EXEC_S14); // HelperOff
    fs_p3_w.extend([0x7E0A_02FF, 100.0f32.to_bits()]); // v5 = 100.0 on covered lane 0
    fs_p3_w.extend(smov_lit(14, 0x7654_3210));
    fs_p3_w.extend(smov_lit(15, 0xFEDC_BA98));
    fs_p3_w.extend(permlane(true, 7, 256 + 5, 14, 15, 1)); // P3 unlaunched -> 42.0
    fs_p3_w.extend(smov_lit(10, 0x1111_1111));
    fs_p3_w.extend(permlane(false, 8, 256 + 5, 10, 10, 1)); // P3 helper lane 1 -> 42.0
    fs_p3_w.extend(permlane(false, 9, 256 + 5, 128, 128, 1)); // P3 covered lane 0 -> 100.0
    fs_p3_w.extend([0xF800_180F, 0x0908_0706, S_ENDPGM]);
    let fs_p3_prog = build(&fs_p3_w, false);
    let fs_p3_io = Io {
        inputs: fs_p3_prog
            .inputs
            .iter()
            .filter_map(|&(r, val)| match r {
                Reg::V(0) => Some((
                    val,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                )),
                Reg::V(1) => Some((
                    val,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                )),
                _ => None,
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fs_p3_mod =
        emit_fragment_root(&fs_p3_prog, &fs_p3_io, &empty_root, &[]).expect("demo fs p3");
    dump_module("demo_permlane_fs_p3", &fs_p3_mod.words);
    assert_eq!(fs_p3_mod.required_subgroup_size, Some(32));
    assert!(fs_p3_mod.uses_subgroup_shuffle && fs_p3_mod.uses_subgroup_ballot);
    for exclude in [false, true] {
        let out = eval_spirv_stage_wave_images_with(
            &fs_p3_mod.words,
            &[],
            &mut BTreeMap::new(),
            &fs_lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        let mrt = &out[&(30, 0)];
        assert_eq!(f32::from_bits(mrt[0]), 13.5);
        assert_eq!(f32::from_bits(mrt[1]), 42.0);
        assert_eq!(f32::from_bits(mrt[2]), 42.0);
        assert_eq!(f32::from_bits(mrt[3]), 100.0);
    }

    // 5. Mirror of `gfxstage --permlane` Fragment `set.inactive` (`s_or_saveexec -1`
    // wave sum via `permlane16` + `permlanex16`, and `s_not` `+Inf` via `v_min_f32_dpp`)
    let mut fs_si_w = vec![
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC824_0100, // v_interp_p1_f32 v9, v0, attr0.y
        0xC825_0101, // v_interp_p2_f32 v9, v1, attr0.y
        0xBE8E_3DC1, // s_or_saveexec_b32 s14, -1
        0x7E06_0280, // v_mov_b32 v3, 0
        0xBEFE_030E, // s_mov_b32 exec_lo, s14
        0x0606_0702, // v_add_f32 v3, v2, v3
        0x7E0A_0280, // v_mov_b32 v5, 0
    ];
    for lane in 0..16u32 {
        let sel = lane * 0x1111_1111;
        fs_si_w.extend(smov_lit(12, sel));
        fs_si_w.extend(permlane(false, 4, 256 + 3, 12, 12, 1));
        fs_si_w.push(0x060A_0B04); // v_add_f32 v5, v4, v5
        fs_si_w.extend(permlane(true, 4, 256 + 3, 12, 12, 1));
        fs_si_w.push(0x060A_0B04); // v_add_f32 v5, v4, v5
    }
    fs_si_w.extend([
        0x7E0E_0302, // v_mov_b32 v7, v2
        0x7E10_02FF,
        5.0f32.to_bits(), // v8 = 5.0 (old_dst)
        0xBE8E_037E,      // s_mov_b32 s14, exec_lo
        0xBEFE_077E,      // s_not_b32 exec_lo, exec_lo
        0x7E0E_02FF,
        f32::INFINITY.to_bits(), // v7 = +Inf on helpers + unlaunched
        0xBEFE_030E,             // s_mov_b32 exec_lo, s14
        0x1E10_04FA,             // v_min_f32_dpp v8, v7, v2 row_shl:1 bound_ctrl:0 fi:1
        dpp16_ext(0x101, 0xF, 0xF, false, true, 7),
        0x1014_12FF,
        64.0f32.to_bits(), // v_mul_f32 v10, 64.0, v9
        0x0614_1502,       // v_add_f32 v10, v2, v10
        0x7E1A_050A,       // v_readfirstlane_b32 s13, v10
        0x7E16_020D,       // v_mov_b32 v11, s13
        0xF800_180F,
        0x0B03_0805, // exp mrt0, v5, v8, v3, v11 done compr=0 vm=1
        S_ENDPGM,
    ]);
    let fs_si_prog = build(&fs_si_w, false);
    let fs_si_io = Io {
        inputs: fs_si_prog
            .inputs
            .iter()
            .filter_map(|&(r, val)| match r {
                Reg::V(0) => Some((
                    val,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                )),
                Reg::V(1) => Some((
                    val,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                )),
                _ => None,
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let fs_si_mod =
        emit_fragment_root(&fs_si_prog, &fs_si_io, &empty_root, &[]).expect("demo fs set.inactive");
    dump_module("demo_permlane_fs_set_inactive", &fs_si_mod.words);
    assert_eq!(fs_si_mod.required_subgroup_size, Some(32));
    assert!(fs_si_mod.uses_subgroup_shuffle && fs_si_mod.uses_subgroup_ballot);

    // 1-quad (1 covered pixel, 3 helpers with garbage inputs) & 2-quad (4 covered, 4 helpers).
    for (label, helper_mask, xy_vals, want_sum, want_min, want_tag) in [
        (
            "1quad",
            0b1110u64,
            vec![(12.5f32, 8.5f32), (99.0, 99.0), (88.0, 88.0), (77.0, 77.0)],
            12.5f32,
            12.5f32,
            8.5f32 * 64.0 + 12.5,
        ),
        (
            "2quad",
            0b1110_1000u64,
            vec![
                (8.5f32, 8.5f32),
                (9.5, 8.5),
                (8.5, 9.5),
                (99.0, 99.0),
                (10.5, 8.5),
                (77.0, 77.0),
                (66.0, 66.0),
                (55.0, 55.0),
            ],
            37.0f32,
            10.5f32,
            8.5f32 * 64.0 + 8.5,
        ),
    ] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = xy_vals
            .iter()
            .map(|&(px, py)| vec![(30, 0, [px.to_bits(), py.to_bits(), 0, 0])])
            .collect();
        for exclude in [false, true] {
            let out = eval_spirv_stage_wave_images_with(
                &fs_si_mod.words,
                &[],
                &mut BTreeMap::new(),
                &lane_inputs,
                &mut WaveImages::default(),
                FragmentSimConfig {
                    helper_mask,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            let mrt = &out[&(30, 0)];
            assert_eq!(mrt.len(), 4, "{label} exclude={exclude}");
            assert_eq!(
                f32::from_bits(mrt[0]),
                want_sum,
                "{label} exclude={exclude} sum"
            );
            assert_eq!(
                f32::from_bits(mrt[1]),
                want_min,
                "{label} exclude={exclude} dpp +Inf min"
            );
            assert_eq!(
                f32::from_bits(mrt[3]),
                want_tag,
                "{label} exclude={exclude} subgroup tag"
            );
        }
    }
}

#[test]
fn slice6_set_inactive_permlane_fragment_vertex_and_compute() {
    let empty_root = RootBlock::layout(&[], false).expect("root");
    let vop1_mov =
        |dst: u32, src0: u32| -> u32 { 0x7E00_0200 | ((dst & 0xFF) << 17) | (src0 & 0x1FF) };
    let vop2 = |op: u32, dst: u32, src0: u32, vsrc1: u32| -> u32 {
        (op << 25) | ((dst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
    };
    let s_mov_b32 =
        |sdst: u32, src0: u32| -> u32 { 0xBE80_0300 | ((sdst & 0x7F) << 16) | (src0 & 0xFF) };
    let s_mov_b64 =
        |sdst: u32, src0: u32| -> u32 { 0xBE80_0400 | ((sdst & 0x7F) << 16) | (src0 & 0xFF) };

    // 1. Compute [5, 1, 1] (`wave32` & `wave64`): `s_or_saveexec -1; v_mov v1, K; s_mov exec, s14`
    //    with both inline `K=7` and push-constant SGPR `K` (from `s2`), plus `v_permlane16_b32 fi:1`
    //    and `v_permlanex16_b32 fi:1`. Also verifies untouched `v3` still uses `0` fallback.
    for wave64 in [false, true] {
        let save_or_m1 = if wave64 { 0xBE8E_25C1 } else { 0xBE8E_3DC1 };
        let restore = if wave64 {
            s_mov_b64(126, 14)
        } else {
            s_mov_b32(126, 14)
        };
        let mut w = vec![
            V_LSHLREV_V4_2_V0,
            save_or_m1,
            vop1_mov(1, 128 + 7), // v1 = 7 on all lanes including unlaunched 5..31
            vop1_mov(2, 2),       // v2 = s2 (push constant wave-uniform SGPR)
            restore,
            vop2(0x25, 1, 256, 1), // v1 = v0 + 7 on lanes 0..4, 7 on unlaunched
            vop2(0x25, 2, 256, 2), // v2 = v0 + s2 on lanes 0..4, s2 on unlaunched
            vop2(0x25, 3, 128 + 10, 0), // v3 = 10 + v0 (untouched by set.inactive!)
        ];
        w.extend(smov_lit(12, 0x6666_6666)); // all lanes read lane 6 (unlaunched!)
        w.extend(smov_lit(13, 0x6666_6666));
        w.extend(permlane(false, 5, 256 + 1, 12, 13, 1)); // v5 reads v1[6] = 7
        w.extend(permlane(false, 6, 256 + 2, 12, 13, 1)); // v6 reads v2[6] = s2
        w.extend(permlane(false, 7, 256 + 3, 12, 13, 1)); // v7 reads v3[6] (untouched -> 0)
        w.extend(permlane(true, 8, 256 + 1, 12, 13, 1)); // permlanex16 fi:1 reads v1[22] = 7
        w.extend([
            vop2(0x25, 5, 256 + 5, 6), // v5 += v6
            vop2(0x25, 5, 256 + 5, 7), // v5 += v7 (0)
            vop2(0x25, 5, 256 + 5, 8), // v5 += v8 (= 7 + s2 + 0 + 7)
            0xDC70_8000,
            0x0000_0504, // global_store v4, v5
            S_ENDPGM,
        ]);
        let prog = build(&w, wave64);
        let cs_mod = emit_compute(&prog, &compute_io(&prog), 3, [5, 1, 1])
            .expect("cs set.inactive permlane");
        dump_module(
            &format!("slice6_cs_permlane_w{}", if wave64 { 64 } else { 32 }),
            &cs_mod.words,
        );
        assert!(cs_mod.uses_subgroup_ballot && cs_mod.uses_subgroup_shuffle);
        let mut mem = BTreeMap::new();
        eval_spirv_wave(
            &cs_mod.words,
            &[OUT as u32, (OUT >> 32) as u32, 23],
            5,
            &mut mem,
        );
        for lane in 0..5u64 {
            assert_eq!(
                mem[&(OUT + lane * 4)],
                7 + 23 + 0 + 7,
                "cs w{wave64} lane {lane}"
            );
        }
    }

    // 2. Fragment (`wave32` & `wave64`) 1-quad and 2-quad wave reduction using BOTH
    //    `s_or_saveexec -1` (`K=11` inline & `K=s2` push SGPR) AND `s_not exec, exec` (`K=13`).
    //    Verified across BOTH `exclude_helpers_from_ballot_shuffle = false` AND `true`!
    for wave64 in [false, true] {
        let save_or_m1 = if wave64 { 0xBE8E_25C1 } else { 0xBE8E_3DC1 };
        let save_exec = if wave64 {
            s_mov_b64(14, 126)
        } else {
            s_mov_b32(14, 126)
        };
        let not_exec = if wave64 { 0xBEFE_087E } else { 0xBEFE_077E };
        let restore = if wave64 {
            s_mov_b64(126, 14)
        } else {
            s_mov_b32(126, 14)
        };
        // Output MRT0 = (wave sum of v1 [permlane16 + permlanex16], unlaunched read of SGPR K=s2,
        //                wave sum after `s_not`, own v1)
        let mut w = vec![
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x (bary I -> px)
            0xC809_0001,
            save_or_m1,
            vop1_mov(1, 128), // v1 = 0 (set.inactive const 0)
            vop1_mov(3, 2),   // v3 = s2 (set.inactive SGPR K)
            restore,
            vop2(0x03, 1, 256 + 2, 1), // HelperOff: v1 = px on covered, 0 on helpers/unlaunched
            vop1_mov(4, 256 + 2),      // HelperOff: v4 = px on covered
            save_exec,
            not_exec,
            vop1_mov(4, 128 + 13), // set.inactive via s_not: helpers + unlaunched get int bits 13 -> Wait: float! Use 0.0 for v4!
            restore,
        ];
        // Patch `vop1_mov(4, 128 + 13)` -> `v_mov_b32 v4, 0` (0.0f32) so wave sum of v4 cleanly equals covered sum!
        w[10] = vop1_mov(4, 128);
        w.push(vop1_mov(5, 128)); // v5 = 0.0 (sum of v1)
        w.push(vop1_mov(6, 128)); // v6 = 0.0 (sum of v4 from s_not)
        for lane in 0..8u32 {
            let sel = lane * 0x1111_1111;
            w.extend(smov_lit(12, sel));
            w.extend(permlane(false, 7, 256 + 1, 12, 12, 1));
            w.push(vop2(0x03, 5, 256 + 7, 5));
            w.extend(permlane(true, 7, 256 + 1, 12, 12, 1));
            w.push(vop2(0x03, 5, 256 + 7, 5));

            w.extend(permlane(false, 7, 256 + 4, 12, 12, 1));
            w.push(vop2(0x03, 6, 256 + 7, 6));
            w.extend(permlane(true, 7, 256 + 4, 12, 12, 1));
            w.push(vop2(0x03, 6, 256 + 7, 6));
        }
        w.extend(smov_lit(12, 0xEEEE_EEEE)); // all lanes read lane 14 (unlaunched)
        w.extend(permlane(false, 8, 256 + 3, 12, 12, 1)); // v8 = SGPR K (unlaunched read of v3)
        w.extend([0xF800_180F, 0x0108_0605, S_ENDPGM]);
        let prog = build(&w, wave64);
        let io = Io {
            inputs: prog
                .inputs
                .iter()
                .filter_map(|&(r, val)| match r {
                    Reg::V(0) => Some((
                        val,
                        Input::Barycentric {
                            kind: crate::io::Barycentric::PerspectiveCenter,
                            index: 0,
                        },
                    )),
                    Reg::V(1) => Some((
                        val,
                        Input::Barycentric {
                            kind: crate::io::Barycentric::PerspectiveCenter,
                            index: 1,
                        },
                    )),
                    _ => None,
                })
                .collect(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let fs_mod = emit_stage(&prog, &io, RootMode::Legacy(3), StageConfig::Fragment)
            .expect("fs set.inactive wave64/32");
        dump_module(
            &format!("slice6_fs_permlane_w{}", if wave64 { 64 } else { 32 }),
            &fs_mod.words,
        );
        assert_eq!(
            fs_mod.required_subgroup_size,
            Some(if wave64 { 64 } else { 32 })
        );
        assert!(fs_mod.uses_subgroup_ballot && fs_mod.uses_subgroup_shuffle);

        let sgpr_k = 19.0f32.to_bits();
        for (label, helper_mask, px_vals, want_sum) in [
            ("1quad", 0b1110u64, vec![5.0, 99.0, 88.0, 77.0], 5.0f32),
            (
                "2quad",
                0b1110_1000u64,
                vec![2.0, 3.0, 4.0, 99.0, 6.0, 77.0, 66.0, 55.0],
                15.0f32,
            ),
        ] {
            let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = px_vals
                .iter()
                .map(|&px| vec![(30, 0, [f32::to_bits(px), 0, 0, 0])])
                .collect();
            for exclude in [false, true] {
                let out = eval_spirv_stage_wave_images_with(
                    &fs_mod.words,
                    &[0, 0, sgpr_k],
                    &mut BTreeMap::new(),
                    &lane_inputs,
                    &mut WaveImages::default(),
                    FragmentSimConfig {
                        helper_mask,
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                let mrt = &out[&(30, 0)];
                assert_eq!(
                    f32::from_bits(mrt[0]),
                    want_sum,
                    "w{wave64} {label} ex={exclude} or_saveexec sum"
                );
                assert_eq!(
                    f32::from_bits(mrt[1]),
                    want_sum,
                    "w{wave64} {label} ex={exclude} s_not sum"
                );
                assert_eq!(mrt[2], sgpr_k, "w{wave64} {label} ex={exclude} sgpr K");
            }
        }
    }

    // 3. Vertex (`wave32` & `wave64`) partial wave `s_or_saveexec -1` & `s_not` with `permlane16 fi:1`.
    for wave64 in [false, true] {
        let save_or_m1 = if wave64 { 0xBE8E_25C1 } else { 0xBE8E_3DC1 };
        let save_exec = if wave64 {
            s_mov_b64(14, 126)
        } else {
            s_mov_b32(14, 126)
        };
        let not_exec = if wave64 { 0xBEFE_087E } else { 0xBEFE_077E };
        let restore = if wave64 {
            s_mov_b64(126, 14)
        } else {
            s_mov_b32(126, 14)
        };
        let mut w = lane_prologue(wave64);
        w.extend([
            save_or_m1,
            vop1_mov(1, 128 + 9), // unlaunched = 9
            restore,
            vop2(0x25, 1, 256, 1), // active = lane + 9
            vop1_mov(2, 256),      // active v2 = lane
            save_exec,
            not_exec,
            vop1_mov(2, 128 + 11), // unlaunched = 11 via s_not
            restore,
        ]);
        w.extend(smov_lit(12, 0xEEEE_EEEE));
        w.extend(permlane(false, 3, 256 + 1, 12, 12, 1)); // v3 = 9
        w.extend(permlane(false, 4, 256 + 2, 12, 12, 1)); // v4 = 11
        w.extend(permlane(true, 5, 256 + 1, 12, 12, 1)); // v5 = 9 (permlanex16)
        w.extend([
            vop2(0x25, 2, 256 + 3, 4), // v2 = 9 + 11 = 20
            vop2(0x25, 2, 256 + 2, 5), // v2 = 29
            0xF800_020F,
            0x0202_0202, // exp param0
            0xF800_08CF,
            0x0202_0202, // exp pos0 done
            S_ENDPGM,
        ]);
        let prog = build(&w, wave64);
        let vs_mod = emit_vertex_root(
            &prog,
            &Io::default(),
            &empty_root,
            &[],
            VertexOptions::default(),
        )
        .expect("vs set.inactive permlane");
        dump_module(
            &format!("slice6_vs_permlane_w{}", if wave64 { 64 } else { 32 }),
            &vs_mod.words,
        );
        assert!(vs_mod.uses_subgroup_ballot && vs_mod.uses_subgroup_shuffle);
        let mut mem = BTreeMap::new();
        let out = eval_spirv_stage_wave(&vs_mod.words, &[], 4, &mut mem, &[]);
        assert_eq!(out[&(30, 0)], vec![29; 4], "vs w{wave64}");
    }
}

#[test]
fn slice6_set_inactive_permlane_refusals() {
    let empty_root = RootBlock::layout(&[], false).expect("root");
    let vop1_mov =
        |dst: u32, src0: u32| -> u32 { 0x7E00_0200 | ((dst & 0xFF) << 17) | (src0 & 0x1FF) };
    let vop2 = |op: u32, dst: u32, src0: u32, vsrc1: u32| -> u32 {
        (op << 25) | ((dst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
    };
    let assert_ref =
        |res: Result<SpirvModule, ShaderError>, expected: &'static str, label: &str| match res {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected, "{label}"),
            other => panic!("{label}: expected {expected:?}, got {other:?}"),
        };
    let emit_fs = |words: &[u32]| {
        let p = build(words, false);
        emit_fragment_root(&p, &Io::default(), &empty_root, &[])
    };
    let emit_vs = |words: &[u32]| {
        let p = build(words, false);
        emit_vertex_root(
            &p,
            &Io::default(),
            &empty_root,
            &[],
            VertexOptions::default(),
        )
    };
    let emit_cs5 = |words: &[u32]| {
        let p = build(words, false);
        emit_compute(&p, &compute_io(&p), 3, [5, 1, 1])
    };

    // 1. Full-WWM `s_or_saveexec -1` wrapping non-mov arithmetic
    let mut full_wwm = vec![
        0xBE8E_3DC1,
        vop1_mov(1, 128),
        vop2(0x25, 1, 128 + 1, 1), // non-mov ALU inside fill!
        0xBEFE_030E,
    ];
    full_wwm.extend(permlane(false, 2, 256 + 1, 128, 128, 1));
    full_wwm.extend([0xF800_180F, 0x0202_0202, S_ENDPGM]);
    assert_ref(
        emit_fs(&full_wwm),
        "permlane unlaunched lane",
        "fs full-wwm",
    );
    let mut full_wwm_vs = full_wwm.clone();
    let n = full_wwm_vs.len();
    full_wwm_vs[n - 3] = 0xF800_08CF;
    assert_ref(
        emit_vs(&full_wwm_vs),
        "permlane unlaunched lane",
        "vs full-wwm",
    );
    let mut full_wwm_cs = vec![V_LSHLREV_V4_2_V0];
    full_wwm_cs.extend(&full_wwm[..full_wwm.len() - 3]);
    full_wwm_cs.extend([0xDC70_8000, 0x0000_0204, S_ENDPGM]);
    assert_ref(
        emit_cs5(&full_wwm_cs),
        "permlane unlaunched lane",
        "cs full-wwm",
    );

    // 2. Non-uniform `v_mov v1, v0` inside fill
    let mut non_unif = vec![
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        0xBE8E_3DC1,
        vop1_mov(1, 256),
        0xBEFE_030E,
    ];
    non_unif.extend(permlane(false, 2, 256 + 1, 128, 128, 1));
    non_unif.extend([0xF800_180F, 0x0202_0202, S_ENDPGM]);
    assert_ref(
        emit_fs(&non_unif),
        "permlane unlaunched lane",
        "fs non-uniform v_mov",
    );

    // 3. Branch inside fill
    let mut branch_in_fill = vec![
        0xBE8E_3DC1,
        vop1_mov(1, 128),
        0xBF88_0000, // s_cbranch_execz +0 (branch terminates fill block!)
        vop1_mov(1, 128),
        0xBEFE_030E,
    ];
    branch_in_fill.extend(permlane(false, 2, 256 + 1, 128, 128, 1));
    branch_in_fill.extend([0xF800_180F, 0x0202_0202, S_ENDPGM]);
    assert_ref(
        emit_fs(&branch_in_fill),
        "permlane unlaunched lane",
        "fs branch in fill",
    );

    // 4. Memory load inside fill
    let mut mem_in_fill = vec![
        V_LSHLREV_V4_2_V0,
        0xBE8E_3DC1,
        vop1_mov(1, 128),
        0xDC30_8000, // global_load_dword v2, [v4], s[0:1]
        0x0200_0004,
        0xBEFE_030E,
    ];
    mem_in_fill.extend(permlane(false, 3, 256 + 1, 128, 128, 1));
    mem_in_fill.extend([0xDC70_8000, 0x0000_0304, S_ENDPGM]);
    assert_ref(
        emit_cs5(&mem_in_fill),
        "permlane unlaunched lane",
        "cs mem op in fill",
    );

    // 5. `s_not exec, exec` over `WqmWide`
    let mut not_over_wqm = vec![
        0xBE8E_047E, // s_mov_b64 s14, exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec -> WqmWide!
        0xBEFE_087E, // s_not_b64 exec, exec
        vop1_mov(1, 128),
        0xBEFE_040E, // s_mov_b64 exec, s14
    ];
    not_over_wqm.extend(permlane(false, 2, 256 + 1, 128, 128, 1));
    not_over_wqm.extend([0xF800_180F, 0x0202_0202, S_ENDPGM]);
    assert_ref(
        emit_fs(&not_over_wqm),
        "permlane unlaunched lane",
        "fs s_not over WqmWide",
    );

    // 6. Non-uniform WQM overwrite after `set.inactive`
    let mut wqm_overwrite = vec![
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        0xBE8E_3DC1,
        vop1_mov(1, 128),
        0xBEFE_030E,
        0xBE8E_047E,
        0xBEFE_0A7E,
        vop2(0x25, 1, 256, 1), // non-uniform overwrite under WqmWide!
        0xBEFE_040E,
    ];
    wqm_overwrite.extend(permlane(false, 2, 256 + 1, 128, 128, 1));
    wqm_overwrite.extend([0xF800_180F, 0x0202_0202, S_ENDPGM]);
    assert_ref(
        emit_fs(&wqm_overwrite),
        "permlane helper lane",
        "fs wqm overwrite",
    );

    // 7. Conflicting fills across branches before join phi
    let mut conflict_cs = vec![
        V_LSHLREV_V4_2_V0,
        0xBF06_8002, // s_cmp_eq_u32 s2, 0
        0xBF84_0004, // s_cbranch_scc0 else (+4 dwords)
        0xBE8E_3DC1,
        vop1_mov(1, 128 + 1), // then: K = 1
        0xBEFE_030E,
        0xBF82_0003, // s_branch merge (+3 dwords)
        0xBE8E_3DC1,
        vop1_mov(1, 128 + 2), // else: K = 2
        0xBEFE_030E,
    ];
    conflict_cs.extend(permlane(false, 3, 256 + 1, 128, 128, 1));
    conflict_cs.extend([0xDC70_8000, 0x0000_0304, S_ENDPGM]);
    assert_ref(
        emit_cs5(&conflict_cs),
        "permlane unlaunched lane",
        "cs conflicting fills",
    );
}

#[test]
fn permlane_ignores_unused_opsel_upper_bits_and_refuses_modifiers() {
    let empty_root = RootBlock::layout(&[], false).expect("root");
    let assert_ref =
        |res: Result<SpirvModule, ShaderError>, expected: &'static str, label: &str| match res {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected, "{label}"),
            other => panic!("{label}: expected {expected:?}, got {other:?}"),
        };

    // 1. Compute (including mirror of `dpp.rs` P29 `v_permlanex16_b32` `op_sel = 0b1001`)
    let make_compute = |ex: bool, opsel: u32| -> Vec<u32> {
        let mut w = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL];
        w.extend(smov_lit(12, 0x7654_3210));
        w.extend(smov_lit(13, 0xFEDC_BA98));
        w.push(V_CMP_GT_U32_VCC_20_V0);
        w.push(S_AND_SAVEEXEC_B64_S14_VCC);
        w.extend(permlane(ex, 2, 256, 12, 13, opsel));
        w.push(S_MOV_B64_EXEC_S14);
        w.extend(GLOBAL_STORE_V4_V2);
        w.push(S_ENDPGM);
        w
    };
    for ex in [false, true] {
        for (base_opsel, upper_opsels) in [
            (0b0000u32, [0b0100u32, 0b1000, 0b1100]),
            (0b0001u32, [0b0101u32, 0b1001, 0b1101]),
            (0b0010u32, [0b0110u32, 0b1010, 0b1110]),
            (0b0011u32, [0b0111u32, 0b1011, 0b1111]),
        ] {
            let (base_mod, base_got) = run_compute(
                &format!("permlane_opsel_{ex}_{base_opsel:04b}"),
                &make_compute(ex, base_opsel),
                false,
                32,
            );
            for hi in upper_opsels {
                let (hi_mod, hi_got) = run_compute(
                    &format!("permlane_opsel_{ex}_{hi:04b}"),
                    &make_compute(ex, hi),
                    false,
                    32,
                );
                assert_eq!(
                    hi_mod.words, base_mod.words,
                    "ex={ex} opsel={hi:#06b} must emit word-identical SPIR-V to {base_opsel:#06b}"
                );
                assert_eq!(hi_got, base_got, "ex={ex} opsel={hi:#06b} values");
            }
        }
    }

    // Exact verbatim mirror of `dpp.rs` P29 (`V_PERMLANEX16_V2_V0_S12_S13_FI1_OPSEL3`).
    let p29_words = [
        V_LSHLREV_V4_2_V0,
        V_MOV_V2_FILL,
        0xBE8C_03FF,
        0x7654_3210,
        0xBE8D_03FF,
        0xFEDC_BA98,
        V_CMP_GT_U32_VCC_20_V0,
        S_AND_SAVEEXEC_B64_S14_VCC,
        0xD778_4802,
        0x0034_1900,
        S_MOV_B64_EXEC_S14,
        GLOBAL_STORE_V4_V2[0],
        GLOBAL_STORE_V4_V2[1],
        S_ENDPGM,
    ];
    let p20_words = [
        V_LSHLREV_V4_2_V0,
        V_MOV_V2_FILL,
        0xBE8C_03FF,
        0x7654_3210,
        0xBE8D_03FF,
        0xFEDC_BA98,
        V_CMP_GT_U32_VCC_20_V0,
        S_AND_SAVEEXEC_B64_S14_VCC,
        0xD778_0802,
        0x0034_1900,
        S_MOV_B64_EXEC_S14,
        GLOBAL_STORE_V4_V2[0],
        GLOBAL_STORE_V4_V2[1],
        S_ENDPGM,
    ];
    let (m_p29, got_p29) = run_compute("dpp_p29_opsel3", &p29_words, false, 32);
    let (m_p20, got_p20) = run_compute("dpp_p20_opsel0", &p20_words, false, 32);
    assert_eq!(m_p29.words, m_p20.words, "P29 must match P20 word-for-word");
    assert_eq!(got_p29, got_p20);

    // 2. Fragment & Vertex: `op_sel = 0b1001` (`fi:1` + `op_sel[3]=1`) and `0b1010` (`bc:1` + `op_sel[3]=1`)
    let make_gfx = |ex: bool, opsel: u32, is_vertex: bool| -> Vec<u32> {
        let mut w = Vec::from(V_MBCNT_LO_V0);
        w.extend(smov_lit(12, 0x7654_3210));
        w.extend(smov_lit(13, 0xFEDC_BA98));
        if (opsel & 1) != 0 {
            w.push(0xBE8E_3DC1); // s_or_saveexec_b32 s14, -1
            w.push(0x7E04_0280); // v_mov_b32 v2, 0
            w.push(0xBEFE_030E); // s_mov_b32 exec_lo, s14
            w.extend(permlane(ex, 3, 256 + 2, 12, 13, opsel));
        } else {
            w.push(0x7E06_02C1); // v_mov_b32 v3, -1
            w.extend(permlane(ex, 3, 256, 12, 13, opsel));
        }
        w.push(if is_vertex { 0xF800_08CF } else { 0xF800_180F });
        w.push(0x0303_0303);
        w.push(S_ENDPGM);
        w
    };
    for is_vertex in [false, true] {
        for (ex, base_opsel, hi_opsel) in [
            (true, 0b0001u32, 0b1001u32),
            (false, 0b0010u32, 0b1010u32),
            (false, 0b0000u32, 0b1100u32),
        ] {
            let p_base = build(&make_gfx(ex, base_opsel, is_vertex), false);
            let p_hi = build(&make_gfx(ex, hi_opsel, is_vertex), false);
            let m_base = if is_vertex {
                emit_vertex_root(
                    &p_base,
                    &Io::default(),
                    &empty_root,
                    &[],
                    VertexOptions::default(),
                )
            } else {
                emit_fragment_root(&p_base, &Io::default(), &empty_root, &[])
            }
            .expect("base permlane gfx");
            let m_hi = if is_vertex {
                emit_vertex_root(
                    &p_hi,
                    &Io::default(),
                    &empty_root,
                    &[],
                    VertexOptions::default(),
                )
            } else {
                emit_fragment_root(&p_hi, &Io::default(), &empty_root, &[])
            }
            .expect("hi-opsel permlane gfx");
            assert_eq!(
                m_base.words, m_hi.words,
                "gfx vertex={is_vertex} ex={ex} opsel={hi_opsel:#06b}"
            );
        }
    }

    // 3. `op_sel = 0b1100` (`fi=0, bc=0`) still keeps `old_dst` and still triggers `#351` undefined input.
    let mut undef_words = Vec::from(V_MBCNT_LO_V0);
    undef_words.extend(permlane(false, 5, 256, 128, 128, 0b1100));
    undef_words.extend([0xF800_180F, 0x0505_0505, S_ENDPGM]);
    let undef_prog = build(&undef_words, false);
    assert_ref(
        emit_fragment_root_with(
            &undef_prog,
            &Io::default(),
            &empty_root,
            &[],
            &ParamWidths::default().with_hardware_vgprs(6),
        ),
        "undefined input register",
        "opsel=0b1100 keeps old_dst",
    );

    // 4. Negative modifier checks with `op_sel = 0b1001`: abs, neg, clamp, omod, sdwa, dpp all stay refused!
    let [pw0, pw1] = permlane(true, 2, 256, 128, 128, 0b1001);
    for (w0, w1, label) in [
        (pw0 | (1 << 8), pw1, "abs"),
        (pw0, pw1 | (1 << 29), "neg"),
        (pw0 | (1 << 15), pw1, "clamp"),
        (pw0, pw1 | (1 << 27), "omod"),
    ] {
        let words = [
            V_LSHLREV_V4_2_V0,
            w0,
            w1,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ];
        let prog = build(&words, false);
        assert_ref(
            emit_compute(&prog, &compute_io(&prog), 2, [32, 1, 1]),
            "valu modifier",
            label,
        );
    }
    // `sdwa`, `dpp`, `opsel_hi`, `neg_hi`, and non-VOP3 encoding on `v_permlanex16_b32` stay refused.
    let base_prog = build(
        &[
            V_LSHLREV_V4_2_V0,
            pw0,
            pw1,
            GLOBAL_STORE_V4_V2[0],
            GLOBAL_STORE_V4_V2[1],
            S_ENDPGM,
        ],
        false,
    );
    for (label, tweak) in [
        (
            "sdwa",
            Box::new(|inst: &mut crate::ir::Inst| {
                if let crate::gfx10::Fields::Valu(v) = &mut inst.fields {
                    v.sdwa = Some(crate::gfx10::Sdwa {
                        dst_sel: 6,
                        dst_unused: 0,
                        src_sel: [6, 6],
                        sext: 0,
                    });
                }
            }) as Box<dyn Fn(&mut crate::ir::Inst)>,
        ),
        (
            "dpp",
            Box::new(|inst: &mut crate::ir::Inst| {
                if let crate::gfx10::Fields::Valu(v) = &mut inst.fields {
                    v.dpp = Some(crate::gfx10::Dpp::Row {
                        ctrl: 0x055,
                        row_mask: 0xF,
                        bank_mask: 0xF,
                        bound_ctrl: false,
                        fi: true,
                    });
                }
            }),
        ),
        (
            "opsel_hi",
            Box::new(|inst: &mut crate::ir::Inst| {
                if let crate::gfx10::Fields::Valu(v) = &mut inst.fields {
                    v.opsel_hi = 1;
                }
            }),
        ),
        (
            "neg_hi",
            Box::new(|inst: &mut crate::ir::Inst| {
                if let crate::gfx10::Fields::Valu(v) = &mut inst.fields {
                    v.neg_hi = 1;
                }
            }),
        ),
        (
            "non-vop3",
            Box::new(|inst: &mut crate::ir::Inst| {
                inst.machine.encoding = crate::gfx10::Encoding::Vop3p;
            }),
        ),
    ] {
        let mut tweaked = base_prog.clone();
        let inst = tweaked.blocks[0]
            .insts
            .iter_mut()
            .find(|i| i.name() == "v_permlanex16_b32")
            .expect("permlanex16 inst");
        tweak(inst);
        assert!(
            super::valu_unsupported_modifier(inst),
            "valu_unsupported_modifier must reject {label}"
        );
        assert_ref(
            emit_compute(&tweaked, &compute_io(&tweaked), 2, [32, 1, 1]),
            "valu modifier",
            label,
        );
    }
}

#[test]
fn permlane_fi1_with_unrelated_unlaunched_exec_emits_cleanly() {
    // A partial wave [16, 1, 1] Compute shader that widens EXEC via `s_or_saveexec_b64 -1`
    // in an unrelated earlier block (without writing `v_permlanex16_b32`'s input), then
    // restores EXEC before `v_permlanex16_b32 v2, v1, 0, 0 fi:1`.
    let mut words = vec![
        V_LSHLREV_V4_2_V0,
        0x7E02_0287u32, // v_mov_b32 v1, 7 (before widened EXEC)
        0xBE8E_25C1,    // s_or_saveexec_b64 s[14:15], -1
        0x7E06_0281,    // v_mov_b32 v3, 1 (unrelated register under widened EXEC)
        0xBEFE_040E,    // s_mov_b64 exec, s[14:15] (restore clean EXEC)
    ];
    words.extend(permlane(true, 2, 256 + 1, 128, 128, 1));
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);
    let p = build(&words, false);
    let m = emit_compute(&p, &compute_io(&p), 2, [20, 1, 1])
        .expect("permlanex16 with clean local EXEC must emit cleanly");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m.words, &[OUT as u32, (OUT >> 32) as u32], 20, &mut mem);
    assert_eq!(mem[&OUT], 7);
}
