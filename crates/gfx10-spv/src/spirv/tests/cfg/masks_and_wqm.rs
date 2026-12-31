//! Uninitialized entry-input phi arms, wave64 fragment mask refusals, and WQM waterfall grants.

use super::*;

#[test]
fn uninit_entry_input_phi_arms_translate_and_refuse_masks() {
    // 1. Compute correlated conditional-init SGPR (`s4`) and VGPR (`v2`) phi
    //    when `!keeps_old`: arm 1 skips writing both so `ir::build` puts the
    //    uninitialized entry `program.inputs` values in the merge phi.
    let compute_words = [
        0x3402_0082u32, //  0: v_lshlrev_b32 v1, 2, v0
        0xBF06_8002,    //  1: s_cmp_eq_u32 s2, 0
        0xBF85_0004,    //  2: s_cbranch_scc1 -> 7
        0xBE84_03AA,    //  3: s_mov_b32 s4, 42
        0x7E04_028D,    //  4: v_mov_b32 v2, 13
        0xBE85_0381,    //  5: s_mov_b32 s5, 1
        0xBF82_0001,    //  6: s_branch -> 8
        0xBE85_0380,    //  7: s_mov_b32 s5, 0 (s4, v2 uninit entry arm)
        0xBF06_8005,    //  8: s_cmp_eq_u32 s5, 0
        0x8506_0489,    //  9: s_cselect_b32 s6, 9, s4
        0xBF85_0002,    // 10: s_cbranch_scc1 -> 13
        0x4A06_0406,    // 11: v_add_nc_u32 v3, s6, v2
        0xBF82_0001,    // 12: s_branch -> 14
        0x7E06_0206,    // 13: v_mov_b32 v3, s6
        0xDC70_8000,    // 14: global_store_dword v1, v3, s[0:1]
        0x0000_0301,    // 15
        S_ENDPGM,       // 16
    ];
    let prog_c = build(&compute_words, false);
    assert!(
        prog_c
            .inputs
            .iter()
            .any(|&(r, _)| r == crate::ir::Reg::S(4)),
        "expected uninit entry s4 input"
    );
    assert!(
        prog_c
            .inputs
            .iter()
            .any(|&(r, _)| r == crate::ir::Reg::V(2)),
        "expected uninit entry v2 input"
    );
    let mod_c = emit_compute(&prog_c, &thread_id_io(&prog_c), 3, [4, 1, 1])
        .expect("compute uninit entry SGPR/VGPR phi translates");
    dump_module("uninit_entry_phi_compute", &mod_c.words);
    for (key, expected) in [(0u32, 9u32), (1, 55)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_c.words, &[0x1000, 0, key], 4, &mut mem);
        let got: Vec<u32> = (0..4u64).map(|l| mem[&(0x1000 + l * 4)]).collect();
        assert_eq!(got, [expected; 4], "compute uninit entry phi key={key}");
    }

    // 2. Fragment correlated conditional-init SGPR (`s4`: `4.0f` literal bits
    //    on arm 1 vs uninit `Ty::U32` entry arm) lowers to `0u` on arm 2.
    let frag_words = [
        0xBF06_8000u32, // 0: s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // 1: s_cbranch_scc1 -> 4
        0xBE84_03F6,    // 2: s_mov_b32 s4, 4.0
        0xBF82_0001,    // 3: s_branch -> 5
        0xBE85_0380,    // 4: s_mov_b32 s5, 0 (s4 uninit entry arm)
        0x7E00_0204,    // 5: v_mov_b32 v0, s4
        0xF800_180F,    // 6: exp mrt0 v0, v0, v0, v0 done vm
        0x0000_0000,    // 7
        S_ENDPGM,       // 8
    ];
    let prog_f = build(&frag_words, false);
    let root1 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(1)], false)
        .expect("root1");
    let bind1 = [(
        0u8,
        crate::spirv::SgprBinding::Constant { field: 0, dword: 0 },
    )];
    let mod_f = emit_fragment_root(&prog_f, &no_io(), &root1, &bind1)
        .expect("fragment uninit entry SGPR phi translates");
    dump_module("uninit_entry_phi_fragment", &mod_f.words);
    for (s0, expected) in [(0u32, 0u32), (1, 4.0f32.to_bits())] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave(&mod_f.words, &[s0], 4, &mut mem, &[]);
        assert_eq!(out[&(30, 0)], vec![expected; 4], "fragment s0={s0}");
    }

    // 3. Ladder (`ladder.rs`) short-circuit CFG with uninitialized entry `s4` arm.
    let ladder_words = [
        s_cmp_eq_imm(0, 0),     //  0: B0 -> {B1 (2), Y (6)} (`s4` uninit!)
        s_cbranch_scc0(4),      //  1 -> 6 (Y)
        s_mov_imm(4, 20),       //  2: B1: s4 = 20
        s_cmp_eq_imm(1, 0),     //  3
        s_cbranch_scc0(1),      //  4 -> 6 (Y)
        s_branch(2),            //  5 -> 8 (X)
        s_add_u32_imm(5, 4, 1), //  6: Y: s5 = s4 + 1 (phi s4 = [B0:entry, B1:20])
        s_branch(1),            //  7 -> 9 (M)
        s_mov_imm(5, 60),       //  8: X: s5 = 60
        s_add_u32_imm(6, 5, 7), //  9: M: s6 = s5 + 7
        0x7E00_0206,            // 10: v_mov_b32 v0, s6
        0x7E02_0280,            // 11: v_mov_b32 v1, 0
        0xDC70_8000,            // 12: global_store_dword v1, v0, s[2:3]
        0x0002_0001,            // 13
        S_ENDPGM,               // 14
    ];
    let prog_l = build(&ladder_words, false);
    let plan_l = crate::cfg::plan(&prog_l).expect("structured ladder");
    assert_eq!(plan_l.ladders.len(), 1);
    let mod_l = emit_compute(&prog_l, &no_io(), 4, [1, 1, 1]).expect("ladder uninit phi");
    dump_module("uninit_entry_phi_ladder", &mod_l.words);
    assert_eq!(run_cfg_shader(&mod_l, 0, 0), Some(67));
    assert_eq!(run_cfg_shader(&mod_l, 0, 1), Some(28));
    assert_eq!(run_cfg_shader(&mod_l, 1, 0), Some(8));

    // 4. Negative: non-entry undefined phi argument still refuses.
    let mut bad_non_entry = build(
        &[
            0xBF06_8000,
            0xBF85_0002,
            0xBE84_0385,
            0xBF82_0001,
            0xBE84_0389,
            0x7E00_0204,
            0x7E02_0280,
            0xDC70_8000,
            0x0002_0001,
            S_ENDPGM,
        ],
        false,
    );
    let join_idx = bad_non_entry
        .blocks
        .iter()
        .position(|b| !b.phis.is_empty())
        .expect("join phi");
    bad_non_entry.blocks[join_idx].phis[0].args[0] = crate::ir::Value(999_999);
    assert_eq!(
        compute_refusal(&bad_non_entry, 4),
        "phi argument is undefined"
    );

    // 5. Negative: `Ty::Bool` mask phi (`vcc_lo` without `keeps_old`) with an
    //    uninitialized entry arm refuses.
    let vcc_mask_phi_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0xBF06_8000,    // s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // s_cbranch_scc1 -> skip vcc_lo
        0x7D84_0080,    // v_cmp_eq_u32 vcc_lo, 0, v0
        0xBF82_0001,    // s_branch -> join
        0xBE85_0380,    // s_mov_b32 s5, 0
        0x7E02_0281,    // v_mov_b32 v1, 1
        0x7E04_0282,    // v_mov_b32 v2, 2
        0x0206_0501,    // v_cndmask_b32 v3, v1, v2, vcc
        0x7E08_0280,    // v_mov_b32 v4, 0
        0xDC70_8000,    // global_store_dword v4, v3, s[2:3]
        0x0002_0304,
        S_ENDPGM,
    ];
    let prog_vcc_mask = build(&vcc_mask_phi_words, false);
    assert_eq!(
        compute_refusal(&prog_vcc_mask, 4),
        "phi argument is undefined"
    );

    // 6. Negative: promoted `Ty::Bool` ordinary-SGPR mask phi (`s4`) with an
    //    uninitialized entry arm refuses in Fragment.
    let sgpr_mask_phi_words = [
        0xBF06_8000u32, // s_cmp_eq_u32 s0, 0
        0xBF85_0002,    // s_cbranch_scc1 -> skip s4
        0x8704_C17E,    // s_and_b32 s4, exec_lo, -1 (Ty::Bool)
        0xBF82_0001,    // s_branch -> join
        0xBE85_0380,    // s_mov_b32 s5, 0
        0xBE86_3C04,    // s_and_saveexec_b32 s6, s4 (promotes phi(s4) -> Ty::Bool)
        0x7E00_02F2,    // v_mov_b32 v0, 1.0
        0xF800_180F,    // exp mrt0 v0, v0, v0, v0 done vm
        0x0000_0000,
        S_ENDPGM,
    ];
    let prog_sgpr_mask = build(&sgpr_mask_phi_words, false);
    let err_sgpr_mask = emit_fragment_root(&prog_sgpr_mask, &no_io(), &root1, &bind1)
        .expect_err("Ty::Bool promoted SGPR phi with uninit entry arm must refuse");
    assert!(
        matches!(
            err_sgpr_mask,
            ShaderError::Unsupported {
                what: "phi argument is undefined" | "phi argument is not defined" | "phi mask",
                ..
            }
        ),
        "unexpected error for Ty::Bool uninit entry phi: {err_sgpr_mask:?}"
    );
}

#[test]
fn wave64_fragment_vcc_lo_scratch_and_mask_refusal() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let root1 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(1)], false)
        .expect("root1");
    let bind1 = [(
        0u8,
        crate::spirv::SgprBinding::Constant { field: 0, dword: 0 },
    )];

    // 1. Wave64 Fragment shader: `s_add_i32 vcc_lo, s0, 0x4c` and `s_or_b32
    //    vcc_lo, vcc_lo, 3` as ordinary 32-bit integer scratch feeding
    //    `quad_perm:[1,1,1,1] fi:1`.
    let dpp_words = [
        sop1(0x04, 12, 126),           // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126),          // s_wqm_b64 exec, exec
        sop2(0x02, 106, 0, 255),       // s_add_i32 vcc_lo, s0, 0x4c
        0x4C,                          // literal 0x4c
        sop2(0x10, 106, 106, 128 + 3), // s_or_b32 vcc_lo, vcc_lo, 3
        vop1(0x01, 2, 106),            // v_mov_b32 v2, vcc_lo
        0x7E06_02FA,                   // v_mov_b32_dpp v3, v2 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 2),
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xF800_180F,              // exp mrt0 v3, v3, v3, v3 done vm
        0x0303_0303,
        S_ENDPGM,
    ];
    let prog_dpp = build(&dpp_words, true);
    let mod_dpp = emit_fragment_root(&prog_dpp, &no_io(), &root1, &bind1)
        .expect("wave64 vcc_lo scalar scratch into quad_perm translates");
    dump_module("wave64_vcc_lo_scratch_quad_perm", &mod_dpp.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage_wave(&mod_dpp.words, &[0x100], 4, &mut mem, &[]);
    assert_eq!(out[&(30, 0)], vec![0x14F; 4]);

    // 2. Wave64 Fragment shader: `s_add_i32 vcc_lo, s16, 0x4c` + `s_or_b32`
    //    feeding a narrowed implicit `image_sample`.
    let root20 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(20)], false)
        .expect("root20");
    let bind20: Vec<(u8, crate::spirv::SgprBinding)> = (0..20)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let sample_words = [
        sop1(0x04, 12, 126),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126),     // s_wqm_b64 exec, exec
        sop2(0x02, 106, 16, 255), // s_add_i32 vcc_lo, s16, 0x4c
        0x4C,
        sop2(0x10, 106, 106, 128 + 3), // s_or_b32 vcc_lo, vcc_lo, 3
        vop1(0x06, 4, 106),            // v_cvt_f32_u32 v4, vcc_lo
        vop1(0x01, 5, 240),            // v_mov_b32 v5, 0.5
        vopc(0x14, 255, 4),            // v_cmpx_gt_f32 1000.0, v4 (narrow EXEC)
        1000.0f32.to_bits(),
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        0x0040_0604,
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xF800_180F,              // exp mrt0 v6, v6, v6, v6 done vm
        0x0606_0606,
        S_ENDPGM,
    ];
    let prog_sample = build(&sample_words, true);
    let mod_sample = emit_fragment_root(&prog_sample, &no_io(), &root20, &bind20)
        .expect("wave64 vcc_lo scalar scratch into masked image_sample translates");
    dump_module("wave64_vcc_lo_scratch_image_sample", &mod_sample.words);

    // 3. Negative: genuine `Ty::Bool` VCC mask write (`s_and_b64 vcc, vcc, exec`)
    //    from an unfaithful compare (`v_mbcnt_lo`) still refuses `dpp helper lane`.
    let bad_vcc_mask_words = [
        sop1(0x04, 12, 126),  // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126), // s_wqm_b64 exec, exec
        0xD765_0000,          // v_mbcnt_lo_u32_b32 v0, -1, 0 (unfaithful)
        0x0001_00C1,
        vopc(0xC2, 128, 0), // v_cmp_eq_u32 vcc, 0, v0 (unfaithful Ty::Bool vcc)
        sop2(0x0F, 106, 106, 126), // s_and_b64 vcc, vcc, exec (genuine mask SOP)
        vop1(0x01, 1, 128 + 1), // v_mov_b32 v1, 1
        vop1(0x01, 3, 128 + 2), // v_mov_b32 v3, 2
        0x0204_0701,        // v_cndmask_b32 v2, v1, v3, vcc
        0x7E08_02FA,        // v_mov_b32_dpp v4, v2 quad_perm:[1,1,1,1] fi:1
        dpp16_ext(0x55, 0xF, 0xF, false, true, 2),
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xF800_180F,
        0x0404_0404,
        S_ENDPGM,
    ];
    let prog_bad = build(&bad_vcc_mask_words, true);
    let err_bad = emit_fragment_root(&prog_bad, &no_io(), &root1, &bind1)
        .expect_err("unfaithful Ty::Bool VCC mask must refuse DPP");
    assert_eq!(
        err_bad,
        ShaderError::Unsupported {
            offset: 36,
            what: "dpp helper lane",
        }
    );
}

#[test]
fn fragment_wqm_waterfall_grant_feeds_masked_image_sample() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let s_cbranch_execz = |rel: i32| 0xBF88_0000 | ((rel as u32) & 0xFFFF);
    let s_cbranch_execnz = |rel: i32| 0xBF89_0000 | ((rel as u32) & 0xFFFF);

    const OUT: u64 = 0x2000;
    const OLD_BITS: u32 = 7.0f32.to_bits();
    const COORDS: [f32; 8] = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75];
    const LEVEL_WORD: [u32; 3] = [111, 222, 333];

    let root20 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(20)], false)
        .expect("root20");
    let bind20: Vec<(u8, crate::spirv::SgprBinding)> = (0..20)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let bary_io = |p: &Program| -> Io {
        let mut inputs = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == crate::ir::Reg::V(reg)) {
                inputs.push((
                    v,
                    crate::io::Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: reg,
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
    };

    #[derive(Clone, Copy)]
    enum WaterfallSampleMode {
        Wide,
        ScopedQ,
        RefuseInLoop,
        RefuseUnsubsumedQ,
    }

    let build_waterfall_sample = |mode: WaterfallSampleMode| -> Vec<u32> {
        let narrow_q = matches!(
            mode,
            WaterfallSampleMode::ScopedQ | WaterfallSampleMode::RefuseUnsubsumedQ
        );
        let mut w = vec![
            sop1(0x04, 12, 126),   // s_mov_b64 s[12:13], exec
            sop1(0x0A, 126, 126),  // s_wqm_b64 exec, exec (WqmWide)
            vintrp(0, 4, 0, 0, 0), // v_interp_p1_f32 v4, v0, attr0.x
            vintrp(1, 4, 0, 0, 1), // v_interp_p2_f32 v4, v1, attr0.x
            vintrp(0, 5, 0, 1, 0), // v_interp_p1_f32 v5, v0, attr0.y
            vintrp(1, 5, 0, 1, 1), // v_interp_p2_f32 v5, v1, attr0.y
            vop2(0x08, 6, 255, 4), // v_mul_f32 v6, 4.0, v4
            4.0f32.to_bits(),
            vop1(0x07, 6, 256 + 6), // v_cvt_u32_f32 v6, v6 (per-lane waterfall key)
            vop1(0x01, 10, 255),    // v_mov_b32 v10, OLD_BITS
            OLD_BITS,
            vop1(0x01, 9, 256 + 5), // v_mov_b32 v9, v5
        ];
        let mut skip_execz_idx = None;
        if narrow_q {
            w.extend([
                sop1(0x04, 18, 126),     // s_mov_b64 s[18:19], exec (WqmWide)
                vopc(0x04, 242, 4),      // v_cmp_gt_f32 vcc, 1.0, v4 (quad 0)
                sop1(0x0A, 20, 106),     // s_wqm_b64 s[20:21], vcc (Q)
                sop2(0x0F, 20, 20, 126), // s_and_b64 s[20:21], s[20:21], exec (Q_and)
                sop1(0x04, 126, 20),     // s_mov_b64 exec, s[20:21]
            ]);
            skip_execz_idx = Some(w.len());
            w.push(0); // patched below to `s_cbranch_execz` -> restore entry EXEC
        } else {
            w.push(sop1(0x04, 20, 126)); // s_mov_b64 s[20:21], exec (WqmWide)
        }
        let loop_start = w.len();
        w.extend([
            vop1(0x02, 24, 256 + 6), // v_readfirstlane_b32 s24, v6
            vopc(0xC2, 24, 6),       // v_cmp_eq_u32 vcc, s24, v6
            sop1(0x24, 22, 106),     // s_and_saveexec_b64 s[22:23], vcc (M_iter)
            vop2(0x03, 8, 128, 4),   // v_add_f32 v8, 0.0, v4 (uninitialized before loop!)
        ]);
        if matches!(mode, WaterfallSampleMode::RefuseInLoop) {
            w.extend([
                0xF080_0F08, // image_sample inside loop_blocks under M_iter!
                0x0040_0A08,
            ]);
        }
        w.push(sop2(0x15, 126, 22, 126)); // s_andn2_b64 exec, s[22:23], exec
        let rel = (loop_start as i32) - (w.len() as i32) - 1;
        w.push(s_cbranch_execnz(rel));
        if !matches!(mode, WaterfallSampleMode::RefuseInLoop) {
            let post_restore = if matches!(mode, WaterfallSampleMode::RefuseUnsubsumedQ) {
                18 // WqmWide (wider than grant_scope Q_and in s[20:21])
            } else {
                20 // WqmWide or Q_and
            };
            w.extend([
                sop1(0x04, 126, post_restore),
                vopc(0x14, 255, 4), // v_cmpx_gt_f32 0.1, v4 (lane 0 only!)
                0.1f32.to_bits(),
                0xF080_0F08, // image_sample v[10:13], v[8:9], s[0:7], s[8:11]
                0x0040_0A08,
            ]);
        }
        let restore_entry_idx = w.len();
        if let Some(br_idx) = skip_execz_idx {
            w[br_idx] = s_cbranch_execz((restore_entry_idx - br_idx - 1) as i32);
        }
        w.extend([
            sop1(0x04, 126, 12),    // s_mov_b64 exec, s[12:13]
            vop2(0x08, 14, 255, 4), // v_mul_f32 v14, 64.0, v4
            64.0f32.to_bits(),
            vop1(0x07, 14, 256 + 14), // v_cvt_u32_f32 v14, v14
            0xDC70_8000,              // global_store_dword v14, v10, s[16:17]
            (16 << 16) | (10 << 8) | 14,
            S_ENDPGM,
        ]);
        w
    };

    for (label, mode) in [
        ("wqm_waterfall_image_sample_wide", WaterfallSampleMode::Wide),
        (
            "wqm_waterfall_image_sample_scoped_q",
            WaterfallSampleMode::ScopedQ,
        ),
    ] {
        let words = build_waterfall_sample(mode);
        let prog = build(&words, false);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root20, &bind20)
            .unwrap_or_else(|e| panic!("{label}: expected translation, got {e:?}"));
        dump_module(label, &module.words);
        let mut images = WaveImages::default();
        images.sampled_2d_mips.insert(
            1,
            vec![
                (64, 64, vec![[LEVEL_WORD[0], 0, 0, 0]; 64 * 64]),
                (32, 32, vec![[LEVEL_WORD[1], 0, 0, 0]; 32 * 32]),
                (16, 16, vec![[LEVEL_WORD[2], 0, 0, 0]; 16 * 16]),
            ],
        );
        let mut push = [0u32; 20];
        push[0] = 1;
        push[3] = 0x9000_0FAC;
        push[8] = 1;
        push[16] = OUT as u32;
        push[17] = (OUT >> 32) as u32;
        push[18] = 4096;
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = COORDS
            .iter()
            .map(|&u| vec![(30, 0, [u.to_bits(), u.to_bits(), 0, 0])])
            .collect();
        let mut memory = std::collections::BTreeMap::new();
        eval_spirv_stage_wave_images(&module.words, &push, &mut memory, &lane_inputs, &mut images);
        let got: Vec<u32> = (0..8u64)
            .map(|lane| {
                memory
                    .get(&(OUT + lane * 16))
                    .copied()
                    .unwrap_or(0xDEAD_BEEF)
            })
            .collect();
        let mut expected = vec![OLD_BITS; 8];
        expected[0] = LEVEL_WORD[2];
        assert_eq!(got, expected, "{label}");
    }

    for (label, mode) in [
        ("in_loop_masked_sample", WaterfallSampleMode::RefuseInLoop),
        (
            "unsubsumed_quad_masked_sample",
            WaterfallSampleMode::RefuseUnsubsumedQ,
        ),
    ] {
        let words = build_waterfall_sample(mode);
        let prog = build(&words, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root20, &bind20)
            .expect_err(&format!("{label}: must refuse"));
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "masked image sample helper lane",
                    ..
                }
            ),
            "{label}: unexpected error {err:?}"
        );
    }
}
