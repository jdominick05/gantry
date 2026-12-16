//! Opt-in `HelperLanePolicy` (`Strict` default | `Approximate`) tests covering
//! the four Fragment helper-lane / WQM exactness refusal buckets:
//! 1. `"dpp helper lane"` (cross-quad and quad-local DPP under unproven helper state)
//! 2. `"masked image sample helper lane"` (implicit-LOD sample with unfaithful coords)
//! 3. `"side effect in wqm"` (unproven WQM store/demote guarded by `!HelperInvocation`)
//! 4. `"helper lane mask ballot"` (`HelperOff` ballot & post-demote live-SCC masked by `!HelperInvocation`)

use super::*;
use crate::io::{Input, Io};
use std::collections::BTreeMap;

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const OUT: u64 = 0x1_0000_0000;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn exp_inst(
    target: u32,
    en: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
    [w0, w1]
}

fn frag_pos_io(program: &Program, _export_vgprs: Option<[u8; 4]>) -> Io {
    let inputs = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| (v, Input::Position(0)))
        .into_iter()
        .collect();
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn emit_frag_policy(
    words: &[u32],
    export_vgprs: Option<[u8; 4]>,
    dwords: u32,
    policy: HelperLanePolicy,
) -> Result<SpirvModule, ShaderError> {
    let program = build(words, false);
    let io = frag_pos_io(&program, export_vgprs);
    let root = RootBlock::layout(&[RootShape::Constants(dwords.max(1))], true).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..dwords)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default().with_helper_lane_policy(policy),
    )
}

fn assert_refused_what(res: Result<SpirvModule, ShaderError>, expected: &'static str) {
    match res {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected),
        other => panic!("expected Unsupported({expected:?}), got {other:?}"),
    }
}

#[test]
fn dpp_helper_lane_policy() {
    // 1. Cross-quad `fi = 0` DPP inside `s_wqm`: Strict refuses `"dpp helper lane"`,
    //    Approximate lowers via `OpGroupNonUniformShuffle`.
    let mut fi0_cross = vec![
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vop1(0x01, 1, 128),           // v_mov_b32 v1, 0
        0x7E02_02FA,                  // v_mov_b32_dpp v1, v0 row_shl:1 fi:0
        dpp16_ext(0x101, 0xF, 0xF, false, false, 0),
    ];
    fi0_cross.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    fi0_cross.push(S_ENDPGM);

    assert_refused_what(
        emit_frag_policy(&fi0_cross, Some([1, 1, 1, 1]), 0, HelperLanePolicy::Strict),
        "dpp helper lane",
    );
    let fi0_mod = emit_frag_policy(
        &fi0_cross,
        Some([1, 1, 1, 1]),
        0,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate must allow cross-quad fi=0 DPP");
    dump_module("helper_lane_policy_dpp_fi0", &fi0_mod.words);
    assert!(
        opcodes(&fi0_mod.words).contains(&OP_GROUP_NON_UNIFORM_SHUFFLE),
        "cross-quad DPP emits GroupNonUniformShuffle"
    );
    let out = eval_spirv_stage_wave(&fi0_mod.words, &[0], 4, &mut BTreeMap::new(), &[]);
    assert_eq!(out[&(30, 0)].len(), 4);

    // 2. Cross-quad `fi = 1` DPP without `helper_uniform`: Strict refuses `"dpp helper lane"`,
    //    Approximate lowers cleanly without refusing.
    let mut fi1_cross = vec![
        vop1(0x01, 1, 128), // v_mov_b32 v1, 0
        0x7E02_02FA,        // v_mov_b32_dpp v1, v0 row_shl:1 fi:1
        dpp16_ext(0x101, 0xF, 0xF, false, true, 0),
    ];
    fi1_cross.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    fi1_cross.push(S_ENDPGM);

    assert_refused_what(
        emit_frag_policy(&fi1_cross, Some([1, 1, 1, 1]), 0, HelperLanePolicy::Strict),
        "dpp helper lane",
    );
    let fi1_mod = emit_frag_policy(
        &fi1_cross,
        Some([1, 1, 1, 1]),
        0,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate must allow cross-quad fi=1 DPP");
    dump_module("helper_lane_policy_dpp_fi1", &fi1_mod.words);
    let out1 = eval_spirv_stage_wave(&fi1_mod.words, &[0], 4, &mut BTreeMap::new(), &[]);
    assert_eq!(out1[&(30, 0)].len(), 4);
}

#[test]
fn masked_image_sample_helper_lane_policy() {
    // Unfaithful `global_load_dword` (with a `global_store_dword` in the same shader)
    // feeding a narrowed-EXEC implicit `image_sample`.
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vop1(0x01, 2, 128),           // v_mov_b32 v2, 0
        0xDC30_8000,                  // global_load_dword v4, v2, s[14:15]
        0x040E_0002,
        vop1(0x01, 5, 240), // v_mov_b32 v5, 0.5
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        0xDC70_8000, // global_store_dword v2, v5, s[14:15]
        0x000E_0502,
        vopc(0xD2, 128, 5), // v_cmpx_lt_f32 0, v5 (narrow EXEC)
        0xF080_0F08,        // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dim:2D
        0x0040_0604,
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 6, 7, 8, 9, true, true));
    words.push(S_ENDPGM);

    assert_refused_what(
        emit_frag_policy(&words, Some([6, 7, 8, 9]), 16, HelperLanePolicy::Strict),
        "masked image sample helper lane",
    );
    let module = emit_frag_policy(
        &words,
        Some([6, 7, 8, 9]),
        16,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate must allow masked implicit image_sample");
    dump_module("helper_lane_policy_masked_sample", &module.words);
    assert!(
        opcodes(&module.words).contains(&87),
        "must emit OpImageSampleImplicitLod"
    );

    let mut images = WaveImages::default();
    images
        .sampled_2d_mips
        .insert(1, vec![(4, 4, vec![[0x3F80_0000, 0, 0, 0x3F80_0000]; 16])]);
    let mut push = [0u32; 16];
    push[0] = 1;
    push[8] = 1;
    push[14] = OUT as u32;
    push[15] = (OUT >> 32) as u32;
    let lane_inputs = vec![vec![(11, 15, [0; 4])]; 4];
    let mut mem = BTreeMap::new();
    mem.insert(OUT, 0);
    let out = eval_spirv_stage_wave_images_with(
        &module.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut images,
        FragmentSimConfig::default(),
    );
    assert_eq!(out[&(30, 0)].len(), 4);
}

#[test]
fn side_effect_in_wqm_policy() {
    // Narrow `v_cmpx`, widen via `s_wqm_b64`, then mutate EXEC with a runtime
    // push-constant mask `s_xor_b64 exec, exec, s[2:3]` so `WqmOrigin` is
    // `Unknown` while helper lanes are active in EXEC, followed by
    // `global_store_dword` at per-lane address `s[0:1] + lane * 4`.
    let words = [
        vopc(0x14, 240, 0), // v_cmpx_gt_f32 0.5, v0 (0.5 > 0.0 -> covered lane 0 on = E1)
        sop1(0x04, 4, EXEC_LO), // s_mov_b64 s[4:5], exec (save E1)
        vopc(0x11, 240, 0), // v_cmpx_lt_f32 0.5, v0 (0.5 < 0.0 -> all lanes off = E2)
        sop1(0x04, 6, EXEC_LO), // s_mov_b64 s[6:7], exec (save E2: Exact, runtime 0)
        sop1(0x04, EXEC_LO, 4), // s_mov_b64 exec, s[4:5] (restore E1)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (helpers in quad turned on!)
        sop2(0x13, EXEC_LO, EXEC_LO, 6), // s_xor_b64 exec, exec, s[6:7] -> WqmOrigin::Unknown
        0xD765_0000,        // v_mbcnt_lo_u32_b32 v0, -1, 0 (lane id)
        0x0001_00C1,
        0x3408_0082,             // v_lshlrev_b32 v4, 2, v0 (byte offset = lane * 4)
        vop1(0x01, 3, 128 + 42), // v_mov_b32 v3, 42
        0xDC70_8000,             // global_store_dword v4, v3, s[0:1]
        0x0000_0304,
        S_ENDPGM,
    ];

    assert_refused_what(
        emit_frag_policy(&words, None, 4, HelperLanePolicy::Strict),
        "side effect in wqm",
    );
    let module = emit_frag_policy(&words, None, 4, HelperLanePolicy::Approximate)
        .expect("Approximate must guard unproven WQM side effect");
    dump_module("helper_lane_policy_wqm_side_effect", &module.words);

    // Execute a 4-lane quad where lane 0 is covered and lanes 1..=3 are helpers (`0b1110`):
    // `s_wqm_b64` enables all 4 lanes in EXEC, so ONLY the `!HelperInvocation` guard
    // stops helper lanes 1..=3 from storing `42`.
    let mut mem = BTreeMap::new();
    eval_spirv_stage_wave_with(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0, 0],
        4,
        &mut mem,
        &[(30, 0, [0, 0, 0, 0])],
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(mem.get(&OUT), Some(&42), "covered lane 0 must store 42");
    for helper in 1..4u64 {
        assert_eq!(
            mem.get(&(OUT + helper * 4)),
            None,
            "helper lane {helper} must NOT store under !HelperInvocation guard"
        );
    }
}

#[test]
fn helper_lane_mask_ballot_policy() {
    // 1. `check_fragment_helper_off` via `v_cmp` inside `s_wqm` + `s_bcnt1_i32_b64`:
    //    Strict refuses `"helper lane mask ballot"`; Approximate masks with `!HelperInvocation`.
    let mut ballot_words = vec![
        vop1(0x01, 0, 128),           // v_mov_b32 v0, 0
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0xC2, 128, 0),           // v_cmp_eq_u32 vcc, 0, v0 (true on all 4 lanes!)
        sop1(0x04, 4, VCC_LO),        // s_mov_b64 s[4:5], vcc
        sop1(0x10, 6, 4),             // s_bcnt1_i32_b64 s6, s[4:5]
        vop1(0x01, 1, 6),             // v_mov_b32 v1, s6
    ];
    ballot_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    ballot_words.push(S_ENDPGM);

    assert_refused_what(
        emit_frag_policy(
            &ballot_words,
            Some([1, 1, 1, 1]),
            0,
            HelperLanePolicy::Strict,
        ),
        "helper lane mask ballot",
    );
    let ballot_mod = emit_frag_policy(
        &ballot_words,
        Some([1, 1, 1, 1]),
        0,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate must allow WQM mask ballot with !HelperInvocation");
    dump_module("helper_lane_policy_ballot", &ballot_mod.words);

    // 4-lane quad with lanes 0 and 2 covered, lanes 1 and 3 helpers (`helper_mask = 0b1010`),
    // and `exclude_helpers_from_ballot_shuffle = false`: only `!HelperInvocation` masking
    // makes `s_bcnt1_i32_b64` return 2 instead of 4.
    let out = eval_spirv_stage_wave_with(
        &ballot_mod.words,
        &[0],
        4,
        &mut BTreeMap::new(),
        &[],
        FragmentSimConfig {
            helper_mask: 0b1010,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(out[&(30, 0)][0], 2, "ballot must exclude helper lanes");

    // 2. Post-demote live-SCC `s_cmp_eq_u64 exec, 0`: Strict refuses `"helper lane mask ballot"`,
    //    Approximate masks the ballot with `!HelperInvocation`.
    let mut post_demote = vec![vopc(0x14, 242, 0)]; // v_cmpx_gt_f32 1.0, v0
    post_demote.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    post_demote.extend([
        sopc(0x12, EXEC_LO, 128), // s_cmp_eq_u64 exec, 0
        0xBF84_0001,              // s_cbranch_scc0 +1
        vop1(0x01, 2, 129),       // v_mov_b32 v2, 1
        S_ENDPGM,
    ]);

    assert_refused_what(
        emit_frag_policy(&post_demote, None, 0, HelperLanePolicy::Strict),
        "helper lane mask ballot",
    );
    let demote_mod = emit_frag_policy(&post_demote, None, 0, HelperLanePolicy::Approximate)
        .expect("Approximate must mask post-demote SCC ballot with !HelperInvocation");
    dump_module("helper_lane_policy_post_demote_ballot", &demote_mod.words);
    assert!(
        opcodes(&demote_mod.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "post-demote SCC test must emit GroupNonUniformBallot"
    );
}

#[test]
fn partial_wave_ballot_and_permlane_under_approximate_policy() {
    // 1. Partial wave32 Fragment `s_andn2_b64 s[4:5], exec, -1` followed by `s_bcnt1_i32_b64`:
    //    Strict refuses `"unlaunched mask bits"`, Approximate masks unlaunched lanes to 0.
    let mut frag_mask = vec![
        sop2(0x11, 4, EXEC_LO, 193), // s_andn2_b64 s[4:5], exec, -1
        sop1(0x10, 6, 4),            // s_bcnt1_i32_b64 s6, s[4:5]
        vop1(0x01, 1, 6),            // v_mov_b32 v1, s6
    ];
    frag_mask.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    frag_mask.push(S_ENDPGM);
    assert_refused_what(
        emit_frag_policy(&frag_mask, Some([1, 1, 1, 1]), 0, HelperLanePolicy::Strict),
        "unlaunched mask bits",
    );
    emit_frag_policy(
        &frag_mask,
        Some([1, 1, 1, 1]),
        0,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate must mask unlaunched ballot bits cleanly");

    // 2. Partial compute [16, 1, 1] `fi=1` `v_permlanex16_b32` with active `s_or_saveexec_b64 -1`:
    //    Strict refuses `"permlane unlaunched lane"`, Approximate masks unlaunched lanes cleanly.
    let perm_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7E02_0285,    // v_mov_b32 v1, 5
        0xBE8E_25C1,    // s_or_saveexec_b64 s[14:15], -1
        0xD778_0802,    // v_permlanex16_b32 v2, v1, 0, 0 fi:1
        (128 << 18) | (128 << 9) | 257,
        S_ENDPGM,
    ];
    let perm_prog = build(&perm_words, false);
    assert_refused_what(
        emit_compute_with_options(
            &perm_prog,
            &no_io(),
            2,
            [16, 1, 1],
            0,
            EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Strict),
        ),
        "permlane unlaunched lane",
    );
    emit_compute_with_options(
        &perm_prog,
        &no_io(),
        2,
        [16, 1, 1],
        0,
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .expect("Approximate must allow permlanex16 in partial wave with unlaunched EXEC");
}

#[test]
fn unproven_wqm_export_under_approximate_policy() {
    // Fragment `exp mrt0` reached while `exec` is in unproven WQM (`WqmOrigin::Unknown`):
    // Strict refuses `"side effect in wqm"`, while Approximate exempts fragment `exp`
    // output stores (Vulkan discards helper-lane fragment outputs).
    let mut words = vec![
        vopc(0x14, 240, 0),              // v_cmpx_gt_f32 0.5, v0
        sop1(0x04, 4, EXEC_LO),          // s_mov_b64 s[4:5], exec
        vopc(0x11, 240, 0),              // v_cmpx_lt_f32 0.5, v0
        sop1(0x04, 6, EXEC_LO),          // s_mov_b64 s[6:7], exec
        sop1(0x04, EXEC_LO, 4),          // s_mov_b64 exec, s[4:5]
        sop1(0x0A, EXEC_LO, EXEC_LO),    // s_wqm_b64 exec, exec
        sop2(0x13, EXEC_LO, EXEC_LO, 6), // s_xor_b64 exec, exec, s[6:7] -> WqmOrigin::Unknown
        vop1(0x01, 1, 129),              // v_mov_b32 v1, 1
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);

    assert_refused_what(
        emit_frag_policy(&words, Some([1, 1, 1, 1]), 0, HelperLanePolicy::Strict),
        "side effect in wqm",
    );
    let m = emit_frag_policy(&words, Some([1, 1, 1, 1]), 0, HelperLanePolicy::Approximate)
        .expect("Approximate must exempt unproven-WQM fragment exp");
    dump_module("helper_lane_policy_wqm_exp", &m.words);
    let out = eval_spirv_stage_wave(&m.words, &[0], 4, &mut BTreeMap::new(), &[]);
    assert_eq!(out[&(30, 0)], vec![1, 1, 1, 1]);
}
