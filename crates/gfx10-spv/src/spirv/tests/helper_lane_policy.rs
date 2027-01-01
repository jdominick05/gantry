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
    push[3] = 0x9000_0FAC;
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
        opcodes(&demote_mod.words).contains(&OP_GROUP_NON_UNIFORM_ANY),
        "post-demote SCC test must emit GroupNonUniformAny"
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

#[test]
fn insert_scoped_rejects_equivalent_and_non_transitive_cycle() {
    use crate::spirv::helper_lane::{HalfFaithful, HelperFaithful, insert_scoped};
    use std::collections::{HashMap, HashSet};

    let prog = build(&[S_ENDPGM], false);
    let mut wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, false).expect("wqm");

    let v = Value(100);
    let a = Value(1);
    let b = Value(2);
    let c = Value(3);
    let x = Value(4);
    let y = Value(5);
    let z = Value(6);

    // Mutually equivalent pair: `a <= b` and `b <= a` (`a != b`).
    wqm.sub_cache.entry(b).or_default().insert(a);
    wqm.sub_cache.entry(a).or_default().insert(b);
    // Strict ascent: `a < c` and `b < c` (`a, b <= c`, not `c <= a` or `c <= b`).
    wqm.sub_cache.entry(c).or_default().insert(a);
    wqm.sub_cache.entry(c).or_default().insert(b);
    // Non-transitive strict 3-cycle: `x < y < z < x`.
    wqm.sub_cache.entry(y).or_default().insert(x);
    wqm.sub_cache.entry(z).or_default().insert(y);
    wqm.sub_cache.entry(x).or_default().insert(z);

    let mut state = HelperFaithful::default();
    let mut visited: HashMap<(Value, HalfFaithful), HashSet<Value>> = HashMap::new();

    // First insert succeeds; equivalent distinct mask `b` must be rejected and keep `a`.
    assert!(insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::LO,
        v,
        a,
        &wqm
    ));
    assert_eq!(state.scoped_of(HalfFaithful::LO, v), Some(a));
    assert!(!insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::LO,
        v,
        b,
        &wqm
    ));
    assert_eq!(state.scoped_of(HalfFaithful::LO, v), Some(a));

    // Strict ascent to `c` succeeds; descending back to `a` or `b` is rejected.
    assert!(insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::LO,
        v,
        c,
        &wqm
    ));
    assert_eq!(state.scoped_of(HalfFaithful::LO, v), Some(c));
    assert!(!insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::LO,
        v,
        a,
        &wqm
    ));
    assert!(!insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::LO,
        v,
        b,
        &wqm
    ));
    assert_eq!(state.scoped_of(HalfFaithful::LO, v), Some(c));

    // Non-transitive 3-cycle on HI: advances strictly `x -> y -> z`, then
    // rejects revisiting `x` so `run_forward` cannot oscillate forever.
    assert!(insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::HI,
        v,
        x,
        &wqm
    ));
    assert!(insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::HI,
        v,
        y,
        &wqm
    ));
    assert!(insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::HI,
        v,
        z,
        &wqm
    ));
    assert!(!insert_scoped(
        &mut state,
        &mut visited,
        HalfFaithful::HI,
        v,
        x,
        &wqm
    ));
    assert_eq!(state.scoped_of(HalfFaithful::HI, v), Some(z));
}

#[allow(clippy::too_many_arguments)]
const fn sdwa_ext(
    src0: u32,
    s0: bool,
    src0_sel: u32,
    src0_sext: bool,
    src0_neg: bool,
    src0_abs: bool,
    src1_sel: u32,
    src1_sext: bool,
    src1_neg: bool,
    src1_abs: bool,
    dst_sel: u32,
    dst_unused: u32,
    clamp: bool,
    omod: u32,
) -> u32 {
    src0 | (dst_sel << 8)
        | (dst_unused << 11)
        | ((clamp as u32) << 13)
        | (omod << 14)
        | (src0_sel << 16)
        | ((src0_sext as u32) << 19)
        | ((src0_neg as u32) << 20)
        | ((src0_abs as u32) << 21)
        | ((s0 as u32) << 23)
        | (src1_sel << 24)
        | ((src1_sext as u32) << 27)
        | ((src1_neg as u32) << 28)
        | ((src1_abs as u32) << 29)
}

#[test]
fn scoped_mask_equivalent_copies_terminate() {
    // Two distinct mutually equivalent mask Values created from narrowed EXEC
    // (`s_mov_b64` / `s_wqm_b64` copies) reach `insert_scoped` for the same
    // `(v, half)` via partial-half SDWA preserve writes (the `p_old`/`cm` path).
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (save covered mask)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (WqmWide init of v2)
        vop1(0x01, 2, 128),           // v_mov_b32 v2, 0 (initial full-faithful dst)
        sop1(0x04, EXEC_LO, 12),      // s_mov_b64 exec, s[12:13]
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 -> narrow HelperOff M1
        sop1(0x04, 4, EXEC_LO),       // s_mov_b64 s[4:5], exec -> copy M2
        0x7E04_02F9,                  // v_mov_b32_sdwa v2, v0 src0:WORD_0 dst:WORD_0 PRESERVE
        sdwa_ext(
            0, false, 4, false, false, false, 6, false, false, false, 4, 2, false, 0,
        ),
        sop1(0x04, 6, 4),       // s_mov_b64 s[6:7], s[4:5] -> copy M3
        sop1(0x04, EXEC_LO, 6), // s_mov_b64 exec, s[6:7] -> restore equivalent mask
        sop1(0x0A, 8, 4),       // s_wqm_b64 s[8:9], s[4:5] (wqm_sources edge)
        0x7E04_02F9,            // v_mov_b32_sdwa v2, v0 src0:WORD_1 dst:WORD_1 PRESERVE
        sdwa_ext(
            0, false, 5, false, false, false, 6, false, false, false, 5, 2, false, 0,
        ),
        sop1(0x04, EXEC_LO, 8), // s_mov_b64 exec, s[8:9]
        vop1(0x01, 3, 256 + 2), // v_mov_b32 v3, v2
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    words.push(S_ENDPGM);

    let m = emit_frag_policy(&words, Some([3, 3, 3, 3]), 0, HelperLanePolicy::Strict)
        .expect("equivalent scoped masks must terminate cleanly with sound HelperFaithful");
    dump_module("helper_lane_scoped_equiv_masks", &m.words);
    assert!(
        opcodes(&m.words).contains(&OP_STORE),
        "emitted module must produce fragment output"
    );

    // Also assert exact HelperFaithful directly on the program: the final v2
    // written under equivalent narrowed HelperOff mask remains full-faithful
    // (or scoped cleanly without dropping termination/soundness).
    let program = build(&words, false);
    let wqm = crate::spirv::wqm::analyze_wqm(&program, Stage::Fragment, false).expect("wqm");
    let classes = crate::spirv::helper_lane::FragmentExecClasses::new(&program, &wqm, true);
    let faithful_seeds: std::collections::HashSet<Value> = program
        .inputs
        .iter()
        .filter(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .collect();
    let const_u32 = std::collections::HashMap::new();
    let unlaunched = crate::spirv::exec::unlaunched_mask_state(
        &program,
        &const_u32,
        false,
        None,
        Stage::Fragment,
    );
    let hf = classes.helper_faithful_with(
        &program,
        &wqm,
        false,
        true,
        &faithful_seeds,
        &const_u32,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &std::collections::HashSet::new(),
        &std::collections::HashSet::new(),
        &std::collections::HashMap::new(),
        &crate::spirv::pc_rel::PcRelPlan::default(),
        &[],
        &[],
        &unlaunched,
    );
    let v2_val = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| i.write(Reg::V(2)))
        .last()
        .expect("v2 write");
    let v3_val = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| i.write(Reg::V(3)))
        .expect("v3 write");
    let s8_val = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| {
            (i.name() == "s_wqm_b64")
                .then(|| i.write(Reg::S(8)))
                .flatten()
        })
        .expect("s_wqm_b64 write");
    assert!(
        hf.is_full(v2_val),
        "v2 (full seed preserved across equivalent HelperOff SDWA halves) must be full-faithful"
    );
    assert!(
        hf.is_faithful_on(
            v3_val,
            crate::spirv::helper_lane::HalfFaithful::FULL,
            s8_val,
            &wqm
        ),
        "v3 copied from v2 under s_wqm mask must be faithful on that mask"
    );
}

#[test]
fn vgpr_phi_equivalent_scope_arms_terminate() {
    // Diverging branch + merge with a VGPR phi whose arms execute under
    // distinct mutually equivalent masks (`v_cmpx` + `s_mov_b64` / `s_and_saveexec_b64`
    // + `s_wqm_b64`), exercising `phi_scope_lo`/`phi_scope_hi` in the outer
    // pruned-GFP loop.
    let mut words = vec![
        vop1(0x01, 2, 128),           // 0: v_mov_b32 v2, 0
        vopc(0x14, 240, 0),           // 1: v_cmpx_gt_f32 0.5, v0 (M1)
        sop1(0x04, 4, EXEC_LO),       // 2: s_mov_b64 s[4:5], exec (M2)
        sop1(0x04, 6, 4),             // 3: s_mov_b64 s[6:7], s[4:5] (M3)
        sop1(0x24, 8, 6),             // 4: s_and_saveexec_b64 s[8:9], s[6:7]
        0xBF88_0004,                  // 5: s_cbranch_execz +4 -> word 10 (else/merge)
        vop1(0x01, 2, 256),           // 6: v_mov_b32 v2, v0 (arm A under M3-equiv)
        sop1(0x04, EXEC_LO, 8),       // 7: s_mov_b64 exec, s[8:9]
        0xBF82_0003,                  // 8: s_branch +3 -> word 12 (merge)
        sop1(0x03, 10, 128),          // 9: nop filler (unreachable)
        sop1(0x04, EXEC_LO, 4),       // 10: s_mov_b64 exec, s[4:5] (arm B under M2-equiv)
        vop1(0x01, 2, 256),           // 11: v_mov_b32 v2, v0
        sop1(0x04, EXEC_LO, 6),       // 12: s_mov_b64 exec, s[6:7] (merge)
        sop1(0x0A, EXEC_LO, EXEC_LO), // 13: s_wqm_b64 exec, exec
        vop1(0x01, 3, 256 + 2),       // 14: v_mov_b32 v3, v2
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    words.push(S_ENDPGM);

    let m = emit_frag_policy(&words, Some([3, 3, 3, 3]), 0, HelperLanePolicy::Strict)
        .expect("VGPR phi with equivalent scope arms must terminate cleanly");
    dump_module("helper_lane_phi_equiv_scopes", &m.words);
    assert!(
        opcodes(&m.words).contains(&OP_STORE),
        "emitted module must produce fragment output"
    );
}

#[test]
fn large_single_block_fragment_helper_faithful_completes() {
    // Large single-block fragment shader with interleaved EXEC updates and a
    // scratch store/load pair: exercises the precomputed `exec_class`,
    // `exec_m`, `exec_faithful_source`, and `scratch_stores` paths without
    // wall-clock timing assertions.
    let build_large = |faithful_store: bool| -> Vec<u32> {
        let mut words = vec![
            sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
            sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
            sop1(0x03, 10, 128),          // s_mov_b32 s10, 0
            vop1(0x01, 5, 242),           // v_mov_b32 v5, 1.0
        ];
        // ~600 instructions in one basic block, toggling EXEC periodically.
        for i in 0..200u32 {
            words.push(vop1(0x01, 4, 128 + (i & 31))); // v_mov_b32 v4, imm
            if i % 25 == 0 {
                words.push(sop1(0x04, 14, EXEC_LO)); // s_mov_b64 s[14:15], exec
                words.push(sop1(0x04, EXEC_LO, 14)); // s_mov_b64 exec, s[14:15]
            }
            words.push(vop1(0x01, 5, 256 + 5)); // v_mov_b32 v5, v5
        }
        // Scratch store (v5 = faithful 1.0, or v7 = undef/unfaithful) + load.
        let store_src = if faithful_store { 5 } else { 7 };
        words.extend([
            0xDC70_4000, // scratch_store_dword off, v{store_src}, s10
            (10 << 16) | (store_src << 8),
            0xDC30_4000, // scratch_load_dword v6, off, s10
            (6 << 24) | (10 << 16),
            sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
            0x7E04_02FA,                      // v_mov_b32_dpp v2, v6 quad_perm:[1,1,1,1] fi:1
            dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
            sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13]
        ]);
        words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, true, true));
        words.push(S_ENDPGM);
        words
    };

    let faithful = build_large(true);
    let m = emit_frag_policy(&faithful, Some([2, 2, 2, 2]), 0, HelperLanePolicy::Strict)
        .expect("large single-block shader with faithful scratch must succeed");
    assert!(
        opcodes(&m.words).contains(&OP_STORE),
        "large faithful shader must emit fragment output"
    );

    let unfaithful = build_large(false);
    assert_refused_what(
        emit_frag_policy(&unfaithful, Some([2, 2, 2, 2]), 0, HelperLanePolicy::Strict),
        "dpp helper lane",
    );
}

#[test]
fn approximate_permlane_fi0_undef_entry_vgpr_fallback() {
    let parse_permlane_fallback = |words: &[u32],
                                   quad: bool|
     -> (
        u32,
        std::collections::HashSet<u32>,
        std::collections::HashMap<u32, u32>,
    ) {
        let mut undefs = std::collections::HashSet::new();
        let mut u32_consts = std::collections::HashMap::new();
        let mut u32_ty = None;
        let mut bool_ty = None;
        let mut valid_ids = std::collections::HashSet::new();
        let mut fallback = None;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            let inst = &words[i..i + wc];
            match op {
                20 if wc == 2 => bool_ty = Some(inst[1]), // OpTypeBool
                21 if wc == 4 && inst[2] == 32 && inst[3] == 0 => u32_ty = Some(inst[1]), // OpTypeInt 32 0
                46 if wc >= 3 => {
                    // OpUndef
                    undefs.insert(inst[2]);
                }
                43 if wc >= 4 && u32_ty == Some(inst[1]) => {
                    // OpConstant %u32
                    u32_consts.insert(inst[2], inst[3]);
                }
                OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT if !quad && wc >= 3 => {
                    valid_ids.insert(inst[2]);
                }
                OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                    if quad && wc >= 3 && bool_ty == Some(inst[1]) =>
                {
                    valid_ids.insert(inst[2]);
                }
                OP_SELECT if wc == 6 && u32_ty == Some(inst[1]) && valid_ids.contains(&inst[3]) => {
                    fallback = Some(inst[5]);
                    break;
                }
                _ => {}
            }
            i += wc;
        }
        (
            fallback.expect("permlane OpSelect fallback"),
            undefs,
            u32_consts,
        )
    };

    // 1. Non-quad compute partial wave [16, 1, 1], fi=0, bound_ctrl=0, unwritten entry v2:
    //    Strict refuses; Approximate substitutes constant 0 instead of OpUndef.
    let undef_words = [
        0x7E02_0285u32, // v_mov_b32 v1, 5
        0xBE8E_25C1,    // s_or_saveexec_b64 s[14:15], -1
        0xD778_0002,    // v_permlanex16_b32 v2, v1, 0, 0 (fi=0, bound_ctrl=0, old_dst=unwritten v2)
        (128 << 18) | (128 << 9) | 257,
        sop1(0x04, EXEC_LO, 14), // restore exec before side effect
        0xDC70_8000,             // global_store_dword v0, v2, s[0:1] (observe v2)
        0x0000_0200,
        S_ENDPGM,
    ];
    let undef_prog = build(&undef_words, false);
    assert_refused_what(
        emit_compute_with_options(
            &undef_prog,
            &no_io(),
            2,
            [16, 1, 1],
            0,
            EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Strict),
        ),
        "permlane unlaunched lane",
    );
    let m_undef = emit_compute_with_options(
        &undef_prog,
        &no_io(),
        2,
        [16, 1, 1],
        0,
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .expect("Approximate allows fi=0 permlane in partial wave");
    let (fb, undefs, u32_consts) = parse_permlane_fallback(&m_undef.words, false);
    assert!(
        !undefs.contains(&fb),
        "Approximate fi=0 permlane fallback must not use OpUndef"
    );
    assert_eq!(
        u32_consts.get(&fb).copied(),
        Some(0),
        "Approximate fi=0 permlane fallback for unwritten entry VGPR must be 0"
    );

    // 2. Non-quad compute partial wave [16, 1, 1], fi=0, bound_ctrl=0, defined v2 = 55:
    //    Approximate must preserve the defined old_dst (NOT replace it with 0).
    let def_words = [
        0x7E02_0285u32, // v_mov_b32 v1, 5
        0x7E04_02B7,    // v_mov_b32 v2, 55 (defined old_dst!)
        0xBE8E_25C1,    // s_or_saveexec_b64 s[14:15], -1
        0xD778_0002,    // v_permlanex16_b32 v2, v1, 0, 0 (fi=0, bound_ctrl=0)
        (128 << 18) | (128 << 9) | 257,
        sop1(0x04, EXEC_LO, 14), // restore exec before side effect
        0xDC70_8000,             // global_store_dword v0, v2, s[0:1] (observe v2)
        0x0000_0200,
        S_ENDPGM,
    ];
    let def_prog = build(&def_words, false);
    let m_def = emit_compute_with_options(
        &def_prog,
        &no_io(),
        2,
        [16, 1, 1],
        0,
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .expect("Approximate allows fi=0 permlane with defined old_dst");
    let (fb_def, undefs_def, u32_consts_def) = parse_permlane_fallback(&m_def.words, false);
    assert!(
        !undefs_def.contains(&fb_def),
        "defined old_dst fallback must not be OpUndef"
    );
    assert_ne!(
        u32_consts_def.get(&fb_def).copied(),
        Some(0),
        "defined old_dst (55) must not be replaced with 0"
    );

    // 3. Quad-local Fragment fi=0, bound_ctrl=0, unwritten entry v2 vs defined v2:
    let mut frag_undef = vec![
        vop1(0x01, 1, 0x85), // v_mov_b32 v1, 5
        sop1(0x03, 0, 0xFF), // s_mov_b32 s0, lit
        0x4444_0000,
        sop1(0x03, 1, 0xFF), // s_mov_b32 s1, lit
        0xCCCC_8888,
        sop1(0x25, 14, 0xC1), // s_or_saveexec_b64 s[14:15], -1
        0xD777_0002,          // v_permlane16_b32 v2, v1, s0, s1 (quad-local, fi=0, bc=0)
        (1 << 18) | 257,
        sop1(0x04, EXEC_LO, 14),
    ];
    frag_undef.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, true, true));
    frag_undef.push(S_ENDPGM);
    assert_refused_what(
        emit_frag_policy(&frag_undef, Some([2, 2, 2, 2]), 0, HelperLanePolicy::Strict),
        "permlane unlaunched lane",
    );
    let m_quad_undef = emit_frag_policy(
        &frag_undef,
        Some([2, 2, 2, 2]),
        0,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate allows quad-local fi=0 permlane");
    let (fb_qu, undefs_qu, consts_qu) = parse_permlane_fallback(&m_quad_undef.words, true);
    assert!(
        !undefs_qu.contains(&fb_qu),
        "quad-local Approximate fi=0 permlane fallback must not be OpUndef"
    );
    assert_eq!(
        consts_qu.get(&fb_qu).copied(),
        Some(0),
        "quad-local Approximate fi=0 permlane fallback for unwritten entry VGPR must be 0"
    );

    let mut frag_def = vec![
        vop1(0x01, 1, 0x85), // v_mov_b32 v1, 5
        vop1(0x01, 2, 0xB7), // v_mov_b32 v2, 55 (defined old_dst!)
        sop1(0x03, 0, 0xFF),
        0x4444_0000,
        sop1(0x03, 1, 0xFF),
        0xCCCC_8888,
        sop1(0x25, 14, 0xC1),
        0xD777_0002,
        (1 << 18) | 257,
        sop1(0x04, EXEC_LO, 14),
    ];
    frag_def.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, true, true));
    frag_def.push(S_ENDPGM);
    let m_quad_def = emit_frag_policy(
        &frag_def,
        Some([2, 2, 2, 2]),
        0,
        HelperLanePolicy::Approximate,
    )
    .expect("Approximate allows quad-local fi=0 permlane with defined old_dst");
    let (fb_qd, undefs_qd, consts_qd) = parse_permlane_fallback(&m_quad_def.words, true);
    assert!(
        !undefs_qd.contains(&fb_qd),
        "quad-local defined old_dst fallback must not be OpUndef"
    );
    assert_ne!(
        consts_qd.get(&fb_qd).copied(),
        Some(0),
        "quad-local defined old_dst (55) must not be replaced with 0"
    );
}
