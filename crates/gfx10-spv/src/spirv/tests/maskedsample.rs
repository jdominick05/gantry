//! RFC 0007 section 6.6 (issue #380): an implicit-LOD sample under a
//! narrowed, non-exact EXEC.
//!
//! The recorded device assumption is that inactive lanes in an active quad
//! contribute their current VGPR coordinates to the quad derivatives, the
//! result is written only to EXEC-active lanes, and a quad with no active
//! lane keeps its old destination values. The expectations below are that
//! rule written out per lane — derivatives over all four lanes of the quad
//! from the per-lane coordinates, an EXEC select on the result — and run
//! against the repository interpreter, which derives the mip level from
//! the same quad derivatives (`OpImageSampleImplicitLod` in
//! `tests/mod.rs`) and reads the level's texel. The coordinates come from
//! `v_interp_p2_f32` under a whole-quad bracket, so they are helper-exact
//! by section 6.5's rule; the refusals are the shapes that proof rejects.

use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const OUT: u64 = 0x2000;
/// The destination's old value, kept wherever EXEC is off at the sample.
const OLD_BITS: u32 = 7.0f32.to_bits();
/// One constant texel word per mip level, so the selected level is the value.
const LEVEL_WORD: [u32; 3] = [111, 222, 333];
const COORDS: [f32; 8] = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75];

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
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

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing program input {reg:?}"))
}

/// The sample program: coordinates from the interpolant inside a WQM
/// bracket, EXEC restored, `narrow` applied, the implicit sample into
/// `v[6:9]`, EXEC restored again, and `v6` stored at `OUT + u * 64`
/// (lane * 16 bytes for these coordinates) through the descriptor in
/// `s[16:19]`.
fn sample_words(narrow: &[u32], bracket: bool, sample_word0: u32) -> Vec<u32> {
    let mut w = Vec::new();
    if bracket {
        w.push(sop1(0x04, 12, EXEC_LO)); // s_mov_b64 s[12:13], exec
        w.push(sop1(0x0A, EXEC_LO, EXEC_LO)); // s_wqm_b64 exec, exec
    }
    w.extend([
        vintrp(0, 4, 0, 0, 0), // v_interp_p1_f32 v4, v0, attr0.x
        vintrp(1, 4, 0, 0, 1), // v_interp_p2_f32 v4, v1, attr0.x
        vintrp(0, 5, 0, 1, 0), // v_interp_p1_f32 v5, v0, attr0.y
        vintrp(1, 5, 0, 1, 1), // v_interp_p2_f32 v5, v1, attr0.y
        vop1(0x01, 6, 255),
        OLD_BITS,
    ]);
    if bracket {
        w.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    }
    w.extend_from_slice(narrow);
    w.extend([
        sample_word0, // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0604,
        sop1(0x04, EXEC_LO, 12), // s_mov_b64 exec, s[12:13] (when bracketed)
        vop2(0x08, 11, 255, 4),  // v_mul_f32 v11, 64.0, v4
        64.0f32.to_bits(),
        vop1(0x07, 11, 256 + 11), // v_cvt_u32_f32 v11, v11
        0xDC70_8000,              // global_store_dword v11, v6, s[16:17]
        (16 << 16) | (6 << 8) | 11,
        S_ENDPGM,
    ]);
    w
}

fn fragment_io(program: &Program) -> Io {
    Io {
        inputs: vec![
            (
                input_of(program, Reg::V(0)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_of(program, Reg::V(1)),
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn emit(words: &[u32]) -> Result<SpirvModule, ShaderError> {
    let program = build(words, false);
    let root = RootBlock::layout(&[RootShape::Constants(20)], false).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..20)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    emit_fragment_root(&program, &fragment_io(&program), &root, &bindings)
}

fn refusal(words: &[u32]) -> &'static str {
    match emit(words) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

/// The mip level the quad derivatives select, from the section 6.6 rule:
/// derivatives over all four lanes (active or not), rho from the base
/// level's texel counts, nearest level clamped to the chain.
fn expected_level(lane: usize) -> usize {
    let base = lane & !3;
    let q = &COORDS[base..base + 4];
    let ddx = ((q[1] - q[0]) + (q[3] - q[2])) / 2.0;
    let ddy = ((q[2] - q[0]) + (q[3] - q[1])) / 2.0;
    let rho = (ddx * 64.0)
        .hypot(ddx * 64.0)
        .max((ddy * 64.0).hypot(ddy * 64.0));
    let lod = rho.log2();
    ((lod + 0.5).floor() as i64).clamp(0, 2) as usize
}

fn run(words: &[u32], dump_name: &str) -> Vec<u32> {
    let module = emit(words).expect("the masked implicit sample translates");
    dump_module(dump_name, &module.words);
    assert!(
        opcodes(&module.words).contains(&87) || opcodes(&module.words).contains(&105),
        "the sample stays implicit (or queries its LOD)"
    );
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
    (0..8)
        .map(|lane| {
            memory
                .get(&(OUT + lane as u64 * 16))
                .copied()
                .unwrap_or(0xDEAD_BEEF)
        })
        .collect()
}

/// The expected stored `v6` per lane for a predicate on the coordinate:
/// active lanes take the level the full-quad derivatives select (the
/// inactive neighbours' coordinates included), inactive lanes keep OLD.
fn expected(active: impl Fn(f32) -> bool) -> Vec<u32> {
    COORDS
        .iter()
        .enumerate()
        .map(|(lane, &u)| {
            if active(u) {
                LEVEL_WORD[expected_level(lane)]
            } else {
                OLD_BITS
            }
        })
        .collect()
}

#[test]
fn a_masked_implicit_sample_derives_from_the_inactive_lanes_coordinates() {
    // Only lane 0 of quad 0 is EXEC-active (u < 0.1); its derivatives come
    // from lanes 1..3, whose coordinates it never computes under the
    // narrowed mask. Quad 1 has no active lane at all.
    let narrow = [vopc(0x14, 255, 4), 0.1f32.to_bits()]; // v_cmpx_gt_f32 0.1, v4
    let got = run(
        &sample_words(&narrow, true, 0xF080_0F08),
        "fs_masked_sample",
    );
    assert_eq!(got, expected(|u| u < 0.1));
    // The discrimination this lane proves: with only lane 0 active, an
    // active-lanes-only derivative is zero (level 0, word 111), while the
    // recorded assumption gives level 2 (word 333).
    assert_eq!(got[0], LEVEL_WORD[2]);
    assert_eq!(got[4..], [OLD_BITS; 4], "the fully inactive quad keeps OLD");
}

#[test]
fn a_masked_implicit_sample_with_an_active_neighbour_uses_every_lane() {
    // Two successive compares keep only lane 2 of quad 0 (0.4 < u < 0.6):
    // the active lane's neighbours on both sides are EXEC-off.
    let narrow = [
        vopc(0x11, 255, 4),
        0.4f32.to_bits(), // v_cmpx_lt_f32 0.4, v4: u > 0.4
        vopc(0x14, 255, 4),
        0.6f32.to_bits(), // v_cmpx_gt_f32 0.6, v4: u < 0.6
    ];
    let got = run(
        &sample_words(&narrow, true, 0xF080_0F08),
        "fs_masked_sample_neighbour",
    );
    assert_eq!(got, expected(|u| (0.4..0.6).contains(&u)));
    assert_eq!(got[2], LEVEL_WORD[2]);
}

#[test]
fn a_masked_implicit_sample_without_helper_exact_coordinates_is_refused() {
    // The same program with no WQM bracket: the interpolant is written
    // only under the entry (HelperOff) mask, so a helper lane's coordinate
    // cannot be proved to be the console's.
    let narrow = [vopc(0x14, 255, 4), 0.1f32.to_bits()];
    assert_eq!(
        refusal(&sample_words(&narrow, false, 0xF080_0F08)),
        "masked image sample helper lane"
    );
}

#[test]
fn a_masked_get_lod_needs_the_same_proof() {
    // `image_get_lod v[6:7], v[4:5], s[0:7], s[8:11] dmask:0x3 dim:2D`,
    // bracketed and narrowed: translates. Without the bracket it refuses
    // by the helper-lane name.
    let narrow = [vopc(0x14, 255, 4), 0.1f32.to_bits()];
    // The get_lod word0 with the sample's word1 (vdata 6, vaddr 4).
    let get_lod = |bracket: bool| sample_words(&narrow, bracket, 0xF180_0308);
    emit(&get_lod(true)).expect("a bracketed masked get_lod translates");
    assert_eq!(refusal(&get_lod(false)), "masked image sample helper lane");
    // Executed: the stored value is the query's clamped LOD. Lane 0 is
    // the only EXEC-active lane; its raw LOD from the full quad's
    // derivatives is above the chain top (2), so it stores 2.0, and every
    // inactive lane keeps OLD.
    let got = run(&get_lod(true), "fs_masked_get_lod");
    let mut want = vec![OLD_BITS; 8];
    want[0] = 2.0f32.to_bits();
    assert_eq!(got, want);
}

#[test]
fn a_masked_implicit_sample_with_a_lane_varying_descriptor_is_refused() {
    // After narrowing, the EXEC mask pair overwrites the T#'s first dword
    // (`s_mov_b64 s[0:1], exec`): the descriptor is lane-varying.
    let mut narrow = vec![vopc(0x14, 255, 4), 0.1f32.to_bits()];
    narrow.push(sop1(0x04, 0, EXEC_LO)); // s_mov_b64 s[0:1], exec
    assert_eq!(
        refusal(&sample_words(&narrow, true, 0xF080_0F08)),
        "masked image sample"
    );
}

#[test]
fn entry_and_exact_wqm_exec_samples_follow_efem_policy_issue_386() {
    // #386 closure under EFEM (#466, #469):
    // - Straight-line entry-EXEC (`!uses_exec`): Vulkan's implicit quad
    //   derivatives extrapolate `v_interp` across the quad (matches hardware).
    // - `uses_exec == true` entry-EXEC (sample before `s_wqm`) and `wqm_exact`
    //   (`s_wqm_b64 exec, exec`): EFEM initializes `entry_exec = !HelperInvocation`
    //   (`BuiltIn HelperInvocation` + `Volatile`), so pre-WQM `v_interp` leaves
    //   helper lanes `OpUndef` matching hardware (rather than inventing covered
    //   writes). Narrowed/masked implicit-LOD samples continue to enforce
    //   `HalfFaithful` coordinates (`masked image sample helper lane`).
    let coords = [
        vintrp(0, 4, 0, 0, 0), // v_interp_p1_f32 v4, v0, attr0.x
        vintrp(1, 4, 0, 0, 1), // v_interp_p2_f32 v4, v1, attr0.x
        vintrp(0, 5, 0, 1, 0), // v_interp_p1_f32 v5, v0, attr0.y
        vintrp(1, 5, 0, 1, 1), // v_interp_p2_f32 v5, v1, attr0.y
        vop1(0x01, 6, 255),
        OLD_BITS,
    ];
    let sample = [0xF080_0F08, 0x0040_0604]; // image_sample v[6:9], v[4:5], s[0:7], s[8:19]
    let mut entry = coords.to_vec();
    entry.extend(sample);
    entry.push(S_ENDPGM);
    let m_entry = emit(&entry).expect("straight-line entry-EXEC implicit sample translates (#386)");
    assert!(
        !instructions(&m_entry.words)
            .iter()
            .any(|(op, a)| *op == OP_DECORATE && a.len() >= 3 && a[1] == 11 && a[2] == 23),
        "straight-line !uses_exec omits HelperInvocation"
    );

    let mut uses_exec_entry = coords.to_vec();
    uses_exec_entry.extend(sample);
    uses_exec_entry.extend([
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec
        0xBEFE_0A7E,             // s_wqm_b64 exec, exec (after entry-EXEC sample)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        S_ENDPGM,
    ]);
    let m_uses_exec_entry = emit(&uses_exec_entry)
        .expect("uses_exec entry-EXEC implicit sample translates under EFEM (#386)");
    assert!(
        instructions(&m_uses_exec_entry.words)
            .iter()
            .any(|(op, a)| *op == OP_DECORATE && a.len() >= 3 && a[1] == 11 && a[2] == 23),
        "uses_exec entry-EXEC sample enables EFEM HelperInvocation"
    );

    let mut exact_wqm = coords.to_vec();
    exact_wqm.push(0xBEFE_0A7E); // s_wqm_b64 exec, exec
    exact_wqm.extend(sample);
    exact_wqm.push(S_ENDPGM);
    let m_exact = emit(&exact_wqm).expect("exact-WQM implicit sample translates under EFEM (#386)");
    assert!(
        instructions(&m_exact.words)
            .iter()
            .any(|(op, a)| *op == OP_DECORATE && a.len() >= 3 && a[1] == 11 && a[2] == 23),
        "exact-WQM sample enables EFEM HelperInvocation so pre-WQM helpers stay OpUndef"
    );
}

#[test]
fn a_masked_implicit_sample_with_tfe_or_lwe_is_refused_by_name() {
    // `tfe` writes a status VGPR at DST+1 and `lwe` may report a clamped
    // LOD there: side effects beyond the result, visible for inactive
    // lanes, so they refuse before the masked-sample proof.
    let narrow = [vopc(0x14, 255, 4), 0.1f32.to_bits()];
    assert_eq!(
        refusal(&sample_words(&narrow, true, 0xF080_0F08 | (1 << 16))),
        "image tfe"
    );
    assert_eq!(
        refusal(&sample_words(&narrow, true, 0xF080_0F08 | (1 << 17))),
        "image lwe"
    );
}

const fn s_branch(rel_dwords: i32) -> u32 {
    0xBF82_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_scc0(rel_dwords: i32) -> u32 {
    0xBF84_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_load_dword(sdst: u32, sbase: u32, offset: i32) -> [u32; 2] {
    [
        0xF400_0000 | (sdst << 6) | (sbase >> 1),
        ((crate::gfx10::NULL as u32) << 25) | ((offset as u32) & 0x001F_FFFF),
    ]
}

/// Loop-preserved WQM (`BB0: save entry, s_wqm` -> `BB1: loop header` ->
/// `BB2: no-EXEC-phi/no-EXEC-write block` computing coords from `s_load` +
/// SOP -> `BB3: s_mov save/narrow/image_sample/s_mov restore` -> `BB1`) ->
/// `BB_exit: s_and restore, store`.
fn loop_sample_words(restore_in_loop: bool) -> Vec<u32> {
    let mut w = vec![
        sop1(0x04, 18, EXEC_LO),      // 0: s_mov_b64 s[18:19], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // 1: s_wqm_b64 exec, exec
        sop1(0x03, 20, 128),          // 2: s_mov_b32 s20, 0
        vop1(0x01, 6, 255),           // 3: v_mov_b32 v6, OLD_BITS
        OLD_BITS,                     // 4
    ];
    let header_idx = w.len(); // 5
    w.push(0xBF0A_8114); // 5: s_cmp_lt_u32 s20, 1
    let cbranch_idx = w.len(); // 6
    w.push(0); // placeholder for s_cbranch_scc0 -> exit

    // BB2 (no EXEC phi, no EXEC write): scalar-loaded offset -> SOP -> coord VGPRs.
    w.extend(s_load_dword(22, 14, 0)); // 7..8: s_load_dword s22, s[14:15], null
    w.push(sop2(0x00, 23, 22, 128)); // 9: s_add_u32 s23, s22, 0
    w.push(vintrp(0, 4, 0, 0, 0)); // 10: v_interp_p1_f32 v4, v0, attr0.x
    w.push(vintrp(1, 4, 0, 0, 1)); // 11: v_interp_p2_f32 v4, v1, attr0.x
    w.push(vintrp(0, 5, 0, 1, 0)); // 12: v_interp_p1_f32 v5, v0, attr0.y
    w.push(vintrp(1, 5, 0, 1, 1)); // 13: v_interp_p2_f32 v5, v1, attr0.y
    w.push(vop2(0x03, 4, 23, 4)); // 14: v_add_f32 v4, s23, v4
    w.push(vop2(0x03, 5, 23, 5)); // 15: v_add_f32 v5, s23, v5
    w.push(s_branch(0)); // 16: explicit block boundary before narrowing block

    // BB3: save EXEC, narrow, implicit sample, restore via s_mov_b64, loop back.
    w.push(sop1(0x04, 12, EXEC_LO)); // s_mov_b64 s[12:13], exec
    w.push(vopc(0x14, 255, 4)); // v_cmpx_gt_f32 0.1, v4
    w.push(0.1f32.to_bits());
    w.extend([0xF080_0F08, 0x0040_0604]); // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
    if restore_in_loop {
        w.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    }
    w.push(sop2(0x00, 20, 20, 129)); // s_add_u32 s20, s20, 1
    let back_idx = w.len();
    w.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = w.len();
    w[cbranch_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_idx as i32 + 1));

    // BB_exit: restore saved entry EXEC and store v6.
    w.push(sop2(0x0F, EXEC_LO, EXEC_LO, 18)); // s_and_b64 exec, exec, s[18:19]
    w.push(vop2(0x08, 11, 255, 4)); // v_mul_f32 v11, 64.0, v4
    w.push(64.0f32.to_bits());
    w.push(vop1(0x07, 11, 256 + 11)); // v_cvt_u32_f32 v11, v11
    w.extend([0xDC70_8000, (16 << 16) | (6 << 8) | 11]); // global_store_dword v11, v6, s[16:17]
    w.push(S_ENDPGM);
    w
}

#[test]
fn loop_preserved_wqm_implicit_sample_with_scalar_loaded_coords_executes() {
    let words = loop_sample_words(true);
    let module = emit(&words).expect("loop-preserved WQM implicit sample translates");
    dump_module("fs_masked_sample_loop", &module.words);

    let mut images = WaveImages::default();
    images.sampled_2d_mips.insert(
        1,
        vec![
            (64, 64, vec![[LEVEL_WORD[0], 0, 0, 0]; 64 * 64]),
            (32, 32, vec![[LEVEL_WORD[1], 0, 0, 0]; 32 * 32]),
            (16, 16, vec![[LEVEL_WORD[2], 0, 0, 0]; 16 * 16]),
        ],
    );
    const SCALAR_ADDR: u64 = 0x4000;
    let mut push = [0u32; 20];
    push[0] = 1;
    push[3] = 0x9000_0FAC;
    push[8] = 1;
    push[14] = SCALAR_ADDR as u32;
    push[15] = (SCALAR_ADDR >> 32) as u32;
    push[16] = OUT as u32;
    push[17] = (OUT >> 32) as u32;
    push[18] = 4096;
    let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = COORDS
        .iter()
        .map(|&u| vec![(30, 0, [u.to_bits(), u.to_bits(), 0, 0])])
        .collect();
    let mut memory = std::collections::BTreeMap::new();
    memory.insert(SCALAR_ADDR, 0.0f32.to_bits());
    eval_spirv_stage_wave_images(&module.words, &push, &mut memory, &lane_inputs, &mut images);
    let got: Vec<u32> = (0..8)
        .map(|lane| {
            memory
                .get(&(OUT + lane as u64 * 16))
                .copied()
                .unwrap_or(0xDEAD_BEEF)
        })
        .collect();
    assert_eq!(got, expected(|u| u < 0.1));
    assert_eq!(got[0], LEVEL_WORD[2]);
    assert_eq!(got[4..], [OLD_BITS; 4]);
}

#[test]
fn helper_exact_data_values_includes_loop_scalar_loaded_coords() {
    let words = loop_sample_words(true);
    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("cfg plan");
    let wqm = crate::spirv::wqm::analyze_wqm(&program, Stage::Fragment, plan.entry_preheader)
        .expect("wqm");

    // Collect the coordinate SSA values actually read by `image_sample`.
    let sample_inst = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "image_sample")
        .expect("image_sample");
    let coord_v4 = sample_inst.read(Reg::V(4)).expect("v4 coord");
    let coord_v5 = sample_inst.read(Reg::V(5)).expect("v5 coord");
    let sop_s23 = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "s_add_u32" && i.write(Reg::S(23)).is_some())
        .and_then(|i| i.write(Reg::S(23)))
        .expect("s23");

    let mut defined: HashSet<Value> = program
        .inputs
        .iter()
        .filter(|(r, _)| matches!(r, Reg::S(c) if *c < 20) || matches!(r, Reg::V(0 | 1)))
        .map(|&(_, v)| v)
        .collect();
    defined.insert(input_of(&program, Reg::V(0)));
    defined.insert(input_of(&program, Reg::V(1)));

    // Verify both with real `wqm` AND with an empty `wqm.exact` (proving
    // `exec_classes` + `exec_class_at` independently of `wqm.exact`!).
    let mut wqm_no_exact = wqm.clone();
    wqm_no_exact.exact.clear();
    for state in [&wqm, &wqm_no_exact] {
        let helper_exact = crate::spirv::helper_lane::helper_exact_data_values(
            &program,
            state,
            plan.entry_preheader,
            &defined,
        );
        assert!(
            helper_exact.contains(&sop_s23),
            "SOP in no-EXEC-phi loop body block must be helper-exact via exec_class_at"
        );
        assert!(
            helper_exact.contains(&coord_v4) && helper_exact.contains(&coord_v5),
            "loop-body scalar-loaded coordinate VGPRs must be in helper_exact_data_values"
        );
    }
}

#[test]
fn loop_unrestored_narrowing_and_seedless_or_mixed_preds_refuse() {
    // 1. Unrestored narrowing back-edge: loop header EXEC phi drops out of
    //    `wqm.exact` and `WqmWide`, so the implicit sample refuses by name.
    assert_eq!(
        refusal(&loop_sample_words(false)),
        "masked image sample helper lane"
    );

    // 2. Seedless phi cycle feeding `s_wqm`/`s_and` in a hand-built Program:
    //    neither `wqm.exact` nor `wqm_wide` (`helper_exact_data_values`)
    //    accepts the cycle or its consumers.
    let exec = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let s12 = Reg::S(12);
    let s14 = Reg::S(14);
    let decoded =
        |words: &[u32], offset: usize, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>| {
            let mut all = words.to_vec();
            all.push(S_ENDPGM);
            let bytes: Vec<u8> = all.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut machine = crate::gfx10::decode(&bytes).expect("decode").remove(0);
            machine.offset = offset;
            let fields = machine.fields(false);
            crate::ir::Inst {
                machine,
                fields,
                reads,
                writes,
            }
        };
    let cycle_prog = Program {
        wave64: false,
        vgprs: 8,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![
            crate::ir::Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![
                    decoded(
                        &[sop1(0x0A, EXEC_LO, EXEC_LO)],
                        0,
                        vec![(exec, Value(1))],
                        vec![(exec, Value(2)), (exec_hi, Value(3))],
                    ),
                    decoded(&[0xBF82_0000], 4, vec![], vec![]),
                ],
                exit: crate::ir::Exit::Jump(1),
            },
            crate::ir::Block {
                offset: 8,
                preds: vec![0, 2],
                phis: vec![crate::ir::Phi {
                    reg: s12,
                    value: Value(10),
                    args: vec![Value(11), Value(10)],
                }],
                insts: vec![decoded(&[0xBF82_0000], 8, vec![], vec![])],
                exit: crate::ir::Exit::Jump(2),
            },
            crate::ir::Block {
                offset: 12,
                preds: vec![1],
                phis: vec![crate::ir::Phi {
                    reg: s14,
                    value: Value(11),
                    args: vec![Value(10)],
                }],
                insts: vec![
                    decoded(
                        &[sop2(0x0F, EXEC_LO, 12, EXEC_LO)],
                        12,
                        vec![(s12, Value(10)), (exec, Value(2))],
                        vec![
                            (exec, Value(20)),
                            (exec_hi, Value(21)),
                            (Reg::Scc, Value(22)),
                        ],
                    ),
                    decoded(
                        &[sop1(0x0A, EXEC_LO, 12)],
                        16,
                        vec![(s12, Value(10))],
                        vec![(exec, Value(30)), (exec_hi, Value(31))],
                    ),
                    decoded(
                        &[0x7E00_02F2], // v_mov_b32 v0, 1.0 under s_and(cycle, wqm)
                        20,
                        vec![(exec, Value(20)), (Reg::V(0), Value(40))],
                        vec![(Reg::V(0), Value(41))],
                    ),
                    decoded(
                        &[0x7E02_02F2], // v_mov_b32 v1, 1.0 under s_wqm(cycle)
                        24,
                        vec![(exec, Value(30)), (Reg::V(1), Value(42))],
                        vec![(Reg::V(1), Value(43))],
                    ),
                ],
                exit: crate::ir::Exit::End,
            },
        ],
        inputs: vec![(exec, Value(1))],
    };
    let wqm_cycle =
        crate::spirv::wqm::analyze_wqm(&cycle_prog, Stage::Fragment, false).expect("wqm");
    assert!(!wqm_cycle.exact.contains(&Value(10)));
    assert!(!wqm_cycle.exact.contains(&Value(20)));
    let hexact_cycle = crate::spirv::helper_lane::helper_exact_data_values(
        &cycle_prog,
        &wqm_cycle,
        false,
        &HashSet::new(),
    );
    assert!(
        !hexact_cycle.contains(&Value(41)),
        "s_and(cycle, wqm) must not be WqmWide"
    );
    assert!(
        !hexact_cycle.contains(&Value(43)),
        "s_wqm(cycle) must not be WqmWide"
    );

    // 3. Mixed WqmWide + Unsafe predecessors entering a no-EXEC-phi block -> Unsafe.
    let mixed_pred_prog = Program {
        wave64: false,
        vgprs: 4,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![
            crate::ir::Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![decoded(
                    &[0xBF84_0000],
                    0,
                    vec![(Reg::Scc, Value(9))],
                    vec![],
                )],
                exit: crate::ir::Exit::Branch {
                    taken: 1,
                    not_taken: 2,
                },
            },
            crate::ir::Block {
                offset: 4,
                preds: vec![0],
                phis: Vec::new(),
                insts: vec![decoded(
                    &[sop1(0x0A, EXEC_LO, EXEC_LO)],
                    4,
                    vec![(exec, Value(1))],
                    vec![(exec, Value(2)), (exec_hi, Value(3))],
                )],
                exit: crate::ir::Exit::Jump(3),
            },
            crate::ir::Block {
                offset: 8,
                preds: vec![0],
                phis: Vec::new(),
                insts: vec![decoded(
                    &[vopc(0x14, 240, 0)],
                    8,
                    vec![(exec, Value(1)), (Reg::V(0), Value(5))],
                    vec![(exec, Value(4)), (exec_hi, Value(6))],
                )],
                exit: crate::ir::Exit::Jump(3),
            },
            crate::ir::Block {
                offset: 12,
                preds: vec![1, 2],
                phis: Vec::new(), // No EXEC phi!
                insts: vec![decoded(
                    &[vop1(0x01, 2, 5)], // VALU `v_mov_b32 v2, s5` in mixed-pred block (requires WqmWide)
                    12,
                    vec![(Reg::S(5), Value(50))],
                    vec![(Reg::V(2), Value(51))],
                )],
                exit: crate::ir::Exit::End,
            },
        ],
        inputs: vec![(exec, Value(1)), (Reg::S(5), Value(50))],
    };
    let wqm_mixed =
        crate::spirv::wqm::analyze_wqm(&mixed_pred_prog, Stage::Fragment, false).expect("wqm");
    let hexact_mixed = crate::spirv::helper_lane::helper_exact_data_values(
        &mixed_pred_prog,
        &wqm_mixed,
        false,
        &HashSet::from([Value(50)]),
    );
    assert!(
        !hexact_mixed.contains(&Value(51)),
        "VALU in block with WqmWide + Unsafe preds must get Unsafe from exec_class_at"
    );

    // 4. Block-0 loop header with no EXEC phi and an Unsafe back-edge -> Unsafe.
    let block0_backedge_prog = Program {
        wave64: false,
        vgprs: 4,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![crate::ir::Block {
            offset: 0,
            preds: vec![0],
            phis: Vec::new(),
            insts: vec![
                decoded(
                    &[vop1(0x01, 2, 5)], // VALU at start of block 0 before any EXEC write
                    0,
                    vec![(Reg::S(5), Value(50))],
                    vec![(Reg::V(2), Value(51))],
                ),
                decoded(
                    &[sop1(0x0A, EXEC_LO, EXEC_LO)],
                    4,
                    vec![(exec, Value(1))],
                    vec![(exec, Value(2)), (exec_hi, Value(3))],
                ),
                decoded(
                    &[vopc(0x14, 240, 0)],
                    8,
                    vec![(exec, Value(2)), (Reg::V(0), Value(5))],
                    vec![(exec, Value(4)), (exec_hi, Value(6))],
                ),
            ],
            exit: crate::ir::Exit::Branch {
                taken: 0,
                not_taken: 0,
            },
        }],
        inputs: vec![(exec, Value(1)), (Reg::S(5), Value(50))],
    };
    let wqm_b0 =
        crate::spirv::wqm::analyze_wqm(&block0_backedge_prog, Stage::Fragment, true).expect("wqm");
    let hexact_b0 = crate::spirv::helper_lane::helper_exact_data_values(
        &block0_backedge_prog,
        &wqm_b0,
        true,
        &HashSet::from([Value(50)]),
    );
    assert!(
        !hexact_b0.contains(&Value(51)),
        "block-0 header with Unsafe back-edge must meet entry HelperOff + back-edge Unsafe -> Unsafe"
    );
}

#[test]
fn masked_sample_slice4_expansions_and_refusals() {
    let root = RootBlock::layout(&[RootShape::Constants(16)], true).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..16)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let bary_io = |p: &Program| -> Io {
        let mut ins = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                ins.push((
                    v,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: reg,
                    },
                ));
            }
        }
        Io {
            inputs: ins,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        }
    };
    let emit_bary = |words: &[u32]| -> Result<SpirvModule, ShaderError> {
        let p = build(words, false);
        emit_fragment_root(&p, &bary_io(&p), &root, &bindings)
    };
    let refusal_bary = |words: &[u32]| -> &'static str {
        match emit_bary(words) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected refusal, got {:?}", other.map(|m| m.words.len())),
        }
    };
    let emit_bary_half0 = |words: &[u32]| -> Result<SpirvModule, ShaderError> {
        let p = build(words, false);
        emit_fragment_root_with(
            &p,
            &bary_io(&p),
            &root,
            &bindings,
            &ParamWidths::with_half_rows([0]),
        )
    };
    let mut images = WaveImages::default();
    images.sampled_2d_mips.insert(
        1,
        vec![
            (8, 8, vec![[0x3F80_0000, 0, 0, 0]; 8 * 8]),
            (4, 4, vec![[0, 0x3F80_0000, 0, 0]; 4 * 4]),
            (2, 2, vec![[0, 0, 0x3F80_0000, 0]; 2 * 2]),
        ],
    );
    let mut push = [0u32; 16];
    push[0] = 1;
    push[3] = 0x9000_0FAC;
    push[8] = 1;

    let lane_inputs = [
        vec![
            (30, 0, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
            (11, 15, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [1.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
            (11, 15, [1.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [0.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
            (11, 15, [0.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [1.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
            (11, 15, [1.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
        ],
    ];

    // 1. `a16` 1D masked sample requires ONLY `LO` (single-half `p2` over `p1ll` accepted!),
    //    whereas `a16` 2D masked sample with only `LO` faithful MUST refuse!
    let a16_1d_ok = {
        let mut w = vec![sop1(0x04, 12, EXEC_LO), sop1(0x0A, EXEC_LO, EXEC_LO)];
        w.extend(super::half_interp::p1ll(4, 0, 0, 0, 0));
        w.extend(super::half_interp::p2h(4, 0, 0, 0, 1, 4, false)); // ONLY LO faithful!
        w.extend([
            sop2(0x0F, EXEC_LO, EXEC_LO, 12),
            vop1(0x07, 5, 256 + 4),
            vopc(0xD2, 128, 5), // cmpx narrow
            0xF080_0F00,        // image_sample dim:1D(0<<3=0) dmask:0xf
            0x4040_0604,        // a16=1
            sop1(0x04, EXEC_LO, 12),
            0xF800_080F,
            0x0908_0706,
            S_ENDPGM,
        ]);
        w
    };
    let a16_2d_missing_hi_bad = {
        let mut w = vec![sop1(0x04, 12, EXEC_LO), sop1(0x0A, EXEC_LO, EXEC_LO)];
        w.extend(super::half_interp::p1ll(4, 0, 0, 0, 0));
        w.extend(super::half_interp::p2h(4, 0, 0, 0, 1, 4, false)); // ONLY LO faithful!
        w.extend([
            sop2(0x0F, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 5, 240),
            vopc(0xD2, 128, 5),
            0xF080_0F08, // image_sample dim:2D dmask:0xf
            0x4040_0604, // a16=1 -> requires FULL (LO & HI)!
            S_ENDPGM,
        ]);
        w
    };
    emit_bary_half0(&a16_1d_ok).expect("a16 1D needs only LO");
    let err_a16_2d = emit_bary_half0(&a16_2d_missing_hi_bad).unwrap_err();
    match err_a16_2d {
        ShaderError::Unsupported { what, .. } => {
            assert_eq!(what, "masked image sample helper lane");
        }
        other => panic!("expected refusal, got {other:?}"),
    }

    // 2. Chaining from read-only `image_sample` succeeds when no image writes,
    //    and refuses by `"masked image sample helper lane"` when an `image_store` exists!
    let chain_image_ok = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(0x01, 5, 240),
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        0x0040_0604,
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        vop1(0x01, 10, 240),
        vopc(0xD2, 128, 10),
        0xF080_0F08, // second masked image_sample reading v[6:7] produced by first!
        0x0040_0A06,
        sop1(0x04, EXEC_LO, 12),
        0xF800_080F,
        0x0D0C_0B0A,
        S_ENDPGM,
    ];
    let chain_image_with_store = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(0x01, 5, 240),
        0xF080_0F08, // image_sample v[6:9]
        0x0040_0604,
        0xF020_0F08, // image_store v[6:9], v[4:5], s[0:7] dim:2D
        0x0000_0604,
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        vopc(0xD2, 128, 5),
        0xF080_0F08, // masked image_sample reading v[6:7] -> must refuse!
        0x0040_0A06,
        S_ENDPGM,
    ];
    emit_bary(&chain_image_ok).expect("read-only chained image_sample is faithful");
    assert_eq!(
        refusal_bary(&chain_image_with_store),
        "masked image sample helper lane"
    );

    // 3. Read-only `global_load` into masked `image_sample` succeeds with zero mem writes,
    //    and refuses when a `global_store` exists!
    let chain_global_ok = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vop1(0x01, 2, 128),
        0xDC30_8000, // global_load_dword v4, v2, s[0:1]
        0x0400_0002,
        vop1(0x01, 5, 240),
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        vopc(0xD2, 128, 5),
        0xF080_0F08, // masked image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        0x0040_0604,
        S_ENDPGM,
    ];
    let chain_global_rw = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vop1(0x01, 2, 128),
        0xDC30_8000, // global_load_dword v4, v2, s[0:1]
        0x0400_0002,
        vop1(0x01, 5, 240),
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        0xDC70_8000, // global_store_dword v2, v5, s[0:1] -> writes present!
        0x0000_0502,
        vopc(0xD2, 128, 5),
        0xF080_0F08,
        0x0040_0604,
        S_ENDPGM,
    ];
    emit_bary(&chain_global_ok).expect("read-only global_load into masked image_sample");
    assert_eq!(
        refusal_bary(&chain_global_rw),
        "masked image sample helper lane"
    );

    // 4. Mirrored `gfxstage --masked-sample` Draw 3 (`demo_slice4_masked_fragment`) &
    //    Draw 4 (`demo_slice4_a16_fragment`) verbatim, value-proved across `exclude = false | true`!
    let demo_slice4_masked_fragment = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vop1(0x07, 5, 256 + 2),
        vop2(0x1B, 12, 129, 5),
        0x7D84_1880,
        sop1(0x24, 14, 106),
        vop1(0x01, 4, 240),
        sop2(0x15, 126, 14, 126),
        vop1(0x01, 4, 240),
        sop1(0x04, 126, 14),
        vop2(0x08, 10, 255, 2),
        0.25f32.to_bits(),
        vop2(0x01, 5, 256 + 10, 10),
        0xF080_0108,
        0x0040_0a04,
        vop2(0x04, 10, 256 + 10, 10),
        vop2(0x03, 4, 256 + 4, 10),
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        vopc(0xD2, 128, 12),
        0xF080_0F08,
        0x0040_0604,
        0xF800_080F,
        0x0908_0706,
        S_ENDPGM,
    ];
    let p_demo3 = build(&demo_slice4_masked_fragment, false);
    let pos0 = input_of(&p_demo3, Reg::V(2));
    let io_pos0 = Io {
        inputs: vec![(pos0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let m_demo3 =
        emit_fragment_root(&p_demo3, &io_pos0, &root, &bindings).expect("demo slice4 masked");
    dump_module("demo_slice4_masked", &m_demo3.words);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo3.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // dx = 0.25 across 8x8 -> 2.0 texels/pixel -> mip 1 -> [0, 1.0, 0, 0]!
        assert_eq!(
            out[&(30, 0)],
            vec![0, 0x3F80_0000, 0, 0],
            "demo slice4 masked exclude={exclude}"
        );
    }

    let demo_slice4_a16_fragment = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 5, 256 + 2),
        vop2(0x1B, 12, 129, 5),
        vop1(0x01, 3, 240),
        vop2(0x08, 10, 255, 2),
        0.25f32.to_bits(),
        vop1(0x0A, 4, 256 + 3),
        0xD58A_4004,
        256 + 10,
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        vopc(0xD2, 128, 12),
        0xF080_0F08,
        0x4040_0604,
        0xF800_080F,
        0x0908_0706,
        S_ENDPGM,
    ];
    let m_demo4 = emit_bary(&demo_slice4_a16_fragment).expect("demo slice4 a16");
    dump_module("demo_slice4_a16", &m_demo4.words);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo4.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![0, 0x3F80_0000, 0, 0],
            "demo slice4 a16 exclude={exclude}"
        );
    }
}

#[test]
fn ps4_masked_sample_quad_uniform_and_bracketed_helper_off() {
    let mut images = WaveImages::default();
    images.sampled_2d_mips.insert(
        1,
        vec![
            (64, 64, vec![[LEVEL_WORD[0], 0, 0, 0]; 64 * 64]),
            (32, 32, vec![[LEVEL_WORD[1], 0, 0, 0]; 32 * 32]),
            (16, 16, vec![[LEVEL_WORD[2], 0, 0, 0]; 16 * 16]),
        ],
    );
    let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = COORDS
        .iter()
        .map(|&u| vec![(30, 0, [u.to_bits(), u.to_bits(), 0, 0])])
        .collect();
    let mut run_mem = |words: &[u32],
                       dump_name: &str,
                       extra_mem: &[(u64, u32)],
                       extra_push: &[(usize, u32)],
                       sim: FragmentSimConfig|
     -> Vec<u32> {
        let module = emit(words).expect("PS-4 shader must translate");
        dump_module(dump_name, &module.words);
        let mut push = [0u32; 20];
        push[0] = 1;
        push[3] = 0x9000_0FAC;
        push[8] = 1;
        push[16] = OUT as u32;
        push[17] = (OUT >> 32) as u32;
        push[18] = 4096;
        for &(idx, val) in extra_push {
            push[idx] = val;
        }
        let mut memory = std::collections::BTreeMap::new();
        for &(addr, val) in extra_mem {
            memory.insert(addr, val);
        }
        eval_spirv_stage_wave_images_with(
            &module.words,
            &push,
            &mut memory,
            &lane_inputs,
            &mut images,
            sim,
        );
        (0..8)
            .map(|lane| {
                memory
                    .get(&(OUT + lane as u64 * 16))
                    .copied()
                    .unwrap_or(0xDEAD_BEEF)
            })
            .collect()
    };

    // 1. `exec == Q` (`non_exact_wqm`):
    //    (a) `Q = s_wqm(E1)` (early `v_cmpx` discards quad 1 via `u < 0.8`) ->
    //        coords computed under `Q` -> sample directly under `EXEC = Q`.
    let exec_eq_q_wqm = [
        sop1(0x04, 20, EXEC_LO),      // save entry EXEC
        vop1(0x01, 6, 255),           // v6 = OLD_BITS
        OLD_BITS,                     //
        vintrp(0, 4, 0, 0, 0),        // pre-computed bary u for early v_cmpx test (or v2?)
        vintrp(1, 4, 0, 0, 1),        //
        vop1(0x01, 11, 256 + 4),      // save u in v11 before overwriting v4 under Q
        vopc(0x14, 255, 11),          // v_cmpx_gt_f32 0.8, v11 (E1: u < 0.8 -> quad 0 only)
        0.8f32.to_bits(),             //
        sop1(0x0A, EXEC_LO, EXEC_LO), // Q = s_wqm(E1)
        vintrp(0, 4, 0, 0, 0),        // recompute v4 under Q
        vintrp(1, 4, 0, 0, 1),        //
        vintrp(0, 5, 0, 1, 0),        // v5 under Q
        vintrp(1, 5, 0, 1, 1),        //
        0xF080_0F08,                  // image_sample directly under Q!
        0x0040_0604,                  //
        sop1(0x04, EXEC_LO, 20),      // restore entry EXEC
        vop2(0x08, 11, 255, 11),      // v11 = 64.0 * u
        64.0f32.to_bits(),            //
        vop1(0x07, 11, 256 + 11),     //
        0xDC70_8000,                  // global_store_dword
        (16 << 16) | (6 << 8) | 11,   //
        S_ENDPGM,
    ];
    for exclude in [false, true] {
        let got = run_mem(
            &exec_eq_q_wqm,
            "ps4_exec_eq_q_wqm",
            &[],
            &[],
            FragmentSimConfig {
                helper_mask: 0,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            got,
            expected(|u| u < 0.8),
            "exec == s_wqm(E1) exclude={exclude}"
        );
    }

    //    (b) Non-exact `quad_uniform` (`Q_or = s_or_b64(Q1, Q2)`): NOT in `wqm.exact`,
    //        so `masked_implicit` runs `coords_faithful` with `enclosing_quad_uniform(Q_or)`.
    //        When coords are computed under `Q_or`, it succeeds; when coords were only
    //        computed under `Q1` (not `Q_or`), it MUST refuse!
    let build_non_exact_q = |coords_under_q_or: bool| -> Vec<u32> {
        let mut w = vec![
            sop1(0x04, 20, EXEC_LO), // entry EXEC
            vop1(0x01, 6, 255),
            OLD_BITS,
            vintrp(0, 11, 0, 0, 0),
            vintrp(1, 11, 0, 0, 1),
            sop1(0x04, 22, EXEC_LO), // save entry EXEC
            vopc(0x14, 255, 11),     // E1: u < 0.1 (quad 0)
            0.1f32.to_bits(),
            sop1(0x0A, 12, EXEC_LO), // s[12:13] = Q1 = s_wqm(E1)
            sop1(0x04, EXEC_LO, 22), // restore entry
            vopc(0x11, 255, 11),     // E2: u > 1.6 (quad 1)
            1.6f32.to_bits(),
            sop1(0x0A, 14, EXEC_LO), // s[14:15] = Q2 = s_wqm(E2)
        ];
        if !coords_under_q_or {
            w.extend([
                sop1(0x04, EXEC_LO, 12), // only Q1!
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 1),
                vintrp(0, 5, 0, 1, 0),
                vintrp(1, 5, 0, 1, 1),
            ]);
        }
        w.push(sop2(0x11, EXEC_LO, 12, 14)); // s_or_b64 exec, s[12:13], s[14:15] -> Q_or
        if coords_under_q_or {
            w.extend([
                vintrp(0, 4, 0, 0, 0),
                vintrp(1, 4, 0, 0, 1),
                vintrp(0, 5, 0, 1, 0),
                vintrp(1, 5, 0, 1, 1),
            ]);
        }
        w.extend([
            0xF080_0F08, // image_sample under non-exact quad_uniform Q_or!
            0x0040_0604,
            sop1(0x04, EXEC_LO, 20),
            vop2(0x08, 11, 255, 11),
            64.0f32.to_bits(),
            vop1(0x07, 11, 256 + 11),
            0xDC70_8000,
            (16 << 16) | (6 << 8) | 11,
            S_ENDPGM,
        ]);
        w
    };
    assert_eq!(
        refusal(&build_non_exact_q(false)),
        "masked image sample helper lane",
        "non-exact quad_uniform Q_or with Q1-only coords must refuse"
    );
    for exclude in [false, true] {
        let got = run_mem(
            &build_non_exact_q(true),
            "ps4_non_exact_q_or",
            &[],
            &[],
            FragmentSimConfig {
                helper_mask: 0,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(got, expected(|_| true), "non-exact Q_or exclude={exclude}");
    }

    // 2. Bracketed `HelperOff` (`s_mov exec, E1` after `Q = s_wqm(E1)` with
    //    `Q`-faithful coords) succeeds, whereas pre-WQM `HelperOff` coords refuse!
    let build_bracketed_helper_off = |coords_under_q: bool| -> Vec<u32> {
        let mut w = vec![
            sop1(0x04, 20, EXEC_LO), // entry EXEC
            vop1(0x01, 6, 255),
            OLD_BITS,
            vintrp(0, 11, 0, 0, 0),
            vintrp(1, 11, 0, 0, 1),
            vopc(0x14, 255, 11), // E1: u < 0.1 (lane 0 only, HelperOff)
            0.1f32.to_bits(),
            sop1(0x04, 22, EXEC_LO), // save E1
        ];
        if !coords_under_q {
            w.extend([
                vintrp(0, 4, 0, 0, 0), // computed under HelperOff BEFORE Q!
                vintrp(1, 4, 0, 0, 1),
                vintrp(0, 5, 0, 1, 0),
                vintrp(1, 5, 0, 1, 1),
            ]);
        }
        w.push(sop1(0x0A, EXEC_LO, EXEC_LO)); // Q = s_wqm(E1)
        if coords_under_q {
            w.extend([
                vintrp(0, 4, 0, 0, 0), // computed under Q!
                vintrp(1, 4, 0, 0, 1),
                vintrp(0, 5, 0, 1, 0),
                vintrp(1, 5, 0, 1, 1),
            ]);
        }
        w.extend([
            sop1(0x04, EXEC_LO, 22), // restore E1 (HelperOff, E1 <= Q!)
            0xF080_0F08,             // image_sample under bracketed HelperOff!
            0x0040_0604,
            sop1(0x04, EXEC_LO, 20), // restore entry EXEC
            vop2(0x08, 11, 255, 11),
            64.0f32.to_bits(),
            vop1(0x07, 11, 256 + 11),
            0xDC70_8000,
            (16 << 16) | (6 << 8) | 11,
            S_ENDPGM,
        ]);
        w
    };
    assert_eq!(
        refusal(&build_bracketed_helper_off(false)),
        "masked image sample helper lane",
        "pre-WQM HelperOff coords must stay refused even with later Q"
    );
    for exclude in [false, true] {
        let got = run_mem(
            &build_bracketed_helper_off(true),
            "ps4_bracketed_helper_off",
            &[],
            &[],
            FragmentSimConfig {
                helper_mask: 0b1000_1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // Lanes 3 and 7 are initial helpers (`0xDEAD_BEEF` skipped store);
        // lane 0 reads mip 2 (`LEVEL_WORD[2]`), lanes 1,2,4,5,6 keep `OLD_BITS`.
        assert_eq!(
            got[0], LEVEL_WORD[2],
            "bracketed HelperOff lane 0 exclude={exclude}"
        );
        assert_eq!(got[1], OLD_BITS);
        assert_eq!(got[2], OLD_BITS);
        assert_eq!(got[4..7], [OLD_BITS; 3]);
    }

    // 3. Early `v_cmpx` -> `Q = s_wqm(E1)` -> `image_sample` + `valu` ->
    //    `s_and_saveexec` narrowing -> `image_sample_b` (chained bias + coords).
    //    Also verify `buffer_load_dword` under `Q` refuses when `has_mem_writes = true`
    //    (`global_store_dword` present) and succeeds when `has_mem_writes = false` (`exp`).
    const SCALE_ADDR: u64 = 0x5000;
    let exec_lt_q_buffer_with_store = [
        sop1(0x04, 20, EXEC_LO),
        vop1(0x01, 6, 255),
        OLD_BITS,
        vintrp(0, 11, 0, 0, 0),
        vintrp(1, 11, 0, 0, 1),
        vopc(0x14, 255, 11),
        0.8f32.to_bits(),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vop1(0x01, 15, 128),
        0xE030_1000, // buffer_load_dword v14, v15, s[12:15], null offen
        0x7D03_0E0F,
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vintrp(0, 5, 0, 1, 0),
        vintrp(1, 5, 0, 1, 1),
        vop2(0x08, 4, 256 + 14, 4),
        0x7C02_08F0,
        sop1(0x24, 22, 106),
        0xF080_0F08,
        0x0040_0604,
        sop1(0x04, EXEC_LO, 20),
        vop2(0x08, 11, 255, 11),
        64.0f32.to_bits(),
        vop1(0x07, 11, 256 + 11),
        0xDC70_8000, // global_store_dword -> has_mem_writes = true!
        (16 << 16) | (6 << 8) | 11,
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(&exec_lt_q_buffer_with_store),
        "masked image sample helper lane",
        "buffer_load_dword under Q with global_store_dword must refuse"
    );

    let exec_lt_q_chained_b = [
        sop1(0x04, 20, EXEC_LO), // entry EXEC
        vop1(0x01, 6, 255),
        OLD_BITS,
        vintrp(0, 11, 0, 0, 0),
        vintrp(1, 11, 0, 0, 1),
        vopc(0x14, 255, 11), // E1: u < 0.8 (quad 0)
        0.8f32.to_bits(),
        sop1(0x0A, EXEC_LO, EXEC_LO), // Q = s_wqm(E1)
        vintrp(0, 4, 0, 0, 0),        // v4 = u
        vintrp(1, 4, 0, 0, 1),        //
        vintrp(0, 5, 0, 1, 0),        // v5 = u
        vintrp(1, 5, 0, 1, 1),        //
        0xF080_0F08,                  // dependent image_sample v[16:19], v[4:5] under Q
        0x0040_1004,                  //
        vop2(0x04, 3, 256 + 16, 16),  // v3 = v16 - v16 (= 0.0 bias, Q-faithful!)
        vop2(0x03, 4, 256 + 4, 3),    // v4 = u + 0.0 (depends on image_sample under Q!)
        0x7C02_08F0, // v_cmp_lt_f32 vcc, 0.5, v4 (u > 0.5 -> lane 3 only in quad 0)
        sop1(0x24, 22, 106), // s_and_saveexec_b64 s[22:23], vcc (EXEC < Q)
        0xF094_0F08, // image_sample_b v[6:9], v[3:5], s[0:7], s[8:11]
        0x0040_0603, //
        sop1(0x04, EXEC_LO, 20), // restore entry EXEC
        vop2(0x08, 11, 255, 11),
        64.0f32.to_bits(),
        vop1(0x07, 11, 256 + 11),
        0xDC70_8000,
        (16 << 16) | (6 << 8) | 11,
        S_ENDPGM,
    ];
    for exclude in [false, true] {
        let got = run_mem(
            &exec_lt_q_chained_b,
            "ps4_exec_lt_q_chained_b",
            &[],
            &[],
            FragmentSimConfig {
                helper_mask: 0b0000_0010,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // Lane 3 is the only active lane in `u > 0.5 && u < 0.8`, reading mip 2;
        // lanes 0, 2, 4..7 keep `OLD_BITS` (lane 1 is an initial helper).
        assert_eq!(
            got[3], LEVEL_WORD[2],
            "exec < Q chained sample_b lane 3 exclude={exclude}"
        );
        assert_eq!(got[0], OLD_BITS);
        assert_eq!(got[2], OLD_BITS);
        assert_eq!(got[4..], [OLD_BITS; 4]);
    }
    let _ = SCALE_ADDR;

    // 4. Loop-with-`break` + nested diamond coordinates under `Q = s_wqm(E1)`
    //    feeding a narrowed `image_sample` (`EXEC < Q`).
    let mut loop_diamond = vec![
        sop1(0x04, 20, EXEC_LO),      // 0: entry EXEC
        vop1(0x01, 6, 255),           // 1: v6 = OLD_BITS
        OLD_BITS,                     // 2
        vintrp(0, 11, 0, 0, 0),       // 3: u for early v_cmpx
        vintrp(1, 11, 0, 0, 1),       // 4
        vopc(0x14, 255, 11),          // 5: E1: u < 0.8 (quad 0)
        0.8f32.to_bits(),             // 6
        sop1(0x0A, EXEC_LO, EXEC_LO), // 7: Q = s_wqm(E1)
        sop1(0x04, 22, EXEC_LO),      // 8: s[22:23] = Q
        sop1(0x03, 24, 128),          // 9: s24 = 0 (loop counter)
        vop1(0x01, 4, 128),           // 10: v4 = 0.0
        vop1(0x01, 5, 128),           // 11: v5 = 0.0
    ];
    let loop_hdr = loop_diamond.len(); // 12
    loop_diamond.push(0xBF0A_8118); // s_cmp_lt_u32 s24, 1
    let loop_exit_br = loop_diamond.len();
    loop_diamond.push(0); // s_cbranch_scc0 -> loop_exit
    // Loop body: diamond (`u < 0.4` -> `v4 = u` vs `else` -> `v4 = u`) + `s_and_saveexec` break test
    loop_diamond.extend([
        vintrp(0, 10, 0, 0, 0),
        vintrp(1, 10, 0, 0, 1),
        0x7C02_14F0,                      // v_cmp_lt_f32 vcc, 0.5, v10
        sop1(0x24, 26, 106),              // s_and_saveexec_b64 s[26:27], vcc (then)
        vop1(0x01, 4, 256 + 10),          // v4 = u
        sop2(0x15, EXEC_LO, 26, EXEC_LO), // s_andn2_b64 exec, s[26:27], exec (else)
        vop1(0x01, 4, 256 + 10),          // v4 = u
        sop1(0x04, EXEC_LO, 26),          // restore Q
        vop1(0x01, 5, 256 + 10),          // v5 = u
        sop2(0x00, 24, 24, 129),          // s24 += 1
        sop1(0x24, 26, 106),              // break-style saveexec (restored below)
    ]);
    let cbr_execz_idx = loop_diamond.len();
    loop_diamond.push(0); // s_cbranch_execz -> after_break_body
    loop_diamond.push(sop1(0x04, EXEC_LO, 26)); // restore Q
    let after_break = loop_diamond.len();
    loop_diamond[cbr_execz_idx] =
        0xBF88_0000 | ((after_break as i32 - (cbr_execz_idx as i32 + 1)) as u32 & 0xFFFF);
    loop_diamond.push(sop1(0x04, EXEC_LO, 22)); // restore Q before back-edge
    let back_idx = loop_diamond.len();
    loop_diamond.push(s_branch(loop_hdr as i32 - (back_idx as i32 + 1)));
    let loop_exit = loop_diamond.len();
    loop_diamond[loop_exit_br] = s_cbranch_scc0(loop_exit as i32 - (loop_exit_br as i32 + 1));
    loop_diamond.extend([
        vopc(0x14, 255, 4), // v_cmpx_gt_f32 0.1, v4 (lane 0 only, EXEC < Q)
        0.1f32.to_bits(),
        0xF080_0F08, // masked image_sample under EXEC < Q!
        0x0040_0604,
        sop1(0x04, EXEC_LO, 20), // restore entry EXEC
        vop2(0x08, 11, 255, 11),
        64.0f32.to_bits(),
        vop1(0x07, 11, 256 + 11),
        0xDC70_8000,
        (16 << 16) | (6 << 8) | 11,
        S_ENDPGM,
    ]);
    for exclude in [false, true] {
        let got = run_mem(
            &loop_diamond,
            "ps4_loop_diamond",
            &[],
            &[],
            FragmentSimConfig {
                helper_mask: 0,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(got, expected(|u| u < 0.1), "loop+diamond exclude={exclude}");
    }
}

#[test]
fn ps4_a16_clamp_hi_half_and_chained_sample_b_refusals() {
    let root = RootBlock::layout(&[RootShape::Constants(16)], true).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..16)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let bary_io = |p: &Program| -> Io {
        let mut ins = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                ins.push((
                    v,
                    Input::Barycentric {
                        kind: crate::io::Barycentric::PerspectiveCenter,
                        index: reg,
                    },
                ));
            }
        }
        Io {
            inputs: ins,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        }
    };
    let emit_bary = |words: &[u32]| -> Result<SpirvModule, ShaderError> {
        let p = build(words, false);
        emit_fragment_root(&p, &bary_io(&p), &root, &bindings)
    };
    let emit_bary_half0 = |words: &[u32]| -> Result<SpirvModule, ShaderError> {
        let p = build(words, false);
        emit_fragment_root_with(
            &p,
            &bary_io(&p),
            &root,
            &bindings,
            &ParamWidths::with_half_rows([0]),
        )
    };

    // 1. `a16=1`, 1D (`mimg_coords=1`), `image_sample_cl` (`0x021`):
    //    `v4.lo` = coord 0, `v4.hi` = `min_lod` clamp!
    //    With only LO faithful (`p2h` single-half), `coord_half_need` demands `FULL`
    //    and MUST refuse `"masked image sample helper lane"`!
    let a16_1d_clamp_missing_hi = {
        let mut w = vec![sop1(0x04, 12, EXEC_LO), sop1(0x0A, EXEC_LO, EXEC_LO)];
        w.extend(super::half_interp::p1ll(4, 0, 0, 0, 0));
        w.extend(super::half_interp::p2h(4, 0, 0, 0, 1, 4, false)); // ONLY LO faithful!
        w.extend([
            sop2(0x0F, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 5, 240),
            vopc(0xD2, 128, 5),
            0xF084_0F00, // image_sample_cl dim:1D dmask:0xf
            0x4040_0604, // a16=1 -> HI half carries clamp -> MUST check FULL!
            S_ENDPGM,
        ]);
        w
    };
    assert_eq!(
        match emit_bary_half0(&a16_1d_clamp_missing_hi) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected refusal, got {:?}", other.map(|m| m.words.len())),
        },
        "masked image sample helper lane",
        "a16 1D image_sample_cl with unfaithful HI clamp half must refuse"
    );

    //    When BOTH LO and HI are faithful under `Q`, `a16=1` 1D `image_sample_cl`
    //    succeeds and applies the HI-half `f16` `min_lod` clamp while preserving
    //    `OLD_BITS` on EXEC-inactive lanes.
    let build_a16_1d_clamp = |min_lod_src0: u32| -> [u32; 22] {
        [
            sop1(0x04, 12, EXEC_LO),
            vop1(0x01, 6, 255),
            OLD_BITS,
            sop1(0x0A, EXEC_LO, EXEC_LO),
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x0A, 4, 256 + 2), // v_cvt_f16_f32 v4, v2 (LO = coord u)
            0xD58A_4004, // v_cvt_f16_f32 v4, min_lod opsel[3]=1 (HI = min_lod, preserves LO)
            min_lod_src0,
            sop2(0x0F, EXEC_LO, EXEC_LO, 12),
            vopc(0x14, 255, 2), // v_cmpx_gt_f32 0.1, v2 (lane 0 only active)
            0.1f32.to_bits(),
            0xF084_0F00, // image_sample_cl dim:1D dmask:0xf
            0x4040_0604, // a16=1
            sop1(0x04, EXEC_LO, 12),
            vop2(0x08, 11, 255, 2), // v11 = 64.0 * u (lane * 16 bytes)
            64.0f32.to_bits(),
            vop1(0x07, 11, 256 + 11),
            0xDC70_8000, // global_store_dword v11, v6, s[16:17]
            (16 << 16) | (6 << 8) | 11,
            S_ENDPGM,
            S_ENDPGM,
        ]
    };
    let root20 = RootBlock::layout(&[RootShape::Constants(20)], false).expect("root20");
    let bindings20: Vec<(u8, SgprBinding)> = (0..20)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let mut images_1d = WaveImages::default();
    images_1d.sampled_2d_mips.insert(
        1,
        vec![
            (4, 4, vec![[LEVEL_WORD[0], 0, 0, 0]; 4 * 4]),
            (2, 2, vec![[LEVEL_WORD[1], 0, 0, 0]; 2 * 2]),
            (1, 1, vec![[LEVEL_WORD[2], 0, 0, 0]; 1]),
        ],
    );
    let mut push20 = [0u32; 20];
    push20[0] = 1;
    push20[3] = 0x9000_0FAC;
    push20[8] = 1;
    push20[16] = OUT as u32;
    push20[17] = (OUT >> 32) as u32;
    push20[18] = 4096;
    let lane_inputs_1d: Vec<Vec<(u32, u32, [u32; 4])>> = COORDS
        .iter()
        .map(|&u| vec![(30, 0, [u.to_bits(), u.to_bits(), 0, 0])])
        .collect();
    for (min_lod_src0, want_mip, label) in [
        (128u32, 1usize, "unclamped_0.0"), // raw_lod = log2(0.5 * 4) = 1.0 -> mip 1
        (244u32, 2usize, "clamped_2.0"),   // min_lod = 2.0 in HI half -> mip 2
    ] {
        let words = build_a16_1d_clamp(min_lod_src0);
        let prog = build(&words, false);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root20, &bindings20)
            .expect("a16 1D image_sample_cl with FULL faithful halves succeeds");
        dump_module(&format!("ps4_a16_1d_clamp_{label}"), &module.words);
        for exclude in [false, true] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_stage_wave_images_with(
                &module.words,
                &push20,
                &mut mem,
                &lane_inputs_1d,
                &mut images_1d,
                FragmentSimConfig {
                    helper_mask: 0,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            let got: Vec<u32> = (0..8)
                .map(|lane| {
                    mem.get(&(OUT + lane as u64 * 16))
                        .copied()
                        .unwrap_or(0xDEAD_BEEF)
                })
                .collect();
            assert_eq!(
                got[0], LEVEL_WORD[want_mip],
                "a16 1D image_sample_cl {label} lane 0 exclude={exclude}"
            );
            assert_eq!(
                got[1..],
                [OLD_BITS; 7],
                "a16 1D image_sample_cl {label} inactive lanes must preserve OLD_BITS"
            );
        }
    }

    // 2. Chained `image_sample_b`: when `bias` came from `image_sample` with `image_store`
    //    (`has_image_writes = true`), `image_sample_b` output is NOT faithful, so feeding
    //    it as coord into a subsequent masked `image_sample` refuses by name!
    let chain_b_with_store = [
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(0x01, 5, 240),
        0xF080_0F08, // image_sample v[6:9], v[4:5]
        0x0040_0604,
        0xF020_0F08, // image_store v[6:9], v[4:5] -> has_image_writes = true!
        0x0000_0604,
        vop1(0x01, 3, 256 + 6), // v3 = v6 (unfaithful bias)
        0xF094_0F08,            // image_sample_b v[6:9], v[3:5] -> output NOT faithful!
        0x0040_0603,
        sop2(0x0F, EXEC_LO, EXEC_LO, 12),
        vopc(0xD2, 128, 5),
        0xF080_0F08, // masked image_sample reading v[6:7] -> MUST refuse!
        0x0040_0A06,
        S_ENDPGM,
    ];
    assert_eq!(
        match emit_bary(&chain_b_with_store) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected refusal, got {:?}", other.map(|m| m.words.len())),
        },
        "masked image sample helper lane"
    );
}

#[test]
fn demo_ps4_masked_sample_fragment() {
    // Mirrored word-for-word from `gfxstage/maskedsample.rs::compile_ps4_fragment`!
    const CLEAR: f32 = -5.0;
    const SCALE_ADDR: u64 = 0x6000;
    let demo_ps4_words = [
        sop1(0x04, 20, EXEC_LO),
        vop1(0x01, 6, 255),
        CLEAR.to_bits(),
        vop1(0x01, 7, 255),
        CLEAR.to_bits(),
        vop1(0x01, 8, 255),
        CLEAR.to_bits(),
        vop1(0x01, 9, 255),
        CLEAR.to_bits(),
        vop1(0x07, 11, 256 + 2),
        vop2(0x1B, 12, 129, 11),
        vop2(0x1B, 13, 131, 11),
        vopc(0x14, 255, 2),
        17.0f32.to_bits(),
        vopc(0xD5, 130, 13),
        sop1(0x04, 22, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vop1(0x01, 15, 128),
        0xE030_1000,
        0x7D04_0E0F,
        vop1(0x01, 4, 240),
        vop2(0x08, 5, 256 + 14, 2),
        0xF080_0108,
        0x0040_0304,
        vop2(0x03, 4, 256 + 4, 3),
        sop2(0x0F, EXEC_LO, EXEC_LO, 22),
        vopc(0xD2, 128, 12),
        0xF094_0F08,
        0x0040_0603,
        sop1(0x04, EXEC_LO, 20),
        0xF800_080F,
        0x0908_0706,
        S_ENDPGM,
    ];
    let root = RootBlock::layout(&[RootShape::Constants(20)], true).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..20)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let prog = build(&demo_ps4_words, false);
    let pos0 = input_of(&prog, Reg::V(2));
    let io = Io {
        inputs: vec![(pos0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_fragment_root(&prog, &io, &root, &bindings).expect("demo ps4 masked");
    dump_module("demo_ps4_masked_sample", &module.words);

    let mut images = WaveImages::default();
    images.sampled_2d_mips.insert(
        1,
        vec![
            (8, 8, vec![[0x3F80_0000, 0, 0, 0]; 8 * 8]),
            (4, 4, vec![[0, 0x3F80_0000, 0, 0]; 4 * 4]),
            (2, 2, vec![[0, 0, 0x3F80_0000, 0]; 2 * 2]),
        ],
    );
    let mut push = [0u32; 20];
    push[0] = 1;
    push[3] = 0x9000_0FAC;
    push[8] = 1;
    push[16] = SCALE_ADDR as u32;
    push[17] = (SCALE_ADDR >> 32) as u32;
    push[18] = 4;
    push[19] = 0;
    let lane_inputs = [
        vec![
            (30, 0, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
            (11, 15, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [1.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
            (11, 15, [1.5f32.to_bits(), 0.5f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [0.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
            (11, 15, [0.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
        ],
        vec![
            (30, 0, [1.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
            (11, 15, [1.5f32.to_bits(), 1.5f32.to_bits(), 0, 0]),
        ],
    ];
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(SCALE_ADDR, 0.25f32.to_bits());
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![0, 0x3F80_0000, 0, 0],
            "demo ps4 masked exclude={exclude}"
        );
    }
}

#[test]
fn readonly_resource_masked_sample_gather_get_lod_and_1d_disjointness() {
    let frag_ro =
        |words: &[u32], readonly: &[ReadOnlyResource]| -> Result<SpirvModule, ShaderError> {
            let program = build(words, false);
            let io = fragment_io(&program);
            let root = RootBlock::layout(&[RootShape::Constants(28)], true).expect("root");
            let bindings: Vec<(u8, SgprBinding)> = (0..28)
                .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
                .collect();
            emit_fragment_root_with_options(
                &program,
                &io,
                &root,
                &bindings,
                &ParamWidths::default(),
                EmitOptions::default().with_readonly_resources(readonly.iter().copied()),
            )
        };
    let assert_refused = |res: Result<SpirvModule, ShaderError>, ctx: &str| {
        assert_eq!(
            match res {
                Err(ShaderError::Unsupported { what, .. }) => what,
                Ok(m) => panic!("{ctx}: expected refusal, compiled {} words", m.words.len()),
                Err(e) => panic!("{ctx}: expected Unsupported, got {e:?}"),
            },
            "masked image sample helper lane",
            "{ctx}"
        );
    };

    // 1. Sampled 2D image read fed into masked implicit sample alongside a 2D
    //    `image_store` on a disjoint SGPR range `s[20:27]`: refused by
    //    default, accepted with `SampledImagesDisjointFromStorageWrites` (for both
    //    `image_sample` and `image_gather4_lz`), whereas `image_load` requires
    //    `ImageLoadsDisjointFromStorageWrites`.
    let sampled_then_masked = |first_mimg0: u32| -> [u32; 17] {
        [
            sop1(0x04, 12, EXEC_LO),
            sop1(0x0A, EXEC_LO, EXEC_LO),
            vintrp(0, 4, 0, 0, 0),
            vintrp(1, 4, 0, 0, 1),
            vop1(0x01, 5, 240),
            first_mimg0, // reads v[4:5], s[0:7] (+ s[8:11]) -> v6
            0x0040_0604,
            0xF020_0108, // image_store v6, v[4:5], s[20:27] dmask:0x1 dim:2D
            0x0005_0604,
            vop1(0x01, 10, 256 + 6), // coord.x = v6 (depends on first MIMG)
            vop1(0x01, 11, 240),
            sop2(0x0F, EXEC_LO, EXEC_LO, 12),
            vopc(0xD2, 128, 4), // narrow EXEC on masked sample
            0xF080_0F08,        // image_sample v[12:15], v[10:11], s[0:7], s[8:11] dim:2D
            0x0040_0C0A,
            sop1(0x04, EXEC_LO, 12),
            S_ENDPGM,
        ]
    };

    // (a) `image_sample` + 2D `image_store`
    let sample_words = sampled_then_masked(0xF080_0108);
    assert_refused(frag_ro(&sample_words, &[]), "default sample + 2D store");
    assert_refused(
        frag_ro(
            &sample_words,
            &[ReadOnlyResource::ImageLoadsDisjointFromStorageWrites],
        ),
        "ImageLoadsDisjoint must NOT exempt image_sample",
    );
    frag_ro(
        &sample_words,
        &[ReadOnlyResource::SampledImagesDisjointFromStorageWrites],
    )
    .expect("SampledImagesDisjoint must exempt image_sample");

    // (b) `image_gather4_lz` + 2D `image_store`
    let gather_words = sampled_then_masked(0xF11C_0108);
    assert_refused(frag_ro(&gather_words, &[]), "default gather4_lz + 2D store");
    frag_ro(
        &gather_words,
        &[ReadOnlyResource::SampledImagesDisjointFromStorageWrites],
    )
    .expect("SampledImagesDisjoint must exempt image_gather4_lz");

    // (c) `image_get_lod` NEVER reads texel memory and stays exempt even under
    //     default `EmitOptions` alongside a 2D `image_store`.
    let get_lod_words = sampled_then_masked(0xF180_0108);
    frag_ro(&get_lod_words, &[]).expect("image_get_lod must stay exempt even with 2D image_store");

    // (d) `image_load` is NOT exempted by `SampledImagesDisjointFromStorageWrites`,
    //     only by `ImageLoadsDisjointFromStorageWrites`.
    let load_words = sampled_then_masked(0xF000_0108);
    assert_refused(frag_ro(&load_words, &[]), "default image_load + 2D store");
    assert_refused(
        frag_ro(
            &load_words,
            &[ReadOnlyResource::SampledImagesDisjointFromStorageWrites],
        ),
        "SampledImagesDisjoint must NOT exempt image_load",
    );
    frag_ro(
        &load_words,
        &[ReadOnlyResource::ImageLoadsDisjointFromStorageWrites],
    )
    .expect("ImageLoadsDisjoint must exempt image_load");

    // 2. Pure-ISA 1D/1DArray (`dim == 0 || dim == 4`) vs non-1D image write
    //    disjointness (active with ZERO `ReadOnlyResource` options!).
    let mut store_only_1d = sample_words;
    store_only_1d[7] = 0xF020_0100; // dim:1D image_store
    frag_ro(&store_only_1d, &[])
        .expect("2D image_sample must stay disjoint from 1D image_store without opt-in");
    let mut store_only_1d_arr = store_only_1d;
    store_only_1d_arr[7] = 0xF020_0120; // dim:1DArray (`dim=4`) image_store
    frag_ro(&store_only_1d_arr, &[])
        .expect("2D image_sample must stay disjoint from 1DArray image_store without opt-in");
    // Same-dimensionality 1D read + 1D store must still refuse under default options!
    let mut both_1d = store_only_1d;
    both_1d[5] = 0xF080_0100; // dim:1D image_sample
    assert_refused(
        frag_ro(&both_1d, &[]),
        "1D image_sample + 1D image_store must refuse under default options",
    );

    // 3. Static descriptor-table provenance for an 8-dword T# (`TableRange`) vs
    //    defensive self-write revocation when an `image_store` uses an overlapping T#.
    let table_words = [
        sop1(0x04, 4, EXEC_LO),
        0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null offset:32 (32 bytes = T#0)
        0xFA00_0020,
        0xBF8C_0000, // s_waitcnt lgkmcnt(0)
        0xF40C_0600, // s_load_dwordx8 s[24:31], s[0:1], null offset:64 (64 bytes = T#1)
        0xFA00_0040,
        0xBF8C_0000, // s_waitcnt lgkmcnt(0)
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(0x01, 5, 240),
        0xF080_0108, // image_sample v6, v[4:5], s[8:15], s[16:19] dim:2D
        0x0082_0604, // srsrc = 8>>2 = 2, ssamp = 16>>2 = 4
        0xF020_0108, // image_store v6, v[4:5], s[24:31] dmask:0x1 dim:2D
        0x0006_0604, // srsrc = 24>>2 = 6
        vop1(0x01, 10, 256 + 6),
        vop1(0x01, 11, 240),
        sop2(0x0F, EXEC_LO, EXEC_LO, 4),
        vopc(0xD2, 128, 4),
        0xF080_0F08, // masked image_sample reading v[10:11]
        0x0082_0C0A,
        sop1(0x04, EXEC_LO, 4),
        S_ENDPGM,
    ];
    let table_prog = build(&table_words, false);
    let table_io = fragment_io(&table_prog);
    let table_root = RootBlock::layout(&[RootShape::Table(1), RootShape::Constants(4)], true)
        .expect("table root");
    let table_bindings = vec![
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (16u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (17u8, SgprBinding::Constant { field: 1, dword: 1 }),
        (18u8, SgprBinding::Constant { field: 1, dword: 2 }),
        (19u8, SgprBinding::Constant { field: 1, dword: 3 }),
    ];
    let compile_table = |ro: &[ReadOnlyResource]| {
        emit_fragment_root_with_options(
            &table_prog,
            &table_io,
            &table_root,
            &table_bindings,
            &ParamWidths::default(),
            EmitOptions::default().with_readonly_resources(ro.iter().copied()),
        )
    };
    compile_table(&[ReadOnlyResource::TableRange {
        field: 0,
        range: 0,
        offset: 32,
        bytes: 32,
    }])
    .expect("disjoint 8-dword T# TableRange must satisfy masked sample");
    assert_refused(
        compile_table(&[ReadOnlyResource::TableRange {
            field: 0,
            range: 0,
            offset: 32,
            bytes: 36,
        }]),
        "one-dword overlap [32, 68) with s[24:31] write [64, 96) must revoke TableRange and refuse",
    );
    // Exact byte boundary adjacent below/above does NOT revoke `[32, 64)`:
    compile_table(&[
        ReadOnlyResource::TableRange {
            field: 0,
            range: 0,
            offset: 32,
            bytes: 32,
        },
        ReadOnlyResource::TableRange {
            field: 0,
            range: 0,
            offset: 64,
            bytes: 32,
        },
    ])
    .expect("s[24:31] writes [64, 96), revoking [64, 96) while leaving disjoint [32, 64) valid");
}

#[test]
fn demo_readonly_sampled_disjoint_fragment() {
    // Mirrored word-for-word from `gfxstage/maskedsample.rs::compile_readonly_disjoint_fragment`!
    const CLEAR: f32 = -5.0;
    const S_WQM_B64_EXEC_EXEC: u32 = sop1(0x0A, EXEC_LO, EXEC_LO);
    let exp_mrt0 = [0xF800_080F, 0x0908_0706];
    let words = [
        sop1(0x04, 28, EXEC_LO),
        vop1(0x01, 6, 255),
        CLEAR.to_bits(),
        vop1(0x01, 7, 255),
        CLEAR.to_bits(),
        vop1(0x01, 8, 255),
        CLEAR.to_bits(),
        vop1(0x01, 9, 255),
        CLEAR.to_bits(),
        S_WQM_B64_EXEC_EXEC,
        vop1(0x07, 5, 256 + 2),
        vop2(0x1B, 12, 129, 5),
        vop1(0x01, 4, 240),
        vop2(0x08, 5, 255, 2),
        0.25f32.to_bits(),
        0xF080_0108,
        0x0040_0A04,
        vop2(0x04, 10, 256 + 10, 10),
        vop2(0x03, 4, 256 + 4, 10),
        sop2(0x0F, EXEC_LO, EXEC_LO, 28),
        vopc(0xD2, 128, 12),
        vop1(0x01, 13, 129),
        vop1(0x07, 14, 256 + 2),
        vop1(0x01, 15, 128),
        0xF020_0108,
        0x0005_0D0E,
        0xF080_0F08,
        0x0040_0604,
        sop1(0x04, EXEC_LO, 28),
        exp_mrt0[0],
        exp_mrt0[1],
        S_ENDPGM,
    ];
    let root = RootBlock::layout(&[RootShape::Constants(28)], true).expect("root");
    let bindings: Vec<(u8, SgprBinding)> = (0..28)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let prog = build(&words, false);
    let pos0 = input_of(&prog, Reg::V(2));
    let io = Io {
        inputs: vec![(pos0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };

    // Default options must refuse as `"masked image sample helper lane"`.
    match emit_fragment_root_with_options(
        &prog,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default(),
    ) {
        Err(ShaderError::Unsupported {
            what: "masked image sample helper lane",
            ..
        }) => {}
        other => panic!(
            "expected default refusal, got {:?}",
            other.map(|m| m.words.len())
        ),
    }

    let module = emit_fragment_root_with_options(
        &prog,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default()
            .with_readonly_resources([ReadOnlyResource::SampledImagesDisjointFromStorageWrites]),
    )
    .expect("readonly disjoint fragment");
    dump_module("demo_readonly_sampled_disjoint_fragment", &module.words);

    let mut push = [0u32; 28];
    push[0] = 1; // sampled slot
    push[3] = 0x9000_0FAC;
    push[8] = 1; // sampler slot
    push[20] = 3; // storage slot
    push[23] = 0x9000_0FAC;
    let mut mem = std::collections::BTreeMap::new();
    let lane_inputs = [
        vec![(11, 15, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0])],
        vec![(11, 15, [1.5f32.to_bits(), 0.5f32.to_bits(), 0, 0])],
        vec![(11, 15, [0.5f32.to_bits(), 1.5f32.to_bits(), 0, 0])],
        vec![(11, 15, [1.5f32.to_bits(), 1.5f32.to_bits(), 0, 0])],
    ];
    let green = [0u32, 0x3F80_0000, 0, 0x3F80_0000];
    let mut images = WaveImages::default();
    images.sampled_2d_mips.insert(
        1,
        vec![
            (8, 8, vec![[0x3F80_0000, 0, 0, 0x3F80_0000]; 8 * 8]),
            (4, 4, vec![green; 4 * 4]),
            (2, 2, vec![[0, 0, 0x3F80_0000, 0x3F80_0000]; 2 * 2]),
        ],
    );
    images.storage_2d.insert(3, (2, 1, vec![99u32; 2]));
    let out_odd_last = eval_spirv_stage_wave_images_with(
        &module.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut images,
        FragmentSimConfig::default(),
    );
    assert_eq!(
        out_odd_last[&(30, 0)],
        vec![CLEAR.to_bits(); 4],
        "lane 3 (x=1, odd x) is masked off and keeps CLEAR"
    );
    assert_eq!(
        images.storage_2d[&3].2,
        vec![1, 99],
        "even x writes 1, odd x stays untouched"
    );

    images.storage_2d.insert(3, (2, 1, vec![99u32; 2]));
    let out_helpers = eval_spirv_stage_wave_images_with(
        &module.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut images,
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(
        out_helpers[&(30, 0)],
        green.to_vec(),
        "lane 0 (x=0, even x) gets mip 1 GREEN through helper-computed derivatives"
    );
    assert_eq!(
        images.storage_2d[&3].2,
        vec![1, 99],
        "helper lanes do not disturb odd-x sentinel"
    );

    images.storage_2d.insert(3, (2, 1, vec![99u32; 2]));
    let _ = eval_spirv_stage_wave_images_with(
        &module.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut images,
        FragmentSimConfig {
            helper_mask: 0b1111,
            exclude_helpers_from_ballot_shuffle: false,
        },
    );
    assert_eq!(
        images.storage_2d[&3].2,
        vec![99, 99],
        "all-helper wave suppresses storage image writes"
    );
}
