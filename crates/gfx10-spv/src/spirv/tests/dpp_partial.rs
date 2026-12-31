//! RFC 0007 section 6.5: a DPP `fi = 1` in a partial wave (issue #338).
//!
//! A partial wave is a workgroup that is not whole waves, or any Vertex or
//! Fragment module. A source lane the subgroup does not hold has no value on
//! the console either, so it is out of bounds (the `bound_ctrl` rule) as long
//! as no EXEC value can enable it; a source lane that exists but that EXEC has
//! switched off is read as written. The expectations below are the ISA's rules
//! written out per lane, with the source-lane table of RFC 0007 section 6.2 as
//! the one shared input, and run against the repository interpreter with a
//! lane count that is not a wave.

use super::*;
use crate::io::{Input, Io};

const OUT: u64 = 0x1_0000_0000;
const FILL: u32 = u32::MAX;
const S_ENDPGM: u32 = 0xBF81_0000;
const V_LSHLREV_V4_2_V0: u32 = 0x3408_0082; // v_lshlrev_b32 v4, 2, v0
const V_MOV_V2_FILL: u32 = 0x7E04_02C1; // v_mov_b32 v2, -1
const V_MOV_DPP_V2_V0: u32 = 0x7E04_02FA; // v_mov_b32_dpp v2, v0
const GLOBAL_STORE_V4_V2: [u32; 2] = [0xDC70_8000, 0x0000_0204];
const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E;
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C;
const V_CMPX_EQ_U32_V0_ZERO: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 0, v0
const S_NOT_B64_EXEC_EXEC: u32 = 0xBEFE_087E;
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E;
const S_AND_B64_EXEC_EXEC_S12: u32 = 0x87FE_0C7E;
/// `v_mbcnt_lo_u32_b32 v0, -1, 0`: the lane's index (the lanes below it).
const V_MBCNT_LO_V0: [u32; 2] = [0xD765_0000, 0x0001_00C1];

/// A DPP mov of `v0` into `v2`, after the fill, then the store of `v2`.
fn mov_dpp_words(ext: u32) -> Vec<u32> {
    let mut words = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL, V_MOV_DPP_V2_V0, ext];
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);
    words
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

/// Run `words` as a compute group of `lanes` threads and read each lane's
/// stored dword.
fn run_compute(words: &[u32], wave64: bool, lanes: u32) -> (SpirvModule, Vec<u32>) {
    let program = build(words, wave64);
    let module = emit_compute(&program, &compute_io(&program), 2, [lanes, 1, 1]).expect("emit");
    // The program varies over controls, bounds and shapes the callers loop
    // over at one lane count and width, so key the name by its words (the
    // same fold `heap_waterfall`'s dump uses).
    let key = words
        .iter()
        .fold(0u32, |h, w| h.rotate_left(5) ^ w.wrapping_mul(0x9E37_79B1));
    dump_module(
        &format!(
            "dpp_partial_{lanes}_w{}_{key:08x}",
            if wave64 { 64 } else { 32 }
        ),
        &module.words,
    );
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        lanes as usize,
        &mut mem,
    );
    let stored = (0..lanes)
        .map(|lane| mem[&(OUT + u64::from(lane * 4))])
        .collect();
    (module, stored)
}

/// The ISA's result for lane `lane` of `v_mov_b32_dpp v2, v0` over `lanes`
/// existing lanes, `v0 = lane`, `v2 = FILL` and every lane enabled in EXEC.
fn expected(
    source: Option<(u32, bool)>,
    lane: u32,
    lanes: u32,
    bound_ctrl: bool,
    masks: (u8, u8),
) -> u32 {
    let (src, in_bounds) = source.expect("a control of the table");
    let row_on = (masks.0 >> (lane / 16)) & 1 == 1;
    let bank_on = (masks.1 >> ((lane % 16) / 4)) & 1 == 1;
    if !(row_on && bank_on) {
        return FILL;
    }
    if in_bounds && src < lanes {
        src
    } else if bound_ctrl {
        0
    } else {
        FILL
    }
}

#[test]
fn a_partial_wave_reads_a_lane_it_holds_and_falls_back_for_one_it_does_not() {
    // Every control, `bound_ctrl` 0 and 1, full and partial row/bank masks, in
    // wave32 and wave64 groups that are not whole waves.
    let controls: [(u16, &str); 11] = [
        (0x055, "quad_perm:[1,1,1,1]"),
        (0x01B, "quad_perm:[3,2,1,0]"),
        (0x101, "row_shl:1"),
        (0x104, "row_shl:4"),
        (0x113, "row_shr:3"),
        (0x125, "row_ror:5"),
        (0x140, "row_mirror"),
        (0x141, "row_half_mirror"),
        (0x153, "row_share:3"),
        (0x162, "row_xmask:2"),
        (0x10F, "row_shl:15"),
    ];
    // A wave64 group of fewer than 32 lanes leaves unlaunched bits in both
    // EXEC dwords.
    let groups: [(bool, u32); 9] = [
        (false, 1),
        (false, 5),
        (false, 20),
        (false, 31),
        (true, 1),
        (true, 20),
        (true, 31),
        (true, 40),
        (true, 33),
    ];
    for (wave64, lanes) in groups {
        for (ctrl, name) in controls {
            for bound_ctrl in [false, true] {
                for masks in [(0xFu8, 0xFu8), (0x5, 0xA)] {
                    let words =
                        mov_dpp_words(dpp16_ext(ctrl, masks.0, masks.1, bound_ctrl, true, 0));
                    let (module, stored) = run_compute(&words, wave64, lanes);
                    let width = if wave64 { 64 } else { 32 };
                    assert_eq!(module.required_subgroup_size, Some(width), "{name}");
                    for lane in 0..lanes {
                        let want =
                            expected(dpp16_source(ctrl, lane), lane, lanes, bound_ctrl, masks);
                        assert_eq!(
                            stored[lane as usize], want,
                            "{name} bound_ctrl:{bound_ctrl} masks {masks:?} wave{width} of {lanes}: lane {lane}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dpp8_in_a_partial_wave_keeps_the_old_value_for_a_lane_it_does_not_hold() {
    // v_mov_b32_dpp8 v2, v0 fi:1 with the selectors of the existing DPP8 test.
    let sel = 0x0539_77;
    let words = mov_dpp_words(sel << 8);
    let mut words = words;
    words[2] = 0x7E04_02EA;
    for (wave64, lanes) in [(false, 13u32), (false, 27), (true, 45)] {
        let (_, stored) = run_compute(&words, wave64, lanes);
        for lane in 0..lanes {
            let src = dpp8_source(sel, lane);
            let want = if src < lanes { src } else { FILL };
            assert_eq!(
                stored[lane as usize],
                want,
                "dpp8 wave{} of {lanes}: lane {lane}",
                if wave64 { 64 } else { 32 }
            );
        }
    }
}

#[test]
fn a_source_lane_that_exec_switched_off_is_read_in_a_partial_wave() {
    // The P7 shape: EXEC is lane 0, the DPP reads lane 1's v0 with fi:1 (lane 1
    // exists and is off) and with fi:0 (off, so the old value stays).
    for (wave64, lanes) in [(false, 20u32), (true, 40)] {
        for fi in [true, false] {
            let mut words = vec![
                V_LSHLREV_V4_2_V0,
                V_MOV_V2_FILL,
                S_MOV_B64_S12_EXEC,
                V_CMPX_EQ_U32_V0_ZERO,
                V_MOV_DPP_V2_V0,
                dpp16_ext(0x055, 0xF, 0xF, false, fi, 0),
                S_MOV_B64_EXEC_S12,
            ];
            words.extend(GLOBAL_STORE_V4_V2);
            words.push(S_ENDPGM);
            let (_, stored) = run_compute(&words, wave64, lanes);
            for lane in 0..lanes {
                let want = if lane == 0 && fi { 1 } else { FILL };
                assert_eq!(
                    stored[lane as usize], want,
                    "fi:{fi} of {lanes}: lane {lane}"
                );
            }
        }
    }
}

#[test]
fn a_partial_wave_that_can_enable_an_unlaunched_lane_is_refused() {
    // `s_not_b64 exec, exec` switches on every lane the wave does not have: a
    // register the program writes there is one the translator cannot hold.
    let mut words = vec![V_LSHLREV_V4_2_V0, V_MOV_V2_FILL, S_NOT_B64_EXEC_EXEC];
    words.extend([V_MOV_DPP_V2_V0, dpp16_ext(0x101, 0xF, 0xF, false, true, 0)]);
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);
    assert_eq!(
        dpp_refusal(&words, false, [20, 1, 1]),
        "dpp unlaunched lane"
    );
    assert_eq!(dpp_refusal(&words, true, [40, 1, 1]), "dpp unlaunched lane");
    assert_eq!(dpp_refusal(&words, false, [1, 1, 1]), "dpp unlaunched lane");
    // A whole wave has no unlaunched lane, and `fi = 0` is EXEC's own ballot.
    dpp_emit(&words, false, [32, 1, 1]);
    dpp_emit(&words, true, [128, 1, 1]);
    let mut fi_zero = words.clone();
    fi_zero[4] = dpp16_ext(0x101, 0xF, 0xF, false, false, 0);
    // `fi = 0` itself is EXEC's own ballot and needs no refusal, but the
    // store after it runs under the inverted EXEC, whose unlaunched bits
    // are set: in a partial wave it refuses as `unlaunched lane side
    // effect` (#379 review). A whole wave keeps the program.
    assert_eq!(
        dpp_refusal(&fi_zero, false, [20, 1, 1]),
        "unlaunched lane side effect"
    );
    dpp_emit(&fi_zero, false, [32, 1, 1]);
}

/// A fragment program of `lanes` lanes that stores each lane's result of the
/// DPP at `ext`, with the lane index from `v_mbcnt` as the value. The index
/// is copied to `v5` for the DPP source: V0–V3 can hold hardware-loaded
/// inputs on a helper lane, so they are not plain scratch registers.
fn fragment_words(before: &[u32], ext: u32, after: &[u32]) -> Vec<u32> {
    let mut words = V_MBCNT_LO_V0.to_vec();
    // v_mov_b32 v5, v0
    words.extend([V_LSHLREV_V4_2_V0, V_MOV_V2_FILL, 0x7E0A_0300]);
    words.extend(before);
    words.extend([V_MOV_DPP_V2_V0, ext]);
    words.extend(after);
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);
    words
}

fn emit_fragment(words: &[u32]) -> Result<SpirvModule, ShaderError> {
    let program = build(words, false);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_stage(&program, &io, RootMode::Legacy(2), StageConfig::Fragment)?;
    // One name per distinct module, for the `spirv-val` run.
    let hash = module.words.iter().fold(0u32, |h, w| h.rotate_left(5) ^ w);
    dump_module(&format!("dpp_partial_fs_{hash:08x}"), &module.words);
    Ok(module)
}

fn run_fragment(module: &SpirvModule, lanes: u32) -> Vec<u32> {
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        lanes as usize,
        &mut mem,
    );
    (0..lanes)
        .map(|lane| mem[&(OUT + u64::from(lane * 4))])
        .collect()
}

fn refusal(result: Result<SpirvModule, ShaderError>) -> &'static str {
    match result {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_pixel_quad_perm_fi1_of_an_mbcnt_value_is_refused() {
    // The whole-quad reading used to be value-tested here; under the minimal
    // rule its source is a `v_mbcnt` result, and a mask reduction is never
    // helper-exact, so every control now refuses. (Compute-stage tests keep
    // the value coverage of the quad_perm controls themselves.)
    for ctrl in [0x055u16, 0x01B, 0x0A0, 0x0E4] {
        for bound_ctrl in [false, true] {
            let words = fragment_words(&[], dpp16_ext(ctrl, 0xF, 0xF, bound_ctrl, true, 5), &[]);
            assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
        }
    }
}

#[test]
fn a_pixel_quad_perm_of_a_constant_under_wqm_reads_in_the_interpreter() {
    // The c(1) core that remains: a constant defined under a WqmWide EXEC is
    // helper-exact, and the quad broadcast of it stores on every lane.
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    let mut words = V_MBCNT_LO_V0.to_vec();
    words.extend([
        V_LSHLREV_V4_2_V0,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V5_ONE,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
    ]);
    words.extend(GLOBAL_STORE_V4_V2);
    words.push(S_ENDPGM);
    let module = emit_fragment(&words).expect("a constant under WQM");
    let stored = run_fragment(&module, 8);
    for lane in 0..8u32 {
        assert_eq!(stored[lane as usize], 0x3F80_0000, "lane {lane}");
    }
}

#[test]
fn a_pixel_quad_perm_of_an_mbcnt_value_is_refused_under_every_exec() {
    // EXEC switched off, and a WQM bracket, alike: the source is a mask
    // reduction (never helper-exact) copied under the entry EXEC, so the
    // minimal rule refuses both shapes it used to accept.
    let words = fragment_words(
        &[S_MOV_B64_S12_EXEC, V_CMPX_EQ_U32_V0_ZERO],
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        &[S_MOV_B64_EXEC_S12],
    );
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
    let words = fragment_words(
        &[S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC],
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        &[S_AND_B64_EXEC_EXEC_S12],
    );
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_row_shift_fi1_is_refused() {
    // Rule (d) is deleted: a Fragment cross-quad `fi = 1` read refuses
    // whatever the EXEC state (the compute-stage row-shift coverage stays).
    for bound_ctrl in [false, true] {
        let words = fragment_words(&[], dpp16_ext(0x104, 0xF, 0xF, bound_ctrl, true, 5), &[]);
        assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
    }
}

#[test]
fn a_pixel_program_that_can_enable_an_unlaunched_or_a_helper_lane_refuses_a_cross_quad_read() {
    let shl = dpp16_ext(0x101, 0xF, 0xF, false, true, 5);
    let words = fragment_words(&[S_NOT_B64_EXEC_EXEC], shl, &[]);
    assert_eq!(refusal(emit_fragment(&words)), "dpp unlaunched lane");
    // A WQM bracket enables the quad's helper lanes, which a shuffle may not
    // reach.
    let words = fragment_words(
        &[S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC],
        shl,
        &[S_AND_B64_EXEC_EXEC_S12],
    );
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
    // Cross-quad `fi = 0` under non-`HelperOff` (`Unsafe` inverted EXEC, or
    // `WqmWide` bracket) now refuses as `"dpp helper lane"` (#345, #469): on
    // Vulkan devices that exclude never-covered helpers from `Ballot`, a
    // helper lane active on hardware would read as out of bounds! (Cross-quad
    // `fi = 0` under `HelperOff` stays accepted and is tested below.)
    // A `quad_perm fi = 1` read is also refused in both: its source `v5` is a
    // copy of a `v_mbcnt` result, and a mask reduction is never helper-exact.
    for (before, after, fi0_refusal) in [
        (vec![S_NOT_B64_EXEC_EXEC], vec![], "dpp helper lane"),
        (
            vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC],
            vec![S_AND_B64_EXEC_EXEC_S12],
            "dpp helper lane",
        ),
    ] {
        let fi0 = emit_fragment(&fragment_words(
            &before,
            dpp16_ext(0x101, 0xF, 0xF, false, false, 5),
            &after,
        ));
        assert_eq!(refusal(fi0), fi0_refusal);
        assert_eq!(
            refusal(emit_fragment(&fragment_words(
                &before,
                dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
                &after,
            ))),
            "dpp helper lane"
        );
    }
}

#[test]
fn the_vertex_stage_has_no_whole_wave_either() {
    let words = [
        V_MOV_V2_FILL,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x111, 0xF, 0xF, true, true, 0),
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_stage(&program, &io, RootMode::Legacy(0), StageConfig::Vertex)
        .expect("a vertex fi:1 row_shr with EXEC never widened");
    assert!(module.uses_subgroup_shuffle && module.uses_subgroup_ballot);
}

#[test]
fn a_wqm_mask_keeps_its_source_unlaunched_bits_for_a_live_scc() {
    // `s_wqm_b64 exec, exec` only widens a mask to whole quads, so it leaves the
    // unlaunched bits of EXEC zero and SCC (`EXEC != 0`) is the ballot's zero
    // test: this bracket was refused as "scc after arithmetic" before.
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xBF85_0001, // s_cbranch_scc1 +1
        V_MOV_V2_FILL,
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    emit_stage(&program, &io, RootMode::Legacy(0), StageConfig::Fragment)
        .expect("SCC after s_wqm over a launched mask");
}

#[test]
fn a_pixel_quad_perm_of_a_register_written_both_widened_and_not_is_refused() {
    // A helper lane holds only what the program wrote while `s_wqm` enabled it,
    // and the translator runs every write on every invocation. A source register
    // written under the widened EXEC and again after the bracket closed would
    // give a helper lane the later value here and the earlier one on the console.
    // The source is `v5`, a plain scratch register: V0–V3 can hold
    // hardware-loaded inputs on a helper lane, so they refuse separately.
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    const V_MOV_V5_TWO: u32 = 0x7E0A_02F4; // v_mov_b32 v5, 2.0
    let open = [S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
    let words = |body: &[&[u32]]| {
        let mut words: Vec<u32> = body.iter().flat_map(|part| part.iter().copied()).collect();
        words.extend([V_MOV_DPP_V2_V0, dpp16_ext(0x055, 0xF, 0xF, false, true, 5)]);
        words.push(S_ENDPGM);
        words
    };
    let close = [S_AND_B64_EXEC_EXEC_S12];
    let widened = [V_MOV_V5_ONE];
    let narrowed = [V_MOV_V5_TWO];
    let both = words(&[&open, &widened, &close, &narrowed]);
    // Under EFEM (#466 + #468 Expansion #1), `v5` written `1.0` under `WqmWide`
    // and overwritten with `2.0` under `HelperOff` preserves helper lane `1.0`!
    let mut both_exp = both.clone();
    both_exp.pop();
    both_exp.extend([0xF800_080F, 0x0202_0202, S_ENDPGM]);
    let m_both = emit_fragment(&both_exp).expect("HelperOff write preserves WqmWide helper 1.0");
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &m_both.words,
            &[],
            4,
            &mut m,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![1.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
    // The same writes in the other order translate: the last write runs
    // under the widened EXEC on both sides and overwrites whatever the
    // helper lane held, so the read value is helper-exact.
    let reversed = words(&[&narrowed, &open, &widened, &close]);
    emit_fragment(&reversed).expect("the widened write is last on both sides");
    // Written only under the widened EXEC: translated — under the widened
    // EXEC the console helper writes the same constant the translation's
    // does. Written only outside it, or with no `s_wqm` anywhere: refused
    // under the minimal rule (the HelperOff-only bucket is deleted), even
    // though the console helper never wrote the register there. A `v_cmpx`
    // inside the bracket narrows the WqmWide EXEC to Unsafe (only `s_wqm`
    // results and their copies/phis are WqmWide), so a write under it is
    // refused too.
    let only_widened = words(&[&open, &widened, &close]);
    emit_fragment(&only_widened).expect("v5 written only while widened");
    let narrowed_inside = words(&[&open, &[V_CMPX_EQ_U32_V0_ZERO], &widened, &close]);
    assert_eq!(refusal(emit_fragment(&narrowed_inside)), "dpp helper lane");
    let only_narrow = words(&[&open, &close, &narrowed]);
    assert_eq!(refusal(emit_fragment(&only_narrow)), "dpp helper lane");
    let no_wqm = words(&[&widened, &narrowed]);
    assert_eq!(refusal(emit_fragment(&no_wqm)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_register_written_under_inverted_exec_is_refused() {
    // `s_not_b64 exec, exec` enables a pixel quad's helper lanes on the
    // console (their entry EXEC bit is clear) with no `s_wqm` anywhere, while
    // the translation's helper lanes start enabled and are switched off by
    // the same instruction. A write under the inverted EXEC therefore lands
    // on the console's helper lane and not on the translation's, and a later
    // write under the restored entry EXEC does the reverse: the helper lane's
    // register differs either way round.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    const V_MOV_V5_TWO: u32 = 0x7E0A_02F4; // v_mov_b32 v5, 2.0
    let quad = |src: u8, body: &[u32]| {
        let mut words = body.to_vec();
        // v_mov_b32_dpp v2, v<src> with quad_perm:[1,1,1,1] fi:1.
        words.extend([
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, src),
        ]);
        words.push(S_ENDPGM);
        words
    };
    let save = S_MOV_B64_S12_EXEC;
    let restore = S_AND_B64_EXEC_EXEC_S12;
    // Inverted write, then a restored-entry write: the console helper keeps
    // the inverted write's 1.0, the translation's takes the later 2.0.
    let both = quad(
        1,
        &[
            save,
            S_NOT_B64_EXEC_EXEC,
            V_MOV_V1_ONE,
            restore,
            V_MOV_V1_TWO,
        ],
    );
    assert_eq!(refusal(emit_fragment(&both)), "dpp helper lane");
    // The inverted write alone: the console helper holds 1.0, the
    // translation's helper was switched off for it and keeps its old value.
    let inverted_only = quad(1, &[save, S_NOT_B64_EXEC_EXEC, V_MOV_V1_ONE, restore]);
    assert_eq!(refusal(emit_fragment(&inverted_only)), "dpp helper lane");
    // No inversion, on the plain scratch register `v5`: the writes run
    // under the entry EXEC, which is not WqmWide, so the minimal rule
    // refuses the read (the HelperOff-only bucket is deleted).
    let plain = quad(5, &[save, V_MOV_V5_ONE, restore, V_MOV_V5_TWO]);
    assert_eq!(refusal(emit_fragment(&plain)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_value_copied_from_a_differing_register_is_refused() {
    // The difference is a property of the value, not the register number: a
    // copy (here two, in a chain) of a register written both widened and not
    // is itself written only under a widened EXEC, but reads the differing
    // value, so a helper lane's copy differs too. The same copy of a register
    // written only widened translates.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    const V_MOV_V2_V1: u32 = 0x7E04_0301; // v_mov_b32 v2, v1
    const V_MOV_V3_V2: u32 = 0x7E06_0302; // v_mov_b32 v3, v2
    let open = [S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
    let close = [S_AND_B64_EXEC_EXEC_S12];
    let quad = |mov: u32, src: u8, body: &[u32]| {
        let mut words = body.to_vec();
        words.extend([mov, dpp16_ext(0x055, 0xF, 0xF, false, true, src)]);
        words.push(S_ENDPGM);
        words
    };
    let copied = quad(
        V_MOV_DPP_V2_V0,
        3,
        &[
            open.as_slice(),
            &[V_MOV_V1_ONE],
            close.as_slice(),
            &[V_MOV_V1_TWO],
            open.as_slice(),
            &[V_MOV_V2_V1, V_MOV_V3_V2],
            close.as_slice(),
        ]
        .concat(),
    );
    // Under EFEM + Expansion #1, helper lane keeps `1.0` across the HelperOff
    // overwrite and subsequent copies (`v2`, `v3`), while covered lane has `2.0`.
    let mut copied_exp = copied.clone();
    copied_exp.pop();
    copied_exp.extend([0xF800_080F, 0x0202_0202, S_ENDPGM]);
    let m_copied =
        emit_fragment(&copied_exp).expect("copied HelperOff-preserved value is faithful");
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &m_copied.words,
            &[],
            4,
            &mut m,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![1.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
    // The destination is v3, not the copied v2: the DPP's own write to its
    // destination is one of the writes the scan counts.
    let clean = quad(
        0x7E06_02FA, // v_mov_b32_dpp v3, v2
        2,
        &[
            open.as_slice(),
            &[V_MOV_V1_ONE],
            &[V_MOV_V2_V1],
            close.as_slice(),
        ]
        .concat(),
    );
    emit_fragment(&clean).expect("the copied value was written only while widened");
}

#[test]
fn a_pixel_quad_perm_under_a_phi_of_restored_exec_is_preserved_by_efem() {
    // Under EFEM (#466 + #468 Expansion #1), restoring `HelperOff` across
    // both arms of a scalar diamond gives a `HelperOff` EXEC phi at the join:
    // the write under it updates covered lanes to `2.0` while EFEM keeps the
    // `WqmWide` `1.0` on helper lanes identically on hardware and SPIR-V.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    let words = [
        S_MOV_B64_S12_EXEC,      // s_mov_b64 s[12:13], exec
        S_WQM_B64_EXEC_EXEC,     // s_wqm_b64 exec, exec
        V_MOV_V1_ONE,            // v_mov_b32 v1, 1.0 (under the widened EXEC)
        0xBF06_8000,             // s_cmp_eq_u32 s0, 0
        0xBF85_0002,             // s_cbranch_scc1 -> 28 (the else arm)
        S_AND_B64_EXEC_EXEC_S12, // s_and_b64 exec, exec, s[12:13]
        0xBF82_0001,             // s_branch -> 32 (the join)
        S_AND_B64_EXEC_EXEC_S12, // else: s_and_b64 exec, exec, s[12:13]
        V_MOV_V1_TWO,            // join: v_mov_b32 v1, 2.0 (under HelperOff EXEC phi)
        V_MOV_DPP_V2_V0,         // v_mov_b32_dpp v2, v1
        dpp16_ext(0x055, 0xF, 0xF, false, true, 1),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let module = emit_fragment(&words).expect("HelperOff phi preserves helper 1.0");
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &module.words,
            &[],
            4,
            &mut m,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![1.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
}

#[test]
fn a_pixel_quad_perm_of_a_register_written_under_andn2_exec_is_refused() {
    // `s_andn2_b64 exec, exec, s12` after a WQM widening is `exec & !saved`:
    // the console helper lane is enabled by it (saved entry bit clear) and
    // the translation's is not, so a write under it lands only on the
    // console's helper lane. Modelling it as a plain AND would call that
    // write narrow on both sides and accept the read.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    const V_MOV_V5_TWO: u32 = 0x7E0A_02F4; // v_mov_b32 v5, 2.0
    const S_ANDN2_B64_EXEC_EXEC_S12: u32 = 0x8A7E_0C7E; // s_andn2_b64 exec, exec, s[12:13]
    let quad = |src: u8, body: &[u32]| {
        let mut words = body.to_vec();
        words.extend([
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, src),
        ]);
        words.push(S_ENDPGM);
        words
    };
    let andn2 = quad(
        1,
        &[
            S_MOV_B64_S12_EXEC,
            V_MOV_V1_TWO,
            S_WQM_B64_EXEC_EXEC,
            S_ANDN2_B64_EXEC_EXEC_S12,
            V_MOV_V1_ONE,
            S_MOV_B64_EXEC_S12,
        ],
    );
    assert_eq!(refusal(emit_fragment(&andn2)), "dpp helper lane");
    // The plain AND restore in its place is HelperOff, but HelperOff-only
    // acceptance is deleted: the scratch register's last write is not under
    // a WqmWide EXEC, so the minimal rule refuses it.
    let and = quad(
        5,
        &[
            S_MOV_B64_S12_EXEC,
            V_MOV_V5_TWO,
            S_WQM_B64_EXEC_EXEC,
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_V5_ONE,
            S_MOV_B64_EXEC_S12,
        ],
    );
    assert_eq!(refusal(emit_fragment(&and)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_register_written_after_cmpx_on_inverted_exec_is_refused() {
    // A `v_cmpx` narrowing an inverted entry EXEC leaves the console helper
    // bit unknown (it is the compare result there) and the translation's
    // clear, so a write under it may still land only on the console's helper
    // lane. Treating "not proven enabled" as "not enabled" accepts the read.
    const V_MOV_V0_ZERO: u32 = 0x7E00_0280; // v_mov_b32 v0, 0.0
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    const V_MOV_V5_TWO: u32 = 0x7E0A_02F4; // v_mov_b32 v5, 2.0
    let quad = |src: u8, body: &[u32]| {
        let mut words = body.to_vec();
        words.extend([
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, src),
        ]);
        words.push(S_ENDPGM);
        words
    };
    let cmpx_after_not = quad(
        1,
        &[
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            V_MOV_V0_ZERO,
            S_AND_B64_EXEC_EXEC_S12,
            S_NOT_B64_EXEC_EXEC,
            V_CMPX_EQ_U32_V0_ZERO,
            V_MOV_V1_ONE,
            S_MOV_B64_EXEC_S12,
            V_MOV_V1_TWO,
        ],
    );
    assert_eq!(refusal(emit_fragment(&cmpx_after_not)), "dpp helper lane");
    // The same compare under the restored entry EXEC (HelperOff: the AND
    // with the saved mask) stays HelperOff, but HelperOff-only acceptance
    // is deleted, so the scratch register's writes refuse the read.
    let cmpx_plain = quad(
        5,
        &[
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            V_MOV_V0_ZERO,
            S_AND_B64_EXEC_EXEC_S12,
            V_CMPX_EQ_U32_V0_ZERO,
            V_MOV_V5_ONE,
            S_MOV_B64_EXEC_S12,
            V_MOV_V5_TWO,
        ],
    );
    assert_eq!(refusal(emit_fragment(&cmpx_plain)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_value_selected_by_a_faithful_compare_is_accepted() {
    // Under EFEM + coupled `helper_faithful_mask` (#468):
    // - `differing`: `v1` was written `0.0` under `WqmWide` and overwritten with
    //   `1.0` under `HelperOff`, so EFEM preserves `0.0` on helper lanes -> `v1`
    //   remains `FULL` faithful; the compare produces faithful `vcc`; and
    //   `v_cndmask_b32` selects `v1`/`v4` using `vcc` (`FULL`).
    // - `clean`: compare under `WqmWide` + `v_cndmask_b32` -> `FULL`.
    const V_MOV_V1_ZERO: u32 = 0x7E02_0280; // v_mov_b32 v1, 0.0
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V4_TWO: u32 = 0x7E08_02F4; // v_mov_b32 v4, 2.0
    const V_CMP_EQ_U32_VCC_ZERO_V1: u32 = 0x7D84_0280; // v_cmp_eq_u32 vcc, 0, v1
    const V_CNDMASK_V6_V3_V4_VCC: u32 = 0x020C_0901; // v_cndmask_b32 v6, v1, v4, vcc
    let quad = |body: &[u32]| {
        let mut words = body.to_vec();
        words.extend([
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
            S_MOV_B64_EXEC_S12,
            0xF800_080F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        words
    };
    let differing = quad(&[
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_ZERO,
        V_MOV_V4_TWO,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_V1_ONE,
        S_WQM_B64_EXEC_EXEC,
        V_CMP_EQ_U32_VCC_ZERO_V1,
        V_CNDMASK_V6_V3_V4_VCC,
        S_AND_B64_EXEC_EXEC_S12,
    ]);
    let clean = quad(&[
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_ZERO,
        V_MOV_V4_TWO,
        S_AND_B64_EXEC_EXEC_S12,
        S_WQM_B64_EXEC_EXEC,
        V_CMP_EQ_U32_VCC_ZERO_V1,
        V_CNDMASK_V6_V3_V4_VCC,
        S_AND_B64_EXEC_EXEC_S12,
    ]);
    for (label, words) in [("differing", differing), ("clean", clean)] {
        let module = emit_fragment(&words).unwrap_or_else(|e| panic!("{label}: {e}"));
        for exclude in [false, true] {
            let mut mem = std::collections::BTreeMap::new();
            let out = eval_spirv_stage_wave_with(
                &module.words,
                &[],
                4,
                &mut mem,
                &[],
                FragmentSimConfig {
                    helper_mask: 0b1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            // Helper lane 1 has `v1 == 0.0`, `vcc == true` (`0 == 0.0`), so `v_cndmask` selects `v4 == 2.0`.
            assert_eq!(
                out[&(30, 0)],
                vec![2.0f32.to_bits(); 4],
                "{label} exclude={exclude}"
            );
        }
    }
}

#[test]
fn a_pixel_quad_perm_after_wqm_on_an_inverted_exec_is_refused() {
    // Counterexample 1: `s_wqm` is WqmWide only when its source is one
    // `wave_wqm` replaces with `OpConstantTrue`. Of an inverted EXEC it
    // widens the translation's empty mask, so the write under it lands only
    // on the console's helper lane.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_TWO,
        S_MOV_B64_EXEC_S12,
        S_NOT_B64_EXEC_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_ONE,
        S_MOV_B64_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 1),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_select_on_a_helper_off_compare_is_accepted() {
    // Under EFEM + Slice 4 (#468): `v_cmp_eq_u32` under `HelperOff` zeroes
    // `vcc` on helper lanes identically on hardware and SPIR-V (`helper_faithful_mask`),
    // so `v_cndmask_b32` under reopened `WqmWide` produces faithful `v6` (picking
    // `src0 = 1.0` on helper lane 1 where `vcc = false`).
    const V_MOV_V1_ZERO: u32 = 0x7E02_0280; // v_mov_b32 v1, 0.0
    const V_MOV_V4_TWO: u32 = 0x7E08_02F4; // v_mov_b32 v4, 2.0
    const V_CMP_EQ_U32_VCC_ZERO_V1: u32 = 0x7D84_0280; // v_cmp_eq_u32 vcc, 0, v1
    const V_CNDMASK_V6_ONE_V4_VCC: u32 = 0x020C_08F2; // v_cndmask_b32 v6, 1.0, v4, vcc
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_ZERO,
        V_MOV_V4_TWO,
        S_AND_B64_EXEC_EXEC_S12,
        V_CMP_EQ_U32_VCC_ZERO_V1,
        S_WQM_B64_EXEC_EXEC,
        V_CNDMASK_V6_ONE_V4_VCC,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_MOV_B64_EXEC_S12,
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let module = emit_fragment(&words).expect("HelperOff vcc into v_cndmask is faithful");
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &module.words,
            &[],
            4,
            &mut mem,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![1.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
}

#[test]
fn a_pixel_quad_perm_of_a_register_written_after_cmpx_on_wide_exec_is_refused() {
    // Counterexample 3: a `v_cmpx` narrowing a WqmWide EXEC is Unsafe (only
    // the `s_wqm` result and its copies/phis are WqmWide), so the write
    // under it is neither helper-exact nor HelperOff-only.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    const V_MOV_V3_THREE: u32 = 0x7E06_02F6; // v_mov_b32 v3, 3.0
    const V_CMPX_EQ_U32_ONE_V1: u32 = 0x7DA4_0281; // v_cmpx_eq_u32 1, v1
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_ONE,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_V1_TWO,
        S_WQM_B64_EXEC_EXEC,
        V_CMPX_EQ_U32_ONE_V1,
        V_MOV_V3_THREE,
        S_MOV_B64_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 3),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_loaded_value_stored_under_wqm_is_refused() {
    // Counterexample 4: the loaded lane's value was stored from a register
    // the helper lane holds differently, and memory is not an SSA operand
    // the purity check can see through: a load is never helper-exact, and a
    // register a load wrote is never HelperOff-only.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    const V_MOV_V1_TWO: u32 = 0x7E02_02F4; // v_mov_b32 v1, 2.0
    let mut words = V_MBCNT_LO_V0.to_vec();
    words.extend([
        V_LSHLREV_V4_2_V0,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V1_ONE,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_V1_TWO,
        S_WQM_B64_EXEC_EXEC,
        0xDC70_8000, // global_store_dword [v4], v1, s[0:1]
        0x0000_0104,
        0xDC30_8000, // global_load_dword v2, [v4], s[0:1]
        0x0200_0004,
        S_AND_B64_EXEC_EXEC_S12,
        0x7E0A_02FA, // v_mov_b32_dpp v5, v2
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ]);
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_row_shift_of_a_program_input_vgpr_is_refused() {
    // Counterexample 5: with no EXEC write at all every EXEC value is
    // HelperOff, but the cross-quad read's source is a program-input VGPR:
    // the device may leave a never-covered helper lane out of the subgroup
    // shuffle, where the console reads its hardware-loaded input (RFC 0007
    // section 6.5), so rule (d) refuses it.
    let words = [
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x101, 0xF, 0xF, true, true, 0),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_value_from_an_sgpr_root_constant_is_accepted() {
    // Wave-uniform scalar operand: `s0` is a defined push SGPR, so a copy of
    // it under the widened EXEC is helper-exact.
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E0A_0200, // v_mov_b32 v5, s0
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    emit_fragment(&words).expect("an SGPR constant under WQM is exact");
}

#[test]
fn a_pixel_quad_perm_of_an_interp_p2_result_is_accepted() {
    // The rasterizer's interpolant: a `v_interp_p2_f32` result your own
    // I/J selectors pick is exact (its I/J operands are selectors, not data).
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v_interp_p1ll_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let mut inputs = Vec::new();
    for reg in [0u8, 1] {
        let val = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::V(reg))
            .map(|(_, v)| *v)
            .expect("barycentric input");
        inputs.push((
            val,
            Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index: reg,
            },
        ));
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    emit_fragment_root(&program, &io, &root, &[]).expect("a p2 interpolant is exact");
}

#[test]
fn a_pixel_quad_perm_of_a_position_input_is_accepted() {
    // Vulkan 1.3 guarantees FragCoord across helper invocations in the quad;
    // Slice 4 (#468) seeds declared `Input::Position(0..=3)` as `FULL`.
    let words = [
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let v5 = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(5))
        .map(|(_, v)| *v)
        .expect("v5 input");
    let io = Io {
        inputs: vec![(v5, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("Position(0) is faithful");
    let lane_inputs = [
        vec![(11, 15, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(11, 15, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(11, 15, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(11, 15, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    let mut images = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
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
            vec![13.5f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
}

#[test]
fn a_pixel_quad_perm_of_a_front_face_input_is_accepted() {
    // `Input::FrontFace` is primitive-uniform across the quad; Slice 4 (#468)
    // seeds it as `FULL`.
    let words = [
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let v5 = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(5))
        .map(|(_, v)| *v)
        .expect("v5 input");
    let io = Io {
        inputs: vec![(v5, Input::FrontFace)],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("FrontFace is faithful");
    let lane_inputs = vec![vec![(11, 17, [1, 0, 0, 0])]; 4];
    let mut images = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_inputs,
            &mut images,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(out[&(30, 0)], vec![u32::MAX; 4], "exclude={exclude}");
    }
}

#[test]
fn a_pixel_quad_perm_of_an_sdwa_preserve_over_a_barycentric_is_refused() {
    // The preserved bytes come from the old destination, whose rendition
    // here is the declared barycentric input in `v5` itself: a program-input
    // VGPR is not an exact operand, and an SDWA preserve counts its old
    // value, so the preserve result is not helper-exact.
    let words = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E06_02F4, // v_mov_b32 v3, 2.0
        0x7E0A_02F9, // v_mov_b32_sdwa v5, v3 (word 0)
        0x0600_1303, // dst_sel BYTE_3, dst_unused PRESERVE
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let v5 = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(5))
        .map(|(_, v)| *v)
        .expect("v5 input");
    let io = Io {
        inputs: vec![(
            v5,
            Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index: 0,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    // The barycentric guard (#351) refuses first: the preserve carries the
    // declared barycentric's bits into v5, and the DPP reads them.
    assert_eq!(
        refusal(emit_fragment_root(&program, &io, &root, &[])),
        "raw barycentric read"
    );
}

#[test]
fn a_pixel_quad_perm_of_a_p2_f16_kept_half_is_refused() {
    // The half `v_interp_p2_f16` does not write keeps the p1 placeholder —
    // a zero here, an f32-intermediate half on the console — and the old
    // destination is a real operand of the p2, so the kept half is not exact.
    let mut words: Vec<u32> = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
    words.extend(super::half_interp::p1ll(6, 0, 0, 0, 0));
    words.extend(super::half_interp::p2h(6, 0, 0, 0, 1, 6, true));
    words.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_ENDPGM,
    ]);
    let program = build(&words, false);
    let mut inputs = Vec::new();
    for (reg, index) in [(0u8, 0u8), (1, 1)] {
        let val = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::V(reg))
            .map(|(_, v)| *v)
            .expect("barycentric input");
        inputs.push((
            val,
            Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index,
            },
        ));
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let widths = crate::spirv::ParamWidths::with_half_rows([0]);
    assert_eq!(
        refusal(emit_fragment_root_with(&program, &io, &root, &[], &widths)),
        "dpp helper lane"
    );
}

#[test]
fn a_pixel_quad_perm_of_a_v0_to_v3_register_is_refused() {
    // V0–V3 are the hardware barycentric I/J VGPRs (RFC 0015 O-7): a helper
    // lane holds its hardware I/J there even when the program writes the
    // register only under a HelperOff EXEC (the write is masked off for the
    // console helper, which keeps J0 in `v1`; the translation's helper takes
    // the written 1.0). HelperOff-only therefore does not accept V0–V3.
    const V_MOV_V1_ONE: u32 = 0x7E02_02F2; // v_mov_b32 v1, 1.0
    let quad = [
        V_MOV_V1_ONE,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 1),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&quad)), "dpp helper lane");
    // A cross-quad read of the same register refuses under rule (d) too.
    let row = [
        V_MOV_V1_ONE,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x101, 0xF, 0xF, true, true, 1),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&row)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_an_mbcnt_result_is_refused() {
    // `v_mbcnt_lo` of EXEC popcounts the lane mask: under WQM the console
    // helper lane's EXEC bit is set exactly while its quad is widened, the
    // translation's is the constant true, so the count differs there. A
    // mask reduction is never helper-exact.
    const V_MBCNT_LO_V5_EXEC: u32 = 0xD765_0005; // v_mbcnt_lo_u32_b32 v5, exec_lo, 0 (word 0)
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MBCNT_LO_V5_EXEC,
        0x0001_00C1,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_a_mask_bit_scan_result_is_refused() {
    // `s_bcnt1_i32_b64` of EXEC popcounts the mask pair the same way; its
    // result copied into a VGPR under the widened EXEC is not helper-exact.
    const S_BCNT1_I32_B64_S0_EXEC: u32 = 0xBE80_107E; // s_bcnt1_i32_b64 s0, exec
    const V_MOV_V5_S0: u32 = 0x7E0A_0200; // v_mov_b32 v5, s0
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        S_BCNT1_I32_B64_S0_EXEC,
        V_MOV_V5_S0,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_an_undeclared_input_register_is_refused() {
    // `v2` is neither declared by the `Io` nor defined by the stage (it is
    // OpUndef in the module), and V0–V3 can hold hardware inputs anyway:
    // the defined-input bucket must not accept it.
    let words = [
        0x7E08_02FA, // v_mov_b32_dpp v4, v2
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_an_sdwa_preserve_result_is_refused() {
    // An SDWA write with `dst_unused` preserve keeps part of the old
    // destination, so the old value is a real operand: `v5`'s old rendition
    // is an undeclared input (OpUndef, not seeded exact), and the preserve
    // result is not helper-exact even under the widened EXEC.
    const V_MOV_V3_TWO: u32 = 0x7E06_02F4; // v_mov_b32 v3, 2.0
    const V_MOV_V5_SDWA_V3: u32 = 0x7E0A_02F9; // v_mov_b32_sdwa v5, v3 (word 0)
    const SDWA_EXT: u32 = 0x0600_1303; // src0 v3, dst_sel WORD_1, dst_unused PRESERVE
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MOV_V3_TWO,
        V_MOV_V5_SDWA_V3,
        SDWA_EXT,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_block0_phi_exec_class_includes_the_preheader_entry() {
    // A hand-built program whose block 0 is a loop header: the synthetic
    // entry preheader contributes the entry input's class to the phi. Here
    // the `s12` phi's only real argument is a WqmWide EXEC value, but the
    // preheader predecessor carries the ordinary SGPR input for `s12`
    // (Unsafe), so the phi — and the EXEC copied from it, and the write
    // under that EXEC — are Unsafe and the quad read refuses. Without the
    // preheader the phi is WqmWide and the same program translates.
    use crate::ir::{Block, Exit, Phi};
    fn decoded(
        words: &[u32],
        offset: usize,
        reads: Vec<(Reg, Value)>,
        writes: Vec<(Reg, Value)>,
    ) -> Inst {
        let mut all = words.to_vec();
        all.push(S_ENDPGM);
        let code: Vec<u8> = all.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut machine = crate::gfx10::decode(&code).expect("decode")[0].clone();
        machine.offset = offset;
        Inst {
            fields: machine.fields(false),
            machine,
            reads,
            writes,
        }
    }
    let exec = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let s12 = Reg::S(12);
    let s13 = Reg::S(13);
    let program = Program {
        wave64: false,
        vgprs: 256,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: vec![Phi {
                reg: s12,
                value: Value(10),
                args: vec![Value(30)],
            }],
            insts: vec![
                decoded(
                    &[S_WQM_B64_EXEC_EXEC],
                    0,
                    vec![(exec, Value(20))],
                    vec![(exec, Value(30)), (exec_hi, Value(31))],
                ),
                decoded(
                    &[S_MOV_B64_EXEC_S12],
                    4,
                    vec![(s12, Value(10)), (s13, Value(23))],
                    vec![(exec, Value(21)), (exec_hi, Value(22))],
                ),
                decoded(
                    &[0x7E0A_02F2], // v_mov_b32 v5, 1.0
                    8,
                    vec![(exec, Value(21)), (Reg::V(5), Value(25))],
                    vec![(Reg::V(5), Value(24))],
                ),
                decoded(
                    &[V_MOV_DPP_V2_V0, dpp16_ext(0x055, 0xF, 0xF, false, true, 5)],
                    12,
                    vec![
                        (exec, Value(21)),
                        (Reg::V(5), Value(24)),
                        (Reg::V(2), Value(27)),
                    ],
                    vec![(Reg::V(2), Value(26))],
                ),
            ],
            exit: Exit::Branch {
                taken: 0,
                not_taken: 0,
            },
        }],
        inputs: vec![(exec, Value(20)), (s12, Value(11))],
    };
    let wqm = crate::spirv::wqm::WqmState {
        all_active: HashSet::from([Value(20)]),
        ..Default::default()
    };
    let defined = HashSet::new();
    assert_eq!(
        crate::spirv::helper_lane::fragment_dpp_helper_refusal(&program, &wqm, true, &defined),
        Some(12)
    );
    assert_eq!(
        crate::spirv::helper_lane::fragment_dpp_helper_refusal(&program, &wqm, false, &defined),
        None
    );
}

#[test]
fn a_fragment_quad_only_module_declares_no_shuffle_capability() {
    // Capability 65 (GroupNonUniformShuffle) gates on a DPP that emits a
    // shuffle: the fragment quad_perm-only module declares only the quad
    // capability path (draw 2 of `gfxstage --dpp-pixel` needs no SHUFFLE).
    let fragment = emit_fragment(&[
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ])
    .expect("quad fragment");
    assert!(!fragment.uses_subgroup_shuffle);
    let caps = |words: &[u32]| {
        words
            .windows(2)
            .filter(|w| w[0] & 0xFFFF == 17)
            .map(|w| w[1])
            .collect::<Vec<u32>>()
    };
    assert!(!caps(&fragment.words).contains(&65));
    // The same quad_perm in the vertex stage emits a shuffle and declares it.
    let program = build(
        &[
            0x7E04_02FAu32,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 0),
            S_ENDPGM,
        ],
        false,
    );
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let vertex =
        emit_stage(&program, &io, RootMode::Legacy(0), StageConfig::Vertex).expect("quad vertex");
    assert!(vertex.uses_subgroup_shuffle);
    assert!(caps(&vertex.words).contains(&65));
}

#[test]
fn a_pixel_quad_perm_of_an_s_load_result_with_a_bad_soffset_is_refused() {
    // An `s_load` result is exact only when its base and soffset operands
    // are: here the soffset is a `v_readfirstlane` result (a cross-lane
    // broadcast), so the loaded value copied under the widened EXEC refuses.
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    const V_READFIRSTLANE_S0_V5: u32 = 0x7E00_0505; // v_readfirstlane_b32 s0, v5
    let words = [
        V_MOV_V5_ONE,
        V_READFIRSTLANE_S0_V5,
        0xF400_0042, // s_load_dword s1, s[4:5], s0 (word 0)
        0x0000_0000,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E04_0201, // v_mov_b32 v2, s1
        S_AND_B64_EXEC_EXEC_S12,
        0x7E06_02FA, // v_mov_b32_dpp v3, v2
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
    // The buffer form (`s_buffer_load_dword s8, s[0:3], s0`) is the same.
    let words = [
        V_MOV_V5_ONE,
        V_READFIRSTLANE_S0_V5,
        0xF420_0200, // s_buffer_load_dword s8, s[0:3], s0 offset:8 (word 0)
        0x0000_0000,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E04_0208, // v_mov_b32 v2, s8
        S_AND_B64_EXEC_EXEC_S12,
        0x7E06_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&words)), "dpp helper lane");
}

#[test]
fn a_pixel_quad_perm_of_m0_refuses_readlane_and_lifts_quad_safe_wqm_readfirstlane() {
    // M0 is ignored only where it is a selector (`v_interp_*`): when M0 holds
    // a cross-lane `v_readlane_b32` result (or untrusted scalar), reading it
    // under the widened EXEC stays refused, whereas a `QuadSafeWqm`
    // `v_readfirstlane_b32` of a uniform constant lifts.
    const V_MOV_V5_ONE: u32 = 0x7E0A_02F2; // v_mov_b32 v5, 1.0
    const V_READFIRSTLANE_S0_V5: u32 = 0x7E00_0505; // v_readfirstlane_b32 s0, v5
    const S_MOV_M0_S0: u32 = 0xBEFC_0300; // s_mov_b32 m0, s0
    let readlane_words = [
        V_MOV_V5_ONE,
        0xD760_0000, // v_readlane_b32 s0, v5, 0
        (128 << 9) | (256 + 5),
        S_MOV_M0_S0,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E04_027C, // v_mov_b32 v2, m0
        S_AND_B64_EXEC_EXEC_S12,
        0x7E06_02FA, // v_mov_b32_dpp v3, v2
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&readlane_words)), "dpp helper lane");

    let readfirstlane_words = [
        V_MOV_V5_ONE,
        V_READFIRSTLANE_S0_V5,
        S_MOV_M0_S0,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E04_027C, // v_mov_b32 v2, m0
        S_AND_B64_EXEC_EXEC_S12,
        0x7E06_02FA, // v_mov_b32_dpp v3, v2
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    emit_fragment(&readfirstlane_words)
        .expect("QuadSafeWqm v_readfirstlane_b32 of uniform constant into M0 lifts");
}

#[test]
fn a_block0_phi_value_includes_the_preheader_entry_in_exactness() {
    // The exactness side of finding 4: a block-0 phi is exact only if its
    // synthetic-preheader entry input is exact too. The phi's real argument
    // is a constant written under the widened EXEC (exact), but the entry
    // input for `v5` is an undefined program input, so with the preheader
    // the phi — and the quad read of it — refuses; without, it translates.
    use crate::ir::{Block, Exit, Phi};
    fn decoded(
        words: &[u32],
        offset: usize,
        reads: Vec<(Reg, Value)>,
        writes: Vec<(Reg, Value)>,
    ) -> Inst {
        let mut all = words.to_vec();
        all.push(S_ENDPGM);
        let code: Vec<u8> = all.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut machine = crate::gfx10::decode(&code).expect("decode")[0].clone();
        machine.offset = offset;
        Inst {
            fields: machine.fields(false),
            machine,
            reads,
            writes,
        }
    }
    let exec = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let program = Program {
        wave64: false,
        vgprs: 256,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: vec![Phi {
                reg: Reg::V(5),
                value: Value(10),
                args: vec![Value(24)],
            }],
            insts: vec![
                decoded(
                    &[S_WQM_B64_EXEC_EXEC],
                    0,
                    vec![(exec, Value(20))],
                    vec![(exec, Value(30)), (exec_hi, Value(31))],
                ),
                decoded(
                    &[0x7E0C_02F2], // v_mov_b32 v6, 1.0
                    4,
                    vec![(exec, Value(30)), (Reg::V(6), Value(25))],
                    vec![(Reg::V(6), Value(24))],
                ),
                decoded(
                    &[V_MOV_DPP_V2_V0, dpp16_ext(0x055, 0xF, 0xF, false, true, 5)],
                    8,
                    vec![
                        (exec, Value(30)),
                        (Reg::V(5), Value(10)),
                        (Reg::V(2), Value(27)),
                    ],
                    vec![(Reg::V(2), Value(26))],
                ),
            ],
            exit: Exit::Branch {
                taken: 0,
                not_taken: 0,
            },
        }],
        inputs: vec![(exec, Value(20)), (Reg::V(5), Value(40))],
    };
    let wqm = crate::spirv::wqm::WqmState {
        all_active: HashSet::from([Value(20)]),
        ..Default::default()
    };
    let defined = HashSet::new();
    assert_eq!(
        crate::spirv::helper_lane::fragment_dpp_helper_refusal(&program, &wqm, true, &defined),
        Some(8)
    );
    assert_eq!(
        crate::spirv::helper_lane::fragment_dpp_helper_refusal(&program, &wqm, false, &defined),
        None
    );
}

#[test]
fn a_pixel_quad_perm_of_a_p2_result_under_entry_exec_is_refused() {
    // The interpolant leaf needs a widened EXEC too: under the restored
    // entry EXEC the console helper skips the interp pair and keeps its old
    // register, while the translation's helper (entry EXEC modelled true)
    // executes it and receives the interpolant.
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        S_AND_B64_EXEC_EXEC_S12,
        0xC808_0000, // v_interp_p1ll_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let mut inputs = Vec::new();
    for reg in [0u8, 1] {
        let val = program
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::V(reg))
            .map(|(_, v)| *v)
            .expect("barycentric input");
        inputs.push((
            val,
            Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index: reg,
            },
        ));
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    assert_eq!(
        refusal(emit_fragment_root(&program, &io, &root, &[])),
        "dpp helper lane"
    );
}

#[test]
fn a_pixel_quad_perm_of_a_flat_interp_mov_result_is_accepted() {
    // `v_interp_mov_f32` is named in the rule beside `v_interp_p2_f32`: a
    // flat attribute is per-primitive, identical for the quad's lanes.
    let words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC816_0F02, // v_interp_mov_f32 v5, p0, attr3.w
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    emit_fragment(&words).expect("a flat interpolant is exact");
}

#[test]
fn slice4_if_else_diamond_carry_half_mem_quad_and_inputs_prove_and_refuse() {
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
    const fn s_cbranch_execz(rel_dwords: i32) -> u32 {
        0xBF88_0000 | ((rel_dwords as u32) & 0xFFFF)
    }
    const fn s_branch(rel_dwords: i32) -> u32 {
        0xBF82_0000 | ((rel_dwords as u32) & 0xFFFF)
    }
    let eval_frag_exp =
        |module: &SpirvModule, push: &[u32], mem: &mut std::collections::BTreeMap<u64, u32>| {
            for exclude in [false, true] {
                let mut m = mem.clone();
                let out0 = eval_spirv_stage_wave_with(
                    &module.words,
                    push,
                    4,
                    &mut m,
                    &[],
                    FragmentSimConfig {
                        helper_mask: 0b1110,
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                assert_eq!(out0[&(30, 0)][0], out0[&(30, 0)][1], "exclude={exclude}");
            }
        };

    // 1a. Expansion #1: complementary `if/else` diamond inside WQM over OpUndef (`s_cbranch_execz`-skipped!)
    //     + narrowed faithful mask write preserving faithful `old_dst`.
    let diamond_cfg = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC800_0000,        // v_interp_p1_f32 v0, v0, attr0.x
        0xC801_0001,        // v_interp_p2_f32 v0, v1, attr0.x
        vopc(0x04, 255, 0), // v_cmp_gt_f32 vcc, 13.0, v0 (true on lanes 0,2; false on 1,3)
        13.0f32.to_bits(),
        sop1(0x24, 14, 106), // s_and_saveexec_b64 s[14:15], vcc (M1)
        s_cbranch_execz(3),
        vop1(0x01, 5, 255), // v5 = 66.0 on M1 over OpUndef
        66.0f32.to_bits(),
        s_branch(0),
        sop2(0x15, 126, 14, 126), // s_andn2_b64 exec, s[14:15], exec (M2)
        s_cbranch_execz(2),
        vop1(0x01, 5, 255), // v5 = 55.0 on M2 (promotes v5 to FULL!)
        55.0f32.to_bits(),
        sop1(0x04, 126, 14), // s_mov_b64 exec, s[14:15] (WqmWide)
        // Also overwrite v5 under narrowed faithful mask M2 preserving `FULL`!
        sop1(0x24, 14, 106),      // M1
        sop2(0x13, 126, 14, 126), // s_xor_b64 exec, s[14:15], exec (M2)
        vop1(0x01, 5, 255),
        77.0f32.to_bits(),
        S_MOV_B64_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5), // reads helper lane 1 = 77.0!
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let build_bary_io = |p: &Program| -> Io {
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
    let p_diamond = build(&diamond_cfg, false);
    let m_diamond = emit_fragment_root(&p_diamond, &build_bary_io(&p_diamond), &root0, &[])
        .expect("diamond cfg + narrowed faithful write");
    let lane_attrs = [
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    let mut imgs = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_diamond.words,
            &[],
            &mut mem,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![77.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }

    // 1b. Positive `s_not_b64` mask inversion into `v_cndmask_b32`, and mandatory refusal when
    //     feeding `s_not_b64`'s unlaunched-all-ones `SCC` into `s_cselect_b64` (plus incomplete diamond):
    let s_not_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 242),
        vop1(0x01, 5, 244),
        S_AND_B64_EXEC_EXEC_S12,
        0xBE8E_087E, // s_not_b64 s[14:15], exec
        S_WQM_B64_EXEC_EXEC,
        0xD501_0006, // v_cndmask_b32 v6, v4, v5, s[14:15]
        (256 + 4) | ((256 + 5) << 9) | (14 << 18),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_ENDPGM,
    ];
    emit_fragment(&s_not_ok).expect("s_not_b64 mask feeding v_cndmask_b32 -> quad_perm lifts");

    let s_not_ref = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 242),
        vop1(0x01, 5, 244),
        S_AND_B64_EXEC_EXEC_S12,
        0xBE8E_087E, // s_not_b64 s[14:15], exec (SCC unreliable on wave32/unlaunched)
        sop2(0x0B, 16, 128, 193), // s_cselect_b64 s[16:17], 0, -1 (reads unfaithful SCC!)
        S_WQM_B64_EXEC_EXEC,
        0xD501_0006, // v_cndmask_b32 v6, v4, v5, s[16:17]
        (256 + 4) | ((256 + 5) << 9) | (16 << 18),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&s_not_ref)), "dpp helper lane");

    let incomplete_diamond = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vopc(0xD2, 128, 0),       // dummy compare
        sop1(0x24, 14, 106),      // M1
        vop1(0x01, 5, 242),       // writes v5 over OpUndef ONLY in then!
        sop2(0x15, 126, 14, 126), // M2
        vop1(0x01, 6, 244),       // writes v6 (WRONG reg, v5 untouched!)
        sop1(0x04, 126, 14),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(emit_fragment(&incomplete_diamond)),
        "dpp helper lane"
    );

    let carry_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 255),
        0x8000_0001,
        0xD70F_6A05, // v_add_co_u32 v5, vcc, v4, v4 (wraps + sets carry out in vcc!)
        (256 + 4) | ((256 + 4) << 9),
        vop2(0x28, 6, 138, 4), // v_add_co_ci_u32 v6, vcc, 10, v4, vcc (-> 10 + 0x8000_0001 + 1)
        0xD710_6A07,           // v_sub_co_u32 v7, vcc, 20, v4
        148 | ((256 + 4) << 9),
        vop2(0x29, 8, 256 + 6, 7), // v_sub_co_ci_u32 v8, vcc, v6, v7, vcc
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_MOV_B64_EXEC_S12,
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let m_carry = emit_fragment(&carry_ok).expect("carry ops faithful");
    eval_frag_exp(&m_carry, &[], &mut std::collections::BTreeMap::new());

    let bcnt_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        sop1(0x10, 14, 126), // s_bcnt1_i32_b64 s14, exec
        vop1(0x01, 5, 14),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let ff1_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        sop1(0x14, 14, 126), // s_ff1_i32_b64 s14, exec
        vop1(0x01, 5, 14),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let flbit_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        sop1(0x16, 14, 126), // s_flbit_i32_b64 s14, exec
        vop1(0x01, 5, 14),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    for (name, w) in [("bcnt1", bcnt_bad), ("ff1", ff1_bad), ("flbit", flbit_bad)] {
        assert_eq!(refusal(emit_fragment(&w)), "dpp helper lane", "{name}");
    }

    // 3. Expansion #3: single-half `v_interp_p2_f16` (HI only over `p1ll`) into
    //    `v_cvt_f32_f16 (opsel=1)` -> `quad_perm` ACCEPTED; reading unfaithful `LO` half REFUSED!
    let half_ok_words = {
        let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
        w.extend(super::half_interp::p1ll(6, 0, 0, 0, 0));
        w.extend(super::half_interp::p2h(6, 0, 0, 0, 1, 6, true));
        w.extend([
            0xD58B_0807, // v_cvt_f32_f16 v7, v6 opsel[0]=1 (reads ONLY faithful HI!)
            256 + 6,
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
            0xF800_080F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        w
    };
    let half_bad_words = {
        let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
        w.extend(super::half_interp::p1ll(6, 0, 0, 0, 0));
        w.extend(super::half_interp::p2h(6, 0, 0, 0, 1, 6, true));
        w.extend([
            vop1(0x0B, 7, 256 + 6), // v_cvt_f32_f16 v7, v6.lo (reads UNFAITHFUL LO!)
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
            S_ENDPGM,
        ]);
        w
    };
    let p_half_ok = build(&half_ok_words, false);
    let io_half = build_bary_io(&p_half_ok);
    let m_half = emit_fragment_root_with(
        &p_half_ok,
        &io_half,
        &root0,
        &[],
        &ParamWidths::with_half_rows([0]),
    )
    .expect("single-half HI into v_cvt_f32_f16(HI) is faithful");
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_half.words,
            &[],
            &mut mem,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![13.5f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
    let p_half_bad = build(&half_bad_words, false);
    assert_eq!(
        refusal(emit_fragment_root_with(
            &p_half_bad,
            &build_bary_io(&p_half_bad),
            &root0,
            &[],
            &ParamWidths::with_half_rows([0]),
        )),
        "dpp helper lane"
    );

    // 4. Expansion #4: read-only `global_load` (no writes) + faithful `scratch_store/load` ACCEPTED;
    //    `global_load` with `global_store` anywhere in shader REFUSED; unfaithful `scratch_store` REFUSED!
    let ro_global = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 128), // offset 0
        0xDC30_8000,        // global_load_dword v5, v4, s[0:1]
        0x0500_0004,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let rw_global = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 128),
        0xDC30_8000, // global_load_dword v5, v4, s[0:1]
        0x0500_0004,
        S_AND_B64_EXEC_EXEC_S12,
        vop1(0x01, 6, 132), // offset 4
        0xDC70_8000, // global_store_dword v6, v5, s[0:1] (writes present -> global_load unfaithful!)
        0x0000_0506,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let root2 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(2)], false)
        .expect("root2");
    let bind2 = [
        (
            0u8,
            crate::spirv::SgprBinding::Constant { field: 0, dword: 0 },
        ),
        (
            1u8,
            crate::spirv::SgprBinding::Constant { field: 0, dword: 1 },
        ),
    ];
    let m_glob = emit_fragment_root(&build(&ro_global, false), &no_io(), &root2, &bind2)
        .expect("read-only global_load is faithful");
    let mem = std::collections::BTreeMap::from([(0x1000u64, 0xCAFE_BABEu32)]);
    for exclude in [false, true] {
        let mut m = mem.clone();
        let out = eval_spirv_stage_wave_with(
            &m_glob.words,
            &[0x1000, 0],
            4,
            &mut m,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(out[&(30, 0)], vec![0xCAFE_BABEu32; 4], "exclude={exclude}");
    }
    assert_eq!(
        refusal(emit_fragment_root(
            &build(&rw_global, false),
            &no_io(),
            &root2,
            &bind2
        )),
        "dpp helper lane"
    );

    let scratch_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        sop1(0x03, 10, 128), // s_mov_b32 s10, 0
        vop1(0x01, 5, 242),  // data = 1.0
        0xDC70_4000,         // scratch_store_dword off, v5, s10
        (10 << 16) | (5 << 8),
        0xDC30_4000, // scratch_load_dword v6, off, s10
        (6 << 24) | (10 << 16),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_MOV_B64_EXEC_S12,
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let scratch_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        sop1(0x03, 10, 128), // s_mov_b32 s10, 0
        0xDC30_4000,         // scratch_load_dword v6, off, s10
        (6 << 24) | (10 << 16),
        S_AND_B64_EXEC_EXEC_S12,
        0xDC70_4000, // scratch_store_dword off, v7(OpUndef!), s10 -> unfaithful scratch!
        (10 << 16) | (7 << 8),
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_ENDPGM,
    ];
    let m_scratch = emit_fragment(&scratch_ok).expect("faithful scratch load/store");
    for exclude in [false, true] {
        let mut m = mem.clone();
        let out = eval_spirv_stage_wave_images_with(
            &m_scratch.words,
            &[],
            &mut m,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![1.0f32.to_bits(); 4],
            "scratch exclude={exclude}"
        );
    }
    assert_eq!(refusal(emit_fragment(&scratch_bad)), "dpp helper lane");

    // 4b. Read-only typed d16 loads (`buffer_load_format_d16_{x,hi_x,xyz}` & `tbuffer_load_format_d16_x`):
    //     preserve kept half's faithfulness from `old_dst`; unfaithful kept half refuses!
    let root4 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(4)], false)
        .expect("root4");
    let bind4: Vec<(u8, crate::spirv::SgprBinding)> = (0..4)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let no_io = || Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let d16_buf_op = |op: u32, vdata: u32| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12), // offen=1, srsrc=s[0:3], soffset=NULL
            ((crate::gfx10::NULL as u32) << 24) | (vdata << 8) | 2,
        ]
    };
    let d16_tbuf_op = |op: u32, fmt: u32, vdata: u32| -> [u32; 2] {
        [
            0xE800_0000 | (fmt << 19) | ((op & 7) << 16) | (1 << 12),
            ((crate::gfx10::NULL as u32) << 24) | ((op >> 3 & 1) << 21) | (vdata << 8) | 2,
        ]
    };
    // Kept half unfaithful (never written, or written by v_mbcnt) -> consumer of kept half MUST refuse!
    let mut buf_d16_cases = [
        ("d16_x_kept_hi_bad", d16_buf_op(0x80, 4), true), // LO written, HI kept (unfaithful)
        ("d16_hi_x_kept_lo_bad", d16_buf_op(0x26, 4), false), // HI written, LO kept (unfaithful)
        ("tbuf_d16_x_kept_hi_bad", d16_tbuf_op(8, 13, 4), true), // LO written, HI kept (unfaithful)
    ];
    for (name, load_w, read_hi) in buf_d16_cases.iter_mut() {
        let mut w = vec![
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            vop1(0x01, 2, 128), // v2 = 0 (faithful offset)
        ];
        w.extend_from_slice(load_w);
        w.extend([
            if *read_hi { 0xD58B_0807 } else { 0xD58B_0007 }, // v_cvt_f32_f16 v7, v4.{hi,lo}
            256 + 4,
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
            S_ENDPGM,
        ]);
        assert_eq!(
            refusal(emit_fragment_root(
                &build(&w, false),
                &no_io(),
                &root4,
                &bind4
            )),
            "dpp helper lane",
            "{name}"
        );
    }
    // Reading ONLY the written half over unfaithful old_dst IS accepted!
    for (name, load_w, read_hi) in [
        ("d16_x_written_lo_ok", d16_buf_op(0x80, 4), false),
        ("d16_hi_x_written_hi_ok", d16_buf_op(0x26, 4), true),
        ("tbuf_d16_x_written_lo_ok", d16_tbuf_op(8, 13, 4), false),
    ] {
        let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 2, 128)];
        w.extend_from_slice(&load_w);
        w.extend([
            if read_hi { 0xD58B_0807 } else { 0xD58B_0007 },
            256 + 4,
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
            S_ENDPGM,
        ]);
        emit_fragment_root(&build(&w, false), &no_io(), &root4, &bind4)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
    // `buffer_load_format_d16_xyz v[4:5]` over unfaithful v5:
    // - `v4` (FULL) and `v5.lo` (LO) accept,
    // - `v5.hi` (unfaithful kept HI) refuses!
    let mut d16_xyz_bad = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 2, 128)];
    d16_xyz_bad.extend_from_slice(&d16_buf_op(0x82, 4));
    d16_xyz_bad.extend([
        0xD58B_0807, // v_cvt_f32_f16 v7, v5.hi (UNFAITHFUL kept HI!)
        256 + 5,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
        S_ENDPGM,
    ]);
    assert_eq!(
        refusal(emit_fragment_root(
            &build(&d16_xyz_bad, false),
            &no_io(),
            &root4,
            &bind4
        )),
        "dpp helper lane"
    );
    let mut d16_xyz_ok = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 2, 128)];
    d16_xyz_ok.extend_from_slice(&d16_buf_op(0x82, 4));
    d16_xyz_ok.extend([
        0xD58B_0007, // v_cvt_f32_f16 v7, v5.lo (written LO!)
        256 + 5,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 4), // v4 = FULL!
        S_ENDPGM,
    ]);
    emit_fragment_root(&build(&d16_xyz_ok, false), &no_io(), &root4, &bind4)
        .expect("d16_xyz v4 (FULL) & v5.lo (LO) accepted");

    // 4c. Relative VGPR move `v_movrels_b32`: must check ALL expanded indexed source
    //     VGPRs (`src..vgprs`), VGPR0 fallback, and `M0` — even when encoded base `src` is faithful!
    let build_vgprs = |words: &[u32], vgprs: u16| -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, vgprs).expect("decode movrel")
    };
    let movrel_bad_indexed = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 242), // v0 = 1.0 (faithful VGPR0 fallback)
        vop1(0x01, 1, 242), // v1 = 1.0
        vop1(0x01, 2, 244), // v2 = 2.0 (faithful encoded base!)
        vop1(0x01, 3, 242), // v3 = 1.0
        0xD765_0004,        // v_mbcnt_lo_u32_b32 v4, -1, 0 (UNFAITHFUL indexed v4!)
        0x0001_00C1,
        vop1(0x01, 5, 242),   // v5 = 1.0
        sop1(0x03, 124, 130), // s_mov_b32 m0, 2 (indexes v[2 + 2] = v4)
        vop1(67, 5, 256 + 2), // v_movrels_b32 v5, v2
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(emit_fragment_root(
            &build_vgprs(&movrel_bad_indexed, 6),
            &no_io(),
            &root0,
            &[]
        )),
        "dpp helper lane"
    );

    let movrel_ok_all = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 242),   // v0 = 1.0
        vop1(0x01, 1, 242),   // v1 = 1.0
        vop1(0x01, 2, 244),   // v2 = 2.0
        vop1(0x01, 3, 242),   // v3 = 1.0
        vop1(0x01, 4, 246),   // v4 = 4.0
        vop1(0x01, 5, 242),   // v5 = 1.0
        sop1(0x03, 124, 130), // s_mov_b32 m0, 2 -> reads v4 (4.0)
        vop1(67, 5, 256 + 2), // v_movrels_b32 v5, v2
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let p_movrel = build_vgprs(&movrel_ok_all, 6);
    assert_eq!(
        refusal(emit_fragment_root(&p_movrel, &no_io(), &root0, &[])),
        "movrel in fragment"
    );
    let plan_movrel = crate::cfg::plan(&p_movrel).expect("plan movrel");
    let wqm_movrel =
        crate::spirv::wqm::analyze_wqm(&p_movrel, Stage::Fragment, plan_movrel.entry_preheader)
            .expect("wqm movrel");
    let hex_movrel = crate::spirv::helper_lane::helper_exact_data_values(
        &p_movrel,
        &wqm_movrel,
        plan_movrel.entry_preheader,
        &std::collections::HashSet::new(),
    );
    let v5_after_movrel = p_movrel
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "v_movrels_b32")
        .and_then(|i| i.write(Reg::V(5)))
        .expect("v_movrels_b32 dst");
    assert!(
        hex_movrel.contains(&v5_after_movrel),
        "faithful movrels window certifies dst in helper_faithful"
    );

    // 5. Expansion #5: `row_xmask:0..=3`, quad-local DPP8 (quad-distinct), and
    //    quad-mode `ds_swizzle_b32` emit `QuadBroadcast` (ZERO `Shuffle`!), produce
    //    faithful outputs; `row_xmask:4` and cross-quad DPP8 refuse!
    let xmask_and_dpp8_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC800_0000,
        0xC801_0001, // v0 = attr0.x
        // row_xmask:1 fi:1:
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x161, 0xF, 0xF, false, true, 0),
        // quad-distinct DPP8 [1,0,3,2,7,6,5,4] fi:1 chained from v2:
        vop1(0x01, 3, 0xEA),
        2 | (0o4567_2301u32 << 8),
        // quad-mode ds_swizzle_b32 offset:0x8055 chained from v3:
        0xD8D4_8055,
        (4 << 24) | 3,
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 4),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let p_q5 = build(&xmask_and_dpp8_ok, false);
    let m_q5 = emit_fragment_root(&p_q5, &build_bary_io(&p_q5), &root0, &[])
        .expect("row_xmask + dpp8 + ds_swizzle quad-local chain");
    assert!(
        !m_q5.uses_subgroup_shuffle,
        "must use QuadBroadcast, not Shuffle"
    );
    assert!(
        !m_q5.uses_subgroup_ballot,
        "quad-local ops need zero Ballot"
    );
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_q5.words,
            &[],
            &mut m,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // Trace: v0=[12.5,13.5,12.5,13.5] -> xmask:1 v2=[13.5,12.5,13.5,12.5]
        // -> DPP8[1,0,3,2] v3=[12.5,13.5,12.5,13.5] -> swizzle[1,1,1,1] v4=[13.5;4]
        assert_eq!(
            out[&(30, 0)],
            vec![13.5f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }

    let xmask4_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x164, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let dpp8_cross_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        S_AND_B64_EXEC_EXEC_S12,
        vop1(0x01, 2, 0xEA),
        5 | (0o6543_2104u32 << 8),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&xmask4_bad)), "dpp helper lane");
    assert_eq!(refusal(emit_fragment(&dpp8_cross_bad)), "dpp helper lane");

    // 6. Expansion #6: opt-in `BaryCoordKHR` (`with_raw_barycentrics(true)`) accepted;
    //    undeclared VGPR input stays strictly unseeded & refused!
    let optin_bary = [
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 0),
        0xF800_080F,
        0x0202_0202,
        S_ENDPGM,
    ];
    let p_bary = build(&optin_bary, false);
    let widths_raw = ParamWidths::default().with_raw_barycentrics(true);
    let m_bary = emit_fragment_root_with_options(
        &p_bary,
        &build_bary_io(&p_bary),
        &root0,
        &[],
        &widths_raw,
        EmitOptions::default(),
    )
    .expect("opt-in raw BaryCoordKHR is faithful");
    let bary_lanes = [
        vec![(11, 5286, [0, 0.25f32.to_bits(), 0.25f32.to_bits(), 0])],
        vec![(11, 5286, [0, 1.65f32.to_bits(), 0.25f32.to_bits(), 0])],
        vec![(11, 5286, [0, 0.25f32.to_bits(), 1.25f32.to_bits(), 0])],
        vec![(11, 5286, [0, 1.65f32.to_bits(), 1.25f32.to_bits(), 0])],
    ];
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_bary.words,
            &[],
            &mut m,
            &bary_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![1.65f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }
    let undeclared_v7 = [
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 7),
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fragment(&undeclared_v7)), "dpp helper lane");

    // 7. Mirrored `gfxstage --dpp-pixel` Draw 4 (`slice4_ops_words`) & Draw 5 (`slice4_inputs_words`) verbatim!
    let demo_slice4_ops_words: Vec<u32> = {
        let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
        w.extend(super::half_interp::p1ll(6, 0, 0, 0, 0));
        w.extend(super::half_interp::p1ll(18, 0, 0, 1, 0));
        w.extend(super::half_interp::p2h(6, 0, 0, 0, 1, 6, false));
        w.extend(super::half_interp::p2h(6, 0, 0, 1, 1, 18, true));
        w.extend([
            vop1(0x0B, 2, 256 + 6),
            0xD58B_0808,
            256 + 6,
            vop2(0x03, 7, 256 + 2, 8),
            vop1(0x01, 3, 255),
            10.0f32.to_bits(),
            sop1(0x24, 14, 12),
            vop1(0x01, 3, 255),
            20.0f32.to_bits(),
            vopc(0x04, 255, 3),
            15.0f32.to_bits(),
            0xBEFE_040E,
            sop1(0x04, 16, 106),
            vopc(0x04, 255, 2),
            13.0f32.to_bits(),
            sop1(0x24, 14, 106),
            vop1(0x01, 4, 255),
            66.0f32.to_bits(),
            sop2(0x15, 126, 14, 126),
            vop1(0x01, 4, 255),
            55.0f32.to_bits(),
            0xBEFE_040E,
            vop2(0x01, 5, 256 + 4, 3),
            0xD501_000C,
            (256 + 3) | ((256 + 4) << 9) | (16 << 18),
            0xD8D4_8055,
            (11 << 24) | 4,
            S_MOV_B64_EXEC_S12,
            0x7E12_02FA,
            dpp16_ext(0x161, 0xF, 0xF, false, true, 5),
            vop1(0x01, 10, 0xEA),
            7 | ((0o6745_2301u32) << 8),
            0x7E1A_02FA,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 12),
            0xF800_080F,
            (13 << 24) | (11 << 16) | (10 << 8) | 9,
            S_ENDPGM,
        ]);
        w
    };
    let p_demo4 = build(&demo_slice4_ops_words, false);
    let m_demo4 = emit_fragment_root_with(
        &p_demo4,
        &build_bary_io(&p_demo4),
        &root0,
        &[],
        &ParamWidths::with_half_rows([0]),
    )
    .expect("demo slice4_ops_words emits");
    dump_module("demo_slice4_ops", &m_demo4.words);
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo4.words,
            &[],
            &mut m,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                55.0f32.to_bits(),
                22.0f32.to_bits(),
                55.0f32.to_bits(),
                10.0f32.to_bits(),
            ],
            "demo slice4_ops exclude={exclude}"
        );
    }

    let demo_slice4_inputs_words = [
        0x7E14_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0x7E16_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 3),
        0x7E18_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 4),
        vopc(0xC2, 256 + 4, 12),
        vop1(0x01, 14, 255),
        10.0f32.to_bits(),
        vop2(0x01, 13, 128, 14),
        0x7E1E_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        vop2(0x03, 13, 256 + 13, 15),
        0x7E1C_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 0),
        0xF800_080F,
        (14 << 24) | (13 << 16) | (11 << 8) | 10,
        S_ENDPGM,
    ];
    let p_demo5 = build(&demo_slice4_inputs_words, false);
    let mut ins5 = Vec::new();
    for (reg, input) in [
        (
            0u8,
            Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index: 0,
            },
        ),
        (
            1,
            Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index: 1,
            },
        ),
        (2, Input::Position(0)),
        (3, Input::Position(2)),
        (4, Input::FrontFace),
        (6, Input::Position(3)),
    ] {
        if let Some(&(_, v)) = p_demo5.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            ins5.push((v, input));
        }
    }
    let io_demo5 = Io {
        inputs: ins5,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let m_demo5 = emit_fragment_root_with_options(
        &p_demo5,
        &io_demo5,
        &root0,
        &[],
        &widths_raw,
        EmitOptions::default(),
    )
    .expect("demo slice4_inputs_words emits");
    dump_module("demo_slice4_inputs", &m_demo5.words);
    let demo5_lanes = [
        vec![
            (
                11,
                15,
                [
                    12.5f32.to_bits(),
                    8.5f32.to_bits(),
                    0.125f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            (11, 17, [1, 0, 0, 0]),
            (11, 5286, [0, 0.25f32.to_bits(), 0.47f32.to_bits(), 0]),
        ],
        vec![
            (
                11,
                15,
                [
                    13.5f32.to_bits(),
                    8.5f32.to_bits(),
                    0.375f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            (11, 17, [1, 0, 0, 0]),
            (11, 5286, [0, 1.65f32.to_bits(), 0.47f32.to_bits(), 0]),
        ],
        vec![
            (
                11,
                15,
                [
                    12.5f32.to_bits(),
                    9.5f32.to_bits(),
                    0.125f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            (11, 17, [1, 0, 0, 0]),
            (11, 5286, [0, 0.25f32.to_bits(), 0.9f32.to_bits(), 0]),
        ],
        vec![
            (
                11,
                15,
                [
                    13.5f32.to_bits(),
                    9.5f32.to_bits(),
                    0.375f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            (11, 17, [1, 0, 0, 0]),
            (11, 5286, [0, 1.65f32.to_bits(), 0.9f32.to_bits(), 0]),
        ],
    ];
    for exclude in [false, true] {
        let mut m = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo5.words,
            &[],
            &mut m,
            &demo5_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                13.5f32.to_bits(),
                0.375f32.to_bits(),
                11.0f32.to_bits(),
                1.65f32.to_bits(),
            ],
            "demo slice4_inputs exclude={exclude}"
        );
    }
}

#[test]
fn slice5_fragment_fi0_dpp_quad_broadcast_cross_quad_soundness_and_demo_mirror() {
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let build_bary_io = |p: &Program| -> Io {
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
    let lane_attrs = [
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let caps = |words: &[u32]| {
        words
            .windows(2)
            .filter(|w| w[0] & 0xFFFF == 17)
            .map(|w| w[1])
            .collect::<Vec<u32>>()
    };

    // 1. Verbatim mirror of `gfxstage --dpp-pixel` Draw 6 (`fi0_wqm_words`):
    //    quad_perm (bc=0), row_xmask:1 (bc=1 over OpUndef), quad-local DPP8 (`0xE9`),
    //    and narrowed WQM (`px == 12`) fallback via OpGroupNonUniformQuadBroadcast!
    let demo_fi0_wqm_words = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        vop1(0x07, 4, 256 + 2),
        vop1(0x01, 3, 255),
        100.0f32.to_bits(),
        vop1(0x01, 7, 255),
        9.0f32.to_bits(),
        vop1(0x01, 9, 255),
        9.0f32.to_bits(),
        vop1(0x01, 10, 255),
        77.0f32.to_bits(),
        0x7E0E_02FA, // v_mov_b32_dpp v7, v2
        dpp16_ext(0x055, 0xF, 0xF, false, false, 2),
        vop2(0x03, 8, 0xFA, 3),
        dpp16_ext(0x161, 0xF, 0xF, true, false, 2),
        vop1(0x01, 9, 0xE9), // fi=0 DPP8 [1,0,3,2,7,6,5,4]
        2 | (0o6745_2301u32 << 8),
        vopc(0xC2, 128 + 12, 4), // v_cmp_eq_u32 vcc, 12, v4
        sop1(0x24, 14, 106),     // s_and_saveexec_b64 s[14:15], vcc -> narrowed WQM {0, 2}
        0x7E14_02FA,             // v_mov_b32_dpp v10, v2 quad_perm:[1,1,1,1] fi:0 bc:0
        dpp16_ext(0x055, 0xF, 0xF, false, false, 2),
        S_MOV_B64_EXEC_S12,
        0xF800_080F,
        (10 << 24) | (9 << 16) | (8 << 8) | 7,
        S_ENDPGM,
    ];
    let p_demo6 = build(&demo_fi0_wqm_words, false);
    let m_demo6 = emit_fragment_root(&p_demo6, &build_bary_io(&p_demo6), &root0, &[])
        .expect("demo fi0_wqm_words emits");
    dump_module("demo_fi0_wqm", &m_demo6.words);
    assert!(
        !m_demo6.uses_subgroup_ballot,
        "zero Ballot for quad-local fi=0"
    );
    assert!(
        !m_demo6.uses_subgroup_shuffle,
        "zero Shuffle for quad-local fi=0"
    );
    assert_eq!(
        m_demo6.required_subgroup_size, None,
        "no required_subgroup_size"
    );
    assert!(
        caps(&m_demo6.words).contains(&68),
        "GroupNonUniformQuad declared"
    );
    assert!(
        !caps(&m_demo6.words).contains(&64),
        "no GroupNonUniformBallot cap"
    );
    assert!(
        !caps(&m_demo6.words).contains(&65),
        "no GroupNonUniformShuffle cap"
    );
    assert!(
        !opcodes(&m_demo6.words).contains(&341),
        "zero OpGroupNonUniformBallot"
    );
    assert!(
        !opcodes(&m_demo6.words).contains(&345),
        "zero OpGroupNonUniformShuffle"
    );
    let mut imgs = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo6.words,
            &[],
            &mut mem,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                13.5f32.to_bits(),
                113.5f32.to_bits(),
                13.5f32.to_bits(),
                77.0f32.to_bits(),
            ],
            "demo fi0_wqm exclude={exclude}"
        );
    }

    // 2. `helper_faithful` propagation through quad-local `fi = 0` DPP:
    //    (a) `WqmWide` `bc = 1` over OpUndef -> feeds `fi = 1` DPP & masked implicit sample!
    //    (b) `WqmWide` `bc = 0` with faithful `old_dst` -> feeds `fi = 1` DPP!
    //    (c) Narrowed `wqm(E) & P` `bc = 0` and `bc = 1` with faithful `old_dst` -> feeds `fi = 1` DPP!
    //    (d) `WqmWide` `bc = 0` with OpUndef `old_dst` does NOT propagate -> downstream `fi = 1` refuses!
    //    (e) Narrowed `wqm(E) & P` `bc = 1` with OpUndef `old_dst` does NOT propagate -> downstream refuses!
    let prop_wqm_bc1 = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001, // v2 = attr0.x
        0x7E0A_02FA, // v5 = quad_perm:[1,1,1,1] fi:0 bc:1 of v2 (v5 was OpUndef!)
        dpp16_ext(0x055, 0xF, 0xF, true, false, 2),
        S_AND_B64_EXEC_EXEC_S12,
        0x7E0E_02FA, // v7 = quad_perm:[3,2,1,0] fi:1 of v5 (consumes propagated faithful v5!)
        dpp16_ext(0x01B, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0707_0707,
        S_ENDPGM,
    ];
    let p_bc1 = build(&prop_wqm_bc1, false);
    let m_bc1 = emit_fragment_root(&p_bc1, &build_bary_io(&p_bc1), &root0, &[])
        .expect("WqmWide fi=0 bc=1 propagates helper_faithful");
    assert_eq!(m_bc1.required_subgroup_size, None);
    assert!(!m_bc1.uses_subgroup_ballot && !m_bc1.uses_subgroup_shuffle);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_bc1.words,
            &[],
            &mut mem,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![13.5f32.to_bits(); 4],
            "bc1 prop exclude={exclude}"
        );
    }

    let prop_wqm_bc0_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,        // v2 = attr0.x
        vop1(0x01, 5, 242), // v5 = 1.0 (faithful old_dst)
        0x7E0A_02FA,        // v5 = row_xmask:1 fi:0 bc:0 of v2
        dpp16_ext(0x161, 0xF, 0xF, false, false, 2),
        S_AND_B64_EXEC_EXEC_S12,
        0x7E0E_02FA, // v7 = quad_perm:[1,1,1,1] fi:1 of v5
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0707_0707,
        S_ENDPGM,
    ];
    let p_bc0_ok = build(&prop_wqm_bc0_ok, false);
    let m_bc0_ok = emit_fragment_root(&p_bc0_ok, &build_bary_io(&p_bc0_ok), &root0, &[])
        .expect("WqmWide fi=0 bc=0 with faithful old_dst propagates");
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_bc0_ok.words,
            &[],
            &mut mem,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        // Lane 1 has row_xmask:1 -> lane 0 (12.5)!
        assert_eq!(
            out[&(30, 0)],
            vec![12.5f32.to_bits(); 4],
            "bc0 ok exclude={exclude}"
        );
    }

    let prop_narrow_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001, // v2 = attr0.x
        vop1(0x07, 4, 256 + 2),
        vop1(0x01, 5, 255),
        50.0f32.to_bits(),
        vopc(0xC2, 128 + 12, 4), // vcc = (px == 12), true on 0,2; false on helper 1,3
        sop1(0x24, 14, 106),     // narrowed WQM {0, 2}
        0x7E0A_02FA,             // v5 = quad_perm:[0,0,0,0] fi:0 bc:0 of v2 -> helper 1 keeps 50.0!
        dpp16_ext(0x000, 0xF, 0xF, false, false, 2),
        S_MOV_B64_EXEC_S12,
        0x7E0E_02FA, // v7 = quad_perm:[1,1,1,1] fi:1 of v5 -> reads helper 1 = 50.0
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        0xF800_080F,
        0x0707_0707,
        S_ENDPGM,
    ];
    let p_narrow_ok = build(&prop_narrow_ok, false);
    let m_narrow_ok = emit_fragment_root(&p_narrow_ok, &build_bary_io(&p_narrow_ok), &root0, &[])
        .expect("narrowed WQM fi=0 bc=0 with faithful old_dst propagates");
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_narrow_ok.words,
            &[],
            &mut mem,
            &lane_attrs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![50.0f32.to_bits(); 4],
            "narrow ok exclude={exclude}"
        );
    }

    let prop_wqm_bc0_undef = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,
        0x7E0A_02FA, // v5 = OpUndef -> fi=0 bc=0 does NOT propagate helper_faithful!
        dpp16_ext(0x055, 0xF, 0xF, false, false, 2),
        S_AND_B64_EXEC_EXEC_S12,
        0x7E0E_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let p_bc0_undef = build(&prop_wqm_bc0_undef, false);
    assert_eq!(
        refusal(emit_fragment_root(
            &p_bc0_undef,
            &build_bary_io(&p_bc0_undef),
            &root0,
            &[]
        )),
        "dpp helper lane"
    );

    let prop_narrow_bc1_undef = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,
        vop1(0x07, 4, 256 + 2),
        vopc(0xD2, 128 + 12, 4), // v_cmpx_eq_u32 12, v4 -> narrowed WQM {0, 2}
        0x7E0A_02FA, // v5 = OpUndef on inactive lanes -> does NOT propagate helper_faithful!
        dpp16_ext(0x055, 0xF, 0xF, true, false, 2),
        S_AND_B64_EXEC_EXEC_S12,
        0x7E0E_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_ENDPGM,
    ];
    let p_narrow_undef = build(&prop_narrow_bc1_undef, false);
    assert_eq!(
        refusal(emit_fragment_root(
            &p_narrow_undef,
            &build_bary_io(&p_narrow_undef),
            &root0,
            &[]
        )),
        "dpp helper lane"
    );

    // 3. Quad-local `fi = 0` DPP under `HelperOff` with unfaithful `src0` (`v_mbcnt` and
    //    undeclared VGPR): accepted (EFEM `exec_lane[helper] == false`), zero Shuffle,
    //    zero Ballot / `required_subgroup_size == None` (when no `v_mbcnt`), and reads
    //    fallback on helper lane!
    let helper_off_quad_undeclared = [
        vop1(0x01, 7, 255),
        9.0f32.to_bits(),
        0x7E0E_02FA, // v7 = quad_perm:[1,1,1,1] fi:0 bc:0 of undeclared v6 -> keeps 9.0
        dpp16_ext(0x055, 0xF, 0xF, false, false, 6),
        0x7E10_02FA, // v8 = row_xmask:2 fi:0 bc:1 of undeclared v6 -> 0
        dpp16_ext(0x162, 0xF, 0xF, true, false, 6),
        0xF800_080F,
        (8 << 24) | (8 << 16) | (8 << 8) | 7,
        S_ENDPGM,
    ];
    let m_ho_undef = emit_fragment(&helper_off_quad_undeclared)
        .expect("HelperOff quad-local fi=0 with undeclared src0");
    assert!(!m_ho_undef.uses_subgroup_ballot && !m_ho_undef.uses_subgroup_shuffle);
    assert_eq!(m_ho_undef.required_subgroup_size, None);

    let helper_off_quad_unfaithful = [
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        vop1(0x01, 7, 255),
        9.0f32.to_bits(),
        0x7E0E_02FA, // v7 = quad_perm:[1,1,1,1] fi:0 bc:0 of v_mbcnt v0 -> helper 1 inactive -> keeps 9.0
        dpp16_ext(0x055, 0xF, 0xF, false, false, 0),
        0x7E10_02FA, // v8 = row_xmask:2 fi:0 bc:1 of v_mbcnt v0 -> lane 0 reads helper 2 (0!)
        dpp16_ext(0x162, 0xF, 0xF, true, false, 0),
        vop1(0x01, 9, 255),
        88.0f32.to_bits(),
        vop1(0x01, 9, 0xE9), // v9 = dpp8:[0,0,0,0,4,4,4,4] fi:0 of v0 (quad-local! reads lane 0 in quad 0 -> 0!)
        0 | ((0o4444_0000u32) << 8),
        0xF800_080F,
        (9 << 24) | (9 << 16) | (8 << 8) | 7,
        S_ENDPGM,
    ];
    let m_ho_quad = emit_fragment(&helper_off_quad_unfaithful)
        .expect("HelperOff quad-local fi=0 with unfaithful src0");
    assert!(!m_ho_quad.uses_subgroup_shuffle);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &m_ho_quad.words,
            &[],
            4,
            &mut mem,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![9.0f32.to_bits(), 0, 0, 0],
            "HelperOff quad unfaithful exclude={exclude}"
        );
    }

    // 4. Cross-quad `fi = 0` DPP under `HelperOff` (both `uses_exec = false` and after WQM):
    //    accepted, verified in VM across `exclude = false/true`!
    let cross_quad_helper_off = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 255), // helper lanes hold 99.0 in v5
        99.0f32.to_bits(),
        S_MOV_B64_EXEC_S12, // back to HelperOff
        vop1(0x01, 5, 255),
        10.0f32.to_bits(), // covered lane 0 holds 10.0
        vop1(0x01, 7, 255),
        7.0f32.to_bits(),
        0x7E0E_02FA, // v7 = row_shl:1 fi:0 bc:0 of v5 (lane 0 reads helper 1 -> inactive -> keeps 7.0!)
        dpp16_ext(0x101, 0xF, 0xF, false, false, 5),
        0x7E10_02FA, // v8 = row_xmask:4 fi:0 bc:1 of v5 (lane 0 reads helper 4 -> inactive -> 0!)
        dpp16_ext(0x164, 0xF, 0xF, true, false, 5),
        0xF800_080F,
        (8 << 24) | (8 << 16) | (8 << 8) | 7,
        S_ENDPGM,
    ];
    let m_xq_ho = emit_fragment(&cross_quad_helper_off).expect("cross-quad fi=0 under HelperOff");
    assert!(m_xq_ho.uses_subgroup_ballot && m_xq_ho.uses_subgroup_shuffle);
    assert_eq!(m_xq_ho.required_subgroup_size, Some(32));
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_with(
            &m_xq_ho.words,
            &[],
            8,
            &mut mem,
            &[],
            FragmentSimConfig {
                helper_mask: 0b1111_1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![7.0f32.to_bits(), 0, 0, 0],
            "cross-quad HelperOff exclude={exclude}"
        );
    }

    // 5. Mandatory `"dpp helper lane"` refusals for #345 / #469:
    //    - Cross-quad `fi = 0` (`row_shl:1`, `row_shr:1`, `row_xmask:4`, cross-quad DPP8) under
    //      `WqmWide` OR `Unsafe` (`s_not`, narrowed `wqm(E) & P`, `wqm(E) & ~E`).
    //    - Quad-local `fi = 0` inside WQM with unfaithful `src0` (`v_mbcnt`, undeclared VGPR),
    //      or under `Unsafe` EXEC (`s_not`, `wqm(E) & ~E`) with faithful `src0`.
    let cross_wqm_shl = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        0x7E0E_02FA,
        dpp16_ext(0x101, 0xF, 0xF, false, false, 5),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let cross_wqm_shr = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        0x7E0E_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 5),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let cross_wqm_xmask4 = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        0x7E0E_02FA,
        dpp16_ext(0x164, 0xF, 0xF, false, false, 5),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let cross_wqm_dpp8 = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        vop1(0x01, 7, 0xE9),
        5 | (0o6543_2104u32 << 8),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let cross_narrow_wqm = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        vopc(0xD2, 128, 5), // narrowed WQM (Unsafe class, faithful mask)
        0x7E0E_02FA,
        dpp16_ext(0x101, 0xF, 0xF, false, false, 5),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let quad_wqm_mbcnt = [
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E0E_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, false, 0),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let quad_wqm_undeclared = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0x7E0E_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, false, 7),
        S_AND_B64_EXEC_EXEC_S12,
        S_ENDPGM,
    ];
    let quad_unsafe_snot = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        S_AND_B64_EXEC_EXEC_S12,
        S_NOT_B64_EXEC_EXEC,
        0x7E0E_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, false, 5),
        S_MOV_B64_EXEC_S12,
        S_ENDPGM,
    ];
    for (label, words) in [
        ("cross WQM row_shl:1 fi:0", &cross_wqm_shl[..]),
        ("cross WQM row_shr:1 fi:0", &cross_wqm_shr[..]),
        ("cross WQM row_xmask:4 fi:0", &cross_wqm_xmask4[..]),
        ("cross WQM DPP8 fi:0", &cross_wqm_dpp8[..]),
        ("cross narrowed WQM fi:0", &cross_narrow_wqm[..]),
        ("quad WQM v_mbcnt fi:0", &quad_wqm_mbcnt[..]),
        ("quad WQM undeclared fi:0", &quad_wqm_undeclared[..]),
        ("quad Unsafe s_not fi:0", &quad_unsafe_snot[..]),
    ] {
        assert_eq!(refusal(emit_fragment(words)), "dpp helper lane", "{label}");
    }
}

#[test]
fn masked_fragment_quad_local_dpp_pins_subgroup_size() {
    for fi in [false, true] {
        let make = |row_mask: u8, bank_mask: u8| {
            [
                S_MOV_B64_S12_EXEC,
                S_WQM_B64_EXEC_EXEC,
                0x7E0A_02F2, // v_mov_b32 v5, 1.0
                0x7E0E_02F4, // v_mov_b32 v7, 2.0 (faithful old_dst)
                0x7E0E_02FA, // v_mov_b32_dpp v7, v5
                dpp16_ext(0x055, row_mask, bank_mask, false, fi, 5),
                S_AND_B64_EXEC_EXEC_S12,
                0xF800_080F,
                0x0707_0707,
                S_ENDPGM,
            ]
        };
        let m_unmasked = emit_fragment(&make(0xF, 0xF)).expect("unmasked quad-local");
        assert_eq!(m_unmasked.required_subgroup_size, None, "fi={fi}");
        assert!(!m_unmasked.uses_subgroup_ballot && !m_unmasked.uses_subgroup_shuffle);

        for (label, row_mask, bank_mask) in
            [("bank_mask=0x1", 0xF, 0x1), ("row_mask=0x3", 0x3, 0xF)]
        {
            let m = emit_fragment(&make(row_mask, bank_mask)).expect(label);
            assert_eq!(m.required_subgroup_size, Some(32), "fi={fi} {label}");
            assert!(!m.uses_subgroup_ballot && !m.uses_subgroup_shuffle);
        }

        // Also check wave64 masked quad-local DPP pins Some(64), and VM evaluation for bank_mask=0x1.
        let p64 = build(&make(0x5, 0xF), true);
        let io = Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let m64 = emit_stage(&p64, &io, RootMode::Legacy(2), StageConfig::Fragment)
            .expect("wave64 masked quad-local");
        assert_eq!(m64.required_subgroup_size, Some(64), "fi={fi} wave64");

        let m_bank1 = emit_fragment(&make(0xF, 0x1)).expect("bank_mask=0x1");
        for exclude in [false, true] {
            for (label, helper_mask, expected) in [
                ("bank 0", 0b1111_1110, 1.0f32.to_bits()),
                ("bank 1", 0b1110_1111, 2.0f32.to_bits()),
            ] {
                let mut mem = std::collections::BTreeMap::new();
                let out = eval_spirv_stage_wave_with(
                    &m_bank1.words,
                    &[],
                    8,
                    &mut mem,
                    &[],
                    FragmentSimConfig {
                        helper_mask,
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                // Bank 0 (lanes 0..3) writes 1.0, Bank 1 (lanes 4..7) keeps old_dst 2.0.
                assert_eq!(
                    out[&(30, 0)],
                    vec![expected; 4],
                    "{label} fi={fi} exclude={exclude}"
                );
            }
        }
    }
}

#[test]
fn slice6_set_inactive_dpp_inf_min_and_refusals() {
    let empty_root = RootBlock::layout(&[], false).expect("root");
    let vop1 = |op: u32, dst: u32, src0: u32| -> u32 {
        0x7E00_0000 | ((dst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF)
    };
    let vop2 = |op: u32, dst: u32, src0: u32, vsrc1: u32| -> u32 {
        (op << 25) | ((dst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
    };
    let s_mov_b32 =
        |sdst: u32, src0: u32| -> u32 { 0xBE80_0300 | ((sdst & 0x7F) << 16) | (src0 & 0xFF) };
    let s_mov_b64 =
        |sdst: u32, src0: u32| -> u32 { 0xBE80_0400 | ((sdst & 0x7F) << 16) | (src0 & 0xFF) };

    // 1. Compute [5, 1, 1] (`wave32` & `wave64`):
    //    `s_not exec, exec; v_mov v1, 0x7F800000 (+Inf); s_mov exec, s12`
    //    followed by BOTH `v_min_f32_dpp ... row_shr:1 bound_ctrl:0 fi:1`
    //    AND `row_shl:1 bound_ctrl:0 fi:1` + `s_or_saveexec -1` with SGPR +Inf (`s2`).
    for wave64 in [false, true] {
        let save_or_m1 = if wave64 { 0xBE8C_25C1 } else { 0xBE8C_3DC1 };
        let save_exec = if wave64 {
            s_mov_b64(12, 126)
        } else {
            s_mov_b32(12, 126)
        };
        let not_exec = if wave64 { 0xBEFE_087E } else { 0xBEFE_077E };
        let restore = if wave64 {
            s_mov_b64(126, 12)
        } else {
            s_mov_b32(126, 12)
        };
        let inf_bits = f32::INFINITY.to_bits();
        let w = vec![
            V_LSHLREV_V4_2_V0,
            vop1(0x06, 3, 256), // v3 = float(v0)
            vop1(0x01, 5, 255),
            10.0f32.to_bits(),
            vop2(0x03, 3, 256 + 5, 3), // v3 = 10.0 + lane
            vop1(0x01, 1, 256 + 3),    // active v1 = 10.0 + lane
            save_exec,
            not_exec,
            vop1(0x01, 1, 255),
            inf_bits, // unlaunched v1 = +Inf
            restore,
            save_or_m1,
            vop1(0x01, 6, 2), // unlaunched v6 = s2 (+Inf via push constant)
            restore,
            vop1(0x01, 2, 255),
            5.0f32.to_bits(),      // old_dst v2 = 5.0
            vop2(0x0F, 2, 250, 3), // row_shr:1 bound_ctrl:0 fi:1
            dpp16_ext(0x111, 0xF, 0xF, false, true, 1),
            vop1(0x01, 7, 255),
            5.0f32.to_bits(),      // old_dst v7 = 5.0
            vop2(0x0F, 7, 250, 3), // row_shl:1 bound_ctrl:0 fi:1 on v1 (+Inf)
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            vop1(0x01, 8, 255),
            5.0f32.to_bits(),      // old_dst v8 = 5.0
            vop2(0x0F, 8, 250, 3), // row_shl:1 bound_ctrl:0 fi:1 on v6 (s2=+Inf)
            dpp16_ext(0x101, 0xF, 0xF, false, true, 6),
            0xDC70_8000,
            0x0000_0204,                // global_store v4, v2 (offset 0)
            vop2(0x25, 4, 128 + 20, 4), // v4 += 20 -> store v7
            0xDC70_8000,
            0x0000_0704,
            vop2(0x25, 4, 128 + 20, 4), // v4 += 20 -> store v8
            0xDC70_8000,
            0x0000_0804,
            S_ENDPGM,
        ];
        let prog = build(&w, wave64);
        let m = emit_compute(&prog, &compute_io(&prog), 3, [5, 1, 1]).expect("cs set.inactive dpp");
        dump_module(
            &format!("slice6_cs_dpp_inf_w{}", if wave64 { 64 } else { 32 }),
            &m.words,
        );
        assert!(m.uses_subgroup_ballot && m.uses_subgroup_shuffle);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m.words,
            &[OUT as u32, (OUT >> 32) as u32, inf_bits],
            5,
            &mut mem,
        );
        for lane in 0..5u64 {
            // row_shr:1: lane 0 is out of row -> keeps old_dst 5.0; lanes 1..4 get 10 + (lane - 1)
            let want_shr = if lane == 0 { 5.0 } else { 9.0 + lane as f32 };
            assert_eq!(
                f32::from_bits(mem[&(OUT + lane * 4)]),
                want_shr,
                "cs w{wave64} shr lane {lane}"
            );
            // row_shl:1: lanes 0..3 get 10 + lane; lane 4 reads unlaunched +Inf -> min(+Inf, 14.0) = 14.0!
            let want_shl = 10.0 + lane as f32;
            assert_eq!(
                f32::from_bits(mem[&(OUT + 20 + lane * 4)]),
                want_shl,
                "cs w{wave64} shl v1 lane {lane}"
            );
            // SGPR s2 (+Inf): lane 4 reads unlaunched +Inf -> min(+Inf, 14.0) = 14.0!
            assert_eq!(
                f32::from_bits(mem[&(OUT + 40 + lane * 4)]),
                want_shl,
                "cs w{wave64} shl s2 lane {lane}"
            );
        }
    }

    // 2. Fragment (`wave32` & `wave64`) `s_not exec, exec; v_mov v1, +Inf; s_mov exec, s12`
    //    testing cross-quad `row_shr:1 bound_ctrl:0 fi:1`, `row_shl:1 bound_ctrl:0 fi:1`,
    //    AND quad-local `quad_perm:[1,0,3,2] bound_ctrl:0 fi:1` across 1-quad & 2-quad
    //    and BOTH `exclude_helpers_from_ballot_shuffle = false` AND `true`!
    for wave64 in [false, true] {
        let save_exec = if wave64 {
            s_mov_b64(12, 126)
        } else {
            s_mov_b32(12, 126)
        };
        let not_exec = if wave64 { 0xBEFE_087E } else { 0xBEFE_077E };
        let restore = if wave64 {
            s_mov_b64(126, 12)
        } else {
            s_mov_b32(126, 12)
        };
        let inf_bits = f32::INFINITY.to_bits();
        let w = vec![
            0xC808_0000, // v2 = px
            0xC809_0001,
            vop1(0x01, 1, 256 + 2), // active v1 = px
            save_exec,
            not_exec,
            vop1(0x01, 1, 255),
            inf_bits, // helper + unlaunched v1 = +Inf
            restore,
            vop1(0x01, 3, 255),
            5.0f32.to_bits(),      // v3 = 5.0 (old_dst)
            vop2(0x0F, 3, 250, 2), // row_shr:1 bound_ctrl:0 fi:1
            dpp16_ext(0x111, 0xF, 0xF, false, true, 1),
            vop1(0x01, 4, 255),
            5.0f32.to_bits(),      // v4 = 5.0 (old_dst)
            vop2(0x0F, 4, 250, 2), // row_shl:1 bound_ctrl:0 fi:1
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            vop1(0x01, 5, 255),
            5.0f32.to_bits(),      // v5 = 5.0 (old_dst)
            vop2(0x0F, 5, 250, 2), // quad_perm:[1,0,3,2] bound_ctrl:0 fi:1
            dpp16_ext(0x0B1, 0xF, 0xF, false, true, 1),
            0xF800_180F,
            0x0205_0403, // export (v3, v4, v5, v2)
            S_ENDPGM,
        ];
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
        let m = emit_fragment_root(&prog, &io, &empty_root, &[]).expect("fs set.inactive dpp");
        dump_module(
            &format!("slice6_fs_dpp_inf_w{}", if wave64 { 64 } else { 32 }),
            &m.words,
        );
        assert_eq!(m.required_subgroup_size, Some(if wave64 { 64 } else { 32 }));
        assert!(m.uses_subgroup_ballot && m.uses_subgroup_shuffle);

        // Check 1-quad lane 0, 1-quad lane 2, and 2-quad lane 4 (last active lane exported).
        let px_all = [8.5f32, 9.5, 8.5, 99.0, 10.5, 77.0, 66.0, 55.0];
        for (label, helper_mask, px_slice, want) in [
            ("1quad_l0", 0b1110u64, &px_all[..4], [5.0f32, 8.5, 8.5]),
            ("1quad_l2", 0b1111_1011u64, &px_all[..4], [8.5f32, 8.5, 8.5]),
            (
                "2quad_l4",
                0b1110_1000u64,
                &px_all[..8],
                [10.5f32, 10.5, 10.5],
            ),
        ] {
            let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = px_slice
                .iter()
                .map(|&px| vec![(30, 0, [px.to_bits(), 0, 0, 0])])
                .collect();
            for exclude in [false, true] {
                let out = eval_spirv_stage_wave_images_with(
                    &m.words,
                    &[],
                    &mut std::collections::BTreeMap::new(),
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
                    want[0],
                    "w{wave64} ex={exclude} {label} shr"
                );
                assert_eq!(
                    f32::from_bits(mrt[1]),
                    want[1],
                    "w{wave64} ex={exclude} {label} shl"
                );
                assert_eq!(
                    f32::from_bits(mrt[2]),
                    want[2],
                    "w{wave64} ex={exclude} {label} qperm"
                );
            }
        }
    }

    // 3. Vertex (`wave32` & `wave64`) partial wave `s_not exec, exec; v_mov v1, +Inf; restore`
    for wave64 in [false, true] {
        let save_exec = if wave64 {
            s_mov_b64(12, 126)
        } else {
            s_mov_b32(12, 126)
        };
        let not_exec = if wave64 { 0xBEFE_087E } else { 0xBEFE_077E };
        let restore = if wave64 {
            s_mov_b64(126, 12)
        } else {
            s_mov_b32(126, 12)
        };
        let inf_bits = f32::INFINITY.to_bits();
        let w = vec![
            V_MBCNT_LO_V0[0],
            V_MBCNT_LO_V0[1],
            vop1(0x06, 3, 256),
            vop1(0x01, 5, 255),
            10.0f32.to_bits(),
            vop2(0x03, 3, 256 + 5, 3), // v3 = 10 + lane
            vop1(0x01, 1, 256 + 3),
            save_exec,
            not_exec,
            vop1(0x01, 1, 255),
            inf_bits,
            restore,
            vop1(0x01, 2, 255),
            5.0f32.to_bits(),
            vop2(0x0F, 2, 250, 3), // row_shl:1 bound_ctrl:0 fi:1 (lane 3 reads unlaunched lane 4 = +Inf -> 13.0)
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xF800_020F,
            0x0202_0202, // exp param0
            0xF800_08CF,
            0x0202_0202, // exp pos0 done
            S_ENDPGM,
        ];
        let prog = build(&w, wave64);
        let vs_mod = emit_vertex_root(
            &prog,
            &Io::default(),
            &empty_root,
            &[],
            VertexOptions::default(),
        )
        .expect("vs set.inactive dpp");
        dump_module(
            &format!("slice6_vs_dpp_inf_w{}", if wave64 { 64 } else { 32 }),
            &vs_mod.words,
        );
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave(&vs_mod.words, &[], 4, &mut mem, &[]);
        assert_eq!(
            out[&(30, 0)],
            vec![13.0f32.to_bits(); 4],
            "vs w{wave64} row_shl unlaunched +Inf"
        );
    }

    // 4. Mandatory `dpp` refusals by exact name:
    let emit_fs = |words: &[u32]| {
        let p = build(words, false);
        emit_fragment_root(&p, &Io::default(), &empty_root, &[])
    };
    let emit_cs5 = |words: &[u32]| {
        let p = build(words, false);
        emit_compute(&p, &compute_io(&p), 3, [5, 1, 1])
    };
    // Full-WWM `s_or_saveexec -1`
    assert_eq!(
        refusal(emit_fs(&[
            0xBE8C_3DC1,
            vop1(0x01, 1, 128),
            vop2(0x03, 1, 128 + 1, 1),
            0xBEFE_030C,
            vop2(0x0F, 2, 250, 1),
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ])),
        "dpp unlaunched lane"
    );
    // Non-uniform `v_mov` inside `set.inactive`
    assert_eq!(
        refusal(emit_cs5(&[
            V_LSHLREV_V4_2_V0,
            0xBE8C_3DC1,
            vop1(0x01, 1, 256),
            0xBEFE_030C,
            vop2(0x0F, 2, 250, 1),
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xDC70_8000,
            0x0000_0204,
            S_ENDPGM,
        ])),
        "dpp unlaunched lane"
    );
    // `s_not` over `WqmWide`
    assert_eq!(
        refusal(emit_fs(&[
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            S_NOT_B64_EXEC_EXEC,
            vop1(0x01, 1, 128),
            S_MOV_B64_EXEC_S12,
            vop2(0x0F, 2, 250, 1),
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ])),
        "dpp unlaunched lane"
    );
    // Branch inside fill
    assert_eq!(
        refusal(emit_cs5(&[
            V_LSHLREV_V4_2_V0,
            0xBE8C_3DC1,
            vop1(0x01, 1, 128),
            0xBF88_0000, // s_cbranch_execz +0
            vop1(0x01, 1, 128),
            0xBEFE_030C,
            vop2(0x0F, 2, 250, 1),
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xDC70_8000,
            0x0000_0204,
            S_ENDPGM,
        ])),
        "dpp unlaunched lane"
    );
    // Non-uniform WQM overwrite after `set.inactive`
    assert_eq!(
        refusal(emit_fs(&[
            V_MBCNT_LO_V0[0],
            V_MBCNT_LO_V0[1],
            0xBE8C_3DC1,
            vop1(0x01, 1, 128),
            0xBEFE_030C,
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            vop2(0x03, 1, 256, 1),
            S_MOV_B64_EXEC_S12,
            vop2(0x0F, 2, 250, 1),
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ])),
        "dpp helper lane"
    );
}

#[test]
fn ps3_demo_draw7_get_lod_umin_dpp8_and_draw8_half_q_dpp_mirrors() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp_inst = |target: u32, en: u32, v: [u32; 4], compr: bool, done: bool| -> [u32; 2] {
        let w0 = 0xF800_0000 | ((done as u32) << 11) | ((compr as u32) << 10) | (target << 4) | en;
        [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
    };
    let p1ll_f16 = |vdst: u32, attr: u32, chan: u32, word: u32, vi: u32| -> [u32; 2] {
        [
            0xD742_0000 | vdst,
            (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9),
        ]
    };
    let p2_f16 =
        |vdst: u32, attr: u32, chan: u32, word: u32, vj: u32, vp1: u32, high: bool| -> [u32; 2] {
            [
                0xD75A_0000 | ((high as u32) << 14) | vdst,
                (attr | (chan << 6) | (word << 8)) | ((256 + vj) << 9) | ((256 + vp1) << 18),
            ]
        };
    let mimg_w0 = |opcode: u32, dim: u32, dmask: u32, unorm: bool| {
        0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8) | if unorm { 1 << 12 } else { 0 }
    };
    let mimg_w1 = |vdata: u8, vaddr: u8, rsrc: u8, a16: bool| {
        (vaddr as u32)
            | ((vdata as u32) << 8)
            | (((rsrc as u32) >> 2) << 16)
            | if a16 { 1 << 30 } else { 0 }
    };
    let dpp = |ctrl: u32, bound_ctrl: bool, fi: bool, src: u32| {
        (0xFF << 24) | ((bound_ctrl as u32) << 19) | ((fi as u32) << 18) | (ctrl << 8) | src
    };
    let build_bary_io = |p: &Program| -> Io {
        let mut inputs = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                inputs.push((
                    v,
                    Input::Barycentric {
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
    let quad_lanes = [
        vec![(
            30,
            0,
            [
                12.5f32.to_bits(),
                8.5f32.to_bits(),
                0.125f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
        vec![(
            30,
            0,
            [
                13.5f32.to_bits(),
                8.5f32.to_bits(),
                0.375f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
        vec![(
            30,
            0,
            [
                12.5f32.to_bits(),
                9.5f32.to_bits(),
                0.125f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
        vec![(
            30,
            0,
            [
                13.5f32.to_bits(),
                9.5f32.to_bits(),
                0.375f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
    ];

    // 1. Verbatim mirror of `gfxstage --dpp-pixel` Draw 7 (`ps3_get_lod_umin_words`).
    const S_MOV_B64_S14_EXEC: u32 = 0xBE8E_047E;
    const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E;
    let mut demo7_words = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),
        vop1(0x07, 4, 256 + 2),
        vop1(0x07, 5, 256 + 3),
        vop2(0x08, 6, 255, 2),
        0.125f32.to_bits(),
        vop1(0x01, 7, 240),
        vop1(0x01, 8, 128),
        vop1(0x01, 9, 128),
        vop1(0x01, 10, 128 + 7),
        S_MOV_B64_EXEC_S12,
        mimg_w0(0x015, 1, 0x1, false),
        mimg_w1(10, 8, 16, false),
        vopc(0x14, 255, 2),
        20.0f32.to_bits(),
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 11, 255),
        99u32,
        mimg_w0(0x060, 1, 0x3, false),
        mimg_w1(14, 6, 0, false) | (2 << 21),
        vop1(0x07, 16, 256 + 14),
        vop2(0x25, 17, 256 + 4, 16),
        vop2(0x27, 18, 128 + 8, 5),
        vop2(0x1A, 18, 128 + 3, 18),
        vop2(0x25, 17, 256 + 17, 18),
        vop2(0x13, 11, 256 + 11, 17),
        vop2(0x13, 11, 0xE9, 17),
        17 | (0o6745_2301u32 << 8),
        vop2(0x13, 11, 0xE9, 11),
        11 | (0o5476_1032u32 << 8),
        vop1(0x06, 19, 256 + 11),
        vop1(0x06, 20, 256 + 17),
        S_MOV_B64_EXEC_S12,
    ];
    demo7_words.extend(exp_inst(0, 0xF, [19, 20, 14, 15], false, true));
    demo7_words.push(S_ENDPGM);
    let p7 = build(&demo7_words, false);
    let root24 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(24)], true)
        .expect("root24");
    let binds24: Vec<(u8, crate::spirv::SgprBinding)> = (0..24)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let m7 = emit_fragment_root(&p7, &build_bary_io(&p7), &root24, &binds24)
        .expect("demo7 GetLod + umin + 2-step dpp8 emits");
    dump_module("demo_ps3_get_lod_umin", &m7.words);
    let mut push24 = [0u32; 24];
    push24[0] = 1;
    push24[3] = 0x9000_0FAC;
    push24[8] = 2;
    push24[16] = 3;
    push24[19] = 0x9000_0FAC;
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        imgs.sampled_2d_mips.insert(
            1,
            vec![
                (16, 16, vec![[0; 4]; 256]),
                (8, 8, vec![[0; 4]; 64]),
                (4, 4, vec![[0; 4]; 16]),
                (2, 2, vec![[0; 4]; 4]),
            ],
        );
        imgs.storage_2d.insert(3, (4, 4, vec![25u32; 16]));
        let out = eval_spirv_stage_wave_images_with(
            &m7.words,
            &push24,
            &mut mem,
            &quad_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                13.0f32.to_bits(),
                13.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
            "demo7 draw7 exclude={exclude}"
        );
        assert_eq!(imgs.storage_2d[&3].2[0], 7, "uav(0,0) exclude={exclude}");
        assert!(
            imgs.storage_2d[&3].2[1..].iter().all(|&w| w == 25),
            "other uav texels untouched"
        );
    }

    // 2. Verbatim mirror of `gfxstage --dpp-pixel` Draw 8 (`ps3_half_q_dpp_words`).
    let mut demo8_words = vec![
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),
        vop1(0x01, 11, 128),
        S_WQM_B64_EXEC_EXEC,
    ];
    demo8_words.extend(p1ll_f16(20, 0, 0, 0, 0));
    demo8_words.extend(p2_f16(6, 0, 0, 0, 1, 20, false));
    demo8_words.extend([
        vop1(0x0B, 2, 256 + 6),
        vop1(0x01, 7, 256 + 6),
        vop1(0x01, 8, 0xFA),
        dpp(0xB1, true, true, 7),
        vop2(0x33, 9, 256 + 8, 7),
        vop1(0x0B, 10, 256 + 9),
    ]);
    demo8_words.extend(p1ll_f16(21, 0, 0, 1, 0));
    demo8_words.extend(p2_f16(11, 0, 0, 1, 1, 21, true));
    demo8_words.extend([
        vop1(0x01, 12, 256 + 11),
        vop1(0x01, 13, 0xFA),
        dpp(0x4E, true, true, 12),
        0xD533_180E,
        ((256 + 11) << 9) | (256 + 13),
        vop1(0x0B, 15, 256 + 14),
        S_MOV_B64_EXEC_S12,
        vopc(0x14, 255, 2),
        20.0f32.to_bits(),
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop2(0x03, 16, 255, 2),
        100.0f32.to_bits(),
        vop2(0x04, 17, 256 + 16, 2),
        S_MOV_B64_EXEC_S14,
        vop1(0x01, 18, 0xFA),
        dpp(0xB1, true, true, 16),
        vop1(0x01, 19, 0xFA),
        dpp(0xB1, true, true, 17),
    ]);
    demo8_words.extend(exp_inst(0, 0xF, [10, 15, 18, 19], false, true));
    demo8_words.push(S_ENDPGM);
    let p8 = build(&demo8_words, false);
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let m8 = emit_fragment_root_with_options(
        &p8,
        &build_bary_io(&p8),
        &root0,
        &[],
        &ParamWidths::with_half_rows([0]),
        EmitOptions::default(),
    )
    .expect("demo8 half + Q-scoped fi=1 emits");
    dump_module("demo_ps3_half_q_dpp", &m8.words);
    let _ = sop1;
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m8.words,
            &[],
            &mut mem,
            &quad_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                113.5f32.to_bits(),
                100.0f32.to_bits(),
            ],
            "demo8 draw8 exclude={exclude}"
        );
    }
}

#[test]
fn ps3_scoped_diamonds_loops_cndmask_half_and_scalar_fixes() {
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let s_branch = |rel: i32| 0xBF82_0000 | ((rel as u32) & 0xFFFF);
    let s_cbranch_scc0 = |rel: i32| 0xBF84_0000 | ((rel as u32) & 0xFFFF);
    let s_cbranch_execz = |rel: i32| 0xBF88_0000 | ((rel as u32) & 0xFFFF);
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let exp0 = |v: [u32; 4]| {
        [
            0xF800_080F,
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let build_bary_io = |p: &Program| -> Io {
        let mut inputs = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                inputs.push((
                    v,
                    Input::Barycentric {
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
    let quad_lanes = [
        vec![(
            30,
            0,
            [
                12.5f32.to_bits(),
                8.5f32.to_bits(),
                0.125f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
        vec![(
            30,
            0,
            [
                13.5f32.to_bits(),
                8.5f32.to_bits(),
                0.375f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
        vec![(
            30,
            0,
            [
                12.5f32.to_bits(),
                9.5f32.to_bits(),
                0.125f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
        vec![(
            30,
            0,
            [
                13.5f32.to_bits(),
                9.5f32.to_bits(),
                0.375f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )],
    ];

    // 1. Nested `if/else` diamond via `s_andn2(Q, cond)` inside `Q = s_wqm(E1)` + `fi=1` quad_perm.
    let mut nested_diamond = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000, // v2 = px
        0xC809_0001,
        S_MOV_B64_EXEC_S12,
        vopc(0x14, 255, 2), // v_cmpx_gt_f32 20.0, v2 -> E1
        20.0f32.to_bits(),
        sop1(0x04, 14, 126), // s[14:15] = E1
        S_WQM_B64_EXEC_EXEC, // Q = s_wqm(E1)
        sop1(0x04, 16, 126), // s[16:17] = Q
        vopc(0x04, 255, 2),  // vcc = 13.0 > px (true on {0,2})
        13.0f32.to_bits(),
        sop2(0x0F, 126, 16, 106), // exec = M1 = Q & vcc (s_and_b64)
        vop1(0x01, 4, 255),       // v4 = 40.0 on M1
        40.0f32.to_bits(),
        sop2(0x15, 126, 16, 106), // exec = M2 = s_andn2_b64 Q, vcc (complement!)
        vop1(0x01, 4, 255),       // v4 = 55.0 on M2 -> v4 becomes Q-faithful!
        55.0f32.to_bits(),
        sop1(0x04, 126, 14), // exec = E1 <= Q
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, true, 4), // reads helper lane 1's 55.0
    ];
    nested_diamond.extend(exp0([2, 2, 2, 2]));
    nested_diamond.push(S_ENDPGM);
    let p_nd = build(&nested_diamond, false);
    let m_nd = emit_fragment_root(&p_nd, &build_bary_io(&p_nd), &root0, &[])
        .expect("nested s_andn2(Q, cond) diamond emits");
    dump_module("ps3_nested_diamond", &m_nd.words);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_nd.words,
            &[],
            &mut mem,
            &quad_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![55.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }

    // 2. Loop-with-`break` accumulator preserving enclosing `Q` scope (`P >= M`),
    //    using an EXEC loop (`s_and_saveexec` narrowing on each iteration until break).
    let mut loop_break = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001, // v2 = px (12.5 / 13.5)
        S_MOV_B64_EXEC_S12,
        vopc(0x14, 255, 2), // v_cmpx_gt_f32 20.0, v2 -> E1
        20.0f32.to_bits(),
        sop1(0x04, 14, 126), // s[14:15] = E1
        S_WQM_B64_EXEC_EXEC, // EXEC = Q = s_wqm(E1)
        sop1(0x04, 16, 126), // s[16:17] = Q
        vop1(0x01, 5, 255),  // v5 = 10.0 (Q-faithful accumulator init)
        10.0f32.to_bits(),
    ];
    let lh = loop_break.len();
    loop_break.push(vopc(0x04, 255, 5)); // v_cmp_gt_f32 vcc, 11.0, v5 (false after 1 iter -> break)
    loop_break.push(11.0f32.to_bits());
    loop_break.push(0x87FE_6A7E); // s_and_b64 exec, exec, vcc (break exits when false!)
    let br_idx = loop_break.len();
    loop_break.push(0); // placeholder s_cbranch_execz
    loop_break.push(vop2(0x03, 5, 242, 5)); // v5 += 1.0 (preserves enclosing Q >= M!)
    let back_idx = loop_break.len();
    loop_break.push(s_branch(lh as i32 - (back_idx as i32 + 1)));
    let exit_idx = loop_break.len();
    loop_break[br_idx] = s_cbranch_execz(exit_idx as i32 - (br_idx as i32 + 1));
    loop_break.extend([
        sop1(0x04, 126, 14), // restore EXEC = E1 <= Q
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, true, 5), // reads lane 1's accumulator (11.0)
    ]);
    loop_break.extend(exp0([2, 2, 2, 2]));
    loop_break.push(S_ENDPGM);
    let p_lb = build(&loop_break, false);
    let m_lb = emit_fragment_root(&p_lb, &build_bary_io(&p_lb), &root0, &[])
        .expect("loop-with-break accumulator preserving Q emits");
    dump_module("ps3_loop_break_q", &m_lb.words);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_lb.words,
            &[],
            &mut mem,
            &quad_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![11.0f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }

    // 3. `v_cndmask_b32` per-half `LO`-only propagation + non-mask `s_not_b32` + wave-uniform scalar in `s_and`.
    let mut half_cnd_scalar = vec![
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),       // poison v6
        vop1(0x01, 7, 128),       // poison v7
        sop1(0x03, 24, 128 + 3),  // s24 = 3 (faithful u32)
        sop1(0x07, 24, 24),       // s_not_b32 s24, s24 (non-mask data ALU!)
        sop1(0x07, 24, 24),       // s_not_b32 s24, s24 (= 3 again!)
        sop1(0x03, 20, 128 + 15), // s20 = 0xF (lanes 0..3 active)
        sop1(0x03, 21, 128),      // s21 = 0 -> s[20:21] wave-uniform Ty::U32 pair!
        S_WQM_B64_EXEC_EXEC,
        0xD742_0012, // v_interp_p1ll_f16 v18, v0, attr0.x
        0 | (0 << 6) | (0 << 8) | ((256 + 0) << 9),
        0xD75A_0006, // v_interp_p2_f16 v6.lo, v1, attr0.x, v18
        0 | (0 << 6) | (0 << 8) | ((256 + 1) << 9) | ((256 + 18) << 18),
        0xD75A_0007, // v_interp_p2_f16 v7.lo, v1, attr0.x, v18
        0 | (0 << 6) | (0 << 8) | ((256 + 1) << 9) | ((256 + 18) << 18),
        sop2(0x0F, 22, 12, 20), // s_and_b64 s[22:23], s[12:13], s[20:21] (HelperOff & faithful scalar pair!)
        0xD501_0008,            // v_cndmask_b32 v8, v6, v7, s[22:23] -> v8 is LO-faithful!
        (256 + 6) | ((256 + 7) << 9) | (22 << 18),
        vop1(0x01, 9, 0xFA),
        dpp16_ext(0x0B1, 0xF, 0xF, true, true, 8), // quad_perm:[1,0,3,2] fi:1 bc:1 (HalfLive = LO!)
        vop1(0x0B, 10, 256 + 9),                   // v10 = f32(v9.lo) = 13.5
        vop1(0x06, 11, 24), // v11 = f32(u32(s24)) = 3.0 (non-mask s_not_b32 proved faithful!)
        vop2(0x03, 10, 256 + 10, 11), // v10 = 16.5
        S_MOV_B64_EXEC_S12,
    ];
    half_cnd_scalar.extend(exp0([10, 10, 10, 10]));
    half_cnd_scalar.push(S_ENDPGM);
    let p_hc = build(&half_cnd_scalar, false);
    let m_hc = emit_fragment_root_with_options(
        &p_hc,
        &build_bary_io(&p_hc),
        &root0,
        &[],
        &ParamWidths::with_half_rows([0]),
        EmitOptions::default(),
    )
    .expect("half cndmask + non-mask s_not + scalar in s_and emits");
    dump_module("ps3_half_cnd_scalar", &m_hc.words);
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_hc.words,
            &[],
            &mut mem,
            &quad_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![16.5f32.to_bits(); 4],
            "exclude={exclude}"
        );
    }

    // 4. `GetResinfo` exemption alongside `image_atomic_umin` + explicit-LOD `image_sample_l` under narrowed `M`.
    let mimg_w0 = |opcode: u32, dim: u32, dmask: u32| {
        0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8)
    };
    let mimg_w1 = |vdata: u8, vaddr: u8, rsrc: u8| {
        (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16)
    };
    let root24 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(24)], true)
        .expect("root24");
    let binds24: Vec<(u8, crate::spirv::SgprBinding)> = (0..24)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let resinfo_umin = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 4, 128),
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 128 + 5),
        mimg_w0(0x015, 1, 0x1), // image_atomic_umin (has_image_writes = true)
        mimg_w1(6, 4, 16),
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 7, 128),     // mip = 0
        mimg_w0(0x00E, 1, 0xF), // image_get_resinfo (exempt from !has_image_writes!)
        mimg_w1(8, 7, 0),
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, true, 8),
        vop1(0x06, 2, 256 + 2),
        S_MOV_B64_EXEC_S12,
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    let p_ri = build(&resinfo_umin, false);
    emit_fragment_root(&p_ri, &Io::default(), &root24, &binds24)
        .expect("GetResinfo exempt from has_image_writes emits");

    // 5. Explicit-LOD `image_sample_l` (`is_faithful_on` under narrowed faithful `M`, `!has_image_writes`),
    //    verified under non-HelperOff `ExecClass::Unsafe` via `fi:0 quad_perm bc:1`.
    let expl_narrowed = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,        // v2 = px (faithful)
        vopc(0x04, 255, 2), // vcc = 13.0 > px
        13.0f32.to_bits(),
        sop1(0x24, 14, 106), // EXEC = M = WqmWide & vcc (Unsafe class, faithful mask M)
        vop1(0x01, 4, 240),  // u = 0.5 (M-scoped)
        vop1(0x01, 5, 240),  // v = 0.5 (M-scoped)
        vop1(0x01, 6, 128),  // lod = 0.0 (M-scoped)
        mimg_w0(0x027, 1, 0xF), // image_sample_l under narrowed M (`is_faithful_on`!)
        mimg_w1(8, 4, 0) | (2 << 21),
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, false, 8), // fi=0 under M (requires v8 M-faithful!)
        S_MOV_B64_EXEC_S12,
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    let p_ex = build(&expl_narrowed, false);
    emit_fragment_root(&p_ex, &build_bary_io(&p_ex), &root24, &binds24)
        .expect("explicit-LOD sample under narrowed M emits");

    // 6. Negative check: `scc_faithful` on `s_and_saveexec` when `saved` is faithful (`WqmWide`)
    //    while `new_exec` is UNFAITHFUL (`v_mbcnt` compare -> `s_cselect` -> `fi=1` MUST refuse!).
    let bad_saveexec_scc = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        vopc(0xC2, 128, 0),       // vcc = (mbcnt == 0) -> UNFAITHFUL!
        sop1(0x24, 14, 106), // s_and_saveexec_b64 s[14:15], vcc -> saved faithful, new_exec & SCC UNFAITHFUL!
        sop1(0x04, 126, 14), // restore WqmWide EXEC
        sop2(0x0B, 16, 128, 193), // s_cselect_b64 s[16:17], 0, -1 (reads SCC!)
        0xD501_0003,         // v_cndmask_b32 v3, 0, 1.0, s[16:17]
        128 | (242 << 9) | (16 << 18),
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, true, 3),
        S_MOV_B64_EXEC_S12,
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    let _ = s_cbranch_scc0;
    assert_eq!(
        refusal(emit_fragment(&bad_saveexec_scc)),
        "dpp helper lane",
        "s_and_saveexec with unfaithful new_exec must keep SCC unfaithful"
    );
}

#[test]
fn ps3_mandatory_refusals_and_readlane_and_has_mem_writes() {
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let root2 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(2)], false)
        .expect("root2");
    let binds2 = [
        (
            0,
            crate::spirv::SgprBinding::Constant { field: 0, dword: 0 },
        ),
        (
            1,
            crate::spirv::SgprBinding::Constant { field: 0, dword: 1 },
        ),
    ];
    let root24 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(24)], true)
        .expect("root24");
    let binds24: Vec<(u8, crate::spirv::SgprBinding)> = (0..24)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
        .collect();
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let exp0 = |v: [u32; 4]| {
        [
            0xF800_080F,
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let emit_fs = |w: &[u32]| {
        let p = build(w, false);
        emit_fragment_root(&p, &Io::default(), &root0, &[])
    };
    let emit_fs_half0 = |w: &[u32]| {
        let p = build(w, false);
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
        let io = Io {
            inputs: ins,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        emit_fragment_root_with_options(
            &p,
            &io,
            &root0,
            &[],
            &ParamWidths::with_half_rows([0]),
            EmitOptions::default(),
        )
    };

    // 1. Mandatory refusal: 32-bit consumer (`v_add_f32`) reading LO-only half-faithful DPP.
    let half_to_32 = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),
        S_WQM_B64_EXEC_EXEC,
        0xD742_0012,
        0 | (0 << 6) | (0 << 8) | ((256 + 0) << 9),
        0xD75A_0006,
        0 | (0 << 6) | (0 << 8) | ((256 + 1) << 9) | ((256 + 18) << 18),
        vop1(0x01, 7, 0xFA),
        dpp16_ext(0x0B1, 0xF, 0xF, true, true, 6),
        vop2(0x03, 8, 256 + 7, 7),
        S_MOV_B64_EXEC_S12,
        exp0([8, 8, 8, 8])[0],
        exp0([8, 8, 8, 8])[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fs_half0(&half_to_32)), "dpp helper lane");

    // 2. Mandatory refusal: dead / no-export LO-only half DPP (`HalfMask::NONE => FULL`).
    let dead_half = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),
        S_WQM_B64_EXEC_EXEC,
        0xD742_0012,
        0 | (0 << 6) | (0 << 8) | ((256 + 0) << 9),
        0xD75A_0006,
        0 | (0 << 6) | (0 << 8) | ((256 + 1) << 9) | ((256 + 18) << 18),
        vop1(0x01, 7, 0xFA),
        dpp16_ext(0x0B1, 0xF, 0xF, true, true, 6),
        S_MOV_B64_EXEC_S12,
        vop1(0x01, 9, 242),
        exp0([9, 9, 9, 9])[0],
        exp0([9, 9, 9, 9])[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fs_half0(&dead_half)), "dpp helper lane");

    // 3. Mandatory refusal: `bc = 0` (`dpp8 fi=0`) with unfaithful `old_dst` feeding Step 2.
    let bc0_bad_old = [
        S_MOV_B64_S12_EXEC,
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1], // unfaithful v0 = lane index
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 242),     // v4 = faithful 1.0
        vop2(0x13, 0, 0xE9, 4), // Step 1: v_min_u32_dpp v0, v4, v4 dpp8 fi=0 (old_dst=v0 UNFAITHFUL!)
        4 | (0o6745_2301u32 << 8),
        V_MOV_DPP_V2_V0, // Step 2: reads Step 1 dst v0!
        dpp16_ext(0x055, 0xF, 0xF, true, false, 0),
        S_MOV_B64_EXEC_S12,
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fs(&bc0_bad_old)), "dpp helper lane");

    // 4. Mandatory refusal: cross-quad `fi = 0` under `WqmWide` & `Unsafe`.
    let cross_fi0_unsafe = [
        S_WQM_B64_EXEC_EXEC,
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (WqmWide & unfaithful -> Unsafe EXEC)
        vop1(0x01, 4, 242),
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x101, 0xF, 0xF, true, false, 4), // cross-quad row_shl:1 fi:0 under Unsafe
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(emit_fs(&cross_fi0_unsafe)), "dpp helper lane");

    // 5. Mandatory refusal: `has_mem_writes` (`global_store_dword`) rejects `global_load_dword`.
    let mem_write_refusal = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 4, 128),
        vop1(0x01, 5, 242),
        0xDC70_8000, // global_store_dword v4, v5, s[0:1] (`has_mem_writes = true`)
        (5 << 8) | (0 << 16) | 4,
        S_WQM_B64_EXEC_EXEC,
        0xDC30_8000, // global_load_dword v6, v4, s[0:1] (poisoned by has_mem_writes!)
        0x067D_0004,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, true, 6),
        S_MOV_B64_EXEC_S12,
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    let p_mw = build(&mem_write_refusal, false);
    assert_eq!(
        refusal(emit_fragment_root(&p_mw, &Io::default(), &root2, &binds2)),
        "dpp helper lane"
    );

    // 6. Mandatory check: `!meta.has_image_writes` STILL blocks `image_sample` alongside `image_atomic_umin`.
    let sample_with_umin = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 4, 128),
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 128 + 5),
        0xF054_0108, // image_atomic_umin v6, v[4:5], s[16:23] dmask:0x1 dim:2D
        (6 << 8) | (4 << 16) | 4,
        S_WQM_B64_EXEC_EXEC,
        0xF080_0F08, // image_sample v[8:11], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0804,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, true, true, 8),
        S_MOV_B64_EXEC_S12,
        exp0([2, 2, 2, 2])[0],
        exp0([2, 2, 2, 2])[1],
        S_ENDPGM,
    ];
    let p_su = build(&sample_with_umin, false);
    assert_eq!(
        refusal(emit_fragment_root(&p_su, &Io::default(), &root24, &binds24)),
        "dpp helper lane"
    );

    // 7. `readlane_tainted_values` clears taint across `s_and` with a `HelperOff` mask (`exec.rs` fix).
    let readlane_and_helper_off = [
        0xBE8E_047E, // s_mov_b64 s[14:15], exec (HelperOff mask!)
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        vop1(0x02, 16, 256 + 0), // v_readfirstlane_b32 s16, v0 (readlane-tainted!)
        sop2(0x0F, 18, 16, 14),  // s_and_b64 s[18:19], s[16:17], s[14:15] (HelperOff mask!)
        S_ENDPGM,
    ];
    let p_rl = build(&readlane_and_helper_off, false);
    let wqm_rl = crate::spirv::wqm::analyze_wqm(&p_rl, crate::spirv::Stage::Fragment, false)
        .expect("wqm_rl");
    let classes_rl = crate::spirv::helper_lane::FragmentExecClasses::new(&p_rl, &wqm_rl, true);
    let tainted_rl =
        crate::spirv::exec::readlane_tainted_values(&p_rl, |v| classes_rl.is_helper_off(v));
    let s16 = p_rl.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "v_readfirstlane_b32")
        .and_then(|i| i.write(Reg::S(16)))
        .expect("s16");
    let s18 = p_rl.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "s_and_b64")
        .and_then(|i| i.write(Reg::S(18)))
        .expect("s18");
    assert!(
        tainted_rl.contains(&s16),
        "readfirstlane output must be tainted"
    );
    assert!(
        !tainted_rl.contains(&s18),
        "s_and with HelperOff mask clears readfirstlane taint"
    );
}

#[test]
fn ps3_overwritten_half_under_wqm_wide_invalidates_scoped_proof() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let exp0 = |v: [u32; 4]| {
        [
            0xF800_080F,
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let build_bary_io = |p: &Program| -> Io {
        let mut inputs = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                inputs.push((
                    v,
                    Input::Barycentric {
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
    let make_words = |read_hi: bool| -> Vec<u32> {
        let mut w = vec![
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            sop1(0x04, 16, 126), // s[16:17] = WqmWide
            0xC808_0000,         // v2 = px
            0xC809_0001,
            S_MOV_B64_EXEC_S12, // entry EXEC
            vopc(0x14, 255, 2), // v_cmpx_gt_f32 exec, 20.0, v2 -> E1
            20.0f32.to_bits(),
            sop1(0x04, 14, 126), // s[14:15] = E1
            S_WQM_B64_EXEC_EXEC, // Q = s_wqm(E1) (narrowed quad-uniform scope)
            vop1(0x01, 4, 255),  // v4 = f16x2(2.0, 4.0) under Q -> scoped_lo = scoped_hi = Q
            0x4400_4000,
            sop1(0x04, 126, 16), // restore WqmWide EXEC
            0xD765_0005,         // v_mbcnt_lo_u32_b32 v5, -1, 0 (unfaithful!)
            0x0001_00C1,
            vop1(0x06, 5, 256 + 5), // v_cvt_f32_u32 v5, v5 (still unfaithful!)
            vop1(0x0A, 4, 256 + 5), // v_cvt_f16_f32 v4, v5 -> overwrites LO only; HI untouched!
            sop1(0x04, 126, 14),    // EXEC = E1 <= Q
            vop1(0x01, 6, 0xFA),
            dpp16_ext(0x0B1, 0xF, 0xF, true, true, 4), // quad_perm:[1,0,3,2] fi:1 bc:1
        ];
        if read_hi {
            w.extend([0xD58B_0807, 256 + 6]); // v_cvt_f32_f16 v7, v6.hi
        } else {
            w.push(vop1(0x0B, 7, 256 + 6)); // v_cvt_f32_f16 v7, v6.lo
        }
        w.push(S_MOV_B64_EXEC_S12);
        w.extend(exp0([7, 7, 7, 7]));
        w.push(S_ENDPGM);
        w
    };

    // Reading overwritten LO via `fi:1 quad_perm` MUST refuse `dpp helper lane`.
    let p_lo = build(&make_words(false), false);
    assert_eq!(
        refusal(emit_fragment_root(
            &p_lo,
            &build_bary_io(&p_lo),
            &root0,
            &[]
        )),
        "dpp helper lane",
        "overwritten LO under WqmWide must invalidate LO scoped faithfulness"
    );

    // Reading untouched HI via `fi:1 quad_perm` succeeds and preserves 4.0f across helpers.
    let p_hi = build(&make_words(true), false);
    let m_hi = emit_fragment_root(&p_hi, &build_bary_io(&p_hi), &root0, &[])
        .expect("untouched HI retains Q-scoped faithfulness");
    dump_module("ps3_untouched_hi_after_unfaithful_lo", &m_hi.words);
    let quad_lanes = [
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        let out = eval_spirv_stage_wave_images_with(
            &m_hi.words,
            &[],
            &mut mem,
            &quad_lanes,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![4.0f32.to_bits(); 4],
            "untouched HI value mismatch for exclude={exclude}"
        );
    }
}

#[test]
fn half_live_bitwise_extract_perm_align_ubyte_exp_compr_dpp() {
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let s_movk_i32 =
        |sdst: u32, imm: i16| 0xB000_0000 | (sdst << 16) | (u32::from(imm as u16) & 0xFFFF);
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vop3 = |op: u32, vdst: u32, src0: u32, src1: u32, src2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | vdst,
            src0 | (src1 << 9) | (src2 << 18),
        ]
    };
    let p1ll_f16 = |vdst: u32, attr: u32, chan: u32, word: u32, vi: u32| -> [u32; 2] {
        [
            0xD742_0000 | vdst,
            (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9),
        ]
    };
    let p2_f16 =
        |vdst: u32, attr: u32, chan: u32, word: u32, vj: u32, vp1: u32, high: bool| -> [u32; 2] {
            [
                0xD75A_0000 | ((high as u32) << 14) | vdst,
                (attr | (chan << 6) | (word << 8)) | ((256 + vj) << 9) | ((256 + vp1) << 18),
            ]
        };
    let exp_inst = |target: u32, en: u32, v: [u32; 4], compr: bool, done: bool| -> [u32; 2] {
        let w0 = 0xF800_0000 | ((done as u32) << 11) | ((compr as u32) << 10) | (target << 4) | en;
        [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
    };
    let emit_fs_half0 = |w: &[u32]| {
        let p = build(w, false);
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
        let io = Io {
            inputs: ins,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        emit_fragment_root_with_options(
            &p,
            &io,
            &root0,
            &[],
            &ParamWidths::with_half_rows([0]),
            EmitOptions::default(),
        )
    };

    // Helper: produces `v6` (LO-only faithful, HI poisoned by `v_mbcnt`) and `v7`
    // (HI-only faithful, LO poisoned by `v_mbcnt`), plus `v8` (both halves unfaithful).
    let setup_halves = |body: &[u32], exp: [u32; 2]| -> Vec<u32> {
        let mut w = vec![
            S_MOV_B64_S12_EXEC,
            vop1(0x01, 6, 128),
            vop1(0x01, 7, 128),
            S_WQM_B64_EXEC_EXEC,
            0xD765_0008, // v_mbcnt_lo_u32_b32 v8, -1, 0 (unfaithful in v8)
            0x0001_00C1,
            vop1(0x01, 6, 256 + 8), // v6 = unfaithful both halves
            vop1(0x01, 7, 256 + 8), // v7 = unfaithful both halves
        ];
        w.extend(p1ll_f16(20, 0, 0, 0, 0));
        w.extend(p2_f16(6, 0, 0, 0, 1, 20, false)); // v6.lo faithful (px f16), v6.hi unfaithful
        w.extend(p1ll_f16(21, 0, 0, 1, 0));
        w.extend(p2_f16(7, 0, 0, 1, 1, 21, true)); // v7.hi faithful (py f16), v7.lo unfaithful
        w.extend_from_slice(body);
        w.push(S_MOV_B64_EXEC_S12);
        w.extend(exp);
        w.push(S_ENDPGM);
        w
    };

    let dpp_lo_swap = |dst: u32, src: u8| {
        [
            vop1(0x01, dst, 0xFA),
            dpp16_ext(0x0B1, 0xF, 0xF, true, true, src),
        ]
    };
    let quad_lanes = [
        vec![(
            30,
            0,
            [1.0f32.to_bits(), (-1.0f32).to_bits(), 0, 0], // px=1.0h (0x3C00), py=-1.0h (0xBC00)
        )],
        vec![(
            30,
            0,
            [2.0f32.to_bits(), (-2.0f32).to_bits(), 0, 0], // px=2.0h (0x4000), py=-2.0h (0xC000)
        )],
        vec![(30, 0, [1.0f32.to_bits(), (-1.0f32).to_bits(), 0, 0])],
        vec![(30, 0, [2.0f32.to_bits(), (-2.0f32).to_bits(), 0, 0])],
    ];
    let run_wave = |words: &[u32], name: &str| -> Vec<u32> {
        let m = emit_fs_half0(words).unwrap_or_else(|e| panic!("{name} failed: {e:?}"));
        let mut out_0 = None;
        for exclude in [false, true] {
            let mut mem = std::collections::BTreeMap::new();
            let mut imgs = WaveImages::default();
            let out = eval_spirv_stage_wave_images_with(
                &m.words,
                &[],
                &mut mem,
                &quad_lanes,
                &mut imgs,
                FragmentSimConfig {
                    helper_mask: 0b1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            let got = out[&(30, 0)].clone();
            if let Some(prev) = &out_0 {
                assert_eq!(prev, &got, "{name} exclude={exclude}");
            } else {
                out_0 = Some(got);
            }
        }
        out_0.expect("out")
    };
    let assert_emit_ok = |words: &[u32], name: &str| {
        emit_fs_half0(words).unwrap_or_else(|e| panic!("{name} failed: {e:?}"));
    };
    let assert_refused = |words: &[u32], name: &str| {
        assert_eq!(
            refusal(emit_fs_half0(words)),
            "dpp helper lane",
            "{name} must refuse dpp helper lane"
        );
    };

    // 1. `v_and_b32`: literal `0xffff` (backward + forward FULL + in-place), SGPR const, HI `0xffff_0000`,
    //    and negative `0x1_ffff` + non-const mask.
    let mut and_lit = dpp_lo_swap(9, 6).to_vec();
    and_lit.extend([
        vop2(0x1B, 10, 255, 9),
        0x0000_FFFF,
        vop1(0x06, 11, 256 + 10),
    ]);
    let out_and = run_wave(
        &setup_halves(&and_lit, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_and_b32 literal 0xffff",
    );
    assert_eq!(out_and, vec![(0x4000u32 as f32).to_bits(); 4]);

    let mut and_sgpr = vec![sop1(0x03, 14, 255), 0x0000_FFFF];
    and_sgpr.extend(dpp_lo_swap(9, 6));
    and_sgpr.extend([vop2(0x1B, 10, 14, 9), vop1(0x06, 11, 256 + 10)]);
    assert_emit_ok(
        &setup_halves(&and_sgpr, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_and_b32 sgpr 0xffff",
    );

    let mut and_inplace = vec![
        vop2(0x1B, 6, 255, 6), // in-place v6 = v6 & 0xffff -> FULL faithful!
        0x0000_FFFF,
    ];
    and_inplace.extend(dpp_lo_swap(9, 6));
    and_inplace.push(vop1(0x06, 11, 256 + 9));
    assert_emit_ok(
        &setup_halves(
            &and_inplace,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_and_b32 in-place FULL promotion",
    );

    let mut and_hi = dpp_lo_swap(9, 7).to_vec();
    and_hi.extend([
        vop2(0x1B, 10, 255, 9),
        0xFFFF_0000,
        vop1(0x06, 11, 256 + 10),
    ]);
    assert_emit_ok(
        &setup_halves(&and_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_and_b32 0xffff0000 on HI",
    );

    let mut and_cross = dpp_lo_swap(9, 6).to_vec();
    and_cross.extend([
        vop2(0x1B, 10, 255, 9),
        0x0001_FFFF,
        vop1(0x06, 11, 256 + 10),
    ]);
    assert_refused(
        &setup_halves(&and_cross, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_and_b32 0x1ffff on LO",
    );

    let mut and_nonconst = dpp_lo_swap(9, 6).to_vec();
    and_nonconst.extend([vop2(0x1B, 10, 256 + 8, 9), vop1(0x06, 11, 256 + 10)]);
    assert_refused(
        &setup_halves(
            &and_nonconst,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_and_b32 non-const mask",
    );

    // 2. `v_or_b32`: `0xffff_0000` on LO, `0xffff` on HI; negative `0xfffe_0000` on LO, `0xffff_0000` on HI.
    let mut or_lo = dpp_lo_swap(9, 6).to_vec();
    or_lo.extend([
        vop2(0x1C, 10, 255, 9),
        0xFFFF_0000,
        vop1(0x06, 11, 256 + 10),
    ]);
    assert_emit_ok(
        &setup_halves(&or_lo, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_or_b32 0xffff0000 on LO",
    );
    let mut or_hi = dpp_lo_swap(9, 7).to_vec();
    or_hi.extend([
        vop2(0x1C, 10, 255, 9),
        0x0000_FFFF,
        vop1(0x06, 11, 256 + 10),
    ]);
    assert_emit_ok(
        &setup_halves(&or_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_or_b32 0x0000ffff on HI",
    );
    let mut or_bad_lo = dpp_lo_swap(9, 6).to_vec();
    or_bad_lo.extend([
        vop2(0x1C, 10, 255, 9),
        0xFFFE_0000,
        vop1(0x06, 11, 256 + 10),
    ]);
    assert_refused(
        &setup_halves(&or_bad_lo, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_or_b32 0xfffe0000 on LO",
    );
    let mut or_bad_hi = dpp_lo_swap(9, 7).to_vec();
    or_bad_hi.extend([
        vop2(0x1C, 10, 255, 9),
        0xFFFF_0000,
        vop1(0x06, 11, 256 + 10),
    ]);
    assert_refused(
        &setup_halves(&or_bad_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_or_b32 0xffff0000 on HI",
    );

    // 3. `v_xor_b32` / `v_not_b32`: LO-only via `exp compr=1 en=0x1` vs 32-bit refusal.
    let mut xor_lo = dpp_lo_swap(9, 6).to_vec();
    xor_lo.extend([vop2(0x1D, 10, 255, 9), 0x0000_1234]);
    assert_emit_ok(
        &setup_halves(&xor_lo, exp_inst(0, 0x1, [10, 0, 0, 0], true, true)),
        "v_xor_b32 LO + exp compr en=0x1",
    );
    assert_refused(
        &setup_halves(&xor_lo, exp_inst(0, 0xF, [10, 10, 10, 10], false, true)),
        "v_xor_b32 LO + 32-bit exp",
    );
    let mut not_lo = dpp_lo_swap(9, 6).to_vec();
    not_lo.push(vop1(0x37, 10, 256 + 9));
    assert_emit_ok(
        &setup_halves(&not_lo, exp_inst(0, 0x1, [10, 0, 0, 0], true, true)),
        "v_not_b32 LO + exp compr en=0x1",
    );
    assert_refused(
        &setup_halves(&not_lo, exp_inst(0, 0xF, [10, 10, 10, 10], false, true)),
        "v_not_b32 LO + 32-bit exp",
    );

    // 4. `v_lshrrev_b32`, `v_ashrrev_i32`, `v_lshlrev_b32`
    let mut lshr_16 = dpp_lo_swap(9, 7).to_vec();
    lshr_16.extend([vop2(0x16, 10, 128 + 16, 9), vop1(0x06, 11, 256 + 10)]);
    assert_emit_ok(
        &setup_halves(&lshr_16, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshrrev_b32 16 on HI",
    );
    let mut lshr_sgpr = vec![s_movk_i32(14, 16)];
    lshr_sgpr.extend(dpp_lo_swap(9, 7));
    lshr_sgpr.extend([vop2(0x16, 10, 14, 9), vop1(0x06, 11, 256 + 10)]);
    assert_emit_ok(
        &setup_halves(&lshr_sgpr, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshrrev_b32 sgpr 16 on HI",
    );
    let mut lshr_15 = dpp_lo_swap(9, 7).to_vec();
    lshr_15.extend([vop2(0x16, 10, 128 + 15, 9), vop1(0x06, 11, 256 + 10)]);
    assert_refused(
        &setup_halves(&lshr_15, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshrrev_b32 15 on HI",
    );
    let mut lshr_dyn = dpp_lo_swap(9, 7).to_vec();
    lshr_dyn.extend([vop2(0x16, 10, 256 + 8, 9), vop1(0x06, 11, 256 + 10)]);
    assert_refused(
        &setup_halves(&lshr_dyn, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshrrev_b32 non-const shift",
    );

    let mut ashr_16_hi = dpp_lo_swap(9, 7).to_vec();
    ashr_16_hi.extend([vop2(0x18, 10, 128 + 16, 9), vop1(0x05, 11, 256 + 10)]);
    let out_ashr = run_wave(
        &setup_halves(&ashr_16_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_ashrrev_i32 16 on HI",
    );
    // -2.0h is 0xC000 -> sign-extended i32 is -16384 -> f32(-16384.0)
    assert_eq!(out_ashr, vec![(-16384.0f32).to_bits(); 4]);

    let mut ashr_16_lo = dpp_lo_swap(9, 6).to_vec();
    ashr_16_lo.extend([vop2(0x18, 10, 128 + 16, 9), vop1(0x05, 11, 256 + 10)]);
    assert_refused(
        &setup_halves(&ashr_16_lo, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_ashrrev_i32 16 on LO (needs sign bit 31)",
    );
    let mut ashr_15_hi = dpp_lo_swap(9, 7).to_vec();
    ashr_15_hi.extend([vop2(0x18, 10, 128 + 15, 9), vop1(0x05, 11, 256 + 10)]);
    assert_refused(
        &setup_halves(&ashr_15_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_ashrrev_i32 15 on HI",
    );

    let mut lshl_16 = dpp_lo_swap(9, 6).to_vec();
    lshl_16.extend([vop2(0x1A, 10, 128 + 16, 9), vop1(0x06, 11, 256 + 10)]);
    assert_emit_ok(
        &setup_halves(&lshl_16, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshlrev_b32 16 on LO",
    );
    let mut lshl_15 = dpp_lo_swap(9, 6).to_vec();
    lshl_15.extend([vop2(0x1A, 10, 128 + 15, 9), vop1(0x06, 11, 256 + 10)]);
    assert_refused(
        &setup_halves(&lshl_15, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshlrev_b32 15 on LO",
    );

    // 5. `v_bfe_u32` and `v_bfe_i32`
    let mut bfe_u_lo = dpp_lo_swap(9, 6).to_vec();
    bfe_u_lo.extend(vop3(0x148, 10, 256 + 9, 128, 128 + 16));
    bfe_u_lo.push(vop1(0x06, 11, 256 + 10));
    assert_emit_ok(
        &setup_halves(&bfe_u_lo, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfe_u32 (0,16) on LO",
    );
    let mut bfe_u_hi = dpp_lo_swap(9, 7).to_vec();
    bfe_u_hi.extend(vop3(0x148, 10, 256 + 9, 128 + 16, 128 + 16));
    bfe_u_hi.push(vop1(0x06, 11, 256 + 10));
    assert_emit_ok(
        &setup_halves(&bfe_u_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfe_u32 (16,16) on HI",
    );
    let mut bfe_u_w0 = vop3(0x148, 10, 256 + 8, 128, 128).to_vec();
    bfe_u_w0.extend(dpp_lo_swap(9, 10));
    bfe_u_w0.push(vop1(0x06, 11, 256 + 9));
    assert_emit_ok(
        &setup_halves(&bfe_u_w0, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfe_u32 wid=0 promotes FULL",
    );
    let mut bfe_u_cross = dpp_lo_swap(9, 6).to_vec();
    bfe_u_cross.extend(vop3(0x148, 10, 256 + 9, 128 + 8, 128 + 9));
    bfe_u_cross.push(vop1(0x06, 11, 256 + 10));
    assert_refused(
        &setup_halves(
            &bfe_u_cross,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_bfe_u32 (8,9) cross-half",
    );
    let mut bfe_u_dyn = dpp_lo_swap(9, 6).to_vec();
    bfe_u_dyn.extend(vop3(0x148, 10, 256 + 9, 128, 256 + 8));
    bfe_u_dyn.push(vop1(0x06, 11, 256 + 10));
    assert_refused(
        &setup_halves(&bfe_u_dyn, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfe_u32 non-const width",
    );

    let mut bfe_i_lo = dpp_lo_swap(9, 6).to_vec();
    bfe_i_lo.extend(vop3(0x149, 10, 256 + 9, 128, 128 + 16));
    bfe_i_lo.push(vop1(0x05, 11, 256 + 10));
    assert_emit_ok(
        &setup_halves(&bfe_i_lo, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfe_i32 (0,16) on LO",
    );
    let mut bfe_i_hi = dpp_lo_swap(9, 7).to_vec();
    bfe_i_hi.extend(vop3(0x149, 10, 256 + 9, 128 + 16, 128 + 16));
    bfe_i_hi.push(vop1(0x05, 11, 256 + 10));
    assert_emit_ok(
        &setup_halves(&bfe_i_hi, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfe_i32 (16,16) on HI",
    );
    let mut bfe_i_cross = dpp_lo_swap(9, 6).to_vec();
    bfe_i_cross.extend(vop3(0x149, 10, 256 + 9, 128 + 8, 128 + 9));
    bfe_i_cross.push(vop1(0x05, 11, 256 + 10));
    assert_refused(
        &setup_halves(
            &bfe_i_cross,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_bfe_i32 (8,9) cross-half",
    );

    // 6. `v_perm_b32`: bytes 0..3, 4..7, sign-ext 8..11, fill >= 12, and non-const selector.
    let mut perm_ok = dpp_lo_swap(9, 6).to_vec();
    perm_ok.extend(vop3(0x344, 10, 256 + 7, 256 + 9, 255));
    perm_ok.push(0x0C0C_0100); // bytes 0,1 from src1.LO (v9), bytes 2,3 = 0x00
    perm_ok.push(vop1(0x06, 11, 256 + 10));
    let out_perm = run_wave(
        &setup_halves(&perm_ok, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_perm_b32 0x0c0c0100",
    );
    assert_eq!(out_perm, vec![(0x4000u32 as f32).to_bits(); 4]);

    for (sel, swap_hi, label) in [
        (0x0D0D_0706u32, true, "src0.HI + 0xFF"),
        (0x0808_0100u32, false, "sign-ext src1.LO"),
        (0x0B0B_0706u32, true, "sign-ext src0.HI"),
    ] {
        let mut perm_case = dpp_lo_swap(9, if swap_hi { 7 } else { 6 }).to_vec();
        let (s0, s1) = if swap_hi {
            (256 + 9, 256 + 6)
        } else {
            (256 + 7, 256 + 9)
        };
        perm_case.extend(vop3(0x344, 10, s0, s1, 255));
        perm_case.push(sel);
        perm_case.push(vop1(0x06, 11, 256 + 10));
        assert_emit_ok(
            &setup_halves(&perm_case, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
            label,
        );
    }
    for (sel, label) in [
        (0x0C0C_0200u32, "v_perm_b32 reads src1.HI"),
        (0x0C0C_0900u32, "v_perm_b32 sign-ext src1.HI"),
        (0x0C0C_0400u32, "v_perm_b32 reads src0.LO"),
    ] {
        let mut perm_bad = dpp_lo_swap(9, 6).to_vec();
        perm_bad.extend(vop3(0x344, 10, 256 + 7, 256 + 9, 255));
        perm_bad.push(sel);
        perm_bad.extend(dpp_lo_swap(13, 10));
        perm_bad.push(vop1(0x06, 11, 256 + 13));
        assert_refused(
            &setup_halves(&perm_bad, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
            label,
        );
    }
    let mut perm_dyn = dpp_lo_swap(9, 6).to_vec();
    perm_dyn.extend(vop3(0x344, 10, 256 + 7, 256 + 9, 256 + 8));
    perm_dyn.push(vop1(0x06, 11, 256 + 10));
    assert_refused(
        &setup_halves(&perm_dyn, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_perm_b32 non-const selector",
    );

    // 7. `v_alignbit_b32` and `v_alignbyte_b32`: `(v6 << 16) | v7.HI`
    let mut alignbit_ok = dpp_lo_swap(9, 6).to_vec();
    alignbit_ok.extend(vop3(0x14E, 10, 256 + 9, 256 + 7, 128 + 16));
    alignbit_ok.push(vop1(0x06, 11, 256 + 10));
    assert_emit_ok(
        &setup_halves(
            &alignbit_ok,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_alignbit_b32 16",
    );
    let mut alignbyte_ok = dpp_lo_swap(9, 6).to_vec();
    alignbyte_ok.extend(vop3(0x14F, 10, 256 + 9, 256 + 7, 128 + 2));
    let out_align = run_wave(
        &setup_halves(
            &alignbyte_ok,
            exp_inst(0, 0xF, [10, 10, 10, 10], true, true),
        ),
        "v_alignbyte_b32 2",
    );
    assert_eq!(
        out_align,
        vec![
            (-1.0f32).to_bits(),
            2.0f32.to_bits(),
            (-1.0f32).to_bits(),
            2.0f32.to_bits(),
        ]
    );
    let mut alignbit_bad = dpp_lo_swap(9, 6).to_vec();
    alignbit_bad.extend(vop3(0x14E, 10, 256 + 7, 256 + 9, 128 + 8));
    alignbit_bad.push(vop1(0x06, 11, 256 + 10));
    assert_refused(
        &setup_halves(
            &alignbit_bad,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_alignbit_b32 8 cross-half on src1",
    );
    let mut alignbit_bad_fwd = dpp_lo_swap(9, 6).to_vec();
    alignbit_bad_fwd.extend(vop3(0x14E, 10, 256 + 9, 256 + 7, 128 + 8));
    alignbit_bad_fwd.extend(dpp_lo_swap(13, 10));
    alignbit_bad_fwd.push(vop1(0x06, 11, 256 + 13));
    assert_refused(
        &setup_halves(
            &alignbit_bad_fwd,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_alignbit_b32 8 forward unfaithful src1.LO",
    );
    let mut alignbyte_bad = dpp_lo_swap(9, 6).to_vec();
    alignbyte_bad.extend(vop3(0x14F, 10, 256 + 7, 256 + 9, 128 + 1));
    alignbyte_bad.push(vop1(0x06, 11, 256 + 10));
    assert_refused(
        &setup_halves(
            &alignbyte_bad,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_alignbyte_b32 1 cross-half on src1",
    );

    // 8. `v_bfi_b32`, `v_and_or_b32`, `v_lshl_or_b32`
    let mut bfi_ok = dpp_lo_swap(9, 6).to_vec();
    bfi_ok.extend(vop3(0x14A, 10, 255, 256 + 9, 256 + 7));
    bfi_ok.push(0x0000_FFFF);
    bfi_ok.push(vop1(0x06, 11, 256 + 10));
    assert_emit_ok(
        &setup_halves(&bfi_ok, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfi_b32 0xffff",
    );
    let mut bfi_bad = dpp_lo_swap(9, 6).to_vec();
    bfi_bad.extend(vop3(0x14A, 10, 255, 256 + 9, 256 + 7));
    bfi_bad.push(0x0001_FFFF);
    bfi_bad.push(vop1(0x06, 11, 256 + 10));
    assert_refused(
        &setup_halves(&bfi_bad, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_bfi_b32 0x1ffff cross-half",
    );

    let mut and_or_ok = dpp_lo_swap(9, 6).to_vec();
    and_or_ok.extend(vop3(0x371, 10, 256 + 9, 255, 128));
    and_or_ok.push(0x0000_FFFF);
    and_or_ok.extend(dpp_lo_swap(13, 10));
    and_or_ok.push(vop1(0x06, 11, 256 + 13));
    assert_emit_ok(
        &setup_halves(&and_or_ok, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_and_or_b32 (v_lo & 0xffff) | 0",
    );
    let mut and_or_bad = dpp_lo_swap(9, 6).to_vec();
    and_or_bad.extend(vop3(0x371, 10, 256 + 9, 255, 256 + 8));
    and_or_bad.push(0x0000_FFFF);
    and_or_bad.extend(dpp_lo_swap(13, 10));
    and_or_bad.push(vop1(0x06, 11, 256 + 13));
    assert_refused(
        &setup_halves(&and_or_bad, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_and_or_b32 unfaithful src2",
    );

    let mut lshl_or_ok = dpp_lo_swap(9, 6).to_vec();
    lshl_or_ok.extend([vop2(0x1B, 12, 255, 6), 0x0000_FFFF]); // v12 = FULL faithful
    lshl_or_ok.extend(vop3(0x36F, 10, 256 + 9, 128 + 16, 256 + 12));
    lshl_or_ok.extend(dpp_lo_swap(13, 10));
    lshl_or_ok.push(vop1(0x06, 11, 256 + 13));
    assert_emit_ok(
        &setup_halves(&lshl_or_ok, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_lshl_or_b32 (v_lo << 16) | full",
    );
    let mut lshl_or_bad = dpp_lo_swap(9, 6).to_vec();
    lshl_or_bad.extend(vop3(0x36F, 10, 256 + 9, 128 + 16, 256 + 6));
    lshl_or_bad.extend(dpp_lo_swap(13, 10));
    lshl_or_bad.push(vop1(0x06, 11, 256 + 13));
    assert_refused(
        &setup_halves(
            &lshl_or_bad,
            exp_inst(0, 0xF, [11, 11, 11, 11], false, true),
        ),
        "v_lshl_or_b32 must keep src2.HI demand",
    );

    // 9. `v_cvt_f32_ubyte0..3`
    let mut ub1_ok = dpp_lo_swap(9, 6).to_vec();
    ub1_ok.push(vop1(0x12, 11, 256 + 9)); // v_cvt_f32_ubyte1 -> byte 1 of 0x4000 = 0x40 (64.0)
    let out_ub1 = run_wave(
        &setup_halves(&ub1_ok, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_cvt_f32_ubyte1 on LO",
    );
    assert_eq!(out_ub1, vec![64.0f32.to_bits(); 4]);

    let mut ub3_ok = dpp_lo_swap(9, 7).to_vec();
    ub3_ok.push(vop1(0x14, 11, 256 + 9));
    assert_emit_ok(
        &setup_halves(&ub3_ok, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_cvt_f32_ubyte3 on HI",
    );
    let mut ub2_bad = dpp_lo_swap(9, 6).to_vec();
    ub2_bad.push(vop1(0x13, 11, 256 + 9));
    assert_refused(
        &setup_halves(&ub2_bad, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_cvt_f32_ubyte2 on LO-only",
    );
    let mut ub0_bad = dpp_lo_swap(9, 7).to_vec();
    ub0_bad.push(vop1(0x11, 11, 256 + 9));
    assert_refused(
        &setup_halves(&ub0_bad, exp_inst(0, 0xF, [11, 11, 11, 11], false, true)),
        "v_cvt_f32_ubyte0 on HI-only",
    );

    // 10. `exp compr=1` partial channel enables (`en=0x1`, `en=0x2`, `en=0x9` vs `en=0x3`, `en=0x2` on LO)
    let exp_c_pair = dpp_lo_swap(9, 6);
    let exp_c_hi = dpp_lo_swap(10, 7);
    let mut exp_c_words = exp_c_pair.to_vec();
    exp_c_words.extend_from_slice(&exp_c_hi);
    let out_exp_c = run_wave(
        &setup_halves(&exp_c_words, exp_inst(0, 0x9, [9, 10, 0, 0], true, true)),
        "exp compr=1 en=0x9 (v9.LO + v10.HI)",
    );
    assert_eq!(out_exp_c, vec![2.0f32.to_bits(), 0, 0, (-2.0f32).to_bits()]);
    assert_emit_ok(
        &setup_halves(&exp_c_hi, exp_inst(0, 0x2, [10, 0, 0, 0], true, true)),
        "exp compr=1 en=0x2 on HI",
    );
    assert_refused(
        &setup_halves(&exp_c_pair, exp_inst(0, 0x3, [9, 0, 0, 0], true, true)),
        "exp compr=1 en=0x3 on LO-only",
    );
    assert_refused(
        &setup_halves(&exp_c_pair, exp_inst(0, 0x2, [9, 0, 0, 0], true, true)),
        "exp compr=1 en=0x2 on LO-only",
    );
}

#[test]
fn v_interp_p1lv_f16_single_half_src2_and_refusals() {
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let p1ll_f16 = |vdst: u32, attr: u32, chan: u32, word: u32, vi: u32| -> [u32; 2] {
        [
            0xD742_0000 | vdst,
            (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9),
        ]
    };
    let p1lv_f16 = |vdst: u32, attr: u32, chan: u32, word: u32, vi: u32, vp0: u32| -> [u32; 2] {
        [
            0xD743_0000 | vdst,
            (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9) | ((256 + vp0) << 18),
        ]
    };
    let p2_f16 =
        |vdst: u32, attr: u32, chan: u32, word: u32, vj: u32, vp1: u32, high: bool| -> [u32; 2] {
            [
                0xD75A_0000 | ((high as u32) << 14) | vdst,
                (attr | (chan << 6) | (word << 8)) | ((256 + vj) << 9) | ((256 + vp1) << 18),
            ]
        };
    let exp_inst = |target: u32, en: u32, v: [u32; 4], compr: bool, done: bool| -> [u32; 2] {
        let w0 = 0xF800_0000 | ((done as u32) << 11) | ((compr as u32) << 10) | (target << 4) | en;
        [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
    };

    let build_io = |p: &Program| -> Io {
        let mut inputs = Vec::new();
        for reg in [0u8, 1] {
            if let Some(&(_, v)) = p.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
                inputs.push((
                    v,
                    Input::Barycentric {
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
    let widths_raw = ParamWidths::with_half_rows([0]).with_raw_barycentrics(true);

    // Build shader where `v6` has ONLY `p0_hi` half faithful (the other half poisoned by `v_mbcnt`)
    // and `v_interp_p1lv_f16` reads `v6` at `p1lv_hi` (matching or mismatched) -> `v_interp_p2_f16` ->
    // `v_mov_b32_dpp` -> `v_cvt_f32_f16` -> `exp`.
    let make_p1lv_dpp = |p0_hi: bool, p1lv_hi: bool, in_place: bool| -> Vec<u32> {
        let vp1_reg = if in_place { 6 } else { 7 };
        let mut w = vec![
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            0xD765_0008, // v_mbcnt_lo_u32_b32 v8, -1, 0 (unfaithful)
            0x0001_00C1,
            vop1(0x01, 6, 256 + 8), // v6 unfaithful on both halves
            vop1(0x01, 9, 256 + 8), // v9 unfaithful on both halves
        ];
        w.extend(p1ll_f16(20, 0, 0, u32::from(p0_hi), 0));
        w.extend(p2_f16(6, 0, 0, u32::from(p0_hi), 1, 20, p0_hi));
        w.extend(p1lv_f16(vp1_reg, 0, 0, u32::from(p1lv_hi), 0, 6));
        w.extend(p2_f16(9, 0, 0, u32::from(p1lv_hi), 1, vp1_reg, p1lv_hi));
        w.extend([
            vop1(0x01, 10, 0xFA),
            dpp16_ext(0x0B1, 0xF, 0xF, true, true, 9), // quad_perm:[1,0,3,2] fi:1 bc:1
        ]);
        if p1lv_hi {
            w.extend([0xD58B_080B, 256 + 10]); // v_cvt_f32_f16 v11, v10.hi
        } else {
            w.push(vop1(0x0B, 11, 256 + 10)); // v_cvt_f32_f16 v11, v10.lo
        }
        w.push(S_MOV_B64_EXEC_S12);
        w.extend(exp_inst(0, 0xF, [11, 11, 11, 11], false, true));
        w.push(S_ENDPGM);
        w
    };

    // 1. Positive: LO-only P0 -> `v_interp_p1lv_f16` (word=0), HI-only P0 -> (word=1),
    //    and in-place `vdst == src[2]` (`v6`).
    for (p0_hi, p1lv_hi, in_place, label) in [
        (false, false, false, "LO P0 -> p1lv word=0"),
        (true, true, false, "HI P0 -> p1lv word=1"),
        (false, false, true, "LO P0 -> p1lv word=0 in-place"),
    ] {
        let words = make_p1lv_dpp(p0_hi, p1lv_hi, in_place);
        let prog = build(&words, false);
        let module = emit_fragment_root_with_options(
            &prog,
            &build_io(&prog),
            &root0,
            &[],
            &widths_raw,
            EmitOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{label} failed: {e:?}"));

        let lane_inputs = |i: f32, j: f32, p0: f32, p1: f32, p2: f32| {
            let mut row0 = [99.0f32.to_bits(), 99.0f32.to_bits(), 0, 0];
            let mut row1 = [99.0f32.to_bits(), 99.0f32.to_bits(), 0, 0];
            let mut row2 = [99.0f32.to_bits(), 99.0f32.to_bits(), 0, 0];
            row0[usize::from(p1lv_hi)] = p0.to_bits();
            row1[usize::from(p1lv_hi)] = p1.to_bits();
            row2[usize::from(p1lv_hi)] = p2.to_bits();
            vec![
                (
                    11,
                    5286,
                    [(1.0 - i - j).to_bits(), i.to_bits(), j.to_bits(), 0],
                ),
                (30, 0, row0),
                (30, 0, row1),
                (30, 0, row2),
            ]
        };
        let quad = [
            lane_inputs(0.25, 0.25, 1.0, 5.0, 9.0), // 1 + 0.25*4 + 0.25*8 = 4.0
            lane_inputs(0.50, 0.25, 1.0, 5.0, 9.0), // 1 + 0.50*4 + 0.25*8 = 5.0
            lane_inputs(0.25, 0.50, 1.0, 5.0, 9.0), // 1 + 0.25*4 + 0.50*8 = 6.0
            lane_inputs(0.50, 0.50, 1.0, 5.0, 9.0), // 1 + 0.50*4 + 0.50*8 = 7.0
        ];
        // Lane 0 reads lane 1: P0_from_p2 = 5.0; p1lv+p2 = 5.0 + 0.5*(5-1) + 0.25*(9-1) = 9.0!
        for exclude in [false, true] {
            let mut mem = std::collections::BTreeMap::new();
            let mut imgs = WaveImages::default();
            let out = eval_spirv_stage_wave_images_with(
                &module.words,
                &[],
                &mut mem,
                &quad,
                &mut imgs,
                FragmentSimConfig {
                    helper_mask: 0b1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                out[&(30, 0)],
                vec![9.0f32.to_bits(); 4],
                "{label} exclude={exclude}"
            );
        }
    }

    // 2. Negative: mismatched half (`p0_hi != p1lv_hi`) MUST refuse `"dpp helper lane"`.
    for (p0_hi, p1lv_hi, label) in [
        (false, true, "LO P0 -> p1lv word=1"),
        (true, false, "HI P0 -> p1lv word=0"),
    ] {
        let words = make_p1lv_dpp(p0_hi, p1lv_hi, false);
        let prog = build(&words, false);
        assert_eq!(
            refusal(emit_fragment_root_with_options(
                &prog,
                &build_io(&prog),
                &root0,
                &[],
                &widths_raw,
                EmitOptions::default(),
            )),
            "dpp helper lane",
            "{label} must refuse"
        );
    }

    // 3. `HalfLive` `Operand::Attr { high }` check (`undefined input register` when `v6.hi` is
    //    written and `v6.lo` is an undefined input VGPR): `word=1` passes, `word=0` refuses.
    let widths_undef = widths_raw.with_hardware_vgprs(8);
    let make_undef_p1lv = |p1lv_hi: bool| -> Vec<u32> {
        let mut w = vec![
            0xD58A_4006, // v_cvt_f16_f32 v6.hi, 1.0 (`op_sel:[0,0,0,1]`, leaves v6.lo untouched!)
            242,
        ];
        w.extend(p1lv_f16(7, 0, 0, u32::from(p1lv_hi), 0, 6));
        w.extend(p2_f16(7, 0, 0, u32::from(p1lv_hi), 1, 7, false));
        w.push(vop1(0x0B, 8, 256 + 7));
        w.extend(exp_inst(0, 0xF, [8, 8, 8, 8], false, true));
        w.push(S_ENDPGM);
        w
    };
    let p_undef_hi = build(&make_undef_p1lv(true), false);
    emit_fragment_root_with_options(
        &p_undef_hi,
        &build_io(&p_undef_hi),
        &root0,
        &[],
        &widths_undef,
        EmitOptions::default(),
    )
    .expect("p1lv word=1 reads only defined v6.hi");

    let p_undef_lo = build(&make_undef_p1lv(false), false);
    assert_eq!(
        refusal(emit_fragment_root_with_options(
            &p_undef_lo,
            &build_io(&p_undef_lo),
            &root0,
            &[],
            &widths_undef,
            EmitOptions::default(),
        )),
        "undefined input register",
        "p1lv word=0 reads undefined v6.lo"
    );
}

#[test]
fn dpp_masked_mov_not_inferred_as_const() {
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let global_store_v4 = |vdata: u32| -> [u32; 2] { [0xDC70_8000, (vdata << 8) | 4] };

    let make_words = |via_copy: bool, via_readlane: bool| -> Vec<u32> {
        let mut w = vec![
            V_LSHLREV_V4_2_V0,
            // v1 = 0x5555_0000; v1.lo = 2.0f16 (0x4000) -> v1 = 0x5555_4000 on all lanes
            vop1(0x01, 1, 255),
            0x5555_0000,
            0xD58A_0001, // v_cvt_f16_f32 v1.lo, 2.0
            244,
            // v2 = -1, v5 = 0xffff, then masked DPP move row_mask:0x1 -> row 1 keeps -1
            V_MOV_V2_FILL,
            vop1(0x01, 5, 255),
            0x0000_FFFF,
            V_MOV_DPP_V2_V0, // v_mov_b32_dpp v2, v5 (src0 in dpp16_ext)
            dpp16_ext(0xE4, 0x1, 0xF, false, false, 5),
        ];
        let mask_reg = if via_readlane {
            w.extend([
                vop1(0x02, 6, 256 + 2), // v_readfirstlane_b32 s? wait: vop1(0x02) -> v_readfirstlane s6, v2
                sop1(0x03, 7, 6),       // s_mov_b32 s7, s6
                vop1(0x01, 6, 7),       // v_mov_b32 v6, s7
            ]);
            6
        } else if via_copy {
            w.push(vop1(0x01, 6, 256 + 2)); // v_mov_b32 v6, v2
            6
        } else {
            2
        };
        w.push(vop2(0x1B, 3, 256 + 1, mask_reg)); // v_and_b32 v3, v1, mask_reg
        w.extend(global_store_v4(3));
        w.push(S_ENDPGM);
        w
    };

    for (via_copy, via_readlane, label) in [
        (false, false, "direct masked v_mov_b32_dpp"),
        (true, false, "copy of masked v_mov_b32_dpp"),
        (false, true, "v_readfirstlane copy of masked v_mov_b32_dpp"),
    ] {
        let words = make_words(via_copy, via_readlane);
        let prog = build(&words, false);
        assert!(
            !super::exec::program_uses_exec(&prog),
            "{label}: shader never changes or tests EXEC"
        );
        let const_u32 = super::exec::collect_const_u32(&prog, false);
        let half_live =
            super::half_live::HalfLive::build(&prog, false, &HashSet::new(), &HashSet::new());

        let insts = &prog.blocks[0].insts;
        let dpp_dst = insts
            .iter()
            .find(|i| i.name() == "v_mov_b32" && super::exec::dpp_of(i).is_some())
            .and_then(|i| {
                i.writes
                    .iter()
                    .find(|(r, _)| *r == Reg::V(2))
                    .map(|&(_, v)| v)
            })
            .expect("dpp dst");
        assert!(
            !const_u32.contains_key(&dpp_dst),
            "{label}: DPP-derived VGPR must not be in const_u32"
        );

        let partial_inst = insts
            .iter()
            .find(|i| i.name() == "v_cvt_f16_f32")
            .expect("partial write v1.lo");
        let partial_val = partial_inst
            .writes
            .iter()
            .find(|(r, _)| *r == Reg::V(1))
            .map(|&(_, v)| v)
            .expect("v1 partial val");
        assert!(
            !half_live.kept_half_dead_write(partial_inst, 1, partial_val),
            "{label}: kept_half_dead MUST be false because v1.hi is live on row 1"
        );

        let (_, out) = run_compute(&words, false, 32);
        if via_readlane {
            // lane 0 has 0xffff -> readfirstlane broadcasts 0xffff to all lanes
            assert_eq!(out, vec![0x0000_4000; 32], "{label}");
        } else {
            let mut expected = vec![0x0000_4000; 16];
            expected.extend([0x5555_4000; 16]);
            assert_eq!(out, expected, "{label}");
        }
    }
}

#[test]
fn readonly_resource_provenance_self_write_revocation_and_validation() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let smem = |op: u32, sdata: u32, sbase: u32, soffset: u32, imm: i32| {
        [
            0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
            (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
        ]
    };
    let buf_load = |vdata: u32, vaddr: u32, rsrc: u32| {
        [
            0xE030_0000,
            (125 << 24) | ((rsrc >> 2) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let buf_store = |vdata: u32, vaddr: u32, rsrc: u32| {
        [
            0xE070_0000,
            (125 << 24) | ((rsrc >> 2) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let glob_load =
        |vdata: u32, vaddr: u32, saddr: u32| [0xDC30_8000, (vdata << 24) | (saddr << 16) | vaddr];
    let glob_store =
        |vaddr: u32, vdata: u32, saddr: u32| [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr];
    let img_load = |vdata: u32, vaddr: u32, rsrc: u32, dim: u32| {
        [
            0xF000_0100 | (dim << 3),
            ((rsrc >> 2) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let img_store = |vdata: u32, vaddr: u32, rsrc: u32, dim: u32| {
        [
            0xF020_0100 | (dim << 3),
            ((rsrc >> 2) << 16) | (vdata << 8) | vaddr,
        ]
    };
    let assert_refused =
        |res: Result<SpirvModule, ShaderError>, expected: &'static str, label: &str| match res {
            Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, expected, "{label}"),
            other => panic!("{label}: expected Unsupported({expected:?}), got {other:?}"),
        };
    let emit_frag =
        |words: &[u32], root: &RootBlock, bindings: &[(u8, SgprBinding)], opts: EmitOptions| {
            let prog = build(words, false);
            emit_fragment_root_with_options(
                &prog,
                &Io::default(),
                root,
                bindings,
                &ParamWidths::default(),
                opts,
            )
        };

    // 1. `setup.rs` validation (`"readonly resource"`).
    let valid_root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Table(1),
            RootShape::Constants(4),
        ],
        false,
    )
    .unwrap();
    let base_frag = [0xF800_180F, 0x0000_0000, S_ENDPGM];
    for (bad, label) in [
        (
            ReadOnlyResource::RootDescriptor { field: 9 },
            "oob root desc",
        ),
        (
            ReadOnlyResource::RootDescriptor { field: 1 },
            "wrong shape for root desc",
        ),
        (
            ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 0,
                bytes: 16,
            },
            "wrong shape for table",
        ),
        (
            ReadOnlyResource::TableRange {
                field: 1,
                range: 1,
                offset: 0,
                bytes: 16,
            },
            "table range out of bounds",
        ),
        (
            ReadOnlyResource::TableRange {
                field: 1,
                range: 0,
                offset: 0,
                bytes: 0,
            },
            "zero bytes table",
        ),
        (
            ReadOnlyResource::TableRange {
                field: 1,
                range: 0,
                offset: u32::MAX,
                bytes: 1,
            },
            "overflow table",
        ),
        (
            ReadOnlyResource::RootPointer {
                field: 0,
                lo_dword: 0,
            },
            "wrong shape for root ptr",
        ),
        (
            ReadOnlyResource::RootPointer {
                field: 2,
                lo_dword: 3,
            },
            "root ptr past count",
        ),
        (
            ReadOnlyResource::RootPointer {
                field: 2,
                lo_dword: u32::MAX,
            },
            "root ptr u32 overflow",
        ),
    ] {
        assert_refused(
            emit_frag(
                &base_frag,
                &valid_root,
                &[],
                EmitOptions::default().with_readonly_resources([bad]),
            ),
            "readonly resource",
            label,
        );
    }
    // Legacy compute mode refuses field-referencing `ReadOnlyResource`.
    let legacy_cs = build(&[S_ENDPGM], false);
    assert_refused(
        emit_compute_with_options(
            &legacy_cs,
            &Io::default(),
            2,
            [32, 1, 1],
            0,
            EmitOptions::default()
                .with_readonly_resources([ReadOnlyResource::RootDescriptor { field: 0 }]),
        ),
        "readonly resource",
        "legacy compute root descriptor",
    );

    // 2. `RootDescriptor`: read from field 0 + write to field 1 alongside `fi=1` quad DPP.
    let ro_desc_root =
        RootBlock::layout(&[RootShape::Descriptor, RootShape::Descriptor], false).unwrap();
    let ro_desc_binds: Vec<(u8, SgprBinding)> = (0..4)
        .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
        .chain((0..4).map(|d| (4 + d as u8, SgprBinding::Descriptor { field: 1, dword: d })))
        .collect();
    let mut ro_desc_words = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 0, 128)];
    ro_desc_words.extend(buf_load(2, 0, 0)); // buffer_load_dword v2, v0, s[0:3], null
    ro_desc_words.extend(buf_store(2, 0, 4)); // buffer_store_dword v2, v0, s[4:7], null
    ro_desc_words.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    // Default EmitOptions refuses; ReadOnlyResource::RootDescriptor { field: 0 } passes and executes!
    assert_refused(
        emit_frag(
            &ro_desc_words,
            &ro_desc_root,
            &ro_desc_binds,
            EmitOptions::default(),
        ),
        "dpp helper lane",
        "default conservative buffer_load + buffer_store",
    );
    // SampledImagesDisjointFromStorageWrites does NOT exempt buffer_load!
    assert_refused(
        emit_frag(
            &ro_desc_words,
            &ro_desc_root,
            &ro_desc_binds,
            EmitOptions::default().with_readonly_resources([
                ReadOnlyResource::SampledImagesDisjointFromStorageWrites,
            ]),
        ),
        "dpp helper lane",
        "SampledImagesDisjoint does not exempt buffer_load",
    );
    let ro_desc_mod = emit_frag(
        &ro_desc_words,
        &ro_desc_root,
        &ro_desc_binds,
        EmitOptions::default()
            .with_readonly_resources([ReadOnlyResource::RootDescriptor { field: 0 }]),
    )
    .expect("RootDescriptor field 0 read-only");
    let mut mem = std::collections::BTreeMap::new();
    const BUF0: u64 = 0x1_0000_1000;
    const BUF1: u64 = 0x1_0000_2000;
    mem.insert(BUF0, 0x3F80_0000u32);
    let push_desc = [
        BUF0 as u32,
        (BUF0 >> 32) as u32,
        16,
        0,
        BUF1 as u32,
        (BUF1 >> 32) as u32,
        16,
        0,
    ];
    let mut imgs = WaveImages::default();
    let out_desc = eval_spirv_stage_wave_images_with(
        &ro_desc_mod.words,
        &push_desc,
        &mut mem,
        &[vec![], vec![], vec![], vec![]],
        &mut imgs,
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(out_desc[&(30, 0)], vec![0x3F80_0000; 4]);

    // 3. Self-write revocation on RootDescriptor (direct + via s_mov copy + via s_add_u32 tamper)
    let mut self_write_words = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        sop1(0x03, 8, 0),
        sop1(0x03, 9, 1),
        sop1(0x03, 10, 2),
        sop1(0x03, 11, 3),
    ];
    self_write_words.extend(buf_load(2, 0, 0));
    self_write_words.extend(buf_store(2, 0, 8)); // writes through copied RootDescriptor 0!
    self_write_words.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &self_write_words,
            &ro_desc_root,
            &ro_desc_binds,
            EmitOptions::default()
                .with_readonly_resources([ReadOnlyResource::RootDescriptor { field: 0 }]),
        ),
        "dpp helper lane",
        "self-write revocation on RootDescriptor copy",
    );

    // Arithmetic modification of V# kills provenance.
    let mut arith_vsharp_words = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        sop2(0x00, 8, 0, 128 + 4), // s_add_u32 s8, s0, 4 (kills provenance!)
        sop1(0x03, 9, 1),
        sop1(0x03, 10, 2),
        sop1(0x03, 11, 3),
    ];
    arith_vsharp_words.extend(buf_load(2, 0, 8));
    arith_vsharp_words.extend(buf_store(2, 0, 4));
    arith_vsharp_words.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &arith_vsharp_words,
            &ro_desc_root,
            &ro_desc_binds,
            EmitOptions::default()
                .with_readonly_resources([ReadOnlyResource::RootDescriptor { field: 0 }]),
        ),
        "dpp helper lane",
        "arithmetic-modified V# kills provenance",
    );

    // 4. `s_cselect_b64` / frankendescriptor test: same SCC across all 4 dwords passes; different SCCs refuse!
    let mut cselect_ok = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        0xBF06_8000,          // s_cmp_eq_u32 s0, 0
        sop2(0x0B, 8, 0, 4),  // s_cselect_b64 s[8:9], s[0:1], s[4:5]
        sop2(0x0B, 10, 2, 6), // s_cselect_b64 s[10:11], s[2:3], s[6:7]
    ];
    cselect_ok.extend(buf_load(2, 0, 8));
    cselect_ok.extend(buf_store(2, 0, 4));
    cselect_ok.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &cselect_ok,
            &ro_desc_root,
            &ro_desc_binds,
            EmitOptions::default().with_readonly_resources([
                ReadOnlyResource::RootDescriptor { field: 0 },
                ReadOnlyResource::RootDescriptor { field: 1 },
            ]),
        ),
        "dpp helper lane",
        "self-write on field 1 must revoke field 1",
    );
    // Use a 3rd descriptor field 2 as the write target so fields 0 and 1 are both read-only!
    let three_desc_root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Descriptor,
        ],
        false,
    )
    .unwrap();
    let three_desc_binds: Vec<(u8, SgprBinding)> = (0..4)
        .map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d }))
        .chain((0..4).map(|d| (4 + d as u8, SgprBinding::Descriptor { field: 1, dword: d })))
        .chain((0..4).map(|d| (16 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })))
        .collect();
    let mut cselect_3_ok = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        sop2(0x0B, 8, 0, 4),
        sop2(0x0B, 10, 2, 6),
    ];
    cselect_3_ok.extend(buf_load(2, 0, 8));
    cselect_3_ok.extend(buf_store(2, 0, 16));
    cselect_3_ok.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    emit_frag(
        &cselect_3_ok,
        &three_desc_root,
        &three_desc_binds,
        EmitOptions::default().with_readonly_resources([
            ReadOnlyResource::RootDescriptor { field: 0 },
            ReadOnlyResource::RootDescriptor { field: 1 },
        ]),
    )
    .expect("same-SCC s_cselect between two read-only RootDescriptors");

    let mut franken_cselect = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        sop2(0x0B, 8, 0, 4),
        0xBF06_8004, // DIFFERENT s_cmp_eq_u32 s4, 0
        sop2(0x0B, 10, 2, 6),
    ];
    franken_cselect.extend(buf_load(2, 0, 8));
    franken_cselect.extend(buf_store(2, 0, 16));
    franken_cselect.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &franken_cselect,
            &three_desc_root,
            &three_desc_binds,
            EmitOptions::default().with_readonly_resources([
                ReadOnlyResource::RootDescriptor { field: 0 },
                ReadOnlyResource::RootDescriptor { field: 1 },
            ]),
        ),
        "dpp helper lane",
        "different-SCC frankendescriptor s_cselect must refuse",
    );

    // 5. `TableRange`: static offset + `s_add_u32`/`s_addc_u32` vs out-of-range vs overlap revocation vs Heap.
    let tbl_root =
        RootBlock::layout(&[RootShape::Table(1), RootShape::Constants(1)], false).unwrap();
    let tbl_binds = vec![
        (0, SgprBinding::TableLo { field: 0, range: 0 }),
        (1, SgprBinding::TableHi { field: 0, range: 0 }),
        (2, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    let make_tbl_words =
        |load_imm: i32, add_ptr: u32, dyn_soff: bool, store_imm: i32| -> Vec<u32> {
            let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 0, 128)];
            if add_ptr != 0 {
                w.push(sop2(0x00, 14, 0, 128 + add_ptr)); // s_add_u32 s14, s0, add_ptr
                w.push(sop2(0x04, 15, 1, 128)); // s_addc_u32 s15, s1, 0
                w.extend(smem(2, 4, 14, if dyn_soff { 2 } else { 125 }, load_imm));
            } else {
                w.extend(smem(2, 4, 0, if dyn_soff { 2 } else { 125 }, load_imm));
            }
            w.extend(smem(2, 8, 0, 125, store_imm));
            w.extend(buf_load(2, 0, 4));
            w.extend(buf_store(2, 0, 8));
            w.extend([
                S_AND_B64_EXEC_EXEC_S12,
                V_MOV_DPP_V2_V0,
                dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
                0xF800_180F,
                0x0202_0202,
                S_ENDPGM,
            ]);
            w
        };
    // Positive: TablePtr + 16 + imm 0 -> [16, 32) inside TableRange [16, 48), store at [48, 64).
    emit_frag(
        &make_tbl_words(0, 16, false, 48),
        &tbl_root,
        &tbl_binds,
        EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
            field: 0,
            range: 0,
            offset: 16,
            bytes: 32,
        }]),
    )
    .expect("TableRange with s_add+s_addc");
    // Out-of-range: load at [36, 52) extends past [16, 48).
    assert_refused(
        emit_frag(
            &make_tbl_words(20, 16, false, 64),
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 16,
                bytes: 32,
            }]),
        ),
        "dpp helper lane",
        "TableRange partial OOB load",
    );
    // Dynamic soffset (non-const s2) -> Unknown -> refused.
    assert_refused(
        emit_frag(
            &make_tbl_words(0, 16, true, 64),
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 16,
                bytes: 32,
            }]),
        ),
        "dpp helper lane",
        "TableRange dynamic soffset",
    );
    // Self-write revocation: store at [36, 52) overlaps [16, 48).
    assert_refused(
        emit_frag(
            &make_tbl_words(0, 16, false, 36),
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 16,
                bytes: 32,
            }]),
        ),
        "dpp helper lane",
        "TableRange self-write revocation on overlap",
    );

    // Dynamic Heap V# stays poisoned even if a TableRange is declared on another field.
    let heap_root = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Table(1)],
        false,
    )
    .unwrap();
    let heap_binds = vec![
        (0, SgprBinding::Heap(HeapBinding::Lo { field: 0 })),
        (1, SgprBinding::Heap(HeapBinding::Hi { field: 0 })),
        (2, SgprBinding::TableLo { field: 1, range: 0 }),
        (3, SgprBinding::TableHi { field: 1, range: 0 }),
    ];
    let mut heap_words = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 0, 128)];
    heap_words.extend(smem(2, 4, 0, 125, 0)); // load V# from Heap (field 0)
    heap_words.extend(smem(2, 8, 2, 125, 32)); // store V# from Table (field 1)
    heap_words.extend(buf_load(2, 0, 4));
    heap_words.extend(buf_store(2, 0, 8));
    heap_words.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &heap_words,
            &heap_root,
            &heap_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 1,
                range: 0,
                offset: 0,
                bytes: 16,
            }]),
        ),
        "dpp helper lane",
        "dynamic Heap V# stays poisoned",
    );

    // 6. `RootPointer`: `global_load_dword` via `Constants` dwords 0..2 + `global_store_dword` via dwords 2..4.
    let ptr_root = RootBlock::layout(&[RootShape::Constants(4)], false).unwrap();
    let ptr_binds: Vec<(u8, SgprBinding)> = (0..4)
        .map(|d| (d as u8, SgprBinding::Constant { field: 0, dword: d }))
        .collect();
    let make_ptr_words = |store_saddr: u32| -> Vec<u32> {
        let mut w = vec![
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            vop1(0x01, 0, 128),
            sop1(0x04, 4, 0), // s_mov_b64 s[4:5], s[0:1]
        ];
        w.extend(glob_load(2, 0, 4));
        w.extend(glob_store(0, 2, store_saddr));
        w.extend([
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        w
    };
    let ptr_words = make_ptr_words(2);
    assert_refused(
        emit_frag(&ptr_words, &ptr_root, &ptr_binds, EmitOptions::default()),
        "dpp helper lane",
        "default global_load + global_store",
    );
    emit_frag(
        &ptr_words,
        &ptr_root,
        &ptr_binds,
        EmitOptions::default().with_readonly_resources([ReadOnlyResource::RootPointer {
            field: 0,
            lo_dword: 0,
        }]),
    )
    .expect("RootPointer global_load");
    // Self-write revocation when storing via RootPointer (field 0, lo_dword 0) (`s[0:1]`).
    let ptr_self_write_words = make_ptr_words(0);
    assert_refused(
        emit_frag(
            &ptr_self_write_words,
            &ptr_root,
            &ptr_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::RootPointer {
                field: 0,
                lo_dword: 0,
            }]),
        ),
        "dpp helper lane",
        "self-write revocation on RootPointer",
    );

    // 7. Pure-ISA 1D vs 2D image disjointness + `ImageLoadsDisjointFromStorageWrites`.
    let img_root = RootBlock::layout(&[RootShape::Constants(24)], false).unwrap();
    let img_binds: Vec<(u8, SgprBinding)> = (0..24)
        .map(|d| (d as u8, SgprBinding::Constant { field: 0, dword: d }))
        .collect();
    let make_img_words = |load_dim: u32, store_dim: u32| -> Vec<u32> {
        let mut w = vec![
            S_MOV_B64_S12_EXEC,
            S_WQM_B64_EXEC_EXEC,
            vop1(0x01, 0, 128),
            vop1(0x01, 1, 128),
        ];
        w.extend(img_load(2, 0, 0, load_dim));
        w.extend(img_store(2, 0, 16, store_dim));
        w.extend([
            S_AND_B64_EXEC_EXEC_S12,
            V_MOV_DPP_V2_V0,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        w
    };
    // 1D load + 2D store -> passes with EmitOptions::default()!
    emit_frag(
        &make_img_words(0, 1),
        &img_root,
        &img_binds,
        EmitOptions::default(),
    )
    .expect("pure-ISA 1D load disjoint from 2D store");
    // 2D load + 1D store -> passes with EmitOptions::default()!
    emit_frag(
        &make_img_words(1, 0),
        &img_root,
        &img_binds,
        EmitOptions::default(),
    )
    .expect("pure-ISA 2D load disjoint from 1D store");
    // 2D load + 2D store -> default refuses, SampledImagesDisjoint refuses, ImageLoadsDisjoint passes!
    assert_refused(
        emit_frag(
            &make_img_words(1, 1),
            &img_root,
            &img_binds,
            EmitOptions::default(),
        ),
        "dpp helper lane",
        "default 2D image_load + 2D image_store",
    );
    assert_refused(
        emit_frag(
            &make_img_words(1, 1),
            &img_root,
            &img_binds,
            EmitOptions::default().with_readonly_resources([
                ReadOnlyResource::SampledImagesDisjointFromStorageWrites,
            ]),
        ),
        "dpp helper lane",
        "SampledImagesDisjoint does not exempt image_load",
    );
    emit_frag(
        &make_img_words(1, 1),
        &img_root,
        &img_binds,
        EmitOptions::default()
            .with_readonly_resources([ReadOnlyResource::ImageLoadsDisjointFromStorageWrites]),
    )
    .expect("ImageLoadsDisjointFromStorageWrites exempts 2D image_load");

    // 8. P0-1 / P0-2 / P1-7 adversarial provenance regressions:
    // (a) Unpaired `s_add_u32` + `s_cselect_b64` must leave `s[14:15]` at `Bottom` (never `Top`).
    let mut unpaired_add_cselect = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        sop2(0x00, 14, 0, 128 + 16), // unpaired s_add_u32 s14, s0, 16 (s15 untouched/const)
        sop1(0x03, 15, 1),           // s_mov_b32 s15, s1
        0xBF06_8002,                 // s_cmp_eq_u32 s2, 0
        sop2(0x0B, 16, 14, 0),       // s_cselect_b64 s[16:17], s[14:15], s[0:1]
    ];
    unpaired_add_cselect.extend(smem(2, 4, 16, 125, 0));
    unpaired_add_cselect.extend(smem(2, 8, 0, 125, 48));
    unpaired_add_cselect.extend(buf_load(2, 0, 4));
    unpaired_add_cselect.extend(buf_store(2, 0, 8));
    unpaired_add_cselect.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &unpaired_add_cselect,
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 0,
                bytes: 32,
            }]),
        ),
        "dpp helper lane",
        "unpaired s_add_u32 + s_cselect must not forge provenance via Top",
    );

    // (b) Dual `s_addc_u32` consumers of one `s_add_u32` SCC must terminate cleanly & refuse.
    let mut dual_addc = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),          // v0 = 0
        0x7D84_0002,                 // v_cmp_eq_u32 vcc, s2, v0 (sets VCC, preserves SCC)
        sop2(0x00, 14, 0, 128 + 16), // s_add_u32 s14, s0, 16 (sets SCC)
        0xBF86_0002,                 // s_cbranch_vccz +2 (preserves SCC)
        sop2(0x04, 15, 1, 128),      // s_addc_u32 #1: s15 = s1 + scc
        0xBF82_0001,                 // s_branch +1 (preserves SCC)
        sop2(0x04, 15, 1, 128),      // s_addc_u32 #2: s15 = s1 + scc
    ];
    dual_addc.extend(smem(2, 4, 14, 125, 0));
    dual_addc.extend(smem(2, 8, 0, 125, 48));
    dual_addc.extend(buf_load(2, 0, 4));
    dual_addc.extend(buf_store(2, 0, 8));
    dual_addc.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &dual_addc,
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 0,
                bytes: 32,
            }]),
        ),
        "dpp helper lane",
        "dual s_addc_u32 reading same SCC must terminate & stay Bottom",
    );

    // (c) 64-bit `s_add_u32` + `s_addc_u32` u64 overflow (`0xFFFF_FFFF_FFFF_FFF0 + 16`) must refuse.
    let mut overflow_add = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 0, 128),
        0x800E_00FF,
        0xFFFF_FFF0, // s_add_u32 s14, 0xFFFF_FFF0, s0
        0x820F_01FF,
        0xFFFF_FFFF,                  // s_addc_u32 s15, 0xFFFF_FFFF, s1
        sop2(0x00, 16, 128 + 16, 14), // s_add_u32 s16, 16, s14
        sop2(0x04, 17, 128, 15),      // s_addc_u32 s17, 0, s15 (wraps 64-bit!)
    ];
    overflow_add.extend(smem(2, 4, 16, 125, 0));
    overflow_add.extend(smem(2, 8, 0, 125, 48));
    overflow_add.extend(buf_load(2, 0, 4));
    overflow_add.extend(buf_store(2, 0, 8));
    overflow_add.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &overflow_add,
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 0,
                bytes: 32,
            }]),
        ),
        "dpp helper lane",
        "64-bit pointer offset overflow must refuse",
    );

    // (d) P1-7 unaligned `base_off = 19` aligns down to `16` in hardware (`[16, 32)`):
    // TableRange `[18, 38)` must REFUSE for `base_off = 19`, and ACCEPT for `base_off = 20`.
    assert_refused(
        emit_frag(
            &make_tbl_words(0, 19, false, 48),
            &tbl_root,
            &tbl_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 0,
                offset: 18,
                bytes: 20,
            }]),
        ),
        "dpp helper lane",
        "unaligned base_off=19 aligns down to 16 outside TableRange [18, 38)",
    );
    emit_frag(
        &make_tbl_words(0, 20, false, 48),
        &tbl_root,
        &tbl_binds,
        EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
            field: 0,
            range: 0,
            offset: 18,
            bytes: 20,
        }]),
    )
    .expect("aligned base_off=20 reads [20, 36) inside TableRange [18, 38)");

    // (e) P0-2 `RootShape::Table(2)` range isolation + cross-range frankendescriptor refusal.
    let tbl2_root = RootBlock::layout(&[RootShape::Table(2)], false).unwrap();
    let tbl2_binds = vec![
        (0, SgprBinding::TableLo { field: 0, range: 0 }),
        (1, SgprBinding::TableHi { field: 0, range: 0 }),
        (2, SgprBinding::TableLo { field: 0, range: 1 }),
        (3, SgprBinding::TableHi { field: 0, range: 1 }),
    ];
    let mut tbl2_r0_load_r1_store =
        vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 0, 128)];
    tbl2_r0_load_r1_store.extend(smem(2, 4, 0, 125, 0)); // V#0 from range 0 [0, 16)
    tbl2_r0_load_r1_store.extend(smem(2, 8, 2, 125, 0)); // V#1 from range 1 [0, 16)
    tbl2_r0_load_r1_store.extend(buf_load(2, 0, 4));
    tbl2_r0_load_r1_store.extend(buf_store(2, 0, 8));
    tbl2_r0_load_r1_store.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    emit_frag(
        &tbl2_r0_load_r1_store,
        &tbl2_root,
        &tbl2_binds,
        EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
            field: 0,
            range: 0,
            offset: 0,
            bytes: 16,
        }]),
    )
    .expect("range 0 [0, 16) read-only while range 1 [0, 16) writes");
    assert_refused(
        emit_frag(
            &tbl2_r0_load_r1_store,
            &tbl2_root,
            &tbl2_binds,
            EmitOptions::default().with_readonly_resources([ReadOnlyResource::TableRange {
                field: 0,
                range: 1,
                offset: 0,
                bytes: 16,
            }]),
        ),
        "dpp helper lane",
        "range 1 declaration must NOT make range 0 read-only",
    );

    let mut tbl2_franken = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC, vop1(0x01, 0, 128)];
    tbl2_franken.extend(smem(1, 4, 0, 125, 0)); // s_load_dwordx2 s[4:5] from range 0 [0, 8)
    tbl2_franken.extend(smem(1, 6, 2, 125, 8)); // s_load_dwordx2 s[6:7] from range 1 [8, 16)
    tbl2_franken.extend(smem(2, 8, 2, 125, 32)); // write descriptor from range 1 [32, 48)
    tbl2_franken.extend(buf_load(2, 0, 4));
    tbl2_franken.extend(buf_store(2, 0, 8));
    tbl2_franken.extend([
        S_AND_B64_EXEC_EXEC_S12,
        V_MOV_DPP_V2_V0,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 2),
        0xF800_180F,
        0x0202_0202,
        S_ENDPGM,
    ]);
    assert_refused(
        emit_frag(
            &tbl2_franken,
            &tbl2_root,
            &tbl2_binds,
            EmitOptions::default().with_readonly_resources([
                ReadOnlyResource::TableRange {
                    field: 0,
                    range: 0,
                    offset: 0,
                    bytes: 16,
                },
                ReadOnlyResource::TableRange {
                    field: 0,
                    range: 1,
                    offset: 0,
                    bytes: 16,
                },
            ]),
        ),
        "dpp helper lane",
        "cross-range frankendescriptor mixing range 0 + range 1 must refuse",
    );
}

/// Exact hand-encoded mirror of `gfxstage/dppinactive.rs::waterfall_readfirstlane_words` (Draw 9).
fn demo_waterfall_readfirstlane_words() -> Vec<u32> {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (op << 16) | (vdst << 18) | (attr << 10) | (chan << 8) | vsrc
    };
    let s_cbranch_execnz = |rel: i32| 0xBF89_0000 | ((rel as u32) & 0xFFFF);
    let exp0 = |v: [u32; 4]| {
        [
            0xF800_080F,
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),
        vop1(0x07, 4, 256 + 2),
        vop1(0x07, 5, 256 + 3),
        vop2(0x27, 4, 128 + 12, 4),
        vop2(0x27, 5, 128 + 8, 5),
        vop2(0x1C, 6, 256 + 4, 5),
        vop1(0x06, 15, 256 + 4),
        sop1(0x04, 16, 126),
    ];
    let loop_start = w.len();
    w.extend([
        vop1(0x02, 4, 256 + 6),
        vopc(0xC2, 4, 6),
        sop1(0x24, 14, 106),
        vop1(0x06, 16, 4),
        vop2(0x03, 16, 256 + 16, 15),
        vop2(0x03, 7, 255, 16),
        20.5f32.to_bits(),
        sop2(0x15, 126, 14, 126),
    ]);
    let rel = (loop_start as i32) - (w.len() as i32) - 1;
    w.extend([
        s_cbranch_execnz(rel),
        sop1(0x04, 126, 16),
        V_MOV_DPP_V2_V0 & !(0xFF << 17) | (8 << 17),
        dpp16_ext(0xAA, 0xF, 0xF, false, true, 7),
        V_MOV_DPP_V2_V0 & !(0xFF << 17) | (9 << 17),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 7),
        vopc(0xC2, 128, 4),
        sop1(0x24, 18, 106),
        vop2(0x03, 10, 255, 7),
        100.0f32.to_bits(),
        sop2(0x15, 126, 18, 126),
        vop1(0x01, 11, 255),
        50.0f32.to_bits(),
        sop1(0x04, 126, 18),
        sop1(0x08, 20, 106),
        0xD501_000C,
        (256 + 10) | ((256 + 11) << 9) | (20 << 18),
        V_MOV_DPP_V2_V0 & !(0xFF << 17) | (13 << 17),
        dpp16_ext(0xAA, 0xF, 0xF, false, true, 12),
        S_MOV_B64_EXEC_S12,
        vop1(0x02, 22, 256 + 7),
        vop1(0x01, 14, 22),
    ]);
    w.extend(exp0([8, 9, 13, 14]));
    w.push(S_ENDPGM);
    w
}

#[test]
fn b_ce_539_quad_safe_readfirstlane_waterfall_and_helper_precision() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let _vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vopc = |op: u32, src0: u32, vsrc1: u32| 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0;
    let s_cbranch_execz = |rel: i32| 0xBF88_0000 | ((rel as u32) & 0xFFFF);
    let s_cbranch_execnz = |rel: i32| 0xBF89_0000 | ((rel as u32) & 0xFFFF);
    let s_cbranch_scc1 = |rel: i32| 0xBF85_0000 | ((rel as u32) & 0xFFFF);
    let s_branch = |rel: i32| 0xBF82_0000 | ((rel as u32) & 0xFFFF);
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mov_dpp = |vdst: u32| vop1(0x01, vdst, 0xFA);
    let mimg_w0 = |opcode: u32, dim: u32, dmask: u32, unorm: bool| {
        0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8) | (u32::from(unorm) << 12)
    };
    let mimg_w1 = |vdata: u8, vaddr: u8, rsrc: u8, srsrc: u8| {
        (vaddr as u32)
            | ((vdata as u32) << 8)
            | (((rsrc as u32) >> 2) << 16)
            | (((srsrc as u32) >> 2) << 21)
    };

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let root24 = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(24)], true)
        .expect("root24");
    let binds24: Vec<(u8, crate::spirv::SgprBinding)> = (0..24)
        .map(|i| {
            (
                i as u8,
                crate::spirv::SgprBinding::Constant { field: 0, dword: i },
            )
        })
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
    let emit_frag = |words: &[u32]| {
        let mut full = words.to_vec();
        if *full.last().unwrap_or(&0) != S_ENDPGM {
            full.push(S_ENDPGM);
        }
        let p = build(&full, false);
        emit_fragment_root(&p, &bary_io(&p), &root0, &[])
    };

    // 1. Verbatim GPU demo mirror (Draw 9): helper-only second waterfall iteration,
    //    post-loop partition read, `s_not_b64` + scoped `v_cndmask_b32`, HelperOff readfirstlane.
    let demo_words = demo_waterfall_readfirstlane_words();
    let p_demo = build(&demo_words, false);
    let m_demo = emit_fragment_root(&p_demo, &bary_io(&p_demo), &root0, &[])
        .expect("Draw 9 waterfall_readfirstlane_words emits");
    let lane_attrs_4 = [
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    let mut imgs = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo.words,
            &[],
            &mut mem,
            &lane_attrs_4,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                21.5f32.to_bits(),
                22.5f32.to_bits(),
                121.5f32.to_bits(),
                20.5f32.to_bits(),
            ],
            "demo_waterfall_readfirstlane_words exclude={exclude}"
        );
    }

    // 2. B-CE1: `!uses_exec` fragment `v_readfirstlane_b32` picks covered lane (even when lane 0 is helper)
    //    and emits zero GroupNonUniformQuad capability/ops; WQM multi-quad helper-only iteration succeeds;
    //    adversarial CE1.1 (tainted src), CE1.2 (possibly-zero EXEC), CE1.3 (prior demote) stay refused.
    let straight_rf = [
        0xC808_0000,
        0xC809_0001,            // v2 = px (12.5 on lane 0, 13.5 on lane 1)
        vop1(0x02, 4, 256 + 2), // s4 = v_readfirstlane_b32(v2)
        vop1(0x01, 3, 4),       // v3 = s4
        exp0([3, 3, 3, 3], true)[0],
        exp0([3, 3, 3, 3], true)[1],
    ];
    let m_straight = emit_frag(&straight_rf).expect("!uses_exec fragment v_readfirstlane lifts");
    assert!(
        !instructions(&m_straight.words)
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 68),
        "HelperOffNoQuad !uses_exec readfirstlane must not declare GroupNonUniformQuad"
    );
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_straight.words,
            &[],
            &mut mem,
            &lane_attrs_4,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1101, // lane 0 is helper, lane 1 is covered!
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out[&(30, 0)][1]),
            13.5,
            "B-CE1 !uses_exec must read covered lane 1 (13.5), not helper lane 0 (exclude={exclude})"
        );
    }

    // 8-lane (2-quad) multi-quad WQM helper-only test (`quad0` covered={0}, `quad1` covered={5}):
    let mut lane_attrs_8 = lane_attrs_4.to_vec();
    lane_attrs_8.extend(lane_attrs_4.iter().cloned());
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1101_1110, // quad 0 covered={0}, quad 1 covered={5}
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                21.5f32.to_bits(),
                22.5f32.to_bits(),
                121.5f32.to_bits(),
                20.5f32.to_bits(),
            ],
            "8-lane multi-quad WQM helper-only waterfall exclude={exclude}"
        );
    }
    // Single-quad with helper lane 0 (`helper_mask = 0b1101`, lane 1 covered -> HelperOff readfirstlane = 22.5):
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo.words,
            &[],
            &mut mem,
            &lane_attrs_4,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1101,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                21.5f32.to_bits(),
                22.5f32.to_bits(),
                121.5f32.to_bits(),
                22.5f32.to_bits(),
            ],
            "single-quad covered lane 1 with helper lane 0 exclude={exclude}"
        );
    }

    // CE1.1: `v_readfirstlane_b32` reading `v_mbcnt` stays untrusted -> `quad_perm` refuses.
    let ce1_tainted = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        vop1(0x02, 4, 256 + 0), // v_readfirstlane_b32 s4, v0 (mbcnt)
        vop1(0x01, 5, 4),
        mov_dpp(6),
        dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
        S_AND_B64_EXEC_EXEC_S12,
    ];
    assert_eq!(refusal(emit_frag(&ce1_tainted)), "dpp helper lane");

    // CE1.2: `v_readfirstlane_b32` under possibly-zero narrowed EXEC -> refuses `quad_perm`.
    let ce1_maybe_zero = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,         // v2 = px
        vopc(0xC2, 128, 2),  // v_cmp_eq_u32 vcc, 0, v2
        sop1(0x24, 14, 106), // EXEC = narrowed (possibly 0!)
        vop1(0x01, 5, 242),
        vop1(0x02, 4, 256 + 5), // readfirstlane under possibly-zero EXEC!
        sop1(0x04, 126, 14),    // restore WqmWide
        vop1(0x01, 6, 4),
        mov_dpp(7),
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_AND_B64_EXEC_EXEC_S12,
    ];
    assert_eq!(refusal(emit_frag(&ce1_maybe_zero)), "dpp helper lane");

    // CE1.3: `v_readfirstlane_b32` after a narrowed `exp done` (prior demote) -> refuses `quad_perm`.
    let ce1_after_demote = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        0xC808_0000,
        0xC809_0001,         // v2 = px
        vopc(0xC2, 128, 2),  // v_cmp_eq_u32 vcc, 0, v2
        sop1(0x24, 14, 106), // narrowed EXEC (NOT in wqm.all_active!)
        exp0([5, 5, 5, 5], true)[0],
        exp0([5, 5, 5, 5], true)[1], // narrowed exp done -> may_have_demote_at == true!
        S_MOV_B64_EXEC_S12,          // restore HelperOff EXEC (known nonzero!)
        vop1(0x02, 4, 256 + 5),      // readfirstlane after demote!
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 6, 4),
        mov_dpp(7),
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_AND_B64_EXEC_EXEC_S12,
    ];
    assert_eq!(refusal(emit_frag(&ce1_after_demote)), "dpp helper lane");

    // 3. B-CE2 & B-CE3: Top-tested (`while` with `s_cbranch_execz` + `s_andn2_wrexec_b64`) lifts;
    //    early break out of waterfall and in-loop read of `v_next` both refuse!
    let mut top_wrexec_wf = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,            // v2 = px
        vop1(0x07, 4, 256 + 2), // v4 = u32(px)
        sop1(0x04, 16, 126),    // s[16:17] = W
    ];
    let hdr_top = top_wrexec_wf.len();
    let br_top_idx = top_wrexec_wf.len();
    top_wrexec_wf.push(0); // patched below to `s_cbranch_execz` past loop
    top_wrexec_wf.extend([
        vop1(0x02, 4, 256 + 4), // s4 = readfirstlane(v4)
        vopc(0xC2, 4, 4),       // vcc = (v4 == s4)
        sop1(0x24, 14, 106),    // s[14:15] = rem, EXEC = M_iter
        vop1(0x06, 7, 4),       // v7 = float(s4)
        sop1(0x3A, 126, 14),    // s_andn2_wrexec_b64 exec, s[14:15] (EXEC = s14 & ~EXEC)
    ]);
    let rel_top = (hdr_top as i32) - (top_wrexec_wf.len() as i32) - 1;
    top_wrexec_wf.push(s_branch(rel_top));
    top_wrexec_wf[br_top_idx] = s_cbranch_execz((top_wrexec_wf.len() - br_top_idx - 1) as i32);
    top_wrexec_wf.extend([
        sop1(0x04, 126, 16), // restore WqmWide W
        mov_dpp(8),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 7),
        S_MOV_B64_EXEC_S12,
        exp0([8, 8, 8, 8], true)[0],
        exp0([8, 8, 8, 8], true)[1],
    ]);
    let m_top = emit_frag(&top_wrexec_wf).expect("top-tested wrexec waterfall loop lifts");
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_top.words,
            &[],
            &mut mem,
            &lane_attrs_4,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            f32::from_bits(out[&(30, 0)][0]),
            13.0,
            "top-tested wrexec waterfall exclude={exclude}"
        );
    }

    // CE3.1: Early `break` exiting waterfall before `exec_rem == 0` -> MUST REFUSE!
    let mut early_break_wf = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,
        vop1(0x07, 4, 256 + 2),
        sop1(0x04, 16, 126),
    ];
    let loop_eb = early_break_wf.len();
    early_break_wf.extend([
        vop1(0x02, 4, 256 + 4),
        vopc(0xC2, 4, 4),
        sop1(0x24, 14, 106),
        vop1(0x06, 7, 4),
        sop2(0x15, 126, 14, 126),
        s_cbranch_scc1(1), // early exit when rem != 0!
    ]);
    let rel_eb = (loop_eb as i32) - (early_break_wf.len() as i32) - 1;
    early_break_wf.extend([
        s_cbranch_execnz(rel_eb),
        sop1(0x04, 126, 16),
        mov_dpp(8),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 7),
        S_MOV_B64_EXEC_S12,
    ]);
    assert_eq!(refusal(emit_frag(&early_break_wf)), "dpp helper lane");

    // CE3.2: Reading `v_next` inside `loop_blocks` with `quad_perm` -> MUST REFUSE!
    let mut in_loop_read_wf = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,
        vop1(0x07, 4, 256 + 2),
        sop1(0x04, 16, 126),
    ];
    let loop_il = in_loop_read_wf.len();
    in_loop_read_wf.extend([
        vop1(0x02, 4, 256 + 4),
        vopc(0xC2, 4, 4),
        sop1(0x24, 14, 106),
        vop1(0x06, 7, 4),
        mov_dpp(8),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 7), // bad in-loop quad_perm of v7!
        sop2(0x15, 126, 14, 126),
    ]);
    let rel_il = (loop_il as i32) - (in_loop_read_wf.len() as i32) - 1;
    in_loop_read_wf.extend([
        s_cbranch_execnz(rel_il),
        sop1(0x04, 126, 16),
        S_MOV_B64_EXEC_S12,
    ]);
    assert_eq!(refusal(emit_frag(&in_loop_read_wf)), "dpp helper lane");

    // 4. B-CE4 negative: swapped disjoint `v_cndmask_b32` under `s_not_b64` (reads unfaithful lane on each arm!)
    let bad_cndmask_swap = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,
        vopc(0x04, 255, 2), // vcc = M1 = (13.0 > px)
        13.0f32.to_bits(),
        sop1(0x24, 14, 106),      // EXEC = M1
        vop1(0x01, 5, 242),       // v5 only faithful on M1
        sop2(0x15, 126, 14, 126), // EXEC = M2
        vop1(0x01, 6, 244),       // v6 only faithful on M2
        sop1(0x04, 126, 14),      // restore WqmWide
        sop1(0x08, 16, 106),      // s[16:17] = ~M1
        0xD501_0007, // v_cndmask_b32 v7, v6, v5, s[16:17] (SWAPPED! v6 on M1, v5 on M2 -> BAD!)
        (256 + 6) | ((256 + 5) << 9) | (16 << 18),
        mov_dpp(8),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 7),
        S_MOV_B64_EXEC_S12,
    ];
    assert_eq!(refusal(emit_frag(&bad_cndmask_swap)), "dpp helper lane");

    // 5. B-CE5: Cubemap `IMAGE_DIM_CUBE` (`dim == 3`), `s_andn{1,2}_saveexec` / `s_xor_saveexec` / `s_andn2_wrexec`
    //    complements, odd register pair `s[103:104]`, and `s_cmp_{eq,lg}_u64` against zero & `s_not` negative.
    let cube_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,
        vop1(0x01, 4, 242),
        vop1(0x01, 5, 244),
        vop1(0x01, 6, 240), // v[4:6] = cubemap (s, t, face)
        vop1(0x01, 8, 240), // pre-init v8 = 0.5 under WqmWide
        vopc(0x04, 255, 2), // narrowed faithful M
        13.0f32.to_bits(),
        sop1(0x24, 14, 106),
        mimg_w0(0x020, 3, 0xF, false), // image_sample dim=3 (IMAGE_DIM_CUBE)
        mimg_w1(8, 4, 0, 8),
        sop1(0x04, 126, 14),
        mov_dpp(12),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 8),
        S_MOV_B64_EXEC_S12,
        S_ENDPGM,
    ];
    let p_cube = build(&cube_ok, false);
    emit_fragment_root(&p_cube, &bary_io(&p_cube), &root24, &binds24)
        .expect("IMAGE_DIM_CUBE (dim == 3) implicit-LOD sample lifts");

    let mut cube_unorm = cube_ok;
    cube_unorm[11] = mimg_w0(0x020, 3, 0xF, true); // unorm=true on cube!
    let p_cube_bad = build(&cube_unorm, false);
    assert_eq!(
        refusal(emit_fragment_root(
            &p_cube_bad,
            &bary_io(&p_cube_bad),
            &root24,
            &binds24
        )),
        "dpp helper lane"
    );

    // Explicit B-CE4 negative: `v_cndmask_b32 v_out, v_fb, v_branch, s_cond` where `v_branch`
    // is faithful only on an unrelated mask `s_other != s_cond` -> MUST refuse!
    let bad_cndmask_unrelated = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001, // v2 = px
        0xC80C_0100,
        0xC80D_0101,        // v3 = py
        vopc(0x04, 255, 2), // vcc = s_other = (13.0 > px)
        13.0f32.to_bits(),
        sop1(0x24, 14, 106), // EXEC = s_other, s[14:15] = W
        vop1(0x01, 5, 242),  // v5 faithful only on s_other
        sop1(0x04, 126, 14), // restore W
        vopc(0x04, 255, 3),  // vcc = s_cond = (9.0 > py), unrelated to s_other!
        9.0f32.to_bits(),
        0xD501_0007, // v_cndmask_b32 v7, 2.0, v5, vcc (v5 NOT faithful on s_cond!)
        244 | ((256 + 5) << 9) | (106 << 18),
        mov_dpp(8),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 7),
        S_MOV_B64_EXEC_S12,
    ];
    assert_eq!(
        refusal(emit_frag(&bad_cndmask_unrelated)),
        "dpp helper lane"
    );

    // `s_xor_saveexec_b64` and `s_andn1_saveexec_b64` complement arms:
    let xor_saveexec_comp = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,         // v2 = px
        vopc(0xC2, 128, 2),  // v_cmp_eq_u32 vcc, 0, v2
        sop1(0x24, 14, 106), // EXEC = M1, s[14:15] = W
        vop1(0x01, 5, 242),
        sop1(0x26, 16, 14), // s_xor_saveexec_b64 s[16:17], s[14:15] -> EXEC = W ^ M1 = M2
        vop1(0x01, 5, 244),
        sop1(0x04, 126, 14), // restore W
        mov_dpp(7),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 5),
        S_MOV_B64_EXEC_S12,
    ];
    emit_frag(&xor_saveexec_comp).expect("s_xor_saveexec_b64 complement arm lifts");

    let andn1_saveexec_comp = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xC808_0000,
        0xC809_0001,         // v2 = px
        vopc(0xC2, 128, 2),  // v_cmp_eq_u32 vcc, 0, v2
        sop1(0x24, 14, 106), // EXEC = M1, s[14:15] = W
        vop1(0x01, 5, 242),
        sop1(0x04, 16, 126), // s[16:17] = M1
        sop1(0x04, 126, 14), // EXEC = W
        sop1(0x37, 18, 16),  // s_andn1_saveexec_b64 s[18:19], s[16:17] -> EXEC = ~M1 & W = M2
        vop1(0x01, 5, 244),
        sop1(0x04, 126, 14), // restore W
        mov_dpp(7),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 5),
        S_MOV_B64_EXEC_S12,
    ];
    emit_frag(&andn1_saveexec_comp).expect("s_andn1_saveexec_b64 complement arm lifts");

    // Odd pair unspill `s[103:104]` + `s_andn2_saveexec_b64` complement:
    let odd_pair_comp = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        sop1(0x04, 103, 126), // s[103:104] = W (odd register pair!)
        0xC808_0000,
        0xC809_0001,          // v2 = px
        vopc(0xC2, 128, 2),   // v_cmp_eq_u32 vcc, 0, v2
        sop1(0x24, 14, 106),  // EXEC = M1, s[14:15] = W
        vop1(0x01, 5, 242),   // v5 under M1
        sop1(0x27, 16, 103),  // s_andn2_saveexec_b64 s[16:17], s[103:104] -> EXEC = M2 = s103 & ~M1
        vop1(0x01, 5, 244),   // v5 under M2 -> complements M1+M2 to W!
        sop1(0x04, 126, 103), // restore W from odd pair s[103:104]
        mov_dpp(7),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 5),
        S_MOV_B64_EXEC_S12,
    ];
    emit_frag(&odd_pair_comp).expect("odd pair s[103:104] + s_andn2_saveexec complement lifts");

    // `s_cmp_lg_u64` against zero on even faithful mask pair `s[14:15]`:
    let cmp_lg_ok = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        sop1(0x04, 14, 126),      // s[14:15] = W (even pair!)
        sopc(0x13, 14, 128),      // s_cmp_lg_u64 s[14:15], 0 -> faithful SCC!
        sop2(0x0B, 18, 128, 193), // s_cselect_b64 s[18:19], 0, -1
        0xD501_0006,              // v_cndmask_b32 v6, v5, v5, s[18:19]
        (256 + 5) | ((256 + 5) << 9) | (18 << 18),
        mov_dpp(7),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 6),
        S_MOV_B64_EXEC_S12,
    ];
    emit_frag(&cmp_lg_ok).expect("s_cmp_lg_u64 against zero on faithful mask pair lifts");

    // `s_cmp_eq_u64` comparing `s_not_b64` result (unlaunched bits AllOnes in wave32!) against 0 -> refuses!
    let cmp_snot_bad = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 4, 242),
        vop1(0x01, 5, 244),
        0xBE8E_087E,              // s_not_b64 s[14:15], exec (upper 32 bits = AllOnes!)
        sopc(0x12, 14, 128),      // s_cmp_eq_u64 s[14:15], 0 -> SCC NOT faithful!
        sop2(0x0B, 16, 128, 193), // s_cselect_b64 s[16:17], 0, -1
        0xD501_0006,
        (256 + 4) | ((256 + 5) << 9) | (16 << 18),
        mov_dpp(7),
        dpp16_ext(0x55, 0xF, 0xF, false, true, 6),
        S_MOV_B64_EXEC_S12,
    ];
    assert_eq!(refusal(emit_frag(&cmp_snot_bad)), "dpp helper lane");
}

/// Verbatim mirror of `gantry-host/src/bin/gfxstage/dppinactive.rs::wave_reduce_demo_words`.
fn demo_wave_reduce_words() -> Vec<u32> {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),
        vop1(0x07, 4, 256 + 2),
        vop1(0x07, 5, 256 + 3),
        vop2(0x25, 6, 256 + 4, 5),
        S_MOV_B64_EXEC_S12,
        vop2(0x25, 8, 128 + 10, 4),
        sop1(0x25, 16, 0xC1),
        0xD501_000A,
        0xC1 | ((256 + 8) << 9) | (16 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B, // v_permlanex16_b32 v11, v10, 0, 0
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10), // v_min_u32 v10, v11, v10
        0xD760_0005,                  // v_readlane_b32 s5, v10, 0
        (128 << 9) | (256 + 10),
        0xD760_0006, // v_readlane_b32 s6, v10, 32
        ((128 + 32) << 9) | (256 + 10),
        sop2(0x07, 4, 5, 6), // s_min_u32 s4, s5, s6
        sop1(0x04, 126, 16), // s_mov_b64 exec, s[16:17]
        vop1(0x06, 9, 4),
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        sop1(0x25, 18, 0xC1),
        0xD501_000C,
        0x80 | ((256 + 6) << 9) | (18 << 18),
        vop2(0x1C, 12, 0xE9, 12),
        12 | (0o6745_2301u32 << 8),
        vop2(0x1C, 12, 0xE9, 12),
        12 | (0o5476_1032u32 << 8),
        vop2(0x1C, 12, 0xE9, 12),
        12 | (0o3210_7654u32 << 8),
        vop2(0x1C, 12, 0xFA, 12),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 12,
        0xD778_000D,
        (256 + 12) | (128 << 9) | (128 << 18),
        vop2(0x1C, 12, 256 + 13, 12),
        0xD760_0005,
        (128 << 9) | (256 + 12),
        0xD760_0006,
        ((128 + 32) << 9) | (256 + 12),
        sop2(0x10, 5, 5, 6),
        vop1(0x01, 12, 5),
        sop1(0x04, 126, 18),
        vop1(0x06, 14, 256 + 12),
        vop1(0x06, 15, 256 + 6),
        vop1(0x06, 16, 256 + 4),
        S_MOV_B64_EXEC_S12,
    ];
    w.extend(exp0([9, 14, 15, 16], true));
    w.push(S_ENDPGM);
    w
}

#[test]
fn a_ce_544_demo_mirror_and_capabilities() {
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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

    let words = demo_wave_reduce_words();
    let program = build(&words, true);
    let module = emit_fragment_root(&program, &bary_io(&program), &root0, &[])
        .expect("Draw 10 whole-wave reduction demo emits");
    assert!(module.uses_subgroup_arithmetic);
    assert!(!module.uses_subgroup_shuffle);
    assert!(!module.uses_subgroup_ballot);
    assert_eq!(module.required_subgroup_size, Some(64));

    let insts = instructions(&module.words);
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == 63),
        "expected GroupNonUniformArithmetic capability"
    );
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == 68),
        "expected GroupNonUniformQuad capability"
    );
    assert!(
        !insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == 65)
    );
    assert!(
        !insts
            .iter()
            .any(|(op, ops)| *op == OP_CAPABILITY && ops[0] == 64)
    );

    let lane_attrs_4 = [
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    let mut imgs = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_attrs_4,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1100,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                22.0f32.to_bits(),
                23.0f32.to_bits(),
                21.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            "demo_wave_reduce_words exclude={exclude}"
        );
    }
}

#[test]
fn a_ce1_544_helper_off_all_six_ops_w32_w64_zero_exec_and_set_inactive() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mov_dpp = |vdst: u32| vop1(0x01, vdst, 0xFA);

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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

    // Plan section 2.2 counterexample: 2 quads (8 lanes), covered lanes ONLY
    // lane 0 (val_a = 100) and lane 6 (val_a = 5); helpers hold unfaithful
    // garbage (`v_mbcnt` or HelperOff skipped)!
    let lane_attrs_8: Vec<_> = (0..8u32)
        .map(|l| {
            let val_a = match l {
                0 => 100.0f32,
                6 => 5.0f32,
                _ => 1.0f32, // helper values MUST NOT leak into Case A1!
            };
            vec![(30, 0, [val_a.to_bits(), (l as f32).to_bits(), 0, 0])]
        })
        .collect();

    #[derive(Clone, Copy)]
    enum SeedKind {
        CndmaskInline(u32),
        CndmaskLitReg(u32),
        CndmaskInverted(u32),
        SetInactiveRestored(u32),
        SetInactiveDirect(u32),
    }

    let cases: [(u32, SeedKind, bool, u32, u32, &str); 8] = [
        // (valu_op, seed, wave64, sub_bias, expect_u32, label)
        (0x13, SeedKind::CndmaskInline(0xC1), false, 0, 5, "umin_w32"),
        (0x13, SeedKind::CndmaskInline(0xC1), true, 0, 5, "umin_w64"),
        (
            0x14,
            SeedKind::CndmaskInline(0x80),
            false,
            0,
            100,
            "umax_w32",
        ),
        (
            0x11,
            SeedKind::CndmaskLitReg(i32::MAX as u32),
            false,
            110,
            (-105i32) as u32,
            "smin_w32",
        ),
        (
            0x12,
            SeedKind::CndmaskLitReg(i32::MIN as u32),
            true,
            110,
            (-10i32) as u32,
            "smax_w64",
        ),
        (
            0x1C,
            SeedKind::SetInactiveRestored(0),
            false,
            0,
            100 | 5,
            "or_set_inactive_w32",
        ),
        (
            0x1C,
            SeedKind::SetInactiveDirect(0),
            true,
            0,
            100 | 5,
            "or_set_inactive_direct_w64",
        ),
        (
            0x1B,
            SeedKind::CndmaskInverted(0xC1),
            false,
            0,
            100 & 5,
            "and_inverted_mask_w32",
        ),
    ];

    for (valu_op, seed_kind, wave64, sub_bias, want_u32, label) in cases {
        let saveexec_op = if wave64 { 0x25 } else { 0x3D };
        let smov_op = if wave64 { 0x04 } else { 0x03 };
        let snot_op = if wave64 { 0x08 } else { 0x07 };
        let salu_op = match valu_op {
            0x11 => 0x06, // s_min_i32
            0x12 => 0x08, // s_max_i32
            0x13 => 0x07, // s_min_u32
            0x14 => 0x09, // s_max_u32
            0x1B => 0x0E, // s_and_b32
            0x1C => 0x10, // s_or_b32
            _ => unreachable!(),
        };

        let mut w = vec![
            sop1(smov_op, 12, 126), // s12 = HelperOff entry EXEC
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2), // v4 = u32(val_a) under HelperOff (`100` on lane 0, `5` on lane 6)
        ];
        if sub_bias != 0 {
            w.extend([
                vop1(0x01, 5, 255),
                sub_bias,
                vop2(0x26, 4, 256 + 4, 5), // v4 = val_a - sub_bias: lane 0 -> -10, lane 6 -> -105
            ]);
        }

        // Emit seed + saveexec
        match seed_kind {
            SeedKind::CndmaskInline(imm_code) => {
                w.push(sop1(saveexec_op, 14, 0xC1)); // s_or_saveexec s14, -1
                w.extend([0xD501_000A, imm_code | ((256 + 4) << 9) | (14 << 18)]);
            }
            SeedKind::CndmaskLitReg(imm) => {
                w.push(sop1(saveexec_op, 14, 0xC1));
                w.extend([vop1(0x01, 9, 255), imm]); // v9 = ID loaded inside EXEC=-1!
                w.extend([0xD501_000A, (256 + 9) | ((256 + 4) << 9) | (14 << 18)]);
            }
            SeedKind::CndmaskInverted(imm_code) => {
                w.push(sop1(snot_op, 16, 12)); // s16 = !s12
                w.push(sop1(saveexec_op, 14, 0xC1));
                w.extend([0xD501_000A, (256 + 4) | (imm_code << 9) | (16 << 18)]);
            }
            SeedKind::SetInactiveRestored(id) => {
                w.push(vop1(0x01, 10, 256 + 4)); // v10 = v4 under HelperOff
                w.push(sop1(snot_op, 126, 126));
                w.extend([vop1(0x01, 10, 255), id]);
                w.push(sop1(snot_op, 126, 126));
                w.push(sop1(saveexec_op, 14, 0xC1));
            }
            SeedKind::SetInactiveDirect(id) => {
                w.push(vop1(0x01, 10, 256 + 4)); // v10 = v4 under HelperOff
                w.push(sop1(snot_op, 126, 126));
                w.extend([vop1(0x01, 10, 255), id]);
                w.push(sop1(saveexec_op, 14, 0xC1));
            }
        }

        // Reduce across all 32 or 64 lanes into v10 (and test s_out via v_readlane + v_mov)
        w.extend([
            vop2(valu_op, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(valu_op, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(valu_op, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(valu_op, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(valu_op, 10, 256 + 11, 10),
        ]);
        if wave64 {
            w.extend([
                0xD760_0004,
                (128 << 9) | (256 + 10),
                0xD760_0005,
                ((128 + 32) << 9) | (256 + 10),
                sop2(salu_op, 4, 4, 5),
                vop1(0x01, 10, 4),
            ]);
        } else {
            w.extend([0xD760_0004, (128 << 9) | (256 + 10), vop1(0x01, 10, 4)]);
        }
        // Exit restore (either s14 or s12 when SetInactiveDirect)
        let restore_reg = if matches!(seed_kind, SeedKind::SetInactiveDirect(_)) {
            12
        } else {
            14
        };
        w.push(sop1(smov_op, 126, restore_reg));
        // Prove quad propagation to helpers works by reading helper sibling via quad_perm:[1,1,1,1] fi:1!
        w.extend([mov_dpp(12), dpp16_ext(0x055, 0xF, 0xF, false, true, 10)]);
        w.extend(exp0([10, 12, 10, 12], true));
        w.push(S_ENDPGM);

        let prog = build(&w, wave64);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");

        let mut imgs = WaveImages::default();
        for exclude in [false, true] {
            let mut mem = std::collections::BTreeMap::new();
            let out = eval_spirv_stage_wave_images_with(
                &module.words,
                &[],
                &mut mem,
                &lane_attrs_8,
                &mut imgs,
                FragmentSimConfig {
                    helper_mask: 0b1011_1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                out[&(30, 0)][0],
                want_u32,
                "{label} exclude={exclude} direct result"
            );
            assert_eq!(
                out[&(30, 0)][1],
                want_u32,
                "{label} exclude={exclude} quad-swapped helper result"
            );
        }
    }

    // Empty covered mask (`s_active == 0`) with `bound_ctrl = 1` when `ID == 0` (`v_or_b32`).
    let zero_exec_or = [
        sop1(0x03, 12, 126), // save HelperOff s12
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),  // v4 defined on HelperOff before zeroing EXEC
        sop2(0x14, 126, 12, 12), // s_andn2_b32 exec_lo, s12, s12 -> EXEC = 0 (HelperOff!)
        sop1(0x3D, 14, 0xC1),    // s_or_saveexec_b32 s14, -1 (s14 = 0!)
        0xD501_000A,
        0x80 | ((256 + 4) << 9) | (14 << 18), // v_cndmask v10, 0, v4, s14
        vop2(0x1C, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x1C, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x1C, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x1C, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        vop2(0x1C, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x1 << 19) | (0x118 << 8) | 10, // bound_ctrl:1 on row_shr:8 ALLOWED because ID == 0!
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x1C, 10, 256 + 11, 10),
        sop1(0x03, 126, 14),
        0xD760_0004,
        (128 << 9) | (256 + 10), // v_readlane_b32 s4, v10, 0
        sop1(0x03, 126, 12),     // restore HelperOff EXEC
        vop1(0x01, 12, 4),       // v12 = s4 (must be 0!)
        exp0([12, 12, 12, 12], true)[0],
        exp0([12, 12, 12, 12], true)[1],
        S_ENDPGM,
    ];
    let p_zero = build(&zero_exec_or, false);
    let m_zero = emit_fragment_root(&p_zero, &bary_io(&p_zero), &root0, &[])
        .expect("s_active == 0 v_or_b32 emits");
    let mut imgs = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_zero.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1011_1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)][0],
            0,
            "s_active==0 returns ID=0 (exclude={exclude})"
        );
    }
}

#[test]
fn a_ce2_544_after_demote_and_helper_unfaithful() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp_null_done = [0xF800_0890, 0x0000_0000];
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mov_dpp = |vdst: u32| vop1(0x01, vdst, 0xFA);
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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

    // Build Case A1 after demote (`may_have_demote_at`): unconditionally refuses
    // `"dpp helper lane"` because saved pre-demote `s_active` includes demoted
    // lanes that Vulkan `OpGroupNonUniform*` skips.
    let make_after_demote = |downstream_quad_perm: bool| -> Vec<u32> {
        let mut w = vec![
            sop1(0x03, 12, 126), // s12 = entry EXEC (HelperOff)
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2), // v4 = u32(px)
            sop1(0x03, 13, 128),    // s13 = 0
            sop1(0x03, 126, 13),    // kill lane mask -> exp_null(done=1) demotes inactive
            exp_null_done[0],
            exp_null_done[1],
            sop1(0x03, 126, 12),  // restore HelperOff EXEC
            sop1(0x3D, 14, 0xC1), // s_or_saveexec_b32 s14, -1
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 11, 10),
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 12, 4),
        ];
        if downstream_quad_perm {
            w.extend([mov_dpp(11), dpp16_ext(0x055, 0xF, 0xF, false, true, 12)]);
        } else {
            w.push(vop1(0x01, 11, 256 + 12));
        }
        w.extend(exp0([12, 11, 12, 11], true));
        w.push(S_ENDPGM);
        w
    };

    for downstream in [false, true] {
        let bad_w = make_after_demote(downstream);
        let p_bad = build(&bad_w, false);
        assert_eq!(
            refusal(emit_fragment_root(&p_bad, &bary_io(&p_bad), &root0, &[])),
            "dpp helper lane",
            "Case A1 after demote must refuse (downstream_quad_perm={downstream})"
        );
    }
}

#[test]
fn a_ce3_544_case_a2_wqm_and_faithful_mask() {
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
    let exp_null_done = [0xF800_0890, 0x0000_0000];
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mov_dpp = |vdst: u32| vop1(0x01, vdst, 0xFA);

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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

    // Multi-quad 8 lanes: covered = {0, 6}; helpers = {1,2,3,4,5,7}.
    // Helper lane 4 holds `3` (< covered 5 and 100!) so WqmWide reduction of `v4`
    // MUST equal `min(100, ..., 3, ...) = 3` (NOT 5!) and quad-swap back to helpers!
    let lane_attrs_8: Vec<_> = [100u32, 80, 90, 70, 3, 60, 5, 40]
        .iter()
        .map(|&v| vec![(30, 0, [(v as f32).to_bits(), 0, 0, 0])])
        .collect();

    // 1. Positive Case A2 under WqmWide + downstream quad_perm(fi=1)
    let a2_wqm = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x25, 14, 0xC1),
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (14 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        0xD760_0005,
        (128 << 9) | (256 + 10),
        0xD760_0006,
        ((128 + 32) << 9) | (256 + 10),
        sop2(0x07, 4, 5, 6),
        sop1(0x04, 126, 14),
        vop1(0x01, 13, 4),
        S_MOV_B64_EXEC_S12,
        mov_dpp(12),
        dpp16_ext(0x055, 0xF, 0xF, false, true, 13),
        exp0([13, 12, 13, 12], true)[0],
        exp0([13, 12, 13, 12], true)[1],
        S_ENDPGM,
    ];
    let p_a2 = build(&a2_wqm, true);
    let m_a2 =
        emit_fragment_root(&p_a2, &bary_io(&p_a2), &root0, &[]).expect("Case A2 WqmWide lifts");
    let mut imgs = WaveImages::default();
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_a2.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1011_1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)][0],
            3,
            "Case A2 WqmWide includes helper=3 (exclude={exclude})"
        );
        assert_eq!(
            out[&(30, 0)][1],
            3,
            "Case A2 quad prop to helper (exclude={exclude})"
        );
    }

    // 2. Positive Case A2 under faithful narrowed mask (`v_cmp_lt_u32 50, v4`
    //    selects `{0=100, 1=80, 2=90, 3=70, 5=60}` -> min is 60!).
    let a2_narrow = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        vopc(0xC1, 128 + 50, 4), // vcc = (50 < v4): lanes {0,1,2,3,5}
        sop1(0x24, 16, 106),     // s_and_saveexec_b64 s[16:17], vcc
        sop1(0x25, 14, 0xC1),
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (14 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        0xD760_0005,
        (128 << 9) | (256 + 10),
        0xD760_0006,
        ((128 + 32) << 9) | (256 + 10),
        sop2(0x07, 4, 5, 6),
        sop1(0x04, 126, 14),
        sop1(0x04, 126, 16), // restore WqmWide
        vop1(0x01, 12, 4),
        S_MOV_B64_EXEC_S12,
        exp0([12, 12, 12, 12], true)[0],
        exp0([12, 12, 12, 12], true)[1],
        S_ENDPGM,
    ];
    let p_nar = build(&a2_narrow, true);
    let m_nar = emit_fragment_root(&p_nar, &bary_io(&p_nar), &root0, &[])
        .expect("Case A2 faithful narrowed mask lifts");
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_nar.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1011_1110,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)][0],
            60,
            "Case A2 narrowed mask min=60 (exclude={exclude})"
        );
    }

    // 3. Negative Case A2: `may_have_demote_at` MUST refuse!
    let a2_demote = [
        S_MOV_B64_S12_EXEC,
        0xBEFE_0480, // s_mov_b64 exec, 0 -> exp_null(done=1) demotes inactive
        exp_null_done[0],
        exp_null_done[1],
        S_MOV_B64_EXEC_S12,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x25, 14, 0xC1),
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (14 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        0xD760_0005,
        (128 << 9) | (256 + 10),
        0xD760_0006,
        ((128 + 32) << 9) | (256 + 10),
        sop2(0x07, 4, 5, 6),
        sop1(0x04, 126, 14),
        vop1(0x01, 12, 4),
        S_MOV_B64_EXEC_S12,
        exp0([12, 12, 12, 12], true)[0],
        exp0([12, 12, 12, 12], true)[1],
        S_ENDPGM,
    ];
    let p_dem = build(&a2_demote, true);
    let err_dem = refusal(emit_fragment_root(&p_dem, &bary_io(&p_dem), &root0, &[]));
    assert_eq!(err_dem, "dpp helper lane");

    // 4. Negative Case A2: unfaithful `v_x` (`v_mbcnt_lo`) under WqmWide MUST refuse!
    let a2_unfaithful = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        V_MBCNT_LO_V0[0],
        V_MBCNT_LO_V0[1],
        sop1(0x25, 14, 0xC1),
        0xD501_000A,
        0xC1 | ((256 + 0) << 9) | (14 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        0xD760_0005,
        (128 << 9) | (256 + 10),
        0xD760_0006,
        ((128 + 32) << 9) | (256 + 10),
        sop2(0x07, 4, 5, 6),
        sop1(0x04, 126, 14),
        vop1(0x01, 12, 4),
        S_MOV_B64_EXEC_S12,
        exp0([12, 12, 12, 12], true)[0],
        exp0([12, 12, 12, 12], true)[1],
        S_ENDPGM,
    ];
    let p_unf = build(&a2_unfaithful, true);
    assert_eq!(
        refusal(emit_fragment_root(&p_unf, &bary_io(&p_unf), &root0, &[])),
        "dpp helper lane"
    );

    // 5. Case A2 all-helper dummy quad exclusion (8-lane / 4x2 raster block model):
    //    Quad 0 (lanes 0..4, covered {0,1}, helpers {2,3}) holds px+py = [20, 21, 21, 22] -> OR = 23.
    //    Quad 1 (lanes 4..8, ALL helpers: helper_mask = 0b1111_1100) holds px+py = [22, 23, 23, 24] -> OR = 31.
    //    Case A2 MUST pre-reduce Quad 0 helpers (giving 23, not 21) AND mask all helpers back to ID=0
    //    via OpSelect before OpGroupNonUniformBitwiseOr so all-helper Quad 1 does NOT leak 24 -> 31!
    let a2_insts = instructions(&m_a2.words);
    let reduce_arg = a2_insts
        .iter()
        .find_map(|(op, ops)| (*op == OP_GROUP_NON_UNIFORM_U_MIN).then(|| ops[4]))
        .expect("Case A2 emits OpGroupNonUniformUMin");
    assert!(
        a2_insts
            .iter()
            .any(|(op, ops)| *op == OP_SELECT && ops[1] == reduce_arg),
        "Case A2 must OpSelect-mask helper invocations to identity before OpGroupNonUniform*"
    );

    let demo_words = demo_wave_reduce_words();
    let p_demo = build(&demo_words, true);
    let m_demo = emit_fragment_root(&p_demo, &bary_io(&p_demo), &root0, &[])
        .expect("demo_wave_reduce_words emits");
    let dummy_quad_attrs_8 = [
        vec![(30, 0, [12.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [12.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [13.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [14.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [15.5f32.to_bits(), 8.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [14.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [15.5f32.to_bits(), 9.5f32.to_bits(), 0, 0])],
    ];
    for exclude in [false, true] {
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &m_demo.words,
            &[],
            &mut mem,
            &dummy_quad_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1111_1100,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(
            out[&(30, 0)],
            vec![
                22.0f32.to_bits(),
                23.0f32.to_bits(),
                21.0f32.to_bits(),
                13.0f32.to_bits(),
            ],
            "Case A2 ignores all-helper dummy quad (exclude={exclude})"
        );
    }
}

#[test]
fn a_ce4_544_adversarial_refusals() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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
    let refuse_w32 = |words: &[u32], label: &str| {
        let prog = build(words, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[]).expect_err(label);
        let msg = match err {
            ShaderError::Unsupported { what, .. } => what,
            other => panic!("{label}: unexpected error {other:?}"),
        };
        assert!(
            msg == "dpp helper lane" || msg == "dpp unlaunched lane",
            "{label}: unexpected refusal {msg}"
        );
    };

    // 1. Partial reduction (only 8-lane xor-1/2/4, missing row_xmask:8 & row_bcast:15 -> lane 31 != FULL_WAVE)
    refuse_w32(
        &[
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x3D, 14, 0xC1),
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 10, 4),
            exp0([10, 10, 10, 10], true)[0],
            exp0([10, 10, 10, 10], true)[1],
            S_ENDPGM,
        ],
        "partial reduction refused",
    );

    // 2. Non-idempotent op (`v_add_nc_u32` `0x25` instead of `v_min_u32`)
    refuse_w32(
        &[
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x3D, 14, 0xC1),
            0xD501_000A,
            0x80 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x25, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x25, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x25, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x25, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x25, 10, 256 + 11, 10),
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 12, 4),
            exp0([12, 12, 12, 12], true)[0],
            exp0([12, 12, 12, 12], true)[1],
            S_ENDPGM,
        ],
        "non-idempotent v_add_nc_u32 refused",
    );

    // 3. Wrong identity (`v_min_u32` seeded with `0` instead of `u32::MAX`)
    refuse_w32(
        &[
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x3D, 14, 0xC1),
            0xD501_000A,
            0x80 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 11, 10),
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 12, 4),
            exp0([12, 12, 12, 12], true)[0],
            exp0([12, 12, 12, 12], true)[1],
            S_ENDPGM,
        ],
        "wrong identity 0 for v_min_u32 refused",
    );

    // 4. `bound_ctrl = 1` on `row_shr:8` when `ID != 0` (`v_min_u32` has `ID = u32::MAX`)
    refuse_w32(
        &[
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x3D, 14, 0xC1),
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x1 << 19) | (0x118 << 8) | 10, // bound_ctrl:1 with ID=u32::MAX!
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 11, 10),
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 12, 4),
            exp0([12, 12, 12, 12], true)[0],
            exp0([12, 12, 12, 12], true)[1],
            S_ENDPGM,
        ],
        "bound_ctrl=1 with ID!=0 refused",
    );

    // 5. Live-out intermediate VGPR `v11` (after 8-lane step, only 8-bit support!) used after region!
    refuse_w32(
        &[
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x3D, 14, 0xC1),
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 11, 0xE9, 10), // v11 has only 8-lane support!
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 11),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000C,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 12, 10),
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 13, 4),
            exp0([13, 11, 13, 11], true)[0], // v11 exported live-out -> partial support!
            exp0([13, 11, 13, 11], true)[1],
            S_ENDPGM,
        ],
        "live-out intermediate refused",
    );

    // 6. Non-RDNA2 DPP16 control (`0x142` `row_bcast:15`): `wave_reduce` rejects
    //    `0x142`, and direct emission in `wave.rs::dpp16` refuses `"dpp control"`.
    refuse_w32(
        &[
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x3D, 14, 0xC1),
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            vop2(0x13, 10, 0xFA, 10),
            (0xA << 28) | (0xF << 24) | (0x142 << 8) | 10,
            sop1(0x03, 126, 14),
            0xD760_0004,
            ((128 + 31) << 9) | (256 + 10),
            vop1(0x01, 12, 4),
            exp0([12, 12, 12, 12], true)[0],
            exp0([12, 12, 12, 12], true)[1],
            S_ENDPGM,
        ],
        "GCN3 row_bcast 0x142 reduction refused",
    );
    assert_eq!(
        refusal(emit_fragment(&fragment_words(
            &[],
            (0xA << 28) | (0xF << 24) | (0x142 << 8) | 5, // fi:0 HelperOff 0x142
            &[],
        ))),
        "dpp control"
    );
}

#[test]
fn a_ce5_547_sand_mask_intersection_w32_and_w64() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let mov_dpp = |vdst: u32| vop1(0x01, vdst, 0xFA);

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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

    let lane_attrs_8: Vec<_> = (0..8u32)
        .map(|l| {
            let val_a = match l {
                0 => 100.0f32,
                6 => 5.0f32,
                _ => 1.0f32, // helper values MUST NOT leak into Case A1!
            };
            vec![(30, 0, [val_a.to_bits(), (l as f32).to_bits(), 0, 0])]
        })
        .collect();

    for (wave64, exact_first, label) in [
        (false, true, "sand_exact_saved_w32"),
        (false, false, "sand_saved_exact_w32"),
        (true, true, "sand_exact_saved_w64"),
        (true, false, "sand_saved_exact_w64"),
    ] {
        let smov_op = if wave64 { 0x04 } else { 0x03 };
        let swqm_op = if wave64 { 0x0A } else { 0x09 };
        let saveexec_op = if wave64 { 0x25 } else { 0x3D };
        let sand_op = if wave64 { 0x0F } else { 0x0E };

        let mut w = vec![
            sop1(smov_op, 12, 126), // s12 = HelperOff exact EXEC
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),      // v4 = u32(val_a) under HelperOff
            sop1(swqm_op, 126, 126),     // EXEC = WqmWide
            sop1(saveexec_op, 14, 0xC1), // s14 = WqmWide, EXEC = -1
        ];
        if exact_first {
            w.push(sop2(sand_op, 16, 12, 14)); // s16 = s_exact & s_saved -> HelperOff!
        } else {
            w.push(sop2(sand_op, 16, 14, 12)); // s16 = s_saved & s_exact -> HelperOff!
        }
        w.extend([
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (16 << 18), // v_cndmask_b32 v10, -1, v4, s16
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 11, 10),
        ]);
        if wave64 {
            w.extend([
                0xD760_0004,
                (128 << 9) | (256 + 10),
                0xD760_0005,
                ((128 + 32) << 9) | (256 + 10),
                sop2(0x07, 4, 4, 5),
                vop1(0x01, 10, 4),
            ]);
        } else {
            w.extend([0xD760_0004, (128 << 9) | (256 + 10), vop1(0x01, 10, 4)]);
        }
        w.extend([
            sop1(smov_op, 126, 14), // restore WqmWide EXEC
            sop1(smov_op, 126, 12), // restore HelperOff EXEC
            mov_dpp(12),
            dpp16_ext(0x055, 0xF, 0xF, false, true, 10),
            exp0([10, 12, 10, 12], true)[0],
            exp0([10, 12, 10, 12], true)[1],
            S_ENDPGM,
        ]);

        let prog = build(&w, wave64);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        dump_module(&format!("dpp_partial_{label}"), &module.words);
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");
        assert!(!module.uses_subgroup_ballot, "{label}");

        // Verify Case A1 did NOT insert a quad pre-reduce before OpGroupNonUniformUMin.
        let insts = instructions(&module.words);
        let umin_pos = insts
            .iter()
            .position(|(op, _)| *op == OP_GROUP_NON_UNIFORM_U_MIN)
            .unwrap_or_else(|| panic!("{label}: expected OpGroupNonUniformUMin"));
        assert!(
            !insts[..umin_pos]
                .iter()
                .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_QUAD_SWAP),
            "{label}: Case A1 must not emit quad pre-reduce before OpGroupNonUniformUMin"
        );

        let mut imgs = WaveImages::default();
        for exclude in [false, true] {
            let mut mem = std::collections::BTreeMap::new();
            let out = eval_spirv_stage_wave_images_with(
                &module.words,
                &[],
                &mut mem,
                &lane_attrs_8,
                &mut imgs,
                FragmentSimConfig {
                    helper_mask: 0b1011_1110,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(out[&(30, 0)], vec![5, 5, 5, 5], "{label} exclude={exclude}");
        }
    }
}

#[test]
fn a_ce6_547_dead_temp_permlane_overwritten_and_loop_phi() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let sopp = |op: u32, rel: i32| 0xBF80_0000 | (op << 16) | ((rel as u32) & 0xFFFF);
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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

    let lane_attrs_8: Vec<_> = (0..8u32)
        .map(|l| {
            let val_a = match l {
                0 => 100.0f32,
                6 => 5.0f32,
                _ => 1.0f32,
            };
            vec![(30, 0, [val_a.to_bits(), (l as f32).to_bits(), 0, 0])]
        })
        .collect();

    // 1. `v_permlanex16_b32` temp VGPR `v11` overwritten after the region
    //    (implicit `old_dst` read on `v_mov_b32 v11, v4` under `HelperOff`).
    for (wave64, label) in [
        (false, "dead_temp_overwrite_w32"),
        (true, "dead_temp_overwrite_w64"),
    ] {
        let smov_op = if wave64 { 0x04 } else { 0x03 };
        let saveexec_op = if wave64 { 0x25 } else { 0x3D };
        let mut w = vec![
            sop1(smov_op, 12, 126),
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(saveexec_op, 14, 0xC1),
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B, // v_permlanex16_b32 v11, v10, 0, 0 -> partial support!
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 11, 10),
        ];
        if wave64 {
            w.extend([
                0xD760_0004,
                (128 << 9) | (256 + 10),
                0xD760_0005,
                ((128 + 32) << 9) | (256 + 10),
                sop2(0x07, 4, 4, 5),
                vop1(0x01, 10, 4),
            ]);
        } else {
            w.extend([0xD760_0004, (128 << 9) | (256 + 10), vop1(0x01, 10, 4)]);
        }
        w.extend([
            sop1(smov_op, 126, 14),
            vop2(0x25, 11, 0x87, 4), // v_add_nc_u32 v11, 7, v4 (overwrites v11; old_dst = v11_region!)
            exp0([10, 11, 10, 11], true)[0],
            exp0([10, 11, 10, 11], true)[1],
            S_ENDPGM,
        ]);

        let prog = build(&w, wave64);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        dump_module(&format!("dpp_partial_{label}"), &module.words);
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");

        let mut imgs = WaveImages::default();
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1011_1110,
                exclude_helpers_from_ballot_shuffle: true,
            },
        );
        assert_eq!(out[&(30, 0)], vec![5, 12, 5, 12], "{label}");
    }

    // 2. Reduction region inside a loop where a loop-carried header phi feeds
    //    `v_permlanex16_b32`'s own implicit `old_dst`.
    for (wave64, label) in [
        (false, "dead_temp_loop_phi_w32"),
        (true, "dead_temp_loop_phi_w64"),
    ] {
        let smov_op = if wave64 { 0x04 } else { 0x03 };
        let saveexec_op = if wave64 { 0x25 } else { 0x3D };
        let mut w = vec![
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2), // v4 = u32(val_a)
            sop1(0x03, 0, 0x80),    // s_mov_b32 s0, 0 (loop counter)
            vop1(0x01, 6, 0x80),    // v_mov_b32 v6, 0 (accumulator)
        ];
        let header_idx = w.len();
        w.extend([
            sop1(saveexec_op, 14, 0xC1),
            0xD501_000A,
            0xC1 | ((256 + 4) << 9) | (14 << 18),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x13, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x13, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B, // v_permlanex16_b32 v11, v10, 0, 0 (old_dst = loop phi!)
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x13, 10, 256 + 11, 10),
        ]);
        if wave64 {
            w.extend([
                0xD760_0004,
                (128 << 9) | (256 + 10),
                0xD760_0005,
                ((128 + 32) << 9) | (256 + 10),
                sop2(0x07, 4, 4, 5),
            ]);
        } else {
            w.extend([0xD760_0004, (128 << 9) | (256 + 10)]);
        }
        w.extend([
            sop1(smov_op, 126, 14), // restore EXEC
            vop2(0x25, 6, 4, 6),    // v_add_nc_u32 v6, s4, v6
            sop2(0x02, 0, 0, 0x81), // s_add_i32 s0, s0, 1
            sopc(0x04, 0, 0x82),    // s_cmp_lt_i32 s0, 2
        ]);
        let br_idx = w.len();
        let rel = (header_idx as isize) - (br_idx as isize + 1);
        w.push(sopp(0x05, rel as i32)); // s_cbranch_scc1 header
        w.extend([
            exp0([6, 6, 6, 6], true)[0],
            exp0([6, 6, 6, 6], true)[1],
            S_ENDPGM,
        ]);

        let prog = build(&w, wave64);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        dump_module(&format!("dpp_partial_{label}"), &module.words);
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");

        let mut imgs = WaveImages::default();
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            FragmentSimConfig {
                helper_mask: 0b1011_1110,
                exclude_helpers_from_ballot_shuffle: true,
            },
        );
        assert_eq!(out[&(30, 0)], vec![10, 10, 10, 10], "{label}");
    }
}

#[test]
fn a_ce7_547_dead_temp_negative_soundness() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let sopp = |op: u32, rel: i32| 0xBF80_0000 | (op << 16) | ((rel as u32) & 0xFFFF);
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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
    let refuse_w32 = |words: &[u32], label: &str| {
        let prog = build(words, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[]).expect_err(label);
        let msg = match err {
            ShaderError::Unsupported { what, .. } => what,
            other => panic!("{label}: unexpected error {other:?}"),
        };
        assert!(
            msg == "dpp helper lane" || msg == "dpp unlaunched lane",
            "{label}: unexpected refusal {msg}"
        );
    };

    let prefix = [
        sop1(0x03, 12, 126), // s12 = entry HelperOff EXEC
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x3D, 14, 0xC1),
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (14 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B, // v_permlanex16_b32 v11, v10, 0, 0
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        sop1(0x03, 126, 14),
    ];

    // 1. `v11` explicitly exported outside the region without overwrite -> MUST refuse.
    let mut explicit_use = prefix.to_vec();
    explicit_use.extend([
        exp0([10, 11, 10, 11], true)[0],
        exp0([10, 11, 10, 11], true)[1],
        S_ENDPGM,
    ]);
    refuse_w32(&explicit_use, "explicit read of permlane temp v11 refused");

    // 2. `v11` overwritten under narrowed `EXEC` (`v_cmpx`), then `EXEC` widened
    //    back to `s12` and `v11` explicitly exported -> MUST refuse.
    let mut narrow_overwrite = prefix.to_vec();
    narrow_overwrite.extend([
        0x7DA4_0880, // v_cmpx_eq_u32 0, v4 -> narrows EXEC without reading raw barycentrics
        vop1(0x01, 11, 256 + 4), // overwrites v11 only on narrowed lanes
        sop1(0x03, 126, 12), // restores wider entry EXEC!
        exp0([10, 11, 10, 11], true)[0],
        exp0([10, 11, 10, 11], true)[1],
        S_ENDPGM,
    ]);
    refuse_w32(
        &narrow_overwrite,
        "narrowed overwrite then wider read refused",
    );

    // 3. `v11` overwritten under `HelperOff`, then read cross-lane by `v_readlane_b32`
    //    (which can observe an inactive lane's `old_dst`) -> MUST refuse.
    let mut cross_lane_read = prefix.to_vec();
    cross_lane_read.extend([
        vop1(0x01, 11, 256 + 4),
        0xD760_0007,
        (128 << 9) | (256 + 11), // v_readlane_b32 s7, v11, 0
        vop1(0x01, 12, 7),
        exp0([10, 12, 10, 12], true)[0],
        exp0([10, 12, 10, 12], true)[1],
        S_ENDPGM,
    ]);
    refuse_w32(&cross_lane_read, "cross-lane read after overwrite refused");

    // 4. Gap 1 `s_and_b32` with live `SCC` read outside the region -> MUST refuse.
    let sand_live_scc = [
        sop1(0x03, 12, 126),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x09, 126, 126),   // s_wqm_b32 exec_lo, exec_lo
        sop1(0x3D, 14, 0xC1),   // s_or_saveexec_b32 s14, -1
        sop2(0x0E, 16, 12, 14), // s_and_b32 s16, s12, s14 (writes SCC!)
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (16 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        sop1(0x03, 126, 14),
        sop2(0x0A, 5, 0x81, 0x82), // s_cselect_b32 s5, 1, 2 (reads SCC from s_and_b32!)
        sop1(0x03, 126, 12),
        vop1(0x01, 12, 5),
        exp0([10, 12, 10, 12], true)[0],
        exp0([10, 12, 10, 12], true)[1],
        S_ENDPGM,
    ];
    refuse_w32(&sand_live_scc, "Gap 1 s_and live SCC refused");

    // 5. Gap 1 `s_and_b32` destination `s16` live outside the region -> MUST refuse.
    let sand_live_dst = [
        sop1(0x03, 12, 126),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x09, 126, 126),
        sop1(0x3D, 14, 0xC1),
        sop2(0x0E, 16, 12, 14),
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (16 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        sop1(0x03, 126, 14),
        sop1(0x03, 126, 12),
        0xD501_000C,
        0x80 | ((256 + 4) << 9) | (16 << 18), // v_cndmask_b32 v12, 0, v4, s16 (s16 live out!)
        exp0([10, 12, 10, 12], true)[0],
        exp0([10, 12, 10, 12], true)[1],
        S_ENDPGM,
    ];
    refuse_w32(&sand_live_dst, "Gap 1 s_and dst live out refused");

    // 6. Gap 1 Wave32 `s_and_b32` reading `exec_hi` (`Reg::S(127)`) -> MUST refuse.
    let sand_exec_hi = [
        sop1(0x03, 12, 126),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x3D, 14, 0xC1),
        sop2(0x0E, 16, 127, 14), // s_and_b32 s16, exec_hi, s14
        0xD501_000A,
        0xC1 | ((256 + 4) << 9) | (16 << 18),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B,
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        sop1(0x03, 126, 14),
        exp0([10, 10, 10, 10], true)[0],
        exp0([10, 10, 10, 10], true)[1],
        S_ENDPGM,
    ];
    refuse_w32(&sand_exec_hi, "Gap 1 Wave32 exec_hi in s_and refused");

    // 7. Gap 2 `prefill` (`set.inactive`) loop-carried `v_x` overwritten by
    //    `v_permlanex16_b32` temp `v11` -> MUST refuse (cannot zero `region.input`).
    let mut prefill_loop_vx = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        sop1(0x03, 0, 0x80),
        vop1(0x01, 6, 0x80),
        vop1(0x01, 11, 256 + 4),
    ];
    let loop_hdr = prefill_loop_vx.len();
    prefill_loop_vx.extend([
        sop1(0x07, 126, 126), // s_not_b32 exec_lo, exec_lo
        vop1(0x01, 11, 0xC1), // v_mov_b32 v11, -1 (old_dst = v11_phi = region.input!)
        sop1(0x07, 126, 126), // s_not_b32 exec_lo, exec_lo
        sop1(0x3D, 14, 0xC1), // s_or_saveexec_b32 s14, -1
        vop2(0x13, 10, 0xE9, 11),
        11 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10),
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10),
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B, // v_permlanex16_b32 v11, v10, 0, 0 -> clobbers v11 for next iteration!
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10),
        0xD760_0004,
        (128 << 9) | (256 + 10),
        sop1(0x03, 126, 14),
        vop2(0x25, 6, 4, 6),
        sop2(0x02, 0, 0, 0x81),
        sopc(0x04, 0, 0x82),
    ]);
    let loop_br = prefill_loop_vx.len();
    let loop_rel = (loop_hdr as isize) - (loop_br as isize + 1);
    prefill_loop_vx.push(sopp(0x05, loop_rel as i32));
    prefill_loop_vx.extend([
        exp0([6, 6, 6, 6], true)[0],
        exp0([6, 6, 6, 6], true)[1],
        S_ENDPGM,
    ]);
    refuse_w32(
        &prefill_loop_vx,
        "Gap 2 prefill loop-carried v_x clobbered by permlane temp refused",
    );
}

#[test]
fn wave_reduce_multi_region_dead_temp_and_opsel_58() {
    let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
    let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    };
    let sopc = |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;
    let sopp = |op: u32, rel: i32| 0xBF80_0000 | (op << 16) | ((rel as u32) & 0xFFFF);
    let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
    let vop2 =
        |op: u32, vdst: u32, src0: u32, vsrc1: u32| (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    let vintrp = |op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| {
        0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
    };
    let exp0 = |v: [u32; 4], done: bool| {
        [
            0xF800_000F | (u32::from(done) << 11),
            (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
        ]
    };
    let push_reduce = |w: &mut Vec<u32>,
                       wave64: bool,
                       vop2_op: u32,
                       sop2_op: u32,
                       id_code: u32,
                       in_vgpr: u32,
                       out_sgpr: u32,
                       opsel: u32| {
        let smov_op = if wave64 { 0x04 } else { 0x03 };
        let saveexec_op = if wave64 { 0x25 } else { 0x3D };
        w.extend([
            sop1(saveexec_op, 14, 0xC1),
            0xD501_000A,
            id_code | ((256 + in_vgpr) << 9) | (14 << 18),
            vop2(vop2_op, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(vop2_op, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(vop2_op, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(vop2_op, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B | ((opsel & 0xF) << 11), // v_permlanex16_b32 v11, v10, 0, 0
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(vop2_op, 10, 256 + 11, 10),
        ]);
        if wave64 {
            w.extend([
                0xD760_0000 | out_sgpr,
                (128 << 9) | (256 + 10),
                0xD760_0000 | (out_sgpr + 1),
                ((128 + 32) << 9) | (256 + 10),
                sop2(sop2_op, out_sgpr, out_sgpr, out_sgpr + 1),
            ]);
        } else {
            w.extend([0xD760_0000 | out_sgpr, (128 << 9) | (256 + 10)]);
        }
        w.push(sop1(smov_op, 126, 14));
    };

    let root0 = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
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
    let lane_attrs_8: Vec<_> = (0..8u32)
        .map(|l| {
            let val_a = match l {
                0 => 100.0f32,
                6 => 5.0f32,
                _ => 1.0f32,
            };
            vec![(30, 0, [val_a.to_bits(), (l as f32).to_bits(), 0, 0])]
        })
        .collect();
    let sim_cfg = FragmentSimConfig {
        helper_mask: 0b1011_1110,
        exclude_helpers_from_ballot_shuffle: true,
    };

    // 1. Back-to-back UMin -> UMax -> loop-carried BitwiseOr reusing v11.
    for (wave64, label) in [
        (false, "chain_min_max_loop_or_w32"),
        (true, "chain_min_max_loop_or_w64"),
    ] {
        let mut w = vec![
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vintrp(0, 3, 0, 1, 0),
            vintrp(1, 3, 0, 1, 1),
            vop1(0x07, 4, 256 + 2), // v4 = u32(val_a) -> {100, 5} on active lanes 0, 6
            vop1(0x07, 5, 256 + 3), // v5 = u32(val_b) -> {0, 6} on active lanes 0, 6
        ];
        push_reduce(&mut w, wave64, 0x13, 0x07, 0xC1, 4, 4, 0); // UMin -> s4 (writes v11)
        push_reduce(&mut w, wave64, 0x14, 0x09, 0x80, 4, 6, 0); // UMax -> s6 (reuses v11!)
        w.extend([
            sop1(0x03, 0, 0x80), // s_mov_b32 s0, 0
            vop1(0x01, 6, 0x80), // v_mov_b32 v6, 0
        ]);
        let hdr = w.len();
        w.push(vop2(0x25, 7, 0, 5)); // v_add_nc_u32 v7, s0, v5 -> {0,6}, {8,14}
        push_reduce(&mut w, wave64, 0x1C, 0x10, 0x80, 7, 8, 0); // BitwiseOr -> s8 (reuses v11 via phi!)
        w.extend([
            vop2(0x1C, 6, 8, 6),    // v_or_b32 v6, s8, v6 -> 0 | 6 | 14 = 14
            sop2(0x02, 0, 0, 0x88), // s_add_i32 s0, s0, 8
            sopc(0x04, 0, 0x90),    // s_cmp_lt_i32 s0, 16
        ]);
        let br = w.len();
        w.push(sopp(0x05, ((hdr as isize) - (br as isize + 1)) as i32));
        w.extend([
            vop1(0x01, 8, 4),
            vop1(0x01, 9, 6),
            exp0([8, 9, 6, 8], true)[0],
            exp0([8, 9, 6, 8], true)[1],
            S_ENDPGM,
        ]);

        let prog = build(&w, wave64);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");
        let mut imgs = WaveImages::default();
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            sim_cfg,
        );
        assert_eq!(out[&(30, 0)], vec![5, 100, 14, 5], "{label}");
    }

    // 2. Mutual cycle: two reductions in one loop sharing v11 via loop-header phis.
    for (wave64, label) in [
        (false, "mutual_cycle_w32"),
        (true, "mutual_cycle_w64"),
    ] {
        let mut w = vec![
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            sop1(0x03, 0, 0x80),
            vop1(0x01, 6, 0x80),
            vop1(0x01, 7, 0x80),
        ];
        let hdr = w.len();
        push_reduce(&mut w, wave64, 0x13, 0x07, 0xC1, 4, 4, 0); // UMin -> s4 (reads phi from R2!)
        push_reduce(&mut w, wave64, 0x14, 0x09, 0x80, 4, 6, 0); // UMax -> s6 (reads R1's v11!)
        w.extend([
            vop2(0x25, 6, 4, 6),
            vop2(0x25, 7, 6, 7),
            sop2(0x02, 0, 0, 0x81),
            sopc(0x04, 0, 0x82),
        ]);
        let br = w.len();
        w.push(sopp(0x05, ((hdr as isize) - (br as isize + 1)) as i32));
        w.extend([
            exp0([6, 7, 6, 7], true)[0],
            exp0([6, 7, 6, 7], true)[1],
            S_ENDPGM,
        ]);

        let prog = build(&w, wave64);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");
        let mut imgs = WaveImages::default();
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            sim_cfg,
        );
        assert_eq!(out[&(30, 0)], vec![10, 200, 10, 200], "{label}");
    }

    // 3. Unused upper opsel bits (0b1000, 0b1100) recognized by wave_reduce.
    for (opsel, label) in [(0b1000u32, "opsel_1000"), (0b1100u32, "opsel_1100")] {
        let mut w = vec![
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
        ];
        push_reduce(&mut w, false, 0x13, 0x07, 0xC1, 4, 4, opsel);
        w.extend([
            vop1(0x01, 8, 4),
            exp0([8, 8, 8, 8], true)[0],
            exp0([8, 8, 8, 8], true)[1],
            S_ENDPGM,
        ]);
        let prog = build(&w, false);
        let module = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert!(module.uses_subgroup_arithmetic, "{label}");
        assert!(!module.uses_subgroup_shuffle, "{label}");
        let mut imgs = WaveImages::default();
        let mut mem = std::collections::BTreeMap::new();
        let out = eval_spirv_stage_wave_images_with(
            &module.words,
            &[],
            &mut mem,
            &lane_attrs_8,
            &mut imgs,
            sim_cfg,
        );
        assert_eq!(out[&(30, 0)], vec![5, 5, 5, 5], "{label}");
    }

    // 4. Negative regression (a): Region 2 explicitly reads Region 1's v11 as ReduceInput::Vgpr.
    {
        let mut w = vec![
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
        ];
        push_reduce(&mut w, false, 0x13, 0x07, 0xC1, 4, 4, 0); // writes v11
        push_reduce(&mut w, false, 0x14, 0x09, 0x80, 11, 6, 0); // explicitly reads v11!
        w.extend([
            vop1(0x01, 8, 4),
            vop1(0x01, 9, 6),
            exp0([8, 9, 8, 9], true)[0],
            exp0([8, 9, 8, 9], true)[1],
            S_ENDPGM,
        ]);
        let prog = build(&w, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .expect_err("explicit read of R1 v11 by R2 input must refuse R1");
        let msg = match err {
            ShaderError::Unsupported { what, .. } => what,
            other => panic!("unexpected error {other:?}"),
        };
        assert!(
            msg == "dpp helper lane" || msg == "dpp unlaunched lane",
            "unexpected refusal {msg}"
        );
    }

    // 4b. Negative regression (a2): Region 2 prefill implicitly reads Region 1's v11 as ReduceInput::Vgpr.
    {
        let mut w = vec![
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
        ];
        push_reduce(&mut w, false, 0x13, 0x07, 0xC1, 4, 4, 0); // writes v11
        w.extend([
            sop1(0x07, 126, 126), // s_not_b32 exec_lo, exec_lo
            vop1(0x01, 11, 0x80), // v_mov_b32 v11, 0 (old_dst = R1's v11 = R2's input!)
            sop1(0x07, 126, 126), // s_not_b32 exec_lo, exec_lo
            sop1(0x3D, 14, 0xC1), // s_or_saveexec_b32 s14, -1
            vop2(0x14, 10, 0xE9, 11),
            11 | (0o6745_2301u32 << 8),
            vop2(0x14, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x14, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x14, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B,
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x14, 10, 256 + 11, 10),
            0xD760_0006,
            (128 << 9) | (256 + 10),
            sop1(0x03, 126, 14),
            vop1(0x01, 8, 4),
            vop1(0x01, 9, 6),
            exp0([8, 9, 8, 9], true)[0],
            exp0([8, 9, 8, 9], true)[1],
            S_ENDPGM,
        ]);
        let prog = build(&w, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .expect_err("prefill implicit read of R1 v11 as R2 input must refuse R1");
        let msg = match err {
            ShaderError::Unsupported { what, .. } => what,
            other => panic!("unexpected error {other:?}"),
        };
        assert!(
            msg == "dpp helper lane" || msg == "dpp unlaunched lane",
            "unexpected refusal {msg}"
        );
    }

    // 5. Negative regression (b): Region 2 fails Case A2 faithfulness -> dependent Region 1 stays rejected.
    {
        let mut w = vec![
            sop1(0x03, 12, 126), // s12 = entry HelperOff EXEC
            vintrp(0, 2, 0, 0, 0),
            vintrp(1, 2, 0, 0, 1),
            vop1(0x07, 4, 256 + 2),
            // v13 written only under HelperOff -> NOT faithful on WqmWide mask s16.
            vop1(0x01, 13, 256 + 4),
        ];
        push_reduce(&mut w, false, 0x13, 0x07, 0xC1, 4, 4, 0); // R1 (A1) writes v11
        w.extend([
            sop1(0x09, 16, 12),   // s_wqm_b32 s16, s12 (WqmWide mask -> Case A2!)
            sop1(0x3D, 14, 0xC1), // s_or_saveexec_b32 s14, -1
            0xD501_000A,
            0x80 | ((256 + 13) << 9) | (16 << 18), // unfaithful v13 under WqmWide s16
            vop2(0x14, 10, 0xE9, 10),
            10 | (0o6745_2301u32 << 8),
            vop2(0x14, 10, 0xE9, 10),
            10 | (0o5476_1032u32 << 8),
            vop2(0x14, 10, 0xE9, 10),
            10 | (0o3210_7654u32 << 8),
            vop2(0x14, 10, 0xFA, 10),
            (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
            0xD778_000B, // R2 (unfaithful A2) reads R1's v11 as old_dst
            (256 + 10) | (128 << 9) | (128 << 18),
            vop2(0x14, 10, 256 + 11, 10),
            0xD760_0006,
            (128 << 9) | (256 + 10),
            sop1(0x03, 126, 14),
            vop1(0x01, 8, 4),
            vop1(0x01, 9, 6),
            exp0([8, 9, 8, 9], true)[0],
            exp0([8, 9, 8, 9], true)[1],
            S_ENDPGM,
        ]);
        let prog = build(&w, false);
        let err = emit_fragment_root(&prog, &bary_io(&prog), &root0, &[])
            .expect_err("unfaithful Case A2 R2 must NOT justify dependent A1 R1");
        let msg = match err {
            ShaderError::Unsupported { what, .. } => what,
            other => panic!("unexpected error {other:?}"),
        };
        assert!(
            msg == "dpp helper lane" || msg == "dpp unlaunched lane",
            "unexpected refusal {msg}"
        );
    }
}
