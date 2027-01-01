//! Integer and constant 64-bit pairs used as wave masks (#379).
//!
//! The rule under test is the ISA's, modelled here independently of the
//! lowering: a 64-bit value used as a wave mask means bit `lane` of the
//! value for each invocation (`bit(pair, lane)` below), never "the pair is
//! nonzero"; a mask arriving as an integer phi arm is its packed lane bits
//! (one ballot). Every case executes the emitted module with the wave
//! interpreter and compares against that model, in wave32 and wave64,
//! including a mixed-bit constant and a pair whose only set bit is above
//! lane 31. Refusals assert their `ShaderError::Unsupported` name.
use super::*;
use crate::io::{Input, Io};

const OUT: u64 = 0x1000;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | sdst << 8 | vdst,
        src[2] << 18 | src[1] << 9 | src[0],
    ]
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

/// `global_store_dword v[addr], v[data], s[0:1] offset:N`.
const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, data << 8 | addr]
}

/// `v_cndmask_b32 v[d], 0, 1, <mask>` (VOP3 0x101).
const fn mask_to_vgpr(vdst: u32, mask: u32) -> [u32; 2] {
    vop3(0x101, vdst, 0, [0x80, 0x81, mask])
}

/// The independent per-lane bit model: bit `lane` of the 64-bit pair.
fn bit(pair: u64, lane: u32) -> bool {
    lane < 64 && (pair >> lane) & 1 == 1
}

fn emit_wave(
    name: &str,
    words: &[u32],
    wave64: bool,
    push_dwords: u32,
    local_size: [u32; 3],
) -> SpirvModule {
    let program = build(words, wave64);
    let module = emit_compute(&program, &thread_id_io(&program), push_dwords, local_size)
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    assert_eq!(
        module.required_subgroup_size,
        Some(if wave64 { 64 } else { 32 }),
        "{name}: an integer-mask lane read pins the wave width"
    );
    dump_module(name, &module.words);
    module
}

/// The dword each simulated lane stored at `OUT + 4 * lane`, if it stored.
fn stored(module: &SpirvModule, push: &[u32], lanes: usize) -> Vec<Option<u32>> {
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&module.words, push, lanes, &mut mem);
    (0..lanes as u64)
        .map(|lane| mem.get(&(OUT + 4 * lane)).copied())
        .collect()
}

/// `v7 = lane; <middle>; v0 = v7 << 2; store v[data] at [v0]`.
fn lane_store(data: u32) -> Vec<u32> {
    let mut words = vec![vop1(1, 7, 256), vop1(1, 0, 263), 0x3400_0082];
    words.extend_from_slice(&store(0, data, 0));
    words.push(S_ENDPGM);
    words
}

#[test]
fn mov_b64_exec_from_inline_constants_matches_per_lane_bits() {
    // v1 = 0; save exec; exec = <inline const>; v1 = 7; restore; store v1.
    // Lane `l` keeps 7 exactly when bit `l` of the sign-extended inline
    // constant pair is set (all-ones and zero included).
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        for code in [128u32, 193, 138, 129, 192] {
            let value: i64 = if code <= 192 {
                i64::from(code - 128)
            } else {
                -(i64::from(code - 192))
            };
            let pair = value as u64;
            let mut words = vec![
                vop1(1, 1, 128),    // v1 = 0
                sop1(4, 14, 126),   // s_mov_b64 s[14:15], exec
                sop1(4, 126, code), // s_mov_b64 exec, <const>
                vop1(1, 1, 135),    // v1 = 7
                sop1(4, 126, 14),   // s_mov_b64 exec, s[14:15]
            ];
            words.extend(lane_store(1));
            let program = build(&words, wave64);
            assert_eq!(program.blocks[0].insts[2].name(), "s_mov_b64");
            let name = format!("mov_exec_const_{code}_w64_{wave64}");
            // All-zero / all-one constants fold to a constant boolean and
            // pin no wave width; a mixed-bit constant reads the lane.
            let folded = (wave64 && (pair == 0 || pair == u64::MAX))
                || (!wave64 && (pair as u32 == 0 || pair as u32 == u32::MAX));
            let module = emit_compute(&program, &thread_id_io(&program), 2, [width, 1, 1])
                .unwrap_or_else(|error| panic!("{name}: {error:?}"));
            assert_eq!(
                module.required_subgroup_size,
                (!folded).then_some(width),
                "{name}: folded constants pin nothing, mixed bits pin the wave"
            );
            dump_module(&name, &module.words);
            let got = stored(&module, &[OUT as u32, 0], 16);
            let want: Vec<Option<u32>> = (0..16)
                .map(|lane| Some(if bit(pair, lane) { 7 } else { 0 }))
                .collect();
            assert_eq!(got, want, "{name} code={code} pair={pair:#x}");
        }
    }
}

#[test]
fn mov_b64_exec_from_integer_pair_matches_per_lane_bits() {
    // The push pair s[2:3] becomes EXEC; v1 (preset 0) becomes 9 on its
    // lanes. In wave32 the high dword supplies no lanes.
    let pairs: [u64; 7] = [
        0,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAA,
        1 << 37,
        1 << 63,
        0b1010,
        1 << 32,
    ];
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for pair in pairs {
            let mut words = vec![
                vop1(1, 1, 128),  // v1 = 0
                sop1(4, 14, 126), // save exec
                sop1(3, 12, 2),   // s_mov_b32 s12, s2
                sop1(3, 13, 3),   // s_mov_b32 s13, s3
                sop1(4, 126, 12), // s_mov_b64 exec, s[12:13]
                vop1(1, 1, 137),  // v1 = 9
                sop1(4, 126, 14), // restore
            ];
            words.extend(lane_store(1));
            let program = build(&words, wave64);
            assert_eq!(program.blocks[0].insts[2].name(), "s_mov_b32");
            assert_eq!(program.blocks[0].insts[4].name(), "s_mov_b64");
            let name = format!("mov_exec_pair_{pair:#x}_w64_{wave64}");
            let module = emit_wave(&name, &words, wave64, 4, [width, 1, 1]);
            let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
            let got = stored(&module, &push, lanes);
            let want: Vec<Option<u32>> = (0..lanes as u32)
                .map(|lane| Some(if bit(pair, lane) { 9 } else { 0 }))
                .collect();
            assert_eq!(got, want, "{name} pair={pair:#x}");
        }
    }
}

#[test]
fn cndmask_with_integer_pair_mask_matches_per_lane_bits() {
    // v3 = s[2:3] ? 1 : 0 per lane, the push pair as the mask operand.
    let pairs: [u64; 7] = [
        0,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAA,
        1 << 37,
        1 << 63,
        0b1010,
        1 << 32,
    ];
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for pair in pairs {
            let mut words = vec![];
            words.extend(mask_to_vgpr(3, 2));
            words.extend(lane_store(3));
            let program = build(&words, wave64);
            assert_eq!(program.blocks[0].insts[0].name(), "v_cndmask_b32");
            let name = format!("cndmask_int_{pair:#x}_w64_{wave64}");
            let module = emit_wave(&name, &words, wave64, 4, [width, 1, 1]);
            let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
            let got = stored(&module, &push, lanes);
            let want: Vec<Option<u32>> = (0..lanes as u32)
                .map(|lane| Some(u32::from(bit(pair, lane))))
                .collect();
            assert_eq!(got, want, "{name} pair={pair:#x}");
        }
    }
}

#[test]
fn saveexec_with_integer_pair_source_matches_per_lane_bits_and_scc() {
    // v1 = 7; s[16:17] = exec; exec &= <push pair>; v1 = 9; s8 = SCC ? 1 : 0;
    // restore; store v1 per lane and s8 (uniform) at OUT + 0x100.
    let pairs: [u64; 5] = [0, u64::MAX, 1 << 37, 0b1010, 1 << 63];
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for pair in pairs {
            let mut words = vec![
                vop1(1, 1, 135), // v1 = 7
                sop1(3, 12, 2),
                sop1(3, 13, 3),
                sop1(0x24, 16, 12),        // s_and_saveexec_b64 s[16:17], s[12:13]
                vop1(1, 1, 137),           // v1 = 9
                sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0 (SCC)
                sop1(4, 126, 16),          // s_mov_b64 exec, s[16:17]
            ];
            words.extend(lane_store(1));
            // The uniform SCC sentinel: v4 = s8; v0 = 0; store v4 at +0x100.
            words.pop();
            words.extend([vop1(1, 4, 8), vop1(1, 0, 128)]);
            words.extend(store(0, 4, 0x100));
            words.push(S_ENDPGM);
            let program = build(&words, wave64);
            assert_eq!(program.blocks[0].insts[3].name(), "s_and_saveexec_b64");
            assert_eq!(program.blocks[0].insts[5].name(), "s_cselect_b32");
            let name = format!("saveexec_int_{pair:#x}_w64_{wave64}");
            let module = emit_wave(&name, &words, wave64, 4, [width, 1, 1]);
            let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(&module.words, &push, lanes, &mut mem);
            let got: Vec<Option<u32>> = (0..lanes as u64)
                .map(|lane| mem.get(&(OUT + 4 * lane)).copied())
                .collect();
            let want: Vec<Option<u32>> = (0..lanes as u32)
                .map(|lane| Some(if bit(pair, lane) { 9 } else { 7 }))
                .collect();
            assert_eq!(got, want, "{name} pair={pair:#x}");
            // SCC is the 64-bit result's zero test: in wave32 the high
            // dword's bits are not lanes and the entry exec high is zero,
            // so only the low dword can set it.
            let scc_nonzero = if wave64 { pair != 0 } else { pair as u32 != 0 };
            assert_eq!(
                mem[&(OUT + 0x100)],
                u32::from(scc_nonzero),
                "{name} SCC pair={pair:#x}"
            );
        }
    }
}

#[test]
fn and_or_andn2_mixed_with_integer_pair_match_per_lane_bits() {
    // exec is narrowed to lane 0, then `op exec, exec, s[2:3]` mixes the
    // mask with the push integer pair; v1 (preset 0) becomes 9 on the
    // result's lanes. The model applies the op to (lane == 0) and bit.
    let pairs: [u64; 4] = [0, u64::MAX, 0b1010, 1 << 37];
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for (label, op, model) in [("and", 0x0F_u32, 0u8), ("or", 0x11, 1), ("andn2", 0x15, 2)] {
            for pair in pairs {
                let mut words = vec![
                    vop1(1, 1, 128),       // v1 = 0
                    sop1(4, 14, 126),      // save full exec
                    0x7DA4_0080,           // v_cmpx_eq_u32 0, v0 (lane 0 only)
                    sop2(op, 126, 126, 2), // s_<op>_b64 exec, exec, s[2:3]
                    vop1(1, 1, 137),       // v1 = 9
                    sop1(4, 126, 14),      // restore
                ];
                words.extend(lane_store(1));
                let program = build(&words, wave64);
                assert_eq!(
                    program.blocks[0].insts[3].name(),
                    format!("s_{label}_b64"),
                    "op {op:#x} for {label}"
                );
                let name = format!("mixed_{label}_{pair:#x}_w64_{wave64}");
                let module = emit_wave(&name, &words, wave64, 4, [width, 1, 1]);
                let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
                let got = stored(&module, &push, lanes);
                let want: Vec<Option<u32>> = (0..lanes as u32)
                    .map(|lane| {
                        let hit = match model {
                            0 => lane == 0 && bit(pair, lane),
                            1 => lane == 0 || bit(pair, lane),
                            _ => lane == 0 && !bit(pair, lane),
                        };
                        Some(if hit { 9 } else { 0 })
                    })
                    .collect();
                assert_eq!(got, want, "{name} model={model}");
            }
        }
    }

    // Ordinary integer destination: `s_and_b64 s[12:13], exec, s[2:3]` under
    // the full entry EXEC materialises the pair's bits, read back through
    // an integer-pair `v_cndmask_b32`.
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for pair in pairs {
            let mut words = vec![sop2(0x0F, 12, 126, 2)];
            words.extend(mask_to_vgpr(3, 12));
            words.extend(lane_store(3));
            let name = format!("mixed_and_dest_{pair:#x}_w64_{wave64}");
            let module = emit_wave(&name, &words, wave64, 4, [width, 1, 1]);
            let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
            let got = stored(&module, &push, lanes);
            let want: Vec<Option<u32>> = (0..lanes as u32)
                .map(|lane| Some(u32::from(bit(pair, lane))))
                .collect();
            assert_eq!(got, want, "{name}");
        }
    }

    // A live SCC after a mixed `s_and_b64` into an ordinary pair is the
    // ballot zero test over the whole wave (whole-wave local size here).
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for pair in pairs {
            let mut words = vec![
                vop1(1, 2, 128),        // v2 = 0 (the uniform store address)
                vop1(1, 1, 135),        // v1 = 7
                sop2(0x0F, 12, 126, 2), // s_and_b64 s[12:13], exec, s[2:3]
                0xBF84_0001,            // s_cbranch_scc0 -> store
                vop1(1, 1, 170),        // v1 = 42
            ];
            words.extend(store(2, 1, 0));
            words.push(S_ENDPGM);
            let program = build(&words, wave64);
            let module = emit_compute(&program, &no_io(), 4, [width, 1, 1])
                .unwrap_or_else(|error| panic!("mixed scc w64={wave64}: {error:?}"));
            dump_module(&format!("mixed_and_scc_{pair:#x}_{wave64}"), &module.words);
            let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(&module.words, &push, lanes, &mut mem);
            let nonzero = if wave64 { pair != 0 } else { pair as u32 != 0 };
            assert_eq!(
                mem[&OUT],
                if nonzero { 42 } else { 7 },
                "mixed and SCC pair={pair:#x} w64={wave64}"
            );
        }
    }
}

#[test]
fn phi_mask_join_round_trip_matches_per_lane_bits() {
    // s2 (push) selects the arm: s2 == 0 takes the integer pair s[4:5]
    // (push), the fallthrough arm stores the entry EXEC mask pair. Both
    // join at s[12:13] and feed a `v_cndmask_b32`: the mask arm round-trips
    // mask -> ballot -> integer -> bit `lane`, the integer arm is bit
    // `lane` of its pair.
    //
    //  0: s_cmp_eq_u32 s2, 0
    //  4: s_cbranch_scc1 -> 16
    //  8: s_mov_b64 s[12:13], exec ; s_branch -> 24
    // 16: s_mov_b32 s12, s4 ; s_mov_b32 s13, s5
    // 24: v_cndmask_b32 v3, 0, 1, s[12:13] ; store v3 per lane
    let mut words = vec![
        0xBF06_8002,    // s_cmp_eq_u32 s2, 0
        0xBF85_0002,    // s_cbranch_scc1 -> 16
        0xBE8C_047E,    // s_mov_b64 s[12:13], exec
        0xBF82_0002,    // s_branch -> 24
        sop1(3, 12, 4), // s_mov_b32 s12, s4
        sop1(3, 13, 5), // s_mov_b32 s13, s5
    ];
    words.extend(mask_to_vgpr(3, 12));
    words.extend(lane_store(3));
    let pair: u64 = 0x0000_0020_0000_000A; // bits 1, 3 and 37
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        let program = build(&words, wave64);
        assert_eq!(program.blocks[0].insts[0].name(), "s_cmp_eq_u32");
        let name = format!("phi_mask_join_w64_{wave64}");
        let module = emit_wave(&name, &words, wave64, 6, [width, 1, 1]);
        for sel in [0u32, 1] {
            let push = [OUT as u32, 0, sel, 0, pair as u32, (pair >> 32) as u32];
            let got = stored(&module, &push, lanes);
            let want: Vec<Option<u32>> = (0..lanes as u32)
                .map(|lane| {
                    // sel == 0 takes the integer arm (the compare is true);
                    // otherwise the arm is the full entry EXEC mask.
                    Some(if sel == 0 {
                        u32::from(bit(pair, lane))
                    } else {
                        1
                    })
                })
                .collect();
            assert_eq!(got, want, "{name} sel={sel}");
        }
    }
}

#[test]
fn integer_mask_refusals_are_named_and_partial_scc_is_refused() {
    // A pair starting at a high mask dword, a 32-bit literal, and a whole-mask
    // flag are not integer pairs: each refused by its form's name.
    for (words, want) in [
        (vec![sop1(4, 126, 107), S_ENDPGM], "s_mov_b64"),
        (vec![sop1(4, 126, 255), 0x1234_5678, S_ENDPGM], "s_mov_b64"),
        (vec![sop1(4, 126, 253), S_ENDPGM], "raw mask write"),
    ] {
        assert_eq!(compute_refusal(&build(&words, true), 0), want);
    }
    // Unaligned integer cndmask mask (s[13:14]) and undefined integer pair.
    let mut odd = vec![];
    odd.extend(mask_to_vgpr(3, 13));
    odd.push(S_ENDPGM);
    assert_eq!(compute_refusal(&build(&odd, true), 4), "cndmask mask");
    let mut undef = vec![];
    undef.extend(mask_to_vgpr(3, 12));
    undef.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&undef, true), 0),
        "cndmask mask is not defined"
    );
    // Saveexec from a pair starting at its high dword, and from an
    // undefined pair.
    assert_eq!(
        compute_refusal(
            &build(&[sop1(3, 13, 2), sop1(0x24, 14, 13), S_ENDPGM], false),
            4
        ),
        "saveexec source"
    );
    assert_eq!(
        compute_refusal(&build(&[sop1(0x24, 14, 12), S_ENDPGM], false), 0),
        "saveexec source"
    );
    // A mixed logic op with a 32-bit literal source has no 64-bit integer
    // meaning and stays refused by the op's name.
    assert_eq!(
        compute_refusal(
            &build(&[sop2(0x0F, 12, 126, 255), 0x1234_5678, S_ENDPGM], false),
            0
        ),
        "s_and_b64"
    );
    // A live SCC of a mixed `s_or_b64` in a partial wave: the integer
    // operand's unlaunched bits are not provably zero, so the ballot zero
    // test would not be the hardware SCC (`compute_refusal` uses a
    // one-thread workgroup).
    let words = [
        sop2(0x11, 126, 126, 2),   // s_or_b64 exec, exec, s[2:3]
        sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0
        S_ENDPGM,
    ];
    assert_eq!(
        compute_refusal(&build(&words, true), 4),
        "scc after arithmetic"
    );
}

#[test]
fn mov_b64_exec_minus_one_may_enable_unlaunched_lanes_only_in_a_partial_wave() {
    // `s_mov_b64 exec, -1` enables every lane bit in an integer constant;
    // in a partial wave those include lanes the subgroup does not hold, so
    // a following `fi = 1` DPP refuses as `dpp unlaunched lane`. In a whole
    // wave the same program emits.
    let words = [
        0x3408_0082,       // v_lshlrev_b32 v4, 2, v0
        0x7E04_02C1,       // v_mov_b32 v2, -1
        sop1(4, 126, 193), // s_mov_b64 exec, -1
        0x7E04_02FA,       // v_mov_b32_dpp v2, v0
        dpp16_ext(0x101, 0xF, 0xF, false, true, 0),
        0xDC70_8000, // global_store_dword v4, v2, s[0:1]
        0x0000_0204,
        S_ENDPGM,
    ];
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[2].name(), "s_mov_b64");
    let refusal = |local_size: [u32; 3], wave64: bool| {
        let program = build(&words, wave64);
        let io = Io {
            inputs: vec![(
                program
                    .inputs
                    .iter()
                    .find(|(reg, _)| *reg == Reg::V(0))
                    .map(|(_, value)| *value)
                    .expect("v0"),
                Input::ThreadIdInGroup(0),
            )],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        match emit_compute(&program, &io, 2, local_size) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected a refusal, got {other:?}"),
            Ok(module) => {
                dump_module(
                    &format!("mov_exec_minus_one_dpp_w{}_{}", wave64, local_size[0]),
                    &module.words,
                );
                ""
            }
        }
    };
    assert_eq!(refusal([20, 1, 1], false), "dpp unlaunched lane");
    assert_eq!(refusal([40, 1, 1], true), "dpp unlaunched lane");
    assert_eq!(refusal([32, 1, 1], false), "");
    assert_eq!(refusal([64, 1, 1], true), "");
}

/// Round-1 fix 1: a mixed logic op into an ordinary pair materialises by
/// ballot, which packs only launched lanes. When the analysis cannot prove
/// the destination's unlaunched bits zero (here the EXEC came from
/// `s_mov_b64 exec, -1`, whose unlaunched bits are set on the console),
/// the ballot write refuses as `unlaunched mask bits`; with the entry EXEC
/// (unlaunched bits provably zero) the partial-wave program emits and
/// reads back per-lane bits.
#[test]
fn mixed_and_into_ordinary_pair_refuses_unprovable_unlaunched_bits() {
    let refusal = |words: &[u32], wave64: bool, local_size: [u32; 3]| {
        let program = build(words, wave64);
        match emit_compute(&program, &no_io(), 4, local_size) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected a refusal, got {other:?}"),
            Ok(_) => "",
        }
    };
    let from_minus_one = [
        sop1(4, 126, 193),      // s_mov_b64 exec, -1
        sop2(0x0F, 12, 126, 2), // s_and_b64 s[12:13], exec, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(&from_minus_one, true, [40, 1, 1]),
        "unlaunched mask bits"
    );
    assert_eq!(
        refusal(&from_minus_one, false, [20, 1, 1]),
        "unlaunched mask bits"
    );
    assert_eq!(refusal(&from_minus_one, true, [64, 1, 1]), "");
    // Whole-wave wave32 still refuses: the destination's upper dword
    // (bits 32..64 of the `-1` EXEC) is not provably zero or all-ones in
    // the wave32-upper analysis, the existing rule for a materialised
    // high half.
    assert_eq!(
        refusal(&from_minus_one, false, [32, 1, 1]),
        "unlaunched mask bits"
    );

    // Entry EXEC: unlaunched bits provably zero, partial waves emit and
    // the ballot reads back as bit `lane` of the push pair.
    let pair: u64 = 0b1010 | (1 << 37);
    for (wave64, local_size, lanes) in [(true, [40, 1, 1], 40usize), (false, [20, 1, 1], 20)] {
        let mut words = vec![sop2(0x0F, 12, 126, 2)]; // s_and_b64 s[12:13], exec, s[2:3]
        words.extend(mask_to_vgpr(3, 12));
        words.extend(lane_store(3));
        let name = format!("mixed_and_partial_w64_{wave64}");
        let module = emit_wave(&name, &words, wave64, 4, local_size);
        let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
        let got = stored(&module, &push, lanes);
        let want: Vec<Option<u32>> = (0..lanes as u32)
            .map(|lane| Some(u32::from(bit(pair, lane))))
            .collect();
        assert_eq!(got, want, "{name}");
    }
}

/// Round-1 fixes 2+3: a lone odd-dword phi whose mask arm is the high half
/// of a saved pair (`s_mov_b64 s[12:13], s[14:15]`) ballots the high half:
/// wave32 stores the tracked upper bits (0 from the entry EXEC), wave64
/// the ballot's high component. The program ballots without any lane read
/// (an integer read of the phi), so it also pins the wave width.
#[test]
fn phi_mask_arm_at_a_lone_odd_dword_is_the_high_half() {
    // v4 = lane*4; s[14:15] = exec; if (s2 == 0) s13 = 7 else s[12:13] = s[14:15];
    // join: store s13 per lane.
    let mut words = vec![
        0x3408_0082,      // v_lshlrev_b32 v4, 2, v0
        sop1(4, 14, 126), // s_mov_b64 s[14:15], exec
        0xBF06_8002,      // s_cmp_eq_u32 s2, 0
        0xBF85_0002,      // s_cbranch_scc1 -> 24 (integer arm)
        sop1(4, 12, 14),  // s_mov_b64 s[12:13], s[14:15]
        0xBF82_0001,      // s_branch -> 28 (join)
        sop1(3, 13, 135), // s_mov_b32 s13, 7
        vop1(1, 3, 13),   // v_mov_b32 v3, s13
    ];
    words.extend(store(4, 3, 0));
    words.push(S_ENDPGM);
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let program = build(&words, wave64);
        assert!(
            program
                .blocks
                .iter()
                .flat_map(|block| &block.insts)
                .any(|inst| inst.name() == "s_mov_b64")
        );
        let name = format!("phi_lone_odd_w64_{wave64}");
        let module = emit_wave(&name, &words, wave64, 3, [width, 1, 1]);
        assert_eq!(
            module.required_subgroup_size,
            Some(width),
            "{name}: a ballot-only program pins the wave width"
        );
        for sel in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, sel], width as usize);
            let mask_arm = if wave64 { u32::MAX } else { 0 };
            let want: Vec<Option<u32>> = vec![Some(if sel == 0 { 7 } else { mask_arm })];
            assert!(
                got.iter().all(|v| *v == want[0]),
                "{name} sel={sel}: got {got:?}"
            );
        }
    }
}

/// Round-1 fix 2 (other half): a wave32 b32 saveexec mask at an odd code
/// (s13) is the low half, not the high half — even with a (dead) s12 phi
/// beside it. Its ballot is the packed low bits.
#[test]
fn phi_wave32_b32_mask_at_an_odd_code_is_the_low_half() {
    // v4 = lane*4; if (s2 == 0) { s12 = 2; s13 = 7 }
    // else { s12 = 1; s_and_saveexec_b32 s13, exec } ; store s13 per lane.
    let mut words = vec![
        0x3408_0082,         // v_lshlrev_b32 v4, 2, v0
        0xBF06_8002,         // s_cmp_eq_u32 s2, 0
        0xBF85_0003,         // s_cbranch_scc1 -> 24 (integer arm)
        sop1(3, 12, 129),    // s_mov_b32 s12, 1
        sop1(0x3C, 13, 126), // s_and_saveexec_b32 s13, exec
        0xBF82_0002,         // s_branch -> 32 (join)
        sop1(3, 12, 130),    // s_mov_b32 s12, 2
        sop1(3, 13, 135),    // s_mov_b32 s13, 7
        vop1(1, 3, 13),      // v_mov_b32 v3, s13
    ];
    words.extend(store(4, 3, 0));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert!(
        program
            .blocks
            .iter()
            .flat_map(|block| &block.insts)
            .any(|inst| inst.name() == "s_and_saveexec_b32")
    );
    let module = emit_wave("phi_b32_odd_low", &words, false, 3, [32, 1, 1]);
    assert_eq!(module.required_subgroup_size, Some(32));
    for sel in [0u32, 1] {
        let got = stored(&module, &[OUT as u32, 0, sel], 32);
        // sel == 0 takes the integer arm; otherwise the b32 saved mask is
        // the full entry EXEC, whose packed low bits are all ones.
        let want = if sel == 0 { 7 } else { u32::MAX };
        assert!(
            got.iter().all(|v| *v == Some(want)),
            "sel={sel}: got {got:?}"
        );
    }
}

/// Graphics stages now allow integer masks with subgroup size pinning (#446).
/// Verify `v_cndmask_b32 v3, 0, 1, s[2:3]` lifts cleanly in both Vertex and
/// Fragment with `required_subgroup_size == Some(32)` (and Fragment writes out
/// the expected masked value), matching Compute.
#[test]
fn integer_mask_in_graphics_stages_lifts_with_subgroup_size() {
    let mut words = vec![];
    words.extend(mask_to_vgpr(3, 2)); // v_cndmask_b32 v3, 0, 1, s[2:3]
    words.push(S_ENDPGM);
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let vert_words = {
        let mut w = vec![];
        w.extend(mask_to_vgpr(3, 2)); // v_cndmask_b32 v3, 0, 1, s[2:3]
        w.extend([0xF800_08CF, 0x0303_0303]); // exp pos0 v3, v3, v3, v3 done
        w.push(S_ENDPGM);
        w
    };
    let frag_words = {
        let mut w = vec![];
        w.extend(mask_to_vgpr(3, 2)); // v_cndmask_b32 v3, 0, 1, s[2:3]
        w.extend([0xF800_180F, 0x0303_0303]); // exp mrt0 v3, v3, v3, v3 done vm
        w.push(S_ENDPGM);
        w
    };
    for (config, code) in [
        (StageConfig::Vertex, vert_words.as_slice()),
        (StageConfig::Fragment, frag_words.as_slice()),
    ] {
        let program = build(code, false);
        let module = emit_stage(&program, &io, RootMode::Legacy(4), config)
            .expect("graphics accepts integer masks (#446)");
        assert_eq!(module.required_subgroup_size, Some(32));
        if matches!(config, StageConfig::Fragment) {
            for (lanes, want) in [(1, 1), (2, 0), (3, 1), (4, 0)] {
                let outs = eval_spirv_stage_wave(
                    &module.words,
                    &[0, 0, 0x0000_0005, 0],
                    lanes,
                    &mut std::collections::BTreeMap::new(),
                    &[],
                );
                assert_eq!(outs[&(30, 0)], vec![want; 4], "lanes={lanes}");
            }
        }
    }
    // The same program is a plain compute accept.
    let program = build(&words, false);
    emit_compute(&program, &no_io(), 4, [32, 1, 1]).expect("compute keeps integer masks");
}

/// Round-1 fix 5: in a partial wave, an EXEC that may enable an
/// unlaunched lane runs that lane on the console. A store under it and an
/// EXEC/VCC zero-test branch under it refuse by name; a whole wave and a
/// restored provably-safe EXEC keep them.
#[test]
fn unlaunched_lane_side_effects_and_branches_are_refused_in_partial_waves() {
    let refusal = |words: &[u32], wave64: bool, local_size: [u32; 3]| {
        let program = build(words, wave64);
        match emit_compute(&program, &no_io(), 2, local_size) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected a refusal, got {other:?}"),
            Ok(_) => "",
        }
    };
    // Store under `s_mov_b64 exec, -1`.
    let mut store_words = vec![
        0x3400_0082,       // v_lshlrev_b32 v0, 2, v0
        vop1(1, 1, 128),   // v1 = 0
        sop1(4, 14, 126),  // s_mov_b64 s[14:15], exec
        sop1(4, 126, 193), // s_mov_b64 exec, -1
    ];
    store_words.extend(store(0, 1, 0));
    store_words.push(S_ENDPGM);
    assert_eq!(
        refusal(&store_words, false, [20, 1, 1]),
        "unlaunched lane side effect"
    );
    assert_eq!(refusal(&store_words, false, [32, 1, 1]), "");
    // Restoring the saved entry EXEC (unlaunched bits provably zero)
    // before the store keeps it in the same partial wave.
    let mut restored = store_words.clone();
    restored.insert(4, sop1(4, 126, 14));
    assert_eq!(refusal(&restored, false, [20, 1, 1]), "");

    // EXEC and VCC zero-test branches under the same write.
    let exec_branch = [sop1(4, 126, 193), 0xBF88_0001, S_ENDPGM, S_ENDPGM];
    assert_eq!(
        refusal(&exec_branch, false, [20, 1, 1]),
        "unlaunched lane branch"
    );
    assert_eq!(refusal(&exec_branch, false, [32, 1, 1]), "");
    let vcc_branch = [sop1(4, 106, 193), 0xBF86_0001, S_ENDPGM, S_ENDPGM];
    assert_eq!(
        refusal(&vcc_branch, false, [20, 1, 1]),
        "unlaunched lane branch"
    );
    assert_eq!(refusal(&vcc_branch, true, [64, 1, 1]), "");
}

/// `s_cmp_lg_u32 s2, 0`: SCC = (s2 != 0), s2 the push flag.
const CMP_LG_S2: u32 = 0xBF07_8002;

/// Scope addition: `s_cselect_b64` of a wave-mask pair with the inline
/// constant `0` or `-1`. The constant is the all-false/all-true mask for
/// every launched lane; the result is the SCC select of mask and constant.
/// Covered: the idiom `s_cselect_b64 s[x:x+1], exec, 0` under SCC
/// true/false read back through a `v_cndmask_b32`, the narrowed-EXEC mask
/// source, the reversed source order, a copy back into EXEC, use as an
/// `s_or_b64` source, and an EXEC destination — in wave32 and wave64.
#[test]
fn cselect_b64_mask_with_inline_zero_or_minus_one_matches_per_lane_bits() {
    // Ordinary destination, read through v_cndmask: v3 = s[12:13] ? 1 : 0.
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let cases: [(&str, Vec<u32>, [bool; 2]); 4] = [
            // (label, words before the cndmask, want[flag=0, flag=1] for lane 0 / lanes >0 checked below)
            (
                "exec_0",
                vec![CMP_LG_S2, sop2(0x0B, 12, 126, 128)],
                [false, true],
            ),
            (
                "exec_m1",
                vec![CMP_LG_S2, sop2(0x0B, 12, 126, 193)],
                [true, true],
            ),
            (
                "zero_exec",
                vec![CMP_LG_S2, sop2(0x0B, 12, 128, 126)],
                [true, false],
            ),
            (
                "narrow0",
                vec![
                    0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (lane 0 only)
                    CMP_LG_S2,
                    sop2(0x0B, 12, 126, 128),
                ],
                [false, true],
            ),
        ];
        for (label, head, want) in cases {
            let narrowed = label == "narrow0";
            let mut words = head;
            words.extend(mask_to_vgpr(3, 12));
            words.extend(lane_store(3));
            let name = format!("cselect_const_{label}_w64_{wave64}");
            let module = emit_wave(&name, &words, wave64, 3, [width, 1, 1]);
            assert_eq!(module.required_subgroup_size, Some(width), "{name}");
            for flag in [0u32, 1] {
                let got = stored(&module, &[OUT as u32, 0, flag], 4);
                let lane0 = want[flag as usize];
                // The narrowed program never restores EXEC, so its writes
                // (and the closing store) run on lane 0 only.
                let want_lanes: Vec<Option<u32>> = (0..4)
                    .map(|lane| {
                        if narrowed && lane != 0 {
                            None
                        } else {
                            Some(u32::from(lane0))
                        }
                    })
                    .collect();
                assert_eq!(got, want_lanes, "{name} flag={flag}");
            }
        }
    }

    // Copied back into EXEC, and as an s_or_b64 source, and into EXEC itself.
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        // Copy back: s[12:13] = exec,0 (SCC); exec = s[12:13]; v1 = 9; store.
        let mut words = vec![
            vop1(1, 1, 128),
            sop1(4, 14, 126),
            CMP_LG_S2,
            sop2(0x0B, 12, 126, 128),
            sop1(4, 126, 12),
            vop1(1, 1, 137),
            sop1(4, 126, 14),
        ];
        words.extend(lane_store(1));
        let name = format!("cselect_const_copyexec_w64_{wave64}");
        let module = emit_wave(&name, &words, wave64, 3, [width, 1, 1]);
        for flag in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, flag], 4);
            let want = vec![Some(if flag != 0 { 9 } else { 0 }); 4];
            assert_eq!(got, want, "{name} flag={flag}");
        }

        // s_or_b64 source: exec narrowed to lane 0, s[12:13] = exec,-1 (SCC),
        // exec |= s[12:13]; v1 = 9. flag=1 -> lane 0 only; flag=0 -> all.
        let mut words = vec![
            vop1(1, 1, 128),
            sop1(4, 14, 126),
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            CMP_LG_S2,
            sop2(0x0B, 12, 126, 193),
            sop2(0x11, 126, 126, 12), // s_or_b64 exec, exec, s[12:13]
            vop1(1, 1, 137),
            sop1(4, 126, 14),
        ];
        words.extend(lane_store(1));
        let name = format!("cselect_const_or_w64_{wave64}");
        let module = emit_wave(&name, &words, wave64, 3, [width, 1, 1]);
        for flag in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, flag], 4);
            let want: Vec<Option<u32>> = (0..4)
                .map(|lane| Some(if flag == 0 || lane == 0 { 9 } else { 0 }))
                .collect();
            assert_eq!(got, want, "{name} flag={flag}");
        }

        // EXEC destination: exec = exec,0 (SCC); v1 = 9.
        let mut words = vec![
            vop1(1, 1, 128),
            sop1(4, 14, 126),
            CMP_LG_S2,
            sop2(0x0B, 126, 126, 128),
            vop1(1, 1, 137),
            sop1(4, 126, 14),
        ];
        words.extend(lane_store(1));
        let name = format!("cselect_const_execdest_w64_{wave64}");
        // No lane read and no ballot: the module pins no wave width.
        let program = build(&words, wave64);
        let module = emit_compute(&program, &thread_id_io(&program), 3, [width, 1, 1])
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        dump_module(&name, &module.words);
        for flag in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, flag], 4);
            let want = vec![Some(if flag != 0 { 9 } else { 0 }); 4];
            assert_eq!(got, want, "{name} flag={flag}");
        }
    }

    // A non-all-bits inline constant with a mask stays refused by name.
    assert_eq!(
        compute_refusal(
            &build(&[CMP_LG_S2, sop2(0x0B, 12, 126, 130), S_ENDPGM], false),
            3
        ),
        "mask operand mix"
    );

    // Partial waves: -1 into EXEC then a store refuses (the EXEC value may
    // enable unlaunched lanes); -1 and 0 into an ordinary pair emit with
    // exact per-lane values (round 2: the mask source is checked and
    // ballot-materialised, then dwords select against the constant).
    let refusal = |words: &[u32], wave64: bool, local_size: [u32; 3]| {
        let program = build(words, wave64);
        match emit_compute(&program, &no_io(), 3, local_size) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected a refusal, got {other:?}"),
            Ok(_) => "",
        }
    };
    let mut store_words = vec![
        0x3400_0082,
        vop1(1, 1, 128),
        CMP_LG_S2,
        sop2(0x0B, 126, 126, 193), // s_cselect_b64 exec, exec, -1
    ];
    store_words.extend(store(0, 1, 0));
    store_words.push(S_ENDPGM);
    assert_eq!(
        refusal(&store_words, false, [20, 1, 1]),
        "unlaunched lane side effect"
    );
    assert_eq!(refusal(&store_words, false, [32, 1, 1]), "");
    for (wave64, local_size) in [(true, [40, 1, 1]), (false, [20, 1, 1])] {
        for (label, const_code) in [("m1", 193u32), ("zero", 128)] {
            let mut words = vec![CMP_LG_S2, sop2(0x0B, 12, 126, const_code)];
            words.extend(mask_to_vgpr(3, 12));
            words.extend(lane_store(3));
            let name = format!("cselect_partial_{label}_w64_{wave64}");
            let module = emit_wave(&name, &words, wave64, 3, local_size);
            let lanes = local_size[0] as usize;
            for flag in [0u32, 1] {
                let got = stored(&module, &[OUT as u32, 0, flag], lanes);
                let want = flag != 0 || const_code == 193;
                assert!(
                    got.iter().all(|v| *v == Some(u32::from(want))),
                    "{name} flag={flag}: {got:?}"
                );
            }
        }
    }

    // Graphics (#405): `s_cselect_b64 s[4:5], exec, 0` into an ordinary SGPR
    // pair with a mask consumer (`v_cndmask_b32`) lowers as a pure per-lane
    // boolean with zero ballot (`required_subgroup_size == None`).
    let mut gwords = vec![
        CMP_LG_S2,
        sop2(0x0B, 4, 126, 128), // s_cselect_b64 s[4:5], exec, 0
    ];
    gwords.extend(mask_to_vgpr(3, 4)); // v_cndmask_b32 v3, 0, 1, s[4:5]
    gwords.extend([
        0xF800_180F,
        0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
        S_ENDPGM,
    ]);
    let program = build(&gwords, false);
    let root = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(3)], true)
        .expect("root");
    let bindings = [(
        2u8,
        crate::spirv::SgprBinding::Constant { field: 0, dword: 2 },
    )];
    let module = emit_fragment_root(&program, &no_io(), &root, &bindings)
        .expect("graphics cselect into ordinary SGPR pair");
    assert_eq!(module.required_subgroup_size, None);
    dump_module("cselect_graphics_const_zero", &module.words);
    for flag in [0u32, 1] {
        let out = eval_spirv_stage(
            &module.words,
            &[0, 0, flag],
            &mut std::collections::BTreeMap::new(),
            &[],
        );
        assert_eq!(out[&(30, 0)], vec![flag; 4], "graphics cselect flag={flag}");
    }

    // Graphics refusals kept by name: non-0/-1 const and integer consumer;
    // live SCC on `s_and_b64 exec, 0` and bit-scan / `v_mbcnt` consumers now
    // lift in graphics with `required_subgroup_size == Some(32)` (#446).
    let g_refusal = |words: &[u32]| -> &'static str {
        let prog = build(words, false);
        match emit_fragment_root(&prog, &no_io(), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected a refusal, got a module"),
        }
    };
    assert_eq!(
        g_refusal(&[CMP_LG_S2, sop2(0x0B, 4, 126, 130), S_ENDPGM]),
        "mask operand mix"
    );
    assert_eq!(
        g_refusal(&[
            vop1(1, 1, 128), // v_mov_b32 v1, 0
            CMP_LG_S2,
            sop2(0x0B, 4, 126, 128),
            0x4A02_0204, // v_add_nc_u32 v1, s4, v1 (integer consumer)
            S_ENDPGM,
        ]),
        "raw mask read"
    );
    for (label, words) in [
        (
            "s_and_b64 live scc",
            vec![
                sop2(0x0F, 4, 126, 128), // s_and_b64 s[4:5], exec, 0 (live SCC)
                0xBF84_0001,             // s_cbranch_scc0 +1
                vop1(1, 1, 128),
                S_ENDPGM,
            ],
        ),
        (
            "s_bcnt1_i32_b64",
            vec![
                CMP_LG_S2,
                sop2(0x0B, 4, 126, 128),
                sop1(0x10, 6, 4), // s_bcnt1_i32_b64 s6, s[4:5]
                0x3400_0006,      // v_lshlrev_b32 v0, s6, v0 (keep s6 live)
                S_ENDPGM,
            ],
        ),
        (
            "v_mbcnt_lo_u32_b32",
            vec![
                CMP_LG_S2,
                sop2(0x0B, 4, 126, 128),
                0xD765_0001,    // v_mbcnt_lo_u32_b32 v1, s4, 0
                (128 << 9) | 4, // src0=s4, src1=0
                S_ENDPGM,
            ],
        ),
    ] {
        let prog = build(&words, false);
        let m = emit_fragment_root(&prog, &no_io(), &root, &bindings)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert_eq!(m.required_subgroup_size, Some(32), "{label}");
    }
    gwords.clear();
}

/// The cselect chain (#379 clarification): `s_cselect_b64` results are
/// integer pairs (EXEC materialised by ballot) and feed `s_or_b64`
/// pair|pair, a `v_cndmask_b32` mask, `s_xor_b64 <pair>, -1` and
/// `s_andn2_b64 vcc, exec, <pair>` into a `vccnz` branch. Flag (SCC) true:
/// A = packed full EXEC, B = packed {lane 0}, C = A|B, v3 = 1 on every
/// lane, D = ~C, VCC = exec & ~D = C (nonzero) so the branch keeps
/// v1 = 42. Flag false: A = B = C = 0, v3 = 0, VCC = 0, v1 = 7.
#[test]
fn cselect_const_results_chain_through_integer_consumers() {
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let mut words = vec![
            vop1(1, 1, 170),  // v1 = 42
            sop1(4, 20, 126), // s_mov_b64 s[20:21], exec
            CMP_LG_S2,
            sop2(0x0B, 12, 126, 128), // s_cselect_b64 s[12:13], exec, 0
            0x7DA4_0080,              // v_cmpx_eq_u32 0, v0
            CMP_LG_S2,
            sop2(0x0B, 14, 126, 128), // s_cselect_b64 s[14:15], exec, 0
            sop2(0x11, 16, 12, 14),   // s_or_b64 s[16:17], s[12:13], s[14:15]
            sop1(4, 126, 20),         // s_mov_b64 exec, s[20:21]
        ];
        words.extend(mask_to_vgpr(3, 16)); // v_cndmask_b32 v3, 0, 1, s[16:17]
        words.extend([
            sop2(0x13, 18, 16, 193),  // s_xor_b64 s[18:19], s[16:17], -1
            sop2(0x15, 106, 126, 18), // s_andn2_b64 vcc, exec, s[18:19]
            vop1(1, 7, 256),          // v7 = lane (v0)
            vop1(1, 0, 263),          // v0 = v7
            0x3400_0082,              // v_lshlrev_b32 v0, 2, v0
        ]);
        words.extend(store(0, 3, 0x100)); // v3 at OUT + 0x100 + lane*4
        words.extend([
            0xBF87_0001,     // s_cbranch_vccnz +1 (skip v1 = 7)
            vop1(1, 1, 135), // v1 = 7
        ]);
        words.extend(store(0, 1, 0)); // v1 at OUT + lane*4
        words.push(S_ENDPGM);
        let name = format!("cselect_chain_w64_{wave64}");
        let module = emit_wave(&name, &words, wave64, 3, [width, 1, 1]);
        assert_eq!(module.required_subgroup_size, Some(width), "{name}");
        for flag in [0u32, 1] {
            let push = [OUT as u32, 0, flag];
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(&module.words, &push, 8, &mut mem);
            for lane in 0..8u64 {
                assert_eq!(
                    mem[&(OUT + 4 * lane)],
                    if flag != 0 { 42 } else { 7 },
                    "{name} flag={flag} lane={lane} branch value"
                );
                assert_eq!(
                    mem[&(OUT + 0x100 + 4 * lane)],
                    flag,
                    "{name} flag={flag} lane={lane} cndmask value"
                );
            }
        }
    }
}

/// Round 2, b32 forms: a partial wave32 accepts the mask-dword/constant
/// select with exact values; a VCC destination takes the boolean; any
/// other inline constant with a mask dword refuses `mask operand mix`.
#[test]
fn cselect_b32_partial_mask_destination_and_other_constant() {
    // Partial wave32 [20,1,1]: s12 = exec,-1 (SCC); v3 = s12 ? 1 : 0.
    for (label, const_code) in [("m1", 193u32), ("zero", 128)] {
        let mut words = vec![CMP_LG_S2, sop2(0x0A, 12, 126, const_code)];
        words.extend(mask_to_vgpr(3, 12));
        words.extend(lane_store(3));
        let name = format!("cselect_b32_partial_{label}");
        let module = emit_wave(&name, &words, false, 3, [20, 1, 1]);
        for flag in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, flag], 20);
            let want = flag != 0 || const_code == 193;
            assert!(
                got.iter().all(|v| *v == Some(u32::from(want))),
                "{name} flag={flag}"
            );
        }
    }
    // VCC destination: vcc = exec,0 (SCC); v3 = vcc ? 1 : 0.
    let mut words = vec![CMP_LG_S2, sop2(0x0A, 106, 126, 128)];
    words.extend(mask_to_vgpr(3, 106));
    words.extend(lane_store(3));
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "s_cselect_b32");
    let module = emit_compute(&program, &thread_id_io(&program), 3, [32, 1, 1])
        .expect("b32 VCC destination takes the boolean");
    dump_module("cselect_b32_vccdest", &module.words);
    for flag in [0u32, 1] {
        let got = stored(&module, &[OUT as u32, 0, flag], 4);
        assert!(
            got.iter().all(|v| *v == Some(flag)),
            "vcc dest flag={flag}: {got:?}"
        );
    }
    // #390: ordinary dst s_cselect_b32 of a mask dword with another constant
    // (2) now emits and selects the balloted mask or 2 per SCC.
    let mut words = vec![
        0x3408_0082,              // v_lshlrev_b32 v4, 2, v0
        CMP_LG_S2,                // s_cmp_lg_u32 s2, 0
        sop2(0x0A, 12, 126, 130), // s_cselect_b32 s12, exec_lo, 2
        vop1(1, 3, 12),           // v_mov_b32 v3, s12
    ];
    words.extend(store(4, 3, 0));
    words.push(S_ENDPGM);
    for (label, local_size, exec_bits) in [
        ("full", [32, 1, 1], u32::MAX),
        ("partial", [20, 1, 1], (1u32 << 20) - 1),
    ] {
        let name = format!("cselect_b32_other_const_{label}");
        let module = emit_wave(&name, &words, false, 3, local_size);
        for flag in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, flag], local_size[0] as usize);
            let want = if flag != 0 { exec_bits } else { 2 };
            assert!(
                got.iter().all(|v| *v == Some(want)),
                "{name} flag={flag}: got {got:?}, want {want:#x}"
            );
        }
    }
}

/// Scope addition, b32 form: wave32 `s_cselect_b32` of a mask dword with
/// the inline constant 0 or -1, read back through a `v_cndmask_b32`.
#[test]
fn cselect_b32_mask_dword_with_inline_constant_wave32() {
    for (label, src0, src1, want) in [
        ("exec_0", 126u32, 128u32, [false, true]),
        ("zero_exec", 128, 126, [true, false]),
        ("exec_m1", 126, 193, [true, true]),
    ] {
        let mut words = vec![CMP_LG_S2, sop2(0x0A, 12, src0, src1)];
        words.extend(mask_to_vgpr(3, 12));
        words.extend(lane_store(3));
        let program = build(&words, false);
        assert_eq!(program.blocks[0].insts[1].name(), "s_cselect_b32");
        let name = format!("cselect_b32_const_{label}");
        let module = emit_wave(&name, &words, false, 3, [32, 1, 1]);
        assert_eq!(module.required_subgroup_size, Some(32), "{name}");
        for flag in [0u32, 1] {
            let got = stored(&module, &[OUT as u32, 0, flag], 4);
            let want_lanes = vec![Some(u32::from(want[flag as usize])); 4];
            assert_eq!(got, want_lanes, "{name} flag={flag}");
        }
    }
}

/// Issue #416: `s_xor_b64` mixing a mask pair (`EXEC`/`VCC`/saved mask) with
/// inline `0`, inline `-1`, inline integer `1..=64`, and an ordinary 64-bit
/// register integer pair, into both mask destinations (`EXEC`/`VCC`) and
/// ordinary integer destinations (`s[12:13]`), in wave32 and wave64, with
/// dead and live SCC, plus Mesh stage support.
#[test]
fn xor_b64_mixed_with_integer_pair_and_constants_matches_per_lane_bits() {
    // 1. EXEC destination: narrowed EXEC (lane 0) ^ integer pair s[2:3], in
    //    both operand orders, and EXEC ^ inline constants (0, -1, 5, 64, -2).
    let pairs: [u64; 5] = [0, u64::MAX, 0b1010, 1 << 37, 1 << 63];
    for wave64 in [false, true] {
        let (width, lanes) = if wave64 { (64, 64) } else { (32, 32) };
        for mask_first in [true, false] {
            for pair in pairs {
                let (src0, src1) = if mask_first { (126, 2) } else { (2, 126) };
                let mut words = vec![
                    vop1(1, 1, 128),             // v1 = 0
                    sop1(4, 14, 126),            // save full exec
                    0x7DA4_0080,                 // v_cmpx_eq_u32 0, v0 (lane 0 only)
                    sop2(0x13, 126, src0, src1), // s_xor_b64 exec, ...
                    vop1(1, 1, 137),             // v1 = 9
                    sop1(4, 126, 14),            // restore full exec
                ];
                words.extend(lane_store(1));
                let program = build(&words, wave64);
                assert_eq!(program.blocks[0].insts[3].name(), "s_xor_b64");
                let name = format!("xor_mixed_exec_{mask_first}_{pair:#x}_w64_{wave64}");
                let module = emit_wave(&name, &words, wave64, 4, [width, 1, 1]);
                let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
                let got = stored(&module, &push, lanes);
                let want: Vec<Option<u32>> = (0..lanes as u32)
                    .map(|lane| {
                        let hit = (lane == 0) ^ bit(pair, lane);
                        Some(if hit { 9 } else { 0 })
                    })
                    .collect();
                assert_eq!(got, want, "{name}");
            }
        }

        // Inline constants (0, -1, 5, 64, -2) mixed with a saved mask pair
        // s[14:15] (holding lane 0 only) into VCC, read via v_cndmask_b32.
        for code in [128u32, 193, 133, 192, 194] {
            let value: i64 = if code <= 192 {
                i64::from(code - 128)
            } else {
                -(i64::from(code - 192))
            };
            let pair = value as u64;
            let mut words = vec![
                sop1(4, 16, 126),          // save full exec
                0x7DA4_0080,               // v_cmpx_eq_u32 0, v0 (lane 0)
                sop1(4, 14, 126),          // s[14:15] = saved mask (lane 0)
                sop1(4, 126, 16),          // restore full exec
                sop2(0x13, 106, 14, code), // s_xor_b64 vcc, s[14:15], <const>
            ];
            words.extend(mask_to_vgpr(3, 106));
            words.extend(lane_store(3));
            let name = format!("xor_mixed_vcc_const_{code}_w64_{wave64}");
            let program = build(&words, wave64);
            let module = emit_compute(&program, &thread_id_io(&program), 2, [width, 1, 1])
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let folded = (wave64 && (pair == 0 || pair == u64::MAX))
                || (!wave64 && (pair as u32 == 0 || pair as u32 == u32::MAX));
            assert_eq!(
                module.required_subgroup_size,
                (!folded).then_some(width),
                "{name}"
            );
            dump_module(&name, &module.words);
            let got = stored(&module, &[OUT as u32, 0], lanes);
            let want: Vec<Option<u32>> = (0..lanes as u32)
                .map(|lane| Some(u32::from((lane == 0) ^ bit(pair, lane))))
                .collect();
            assert_eq!(got, want, "{name}");
        }
    }

    // 2. Ordinary integer destination `s[12:13]` materialized by ballot:
    //    - Wave64: full 64-bit register pair s[2:3], inline 0, -1, 5, 64.
    //      Verify both per-lane `v_cndmask_b32` AND raw `(s12, s13)` dwords!
    for pair in pairs {
        let mut words = vec![
            0x7D84_0080,            // v_cmp_eq_u32 vcc, 0, v0 (lane 0)
            sop2(0x13, 12, 106, 2), // s_xor_b64 s[12:13], vcc, s[2:3]
            vop1(1, 0, 128),        // v0 = 0
            vop1(1, 1, 12),         // v1 = s12
        ];
        words.extend(store(0, 1, 0));
        words.push(vop1(1, 1, 13)); // v1 = s13
        words.extend(store(0, 1, 4));
        words.push(S_ENDPGM);
        let name = format!("xor_mixed_ord_w64_{pair:#x}");
        let module = emit_wave(&name, &words, true, 4, [64, 1, 1]);
        let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &push, 64, &mut mem);
        let want = 1u64 ^ pair;
        assert_eq!(
            (mem[&OUT], mem[&(OUT + 4)]),
            (want as u32, (want >> 32) as u32),
            "{name}"
        );
    }

    //    - Wave32: inline 0, -1, 5, -5 into ordinary `s[12:13]`, verifying both
    //      per-lane bits and the tracked wave32 upper dword `s13` (`0` vs `0xFFFF_FFFF`).
    //      (Using narrowed EXEC so `exec_hi` is provably zero; a `vcc_lo`-only
    //      compare leaves `vcc_hi` unknown and is checked in the refusal test.)
    for (label, code) in [("zero", 128u32), ("m1", 193), ("five", 133), ("m5", 197)] {
        let value: i64 = if code <= 192 {
            i64::from(code - 128)
        } else {
            -(i64::from(code - 192))
        };
        let pair = value as u64;
        let mut words = vec![
            sop1(4, 14, 126),          // save full exec
            0x7DA4_0080,               // v_cmpx_eq_u32 0, v0 (lane 0)
            sop2(0x13, 12, 126, code), // s_xor_b64 s[12:13], exec, <const>
            sop1(4, 126, 14),          // restore full exec
            vop1(1, 0, 128),           // v0 = 0
            vop1(1, 1, 12),            // v1 = s12
        ];
        words.extend(store(0, 1, 0));
        words.push(vop1(1, 1, 13)); // v1 = s13
        words.extend(store(0, 1, 4));
        words.push(S_ENDPGM);
        let name = format!("xor_mixed_ord_w32_{label}");
        let module = emit_wave(&name, &words, false, 2, [32, 1, 1]);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], 32, &mut mem);
        let want = 1u64 ^ pair;
        assert_eq!(
            (mem[&OUT], mem[&(OUT + 4)]),
            (want as u32, (want >> 32) as u32),
            "{name}"
        );
    }

    // 3. Live SCC:
    //    - Wave64: `s_xor_b64 s[12:13], exec, s[2:3]` with live SCC -> SCC == 1
    //      iff `u64::MAX ^ pair != 0`.
    for pair in [u64::MAX, 0u64, 0b1010, 1 << 37] {
        let mut words = vec![
            vop1(1, 2, 128),        // v2 = 0
            vop1(1, 1, 135),        // v1 = 7
            sop2(0x13, 12, 126, 2), // s_xor_b64 s[12:13], exec, s[2:3]
            0xBF84_0001,            // s_cbranch_scc0 -> store
            vop1(1, 1, 170),        // v1 = 42
        ];
        words.extend(store(2, 1, 0));
        words.push(S_ENDPGM);
        let name = format!("xor_mixed_scc_w64_{pair:#x}");
        let module = emit_compute(&build(&words, true), &no_io(), 4, [64, 1, 1])
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        dump_module(&name, &module.words);
        let push = [OUT as u32, 0, pair as u32, (pair >> 32) as u32];
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &push, 64, &mut mem);
        assert_eq!(mem[&OUT], if pair != u64::MAX { 42 } else { 7 }, "{name}");
    }
    //    - Wave32: `s_xor_b64 vcc, exec, s[2:3]` where `s3 = 0` (`s_mov_b32 s3, 0`)
    //      has provably-zero wave32 upper bits, so live SCC succeeds and tests
    //      `u32::MAX ^ s2 != 0`; `s_xor_b64 s[12:13], exec, 5` with live SCC also succeeds.
    {
        let mut words = vec![
            vop1(1, 3, 128),          // v3 = 0
            vop1(1, 1, 135),          // v1 = 7
            sop1(3, 15, 128),         // s_mov_b32 s15, 0
            sop1(3, 14, 2),           // s_mov_b32 s14, s2
            sop2(0x13, 106, 126, 14), // s_xor_b64 vcc, exec, s[14:15]
            0xBF84_0001,              // s_cbranch_scc0 -> store
            vop1(1, 1, 170),          // v1 = 42
        ];
        words.extend(store(3, 1, 0));
        words.push(S_ENDPGM);
        let module = emit_compute(&build(&words, false), &no_io(), 3, [32, 1, 1])
            .expect("wave32 live scc exec ^ pair");
        dump_module("xor_mixed_scc_w32_pair", &module.words);
        for s2 in [u32::MAX, 0u32, 5] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(&module.words, &[OUT as u32, 0, s2], 32, &mut mem);
            assert_eq!(
                mem[&OUT],
                if s2 != u32::MAX { 42 } else { 7 },
                "wave32 live scc s2={s2:#x}"
            );
        }
    }
    {
        let mut words = vec![
            vop1(1, 3, 128),          // v3 = 0
            vop1(1, 1, 135),          // v1 = 7
            sop2(0x13, 12, 126, 133), // s_xor_b64 s[12:13], exec, 5
            0xBF84_0001,              // s_cbranch_scc0 -> store
            vop1(1, 1, 170),          // v1 = 42
        ];
        words.extend(store(3, 1, 0));
        words.push(S_ENDPGM);
        let module = emit_compute(&build(&words, false), &no_io(), 2, [32, 1, 1])
            .expect("wave32 live scc exec ^ 5");
        dump_module("xor_mixed_scc_w32_five", &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], 32, &mut mem);
        assert_eq!(mem[&OUT], 42, "wave32 live scc exec ^ 5");
    }

    // 4. Mesh stage: mixed `s_xor_b64` emits with wave-state enabled.
    let mroot = crate::spirv::RootBlock::layout(&[crate::spirv::RootShape::Constants(3)], true)
        .expect("mesh root");
    let mbindings = [(
        2u8,
        crate::spirv::SgprBinding::Constant { field: 0, dword: 2 },
    )];
    let mut mesh_words = vec![
        sop2(0x13, 12, 126, 133), // s_xor_b64 s[12:13], exec, 5
    ];
    mesh_words.extend(mask_to_vgpr(3, 12));
    mesh_words.extend([0xBEFC_0380, 0xBF90_0009, S_ENDPGM]); // s_mov_b32 m0, 0 ; s_sendmsg 9
    let mprog = build(&mesh_words, false);
    let mshape = crate::spirv::MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: crate::spirv::MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let mmod = crate::spirv::emit_mesh_root(
        &mprog,
        &no_io(),
        &mroot,
        &mbindings,
        mshape,
        crate::spirv::MeshOptions::default(),
    )
    .expect("mesh mixed s_xor_b64");
    assert_eq!(mmod.required_subgroup_size, Some(32));
    dump_module("xor_mixed_mesh_w32", &mmod.words);
}

/// Issue #416 partial-wave and wave32-upper safety tests for `s_xor_b64`:
/// `s_xor_b64 dst, mask, -1` complements unlaunched bits (`0 ^ 1 = 1`), so
/// partial-wave side effects, branches, ballots, and live SCC refuse cleanly,
/// while `xor 0` and double-invert (`-1` twice) preserve zero unlaunched bits.
#[test]
fn xor_b64_partial_wave_and_wave32_upper_safety_refusals() {
    let refusal = |words: &[u32], wave64: bool, local_size: [u32; 3]| {
        let program = build(words, wave64);
        match emit_compute(&program, &no_io(), 4, local_size) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected a refusal, got {other:?}"),
            Ok(_) => "",
        }
    };

    // 1. `s_xor_b64 exec, exec, -1` followed by a store refuses `"unlaunched lane side effect"`
    //    in partial wave32 [20,1,1] and partial wave64 [20,1,1] and [40,1,1],
    //    while double-invert and whole waves emit cleanly.
    let mut store_m1 = vec![
        0x3400_0082,               // v_lshlrev_b32 v0, 2, v0
        vop1(1, 1, 128),           // v1 = 0
        sop2(0x13, 126, 126, 193), // s_xor_b64 exec, exec, -1
    ];
    store_m1.extend(store(0, 1, 0));
    store_m1.push(S_ENDPGM);
    assert_eq!(
        refusal(&store_m1, false, [20, 1, 1]),
        "unlaunched lane side effect"
    );
    assert_eq!(
        refusal(&store_m1, true, [20, 1, 1]),
        "unlaunched lane side effect"
    );
    assert_eq!(
        refusal(&store_m1, true, [40, 1, 1]),
        "unlaunched lane side effect"
    );
    assert_eq!(refusal(&store_m1, false, [32, 1, 1]), "");
    assert_eq!(refusal(&store_m1, true, [64, 1, 1]), "");

    let mut double_invert = vec![
        0x3400_0082,
        vop1(1, 1, 128),
        sop2(0x13, 126, 126, 193), // exec = ~exec (unlaunched AllOnes)
        sop2(0x13, 126, 126, 193), // exec = ~exec (unlaunched Zero)
    ];
    double_invert.extend(store(0, 1, 0));
    double_invert.push(S_ENDPGM);
    assert_eq!(refusal(&double_invert, false, [20, 1, 1]), "");
    assert_eq!(refusal(&double_invert, true, [40, 1, 1]), "");

    // 2. `s_xor_b64 exec, exec, -1` + `s_cbranch_execz` and `s_xor_b64 vcc, exec, -1`
    //    + `s_cbranch_vccz` refuse `"unlaunched lane branch"` in partial waves.
    let exec_branch = [
        sop2(0x13, 126, 126, 193),
        0xBF88_0001, // s_cbranch_execz +1
        S_ENDPGM,
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(&exec_branch, false, [20, 1, 1]),
        "unlaunched lane branch"
    );
    assert_eq!(
        refusal(&exec_branch, true, [40, 1, 1]),
        "unlaunched lane branch"
    );
    assert_eq!(refusal(&exec_branch, false, [32, 1, 1]), "");
    assert_eq!(refusal(&exec_branch, true, [64, 1, 1]), "");

    let vcc_branch = [
        sop2(0x13, 106, 126, 193),
        0xBF86_0001, // s_cbranch_vccz +1
        S_ENDPGM,
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(&vcc_branch, false, [20, 1, 1]),
        "unlaunched lane branch"
    );
    assert_eq!(
        refusal(&vcc_branch, true, [40, 1, 1]),
        "unlaunched lane branch"
    );

    // 3. `s_xor_b64 s[4:5], exec, -1`:
    //    - Live SCC refuses `"scc after arithmetic"` in partial wave32 [20,1,1],
    //      full wave32 [32,1,1] (bits 32..64 are 0xFFFFFFFF), and partial wave64 [40,1,1],
    //      while full wave64 [64,1,1] emits cleanly.
    let ord_m1_live_scc = [
        sop2(0x13, 4, 126, 193),   // s_xor_b64 s[4:5], exec, -1
        sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0 (live SCC)
        S_ENDPGM,
    ];
    assert_eq!(
        refusal(&ord_m1_live_scc, false, [20, 1, 1]),
        "scc after arithmetic"
    );
    assert_eq!(
        refusal(&ord_m1_live_scc, false, [32, 1, 1]),
        "scc after arithmetic"
    );
    assert_eq!(
        refusal(&ord_m1_live_scc, true, [40, 1, 1]),
        "scc after arithmetic"
    );
    assert_eq!(refusal(&ord_m1_live_scc, true, [64, 1, 1]), "");

    //    - Dead SCC Compute `s_xor_b64` into ordinary `s[4:5]` masks unlaunched
    //      lanes cleanly (`0` in unlaunched/upper lanes) in partial and wave32.
    let ord_m1_dead_scc = [sop2(0x13, 4, 126, 193), S_ENDPGM];
    assert_eq!(refusal(&ord_m1_dead_scc, false, [20, 1, 1]), "");
    assert_eq!(refusal(&ord_m1_dead_scc, true, [40, 1, 1]), "");
    assert_eq!(refusal(&ord_m1_dead_scc, false, [32, 1, 1]), "");
    assert_eq!(refusal(&ord_m1_dead_scc, true, [64, 1, 1]), "");

    //    - Active-mask `s_xor_b64 s[4:5], exec, -1` followed by `s_bcnt1_i32_b64` in a
    //      partial wave counts 0 (unlaunched lanes are masked to zero, never 1).
    for (wave64, local_size, lanes) in [(false, [20, 1, 1], 20usize), (true, [40, 1, 1], 40)] {
        let mut words = vec![
            vop1(1, 3, 128),         // v3 = 0
            sop2(0x13, 4, 126, 193), // s_xor_b64 s[4:5], exec, -1 (0 in active lanes)
            sop1(0x10, 6, 4),        // s_bcnt1_i32_b64 s6, s[4:5]
            vop1(1, 1, 6),           // v1 = s6
        ];
        words.extend(store(3, 1, 0));
        words.push(S_ENDPGM);
        let module = emit_compute(&build(&words, wave64), &no_io(), 2, local_size)
            .expect("Compute s_xor_b64 masks unlaunched lanes");
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], lanes, &mut mem);
        assert_eq!(mem[&OUT], 0, "unlaunched bits masked in {local_size:?}");
    }

    //    - `s_xor_b64 s[4:5], exec, 0` (dead & live SCC) preserves zero unlaunched
    //      bits and emits in partial wave32 [20,1,1] and partial wave64 [40,1,1].
    for (wave64, local_size, lanes) in [(false, [20, 1, 1], 20usize), (true, [40, 1, 1], 40)] {
        let mut words = vec![
            vop1(1, 3, 128),         // v3 = 0
            vop1(1, 1, 135),         // v1 = 7
            sop2(0x13, 4, 126, 128), // s_xor_b64 s[4:5], exec, 0
            0xBF84_0001,             // s_cbranch_scc0 -> store
            vop1(1, 1, 170),         // v1 = 42
        ];
        words.extend(store(3, 1, 0));
        words.push(S_ENDPGM);
        let name = format!("xor_partial_zero_w64_{wave64}");
        let module = emit_compute(&build(&words, wave64), &no_io(), 2, local_size)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        dump_module(&name, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], lanes, &mut mem);
        assert_eq!(mem[&OUT], 42, "{name}");
    }

    // 4. Unknown integer pair `s[2:3]` or `vcc_lo`-only compare in full wave32 [32,1,1]:
    //    - ordinary Compute `s_xor_b64` dst emits with upper/unlaunched bits masked to 0
    //    - ordinary dst with live SCC refuses `"scc after arithmetic"`
    //    - mixed with 32-bit literal refuses `"s_xor_b64"`
    assert_eq!(
        refusal(&[sop2(0x13, 4, 126, 2), S_ENDPGM], false, [32, 1, 1]),
        ""
    );
    assert_eq!(
        refusal(
            &[
                vop1(1, 0, 128),
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0 (vcc_hi unknown in wave32)
                sop2(0x13, 4, 106, 128),
                S_ENDPGM
            ],
            false,
            [32, 1, 1]
        ),
        ""
    );
    assert_eq!(
        refusal(
            &[sop2(0x13, 4, 126, 2), sop2(0x0A, 8, 0x81, 0x80), S_ENDPGM],
            false,
            [32, 1, 1]
        ),
        "scc after arithmetic"
    );
    assert_eq!(
        refusal(
            &[sop2(0x13, 126, 126, 255), 0x1234_5678, S_ENDPGM],
            false,
            [32, 1, 1]
        ),
        "s_xor_b64"
    );

    // 5. Wave32 `Wave32Upper` must not leak overloaded `state[exec_lo]` /
    //    `state[vcc_lo]` (`EXEC_HI`/`VCC_HI`) across `s_mov_b32 dst, exec_lo`
    //    into mixed `s_xor_b64`, while `s_mov_b32 dst, exec_hi` keeps exact
    //    tracked upper bits.
    for src_lo in [126u32, 106] {
        let mut head = Vec::new();
        if src_lo == 106 {
            head.push(sop2(0x0F, 106, 126, 193)); // s_and_b64 vcc, exec, -1 (vcc_hi = Zero)
        }
        head.extend([
            sop1(3, 2, 193),       // s_mov_b32 s2, -1
            sop1(3, 3, src_lo),    // s_mov_b32 s3, exec_lo / vcc_lo
            sop2(0x13, 4, 126, 2), // s_xor_b64 s[4:5], exec, s[2:3]
        ]);
        let mut dead_scc = head.clone();
        dead_scc.push(S_ENDPGM);
        assert_eq!(
            refusal(&dead_scc, false, [32, 1, 1]),
            "unlaunched mask bits"
        );
        let mut live_scc = head;
        live_scc.extend([0xBF84_0001, vop1(1, 0, 128), S_ENDPGM]); // s_cbranch_scc0 (live SCC)
        assert_eq!(
            refusal(&live_scc, false, [32, 1, 1]),
            "unlaunched mask bits"
        );
        // When `s3` is coerced to `Ty::U32` via `s_and_b32 s3, s3, -1`,
        // `pair_dword_int` reads `s3` as `u32` and `write_mask_scc` catches `"scc after arithmetic"`.
        let mut u32_hi = Vec::new();
        if src_lo == 106 {
            u32_hi.push(sop2(0x0F, 106, 126, 193));
        }
        u32_hi.extend([
            sop1(3, 2, 193),
            sop1(3, 3, src_lo),
            sop2(0x0E, 3, 3, 193), // s_and_b32 s3, s3, -1 (Ty::U32, Wave32Upper = Unknown)
            sop2(0x13, 4, 126, 2),
            0xBF84_0001,
            vop1(1, 0, 128),
            S_ENDPGM,
        ]);
        assert_eq!(refusal(&u32_hi, false, [32, 1, 1]), "scc after arithmetic");
    }
    // Genuine `exec_hi` (`127`) in wave32 [32,1,1] keeps `Zero` -> `s4 = 0, s5 = 0, SCC = 0`.
    {
        let mut words = vec![
            vop1(1, 0, 128),           // v0 = 0
            sop1(3, 2, 193),           // s_mov_b32 s2, -1
            sop1(3, 3, 127),           // s_mov_b32 s3, exec_hi (0)
            sop2(0x13, 4, 126, 2),     // s_xor_b64 s[4:5], exec, s[2:3]
            sop2(0x0A, 8, 0x81, 0x80), // s_cselect_b32 s8, 1, 0
            vop1(1, 1, 4),
        ];
        words.extend(store(0, 1, 0));
        words.push(vop1(1, 1, 5));
        words.extend(store(0, 1, 4));
        words.push(vop1(1, 1, 8));
        words.extend(store(0, 1, 8));
        words.push(S_ENDPGM);
        let module = emit_compute(&build(&words, false), &no_io(), 2, [32, 1, 1])
            .expect("wave32 genuine exec_hi");
        dump_module("xor_w32_exec_hi_valid", &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[OUT as u32, 0], 32, &mut mem);
        assert_eq!((mem[&OUT], mem[&(OUT + 4)], mem[&(OUT + 8)]), (0, 0, 0));
    }

    // 6. Partial wave64 `[40,1,1]` (`lo_unlaunched == false`) and `[20,1,1]`
    //    must keep `_b32` scalar ops `Unknown` and refuse low-half / unaligned
    //    values read as high-half `bits 32..63`.
    let hi_leak_producers: [(&str, Vec<u32>); 6] = [
        ("not_b32", vec![sop1(0x07, 3, 128)]), // s_not_b32 s3, 0 (0xFFFF_FFFF)
        ("or_b32", vec![sop2(0x10, 3, 128, 193)]), // s_or_b32 s3, 0, -1
        ("cselect_b32", vec![CMP_LG_S2, sop2(0x0A, 3, 193, 128)]),
        ("mov_exec_lo", vec![sop1(3, 3, 126)]), // s_mov_b32 s3, exec_lo
        (
            "mov_m0",
            vec![sop1(3, 124, 193), sop1(3, 3, 124)], // s_mov_b32 m0, -1; s_mov_b32 s3, m0
        ),
        (
            "mov_vcmp_lo",
            vec![
                vop1(1, 0, 128),
                vop3(0xC2, 6, 0, [128, 128, 0])[0],
                vop3(0xC2, 6, 0, [128, 128, 0])[1], // v_cmp_eq_u32 s[6:7], 0, 0
                sop1(3, 3, 6),                      // s_mov_b32 s3, s6 (low half)
            ],
        ),
    ];
    for (label, prod) in hi_leak_producers {
        for local_size in [[40, 1, 1], [20, 1, 1]] {
            // Side effect under `s_xor_b64 exec, exec, s[2:3]`
            let mut se = vec![0x3400_0082, vop1(1, 1, 128), sop1(3, 2, 128)];
            se.extend_from_slice(&prod);
            se.push(sop2(0x13, 126, 126, 2));
            se.extend(store(0, 1, 0));
            se.push(S_ENDPGM);
            assert_eq!(
                refusal(&se, true, local_size),
                "unlaunched lane side effect",
                "{label} {local_size:?}"
            );

            // Branch under `s_xor_b64 exec, exec, s[2:3]`
            let mut br = vec![sop1(3, 2, 128)];
            br.extend_from_slice(&prod);
            br.extend([sop2(0x13, 126, 126, 2), 0xBF88_0001, S_ENDPGM, S_ENDPGM]);
            assert_eq!(
                refusal(&br, true, local_size),
                "unlaunched lane branch",
                "{label} {local_size:?}"
            );

            // Ordinary destination (dead SCC masks unlaunched lanes cleanly, live SCC -> scc after arithmetic)
            let mut ord = vec![sop1(3, 2, 128)];
            ord.extend_from_slice(&prod);
            ord.extend([sop2(0x13, 4, 126, 2), S_ENDPGM]);
            assert_eq!(
                refusal(&ord, true, local_size),
                "",
                "{label} {local_size:?}"
            );
            let mut scc = vec![sop1(3, 2, 128)];
            scc.extend_from_slice(&prod);
            scc.extend([
                sop2(0x13, 4, 126, 2),
                0xBF84_0001, // s_cbranch_scc0 (live SCC)
                vop1(1, 0, 128),
                S_ENDPGM,
            ]);
            assert_eq!(
                refusal(&scc, true, local_size),
                "scc after arithmetic",
                "{label} {local_size:?}"
            );
        }
    }
    // Unaligned `s_xor_b64 s[3:4], exec, 0` writes low half `s3` -> consumed as `hi` of `s[2:3]`.
    for local_size in [[40, 1, 1], [20, 1, 1]] {
        let mut unaligned = vec![
            0x3400_0082,
            vop1(1, 1, 128),
            sop1(3, 2, 128),
            sop2(0x13, 3, 126, 128), // s_xor_b64 s[3:4], exec, 0
            sop2(0x13, 126, 126, 2), // s_xor_b64 exec, exec, s[2:3]
        ];
        unaligned.extend(store(0, 1, 0));
        unaligned.push(S_ENDPGM);
        assert_eq!(
            refusal(&unaligned, true, local_size),
            "unlaunched lane side effect",
            "unaligned {local_size:?}"
        );
    }
    // Genuine high half copied via `s_mov_b32 s3, s7` from `v_cmp_eq_u32 s[6:7]` in [40,1,1] succeeds.
    {
        let mut valid_hi = vec![
            0x3400_0082,
            vop1(1, 1, 128),
            vop3(0xC2, 6, 0, [128, 128, 0])[0],
            vop3(0xC2, 6, 0, [128, 128, 0])[1],
            sop1(3, 2, 128),
            sop1(3, 3, 7),           // s_mov_b32 s3, s7 (genuine high half -> Zero)
            sop2(0x13, 126, 126, 2), // s_xor_b64 exec, exec, s[2:3]
        ];
        valid_hi.extend(store(0, 1, 0));
        valid_hi.push(S_ENDPGM);
        assert_eq!(refusal(&valid_hi, true, [40, 1, 1]), "");
    }
}

#[test]
fn non_mask_s_mov_b64_moves_integers_constants_literals_and_null() {
    let store_s_pair = |w: &mut Vec<u32>, sreg: u32, idx: u32| {
        w.extend([
            vop1(1, 0, 0x80),
            vop1(1, 1, sreg),
            store(0, 1, 4 * idx)[0],
            store(0, 1, 4 * idx)[1],
            vop1(1, 1, sreg + 1),
            store(0, 1, 4 * (idx + 1))[0],
            store(0, 1, 4 * (idx + 1))[1],
        ]);
    };

    // SGPR pair copy, overlapping self-copy, inline 0 / -1 / 42 / -5, 32-bit literal (zero-extended),
    // NULL (125 -> (0, 0)), feeding s_lshl_b64 and s_cmp_eq_u64.
    let mut w = vec![
        sop1(4, 4, 2), // s[4:5] = s[2:3] (SGPR pair copy)
        sop1(4, 4, 4), // s[4:5] = s[4:5] (overlapping copy)
    ];
    store_s_pair(&mut w, 4, 0);
    w.push(sop1(4, 6, 0x80)); // s[6:7] = 0
    store_s_pair(&mut w, 6, 2);
    w.push(sop1(4, 6, 0xC1)); // s[6:7] = -1
    store_s_pair(&mut w, 6, 4);
    w.push(sop1(4, 6, 0xAA)); // s[6:7] = 42
    store_s_pair(&mut w, 6, 6);
    w.push(sop1(4, 6, 0xC5)); // s[6:7] = -5
    store_s_pair(&mut w, 6, 8);
    w.extend([sop1(4, 6, 0xFF), 0x8000_0001]); // s[6:7] = lit32 (zero-extended)
    store_s_pair(&mut w, 6, 10);
    w.push(sop1(4, 6, 125)); // s[6:7] = null (0, 0)
    store_s_pair(&mut w, 6, 12);
    // Feed s[6:7] = lit(0x8000_0001) into s_lshl_b64 s[8:9], s[6:7], 33 and s_cmp_eq_u64 s[6:7], s[10:11]
    w.extend([sop1(4, 6, 0xFF), 0x8000_0001, sop2(0x1F, 8, 6, 0xA1)]);
    store_s_pair(&mut w, 8, 14);
    w.extend([
        sop1(4, 10, 0xFF),
        0x8000_0001,
        0xBF12_0A06, // s_cmp_eq_u64 s[6:7], s[10:11]
        sop2(0x0A, 12, 0x81, 0x80),
        vop1(1, 0, 0x80),
        vop1(1, 1, 12),
        store(0, 1, 4 * 16)[0],
        store(0, 1, 4 * 16)[1],
        S_ENDPGM,
    ]);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("non_mask_s_mov_b64", &module.words);
    assert_eq!(module.required_subgroup_size, None);
    assert!(!module.uses_subgroup_ballot);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0xCAFE_BABE, 0x1234_5678],
        1,
        &mut mem,
    );
    let got: Vec<u32> = (0..17).map(|i| mem[&(OUT + 4 * i)]).collect();
    let shifted = 0x8000_0001u64 << 33;
    assert_eq!(
        got,
        vec![
            0xCAFE_BABE,
            0x1234_5678, // s[4:5] copy + overlap
            0,
            0, // inline 0
            u32::MAX,
            u32::MAX, // inline -1
            42,
            0, // inline 42
            (-5i32) as u32,
            u32::MAX, // inline -5
            0x8000_0001,
            0, // lit32 zero-extended
            0,
            0, // null
            shifted as u32,
            (shifted >> 32) as u32, // s_lshl_b64
            1,                      // s_cmp_eq_u64
        ]
    );

    // Feed a global address copied via `s_mov_b64 s[2:3], s[0:1]` into `global_load_dword`.
    let load_words = [
        sop1(4, 2, 0), // s[2:3] = s[0:1]
        vop1(1, 0, 0x80),
        0xDC30_8000, // global_load_dword v1, v0, s[2:3]
        0x0100_0000,
        0xDC70_8004, // global_store_dword v0, v1, s[0:1] offset:4
        0x0000_0100,
        S_ENDPGM,
    ];
    let load_prog = build(&load_words, false);
    let load_mod = emit_compute(&load_prog, &no_io(), 2, [1, 1, 1]).expect("emit load");
    dump_module("non_mask_s_mov_b64_global_load", &load_mod.words);
    assert_eq!(load_mod.required_subgroup_size, None);
    assert!(!load_mod.uses_subgroup_ballot);
    let mut load_mem = std::collections::BTreeMap::new();
    load_mem.insert(OUT, 0xABCD_1234);
    eval_spirv(
        &load_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        &mut load_mem,
    );
    assert_eq!(load_mem[&(OUT + 4)], 0xABCD_1234);
}

#[test]
fn non_mask_s_mov_b64_refusals_preserve_soundness_and_root_wall() {
    let refusal = |words: &[u32], push: u32| compute_refusal(&build(words, false), push);
    // Float inline constant has no 64-bit integer meaning.
    assert_eq!(refusal(&[sop1(4, 4, 0xF2), S_ENDPGM], 0), "64-bit literal");
    // Partial mask high dword (vcc_hi = 107) and straddling u32+bool pair s[2:3].
    assert_eq!(refusal(&[sop1(4, 4, 107), S_ENDPGM], 0), "s_mov_b64");
    assert_eq!(
        refusal(
            &[
                sop1(3, 2, 0x80), // s_mov_b32 s2, 0 (Ty::U32)
                vop3(0xC2, 6, 0, [128, 128, 0])[0],
                vop3(0xC2, 6, 0, [128, 128, 0])[1], // v_cmp_eq_u32 s[6:7], 0, 0 (Ty::Bool)
                sop1(3, 3, 6),                      // s_mov_b32 s3, s6 (Ty::Bool in s3)
                sop1(4, 4, 2),                      // s_mov_b64 s[4:5], s[2:3]
                S_ENDPGM,
            ],
            0
        ),
        "raw mask read"
    );
    // Root pointer SGPR pair copied to an ordinary SGPR pair via s_mov_b64
    // preserves provenance per dword and is accepted.
    let root = crate::spirv::RootBlock::layout(
        &[crate::spirv::RootShape::Heap(
            crate::spirv::HeapKind::Resource,
        )],
        false,
    )
    .expect("root");
    let root_bindings = [
        (
            0u8,
            crate::spirv::SgprBinding::Heap(crate::spirv::HeapBinding::Lo { field: 0 }),
        ),
        (
            1u8,
            crate::spirv::SgprBinding::Heap(crate::spirv::HeapBinding::Hi { field: 0 }),
        ),
    ];
    let root_prog = build(&[sop1(4, 4, 0), S_ENDPGM], false);
    crate::spirv::emit_compute_root(&root_prog, &no_io(), &root, &root_bindings, [1, 1, 1], 0)
        .expect("ordinary-destination s_mov_b64 of heap pair should succeed");
    // Copying a root pointer pair via s_mov_b64 into EXEC, VCC, or a Bool mask
    // destination (or later feeding the copy into EXEC) must still fail closed.
    for (label, words) in [
        ("exec dst", vec![sop1(4, 126, 0), S_ENDPGM]),
        ("vcc dst", vec![sop1(4, 106, 0), S_ENDPGM]),
        (
            "ordinary copy then exec",
            vec![sop1(4, 4, 0), sop1(4, 126, 4), S_ENDPGM],
        ),
        (
            "ordinary copy then vcc",
            vec![sop1(4, 4, 0), sop1(4, 106, 4), S_ENDPGM],
        ),
    ] {
        let prog = build(&words, false);
        let err = crate::spirv::emit_compute_root(
            &prog,
            &no_io(),
            &root,
            &root_bindings,
            [1, 1, 1],
            0,
        );
        assert!(
            matches!(
                err,
                Err(ShaderError::Unsupported {
                    what: "heap pointer read as data",
                    ..
                })
            ),
            "{label}: expected heap pointer read as data, got {err:?}"
        );
    }
}

#[test]
fn exec_integer_pair_writes_and_partial_wave_safety() {
    const EXEC_LO: u32 = 126;
    const VCC_LO: u32 = 106;
    let store_lane = |src_s: u32, offset: u32| -> Vec<u32> {
        let mut w = vec![
            sop1(4, 8, EXEC_LO),
            vop1(1, 1, 128),
            src_s,
            vop1(1, 1, 129),
            sop1(4, EXEC_LO, 8),
            0x3400_0082,
        ];
        w.extend(store(0, 1, offset));
        w.push(S_ENDPGM);
        w
    };

    // 1. All 8 integer-pair _b64 logic ops + s_not_b64 + shifts + s_bfm_b64 + s_bitset{0,1}_b64
    //    writing EXEC across wave32 and wave64 (including bits > 31 in wave64).
    let a = 0x5500_0000_0F0F_00F0_u64;
    let b = 0xAA00_0000_00FF_0FF0_u64;
    let cases: [(&str, u32, u64); 13] = [
        ("and_b64", sop2(0x0F, EXEC_LO, 2, 4), a & b),
        ("or_b64", sop2(0x11, EXEC_LO, 2, 4), a | b),
        ("xor_b64", sop2(0x13, EXEC_LO, 2, 4), a ^ b),
        ("andn2_b64", sop2(0x15, EXEC_LO, 2, 4), a & !b),
        ("orn2_b64", sop2(0x17, EXEC_LO, 2, 4), a | !b),
        ("nand_b64", sop2(0x19, EXEC_LO, 2, 4), !(a & b)),
        ("nor_b64", sop2(0x1B, EXEC_LO, 2, 4), !(a | b)),
        ("xnor_b64", sop2(0x1D, EXEC_LO, 2, 4), !(a ^ b)),
        ("not_b64", sop1(0x08, EXEC_LO, 2), !a),
        ("lshl_b64_4", sop2(0x1F, EXEC_LO, 2, 132), a << 4),
        ("lshr_b64_8", sop2(0x21, EXEC_LO, 2, 136), a >> 8),
        (
            "ashr_i64_4",
            sop2(0x23, EXEC_LO, 2, 132),
            ((0x8000_0000_0000_0000_u64 as i64) >> 4) as u64,
        ),
        ("bfm_b64_4_33", sop2(0x25, EXEC_LO, 132, 161), 0xFu64 << 33),
    ];
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        for &(label, word, want_mask) in &cases {
            let arg_a = if label == "ashr_i64_4" {
                0x8000_0000_0000_0000_u64
            } else {
                a
            };
            let words = store_lane(word, 0);
            let m = emit_wave(
                &format!("exec_{label}_w64_{wave64}"),
                &words,
                wave64,
                6,
                [lanes, 1, 1],
            );
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(
                &m.words,
                &[
                    OUT as u32,
                    (OUT >> 32) as u32,
                    arg_a as u32,
                    (arg_a >> 32) as u32,
                    b as u32,
                    (b >> 32) as u32,
                ],
                lanes as usize,
                &mut mem,
            );
            for l in 0..lanes {
                assert_eq!(
                    mem.get(&(OUT + 4 * u64::from(l))).copied(),
                    Some(u32::from(bit(want_mask, l))),
                    "{label} w64={wave64} lane {l}"
                );
            }
        }
    }

    // 2. Mixed mask + integer pair writes into EXEC (`orn2`, `nand`, `nor`, `xnor`, `cselect`, `wrexec`)
    //    plus `s_bitset{0,1}_b64` into ordinary SGPR pair and EXEC.
    let mixed_w = vec![
        sop1(4, 8, EXEC_LO),
        vop1(1, 1, 128),
        sop2(0x0F, EXEC_LO, EXEC_LO, 2), // narrow exec to a
        sop2(0x17, EXEC_LO, EXEC_LO, 4), // s_orn2_b64 exec, exec, b -> a | !b
        sop2(0x19, VCC_LO, EXEC_LO, 2),  // s_nand_b64 vcc, exec, a -> !((a|!b) & a) = !a
        sop2(0x1B, EXEC_LO, VCC_LO, 4),  // s_nor_b64 exec, vcc, b -> !(!a | b) = a & !b
        sop1(0x1E, EXEC_LO, 163),        // s_bitset1_b64 exec, 35
        sop1(0x1C, EXEC_LO, 128 + 4),    // s_bitset0_b64 exec, 4
        vop1(1, 1, 129),
        sop1(4, EXEC_LO, 8),
        0x3400_0082,
        store(0, 1, 0)[0],
        store(0, 1, 0)[1],
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let m = emit_wave(
            &format!("mixed_exec_w64_{wave64}"),
            &mixed_w,
            wave64,
            6,
            [lanes, 1, 1],
        );
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                a as u32,
                (a >> 32) as u32,
                b as u32,
                (b >> 32) as u32,
            ],
            lanes as usize,
            &mut mem,
        );
        let want = ((a & !b) | (1u64 << 35)) & !(1u64 << 4);
        for l in 0..lanes {
            assert_eq!(
                mem.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(u32::from(bit(want, l))),
                "mixed w64={wave64} lane {l}"
            );
        }
    }

    // `s_bitset{0,1}_b64` into an ordinary SGPR pair `s[4:5]` (high dword bit 37 + low dword bit 3).
    let mut bitset_sgpr = vec![
        sop1(0x1E, 4, 128 + 37), // s_bitset1_b64 s[4:5], 37
        sop1(0x1C, 4, 128 + 3),  // s_bitset0_b64 s[4:5], 3
        vop1(1, 0, 128),
        vop1(1, 1, 4),
    ];
    bitset_sgpr.extend(store(0, 1, 0));
    bitset_sgpr.push(vop1(1, 1, 5));
    bitset_sgpr.extend(store(0, 1, 4));
    bitset_sgpr.push(S_ENDPGM);
    let m_bs =
        emit_compute(&build(&bitset_sgpr, false), &no_io(), 6, [1, 1, 1]).expect("bitset sgpr");
    let mut bs_mem = std::collections::BTreeMap::new();
    eval_spirv(
        &m_bs.words,
        &[OUT as u32, (OUT >> 32) as u32, 0, 0, 0xFFFF_FFFF, 0],
        &mut bs_mem,
    );
    assert_eq!(bs_mem[&OUT], 0xFFFF_FFF7);
    assert_eq!(bs_mem[&(OUT + 4)], 1 << 5);

    // 3. `execwave` W18 and W19 mirrored verbatim across wave32 and wave64.
    let w18: [u32; 17] = [
        0x3400_0082,
        0x7E02_0280,
        0xBE8C_047E,
        0x92FE_8183,
        0xBEFE_1E85,
        0xBEFE_1C82,
        0xBE8E_3ABF,
        0x7E02_0282,
        0xBE90_04D0,
        0x85FE_107E,
        0xBEFE_0810,
        0x8FFE_817E,
        0x7E02_0289,
        0xBEFE_040C,
        0xDC70_8000,
        0x0000_0100,
        0xBF81_0000,
    ];
    let w19: [u32; 17] = [
        0x3400_0082,
        0x7E02_0280,
        0xBE8C_047E,
        0xBE8E_04C8,
        0xBE90_04C2,
        0x8CFE_100E,
        0x7E02_0283,
        0xBE92_048C,
        0x89FE_8612,
        0xBF00_8181,
        0x85FE_0E12,
        0xBEFE_1EA3,
        0x7E02_0287,
        0xBEFE_040C,
        0xDC70_8000,
        0x0000_0100,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let m18 = emit_wave(
            &format!("execwave_w18_w64_{wave64}"),
            &w18,
            wave64,
            2,
            [lanes, 1, 1],
        );
        let mut mem18 = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m18.words,
            &[OUT as u32, (OUT >> 32) as u32],
            lanes as usize,
            &mut mem18,
        );
        for l in 0..lanes {
            let want = match l {
                1..=4 => 9,
                0 => 2,
                _ => 0,
            };
            assert_eq!(
                mem18.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(want),
                "w18 l={l}"
            );
        }
        let m19 = emit_wave(
            &format!("execwave_w19_w64_{wave64}"),
            &w19,
            wave64,
            2,
            [lanes, 1, 1],
        );
        let mut mem19 = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m19.words,
            &[OUT as u32, (OUT >> 32) as u32],
            lanes as usize,
            &mut mem19,
        );
        for l in 0..lanes {
            let want = match l {
                2 | 3 | 35 => 7,
                0 | 1 => 3,
                _ => 0,
            };
            assert_eq!(
                mem19.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(want),
                "w19 l={l}"
            );
        }
    }

    // 4. Partial-wave `[20, 1, 1]` unlaunched-lane & live-SCC safety + narrowing preservation.
    let partial_refusal =
        |words: &[u32]| match emit_compute(&build(words, false), &no_io(), 6, [20, 1, 1]) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            other => panic!("expected Unsupported, got {other:?}"),
        };
    let mut unl_store = vec![sop2(0x19, EXEC_LO, 2, 4), vop1(1, 0, 128)];
    unl_store.extend(store(0, 0, 0));
    unl_store.push(S_ENDPGM);
    assert_eq!(partial_refusal(&unl_store), "unlaunched lane side effect");

    let unl_scc = vec![
        sop2(0x1F, EXEC_LO, 2, 130), // s_lshl_b64 exec, s[2:3], 2 (live SCC!)
        sop2(0x0A, 6, 129, 128),
        S_ENDPGM,
    ];
    assert_eq!(partial_refusal(&unl_scc), "scc after arithmetic");

    // DPP in partial wave after integer-pair EXEC write must still refuse `"dpp unlaunched lane"`.
    let unl_dpp = [
        sop2(0x25, EXEC_LO, 132, 128), // s_bfm_b64 exec, 4, 0 -> Unknown unlaunched bits
        0x7E02_02FA,                   // v_mov_b32_dpp v1, v0
        dpp16_ext(0x055, 0xF, 0xF, false, true, 0),
        S_ENDPGM,
    ];
    assert_eq!(partial_refusal(&unl_dpp), "dpp unlaunched lane");

    // Sound narrowing `s_and_b64 exec, exec, s[2:3]` keeps Zero unlaunched bits -> store succeeds!
    let mut narrowed_store = vec![
        sop2(0x0F, EXEC_LO, EXEC_LO, 2),
        vop1(1, 0, 128),
        vop1(1, 1, 129),
    ];
    narrowed_store.extend(store(0, 1, 0));
    narrowed_store.push(S_ENDPGM);
    emit_compute(&build(&narrowed_store, false), &no_io(), 4, [20, 1, 1])
        .expect("narrowing s_and_b64 keeps Zero unlaunched bits");
}

#[test]
fn wide_exec_writes_with_mask_dword_operands_and_standalone_cselect_declare_ballot_and_lane() {
    const EXEC_LO: u32 = 126;

    // 1. Codex R1 regression: `s_bfm_b64 exec, exec_lo, 0` alone (no other ballot consumers)
    //    must declare uvec4/Ballot so `operand_int_or_mask_dword(exec_lo)` never hits Unsupported("wave decision").
    for wave64 in [false, true] {
        let lanes = if wave64 { 64usize } else { 32 };
        let bfm_words = [
            sop2(0x25, EXEC_LO, EXEC_LO, 128), // s_bfm_b64 exec, exec_lo, 0 (width = -1 -> all 1s)
            S_ENDPGM,
        ];
        let m_only = emit_compute(
            &build(&bfm_words, wave64),
            &no_io(),
            0,
            [lanes as u32, 1, 1],
        )
        .expect("standalone s_bfm_b64 exec, exec_lo, 0");
        assert!(m_only.uses_subgroup_ballot);
        dump_module(
            &format!("mask_pairs_codex_bfm_only_w64_{wave64}"),
            &m_only.words,
        );

        let bfm_store = [
            sop1(4, 4, EXEC_LO),
            vop1(1, 1, 128),
            sop2(0x25, EXEC_LO, 128 + 3, 128), // clear? Wait: test exec_lo width below!
            sop1(4, EXEC_LO, 4),
            S_ENDPGM,
        ];
        let _ = bfm_store;

        // Value check with `s_bfm_b64 exec, exec_lo, 0` where `exec_lo = 0b111` (3 active lanes).
        // `width` = 7 & 63 = 7 -> bits 0..7 active!
        let mut bfm_val = vec![
            sop1(4, 4, EXEC_LO),
            vop1(1, 1, 128),
            sop1(4, EXEC_LO, 128 + 7), // exec = 0b111 (3 active lanes -> exec_lo ballot = 7)
            sop2(0x25, EXEC_LO, EXEC_LO, 128), // s_bfm_b64 exec, exec_lo, 0 -> (1<<7)-1 = 0x7F
            vop1(1, 1, 129),
            sop1(4, EXEC_LO, 4),
            0x3400_0082,
        ];
        bfm_val.extend(store(0, 1, 0));
        bfm_val.push(S_ENDPGM);
        let prog_val = build(&bfm_val, wave64);
        let m_val = emit_compute(&prog_val, &thread_id_io(&prog_val), 2, [lanes as u32, 1, 1])
            .expect("bfm exec_lo value");
        dump_module(
            &format!("mask_pairs_codex_bfm_val_w64_{wave64}"),
            &m_val.words,
        );
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m_val.words,
            &[OUT as u32, (OUT >> 32) as u32],
            lanes,
            &mut mem,
        );
        for l in 0..lanes as u32 {
            assert_eq!(
                mem.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(u32::from(l < 7)),
                "bfm_val w64={wave64} l={l}"
            );
        }

        // 2. Shift with mask-dword shift amount `s_lshl_b64 exec, s[2:3], exec_lo` alone:
        let shl_only = [
            sop2(0x1F, EXEC_LO, 2, EXEC_LO), // s_lshl_b64 exec, s[2:3], exec_lo
            S_ENDPGM,
        ];
        let m_shl_only = emit_compute(&build(&shl_only, wave64), &no_io(), 4, [lanes as u32, 1, 1])
            .expect("standalone s_lshl_b64 exec, s[2:3], exec_lo");
        assert!(m_shl_only.uses_subgroup_ballot);
        dump_module(
            &format!("mask_pairs_codex_shl_only_w64_{wave64}"),
            &m_shl_only.words,
        );

        let mut shl_val = vec![
            sop1(4, 4, EXEC_LO),
            vop1(1, 1, 128),
            sop1(4, EXEC_LO, 128 + 3), // exec_lo ballot = 3 (bits 0,1)
            sop2(0x1F, EXEC_LO, 2, EXEC_LO), // s_lshl_b64 exec, s[2:3], 3 -> s[2:3] << 3
            vop1(1, 1, 129),
            sop1(4, EXEC_LO, 4),
            0x3400_0082,
        ];
        shl_val.extend(store(0, 1, 0));
        shl_val.push(S_ENDPGM);
        let prog_shl = build(&shl_val, wave64);
        let m_shl_val = emit_compute(&prog_shl, &thread_id_io(&prog_shl), 4, [lanes as u32, 1, 1])
            .expect("shl exec_lo value");
        dump_module(
            &format!("mask_pairs_codex_shl_val_w64_{wave64}"),
            &m_shl_val.words,
        );
        let pair_in = 0x1000_0005_u64;
        let want_shl = pair_in << 3;
        let mut mem_shl = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m_shl_val.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                pair_in as u32,
                (pair_in >> 32) as u32,
            ],
            lanes,
            &mut mem_shl,
        );
        for l in 0..lanes as u32 {
            assert_eq!(
                mem_shl.get(&(OUT + 4 * u64::from(l))).copied(),
                Some(u32::from(bit(want_shl, l))),
                "shl_val w64={wave64} l={l}"
            );
        }

        // 3. Mixed mask + integer pair `s_cselect_b64 exec, exec, s[2:3]` alone (audit fix for lane_id):
        let csel_only = [
            0xBF00_8104,                     // s_cmp_eq_u32 s4, 1
            sop2(0x0B, EXEC_LO, EXEC_LO, 2), // s_cselect_b64 exec, exec, s[2:3]
            S_ENDPGM,
        ];
        let m_csel = emit_compute(
            &build(&csel_only, wave64),
            &no_io(),
            5,
            [lanes as u32, 1, 1],
        )
        .expect("standalone mixed s_cselect_b64 exec, exec, s[2:3]");
        assert_eq!(m_csel.required_subgroup_size, Some(lanes as u32));
        dump_module(
            &format!("mask_pairs_cselect_mixed_only_w64_{wave64}"),
            &m_csel.words,
        );
    }
}

/// Inspect `main`'s entry block (everything between the first `OpLabel` and
/// the first branch/terminator) in `words`.
fn main_entry_block_insts(words: &[u32]) -> Vec<(u32, &[u32])> {
    let insts = instructions(words);
    let main_id = insts
        .iter()
        .find_map(|&(op, ops)| (op == OP_ENTRY_POINT).then(|| ops[1]))
        .expect("entry point id");
    let mut in_main = false;
    let mut in_entry = false;
    let mut out = Vec::new();
    for (op, ops) in insts {
        if op == OP_FUNCTION && ops.len() >= 4 && ops[1] == main_id {
            in_main = true;
            continue;
        }
        if !in_main {
            continue;
        }
        if op == OP_LABEL {
            if in_entry {
                break;
            }
            in_entry = true;
            continue;
        }
        if !in_entry {
            continue;
        }
        if matches!(
            op,
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_UNREACHABLE
        ) {
            break;
        }
        out.push((op, ops));
    }
    out
}

/// Build a compute shader with `n` distinct integer-pair mask bit-tests split
/// across separate branches (wave32 or wave64).
fn multi_block_mask_test_words(n: usize) -> Vec<u32> {
    // s[0:1] = output base ptr; s[2:3], s[4:5], ... = n distinct integer masks
    // v1 = accumulator (bit i set when lane bit of mask i is set)
    let mut w = vec![vop1(1, 1, 0x80)]; // v1 = 0
    for i in 0..n {
        let mask_lo = 2 + 2 * (i as u32);
        let bit_val = 1u32 << i;
        // s_mov_b64 s[40:41], exec
        // s_mov_b64 exec, s[mask_lo:mask_lo+1]
        // s_cbranch_execz +2 (skip 2-dword literal v_or_b32)
        // v_or_b32 v1, bit_val, v1
        // s_mov_b64 exec, s[40:41]
        w.push(sop1(4, 40, 126));
        w.push(sop1(4, 126, mask_lo));
        w.push(0xBF88_0002); // s_cbranch_execz +2 -> skip 2 dwords
        w.push(0x3802_02FF); // v_or_b32 v1, lit, v1
        w.push(bit_val);
        w.push(sop1(4, 126, 40));
    }
    w.extend(lane_store(1));
    w
}

#[test]
fn hoisted_lane_id_and_bit_mask_dominate_and_shrink_multi_block_shaders() {
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let w4 = multi_block_mask_test_words(4);
        let w8 = multi_block_mask_test_words(8);
        // s[0:1] = ptr, s[2..2+2*8] = 8 mask pairs -> 18 push dwords.
        let p4 = build(&w4, wave64);
        let p8 = build(&w8, wave64);
        let m4 = emit_compute(&p4, &thread_id_io(&p4), 10, [lanes as u32, 1, 1])
            .expect("emit 4-site mask shader");
        let m8 = emit_compute(&p8, &thread_id_io(&p8), 18, [lanes as u32, 1, 1])
            .expect("emit 8-site mask shader");

        validate_vulkan_spirv(&format!("hoist_lane_4_w64_{wave64}"), &m4.words);
        validate_vulkan_spirv(&format!("hoist_lane_8_w64_{wave64}"), &m8.words);

        let all_insts = instructions(&m8.words);
        let entry_insts = main_entry_block_insts(&m8.words);
        let lane_var = subgroup_lane_variable(&all_insts).expect("SubgroupLocalInvocationId");
        let u32_type = type_32(&all_insts, 21);
        let is_u32_const = |id: u32, bits: u32| {
            all_insts.iter().any(|&(op, ops)| {
                op == OP_CONSTANT && ops[0] == u32_type && ops[1] == id && ops[2] == bits
            })
        };

        // Exactly one OpLoad of SubgroupLocalInvocationId in the entire module,
        // and it lives in main's entry block.
        let all_lane_loads = all_insts
            .iter()
            .filter(|&&(op, ops)| op == OP_LOAD && ops[2] == lane_var)
            .count();
        assert_eq!(
            all_lane_loads, 1,
            "wave64={wave64}: single hoisted lane load"
        );
        let lane_id = entry_insts
            .iter()
            .find_map(|&(op, ops)| (op == OP_LOAD && ops[2] == lane_var).then(|| ops[1]))
            .expect("hoisted lane load in main entry block");

        // Exactly one `lane_low = lane_id & 31` in the entry block.
        let lane_low_defs: Vec<u32> = entry_insts
            .iter()
            .filter_map(|&(op, ops)| {
                (op == OP_BITWISE_AND && ops[2] == lane_id && is_u32_const(ops[3], 31))
                    .then(|| ops[1])
            })
            .collect();
        assert_eq!(
            lane_low_defs.len(),
            1,
            "wave64={wave64}: single hoisted lane_id & 31 in entry block"
        );
        let lane_low = lane_low_defs[0];

        // Exactly one `lane_bit_mask = 1 << lane_low` in the entry block.
        let mask_defs: Vec<u32> = entry_insts
            .iter()
            .filter_map(|&(op, ops)| {
                (op == OP_SHIFT_LEFT_LOGICAL && is_u32_const(ops[2], 1) && ops[3] == lane_low)
                    .then(|| ops[1])
            })
            .collect();
        assert_eq!(
            mask_defs.len(),
            1,
            "wave64={wave64}: single hoisted 1 << lane_low in entry block"
        );
        let lane_bit_mask = mask_defs[0];

        // No OpShiftRightLogical left for integer-pair bit-tests.
        assert_eq!(
            all_insts
                .iter()
                .filter(|&&(op, _)| op == OP_SHIFT_RIGHT_LOGICAL)
                .count(),
            0,
            "wave64={wave64}: no per-site OpShiftRightLogical"
        );

        // In wave64, exactly one `lane_is_hi = lane_id >= 32` in the entry block.
        if wave64 {
            let is_hi_defs: Vec<u32> = entry_insts
                .iter()
                .filter_map(|&(op, ops)| {
                    (op == OP_U_GREATER_THAN_EQUAL && ops[2] == lane_id && is_u32_const(ops[3], 32))
                        .then(|| ops[1])
                })
                .collect();
            assert_eq!(
                is_hi_defs.len(),
                1,
                "wave64: single hoisted lane_id >= 32 in entry block"
            );
        }

        // All 8 mask bit-tests reuse the single hoisted lane_bit_mask.
        let mask_uses = all_insts
            .iter()
            .filter(|&&(op, ops)| op == OP_BITWISE_AND && ops[3] == lane_bit_mask)
            .count();
        assert_eq!(
            mask_uses, 8,
            "wave64={wave64}: all 8 sites reuse hoisted lane_bit_mask"
        );

        // Check incremental cost per added mask site is drastically below the
        // pre-hoist per-site cost (before hoisting: ~19 words in wave32 and
        // ~35 words in wave64 for the bit-test alone, plus the exec/select).
        // With hoisting, the bit-test itself is 10 words (wave32) / 16 words (wave64).
        assert!(
            m8.words.len() > m4.words.len(),
            "wave64={wave64}: 8 sites must exceed 4 sites"
        );
        // Each extra site adds push loads + exec save/restore + branch + bit-test;
        // verify per-site growth stays tight.
        let per_site_delta = (m8.words.len() - m4.words.len()) / 4;
        assert!(
            per_site_delta < 120,
            "wave64={wave64}: unexpected per-site growth {per_site_delta} words (m4={}, m8={})",
            m4.words.len(),
            m8.words.len()
        );

        // Semantic equivalence across single-bit lanes 0, 1, 15, 31 (and
        // 32, 33, 63 in wave64) plus mixed patterns.
        let masks: [u64; 8] = if wave64 {
            [
                1u64 << 0,
                1u64 << 1,
                1u64 << 15,
                1u64 << 31,
                1u64 << 32,
                1u64 << 33,
                1u64 << 63,
                0x8000_0001_5555_AAAA,
            ]
        } else {
            [
                1u64 << 0,
                1u64 << 1,
                1u64 << 15,
                1u64 << 31,
                0x5555_5555,
                0xAAAA_AAAA,
                0,
                0xFFFF_FFFF,
            ]
        };
        let mut push = vec![OUT as u32, (OUT >> 32) as u32];
        for m in masks {
            push.push(m as u32);
            push.push((m >> 32) as u32);
        }
        let got = stored(&m8, &push, lanes);
        for lane in 0..lanes as u32 {
            let mut expected = 0u32;
            for (i, &m) in masks.iter().enumerate() {
                if bit(m, lane) {
                    expected |= 1u32 << i;
                }
            }
            assert_eq!(
                got[lane as usize],
                Some(expected),
                "wave64={wave64} lane={lane} mismatch"
            );
        }
    }
}

#[test]
fn non_bit_test_mbcnt_shader_skips_unused_lane_bit_mask() {
    // v_mbcnt_lo_u32_b32 v1, -1, 0 ; store v1
    let mut words = vec![0xD765_0001, (128 << 9) | 193];
    words.extend(lane_store(1));
    let program = build(&words, false);
    let module =
        emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1]).expect("emit mbcnt shader");
    validate_vulkan_spirv("hoist_lane_mbcnt_only", &module.words);
    let insts = instructions(&module.words);
    let lane_var = subgroup_lane_variable(&insts).expect("SubgroupLocalInvocationId");
    let lane_id = insts
        .iter()
        .find_map(|&(op, ops)| (op == OP_LOAD && ops[2] == lane_var).then(|| ops[1]))
        .expect("hoisted lane load");
    let u32_type = type_32(&insts, 21);
    let c1 = constant_id(&insts, u32_type, 1);
    assert!(
        !insts
            .iter()
            .any(|&(op, ops)| op == OP_SHIFT_LEFT_LOGICAL && ops[2] == c1),
        "unused lane_bit_mask must not be emitted when no bit-test requests it"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|&&(op, ops)| op == OP_LOAD && ops[2] == lane_var)
            .count(),
        1
    );
    let entry_insts = main_entry_block_insts(&module.words);
    assert!(
        entry_insts
            .iter()
            .any(|&(op, ops)| op == OP_LOAD && ops[1] == lane_id),
        "hoisted lane load must sit in main's entry block"
    );
}

#[test]
fn hoisted_lane_id_and_bit_mask_dominate_inside_loop() {
    // s[0:1] = ptr, s[2:3] = integer mask, s4 = trip count (>0)
    // v1 = 0; s5 = s4;
    // loop:
    //   s_mov_b64 s[40:41], exec
    //   s_mov_b64 exec, s[2:3]
    //   v_add_nc_u32 v1, 1, v1
    //   s_mov_b64 exec, s[40:41]
    //   s_sub_u32 s5, s5, 1
    //   s_cbranch_scc1 loop  (branch back if s5 != 0 -> Wait: s_sub_u32 sets SCC=borrow, use s_cmp_gt_u32 s5, 0)
    // store v1
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        let mut w = vec![
            vop1(1, 1, 0x80),   // 0: v1 = 0
            sop1(3, 5, 4),      // 1: s5 = s4
            sop1(4, 40, 126),   // 2: loop: s[40:41] = exec
            sop1(4, 126, 2),    // 3: exec = s[2:3]
            0x4A02_0281,        // 4: v_add_nc_u32 v1, 1, v1
            sop1(4, 126, 40),   // 5: exec = s[40:41]
            sop2(1, 5, 5, 129), // 6: s_sub_u32 s5, s5, 1
            0xBF08_8005,        // 7: s_cmp_gt_u32 s5, 0
            0xBF85_FFF9,        // 8: s_cbranch_scc1 -7 -> word 2
        ];
        w.extend(lane_store(1));
        let program = build(&w, wave64);
        let module = emit_compute(&program, &thread_id_io(&program), 5, [lanes as u32, 1, 1])
            .expect("emit loop mask shader");
        validate_vulkan_spirv(&format!("hoist_lane_loop_w64_{wave64}"), &module.words);

        let all_insts = instructions(&module.words);
        let entry_insts = main_entry_block_insts(&module.words);
        let lane_var = subgroup_lane_variable(&all_insts).expect("SubgroupLocalInvocationId");
        assert_eq!(
            all_insts
                .iter()
                .filter(|&&(op, ops)| op == OP_LOAD && ops[2] == lane_var)
                .count(),
            1,
            "wave64={wave64}: single hoisted lane load for loop"
        );
        let lane_id = entry_insts
            .iter()
            .find_map(|&(op, ops)| (op == OP_LOAD && ops[2] == lane_var).then(|| ops[1]))
            .expect("hoisted lane load in entry block");
        let u32_type = type_32(&all_insts, 21);
        let is_u32_const = |id: u32, bits: u32| {
            all_insts.iter().any(|&(op, ops)| {
                op == OP_CONSTANT && ops[0] == u32_type && ops[1] == id && ops[2] == bits
            })
        };
        let lane_low = entry_insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_BITWISE_AND && ops[2] == lane_id && is_u32_const(ops[3], 31))
                    .then(|| ops[1])
            })
            .expect("hoisted lane_low in entry block");
        assert!(
            entry_insts
                .iter()
                .any(|&(op, ops)| op == OP_SHIFT_LEFT_LOGICAL
                    && is_u32_const(ops[2], 1)
                    && ops[3] == lane_low),
            "wave64={wave64}: hoisted lane_bit_mask in entry block"
        );

        let mask: u64 = if wave64 {
            (1u64 << 0) | (1u64 << 31) | (1u64 << 32) | (1u64 << 63)
        } else {
            (1u64 << 0) | (1u64 << 15) | (1u64 << 31)
        };
        let push = [
            OUT as u32,
            (OUT >> 32) as u32,
            mask as u32,
            (mask >> 32) as u32,
            3,
        ];
        let got = stored(&module, &push, lanes);
        for lane in 0..lanes as u32 {
            let expected = if bit(mask, lane) { 3 } else { 0 };
            assert_eq!(
                got[lane as usize],
                Some(expected),
                "loop wave64={wave64} lane={lane}"
            );
        }
    }
}
