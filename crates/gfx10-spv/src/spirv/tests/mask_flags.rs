//! `vccz` (251) and `execz` (252) as source operands. Each is 1 when its whole
//! mask is zero: an unknown wave-wide scalar to every analysis, and refused by
//! the emitter wherever it is read.

use super::*;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// One instruction with the source under test at one position.
fn forms(source: u32) -> Vec<(String, Vec<u32>)> {
    let s = source;
    let mut out = Vec::new();
    let other = 129u32;
    // Destinations: an ordinary pair, VCC and EXEC.
    for dst in [4u32, 106, 126] {
        for op in 0..256 {
            out.push((
                format!("sop1 {op} dst{dst} src0"),
                vec![0xBE80_0000 | (dst << 16) | (op << 8) | s],
            ));
        }
        for op in 0..0x60 {
            let head = 0x8000_0000 | (op << 23) | (dst << 16);
            out.push((
                format!("sop2 {op} dst{dst} src0"),
                vec![head | (other << 8) | s],
            ));
            out.push((
                format!("sop2 {op} dst{dst} src1"),
                vec![head | (s << 8) | other],
            ));
        }
    }
    for op in 0..128 {
        let head = 0xBF00_0000 | (op << 16);
        out.push((format!("sopc {op} src0"), vec![head | (other << 8) | s]));
        out.push((format!("sopc {op} src1"), vec![head | (s << 8) | other]));
    }
    for op in 0..256 {
        out.push((
            format!("vop1 {op} src0"),
            vec![0x7E00_0000 | (4 << 17) | (op << 9) | s],
        ));
        out.push((
            format!("vop1 {op} sdwa"),
            vec![
                0x7E00_0000 | (4 << 17) | (op << 9) | 249,
                s | (6 << 8) | (6 << 16) | (1 << 23),
            ],
        ));
    }
    for op in 0..62 {
        let head = (op << 25) | (4 << 17) | (1 << 9);
        out.push((format!("vop2 {op} src0"), vec![head | s]));
        out.push((format!("vop2 {op} src0 lit"), vec![head | s, 0x3F80_0000]));
        out.push((
            format!("vop2 {op} sdwa0"),
            vec![head | 249, s | (6 << 8) | (6 << 16) | (1 << 23) | (6 << 24)],
        ));
        out.push((
            format!("vop2 {op} sdwa1"),
            vec![
                (op << 25) | (4 << 17) | (s << 9) | 249,
                1 | (6 << 8) | (6 << 16) | (6 << 24) | (1 << 31),
            ],
        ));
    }
    for op in 0..256 {
        let head = 0x7C00_0000 | (op << 17) | (1 << 9);
        out.push((format!("vopc {op} src0"), vec![head | s]));
        out.push((
            format!("vopc {op} sdwa0"),
            vec![head | 249, s | (6 << 16) | (1 << 23) | (6 << 24)],
        ));
    }
    for op in 0..1024 {
        for (dst, sdst) in [(4u32, 0u32), (4, 106)] {
            let word0 = 0xD400_0000 | (op << 16) | (sdst << 8) | dst;
            for (position, third) in [(0, 258), (0, 106), (1, 258), (1, 106), (2, 0)] {
                let mut src = [257u32, 258, third];
                src[position] = s;
                out.push((
                    format!("vop3 {op} src{position}"),
                    vec![word0, src[0] | (src[1] << 9) | (src[2] << 18)],
                ));
            }
        }
    }
    for op in 0..128 {
        let word0 = 0xCC00_4000 | (op << 16) | 4;
        for (position, third) in [(0, 258), (1, 258), (2, 0)] {
            let mut src = [257u32, 258, third];
            src[position] = s;
            out.push((
                format!("vop3p {op} src{position}"),
                vec![word0, src[0] | (src[1] << 9) | (src[2] << 18) | (3 << 27)],
            ));
        }
    }
    for op in 0..128 {
        for offen in [0, 1u32 << 12] {
            out.push((
                format!("mubuf {op} soffset"),
                vec![0xE000_0000 | (op << 18) | offen, 1 | (4 << 8) | (s << 24)],
            ));
        }
    }
    for op in 0..16 {
        out.push((
            format!("mtbuf {op} soffset"),
            vec![
                0xE800_0000 | (op << 16) | (22 << 19),
                1 | (4 << 8) | (s << 24),
            ],
        ));
    }
    out
}

/// The instruction alone, and followed by a read of everything it can write.
fn programs(inst: &[u32]) -> [Vec<u32>; 2] {
    // Everything an instruction or the reader may take is defined, so that a
    // refusal is about the instruction and not about an undefined register.
    let setup = [
        0x7E02_0281, // v_mov_b32 v1, 1
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        0x7E10_0281, // v_mov_b32 v8, 1
        0xBE84_0381, // s_mov_b32 s4, 1
        0xBE85_0382, // s_mov_b32 s5, 2
        0x7D84_0301, // v_cmp_eq_u32 vcc, v1, v1
        0xBF06_0404, // s_cmp_eq_u32 s4, s4
    ];
    let mut bare = setup.to_vec();
    bare.extend_from_slice(inst);
    let mut read = bare.clone();
    bare.push(0xBF81_0000);
    read.extend([
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E0C_0206, // v_mov_b32 v6, s6
        0x020E_1080, // v_cndmask_b32 v7, 0, v8, vcc
        0x7E12_0204, // v_mov_b32 v9, s4
        0x7E14_0205, // v_mov_b32 v10, s5
        0x7E16_0281, // v_mov_b32 v11, 1
    ]);
    for (i, data) in [4u32, 5, 6, 7, 9, 10, 11].into_iter().enumerate() {
        read.extend([0xDC70_8000 | (4 * i as u32), (data << 8) | 3]);
    }
    read.push(0xBF81_0000);
    [bare, read]
}

fn emits(words: &[u32], wave64: bool, stage: StageConfig) -> Result<Vec<u32>, &'static str> {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let Ok(program) = crate::ir::build(&code, wave64, 256) else {
        return Err("undecodable");
    };
    match emit_stage(&program, &no_io(), RootMode::Legacy(4), stage) {
        Ok(module) => Ok(module.words),
        Err(ShaderError::Unsupported { what, .. }) => Err(what),
        Err(_) => Err("error"),
    }
}

/// Whether the decoded instruction names `source` as an operand. `s_getpc_b64`
/// and two-source VOP3 ops have positions they never read.
fn has_source(inst: &[u32], wave64: bool, source: u32) -> bool {
    let code: Vec<u8> = inst
        .iter()
        .chain(&[0xBF81_0000])
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let Ok(list) = crate::gfx10::decode(&code) else {
        return false;
    };
    format!("{:?}", list[0].fields(wave64)).contains(&format!("Const({source})"))
}

/// Every opcode with a scalar source position, with `vccz` or `execz` in it:
/// the emitter refuses the program, or nothing reads the result and the module
/// is the one without the instruction.
#[test]
fn every_opcode_refuses_a_flag_or_drops_it() {
    let stages = [
        StageConfig::Compute {
            local_size: [1, 1, 1],
            lds_bytes: 0,
        },
        StageConfig::Fragment,
    ];
    // One thread per combination: the sweep is the slowest test of the crate.
    std::thread::scope(|scope| {
        for stage in stages {
            for wave64 in [false, true] {
                for flag in [VCCZ, EXECZ] {
                    scope.spawn(move || sweep(stage, wave64, flag));
                }
            }
        }
    });
}

fn sweep(stage: StageConfig, wave64: bool, flag: u32) {
    let without = emits(&programs(&[])[0], wave64, stage).expect("bare program");
    // The same form with an ordinary source, to show how many refusals are
    // about the flag and not about the program around it.
    let control = forms(129);
    let (mut forms_read, mut emit_with_a_constant) = (0, 0);
    for (index, (label, inst)) in forms(flag).into_iter().enumerate() {
        if !has_source(&inst, wave64, flag) {
            continue;
        }
        forms_read += 1;
        emit_with_a_constant +=
            usize::from(emits(&programs(&control[index].1)[1], wave64, stage).is_ok());
        let [dead, read] = programs(&inst);
        if let Ok(module) = emits(&dead, wave64, stage) {
            assert_eq!(module, without, "{label} {flag}: lowered");
        }
        let got = emits(&read, wave64, stage);
        assert!(got.is_err(), "{label} {flag}: accepted with a reader");
    }
    println!(
        "flag {flag} wave{}: {forms_read} forms, {emit_with_a_constant} emit with a constant",
        32 << u8::from(wave64)
    );
    assert!(emit_with_a_constant > 0);
}

/// A carry-in read from `vccz` is not the carry the previous add left in VCC,
/// so the PC-relative planner must not fold it into a pointer's high dword.
#[test]
fn a_flag_carry_in_is_not_the_pointer_carry() {
    let emit = |carry: u32| {
        let vop3 = |op: u32, vdst: u32, s0: u32, s1: u32, s2: u32| {
            [
                0xD400_0000 | (op << 16) | (106 << 8) | vdst,
                s0 | (s1 << 9) | (s2 << 18),
            ]
        };
        let mut words = vec![
            0xBE84_1F00, // s_getpc_b64 s[4:5]
            0x8006_FF04, // s_add_u32 s6, s4, literal
            0,
            0x8207_8005, // s_addc_u32 s7, s5, 0
            0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        ];
        words.extend(vop3(0x30F, 2, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
        words.push(0x7E0C_0280); // v_mov_b32 v6, 0
        words.extend(vop3(0x128, 3, 7, 256 + 6, carry)); // v_add_co_ci_u32 v3, vcc, s7, v6
        words.extend([0xDC30_8000, 0x0A7D_0002]); // global_load_dword v10, v[2:3]
        words.push(0xBF81_0000);
        words[2] = (words.len() * 4 - 4) as u32;
        words.extend([1, 2, 3, 4]);
        let program = build(&words, false);
        let mut io = no_io();
        if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
            io.inputs.push((tid, crate::io::Input::ThreadIdInGroup(0)));
        }
        emit_compute(&program, &io, 2, [4, 1, 1]).map(|_| ())
    };
    assert_eq!(emit(106), Ok(()));
    let got = emit(VCCZ);
    assert!(got.is_err(), "vccz taken as the pointer's carry: {got:?}");
}

const VCCZ: u32 = 251;
const EXECZ: u32 = 252;
const S_MOV_B64: u32 = 0x04;
const S_NOT_B64: u32 = 0x08;
/// `v_mov_b32 v0, 1`.
const V_MOV: u32 = 0x7E00_0281;
/// `s_mov_b64 vcc, -1`.
const VCC_ALL: u32 = sop1(S_MOV_B64, 106, 193);
/// `s_mov_b64 exec, -1`.
const EXEC_ALL: u32 = sop1(S_MOV_B64, 126, 193);

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

/// The values the last scalar instruction of the program writes to `s4:s5`.
fn written_pair(program: &Program) -> (Value, Value) {
    let inst = program
        .blocks
        .iter()
        .flat_map(|block| &block.insts)
        .filter(|inst| inst.write(Reg::S(4)).is_some())
        .last()
        .expect("write to s4");
    (
        inst.write(Reg::S(4)).expect("s4"),
        inst.write(Reg::S(5)).expect("s5"),
    )
}

/// Whether `exec_known_nonzero` proves EXEC nonzero at the last instruction
/// before `s_endpgm`.
fn proven_nonzero(words: &[u32]) -> bool {
    let program = build(words, true);
    let size = [64, 1, 1];
    let const_u32 = crate::spirv::exec::collect_const_u32(&program, true);
    let wqm = crate::spirv::wqm::analyze_wqm_with(
        &program,
        Stage::Compute,
        false,
        Some(size),
        &HashSet::new(),
        &std::collections::HashMap::new(),
    )
    .expect("wqm");
    let unlaunched = crate::spirv::exec::unlaunched_mask_state(
        &program,
        &const_u32,
        false,
        Some(size),
        Stage::Compute,
    );
    let nonzero =
        crate::spirv::exec::exec_known_nonzero(&program, &wqm, false, &unlaunched, Stage::Compute);
    let last = program.blocks[0]
        .insts
        .iter()
        .position(|inst| inst.name() == "v_mov_b32")
        .expect("v_mov");
    nonzero.is_nonzero_at(0, last)
}

/// `execz` is zero exactly when EXEC is not, so `s_mov_b64 exec, execz`
/// empties a nonzero EXEC; `vccz` of a full VCC is zero and does the same.
#[test]
fn a_flag_does_not_prove_exec_nonzero() {
    let end = 0xBF81_0000;
    // The same programs with the mask itself do prove it.
    assert!(proven_nonzero(&[sop1(S_MOV_B64, 126, 126), V_MOV, end]));
    assert!(proven_nonzero(&[
        VCC_ALL,
        sop1(S_MOV_B64, 126, 106),
        V_MOV,
        end
    ]));
    assert!(!proven_nonzero(&[sop1(S_MOV_B64, 126, EXECZ), V_MOV, end]));
    assert!(!proven_nonzero(&[
        VCC_ALL,
        sop1(S_MOV_B64, 126, VCCZ),
        V_MOV,
        end
    ]));
}

/// A copy of a flag is not a copy of its mask.
#[test]
fn a_flag_copy_is_not_canonicalized_to_the_mask() {
    for flag in [VCCZ, EXECZ] {
        let program = build(&[VCC_ALL, sop1(S_MOV_B64, 4, flag), 0xBF81_0000], true);
        let canon = crate::spirv::exec::canonical_scalar_map(&program);
        let (lo, hi) = written_pair(&program);
        assert_eq!(canon.get(&lo), Some(&lo), "{flag} low");
        assert_eq!(canon.get(&hi), Some(&hi), "{flag} high");
    }
}

/// The complement of a flag has every bit above bit 0 set, including those of
/// unlaunched lanes, although the complement of a full mask has none.
#[test]
fn a_flag_does_not_take_the_mask_unlaunched_bits() {
    let zero_in_unlaunched = |write: u32, source: u32| {
        let program = build(&[write, sop1(S_NOT_B64, 4, source), 0xBF81_0000], true);
        let state = crate::spirv::exec::unlaunched_mask_state(
            &program,
            &crate::spirv::exec::collect_const_u32(&program, true),
            false,
            Some([4, 1, 1]),
            Stage::Compute,
        );
        let (lo, hi) = written_pair(&program);
        state.pair_values_unlaunched_zero(&program, lo, Some(hi))
    };
    assert!(zero_in_unlaunched(VCC_ALL, 106));
    assert!(!zero_in_unlaunched(VCC_ALL, VCCZ));
    assert!(zero_in_unlaunched(EXEC_ALL, 126));
    assert!(!zero_in_unlaunched(EXEC_ALL, EXECZ));
}

/// `s_not_b64 exec, exec` before a write and a restore after it fill the
/// inactive lanes; the complement of `execz` selects other lanes.
#[test]
fn a_flag_complement_is_not_a_fill_of_the_inactive_lanes() {
    let fills = |source: u32| {
        let program = build(
            &[
                sop1(S_MOV_B64, 4, 126),
                sop1(S_NOT_B64, 126, source),
                V_MOV,
                sop1(S_MOV_B64, 126, 4),
                0xBF81_0000,
            ],
            true,
        );
        let written = program.blocks[0].insts[2].write(Reg::V(0)).expect("v0");
        let state = crate::spirv::exec::unlaunched_mask_state_with_fills(
            &program,
            &crate::spirv::exec::collect_const_u32(&program, true),
            false,
            Some([4, 1, 1]),
            Stage::Compute,
            None,
            &HashSet::new(),
            &HashSet::new(),
            &std::collections::HashMap::new(),
            &HashSet::new(),
        );
        !state.set_inactive.pure_fill_exec_values.is_empty()
            || state.set_inactive.pure_fill_writes.contains_key(&written)
    };
    assert!(fills(126));
    assert!(!fills(EXECZ));
}

/// In wave64 a flag depends on both dwords of its mask.
#[test]
fn a_flag_carries_the_taint_of_either_half_of_its_mask() {
    // v_readlane_b32 vcc_lo or vcc_hi, v0, 0
    let readlane = |sdst: u32| [0xD760_0000 | sdst, 0x0001_0100];
    let new_exec_tainted = |tainted_half: Option<u32>| {
        let mut words = vec![VCC_ALL];
        words.extend(tainted_half.into_iter().flat_map(readlane));
        // s_or_saveexec_b64 s[4:5], vccz
        words.extend([sop1(0x25, 4, VCCZ), 0xBF81_0000]);
        let program = build(&words, true);
        let tainted = crate::spirv::exec::readlane_tainted_values(&program, |_| false);
        let save = program.blocks[0]
            .insts
            .iter()
            .find(|inst| inst.name() == "s_or_saveexec_b64")
            .expect("saveexec");
        tainted.contains(&save.write(Reg::S(126)).expect("exec"))
    };
    assert!(!new_exec_tainted(None));
    assert!(new_exec_tainted(Some(106)));
    assert!(new_exec_tainted(Some(107)));
}

/// A flag is 0 or 1 across the wave: bit 0 may be a helper lane's bit even
/// when the mask it tests holds no helper lane.
#[test]
fn a_flag_is_not_a_helper_free_mask() {
    let helper_off = |source: u32| {
        // v_cmp_eq_u32 vcc, v0, v0 ; s_mov_b64 s[4:5], source
        let program = build(
            &[0x7D84_0100, sop1(S_MOV_B64, 4, source), 0xBF81_0000],
            true,
        );
        let wqm = crate::spirv::wqm::analyze_wqm(&program, Stage::Fragment, false).expect("wqm");
        let classes = crate::spirv::helper_lane::FragmentExecClasses::new(&program, &wqm, false);
        let (lo, _) = written_pair(&program);
        classes.is_helper_off(lo)
    };
    for (mask, flag) in [(106, VCCZ), (126, EXECZ)] {
        assert!(helper_off(mask), "{mask}");
        assert!(!helper_off(flag), "{flag}");
    }
}

/// What the analyses claim about the values one instruction writes.
fn claims(words: &[u32], wave64: bool, stage: Stage) -> Vec<String> {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let Ok(program) = crate::ir::build(&code, wave64, 256) else {
        return Vec::new();
    };
    let size = (stage == Stage::Compute).then_some([if wave64 { 64 } else { 32 }, 1, 1]);
    let partial = (stage == Stage::Compute).then_some([4, 1, 1]);
    let const_u32 = crate::spirv::exec::collect_const_u32(&program, true);
    let Ok(wqm) = crate::spirv::wqm::analyze_wqm_with(
        &program,
        stage,
        false,
        size,
        &HashSet::new(),
        &std::collections::HashMap::new(),
    ) else {
        return Vec::new();
    };
    let unlaunched =
        crate::spirv::exec::unlaunched_mask_state(&program, &const_u32, false, partial, stage);
    let nonzero = crate::spirv::exec::exec_known_nonzero(&program, &wqm, false, &unlaunched, stage);
    let classes = (stage == Stage::Fragment)
        .then(|| crate::spirv::helper_lane::FragmentExecClasses::new(&program, &wqm, false));
    let canon = crate::spirv::exec::canonical_scalar_map(&program);
    let insts = &program.blocks[0].insts;
    // The instruction under test is the third; `v_mov_b32` follows it.
    let mut out = Vec::new();
    for &(reg, value) in &insts[2].writes {
        if wqm.all_active.contains(&value) {
            out.push(format!("{reg:?} all active"));
        }
        if unlaunched.pair_values_unlaunched_zero(&program, value, Some(value)) {
            out.push(format!("{reg:?} unlaunched zero"));
        }
        if classes.as_ref().is_some_and(|c| c.is_helper_off(value)) {
            out.push(format!("{reg:?} helper off"));
        }
        if canon.get(&value).is_some_and(|&root| {
            root != value
                && insts[..3]
                    .iter()
                    .flat_map(|inst| &inst.writes)
                    .any(|&(r, v)| v == root && (is_exec_reg(r) || is_vcc_reg(r)))
        }) {
            out.push(format!("{reg:?} copy of a mask"));
        }
    }
    if nonzero.is_nonzero_at(0, 3) {
        out.push("EXEC nonzero after".into());
    }
    out
}

/// No analysis may learn more from a flag than from a scalar it knows nothing
/// about (`s20`).
#[test]
fn a_flag_tells_the_analyses_no_more_than_an_unknown_scalar() {
    let mut extra = BTreeMap::<String, BTreeSet<String>>::new();
    let unknown = forms(20);
    for flag in [VCCZ, EXECZ] {
        for (index, (label, inst)) in forms(flag).iter().enumerate() {
            if !label.starts_with("sop") || inst.len() != 1 {
                continue;
            }
            for wave64 in [false, true] {
                for stage in [Stage::Compute, Stage::Fragment] {
                    let program = |inst: u32| [VCC_ALL, EXEC_ALL, inst, V_MOV, 0xBF81_0000];
                    let known = claims(&program(unknown[index].1[0]), wave64, stage);
                    for claim in claims(&program(inst[0]), wave64, stage) {
                        if !known.contains(&claim) {
                            extra
                                .entry(format!("{label} flag {flag}"))
                                .or_default()
                                .insert(format!("{stage:?} w{}: {claim}", 32 << u8::from(wave64)));
                        }
                    }
                }
            }
        }
    }
    assert!(extra.is_empty(), "{} forms: {extra:#?}", extra.len());
}
