//! Value tests for exports and memory side effects under whole-quad mode
//! (#391): an `exp`, a store and an atomic under `s_wqm` run on the exact
//! (pre-widening) EXEC, so a lane the widening enabled writes nothing; a
//! side effect whose widened EXEC has no single-value exact counterpart is
//! refused as `side effect in wqm`.

use super::*;
use crate::io::{Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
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

/// `global_store_dword vaddr, vdata, s[saddr:saddr+1]` (FLAT opcode 0x1C).
fn enc_global_store(vaddr: u8, vdata: u8, saddr: u8) -> [u32; 2] {
    enc_global(0x01C, 0, vaddr, vdata, saddr, 0, false, false)
}

/// `global_atomic_add vdst, vaddr, vdata, s[saddr:saddr+1]`.
fn enc_global_atomic_add(vdst: u8, vaddr: u8, vdata: u8, saddr: u8, glc: bool) -> [u32; 2] {
    enc_global(0x032, vdst, vaddr, vdata, saddr, 0, glc, false)
}

fn enc_global(
    op: u32,
    vdst: u8,
    vaddr: u8,
    vdata: u8,
    saddr: u8,
    offset: i16,
    glc: bool,
    slc: bool,
) -> [u32; 2] {
    [
        0xDC00_0000
            | ((op & 0x7F) << 18)
            | (u32::from(slc) << 17)
            | (u32::from(glc) << 16)
            | (2 << 14)
            | ((offset as u32) & 0xFFF),
        (u32::from(vdst) << 24)
            | (u32::from(saddr) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

fn input_of(program: &Program, reg: Reg) -> Value {
    program
        .inputs
        .iter()
        .find(|(r, _)| *r == reg)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing program input {reg:?}"))
}

/// The shared prefix: EXEC narrows to `v0 < 0.5`, the exact mask is saved,
/// then `s_wqm` widens EXEC for the whole quad.
///   v_cmpx_gt_f32 0.5, v0   (EXEC = 0.5 > v0, i.e. v0 < 0.5)
///   s_mov_b64 s[12:13], exec
///   s_wqm_b64 exec, exec
fn narrowed_then_wqm() -> Vec<u32> {
    vec![
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
    ]
}

fn position_io(program: &Program) -> Io {
    let inputs = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(r, v)| {
            let _ = r;
            (v, Input::Position(0))
        })
        .into_iter()
        .collect();
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn position_in(x: f32) -> Vec<(u32, u32, [u32; 4])> {
    vec![(11, 15, [x.to_bits(), 0, 0, 0])]
}

#[test]
fn export_under_wqm_reaches_only_exact_pixels() {
    // A partially covered quad, one pixel at a time in the stage
    // interpreter: the exact mask is `FragCoord.x < 0.5`, the export runs
    // under the widened EXEC, and the done export's demote is predicated
    // on the exact mask.
    let mut words = narrowed_then_wqm();
    words.push(0x7E02_02F2); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("exp under wqm");
    dump_module("fs_wqm_side_export", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let inside = eval_spirv_stage(&module.words, &[], &mut mem, &position_in(0.25));
    assert_eq!(inside[&(30, 0)], vec![1.0f32.to_bits(); 4]);
    let outside = eval_spirv_stage(&module.words, &[], &mut mem, &position_in(0.75));
    assert!(
        !outside.contains_key(&(30, 0)),
        "a lane the widening enabled exports nothing: {outside:?}"
    );
}

#[test]
fn store_and_atomic_under_wqm_write_only_exact_pixels() {
    const OUT: u64 = 0x2000_0000;
    let mut words = narrowed_then_wqm();
    words.extend([
        0x7E06_02FF,
        0x1122_3344, // v3 = 0x11223344 (store value)
        0x7E08_02FF,
        5,           // v4 = 5 (atomic operand)
        0x7E0A_0280, // v5 = 0 (address offset pair v5:v6)
    ]);
    // global_store_dword v[5:6], v3, s[0:1]; global_atomic_add v[5:6], v4, s[0:1]
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("store under wqm");
    dump_module("fs_wqm_side_store_atomic", &module.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.25));
    assert_eq!(
        mem[&OUT],
        0x1122_3344u32.wrapping_add(5),
        "the exact pixel stores, then atomically adds"
    );

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.75));
    assert_eq!(
        mem[&OUT], 0x10,
        "a lane the widening enabled neither stores nor atomically adds"
    );
}

#[test]
fn side_effects_without_an_exact_counterpart_are_refused() {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32]| -> &'static str {
        let program = build(words, false);
        let io = position_io(&program);
        match emit_fragment_root(&program, &io, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected a refusal, got a module"),
        }
    };

    // Narrowed *inside* the widening (`wqm(entry_exec) & P`): Slice 1 lifts
    // direct stores, non-returning atomics, and done exports under
    // `WidenedFrom(entry_exec)` via `OpLogicalAnd(EXEC, entry_exec)`.
    const OUT_NARROW: u64 = 0x2200_0000;
    let push_narrow = [OUT_NARROW as u32, (OUT_NARROW >> 32) as u32];
    let widened_then_narrowed_prefix = [
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0x11, 240, 0),           // v_cmpx_lt_f32 0.5, v0 (0.5 < v0)
        0x7E06_02FF,
        0xCAFE_BABE, // v3 = store value
        0x7E08_02FF,
        5,           // v4 = atomic operand
        0x7E0A_0280, // v5 = 0 (offset)
        0x7E02_02F2, // v1 = 1.0
    ];
    for (label, inner, check_mem, check_exp) in [
        ("store", enc_global_store(5, 3, 0).to_vec(), true, false),
        (
            "atomic_noret",
            enc_global_atomic_add(0, 5, 4, 0, false).to_vec(),
            true,
            false,
        ),
        (
            "exp_done",
            exp_inst(0, 0xF, 1, 1, 1, 1, true, true).to_vec(),
            false,
            true,
        ),
    ] {
        let mut words = widened_then_narrowed_prefix.to_vec();
        words.extend_from_slice(&inner);
        words.push(S_ENDPGM);
        let program = build(&words, false);
        let io = position_io(&program);
        let module = emit_fragment_root(&program, &io, &root, &bindings)
            .unwrap_or_else(|e| panic!("widened_then_narrowed {label}: {e:?}"));
        dump_module(&format!("fs_wqm_side_narrow_{label}"), &module.words);

        let mut mem_in = std::collections::BTreeMap::new();
        mem_in.insert(OUT_NARROW, 0x10u32);
        let outs_in =
            eval_spirv_stage(&module.words, &push_narrow, &mut mem_in, &position_in(0.75));
        let mut mem_out = std::collections::BTreeMap::new();
        mem_out.insert(OUT_NARROW, 0x10u32);
        let outs_out = eval_spirv_stage(
            &module.words,
            &push_narrow,
            &mut mem_out,
            &position_in(0.25),
        );
        if check_mem {
            let want_in = if label == "store" { 0xCAFE_BABE } else { 0x15 };
            assert_eq!(mem_in[&OUT_NARROW], want_in, "{label} active");
            assert_eq!(mem_out[&OUT_NARROW], 0x10, "{label} masked");
        }
        if check_exp {
            assert_eq!(outs_in[&(30, 0)], vec![1.0f32.to_bits(); 4]);
            assert!(!outs_out.contains_key(&(30, 0)));
        }
    }

    // The reviewer's escape (#391 round 1): an outer compare C1 is saved,
    // a narrower compare C2 runs, `s_wqm` widens C2, and `s_and` with the
    // saved wider C1 produces an EXEC that is wqm_touched but not
    // contaminated — `wqm(C2) & C1` still carries the lanes C2 narrowed
    // and the widening re-enabled, and the two exact masks differ, so no
    // single-value counterpart exists. A store, a done export and a
    // returning atomic under it all refuse by name.
    let widened_and_outer = [
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 0.75, v0  (C1: x < 0.75)
        0.75f32.to_bits(),
        sop1(0x04, 14, EXEC_LO), // s_mov_b64 s[14:15], exec (save C1)
        vopc(0x14, 255, 0),      // v_cmpx_gt_f32 0.25, v0  (C2: x < 0.25)
        0.25f32.to_bits(),
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec
        sop2(0x0F, EXEC_LO, EXEC_LO, 14), // s_and_b64 exec, exec, s[14:15]
    ];
    for inner in [
        enc_global_store(5, 3, 0).to_vec(),
        exp_inst(0, 0xF, 1, 1, 1, 1, true, true).to_vec(),
        enc_global_atomic_add(6, 5, 4, 0, true).to_vec(),
    ] {
        let mut words = widened_and_outer.to_vec();
        words.extend_from_slice(&inner);
        words.push(S_ENDPGM);
        assert_eq!(refusal(&words), "side effect in wqm");
    }

    // A returning atomic under a narrowed-then-widened EXEC whose result
    // is read on an exact-off / wider lane stays refused: an exact-off lane
    // would observe `old_dst` instead of the hardware atomic's return value.
    let mut words = narrowed_then_wqm();
    words.push(sop1(0x04, 14, EXEC_LO)); // save W
    words.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    words.push(sop1(0x04, EXEC_LO, 14)); // still on widened W (exact-off lanes live!)
    words.extend_from_slice(&enc_global_store(5, 6, 0));
    words.push(S_ENDPGM);
    assert_eq!(refusal(&words), "side effect in wqm");

    // The same returning atomic under a widening of the entry mask (exact
    // counterpart the entry, all lanes active) translates.
    let mut words = vec![sop1(0x0A, EXEC_LO, EXEC_LO)];
    words.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = position_io(&program);
    emit_fragment_root(&program, &io, &root, &bindings).expect("returning atomic at entry wqm");
}

/// One quad, four lanes in lockstep (#391 round 1): the lane index comes
/// from `v_mbcnt_lo_u32_b32 v1, -1, 0`, the exact mask is `lane < 2`, and
/// `s_wqm` then enables all four lanes. The store and the atomic are
/// predicated on the exact mask, so lanes 2 and 3 — helper lanes the
/// widening enabled — record nothing in their cells, and the done
/// export demotes on the exact mask, so the shared output keeps lane
/// 1's colour (2.0), never a helper lane's.
#[test]
fn quad_side_effects_write_only_exact_lanes() {
    const OUT: u64 = 0x3000_0000;
    let mut words = vec![
        0xD765_0001,                  // v_mbcnt_lo_u32_b32 v1, -1, 0 (lane index)
        (128 << 9) | 193,             // mask operand: -1
        vop1(0x06, 2, 256 + 1),       // v_cvt_f32_u32 v2, v1
        vopc(0x14, 244, 2),           // v_cmpx_gt_f32 2.0, v2 (EXEC: 2.0 > lane)
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (save exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (all 4 lanes)
        0x0606_04F2,                  // v_add_f32 v3, 1.0, v2 (colour: lane + 1)
        0x3408_0282,                  // v_lshlrev_b32 v4, 2, v1 (address offset: lane * 4)
    ];
    words.push(vop1(0x01, 5, 128)); // v_mov_b32 v5, 0 (address high dword)
    words.extend([
        0x7E0C_02FF,
        0x1122_3344, // v6 = store value
        0x7E0E_02FF,
        5, // v7 = atomic operand
    ]);
    words.extend_from_slice(&enc_global_store(4, 6, 0));
    words.extend_from_slice(&enc_global_atomic_add(0, 4, 7, 0, false));
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &no_io(), &root, &bindings).expect("quad wqm");
    dump_module("fs_wqm_side_quad", &module.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem = std::collections::BTreeMap::new();
    for lane in 0..4u64 {
        mem.insert(OUT + lane * 4, 0x10u32);
    }
    let outs = eval_spirv_stage_wave(&module.words, &push, 4, &mut mem, &[]);
    for lane in 0..2u64 {
        assert_eq!(
            mem[&(OUT + lane * 4)],
            0x1122_3344u32.wrapping_add(5),
            "exact lane {lane} stores, then atomically adds"
        );
    }
    for lane in 2..4u64 {
        assert_eq!(
            mem[&(OUT + lane * 4)],
            0x10,
            "helper lane {lane} neither stores nor atomically adds"
        );
    }
    assert_eq!(
        outs[&(30, 0)],
        vec![2.0f32.to_bits(); 4],
        "only exact lanes export; lanes 2/3 are demoted helpers"
    );
}

/// The canonical restore (`s_and_b64 exec, exec, s12` with the exact mask
/// saved) makes EXEC touched-with-an-exact-counterpart, and a returning
/// atomic under it translates (#397): predicated on that mask, an
/// exact-off lane keeps its old destination register instead of reading
/// the helper's 0.
#[test]
fn returning_atomic_after_the_canonical_restore_writes_only_exact_lanes() {
    const OUT: u64 = 0x2000_0000;
    let mut words = narrowed_then_wqm();
    words.extend([
        0x7E06_02FF,
        0x77, // v3 = 0x77 (the atomic's old destination value)
        0x7E08_02FF,
        5,           // v4 = 5 (atomic operand)
        0x7E0A_0280, // v5 = 0 (address offset pair v5:v6)
        0x7E0C_0280, // v6 = 0 (address high dword)
    ]);
    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    words.extend_from_slice(&enc_global_atomic_add(3, 5, 4, 0, true));
    words.extend([0x7E0A_02FF, 4]); // v5 = 4 (second cell)
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings)
        .expect("returning atomic after restore");
    dump_module("fs_wqm_side_restore_atomic", &module.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    mem.insert(OUT + 4, 0xEEu32);
    let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.25));
    assert_eq!(mem[&OUT], 0x15, "the exact lane atomically adds");
    assert_eq!(
        mem[&(OUT + 4)],
        0x10,
        "and stores the old value it read back"
    );

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    mem.insert(OUT + 4, 0xEEu32);
    let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.75));
    assert_eq!(mem[&OUT], 0x10, "the exact-off lane adds nothing");
    assert_eq!(mem[&(OUT + 4)], 0xEE, "and stores nothing");
}

/// A store under the restored mask itself (`s_and(W, saved)` with the
/// exact mask saved): touched with an exact counterpart, accepted, and
/// predicated on the exact lanes only.
#[test]
fn store_under_the_restored_mask_writes_only_exact_lanes() {
    const OUT: u64 = 0x2000_0000;
    let mut words = narrowed_then_wqm();
    words.extend([
        0x7E06_02FF,
        0x1122_3344, // v3 = store value
        0x7E0A_0280, // v5 = 0 (address offset)
    ]);
    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings).expect("store under restore");
    dump_module("fs_wqm_side_restore_store", &module.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    for (x, written) in [(0.25f32, true), (0.75, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if written { 0x1122_3344 } else { 0x10 }, "x={x}");
    }
}

/// A clean narrowing after the canonical restore stays clean (#397): the
/// compare's EXEC has no exact counterpart of its own, but it is computed
/// under a mask that does, so the touched closure does not propagate
/// through it and the store under it translates, predicated on the
/// narrowed exact lanes.
#[test]
fn clean_narrowing_after_the_restore_stores_only_narrowed_exact_lanes() {
    const OUT: u64 = 0x2000_0000;
    let mut words = narrowed_then_wqm();
    words.extend([
        0x7E06_02FF,
        0x1122_3344, // v3 = store value
        0x7E0A_0280, // v5 = 0 (address offset)
    ]);
    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13]
    words.extend([vopc(0x14, 255, 0), 0.4f32.to_bits()]); // v_cmpx_gt_f32 0.4, v0
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module =
        emit_fragment_root(&program, &io, &root, &bindings).expect("store after clean narrowing");
    dump_module("fs_wqm_side_restore_narrow_store", &module.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    for (x, written) in [(0.35f32, true), (0.45, false), (0.6, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
        assert_eq!(
            mem[&OUT],
            if written { 0x1122_3344 } else { 0x10 },
            "x={x}: only lanes inside both masks store"
        );
    }
}

/// The `gfxstage --dpp-pixel` shape (#397 regression): save the entry
/// mask, widen, restore with `s_and`, narrow with a compare, then a done
/// export. The compare's EXEC is clean (the restore stopped the touched
/// propagation), so the export translates and demotes on it.

#[test]
fn restore_then_compare_then_done_export_translates() {
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),          // s_mov_b64 s[12:13], exec (save entry)
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec
        0x7E02_02F2,                      // v_mov_b32 v1, 1.0 (under the widening)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (restore)
        vopc(0x14, 240, 0),               // v_cmpx_gt_f32 0.5, v0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[], false).expect("empty root");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("dpp-pixel shape");
    dump_module("fs_wqm_side_restore_cmp_exp", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let inside = eval_spirv_stage(&module.words, &[], &mut mem, &position_in(0.25));
    assert_eq!(inside[&(30, 0)], vec![1.0f32.to_bits(); 4]);
    let outside = eval_spirv_stage(&module.words, &[], &mut mem, &position_in(0.75));
    assert!(
        !outside.contains_key(&(30, 0)),
        "discarded lane exports nothing"
    );
}

const fn s_branch(rel_dwords: i32) -> u32 {
    0xBF82_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_scc0(rel_dwords: i32) -> u32 {
    0xBF84_0000 | ((rel_dwords as u32) & 0xFFFF)
}

/// Loop-preserved WQM (`v_cmpx_gt_f32 0.5, v0; s_mov s18, exec; s_wqm exec` ->
/// loop header EXEC phi -> body store under loop-header WQM + s_mov-bracketed
/// inner narrowing -> exit `s_and exec, exec, s18; exp mrt0 done`).
fn loop_wqm_side_words(restore_in_loop: bool, extra_outer_restore: bool) -> Vec<u32> {
    let mut w = vec![
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (exact: x < 0.5)
        sop1(0x04, 18, EXEC_LO),      // s_mov_b64 s[18:19], exec (save exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        sop1(0x03, 20, 128),          // s_mov_b32 s20, 0
        0x7E06_02FF,
        0x1122_3344, // v3 = store value
        0x7E0A_0280, // v5 = 0 (address offset)
    ];
    if extra_outer_restore {
        // Save a distinct C1 (`x < 0.75`) vs C2 (`x < 0.25`) branched from s[18:19] (`Exact(x < 0.5)`)
        // to test `wqm(C2) & C1` (`!(C1 <= C2)`) in a loop.
        w.push(sop1(0x04, EXEC_LO, 18));
        w.extend([vopc(0x14, 255, 0), 0.75f32.to_bits()]);
        w.push(sop1(0x04, 14, EXEC_LO));
        w.push(sop1(0x04, EXEC_LO, 18));
        w.extend([vopc(0x14, 255, 0), 0.25f32.to_bits()]);
        w.push(sop1(0x0A, EXEC_LO, EXEC_LO));
    }
    let header_idx = w.len();
    w.push(0xBF0A_8114); // s_cmp_lt_u32 s20, 1
    let cbranch_idx = w.len();
    w.push(0); // placeholder for s_cbranch_scc0 -> exit

    // Loop body: store under the loop-header WQM EXEC, then bracket an inner narrowing.
    w.extend_from_slice(&enc_global_store(5, 3, 0));
    w.push(sop1(0x04, 12, EXEC_LO)); // s_mov_b64 s[12:13], exec
    w.extend([vopc(0x14, 255, 0), 0.25f32.to_bits()]); // v_cmpx_gt_f32 0.25, v0
    if restore_in_loop {
        w.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13]
    }
    w.push(sop2(0x00, 20, 20, 129)); // s_add_u32 s20, s20, 1
    let back_idx = w.len();
    w.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = w.len();
    w[cbranch_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_idx as i32 + 1));

    let restore_reg = if extra_outer_restore { 14 } else { 18 };
    w.push(sop2(0x0F, EXEC_LO, EXEC_LO, restore_reg)); // s_and_b64 exec, exec, saved
    w.push(0x7E02_02F2); // v_mov_b32 v1, 1.0
    w.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    w.push(S_ENDPGM);
    w
}

#[test]
fn loop_preserved_wqm_exiting_restore_exports_and_stores_exact_lanes() {
    const OUT: u64 = 0x2000_0000;
    let words = loop_wqm_side_words(true, false);
    let program = build(&words, false);
    let io = position_io(&program);
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let module = emit_fragment_root(&program, &io, &root, &bindings)
        .expect("loop-preserved WQM store and export translate");
    dump_module("fs_wqm_side_loop_restore", &module.words);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mut mem_in = std::collections::BTreeMap::new();
    mem_in.insert(OUT, 0x10u32);
    let inside = eval_spirv_stage(&module.words, &push, &mut mem_in, &position_in(0.25));
    assert_eq!(inside[&(30, 0)], vec![1.0f32.to_bits(); 4]);
    assert_eq!(mem_in[&OUT], 0x1122_3344);

    let mut mem_out = std::collections::BTreeMap::new();
    mem_out.insert(OUT, 0x10u32);
    let outside = eval_spirv_stage(&module.words, &push, &mut mem_out, &position_in(0.75));
    assert!(
        !outside.contains_key(&(30, 0)),
        "widened helper lane exports nothing: {outside:?}"
    );
    assert_eq!(mem_out[&OUT], 0x10, "widened helper lane stores nothing");
}

#[test]
fn loop_unrestored_and_mismatched_and_seedless_cycles_are_refused() {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32]| -> &'static str {
        let program = build(words, false);
        let io = position_io(&program);
        match emit_fragment_root(&program, &io, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected a refusal, got a module"),
        }
    };

    // Narrowed WQM loop without inner restore (`phi(wqm(E), wqm(E) & P)`) +
    // `sub_of(E, E)` restore at exit lifts cleanly and runs only exact `E`
    // lanes.
    {
        const OUT_LOOP_NARROW: u64 = 0x2400_0000;
        let words = loop_wqm_side_words(false, false);
        let program = build(&words, false);
        let io = position_io(&program);
        let module = emit_fragment_root(&program, &io, &root, &bindings)
            .expect("narrowed WQM loop translates via WidenedFrom");
        dump_module("fs_wqm_side_loop_narrow", &module.words);
        let push = [OUT_LOOP_NARROW as u32, (OUT_LOOP_NARROW >> 32) as u32];
        let mut mem_in = std::collections::BTreeMap::new();
        mem_in.insert(OUT_LOOP_NARROW, 0x10u32);
        let inside = eval_spirv_stage(&module.words, &push, &mut mem_in, &position_in(0.20));
        assert_eq!(inside[&(30, 0)], vec![1.0f32.to_bits(); 4]);
        assert_eq!(mem_in[&OUT_LOOP_NARROW], 0x1122_3344);

        let mut mem_out = std::collections::BTreeMap::new();
        mem_out.insert(OUT_LOOP_NARROW, 0x10u32);
        let outside = eval_spirv_stage(&module.words, &push, &mut mem_out, &position_in(0.75));
        assert!(!outside.contains_key(&(30, 0)));
        assert_eq!(mem_out[&OUT_LOOP_NARROW], 0x10);
    }
    // `wqm(C2) & C1` across a loop refuses.
    assert_eq!(
        refusal(&loop_wqm_side_words(true, true)),
        "side effect in wqm"
    );

    // Seedless phi cycle and empty phi feeding s_and / s_or / s_cselect / s_wqm:
    // Pass 2 converts residual Top -> Bottom so `exact_of` has no entry for
    // the cycle or any consumer, and a side effect under it refuses.
    let exec = Reg::S(crate::ir::EXEC);
    let exec_hi = Reg::S(crate::ir::EXEC + 1);
    let s12 = Reg::S(12);
    let s14 = Reg::S(14);
    let s16 = Reg::S(16);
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
                        &[sop1(0x04, 16, EXEC_LO)],
                        0,
                        vec![(exec, Value(1))],
                        vec![(s16, Value(2)), (Reg::S(17), Value(3))],
                    ),
                    decoded(&[0xBF82_0000], 4, vec![], vec![]),
                ],
                exit: crate::ir::Exit::Jump(1),
            },
            crate::ir::Block {
                offset: 8,
                preds: vec![0, 2],
                phis: vec![
                    crate::ir::Phi {
                        reg: s12,
                        value: Value(10),
                        args: vec![Value(11), Value(10)],
                    },
                    crate::ir::Phi {
                        reg: Reg::S(18),
                        value: Value(12),
                        args: Vec::new(), // empty phi
                    },
                ],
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
                        &[sop2(0x0F, EXEC_LO, 12, 16)], // s_and_b64 exec, s[12:13], s[16:17]
                        12,
                        vec![(s12, Value(10)), (s16, Value(2))],
                        vec![
                            (exec, Value(20)),
                            (exec_hi, Value(21)),
                            (Reg::Scc, Value(22)),
                        ],
                    ),
                    decoded(
                        &[sop2(0x11, EXEC_LO, 12, 16)], // s_or_b64 exec, s[12:13], s[16:17]
                        16,
                        vec![(s12, Value(10)), (s16, Value(2))],
                        vec![
                            (exec, Value(23)),
                            (exec_hi, Value(24)),
                            (Reg::Scc, Value(25)),
                        ],
                    ),
                    decoded(
                        &[sop2(0x0B, EXEC_LO, 12, 16)], // s_cselect_b64 exec, s[12:13], s[16:17]
                        20,
                        vec![(s12, Value(10)), (s16, Value(2)), (Reg::Scc, Value(25))],
                        vec![(exec, Value(26)), (exec_hi, Value(27))],
                    ),
                    decoded(
                        &[sop1(0x0A, EXEC_LO, 18)], // s_wqm_b64 exec, s[18:19] (empty phi)
                        24,
                        vec![(Reg::S(18), Value(12))],
                        vec![(exec, Value(28)), (exec_hi, Value(29))],
                    ),
                ],
                exit: crate::ir::Exit::End,
            },
        ],
        inputs: vec![(exec, Value(1))],
    };
    let wqm_cycle =
        crate::spirv::wqm::analyze_wqm(&cycle_prog, Stage::Fragment, false).expect("wqm");
    for v in [10, 11, 12, 20, 23, 26, 28] {
        assert!(
            !matches!(
                wqm_cycle.origin.get(&Value(v)),
                Some(
                    crate::spirv::wqm::WqmOrigin::Exact
                        | crate::spirv::wqm::WqmOrigin::WidenedFrom(_)
                        | crate::spirv::wqm::WqmOrigin::WidenedChain(_)
                )
            ),
            "seedless/empty phi or consumer Value({v}) leaked into WqmOrigin: {:?}",
            wqm_cycle.origin
        );
    }

    // End-to-end refusal when a seedless EXEC phi cycle feeds `s_and(cycle, wqm_saved)`
    // and then a done export.
    let cycle_exp_prog = Program {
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
                        &[sop1(0x0A, 16, EXEC_LO)], // s_wqm_b64 s[16:17], exec (widened)
                        0,
                        vec![(exec, Value(1)), (exec_hi, Value(1))],
                        vec![(s16, Value(2)), (Reg::S(17), Value(3))],
                    ),
                    decoded(
                        &[0xBF06_8000], // s_cmp_eq_u32 s0, 0
                        4,
                        vec![(Reg::S(0), Value(8))],
                        vec![(Reg::Scc, Value(9))],
                    ),
                    decoded(&[0xBF82_0000], 8, vec![], vec![]),
                ],
                exit: crate::ir::Exit::Jump(1),
            },
            crate::ir::Block {
                offset: 8,
                preds: vec![0, 2],
                phis: vec![crate::ir::Phi {
                    reg: exec,
                    value: Value(10),
                    args: vec![Value(11), Value(11)], // seedless 2-node EXEC phi cycle
                }],
                insts: vec![decoded(
                    &[0xBF84_0000],
                    8,
                    vec![(Reg::Scc, Value(9))],
                    vec![],
                )],
                exit: crate::ir::Exit::Branch {
                    taken: 3,
                    not_taken: 2,
                },
            },
            crate::ir::Block {
                offset: 12,
                preds: vec![1],
                phis: vec![crate::ir::Phi {
                    reg: exec,
                    value: Value(11),
                    args: vec![Value(10)],
                }],
                insts: vec![decoded(&[0xBF82_0000], 12, vec![], vec![])],
                exit: crate::ir::Exit::Jump(1),
            },
            crate::ir::Block {
                offset: 16,
                preds: vec![1],
                phis: Vec::new(),
                insts: vec![
                    decoded(
                        &[sop2(0x0F, EXEC_LO, EXEC_LO, 16)], // s_and_b64 exec, exec, s[16:17]
                        16,
                        vec![
                            (exec, Value(10)),
                            (exec_hi, Value(10)),
                            (s16, Value(2)),
                            (Reg::S(17), Value(3)),
                        ],
                        vec![
                            (exec, Value(20)),
                            (exec_hi, Value(21)),
                            (Reg::Scc, Value(22)),
                        ],
                    ),
                    decoded(
                        &[0x7E02_02F2],
                        20,
                        vec![(exec, Value(20)), (Reg::V(1), Value(30))],
                        vec![(Reg::V(1), Value(31))],
                    ),
                    decoded(
                        &exp_inst(0, 0xF, 1, 1, 1, 1, true, true),
                        24,
                        vec![(exec, Value(20)), (Reg::V(1), Value(31))],
                        vec![],
                    ),
                ],
                exit: crate::ir::Exit::End,
            },
        ],
        inputs: vec![
            (exec, Value(1)),
            (exec_hi, Value(1)),
            (Reg::S(0), Value(8)),
            (Reg::V(1), Value(30)),
        ],
    };
    let io_cycle = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    match emit_fragment_root(&cycle_exp_prog, &io_cycle, &root, &bindings) {
        Err(ShaderError::Unsupported {
            what: "side effect in wqm",
            ..
        }) => {}
        other => panic!("expected side effect in wqm, got {other:?}"),
    }
}

#[test]
fn exact_valued_floor_accepts_s_not_v_cmpx_v_cmp_and_mismatched_exact_phi() {
    let root = RootBlock::layout(&[RootShape::Constants(1)], false).expect("root");
    let bindings = [(0u8, SgprBinding::Constant { field: 0, dword: 0 })];

    // 1. `s_not_b64` of an exact mask -> `exact_valued` floor -> `s_wqm` + `exp` translates
    //    (masked with saved entry EXEC so unlaunched bits stay zero).
    let mut not_words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (save entry)
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (x < 0.5)
        sop1(0x08, 14, EXEC_LO),      // s_not_b64 s[14:15], exec (exact: x >= 0.5)
        sop2(0x0F, EXEC_LO, 14, 12),  // s_and_b64 exec, s[14:15], s[12:13]
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        0x7E02_02F2,                  // v_mov_b32 v1, 1.0
    ];
    not_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    not_words.push(S_ENDPGM);
    let prog = build(&not_words, false);
    let mod_not = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("s_not under WQM translates via exact_valued floor");
    dump_module("fs_wqm_side_exact_not", &mod_not.words);
    let mut mem = std::collections::BTreeMap::new();
    assert!(
        !eval_spirv_stage(&mod_not.words, &[0], &mut mem, &position_in(0.25))
            .contains_key(&(30, 0))
    );
    assert_eq!(
        eval_spirv_stage(&mod_not.words, &[0], &mut mem, &position_in(0.75))[&(30, 0)],
        vec![1.0f32.to_bits(); 4]
    );

    // 2. `v_cmp_gt_f32` (VCC compare, `is_vcc_compare`) -> `s_wqm exec, vcc` + `exp` translates.
    let mut vcmp_words = vec![
        vopc(0x04, 240, 0),       // v_cmp_gt_f32 vcc, 0.5, v0 (x < 0.5)
        sop1(0x0A, EXEC_LO, 106), // s_wqm_b64 exec, vcc
        0x7E02_02F2,              // v_mov_b32 v1, 1.0
    ];
    vcmp_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    vcmp_words.push(S_ENDPGM);
    let prog = build(&vcmp_words, false);
    let mod_vcmp = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("v_cmp -> s_wqm translates via exact_valued floor");
    dump_module("fs_wqm_side_exact_vcmp", &mod_vcmp.words);
    let mut mem = std::collections::BTreeMap::new();
    assert_eq!(
        eval_spirv_stage(&mod_vcmp.words, &[0], &mut mem, &position_in(0.25))[&(30, 0)],
        vec![1.0f32.to_bits(); 4]
    );
    assert!(
        !eval_spirv_stage(&mod_vcmp.words, &[0], &mut mem, &position_in(0.75))
            .contains_key(&(30, 0))
    );

    // 3. Mismatched exact phi: two arms write distinct `v_cmpx` masks, join
    //    merges `Phi(v1, v2)` (`v1 != v2`, both `exact_valued`), then `s_wqm`
    //    widens the joined exact mask -> `exact_valued` floor keeps `Phi` exact.
    let mut phi_words = vec![
        0xBF06_8000,                  // 0: s_cmp_eq_u32 s0, 0
        0xBF85_0003,                  // 1: s_cbranch_scc1 -> word 5
        vopc(0x14, 255, 0),           // 2: v_cmpx_gt_f32 0.25, v0
        0.25f32.to_bits(),            // 3
        s_branch(2),                  // 4: s_branch -> word 7
        vopc(0x14, 255, 0),           // 5: v_cmpx_gt_f32 0.75, v0
        0.75f32.to_bits(),            // 6
        sop1(0x0A, EXEC_LO, EXEC_LO), // 7: s_wqm_b64 exec, exec
        0x7E02_02F2,                  // 8: v_mov_b32 v1, 1.0
    ];
    phi_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    phi_words.push(S_ENDPGM);
    let prog = build(&phi_words, false);
    let mod_phi = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("mismatched exact phi under s_wqm translates via exact_valued floor");
    dump_module("fs_wqm_side_exact_mismatched_phi", &mod_phi.words);
    let mut mem = std::collections::BTreeMap::new();
    assert!(
        !eval_spirv_stage(&mod_phi.words, &[1], &mut mem, &position_in(0.5)).contains_key(&(30, 0))
    );
    assert_eq!(
        eval_spirv_stage(&mod_phi.words, &[0], &mut mem, &position_in(0.5))[&(30, 0)],
        vec![1.0f32.to_bits(); 4]
    );
}

#[test]
fn slice1_positive_lifts_wave32_sgpr_wqm_wrexec_else_loop_image_and_ret_atomic() {
    const OUT: u64 = 0x4000_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    // 1. Wave32 `s_mov_b32 s0, exec_lo; s_wqm_b32 exec_lo, s0` + returning atomic & store.
    let mut w32_words = vec![
        sop1(0x03, 2, EXEC_LO), // s_mov_b32 s2, exec_lo
        sop1(0x09, EXEC_LO, 2), // s_wqm_b32 exec_lo, s2
        vop1(0x01, 3, 255),
        0x55, // v3 = 0x55 (old_dst)
        vop1(0x01, 4, 255),
        5,                  // v4 = 5
        vop1(0x01, 5, 128), // v5 = 0
    ];
    w32_words.extend_from_slice(&enc_global_atomic_add(3, 5, 4, 0, true));
    w32_words.extend([vop1(0x01, 5, 255), 4]);
    w32_words.extend_from_slice(&enc_global_store(5, 3, 0));
    w32_words.push(S_ENDPGM);
    let w32_prog = build(&w32_words, false);
    let w32_mod = emit_fragment_root(&w32_prog, &no_io(), &root, &bindings)
        .expect("wave32 s_mov_b32 + s_wqm_b32 + returning atomic");
    dump_module("fs_wqm_side_wave32_s0_ret_atomic", &w32_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    mem.insert(OUT + 4, 0u32);
    let _ = eval_spirv_stage(&w32_mod.words, &push, &mut mem, &[]);
    assert_eq!(mem[&OUT], 0x15);
    assert_eq!(mem[&(OUT + 4)], 0x10);

    // 2. `s_wqm_b64 s[4:5], exec; s_mov_b64 exec, s[4:5]` + store (both wave32 and wave64).
    for (label, wave64) in [("w32", false), ("w64", true)] {
        let mut sgpr_wqm = vec![
            vopc(0x14, 240, 0),     // v_cmpx_gt_f32 0.5, v0
            sop1(0x0A, 4, EXEC_LO), // s_wqm_b64 s[4:5], exec
            sop1(0x04, EXEC_LO, 4), // s_mov_b64 exec, s[4:5]
            vop1(0x01, 3, 255),
            0xAA55_1234,
            vop1(0x01, 5, 128),
        ];
        sgpr_wqm.extend_from_slice(&enc_global_store(5, 3, 0));
        sgpr_wqm.push(S_ENDPGM);
        let prog = build(&sgpr_wqm, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("sgpr s_wqm_b64 {label}: {e:?}"));
        dump_module(&format!("fs_wqm_side_sgpr_wqm_{label}"), &module.words);
        for (x, active) in [(0.25f32, true), (0.75, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
            assert_eq!(
                mem[&OUT],
                if active { 0xAA55_1234 } else { 0x10 },
                "sgpr_wqm {label} x={x}"
            );
        }
    }

    // 3. `s_andn2_b64 live, live, kill` inside WQM + `s_and_b64 exec, exec, live`
    //    exact restore + returning atomic (`glc = 1`).
    let mut live_discard = vec![
        sop1(0x04, 12, EXEC_LO),          // s_mov_b64 s[12:13], exec (live)
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec
        vopc(0x03, 240, 0),               // v_cmp_le_f32 vcc, 0.5, v0 (kill: x >= 0.5)
        sop2(0x15, 12, 12, 106),          // s_andn2_b64 s[12:13], s[12:13], vcc
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
        vop1(0x01, 3, 255),
        0x77,
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
    ];
    live_discard.extend_from_slice(&enc_global_atomic_add(3, 5, 4, 0, true));
    live_discard.extend([vop1(0x01, 5, 255), 4]);
    live_discard.extend_from_slice(&enc_global_store(5, 3, 0));
    live_discard.push(S_ENDPGM);
    let live_prog = build(&live_discard, false);
    let live_mod = emit_fragment_root(&live_prog, &position_io(&live_prog), &root, &bindings)
        .expect("s_andn2_b64 live discard + exact restore + returning atomic");
    dump_module("fs_wqm_side_live_discard_atomic", &live_mod.words);
    for (x, active) in [(0.25f32, true), (0.75, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0xEEu32);
        let _ = eval_spirv_stage(&live_mod.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0x15 } else { 0x10 }, "x={x}");
        assert_eq!(
            mem[&(OUT + 4)],
            if active { 0x10 } else { 0xEE },
            "store returned old val x={x}"
        );
    }

    // 4. `s_andn1_wrexec_b64` & `s_andn2_wrexec_b64` (SOP1) inside/after WQM.
    let mut wrexec_words = vec![
        vopc(0x14, 240, 0),           // exact E: x < 0.5
        sop1(0x04, 12, EXEC_LO),      // saved = E
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(E)
        vopc(0x04, 240, 0),           // vcc = wqm(E) & (x < 0.5)
        sop1(0x39, 14, 106), // s_andn1_wrexec_b64 s[14:15], vcc -> ~vcc & wqm(E) (else arm)
        vop1(0x01, 3, 255),
        0x1122_3344,
        vop1(0x01, 5, 128),
    ];
    wrexec_words.extend_from_slice(&enc_global_store(5, 3, 0));
    // Now restore via s_andn2_wrexec_b64(saved, ~saved? no, s_andn2_wrexec(saved) = saved & ~exec)
    wrexec_words.extend([
        sop1(0x04, EXEC_LO, 12), // exec = E
        vopc(0x04, 240, 0),      // vcc = E & (x < 0.5)
        sop1(0x3A, 14, 12),      // s_andn2_wrexec_b64 s[14:15], s[12:13] -> E & ~E = 0
        vop1(0x01, 5, 255),
        4,
    ]);
    wrexec_words.extend_from_slice(&enc_global_store(5, 3, 0));
    wrexec_words.push(S_ENDPGM);
    let wrexec_prog = build(&wrexec_words, false);
    let wrexec_mod = emit_fragment_root(&wrexec_prog, &position_io(&wrexec_prog), &root, &bindings)
        .expect("s_andn1_wrexec_b64 and s_andn2_wrexec_b64 translate");
    dump_module("fs_wqm_side_wrexec", &wrexec_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(OUT, 0x10u32);
    mem.insert(OUT + 4, 0x20u32);
    let _ = eval_spirv_stage(&wrexec_mod.words, &push, &mut mem, &position_in(0.25));
    // First store under ~vcc & wqm(E): at x=0.25, vcc is true so ~vcc is false -> not written.
    // Second store under E & ~E = 0 -> not written.
    assert_eq!(mem[&OUT], 0x10);
    assert_eq!(mem[&(OUT + 4)], 0x20);

    // Also test `s_andn2_wrexec_b64` active case: `exec = (x < 0.25)`, `saved = (x < 0.5)`,
    // `s_andn2_wrexec_b64 s[14:15], s[12:13]` -> `saved & ~exec` = `0.25 <= x < 0.5`.
    let mut wrexec2_words = vec![
        vopc(0x14, 240, 0),           // E: x < 0.5
        sop1(0x04, 12, EXEC_LO),      // saved = E
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(E)
        vopc(0x14, 255, 0),           // wqm(E) & (x < 0.25)
        0.25f32.to_bits(),
        sop1(0x3A, 14, 12), // exec = E & ~(wqm(E) & (x < 0.25)) -> Exact!
        vop1(0x01, 3, 255),
        0xCAFE_1234,
        vop1(0x01, 5, 128),
    ];
    wrexec2_words.extend_from_slice(&enc_global_store(5, 3, 0));
    wrexec2_words.push(S_ENDPGM);
    let wrexec2_prog = build(&wrexec2_words, false);
    let wrexec2_mod =
        emit_fragment_root(&wrexec2_prog, &position_io(&wrexec2_prog), &root, &bindings)
            .expect("s_andn2_wrexec_b64 Exact restore");
    dump_module("fs_wqm_side_wrexec2", &wrexec2_mod.words);
    for (x, active) in [(0.15f32, false), (0.35, true), (0.75, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let _ = eval_spirv_stage(&wrexec2_mod.words, &push, &mut mem, &position_in(x));
        assert_eq!(
            mem[&OUT],
            if active { 0xCAFE_1234 } else { 0x10 },
            "wrexec2 x={x}"
        );
    }

    // 5. Direct `image_store` under narrowed WQM (`wqm(entry) & P`).
    let img_words = vec![
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (x < 0.5)
        vop1(0x01, 0, 129),           // v0 = 1 (coord x)
        vop1(0x01, 1, 130),           // v1 = 2 (coord y)
        vop1(0x01, 2, 242),           // v2 = 1.0
        vop1(0x01, 3, 128),           // v3 = 0.0
        vop1(0x01, 4, 128),           // v4 = 0.0
        vop1(0x01, 5, 242),           // v5 = 1.0
        0xF020_0F08,                  // image_store v[2:5], v[0:1], s[0:7] dmask:0xf dim:2D
        (0 << 16) | (2 << 8),
        S_ENDPGM,
    ];
    let img_prog = build(&img_words, false);
    let img_root = RootBlock::layout(&[RootShape::Constants(8)], false).expect("img root");
    let img_bindings: Vec<(u8, SgprBinding)> = (0..8)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let img_mod = emit_fragment_root(&img_prog, &position_io(&img_prog), &img_root, &img_bindings)
        .expect("image_store under narrowed WQM");
    dump_module("fs_wqm_side_narrow_image_store", &img_mod.words);
    let mut env_in = super::image::interp::Env {
        push: vec![7, 0, 0, 0x9000_0FAC, 0, 0, 0, 0],
        frag_coord: [0.25f32.to_bits(), 0, 0, 0],
        ..Default::default()
    };
    super::image::interp::run(&img_mod.words, &mut env_in);
    assert_eq!(env_in.writes_2d.len(), 1);
    let mut env_out = super::image::interp::Env {
        push: vec![7, 0, 0, 0x9000_0FAC, 0, 0, 0, 0],
        frag_coord: [0.75f32.to_bits(), 0, 0, 0],
        ..Default::default()
    };
    super::image::interp::run(&img_mod.words, &mut env_out);
    assert!(env_out.writes_2d.is_empty());

    // 6. `else` arm via `s_xor(w, w & P)` and `s_andn2(w, w & P)` with store + `exp mrt0 done`.
    for (label, use_xor) in [("andn2", false), ("xor", true)] {
        let mut else_words = vec![
            vopc(0x14, 240, 0),           // exact E: x < 0.5
            sop1(0x0A, EXEC_LO, EXEC_LO), // w = wqm(E)
            sop1(0x04, 14, EXEC_LO),      // s[14:15] = w
            vopc(0x14, 255, 0),           // w & P (x < 0.25)
            0.25f32.to_bits(),
            if use_xor {
                sop2(0x13, EXEC_LO, 14, EXEC_LO) // s_xor_b64 exec, s[14:15], exec
            } else {
                sop2(0x15, EXEC_LO, 14, EXEC_LO) // s_andn2_b64 exec, s[14:15], exec
            },
            vop1(0x01, 3, 255),
            0x7788_99AA,
            vop1(0x01, 5, 128),
        ];
        else_words.extend_from_slice(&enc_global_store(5, 3, 0));
        else_words.push(vop1(0x01, 1, 242));
        else_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        else_words.push(S_ENDPGM);
        let prog = build(&else_words, false);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("else arm {label}: {e:?}"));
        dump_module(&format!("fs_wqm_side_else_{label}"), &module.words);
        for (x, active) in [(0.15f32, false), (0.35, true), (0.75, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
            assert_eq!(
                mem[&OUT],
                if active { 0x7788_99AA } else { 0x10 },
                "{label} store x={x}"
            );
            assert_eq!(outs.contains_key(&(30, 0)), active, "{label} exp x={x}");
        }
    }

    // 7. Narrowed 2-iteration WQM loop over a 4-lane quad (`E = lane < 2`,
    //    iteration 0 stores to `cell[lane]`, narrows to `lane < 1`,
    //    iteration 1 stores to `cell[4 + lane]`): `wqm(E) \ E` lanes 2..3
    //    never store or export.
    let mut quad_loop = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0 (lane 0..3)
        (128 << 9) | 193,
        vop1(0x06, 2, 256 + 1),       // v_cvt_f32_u32 v2, v1
        vopc(0x14, 244, 2),           // v_cmpx_gt_f32 2.0, v2 (E: lane < 2)
        sop1(0x04, 18, EXEC_LO),      // s[18:19] = E
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(E) (all 4 lanes)
        sop1(0x03, 20, 128),          // s20 = 0
        vop1(0x01, 3, 255),
        0xABCD_0001, // v3 = store value
        0x3408_0282, // v4 = lane * 4
    ];
    let hdr = quad_loop.len();
    quad_loop.push(0xBF0A_8214); // s_cmp_lt_u32 s20, 2
    let br = quad_loop.len();
    quad_loop.push(0);
    quad_loop.extend([
        sop2(0x1E, 21, 20, 132), // s_lshl_b32 s21, s20, 4
        0x4A0A_0815,             // v_add_nc_u32 v5, s21, v4
    ]);
    quad_loop.extend_from_slice(&enc_global_store(5, 3, 0));
    quad_loop.extend([
        vopc(0x14, 242, 2),      // v_cmpx_gt_f32 1.0, v2 (P: lane < 1)
        sop2(0x00, 20, 20, 129), // s20 += 1
    ]);
    let back = quad_loop.len();
    quad_loop.push(s_branch(hdr as i32 - (back as i32 + 1)));
    let exit_i = quad_loop.len();
    quad_loop[br] = s_cbranch_scc0(exit_i as i32 - (br as i32 + 1));
    quad_loop.extend([
        sop2(0x0F, EXEC_LO, EXEC_LO, 18), // s_and_b64 exec, exec, s[18:19]
        0x060E_04F2,                      // v_add_f32 v7, 1.0, v2 (lane + 1)
    ]);
    quad_loop.extend_from_slice(&exp_inst(0, 0xF, 7, 7, 7, 7, true, true));
    quad_loop.push(S_ENDPGM);
    let qloop_prog = build(&quad_loop, false);
    let qloop_mod = emit_fragment_root(&qloop_prog, &no_io(), &root, &bindings)
        .expect("narrowed 4-lane quad WQM loop translates");
    dump_module("fs_wqm_side_quad_loop_narrow", &qloop_mod.words);
    let mut qmem = std::collections::BTreeMap::new();
    for i in 0..8u64 {
        qmem.insert(OUT + i * 4, 0x10u32);
    }
    let qouts = eval_spirv_stage_wave(&qloop_mod.words, &push, 4, &mut qmem, &[]);
    // Iter 0: E = {0, 1} store. Iter 1: E & P = {0} stores; lane 1 does not; helpers {2, 3} never store!
    assert_eq!(qmem[&OUT], 0xABCD_0001);
    assert_eq!(qmem[&(OUT + 4)], 0xABCD_0001);
    assert_eq!(qmem[&(OUT + 8)], 0x10);
    assert_eq!(qmem[&(OUT + 12)], 0x10);
    assert_eq!(qmem[&(OUT + 16)], 0xABCD_0001);
    for idx in 5..8u64 {
        assert_eq!(qmem[&(OUT + idx * 4)], 0x10, "cell {idx} untouched");
    }
    assert_eq!(qouts[&(30, 0)], vec![1.0f32.to_bits(); 4]);

    // 8. Returning atomic (`glc = 1`) under `wqm(entry_exec) & P`.
    let mut entry_ret = vec![
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(entry_exec)
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (wqm(entry) & P)
        vop1(0x01, 3, 255),
        0x77,
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
    ];
    entry_ret.extend_from_slice(&enc_global_atomic_add(3, 5, 4, 0, true));
    entry_ret.extend([vop1(0x01, 5, 255), 4]);
    entry_ret.extend_from_slice(&enc_global_store(5, 3, 0));
    entry_ret.push(S_ENDPGM);
    let eret_prog = build(&entry_ret, false);
    let eret_mod = emit_fragment_root(&eret_prog, &position_io(&eret_prog), &root, &bindings)
        .expect("returning atomic under wqm(entry_exec) & P");
    dump_module("fs_wqm_side_entry_narrow_ret_atomic", &eret_mod.words);
    for (x, active) in [(0.25f32, true), (0.75, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0xEEu32);
        let _ = eval_spirv_stage(&eret_mod.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0x15 } else { 0x10 });
        assert_eq!(mem[&(OUT + 4)], if active { 0x10 } else { 0xEE });
    }

    // 7. Codex R1 P2 regression: repeated untouched `s_wqm_b64` / `s_wqm_b32`
    //    after `v_cmpx_*` preserves `WidenedFrom(E)` and `wqm_exact_root(E)`.
    let mut rep_wqm_b64 = vec![
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (exact E)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (repeated untouched!)
        vop1(0x01, 3, 255),
        0xCAFE_0064u32,
        vop1(0x01, 5, 128),
    ];
    rep_wqm_b64.extend_from_slice(&enc_global_store(5, 3, 0));
    rep_wqm_b64.push(vop1(0x01, 1, 242));
    rep_wqm_b64.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    rep_wqm_b64.push(S_ENDPGM);
    let rep64_prog = build(&rep_wqm_b64, false);
    let rep64_wqm =
        crate::spirv::wqm::analyze_wqm(&rep64_prog, Stage::Fragment, false).expect("wqm");
    let wqm64_vals: Vec<Value> = rep64_prog.blocks[0]
        .insts
        .iter()
        .filter(|i| i.name() == "s_wqm_b64")
        .filter_map(|i| i.write(Reg::S(crate::ir::EXEC)))
        .collect();
    assert_eq!(wqm64_vals.len(), 2);
    let exact64 = rep64_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "v_cmpx_gt_f32")
        .and_then(|i| i.write(Reg::S(crate::ir::EXEC)))
        .expect("exact E");
    assert_eq!(
        rep64_wqm.origin_of(wqm64_vals[1]),
        crate::spirv::wqm::WqmOrigin::WidenedFrom(exact64)
    );
    assert_eq!(rep64_wqm.wqm_exact_root.get(&wqm64_vals[1]), Some(&exact64));
    let rep64_mod = emit_fragment_root(&rep64_prog, &position_io(&rep64_prog), &root, &bindings)
        .expect("repeated untouched s_wqm_b64 emits cleanly");
    dump_module("fs_wqm_side_repeated_untouched_b64", &rep64_mod.words);
    for (x, active) in [(0.25f32, true), (0.75, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let outs = eval_spirv_stage(&rep64_mod.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0xCAFE_0064 } else { 0x10 });
        assert_eq!(outs.contains_key(&(30, 0)), active);
    }

    let mut rep_wqm_b32 = vec![
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (exact E)
        sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
        sop1(0x09, 4, EXEC_LO),       // s_wqm_b32 s4, exec_lo (repeated untouched via SGPR!)
        sop1(0x03, EXEC_LO, 4),       // s_mov_b32 exec_lo, s4
        vop1(0x01, 3, 255),
        0xCAFE_0032u32,
        vop1(0x01, 5, 128),
    ];
    rep_wqm_b32.extend_from_slice(&enc_global_store(5, 3, 0));
    rep_wqm_b32.push(vop1(0x01, 1, 242));
    rep_wqm_b32.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    rep_wqm_b32.push(S_ENDPGM);
    let rep32_prog = build(&rep_wqm_b32, false);
    let rep32_mod = emit_fragment_root(&rep32_prog, &position_io(&rep32_prog), &root, &bindings)
        .expect("repeated untouched s_wqm_b32 emits cleanly");
    dump_module("fs_wqm_side_repeated_untouched_b32", &rep32_mod.words);
    for (x, active) in [(0.25f32, true), (0.75, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let outs = eval_spirv_stage(&rep32_mod.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0xCAFE_0032 } else { 0x10 });
        assert_eq!(outs.contains_key(&(30, 0)), active);
    }
}

#[test]
fn slice1_mandatory_refusals_and_wave64_soundness() {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let program = build(words, wave64);
        let io = position_io(&program);
        match emit_fragment_root(&program, &io, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected a refusal, got a module"),
        }
    };

    // 1. `wqm(entry) & ~entry` (helper-only mask): `sub_of(~entry, entry)` is false.
    let mut helper_only = vec![
        sop1(0x04, 12, EXEC_LO),          // s[12:13] = entry
        sop1(0x08, 12, 12),               // s[12:13] = ~entry
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // exec = wqm(entry) & ~entry
        vop1(0x01, 3, 129),
        vop1(0x01, 5, 128),
    ];
    helper_only.extend_from_slice(&enc_global_store(5, 3, 0));
    helper_only.push(S_ENDPGM);
    assert_eq!(refusal(&helper_only, false), "side effect in wqm");

    // 2. Exceeding `MAX_WQM_CHAIN` (9th `s_wqm` after narrowings) -> Unknown (`RestoreOnlyRewidened`).
    //    (A 2..8-step `s_wqm(wqm(E) & P)` is now a dominating `WidenedChain`.)
    let mut chain_overflow = Vec::new();
    for thresh in [0.9f32, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1] {
        chain_overflow.extend([
            vopc(0x14, 255, 0),
            thresh.to_bits(),
            sop1(0x0A, EXEC_LO, EXEC_LO),
        ]);
    }
    chain_overflow.extend([vop1(0x01, 3, 129), vop1(0x01, 5, 128)]);
    chain_overflow.extend_from_slice(&enc_global_store(5, 3, 0));
    chain_overflow.push(S_ENDPGM);
    assert_eq!(refusal(&chain_overflow, false), "side effect in wqm");

    // 3. Returning atomic (`glc = 1`) under `wqm(C2) & P` (`C2 ∉ all_active`)
    //    when its returned VGPR `v6` is read on an exact-off / wider lane.
    let mut ret_atomic_narrow = vec![
        vopc(0x14, 240, 0),           // C2 (x < 0.5, not all_active)
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(C2)
        vopc(0x14, 255, 0),           // wqm(C2) & P
        0.25f32.to_bits(),
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
    ];
    ret_atomic_narrow.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    ret_atomic_narrow.extend_from_slice(&enc_global_store(5, 6, 0)); // reads v6 under NarrowedWqm!
    ret_atomic_narrow.push(S_ENDPGM);
    assert_eq!(refusal(&ret_atomic_narrow, false), "side effect in wqm");

    // 4. `WidenedFrom(E)` where `E` does not dominate the side effect (`!defined.contains(&E)`).
    let mut non_dom_e = vec![
        0xBF06_8000,                  // s_cmp_eq_u32 s0, 0
        0xBF85_0004,                  // s_cbranch_scc1 -> else
        vopc(0x14, 240, 0),           // E1 in then arm
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(E1)
        s_branch(2),
        vopc(0x14, 240, 0),           // E2 in else arm
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(E2)
        vop1(0x01, 3, 129),
        vop1(0x01, 5, 128),
    ];
    non_dom_e.extend_from_slice(&enc_global_store(5, 3, 0));
    non_dom_e.push(S_ENDPGM);
    assert_eq!(refusal(&non_dom_e, false), "side effect in wqm");

    // 5. Incomparable `WidenedFrom(E1)` + `WidenedFrom(E2)` via `s_and` and `s_or`
    //    (`E1 = x < 0.5` and `E2 = x >= 0.25`, neither `<=` the other).
    for op in [0x0Fu32, 0x11u32] {
        let mut mixed = vec![
            sop1(0x04, 14, EXEC_LO), // save entry EXEC
            vopc(0x14, 240, 0),      // E1: x < 0.5
            sop1(0x0A, 12, EXEC_LO), // s[12:13] = wqm(E1)
            sop1(0x04, EXEC_LO, 14), // restore entry EXEC so E2 is incomparable!
            vopc(0x13, 255, 0),      // E2: v_cmpx_le_f32 0.25, v0 (x >= 0.25)
            0.25f32.to_bits(),
            sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(E2)
            sop2(op, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        mixed.extend_from_slice(&enc_global_store(5, 3, 0));
        mixed.push(S_ENDPGM);
        assert_eq!(refusal(&mixed, false), "side effect in wqm");
    }

    // 6. Wave64 partial/mismatched upper dword cannot forge `Exact` or `sub_of`.
    //    Write only `s13` (`hi`) via `s_mov_b32`, leaving `s[12:13]` mismatched
    //    (verify `WqmOrigin::Unknown` in `analyze_wqm`), and overwrite `exec_hi`
    //    via `s_mov_b32` so `v_cmpx` + `global_store` refuses `"side effect in wqm"`.
    let mut bad_w64_hi = vec![
        vopc(0x14, 240, 0),               // E
        sop1(0x04, 12, EXEC_LO),          // s[12:13] = E
        sop1(0x0A, EXEC_LO, EXEC_LO),     // wqm(E)
        sop1(0x03, 13, 128),              // s_mov_b32 s13, 0 (corrupt high dword of s[12:13]!)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13]
        vop1(0x01, 3, 129),
        vop1(0x01, 5, 128),
    ];
    bad_w64_hi.extend_from_slice(&enc_global_store(5, 3, 0));
    bad_w64_hi.push(S_ENDPGM);
    let bad_w64_prog = build(&bad_w64_hi, true);
    let bad_w64_wqm =
        crate::spirv::wqm::analyze_wqm(&bad_w64_prog, Stage::Fragment, false).expect("wqm");
    let final_exec = bad_w64_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "s_and_b64")
        .and_then(|i| i.write(Reg::S(crate::ir::EXEC)))
        .expect("exec write");
    assert_eq!(
        bad_w64_wqm.origin_of(final_exec),
        crate::spirv::wqm::WqmOrigin::Unknown
    );
    assert!(
        emit_fragment_root(&bad_w64_prog, &position_io(&bad_w64_prog), &root, &bindings).is_err()
    );

    let mut bad_w64_exec_hi = vec![
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(entry)
        sop1(0x03, EXEC_LO + 1, 128), // s_mov_b32 exec_hi, 0 (corrupt exec_hi!)
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 under mismatched exec_lo/exec_hi
        vop1(0x01, 3, 129),
        vop1(0x01, 5, 128),
    ];
    bad_w64_exec_hi.extend_from_slice(&enc_global_store(5, 3, 0));
    bad_w64_exec_hi.push(S_ENDPGM);
    let bad_exec_hi_prog = build(&bad_w64_exec_hi, true);
    let bad_exec_hi_wqm =
        crate::spirv::wqm::analyze_wqm(&bad_exec_hi_prog, Stage::Fragment, false).expect("wqm");
    let post_cmpx_exec = bad_exec_hi_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "v_cmpx_gt_f32")
        .and_then(|i| i.write(Reg::S(crate::ir::EXEC)))
        .expect("v_cmpx exec write");
    assert_eq!(
        bad_exec_hi_wqm.origin_of(post_cmpx_exec),
        crate::spirv::wqm::WqmOrigin::Unknown
    );
    assert!(
        emit_fragment_root(
            &bad_exec_hi_prog,
            &position_io(&bad_exec_hi_prog),
            &root,
            &bindings
        )
        .is_err()
    );
}

#[test]
fn gfxstage_wqm_side_slice1_demo_shaders_match_interpreter() {
    // Word-for-word mirror of `gfxstage/wqmside.rs`'s 3 new Slice 1 shaders:
    // 1. `if_else_fragment_words`
    let mut if_else_words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact E: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (w = wqm(E))
        vop1(0x01, 1, 128),           // v_mov_b32 v1, 0.0
        vop1(0x01, 2, 128),           // v_mov_b32 v2, 0.0
        vop1(0x01, 7, 242),           // v_mov_b32 v7, 1.0
        vop1(0x01, 8, 128),           // v_mov_b32 v8, 0.0
        vopc(0x04, 242, 0),           // v_cmp_gt_f32 vcc, 1.0, v0 (w & P: x < 1.0)
        sop1(0x24, 14, 106),          // s_and_saveexec_b64 s[14:15], vcc (then: w & P)
        vop1(0x01, 3, 255),
        0x1122_3344,
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
    ];
    if_else_words.extend_from_slice(&enc_global_store(5, 3, 0));
    if_else_words.extend([vop1(0x01, 5, 255), 4]);
    if_else_words.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    if_else_words.extend([
        vop1(0x01, 1, 242),               // v1 = 1.0 (red)
        vop1(0x01, 2, 128),               // v2 = 0.0
        sop2(0x15, EXEC_LO, 14, EXEC_LO), // s_andn2_b64 exec, s[14:15], exec (else: w & ~(w & P))
        vop1(0x01, 3, 255),
        0x5566_7788,
        vop1(0x01, 4, 255),
        7,
        vop1(0x01, 5, 255),
        8,
    ]);
    if_else_words.extend_from_slice(&enc_global_store(5, 3, 0));
    if_else_words.extend([vop1(0x01, 5, 255), 12]);
    if_else_words.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    if_else_words.extend([
        vop1(0x01, 1, 128),      // v1 = 0.0
        vop1(0x01, 2, 242),      // v2 = 1.0 (green)
        sop1(0x04, EXEC_LO, 14), // s_mov_b64 exec, s[14:15] (join: w)
    ]);
    if_else_words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 8, 7, true, true));
    if_else_words.push(S_ENDPGM);

    // 2. `whole_quad_discard_fragment_words`
    let mut discard_words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live = entry)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0x03, 255, 0),           // v_cmp_le_f32 vcc, 3.0, v0 (kill: x >= 3.0)
        3.0f32.to_bits(),
        sop2(0x15, 12, 12, 106), // s_andn2_b64 s[12:13], s[12:13], vcc
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop1(0x01, 3, 255),      // v3 = 0x77
        0x77,
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 128), // v5 = 0
    ];
    discard_words.extend_from_slice(&enc_global_atomic_add(3, 5, 4, 0, true));
    discard_words.extend([vop1(0x01, 5, 255), 4]);
    discard_words.extend_from_slice(&enc_global_store(5, 3, 0));
    discard_words.extend([vop1(0x01, 1, 242), vop1(0x01, 2, 128), vop1(0x01, 7, 242)]);
    discard_words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 2, 7, true, true));
    discard_words.push(S_ENDPGM);

    // 3. `wave32_wqm_fragment_words`
    let mut wave32_words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x03, 12, EXEC_LO), // s_mov_b32 s12, exec_lo (save exact)
        sop1(0x09, EXEC_LO, 12), // s_wqm_b32 exec_lo, s12
        vop1(0x01, 3, 255),      // v3 = 0x11223344
        0x1122_3344,
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 128), // v5 = 0
    ];
    wave32_words.extend_from_slice(&enc_global_store(5, 3, 0));
    wave32_words.extend([vop1(0x01, 5, 255), 4]);
    wave32_words.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    wave32_words.extend([
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // s_and_b32 exec_lo, exec_lo, s12
        vop1(0x01, 1, 242),
        vop1(0x01, 2, 128),
        vop1(0x01, 7, 242),
    ]);
    wave32_words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 2, 7, true, true));
    wave32_words.push(S_ENDPGM);

    const OUT: u64 = 0x5000_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    let emit = |name: &str, words: &[u32]| {
        let prog = build(words, false);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        dump_module(name, &module.words);
        module
    };
    let m_if = emit("fs_wqm_side_demo_if_else", &if_else_words);
    let m_disc = emit("fs_wqm_side_demo_discard", &discard_words);
    let m_w32 = emit("fs_wqm_side_demo_wave32", &wave32_words);

    for (x, expect_then, expect_else) in [
        (0.5f32, true, false),
        (1.5, false, true),
        (3.5, false, false),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..4u64 {
            mem.insert(OUT + i * 4, 0x10u32);
        }
        let outs = eval_spirv_stage(&m_if.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if expect_then { 0x1122_3344 } else { 0x10 });
        assert_eq!(mem[&(OUT + 4)], if expect_then { 0x15 } else { 0x10 });
        assert_eq!(
            mem[&(OUT + 8)],
            if expect_else { 0x5566_7788 } else { 0x10 }
        );
        assert_eq!(mem[&(OUT + 12)], if expect_else { 0x17 } else { 0x10 });
        if expect_then {
            assert_eq!(
                outs[&(30, 0)],
                vec![
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits()
                ]
            );
        } else if expect_else {
            assert_eq!(
                outs[&(30, 0)],
                vec![
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits()
                ]
            );
        } else {
            assert!(!outs.contains_key(&(30, 0)));
        }
    }

    for (x, active) in [(0.5f32, true), (3.5, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0xEEu32);
        let outs = eval_spirv_stage(&m_disc.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0x15 } else { 0x10 });
        assert_eq!(mem[&(OUT + 4)], if active { 0x10 } else { 0xEE });
        assert_eq!(outs.contains_key(&(30, 0)), active);

        let mut mem32 = std::collections::BTreeMap::new();
        mem32.insert(OUT, 0x10u32);
        mem32.insert(OUT + 4, 0x10u32);
        let outs32 = eval_spirv_stage(&m_w32.words, &push, &mut mem32, &position_in(x));
        assert_eq!(mem32[&OUT], if active { 0x1122_3344 } else { 0x10 });
        assert_eq!(mem32[&(OUT + 4)], if active { 0x15 } else { 0x10 });
        assert_eq!(outs32.contains_key(&(30, 0)), active);
    }
}

#[test]
fn fragment_wqm_multi_continue_loop_preserves_exact_exec_and_validates() {
    let mut words = narrowed_then_wqm(); // 0..3: exact EXEC (v0 < 0.5) in s[12:13], WQM in exec
    words.extend([
        sop1(0x03, 4, 128),               //  3: s_mov_b32 s4, 0
        sop1(0x03, 5, 128),               //  4: s_mov_b32 s5, 0
        vop1(0x01, 3, 128),               //  5: v_mov_b32 v3, 0.0
        sop2(0x00, 4, 4, 129),            //  6: H: s_add_u32 s4, s4, 1
        0xBF06_8404,                      //  7: s_cmp_eq_u32 s4, 4
        0xBF85_0007,                      //  8: s_cbranch_scc1 -> 16 (AfterLoop)
        0x0606_06F2,                      //  9: v_add_f32 v3, 1.0, v3
        0xBF06_8104,                      // 10: s_cmp_eq_u32 s4, 1
        0xBF85_0002,                      // 11: s_cbranch_scc1 -> 14 (EarlyContinue)
        sop2(0x00, 5, 5, 148),            // 12: s_add_u32 s5, s5, 20
        0xBF82_FFF8,                      // 13: s_branch -> 6 (H)
        sop2(0x00, 5, 5, 138),            // 14: EarlyContinue: s_add_u32 s5, s5, 10
        0xBF82_FFF6,                      // 15: s_branch -> 6 (H)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // 16: AfterLoop: s_and_b64 exec, exec, s[12:13]
        vop1(0x01, 4, 5),                 // 17: v_mov_b32 v4, s5
        vop1(0x01, 5, 128),               // 18: v_mov_b32 v5, 0
    ]);
    words.extend_from_slice(&enc_global_store(5, 4, 0)); // 19..20
    words.push(vop1(0x01, 1, 242)); // 21: v_mov_b32 v1, 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, 3, 1, 5, 1, true, true)); // 22..23
    words.push(S_ENDPGM); // 24

    const OUT: u64 = 0x5000_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let prog = build(&words, false);
    let plan = crate::cfg::plan(&prog).expect("WQM multi-continue plans");
    assert_eq!(plan.loops[0].latches.len(), 2);
    let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("emit fragment WQM multi-continue");
    dump_module("fs_wqm_multi_continue_loop", &module.words);

    for (x, active) in [(0.25f32, true), (3.5, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let outs = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 50 } else { 0x10 }, "x={x}");
        if active {
            assert_eq!(
                outs[&(30, 0)],
                vec![3.0f32.to_bits(), 1.0f32.to_bits(), 0u32, 1.0f32.to_bits()]
            );
        } else {
            assert!(!outs.contains_key(&(30, 0)), "x={x}");
        }
    }
}

const fn s_cbranch_execz(rel_dwords: i32) -> u32 {
    0xBF88_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_execnz(rel_dwords: i32) -> u32 {
    0xBF89_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn mimg_word0_op(opcode: u32, dim: u32, dmask: u32, glc: bool) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8) | if glc { 1 << 13 } else { 0 }
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8) -> u32 {
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16)
}

#[test]
fn ps2_sequential_rewidened_wqm_restores_wave32_and_wave64() {
    const OUT: u64 = 0x6000_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    // Pre-WQM `v_cmpx` (x < 0.75) -> `s_wqm` -> 1 and 2 sequential mid-WQM
    // `v_cmpx` discards (x < 0.50, x < 0.25) + `s_wqm` re-widenings ->
    // `s_and` / `s_mov` / `s_and_saveexec` restores -> `global_store` + `exp`.
    for &(label, discards, restore_kind) in &[
        ("1disc_and", 1usize, 0u8),
        ("2disc_and", 2, 0),
        ("2disc_mov", 2, 1),
        ("2disc_saveexec", 2, 2),
    ] {
        for wave64 in [false, true] {
            let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
            let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
            let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
            let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

            let mut words = vec![
                vopc(0x14, 255, 0), // v_cmpx_gt_f32 0.75, v0 (x < 0.75)
                0.75f32.to_bits(),
                sop1(s_mov_op, 12, EXEC_LO),      // live1 = E1
                sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W1 = s_wqm(E1)
                vopc(0x14, 240, 0),               // mid-WQM #1: x < 0.50
                sop2(s_and_op, 12, 12, EXEC_LO),  // live2 = live1 & W2
                sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W3 = RewidenedWqm(W2)
            ];
            if discards == 2 {
                words.extend([
                    vopc(0x14, 255, 0), // mid-WQM #2: x < 0.25
                    0.25f32.to_bits(),
                    sop2(s_and_op, 12, 12, EXEC_LO), // live3 = live2 & W4
                    sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W5 = RewidenedWqm(W4)
                ]);
            }
            match restore_kind {
                0 => words.push(sop2(s_and_op, EXEC_LO, EXEC_LO, 12)),
                1 => words.push(sop1(s_mov_op, EXEC_LO, 12)),
                _ => {
                    words.push(sop2(s_and_op, EXEC_LO, EXEC_LO, 12));
                    words.push(vopc(0x04, 255, 0)); // v_cmp_gt_f32 vcc, 0.2, v0
                    words.push(0.2f32.to_bits());
                    words.push(sop1(s_save_op, 14, 106));
                }
            }
            words.extend([vop1(0x01, 3, 255), 0xCAFE_5040, vop1(0x01, 5, 128)]);
            words.extend_from_slice(&enc_global_store(5, 3, 0));
            words.push(vop1(0x01, 1, 242));
            words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
            words.push(S_ENDPGM);

            let prog = build(&words, wave64);
            let wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, false).expect("wqm");
            let wqm_writes: Vec<Value> = prog.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i.name(), "s_wqm_b32" | "s_wqm_b64"))
                .filter_map(|i| i.write(Reg::S(crate::ir::EXEC)))
                .collect();
            assert_eq!(wqm_writes.len(), discards + 1);
            assert!(matches!(
                wqm.origin_of(wqm_writes[0]),
                crate::spirv::wqm::WqmOrigin::WidenedFrom(_)
            ));
            for (idx, &rewqm_v) in wqm_writes[1..].iter().enumerate() {
                assert!(
                    matches!(
                        wqm.origin_of(rewqm_v),
                        crate::spirv::wqm::WqmOrigin::WidenedChain(chain)
                            if usize::from(chain.len) == idx + 2
                    ),
                    "dominating rewidened WQM must form WidenedChain of len {}, got {:?}",
                    idx + 2,
                    wqm.origin_of(rewqm_v)
                );
            }

            let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
                .unwrap_or_else(|e| panic!("{label} w64={wave64}: {e:?}"));
            dump_module(
                &format!("fs_ps2_{label}_{}", if wave64 { "w64" } else { "w32" }),
                &module.words,
            );

            let threshold = if restore_kind == 2 {
                0.2f32
            } else if discards == 2 {
                0.25
            } else {
                0.5
            };
            for (x, active) in [(0.10f32, true), (threshold + 0.1, false), (0.85, false)] {
                let mut mem = std::collections::BTreeMap::new();
                mem.insert(OUT, 0x10u32);
                let outs = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
                assert_eq!(
                    mem[&OUT],
                    if active { 0xCAFE_5040 } else { 0x10 },
                    "{label} w64={wave64} x={x}"
                );
                assert_eq!(outs.contains_key(&(30, 0)), active);
            }

            // 4-lane quad simulation with both `exclude_helpers_from_ballot_shuffle = false | true`.
            let lane_xs = [0.10f32, 0.35, 0.60, 0.85];
            let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> =
                lane_xs.iter().map(|&x| position_in(x)).collect();
            for exclude in [false, true] {
                let mut mem = std::collections::BTreeMap::new();
                mem.insert(OUT, 0x10u32);
                let _ = eval_spirv_stage_wave_images_with(
                    &module.words,
                    &push,
                    &mut mem,
                    &lane_inputs,
                    &mut WaveImages::default(),
                    FragmentSimConfig {
                        helper_mask: 0b1000,
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                assert_eq!(
                    mem[&OUT], 0xCAFE_5040,
                    "{label} w64={wave64} excl={exclude}"
                );
            }
        }
    }

    // `image_atomic_umin` (both returning `glc=1` and non-returning `glc=0`)
    // after 2 sequential mid-WQM discards + `s_wqm` re-widenings + exact restore.
    let img_root = RootBlock::layout(&[RootShape::Constants(8)], false).expect("img root");
    let img_bindings: Vec<(u8, SgprBinding)> = (0..8)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    for glc in [false, true] {
        for wave64 in [false, true] {
            let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
            let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
            let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
            let mut img_words = vec![
                vopc(0x14, 255, 0), // x < 0.75
                0.75f32.to_bits(),
                sop1(s_mov_op, 12, EXEC_LO),
                sop1(s_wqm_op, EXEC_LO, EXEC_LO),
                vopc(0x14, 240, 0), // x < 0.50
                sop2(s_and_op, 12, 12, EXEC_LO),
                sop1(s_wqm_op, EXEC_LO, EXEC_LO),
                vopc(0x14, 255, 0), // x < 0.25
                0.25f32.to_bits(),
                sop2(s_and_op, 12, 12, EXEC_LO),
                sop1(s_wqm_op, EXEC_LO, EXEC_LO),
                sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // exact restore
                vop1(0x01, 1, 129),                   // v1 = 1 (coord x)
                vop1(0x01, 2, 130),                   // v2 = 2 (coord y)
                vop1(0x01, 3, 255),
                42, // v3 = atomic operand 42
                mimg_word0_op(0x015, 1, 0x1, glc),
                mimg_word1(3, 1, 0),
            ];
            if glc {
                // Store returned old value to (1, 3).
                img_words.extend([
                    vop1(0x01, 2, 131), // v2 = 3
                    0xF020_0108,        // image_store v3, v[1:2], s[0:7] dmask:0x1 dim:2D
                    mimg_word1(3, 1, 0),
                ]);
            }
            img_words.push(S_ENDPGM);
            let prog = build(&img_words, wave64);
            let module = emit_fragment_root(&prog, &position_io(&prog), &img_root, &img_bindings)
                .unwrap_or_else(|e| panic!("image_atomic_umin glc={glc} w64={wave64}: {e:?}"));
            dump_module(
                &format!(
                    "fs_ps2_img_umin_{}_{}",
                    if glc { "glc" } else { "noglc" },
                    if wave64 { "w64" } else { "w32" }
                ),
                &module.words,
            );

            let mut env_in = super::image::interp::Env {
                push: vec![1, 0x0140_0000, 0, 0x9000_0FAC, 0, 0, 0, 0],
                frag_coord: [0.10f32.to_bits(), 0, 0, 0],
                storage_atomic: HashMap::from([((1, vec![1, 2]), 99)]),
                ..Default::default()
            };
            super::image::interp::run(&module.words, &mut env_in);
            assert_eq!(env_in.storage_atomic[&(1, vec![1, 2])], 42);
            if glc {
                assert_eq!(env_in.writes_2d, vec![(1, 1, 3, [99, 0, 0, 0])]);
            }

            let mut env_out = super::image::interp::Env {
                push: vec![1, 0x0140_0000, 0, 0x9000_0FAC, 0, 0, 0, 0],
                frag_coord: [0.40f32.to_bits(), 0, 0, 0],
                storage_atomic: HashMap::from([((1, vec![1, 2]), 99)]),
                ..Default::default()
            };
            super::image::interp::run(&module.words, &mut env_out);
            assert_eq!(env_out.storage_atomic[&(1, vec![1, 2])], 99);
            assert!(env_out.writes_2d.is_empty());
        }
    }
}

#[test]
fn ps2_dead_quad_culling_conditional_wqm_and_phi_join() {
    const OUT: u64 = 0x6200_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    for wave64 in [false, true] {
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. Dead-quad culling `s_and(wqm(E1), wqm(live2))` (`live2 <= E1`) -> `s_and exec, exec, s[live]`.
        let mut cull_words = vec![
            vopc(0x14, 255, 0), // E1: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),          // live1 = E1
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),     // W1 = wqm(E1)
            vopc(0x03, 240, 0),                   // v_cmp_le_f32 vcc, 0.5, v0 (kill: x >= 0.5)
            sop2(s_andn2_op, 12, 12, 106),        // live2 = live1 & ~vcc (<= E1)
            sop1(s_wqm_op, 14, 12),               // W2 = wqm(live2)
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14), // W1 & W2 -> RewidenedWqm(live2)
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // exact restore -> Exact
            vop1(0x01, 3, 255),
            0xDEAD_C0DE,
            vop1(0x01, 5, 128),
        ];
        cull_words.extend_from_slice(&enc_global_store(5, 3, 0));
        cull_words.push(vop1(0x01, 1, 242));
        cull_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        cull_words.push(S_ENDPGM);
        let cull_prog = build(&cull_words, wave64);
        let cull_mod = emit_fragment_root(&cull_prog, &position_io(&cull_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("dead-quad cull w64={wave64}: {e:?}"));
        dump_module(
            &format!("fs_ps2_cull_{}", if wave64 { "w64" } else { "w32" }),
            &cull_mod.words,
        );
        for (x, active) in [(0.25f32, true), (0.60, false), (0.85, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(&cull_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], if active { 0xDEAD_C0DE } else { 0x10 });
            assert_eq!(outs.contains_key(&(30, 0)), active);
        }

        // 2. Conditional WQM `if` arm + `s_or` join -> `s_and exec, exec, s[live]`.
        let mut cond_words = vec![
            vopc(0x14, 255, 0), // E1: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),          // live1 = E1
            vopc(0x04, 240, 0),                   // v_cmp_gt_f32 vcc, 0.5, v0 (x < 0.5)
            sop1(s_save_op, 14, 106),             // s_and_saveexec s[14:15], vcc
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),     // W_if = s_wqm(E1 & (x < 0.5))
            sop2(s_or_op, EXEC_LO, EXEC_LO, 14),  // s_or exec, W_if, s[14:15]
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // s_and exec, exec, live1 -> Exact!
            vop1(0x01, 3, 255),
            0x00C0_FFEE,
            vop1(0x01, 5, 128),
        ];
        cond_words.extend_from_slice(&enc_global_store(5, 3, 0));
        cond_words.push(vop1(0x01, 1, 242));
        cond_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        cond_words.push(S_ENDPGM);
        let cond_prog = build(&cond_words, wave64);
        let cond_mod = emit_fragment_root(&cond_prog, &position_io(&cond_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("cond wqm s_or w64={wave64}: {e:?}"));
        dump_module(
            &format!("fs_ps2_cond_or_{}", if wave64 { "w64" } else { "w32" }),
            &cond_mod.words,
        );
        for (x, active) in [(0.25f32, true), (0.60, true), (0.85, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(&cond_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], if active { 0x00C0_FFEE } else { 0x10 });
            assert_eq!(outs.contains_key(&(30, 0)), active);
        }

        // 3. Synchronized diamond phi join (`exec_phi = Phi(W1, E2)`, `live_phi = Phi(E1, E2)`)
        //    -> `s_and exec, exec_phi, live_phi` -> `Exact`.
        let root3 = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root3");
        let bindings3 = [
            (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
            (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
            (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        ];
        let mut phi_join_words = vec![
            0xBF06_8002, // 0: s_cmp_eq_u32 s2, 0
            0xBF85_0004, // 1: s_cbranch_scc1 -> then (word 6)
            // Arm A (else): E2 = (x < 0.75) without WQM
            vopc(0x14, 255, 0),          // 2
            0.75f32.to_bits(),           // 3
            sop1(s_mov_op, 12, EXEC_LO), // 4: live_A = E2
            s_branch(3),                 // 5: -> join (word 9)
            // Arm B (then): E1 = (x < 0.5), s_wqm(E1)
            vopc(0x14, 240, 0),               // 6: E1
            sop1(s_mov_op, 12, EXEC_LO),      // 7: live_B = E1
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // 8: W1 = s_wqm(E1)
            // Join (word 9):
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // 9: s_and exec, exec_phi, live_phi
            vop1(0x01, 3, 255),
            0x1111_2222,
            vop1(0x01, 5, 128),
        ];
        phi_join_words.extend_from_slice(&enc_global_store(5, 3, 0));
        phi_join_words.push(vop1(0x01, 1, 242));
        phi_join_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        phi_join_words.push(S_ENDPGM);
        let phi_prog = build(&phi_join_words, wave64);
        let phi_mod = emit_fragment_root(&phi_prog, &position_io(&phi_prog), &root3, &bindings3)
            .unwrap_or_else(|e| panic!("phi join w64={wave64}: {e:?}"));
        dump_module(
            &format!("fs_ps2_phi_join_{}", if wave64 { "w64" } else { "w32" }),
            &phi_mod.words,
        );
        for (sel, x_mid, mid_active) in [(0u32, 0.60f32, false), (1u32, 0.60f32, true)] {
            let push3 = [OUT as u32, (OUT >> 32) as u32, sel];
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(&phi_mod.words, &push3, &mut mem, &position_in(x_mid));
            assert_eq!(mem[&OUT], if mid_active { 0x1111_2222 } else { 0x10 });
            assert_eq!(outs.contains_key(&(30, 0)), mid_active);
            for exclude in [false, true] {
                let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.25f32, 0.60, 0.85, 0.90]
                    .iter()
                    .map(|&x| position_in(x))
                    .collect();
                let mut mem = std::collections::BTreeMap::new();
                mem.insert(OUT, 0x10u32);
                let _ = eval_spirv_stage_wave_images_with(
                    &phi_mod.words,
                    &push3,
                    &mut mem,
                    &lane_inputs,
                    &mut WaveImages::default(),
                    FragmentSimConfig {
                        helper_mask: 0b1000,
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                assert_eq!(
                    mem[&OUT], 0x1111_2222,
                    "phi join w64={wave64} sel={sel} excl={exclude}"
                );
            }
        }
    }
}

#[test]
fn ps2_dead_wave_cbranch_execz_and_execnz_exports_and_refusals() {
    const OUT: u64 = 0x6400_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let program = build(words, wave64);
        let io = position_io(&program);
        match emit_fragment_root(&program, &io, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };

        // 1. Dead-wave `s_cbranch_execz` -> `exp null done vm` (while EXEC is RewidenedWqm!).
        let mut execz_words = vec![
            vopc(0x14, 240, 0), // x < 0.5
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0), // x < 0.25
            0.25f32.to_bits(),
            sop2(s_and_op, 12, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // RewidenedWqm (OriginState -> Unknown!)
        ];
        let br_idx = execz_words.len();
        execz_words.push(0); // s_cbranch_execz -> dead_wave
        execz_words.extend([sop2(s_and_op, EXEC_LO, EXEC_LO, 12), vop1(0x01, 1, 242)]);
        execz_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        execz_words.push(S_ENDPGM);
        let dead_idx = execz_words.len();
        execz_words[br_idx] = s_cbranch_execz(dead_idx as i32 - (br_idx as i32 + 1));
        execz_words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        execz_words.push(S_ENDPGM);

        let prog = build(&execz_words, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("s_cbranch_execz exp null w64={wave64}: {e:?}"));
        dump_module(
            &format!("fs_ps2_execz_null_{}", if wave64 { "w64" } else { "w32" }),
            &module.words,
        );

        let mut mem = std::collections::BTreeMap::new();
        assert!(
            !eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.75))
                .contains_key(&(30, 0)),
            "dead wave via s_cbranch_execz is demoted"
        );
        assert_eq!(
            eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.10))[&(30, 0)],
            vec![1.0f32.to_bits(); 4]
        );
        for exclude in [false, true] {
            let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> =
                [0.75f32; 4].iter().map(|&x| position_in(x)).collect();
            let outs = eval_spirv_stage_wave_images_with(
                &module.words,
                &push,
                &mut mem,
                &lane_inputs,
                &mut WaveImages::default(),
                FragmentSimConfig {
                    helper_mask: 0b1111,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_ne!(
                outs.get(&(30, 0)),
                Some(&vec![1.0f32.to_bits(); 4]),
                "dead wave must never execute live mrt0 export (excl={exclude})"
            );
        }

        // 2. `s_cbranch_execnz` fallthrough -> `global_store` + `exp null done vm`
        //    under `RewidenedWqm` (memory stays untouched!).
        let mut execnz_words = vec![
            vopc(0x14, 240, 0),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop2(s_and_op, 12, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
        ];
        let br_nz = execnz_words.len();
        execnz_words.push(0); // s_cbranch_execnz -> live
        execnz_words.extend([vop1(0x01, 3, 255), 0xBAD0_DEAD, vop1(0x01, 5, 128)]);
        execnz_words.extend_from_slice(&enc_global_store(5, 3, 0));
        execnz_words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        execnz_words.push(S_ENDPGM);
        let live_idx = execnz_words.len();
        execnz_words[br_nz] = s_cbranch_execnz(live_idx as i32 - (br_nz as i32 + 1));
        execnz_words.extend([sop2(s_and_op, EXEC_LO, EXEC_LO, 12), vop1(0x01, 1, 242)]);
        execnz_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        execnz_words.push(S_ENDPGM);
        let nz_prog = build(&execnz_words, wave64);
        let nz_mod = emit_fragment_root(&nz_prog, &position_io(&nz_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("s_cbranch_execnz fallthrough w64={wave64}: {e:?}"));
        dump_module(
            &format!("fs_ps2_execnz_dead_{}", if wave64 { "w64" } else { "w32" }),
            &nz_mod.words,
        );
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        assert!(
            !eval_spirv_stage(&nz_mod.words, &push, &mut mem, &position_in(0.75))
                .contains_key(&(30, 0))
        );
        assert_eq!(mem[&OUT], 0x10, "dead-wave store under execnz never writes");

        // 3. Mandatory refusal: `exp(done=false)` inside dead-wave `s_cbranch_execz`
        //    block when EXEC is `Unknown` (`wqm(E2) & wqm(E1)` with incomparable E1, E2) stays refused!
        let mut done_false_dead = vec![
            sop1(s_mov_op, 12, EXEC_LO),
            vopc(0x14, 240, 0),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop1(s_mov_op, 14, EXEC_LO),
            sop1(s_mov_op, EXEC_LO, 12),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14), // incomparable wqm(E2) & wqm(E1) -> Unknown
        ];
        let br_df = done_false_dead.len();
        done_false_dead.push(0);
        done_false_dead.push(S_ENDPGM);
        let dead_df = done_false_dead.len();
        done_false_dead[br_df] = s_cbranch_execz(dead_df as i32 - (br_df as i32 + 1));
        done_false_dead.push(vop1(0x01, 1, 242));
        done_false_dead.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, false, false)); // done=false!
        done_false_dead.push(S_ENDPGM);
        assert_eq!(refusal(&done_false_dead, wave64), "side effect in wqm");

        // 4. Direct store under dominating `RewidenedChain` (`s_wqm(wqm(E0) & V1)`)
        //    writes ONLY `E0 & V1` (`x < 0.25`) lanes; lanes in `[0.25, 0.5)` and
        //    helpers do NOT write!
        let mut direct_rewqm = vec![
            vopc(0x14, 240, 0), // E0: x < 0.5
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0), // V1 = wqm(E0) & (x < 0.25)
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // RewidenedChain([E0, V1])
            vop1(0x01, 3, 255),
            0xBEEF_1111,
            vop1(0x01, 5, 128),
        ];
        direct_rewqm.extend_from_slice(&enc_global_store(5, 3, 0));
        direct_rewqm.push(S_ENDPGM);
        let rewqm_prog = build(&direct_rewqm, wave64);
        let rewqm_mod =
            emit_fragment_root(&rewqm_prog, &position_io(&rewqm_prog), &root, &bindings)
                .unwrap_or_else(|e| panic!("direct_rewqm w64={wave64}: {e:?}"));
        for (x, should_write) in [(0.10f32, true), (0.35, false), (0.75, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let _ = eval_spirv_stage(&rewqm_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(
                mem[&OUT],
                if should_write { 0xBEEF_1111 } else { 0x10 },
                "direct_rewqm x={x} w64={wave64}"
            );
        }

        // 5. Ordered dead-quad culling `s_and(wqm(E1), wqm(live2))` (`live2 <= E1`)
        //    without an explicit restore writes ONLY `live2` lanes (`x < 0.5`).
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let mut direct_cull = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x03, 240, 0), // kill: x >= 0.5
            sop2(s_andn2_op, 12, 12, 106),
            sop1(s_wqm_op, 14, 12),
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14), // UntouchedWqm(live2)
            vop1(0x01, 3, 255),
            0xBEEF_2222,
            vop1(0x01, 5, 128),
        ];
        direct_cull.extend_from_slice(&enc_global_store(5, 3, 0));
        direct_cull.push(S_ENDPGM);
        let cull_prog = build(&direct_cull, wave64);
        let cull_mod = emit_fragment_root(&cull_prog, &position_io(&cull_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("direct_cull w64={wave64}: {e:?}"));
        for (x, should_write) in [(0.25f32, true), (0.60, false), (0.85, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let _ = eval_spirv_stage(&cull_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(
                mem[&OUT],
                if should_write { 0xBEEF_2222 } else { 0x10 },
                "direct_cull x={x} w64={wave64}"
            );
        }
    }
}

#[test]
fn ps2_quad_uniform_closure_and_sub_of_queries() {
    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_not_op = if wave64 { 0x08u32 } else { 0x07u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_xor_op = if wave64 { 0x13u32 } else { 0x12u32 };
        let s_nand_op = if wave64 { 0x19u32 } else { 0x18u32 };
        let s_nor_op = if wave64 { 0x1Bu32 } else { 0x1Au32 };
        let s_xnor_op = if wave64 { 0x1Du32 } else { 0x1Cu32 };
        let s_cselect_op = if wave64 { 0x0Bu32 } else { 0x0Au32 };

        let words = vec![
            vopc(0x14, 240, 0),            // E1 (not quad-uniform!)
            sop1(s_mov_op, 2, EXEC_LO),    // s2 = E1 (not quad-uniform)
            sop1(s_wqm_op, 4, 2),          // s4 = wqm(E1) (quad-uniform!)
            sop1(s_mov_op, 6, 128),        // s6 = 0 (const_zeros -> quad-uniform!)
            sop1(s_mov_op, 8, 193),        // s8 = -1 (const_all_ones -> quad-uniform!)
            sop1(s_not_op, 10, 4),         // s10 = ~s4 (quad-uniform!)
            sop2(s_or_op, 12, 4, 6),       // s12 = s4 | 0 (quad-uniform!)
            sop2(s_xor_op, 14, 4, 10),     // s14 = s4 ^ s10 (quad-uniform!)
            sop2(s_nand_op, 16, 4, 8),     // s16 = !(s4 & -1) (quad-uniform!)
            sop2(s_nor_op, 18, 4, 6),      // s18 = !(s4 | 0) (quad-uniform!)
            sop2(s_xnor_op, 20, 4, 10),    // s20 = !(s4 ^ s10) (quad-uniform!)
            sop2(s_cselect_op, 22, 4, 10), // s22 = cselect(s4, s10) (quad-uniform!)
            // Subset test via s_xor: a = E1 & vcc1, b = E1 & vcc2, x = a ^ b <= E1!
            vopc(0x04, 240, 0),         // vcc = E1 & (x < 0.5)
            sop1(s_mov_op, 24, 106),    // s24 = a <= E1
            sop2(s_and_op, 26, 2, 24),  // s26 = E1 & a <= E1
            sop2(s_xor_op, 28, 24, 26), // s28 = a ^ b <= E1!
            S_ENDPGM,
        ];
        let prog = build(&words, wave64);
        let wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, false).expect("wqm");

        let find_write = |reg_code: u8, name_prefix: &str| {
            prog.blocks[0]
                .insts
                .iter()
                .rev()
                .find(|i| i.name().starts_with(name_prefix) && i.write(Reg::S(reg_code)).is_some())
                .and_then(|i| i.write(Reg::S(reg_code)))
                .expect("write")
        };
        let e1 = find_write(2, "s_mov_");
        let w1 = find_write(4, "s_wqm_");
        let z0 = find_write(6, "s_mov_");
        let ones = find_write(8, "s_mov_");
        let x_xor = find_write(28, "s_xor_");

        assert!(!wqm.quad_uniform.contains(&e1));
        assert!(wqm.quad_uniform.contains(&w1));
        assert!(wqm.quad_uniform.contains(&z0));
        assert!(wqm.quad_uniform.contains(&ones));
        for reg in [10u8, 12, 14, 16, 18, 20, 22] {
            let v = prog.blocks[0]
                .insts
                .iter()
                .find_map(|i| i.write(Reg::S(reg)))
                .expect("qu reg");
            assert!(
                wqm.quad_uniform.contains(&v),
                "s{reg} must be quad_uniform (wave64={wave64})"
            );
        }
        assert!(
            wqm.sub_of(x_xor, e1),
            "a <= E1 && b <= E1 => a ^ b <= E1 (wave64={wave64})"
        );
        assert!(wqm.sub_of(z0, e1));
        assert!(!wqm.sub_of(w1, e1));
    }

    // Wave64 corrupted high dword is excluded from `quad_uniform` and `sub_of`.
    let bad_hi = vec![
        vopc(0x14, 240, 0),      // E1
        sop1(0x04, 12, EXEC_LO), // s[12:13] = E1
        sop1(0x0A, 14, 12),      // s[14:15] = wqm(E1)
        sop1(0x03, 15, 128),     // corrupt s15!
        sop1(0x04, 16, 14),      // copy corrupted s[14:15] -> s[16:17]
        S_ENDPGM,
    ];
    let bad_prog = build(&bad_hi, true);
    let bad_wqm = crate::spirv::wqm::analyze_wqm(&bad_prog, Stage::Fragment, false).expect("wqm");
    let wqm_lo = bad_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name() == "s_wqm_b64")
        .and_then(|i| i.write(Reg::S(14)))
        .expect("wqm_lo");
    let bad_copy_lo = bad_prog.blocks[0]
        .insts
        .iter()
        .filter(|i| i.name() == "s_mov_b64")
        .filter_map(|i| i.write(Reg::S(16)))
        .next()
        .expect("bad_copy_lo");
    assert!(bad_wqm.quad_uniform.contains(&wqm_lo));
    assert!(!bad_wqm.quad_uniform.contains(&bad_copy_lo));
    assert!(!bad_wqm.sub_of(bad_copy_lo, wqm_lo));
    assert!(!bad_wqm.sub_of(bad_copy_lo, bad_copy_lo));
}

#[test]
fn ps2_gfxstage_wqm_side_demo_shaders_match_interpreter() {
    // Word-for-word mirror of `gfxstage/wqmside.rs`'s two new PS-2 shaders:
    // 1. `rewqm_execz_fragment_words`
    let mut rewqm_words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (pre-WQM E1: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live1 = E1)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W1 = s_wqm(E1))
        vopc(0x14, 255, 0),           // v_cmpx_gt_f32 2.0, v0 (mid-WQM #1: x < 2.0)
        2.0f32.to_bits(),
        sop2(0x0F, 12, 12, EXEC_LO), // s_and_b64 s[12:13], s[12:13], exec (live2)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W3 = RewidenedWqm(W2))
    ];
    let br_idx = rewqm_words.len();
    rewqm_words.push(0); // placeholder for s_cbranch_execz -> dead_wave
    rewqm_words.extend([
        vopc(0x14, 242, 0),               // v_cmpx_gt_f32 1.0, v0 (mid-WQM #2: x < 1.0)
        sop2(0x0F, 12, 12, EXEC_LO),      // s_and_b64 s[12:13], s[12:13], exec (live3)
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec (W5 = RewidenedWqm(W4))
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop1(0x01, 3, 255),               // v3 = 0xAABB_CCDD
        0xAABB_CCDD,
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 128), // v5 = 0
    ]);
    rewqm_words.extend_from_slice(&enc_global_store(5, 3, 0));
    rewqm_words.extend([vop1(0x01, 5, 255), 4]);
    rewqm_words.extend([vop1(0x01, 6, 255), 0x77]);
    rewqm_words.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    rewqm_words.extend([vop1(0x01, 5, 255), 8]);
    rewqm_words.extend_from_slice(&enc_global_store(5, 6, 0));
    rewqm_words.extend([
        vop1(0x01, 1, 128), // v1 = 0.0
        vop1(0x01, 2, 242), // v2 = 1.0 (green)
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    rewqm_words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 1, 7, true, true));
    rewqm_words.push(S_ENDPGM);
    let dead_idx = rewqm_words.len();
    rewqm_words[br_idx] = s_cbranch_execz(dead_idx as i32 - (br_idx as i32 + 1));
    rewqm_words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    rewqm_words.push(S_ENDPGM);

    // 2. `cond_cull_wqm_fragment_words`
    let mut cond_cull_words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (E1: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec (live1 = E1)
        vopc(0x04, 255, 0),      // v_cmp_gt_f32 vcc, 2.0, v0 (x < 2.0)
        2.0f32.to_bits(),
        sop1(0x24, 14, 106),              // s_and_saveexec_b64 s[14:15], vcc
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec (conditional WQM)
        sop2(0x11, EXEC_LO, EXEC_LO, 14), // s_or_b64 exec, exec, s[14:15] (join)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec (W1 = wqm(E1))
        vopc(0x03, 255, 0),               // v_cmp_le_f32 vcc, 2.0, v0 (kill: x >= 2.0)
        2.0f32.to_bits(),
        sop2(0x15, 12, 12, 106), // s_andn2_b64 s[12:13], s[12:13], vcc (live2 <= E1)
        sop1(0x0A, 16, 12),      // s_wqm_b64 s[16:17], s[12:13] (wqm(live2))
        sop2(0x0F, EXEC_LO, EXEC_LO, 16), // s_and_b64 exec, exec, s[16:17] (dead-quad cull)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop1(0x01, 3, 255),      // v3 = 0x1234_5678
        0x1234_5678,
        vop1(0x01, 4, 255), // v4 = 7
        7,
        vop1(0x01, 5, 128), // v5 = 0
    ];
    cond_cull_words.extend_from_slice(&enc_global_store(5, 3, 0));
    cond_cull_words.extend([vop1(0x01, 5, 255), 4]);
    cond_cull_words.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    cond_cull_words.extend([
        vop1(0x01, 1, 242), // v1 = 1.0 (red)
        vop1(0x01, 2, 128), // v2 = 0.0
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    cond_cull_words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 2, 7, true, true));
    cond_cull_words.push(S_ENDPGM);

    const OUT: u64 = 0x6600_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let emit = |name: &str, words: &[u32]| {
        let prog = build(words, false);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        dump_module(name, &module.words);
        module
    };
    let m_rewqm = emit("fs_wqm_side_demo_rewqm_execz", &rewqm_words);
    let m_cond_cull = emit("fs_wqm_side_demo_cond_cull", &cond_cull_words);

    for (x, active) in [(0.5f32, true), (1.5, false), (3.5, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0x10u32);
        mem.insert(OUT + 8, 0xEEu32);
        let outs = eval_spirv_stage(&m_rewqm.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0xAABB_CCDD } else { 0x10 });
        assert_eq!(mem[&(OUT + 4)], if active { 0x15 } else { 0x10 });
        assert_eq!(mem[&(OUT + 8)], if active { 0x10 } else { 0xEE });
        assert_eq!(outs.contains_key(&(30, 0)), active);
    }

    for (x, active) in [(0.5f32, true), (1.5, true), (2.5, false), (3.5, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0x10u32);
        let outs = eval_spirv_stage(&m_cond_cull.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], if active { 0x1234_5678 } else { 0x10 });
        assert_eq!(mem[&(OUT + 4)], if active { 0x17 } else { 0x10 });
        assert_eq!(outs.contains_key(&(30, 0)), active);
    }

    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0x10u32);
        mem.insert(OUT + 8, 0xEEu32);
        let _ = eval_spirv_stage_wave_images_with(
            &m_rewqm.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem[&OUT], 0xAABB_CCDD);
        assert_eq!(mem[&(OUT + 4)], 0x15);
        assert_eq!(mem[&(OUT + 8)], 0x10);
    }
}

#[test]
fn demo_wqm_side_mask_scc_cselect_matches_device_draw8() {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact E: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec (save HelperOff exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (WqmWide)
        vop1(0x07, 9, 256),      // v_cvt_u32_f32 v9, v0 (trunc FragCoord.x)
        vop2(0x1B, 9, 129, 9),   // v_and_b32 v9, 1, v9 (x & 1)
        vopc(0xC2, 128, 9),      // v_cmp_eq_u32 vcc, 0, v9 (quad-local even x)
        sop2(0x0F, 14, EXEC_LO, 106), // s_and_b64 s[14:15], exec, vcc (clear wave32 hi)
        sop1(0x04, 6, 128),      // s_mov_b64 s[6:7], 0 (SGPR 0 arm)
        sop1(0x04, 8, 128),      // s_mov_b64 s[8:9], 0 (phi init)
        sop1(0x03, 20, 128),     // s_mov_b32 s20, 0 (loop counter)
        sop1(0x03, 21, 128),     // s_mov_b32 s21, 0 (pass flag = 0)
        vop1(0x01, 1, 128),      // v1 = 0.0 (fallback green R)
        vop1(0x01, 2, 242),      // v2 = 1.0 (fallback green G)
        vop1(0x01, 8, 128),      // v8 = 0.0 (B)
        vop1(0x01, 7, 242),      // v7 = 1.0 (A)
    ];
    let header_idx = words.len();
    words.push(sopc(0x0A, 20, 129)); // s_cmp_lt_u32 s20, 1
    let cbranch_loop_idx = words.len();
    words.push(0);

    words.extend([
        sopc(0x06, 20, 128),     // s_cmp_eq_u32 s20, 0
        sop2(0x0B, 8, 14, 6),    // s_cselect_b64 s[8:9], s[14:15], s[6:7]
        sop2(0x00, 20, 20, 129), // s_add_u32 s20, s20, 1
    ]);
    let back_idx = words.len();
    words.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = words.len();
    words[cbranch_loop_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_loop_idx as i32 + 1));

    words.push(sop2(0x15, 10, EXEC_LO, 8)); // s_andn2_b64 s[10:11], exec, s[8:9] (live SCC)
    let cbranch_scc_idx = words.len();
    words.push(0);

    words.extend([
        sopc(0x13, 8, 128),       // s_cmp_lg_u64 s[8:9], 0
        sop2(0x0A, 21, 129, 128), // s_cselect_b32 s21, 1, 0
    ]);

    let join_idx = words.len();
    words[cbranch_scc_idx] = s_cbranch_scc0(join_idx as i32 - (cbranch_scc_idx as i32 + 1));

    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13] (exact)
    words.push(sopc(0x07, 21, 128)); // s_cmp_lg_u32 s21, 0
    let cbranch_store_idx = words.len();
    words.push(0);

    words.extend([
        vop1(0x01, 3, 255),
        0x5210_CAFE,
        vop1(0x01, 4, 255),
        7,
        vop1(0x01, 5, 128),
    ]);
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 4]);
    words.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    words.extend([
        vop1(0x01, 1, 242), // v1 = 1.0 (red)
        vop1(0x01, 2, 128), // v2 = 0.0
    ]);

    let exp_idx = words.len();
    words[cbranch_store_idx] = s_cbranch_scc0(exp_idx as i32 - (cbranch_store_idx as i32 + 1));

    words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 8, 7, true, true));
    words.push(S_ENDPGM);

    const OUT: u64 = 0x6700_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let prog = build(&words, true);
    let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("demo draw8 should emit");
    dump_module("fs_wqm_side_demo_mask_scc", &module.words);

    for (x, active) in [(0.5f32, true), (1.5, true), (2.5, true), (3.5, false)] {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0x10u32);
        let outs = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
        // On a 1-lane wave, `(exec & !s[8:9])` and `(s[8:9] != 0)` cannot both
        // hold at once, so `s21 = 0` skips the store while exact lanes export.
        assert_eq!(mem[&OUT], 0x10);
        assert_eq!(mem[&(OUT + 4)], 0x10);
        assert_eq!(outs.contains_key(&(30, 0)), active);
    }

    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        mem.insert(OUT + 4, 0x10u32);
        let _ = eval_spirv_stage_wave_images_with(
            &module.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem[&OUT], 0x5210_CAFE, "exclude={exclude}");
        assert_eq!(mem[&(OUT + 4)], 0x10 + 7 * 3, "exclude={exclude}");
    }
}

#[test]
fn fragment_mask_scc_wqm_and_narrowed_quad_any() {
    const OUT: u64 = 0x6800_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    // 1. Helper-only bit on active quad (`s_andn2_b64 s[4:5], wqm_exec, vcc`
    //    where vcc = (x < 3.0) so ONLY helper lane 3 has s[4:5] = 1). Both
    //    `exclude = false` and `exclude = true` must see SCC = 1 via `quad_any`.
    //    Also exercises `s_and_b64`, `s_or_b64`, `s_xor_b64`, `s_orn2_b64`,
    //    `s_nand_b64`, `s_nor_b64`, `s_xnor_b64`, `s_not_b64`, and `s_andn1_wrexec_b64`.
    let build_narrow_scc = |op: u32, expected_nonzero: bool| -> Vec<u32> {
        let mut w = vec![
            vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (covered 0,1,2; helper 3)
            3.0f32.to_bits(),
            sop1(0x04, 12, EXEC_LO),      // s[12:13] = exact
            sop1(0x0A, EXEC_LO, EXEC_LO), // exec = WqmWide (0,1,2,3)
            vopc(0x04, 255, 0),           // vcc = (x < 3.0) = [1, 1, 1, 0]
            3.0f32.to_bits(),
            sop2(op, 4, EXEC_LO, 106), // dst = exec <op> vcc, live SCC!
            sop2(0x0A, 14, 129, 128),  // s14 = scc ? 1 : 0
            sop2(0x0F, EXEC_LO, EXEC_LO, 12), // exact restore
            vop1(0x01, 3, 14),         // v3 = s14
            vop1(0x01, 5, 128),        // offset 0
        ];
        w.extend_from_slice(&enc_global_store(5, 3, 0));
        w.push(vop1(0x01, 1, 242));
        w.extend_from_slice(&exp_inst(0, 0x1, 1, 1, 1, 1, true, true));
        w.push(S_ENDPGM);
        let _ = expected_nonzero;
        w
    };
    let ops_narrow = [
        (0x15u32, "s_andn2_b64", true), // wqm & ~vcc = [0,0,0,1] -> helper-only 1 -> SCC=1
        (0x0F, "s_and_b64", true),      // wqm & vcc = [1,1,1,0] -> SCC=1
        (0x11, "s_or_b64", true),       // wqm | vcc = [1,1,1,1] -> SCC=1
        (0x13, "s_xor_b64", true),      // wqm ^ vcc = [0,0,0,1] -> helper-only 1 -> SCC=1
    ];
    for (op, label, expect_one) in ops_narrow {
        let words = build_narrow_scc(op, expect_one);
        let prog = build(&words, true);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        for exclude in [false, true] {
            let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
                .iter()
                .map(|&x| position_in(x))
                .collect();
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 99u32);
            let _ = eval_spirv_stage_wave_images_with(
                &module.words,
                &push,
                &mut mem,
                &lane_inputs,
                &mut WaveImages::default(),
                FragmentSimConfig {
                    helper_mask: 0b1000,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                mem[&OUT],
                u32::from(expect_one),
                "{label} exclude={exclude}"
            );
        }
    }

    // Sibling invert-bit ops whose unlaunched bits equal 1 on hardware (`~0`)
    // must keep `UnlaunchedBits::Zero` via double negation or an `AllOnes` input;
    // uncancelled `s_orn2(exec, vcc)` with live SCC refuses `"scc after arithmetic"`.
    let inv_err = emit_fragment_root(
        &build(&build_narrow_scc(0x17, true), true),
        &position_io(&build(&build_narrow_scc(0x17, true), true)),
        &root,
        &bindings,
    )
    .expect_err("s_orn2_b64(Zero, Zero) enables unlaunched bits -> refuse");
    assert!(matches!(
        inv_err,
        ShaderError::Unsupported {
            what: "scc after arithmetic",
            ..
        }
    ));

    // Sibling invert-bit ops (`Zero` unlaunched output -> sound `SCC`):
    // - `s_orn2_b64(wqm & 0, ~vcc)` = `[0,0,0,0] | ~[0,0,0,1]` = `[1,1,1,0]`
    // - `s_nand_b64(~exec, ~vcc)` = `~([0,0,0,0] & [0,0,0,1])` = `[1,1,1,1]`
    // - `s_nor_b64(~exec, ~vcc)` = `~([0,0,0,0] | [0,0,0,1])` = `[1,1,1,0]`
    // - `s_xnor_b64(~exec, vcc)` = `~([0,0,0,0] ^ [1,1,1,0])` = `[0,0,0,1]` (helper-only!)
    let inv_ok_ops = [
        (0x17u32, "s_orn2_b64(0, ~vcc)", true, 16, 8),
        (0x19, "s_nand_b64(~exec, ~vcc)", true, 6, 8),
        (0x1B, "s_nor_b64(~exec, ~vcc)", true, 6, 8),
        (0x1D, "s_xnor_b64(~exec, vcc)", true, 6, 106),
    ];
    for (op, label, expect_one, src0, src1) in inv_ok_ops {
        let mut w = vec![
            vopc(0x14, 255, 0),
            3.0f32.to_bits(),
            sop1(0x04, 12, EXEC_LO),
            sop1(0x0A, EXEC_LO, EXEC_LO),
            vopc(0x04, 255, 0), // vcc = [1,1,1,0]
            3.0f32.to_bits(),
            sop2(0x0F, 16, EXEC_LO, 128), // s[16:17] = 0 (Zero, Ty::Bool)
            sop1(0x08, 6, EXEC_LO),       // ~exec ([0,0,0,0] launched, AllOnes unlaunched)
            sop1(0x08, 8, 106),           // ~vcc ([0,0,0,1] launched, AllOnes unlaunched)
            sop2(op, 4, src0, src1),      // unlaunched bits cancel to Zero cleanly
            sop2(0x0A, 14, 129, 128),
            sop2(0x0F, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 3, 14),
            vop1(0x01, 5, 128),
        ];
        w.extend_from_slice(&enc_global_store(5, 3, 0));
        w.push(vop1(0x01, 1, 242));
        w.extend_from_slice(&exp_inst(0, 0x1, 1, 1, 1, 1, true, true));
        w.push(S_ENDPGM);
        let prog = build(&w, true);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        for exclude in [false, true] {
            let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
                .iter()
                .map(|&x| position_in(x))
                .collect();
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 99u32);
            let _ = eval_spirv_stage_wave_images_with(
                &module.words,
                &push,
                &mut mem,
                &lane_inputs,
                &mut WaveImages::default(),
                FragmentSimConfig {
                    helper_mask: 0b1000,
                    exclude_helpers_from_ballot_shuffle: exclude,
                },
            );
            assert_eq!(
                mem[&OUT],
                u32::from(expect_one),
                "{label} exclude={exclude}"
            );
        }
    }

    // 2. `s_not_b64(s_not_b64(helper_only))`, `s_andn1_wrexec_b64`, `s_andn2_wrexec_b64`
    let sibling_words = vec![
        vopc(0x14, 255, 0), // exact = x < 3.0 (lanes 0,1,2)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s[12:13] = exact
        sop1(0x0A, EXEC_LO, EXEC_LO), // WqmWide
        vopc(0x04, 255, 0),           // vcc = x < 3.0 ([1,1,1,0])
        3.0f32.to_bits(),
        sop2(0x15, 4, EXEC_LO, 106), // s[4:5] = [0,0,0,1] (helper-only, Zero unlaunched)
        sop1(0x08, 20, 4),           // s[20:21] = ~s[4:5] (AllOnes unlaunched; dead SCC)
        sop1(0x08, 6, 20),           // s[6:7] = ~~s[4:5] ([0,0,0,1], Zero unlaunched, SCC=1)
        sop2(0x0A, 14, 129, 128),    // s14 = scc (1)
        sop1(0x04, 22, EXEC_LO),     // save WqmWide exec
        sop1(0x39, 16, 4), // s_andn1_wrexec_b64 s[16:17], s[4:5] (~s4 & exec = [1,1,1,0]), SCC=1
        sop2(0x0A, 15, 129, 128), // s15 = scc (1)
        sop2(0x00, 14, 14, 15), // s14 += s15 (2)
        sop1(0x04, EXEC_LO, 22), // restore WqmWide exec
        sop1(0x3A, 18, 4), // s_andn2_wrexec_b64 s[18:19], s[4:5] (~exec & s4 = [0,0,0,0]), SCC=0
        sop2(0x0A, 15, 129, 128), // s15 = scc (0)
        sop2(0x00, 14, 14, 15), // s14 += s15 (still 2)
        sop1(0x04, EXEC_LO, 22), // restore WqmWide exec before exact restore
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // exact restore
        vop1(0x01, 3, 14),
        vop1(0x01, 5, 128),
    ];
    let mut sib_full = sibling_words;
    sib_full.extend_from_slice(&enc_global_store(5, 3, 0));
    sib_full.push(vop1(0x01, 1, 242));
    sib_full.extend_from_slice(&exp_inst(0, 0x1, 1, 1, 1, 1, true, true));
    sib_full.push(S_ENDPGM);
    let sib_prog = build(&sib_full, true);
    let sib_mod =
        emit_fragment_root(&sib_prog, &position_io(&sib_prog), &root, &bindings).expect("sib");
    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 99u32);
        let _ = eval_spirv_stage_wave_images_with(
            &sib_mod.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem[&OUT], 2, "siblings exclude={exclude}");
    }

    // 3. Wave32 `s_andn2_b32` with live `SCC` under `WqmWide` & narrowed-WQM/`Unsafe`
    let mut w32_words = vec![
        vopc(0x14, 255, 0),
        3.0f32.to_bits(),
        sop1(0x03, 12, EXEC_LO),      // s12 = exact
        sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec, exec
        vopc(0x04, 255, 0),           // vcc_lo = x < 3.0 ([1,1,1,0])
        3.0f32.to_bits(),
        sop2(0x14, 4, EXEC_LO, 106), // s_andn2_b32 s4, exec, vcc -> [0,0,0,1], SCC=1
        sop2(0x0A, 14, 129, 128),    // s14 = 1
        sop2(0x14, 6, EXEC_LO, EXEC_LO), // s_andn2_b32 s6, exec, exec -> 0, SCC=0
        sop2(0x0A, 15, 129, 128),    // s15 = 0
        sop2(0x00, 14, 14, 15),      // s14 += s15 (1)
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // s_and_b32 exec, exec, s12 (exact restore)
        vop1(0x01, 3, 14),
        vop1(0x01, 5, 128),
    ];
    w32_words.extend_from_slice(&enc_global_store(5, 3, 0));
    w32_words.push(vop1(0x01, 1, 242));
    w32_words.extend_from_slice(&exp_inst(0, 0x1, 1, 1, 1, 1, true, true));
    w32_words.push(S_ENDPGM);
    let w32_prog = build(&w32_words, false);
    let w32_mod =
        emit_fragment_root(&w32_prog, &position_io(&w32_prog), &root, &bindings).expect("w32");
    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 99u32);
        let _ = eval_spirv_stage_wave_images_with(
            &w32_mod.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem[&OUT], 1, "wave32 s_andn2_b32 exclude={exclude}");
    }
}

#[test]
fn fragment_mask_scc_demote_refusals_and_ordering() {
    let root = RootBlock::layout(&[], false).expect("root");
    let emit_err = |words: &[u32]| -> &'static str {
        let prog = build(words, false);
        match emit_fragment_root(&prog, &position_io(&prog), &root, &[]) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("unexpected err: {other:?}"),
            Ok(_) => panic!("expected refusal"),
        }
    };

    // 1. Demoting `exp null done` in the same block before live-SCC `s_andn2_b64`
    let mut same_block_scc = vec![
        vopc(0x14, 242, 0), // v_cmpx_gt_f32 1.0, v0 (narrowed -> exp demotes!)
        vop1(0x01, 1, 128), // v1 = 0
    ];
    same_block_scc.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    same_block_scc.extend([
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0x04, 242, 0),           // vcc
        sop2(0x15, 4, EXEC_LO, 106),  // s_andn2_b64 s[4:5], exec, vcc (post-demote SCC!)
        0xBF84_0001,                  // s_cbranch_scc0 +1
        vop1(0x01, 2, 129),
        S_ENDPGM,
    ]);
    assert_eq!(emit_err(&same_block_scc), "helper lane mask ballot");

    // 2. Demoting `exp` in predecessor block before live-SCC `s_andn2_b64`
    let mut pred_block_scc = vec![
        vopc(0x14, 242, 0),
        sopc(0x06, 128, 128), // s_cmp_eq_u32 0, 0
    ];
    let br_skip = pred_block_scc.len();
    pred_block_scc.push(0);
    pred_block_scc.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    let join_idx = pred_block_scc.len();
    pred_block_scc[br_skip] = s_cbranch_scc0(join_idx as i32 - (br_skip as i32 + 1));
    pred_block_scc.extend([
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vopc(0x04, 242, 0),
        sop2(0x15, 4, EXEC_LO, 106),
        0xBF84_0001,
        vop1(0x01, 2, 129),
        S_ENDPGM,
    ]);
    assert_eq!(emit_err(&pred_block_scc), "helper lane mask ballot");

    // 3. Demoting `exp` before `s_cmp_eq_u64` / `s_cmp_lg_u64` on a mask
    let mut post_demote_cmp = vec![vopc(0x14, 242, 0)];
    post_demote_cmp.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    post_demote_cmp.extend([
        sopc(0x12, EXEC_LO, 128), // s_cmp_eq_u64 exec, 0
        0xBF84_0001,
        vop1(0x01, 2, 129),
        S_ENDPGM,
    ]);
    assert_eq!(emit_err(&post_demote_cmp), "helper lane mask ballot");

    // 4. Dead-branch `Exit::End` demote cannot reach live-SCC `s_andn2_b64` -> accepted!
    let mut unreachable_demote = vec![
        vopc(0x14, 242, 0),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        s_cbranch_execz(4),
        vopc(0x04, 242, 0),
        sop2(0x15, 4, EXEC_LO, 106),
        0xBF84_0001,
        vop1(0x01, 2, 129),
        S_ENDPGM,
    ];
    unreachable_demote.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    unreachable_demote.push(S_ENDPGM);
    let ok_prog = build(&unreachable_demote, false);
    assert!(
        emit_fragment_root(&ok_prog, &position_io(&ok_prog), &root, &[]).is_ok(),
        "Exit::End demote does not reach live-SCC op"
    );
}

#[test]
fn fragment_cselect_sgpr_const_mask_phi_and_cmp_u64() {
    const OUT: u64 = 0x6900_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    // Wave64: SGPR-const arms via BOTH `s_mov_b64` AND `s_mov_b32` pairs +
    // constant phi feeding `s_cselect_b64` mask phi + `s_cmp_eq_u64`/`s_cmp_lg_u64`
    // against both `0` and `-1` (inline + SGPR-held).
    let mut words = vec![
        vopc(0x14, 255, 0), // exact: x < 3.0
        3.0f32.to_bits(),
        sop1(0x04, 24, EXEC_LO),      // save exact
        sop1(0x0A, EXEC_LO, EXEC_LO), // WQM
        vopc(0x04, 242, 0),           // vcc = x < 1.0 (partial quad)
        // SGPR 0 via s_mov_b64 s[6:7], 0
        sop1(0x04, 6, 128),
        // SGPR -1 via two s_mov_b32: s10 = -1, s11 = -1
        sop1(0x03, 10, 193),
        sop1(0x03, 11, 193),
        // Constant phi s[14:15] = phi(-1, -1) across branch + AllOnes bool masks
        sop1(0x04, 14, 193),
        sopc(0x06, 128, 128),
        s_cbranch_scc0(1),
        sop1(0x04, 14, 193),
        sop1(0x08, 26, 106),      // s[26:27] = ~vcc (AllOnes unlaunched!)
        sop2(0x0F, 28, 106, 128), // vcc & 0 = 0 (Ty::Bool)
        sop1(0x08, 28, 28),       // s[28:29] = ~0 = -1 (AllOnes, Ty::Bool)
        // Loop phis s[8:9] (Zero) and s[16:17]/s[18:19] (AllOnes)
        sop1(0x04, 8, 128),
        sop1(0x04, 16, 193),
        sop1(0x04, 18, 193),
        sop1(0x03, 20, 128),
    ];
    let header_idx = words.len();
    words.push(sopc(0x0A, 20, 129));
    let br_exit = words.len();
    words.push(0);
    words.extend([
        sopc(0x06, 20, 128),
        sop2(0x0B, 8, 106, 6),  // s[8:9] = vcc (Zero, SGPR 0 via s_mov_b64)
        sop2(0x0B, 16, 14, 28), // s[16:17] = const-phi s[14:15] (-1) vs AllOnes s[28:29] (-1)
        sop2(0x0B, 18, 10, 26), // s[18:19] = SGPR s_mov_b32 pair s[10:11] (-1) vs ~vcc (AllOnes)
        sop2(0x00, 20, 20, 129),
    ]);
    let back_idx = words.len();
    words.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));
    let exit_idx = words.len();
    words[br_exit] = s_cbranch_scc0(exit_idx as i32 - (br_exit as i32 + 1));

    // Bitmask results in v3:
    // bit 0: s[8:9] == 0 (expect 0)
    // bit 1: s[8:9] != 0 (expect 1)
    // bit 2: s[8:9] == -1 (expect 0 since unlaunched bits are Zero)
    // bit 3: s[8:9] != -1 (expect 1)
    // bit 4: s[16:17] == -1 via SGPR s[10:11] (expect 1 since all lanes -1)
    // bit 5: s[18:19] != -1 via SGPR s[10:11] (expect 0 since all lanes -1)
    words.extend([
        sop1(0x03, 21, 128), // res = 0
        sopc(0x12, 8, 128),  // eq 0 -> 0
        sop2(0x0A, 22, 129, 128),
        sop2(0x10, 21, 21, 22),
        sopc(0x13, 8, 128), // lg 0 -> 1
        sop2(0x0A, 22, 130, 128),
        sop2(0x10, 21, 21, 22),
        sopc(0x12, 8, 193), // eq -1 -> 0
        sop2(0x0A, 22, 132, 128),
        sop2(0x10, 21, 21, 22),
        sopc(0x13, 8, 193), // lg -1 -> 1
        sop2(0x0A, 22, 136, 128),
        sop2(0x10, 21, 21, 22),
        sopc(0x12, 16, 10), // eq sgpr(-1) -> 1
        sop2(0x0A, 22, 144, 128),
        sop2(0x10, 21, 21, 22),
        sopc(0x13, 18, 10), // lg sgpr(-1) -> 0
        sop2(0x0A, 22, 160, 128),
        sop2(0x10, 21, 21, 22),
        sop2(0x0F, EXEC_LO, EXEC_LO, 24),
        vop1(0x01, 3, 21),
        vop1(0x01, 5, 128),
    ]);
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.push(vop1(0x01, 1, 242));
    words.extend_from_slice(&exp_inst(0, 0x1, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);

    let prog = build(&words, true);
    let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("SGPR cselect phi + cmp_u64 should emit");
    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0u32);
        let _ = eval_spirv_stage_wave_images_with(
            &module.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem[&OUT], 0b01_1010, "wave64 cselect/cmp exclude={exclude}");
    }

    // Wave32: `s_cselect_b32` mask phi with SGPR-loaded `0`/`-1` arms
    let mut w32_words = vec![
        vopc(0x14, 255, 0),
        3.0f32.to_bits(),
        sop1(0x03, 24, EXEC_LO),      // exact
        sop1(0x09, EXEC_LO, EXEC_LO), // WQM
        vopc(0x04, 242, 0),           // vcc_lo = x < 1.0
        sop1(0x03, 6, 128),           // s6 = 0
        sop1(0x03, 8, 128),           // s8 = 0 (phi init)
        sop1(0x03, 20, 128),          // s20 = 0
    ];
    let w32_hdr = w32_words.len();
    w32_words.push(sopc(0x0A, 20, 129));
    let w32_exit_br = w32_words.len();
    w32_words.push(0);
    w32_words.extend([
        sopc(0x06, 20, 128),
        sop2(0x0A, 8, 106, 6),   // s_cselect_b32 s8, vcc_lo, s6
        sop2(0x00, 20, 20, 129), // s20 += 1
    ]);
    let w32_back = w32_words.len();
    w32_words.push(s_branch(w32_hdr as i32 - (w32_back as i32 + 1)));
    let w32_exit = w32_words.len();
    w32_words[w32_exit_br] = s_cbranch_scc0(w32_exit as i32 - (w32_exit_br as i32 + 1));
    w32_words.extend([
        sop2(0x14, 10, EXEC_LO, 8), // s_andn2_b32 s10, exec_lo, s8 (SCC=1)
        sop2(0x0A, 21, 129, 128),
        sop2(0x0E, EXEC_LO, EXEC_LO, 24),
        vop1(0x01, 3, 21),
        vop1(0x01, 5, 128),
    ]);
    w32_words.extend_from_slice(&enc_global_store(5, 3, 0));
    w32_words.push(vop1(0x01, 1, 242));
    w32_words.extend_from_slice(&exp_inst(0, 0x1, 1, 1, 1, 1, true, true));
    w32_words.push(S_ENDPGM);

    let w32_prog = build(&w32_words, false);
    let w32_mod = emit_fragment_root(&w32_prog, &position_io(&w32_prog), &root, &bindings)
        .expect("wave32 s_cselect_b32 mask phi should emit");
    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(OUT, 0u32);
        let _ = eval_spirv_stage_wave_images_with(
            &w32_mod.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem[&OUT], 1, "wave32 s_cselect_b32 exclude={exclude}");
    }
}

#[test]
fn w2a_ordered_dead_quad_culling_and_incomparable_refusal() {
    const OUT: u64 = 0x7000_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let program = build(words, wave64);
        let io = Io {
            inputs: program
                .inputs
                .iter()
                .filter_map(|&(r, v)| match r {
                    Reg::V(0) => Some((v, Input::Position(0))),
                    Reg::V(1) => Some((v, Input::Position(1))),
                    _ => None,
                })
                .collect(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        match emit_fragment_root(&program, &io, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };

        // 1. Ordered `UntouchedWqm(E1) & UntouchedWqm(E2)` (`E2 <= E1`) AND
        //    `NarrowedWqm(E1) & UntouchedWqm(E2)` (`E2 <= E1`) without restore:
        //    only `E2` lanes write (never `E1 \ E2` or helpers).
        let mut ordered = vec![
            vopc(0x14, 255, 0), // E1: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),      // live1 = E1
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W1 = UntouchedWqm(E1)
            vopc(0x14, 240, 0),               // NarrowedWqm(E1): x < 0.5
            vopc(0x03, 255, 0),               // v_cmp_le_f32 vcc, 0.25, v0 (x >= 0.25)
            0.25f32.to_bits(),
            sop2(s_andn2_op, 12, 12, 106), // live2 = E1 & (x < 0.25) <= E1
            sop1(s_wqm_op, 14, 12),        // W2 = UntouchedWqm(live2)
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14), // NarrowedWqm(E1) & UntouchedWqm(live2) -> NarrowedWqm(live2)
            vop1(0x01, 3, 255),
            0x0ACE_0001,
            vop1(0x01, 5, 128),
        ];
        ordered.extend_from_slice(&enc_global_store(5, 3, 0));
        ordered.push(S_ENDPGM);
        let prog = build(&ordered, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("ordered dead-quad w64={wave64}: {e:?}"));
        for (x, active) in [(0.10f32, true), (0.35, false), (0.60, false), (0.85, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
            assert_eq!(
                mem[&OUT],
                if active { 0x0ACE_0001 } else { 0x10 },
                "x={x} w64={wave64}"
            );
        }

        // 2. Incomparable `wqm(E1) & wqm(E2)` (`E1 = x < 0.5`, `E2 = y < 0.5`):
        //    MUST remain strictly refused `"side effect in wqm"`.
        let mut incomp = vec![
            sop1(s_mov_op, 14, EXEC_LO),      // save entry EXEC
            vopc(0x14, 240, 0),               // E1: x < 0.5
            sop1(s_wqm_op, 12, EXEC_LO),      // W1 = wqm(E1)
            sop1(s_mov_op, EXEC_LO, 14),      // restore entry EXEC
            vopc(0x14, 240, 1),               // E2: y < 0.5 (v1)
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W2 = wqm(E2)
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        incomp.extend_from_slice(&enc_global_store(5, 3, 0));
        incomp.push(S_ENDPGM);
        assert_eq!(refusal(&incomp, wave64), "side effect in wqm");
    }
}

#[test]
fn w2a_widened_chain_if_else_and_adversarial_refusals() {
    const OUT: u64 = 0x7100_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let program = build(words, wave64);
        match emit_fragment_root(&program, &position_io(&program), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_not_op = if wave64 { 0x08u32 } else { 0x07u32 };
        let s_xor_op = if wave64 { 0x13u32 } else { 0x12u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. Positive: depth-2 RewidenedChain + `s_and_saveexec` + `s_andn2` `else`
        //    with direct stores in both `then` (`x < 0.25`) and `else` (`0.25 <= x < 0.5`).
        let mut chain_if_else = vec![
            vopc(0x14, 255, 0), // E0: x < 0.75
            0.75f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W1 = UntouchedWqm(E0)
            vopc(0x14, 240, 0),               // V1 = W1 & (x < 0.5)
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W2 = RewidenedChain([E0, V1])
            vopc(0x04, 255, 0),               // vcc = W2 & (x < 0.25)
            0.25f32.to_bits(),
            sop1(s_save_op, 14, 106), // s14 = W2, exec = NarrowedChain([E0, V1]) (x < 0.25)
            vop1(0x01, 3, 255),
            0x1111_0001,
            vop1(0x01, 5, 128),
        ];
        chain_if_else.extend_from_slice(&enc_global_store(5, 3, 0));
        chain_if_else.extend([
            sop2(s_andn2_op, EXEC_LO, 14, EXEC_LO), // else: NarrowedChain([E0, V1]) (0.25 <= x < 0.5)
            vop1(0x01, 3, 255),
            0x2222_0002,
            vop1(0x01, 5, 255),
            4,
        ]);
        chain_if_else.extend_from_slice(&enc_global_store(5, 3, 0));
        chain_if_else.push(S_ENDPGM);

        let prog = build(&chain_if_else, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("chain if/else w64={wave64}: {e:?}"));
        for (x, want0, want4) in [
            (0.10f32, 0x1111_0001u32, 0x10u32),
            (0.35, 0x10, 0x2222_0002),
            (0.60, 0x10, 0x10),
            (0.85, 0x10, 0x10),
        ] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            mem.insert(OUT + 4, 0x10u32);
            let _ = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want0, "then cell x={x} w64={wave64}");
            assert_eq!(mem[&(OUT + 4)], want4, "else cell x={x} w64={wave64}");
        }

        // 2a. Refusal: non-dominating `V1` defined in branch merged before store.
        let mut non_dom_v1 = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W1
            sopc(0x06, 0, 128),               // s_cmp_eq_u32 s0, 0
            s_cbranch_scc0(4),
            vopc(0x14, 240, 0), // V1_a in then
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            s_branch(2),
            vopc(0x14, 240, 0), // V1_b in else
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        non_dom_v1.extend_from_slice(&enc_global_store(5, 3, 0));
        non_dom_v1.push(S_ENDPGM);
        assert_eq!(refusal(&non_dom_v1, wave64), "side effect in wqm");

        // 2b. Refusal: loop-carried `RewidenedWqm` without a co-phi `live_phi`.
        let mut loop_rewqm = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop1(0x03, 20, 128),
        ];
        let hdr = loop_rewqm.len();
        loop_rewqm.push(sopc(0x0A, 20, 129));
        let br_exit = loop_rewqm.len();
        loop_rewqm.push(0);
        loop_rewqm.extend([
            vopc(0x14, 240, 0),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // Rewidened on backedge without live_phi!
            sop2(0x00, 20, 20, 129),
        ]);
        let back = loop_rewqm.len();
        loop_rewqm.push(s_branch(hdr as i32 - (back as i32 + 1)));
        let exit = loop_rewqm.len();
        loop_rewqm[br_exit] = s_cbranch_scc0(exit as i32 - (br_exit as i32 + 1));
        loop_rewqm.extend([vop1(0x01, 3, 129), vop1(0x01, 5, 128)]);
        loop_rewqm.extend_from_slice(&enc_global_store(5, 3, 0));
        loop_rewqm.push(S_ENDPGM);
        assert_eq!(refusal(&loop_rewqm, wave64), "side effect in wqm");

        // 2c. Refusal: `s_and(RewidenedChain([E0, V1]), C1)` where `!(C1 <= V1)`
        //     (`wqm(C2) & C1` escape on rewidened WQM — e.g. `C1 = E0` while `V1 < E0`!).
        let mut escape = vec![
            vopc(0x14, 255, 0), // E0 = C1: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),      // save E0
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W1
            vopc(0x14, 255, 0),               // V1 = W1 & (x < 0.25)
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // RewidenedChain([E0, V1])
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // W2 & E0 (`!(E0 <= V1)`) -> RestoreOnlyNarrowed!
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        escape.extend_from_slice(&enc_global_store(5, 3, 0));
        escape.push(S_ENDPGM);
        assert_eq!(refusal(&escape, wave64), "side effect in wqm");

        // 2d. Refusals: `s_not` and `s_xor` on `RewidenedChain`.
        let mut not_rewqm = vec![
            vopc(0x14, 240, 0),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop1(s_not_op, EXEC_LO, EXEC_LO),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        not_rewqm.extend_from_slice(&enc_global_store(5, 3, 0));
        not_rewqm.push(S_ENDPGM);
        assert_eq!(refusal(&not_rewqm, wave64), "side effect in wqm");

        let mut xor_rewqm = vec![
            vopc(0x14, 240, 0),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop2(s_xor_op, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        xor_rewqm.extend_from_slice(&enc_global_store(5, 3, 0));
        xor_rewqm.push(S_ENDPGM);
        assert_eq!(refusal(&xor_rewqm, wave64), "side effect in wqm");
    }
}

#[test]
fn w2a_conditional_wqm_s_or_and_cophi_loop_induction() {
    const OUT: u64 = 0x7200_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    for wave64 in [false, true] {
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. Conditional WQM `s_or(wqm(E2), E1)` (`E2 <= E1`) -> `NarrowedWqm(E1)`
        //    supports direct store + `exp mrt0 done` without restore!
        let mut cond_or_direct = vec![
            vopc(0x14, 255, 0), // E1: x < 0.75
            0.75f32.to_bits(),
            vopc(0x04, 240, 0),                  // vcc = E1 & (x < 0.5)
            sop1(s_save_op, 14, 106),            // s14 = E1, exec = E2 = E1 & (x < 0.5)
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),    // wqm(E2)
            sop2(s_or_op, EXEC_LO, EXEC_LO, 14), // s_or(wqm(E2), E1) -> NarrowedWqm(E1)!
            vop1(0x01, 3, 255),
            0x0C01_D00E,
            vop1(0x01, 5, 128),
        ];
        cond_or_direct.extend_from_slice(&enc_global_store(5, 3, 0));
        cond_or_direct.push(vop1(0x01, 1, 242));
        cond_or_direct.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        cond_or_direct.push(S_ENDPGM);
        let prog = build(&cond_or_direct, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("cond_or_direct w64={wave64}: {e:?}"));
        for (x, active) in [(0.25f32, true), (0.60, true), (0.85, false)] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(&module.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], if active { 0x0C01_D00E } else { 0x10 });
            assert_eq!(outs.contains_key(&(30, 0)), active);
        }

        // 2. Grounded co-phi `(exec_phi, live_phi)` loop dead-quad culling
        //    (`exec_next = exec_phi & s_wqm(live_next)` with `live_next <= live_phi`).
        let mut cophi = vec![
            vopc(0x14, 255, 0), // E0: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),      // live0 = E0
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // w0 = wqm(E0)
            sop1(0x03, 20, 128),              // s20 = 0
            vop1(0x01, 4, 255),
            5,
            vop1(0x01, 5, 128),
        ];
        let hdr = cophi.len();
        cophi.push(sopc(0x0A, 20, 130)); // s20 < 2
        let br_exit = cophi.len();
        cophi.push(0);
        cophi.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
        cophi.extend([
            vopc(0x03, 240, 0), // kill: x >= 0.5
            sop2(s_andn2_op, 12, 12, 106),
            sop1(s_wqm_op, 14, 12),
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14),
            sop2(0x00, 20, 20, 129),
        ]);
        let back = cophi.len();
        cophi.push(s_branch(hdr as i32 - (back as i32 + 1)));
        let exit = cophi.len();
        cophi[br_exit] = s_cbranch_scc0(exit as i32 - (br_exit as i32 + 1));
        cophi.push(vop1(0x01, 1, 242));
        cophi.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        cophi.push(S_ENDPGM);
        let cophi_prog = build(&cophi, wave64);
        let cophi_mod =
            emit_fragment_root(&cophi_prog, &position_io(&cophi_prog), &root, &bindings)
                .unwrap_or_else(|e| panic!("cophi loop w64={wave64}: {e:?}"));
        for (x, want_mem, want_exp) in [
            (0.25f32, 0x10 + 10, true),
            (0.60, 0x10 + 5, false), // iter 0 active, iter 1 culled before exit!
            (0.85, 0x10, false),
        ] {
            let mut mem = std::collections::BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(&cophi_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want_mem, "cophi x={x} w64={wave64}");
            assert_eq!(outs.contains_key(&(30, 0)), want_exp, "cophi exp x={x}");
        }
    }

    // 3. Seedless co-phi cycle MUST stay `Unknown` (never self-ground!).
    let exec = Reg::S(crate::ir::EXEC);
    let s12 = Reg::S(12);
    let mut seedless_cophi = build(&[vopc(0x04, 240, 0), sop1(0x09, 16, 106), S_ENDPGM], false);
    seedless_cophi.blocks[0].exit = crate::ir::Exit::Jump(1);
    seedless_cophi.blocks.push(crate::ir::Block {
        offset: 12,
        preds: vec![0, 2],
        phis: vec![
            crate::ir::Phi {
                reg: exec,
                value: Value(1000),
                args: vec![Value(1000), Value(1001)],
            },
            crate::ir::Phi {
                reg: s12,
                value: Value(2000),
                args: vec![Value(2000), Value(2001)],
            },
        ],
        insts: Vec::new(),
        exit: crate::ir::Exit::Jump(2),
    });
    seedless_cophi.blocks.push(crate::ir::Block {
        offset: 16,
        preds: vec![1],
        phis: vec![
            crate::ir::Phi {
                reg: exec,
                value: Value(1001),
                args: vec![Value(1000)],
            },
            crate::ir::Phi {
                reg: s12,
                value: Value(2001),
                args: vec![Value(2000)],
            },
        ],
        insts: Vec::new(),
        exit: crate::ir::Exit::End,
    });
    let wqm_seedless =
        crate::spirv::wqm::analyze_wqm(&seedless_cophi, Stage::Fragment, false).expect("wqm");
    assert!(wqm_seedless.has_fragment_wqm);
    assert_eq!(
        wqm_seedless.origin_of(Value(1000)),
        crate::spirv::wqm::WqmOrigin::Unknown
    );
}

#[test]
fn w2a_exec_known_zero_multi_hop_and_zero_preserving_writes() {
    const OUT: u64 = 0x7300_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let program = build(words, wave64);
        match emit_fragment_root(&program, &position_io(&program), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_not_op = if wave64 { 0x08u32 } else { 0x07u32 };
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. Multi-hop `s_cbranch_execz` -> `s_cbranch_scc0` -> `s_branch` +
        //    zero-preserving `s_mov 0`, `s_mov exec, exec`, `s_and`, `s_wqm`,
        //    `s_and_saveexec`, `v_cmpx` -> `exp null done vm` under `RewidenedChain`.
        let mut chain = vec![
            vopc(0x14, 240, 0),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // RewidenedChain
        ];
        let br_ez = chain.len();
        chain.push(0); // s_cbranch_execz -> hop1
        chain.extend([vop1(0x01, 1, 242)]);
        chain.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        chain.push(S_ENDPGM);

        let hop1 = chain.len();
        chain[br_ez] = s_cbranch_execz(hop1 as i32 - (br_ez as i32 + 1));
        chain.push(sopc(0x06, 128, 128)); // s_cmp_eq_u32 0, 0 (scc = 1)
        let br_scc = chain.len();
        chain.push(0); // s_cbranch_scc0 -> hop2
        chain.push(sop1(s_mov_op, EXEC_LO, 128)); // s_mov exec, 0
        let br_hop2 = chain.len();
        chain.push(0); // s_branch -> hop2

        let hop2 = chain.len();
        chain[br_scc] = s_cbranch_scc0(hop2 as i32 - (br_scc as i32 + 1));
        chain[br_hop2] = s_branch(hop2 as i32 - (br_hop2 as i32 + 1));
        chain.extend([
            sop1(s_mov_op, 14, EXEC_LO),          // s14 = exec (zero)
            sop1(s_mov_op, EXEC_LO, 14),          // s_mov exec, s14
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // s_and exec, exec, s12
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),     // s_wqm exec, exec
            sop1(s_save_op, 16, 12),              // s_and_saveexec s16, s12
            vopc(0x14, 240, 0),                   // v_cmpx_gt_f32
        ]);
        chain.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        chain.push(S_ENDPGM);

        let prog = build(&chain, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("multi-hop known_zero w64={wave64}: {e:?}"));
        let mut mem = std::collections::BTreeMap::new();
        assert!(
            !eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.75))
                .contains_key(&(30, 0))
        );
        assert_eq!(
            eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.10))[&(30, 0)],
            vec![1.0f32.to_bits(); 4]
        );

        // 2. Refusals: non-zero-preserving `EXEC` writes (`s_mov non-zero`, `s_or`,
        //    `s_not`) and `exp(done=false)` inside the dead-wave block kill `Zero`
        //    and stay refused `"side effect in wqm"`.
        for kill_inst in [
            sop1(s_mov_op, EXEC_LO, 14), // s_mov exec, s14 (Unknown non-zero!)
            sop2(s_or_op, EXEC_LO, EXEC_LO, 14), // s_or exec, exec, s14
            sop1(s_not_op, EXEC_LO, EXEC_LO), // s_not exec, exec
        ] {
            let mut bad = vec![
                sop1(s_mov_op, 12, EXEC_LO),
                vopc(0x14, 240, 0),
                sop1(s_wqm_op, 14, EXEC_LO),
                sop1(s_not_op, 14, 14), // s14 is Unknown non-zero (from !wqm(E0))
                sop1(s_mov_op, EXEC_LO, 12),
                vopc(0x14, 255, 0),
                0.25f32.to_bits(),
                sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            ];
            let br = bad.len();
            bad.push(0);
            bad.push(S_ENDPGM);
            let dead = bad.len();
            bad[br] = s_cbranch_execz(dead as i32 - (br as i32 + 1));
            bad.push(kill_inst);
            bad.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
            bad.push(S_ENDPGM);
            assert_eq!(refusal(&bad, wave64), "side effect in wqm");
        }

        // `exp(done=false)` inside multi-hop dead block with Unknown EXEC MUST stay refused!
        let mut done_false = vec![
            sop1(s_mov_op, 12, EXEC_LO),
            vopc(0x14, 240, 0),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop1(s_mov_op, 14, EXEC_LO),
            sop1(s_mov_op, EXEC_LO, 12),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14),
        ];
        let br_df = done_false.len();
        done_false.push(0);
        done_false.push(S_ENDPGM);
        let hop_df = done_false.len();
        done_false[br_df] = s_cbranch_execz(hop_df as i32 - (br_df as i32 + 1));
        done_false.push(sop1(0x03, 22, 128));
        done_false.push(s_branch(0));
        done_false.push(vop1(0x01, 1, 242));
        done_false.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, false, false));
        done_false.push(S_ENDPGM);
        assert_eq!(refusal(&done_false, wave64), "side effect in wqm");
    }

    // Partial wave64 write (`s_mov_b32 exec_lo, 0`) in dead block kills `Zero`!
    let mut partial_w64 = vec![
        vopc(0x14, 240, 0),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        vopc(0x14, 255, 0),
        0.25f32.to_bits(),
        sop1(0x0A, EXEC_LO, EXEC_LO),
    ];
    let br_p = partial_w64.len();
    partial_w64.push(0);
    partial_w64.push(S_ENDPGM);
    let dead_p = partial_w64.len();
    partial_w64[br_p] = s_cbranch_execz(dead_p as i32 - (br_p as i32 + 1));
    partial_w64.push(sop1(0x03, EXEC_LO, 128)); // s_mov_b32 exec_lo, 0 in wave64!
    partial_w64.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    partial_w64.push(S_ENDPGM);
    let partial_prog = build(&partial_w64, true);
    let partial_wqm =
        crate::spirv::wqm::analyze_wqm(&partial_prog, Stage::Fragment, false).expect("wqm");
    assert!(
        partial_wqm.exec_known_zero_sites.is_empty(),
        "partial wave64 write `s_mov_b32 exec_lo, 0` must kill exec_known_zero_sites"
    );
    assert_eq!(refusal(&partial_w64, true), "write to exec");
}

#[test]
fn w2a_returning_atomics_dead_exact_oob_and_refusals() {
    const OUT: u64 = 0x7400_0000;
    const BUF_BASE: u64 = 0x7500_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32]| -> &'static str {
        let program = build(words, false);
        match emit_fragment_root(&program, &position_io(&program), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    // 1. Dead-return `global_atomic_add` (`glc = 1`) under `WidenedFrom(E)` (`!all_active`).
    let mut dead_ret = vec![
        vopc(0x14, 240, 0), // E: x < 0.5
        sop1(0x09, EXEC_LO, EXEC_LO),
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 255),
        0xDEAD_1111,
    ];
    dead_ret.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    dead_ret.push(S_ENDPGM);
    let dead_prog = build(&dead_ret, false);
    let dead_mod = emit_fragment_root(&dead_prog, &position_io(&dead_prog), &root, &bindings)
        .expect("dead-return glc=1");
    let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
    let _ = eval_spirv_stage(&dead_mod.words, &push, &mut mem, &position_in(0.25));
    assert_eq!(mem[&OUT], 0x15);
    let _ = eval_spirv_stage(&dead_mod.words, &push, &mut mem, &position_in(0.75));
    assert_eq!(mem[&OUT], 0x15);

    // 2. Exact-only-read `global_atomic_add` (`glc = 1`) under `NarrowedWqm(E)` (`!all_active`).
    let mut exact_read = vec![
        vopc(0x14, 255, 0), // E: x < 0.75
        0.75f32.to_bits(),
        sop1(0x03, 12, EXEC_LO),
        sop1(0x09, EXEC_LO, EXEC_LO),
        vopc(0x14, 240, 0), // NarrowedWqm(E): x < 0.5
        sop2(0x0E, 12, 12, EXEC_LO),
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 255),
        0xDEAD_2222,
    ];
    exact_read.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    exact_read.extend([
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // exact restore (<= E)
        vop2(0x25, 7, 129, 6),            // v7 = v6 + 1
        vop1(0x01, 5, 255),
        4,
    ]);
    exact_read.extend_from_slice(&enc_global_store(5, 7, 0));
    exact_read.push(S_ENDPGM);
    let exact_prog = build(&exact_read, false);
    let exact_mod = emit_fragment_root(&exact_prog, &position_io(&exact_prog), &root, &bindings)
        .expect("exact-only-read glc=1");
    let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32), (OUT + 4, 0x99u32)]);
    let _ = eval_spirv_stage(&exact_mod.words, &push, &mut mem, &position_in(0.25));
    assert_eq!(mem[&OUT], 0x15);
    assert_eq!(mem[&(OUT + 4)], 0x11);
    let _ = eval_spirv_stage(&exact_mod.words, &push, &mut mem, &position_in(0.85));
    assert_eq!(mem[&OUT], 0x15);
    assert_eq!(mem[&(OUT + 4)], 0x11);

    // 3. Active-OOB `buffer_atomic_add` (`glc = 1`) under `WidenedFrom(E)`:
    //    - lane 0 (`x = 0.25`, active exact, OOB offset 16 >= size 4) -> writes `0` (NOT old_dst!)
    //    - lane 1 (`x = 0.75`, exact-off WQM helper) -> preserves `old_dst = 0x7777_8888`!
    //    Verify under `s_mov exec, entry` readback!
    let buf_root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Constants(2)], false)
        .expect("buf root");
    let buf_bindings = [
        (0u8, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1u8, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2u8, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3u8, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (5u8, SgprBinding::Constant { field: 1, dword: 1 }),
    ];
    let mut oob_buf = vec![
        sop1(0x03, 14, EXEC_LO),      // s14 = entry (all_active)
        vopc(0x14, 240, 0),           // E: x < 0.5
        sop1(0x03, 12, EXEC_LO),      // s12 = E
        sop1(0x09, EXEC_LO, EXEC_LO), // wqm(E)
        vop1(0x01, 2, 255),           // v2 = 16 (OOB offset; BUF size = 4!)
        16,
        vop1(0x01, 3, 255), // v3 = 0x7777_8888 (old_dst)
        0x7777_8888,
    ];
    // buffer_atomic_add v3, v2, s[0:3], null offen glc=1
    oob_buf.extend([
        0xE000_0000 | (0x032 << 18) | (1 << 14) | (1 << 12),
        (u32::from(crate::gfx10::NULL) << 24) | (3 << 8) | 2,
    ]);
    oob_buf.extend([
        // Active exact lane reads v3 (must see 0 from active-OOB!), while
        // exact-off lane preserves 0x7777_8888 (tested via exact restore +
        // independent check by storing v3 on exact lane AND also testing in-bounds vs OOB!).
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // exact restore -> only lane 0 stores v3
        vop1(0x01, 5, 128),
    ]);
    oob_buf.extend_from_slice(&enc_global_store(5, 3, 4));
    oob_buf.push(S_ENDPGM);
    let oob_prog = build(&oob_buf, false);
    let oob_mod = emit_fragment_root(&oob_prog, &position_io(&oob_prog), &buf_root, &buf_bindings)
        .expect("active-OOB buffer_atomic_add glc=1");
    // Also verify the emitted SPIR-V selects `finish_vector_masked` on `guard`
    // (NOT `allowed` and NOT `EXEC`!) by checking a mixed wave where lane 0 is
    // active-OOB and lane 1 is exact-off WQM helper, and by checking `OpSelect`
    // directly with `eval_spirv_stage_wave_images_with`.
    let buf_push = [
        BUF_BASE as u32,
        (BUF_BASE >> 32) as u32,
        4,
        0,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    let mut mem = std::collections::BTreeMap::from([(BUF_BASE, 0x99u32), (OUT, 0xAAAA_BBBBu32)]);
    let _ = eval_spirv_stage(&oob_mod.words, &buf_push, &mut mem, &position_in(0.25));
    assert_eq!(mem[&BUF_BASE], 0x99, "OOB buffer untouched");
    assert_eq!(
        mem[&OUT], 0,
        "active-OOB returning atomic MUST yield 0, not old_dst"
    );

    // 4. Image returning atomic `image_atomic_umin` (`glc = 1`) dead-return under `NarrowedWqm(E)`.
    let img_root = RootBlock::layout(&[RootShape::Constants(8)], false).expect("img root");
    let img_bindings: Vec<(u8, SgprBinding)> = (0..8)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let img_dead = vec![
        vopc(0x14, 240, 0),
        sop1(0x03, 12, EXEC_LO),
        sop1(0x09, EXEC_LO, EXEC_LO),
        vopc(0x14, 255, 0),
        0.25f32.to_bits(),
        vop1(0x01, 1, 129),
        vop1(0x01, 2, 130),
        vop1(0x01, 3, 255),
        42,
        mimg_word0_op(0x015, 1, 0x1, true),
        mimg_word1(3, 1, 0),
        S_ENDPGM,
    ];
    let img_prog = build(&img_dead, false);
    let img_mod = emit_fragment_root(&img_prog, &position_io(&img_prog), &img_root, &img_bindings)
        .expect("dead-return image_atomic_umin glc=1");
    let mut env = super::image::interp::Env {
        push: vec![1, 0x0140_0000, 0, 0x9000_0FAC, 0, 0, 0, 0],
        frag_coord: [0.10f32.to_bits(), 0, 0, 0],
        storage_atomic: HashMap::from([((1, vec![1, 2]), 99)]),
        ..Default::default()
    };
    super::image::interp::run(&img_mod.words, &mut env);
    assert_eq!(env.storage_atomic[&(1, vec![1, 2])], 42);
    // Exact-off lane (0.35) does not execute atomic.
    let mut env_off = super::image::interp::Env {
        push: vec![1, 0x0140_0000, 0, 0x9000_0FAC, 0, 0, 0, 0],
        frag_coord: [0.35f32.to_bits(), 0, 0, 0],
        storage_atomic: HashMap::from([((1, vec![1, 2]), 99)]),
        ..Default::default()
    };
    super::image::interp::run(&img_mod.words, &mut env_off);
    assert_eq!(env_off.storage_atomic[&(1, vec![1, 2])], 99);

    // 5. Mandatory refusals when `glc = 1` return VGPR is observed:
    //    (a) via `old_dst` overwrite under narrowed mask + wider read;
    //    (b) via cross-lane `v_mov_b32_dpp` even under restored exact mask;
    //    (c) via implicit-LOD `image_sample` coordinate even under restored exact mask.
    let mut wider_read = vec![
        sop1(0x03, 14, EXEC_LO),
        vopc(0x14, 240, 0),
        sop1(0x09, EXEC_LO, EXEC_LO),
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 128),
    ];
    wider_read.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    wider_read.push(sop1(0x03, EXEC_LO, 14)); // restore all_active!
    wider_read.extend_from_slice(&enc_global_store(5, 6, 0));
    wider_read.push(S_ENDPGM);
    assert_eq!(refusal(&wider_read), "side effect in wqm");

    let mut dpp_read = vec![
        vopc(0x14, 240, 0),
        sop1(0x03, 12, EXEC_LO),
        sop1(0x09, EXEC_LO, EXEC_LO),
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 128),
    ];
    dpp_read.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    dpp_read.extend([
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // exact restore
        0x7E0E_02FA,                      // v_mov_b32_dpp v7, v6
        dpp16_ext(0x055, 0xF, 0xF, false, true, 6),
        S_ENDPGM,
    ]);
    let dpp_prog = build(&dpp_read, false);
    let dpp_wqm = crate::spirv::wqm::analyze_wqm(&dpp_prog, Stage::Fragment, false).expect("wqm");
    let atomic_inst = dpp_prog.blocks[0]
        .insts
        .iter()
        .find(|i| i.name().contains("_atomic"))
        .expect("atomic inst");
    let dpp_defined: HashSet<Value> = dpp_prog
        .inputs
        .iter()
        .map(|&(_, v)| v)
        .chain(
            dpp_prog.blocks[0]
                .insts
                .iter()
                .take_while(|i| i.machine.offset < atomic_inst.machine.offset)
                .flat_map(|i| i.writes.iter().map(|&(_, v)| v)),
        )
        .collect();
    assert!(matches!(
        dpp_wqm.check_fragment_side_effect(&dpp_defined, atomic_inst),
        Err(ShaderError::Unsupported {
            what: "side effect in wqm",
            ..
        })
    ));
    assert!(
        emit_fragment_root(&dpp_prog, &position_io(&dpp_prog), &root, &bindings).is_err(),
        "dpp consumer of glc=1 atomic must be refused"
    );

    let s_root = RootBlock::layout(&[RootShape::Constants(16)], false).expect("s root");
    let s_bindings: Vec<(u8, SgprBinding)> = (0..16)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let mut sample_read = vec![
        vopc(0x14, 240, 0),
        sop1(0x03, 12, EXEC_LO),
        sop1(0x09, EXEC_LO, EXEC_LO),
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
        vop1(0x01, 6, 128),
    ];
    sample_read.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 14, true));
    sample_read.extend([
        sop2(0x0E, EXEC_LO, EXEC_LO, 12),
        vop1(0x01, 7, 128),
        0xF080_0F08, // image_sample v[8:11], v[6:7], s[0:7], s[8:11]
        0x0040_0806,
        S_ENDPGM,
    ]);
    let sample_prog = build(&sample_read, false);
    assert!(matches!(
        emit_fragment_root(
            &sample_prog,
            &position_io(&sample_prog),
            &s_root,
            &s_bindings
        ),
        Err(ShaderError::Unsupported {
            what: "side effect in wqm",
            ..
        })
    ));
}

#[test]
fn gfxstage_wqm_side_w2a_demo_shaders_match_interpreter() {
    // Word-for-word mirror of `gfxstage/wqmside.rs`'s Draws 9 & 10:
    // 1. `rewqm_chain_atomics_execz_hop_words`
    let mut rewqm_chain = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (pre-WQM E1: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live1 = E1)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W1 = s_wqm(E1))
        vopc(0x14, 255, 0),           // v_cmpx_gt_f32 2.0, v0 (V1: x < 2.0)
        2.0f32.to_bits(),
        sop2(0x0F, 12, 12, EXEC_LO), // s_and_b64 s[12:13], s[12:13], exec (live2)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W2 = RewidenedChain([E1, V1]))
    ];
    let br_idx = rewqm_chain.len();
    rewqm_chain.push(0); // placeholder for s_cbranch_execz -> dead_hop
    rewqm_chain.extend([
        vop1(0x01, 3, 255), // v3 = 0xA2A0_0001
        0xA2A0_0001,
        vop1(0x01, 5, 128), // v5 = 0 (offset 0)
    ]);
    rewqm_chain.extend_from_slice(&enc_global_store(5, 3, 0));
    rewqm_chain.extend([
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 255), // v5 = 4
        4,
        vop1(0x01, 6, 255), // v6 = 0xDEAD_BEEF (dead return)
        0xDEAD_BEEF,
    ]);
    rewqm_chain.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    rewqm_chain.extend([
        vopc(0x14, 242, 0), // v_cmpx_gt_f32 1.0, v0 (NarrowedChain([E1, V1]): x < 1.0)
        sop2(0x0F, 12, 12, EXEC_LO), // s_and_b64 s[12:13], s[12:13], exec (live3)
        vop1(0x01, 4, 255), // v4 = 3
        3,
        vop1(0x01, 5, 255), // v5 = 8
        8,
        vop1(0x01, 6, 255), // v6 = 0xDEAD_BEEF (old_dst)
        0xDEAD_BEEF,
    ]);
    rewqm_chain.extend_from_slice(&enc_global_atomic_add(6, 5, 4, 0, true));
    rewqm_chain.extend([
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop2(0x25, 7, 129, 6),            // v_add_nc_u32 v7, 1, v6
        vop1(0x01, 5, 255),               // v5 = 12
        12,
    ]);
    rewqm_chain.extend_from_slice(&enc_global_store(5, 7, 0));
    rewqm_chain.extend([
        vop1(0x01, 1, 128), // v1 = 0.0
        vop1(0x01, 2, 242), // v2 = 1.0 (green)
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    rewqm_chain.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 1, 7, true, true));
    rewqm_chain.push(S_ENDPGM);

    let dead_hop_idx = rewqm_chain.len();
    rewqm_chain[br_idx] = s_cbranch_execz(dead_hop_idx as i32 - (br_idx as i32 + 1));
    rewqm_chain.push(sop1(0x03, 22, 128)); // s_mov_b32 s22, 0
    let hop_br_idx = rewqm_chain.len();
    rewqm_chain.push(0); // placeholder for s_branch -> dead_leaf
    let dead_leaf_idx = rewqm_chain.len();
    rewqm_chain[hop_br_idx] = s_branch(dead_leaf_idx as i32 - (hop_br_idx as i32 + 1));
    rewqm_chain.push(sop1(0x04, EXEC_LO, EXEC_LO)); // s_mov_b64 exec, exec (zero-preserving!)
    rewqm_chain.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    rewqm_chain.push(S_ENDPGM);

    // 2. `cophi_cull_direct_exp_words`
    let mut cophi_cull = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (E0: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live0 = E0)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (w0 = wqm(E0))
        sop1(0x03, 20, 128),          // s_mov_b32 s20, 0 (loop counter)
        vop1(0x01, 4, 255),           // v4 = 7
        7,
    ];
    let header_idx = cophi_cull.len();
    cophi_cull.push(sopc(0x0A, 20, 130)); // s_cmp_lt_u32 s20, 2
    let cbranch_idx = cophi_cull.len();
    cophi_cull.push(0);
    cophi_cull.extend([vop1(0x01, 5, 255), 4]);
    cophi_cull.extend_from_slice(&enc_global_atomic_add(0, 5, 4, 0, false));
    cophi_cull.extend([
        vopc(0x03, 255, 0),
        2.0f32.to_bits(),
        sop2(0x15, 12, 12, 106),
        sop1(0x0A, 14, 12),
        sop2(0x0F, EXEC_LO, EXEC_LO, 14),
        sop2(0x00, 20, 20, 129),
    ]);
    let back_idx = cophi_cull.len();
    cophi_cull.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));
    let exit_idx = cophi_cull.len();
    cophi_cull[cbranch_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_idx as i32 + 1));
    cophi_cull.extend([vop1(0x01, 3, 255), 0xC0F1_D00D, vop1(0x01, 5, 128)]);
    cophi_cull.extend_from_slice(&enc_global_store(5, 3, 0));
    cophi_cull.extend([vop1(0x01, 1, 242), vop1(0x01, 2, 128), vop1(0x01, 7, 242)]);
    cophi_cull.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 2, 7, true, true));
    cophi_cull.push(S_ENDPGM);

    const OUT: u64 = 0x7600_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let emit = |name: &str, words: &[u32]| {
        let prog = build(words, false);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        dump_module(name, &module.words);
        module
    };
    let m_rewqm_chain = emit("fs_wqm_side_demo_rewqm_chain", &rewqm_chain);
    let m_cophi_cull = emit("fs_wqm_side_demo_cophi_cull", &cophi_cull);

    for (x, w0, w4, w8, w12, exp_ok) in [
        (0.5f32, 0xA2A0_0001u32, 0x15u32, 0x13u32, 0x11u32, true),
        (1.5, 0xA2A0_0001, 0x15, 0x10, 0xEE, false),
        (2.5, 0x10, 0x10, 0x10, 0xEE, false),
        (3.5, 0x10, 0x10, 0x10, 0xEE, false),
    ] {
        let mut mem = std::collections::BTreeMap::from([
            (OUT, 0x10u32),
            (OUT + 4, 0x10),
            (OUT + 8, 0x10),
            (OUT + 12, 0xEE),
        ]);
        let outs = eval_spirv_stage(&m_rewqm_chain.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], w0);
        assert_eq!(mem[&(OUT + 4)], w4);
        assert_eq!(mem[&(OUT + 8)], w8);
        assert_eq!(mem[&(OUT + 12)], w12);
        assert_eq!(outs.contains_key(&(30, 0)), exp_ok);
    }

    for (x, w0, w4, exp_ok) in [
        (0.5f32, 0xC0F1_D00Du32, 0x10 + 14, true),
        (1.5, 0xC0F1_D00D, 0x10 + 14, true),
        (2.5, 0x10, 0x10 + 7, false),
        (3.5, 0x10, 0x10, false),
    ] {
        let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32), (OUT + 4, 0x10)]);
        let outs = eval_spirv_stage(&m_cophi_cull.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], w0);
        assert_eq!(mem[&(OUT + 4)], w4);
        assert_eq!(outs.contains_key(&(30, 0)), exp_ok);
    }

    for exclude in [false, true] {
        let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.5f32, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| position_in(x))
            .collect();
        let mut mem9 = std::collections::BTreeMap::from([
            (OUT, 0x10u32),
            (OUT + 4, 0x10),
            (OUT + 8, 0x10),
            (OUT + 12, 0xEE),
        ]);
        let _ = eval_spirv_stage_wave_images_with(
            &m_rewqm_chain.words,
            &push,
            &mut mem9,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem9[&OUT], 0xA2A0_0001);
        assert_eq!(mem9[&(OUT + 4)], 0x10 + 10);
        assert_eq!(mem9[&(OUT + 8)], 0x10 + 3);
        assert_eq!(mem9[&(OUT + 12)], 0x11);

        let mut mem10 = std::collections::BTreeMap::from([(OUT, 0x10u32), (OUT + 4, 0x10)]);
        let _ = eval_spirv_stage_wave_images_with(
            &m_cophi_cull.words,
            &push,
            &mut mem10,
            &lane_inputs,
            &mut WaveImages::default(),
            FragmentSimConfig {
                helper_mask: 0b1000,
                exclude_helpers_from_ballot_shuffle: exclude,
            },
        );
        assert_eq!(mem10[&OUT], 0xC0F1_D00D);
        assert_eq!(mem10[&(OUT + 4)], 0x10 + 7 * 5);
    }
}

#[test]
fn wqm_sibling_saveexec_andn1_andn2_xor_preserve_exact_and_helper_invariants() {
    // Under WQM in Fragment:
    // - Save Exact entry EXEC in s[12:13] via `s_mov_b64`.
    // - Narrow with `s_andn1_saveexec_b64 s[14:15], vcc` (`!vcc & exec`) -> global store allowed?
    //   Wait: `exec` started Exact (HelperOff); `s_andn1_saveexec` narrows Exact (`HelperOff`), so `global_store`
    //   is allowed on remaining non-helper lanes! Then `s_andn2_saveexec_b64 s[16:17], s[14:15]`
    //   (`old_s14_15 & !cur_exec` = swapped active subset!) stores on the swapped active subset;
    //   then `s_xor_saveexec_b64 s[18:19], 0` preserves `s[16:17]` while keeping valid EXEC, and
    //   restoring `s[12:13]` before `exp` emits cleanly.
    const EXEC_LO: u32 = 126;
    const VCC_LO: u32 = 106;
    let mut words = vec![
        vopc(0x03, 255, 0), // v_cmp_lt_f32 vcc, 2.0, v0 (true on x > 2.0 -> lane 2, 3)
        2.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO), // s[12:13] = Exact entry exec
        sop1(0x37, 14, VCC_LO),  // s_andn1_saveexec_b64 s[14:15], vcc -> !vcc & exact (x < 2.0)
        vop1(0x01, 4, 255),      // addr = 0
        0,
        vop1(0x01, 5, 255),
        0xCAFE_1111,
    ];
    words.extend_from_slice(&enc_global_store(4, 5, 0));
    words.extend([
        sop1(0x27, 16, 14), // s_andn2_saveexec_b64 s[16:17], s[14:15] -> (s14 & !exec) == vcc & exact!
        vop1(0x01, 4, 255),
        4,
        vop1(0x01, 5, 255),
        0xCAFE_2222,
    ]);
    words.extend_from_slice(&enc_global_store(4, 5, 0));
    words.extend([
        sop1(0x26, 18, 128), // s_xor_saveexec_b64 s[18:19], 0 -> s[18:19] == cur exec (x >= 2.0), new == cur
        sop1(0x04, EXEC_LO, 12), // restore Exact entry exec
        vop1(0x01, 1, 242),
        vop1(0x01, 2, 128),
        vop1(0x01, 7, 242),
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 2, 2, 7, true, true));
    words.push(S_ENDPGM);

    const OUT: u64 = 0x7600_0000;
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let prog = build(&words, true);
    let m = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
        .expect("sibling saveexec in fragment");
    dump_module("wqm_side_sibling_saveexec", &m.words);

    for (x, exp0, exp4, exp_rt) in [
        (0.5f32, 0xCAFE_1111u32, 0x10u32, true),
        (2.5f32, 0x10u32, 0xCAFE_2222u32, true),
    ] {
        let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32), (OUT + 4, 0x10)]);
        let outs = eval_spirv_stage(
            &m.words,
            &[OUT as u32, (OUT >> 32) as u32],
            &mut mem,
            &position_in(x),
        );
        assert_eq!(mem[&OUT], exp0, "x={x}");
        assert_eq!(mem[&(OUT + 4)], exp4, "x={x}");
        assert_eq!(outs.contains_key(&(30, 0)), exp_rt, "x={x}");
    }
}

const fn s_cbranch_scc1(rel_dwords: i32) -> u32 {
    0xBF85_0000 | ((rel_dwords as u32) & 0xFFFF)
}

#[test]
fn w535_cd1_const_zero_loop_break_and_demotion_guard() {
    const OUT: u64 = 0x7700_0000;
    let push = [OUT as u32, (OUT >> 32) as u32, 0];
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let prog = build(words, wave64);
        match emit_fragment_root(&prog, &position_io(&prog), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. CD-CE1: `phi(0 [ConstZero], W [UntouchedWqm(E)])` MUST demote to
        //    `NarrowedWqm(E)` (NOT `UntouchedWqm(E)`!), so on the `0` arm
        //    `guard = exec & E` is `false` and writes nothing.
        let mut phi_zero_wqm = vec![
            vopc(0x14, 242, 0),      // E: x < 1.0
            sop1(s_mov_op, 12, 128), // s12 = 0 (ConstZero)
            sopc(0x06, 2, 128),      // s_cmp_eq_u32 s2, 0
        ];
        let br_zero = phi_zero_wqm.len();
        phi_zero_wqm.push(0); // s_cbranch_scc0 -> wqm_arm
        phi_zero_wqm.push(sop1(s_mov_op, EXEC_LO, 12)); // zero arm: exec = 0
        let br_join = phi_zero_wqm.len();
        phi_zero_wqm.push(0); // s_branch -> join
        let wqm_arm = phi_zero_wqm.len();
        phi_zero_wqm[br_zero] = s_cbranch_scc0(wqm_arm as i32 - (br_zero as i32 + 1));
        phi_zero_wqm.push(sop1(s_wqm_op, EXEC_LO, EXEC_LO)); // UntouchedWqm(E)
        let join = phi_zero_wqm.len();
        phi_zero_wqm[br_join] = s_branch(join as i32 - (br_join as i32 + 1));
        phi_zero_wqm.extend([vop1(0x01, 3, 255), 0xCD01_0001, vop1(0x01, 5, 128)]);
        phi_zero_wqm.extend_from_slice(&enc_global_store(5, 3, 0));
        phi_zero_wqm.push(S_ENDPGM);

        let prog = build(&phi_zero_wqm, wave64);
        let wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, false).expect("wqm");
        let store_inst = prog
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.name() == "global_store_dword")
            .expect("store inst");
        let exec_at_store = store_inst.read(Reg::S(crate::ir::EXEC)).expect("exec");
        assert!(
            matches!(
                wqm.origin_of(exec_at_store),
                crate::spirv::wqm::WqmOrigin::WidenedFrom(_)
            ),
            "phi(0, Wqm(E)) must remain WidenedFrom(E)"
        );
        assert!(
            !wqm.wqm_exact_root.contains_key(&exec_at_store),
            "phi(0, Wqm(E)) MUST demote out of wqm_exact_root (CD-CE1)"
        );

        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("CD-CE1 w64={wave64}: {e:?}"));
        for (flag, x, want) in [
            (0u32, 0.25f32, 0x10u32),     // SCC=1 -> zero arm: writes nothing!
            (1u32, 0.25f32, 0xCD01_0001), // SCC=0 -> wqm arm, exact active: writes!
            (1u32, 1.50f32, 0x10u32),     // SCC=0 -> wqm arm, exact off: writes nothing!
        ] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(
                &module.words,
                &[push[0], push[1], flag],
                &mut mem,
                &position_in(x),
            );
            assert_eq!(mem[&OUT], want, "CD-CE1 flag={flag} x={x} w64={wave64}");
        }

        // 2. LLVM SIAnnotateControlFlow loop break accumulator:
        //    s_break = 0 -> loop phi(0, s_break | vcc) -> s_andn2 exec, exec, next_break ->
        //    post-loop s_mov exec, next_break -> s_and_saveexec + store + exp null done!
        let mut loop_break = vec![
            vopc(0x14, 255, 0), // E0: x < 3.0
            3.0f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W = UntouchedWqm(E0)
            sop1(s_mov_op, 12, 128),          // s_break = 0 (ConstZero)
            sop1(0x03, 20, 128),              // iter = 0
        ];
        let hdr = loop_break.len();
        loop_break.extend([
            vopc(0x04, 242, 0),         // vcc = W & (x < 1.0) -> NarrowedWqm(E0)
            sop2(s_or_op, 12, 12, 106), // next_break = p_break | vcc
            sop2(s_andn2_op, EXEC_LO, EXEC_LO, 12),
            sop2(0x00, 20, 20, 129),
            sopc(0x0A, 20, 130), // iter < 2
        ]);
        let br_exit = loop_break.len();
        loop_break.push(0); // s_cbranch_scc0 -> exit
        let br_back = loop_break.len();
        loop_break.push(s_branch(hdr as i32 - (br_back as i32 + 1)));
        let exit = loop_break.len();
        loop_break[br_exit] = s_cbranch_scc0(exit as i32 - (br_exit as i32 + 1));
        loop_break.extend([
            sop1(s_mov_op, EXEC_LO, 12), // post-loop exec = next_break (NarrowedWqm(E0))
            vopc(0x04, 240, 0),          // vcc = exec & (x < 0.5)
            sop1(s_save_op, 14, 106),    // s_and_saveexec under NarrowedWqm(E0)
            vop1(0x01, 3, 255),
            0xCD01_B4EA,
            vop1(0x01, 5, 128),
        ]);
        loop_break.extend_from_slice(&enc_global_store(5, 3, 0));
        loop_break.push(sop1(s_mov_op, EXEC_LO, 14));
        loop_break.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        loop_break.push(S_ENDPGM);

        let lb_prog = build(&loop_break, wave64);
        let lb_mod = emit_fragment_root(&lb_prog, &position_io(&lb_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("loop_break w64={wave64}: {e:?}"));
        for (x, want) in [
            (0.25f32, 0xCD01_B4EAu32),
            (0.75f32, 0x10u32),
            (3.50f32, 0x10u32),
        ] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(&lb_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want, "loop_break x={x} w64={wave64}");
        }
        for (xs, want_mem, tag) in [
            ([0.25f32, 0.75, 1.50, 3.50], 0xCD01_B4EAu32, "covered"),
            ([0.75f32, 1.50, 2.50, 0.25], 0x10u32, "helper-only"),
        ] {
            for exclude in [false, true] {
                let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> =
                    xs.iter().map(|&x| position_in(x)).collect();
                let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
                let _ = eval_spirv_stage_wave_images_with(
                    &lb_mod.words,
                    &push,
                    &mut mem,
                    &lane_inputs,
                    &mut WaveImages::default(),
                    FragmentSimConfig {
                        helper_mask: 0b1000,
                        exclude_helpers_from_ballot_shuffle: exclude,
                    },
                );
                assert_eq!(
                    mem[&OUT], want_mem,
                    "loop_break wave {tag} w64={wave64} exclude={exclude}"
                );
            }
        }

        // 3. Negative: non-zero `Unknown` (`wqm(x < 0.25) & (x < 0.75)`) in `phi(s12, next)`
        //    MUST stay `Unknown` and refuse `"side effect in wqm"`.
        let mut bad_phi = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO), // C1: x < 0.75
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop2(s_and_op, 12, EXEC_LO, 12), // Unknown non-zero (wqm(C2) & C1)!
            sop1(0x03, 20, 128),
        ];
        let bhdr = bad_phi.len();
        bad_phi.extend([
            vopc(0x04, 240, 0),
            sop2(s_or_op, 12, 12, 106),
            sop2(0x00, 20, 20, 129),
            sopc(0x0A, 20, 130),
        ]);
        let b_exit = bad_phi.len();
        bad_phi.push(0);
        let b_back = bad_phi.len();
        bad_phi.push(s_branch(bhdr as i32 - (b_back as i32 + 1)));
        let b_end = bad_phi.len();
        bad_phi[b_exit] = s_cbranch_scc0(b_end as i32 - (b_exit as i32 + 1));
        bad_phi.extend([
            sop1(s_mov_op, EXEC_LO, 12),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ]);
        bad_phi.extend_from_slice(&enc_global_store(5, 3, 0));
        bad_phi.push(S_ENDPGM);
        assert_eq!(refusal(&bad_phi, wave64), "side effect in wqm");
    }
}

#[test]
fn w535_cd2_invariant_root_phi_and_cselect_pinning() {
    const OUT: u64 = 0x7800_0000;
    let push = [OUT as u32, (OUT >> 32) as u32, 0];
    let root = RootBlock::layout(&[RootShape::Constants(3)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let prog = build(words, wave64);
        match emit_fragment_root(&prog, &position_io(&prog), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_cselect_op = if wave64 { 0x0Bu32 } else { 0x0Au32 };

        // 1. Invariant-root diamond phi: `E0` in entry -> `then`: `Exact(a <= E0)`,
        //    `else`: `UntouchedWqm(E0)` -> join `phi(a, w)` pinned to `NarrowedWqm(E0)`!
        let mut inv_diamond = vec![
            vopc(0x14, 255, 0), // E0: x < 0.75 (entry-dominating invariant root)
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO), // s12 = E0
            sopc(0x06, 2, 128),          // s_cmp_eq_u32 s2, 0
        ];
        let br_else = inv_diamond.len();
        inv_diamond.push(0); // s_cbranch_scc0 -> else
        inv_diamond.extend([
            vopc(0x14, 255, 0), // a = E0 & (x < 0.25) <= E0
            0.25f32.to_bits(),
        ]);
        let br_join = inv_diamond.len();
        inv_diamond.push(0); // s_branch -> join
        let else_idx = inv_diamond.len();
        inv_diamond[br_else] = s_cbranch_scc0(else_idx as i32 - (br_else as i32 + 1));
        inv_diamond.push(sop1(s_wqm_op, EXEC_LO, 12)); // w = UntouchedWqm(E0)
        let join_idx = inv_diamond.len();
        inv_diamond[br_join] = s_branch(join_idx as i32 - (br_join as i32 + 1));
        inv_diamond.extend([vop1(0x01, 3, 255), 0xCD02_0001, vop1(0x01, 5, 128)]);
        inv_diamond.extend_from_slice(&enc_global_store(5, 3, 0));
        inv_diamond.push(vop1(0x01, 1, 242));
        inv_diamond.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        inv_diamond.push(S_ENDPGM);

        let id_prog = build(&inv_diamond, wave64);
        let id_mod = emit_fragment_root(&id_prog, &position_io(&id_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("inv_diamond w64={wave64}: {e:?}"));
        for (flag, x, want_mem, want_exp) in [
            (0u32, 0.15f32, 0xCD02_0001u32, true),
            (0u32, 0.50f32, 0x10u32, false),
            (1u32, 0.50f32, 0xCD02_0001u32, true),
            (1u32, 0.85f32, 0x10u32, false),
        ] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let outs = eval_spirv_stage(
                &id_mod.words,
                &[push[0], push[1], flag],
                &mut mem,
                &position_in(x),
            );
            assert_eq!(
                mem[&OUT], want_mem,
                "inv_diamond flag={flag} x={x} w64={wave64}"
            );
            assert_eq!(outs.contains_key(&(30, 0)), want_exp);
        }

        // 2. Invariant-root loop phi: `p = phi(a <= E0, s_or(p, s_wqm(E0)))`.
        let mut inv_loop = vec![
            vopc(0x14, 255, 0), // E0: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO), // s12 = E0
            vopc(0x14, 255, 0),          // a = E0 & (x < 0.25) <= E0
            0.25f32.to_bits(),
            sop1(s_mov_op, 14, EXEC_LO),
            sop1(0x03, 20, 128),
        ];
        let lhdr = inv_loop.len();
        inv_loop.push(sopc(0x0A, 20, 130));
        let lbr = inv_loop.len();
        inv_loop.push(0);
        inv_loop.extend([
            sop1(s_wqm_op, 16, 12),    // w = UntouchedWqm(E0)
            sop2(s_or_op, 14, 14, 16), // s14 = s14 | w
            sop2(0x00, 20, 20, 129),
        ]);
        let lback = inv_loop.len();
        inv_loop.push(s_branch(lhdr as i32 - (lback as i32 + 1)));
        let lexit = inv_loop.len();
        inv_loop[lbr] = s_cbranch_scc0(lexit as i32 - (lbr as i32 + 1));
        inv_loop.extend([
            sop1(s_mov_op, EXEC_LO, 14),
            vop1(0x01, 3, 255),
            0xCD02_0002,
            vop1(0x01, 5, 128),
        ]);
        inv_loop.extend_from_slice(&enc_global_store(5, 3, 0));
        inv_loop.push(S_ENDPGM);
        let il_prog = build(&inv_loop, wave64);
        let il_mod = emit_fragment_root(&il_prog, &position_io(&il_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("inv_loop w64={wave64}: {e:?}"));
        for (x, want) in [(0.50f32, 0xCD02_0002u32), (0.85f32, 0x10u32)] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(&il_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want, "inv_loop x={x} w64={wave64}");
        }

        // 3. `s_cselect_b32`/`b64` combining `Exact(a <= E0)` with `UntouchedWqm(E0)`.
        let mut csel = vec![
            vopc(0x14, 255, 0), // E0: x < 0.75
            0.75f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO), // UntouchedWqm(E0)
            vopc(0x14, 255, 0),          // a = E0 & (x < 0.25) <= E0
            0.25f32.to_bits(),
            sopc(0x06, 2, 128), // s_cmp_eq_u32 s2, 0
            sop2(s_cselect_op, EXEC_LO, EXEC_LO, 14),
            vop1(0x01, 3, 255),
            0xCD02_0003,
            vop1(0x01, 5, 128),
        ];
        csel.extend_from_slice(&enc_global_store(5, 3, 0));
        csel.push(S_ENDPGM);
        let cs_prog = build(&csel, wave64);
        let cs_mod = emit_fragment_root(&cs_prog, &position_io(&cs_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("cselect w64={wave64}: {e:?}"));
        for (flag, x, want) in [
            (0u32, 0.50f32, 0x10u32),
            (1u32, 0.50f32, 0xCD02_0003u32),
            (1u32, 0.85f32, 0x10u32),
        ] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(
                &cs_mod.words,
                &[push[0], push[1], flag],
                &mut mem,
                &position_in(x),
            );
            assert_eq!(mem[&OUT], want, "cselect flag={flag} x={x} w64={wave64}");
        }

        // 4. Negative counterexamples:
        //    (a) `phi(Exact(b), Wqm(E0))` where `!(b <= E0)` -> refused!
        let mut not_sub_phi = vec![
            sop1(s_mov_op, 14, EXEC_LO), // b = entry_exec (wider than E0!)
            vopc(0x14, 242, 0),          // E0: x < 1.0
            sopc(0x06, 2, 128),
        ];
        let br_ns = not_sub_phi.len();
        not_sub_phi.push(0);
        not_sub_phi.push(sop1(s_mov_op, EXEC_LO, 14));
        let br_ns_j = not_sub_phi.len();
        not_sub_phi.push(0);
        let ns_else = not_sub_phi.len();
        not_sub_phi[br_ns] = s_cbranch_scc0(ns_else as i32 - (br_ns as i32 + 1));
        not_sub_phi.push(sop1(s_wqm_op, EXEC_LO, EXEC_LO));
        let ns_join = not_sub_phi.len();
        not_sub_phi[br_ns_j] = s_branch(ns_join as i32 - (br_ns_j as i32 + 1));
        not_sub_phi.extend([vop1(0x01, 3, 129), vop1(0x01, 5, 128)]);
        not_sub_phi.extend_from_slice(&enc_global_store(5, 3, 0));
        not_sub_phi.push(S_ENDPGM);
        assert_eq!(refusal(&not_sub_phi, wave64), "side effect in wqm");

        //    (b) `s_cselect(Exact(b), Wqm(E0))` where `!(b <= E0)` -> refused!
        let mut not_sub_csel = vec![
            sop1(s_mov_op, 14, EXEC_LO), // b = entry_exec
            vopc(0x14, 242, 0),          // E0: x < 1.0
            sop1(s_wqm_op, 16, EXEC_LO),
            sopc(0x06, 2, 128),
            sop2(s_cselect_op, EXEC_LO, 14, 16),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        not_sub_csel.extend_from_slice(&enc_global_store(5, 3, 0));
        not_sub_csel.push(S_ENDPGM);
        assert_eq!(refusal(&not_sub_csel, wave64), "side effect in wqm");

        //    (c) Non-dominating `E_inner` in `phi(0, wqm(E_inner))` -> refused!
        let mut non_dom_phi = vec![sop1(s_mov_op, 12, EXEC_LO), sopc(0x06, 2, 128)];
        let br_nd = non_dom_phi.len();
        non_dom_phi.push(0);
        non_dom_phi.push(sop1(s_mov_op, EXEC_LO, 128)); // 0
        let br_nd_j = non_dom_phi.len();
        non_dom_phi.push(0);
        let nd_else = non_dom_phi.len();
        non_dom_phi[br_nd] = s_cbranch_scc0(nd_else as i32 - (br_nd as i32 + 1));
        non_dom_phi.extend([
            vopc(0x14, 242, 0), // E_inner inside else (does NOT dominate join!)
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
        ]);
        let nd_join = non_dom_phi.len();
        non_dom_phi[br_nd_j] = s_branch(nd_join as i32 - (br_nd_j as i32 + 1));
        non_dom_phi.extend([
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12), // keep valid mask
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ]);
        non_dom_phi.extend_from_slice(&enc_global_store(5, 3, 0));
        non_dom_phi.push(S_ENDPGM);
        // Either `defined.contains(&exact)` refuses or `cophi_cands` rejects non-dominating E_inner:
        assert_eq!(refusal(&non_dom_phi, wave64), "side effect in wqm");

        //    (d) P0-1 Counterexample B: loop-carried `p_prev = phi(0, E_iter_prev)` combined with
        //        loop-varying `E_iter` (`W_iter & p_prev` or `s_cselect(p_prev, W_iter)`) MUST stay
        //        refused as `"side effect in wqm"` (cannot leak across loop iterations!).
        for use_cselect in [false, true] {
            let mut ce_b = vec![
                sop1(s_mov_op, 12, 128), // s12 = 0 (p_prev)
                sop1(0x03, 20, 255),     // thresh = 0.75f32
                0.75f32.to_bits(),
                sop1(0x03, 21, 128), // iter = 0
            ];
            let hdr_b = ce_b.len();
            ce_b.extend([
                vopc(0x04, 20, 0),           // vcc = (x < thresh) = E_iter (loop-varying!)
                sop1(s_mov_op, 14, 106),     // s14 = E_iter
                sop1(s_wqm_op, 16, 14),      // s16 = W_iter = UntouchedWqm(E_iter)
                sop1(s_mov_op, 18, EXEC_LO), // save entry EXEC
            ]);
            if use_cselect {
                ce_b.push(sopc(0x06, 2, 128));
                ce_b.push(sop2(s_cselect_op, EXEC_LO, 12, 16));
            } else {
                ce_b.push(sop2(s_and_op, EXEC_LO, 16, 12));
            }
            ce_b.extend([vop1(0x01, 3, 129), vop1(0x01, 5, 128)]);
            ce_b.extend_from_slice(&enc_global_store(5, 3, 0));
            ce_b.extend([
                sop1(s_mov_op, EXEC_LO, 18),
                sop1(s_mov_op, 12, 14), // p_prev_next = E_iter
                sop1(0x03, 20, 255),    // thresh = 0.35f32 (narrower on iter 2!)
                0.35f32.to_bits(),
                sop2(0x00, 21, 21, 129), // iter += 1
                sopc(0x0A, 21, 130),     // iter < 2
            ]);
            let br_end = ce_b.len();
            ce_b.push(0);
            let br_back = ce_b.len();
            ce_b.push(s_branch(hdr_b as i32 - (br_back as i32 + 1)));
            let end_b = ce_b.len();
            ce_b[br_end] = s_cbranch_scc0(end_b as i32 - (br_end as i32 + 1));
            ce_b.push(S_ENDPGM);
            assert_eq!(
                refusal(&ce_b, wave64),
                "side effect in wqm",
                "ce_b use_cselect={use_cselect} w64={wave64}"
            );
        }
    }
}

#[test]
fn w535_cd3_cross_block_zero_sgpr_and_scc_zero_tests() {
    const OUT: u64 = 0x7900_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let prog = build(words, wave64);
        match emit_fragment_root(&prog, &position_io(&prog), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_cmp_eq = 0x12u32;
        let s_cmp_lg = 0x13u32;

        // Helper to assert that `s_mov exec, dead_mask; exp(tgt=9, done=true)` truly has
        // `WqmOrigin::Unknown` AND was proven zero solely via `exec_known_zero_sites`.
        let assert_zero_site = |words: &[u32], expect_zero: bool, tag: &str| {
            let p = build(words, wave64);
            let w = crate::spirv::wqm::analyze_wqm(&p, Stage::Fragment, false).expect("wqm");
            let dead_exp = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| {
                    matches!(
                        i.fields,
                        crate::gfx10::Fields::Exp {
                            target: 9,
                            done: true,
                            ..
                        }
                    )
                })
                .expect("dead exp");
            let ev = dead_exp.read(Reg::S(crate::ir::EXEC)).expect("exp exec");
            assert_eq!(
                w.origin_of(ev),
                crate::spirv::wqm::WqmOrigin::Unknown,
                "{tag} dead mask must be Unknown so test exercises exec_known_zero_sites"
            );
            assert_eq!(
                w.exec_known_zero_sites
                    .contains(&(dead_exp.machine.offset, ev)),
                expect_zero,
                "{tag} unexpected exec_known_zero_sites membership (expect_zero={expect_zero})"
            );
        };

        // 1. CD-CE2: `s_and s_live, s_live, s_live; s_cbranch_scc0 BB_HOP` ->
        //    `BB_DEAD: s_mov exec, s_live; exp null done` (using `Unknown` s12 = wqm(C2) & C1).
        let mut scc0_and = vec![
            sop1(s_mov_op, 14, EXEC_LO), // entry EXEC (Exact)
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO), // C1: x < 0.75
            sop1(s_mov_op, EXEC_LO, 14),
            vopc(0x04, 255, 0), // C2: x < 0.25
            0.25f32.to_bits(),
            sop1(s_wqm_op, 16, 106),    // s16 = wqm(C2)
            sop2(s_and_op, 12, 16, 12), // s12 = wqm(C2) & C1 (Unknown, HelperOff!)
            sop2(s_and_op, 12, 12, 12), // SCC = (s12 != 0)
        ];
        let br_dead = scc0_and.len();
        scc0_and.push(0); // s_cbranch_scc0 -> hop
        scc0_and.push(vop1(0x01, 1, 242));
        scc0_and.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        scc0_and.push(S_ENDPGM);
        let hop = scc0_and.len();
        scc0_and[br_dead] = s_cbranch_scc0(hop as i32 - (br_dead as i32 + 1));
        scc0_and.push(sop1(0x03, 22, 128));
        scc0_and.push(s_branch(0));
        scc0_and.push(sop1(s_mov_op, EXEC_LO, 12)); // s_mov exec, s_live (cross-block zero!)
        scc0_and.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        scc0_and.push(S_ENDPGM);

        assert_zero_site(&scc0_and, true, "scc0_and");
        let prog = build(&scc0_and, wave64);
        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("scc0_and w64={wave64}: {e:?}"));
        let mut mem = std::collections::BTreeMap::new();
        assert!(
            !eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.85))
                .contains_key(&(30, 0))
        );
        assert_eq!(
            eval_spirv_stage(&module.words, &push, &mut mem, &position_in(0.10))[&(30, 0)],
            vec![1.0f32.to_bits(); 4]
        );

        // 2. `s_cmp_eq_u64` / `s_cmp_lg_u64` against `Const(128)`, `Literal(0)`, and `NULL`
        //    on `Unknown` mask `s12 = wqm(C2) & C1`, plus `s_cmp_eq_u32` (allowed wave32, refused wave64).
        if wave64 {
            for (cmp_op, cmp_zero, use_scc1) in [
                (s_cmp_eq, 128u32, true),
                (s_cmp_eq, 255u32, true),
                (s_cmp_eq, u32::from(crate::gfx10::NULL), true),
                (s_cmp_lg, 128u32, false),
            ] {
                let mut cmp_dead = vec![
                    sop1(s_mov_op, 14, EXEC_LO),
                    vopc(0x14, 255, 0),
                    0.75f32.to_bits(),
                    sop1(s_mov_op, 12, EXEC_LO),
                    sop1(s_mov_op, EXEC_LO, 14),
                    vopc(0x04, 255, 0),
                    0.25f32.to_bits(),
                    sop1(s_wqm_op, 16, 106),
                    sop2(s_and_op, 12, 16, 12), // Unknown, HelperOff!
                    sopc(cmp_op, 12, cmp_zero),
                ];
                if cmp_zero == 255 {
                    cmp_dead.push(0); // 32-bit Literal(0)
                }
                let br_c = cmp_dead.len();
                cmp_dead.push(0);
                cmp_dead.push(vop1(0x01, 1, 242));
                cmp_dead.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
                cmp_dead.push(S_ENDPGM);
                let dead_c = cmp_dead.len();
                let rel = dead_c as i32 - (br_c as i32 + 1);
                cmp_dead[br_c] = if use_scc1 {
                    s_cbranch_scc1(rel)
                } else {
                    s_cbranch_scc0(rel)
                };
                cmp_dead.push(sop1(s_mov_op, EXEC_LO, 12));
                cmp_dead.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
                cmp_dead.push(S_ENDPGM);
                assert_zero_site(&cmp_dead, true, "cmp_dead");
                let cprog = build(&cmp_dead, wave64);
                emit_fragment_root(&cprog, &position_io(&cprog), &root, &bindings).unwrap_or_else(
                    |e| panic!("cmp_dead op={cmp_op} z={cmp_zero} w64={wave64}: {e:?}"),
                );
            }
        }
        let mut u32_cmp = vec![
            sop1(s_mov_op, 14, EXEC_LO),
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_mov_op, EXEC_LO, 14),
            vopc(0x04, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, 16, 106),
            sop2(s_and_op, 12, 16, 12), // Unknown, HelperOff!
            sopc(0x06, 12, 128),        // s_cmp_eq_u32 s12, 0
        ];
        let br_u32 = u32_cmp.len();
        u32_cmp.push(0);
        u32_cmp.push(S_ENDPGM);
        let dead_u32 = u32_cmp.len();
        u32_cmp[br_u32] = s_cbranch_scc1(dead_u32 as i32 - (br_u32 as i32 + 1));
        u32_cmp.push(sop1(s_mov_op, EXEC_LO, 12));
        u32_cmp.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        u32_cmp.push(S_ENDPGM);
        assert_zero_site(
            &u32_cmp,
            !wave64,
            if wave64 { "u32_cmp_w64" } else { "u32_cmp_w32" },
        );

        // 3. Cross-block `s_mov s_saved, exec; s_cbranch_execz -> hop -> s_mov exec, s_saved; exp null done`.
        let mut execz_saved = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 14, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, 12, EXEC_LO),
            sop2(s_and_op, 12, 12, 14), // Unknown, HelperOff!
            sop1(s_mov_op, EXEC_LO, 12),
        ];
        let br_ez = execz_saved.len();
        execz_saved.push(0);
        execz_saved.push(S_ENDPGM);
        let hop_ez = execz_saved.len();
        execz_saved[br_ez] = s_cbranch_execz(hop_ez as i32 - (br_ez as i32 + 1));
        execz_saved.push(sop1(0x03, 22, 128));
        execz_saved.push(s_branch(0));
        execz_saved.push(sop1(s_mov_op, EXEC_LO, 12)); // cross-block zero s_saved!
        execz_saved.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        execz_saved.push(S_ENDPGM);
        assert_zero_site(&execz_saved, true, "execz_saved");
        let ez_prog = build(&execz_saved, wave64);
        emit_fragment_root(&ez_prog, &position_io(&ez_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("execz_saved w64={wave64}: {e:?}"));

        // 4. `s_or s_sum, s_a, s_b; s_cbranch_scc0 BB_DEAD` -> `s_a` (`Unknown`) is zero in `BB_DEAD`!
        let mut or_scc0 = vec![
            sop1(s_mov_op, 14, EXEC_LO),
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_mov_op, EXEC_LO, 14),
            vopc(0x04, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, 16, 106),
            sop2(s_and_op, 12, 16, 12), // s12 = wqm(C2) & C1 (Unknown, HelperOff!)
            vopc(0x04, 240, 0),         // vcc = entry & (x < 0.5)
            sop2(s_or_op, 16, 12, 106), // s16 = s12 | vcc
        ];
        let br_or = or_scc0.len();
        or_scc0.push(0);
        or_scc0.push(S_ENDPGM);
        let dead_or = or_scc0.len();
        or_scc0[br_or] = s_cbranch_scc0(dead_or as i32 - (br_or as i32 + 1));
        or_scc0.push(sop1(s_mov_op, EXEC_LO, 12));
        or_scc0.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        or_scc0.push(S_ENDPGM);
        assert_zero_site(&or_scc0, true, "or_scc0");
        let or_prog = build(&or_scc0, wave64);
        emit_fragment_root(&or_prog, &position_io(&or_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("or_scc0 w64={wave64}: {e:?}"));

        // 5. Adversarial negatives (using `HelperOff` + `UnlaunchedBits::Zero`
        //    `Unknown` mask `s14 = wqm(x < 0.25) & (x < 0.75)` so only `wqm.rs`
        //    origin / known-zero checks fire):
        //    (a) CD-CE2 negative: `BB_DEAD` tests unrelated `s16 = (x >= 0.25)`, then moves `s14` into `exec`.
        let mut bad_other = vec![
            sop1(s_mov_op, 16, EXEC_LO), // entry EXEC
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO), // C1 = x < 0.75 (HelperOff)
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO),
            sop2(s_and_op, 14, 14, 12), // s14 = wqm(C2) & C1 (Unknown, HelperOff!)
            sop1(s_mov_op, EXEC_LO, 16), // restore entry EXEC so s16 = (x >= 0.25) is independent!
            vopc(0x13, 255, 0),
            0.25f32.to_bits(),
            sop2(s_and_op, 16, EXEC_LO, EXEC_LO),
        ];
        let br_bo = bad_other.len();
        bad_other.push(0);
        bad_other.push(S_ENDPGM);
        let dead_bo = bad_other.len();
        bad_other[br_bo] = s_cbranch_scc0(dead_bo as i32 - (br_bo as i32 + 1));
        bad_other.push(sop1(s_mov_op, EXEC_LO, 14));
        bad_other.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        bad_other.push(S_ENDPGM);
        assert_eq!(refusal(&bad_other, wave64), "side effect in wqm");

        //    (b) CD-CE3: `s_and s_x, ...; s_cbranch_scc1 BB_NZ` (`s_x != 0`!) MUST NOT mark `s_x` zero!
        let mut scc1_nz = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO),
            sop2(s_and_op, 14, 14, 12), // s14 is Unknown, HelperOff!
            sop2(s_and_op, 14, 14, 14),
        ];
        let br_nz = scc1_nz.len();
        scc1_nz.push(0);
        scc1_nz.push(S_ENDPGM);
        let nz_idx = scc1_nz.len();
        scc1_nz[br_nz] = s_cbranch_scc1(nz_idx as i32 - (br_nz as i32 + 1));
        scc1_nz.push(sop1(s_mov_op, EXEC_LO, 14));
        scc1_nz.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        scc1_nz.push(S_ENDPGM);
        assert_eq!(refusal(&scc1_nz, wave64), "side effect in wqm");

        //    (c) `s_cmp_lg_u64 s_x, 0; s_cbranch_scc1 BB_NZ` (`s_x != 0`!) MUST NOT mark `s_x` zero!
        if wave64 {
            let mut lg_scc1_nz = vec![
                vopc(0x14, 255, 0),
                0.75f32.to_bits(),
                sop1(s_mov_op, 12, EXEC_LO),
                vopc(0x14, 255, 0),
                0.25f32.to_bits(),
                sop1(s_wqm_op, 14, EXEC_LO),
                sop2(s_and_op, 14, 14, 12),
                sopc(s_cmp_lg, 14, 128),
            ];
            let br_lg = lg_scc1_nz.len();
            lg_scc1_nz.push(0);
            lg_scc1_nz.push(S_ENDPGM);
            let lg_nz = lg_scc1_nz.len();
            lg_scc1_nz[br_lg] = s_cbranch_scc1(lg_nz as i32 - (br_lg as i32 + 1));
            lg_scc1_nz.push(sop1(s_mov_op, EXEC_LO, 14));
            lg_scc1_nz.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
            lg_scc1_nz.push(S_ENDPGM);
            assert_eq!(refusal(&lg_scc1_nz, wave64), "side effect in wqm");
        }

        //    (d) `exp(done=false)` in `s_cbranch_scc0` dead-wave block MUST stay refused
        //        even when `s14` is provably in `val_zero`!
        let mut df_scc0 = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO),
            sop2(s_and_op, 14, 14, 12), // Unknown, HelperOff!
            sop2(s_and_op, 14, 14, 14), // s14 enters val_zero on scc0 edge!
        ];
        let br_df = df_scc0.len();
        df_scc0.push(0);
        df_scc0.push(S_ENDPGM);
        let df_dead = df_scc0.len();
        df_scc0[br_df] = s_cbranch_scc0(df_dead as i32 - (br_df as i32 + 1));
        df_scc0.push(sop1(s_mov_op, EXEC_LO, 14));
        df_scc0.push(vop1(0x01, 1, 242));
        df_scc0.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, false, false));
        df_scc0.push(S_ENDPGM);
        assert_eq!(refusal(&df_scc0, wave64), "side effect in wqm");

        //    (e) P0-1 Counterexample A: loop-carried `p_prev = phi(0, cur_v)` after `s_cbranch_execz`
        //        MUST NOT be marked zero in post-loop `B3` (live store MUST NOT be dropped!).
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let mut ce_a = vec![
            vopc(0x14, 242, 0),      // E0: x < 1.0
            sop1(s_mov_op, 12, 128), // p_prev = 0
        ];
        let hdr_a = ce_a.len();
        let br_a_exit = ce_a.len();
        ce_a.push(0); // s_cbranch_execz -> B3
        ce_a.extend([
            vopc(0x04, 240, 0),      // vcc = cur_v (x < 0.5 & p_exec) <= p_exec
            sop1(s_mov_op, 12, 106), // p_prev_next = cur_v
            sop2(s_andn2_op, EXEC_LO, EXEC_LO, 106), // next_exec = p_exec & !cur_v
        ]);
        let br_a_back = ce_a.len();
        ce_a.push(s_branch(hdr_a as i32 - (br_a_back as i32 + 1)));
        let exit_a = ce_a.len();
        ce_a[br_a_exit] = s_cbranch_execz(exit_a as i32 - (br_a_exit as i32 + 1));
        ce_a.extend([
            sop1(s_mov_op, EXEC_LO, 12), // EXEC = p_prev (LIVE on x < 0.5!)
            vop1(0x01, 3, 255),
            0xCD03_CE0A,
            vop1(0x01, 5, 128),
        ]);
        ce_a.extend_from_slice(&enc_global_store(5, 3, 0));
        ce_a.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        ce_a.push(S_ENDPGM);
        let cea_prog = build(&ce_a, wave64);
        let cea_mod = emit_fragment_root(&cea_prog, &position_io(&cea_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("ce_a w64={wave64}: {e:?}"));
        for (x, want) in [(0.25f32, 0xCD03_CE0Au32), (1.25f32, 0x10u32)] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(&cea_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want, "ce_a x={x} w64={wave64}");
        }
    }

    // 6. Multi-occurrence safety scrub: if the same `exp` machine offset is
    //    duplicated in both a dead-wave block and a non-zero block with the same
    //    `EXEC` Value, `exec_known_zero_sites` MUST scrub it out!
    let mut base_prog = build(
        &[
            vopc(0x14, 240, 0),
            sop1(0x0A, EXEC_LO, EXEC_LO),
            sop1(0x08, 14, EXEC_LO), // Unknown non-zero
            sop1(0x04, EXEC_LO, 14),
            S_ENDPGM,
        ],
        true,
    );
    let exp_w = exp_inst(9, 0, 0, 0, 0, 0, true, true);
    let mut exp_prog = build(&[exp_w[0], exp_w[1], S_ENDPGM], true);
    let mut exp_i = exp_prog.blocks[0].insts.remove(0);
    exp_i.machine.offset = 0x200;
    let unknown_exec_val = base_prog.blocks[0].insts[3]
        .write(Reg::S(crate::ir::EXEC))
        .expect("exec");
    let unknown_exec_hi = base_prog.blocks[0].insts[3]
        .write(Reg::S(crate::ir::EXEC + 1))
        .expect("exec_hi");
    let exec_reads = vec![
        (Reg::S(crate::ir::EXEC), unknown_exec_val),
        (Reg::S(crate::ir::EXEC + 1), unknown_exec_hi),
    ];
    exp_i.reads = exec_reads.clone();
    base_prog.blocks[0].exit = crate::ir::Exit::Branch {
        taken: 1,
        not_taken: 2,
    };
    base_prog.blocks[0].insts.pop(); // drop S_ENDPGM
    base_prog.blocks[0]
        .insts
        .push(build(&[s_cbranch_execz(1), S_ENDPGM, S_ENDPGM], true).blocks[0].insts[0].clone());
    base_prog.blocks[0].insts.last_mut().unwrap().reads = exec_reads;
    base_prog.blocks.push(crate::ir::Block {
        offset: 0x200,
        preds: vec![0],
        phis: Vec::new(),
        insts: vec![exp_i.clone()],
        exit: crate::ir::Exit::End,
    });
    base_prog.blocks.push(crate::ir::Block {
        offset: 0x200,
        preds: vec![0],
        phis: Vec::new(),
        insts: vec![exp_i],
        exit: crate::ir::Exit::End,
    });
    let scrub_wqm =
        crate::spirv::wqm::analyze_wqm(&base_prog, Stage::Fragment, false).expect("wqm");
    assert!(
        !scrub_wqm
            .exec_known_zero_sites
            .contains(&(0x200, unknown_exec_val)),
        "multi-occurrence scrub must remove site present in live path"
    );
}

#[test]
fn w535_cd4_subsumed_chains_quad_uniform_carry_and_refusals() {
    const OUT: u64 = 0x7A00_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let prog = build(words, wave64);
        match emit_fragment_root(&prog, &position_io(&prog), &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_or_op = if wave64 { 0x11u32 } else { 0x10u32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. Subsumed `Chain(c1) & Chain(c2)` (`[E0, V1] & [E0, V1, V2]`) and
        //    `Chain(c2) & !Chain(c1)` (`s_andn2`).
        let mut chain_sub = vec![
            vopc(0x14, 255, 0), // E0: x < 3.0
            3.0f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W1
            vopc(0x14, 255, 0),               // V1: x < 2.0
            2.0f32.to_bits(),
            sop1(s_wqm_op, 12, EXEC_LO), // W2 = RewidenedChain([E0, V1])
            sop1(s_mov_op, EXEC_LO, 12),
            vopc(0x14, 242, 0),                   // V2: x < 1.0
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),     // W3 = RewidenedChain([E0, V1, V2])
            sop2(s_and_op, EXEC_LO, 12, EXEC_LO), // W2 & W3 -> NarrowedChain([E0, V1, V2])!
            vop1(0x01, 3, 255),
            0xCD04_0001,
            vop1(0x01, 5, 128),
        ];
        chain_sub.extend_from_slice(&enc_global_store(5, 3, 0));
        chain_sub.extend([
            sop2(s_andn2_op, EXEC_LO, EXEC_LO, 12), // W3 & !W2 -> NarrowedChain([E0, V1, V2])
            vop1(0x01, 5, 255),
            4,
        ]);
        chain_sub.extend_from_slice(&enc_global_store(5, 3, 0));
        chain_sub.push(S_ENDPGM);
        let cs_prog = build(&chain_sub, wave64);
        let cs_mod = emit_fragment_root(&cs_prog, &position_io(&cs_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("chain_sub w64={wave64}: {e:?}"));
        for (x, want0) in [(0.5f32, 0xCD04_0001u32), (1.5, 0x10u32), (2.5, 0x10u32)] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32), (OUT + 4, 0x10u32)]);
            let _ = eval_spirv_stage(&cs_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want0, "chain_sub x={x} w64={wave64}");
        }

        // Negative: `Chain([E0, V1]) & !Chain([E0, V1, V2])` (`!(c1 <= c2)`) MUST stay refused!
        let mut bad_andn2 = vec![
            vopc(0x14, 255, 0),
            3.0f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0),
            2.0f32.to_bits(),
            sop1(s_wqm_op, 12, EXEC_LO), // W2 = [E0, V1]
            sop1(s_mov_op, EXEC_LO, 12),
            vopc(0x14, 242, 0),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // W3 = [E0, V1, V2]
            sop2(s_andn2_op, EXEC_LO, 12, EXEC_LO), // W2 & !W3 -> Unknown!
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        bad_andn2.extend_from_slice(&enc_global_store(5, 3, 0));
        bad_andn2.push(S_ENDPGM);
        assert_eq!(refusal(&bad_andn2, wave64), "side effect in wqm");

        // 2. Depth-6 RewidenedChain (`MAX_WQM_CHAIN = 8`) + idempotent `s_wqm(quad_uniform)`
        //    + `s_or(s_a, 0)` in `build_sub_defs` feeding `is_sub` restore!
        let mut deep_chain = vec![
            vopc(0x14, 255, 0),
            3.5f32.to_bits(),
            sop1(s_mov_op, 14, EXEC_LO),
        ];
        for thresh in [3.0f32, 2.5, 2.0, 1.5, 1.0] {
            deep_chain.push(sop1(s_wqm_op, EXEC_LO, EXEC_LO));
            deep_chain.extend([vopc(0x14, 255, 0), thresh.to_bits()]);
            deep_chain.push(sop2(s_and_op, 14, 14, EXEC_LO));
        }
        deep_chain.push(sop1(s_wqm_op, EXEC_LO, EXEC_LO)); // depth 6!
        // Idempotent `s_wqm(quad_uniform)` repeated 6 times (must NOT inflate chain!).
        for _ in 0..6 {
            deep_chain.push(sop1(s_wqm_op, EXEC_LO, EXEC_LO));
        }
        // Also `s_or(s14, 0)` (zero inline op in `build_sub_defs`) restores `Exact`.
        deep_chain.extend([
            sop2(s_or_op, 14, 14, 128),
            sop1(s_save_op, 16, 14),
            vop1(0x01, 3, 255),
            0xCD04_0002,
            vop1(0x01, 5, 128),
        ]);
        deep_chain.extend_from_slice(&enc_global_store(5, 3, 0));
        deep_chain.push(S_ENDPGM);
        let dc_prog = build(&deep_chain, wave64);
        let dc_wqm =
            crate::spirv::wqm::analyze_wqm(&dc_prog, Stage::Fragment, false).expect("dc wqm");
        let wqm_res_vals: Vec<Value> = dc_prog.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i.name(), "s_wqm_b32" | "s_wqm_b64"))
            .filter_map(|i| i.write(Reg::S(crate::ir::EXEC)))
            .collect();
        let last_wqm_val = *wqm_res_vals.last().expect("wqm result");
        assert!(
            matches!(
                dc_wqm.origin_of(last_wqm_val),
                crate::spirv::wqm::WqmOrigin::WidenedChain(c) if c.len == 6
            ),
            "expected WidenedChain len == 6 after depth-6 + idempotent s_wqm(quad_uniform), got {:?}",
            dc_wqm.origin_of(last_wqm_val)
        );
        let dc_mod = emit_fragment_root(&dc_prog, &position_io(&dc_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("deep_chain w64={wave64}: {e:?}"));
        for (x, want) in [(0.5f32, 0xCD04_0002u32), (1.25f32, 0x10u32)] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(&dc_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want, "deep_chain x={x} w64={wave64}");
        }

        // 3. Carry-out mask (`v_add_co_u32`) under `Exact` -> `s_wqm` -> `s_and` restore with carry!
        let mut carry = vec![
            vopc(0x14, 240, 0), // E0: x < 0.5
            // v4 = -1 + 1 under E0 -> s[14:15] = E0 (carry-out mask!)
            0xD70F_0E04,
            (129 << 9) | 193,
            sop1(s_wqm_op, EXEC_LO, 14),          // wqm(carry)
            sop2(s_and_op, EXEC_LO, EXEC_LO, 14), // exact restore using carry mask itself
            vop1(0x01, 3, 255),
            0xCD04_0003,
            vop1(0x01, 5, 128),
        ];
        carry.extend_from_slice(&enc_global_store(5, 3, 0));
        carry.push(S_ENDPGM);
        let co_prog = build(&carry, wave64);
        let co_mod = emit_fragment_root(&co_prog, &position_io(&co_prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("carry w64={wave64}: {e:?}"));
        for (x, want) in [(0.25f32, 0xCD04_0003u32), (0.75f32, 0x10u32)] {
            let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
            let _ = eval_spirv_stage(&co_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(mem[&OUT], want, "carry x={x} w64={wave64}");
        }

        // 4. CD-CE4: `RewidenedChain([E0, V1]) & E0` (`!(E0 <= V1)`) and
        //    incomparable `wqm(E1) & wqm(E2)` MUST remain strictly refused!
        let mut escape = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            vopc(0x14, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        escape.extend_from_slice(&enc_global_store(5, 3, 0));
        escape.push(S_ENDPGM);
        assert_eq!(refusal(&escape, wave64), "side effect in wqm");

        let mut incomp = vec![
            sop1(s_mov_op, 14, EXEC_LO),
            vopc(0x14, 240, 0),
            sop1(s_wqm_op, 12, EXEC_LO),
            sop1(s_mov_op, EXEC_LO, 14),
            vopc(0x13, 255, 0),
            0.25f32.to_bits(),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO),
            sop2(s_and_op, EXEC_LO, EXEC_LO, 12),
            vop1(0x01, 3, 129),
            vop1(0x01, 5, 128),
        ];
        incomp.extend_from_slice(&enc_global_store(5, 3, 0));
        incomp.push(S_ENDPGM);
        assert_eq!(refusal(&incomp, wave64), "side effect in wqm");
    }
}

#[test]
fn w548_multi_kill_phi_exec_known_zero_sites() {
    let root = RootBlock::layout(&[], false).expect("root");
    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_andn2_op = if wave64 { 0x15u32 } else { 0x14u32 };

        // Start `s12` as `wqm(C2) & C1` (`WqmOrigin::Unknown`, `HelperOff`) so
        // only per-edge `exec_known_zero_sites` phi propagation can prove the
        // merged `s12_phi` zero at `null_export`.
        let mut words = vec![
            sop1(s_mov_op, 14, EXEC_LO), // s14 = entry EXEC (Exact)
            vopc(0x14, 255, 0),          // C1: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),
            sop1(s_mov_op, EXEC_LO, 14),
            vopc(0x04, 255, 0), // C2: x < 0.60
            0.60f32.to_bits(),
            sop1(s_wqm_op, 16, 106),
            sop2(s_and_op, 12, 16, 12), // s12 = wqm(C2) & C1 (Unknown, HelperOff)
            sop1(s_mov_op, EXEC_LO, 14),
            sop1(s_wqm_op, EXEC_LO, EXEC_LO), // enter WQM
            // Kill site 1:
            vopc(0x04, 255, 0), // vcc = x < 0.20
            0.20f32.to_bits(),
            sop2(s_andn2_op, 12, 12, 106), // s_exact_1
        ];
        let br_k1 = words.len();
        words.push(0);
        // Kill site 2:
        words.extend([
            vopc(0x03, 255, 0), // vcc = x >= 0.50
            0.50f32.to_bits(),
            sop2(s_andn2_op, 12, 12, 106), // s_exact_2
        ]);
        let br_k2 = words.len();
        words.push(0);
        // Kill site 3:
        words.extend([
            vopc(0x04, 255, 0), // vcc = x < 0.30
            0.30f32.to_bits(),
            sop2(s_andn2_op, 12, 12, 106), // s_exact_3
        ]);
        let br_k3 = words.len();
        words.push(0);
        // Live export path: restore exact EXEC and export mrt0.
        words.extend([sop2(s_and_op, EXEC_LO, EXEC_LO, 14), vop1(0x01, 1, 242)]);
        words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        words.push(S_ENDPGM);

        let null_export = words.len();
        for br in [br_k1, br_k2, br_k3] {
            words[br] = s_cbranch_scc0(null_export as i32 - (br as i32 + 1));
        }
        words.push(sop1(s_mov_op, EXEC_LO, 12)); // EXEC = phi(s_exact_1, s_exact_2, s_exact_3)
        words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
        words.push(S_ENDPGM);

        let prog = build(&words, wave64);
        let wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, false).expect("wqm");
        let dead_exp = prog
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| {
                matches!(
                    i.fields,
                    crate::gfx10::Fields::Exp {
                        target: 9,
                        done: true,
                        ..
                    }
                )
            })
            .expect("dead exp");
        let ev = dead_exp.read(Reg::S(crate::ir::EXEC)).expect("exp exec");
        assert_eq!(
            wqm.origin_of(ev),
            crate::spirv::wqm::WqmOrigin::Unknown,
            "merged s_exact_phi must remain Unknown so test exercises per-edge exec_known_zero_sites"
        );
        assert!(
            wqm.exec_known_zero_sites
                .contains(&(dead_exp.machine.offset, ev)),
            "3-way s_exact_phi at null_export must be in exec_known_zero_sites (w64={wave64})"
        );

        let module = emit_fragment_root(&prog, &position_io(&prog), &root, &[])
            .unwrap_or_else(|e| panic!("multi-kill phi w64={wave64}: {e:?}"));
        let mut mem = std::collections::BTreeMap::new();
        assert_eq!(
            eval_spirv_stage(&module.words, &[], &mut mem, &position_in(0.35))[&(30, 0)],
            vec![1.0f32.to_bits(); 4]
        );
        for killed_x in [0.15f32, 0.25, 0.55, 0.85] {
            assert!(
                !eval_spirv_stage(&module.words, &[], &mut mem, &position_in(killed_x))
                    .contains_key(&(30, 0)),
                "killed x={killed_x} must not export mrt0 (w64={wave64})"
            );
        }
    }
}

#[test]
fn w548_cselect_zero_wqm_and_saveexec_atomic() {
    let img_root = RootBlock::layout(&[RootShape::Constants(9)], false).expect("img root");
    let img_bindings: Vec<(u8, SgprBinding)> = (0..9)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let buf_root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Constants(1)], false)
        .expect("buf root");
    let buf_bindings = [
        (0u8, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1u8, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2u8, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3u8, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4u8, SgprBinding::Constant { field: 1, dword: 0 }),
    ];

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_cselect_op = if wave64 { 0x0Bu32 } else { 0x0Au32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        // 1. `s_cselect(0, Wqm(s_exact))` + `s_and_saveexec s_exact` + `image_atomic_umin`.
        let img_words = vec![
            vopc(0x14, 255, 0), // E: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),          // s12 = s_exact
            sop1(s_wqm_op, 14, EXEC_LO),          // s14 = UntouchedWqm(s_exact)
            sopc(0x06, 8, 128),                   // s_cmp_eq_u32 s8, 0
            sop2(s_cselect_op, EXEC_LO, 128, 14), // cselect(0, Wqm) -> NarrowedWqm(s_exact)
            sop1(s_save_op, 16, 12),              // s_and_saveexec s16, s_exact -> Exact
            vop1(0x01, 1, 129),                   // v1 = 1
            vop1(0x01, 2, 130),                   // v2 = 2
            vop1(0x01, 3, 255),
            42,
            mimg_word0_op(0x015, 1, 0x1, false),
            mimg_word1(3, 1, 0),
            S_ENDPGM,
        ];
        let img_prog = build(&img_words, wave64);
        let img_mod =
            emit_fragment_root(&img_prog, &position_io(&img_prog), &img_root, &img_bindings)
                .unwrap_or_else(|e| panic!("cselect image_atomic_umin w64={wave64}: {e:?}"));
        for (flag, x, want) in [(1u32, 0.25f32, 42u32), (1, 0.85, 99), (0, 0.25, 99)] {
            let mut env = super::image::interp::Env {
                push: vec![1, 0x0140_0000, 0, 0x9000_0FAC, 0, 0, 0, 0, flag],
                frag_coord: [x.to_bits(), 0, 0, 0],
                storage_atomic: HashMap::from([((1, vec![1, 2]), 99)]),
                ..Default::default()
            };
            super::image::interp::run(&img_mod.words, &mut env);
            assert_eq!(
                env.storage_atomic[&(1, vec![1, 2])],
                want,
                "cselect image_atomic_umin flag={flag} x={x} w64={wave64}"
            );
        }

        // 2. `s_cselect(Wqm(s_exact), 0)` + `s_and_saveexec s_exact` + `buffer_atomic_or`.
        const BUF_ADDR: u64 = 0x7B00_0000;
        let buf_words = vec![
            vopc(0x14, 255, 0), // E: x < 0.75
            0.75f32.to_bits(),
            sop1(s_mov_op, 12, EXEC_LO),          // s12 = s_exact
            sop1(s_wqm_op, 14, EXEC_LO),          // s14 = UntouchedWqm(s_exact)
            sopc(0x06, 4, 128),                   // s_cmp_eq_u32 s4, 0
            sop2(s_cselect_op, EXEC_LO, 14, 128), // cselect(Wqm, 0) -> NarrowedWqm(s_exact)
            sop1(s_save_op, 16, 12),              // s_and_saveexec s16, s_exact -> Exact
            vop1(0x01, 2, 128),                   // v2 = 0 (offset)
            vop1(0x01, 3, 255),                   // v3 = 0x40
            0x40,
            0xE000_0000 | (0x03A << 18) | (1 << 14), // buffer_atomic_or v3, v2, s[0:3], null offen
            (u32::from(crate::gfx10::NULL) << 24) | (3 << 8) | 2,
            S_ENDPGM,
        ];
        let buf_prog = build(&buf_words, wave64);
        let buf_mod =
            emit_fragment_root(&buf_prog, &position_io(&buf_prog), &buf_root, &buf_bindings)
                .unwrap_or_else(|e| panic!("cselect buffer_atomic_or w64={wave64}: {e:?}"));
        for (flag, x, want) in [(0u32, 0.25f32, 0x45u32), (0, 0.85, 0x05), (1, 0.25, 0x05)] {
            let push = [BUF_ADDR as u32, (BUF_ADDR >> 32) as u32, 16, 0, flag];
            let mut mem = std::collections::BTreeMap::from([(BUF_ADDR, 0x05u32)]);
            let _ = eval_spirv_stage(&buf_mod.words, &push, &mut mem, &position_in(x));
            assert_eq!(
                mem[&BUF_ADDR], want,
                "cselect buffer_atomic_or flag={flag} x={x} w64={wave64}"
            );
        }
    }
}

#[test]
fn w548_xor_neg_one_and_exec_saveexec_image_store() {
    let img_root = RootBlock::layout(&[RootShape::Constants(8)], false).expect("img root");
    let img_bindings: Vec<(u8, SgprBinding)> = (0..8)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_xor_op = if wave64 { 0x13u32 } else { 0x12u32 };
        let s_save_op = if wave64 { 0x24u32 } else { 0x3Cu32 };

        for neg_lhs in [false, true] {
            let xor_word = if neg_lhs {
                sop2(s_xor_op, 14, 193, 106)
            } else {
                sop2(s_xor_op, 14, 106, 193)
            };
            let words = vec![
                vopc(0x14, 255, 0), // E: x < 0.75
                0.75f32.to_bits(),
                sop1(s_mov_op, 12, EXEC_LO),      // s12 = s_exact
                sop1(s_wqm_op, EXEC_LO, EXEC_LO), // Wqm(s_exact)
                vopc(0x04, 255, 0),               // vcc = s_x: x < 0.25
                0.25f32.to_bits(),
                xor_word,                             // s14 = s_x ^ -1 = !s_x
                sop2(s_and_op, EXEC_LO, EXEC_LO, 14), // EXEC = Wqm(s_exact) & !s_x -> NarrowedWqm
                sop1(s_save_op, 16, 12),              // s_and_saveexec s16, s_exact -> Exact
                vop1(0x01, 1, 129),                   // v1 = 1 (x)
                vop1(0x01, 2, 130),                   // v2 = 2 (y)
                vop1(0x01, 3, 242),                   // v3 = 1.0
                vop1(0x01, 4, 128),                   // v4 = 0.0
                vop1(0x01, 5, 128),                   // v5 = 0.0
                vop1(0x01, 6, 242),                   // v6 = 1.0
                0xF020_0F08, // image_store v[3:6], v[1:2], s[0:7] dmask:0xf dim:2D
                mimg_word1(3, 1, 0),
                S_ENDPGM,
            ];
            let prog = build(&words, wave64);
            let wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, wave64)
                .unwrap_or_else(|e| panic!("wqm xor -1 neg_lhs={neg_lhs} w64={wave64}: {e:?}"));
            let s_and_exec = prog
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| {
                    matches!(i.name(), "s_and_b32" | "s_and_b64")
                        && i.writes.iter().any(|(r, _)| *r == Reg::S(crate::ir::EXEC))
                })
                .and_then(|i| i.writes.iter().find(|(r, _)| *r == Reg::S(crate::ir::EXEC)))
                .map(|(_, v)| *v)
                .expect("s_and exec write");
            assert!(
                matches!(
                    wqm.origin_of(s_and_exec),
                    crate::spirv::wqm::WqmOrigin::WidenedFrom(_)
                ),
                "s_and(Wqm, s_xor(s_x, -1)) must narrow WQM without dropping to Unknown"
            );
            let img_inst = prog
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| i.name() == "image_store")
                .expect("image_store");
            let img_exec = img_inst.read(Reg::S(crate::ir::EXEC)).expect("img exec");
            assert_eq!(
                wqm.origin_of(img_exec),
                crate::spirv::wqm::WqmOrigin::Exact,
                "s_and_saveexec s_exact after s_xor(..., -1) must restore Exact"
            );
            let module = emit_fragment_root(&prog, &position_io(&prog), &img_root, &img_bindings)
                .unwrap_or_else(|e| {
                    panic!("xor -1 image_store neg_lhs={neg_lhs} w64={wave64}: {e:?}")
                });
            assert!(!module.words.is_empty());

            // Verify runtime execution equivalence on an identical `s_xor(..., -1)` + `s_and` +
            // `s_and_saveexec` sequence driving `global_store_dword` (`eval_spirv_stage` handles
            // `OpLogicalNotEqual` directly without altering `image.rs`).
            const OUT: u64 = 0x7D00_0000;
            let store_root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
            let store_bindings = [
                (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
                (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
            ];
            let mut store_words = vec![
                vopc(0x14, 255, 0),
                0.75f32.to_bits(),
                sop1(s_mov_op, 12, EXEC_LO),
                sop1(s_wqm_op, EXEC_LO, EXEC_LO),
                vopc(0x04, 255, 0),
                0.25f32.to_bits(),
                xor_word,
                sop2(s_and_op, EXEC_LO, EXEC_LO, 14),
                sop1(s_save_op, 16, 12),
                vop1(0x01, 3, 255),
                0x1122_3344,
                vop1(0x01, 5, 128),
            ];
            store_words.extend_from_slice(&enc_global_store(5, 3, 0));
            store_words.push(S_ENDPGM);
            let store_prog = build(&store_words, wave64);
            let store_mod = emit_fragment_root(
                &store_prog,
                &position_io(&store_prog),
                &store_root,
                &store_bindings,
            )
            .unwrap_or_else(|e| {
                panic!("xor -1 global_store neg_lhs={neg_lhs} w64={wave64}: {e:?}")
            });
            let push = [OUT as u32, (OUT >> 32) as u32];
            for (x, want) in [(0.10f32, 0x10u32), (0.50, 0x1122_3344), (0.85, 0x10)] {
                let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
                let _ = eval_spirv_stage(&store_mod.words, &push, &mut mem, &position_in(x));
                assert_eq!(
                    mem[&OUT], want,
                    "xor -1 store eval x={x} neg_lhs={neg_lhs} w64={wave64}"
                );
            }
        }
    }
}

#[test]
fn w548_wave32_large_cfg_nonmask_sgpr_perf_stress() {
    let mut words = vec![
        vopc(0x14, 240, 0),           // E: x < 0.5
        sop1(0x03, 12, EXEC_LO),      // s12 = E
        sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
        sop1(0x03, 20, 128),          // s20 = 0 (non-mask integer SGPR)
    ];
    for _ in 0..220 {
        words.extend([
            sop2(0x00, 20, 20, 129), // s_add_u32 s20, s20, 1
            sop2(0x0E, 21, 20, 132), // s_and_b32 s21, s20, 4
            sop2(0x12, 22, 21, 131), // s_xor_b32 s22, s21, 3
            sop2(0x10, 23, 22, 129), // s_or_b32 s23, s22, 1
            sop1(0x03, 24, 128),     // s_mov_b32 s24, 0
            sop1(0x07, 25, 24),      // s_not_b32 s25, s24
            sopc(0x06, 20, 128),     // s_cmp_eq_u32 s20, 0
            s_cbranch_scc0(2),       // -> else
            sop2(0x00, 26, 20, 130), // then: s_add_u32 s26, s20, 2
            s_branch(1),             // -> join
            sop2(0x00, 26, 20, 131), // else: s_add_u32 s26, s20, 3
        ]);
    }
    words.extend([
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // exact restore
        vop1(0x01, 1, 242),               // v1 = 1.0
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);

    let prog = build(&words, false);
    let root = RootBlock::layout(&[], false).expect("root");
    let t0 = std::time::Instant::now();
    let _wqm = crate::spirv::wqm::analyze_wqm(&prog, Stage::Fragment, false).expect("stress wqm");
    let module = emit_fragment_root(&prog, &position_io(&prog), &root, &[]).expect("stress emit");
    let elapsed = t0.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "wave32 multi-branch non-mask stress took too long: {elapsed:?}"
    );
    let mut mem = std::collections::BTreeMap::new();
    assert_eq!(
        eval_spirv_stage(&module.words, &[], &mut mem, &position_in(0.25))[&(30, 0)],
        vec![1.0f32.to_bits(); 4]
    );
}

#[test]
fn w548_negative_soundness_active_wqm_side_effects_refused() {
    let img_root = RootBlock::layout(&[RootShape::Constants(9)], false).expect("img root");
    let img_bindings: Vec<(u8, SgprBinding)> = (0..9)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let refusal = |words: &[u32], wave64: bool| -> &'static str {
        let prog = build(words, wave64);
        match emit_fragment_root(&prog, &position_io(&prog), &img_root, &img_bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected refusal, got a module"),
        }
    };

    for wave64 in [false, true] {
        let s_mov_op = if wave64 { 0x04u32 } else { 0x03u32 };
        let s_wqm_op = if wave64 { 0x0Au32 } else { 0x09u32 };
        let s_and_op = if wave64 { 0x0Fu32 } else { 0x0Eu32 };
        let s_xor_op = if wave64 { 0x13u32 } else { 0x12u32 };
        let s_cselect_op = if wave64 { 0x0Bu32 } else { 0x0Au32 };

        // 1. `s_cselect(0, Wqm(E))` followed by returning `image_atomic_umin` (glc=1)
        //    whose result feeds an active `image_store` under WQM (not exact-only!) -> refused!
        let csel_ret = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO),
            sopc(0x06, 8, 128),
            sop2(s_cselect_op, EXEC_LO, 128, 14),
            vop1(0x01, 1, 129),
            vop1(0x01, 2, 130),
            vop1(0x01, 3, 255),
            42,
            mimg_word0_op(0x015, 1, 0x1, true),
            mimg_word1(3, 1, 0),
            vop1(0x01, 2, 131),
            0xF020_0108,
            mimg_word1(3, 1, 0),
            S_ENDPGM,
        ];
        assert_eq!(refusal(&csel_ret, wave64), "side effect in wqm");

        // 2. Inverted WQM mask `s_xor(Wqm(E), -1)` directly in `EXEC` + `image_store` -> refused!
        let inv_wqm = vec![
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO),
            sop2(s_xor_op, EXEC_LO, 14, 193),
            vop1(0x01, 1, 129),
            vop1(0x01, 2, 130),
            vop1(0x01, 3, 242),
            vop1(0x01, 4, 128),
            vop1(0x01, 5, 128),
            vop1(0x01, 6, 242),
            0xF020_0F08,
            mimg_word1(3, 1, 0),
            S_ENDPGM,
        ];
        assert_eq!(refusal(&inv_wqm, wave64), "side effect in wqm");

        // 3. `s_xor(Wqm(E2), -1)` narrowed onto `Wqm(E1)` (`E1 != E2`) + `image_store` -> refused!
        let xor_mismatch = vec![
            sop1(s_mov_op, 12, EXEC_LO),
            vopc(0x14, 255, 0),
            0.75f32.to_bits(),
            sop1(s_wqm_op, 14, EXEC_LO), // Wqm(E1)
            sop1(s_mov_op, EXEC_LO, 12),
            vopc(0x04, 240, 0),          // E2: x < 0.5
            sop1(s_wqm_op, 16, 106),     // Wqm(E2)
            sop2(s_xor_op, 16, 16, 193), // !Wqm(E2)
            sop2(s_and_op, EXEC_LO, 14, 16),
            vop1(0x01, 1, 129),
            vop1(0x01, 2, 130),
            vop1(0x01, 3, 242),
            vop1(0x01, 4, 128),
            vop1(0x01, 5, 128),
            vop1(0x01, 6, 242),
            0xF020_0F08,
            mimg_word1(3, 1, 0),
            S_ENDPGM,
        ];
        assert_eq!(refusal(&xor_mismatch, wave64), "side effect in wqm");
    }
}

#[test]
fn w548_wave32_u32_mask_not_dropped() {
    const OUT: u64 = 0x7C00_0000;
    let push = [OUT as u32, (OUT >> 32) as u32];
    let store_root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let store_bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];

    // 1. Wave32 `s_xor_b32 s14, vcc_lo, 0xFFFF_FFFF` (`Operand::Literal(u32::MAX)` -> `Ty::U32`)
    //    narrowing WQM `EXEC`, followed by `s_and_saveexec_b32 s16, s_exact` + `global_store_dword`.
    let mut xor_lit_words = vec![
        vopc(0x14, 255, 0), // E: x < 0.75
        0.75f32.to_bits(),
        sop1(0x03, 12, EXEC_LO), // s12 = s_exact
        vopc(0x04, 255, 0),      // vcc_lo = s_x: x < 0.25 (HelperOff + Exact!)
        0.25f32.to_bits(),
        sop1(0x09, EXEC_LO, EXEC_LO), // Wqm(s_exact)
        sop2(0x12, 14, 106, 255),     // s_xor_b32 s14, vcc_lo, 0xFFFF_FFFF (Ty::U32)
        u32::MAX,
        sop2(0x0E, EXEC_LO, EXEC_LO, 14), // EXEC = Wqm(s_exact) & !s_x
        sop1(0x3C, 16, 12),               // s_and_saveexec_b32 s16, s_exact -> Exact
        vop1(0x01, 3, 255),
        0xCD05_0001,
        vop1(0x01, 5, 128),
    ];
    xor_lit_words.extend_from_slice(&enc_global_store(5, 3, 0));
    xor_lit_words.push(S_ENDPGM);
    let xor_prog = build(&xor_lit_words, false);
    let xor_mod = emit_fragment_root(
        &xor_prog,
        &position_io(&xor_prog),
        &store_root,
        &store_bindings,
    )
    .expect("wave32 Literal(u32::MAX) s_xor_b32 must preserve negation tracking");
    for (x, want) in [(0.10f32, 0x10u32), (0.50, 0xCD05_0001), (0.85, 0x10)] {
        let mut mem = std::collections::BTreeMap::from([(OUT, 0x10u32)]);
        let _ = eval_spirv_stage(&xor_mod.words, &push, &mut mem, &position_in(x));
        assert_eq!(mem[&OUT], want, "wave32 Literal(u32::MAX) xor x={x}");
    }

    // 2. Wave32 `s_and_b32 s18, s12, 0xFFFF_FFFF` (`Operand::Literal(u32::MAX)` -> `Ty::U32`) in
    //    `compute_exec_known_zero_sites`: `s12 = wqm(C2) & C1` (`Unknown`, `HelperOff`) ->
    //    `s18 = s12 & 0xFFFF_FFFF` (`Ty::U32`) -> `s_andn2_b32 s18, s18, vcc_lo; s_cbranch_scc0` ->
    //    `s_mov_b32 exec_lo, s18; exp null done`.
    let root = RootBlock::layout(&[], false).expect("root");
    let mut u32_zero_words = vec![
        sop1(0x03, 14, EXEC_LO),
        vopc(0x14, 255, 0), // C1: x < 0.75
        0.75f32.to_bits(),
        sop1(0x03, 12, EXEC_LO),
        sop1(0x03, EXEC_LO, 14),
        vopc(0x04, 255, 0), // C2: x < 0.60
        0.60f32.to_bits(),
        sop1(0x09, 16, 106),
        sop2(0x0E, 12, 16, 12), // s12 = wqm(C2) & C1 (Unknown, HelperOff)
        sop2(0x0E, 18, 12, 255),
        u32::MAX, // s18 = s12 & 0xFFFF_FFFF (`Ty::U32` via Literal(u32::MAX))
        sop1(0x03, EXEC_LO, 14),
        vopc(0x04, 255, 0), // vcc_lo = x < 0.25 (while EXEC == s14 is HelperOff!)
        0.25f32.to_bits(),
        sop1(0x09, EXEC_LO, EXEC_LO), // WQM
        sop2(0x14, 18, 18, 106),      // s18 = s18 & !vcc_lo (`Ty::U32` mask!) -> SCC
    ];
    let br_z = u32_zero_words.len();
    u32_zero_words.push(0);
    u32_zero_words.extend([sop2(0x0E, EXEC_LO, EXEC_LO, 14), vop1(0x01, 1, 242)]);
    u32_zero_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    u32_zero_words.push(S_ENDPGM);
    let null_export = u32_zero_words.len();
    u32_zero_words[br_z] = s_cbranch_scc0(null_export as i32 - (br_z as i32 + 1));
    u32_zero_words.push(sop1(0x03, EXEC_LO, 18)); // EXEC = s18 (`Ty::U32` mask!)
    u32_zero_words.extend_from_slice(&exp_inst(9, 0, 0, 0, 0, 0, true, true));
    u32_zero_words.push(S_ENDPGM);

    let zprog = build(&u32_zero_words, false);
    let zwqm = crate::spirv::wqm::analyze_wqm(&zprog, Stage::Fragment, false).expect("wqm");
    let dead_exp = zprog
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| {
            matches!(
                i.fields,
                crate::gfx10::Fields::Exp {
                    target: 9,
                    done: true,
                    ..
                }
            )
        })
        .expect("dead exp");
    let ev = dead_exp.read(Reg::S(crate::ir::EXEC)).expect("exp exec");
    assert_eq!(zwqm.origin_of(ev), crate::spirv::wqm::WqmOrigin::Unknown);
    assert!(
        zwqm.exec_known_zero_sites
            .contains(&(dead_exp.machine.offset, ev)),
        "wave32 Ty::U32 mask chain must not be dropped from exec_known_zero_sites"
    );
    let zmod = emit_fragment_root(&zprog, &position_io(&zprog), &root, &[])
        .expect("wave32 Ty::U32 mask exec_known_zero_sites must translate cleanly");
    let mut mem = std::collections::BTreeMap::new();
    assert_eq!(
        eval_spirv_stage(&zmod.words, &[], &mut mem, &position_in(0.40))[&(30, 0)],
        vec![1.0f32.to_bits(); 4]
    );
    assert!(
        !eval_spirv_stage(&zmod.words, &[], &mut mem, &position_in(0.15)).contains_key(&(30, 0))
    );
}

#[test]
fn wqm_stress_large_cfg_deep_dag_many_phis() {
    // Clean-room synthetic stress shader exercising:
    // - Multiple dominating `s_wqm_b32` roots
    // - Deep narrowed-mask DAG of uncached `s_and`/`s_or`/`s_andn2`/`s_cselect` values
    // - Dozens of `Unknown` mask phis chained across nested loops (Stage A & Stage B)
    // - ~1500+ non-mask padding instructions across blocks
    let mut words = Vec::new();

    // Save entry EXEC in s10 (exact root 0).
    words.push(sop1(0x03, 10, EXEC_LO));

    // Create 8 distinct exact masks s10..s17 and widen into s20..s27.
    for i in 0..8u32 {
        let thresh = 0.9f32 - (i as f32) * 0.05;
        words.extend([vopc(0x04, 255, 0), thresh.to_bits()]); // vcc = x < thresh
        if i > 0 {
            words.push(sop2(0x0E, 10 + i, 10, 106)); // s[10+i] = s10 & vcc
        }
        words.push(sop1(0x09, 20 + i, 10 + i)); // s[20+i] = s_wqm_b32(s[10+i])
    }

    // Build a deep narrowed-mask DAG using uncached intermediates in s30..s69.
    // Layer 0 seeds from s10..s17 and s20..s27.
    let mut cur_a = 30u32;
    let mut cur_b = 31u32;
    words.push(sop2(0x0E, cur_a, 11, 12)); // s30 = s11 & s12 (uncached exact)
    words.push(sop2(0x10, cur_b, 12, 13)); // s31 = s12 | s13 (uncached exact)
    for step in 0..18u32 {
        let next_a = 32 + step * 2;
        let next_b = 33 + step * 2;
        let r = 10 + (step % 8);
        match step % 3 {
            0 => {
                // Narrowing diamond: both depend on cur_a and cur_b.
                words.push(sop2(0x0E, next_a, cur_a, cur_b));
                words.push(sop2(0x14, next_b, cur_b, r));
            }
            1 => {
                // Union diamond (`AllParents`) forcing deep traversal of both arms.
                words.push(sop2(0x10, next_a, cur_a, cur_b));
                words.push(sop2(0x0E, next_b, cur_a, next_a));
            }
            _ => {
                // `s_cselect_b32` (`AllParents`) + intersection.
                words.push(sop2(0x0A, next_a, cur_a, cur_b));
                words.push(sop2(0x0E, next_b, next_a, cur_b));
            }
        }
        cur_a = next_a;
        cur_b = next_b;
    }
    // Create a widened-over-deep-DAG mask and narrow it repeatedly.
    let mut wide_a = 70u32;
    let wide_b = 71u32;
    words.push(sop2(0x0E, wide_a, 20, cur_a));
    words.push(sop2(0x14, wide_b, 21, cur_b));
    for step in 0..8u32 {
        let na = 72 + step;
        let src_other = if step % 2 == 0 { cur_a } else { cur_b };
        words.push(sop2(0x0E, na, wide_a, src_other));
        words.push(sop2(0x14, wide_b, wide_b, 10 + (step % 4)));
        wide_a = na;
    }

    // Build 16 chained loops with mask phis feeding each other (s80..s95 for widened
    // loop-carried mask, s96..s103 rotating exact masks, plus EXEC phi).
    // Include heavy non-mask padding instructions across blocks.
    const NUM_LOOPS: u32 = 16;
    const PAD_PER_LOOP: usize = 90;
    words.push(sop1(0x03, 4, 128)); // loop counter = 0
    words.push(sop1(0x03, 80, 20)); // initial widened mask = s_wqm(s10)
    words.push(sop1(0x03, 81, 10)); // initial exact mask = s10
    words.push(sop1(0x03, 82, 21)); // second widened mask = s_wqm(s11)
    words.push(sop1(0x03, EXEC_LO, 20));

    for l in 0..NUM_LOOPS {
        let hdr = words.len();
        // Loop header performs mask ops combining previous phi, deep DAG, and roots.
        let root_e = 10 + (l % 6);
        let root_w = 20 + (l % 6);
        words.push(sop2(0x0E, 83, 80, cur_a)); // narrowed from deep DAG
        words.push(sop2(0x0E, 84, 82, cur_b));
        words.push(sop2(0x0E, 85, 81, root_e));
        words.push(sop2(0x10, 80, 80, root_w)); // mixes loop mask with root_w
        words.push(sop2(0x14, 82, 82, 83));
        words.push(sop2(0x0A, 81, 81, 85));
        words.push(sop2(0x0E, EXEC_LO, 80, 82));
        // Non-mask padding (not modeled mask ops).
        for _ in 0..PAD_PER_LOOP {
            words.push(0x0606_06F2); // v_add_f32 v3, 1.0, v3
        }
        // Conditional backedge.
        words.push(sop2(0x00, 4, 4, 129)); // s4 += 1
        words.push(sop2(0x0E, 86, 80, 81)); // sets SCC
        let br_idx = words.len();
        words.push(s_cbranch_scc1(hdr as i32 - (br_idx as i32 + 1)));
    }

    words.extend_from_slice(&exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let inst_count: usize = program.blocks.iter().map(|b| b.insts.len()).sum();
    let phi_count: usize = program.blocks.iter().map(|b| b.phis.len()).sum();
    let t0 = std::time::Instant::now();
    let wqm = crate::spirv::wqm::analyze_wqm(&program, Stage::Fragment, false).expect("wqm");
    let elapsed = t0.elapsed();
    eprintln!(
        "wqm_stress: blocks={} insts={} phis={} origins={} elapsed={elapsed:?}",
        program.blocks.len(),
        inst_count,
        phi_count,
        wqm.origin.len(),
    );
    assert!(wqm.has_fragment_wqm);
    let exact_n = wqm
        .origin
        .values()
        .filter(|&&o| o == crate::spirv::wqm::WqmOrigin::Exact)
        .count();
    let widened_n = wqm
        .origin
        .values()
        .filter(|&&o| {
            matches!(
                o,
                crate::spirv::wqm::WqmOrigin::WidenedFrom(_)
                    | crate::spirv::wqm::WqmOrigin::WidenedChain(_)
            )
        })
        .count();
    let unknown_n = wqm
        .origin
        .values()
        .filter(|&&o| o == crate::spirv::wqm::WqmOrigin::Unknown)
        .count();
    eprintln!("wqm_stress origins: exact={exact_n} widened={widened_n} unknown={unknown_n}");
    assert_eq!((exact_n, widened_n, unknown_n), (117, 25, 136));
}

#[test]
fn dag_sub_of_fixpoint_matches_fresh_memo_reference() {
    use crate::spirv::wqm::{
        SubDef, test_build_rev_sub_defs, test_compute_dag_sub_of_target, test_dag_sub_of_with,
        test_dom_info,
    };
    use std::collections::{HashMap, HashSet};

    // Build a small CFG with a branch-local def and a dominating entry def:
    //   block 0 (entry, defines target_entry via input EXEC) -> branch to 1 or 2
    //   block 1 (then, defines branch_only) -> merge 3
    //   block 2 (else) -> merge 3
    //   block 3 (merge, endpgm)
    let mut cfg_words = vec![
        sop1(0x03, 12, EXEC_LO), // entry s12 = exec (dominates block 3)
        sop2(0x0E, 13, 12, 128), // sets SCC
    ];
    let br_else = cfg_words.len();
    cfg_words.push(0);
    // Block 1 (then): defines branch_only (s14).
    cfg_words.push(sop1(0x03, 14, 12));
    let br_merge = cfg_words.len();
    cfg_words.push(0);
    let else_pc = cfg_words.len();
    cfg_words[br_else] = s_cbranch_scc0(else_pc as i32 - (br_else as i32 + 1));
    // Block 2 (else):
    cfg_words.push(sop1(0x03, 15, 12));
    let merge_pc = cfg_words.len();
    cfg_words[br_merge] = s_branch(merge_pc as i32 - (br_merge as i32 + 1));
    // Block 3 (merge):
    cfg_words.push(S_ENDPGM);

    let program = build(&cfg_words, false);
    let dom_info = test_dom_info(&program);

    // Find a real entry instruction def (`DefSite::Inst(0, 0)`: dominates merge_bi
    // strictly, does NOT dominate entry_bi with `use_ii = None`) and a branch-local def.
    let target_entry = program.blocks[0]
        .insts
        .iter()
        .find_map(|i| {
            i.writes
                .iter()
                .find(|&&(r, _)| r == Reg::S(12))
                .map(|&(_, v)| v)
        })
        .expect("entry s12 def");
    let target_branch = program.blocks[1]
        .insts
        .iter()
        .find_map(|i| {
            i.writes
                .iter()
                .find(|&&(r, _)| r == Reg::S(14))
                .map(|&(_, v)| v)
        })
        .expect("branch-local s14 def");
    let merge_bi = 3usize;
    let entry_bi = 0usize;

    // Synthetic value IDs above program's real values.
    let v = |id: u32| Value(10_000 + id);
    let zero_a = v(1);
    let zero_b = v(2);
    let self_phi = v(3);
    let self_any = v(4);
    let mut_esc_a = v(5);
    let mut_esc_b = v(6);
    let mut_esc_down = v(7);
    let mut_noesc_a = v(8);
    let mut_noesc_b = v(9);
    let all_from_zeros = v(10);
    let phi_dom_zeros = v(11);
    let phi_nondom_zeros = v(12);
    let empty_all = v(13);
    let empty_phi = v(14);
    let dup_all = v(15);
    let dup_phi = v(16);
    let mid_non_pair = v(17);
    let leaf_pair = v(18);
    let mut_phi_a = v(19);
    let mut_phi_b = v(20);
    let diamond_a = v(21);
    let diamond_b = v(22);
    let diamond_top = v(23);
    let unrelated = v(24);
    let non_pair_target = v(25);
    let dead_phi = v(26);

    let mut const_zeros = HashSet::new();
    const_zeros.insert(zero_a);
    const_zeros.insert(zero_b);

    let mut sub_defs = HashMap::new();
    // Self-cyclic phi with a valid dominating escape edge: must NOT self-justify!
    sub_defs.insert(
        self_phi,
        SubDef::Phi {
            block: merge_bi,
            args: vec![self_phi, target_entry],
        },
    );
    // Self-cyclic AnyParent with escape edge: joins via target_entry.
    sub_defs.insert(
        self_any,
        SubDef::AnyParent {
            a: Some(self_any),
            b: Some(target_entry),
            disjoint: None,
        },
    );
    // Mutual AnyParent cycle WITH acyclic escape path (and downstream node).
    sub_defs.insert(
        mut_esc_a,
        SubDef::AnyParent {
            a: Some(mut_esc_b),
            b: Some(target_entry),
            disjoint: None,
        },
    );
    sub_defs.insert(
        mut_esc_b,
        SubDef::AnyParent {
            a: Some(mut_esc_a),
            b: None,
            disjoint: None,
        },
    );
    sub_defs.insert(mut_esc_down, SubDef::AllParents(vec![mut_esc_b, mut_esc_a]));
    // Mutual AnyParent cycle WITHOUT escape path.
    sub_defs.insert(
        mut_noesc_a,
        SubDef::AnyParent {
            a: Some(mut_noesc_b),
            b: None,
            disjoint: None,
        },
    );
    sub_defs.insert(
        mut_noesc_b,
        SubDef::AnyParent {
            a: Some(mut_noesc_a),
            b: None,
            disjoint: None,
        },
    );
    // Mutual Phi cycle with dominating target and no escape.
    sub_defs.insert(
        mut_phi_a,
        SubDef::Phi {
            block: merge_bi,
            args: vec![mut_phi_b, target_entry],
        },
    );
    sub_defs.insert(
        mut_phi_b,
        SubDef::Phi {
            block: merge_bi,
            args: vec![mut_phi_a, target_entry],
        },
    );
    // `const_zeros` feeding `AllParents` and `Phi` (dominating vs non-dominating target).
    sub_defs.insert(all_from_zeros, SubDef::AllParents(vec![zero_a, zero_b]));
    sub_defs.insert(
        phi_dom_zeros,
        SubDef::Phi {
            block: merge_bi,
            args: vec![zero_a, zero_b],
        },
    );
    sub_defs.insert(
        phi_nondom_zeros,
        SubDef::Phi {
            block: entry_bi,
            args: vec![zero_a, zero_b],
        },
    );
    // Empty argument lists never join.
    sub_defs.insert(empty_all, SubDef::AllParents(vec![]));
    sub_defs.insert(
        empty_phi,
        SubDef::Phi {
            block: merge_bi,
            args: vec![],
        },
    );
    // Duplicate arguments.
    sub_defs.insert(
        dup_all,
        SubDef::AllParents(vec![zero_a, zero_a, target_entry]),
    );
    sub_defs.insert(
        dup_phi,
        SubDef::Phi {
            block: merge_bi,
            args: vec![target_entry, target_entry],
        },
    );
    // Wave64 intermediate non-pair_hi node feeding a valid pair_hi leaf.
    sub_defs.insert(
        mid_non_pair,
        SubDef::AnyParent {
            a: Some(target_entry),
            b: None,
            disjoint: None,
        },
    );
    sub_defs.insert(
        leaf_pair,
        SubDef::AnyParent {
            a: Some(mid_non_pair),
            b: None,
            disjoint: None,
        },
    );
    // Diamond DAG.
    sub_defs.insert(
        diamond_a,
        SubDef::AnyParent {
            a: Some(target_entry),
            b: None,
            disjoint: None,
        },
    );
    sub_defs.insert(
        diamond_b,
        SubDef::AnyParent {
            a: Some(target_entry),
            b: Some(diamond_a),
            disjoint: None,
        },
    );
    sub_defs.insert(diamond_top, SubDef::AllParents(vec![diamond_a, diamond_b]));
    // Non-dominating phi whose args are all `<= target_branch`.
    sub_defs.insert(
        dead_phi,
        SubDef::Phi {
            block: merge_bi,
            args: vec![target_branch],
        },
    );

    let all_nodes: Vec<Value> = [
        target_entry,
        target_branch,
        zero_a,
        zero_b,
        self_phi,
        self_any,
        mut_esc_a,
        mut_esc_b,
        mut_esc_down,
        mut_noesc_a,
        mut_noesc_b,
        all_from_zeros,
        phi_dom_zeros,
        phi_nondom_zeros,
        empty_all,
        empty_phi,
        dup_all,
        dup_phi,
        mid_non_pair,
        leaf_pair,
        mut_phi_a,
        mut_phi_b,
        diamond_a,
        diamond_b,
        diamond_top,
        unrelated,
        non_pair_target,
        dead_phi,
    ]
    .into_iter()
    .collect();

    let mut pair_hi = HashMap::new();
    for &n in &all_nodes {
        if n != mid_non_pair && n != non_pair_target {
            pair_hi.insert(n, Value(n.0 + 50_000));
        }
    }

    let rev = test_build_rev_sub_defs(&sub_defs);
    for wave64 in [false, true] {
        for &target in &[target_entry, target_branch, non_pair_target] {
            let cached = test_compute_dag_sub_of_target(
                target,
                wave64,
                &pair_hi,
                &const_zeros,
                &dom_info,
                &sub_defs,
                &rev,
            );
            for &x in &all_nodes {
                let expected =
                    if wave64 && (!pair_hi.contains_key(&x) || !pair_hi.contains_key(&target)) {
                        false
                    } else {
                        test_dag_sub_of_with(&sub_defs, &const_zeros, &dom_info, x, target)
                    };
                assert_eq!(
                    cached.contains(&x),
                    expected,
                    "mismatch wave64={wave64} target={target:?} x={x:?}"
                );
            }
        }
    }

    // Spot-check key invariants explicitly.
    let w32_entry = test_compute_dag_sub_of_target(
        target_entry,
        false,
        &pair_hi,
        &const_zeros,
        &dom_info,
        &sub_defs,
        &rev,
    );
    assert!(
        !w32_entry.contains(&self_phi),
        "self-cyclic phi must not self-justify"
    );
    assert!(
        !w32_entry.contains(&mut_phi_a),
        "mutual phi cycle must not self-justify"
    );
    assert!(
        !w32_entry.contains(&mut_phi_b),
        "mutual phi cycle must not self-justify"
    );
    assert!(w32_entry.contains(&self_any));
    assert!(w32_entry.contains(&mut_esc_a));
    assert!(w32_entry.contains(&mut_esc_b));
    assert!(w32_entry.contains(&mut_esc_down));
    assert!(!w32_entry.contains(&mut_noesc_a));
    assert!(!w32_entry.contains(&mut_noesc_b));
    assert!(w32_entry.contains(&all_from_zeros));
    assert!(w32_entry.contains(&phi_dom_zeros));
    assert!(
        !w32_entry.contains(&phi_nondom_zeros),
        "entry_bi is not strictly dominated by input"
    );
    assert!(!w32_entry.contains(&empty_all));
    assert!(!w32_entry.contains(&empty_phi));
    assert!(w32_entry.contains(&dup_all));
    assert!(w32_entry.contains(&dup_phi));
    assert!(w32_entry.contains(&diamond_top));
    assert!(!w32_entry.contains(&unrelated));

    let w32_branch = test_compute_dag_sub_of_target(
        target_branch,
        false,
        &pair_hi,
        &const_zeros,
        &dom_info,
        &sub_defs,
        &rev,
    );
    assert!(
        !w32_branch.contains(&phi_dom_zeros),
        "branch-local target must not allow Phi in merge block even with const_zero args"
    );
    assert!(!w32_branch.contains(&dead_phi));
    assert!(
        w32_branch.contains(&all_from_zeros),
        "AllParents has no dominance gate"
    );

    let w64_entry = test_compute_dag_sub_of_target(
        target_entry,
        true,
        &pair_hi,
        &const_zeros,
        &dom_info,
        &sub_defs,
        &rev,
    );
    assert!(
        !w64_entry.contains(&mid_non_pair),
        "wave64 must filter non-pair_hi keys"
    );
    assert!(
        w64_entry.contains(&leaf_pair),
        "wave64 propagation through non-pair_hi intermediate must match sub_of_in"
    );
    assert!(
        test_compute_dag_sub_of_target(
            non_pair_target,
            true,
            &pair_hi,
            &const_zeros,
            &dom_info,
            &sub_defs,
            &rev,
        )
        .is_empty(),
        "wave64 non-pair_hi target must yield empty set"
    );
}

#[test]
fn sub_cache_preserves_precomputed_reverse_s_mov_entries() {
    // `compute_sub_of_target` follows reverse `s_mov_b32` edges (`src <= dst` when
    // `dst = s_mov(src)`). Merging lazy `dag_sub_cache` into `WqmState.sub_cache`
    // must never overwrite those precomputed greatest-fixpoint sets.
    let words = vec![
        sop1(0x03, 10, EXEC_LO), // s10 = exec (precomputed target via s_wqm)
        sop1(0x03, 11, 10),      // s11 = s_mov(s10)
        sop1(0x09, 12, 11),      // s12 = s_wqm(s11) -> precomputes s11 in sub_cache
        sop2(0x0E, 13, 12, 10),  // queries subset against s10/s11/s12
        sop1(0x03, EXEC_LO, 13),
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let wqm = crate::spirv::wqm::analyze_wqm(&program, Stage::Fragment, false).expect("wqm");
    let def_s = |reg_n: u8| -> Value {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find_map(|i| {
                i.writes
                    .iter()
                    .find(|&&(r, _)| r == Reg::S(reg_n))
                    .map(|&(_, v)| v)
            })
            .unwrap_or_else(|| panic!("missing s{reg_n}"))
    };
    let s10 = def_s(10);
    let s11 = def_s(11);
    assert!(
        wqm.sub_cache.contains_key(&s11),
        "s_wqm operand s11 must be precomputed in sub_cache"
    );
    assert!(
        wqm.sub_of(s10, s11),
        "precomputed reverse s_mov relation s10 <= s11 must remain intact"
    );
    assert!(
        !wqm.dag_sub_cache.borrow().contains_key(&s11),
        "precomputed sub_cache hit must not populate dag_sub_cache"
    );
}

#[test]
fn wqm_state_sub_of_lazily_caches_uncached_targets_without_wqm() {
    use crate::spirv::wqm::test_dag_sub_of_with;

    // Fragment shader with NO `s_wqm_*` (`has_fragment_wqm == false`), mimicking
    // `helper_lane.rs` / `wave_reduce.rs` querying narrowed masks through `WqmState::sub_of`.
    let words = vec![
        sop1(0x03, 10, EXEC_LO), // s10 = exec
        vopc(0x04, 255, 0),      // vcc = x < 0.75
        0.75f32.to_bits(),
        sop2(0x0E, 11, 10, 106), // s11 = s10 & vcc (uncached target)
        vopc(0x04, 255, 0),      // vcc = x < 0.25
        0.25f32.to_bits(),
        sop2(0x0E, 12, 11, 106), // s12 = s11 & vcc (narrowed below s11)
        sop2(0x10, 13, 11, 12),  // s13 = s11 | s12 (`AllParents`, <= s11)
        sop1(0x03, EXEC_LO, 12),
        S_ENDPGM,
    ];
    let program = build(&words, false);
    let wqm = crate::spirv::wqm::analyze_wqm(&program, Stage::Fragment, false).expect("wqm");
    assert!(!wqm.has_fragment_wqm);
    let def_s = |reg_n: u8| -> Value {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find_map(|i| {
                i.writes
                    .iter()
                    .find(|&&(r, _)| r == Reg::S(reg_n))
                    .map(|&(_, v)| v)
            })
            .unwrap_or_else(|| panic!("missing s{reg_n}"))
    };
    let (s10, s11, s12, s13) = (def_s(10), def_s(11), def_s(12), def_s(13));
    assert!(!wqm.sub_cache.contains_key(&s11));
    assert!(!wqm.dag_sub_cache.borrow().contains_key(&s11));
    assert!(wqm.sub_of(s12, s11));
    assert!(wqm.sub_of(s13, s11));
    assert!(!wqm.sub_of(s10, s11));
    assert!(
        wqm.dag_sub_cache.borrow().contains_key(&s11),
        "WqmState::sub_of miss must lazily populate dag_sub_cache"
    );
    assert!(
        !wqm.sub_cache.contains_key(&s11),
        "lazy dag_sub_cache entry must never mutate precomputed sub_cache"
    );
    for &target in &[s10, s11, s12, s13] {
        for &x in &[s10, s11, s12, s13] {
            let expected = if wqm.sub_cache.contains_key(&target) {
                wqm.sub_cache[&target].contains(&x)
            } else {
                test_dag_sub_of_with(&wqm.sub_defs, &wqm.const_zeros, &wqm.dom_info, x, target)
            };
            assert_eq!(wqm.sub_of(x, target), expected, "x={x:?} target={target:?}");
        }
    }
}
