//! Non-fragment `s_wqm_b32` and `s_wqm_b64` (#449):
//! - Mode 1 (ScalarInt): pure 4-bit nibble-OR on ordinary scalar integers across
//!   Compute (including partial-quad workgroups), Vertex, Mesh, and Fragment,
//!   in both wave32 and wave64, with zero subgroup capabilities.
//! - Mode 2 (IntToMask): integer-to-mask nibble-OR into EXEC/VCC across Compute,
//!   Mesh, Vertex, and Fragment (#446; with unlaunched-lane side effects
//!   still refused when `EXEC` turns unlaunched bits on).
//! - Mode 3 (LaneBool): Compute whole-quad (`total_threads % 4 == 0`) quad-OR
//!   via `OpGroupNonUniformQuadSwap`, `alu_spec.rs` `s_wqm_b32` `Ty::Bool`
//!   typing in Compute and Fragment, and preserved refusals (`"wqm partial
//!   quad"`, `"wqm in non-fragment stage"`, `"wave64 wqm b32"`, `"raw mask
//!   write"`, `"scc after arithmetic"`, `"unlaunched lane side effect"`, `"raw
//!   mask read"`).

use super::*;
use crate::io::Io;

const OUT: u64 = 0x1000;
const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const SCC: u32 = 253;
const LIT: u32 = 255;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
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

const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, data << 8 | addr]
}

fn build(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::ir::build(&code, wave64, 256).expect("decode")
}

fn empty_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn thread_id_io(program: &Program) -> Io {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 input");
    Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn compute_refusal(
    words: &[u32],
    wave64: bool,
    push_dwords: u32,
    local_size: [u32; 3],
) -> &'static str {
    let program = build(words, wave64);
    let io = if program.inputs.iter().any(|(r, _)| *r == Reg::V(0)) {
        thread_id_io(&program)
    } else {
        empty_io()
    };
    match emit_compute_with_lds(&program, &io, push_dwords, local_size, 0) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(_) => panic!("expected refusal, got a module"),
    }
}

fn stage_refusal(words: &[u32], wave64: bool, config: StageConfig) -> &'static str {
    let program = build(words, wave64);
    match emit_stage(&program, &empty_io(), RootMode::Legacy(6), config) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(_) => panic!("expected refusal, got a module"),
    }
}

fn ref_wqm32(x: u32) -> u32 {
    let mut out = 0u32;
    for q in 0..8 {
        if ((x >> (4 * q)) & 0xF) != 0 {
            out |= 0xF << (4 * q);
        }
    }
    out
}

fn ref_wqm64(x: u64) -> (u32, u32) {
    (ref_wqm32(x as u32), ref_wqm32((x >> 32) as u32))
}

#[test]
fn scalar_int_wqm_b32_and_b64_match_isa_nibble_or_across_stages_and_waves() {
    // Exhaustive nibble patterns for `s_wqm_b32 s4, s2` + live SCC in s5,
    // including partial-quad Compute `local_size = [5, 1, 1]` and wave64!
    let mut words32 = vec![
        vop1(1, 1, 128),           // v1 = 0
        sop1(0x09, 4, 2),          // s_wqm_b32 s4, s2
        sop2(0x0A, 5, 0x81, 0x80), // s_cselect_b32 s5, 1, 0 (live SCC)
        vop1(1, 0, 4),             // v0 = s4
    ];
    words32.extend(store(1, 0, 0));
    words32.push(vop1(1, 0, 5)); // v0 = s5
    words32.extend(store(1, 0, 4));
    words32.push(S_ENDPGM);

    let patterns = [
        0x0000_0000u32,
        0x0000_0001,
        0x0000_0010,
        0x8000_0000,
        0x1248_0000,
        0xFFFF_FFFF,
        0x0000_1001,
    ];
    for wave64 in [false, true] {
        let prog = build(&words32, wave64);
        let module = emit_compute_with_lds(&prog, &empty_io(), 3, [5, 1, 1], 0)
            .expect("scalar int s_wqm_b32 in partial-quad compute");
        assert_eq!(module.required_subgroup_size, None);
        assert!(!module.uses_subgroup_ballot);
        dump_module(&format!("cs_wqm_scalar_b32_w64_{wave64}"), &module.words);
        for &pat in &patterns {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32, pat],
                &mut mem,
            );
            let want = ref_wqm32(pat);
            let want_scc = u32::from(want != 0);
            assert_eq!(mem[&OUT], want, "wave64={wave64} pat={pat:#x}");
            assert_eq!(
                mem[&(OUT + 4)],
                want_scc,
                "scc wave64={wave64} pat={pat:#x}"
            );
        }
    }

    // `s_wqm_b64 s[4:5], s[2:3]` + live SCC in s6, plus reading high half `s5`
    // as an ordinary `Ty::U32` (NOT tainted by `mask_high`!).
    let mut words64 = vec![
        vop1(1, 1, 128),           // v1 = 0
        sop1(0x0A, 4, 2),          // s_wqm_b64 s[4:5], s[2:3]
        sop2(0x0A, 6, 0x81, 0x80), // s_cselect_b32 s6, 1, 0 (live SCC)
        vop1(1, 0, 4),             // v0 = s4
    ];
    words64.extend(store(1, 0, 0));
    words64.push(vop1(1, 0, 5)); // v0 = s5 (must be ordinary Ty::U32!)
    words64.extend(store(1, 0, 4));
    words64.push(vop1(1, 0, 6)); // v0 = s6
    words64.extend(store(1, 0, 8));
    words64.push(S_ENDPGM);

    let pairs = [
        0u64,
        0x0000_0001_0000_0000,
        0x0000_0010_0000_0001,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    for wave64 in [false, true] {
        let prog = build(&words64, wave64);
        let module = emit_compute_with_lds(&prog, &empty_io(), 4, [5, 1, 1], 0)
            .expect("scalar int s_wqm_b64 in partial-quad compute");
        assert_eq!(module.required_subgroup_size, None);
        assert!(!module.uses_subgroup_ballot);
        dump_module(&format!("cs_wqm_scalar_b64_w64_{wave64}"), &module.words);
        for &pair in &pairs {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &module.words,
                &[
                    OUT as u32,
                    (OUT >> 32) as u32,
                    pair as u32,
                    (pair >> 32) as u32,
                ],
                &mut mem,
            );
            let (want_lo, want_hi) = ref_wqm64(pair);
            let want_scc = u32::from((want_lo | want_hi) != 0);
            assert_eq!(mem[&OUT], want_lo);
            assert_eq!(mem[&(OUT + 4)], want_hi);
            assert_eq!(mem[&(OUT + 8)], want_scc);
        }
    }

    // Scalar integer `s_wqm_b32` and `s_wqm_b64` also work in Vertex and Fragment
    // with zero subgroup capabilities.
    let gfx_root = RootBlock::layout(&[RootShape::Constants(4)], true).expect("root");
    let gfx_bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
    ];
    let vs_exp = exp_inst(12, 0xF, 0, 1, 1, 1, true, false);
    let vs_words = [
        sop1(0x09, 4, 0), // s_wqm_b32 s4, s0
        sop1(0x0A, 6, 2), // s_wqm_b64 s[6:7], s[2:3]
        vop1(1, 0, 4),    // v0 = s4
        vop1(1, 1, 7),    // v1 = s7
        vs_exp[0],
        vs_exp[1],
        S_ENDPGM,
    ];
    let vs_prog = build(&vs_words, false);
    let vs_mod = emit_vertex_root(
        &vs_prog,
        &empty_io(),
        &gfx_root,
        &gfx_bindings,
        VertexOptions::default(),
    )
    .expect("scalar int s_wqm in vertex");
    assert_eq!(vs_mod.required_subgroup_size, None);
    dump_module("vs_wqm_scalar_int", &vs_mod.words);
    let mut vs_mem = std::collections::BTreeMap::new();
    let vs_out = eval_spirv_stage(
        &vs_mod.words,
        &[0x0001_0000, 0, 0, 0x0020_0000],
        &mut vs_mem,
        &[],
    );
    assert_eq!(vs_out[&(11, 0)][0], 0x000F_0000);
    assert_eq!(vs_out[&(11, 0)][1], 0x00F0_0000);

    let fs_exp = exp_inst(0, 0xF, 0, 1, 1, 1, true, true);
    let fs_words = [
        sop1(0x09, 4, 0), // s_wqm_b32 s4, s0
        sop1(0x0A, 6, 2), // s_wqm_b64 s[6:7], s[2:3]
        vop1(1, 0, 4),    // v0 = s4
        vop1(1, 1, 7),    // v1 = s7
        fs_exp[0],
        fs_exp[1],
        S_ENDPGM,
    ];
    let fs_prog = build(&fs_words, false);
    let fs_mod = emit_fragment_root(&fs_prog, &empty_io(), &gfx_root, &gfx_bindings)
        .expect("scalar int s_wqm in fragment");
    assert_eq!(fs_mod.required_subgroup_size, None);
    dump_module("fs_wqm_scalar_int", &fs_mod.words);
    let mut fs_mem = std::collections::BTreeMap::new();
    let fs_out = eval_spirv_stage(
        &fs_mod.words,
        &[0x0000_1001, 0, 0, 0x0000_0080],
        &mut fs_mem,
        &[],
    );
    assert_eq!(fs_out[&(30, 0)][0], 0x0000_F00F);
    assert_eq!(fs_out[&(30, 0)][1], 0x0000_00F0);
}

#[test]
fn int_to_mask_wqm_exec_and_refusals() {
    // Mode 2 Compute wave32: `s2 = 0x0000_0101` (bits 0 and 8) -> `s_wqm_b32 exec_lo, s2`
    // enables lanes `{0..3, 8..11}`, stores 9 on active lanes, restores EXEC, stores 0
    // on inactive lanes, plus checks live SCC (`SCC = 1` vs `0` for `s2 = 0`).
    let mut words32 = vec![
        vop1(1, 1, 128),            // v1 = 0
        sop1(0x03, 12, EXEC_LO),    // s12 = exec_lo
        sop1(0x09, EXEC_LO, 2),     // s_wqm_b32 exec_lo, s2 (live SCC)
        sop2(0x0A, 13, 0x81, 0x80), // s13 = SCC ? 1 : 0
        vop1(1, 1, 0x89),           // v1 = 9 on nibble-OR'd lanes
        sop1(0x03, EXEC_LO, 12),    // restore exec_lo
        0x3400_0082,                // v0 = v0 << 2
    ];
    words32.extend(store(0, 1, 0));
    words32.push(vop1(1, 2, 13)); // v2 = s13
    words32.extend(store(0, 2, 128)); // offset 128: SCC flag per lane
    words32.push(S_ENDPGM);

    let prog32 = build(&words32, false);
    let mod32 =
        emit_compute(&prog32, &thread_id_io(&prog32), 3, [32, 1, 1]).expect("int-to-mask w32");
    assert_eq!(mod32.required_subgroup_size, Some(32));
    assert!(!mod32.uses_subgroup_ballot);
    dump_module("cs_wqm_int_to_mask_w32", &mod32.words);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mod32.words,
        &[OUT as u32, (OUT >> 32) as u32, 0x0000_0101],
        32,
        &mut mem,
    );
    for lane in 0..32u64 {
        let want = if lane < 4 || (8..12).contains(&lane) {
            9
        } else {
            0
        };
        assert_eq!(mem[&(OUT + 4 * lane)], want, "lane {lane}");
        assert_eq!(mem[&(OUT + 128 + 4 * lane)], 1);
    }

    let mut mem0 = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mod32.words,
        &[OUT as u32, (OUT >> 32) as u32, 0],
        32,
        &mut mem0,
    );
    for lane in 0..32u64 {
        assert_eq!(mem0[&(OUT + 4 * lane)], 0);
        assert_eq!(mem0[&(OUT + 128 + 4 * lane)], 0);
    }

    // Mode 2 Compute wave64: `s[2:3] = (0x0000_0001, 0x0000_0010)` -> `{0..3, 36..39}`.
    let mut words64 = vec![
        vop1(1, 1, 128),         // v1 = 0
        sop1(0x04, 12, EXEC_LO), // s[12:13] = exec
        sop1(0x0A, EXEC_LO, 2),  // s_wqm_b64 exec, s[2:3]
        vop1(1, 1, 0x89),        // v1 = 9
        sop1(0x04, EXEC_LO, 12), // restore exec
        0x3400_0082,             // v0 = v0 << 2
    ];
    words64.extend(store(0, 1, 0));
    words64.push(S_ENDPGM);

    let prog64 = build(&words64, true);
    let mod64 =
        emit_compute(&prog64, &thread_id_io(&prog64), 4, [64, 1, 1]).expect("int-to-mask w64");
    assert_eq!(mod64.required_subgroup_size, Some(64));
    assert!(!mod64.uses_subgroup_ballot);
    dump_module("cs_wqm_int_to_mask_w64", &mod64.words);

    let mut mem64 = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mod64.words,
        &[OUT as u32, (OUT >> 32) as u32, 0x0000_0001, 0x0000_0010],
        64,
        &mut mem64,
    );
    for lane in 0..64u64 {
        let want = if lane < 4 || (36..40).contains(&lane) {
            9
        } else {
            0
        };
        assert_eq!(mem64[&(OUT + 4 * lane)], want, "lane {lane}");
    }

    // Graphics stages now lift Mode 2 into EXEC with `required_subgroup_size == Some(32)`
    // (#446); with a following export under unlaunched `s0`, it still refuses
    // `"unlaunched lane side effect"`.
    let gfx_b32 = [sop1(0x09, EXEC_LO, 0), S_ENDPGM];
    for (label, config) in [
        ("frag_b32", StageConfig::Fragment),
        ("vert_b32", StageConfig::Vertex),
    ] {
        let m = emit_stage(
            &build(&gfx_b32, false),
            &no_io(),
            RootMode::Legacy(2),
            config,
        )
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert_eq!(m.required_subgroup_size, Some(32), "{label}");
    }
    let gfx_b64 = [sop1(0x0A, EXEC_LO, 0), S_ENDPGM];
    let m = emit_stage(
        &build(&gfx_b64, false),
        &no_io(),
        RootMode::Legacy(2),
        StageConfig::Fragment,
    )
    .expect("frag_b64 lifts");
    assert_eq!(m.required_subgroup_size, Some(32));

    let mut gfx_b32_exp = vec![sop1(0x09, EXEC_LO, 0), vop1(1, 1, 128)];
    gfx_b32_exp.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    gfx_b32_exp.push(S_ENDPGM);
    assert_eq!(
        stage_refusal(&gfx_b32_exp, false, StageConfig::Fragment),
        "unlaunched lane side effect"
    );
    // Wave64 `s_wqm_b32` writing EXEC or reading lane-bool refuses `"wave64 wqm b32"`.
    assert_eq!(
        compute_refusal(&[sop1(0x09, EXEC_LO, 0), S_ENDPGM], true, 2, [64, 1, 1]),
        "wave64 wqm b32"
    );
    assert_eq!(
        compute_refusal(&[sop1(0x09, 4, EXEC_LO), S_ENDPGM], true, 2, [64, 1, 1]),
        "wave64 wqm b32"
    );
}

#[test]
fn lane_bool_compute_quad_any_quad_exec_store_and_partial_wave_whole_quads() {
    // 1. Quad-only Compute reduction (`v_cmp` -> `s_wqm_b32` -> `v_cndmask_b32`),
    //    NO ballot or EXEC branch: `required_subgroup_size == None`!
    let mut quad_only = vec![
        vopc(0xC2, 128 + 1, 0), // v_cmp_eq_u32 vcc, 1, v0
        vopc(0xC2, 128 + 9, 0), // overwrite test? use s_or below instead:
    ];
    quad_only.clear();
    quad_only.extend([
        vopc(0xC2, 128 + 1, 0),   // v_cmp_eq_u32 vcc_lo, 1, v0 (lane 1)
        sop1(0x03, 4, VCC_LO),    // s4 = (lane == 1)
        vopc(0xC2, 128 + 9, 0),   // v_cmp_eq_u32 vcc_lo, 9, v0 (lane 9)
        sop2(0x10, 4, 4, VCC_LO), // s_or_b32 s4, s4, vcc_lo (wait: Compute s_or_b32 writes U32!)
    ]);
    // Keep pure bool dwords: use v_cmp_eq_u32 -> s_wqm_b32 s4, vcc_lo -> v_cndmask_b32.
    quad_only.clear();
    quad_only.extend([
        vopc(0xC2, 128 + 1, 0), // v_cmp_eq_u32 vcc_lo, 1, v0 (lane 1)
        sop1(0x09, 4, VCC_LO),  // s_wqm_b32 s4, vcc_lo -> quad 0 (lanes 0..3)
        0xD501_0001,            // v_cndmask_b32 v1, 0, 1, s4
        (4 << 18) | (129 << 9) | 128,
        0x3400_0082, // v0 = v0 << 2
    ]);
    quad_only.extend(store(0, 1, 0));
    quad_only.push(S_ENDPGM);

    let prog_q = build(&quad_only, false);
    let mod_q = emit_compute(&prog_q, &thread_id_io(&prog_q), 2, [32, 1, 1]).expect("quad-only");
    assert_eq!(mod_q.required_subgroup_size, None);
    assert!(!mod_q.uses_subgroup_ballot);
    dump_module("cs_wqm_quad_only", &mod_q.words);

    let mut mem_q = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mod_q.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem_q,
    );
    for lane in 0..32u64 {
        assert_eq!(mem_q[&(OUT + 4 * lane)], u32::from(lane < 4));
    }

    // 2. Quad-widened EXEC + store (`s_and_saveexec` -> `s_wqm_b32 exec_lo, exec_lo`
    //    -> `global_store_dword` -> restore): `"side effect in wqm"` MUST NOT fire!
    let mut widen_store = vec![
        vop1(1, 1, 128),              // v1 = 0
        vopc(0xC2, 128 + 2, 0),       // v_cmp_eq_u32 vcc_lo, 2, v0 (lane 2)
        sop1(0x3C, 4, VCC_LO),        // s_and_saveexec_b32 s4, vcc_lo
        sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo -> lanes 0..3
        vop1(1, 1, 128 + 9),          // v1 = 9
        0x3400_0082,                  // v0 = v0 << 2
    ];
    widen_store.extend(store(0, 1, 0));
    widen_store.push(sop1(0x03, EXEC_LO, 4)); // restore exec_lo
    widen_store.push(S_ENDPGM);

    let prog_w = build(&widen_store, false);
    let mod_w = emit_compute(&prog_w, &thread_id_io(&prog_w), 2, [32, 1, 1]).expect("widen store");
    dump_module("cs_wqm_exec_store", &mod_w.words);

    let mut mem_w = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mod_w.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem_w,
    );
    for lane in 0..32u64 {
        if lane < 4 {
            assert_eq!(mem_w.get(&(OUT + 4 * lane)).copied(), Some(9));
        } else {
            assert_eq!(mem_w.get(&(OUT + 4 * lane)).copied(), None);
        }
    }

    // 3. Partial-wave whole-quad Compute (`local_size = [12, 1, 1]`): lane 8 active,
    //    `s_wqm_b32 s4, vcc_lo` with live SCC succeeds because `12 % 4 == 0`!
    let mut partial_ok = vec![
        vop1(1, 1, 128),        // v1 = 0
        vopc(0xC2, 128 + 8, 0), // v_cmp_eq_u32 vcc_lo, 8, v0 (lane 8)
        sop1(0x09, 4, VCC_LO),  // s_wqm_b32 s4, vcc_lo (live SCC)
        0xBF84_0002,            // s_cbranch_scc0 -> end
        0xD501_0001,            // v_cndmask_b32 v1, 0, 1, s4
        (4 << 18) | (129 << 9) | 128,
        0x3400_0082, // v0 = v0 << 2
    ];
    partial_ok.extend(store(0, 1, 0));
    partial_ok.push(S_ENDPGM);

    let prog_p = build(&partial_ok, false);
    let mod_p =
        emit_compute(&prog_p, &thread_id_io(&prog_p), 2, [12, 1, 1]).expect("12%4==0 whole quads");
    assert_eq!(mod_p.required_subgroup_size, Some(32));
    assert!(mod_p.uses_subgroup_ballot);
    dump_module("cs_wqm_partial_wave_12", &mod_p.words);

    let mut mem_p = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mod_p.words,
        &[OUT as u32, (OUT >> 32) as u32],
        12,
        &mut mem_p,
    );
    for lane in 0..12u64 {
        let want = u32::from((8..12).contains(&lane));
        assert_eq!(mem_p[&(OUT + 4 * lane)], want, "lane {lane}");
    }

    // 4. `s_wqm_b32 s4, exec_lo` typing regression check: `s4` MUST be `Ty::Bool` and
    //    feed `v_cndmask_b32` and `s_mov_b32 exec_lo, s4` in BOTH Compute and Fragment!
    let mut type_check = vec![
        sop1(0x09, 4, EXEC_LO), // s_wqm_b32 s4, exec_lo
        0xD501_0001,            // v_cndmask_b32 v1, 0, 1, s4
        (4 << 18) | (129 << 9) | 128,
        sop1(0x03, EXEC_LO, 4), // s_mov_b32 exec_lo, s4
        vop1(1, 2, 129),        // v2 = 1
        0x3400_0082,            // v0 = v0 << 2
    ];
    type_check.extend(store(0, 2, 0));
    type_check.push(S_ENDPGM);

    let prog_t = build(&type_check, false);
    let mod_t = emit_compute(&prog_t, &thread_id_io(&prog_t), 2, [32, 1, 1]).expect("s4 Ty::Bool");
    dump_module("cs_wqm_b32_bool_type", &mod_t.words);

    let fs_exp = exp_inst(0, 0xF, 1, 1, 1, 1, true, true);
    let fs_bool = [
        sop1(0x03, 5, EXEC_LO),    // s_mov_b32 s5, exec_lo
        sop1(0x09, 4, EXEC_LO),    // s_wqm_b32 s4, exec_lo -> s4: Ty::Bool
        sop2(0x0E, 6, 4, EXEC_LO), // s_and_b32 s6, s4, exec_lo (feeds s_and_b32 as Ty::Bool!)
        0xD501_0001,               // v_cndmask_b32 v1, 0, 1.0, s6
        (6 << 18) | (242 << 9) | 128,
        sop1(0x03, EXEC_LO, 4), // s_mov_b32 exec_lo, s4 (feeds EXEC_LO!)
        vop1(1, 2, 242),        // v2 = 1.0
        sop1(0x03, EXEC_LO, 5), // s_mov_b32 exec_lo, s5 (restore exact EXEC before exp)
        fs_exp[0],
        fs_exp[1],
        S_ENDPGM,
    ];
    let fs_root = RootBlock::layout(&[RootShape::Constants(2)], true).expect("root");
    let fs_bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let fs_t = emit_fragment_root(&build(&fs_bool, false), &empty_io(), &fs_root, &fs_bindings)
        .expect("fragment s_wqm_b32 s4, exec_lo Ty::Bool");
    dump_module("fs_wqm_b32_bool_type", &fs_t.words);
}

#[test]
fn wqm_scc_and_mandatory_refusals() {
    // Live SCC on LaneBool `s_wqm_b32` with `s_cbranch_scc0`:
    // threshold in `s2`: `s2 = 5` -> SCC = 1; `s2 = 99` -> SCC = 0.
    let mut scc_prog = vec![
        vop1(1, 1, 128),       // v1 = 0
        vopc(0xC2, 2, 0),      // v_cmp_eq_u32 vcc_lo, s2, v0
        sop1(0x09, 4, VCC_LO), // s_wqm_b32 s4, vcc_lo
        0xBF84_0001,           // s_cbranch_scc0 -> skip v1 = 42
        vop1(1, 1, 128 + 42),  // v1 = 42
        0x3400_0082,           // v0 = v0 << 2
    ];
    scc_prog.extend(store(0, 1, 0));
    scc_prog.push(S_ENDPGM);

    let prog = build(&scc_prog, false);
    let module = emit_compute(&prog, &thread_id_io(&prog), 3, [32, 1, 1]).expect("live SCC");
    assert_eq!(module.required_subgroup_size, Some(32));
    assert!(module.uses_subgroup_ballot);
    dump_module("cs_wqm_live_scc", &module.words);

    for (s2, want0) in [(5u32, 42u32), (99, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, s2],
            32,
            &mut mem,
        );
        assert_eq!(mem[&OUT], want0, "s2={s2}");
    }

    // 1. `"wqm partial quad"` for Compute `total_threads % 4 != 0` on LaneBool.
    let lane_bool = [vopc(0xC2, 128 + 1, 0), sop1(0x09, 4, VCC_LO), S_ENDPGM];
    for local in [[5, 1, 1], [3, 1, 1], [10, 1, 1], [0, 4, 1]] {
        assert_eq!(
            compute_refusal(&lane_bool, false, 2, local),
            "wqm partial quad",
            "local={local:?}"
        );
    }

    // 2. `"wqm in non-fragment stage"` for Vertex LaneBool.
    assert_eq!(
        stage_refusal(
            &[sop1(0x09, 4, EXEC_LO), S_ENDPGM],
            false,
            StageConfig::Vertex
        ),
        "wqm in non-fragment stage"
    );
    assert_eq!(
        stage_refusal(
            &[sop1(0x0A, 4, EXEC_LO), S_ENDPGM],
            false,
            StageConfig::Vertex
        ),
        "wqm in non-fragment stage"
    );

    // 3. `"raw mask write"` for `scc` (`Const(253)`) or `vccz`/`execz` (`Const(251/252)`).
    for bad_src in [251u32, 252, SCC] {
        assert_eq!(
            compute_refusal(&[sop1(0x09, 4, bad_src), S_ENDPGM], false, 2, [32, 1, 1]),
            "raw mask write",
            "src={bad_src}"
        );
    }

    // 4. `"scc after arithmetic"` for wave32 `s_not_b64` -> `s_wqm_b64` with live SCC,
    //    and for partial-wave `s_not_b32` -> `s_wqm_b32` with live SCC on `[12, 1, 1]`.
    assert_eq!(
        compute_refusal(
            &[
                sop1(0x08, 4, EXEC_LO), // s_not_b64 s[4:5], exec
                sop1(0x0A, 6, 4),       // s_wqm_b64 s[6:7], s[4:5]
                0xBF84_0001,            // s_cbranch_scc0 -> end
                vop1(1, 0, 129),        // v0 = 1
                S_ENDPGM,
            ],
            false,
            2,
            [32, 1, 1]
        ),
        "scc after arithmetic"
    );
    assert_eq!(
        compute_refusal(
            &[
                sop2(0x12, VCC_LO, EXEC_LO, 193), // s_xor_b32 vcc_lo, exec_lo, -1
                sop1(0x09, 5, VCC_LO),            // s_wqm_b32 s5, vcc_lo
                0xBF84_0001,                      // s_cbranch_scc0 -> end
                vop1(1, 0, 129),                  // v0 = 1
                S_ENDPGM,
            ],
            false,
            2,
            [12, 1, 1]
        ),
        "scc after arithmetic"
    );

    // 5. `"unlaunched lane side effect"` on `[12, 1, 1]` when nonzero bits enter EXEC.
    let mut unlaunched_exec = vec![
        vop1(1, 0, 128),        // v0 = 0
        vop1(1, 1, 129),        // v1 = 1
        sop1(0x09, EXEC_LO, 2), // s_wqm_b32 exec_lo, s2 (Mode 2 nonzero int)
    ];
    unlaunched_exec.extend(store(0, 1, 0));
    unlaunched_exec.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&unlaunched_exec, false, 3, [12, 1, 1]),
        "unlaunched lane side effect"
    );

    // 6. High half `s5` of wave32 `s_wqm_b64 s[4:5], exec`: plain `v_mov_b32 v0, s5`
    //    materialises `wave32_upper_bits` (0), while `v_add_nc_u32` refuses as `"raw mask read"`.
    let mut read_hi_mov = vec![
        vop1(1, 1, 128),        // v1 = 0
        sop1(0x0A, 4, EXEC_LO), // s_wqm_b64 s[4:5], exec (s5 is Ty::Bool, upper bits Zero)
        vop1(1, 0, 5),          // v0 = s5 -> 0
    ];
    read_hi_mov.extend(store(1, 0, 0));
    read_hi_mov.push(S_ENDPGM);
    let p_hi_mov = build(&read_hi_mov, false);
    let m_hi_mov = emit_compute(&p_hi_mov, &empty_io(), 2, [32, 1, 1])
        .expect("wave32 v_mov_b32 s5 materialises wave32_upper_bits");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m_hi_mov.words, &[OUT as u32, 0], 32, &mut mem);
    assert_eq!(mem[&OUT], 0);

    let mut read_hi_bad = vec![
        vop1(1, 1, 128),        // v1 = 0
        sop1(0x0A, 4, EXEC_LO), // s_wqm_b64 s[4:5], exec (s5 is Ty::Bool)
        0x4A00_0205,            // v_add_nc_u32 v0, s5, v1 -> raw mask read!
    ];
    read_hi_bad.extend(store(1, 0, 0));
    read_hi_bad.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&read_hi_bad, false, 2, [32, 1, 1]),
        "raw mask read"
    );

    // 7. Preserved Fragment `"side effect in wqm"`.
    let mut frag_side = vec![
        vop1(1, 0, 128),
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        sop1(0x08, EXEC_LO, EXEC_LO), // s_not_b64 exec, exec -> drops exact_of
        vop1(1, 1, 129),
    ];
    frag_side.extend(store(0, 1, 0));
    frag_side.push(S_ENDPGM);
    assert_eq!(
        stage_refusal(&frag_side, false, StageConfig::Fragment),
        "side effect in wqm"
    );

    // 8. Non-quad-aligned partial wave (`[5, 1, 1]` wave32 and `[37, 1, 1]` wave64):
    //    nibble widening across the launched boundary can enable unlaunched bits
    //    unless the source dword is provably zero (#449 Codex R1).
    let mut partial_wqm32 = vec![
        vop1(1, 0, 128),             // v0 = 0
        sop2(0x0E, 4, EXEC_LO, 193), // s_and_b32 s4, exec_lo, -1 (bits 5..32 zero, 0..5 nonzero)
        sop1(0x09, VCC_LO, 4),       // s_wqm_b32 vcc_lo, s4 -> 0xff sets unlaunched bits 5..7!
        sop1(0x0F, 6, VCC_LO),       // s_bcnt1_i32_b32 s6, vcc_lo
        vop1(1, 1, 6),               // v1 = s6
    ];
    partial_wqm32.extend(store(0, 1, 0));
    partial_wqm32.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&partial_wqm32, false, 2, [5, 1, 1]),
        "unlaunched mask bits"
    );

    let mut partial_wqm64 = vec![
        vop1(1, 0, 128),             // v0 = 0
        sop2(0x0F, 4, EXEC_LO, 193), // s_and_b64 s[4:5], exec, -1
        sop1(0x0A, VCC_LO, 4),       // s_wqm_b64 vcc, s[4:5] -> sets unlaunched bits 37..39!
        sop1(0x10, 6, VCC_LO),       // s_bcnt1_i32_b64 s6, vcc
        vop1(1, 1, 6),               // v1 = s6
    ];
    partial_wqm64.extend(store(0, 1, 0));
    partial_wqm64.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&partial_wqm64, true, 2, [37, 1, 1]),
        "unlaunched mask bits"
    );

    // A provably zero source on `[5, 1, 1]` stays `UnlaunchedBits::Zero`, and
    // quad-aligned partial waves (`[4, 1, 1]`, `[8, 1, 1]`) remain accepted.
    let mut zero_src = vec![
        vop1(1, 0, 128),         // v0 = 0
        sop1(0x09, VCC_LO, 128), // s_wqm_b32 vcc_lo, 0 -> provably 0
        sop1(0x0F, 6, VCC_LO),   // s_bcnt1_i32_b32 s6, vcc_lo -> 0
        vop1(1, 1, 6),
    ];
    zero_src.extend(store(0, 1, 0));
    zero_src.push(S_ENDPGM);
    let zero_prog = build(&zero_src, false);
    let zero_mod =
        emit_compute(&zero_prog, &empty_io(), 2, [5, 1, 1]).expect("zero source [5,1,1]");
    let mut zero_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &zero_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        5,
        &mut zero_mem,
    );
    assert_eq!(zero_mem[&OUT], 0);

    for threads in [4u32, 8] {
        let qa_prog = build(&partial_wqm32, false);
        let qa_mod =
            emit_compute(&qa_prog, &empty_io(), 2, [threads, 1, 1]).expect("quad-aligned partial");
        let mut qa_mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &qa_mod.words,
            &[OUT as u32, (OUT >> 32) as u32],
            threads as usize,
            &mut qa_mem,
        );
        assert_eq!(qa_mem[&OUT], threads, "threads={threads}");
    }
}

/// Mirror of `scc.rs::run_wqm_scalar`, `execwave.rs` W15–W17, and `branches.rs`
/// quad-only Compute case (word-for-word per AGENTS.md).
#[test]
fn demo_programs_match_reference_on_interpreter() {
    // 1. `scc.rs::run_wqm_scalar`
    let scc_words = [
        vop1(1, 1, 128),    // v1 = 0
        sop1(0x03, 4, LIT), // s_mov_b32 s4, lit(0x0010_0001)
        0x0010_0001,
        sop1(0x09, 6, 4),          // s_wqm_b32 s6, s4 -> 0x00F0_000F, SCC = 1
        sop2(0x0A, 7, 0x81, 0x80), // s_cselect_b32 s7, 1, 0
        sop1(0x09, 8, 128),        // s_wqm_b32 s8, 0 -> 0, SCC = 0
        sop2(0x0A, 9, 0x81, 0x80), // s_cselect_b32 s9, 1, 0
        sop1(0x03, 10, LIT),       // s_mov_b32 s10, lit(0x0000_0000)
        0x0000_0000,
        sop1(0x03, 11, LIT), // s_mov_b32 s11, lit(0x0000_0020)
        0x0000_0020,
        sop1(0x0A, 12, 10), // s_wqm_b64 s[12:13], s[10:11] -> (0, 0xF0), SCC = 1
        sop2(0x0A, 14, 0x81, 0x80), // s_cselect_b32 s14, 1, 0
        vop1(1, 0, 6),
        store(1, 0, 0)[0],
        store(1, 0, 0)[1],
        vop1(1, 0, 7),
        store(1, 0, 4)[0],
        store(1, 0, 4)[1],
        vop1(1, 0, 8),
        store(1, 0, 8)[0],
        store(1, 0, 8)[1],
        vop1(1, 0, 9),
        store(1, 0, 12)[0],
        store(1, 0, 12)[1],
        vop1(1, 0, 12),
        store(1, 0, 16)[0],
        store(1, 0, 16)[1],
        vop1(1, 0, 13),
        store(1, 0, 20)[0],
        store(1, 0, 20)[1],
        vop1(1, 0, 14),
        store(1, 0, 24)[0],
        store(1, 0, 24)[1],
        S_ENDPGM,
    ];
    let scc_prog = build(&scc_words, false);
    let scc_mod = emit_compute(&scc_prog, &empty_io(), 2, [1, 1, 1]).expect("scc wqm");
    assert_eq!(scc_mod.required_subgroup_size, None);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&scc_mod.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let got: Vec<u32> = (0..7).map(|i| mem[&(OUT + i * 4)]).collect();
    assert_eq!(got, [0x00F0_000F, 1, 0, 0, 0, 0x0000_00F0, 1]);

    // 2. `execwave.rs` W15 (quad widening into EXEC + store)
    let w15_words: [u32; 14] = [
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7D84_0084, // v_cmp_eq_u32 vcc, 4, v0 (lane 1)
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7DA4_00A4, // v_cmpx_eq_u32 36, v0 (lane 9)
        0x88FE_6A7E, // s_or_b64 exec, exec, vcc
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0x7E02_0289, // v_mov_b32 v1, 9
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF81_0000, // s_endpgm
        0xBF81_0000, // pad? Wait: remove unused pad in demo too
        0xBF81_0000,
    ];
    let w15_words = &w15_words[..12];
    for wave64 in [false, true] {
        let threads = if wave64 { 64 } else { 32 };
        let prog = build(w15_words, wave64);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [threads, 1, 1]).expect("W15");
        assert_eq!(module.required_subgroup_size, None);
        let mut m = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32],
            threads as usize,
            &mut m,
        );
        for lane in 0..threads as u64 {
            let active = lane < 4 || (8..12).contains(&lane);
            assert_eq!(m.get(&(OUT + 4 * lane)).copied(), active.then_some(9));
        }
    }

    // 3. `execwave.rs` W16 (quad-any predicate + live SCC branch + v_cndmask)
    let w16_words: [u32; 11] = [
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7D84_0084, // v_cmp_eq_u32 vcc, 4, v0 (lane 1)
        0x878E_7E6A, // s_and_b64 s[14:15], vcc, exec (zeroes wave32 upper bits)
        0xBE8C_0A0E, // s_wqm_b64 s[12:13], s[14:15]
        0xBF84_0002, // s_cbranch_scc0 -> store
        0xD501_0001, // v_cndmask_b32 v1, 0, 7, s[12:13]
        (12 << 18) | (135 << 9) | 128,
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // s_endpgm
    ];
    for wave64 in [false, true] {
        let threads = if wave64 { 64 } else { 32 };
        let prog = build(&w16_words, wave64);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [threads, 1, 1]).expect("W16");
        assert_eq!(module.required_subgroup_size, Some(threads));
        let mut m = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32],
            threads as usize,
            &mut m,
        );
        for lane in 0..threads as u64 {
            assert_eq!(m[&(OUT + 4 * lane)], if lane < 4 { 7 } else { 0 });
        }
    }

    // 4. `execwave.rs` W17 (scalar integer nibble-OR + live SCC, `required_subgroup_size == None`)
    let w17_words: [u32; 11] = [
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0xBE8C_03FF, // s_mov_b32 s12, lit(0x1001)
        0x0000_1001,
        0xBE8E_090C, // s_wqm_b32 s14, s12
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF84_0001, // s_cbranch_scc0 -> store
        0x7E02_020E, // v_mov_b32 v1, s14
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // s_endpgm
        0xBF81_0000,
    ];
    let w17_words = &w17_words[..10];
    for wave64 in [false, true] {
        let threads = if wave64 { 64 } else { 32 };
        let prog = build(w17_words, wave64);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [threads, 1, 1]).expect("W17");
        assert_eq!(module.required_subgroup_size, None);
        let mut m = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32],
            threads as usize,
            &mut m,
        );
        for lane in 0..threads as u64 {
            assert_eq!(m[&(OUT + 4 * lane)], 0xF00F);
        }
    }

    // 5. `branches.rs` quad-only Compute case (`v_cmp` -> `s_wqm_b32` -> `v_cndmask`,
    //    `required_subgroup_size == None`)
    let branches_wqm_words: [u32; 8] = [
        0x7D84_0081, // v_cmp_eq_u32 vcc_lo, 1, v0 (lane 1)
        0xBE84_096A, // s_wqm_b32 s4, vcc_lo -> quad 0 (lanes 0..3)
        0xD501_0001, // v_cndmask_b32 v1, 0, 1, s4
        (4 << 18) | (129 << 9) | 128,
        0x3400_0082, // v0 = v0 << 2
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000, // s_endpgm
    ];
    let b_prog = build(&branches_wqm_words, false);
    let b_mod = emit_compute(&b_prog, &thread_id_io(&b_prog), 2, [8, 1, 1]).expect("branches wqm");
    assert_eq!(b_mod.required_subgroup_size, None);
    let mut b_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &b_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        8,
        &mut b_mem,
    );
    for lane in 0..8u64 {
        assert_eq!(b_mem[&(OUT + 4 * lane)], u32::from(lane < 4));
    }
}

#[test]
fn wqm_b32_of_a_known_mask_needs_no_lane_id_and_of_a_literal_has_one() {
    let program = |source: u32, literal: Option<u32>| {
        let mut words = vec![
            vop1(1, 1, 128),            // v1 = 0
            vop1(1, 2, 129),            // v2 = 1
            sop1(0x03, 6, 193),         // s_mov_b32 s6, -1
            sop1(0x09, VCC_LO, source), // s_wqm_b32 vcc_lo, source
        ];
        words.extend(literal);
        words.push(1 << 25 | 2 << 9 | 128); // v_cndmask_b32 v0, 0, v2, vcc
        words.push(sop2(0x0A, 5, 0x81, 0x80)); // s_cselect_b32 s5, 1, 0
        words.extend(store(1, 0, 0));
        words.push(vop1(1, 0, 5)); // v0 = s5
        words.extend(store(1, 0, 4));
        words.push(S_ENDPGM);
        build(&words, false)
    };
    for (name, source, literal, set) in [
        ("null", 125, None, 0),
        ("0", 128, None, 0),
        ("literal 0", LIT, Some(0), 0),
        ("literal -1", LIT, Some(u32::MAX), 1),
        ("s6", 6, None, 1),
    ] {
        let program = program(source, literal);
        let module = emit_compute_with_lds(&program, &empty_io(), 3, [32, 1, 1], 0)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut mem = std::collections::BTreeMap::new();
        let push = [OUT as u32, (OUT >> 32) as u32, 0];
        eval_spirv(&module.words, &push, &mut mem);
        assert_eq!((mem[&OUT], mem[&(OUT + 4)]), (set, set), "{name}");
    }
    let program = program(LIT, Some(0x10));
    emit_compute_with_lds(&program, &empty_io(), 3, [32, 1, 1], 0).expect("a literal by lane");
}
