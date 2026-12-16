//! Pure-boolean `s_cselect_b64` and mask+`0`/`-1` logic ops in graphics stages
//! (#405): Vertex and Fragment stages type ordinary SGPR-pair destinations of
//! `s_cselect_b64` and `s_and/or/xor/andn2/orn2_b64` (one `bool_pair` and one
//! inline `0`/`-1`) as per-lane booleans (`Ty::Bool`) with zero ballot and
//! `required_subgroup_size == None`. Compute, Mesh, and `EXEC`/`VCC`
//! destinations stay unchanged.

use super::*;
use crate::io::{Input, Io};
use std::collections::BTreeMap;

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const VCC_LO: u32 = 106;
const CMP_LG_S2: u32 = 0xBF07_8002; // s_cmp_lg_u32 s2, 0
const OUT: u64 = 0x2000_0000;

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

const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
        (src[2] << 18) | (src[1] << 9) | src[0],
    ]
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

fn enc_global(op: u32, vdst: u8, vaddr: u8, vdata: u8, saddr: u8) -> [u32; 2] {
    [
        0xDC00_0000 | ((op & 0x7F) << 18) | (2 << 14),
        (u32::from(vdst) << 24)
            | (u32::from(saddr) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

fn enc_global_store(vaddr: u8, vdata: u8, saddr: u8) -> [u32; 2] {
    enc_global(0x01C, 0, vaddr, vdata, saddr)
}

fn graphics_root() -> (RootBlock, [(u8, SgprBinding); 3]) {
    let root = RootBlock::layout(&[RootShape::Constants(3)], true).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
    ];
    (root, bindings)
}

fn emit_gfx(
    is_vertex: bool,
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
) -> Result<SpirvModule, ShaderError> {
    if is_vertex {
        emit_vertex_root(program, io, root, bindings, VertexOptions::default())
    } else {
        emit_fragment_root(program, io, root, bindings)
    }
}

fn stage_io(is_vertex: bool, program: &Program) -> Io {
    let inputs = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| {
            (
                v,
                if is_vertex {
                    Input::VertexId
                } else {
                    Input::Position(0)
                },
            )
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

fn stage_inputs(is_vertex: bool, v0_val: u32) -> Vec<(u32, u32, [u32; 4])> {
    if is_vertex {
        vec![(11, 42, [v0_val, 0, 0, 0])]
    } else {
        vec![(11, 15, [v0_val, 0, 0, 0])]
    }
}

fn fs_pos_io(program: &Program) -> Io {
    stage_io(false, program)
}

fn fs_pos_in(x: f32) -> Vec<(u32, u32, [u32; 4])> {
    vec![(11, 15, [x.to_bits(), 0, 0, 0])]
}

#[test]
fn cselect_bool_cndmask_in_fragment_and_vertex_needs_no_subgroup_size() {
    let (root, bindings) = graphics_root();
    for is_vertex in [false, true] {
        let stage_name = if is_vertex { "vs" } else { "fs" };
        // Narrow EXEC by comparing v0 (FragCoord.x < 0.5 / VertexId == 0), then
        // `s_cselect_b64 s[4:5], exec, 0`, then `v_cndmask_b32 v3, 10, 20, s[4:5]`
        // and export v3 to pos0 (VS) / mrt0 (PS).
        let target = if is_vertex { 12 } else { 0 };
        let narrow = if is_vertex {
            0x7DA4_0080 // v_cmpx_eq_u32 0, v0
        } else {
            vopc(0x14, 240, 0) // v_cmpx_gt_f32 0.5, v0
        };
        let mut words = vec![
            sop1(0x04, 14, EXEC_LO), // s_mov_b64 s[14:15], exec (save entry EXEC)
            vop1(1, 3, 128 + 5),     // v3 = 5
            narrow,
            CMP_LG_S2,
            sop2(0x0B, 4, EXEC_LO, 128), // s_cselect_b64 s[4:5], exec, 0
            sop1(0x04, EXEC_LO, 14),     // s_mov_b64 exec, s[14:15] (restore EXEC)
            vop1(1, 1, 128 + 10),        // v1 = 10
            vop1(1, 2, 128 + 20),        // v2 = 20
        ];
        words.extend(vop3(0x101, 3, 0, [257, 258, 4])); // v_cndmask_b32 v3, v1, v2, s[4:5]
        words.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
        words.push(S_ENDPGM);

        let program = build(&words, false);
        let io = stage_io(is_vertex, &program);
        let module = emit_gfx(is_vertex, &program, &io, &root, &bindings)
            .unwrap_or_else(|e| panic!("{stage_name} cselect_cndmask: {e:?}"));
        assert_eq!(module.required_subgroup_size, None, "{stage_name}");
        assert!(!module.uses_subgroup_ballot, "{stage_name}");
        assert!(!module.uses_subgroup_shuffle, "{stage_name}");
        dump_module(&format!("cselect_bool_{stage_name}_cndmask"), &module.words);

        let out_key = if is_vertex { (11, 0) } else { (30, 0) };
        let cases: &[(u32, bool)] = if is_vertex {
            &[(0, true), (1, false)]
        } else {
            &[(0.25f32.to_bits(), true), (0.75f32.to_bits(), false)]
        };
        for &(v0_val, lane_exec) in cases {
            for flag in [0u32, 1] {
                let mut mem = BTreeMap::new();
                let outs = eval_spirv_stage(
                    &module.words,
                    &[0, 0, flag],
                    &mut mem,
                    &stage_inputs(is_vertex, v0_val),
                );
                let want = if flag != 0 && lane_exec { 20 } else { 10 };
                assert_eq!(
                    outs[&out_key],
                    vec![want; 4],
                    "{stage_name} v0={v0_val:#x} flag={flag}"
                );
            }
        }
    }
}

#[test]
fn cselect_bool_feeds_vcc_and_vccnz_branch_in_fragment_and_vertex() {
    let (root, bindings) = graphics_root();
    for is_vertex in [false, true] {
        let stage_name = if is_vertex { "vs" } else { "fs" };
        let target = if is_vertex { 12 } else { 0 };
        let mut words = vec![
            vop1(1, 1, 128 + 42), // v1 = 42
            CMP_LG_S2,
            sop2(0x0B, 12, EXEC_LO, 128), // s_cselect_b64 s[12:13], exec, 0
            sop2(0x0F, VCC_LO, EXEC_LO, 12), // s_and_b64 vcc, exec, s[12:13]
            0xBF87_0001,                  // s_cbranch_vccnz +1 (skip v1 = 7)
            vop1(1, 1, 128 + 7),          // v1 = 7
        ];
        words.extend(exp_inst(target, 0xF, 1, 1, 1, 1, true, !is_vertex));
        words.push(S_ENDPGM);

        let program = build(&words, false);
        let module = emit_gfx(is_vertex, &program, &no_io(), &root, &bindings)
            .unwrap_or_else(|e| panic!("{stage_name} vcc_branch: {e:?}"));
        dump_module(
            &format!("cselect_bool_{stage_name}_vcc_branch"),
            &module.words,
        );

        let out_key = if is_vertex { (11, 0) } else { (30, 0) };
        for flag in [0u32, 1] {
            let mut mem = BTreeMap::new();
            let outs = eval_spirv_stage_wave(&module.words, &[0, 0, flag], 4, &mut mem, &[]);
            let want = if flag != 0 { 42 } else { 7 };
            assert_eq!(outs[&out_key], vec![want; 4], "{stage_name} flag={flag}");
        }
    }
}

#[test]
fn cselect_and_logic_ops_with_zero_or_minus_one_both_orders_in_graphics() {
    let (root, bindings) = graphics_root();
    // Test all combinations in both Fragment and Vertex:
    // vcc = (v0 == 0), then op into s[12:13], then v_cndmask_b32 v3, 10, 20, s[12:13].
    // Evaluating with v0 = 0 (mask=true) and v0 = 1 (mask=false) checks every
    // truth-table row of (mask, const, scc).
    #[derive(Clone, Copy)]
    enum Op {
        Cselect,
        And,
        Or,
        Xor,
        AndN2,
        OrN2,
    }
    let ops = [
        ("cselect", 0x0Bu32, Op::Cselect),
        ("and", 0x0F, Op::And),
        ("or", 0x11, Op::Or),
        ("xor", 0x13, Op::Xor),
        ("andn2", 0x15, Op::AndN2),
        ("orn2", 0x17, Op::OrN2),
    ];
    for is_vertex in [false, true] {
        let stage_name = if is_vertex { "vs" } else { "fs" };
        let target = if is_vertex { 12 } else { 0 };
        let out_key = if is_vertex { (11, 0) } else { (30, 0) };
        for (op_name, sop_op, kind) in ops {
            for (c_name, const_code, c_val) in [("zero", 128u32, false), ("m1", 193u32, true)] {
                for (order_name, mask_first) in [("mc", true), ("cm", false)] {
                    let (src0, src1) = if mask_first {
                        (VCC_LO, const_code)
                    } else {
                        (const_code, VCC_LO)
                    };
                    let mut words = vec![
                        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                        CMP_LG_S2,
                        sop2(sop_op, 12, src0, src1),
                        vop1(1, 1, 128 + 10),
                        vop1(1, 2, 128 + 20),
                    ];
                    words.extend(vop3(0x101, 3, 0, [257, 258, 12]));
                    words.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
                    words.push(S_ENDPGM);

                    let program = build(&words, false);
                    let io = stage_io(is_vertex, &program);
                    let module = emit_gfx(is_vertex, &program, &io, &root, &bindings)
                        .unwrap_or_else(|e| {
                            panic!("{stage_name} {op_name} {c_name} {order_name}: {e:?}")
                        });
                    assert_eq!(
                        module.required_subgroup_size, None,
                        "{stage_name} {op_name} {c_name} {order_name}"
                    );
                    dump_module(
                        &format!("cselect_bool_{stage_name}_{op_name}_{c_name}_{order_name}"),
                        &module.words,
                    );

                    for v0_val in [0u32, 1] {
                        let mask = v0_val == 0;
                        let flags: &[u32] = if matches!(kind, Op::Cselect) {
                            &[0, 1]
                        } else {
                            &[0]
                        };
                        for &flag in flags {
                            let scc = flag != 0;
                            let (a, b) = if mask_first {
                                (mask, c_val)
                            } else {
                                (c_val, mask)
                            };
                            let bit = match kind {
                                Op::Cselect => {
                                    if scc {
                                        a
                                    } else {
                                        b
                                    }
                                }
                                Op::And => a & b,
                                Op::Or => a | b,
                                Op::Xor => a ^ b,
                                Op::AndN2 => a & !b,
                                Op::OrN2 => a | !b,
                            };
                            let want = if bit { 20 } else { 10 };
                            let mut mem = BTreeMap::new();
                            let outs = eval_spirv_stage(
                                &module.words,
                                &[0, 0, flag],
                                &mut mem,
                                &stage_inputs(is_vertex, v0_val),
                            );
                            assert_eq!(
                                outs[&out_key],
                                vec![want; 4],
                                "{stage_name} {op_name} {c_name} {order_name} v0={v0_val} flag={flag}"
                            );
                        }
                    }
                }
            }
        }
    }

    // `s_cselect_b64 s[12:13], 0, -1` (no bool_pair) stays Ty::U32 in graphics,
    // so an ordinary scalar/vector integer consumer accepts it.
    let mut words = vec![
        CMP_LG_S2,
        sop2(0x0B, 12, 128, 193), // s_cselect_b64 s[12:13], 0, -1
        vop1(1, 3, 12),           // v_mov_b32 v3, s12
    ];
    words.extend(exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let module = emit_fragment_root(&program, &no_io(), &root, &bindings)
        .expect("const-only s_cselect_b64 stays u32");
    assert_eq!(module.required_subgroup_size, None);
    dump_module("cselect_bool_fs_const_only_u32", &module.words);
    for flag in [0u32, 1] {
        let outs = eval_spirv_stage(&module.words, &[0, 0, flag], &mut BTreeMap::new(), &[]);
        let want = if flag != 0 { 0 } else { u32::MAX };
        assert_eq!(outs[&(30, 0)], vec![want; 4]);
    }
}

#[test]
fn wqm_exact_and_refused_shapes_with_cselect_and_logic_constants() {
    let (root, bindings) = graphics_root();
    let refusal = |words: &[u32]| -> &'static str {
        let program = build(words, false);
        let io = fs_pos_io(&program);
        match emit_fragment_root(&program, &io, &root, &bindings) {
            Err(ShaderError::Unsupported { what, .. }) => what,
            Err(other) => panic!("expected Unsupported, got {other:?}"),
            Ok(_) => panic!("expected a refusal, got a module"),
        }
    };

    // 1. Accepted: `s_cselect_b64 s[14:15], exact_exec, 0` ->
    //    `s_and_b64 exec, exact_exec, s[14:15]` -> `global_store` + `exp`
    //    (even with an earlier `s_wqm` bracket on EXEC), translates with
    //    both SCC polarities and writes only exact active lanes.
    let mut words = vec![
        vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (exact_exec: x < 0.5)
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (exact_exec)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        CMP_LG_S2,
        sop2(0x0B, 14, 12, 128),     // s_cselect_b64 s[14:15], exact_exec, 0
        sop2(0x0F, EXEC_LO, 12, 14), // s_and_b64 exec, exact_exec, s[14:15]
        vop1(1, 3, 255),
        0xCAFE_BABEu32,
        vop1(1, 5, 128), // v5 = 0 (addr offset pair v5:v6)
        vop1(1, 6, 128), // v6 = 0
    ];
    words.extend_from_slice(&enc_global_store(5, 3, 0));
    words.push(vop1(1, 1, 242)); // v1 = 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    let io = fs_pos_io(&program);
    let module = emit_fragment_root(&program, &io, &root, &bindings)
        .expect("cselect(exact_exec, 0) & exact_exec translates");
    assert_eq!(module.required_subgroup_size, None);
    dump_module("cselect_bool_fs_wqm_exact_and", &module.words);

    for flag in [0u32, 1] {
        for (x, in_exact) in [(0.25f32, true), (0.75f32, false)] {
            let mut mem = BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32, flag],
                &mut mem,
                &fs_pos_in(x),
            );
            let active = flag != 0 && in_exact;
            assert_eq!(
                mem[&OUT],
                if active { 0xCAFE_BABE } else { 0x10 },
                "flag={flag} x={x}"
            );
            assert_eq!(outs.contains_key(&(30, 0)), active, "flag={flag} x={x}");
        }
    }

    // 2. Accepted identity forms on `wqm(exact_exec)` preserve `exact_of`:
    //    `s_and -1`, `s_or 0`, `s_andn2 0` directly on EXEC, and `s_xor 0`
    //    via an ordinary SGPR pair moved back to EXEC.
    for (label, sop_op, src0, src1) in [
        ("and_m1", 0x0Fu32, EXEC_LO, 193u32),
        ("or_0", 0x11, EXEC_LO, 128),
        ("andn2_0", 0x15, EXEC_LO, 128),
    ] {
        let mut id_words = vec![
            vopc(0x14, 240, 0),           // exact_exec
            sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(exact_exec)
            sop2(sop_op, EXEC_LO, src0, src1),
            vop1(1, 1, 242),
        ];
        id_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        id_words.push(S_ENDPGM);
        let prog = build(&id_words, false);
        let m = emit_fragment_root(&prog, &fs_pos_io(&prog), &root, &bindings)
            .unwrap_or_else(|e| panic!("identity {label}: {e:?}"));
        dump_module(&format!("cselect_bool_fs_wqm_id_{label}"), &m.words);
    }
    {
        let mut id_words = vec![
            vopc(0x14, 240, 0),           // exact_exec
            sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(exact_exec)
            sop2(0x13, 14, EXEC_LO, 128), // s_xor_b64 s[14:15], wqm(exact_exec), 0
            sop1(0x04, EXEC_LO, 14),      // s_mov_b64 exec, s[14:15]
            vop1(1, 1, 242),
        ];
        id_words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        id_words.push(S_ENDPGM);
        let prog = build(&id_words, false);
        let m = emit_fragment_root(&prog, &fs_pos_io(&prog), &root, &bindings)
            .expect("identity xor_0 via ordinary SGPR pair");
        dump_module("cselect_bool_fs_wqm_id_xor_0", &m.words);
    }

    // 3. `s_and_b64 exec, wqm(C), cselect(C, 0)` is exact (`sub_of(cselect(C, 0), C)`):
    let mut wqm_and_cselect0 = vec![
        vopc(0x14, 240, 0),           // exact C
        sop1(0x04, 12, EXEC_LO),      // s[12:13] = C
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(C)
        CMP_LG_S2,
        sop2(0x0B, 14, 12, 128),          // D = cselect(C, 0)
        sop2(0x0F, EXEC_LO, EXEC_LO, 14), // exec = wqm(C) & D
        vop1(1, 1, 242),
    ];
    wqm_and_cselect0.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    wqm_and_cselect0.push(S_ENDPGM);
    let cselect0_prog = build(&wqm_and_cselect0, false);
    let cselect0_mod =
        emit_fragment_root(&cselect0_prog, &fs_pos_io(&cselect0_prog), &root, &bindings)
            .expect("wqm(C) & cselect(C, 0) is Exact via sub_of");
    dump_module("cselect_bool_fs_wqm_and_cselect0", &cselect0_mod.words);
    for (x, s2, exported) in [(0.25f32, 1u32, true), (0.25, 0, false), (0.75, 1, false)] {
        let mut mem = BTreeMap::new();
        let outs = eval_spirv_stage(&cselect0_mod.words, &[0, 0, s2], &mut mem, &fs_pos_in(x));
        assert_eq!(
            outs.contains_key(&(30, 0)),
            exported,
            "cselect0 x={x} s2={s2}"
        );
    }

    // 4. Refused as `"side effect in wqm"`:
    //    b) `cselect(C, -1)` combined into `wqm(C)`, and `cselect(wqm(C), -1)` directly.
    let mut wqm_and_cselect_m1 = vec![
        vopc(0x14, 240, 0),
        sop1(0x04, 12, EXEC_LO),
        sop1(0x0A, EXEC_LO, EXEC_LO),
        CMP_LG_S2,
        sop2(0x0B, 14, 12, 193),          // D = cselect(C, -1)
        sop2(0x0F, EXEC_LO, EXEC_LO, 14), // exec = wqm(C) & D
        vop1(1, 1, 242),
    ];
    wqm_and_cselect_m1.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    wqm_and_cselect_m1.push(S_ENDPGM);
    assert_eq!(refusal(&wqm_and_cselect_m1), "side effect in wqm");

    let mut direct_wqm_cselect_m1 = vec![
        vopc(0x14, 240, 0),
        sop1(0x0A, EXEC_LO, EXEC_LO), // wqm(C)
        CMP_LG_S2,
        sop2(0x0B, EXEC_LO, EXEC_LO, 193), // exec = cselect(wqm(C), -1)
        vop1(1, 1, 242),
    ];
    direct_wqm_cselect_m1.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    direct_wqm_cselect_m1.push(S_ENDPGM);
    assert_eq!(refusal(&direct_wqm_cselect_m1), "side effect in wqm");

    //    c) Direct `s_cselect_b64 exec, exact_exec, -1` (without `s_wqm`) can enable
    //       unlaunched lanes and refuses as `"unlaunched lane side effect"`.
    let mut direct_exact_cselect_m1 = vec![
        vopc(0x14, 240, 0),
        CMP_LG_S2,
        sop2(0x0B, EXEC_LO, EXEC_LO, 193),
        vop1(1, 1, 242),
    ];
    direct_exact_cselect_m1.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    direct_exact_cselect_m1.push(S_ENDPGM);
    assert_eq!(
        refusal(&direct_exact_cselect_m1),
        "unlaunched lane side effect"
    );

    //    d) `s_or -1`, `s_xor -1`, `s_orn2 0`, `s_orn2 -1`, `s_andn2 -1, S0` on `wqm(C)`
    //       all stay non-exact and refuse `"side effect in wqm"`.
    for (sop_op, src0, src1) in [
        (0x11u32, EXEC_LO, 193u32), // s_or_b64 s[14:15], wqm, -1
        (0x13, EXEC_LO, 193),       // s_xor_b64 s[14:15], wqm, -1
        (0x17, EXEC_LO, 128),       // s_orn2_b64 s[14:15], wqm, 0
        (0x17, EXEC_LO, 193),       // s_orn2_b64 s[14:15], wqm, -1
        (0x15, 193, EXEC_LO),       // s_andn2_b64 s[14:15], -1, wqm
    ] {
        let mut bad_wqm = vec![
            vopc(0x14, 240, 0),
            sop1(0x0A, EXEC_LO, EXEC_LO),
            sop2(sop_op, 14, src0, src1),
            sop1(0x04, EXEC_LO, 14),
            vop1(1, 1, 242),
        ];
        bad_wqm.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        bad_wqm.push(S_ENDPGM);
        assert_eq!(refusal(&bad_wqm), "side effect in wqm");
    }
}

#[test]
fn all_section_4_refusals_in_fragment_and_vertex() {
    let (root, bindings) = graphics_root();
    for is_vertex in [false, true] {
        let refusal = |words: &[u32]| -> &'static str {
            let program = build(words, false);
            match emit_gfx(is_vertex, &program, &no_io(), &root, &bindings) {
                Err(ShaderError::Unsupported { what, .. }) => what,
                Err(other) => panic!("expected Unsupported, got {other:?}"),
                Ok(_) => panic!("expected a refusal, got a module"),
            }
        };

        let accepts_32 = |words: &[u32], label: &str| {
            let program = build(words, false);
            let m = emit_gfx(is_vertex, &program, &no_io(), &root, &bindings)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            assert_eq!(m.required_subgroup_size, Some(32), "{label}");
        };

        // 1. Live SCC on graphics ordinary-dst mask+0/-1 logic op:
        //    unlaunched-safe forms lift with `Some(32)` (#446); forms that turn
        //    unlaunched bits on (`s_or -1`, `s_xor -1`, `s_orn2 0`) still refuse
        //    `"scc after arithmetic"`.
        for sop_op in [0x0Fu32, 0x11, 0x13, 0x15, 0x17] {
            for const_code in [128u32, 193] {
                let cbranch = [
                    sop2(sop_op, 12, EXEC_LO, const_code),
                    0xBF84_0001, // s_cbranch_scc0 +1
                    vop1(1, 1, 128),
                    S_ENDPGM,
                ];
                let unlaunched = matches!(
                    (sop_op, const_code),
                    (0x11, 193) | (0x13, 193) | (0x17, 128)
                );
                if unlaunched {
                    assert_eq!(refusal(&cbranch), "scc after arithmetic");
                } else {
                    accepts_32(&cbranch, &format!("live_scc {sop_op:#x} {const_code}"));
                }
            }
        }

        // 2. 64-bit bit-scans reading a `Ty::Bool` ordinary SGPR pair now lift (#446).
        for bitscan_op in [0x10u32, 0x14, 0x16, 0x18] {
            accepts_32(
                &[
                    CMP_LG_S2,
                    sop2(0x0B, 12, EXEC_LO, 128), // s[12:13] = Ty::Bool
                    sop1(bitscan_op, 14, 12),     // s14 = bitscan(s[12:13])
                    0x3400_000E,                  // v_lshlrev_b32 v0, s14, v0 (keep s14 live)
                    S_ENDPGM,
                ],
                &format!("bitscan {bitscan_op:#x}"),
            );
        }

        // 3. `v_mbcnt_lo/hi_u32_b32` reading a `Ty::Bool` ordinary SGPR now lift (#446).
        for mbcnt_op in [0xD765_0001u32, 0xD766_0001] {
            accepts_32(
                &[
                    CMP_LG_S2,
                    sop2(0x0B, 12, EXEC_LO, 128),
                    mbcnt_op,
                    (128 << 9) | 12,
                    S_ENDPGM,
                ],
                &format!("mbcnt {mbcnt_op:#x}"),
            );
        }

        // 4. `s_cselect_b64` with non-0/-1 constant (e.g. 2) -> `"mask operand mix"`,
        //    while `s_xor_b64` integer-mask forms lift cleanly (#446) unless an
        //    unlaunched `s[0:1]` mask is consumed by a data ballot or export.
        assert_eq!(
            refusal(&[CMP_LG_S2, sop2(0x0B, 12, EXEC_LO, 130), S_ENDPGM]),
            "mask operand mix"
        );
        for (idx, words) in [
            vec![sop2(0x13, EXEC_LO, EXEC_LO, 130), S_ENDPGM],
            vec![sop2(0x13, VCC_LO, EXEC_LO, 0), S_ENDPGM],
        ]
        .into_iter()
        .enumerate()
        {
            accepts_32(&words, &format!("s_xor_b64_ok_{idx}"));
        }
        assert_eq!(
            refusal(&[sop2(0x13, 12, EXEC_LO, 130), S_ENDPGM]),
            "unlaunched mask bits"
        );
        assert_eq!(
            refusal(&[
                sop2(0x13, 12, EXEC_LO, 0), // s[12:13] = exec ^ s[0:1] (unlaunched)
                sop1(0x10, 14, 12),         // s_bcnt1_i32_b64 -> ballot of unlaunched mask
                0x3400_000E,
                S_ENDPGM,
            ]),
            "unlaunched mask bits"
        );
        if !is_vertex {
            let mut xor_m1_exp = vec![
                vopc(0x14, 240, 0),                // v_cmpx_gt_f32 0.5, v0
                sop2(0x13, EXEC_LO, EXEC_LO, 193), // s_xor_b64 exec, exec, -1
                vop1(1, 1, 242),
            ];
            xor_m1_exp.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
            xor_m1_exp.push(S_ENDPGM);
            assert_eq!(refusal(&xor_m1_exp), "unlaunched lane side effect");
        }

        // 5. Reading the `Ty::Bool` result as integer data (`s_mov_b32` / `v_add_nc_u32`).
        assert_eq!(
            refusal(&[
                vop1(1, 1, 128), // v1 = 0
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128),
                sop1(0x03, 14, 12), // s_mov_b32 s14, s12
                vop2(0x25, 1, 14, 1),
                S_ENDPGM,
            ]),
            "raw mask read"
        );
        assert_eq!(
            refusal(&[
                vop1(1, 1, 128), // v1 = 0
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128),
                vop2(0x25, 1, 12, 1), // v_add_nc_u32 v1, s12, v1
                S_ENDPGM,
            ]),
            "raw mask read"
        );

        // 6. Reading the wave32 high half (`s[13:14]`, `s13`) as integer data or mask.
        assert_eq!(
            refusal(&[
                vop1(1, 1, 128), // v1 = 0
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128),
                vop2(0x25, 1, 13, 1), // v_add_nc_u32 v1, s13, v1
                S_ENDPGM,
            ]),
            "raw mask read"
        );
        assert_eq!(
            refusal(&[
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128),
                sop1(0x03, 14, 128), // s_mov_b32 s14, 0 (define s14)
                sop1(0x10, 16, 13),  // s_bcnt1_i32_b64 s16, s[13:14]
                0x3400_0010,
                S_ENDPGM,
            ]),
            "raw mask read"
        );
        assert_eq!(
            refusal(&[
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128),
                0xD765_0001,
                (128 << 9) | 13,
                S_ENDPGM,
            ]),
            "raw mask read"
        );
        assert_eq!(
            refusal(&[
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128),
                vop3(0x101, 1, 0, [128, 129, 13])[0],
                vop3(0x101, 1, 0, [128, 129, 13])[1],
                S_ENDPGM,
            ]),
            "cndmask mask"
        );

        // 7. Phi combining a `Ty::Bool` `s_cselect_b64` arm with an integer arm.
        //    Constant `0` arm promotes cleanly with zero pinning (#503); a
        //    non-constant `s[0:1]` arm still pins `Some(32)` (`lane = true`).
        let mut phi_zero = vec![
            CMP_LG_S2,
            sop2(0x0B, 12, EXEC_LO, 128), // B0: s[12:13] = Ty::Bool
            0xBF84_0001,                  // s_cbranch_scc0 -> B2 (+1)
            0xBF82_0001,                  // B1: s_branch -> B3 (+1)
            sop1(0x04, 12, 128),          // B2: s_mov_b64 s[12:13], 0 (const Ty::U32)
        ];
        phi_zero.extend(vop3(0x101, 1, 0, [128, 129, 12]));
        phi_zero.push(S_ENDPGM);
        let m_zero = emit_gfx(is_vertex, &build(&phi_zero, false), &no_io(), &root, &bindings)
            .expect("phi_bool_and_const_zero");
        assert_eq!(m_zero.required_subgroup_size, None, "phi_bool_and_const_zero");

        let mut phi_words = vec![
            CMP_LG_S2,
            sop2(0x0B, 12, EXEC_LO, 128), // B0: s[12:13] = Ty::Bool
            0xBF84_0001,                  // s_cbranch_scc0 -> B2 (+1)
            0xBF82_0001,                  // B1: s_branch -> B3 (+1)
            sop1(0x04, 12, 0),            // B2: s_mov_b64 s[12:13], s[0:1] (non-const Ty::U32)
        ];
        phi_words.extend(vop3(0x101, 1, 0, [128, 129, 12]));
        phi_words.push(S_ENDPGM);
        accepts_32(&phi_words, "phi_bool_and_int");
    }
}

#[test]
fn exec_classes_phi_of_cselect_and_compute_mesh_untouched() {
    let (root, bindings) = graphics_root();

    // 1. `exec_classes` with WQM + `fi = 1 quad_perm`:
    //    `s_and -1`, `s_or 0`, `s_xor 0`, `s_andn2 0` preserve `WqmWide` so
    //    `v_mov_b32 v1, 2.0` under them is helper-exact and `quad_perm:[1,1,1,1] fi:1`
    //    translates; `s_or -1`, `s_xor -1`, `s_orn2 0`, `s_cselect(wqm, -1)` become
    //    `Unsafe` and unfaithful (`"dpp helper lane"`), while `s_orn2(wqm, -1)` (= `wqm`)
    //    is quad-uniform and helper-faithful for DPP and hits `"side effect in wqm"` at `exp`.
    let dpp_word = 0x7E04_02FAu32; // v_mov_b32_dpp v2, v<src>
    let dpp_ext = dpp16_ext(0x055, 0xF, 0xF, false, true, 1);
    for (label, sop_op, via_sgpr, const_code, want_err) in [
        ("and_m1", 0x0Fu32, false, 193u32, None),
        ("or_0", 0x11, false, 128, None),
        ("xor_0", 0x13, true, 128, None),
        ("andn2_0", 0x15, false, 128, None),
        ("or_m1", 0x11, false, 193, Some("dpp helper lane")),
        ("xor_m1", 0x13, true, 193, Some("dpp helper lane")),
        ("orn2_0", 0x17, true, 128, Some("dpp helper lane")),
        ("orn2_m1", 0x17, true, 193, Some("side effect in wqm")),
        ("cselect_m1", 0x0B, false, 193, Some("dpp helper lane")),
    ] {
        let mut words = vec![sop1(0x0A, EXEC_LO, EXEC_LO)]; // s_wqm_b64 exec, exec (WqmWide)
        if want_err.is_some() && sop_op == 0x0B {
            words.push(CMP_LG_S2);
        }
        if via_sgpr {
            words.push(sop2(sop_op, 14, EXEC_LO, const_code));
            words.push(sop1(0x04, EXEC_LO, 14));
        } else {
            words.push(sop2(sop_op, EXEC_LO, EXEC_LO, const_code));
        }
        words.extend([
            vop1(1, 1, 244), // v_mov_b32 v1, 2.0
            dpp_word,
            dpp_ext,
        ]);
        words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, true, true));
        words.push(S_ENDPGM);
        let prog = build(&words, false);
        let res = emit_fragment_root(&prog, &no_io(), &root, &bindings);
        if let Some(expected_err) = want_err {
            match res {
                Err(ShaderError::Unsupported { what, .. }) => {
                    assert_eq!(what, expected_err, "{label}");
                }
                other => panic!("{label}: expected {expected_err}, got {other:?}"),
            }
        } else {
            let m = res.unwrap_or_else(|e| panic!("exec_classes {label}: {e:?}"));
            dump_module(&format!("cselect_bool_fs_dpp_{label}"), &m.words);
        }
    }

    // 2. Diamond phi combining two `Ty::Bool` `s_cselect_b64` arms in graphics:
    //    B0: s_cmp_lg_u32 s2, 0 ; s_cbranch_scc0 -> B2 (+2)
    //    B1: s_cselect_b64 s[12:13], exec, 0 ; s_branch -> B3 (+1)
    //    B2: s_cselect_b64 s[12:13], 0, exec
    //    B3: v_cndmask_b32 v3, 10, 20, s[12:13] ; exp ; s_endpgm
    //    Since SCC is 1 when falling through to B1 (`s[12:13] = exec = true`)
    //    and SCC is 0 in B0, branching to B2 (`s[12:13] = exec = true`), both
    //    arms yield `true` for active lanes!
    let mut phi_bool_words = vec![
        CMP_LG_S2,                    // 0
        0xBF84_0002,                  // 1: s_cbranch_scc0 -> word 4
        sop2(0x0B, 12, EXEC_LO, 128), // 2: s_cselect_b64 s[12:13], exec, 0
        0xBF82_0001,                  // 3: s_branch -> word 5
        sop2(0x0B, 12, 128, EXEC_LO), // 4: s_cselect_b64 s[12:13], 0, exec
        vop1(1, 1, 128 + 10),         // 5
        vop1(1, 2, 128 + 20),         // 6
    ];
    phi_bool_words.extend(vop3(0x101, 3, 0, [257, 258, 12]));
    phi_bool_words.extend(exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    phi_bool_words.push(S_ENDPGM);
    let prog = build(&phi_bool_words, false);
    let module =
        emit_fragment_root(&prog, &no_io(), &root, &bindings).expect("bool phi of cselects");
    assert_eq!(module.required_subgroup_size, None);
    dump_module("cselect_bool_fs_bool_phi", &module.words);
    for flag in [0u32, 1] {
        let outs = eval_spirv_stage(&module.words, &[0, 0, flag], &mut BTreeMap::new(), &[]);
        assert_eq!(outs[&(30, 0)], vec![20; 4], "flag={flag}");
    }

    // 3. Compute and Mesh remain 100% untouched: `s_cselect_b64 s[12:13], exec, 0`
    //    still materialises a ballot and pins `required_subgroup_size == Some(32)`.
    let mut compute_words = vec![
        CMP_LG_S2,
        sop2(0x0B, 12, EXEC_LO, 128),
        vop1(1, 1, 128 + 10),
        vop1(1, 2, 128 + 20),
    ];
    compute_words.extend(vop3(0x101, 3, 0, [257, 258, 12]));
    compute_words.push(S_ENDPGM);
    let cprog = build(&compute_words, false);
    let cmod = emit_compute(&cprog, &no_io(), 3, [32, 1, 1]).expect("compute cselect");
    assert_eq!(cmod.required_subgroup_size, Some(32));
    dump_module("cselect_bool_cs_untouched", &cmod.words);

    let mroot = RootBlock::layout(&[RootShape::Constants(3)], true).expect("mesh root");
    let mut mesh_words = vec![
        CMP_LG_S2,
        sop2(0x0B, 12, EXEC_LO, 128),
        vop1(1, 1, 128 + 10),
        vop1(1, 2, 128 + 20),
    ];
    mesh_words.extend(vop3(0x101, 3, 0, [257, 258, 12]));
    mesh_words.extend([0xBEFC_0380, 0xBF90_0009]); // s_mov_b32 m0, 0 ; s_sendmsg 9
    mesh_words.push(S_ENDPGM);
    let mprog = build(&mesh_words, false);
    let mshape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let mmod = emit_mesh_root(
        &mprog,
        &no_io(),
        &mroot,
        &bindings,
        mshape,
        MeshOptions::default(),
    )
    .expect("mesh cselect");
    assert_eq!(mmod.required_subgroup_size, Some(32));
    dump_module("cselect_bool_ms_untouched", &mmod.words);
}
