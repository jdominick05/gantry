//! Pure-boolean wave32 lowering for `s_cselect_b32` and bitwise `_b32` mask ops
//! into ordinary SGPRs in graphics stages (#427).

use super::*;
use crate::io::{Input, Io};
use std::collections::BTreeMap;

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const VCC_HI: u32 = 107;
const M0: u32 = 124;
const NULL_REG: u32 = 125;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;
const LIT: u32 = 255;
const CMP_LG_S2: u32 = 0xBF07_8002; // s_cmp_lg_u32 s2, 0
const OUT: u64 = 0x2000_0000;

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

fn enc_global(op: u32, vdst: u8, vaddr: u8, vdata: u8, saddr: u8, glc: bool) -> [u32; 2] {
    [
        0xDC00_0000 | ((op & 0x7F) << 18) | (u32::from(glc) << 16) | (2 << 14),
        (u32::from(vdst) << 24)
            | (u32::from(saddr) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

fn enc_global_store(vaddr: u8, vdata: u8, saddr: u8) -> [u32; 2] {
    enc_global(0x01C, 0, vaddr, vdata, saddr, false)
}

fn enc_global_atomic_add(vdst: u8, vaddr: u8, vdata: u8, saddr: u8, glc: bool) -> [u32; 2] {
    enc_global(0x032, vdst, vaddr, vdata, saddr, glc)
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

fn assert_pure_bool_module(module: &SpirvModule, label: &str) {
    assert_eq!(module.required_subgroup_size, None, "{label}");
    assert!(!module.uses_subgroup_ballot, "{label}");
    assert!(!module.uses_subgroup_shuffle, "{label}");
    assert!(
        !opcodes(&module.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "{label}: unexpected OpGroupNonUniformBallot"
    );
    let insts = instructions(&module.words);
    assert!(
        subgroup_lane_variable(&insts).is_none(),
        "{label}: unexpected SubgroupLocalInvocationId"
    );
}

#[test]
fn b32_cselect_ordinary_sgpr_variants_and_consumers_in_graphics() {
    let (root, bindings) = graphics_root();
    for is_vertex in [false, true] {
        let stage_name = if is_vertex { "vs" } else { "fs" };
        let target = if is_vertex { 12 } else { 0 };
        let out_key = if is_vertex { (11, 0) } else { (30, 0) };
        let cmp_v0_zero = if is_vertex {
            0x7D84_0080u32 // v_cmp_eq_u32 vcc_lo, 0, v0
        } else {
            vopc(0x04, 240, 0) // v_cmp_gt_f32 vcc_lo, 0.5, v0
        };
        let cases: &[(u32, bool)] = if is_vertex {
            &[(0, true), (1, false)]
        } else {
            &[(0.25f32.to_bits(), true), (0.75f32.to_bits(), false)]
        };

        // 1. `(vcc_lo, 0)`, `(0, vcc_lo)`, `(-1, vcc_lo)`, `(vcc_lo, -1)` into `s4`,
        //    consumed by `v_cndmask_b32`, `s_mov_b32 exec_lo, s4`, and `s_and_b32 exec_lo, exec_lo, s4`.
        for (form, src0, src1) in [
            ("vcc_0", VCC_LO, 128u32),
            ("0_vcc", 128, VCC_LO),
            ("m1_vcc", 193, VCC_LO),
            ("vcc_m1", VCC_LO, 193),
        ] {
            for consumer in ["cndmask", "mov_exec", "and_exec"] {
                let mut words = vec![cmp_v0_zero, CMP_LG_S2, sop2(0x0A, 4, src0, src1)];
                match consumer {
                    "cndmask" => {
                        words.push(vop1(1, 1, 128 + 10)); // v1 = 10
                        words.push(vop1(1, 2, 128 + 20)); // v2 = 20
                        words.extend(vop3(0x101, 3, 0, [257, 258, 4]));
                    }
                    "mov_exec" => {
                        words.push(sop1(0x03, 6, EXEC_LO)); // save exec_lo
                        words.push(vop1(1, 3, 128 + 10)); // v3 = 10
                        words.push(sop1(0x03, EXEC_LO, 4)); // exec_lo = s4
                        words.push(vop1(1, 3, 128 + 20)); // v3 = 20 under s4
                        words.push(sop1(0x03, EXEC_LO, 6)); // restore exec_lo
                    }
                    "and_exec" => {
                        words.push(sop1(0x03, 6, EXEC_LO)); // save exec_lo
                        words.push(vop1(1, 3, 128 + 10)); // v3 = 10
                        words.push(sop2(0x0E, EXEC_LO, EXEC_LO, 4)); // exec_lo &= s4
                        words.push(vop1(1, 3, 128 + 20)); // v3 = 20 under s4
                        words.push(sop1(0x03, EXEC_LO, 6)); // restore exec_lo
                    }
                    _ => unreachable!(),
                }
                words.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
                words.push(S_ENDPGM);

                let program = build(&words, false);
                let io = stage_io(is_vertex, &program);
                let module = emit_gfx(is_vertex, &program, &io, &root, &bindings)
                    .unwrap_or_else(|e| panic!("{stage_name} {form} {consumer}: {e:?}"));
                let label = format!("b32_bool_{stage_name}_csel_{form}_{consumer}");
                assert_pure_bool_module(&module, &label);
                dump_module(&label, &module.words);

                for &(v0_val, lane_mask) in cases {
                    for flag in [0u32, 1] {
                        let scc = flag != 0;
                        let a = if src0 == VCC_LO {
                            lane_mask
                        } else {
                            src0 == 193
                        };
                        let b = if src1 == VCC_LO {
                            lane_mask
                        } else {
                            src1 == 193
                        };
                        let bit = if scc { a } else { b };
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
                            "{label} v0={v0_val:#x} flag={flag}"
                        );
                    }
                }
            }
        }

        // 2. Two masks: `s_cselect_b32 s4, vcc_lo, s5` (where `s5 = !vcc_lo`).
        let mut two_mask = vec![
            cmp_v0_zero,
            sop2(0x14, 5, 193, VCC_LO), // s_andn2_b32 s5, -1, vcc_lo (dead SCC)
            CMP_LG_S2,
            sop2(0x0A, 4, VCC_LO, 5), // s4 = scc ? vcc_lo : s5
            vop1(1, 1, 128 + 10),
            vop1(1, 2, 128 + 20),
        ];
        two_mask.extend(vop3(0x101, 3, 0, [257, 258, 4]));
        two_mask.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
        two_mask.push(S_ENDPGM);

        let program = build(&two_mask, false);
        let io = stage_io(is_vertex, &program);
        let module = emit_gfx(is_vertex, &program, &io, &root, &bindings)
            .unwrap_or_else(|e| panic!("{stage_name} two_mask: {e:?}"));
        let label = format!("b32_bool_{stage_name}_csel_two_masks");
        assert_pure_bool_module(&module, &label);
        dump_module(&label, &module.words);
        for &(v0_val, lane_mask) in cases {
            for flag in [0u32, 1] {
                let bit = if flag != 0 { lane_mask } else { !lane_mask };
                let want = if bit { 20 } else { 10 };
                let outs = eval_spirv_stage(
                    &module.words,
                    &[0, 0, flag],
                    &mut BTreeMap::new(),
                    &stage_inputs(is_vertex, v0_val),
                );
                assert_eq!(outs[&out_key], vec![want; 4], "{label} flag={flag}");
            }
        }
    }
}

#[test]
fn b32_bitwise_mask_truth_tables_dead_scc_phi_and_const_only_in_graphics() {
    let (root, bindings) = graphics_root();
    #[derive(Clone, Copy)]
    enum Op {
        And,
        Or,
        Xor,
        AndN2,
        OrN2,
    }
    let ops = [
        ("and", 0x0Eu32, Op::And),
        ("or", 0x10, Op::Or),
        ("xor", 0x12, Op::Xor),
        ("andn2", 0x14, Op::AndN2),
        ("orn2", 0x16, Op::OrN2),
    ];

    for is_vertex in [false, true] {
        let stage_name = if is_vertex { "vs" } else { "fs" };
        let target = if is_vertex { 12 } else { 0 };
        let out_key = if is_vertex { (11, 0) } else { (30, 0) };
        let cmp_a = if is_vertex {
            0x7D84_0080u32 // v_cmp_eq_u32 vcc_lo, 0, v0
        } else {
            vopc(0x04, 240, 0) // v_cmp_gt_f32 vcc_lo, 0.5, v0
        };
        let cmp_b = if is_vertex {
            0x7D84_0082u32 // v_cmp_eq_u32 vcc_lo, 2, v0
        } else {
            vopc(0x04, 242, 0) // v_cmp_gt_f32 vcc_lo, 1.0, v0
        };

        // 1. `(mask, 0/-1)` in both operand orders, and `(mask, mask)`.
        for (op_name, sop_op, kind) in ops {
            for (rhs_name, rhs_code, rhs_const) in [
                ("zero", 128u32, Some(false)),
                ("m1", 193u32, Some(true)),
                ("s5", 5u32, None),
            ] {
                for (order_name, mask_first) in [("ab", true), ("ba", false)] {
                    let (src0, src1) = if mask_first {
                        (VCC_LO, rhs_code)
                    } else {
                        (rhs_code, VCC_LO)
                    };
                    let mut words = Vec::new();
                    if rhs_const.is_none() {
                        words.push(cmp_b);
                        words.push(sop1(0x03, 5, VCC_LO)); // s5 = mask_b
                    }
                    words.push(cmp_a); // vcc_lo = mask_a
                    words.push(sop2(sop_op, 4, src0, src1)); // s4 = op(src0, src1), dead SCC
                    words.push(vop1(1, 1, 128 + 10));
                    words.push(vop1(1, 2, 128 + 20));
                    words.extend(vop3(0x101, 3, 0, [257, 258, 4]));
                    words.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
                    words.push(S_ENDPGM);

                    let program = build(&words, false);
                    let io = stage_io(is_vertex, &program);
                    let module = emit_gfx(is_vertex, &program, &io, &root, &bindings)
                        .unwrap_or_else(|e| {
                            panic!("{stage_name} {op_name} {rhs_name} {order_name}: {e:?}")
                        });
                    let label = format!("b32_bool_{stage_name}_{op_name}_{rhs_name}_{order_name}");
                    assert_pure_bool_module(&module, &label);
                    dump_module(&label, &module.words);

                    let test_v0: &[u32] = if is_vertex {
                        &[0, 1, 2]
                    } else {
                        &[0.25f32.to_bits(), 0.75f32.to_bits(), 1.25f32.to_bits()]
                    };
                    for &v0_val in test_v0 {
                        let mask_a = if is_vertex {
                            v0_val == 0
                        } else {
                            f32::from_bits(v0_val) < 0.5
                        };
                        let mask_b = rhs_const.unwrap_or_else(|| {
                            if is_vertex {
                                v0_val == 2
                            } else {
                                f32::from_bits(v0_val) < 1.0
                            }
                        });
                        let (a, b) = if mask_first {
                            (mask_a, mask_b)
                        } else {
                            (mask_b, mask_a)
                        };
                        let bit = match kind {
                            Op::And => a & b,
                            Op::Or => a | b,
                            Op::Xor => a ^ b,
                            Op::AndN2 => a & !b,
                            Op::OrN2 => a | !b,
                        };
                        let want = if bit { 20 } else { 10 };
                        let outs = eval_spirv_stage(
                            &module.words,
                            &[0, 0, 0],
                            &mut BTreeMap::new(),
                            &stage_inputs(is_vertex, v0_val),
                        );
                        assert_eq!(outs[&out_key], vec![want; 4], "{label} v0={v0_val:#x}");
                    }
                }
            }
        }

        // 2. Diamond CFG creating a dead `Phi(scc_1, scc_2)` from `s_andn2_b32 s4, vcc_lo, exec_lo`
        //    on both branches -> compiles with ZERO ballot / ZERO required_subgroup_size!
        let mut diamond = vec![
            CMP_LG_S2,                      // 0: scc = (s2 != 0)
            0xBF84_0003,                    // 1: s_cbranch_scc0 -> B2 (word 5)
            cmp_a,                          // 2: B1: vcc_lo = mask_a
            sop2(0x14, 4, EXEC_LO, VCC_LO), // 3: B1: s4 = exec_lo & !vcc_lo (writes scc_1)
            0xBF82_0002,                    // 4: s_branch -> B3 (word 7)
            cmp_b,                          // 5: B2: vcc_lo = mask_b
            sop2(0x14, 4, VCC_LO, EXEC_LO), // 6: B2: s4 = vcc_lo & !exec_lo (false, writes scc_2)
            vop1(1, 1, 128 + 10),           // 7: B3
            vop1(1, 2, 128 + 20),           // 8
        ];
        diamond.extend(vop3(0x101, 3, 0, [257, 258, 4]));
        diamond.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
        diamond.push(S_ENDPGM);
        let dprog = build(&diamond, false);
        let dmod = emit_gfx(
            is_vertex,
            &dprog,
            &stage_io(is_vertex, &dprog),
            &root,
            &bindings,
        )
        .unwrap_or_else(|e| panic!("{stage_name} dead_scc_diamond: {e:?}"));
        let dlabel = format!("b32_bool_{stage_name}_dead_scc_diamond");
        assert_pure_bool_module(&dmod, &dlabel);
        dump_module(&dlabel, &dmod.words);
        let v0_true = if is_vertex { 0 } else { 0.25f32.to_bits() };
        let v0_false = if is_vertex { 1 } else { 0.75f32.to_bits() };
        for (flag, v0_val, want) in [
            (1, v0_true, 10),
            (1, v0_false, 20),
            (0, v0_true, 10),
            (0, v0_false, 10),
        ] {
            let outs = eval_spirv_stage(
                &dmod.words,
                &[0, 0, flag],
                &mut BTreeMap::new(),
                &stage_inputs(is_vertex, v0_val),
            );
            assert_eq!(outs[&out_key], vec![want; 4], "{dlabel} flag={flag}");
        }

        // 3. `Phi` merging `s_cselect_b32` and `s_andn2_b32` `Ty::Bool` ordinary SGPRs.
        let mut phi_bool = vec![
            cmp_a,
            CMP_LG_S2,
            0xBF84_0002,                    // s_cbranch_scc0 -> word 5
            sop2(0x0A, 4, VCC_LO, 128),     // s4 = cselect(vcc_lo, 0) = vcc_lo
            0xBF82_0001,                    // s_branch -> word 6
            sop2(0x14, 4, EXEC_LO, VCC_LO), // s4 = exec_lo & !vcc_lo
            vop1(1, 1, 128 + 10),
            vop1(1, 2, 128 + 20),
        ];
        phi_bool.extend(vop3(0x101, 3, 0, [257, 258, 4]));
        phi_bool.extend(exp_inst(target, 0xF, 3, 3, 3, 3, true, !is_vertex));
        phi_bool.push(S_ENDPGM);
        let pprog = build(&phi_bool, false);
        let pmod = emit_gfx(
            is_vertex,
            &pprog,
            &stage_io(is_vertex, &pprog),
            &root,
            &bindings,
        )
        .unwrap_or_else(|e| panic!("{stage_name} phi_bool: {e:?}"));
        let plabel = format!("b32_bool_{stage_name}_phi_bool");
        assert_pure_bool_module(&pmod, &plabel);
        dump_module(&plabel, &pmod.words);
        for (flag, v0_val, want) in [
            (1, v0_true, 20),
            (1, v0_false, 10),
            (0, v0_true, 10),
            (0, v0_false, 20),
        ] {
            let outs = eval_spirv_stage(
                &pmod.words,
                &[0, 0, flag],
                &mut BTreeMap::new(),
                &stage_inputs(is_vertex, v0_val),
            );
            assert_eq!(outs[&out_key], vec![want; 4], "{plabel} flag={flag}");
        }
    }

    // 4. Const-only `s_cselect_b32 s4, 0, -1` stays `Ty::U32` in graphics.
    let mut const_only = vec![
        CMP_LG_S2,
        sop2(0x0A, 4, 128, 193), // s_cselect_b32 s4, 0, -1
        vop1(1, 3, 4),           // v_mov_b32 v3, s4
    ];
    const_only.extend(exp_inst(0, 0xF, 3, 3, 3, 3, true, true));
    const_only.push(S_ENDPGM);
    let cprog = build(&const_only, false);
    let cmod = emit_fragment_root(&cprog, &no_io(), &root, &bindings)
        .expect("const-only s_cselect_b32 stays u32");
    assert_pure_bool_module(&cmod, "b32_bool_fs_const_only_u32");
    dump_module("b32_bool_fs_const_only_u32", &cmod.words);
    for flag in [0u32, 1] {
        let outs = eval_spirv_stage(&cmod.words, &[0, 0, flag], &mut BTreeMap::new(), &[]);
        let want = if flag != 0 { 0 } else { u32::MAX };
        assert_eq!(outs[&(30, 0)], vec![want; 4]);
    }
}

#[test]
fn b32_wqm_soundness_and_refusals_in_fragment() {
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

    // 1. ACCEPT + exact-mask `E0` substitution:
    //    `v_cmpx_gt_f32 -> s_wqm_b32 exec_lo, exec_lo -> s_and_b32 s4, exec_lo, exec_lo ->`
    //    `s_mov_b32 exec_lo, s4 -> global_store_dword` + `exp`
    //    (and also `s_andn2_b32 s4, exec_lo, 0` without `old_exact`).
    for (label, sop_op, src1) in [("and_self", 0x0Eu32, EXEC_LO), ("andn2_0", 0x14u32, 128u32)] {
        let mut words = vec![
            vopc(0x14, 240, 0),           // v_cmpx_gt_f32 0.5, v0 (exact E0)
            sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
            sop2(sop_op, 4, EXEC_LO, src1),
            sop1(0x03, EXEC_LO, 4), // s_mov_b32 exec_lo, s4
            vop1(1, 3, LIT),
            0xCAFE_BABEu32,
            vop1(1, 5, 128),
            vop1(1, 6, 128),
        ];
        words.extend_from_slice(&enc_global_store(5, 3, 0));
        words.push(vop1(1, 1, 242));
        words.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
        words.push(S_ENDPGM);

        let program = build(&words, false);
        let module = emit_fragment_root(&program, &fs_pos_io(&program), &root, &bindings)
            .unwrap_or_else(|e| panic!("wqm {label}: {e:?}"));
        assert_pure_bool_module(&module, label);
        dump_module(&format!("b32_bool_fs_wqm_{label}"), &module.words);

        for (x, active) in [(0.25f32, true), (0.75f32, false)] {
            let mut mem = BTreeMap::new();
            mem.insert(OUT, 0x10u32);
            let outs = eval_spirv_stage(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32, 0],
                &mut mem,
                &fs_pos_in(x),
            );
            assert_eq!(
                mem[&OUT],
                if active { 0xCAFE_BABE } else { 0x10 },
                "{label} x={x}"
            );
            assert_eq!(outs.contains_key(&(30, 0)), active, "{label} x={x}");
        }
    }

    // 2. REFUSE `"side effect in wqm"`:
    //    a) `s_cselect_b32 s4, exec_lo, 0` on widened EXEC -> `s_mov_b32 exec_lo, s4` -> store
    let mut cselect_store = vec![
        vopc(0x14, 240, 0),
        sop1(0x09, EXEC_LO, EXEC_LO),
        CMP_LG_S2,
        sop2(0x0A, 4, EXEC_LO, 128),
        sop1(0x03, EXEC_LO, 4),
        vop1(1, 3, 129),
        vop1(1, 5, 128),
        vop1(1, 6, 128),
    ];
    cselect_store.extend_from_slice(&enc_global_store(5, 3, 0));
    cselect_store.push(vop1(1, 1, 242));
    cselect_store.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    cselect_store.push(S_ENDPGM);
    assert_eq!(refusal(&cselect_store), "side effect in wqm");

    //    b) `s_and_b32 s4, exec_lo, exec_lo` on widened EXEC -> `s_mov_b32 exec_lo, s4` ->
    //       `global_atomic_add (glc=1)`:
    //       - When return `v4` is observed outside exact (`s_mov exec, entry; global_store v4`),
    //         refuses `"side effect in wqm"`.
    //       - When return `v4` is provably dead, lifts under WQM exact guard.
    let mut atomic_glc_live = vec![
        sop1(0x03, 12, EXEC_LO), // save entry
        vopc(0x14, 240, 0),      // exact E0: x < 0.5
        sop1(0x09, EXEC_LO, EXEC_LO),
        sop2(0x0E, 4, EXEC_LO, EXEC_LO),
        sop1(0x03, EXEC_LO, 4),
        vop1(1, 3, 129),
        vop1(1, 5, 128),
        vop1(1, 6, 128),
    ];
    atomic_glc_live.extend_from_slice(&enc_global_atomic_add(4, 5, 3, 0, true));
    atomic_glc_live.push(sop1(0x03, EXEC_LO, 12)); // widen to entry: inactive lanes read v4!
    atomic_glc_live.push(vop1(1, 7, LIT));
    atomic_glc_live.push(4);
    atomic_glc_live.extend_from_slice(&enc_global_store(7, 4, 0));
    atomic_glc_live.push(vop1(1, 1, 242));
    atomic_glc_live.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    atomic_glc_live.push(S_ENDPGM);
    assert_eq!(refusal(&atomic_glc_live), "side effect in wqm");

    let mut atomic_glc_dead = vec![
        vopc(0x14, 240, 0),
        sop1(0x09, EXEC_LO, EXEC_LO),
        sop2(0x0E, 4, EXEC_LO, EXEC_LO),
        sop1(0x03, EXEC_LO, 4),
        vop1(1, 3, 129),
        vop1(1, 5, 128),
        vop1(1, 6, 128),
    ];
    atomic_glc_dead.extend_from_slice(&enc_global_atomic_add(4, 5, 3, 0, true));
    atomic_glc_dead.push(vop1(1, 1, 242));
    atomic_glc_dead.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    atomic_glc_dead.push(S_ENDPGM);
    let atomic_prog = build(&atomic_glc_dead, false);
    let atomic_mod = emit_fragment_root(&atomic_prog, &fs_pos_io(&atomic_prog), &root, &bindings)
        .expect("dead-return glc=1 atomic lifts cleanly under WQM");
    assert_pure_bool_module(&atomic_mod, "b32_bool_fs_atomic_glc_dead");
    for (x, active, want_mem) in [(0.25f32, true, 0x11u32), (0.75f32, false, 0x10u32)] {
        let mut mem = BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let outs = eval_spirv_stage(
            &atomic_mod.words,
            &[OUT as u32, (OUT >> 32) as u32, 0],
            &mut mem,
            &fs_pos_in(x),
        );
        assert_eq!(mem[&OUT], want_mem, "atomic_glc_dead x={x}");
        assert_eq!(
            outs.contains_key(&(30, 0)),
            active,
            "atomic_glc_dead exp x={x}"
        );
    }

    //    c) `s_wqm_b32 -> v_cmp_gt_f32 vcc_lo -> s_and_b32 s4, exec_lo, vcc_lo ->`
    //       `s_mov_b32 exec_lo, s4 -> global_store_dword` (`WidenedFrom(E0)`):
    //       lifted via `OpLogicalAnd(EXEC, E0)`.
    let mut and_vcc_store = vec![
        vopc(0x14, 240, 0),
        sop1(0x09, EXEC_LO, EXEC_LO),
        vopc(0x04, 240, 0),
        sop2(0x0E, 4, EXEC_LO, VCC_LO),
        sop1(0x03, EXEC_LO, 4),
        vop1(1, 3, 129),
        vop1(1, 5, 128),
        vop1(1, 6, 128),
    ];
    and_vcc_store.extend_from_slice(&enc_global_store(5, 3, 0));
    and_vcc_store.push(vop1(1, 1, 242));
    and_vcc_store.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, true, true));
    and_vcc_store.push(S_ENDPGM);
    let and_vcc_prog = build(&and_vcc_store, false);
    let and_vcc_mod =
        emit_fragment_root(&and_vcc_prog, &fs_pos_io(&and_vcc_prog), &root, &bindings)
            .expect("narrowed wqm_b32 & vcc lifts via WidenedFrom");
    assert_pure_bool_module(&and_vcc_mod, "and_vcc_store");
    dump_module("b32_bool_fs_wqm_and_vcc", &and_vcc_mod.words);
    for (x, active) in [(0.25f32, true), (0.75f32, false)] {
        let mut mem = BTreeMap::new();
        mem.insert(OUT, 0x10u32);
        let outs = eval_spirv_stage(
            &and_vcc_mod.words,
            &[OUT as u32, (OUT >> 32) as u32, 0],
            &mut mem,
            &fs_pos_in(x),
        );
        assert_eq!(mem[&OUT], if active { 1 } else { 0x10 }, "and_vcc x={x}");
        assert_eq!(outs.contains_key(&(30, 0)), active, "and_vcc exp x={x}");
    }

    // 3. REFUSE `"dpp helper lane"`:
    //    `s_wqm_b32 exec_lo, exec_lo -> s_or_b32 s4, exec_lo, -1 -> s_mov_b32 exec_lo, s4`
    //    before `fi=1 quad_perm` DPP.
    let mut dpp_words = vec![
        sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
        sop2(0x10, 4, EXEC_LO, 193),  // s_or_b32 s4, exec_lo, -1
        sop1(0x03, EXEC_LO, 4),       // s_mov_b32 exec_lo, s4
        vop1(1, 1, 244),              // v_mov_b32 v1, 2.0
        0x7E04_02FAu32,               // v_mov_b32_dpp v2, v1
        dpp16_ext(0x055, 0xF, 0xF, false, true, 1),
    ];
    dpp_words.extend_from_slice(&exp_inst(0, 0xF, 2, 2, 2, 2, true, true));
    dpp_words.push(S_ENDPGM);
    assert_eq!(refusal(&dpp_words), "dpp helper lane");
}

#[test]
fn b32_all_refusals_in_fragment_and_vertex() {
    let (root, bindings) = graphics_root();
    for is_vertex in [false, true] {
        let refusal_w = |words: &[u32], wave64: bool| -> &'static str {
            let program = build(words, wave64);
            match emit_gfx(is_vertex, &program, &no_io(), &root, &bindings) {
                Err(ShaderError::Unsupported { what, .. }) => what,
                Err(other) => panic!("expected Unsupported, got {other:?}"),
                Ok(_) => panic!("expected a refusal, got a module"),
            }
        };
        let refusal = |words: &[u32]| refusal_w(words, false);

        let accepts = |words: &[u32], wave64: bool, label: &str| {
            let program = build(words, wave64);
            let m = emit_gfx(is_vertex, &program, &no_io(), &root, &bindings)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            assert_eq!(
                m.required_subgroup_size,
                Some(if wave64 { 64 } else { 32 }),
                "{label}"
            );
        };

        // 1. Live SCC on bitwise `_b32` mask op into ordinary SGPR (#446):
        //    `s_and_b32` with defined `exec_lo` / `0` lifts cleanly with `Some(32)`,
        //    uninitialized `vcc_lo` refuses the undefined-operand op name, and
        //    `s_orn2_b32 exec_lo, 0` (turns unlaunched bits on) refuses `"scc after arithmetic"`.
        for (sop_op, name) in [
            (0x0Eu32, "s_and_b32"),
            (0x10, "s_or_b32"),
            (0x12, "s_xor_b32"),
            (0x14, "s_andn2_b32"),
            (0x16, "s_orn2_b32"),
        ] {
            let cbranch = [
                sop2(sop_op, 4, VCC_LO, EXEC_LO),
                0xBF84_0001, // s_cbranch_scc0 +1
                vop1(1, 1, 128),
                S_ENDPGM,
            ];
            let cselect = [
                sop2(sop_op, 4, VCC_LO, 128),
                sop2(0x0A, 5, VCC_LO, 128), // s_cselect_b32 reading live SCC
                S_ENDPGM,
            ];
            if sop_op == 0x0E {
                accepts(&cbranch, false, "s_and_b32 cbranch");
                accepts(
                    &[
                        sop2(sop_op, 4, EXEC_LO, 128),
                        sop2(0x0A, 5, EXEC_LO, 128),
                        S_ENDPGM,
                    ],
                    false,
                    "s_and_b32 cselect",
                );
                assert_eq!(refusal(&cselect), "s_and_b32");
            } else {
                assert_eq!(refusal(&cbranch), "scc after arithmetic");
                assert_eq!(refusal(&cselect), name);
            }
        }
        assert_eq!(
            refusal(&[
                sop2(0x16, 4, EXEC_LO, 128), // s_orn2_b32 s4, exec_lo, 0 (turns unlaunched on)
                0xBF84_0001,
                vop1(1, 1, 128),
                S_ENDPGM,
            ]),
            "scc after arithmetic"
        );
        for sop_op in [0x0Eu32, 0x10, 0x12, 0x14] {
            accepts(
                &[
                    sop2(sop_op, 4, EXEC_LO, 128),
                    0xBF84_0001,
                    vop1(1, 1, 128),
                    S_ENDPGM,
                ],
                false,
                &format!("exec_live_scc_{sop_op:#x}"),
            );
        }

        // 2. Formerly graphics-refused `_b32` integer-mask ops now lift with
        //    `required_subgroup_size == Some(32)` (#446), except unlaunched or
        //    hardware-invalid forms which retain their specific refusals.
        for (idx, words) in [
            vec![CMP_LG_S2, sop2(0x0A, 4, EXEC_LO, 130), S_ENDPGM], // inline 2
            vec![sop2(0x0E, 4, EXEC_LO, LIT), 0u32, S_ENDPGM],      // Literal(0)
            vec![CMP_LG_S2, sop2(0x0A, 4, EXEC_HI, 128), S_ENDPGM], // source EXEC_HI
            vec![
                CMP_LG_S2,
                sop2(0x0B, 12, EXEC_LO, 128), // s[12:13] mask pair -> s13 in mask_high
                sop2(0x0A, 4, 13, 128),       // source mask_high s13
                S_ENDPGM,
            ],
            // Bit-scans / nand / nor / xnor / v_mbcnt / s_cmp_eq_u64 reading `s4: Ty::Bool`
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop1(0x0F, 6, 4), // s_bcnt1_i32_b32 s6, s4
                0x3400_0006,      // v_lshlrev_b32 v0, s6, v0
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop1(0x13, 6, 4), // s_ff1_i32_b32 s6, s4
                0x3400_0006,
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop1(0x15, 6, 4), // s_flbit_i32_b32 s6, s4
                0x3400_0006,
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop2(0x18, 6, 4, 130), // s_nand_b32 s6, s4, 2 (reads Ty::Bool via ballot)
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop2(0x1A, 6, 4, 130), // s_nor_b32 s6, s4, 2
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop2(0x1C, 6, 4, 130), // s_xnor_b32 s6, s4, 2
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                0xD765_0001, // v_mbcnt_lo_u32_b32 v1, s4, 0
                (128 << 9) | 4,
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop1(0x03, 5, 128), // s5 = 0
                sopc(0x12, 4, 128), // s_cmp_eq_u64 s[4:5], 0
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop1(0x03, M0, 4), // s_mov_b32 m0, s4
                S_ENDPGM,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            accepts(&words, false, &format!("case {idx}"));
        }

        // Mixed Phi(s4_bool, sInt) now lifts cleanly (#446); `#503` promotes a
        // mask-only phi with a constant `0`/`-1` arm directly to `Ty::Bool`
        // (zero pinning), while a non-constant `s0` arm keeps `Some(32)`.
        let mut mixed_phi_zero = vec![
            CMP_LG_S2,
            sop2(0x0A, 4, EXEC_LO, 128), // B0: s4 = Ty::Bool
            0xBF84_0001,                 // s_cbranch_scc0 -> B2
            0xBF82_0001,                 // B1: s_branch -> B3
            sop1(0x03, 4, 128),          // B2: s_mov_b32 s4, 0 (const Ty::U32)
        ];
        mixed_phi_zero.extend(vop3(0x101, 1, 0, [128, 129, 4]));
        mixed_phi_zero.push(S_ENDPGM);
        let m_zero = emit_gfx(
            is_vertex,
            &build(&mixed_phi_zero, false),
            &no_io(),
            &root,
            &bindings,
        )
        .expect("mixed_phi_zero");
        assert_eq!(m_zero.required_subgroup_size, None, "mixed_phi_zero");

        let mut mixed_phi = vec![
            CMP_LG_S2,
            sop2(0x0A, 4, EXEC_LO, 128), // B0: s4 = Ty::Bool
            0xBF84_0001,                 // s_cbranch_scc0 -> B2
            0xBF82_0001,                 // B1: s_branch -> B3
            sop1(0x03, 4, 0),            // B2: s_mov_b32 s4, s0 (non-const Ty::U32)
        ];
        mixed_phi.extend(vop3(0x101, 1, 0, [128, 129, 4]));
        mixed_phi.push(S_ENDPGM);
        accepts(&mixed_phi, false, "mixed_phi");

        // Wave64 `_b32` with `exec_lo` lifts cleanly; `vcc_lo` uninit or null dst refuses.
        accepts(
            &[sop2(0x0E, 4, EXEC_LO, 128), S_ENDPGM],
            true,
            "w64_s_and_b32",
        );
        assert_eq!(
            refusal(&[
                sop2(0x16, 4, EXEC_LO, 128), // s_orn2_b32 s4, exec_lo, 0 (unlaunched Ty::Bool)
                sop1(0x0F, 6, 4),
                0x3400_0006,
                S_ENDPGM,
            ]),
            "unlaunched mask bits"
        );
        assert_eq!(
            refusal_w(
                &[
                    sop2(0x11, 4, EXEC_LO, 0),
                    sop1(0x10, 6, 4),
                    0x3400_0006,
                    S_ENDPGM,
                ],
                true
            ),
            "unlaunched mask bits"
        );
        assert_eq!(
            refusal_w(&[sop2(0x0E, 4, VCC_LO, 1), S_ENDPGM], true),
            "operand is not defined"
        );
        assert_eq!(
            refusal(&[
                CMP_LG_S2,
                sop2(0x0A, 4, VCC_LO, LIT),
                u32::MAX,
                sop1(0x0F, 6, 4),
                0x3400_0006,
                S_ENDPGM,
            ]),
            "operand is not defined"
        );
        assert_eq!(
            refusal(&[CMP_LG_S2, sop2(0x0A, NULL_REG, VCC_LO, 128), S_ENDPGM]),
            "operand is not defined"
        );
        assert_eq!(
            refusal(&[sop2(0x0E, NULL_REG, EXEC_LO, VCC_LO), S_ENDPGM]),
            "unlaunched mask bits"
        );

        // 3. Plain integer consumers and modified v_mov_b32 of `s4: Ty::Bool` -> `"raw mask read"`.
        for words in [
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                0xD581_0100, // v_mov_b32_e64 v0, |s4| (src0 abs modifier)
                4,
                S_ENDPGM,
            ],
            vec![
                vop1(1, 1, 128),
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                vop2(0x25, 1, 4, 1), // v_add_nc_u32 v1, s4, v1
                S_ENDPGM,
            ],
            vec![
                CMP_LG_S2,
                sop2(0x0A, 4, EXEC_LO, 128),
                sop2(0x00, 5, 4, 129), // s_add_u32 s5, s4, 1
                vop1(1, 0, 5),
                S_ENDPGM,
            ],
        ] {
            assert_eq!(refusal(&words), "raw mask read");
        }

        // 4. Writes to `EXEC_HI` (wave32) and `VCC_HI` (wave64) -> `"write to exec"` / `"raw mask write"`.
        assert_eq!(
            refusal(&[sop2(0x0E, EXEC_HI, VCC_LO, 128), S_ENDPGM]),
            "write to exec"
        );
        assert_eq!(
            refusal(&[CMP_LG_S2, sop2(0x0A, EXEC_HI, VCC_LO, 128), S_ENDPGM]),
            "write to exec"
        );
        assert_eq!(
            refusal_w(&[sop2(0x0E, VCC_HI, 128, 128), 0x0204_0300, S_ENDPGM], true),
            "raw mask write"
        );
        assert_eq!(
            refusal_w(
                &[
                    CMP_LG_S2,
                    sop2(0x0A, VCC_HI, 128, 128),
                    0x0204_0300,
                    S_ENDPGM
                ],
                true
            ),
            "raw mask write"
        );
    }

    // 5. Compute and Mesh remain untouched: `s_cselect_b32 s4, exec_lo, 0` still
    //    materialises by ballot and pins `required_subgroup_size == Some(32)`.
    let mut compute_words = vec![
        CMP_LG_S2,
        sop2(0x0A, 4, EXEC_LO, 128),
        vop1(1, 1, 128 + 10),
        vop1(1, 2, 128 + 20),
    ];
    compute_words.extend(vop3(0x101, 3, 0, [257, 258, 4]));
    compute_words.push(S_ENDPGM);
    let cprog = build(&compute_words, false);
    let cmod = emit_compute(&cprog, &no_io(), 3, [32, 1, 1]).expect("compute b32 cselect");
    assert_eq!(cmod.required_subgroup_size, Some(32));
    dump_module("b32_bool_cs_untouched", &cmod.words);

    let mroot = RootBlock::layout(&[RootShape::Constants(3)], true).expect("mesh root");
    let mut mesh_words = compute_words.clone();
    mesh_words.pop();
    mesh_words.extend([0xBEFC_0380, 0xBF90_0009, S_ENDPGM]); // s_mov_b32 m0, 0 ; s_sendmsg 9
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
    .expect("mesh b32 cselect");
    assert_eq!(mmod.required_subgroup_size, Some(32));
    dump_module("b32_bool_ms_untouched", &mmod.words);
}
