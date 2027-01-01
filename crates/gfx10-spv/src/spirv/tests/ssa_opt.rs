//! Unit tests for emission-level SSA optimizations (gantry#221 Part A):
//! - EXEC-mask `OpSelect` elision on proven all-active VGPR writes (and
//!   preservation on narrowed EXEC, EFEM, wave64 split-half EXEC, DPP, SDWA
//!   preserve, and old-destination-reading ops).
//! - Trivial `OpPhi` collapse and per-block `OpPhi` deduplication.
//! - Ladder carry pruning and `OpPhi` deduplication with SSA dominance intact.
//! - Per-block `coerce()` `OpBitcast` deduplication (never leaking across
//!   `OpLabel` boundaries).

use super::*;
use crate::io::{Barycentric, Input, Io};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E;
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C;
const S_AND_SAVEEXEC_B64_S12_VCC: u32 = 0xBE8C_246A;
const S_OR_SAVEEXEC_B64_S12_EXEC: u32 = 0xBE8C_257E;
const V_CMP_GT_U32_VCC_8_V0: u32 = 0x7D88_0088;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_branch(rel: i32) -> u32 {
    0xBF82_0000 | ((rel as u32) & 0xFFFF)
}

const fn s_cbranch_scc0(rel: i32) -> u32 {
    0xBF84_0000 | ((rel as u32) & 0xFFFF)
}

const fn s_cbranch_scc1(rel: i32) -> u32 {
    0xBF85_0000 | ((rel as u32) & 0xFFFF)
}

const fn global_store(vaddr: u32, vdata: u32, saddr: u32) -> [u32; 2] {
    [
        0xDC70_8000,
        ((saddr & 0x7F) << 16) | ((vdata & 0xFF) << 8) | (vaddr & 0xFF),
    ]
}

const fn exp_mrt0_done(v: [u32; 4]) -> [u32; 2] {
    [
        0xF800_080F,
        (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0],
    ]
}

fn count_op(words: &[u32], opcode: u32) -> usize {
    instructions(words)
        .iter()
        .filter(|(op, _)| *op == opcode)
        .count()
}

fn emit_cs(words: &[u32], wave64: bool) -> SpirvModule {
    let program = build(words, wave64);
    emit_compute(&program, &no_io(), 4, [64, 1, 1]).expect("emit")
}

#[test]
fn exec_select_elided_when_all_active_and_preserved_when_narrowed() {
    // Program uses EXEC (save/narrow/restore), so `uses_exec == true`:
    //   1) entry block: all-active writes to v1, v2, v3 (elided)
    //   2) narrowed region: write to v2 (OpSelect preserved)
    //   3) restored all-active region: write to v3 (elided)
    let mut words = vec![
        vop1(0x01, 1, 0x81),        // v_mov_b32 v1, 1 (all-active -> elide)
        vop1(0x01, 2, 0x82),        // v_mov_b32 v2, 2 (all-active -> elide)
        vop2(0x25, 3, 256 + 1, 2),  // v_add_nc_u32 v3, v1, v2 (all-active -> elide)
        V_CMP_GT_U32_VCC_8_V0,      // v_cmp_gt_u32 vcc, 8, v0
        S_AND_SAVEEXEC_B64_S12_VCC, // s_and_saveexec_b64 s[12:13], vcc
        vop1(0x01, 2, 0x85),        // v_mov_b32 v2, 5 (narrowed -> KEEP OpSelect)
        S_MOV_B64_EXEC_S12,         // s_mov_b64 exec, s[12:13] (restored all-active)
        vop1(0x01, 3, 0x86),        // v_mov_b32 v3, 6 (restored all-active -> elide)
    ];
    words.extend(global_store(0, 2, 0));
    words.extend(global_store(0, 3, 0));
    words.push(S_ENDPGM);

    for wave64 in [false, true] {
        let module = emit_cs(&words, wave64);
        validate_vulkan_spirv(
            if wave64 {
                "ssa_opt_exec_select_w64"
            } else {
                "ssa_opt_exec_select_w32"
            },
            &module.words,
        );
        assert_eq!(
            count_op(&module.words, OP_SELECT),
            1,
            "wave64={wave64}: only the narrowed v2 write should keep OpSelect"
        );
    }

    // Fully all-active save/restore (s_or_saveexec_b64 with exec) has zero OpSelects.
    let mut all_active_words = vec![
        vop1(0x01, 1, 0x81),        // v_mov_b32 v1, 1
        S_OR_SAVEEXEC_B64_S12_EXEC, // s_or_saveexec_b64 s[12:13], exec (stays all-active)
        vop1(0x01, 2, 0x82),        // v_mov_b32 v2, 2
        S_MOV_B64_EXEC_S12,         // s_mov_b64 exec, s[12:13]
        vop2(0x25, 3, 256 + 1, 2),  // v_add_nc_u32 v3, v1, v2
    ];
    all_active_words.extend(global_store(0, 3, 0));
    all_active_words.push(S_ENDPGM);
    let m = emit_cs(&all_active_words, false);
    validate_vulkan_spirv("ssa_opt_all_active_zero_selects", &m.words);
    assert_eq!(count_op(&m.words, OP_SELECT), 0);
}

#[test]
fn exec_select_preserved_for_wave64_split_half_exec() {
    // s_mov_b32 exec_hi, s2 narrows upper 32 lanes while exec_lo stays all-active.
    let mut words = vec![
        vop1(0x01, 1, 0x81), // v_mov_b32 v1, 1 (both halves all-active -> elide)
        sop1(0x03, 127, 2),  // s_mov_b32 exec_hi, s2 (hi narrowed)
        vop1(0x01, 2, 0x82), // v_mov_b32 v2, 2 (hi NOT all-active -> KEEP OpSelect)
        sop1(0x03, 127, 3),  // s_mov_b32 exec_hi, s3 (hi changes -> v2 old lane observable)
    ];
    words.extend(global_store(0, 2, 0));
    words.push(S_ENDPGM);

    let module = emit_cs(&words, true);
    validate_vulkan_spirv("ssa_opt_wave64_split_half_exec", &module.words);
    // Split wave64 exec uses 1 OpSelect for exec_hi/exec_lo lane selection +
    // 1 OpSelect for the masked v2 write.
    assert!(
        count_op(&module.words, OP_SELECT) >= 2,
        "wave64 split-half narrowed EXEC must keep OpSelect"
    );
}

#[test]
fn exec_select_preserved_for_dpp_and_partial_writes() {
    // Partial DPP row_mask=0x1 + bound_ctrl=0 keeps old dst and must not elide.
    let mut dpp_words = vec![
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 2, 0x81), // v_mov_b32 v2, 1 (elided)
        0x7E04_02FA,         // v_mov_b32_dpp v2, v0
        dpp16_ext(0x101, 0x1, 0xF, false, false, 0),
        S_MOV_B64_EXEC_S12,
    ];
    dpp_words.extend(global_store(0, 2, 0));
    dpp_words.push(S_ENDPGM);
    let m_dpp = emit_cs(&dpp_words, false);
    validate_vulkan_spirv("ssa_opt_dpp_partial", &m_dpp.words);
    assert!(count_op(&m_dpp.words, OP_SELECT) >= 1);

    // v_fmac_f32 reads old destination (`reads_old_destination == true`): preserves OpSelect.
    let mut fmac_words = vec![
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 1, 0xF2),       // v_mov_b32 v1, 1.0
        vop1(0x01, 2, 0xF2),       // v_mov_b32 v2, 1.0
        vop2(0x2B, 2, 256 + 1, 1), // v_fmac_f32 v2, v1, v1
        S_MOV_B64_EXEC_S12,
    ];
    fmac_words.extend(global_store(0, 2, 0));
    fmac_words.push(S_ENDPGM);
    let m_fmac = emit_cs(&fmac_words, false);
    validate_vulkan_spirv("ssa_opt_fmac_reads_old", &m_fmac.words);
    assert_eq!(count_op(&m_fmac.words, OP_SELECT), 1);

    // v_cvt_f16_f32 preserves the upper 16 bits (`reads_old_destination == true`).
    let mut cvt_words = vec![
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 1, 0xF2), // v_mov_b32 v1, 1.0
        vop1(0x01, 2, 0x80), // v_mov_b32 v2, 0
        vop1(0x0A, 2, 257),  // v_cvt_f16_f32 v2, v1
        S_MOV_B64_EXEC_S12,
    ];
    cvt_words.extend(global_store(0, 2, 0));
    cvt_words.push(S_ENDPGM);
    let m_cvt = emit_cs(&cvt_words, false);
    validate_vulkan_spirv("ssa_opt_cvt_f16_reads_old", &m_cvt.words);
    assert!(count_op(&m_cvt.words, OP_SELECT) >= 1);
}

#[test]
fn exec_select_preserved_under_fragment_efem() {
    // Under EFEM, entry EXEC is `!HelperInvocation`, NOT all-active: the
    // entry-block v_mov_b32 MUST keep its OpSelect.
    let mut words = vec![
        S_MOV_B64_S12_EXEC,  // marks uses_exec = true -> enables EFEM
        vop1(0x01, 2, 0xF2), // v_mov_b32 v2, 1.0
        S_MOV_B64_EXEC_S12,
    ];
    words.extend(exp_mrt0_done([2, 2, 2, 2]));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let io = Io {
        inputs: program
            .inputs
            .iter()
            .filter_map(|&(r, v)| match r {
                Reg::V(0) => Some((
                    v,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                )),
                _ => None,
            })
            .collect(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("root layout");
    let module = emit_fragment_root(&program, &io, &root, &[]).expect("emit frag");
    validate_vulkan_spirv("ssa_opt_efem_preserves_select", &module.words);
    assert!(
        count_op(&module.words, OP_SELECT) >= 1,
        "EFEM entry EXEC is !HelperInvocation and must preserve OpSelect"
    );
}

#[test]
fn trivial_and_duplicate_phis_collapse_in_diamond() {
    // Hand-assembled diamond:
    //   v0 = 0, v1 = 10, v2 = 20
    //   if (s0 == 0) { v2 = 5; } else { v2 = 7; }
    //   // v1 is trivial (same v1 from both arms -> 0 OpPhi)
    //   // v2 is non-trivial -> 1 OpPhi
    let mut words = vec![
        vop1(0x01, 0, 0x80), // 0: v0 = 0 (store address)
        vop1(0x01, 1, 0x8A), // 1: v1 = 10
        vop1(0x01, 2, 0x94), // 2: v2 = 20
        sopc(0x00, 0, 0x80), // 3: s_cmp_eq_u32 s0, 0
        s_cbranch_scc0(2),   // 4: if s0 != 0 goto else (7)
        vop1(0x01, 2, 0x85), // 5: then: v2 = 5
        s_branch(1),         // 6: goto merge (8)
        vop1(0x01, 2, 0x87), // 7: else: v2 = 7
    ];
    words.extend(global_store(0, 1, 0));
    words.extend(global_store(0, 2, 0));
    words.push(S_ENDPGM);

    let module = emit_cs(&words, false);
    validate_vulkan_spirv("ssa_opt_diamond_trivial_phi", &module.words);
    assert_eq!(
        count_op(&module.words, OP_PHI),
        1,
        "trivial v1 phi must collapse; only v2 needs an OpPhi"
    );

    // Identical OpPhi deduplication in the same block (order-independent edges):
    // build a diamond IR where `phi_a` and `phi_b` in merge block 3 both merge
    // the exact same (v_then, b1) and (v_else, b2) values, plus `phi_triv`
    // merging (v_common, b1) and (v_common, b2).
    let words_dedup = [
        sopc(0x00, 0, 0x80), // 0: entry: s_cmp_eq_u32 s0, 0
        s_cbranch_scc0(2),   // 1: goto else (4)
        vop1(0x01, 1, 0x85), // 2: then (b1): v1 = 5
        s_branch(1),         // 3: goto merge (5)
        vop1(0x01, 2, 0x87), // 4: else (b2): v2 = 7
        0x800D_0B0A,         // 5: merge (b3): s_add_u32 s13, s10, s11
        0x800E_0C0D,         // 6:             s_add_u32 s14, s13, s12
        S_ENDPGM,            // 7
    ];
    let mut prog = build(&words_dedup, false);
    let v_then = prog.blocks[1].insts[0].writes[0].1;
    let v_else = prog.blocks[2].insts[0].writes[0].1;
    let v_s0 = prog.inputs.iter().find(|(r, _)| *r == Reg::S(0)).unwrap().1;
    let preds = prog.blocks[3].preds.clone();
    assert_eq!(preds, vec![1, 2]);
    let phi_a = prog.blocks[3].insts[0].read(Reg::S(10)).unwrap();
    let phi_b = prog.blocks[3].insts[0].read(Reg::S(11)).unwrap();
    let phi_triv = prog.blocks[3].insts[1].read(Reg::S(12)).unwrap();
    prog.blocks[3].phis = vec![
        crate::ir::Phi {
            reg: Reg::S(10),
            value: phi_a,
            args: vec![v_then, v_else],
        },
        crate::ir::Phi {
            reg: Reg::S(11),
            value: phi_b,
            args: vec![v_then, v_else],
        },
        crate::ir::Phi {
            reg: Reg::S(12),
            value: phi_triv,
            args: vec![v_s0, v_s0],
        },
    ];
    let dedup_mod = emit_compute(&prog, &no_io(), 4, [64, 1, 1]).expect("emit dedup");
    validate_vulkan_spirv("ssa_opt_diamond_phi_dedup", &dedup_mod.words);
    assert_eq!(
        count_op(&dedup_mod.words, OP_PHI),
        1,
        "identical phi_a/phi_b deduplicate to 1 OpPhi and trivial phi_triv collapses"
    );
}

#[test]
fn same_block_bitcast_dedup_does_not_leak_across_blocks() {
    let count_f32_bitcasts = |words: &[u32]| {
        let insts = instructions(words);
        let f32_ty = type_32(&insts, 22);
        insts
            .iter()
            .filter(|(op, ops)| *op == OP_BITCAST && ops[0] == f32_ty)
            .count()
    };

    // Same block: v1 is Ty::U32 (from v_add_nc_u32), used 3 times as f32 by two
    // v_add_f32 instructions -> only 1 u32->f32 OpBitcast in that block.
    let mut same_block = vec![
        vop1(0x01, 0, 0x80),       // v0 = 0
        vop1(0x01, 1, 0x81),       // v1 = 1u
        vop2(0x25, 1, 256 + 1, 0), // v1 = v1 + v0 (Ty::U32)
        vop2(0x03, 2, 256 + 1, 1), // v2 = f32(v1) + f32(v1) (bitcasts v1 once)
        vop2(0x03, 3, 256 + 1, 2), // v3 = f32(v1) + v2 (reuses cached bitcast of v1!)
    ];
    same_block.extend(global_store(0, 3, 0));
    same_block.push(S_ENDPGM);

    let m_same = emit_cs(&same_block, false);
    validate_vulkan_spirv("ssa_opt_bitcast_same_block", &m_same.words);
    assert_eq!(
        count_f32_bitcasts(&m_same.words),
        1,
        "repeated U32->F32 coercions of v1 in one block share a single OpBitcast"
    );

    // Two blocks: v1 is bitcast to f32 in THEN and again in ELSE -> MUST emit
    // 2 u32->f32 OpBitcasts (never leaking across OpLabel boundaries!).
    let mut two_blocks = vec![
        vop1(0x01, 0, 0x80),       // 0: v0 = 0
        vop1(0x01, 1, 0x81),       // 1: v1 = 1u
        vop2(0x25, 1, 256 + 1, 0), // 2: v1 = v1 + v0 (Ty::U32)
        sopc(0x00, 0, 0x80),       // 3: s_cmp_eq_u32 s0, 0
        s_cbranch_scc0(2),         // 4: goto else (7)
        vop2(0x03, 2, 256 + 1, 1), // 5: then: v2 = f32(v1) + f32(v1)
        s_branch(1),               // 6: goto merge (8)
        vop2(0x03, 2, 256 + 1, 1), // 7: else: v2 = f32(v1) + f32(v1)
    ];
    two_blocks.extend(global_store(0, 2, 0));
    two_blocks.push(S_ENDPGM);

    let m_two = emit_cs(&two_blocks, false);
    validate_vulkan_spirv("ssa_opt_bitcast_two_blocks", &m_two.words);
    assert_eq!(
        count_f32_bitcasts(&m_two.words),
        2,
        "bitcast cache must reset at OpLabel and emit one OpBitcast per block"
    );
}

#[test]
fn ladder_prunes_dead_overwritten_swapped_and_dedups_acc_phis() {
    // Multi-step ladder (CFG with cross-linking exit so cfg::plan builds a ladder):
    //   b0: if s0 == 0 goto b1 else goto b2
    //   b1: v1 = 10; v2 = 1; v3 = 1; if s1 == 0 goto b3 else goto b4
    //   b2: v2 = 2; v3 = 2; goto b4
    //   b3: v1 = 99 (overwrites v1 under all-active EXEC — must NOT force carry!);
    //       v2 = 3; v3 = 3; goto b4
    //   b4: store v1, v2, v3; end
    let mut words = vec![
        S_MOV_B64_S12_EXEC,  // 0
        sopc(0x00, 0, 0x80), // 1
        s_cbranch_scc0(5),   // 2 -> 8 (b2)
        vop1(0x01, 1, 0x8A), // 3: b1: v1 = 10 (only overwritten in b3 under all-active EXEC)
        vop1(0x01, 2, 0x81), // 4: b1: v2 = 1
        vop1(0x01, 3, 0x81), // 5: b1: v3 = 1
        sopc(0x00, 1, 0x80), // 6
        s_cbranch_scc1(4),   // 7 -> 12 (b3)
        vop1(0x01, 2, 0x82), // 8: b2: v2 = 2
        vop1(0x01, 3, 0x82), // 9: b2: v3 = 2
        sopc(0x00, 2, 0x80), // 10
        s_cbranch_scc0(3),   // 11 -> 15 (b4)
        vop1(0x01, 1, 0x85), // 12: b3: v1 = 5
        vop1(0x01, 2, 0x83), // 13: b3: v2 = 3
        vop1(0x01, 3, 0x83), // 14: b3: v3 = 3
    ];
    words.extend(global_store(0, 1, 0));
    words.extend(global_store(0, 2, 0));
    words.extend(global_store(0, 3, 0));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("cfg plan");
    assert!(
        !plan.ladders.is_empty(),
        "expected ladder CFG for 2-entry shared block b3"
    );
    let module = emit_compute(&program, &no_io(), 4, [64, 1, 1]).expect("emit ladder");
    validate_vulkan_spirv("ssa_opt_ladder_prune_dedup", &module.words);
    // With pure-ALU ladder predication (#320), b1..b3 fold inline into b0:
    // 0 OpSelectionMerge, 0 OpPhi, and 0 EXEC-mask OpSelects. The 12 OpSelects
    // are strictly the 3 next-state, 2 prev-state, and 7 phi-accumulator selects,
    // with identical v2/v3 selects deduplicated by CSE.
    assert_eq!(count_op(&module.words, OP_SELECTION_MERGE), 0);
    assert_eq!(count_op(&module.words, OP_PHI), 0);
    let insts = instructions(&module.words);
    assert_eq!(
        count_op(&module.words, OP_SELECT),
        12,
        "expected only the 3 next-state, 2 prev-state, and 7 acc selects (0 EXEC-mask OpSelects)"
    );
    let mut cur_selects: std::collections::HashSet<(u32, u32, u32, u32)> =
        std::collections::HashSet::new();
    for (op, ops) in &insts {
        if *op == OP_LABEL {
            cur_selects.clear();
        } else if *op == OP_SELECT {
            assert!(
                cur_selects.insert((ops[0], ops[2], ops[3], ops[4])),
                "duplicate OpSelect emitted in the same block"
            );
        }
    }
    // Also verify no duplicate OP_PHI in any block.
    let mut cur_phis: std::collections::HashSet<(u32, Vec<(u32, u32)>)> =
        std::collections::HashSet::new();
    for (op, ops) in &insts {
        if *op == OP_LABEL {
            cur_phis.clear();
        } else if *op == OP_PHI {
            let mut edges: Vec<(u32, u32)> =
                ops[2..].chunks_exact(2).map(|c| (c[1], c[0])).collect();
            edges.sort_unstable();
            assert!(
                cur_phis.insert((ops[0], edges)),
                "duplicate OpPhi emitted in the same block"
            );
        }
    }
}

#[test]
fn ladder_keeps_old_dst_carry_for_returning_atomic_with_copied_exec() {
    // Regression test (gantry#227): `finish_vector_masked` still reads
    // `slot(old)` whenever `side_effect_guard` yields a non-`true_id` guard
    // (such as `s_mov_b32 exec_lo, exec_lo`). `read_blocks` must NOT elide the
    // implicit old-dst read on returning atomics, otherwise
    // `step_defined_live_after` drops the ladder carry for `v1` and emits a
    // non-dominating SSA id in `OpSelect`.
    let global_atomic_add_glc = |vdst: u32, vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [
            0xDC00_0000 | (0x032 << 18) | (1 << 16) | (2 << 14),
            (vdst << 24) | (saddr << 16) | (vdata << 8) | vaddr,
        ]
    };
    let mut words = vec![
        sopc(0x00, 0, 0x80),  // 0: b0: s_cmp_eq_u32 s0, 0
        s_cbranch_scc0(4),    // 1: -> 6 (b2)
        vop1(0x01, 1, 0x8A),  // 2: b1: v1 = 10 (must stay carried into b3!)
        vop1(0x01, 2, 0x81),  // 3: b1: v2 = 1
        sopc(0x00, 1, 0x80),  // 4: b1: s_cmp_eq_u32 s1, 0
        s_cbranch_scc1(3),    // 5: -> 9 (b3)
        vop1(0x01, 2, 0x82),  // 6: b2: v2 = 2
        sopc(0x00, 2, 0x80),  // 7: b2: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(3),    // 8: -> 12 (b4)
        sop1(0x03, 126, 126), // 9: b3: s_mov_b32 exec_lo, exec_lo
    ];
    words.extend(global_atomic_add_glc(1, 0, 2, 0)); // 10..=11: b3: global_atomic_add v1, v0, v2, s[0:1] glc
    words.extend(global_store(0, 1, 0)); // b4: store v1
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("cfg plan");
    assert!(
        !plan.ladders.is_empty(),
        "expected ladder CFG for 2-entry shared block b3"
    );
    let module = emit_compute(&program, &no_io(), 4, [64, 1, 1]).expect("emit ladder atomic");
    validate_vulkan_spirv("ssa_opt_ladder_atomic_copied_exec", &module.words);
}

#[test]
fn copy_object_eliminated_via_slot_aliasing_in_straight_line_and_ladder() {
    // Straight-line chain of scalar/vector moves + saveexec/restore aliases
    // directly instead of emitting OpCopyObject.
    let mut straight = vec![
        vop1(0x01, 0, 0x80),    // v0 = 0
        vop1(0x01, 1, 0x85),    // v1 = 5
        vop1(0x01, 2, 256 + 1), // v2 = v1
        vop1(0x01, 3, 256 + 2), // v3 = v2
        sop1(0x03, 4, 0x87),    // s4 = 7
        sop1(0x03, 5, 4),       // s5 = s4
        vop2(0x25, 4, 5, 3),    // v4 = s5 + v3
        S_MOV_B64_S12_EXEC,     // save exec
        S_MOV_B64_EXEC_S12,     // restore exec
    ];
    straight.extend(global_store(0, 4, 0));
    straight.push(S_ENDPGM);
    let m_straight = emit_cs(&straight, false);
    validate_vulkan_spirv("ssa_opt_copy_alias_straight", &m_straight.words);
    assert_eq!(
        count_op(&m_straight.words, OP_COPY_OBJECT),
        0,
        "move/saveexec and undecorated entry EXEC copies are elided"
    );

    // Loop back-edge with `s_mov_b32` + `v_mov_b32` ensures `slot_pre_referenced`
    // stays dominance-safe under `spirv-val`.
    let mut loop_words = vec![
        vop1(0x01, 0, 0x80),       // 0: v0 = 0
        vop1(0x01, 1, 0x81),       // 1: v1 = 1
        sop1(0x03, 4, 0x80),       // 2: s4 = 0
        sop1(0x03, 5, 4),          // 3: loop: s5 = s4 (aliased inside loop body)
        0x8004_8105,               // 4: s_add_u32 s4, s5, 1
        vop1(0x01, 2, 256 + 1),    // 5: v2 = v1
        vop2(0x25, 1, 256 + 2, 0), // 6: v1 = v2 + v0
        sopc(0x04, 4, 0x84),       // 7: s_cmp_lt_u32 s4, 4
        s_cbranch_scc1(-6),        // 8: -> 3 (loop)
    ];
    loop_words.extend(global_store(0, 1, 0));
    loop_words.push(S_ENDPGM);
    let m_loop = emit_cs(&loop_words, false);
    validate_vulkan_spirv("ssa_opt_copy_alias_loop", &m_loop.words);
}

#[test]
fn scalar_const_prop_folds_sgpr_in_operand_and_preserves_vgpr_bits() {
    // s4 = 7; s5 = s4; v1 = s5 + v0; store v1 -> OpIAdd reads OpConstant 7 directly.
    let mut words = vec![
        vop1(0x01, 0, 0x80), // v0 = 0
        sop1(0x03, 4, 0x87), // s4 = 7
        sop1(0x03, 5, 4),    // s5 = s4
        vop2(0x25, 1, 5, 0), // v1 = s5 + v0
    ];
    words.extend(global_store(0, 1, 0));
    words.push(S_ENDPGM);
    let m = emit_cs(&words, false);
    validate_vulkan_spirv("ssa_opt_scalar_const_prop", &m.words);
    let insts = instructions(&m.words);
    let u32_ty = type_32(&insts, 21);
    let c7 = constant_id(&insts, u32_ty, 7);
    let (_, add) = insts
        .iter()
        .find(|(op, ops)| *op == OP_IADD && ops[0] == u32_ty)
        .expect("OpIAdd for v1 = s5 + v0");
    assert_eq!(
        add[2], c7,
        "scalar constant propagation must substitute OpConstant 7 directly into operand()"
    );

    // Bit-exact -0.0f32 (0x8000_0000) scalar constant must never collapse to +0.0.
    let mut neg0 = vec![
        vop1(0x01, 0, 0x80), // v0 = 0
        sop1(0x03, 4, 0xFF), // s4 = lit(-0.0f32)
        0x8000_0000,
        vop2(0x03, 1, 4, 0), // v1 = f32(s4) + f32(v0)
    ];
    neg0.extend(global_store(0, 1, 0));
    neg0.push(S_ENDPGM);
    let m_neg0 = emit_cs(&neg0, false);
    validate_vulkan_spirv("ssa_opt_scalar_const_prop_neg_zero", &m_neg0.words);
    let neg0_insts = instructions(&m_neg0.words);
    let neg0_u32 = type_32(&neg0_insts, 21);
    let c_neg0 = constant_id(&neg0_insts, neg0_u32, 0x8000_0000);
    let (_, store) = neg0_insts
        .iter()
        .find(|(op, _)| *op == OP_STORE)
        .expect("store");
    let (_, fadd) = neg0_insts
        .iter()
        .find(|(op, _)| *op == OP_FADD)
        .expect("OpFAdd");
    assert_ne!(store[1], 0);
    assert!(
        fadd[2] == c_neg0
            || neg0_insts
                .iter()
                .any(|(op, ops)| *op == OP_BITCAST && ops[1] == fadd[2] && ops[2] == c_neg0),
        "-0.0 bit pattern 0x8000_0000 must be preserved exactly"
    );

    // Negative guard: VGPR copy under narrowed EXEC must NOT be unfolded to a constant.
    let mut vgpr_narrow = vec![
        vop1(0x01, 0, 0x80),        // v0 = 0
        vop1(0x01, 1, 0x83),        // v1 = 3
        V_CMP_GT_U32_VCC_8_V0,      // vcc = 8 > v0
        S_AND_SAVEEXEC_B64_S12_VCC, // narrowed EXEC
        vop1(0x01, 1, 0x87),        // v1 = 7 (under narrowed EXEC -> keep OpSelect!)
        vop2(0x25, 2, 256 + 1, 0),  // v2 = v1 + v0
        S_MOV_B64_EXEC_S12,         // restore
    ];
    vgpr_narrow.extend(global_store(0, 2, 0));
    vgpr_narrow.push(S_ENDPGM);
    let m_vgpr = emit_cs(&vgpr_narrow, false);
    validate_vulkan_spirv("ssa_opt_vgpr_narrow_not_unfolded", &m_vgpr.words);
    assert_eq!(
        count_op(&m_vgpr.words, OP_SELECT),
        1,
        "v2 written under narrowed EXEC must keep OpSelect (v1 is dead-old-lane)"
    );
}

#[test]
fn dead_pure_alu_skipped_while_side_effects_preserved() {
    // Dead pure ALU ops (`v_xor_b32`, `s_add_u32`, `v_cmp_gt_u32 vcc, ...`)
    // must be skipped while live store, `s_barrier`, and `EXEC` save/restore
    // remain emitted and valid.
    let mut words = vec![
        vop1(0x01, 0, 0x80),       // v0 = 0 (live addr)
        vop1(0x01, 1, 0x89),       // v1 = 9 (live data)
        vop2(0x16, 5, 256 + 1, 0), // v_xor_b32 v5, v1, v0 (DEAD -> skipped!)
        0x8006_8302,               // s_add_u32 s6, s2, 3 (DEAD -> skipped!)
        V_CMP_GT_U32_VCC_8_V0,     // v_cmp_gt_u32 vcc, 8, v0 (DEAD -> skipped!)
        S_MOV_B64_S12_EXEC,        // EXEC write (NOT skipped!)
        0xBF8A_0000,               // s_barrier (side effect -> NOT skipped!)
        S_MOV_B64_EXEC_S12,        // EXEC write (NOT skipped!)
    ];
    words.extend(global_store(0, 1, 0));
    words.push(S_ENDPGM);

    let m = emit_cs(&words, false);
    validate_vulkan_spirv("ssa_opt_dead_pure_alu_dce", &m.words);
    const OP_BITWISE_XOR: u32 = 198;
    const OP_CONTROL_BARRIER: u32 = 224;
    assert_eq!(
        count_op(&m.words, OP_BITWISE_XOR),
        0,
        "dead v_xor_b32 must be skipped by pure-ALU DCE"
    );
    let insts = instructions(&m.words);
    let u32_ty = type_32(&insts, 21);
    let u32_iadds = insts
        .iter()
        .filter(|(op, ops)| *op == OP_IADD && ops[0] == u32_ty)
        .count();
    assert_eq!(
        u32_iadds, 0,
        "dead s_add_u32 must be skipped by pure-ALU DCE"
    );
    assert_eq!(
        count_op(&m.words, OP_CONTROL_BARRIER),
        1,
        "s_barrier side effect must be preserved"
    );
    assert_eq!(
        count_op(&m.words, OP_STORE),
        1,
        "live global_store_dword must be preserved"
    );
}

#[test]
fn decorated_phi_slot_not_collapsed_by_trivial_or_cached_phi() {
    // Diamond CFG where a T# word 0 value (`s4`, decorated `NonUniform` in
    // `header.rs`) flows through a trivial `OpPhi` into `image_load`.
    // Collapsing that phi via slot aliasing would leave `OpDecorate %id
    // NonUniform` targeting an undefined ID.
    let mut words = vec![
        vop1(0x01, 0, 0x80),  // 0: v0 = 0 (addr)
        vop1(0x01, 1, 0x80),  // 1: v1 = 0 (x)
        vop1(0x01, 2, 0x80),  // 2: v2 = 0 (y)
        sop1(0x03, 4, 0x80),  // 3: s4 = 0 (T# word 0)
        sopc(0x00, 2, 0x80),  // 4: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(2),    // 5: -> 8 (else)
        sop1(0x03, 10, 0x81), // 6: then: s10 = 1 (unrelated)
        s_branch(1),          // 7: -> 9 (merge)
        sop1(0x03, 10, 0x82), // 8: else: s10 = 2 (unrelated)
        0xF000_0F00,          // 9..=10: image_load v[8:11], v[1:2], s[4:7] dmask:0xf dim:2D
        0x0001_0801,
    ];
    words.extend(global_store(0, 8, 0));
    words.push(S_ENDPGM);

    let mut prog = build(&words, false);
    // Insert a fresh trivial phi for `s4` in the merge block (block 3) and
    // point `image_load`'s `s4` read at it so `header.rs` decorates the phi's
    // pre-allocated slot ID with `NonUniform`.
    let s4_def = prog.blocks[0].insts[3].writes[0].1;
    let next_val = prog
        .inputs
        .iter()
        .map(|(_, v)| v.0)
        .chain(prog.blocks.iter().flat_map(|b| {
            b.phis.iter().map(|p| p.value.0).chain(
                b.insts
                    .iter()
                    .flat_map(|i| i.writes.iter().map(|(_, v)| v.0)),
            )
        }))
        .max()
        .unwrap_or(0)
        + 1;
    let s4_phi_val = Value(next_val);
    prog.blocks[3].phis.push(crate::ir::Phi {
        reg: Reg::S(4),
        value: s4_phi_val,
        args: vec![s4_def, s4_def],
    });
    for (reg, val) in &mut prog.blocks[3].insts[0].reads {
        if *reg == Reg::S(4) {
            *val = s4_phi_val;
        }
    }
    let module = emit_compute(&prog, &no_io(), 8, [64, 1, 1]).expect("emit decorated phi");
    validate_vulkan_spirv("ssa_opt_decorated_phi_not_collapsed", &module.words);
    // Confirm the `NonUniform`-decorated phi slot ID is actually defined by an OpPhi.
    let insts = instructions(&module.words);
    const DECORATION_NON_UNIFORM: u32 = 5300;
    let decorated: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_DECORATE && ops.len() == 2 && ops[1] == DECORATION_NON_UNIFORM
        })
        .map(|(_, ops)| ops[0])
        .collect();
    assert!(!decorated.is_empty(), "expected NonUniform-decorated ids");
    assert!(
        insts
            .iter()
            .any(|(op, ops)| *op == OP_PHI && decorated.contains(&ops[1])),
        "decorated phi slot ID must remain defined by OpPhi (not collapsed)"
    );
}

#[test]
fn wave64_partner_arm_reaching_value_not_skipped_by_dce() {
    // Wave64 diamond merging a pure-integer `s[12:13]` arm with a `Bool`
    // mask arm into `s12` (`Bool`), where `s13` is written by `s_mov_b32 s13, 0`
    // and has NO direct live read except `edge_casts_for_target`'s Wave64
    // partner-arm check (`defined.contains(&hi)`).
    let mut words = vec![
        vop1(0x01, 0, 0x80),   // 0: v0 = 0
        vop1(0x01, 1, 0x80),   // 1: v1 = 0
        sopc(0x00, 2, 0x80),   // 2: s_cmp_eq_u32 s2, 0
        s_cbranch_scc0(3),     // 3: -> 7 (else)
        sop1(0x03, 12, 0x80),  // 4: then: s12 = 0 (U32)
        sop1(0x03, 13, 0x80),  // 5: then: s13 = 0 (U32, partner arm — no direct live read!)
        s_branch(1),           // 6: -> 8 (merge)
        V_CMP_GT_U32_VCC_8_V0, // 7: else: vcc = 8 > v0 (Bool)
        sop1(0x03, 126, 12),   // 8: merge: s_mov_b32 exec_lo, s12
        vop1(0x01, 1, 0x85),   // 9: v1 = 5 (under merged exec)
    ];
    words.extend(global_store(0, 1, 0));
    words.push(S_ENDPGM);

    let mut prog = build(&words, true);
    let s12_then = prog.blocks[1].insts[0].writes[0].1;
    let vcc_lo_else = prog.blocks[2].insts[0].writes[0].1;
    let s12_phi = prog.blocks[3].insts[0].read(Reg::S(12)).unwrap();
    // Only s12 has a Bool phi (s13 is reached implicitly via `value_at_end` as
    // the Wave64 partner arm in `edge_casts_for_target`).
    prog.blocks[3].phis = vec![crate::ir::Phi {
        reg: Reg::S(12),
        value: s12_phi,
        args: vec![s12_then, vcc_lo_else],
    }];
    let module = emit_compute(&prog, &no_io(), 4, [64, 1, 1]).expect("emit wave64 partner arm");
    validate_vulkan_spirv("ssa_opt_wave64_partner_arm_dce", &module.words);
}
