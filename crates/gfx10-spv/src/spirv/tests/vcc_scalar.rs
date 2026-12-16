//! Scalar `vcc_lo`/`vcc_hi` (SW-D1): ordinary scalar (`Ty::U32`) SSA uses of `vcc_lo` and
//! `vcc_hi`, mask consumers of `Ty::U32` `vcc`, four-stage ballot/lane exclusion,
//! demo shader parity, and mandatory refusals.

use super::*;
use crate::io::Input;
use crate::spirv::{
    MeshOptions, MeshShape, MeshTopology, RootBlock, RootShape, SgprBinding, VertexOptions,
};

const OUT: u64 = 0x0001_0000_0000;
const SRC: u64 = 0x0002_0000_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = crate::ir::VCC as u32;
const VCC_HI: u32 = VCC_LO + 1;
const EXEC_LO: u32 = crate::ir::EXEC as u32;
const EXEC_HI: u32 = EXEC_LO + 1;
const SCC: u32 = 253;
const LIT: u32 = 255;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopk(op: u32, sdst: u32, imm: i16) -> u32 {
    0xB000_0000 | (op << 23) | (sdst << 16) | ((imm as u16) as u32)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
}

const fn vop3(op: u32, vdst: u32, sdst: u32, src: [u32; 3]) -> [u32; 2] {
    let w0 = 0xD400_0000 | (op << 16) | (sdst << 8) | vdst;
    let w1 = (src[2] << 18) | (src[1] << 9) | src[0];
    [w0, w1]
}

const fn global_store(addr: u32, data: u32, saddr: u32, offset: u16) -> [u32; 2] {
    [
        0xDC70_8000 | ((offset as u32) & 0x0FFF),
        ((saddr & 0x7F) << 16) | (data << 8) | addr,
    ]
}

const fn smem_load(op: u32, sdata: u32, sbase: u32, soffset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase / 2),
        (soffset << 25),
    ]
}

fn emit_stage_checked(
    program: &Program,
    io: &Io,
    push_dwords: u32,
    config: StageConfig,
) -> Result<SpirvModule, ShaderError> {
    let bindings: Vec<(u8, SgprBinding)> = (0..push_dwords)
        .map(|dword| (dword as u8, SgprBinding::Constant { field: 0, dword }))
        .collect();
    let shapes: &[RootShape] = if push_dwords == 0 {
        &[]
    } else {
        &[RootShape::Constants(push_dwords)]
    };
    let root = RootBlock::layout(shapes, false).expect("root layout");
    match config {
        StageConfig::Compute {
            local_size,
            lds_bytes,
        } => emit_compute_root(program, io, &root, &bindings, local_size, lds_bytes),
        StageConfig::Vertex => {
            emit_vertex_root(program, io, &root, &bindings, VertexOptions::default())
        }
        StageConfig::Fragment => emit_fragment_root(program, io, &root, &bindings),
        StageConfig::Mesh(shape) => {
            emit_mesh_root(program, io, &root, &bindings, shape, MeshOptions::default())
        }
    }
}

fn assert_no_wave_ops_or_lane_id(module: &SpirvModule, label: &str) {
    assert_eq!(module.required_subgroup_size, None, "{label}");
    assert!(!module.uses_subgroup_ballot, "{label}");
    let insts = instructions(&module.words);
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT),
        "{label}: unexpected OpGroupNonUniformBallot"
    );
    assert!(
        subgroup_lane_variable(&insts).is_none(),
        "{label}: unexpected SubgroupLocalInvocationId"
    );
}

#[test]
fn vcc_scalar_alu_smem_readlane_and_wide_match_isa_across_waves() {
    for wave64 in [false, true] {
        // 1. Scalar ALU + SOPK + bitset1 + readfirstlane + readlane + 64-bit shift/cselect/logic/ff1
        //    using vcc_lo / vcc_hi as ordinary Ty::U32 scalars with zero ballots / lane id.
        let mut words = vec![
            vop1(1, 1, 128),                  // v1 = 0 (offset)
            sopk(0x00, VCC_LO, 10),           // s_movk_i32 vcc_lo, 10
            sopk(0x0F, VCC_LO, 5),            // s_addk_i32 vcc_lo, 5  -> 15
            sopk(0x10, VCC_LO, 3),            // s_mulk_i32 vcc_lo, 3  -> 45
            sop1(0x1D, VCC_LO, 128 + 6),      // s_bitset1_b32 vcc_lo, 6 -> 45 | 64 = 109
            sop2(0x0E, VCC_LO, VCC_LO, 0x7F), // dummy? wait: s_and_b32 vcc_lo, vcc_lo, 0xFD? Let's use lit
        ];
        words.pop();
        words.extend([
            sop2(0x0E, VCC_LO, VCC_LO, LIT),
            0x0000_007F,                         // s_and_b32 vcc_lo, vcc_lo, 0x7F -> 109
            sop1(0x03, VCC_HI, 128 + 7),         // s_mov_b32 vcc_hi, 7
            sop2(0x00, VCC_HI, VCC_HI, 128 + 5), // s_add_u32 vcc_hi, vcc_hi, 5 -> 12
            vop1(1, 0, VCC_LO),
        ]);
        words.extend(global_store(1, 0, 0, 0));
        words.push(vop1(1, 0, VCC_HI));
        words.extend(global_store(1, 0, 0, 4));
        // 64-bit s_lshl_b64 vcc, s[2:3], 4; s_ff1_i32_b64 s8, vcc (plain 64-bit integer scan -> 6)
        words.extend([
            sop2(0x1F, VCC_LO, 2, 128 + 4), // s_lshl_b64 vcc, s[2:3], 4
            sop1(0x14, 8, VCC_LO),          // s_ff1_i32_b64 s8, vcc
            vop1(1, 0, VCC_LO),
        ]);
        words.extend(global_store(1, 0, 0, 8));
        words.push(vop1(1, 0, VCC_HI));
        words.extend(global_store(1, 0, 0, 12));
        words.push(vop1(1, 0, 8));
        words.extend(global_store(1, 0, 0, 16));
        // s_cselect_b64 vcc, s[2:3], s[4:5] and s_and_b64 vcc, s[2:3], s[4:5]
        words.extend([
            sopc(0x06, 2, 128),            // s_cmp_eq_u32 s2, 0 -> false
            sop2(0x0B, VCC_LO, 2, 4),      // s_cselect_b64 vcc, s[2:3], s[4:5] -> s[4:5]
            sop2(0x0F, VCC_LO, VCC_LO, 2), // s_and_b64 vcc, vcc, s[2:3] -> s[4:5] & s[2:3]
            vop1(1, 0, VCC_LO),
        ]);
        words.extend(global_store(1, 0, 0, 20));
        words.push(vop1(1, 0, VCC_HI));
        words.extend(global_store(1, 0, 0, 24));
        // SMEM load into vcc_lo (s_load_dword vcc_lo, s[6:7], null) from SRC + 4
        words.extend(smem_load(0x00, VCC_LO, 6, 0x7D));
        words.push(vop1(1, 0, VCC_LO));
        words.extend(global_store(1, 0, 0, 28));
        words.push(S_ENDPGM);

        let prog = build(&words, wave64);
        let module = emit_compute(&prog, &no_io(), 8, [1, 1, 1])
            .unwrap_or_else(|e| panic!("wave64={wave64}: {e:?}"));
        assert_no_wave_ops_or_lane_id(&module, &format!("vcc_scalar_alu_w64_{wave64}"));
        dump_module(&format!("vcc_scalar_alu_w64_{wave64}"), &module.words);

        let mut mem = std::collections::BTreeMap::new();
        mem.insert(SRC + 4, 0xDEAD_BEEF);
        eval_spirv(
            &module.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                0x0000_0004,
                0x0000_0001,
                0x0000_0005,
                0x0000_0003,
                (SRC + 4) as u32,
                ((SRC + 4) >> 32) as u32,
            ],
            &mut mem,
        );
        assert_eq!(mem[&(OUT + 0)], 109);
        assert_eq!(mem[&(OUT + 4)], 12);
        assert_eq!(mem[&(OUT + 8)], 0x40);
        assert_eq!(mem[&(OUT + 12)], 0x10);
        assert_eq!(mem[&(OUT + 16)], 6); // s_ff1_i32_b64 of bit 6 (0x40)
        assert_eq!(mem[&(OUT + 20)], 4); // 5 & 4
        assert_eq!(mem[&(OUT + 24)], 1); // 3 & 1
        assert_eq!(mem[&(OUT + 28)], 0xDEAD_BEEF);
    }

    // Wave32 vcc_hi s_wqm_b32 is ScalarInt (Ty::U32, zero ballots / no subgroup pinning).
    let mut wqm_hi = vec![
        vop1(1, 0, 128),             // v0 = 0
        sop1(0x09, VCC_HI, 128 + 1), // s_wqm_b32 vcc_hi, 1 -> 0xF
        vop1(1, 2, VCC_HI),          // v2 = 0xF
    ];
    wqm_hi.extend(global_store(0, 2, 0, 0));
    wqm_hi.push(S_ENDPGM);
    let pw = build(&wqm_hi, false);
    let mw = emit_compute(&pw, &no_io(), 2, [1, 1, 1]).expect("w32 vcc_hi wqm");
    assert_no_wave_ops_or_lane_id(&mw, "w32_vcc_hi_wqm");
    dump_module("vcc_scalar_wqm_hi", &mw.words);
    let mut wmem = std::collections::BTreeMap::new();
    eval_spirv(&mw.words, &[OUT as u32, (OUT >> 32) as u32], &mut wmem);
    assert_eq!(wmem[&OUT], 0xF);

    // readfirstlane/readlane writing directly into vcc_lo / vcc_hi as ordinary Ty::U32.
    let mut wave32_only = vec![
        vop1(1, 0, 128),     // v0 = 0
        vop1(1, 1, 128 + 1), // v1 = 1
        0x7ED4_0501,         // v_readfirstlane_b32 vcc_lo, v1 -> 1
        0xD760_0000 | VCC_HI,
        ((128 + 2) << 9) | (256 + 1), // v_readlane_b32 vcc_hi, v1, 2 -> 1
        sop2(0x00, 4, VCC_LO, VCC_HI), // s4 = 2
        vop1(1, 2, 4),
    ];
    wave32_only.extend(global_store(0, 2, 0, 0));
    wave32_only.push(S_ENDPGM);
    let p32 = build(&wave32_only, false);
    let m32 = emit_compute(&p32, &no_io(), 2, [4, 1, 1]).expect("w32 vcc readlane");
    assert!(
        !instructions(&m32.words)
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT),
        "readfirstlane/readlane into vcc must not ballot"
    );
    dump_module("vcc_scalar_readlane", &m32.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&m32.words, &[OUT as u32, (OUT >> 32) as u32], 4, &mut mem);
    assert_eq!(mem[&OUT], 2);
}

#[test]
fn vcc_scalar_uses_have_zero_ballots_across_all_four_stages() {
    // Same ordinary scalar ALU work in vcc_lo and vcc_hi across Compute, Vertex,
    // Fragment, and Mesh: all 4 must emit zero ballots, zero SubgroupLocalInvocationId,
    // and required_subgroup_size == None.
    let mut compute_words = vec![
        vop1(1, 1, 128),
        sop1(0x03, VCC_HI, 128 + 9),         // s_mov_b32 vcc_hi, 9
        sop2(0x00, VCC_LO, VCC_HI, 128 + 3), // s_add_u32 vcc_lo, vcc_hi, 3 -> 12
        vop1(1, 0, VCC_LO),
    ];
    compute_words.extend(global_store(1, 0, 0, 0));
    compute_words.push(S_ENDPGM);
    let cm = emit_stage_checked(
        &build(&compute_words, false),
        &no_io(),
        2,
        StageConfig::Compute {
            local_size: [1, 1, 1],
            lds_bytes: 0,
        },
    )
    .expect("compute ordinary vcc");
    assert_no_wave_ops_or_lane_id(&cm, "Compute");
    dump_module("vcc_scalar_stage_compute", &cm.words);

    let vm = emit_stage_checked(
        &build(&VS_VCC_SCALAR_WORDS, false),
        &vs_vcc_scalar_io(&build(&VS_VCC_SCALAR_WORDS, false)),
        0,
        StageConfig::Vertex,
    )
    .expect("vertex ordinary vcc");
    assert_no_wave_ops_or_lane_id(&vm, "Vertex");
    dump_module("vcc_scalar_stage_vertex", &vm.words);

    let fm = emit_stage_checked(
        &build(&FS_VCC_SCALAR_WORDS, false),
        &no_io(),
        0,
        StageConfig::Fragment,
    )
    .expect("fragment ordinary vcc");
    assert_no_wave_ops_or_lane_id(&fm, "Fragment");
    dump_module("vcc_scalar_stage_fragment", &fm.words);

    // Mesh shader writing constant triangle + reading ordinary vcc_lo/vcc_hi
    let mesh_words = [
        vop1(1, 0, 128),                     // v0 = 0
        vop1(1, 1, 242),                     // v1 = 1.0
        sop1(0x03, VCC_HI, 128 + 4),         // vcc_hi = 4
        sop2(0x00, VCC_LO, VCC_HI, 128 + 5), // vcc_lo = 9
        vop1(1, 2, VCC_LO),                  // v2 = 9
        vop1(0x06, 2, 258),                  // v2 = 9.0f
        0xBEFC_0380,                         // s_mov_b32 m0, 0
        0xBF90_0009,                         // s_sendmsg 9
        0xF800_00CF,
        0x0101_0200, // exp pos0 v0, v2, v1, v1
        0xF800_0941,
        0x0000_0000, // exp prim0 v0 done (target = 20)
        S_ENDPGM,
    ];
    let mesh_shape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let mm = emit_stage_checked(
        &build(&mesh_words, false),
        &no_io(),
        0,
        StageConfig::Mesh(mesh_shape),
    )
    .expect("mesh ordinary vcc");
    assert_no_wave_ops_or_lane_id(&mm, "Mesh");
    dump_module("vcc_scalar_stage_mesh", &mm.words);
}

#[test]
fn vcc_ssa_reuse_and_uniform_or_mixed_phi_work_as_specified() {
    // 1. SSA reuse in one shader: vcc_lo as Ty::U32 -> stored -> v_cmp -> vcc_lo as Ty::Bool ->
    //    v_cndmask -> overwritten again as Ty::U32 -> stored!
    let mut reuse = vec![
        vop1(1, 1, 128),             // v1 = 0
        sop1(0x03, VCC_LO, 128 + 7), // vcc_lo = 7 (U32 SSA 1)
        vop1(1, 2, VCC_LO),          // v2 = 7
    ];
    reuse.extend(global_store(1, 2, 0, 0));
    reuse.extend([
        vop1(1, 3, 128 + 2),       // v3 = 2
        vopc(0xC1, 256, 3),        // v_cmp_lt_u32 vcc, v0, v3 (Bool SSA 2)
        vop1(1, 4, 128 + 10),      // v4 = 10
        vop1(1, 5, 128 + 20),      // v5 = 20
        vop2(0x01, 6, 256 + 4, 5), // v_cndmask_b32 v6, v4, v5, vcc -> 20 if lane < 2 else 10
        vop2(0x1A, 7, 128 + 2, 0), // v_lshlrev_b32 v7, 2, v0 (v7 = lane*4)
    ]);
    reuse.extend(global_store(7, 6, 0, 16));
    reuse.extend([
        sop2(0x00, VCC_LO, 2, 128 + 9), // vcc_lo = s2 + 9 (U32 SSA 3)
        vop1(1, 2, VCC_LO),
    ]);
    reuse.extend(global_store(1, 2, 0, 4));
    reuse.push(S_ENDPGM);

    let rp = build(&reuse, false);
    let rm = emit_compute(&rp, &thread_id_io(&rp), 3, [4, 1, 1]).expect("ssa reuse");
    assert_no_wave_ops_or_lane_id(&rm, "vcc_ssa_reuse");
    dump_module("vcc_scalar_ssa_reuse", &rm.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &rm.words,
        &[OUT as u32, (OUT >> 32) as u32, 33],
        4,
        &mut mem,
    );
    assert_eq!(mem[&(OUT + 0)], 7);
    assert_eq!(mem[&(OUT + 4)], 42);
    for lane in 0..4u64 {
        let want = if lane < 2 { 20 } else { 10 };
        assert_eq!(mem[&(OUT + 16 + lane * 4)], want, "lane {lane}");
    }

    // 2. Uniform Ty::U32 vcc_lo Phi across an if/else diamond -> zero ballots.
    let mut phi_ok = vec![
        vop1(1, 1, 128),              // 0: v1 = 0
        sopc(0x06, 2, 128),           // 4: s_cmp_eq_u32 s2, 0
        0xBF84_0002,                  // 8: s_cbranch_scc0 +2 -> B2 (20)
        sop1(0x03, VCC_LO, 128 + 11), // 12: B1: vcc_lo = 11
        0xBF82_0001,                  // 16: s_branch +1 -> B3 (24)
        sop1(0x03, VCC_LO, 128 + 22), // 20: B2: vcc_lo = 22
        vop1(1, 0, VCC_LO),           // 24: B3: v0 = phi(vcc_lo)
    ];
    phi_ok.extend(global_store(1, 0, 0, 0));
    phi_ok.push(S_ENDPGM);
    let pm = emit_compute(&build(&phi_ok, false), &no_io(), 3, [1, 1, 1]).expect("uniform vcc phi");
    assert_no_wave_ops_or_lane_id(&pm, "uniform_vcc_phi");
    dump_module("vcc_scalar_uniform_phi", &pm.words);
    for s2_val in [0u32, 1u32] {
        let mut pmem = std::collections::BTreeMap::new();
        eval_spirv(
            &pm.words,
            &[OUT as u32, (OUT >> 32) as u32, s2_val],
            &mut pmem,
        );
        assert_eq!(pmem[&OUT], if s2_val == 0 { 11 } else { 22 });
    }

    // 3. Mixed Phi (Ty::Bool from v_cmp in one arm, Ty::U32 in the other) now
    //    lowers cleanly by promoting the U32 arm to per-lane mask bits.
    let mut mixed_phi = vec![
        sopc(0x06, 2, 128),          // s_cmp_eq_u32 s2, 0
        0xBF84_0002,                 // s_cbranch_scc0 -> B2
        vopc(0xC2, 128, 0),          // B1: v_cmp_eq_u32 vcc, 0, v0 (Bool: lane 0 true)
        0xBF82_0001,                 // s_branch -> merge
        sop1(0x03, VCC_LO, 128 + 5), // B2: s_mov_b32 vcc_lo, 5 (U32: lanes 0,2 true)
        vop1(1, 2, 128 + 10),        // merge: v2 = 10
        vop1(1, 4, 128 + 20),        // v4 = 20
        vop2(0x01, 3, 256 + 2, 4),   // v_cndmask_b32 v3, v2, v4, vcc
        vop2(0x1A, 5, 128 + 2, 0),   // v5 = lane * 4
    ];
    mixed_phi.extend(global_store(5, 3, 0, 0));
    mixed_phi.push(S_ENDPGM);
    let mp = build(&mixed_phi, false);
    let mm = emit_compute(&mp, &thread_id_io(&mp), 3, [4, 1, 1]).expect("mixed VCC phi emits");
    for s2_val in [0u32, 1u32] {
        let mut mmem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &mm.words,
            &[OUT as u32, (OUT >> 32) as u32, s2_val],
            4,
            &mut mmem,
        );
        for lane in 0..4u64 {
            let cond = if s2_val == 0 {
                lane == 0
            } else {
                ((5u32 >> lane) & 1) != 0
            };
            let want = if cond { 20 } else { 10 };
            assert_eq!(mmem[&(OUT + lane * 4)], want, "s2={s2_val} lane={lane}");
        }
    }
}

#[test]
fn ty_u32_vcc_feeds_all_wave_mask_consumers_and_matches_isa() {
    // 1. s_load_dwordx2 vcc -> v_cndmask_b32 (wave32 and wave64), s_cbranch_vccnz,
    //    v_add_co_ci_u32, s_and_saveexec_b32 / b64, s_andn2_wrexec_b64, s_mov_b64 exec, vcc.
    for wave64 in [false, true] {
        let lanes = if wave64 { 64usize } else { 32usize };
        let mut cnd = vec![
            vop2(0x1A, 0, 128 + 2, 0),           // v0 = lane * 4
            smem_load(0x01, VCC_LO, 2, 0x7D)[0], // s_load_dwordx2 vcc, s[2:3], null
            smem_load(0x01, VCC_LO, 2, 0x7D)[1],
            vop1(1, 1, 128 + 10),      // v1 = 10
            vop1(1, 2, 128 + 20),      // v2 = 20
            vop2(0x01, 3, 256 + 1, 2), // v_cndmask_b32 v3, v1, v2, vcc
        ];
        cnd.extend(global_store(0, 3, 0, 0));
        cnd.push(S_ENDPGM);
        let cp = build(&cnd, wave64);
        let cm = emit_compute(&cp, &thread_id_io(&cp), 4, [lanes as u32, 1, 1])
            .unwrap_or_else(|e| panic!("cndmask w64={wave64}: {e:?}"));
        assert_eq!(cm.required_subgroup_size, Some(lanes as u32));
        dump_module(&format!("vcc_scalar_smem_cndmask_w64_{wave64}"), &cm.words);
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(SRC, 0x0000_0005); // lanes 0, 2
        mem.insert(SRC + 4, if wave64 { 0x0000_0002 } else { 0 }); // lane 33 in wave64
        eval_spirv_wave(
            &cm.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                SRC as u32,
                (SRC >> 32) as u32,
            ],
            lanes,
            &mut mem,
        );
        for l in 0..lanes {
            let bit = if l < 32 {
                (0x5u32 >> l) & 1 != 0
            } else {
                (0x2u32 >> (l - 32)) & 1 != 0
            };
            assert_eq!(mem[&(OUT + (l as u64) * 4)], if bit { 20 } else { 10 });
        }
    }

    // 2. s_load_dword vcc_lo -> s_cbranch_vccnz + v_add_co_ci_u32 + s_and_saveexec_b32 (wave32)
    let mut chain = vec![
        vop2(0x1A, 0, 128 + 2, 0),           // v0 = lane * 4
        smem_load(0x00, VCC_LO, 2, 0x7D)[0], // 4: s_load_dword vcc_lo, s[2:3], null (bitmask 0x3)
        smem_load(0x00, VCC_LO, 2, 0x7D)[1],
        vop1(1, 1, 128 + 50),                     // 12: v1 = 50
        vop1(1, 2, 128 + 7),                      // 16: v2 = 7
        vop3(0x128, 3, 6, [257, 258, VCC_LO])[0], // 20: v_add_co_ci_u32 v3, s6, v1, v2, vcc
        vop3(0x128, 3, 6, [257, 258, VCC_LO])[1], // v3 = 57 + carry(vcc_lo bit)
        0xBF87_0001,                              // 28: s_cbranch_vccnz +1 -> 36
        vop1(1, 3, 128 + 55),                     // 32: not taken: v3 = 55
        sop1(0x03, 4, EXEC_LO),                   // 36: save exec
        sop1(0x3C, 5, VCC_LO),                    // s_and_saveexec_b32 s5, vcc_lo
        vop2(0x25, 3, 128 + 10, 3),               // v_add_nc_u32 v3, 10, v3 (only active lanes 0,1)
        sop1(0x03, EXEC_LO, 4),                   // restore exec
    ];
    chain.extend(global_store(0, 3, 0, 0));
    chain.push(S_ENDPGM);
    let chp = build(&chain, false);
    let chm = emit_compute(&chp, &thread_id_io(&chp), 4, [32, 1, 1]).expect("smem vcc chain");
    assert_eq!(chm.required_subgroup_size, Some(32));
    dump_module("vcc_scalar_smem_branch_carry_saveexec", &chm.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(SRC, 0x0000_0003);
    eval_spirv_wave(
        &chm.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            SRC as u32,
            (SRC >> 32) as u32,
        ],
        32,
        &mut mem,
    );
    for l in 0..32u64 {
        let want = if l < 2 { 58 + 10 } else { 57 };
        assert_eq!(mem[&(OUT + l * 4)], want, "lane {l}");
    }

    // 3. s_load_dwordx2 vcc -> s_mov_b64 exec, vcc + s_andn2_wrexec_b64 (wave64)
    let mut wrexec = vec![
        vop2(0x1A, 0, 128 + 2, 0),           // v0 = lane * 4
        vop1(1, 1, 128),                     // v1 = 0
        smem_load(0x01, VCC_LO, 2, 0x7D)[0], // s_load_dwordx2 vcc, s[2:3], null
        smem_load(0x01, VCC_LO, 2, 0x7D)[1],
        sop1(0x04, 4, EXEC_LO),      // s4:5 = full exec
        sop1(0x04, EXEC_LO, VCC_LO), // exec = vcc (lanes 0, 32)
        vop1(1, 1, 128 + 5),         // v1 = 5 for vcc lanes
        sop1(0x3A, 6, 4),            // s_andn2_wrexec_b64 s[6:7], s[4:5] -> saved & ~exec -> rest!
        vop1(1, 1, 128 + 9),         // v1 = 9 for rest lanes
        sop1(0x04, EXEC_LO, 4),      // restore exec
    ];
    wrexec.extend(global_store(0, 1, 0, 0));
    wrexec.push(S_ENDPGM);
    let wp = build(&wrexec, true);
    let wm = emit_compute(&wp, &thread_id_io(&wp), 4, [64, 1, 1]).expect("smem vcc mov+wrexec");
    assert_eq!(wm.required_subgroup_size, Some(64));
    dump_module("vcc_scalar_smem_exec_wrexec_w64", &wm.words);
    let mut wmem = std::collections::BTreeMap::new();
    wmem.insert(SRC, 0x1);
    wmem.insert(SRC + 4, 0x1);
    eval_spirv_wave(
        &wm.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            SRC as u32,
            (SRC >> 32) as u32,
        ],
        64,
        &mut wmem,
    );
    for l in 0..64u64 {
        let want = if l == 0 || l == 32 { 5 } else { 9 };
        assert_eq!(wmem[&(OUT + l * 4)], want, "w64 lane {l}");
    }
}

fn expect_refusal(label: &str, words: &[u32], wave64: bool, push: u32, want: &'static str) {
    let prog = build(words, wave64);
    match emit_compute(&prog, &no_io(), push, [1, 1, 1]) {
        Err(ShaderError::Unsupported { what, .. }) => assert_eq!(what, want, "{label}"),
        other => panic!("{label}: expected Unsupported({want:?}), got {other:?}"),
    }
}

#[test]
fn all_mandatory_vcc_scalar_refusals_remain_enforced() {
    // 1. Wave64 partial s_mov_b32 vcc_lo, 1 feeding wave mask consumers -> "raw mask write".
    for (label, consumer) in [
        ("v_cndmask_b32", vec![vop2(0x01, 2, 256 + 0, 1)]),
        ("s_cbranch_vccnz", vec![0xBF87_0001, vop1(1, 2, 128)]),
        (
            "v_add_co_ci_u32",
            vop3(0x128, 2, 4, [256, 257, VCC_LO]).to_vec(),
        ),
        ("s_mov_b64 exec, vcc", vec![sop1(0x04, EXEC_LO, VCC_LO)]),
        ("s_and_saveexec_b64", vec![sop1(0x24, 4, VCC_LO)]),
    ] {
        let mut w = vec![vop1(1, 0, 128), vop1(1, 1, 129), sop1(0x03, VCC_LO, 129)];
        w.extend(consumer);
        w.push(S_ENDPGM);
        expect_refusal(label, &w, true, 0, "raw mask write");
    }

    // 2. Wave64 mixed (Bool, U32) vcc pair -> "raw mask write".
    let mixed_w64_cnd = vec![
        vop1(1, 0, 128),
        vopc(0xC2, 128, 0),        // vcc_lo/vcc_hi = Bool
        sop1(0x03, VCC_HI, 128),   // overwrite vcc_hi with U32 0 -> mixed!
        vop2(0x01, 1, 256 + 0, 0), // v_cndmask_b32 v1, v0, v0, vcc
        S_ENDPGM,
    ];
    expect_refusal("mixed_w64_cnd", &mixed_w64_cnd, true, 0, "raw mask write");
    let mixed_w64_br = vec![
        vop1(1, 0, 128),
        vopc(0xC2, 128, 0),      // vcc_lo/vcc_hi = Bool
        sop1(0x03, VCC_HI, 128), // overwrite vcc_hi with U32 0 -> mixed!
        0xBF87_0001,             // s_cbranch_vccnz +1
        vop1(1, 1, 128),
        S_ENDPGM,
    ];
    expect_refusal("mixed_w64_br", &mixed_w64_br, true, 0, "raw mask write");

    // 3. scc / vccz / execz into 64-bit / vcc mask ops -> "raw mask write" (b32 vccz/execz -> "mask flag operand").
    expect_refusal(
        "b32 flag scc",
        &[sopc(0x06, 2, 128), sop1(0x03, VCC_LO, SCC), S_ENDPGM],
        false,
        3,
        "raw mask write",
    );
    for flag in [SCC, 251, 252] {
        if flag != SCC {
            expect_refusal(
                &format!("b32 flag {flag}"),
                &[sopc(0x06, 2, 128), sop1(0x03, VCC_LO, flag), S_ENDPGM],
                false,
                3,
                "mask flag operand",
            );
        }
        expect_refusal(
            &format!("b64 flag {flag}"),
            &[sopc(0x06, 2, 128), sop1(0x04, VCC_LO, flag), S_ENDPGM],
            false,
            3,
            "raw mask write",
        );
    }

    // 4. Cross-half vcc_lo <-> vcc_hi -> "raw mask write".
    expect_refusal(
        "cross hi->lo",
        &[
            sop1(0x03, VCC_HI, 128),
            sop1(0x03, VCC_LO, VCC_HI),
            S_ENDPGM,
        ],
        false,
        0,
        "raw mask write",
    );
    expect_refusal(
        "cross lo->hi",
        &[
            sop1(0x03, VCC_LO, 128),
            sop1(0x03, VCC_HI, VCC_LO),
            S_ENDPGM,
        ],
        false,
        0,
        "raw mask write",
    );

    // 5. Wave64 split-half EXEC_LO mov emits cleanly in Compute (#528), while Fragment
    //    and non-mask / wave32 EXEC_HI writes stay "write to exec".
    emit_compute(
        &build(&[sop1(0x03, EXEC_LO, 129), S_ENDPGM], true),
        &Io::default(),
        0,
        [64, 1, 1],
    )
    .expect("wave64 compute s_mov_b32 exec_lo");
    let root0 = RootBlock::layout(&[], false).unwrap();
    let frag_exec_lo_err = emit_fragment_root(
        &build(&[sop1(0x03, EXEC_LO, 129), S_ENDPGM], true),
        &Io::default(),
        &root0,
        &[],
    )
    .expect_err("wave64 fragment s_mov_b32 exec_lo must refuse");
    assert!(
        matches!(
            frag_exec_lo_err,
            ShaderError::Unsupported {
                what: "write to exec",
                ..
            }
        ),
        "got {frag_exec_lo_err:?}"
    );
    expect_refusal(
        "exec_lo add",
        &[sop2(0x00, EXEC_LO, 129, 129), S_ENDPGM],
        false,
        0,
        "write to exec",
    );
    expect_refusal(
        "exec_hi mov",
        &[sop1(0x03, EXEC_HI, 128), S_ENDPGM],
        false,
        0,
        "write to exec",
    );
}

// ============================================================================
// Mirrors of gantry-host `waveops` V9..V10 and `gfxstage --int-mask`
// `#486` Fragment/Vertex cases (word-for-word per AGENTS.md).
// ============================================================================

/// Mirror of `waveops.rs` V9 (`vcc scalar alu`, `wave_state: false`).
const WAVEOPS_V9_VCC_SCALAR_WORDS: [u32; 9] = [
    sop1(0x03, VCC_HI, 128 + 10),        // s_mov_b32 vcc_hi, 10
    sop2(0x00, VCC_HI, VCC_HI, 128 + 5), // s_add_u32 vcc_hi, vcc_hi, 5 -> 15
    sop1(0x03, VCC_LO, 128 + 20),        // s_mov_b32 vcc_lo, 20
    sop2(0x00, 4, VCC_LO, VCC_HI),       // s_add_u32 s4, vcc_lo, vcc_hi -> 35
    0x3400_0082,                         // v_lshlrev_b32 v0, 2, v0
    vop2(0x25, 1, 4, 0),                 // v_add_nc_u32 v1, s4, v0 -> 35 + lane*4
    0xDC70_8000,
    0x0000_0100, // global_store_dword v0, v1, s[0:1]
    S_ENDPGM,
];

/// Mirror of `waveops.rs` V10 (`vcc u32 mask cndmask`, `wave_state: true`).
const WAVEOPS_V10_VCC_CNDMASK_WORDS: [u32; 9] = [
    0x3400_0082,                 // v_lshlrev_b32 v0, 2, v0
    sop1(0x03, VCC_LO, 128 + 5), // s_mov_b32 vcc_lo, 5 (lanes 0, 2)
    sop1(0x03, VCC_HI, 128),     // s_mov_b32 vcc_hi, 0 (wave64-clean high half)
    vop1(1, 1, 128 + 10),        // v1 = 10
    vop1(1, 2, 128 + 20),        // v2 = 20
    0x0206_0501,                 // v_cndmask_b32 v3, v1, v2, vcc
    0xDC70_8000,
    0x0000_0300, // global_store_dword v0, v3, s[0:1]
    S_ENDPGM,
];

#[test]
fn waveops_v9_and_v10_match_interpreter_in_both_waves() {
    for wave64 in [false, true] {
        let p9 = build(&WAVEOPS_V9_VCC_SCALAR_WORDS, wave64);
        let m9 = emit_compute(&p9, &thread_id_io(&p9), 2, [4, 1, 1]).expect("waveops v9");
        assert_no_wave_ops_or_lane_id(&m9, &format!("waveops_v9_w64_{wave64}"));
        dump_module(&format!("vcc_scalar_waveops_v9_w64_{wave64}"), &m9.words);
        let mut mem9 = std::collections::BTreeMap::new();
        eval_spirv_wave(&m9.words, &[OUT as u32, (OUT >> 32) as u32], 4, &mut mem9);
        let got9: Vec<u32> = (0..4u64).map(|l| mem9[&(OUT + l * 4)]).collect();
        assert_eq!(got9, [35, 39, 43, 47]);

        let p10 = build(&WAVEOPS_V10_VCC_CNDMASK_WORDS, wave64);
        let m10 = emit_compute(&p10, &thread_id_io(&p10), 2, [4, 1, 1]).expect("waveops v10");
        assert_eq!(
            m10.required_subgroup_size,
            Some(if wave64 { 64 } else { 32 })
        );
        dump_module(&format!("vcc_scalar_waveops_v10_w64_{wave64}"), &m10.words);
        let mut mem10 = std::collections::BTreeMap::new();
        eval_spirv_wave(&m10.words, &[OUT as u32, (OUT >> 32) as u32], 4, &mut mem10);
        let got10: Vec<u32> = (0..4u64).map(|l| mem10[&(OUT + l * 4)]).collect();
        assert_eq!(got10, [20, 10, 20, 10]);
    }
}

/// Mirror of `gfxstage/intmask.rs::FS_VCC_SCALAR_WORDS` (word-for-word).
#[rustfmt::skip]
const FS_VCC_SCALAR_WORDS: [u32; 13] = [
    sop1(0x03, VCC_HI, 128 + 3),          // s_mov_b32 vcc_hi, 3
    sop1(0x03, VCC_LO, 128 + 5),          // s_mov_b32 vcc_lo, 5
    sop2(0x00, VCC_HI, VCC_HI, VCC_LO),   // s_add_u32 vcc_hi, vcc_hi, vcc_lo -> 8
    sop2(0x00, VCC_LO, VCC_LO, 128 + 12), // s_add_u32 vcc_lo, vcc_lo, 12 -> 17
    vop1(1, 0, VCC_HI),                   // v0 = 8
    vop1(1, 1, VCC_LO),                   // v1 = 17
    vop1(0x06, 0, 256),                   // v0 = 8.0
    vop1(0x06, 1, 257),                   // v1 = 17.0
    vop1(1, 2, 242),                      // v2 = 1.0
    vop1(1, 3, 242),                      // v3 = 1.0
    0xF800_180F, 0x0302_0100,             // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

/// Mirror of `gfxstage/intmask.rs::VS_VCC_SCALAR_WORDS` (word-for-word).
#[rustfmt::skip]
const VS_VCC_SCALAR_WORDS: [u32; 11] = [
    vop1(1, 2, 128),                      // v2 = 0.0
    vop1(1, 3, 242),                      // v3 = 1.0
    sop1(0x03, VCC_HI, 128 + 9),          // s_mov_b32 vcc_hi, 9
    sop2(0x00, VCC_LO, VCC_HI, 128 + 3),  // s_add_u32 vcc_lo, vcc_hi, 3 -> 12
    vop1(1, 4, VCC_LO),                   // v4 = 12
    vop1(0x06, 4, 260),                   // v4 = 12.0
    0xF800_08CF, 0x0302_0100,             // exp pos0 v0, v1, v2, v3 done
    0xF800_020F, 0x0202_0204,             // exp param0 v4, v2, v2, v2
    S_ENDPGM,
];

/// Mirror of `gfxstage/intmask.rs::FS_VCC_MASK_WORDS` (word-for-word).
#[rustfmt::skip]
const FS_VCC_MASK_WORDS: [u32; 14] = [
    sop1(0x03, VCC_LO, 0),                // s_mov_b32 vcc_lo, s0 (Ty::U32 root constant)
    0xD765_0000, (128 << 9) | EXEC_LO,    // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    vop1(1, 2, 128 + 10),                 // v2 = 10
    vop1(1, 3, 128 + 20),                 // v3 = 20
    0xD501_0001, (VCC_LO << 18) | (259 << 9) | 258, // v_cndmask_b32 v1, v2, v3, vcc
    vop1(0x06, 0, 256),                   // v0 = f32(lane)
    vop1(0x06, 1, 257),                   // v1 = f32(v1)
    vop1(1, 2, 242),                      // v2 = 1.0
    vop1(1, 3, 242),                      // v3 = 1.0
    0xF800_180F, 0x0302_0100,             // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

fn vs_vcc_scalar_io(program: &Program) -> Io {
    let input_v = |r: u8| {
        program
            .inputs
            .iter()
            .find(|&&(reg, _)| reg == Reg::V(r))
            .map(|&(_, v)| v)
            .expect("vgpr input")
    };
    Io {
        inputs: vec![
            (input_v(0), Input::Attribute { row: 0, channel: 0 }),
            (input_v(1), Input::Attribute { row: 0, channel: 1 }),
        ],
        ..Default::default()
    }
}

#[test]
fn gfxstage_vcc_demo_shaders_match_interpreter() {
    let fm = emit_stage_checked(
        &build(&FS_VCC_SCALAR_WORDS, false),
        &no_io(),
        0,
        StageConfig::Fragment,
    )
    .expect("FS_VCC_SCALAR_WORDS");
    assert_no_wave_ops_or_lane_id(&fm, "fs_vcc_scalar");
    dump_module("vcc_scalar_demo_fs_scalar", &fm.words);
    let mut fmem = std::collections::BTreeMap::new();
    let fout = eval_spirv_stage(&fm.words, &[], &mut fmem, &[]);
    let fg: Vec<f32> = fout[&(30, 0)].iter().map(|&b| f32::from_bits(b)).collect();
    assert_eq!(fg, [8.0, 17.0, 1.0, 1.0]);

    let vp = build(&VS_VCC_SCALAR_WORDS, false);
    let vm = emit_stage_checked(&vp, &vs_vcc_scalar_io(&vp), 0, StageConfig::Vertex)
        .expect("VS_VCC_SCALAR_WORDS");
    assert_no_wave_ops_or_lane_id(&vm, "vs_vcc_scalar");
    dump_module("vcc_scalar_demo_vs_scalar", &vm.words);
    let mut vmem = std::collections::BTreeMap::new();
    let vout = eval_spirv_stage(
        &vm.words,
        &[],
        &mut vmem,
        &[(30, 0, [0.5f32.to_bits(), (-0.25f32).to_bits(), 0, 0])],
    );
    assert_eq!(
        f32::from_bits(vout[&(30, 0)][0]),
        12.0,
        "param0.x from vcc_lo = vcc_hi + 3"
    );

    let fmask = emit_stage_checked(
        &build(&FS_VCC_MASK_WORDS, false),
        &no_io(),
        2,
        StageConfig::Fragment,
    )
    .expect("FS_VCC_MASK_WORDS");
    assert_eq!(fmask.required_subgroup_size, Some(32));
    dump_module("vcc_scalar_demo_fs_mask", &fmask.words);
    for (mask_val, want) in [(0x1u32, 20.0f32), (0x2u32, 10.0f32)] {
        let mut mmem = std::collections::BTreeMap::new();
        let mout = eval_spirv_stage(&fmask.words, &[mask_val, 0], &mut mmem, &[]);
        assert_eq!(
            f32::from_bits(mout[&(30, 0)][1]),
            want,
            "mask={mask_val:#x}"
        );
    }
    let mut mmem_w = std::collections::BTreeMap::new();
    let mout_w = eval_spirv_stage_wave(&fmask.words, &[0x8000_0000, 0], 32, &mut mmem_w, &[]);
    assert_eq!(f32::from_bits(mout_w[&(30, 0)][1]), 20.0, "lane 31 set");
}
