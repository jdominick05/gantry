//! Stage-neutral `StageEmit` plumbing, `StageRoot` compatibility, and
//! compute-only instruction/input guards on non-compute stages.

use super::*;
use std::collections::BTreeMap;

fn stage_refusal(
    program: &Program,
    io: &Io,
    root_mode: RootMode<'_>,
    config: StageConfig,
) -> &'static str {
    match emit_stage(program, io, root_mode, config) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected Unsupported refusal, got {other:?}"),
        Ok(_) => panic!("expected refusal, got module"),
    }
}

fn entry_point<'a>(insts: &'a [(u32, &'a [u32])]) -> (u32, &'a [u32]) {
    let operands = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, operands)| *operands)
        .expect("OpEntryPoint");
    (operands[0], operands)
}

fn execution_modes(insts: &[(u32, &[u32])]) -> Vec<u32> {
    insts
        .iter()
        .filter(|(op, _)| *op == OP_EXECUTION_MODE)
        .map(|(_, operands)| operands[1])
        .collect()
}

fn builtin_decorations(insts: &[(u32, &[u32])]) -> Vec<u32> {
    const DECORATION_BUILTIN: u32 = 11;
    insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands[1] == DECORATION_BUILTIN)
        .map(|(_, operands)| operands[2])
        .collect()
}

fn has_workgroup_storage(insts: &[(u32, &[u32])]) -> bool {
    insts
        .iter()
        .any(|(op, operands)| *op == OP_VARIABLE && operands[2] == STORAGE_WORKGROUP)
}

#[test]
fn stage_emit_vertex_and_fragment_lower_root_alu_memory_and_cfg() {
    // Program using StageRoot (Constants(1) + Descriptor), SMEM scalar load,
    // global load, ALU, EXEC-predicated conditional store, and global store:
    //   s_load_dwordx2 s[4:5], s[0:1], 0
    //   v_mov_b32 v0, 0
    //   global_load_dword v1, v0, s[4:5]
    //   v_add_nc_u32 v2, v1, s2
    //   v_cmp_gt_u32 vcc, v2, 10
    //   s_cbranch_vccz -> store_only (skip +100)
    //   v_add_nc_u32 v2, v2, 100
    //   store_only:
    //   global_store_dword v0, v2, s[4:5]
    //   s_endpgm
    //
    // Wait: let's keep a simple CFG diamond with s_cmp_gt_u32 + s_cbranch_scc0:
    //   0: s_mov_b32 s4, 0
    //   4: s_cmp_gt_u32 s2, 5
    //   8: s_cbranch_scc0 -> 20 (skip 2-dword s_mov_b32 s4, 100)
    //  12: s_mov_b32 s4, 100
    //  20: v_mov_b32 v0, 0
    //  24: s_add_u32 s4, s2, s4
    //  28: v_mov_b32 v1, s4
    //  32: global_store_dword v0, v1, s[0:1]
    //  40: s_endpgm
    let words = [
        0xBE84_0380u32, // 0:  s_mov_b32 s4, 0
        0xBF02_8502,    // 4:  s_cmp_gt_u32 s2, 5
        0xBF84_0002,    // 8:  s_cbranch_scc0 -> 20
        0xBE84_03FF,    // 12: s_mov_b32 s4, 100
        0x0000_0064,    //     literal 100
        0x7E00_0280,    // 20: v_mov_b32 v0, 0
        0x8004_0402,    // 24: s_add_u32 s4, s2, s4
        0x7E02_0204,    // 28: v_mov_b32 v1, s4
        0xDC70_8000,    // 32: global_store_dword v0, v1, s[0:1]
        0x0000_0100,    //
        0xBF81_0000,    // 40: s_endpgm
    ];
    let program = build(&words, false);
    assert_eq!(program.blocks.len(), 3);

    let root = RootBlock::layout(&[RootShape::Table(1), RootShape::Constants(1)], false)
        .expect("root layout");
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (2u8, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    let stage_root = StageRoot {
        block: &root,
        bindings: &bindings,
    };
    let compat_root = ComputeRoot {
        block: &root,
        bindings: &bindings,
    };
    assert_eq!(stage_root, compat_root);

    for (config, expected_model, expected_modes, name) in [
        (StageConfig::Vertex, 0u32, &[][..], "stage_core_vertex"),
        (
            StageConfig::Fragment,
            4u32,
            &[EXECUTION_MODE_ORIGIN_UPPER_LEFT][..],
            "stage_core_fragment",
        ),
    ] {
        let module = emit_stage(&program, &no_io(), RootMode::Root(stage_root), config)
            .expect("emit non-compute stage");
        dump_module(name, &module.words);

        let insts = instructions(&module.words);
        let (model, _) = entry_point(&insts);
        assert_eq!(model, expected_model, "{name}: execution model");
        assert_eq!(execution_modes(&insts), expected_modes, "{name}: modes");

        let builtins = builtin_decorations(&insts);
        assert!(
            !builtins.contains(&27) && !builtins.contains(&26),
            "{name}: must not declare LocalInvocationId or WorkgroupId: {builtins:?}"
        );
        assert!(
            !has_workgroup_storage(&insts),
            "{name}: must not declare Workgroup variable"
        );
        assert_eq!(module.lds_array_bytes, 0, "{name}: lds_array_bytes");

        // Verify value semantics through the SPIR-V interpreter:
        // push layout: uvec2 table at dwords 0..1 (addr 0x2000), u32 const at dword 2.
        let mut mem_low = BTreeMap::new();
        eval_spirv(&module.words, &[0x2000, 0, 3], &mut mem_low);
        assert_eq!(mem_low.get(&0x2000).copied(), Some(3), "{name}: 3 <= 5");

        let mut mem_high = BTreeMap::new();
        eval_spirv(&module.words, &[0x2000, 0, 10], &mut mem_high);
        assert_eq!(
            mem_high.get(&0x2000).copied(),
            Some(110),
            "{name}: 10 > 5 -> 10 + 100"
        );
    }
}

#[test]
fn stage_emit_non_compute_allows_exec_and_subgroup_lane_id() {
    // v_mov_b32 v0, 0
    // v_cmp_eq_u32 vcc, 0, v0
    // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0
    // global_store_dword v0, v1, s[0:1]
    // s_endpgm
    let words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0
        0xD765_0001,    // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0
        0x0001_006A,    //
        0xDC70_8000,    // global_store_dword v0, v1, s[0:1]
        0x0000_0100,    //
        0xBF81_0000,    // s_endpgm
    ];
    let program = build(&words, false);
    for (config, name) in [
        (StageConfig::Vertex, "stage_wave_vertex"),
        (StageConfig::Fragment, "stage_wave_fragment"),
    ] {
        let module = emit_stage(&program, &no_io(), RootMode::Legacy(2), config)
            .expect("subgroup lane id in non-compute stage");
        dump_module(name, &module.words);
        assert_eq!(module.required_subgroup_size, Some(32));
        let insts = instructions(&module.words);
        let builtins = builtin_decorations(&insts);
        assert!(
            builtins.contains(&BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID),
            "{name}: declares SubgroupLocalInvocationId"
        );
        assert!(
            !builtins.contains(&27) && !builtins.contains(&26),
            "{name}: no compute built-ins"
        );
    }
}

#[test]
fn non_compute_stages_refuse_lds_barrier_and_compute_inputs() {
    // ds_read_b32 v1, v0 ; s_endpgm
    let ds_read = build(&[0xD8D8_0000u32, 0x0100_0000, 0xBF81_0000], false);
    // ds_write_b32 v0, v1 ; s_endpgm
    let ds_write = build(&[0xD834_0000u32, 0x0000_0100, 0xBF81_0000], false);
    // ds_add_u32 v0, v1 ; s_endpgm
    let ds_add = build(&[0xD800_0000u32, 0x0000_0100, 0xBF81_0000], false);
    // ds_write_addtid_b32 v1 ; s_endpgm
    let ds_addtid = build(&[0xDAC0_0000u32, 0x0100_0000, 0xBF81_0000], false);
    // ds_inc_u32 v0, v1 ; s_endpgm
    let ds_inc = build(&[0xD80C_0000u32, 0x0000_0100, 0xBF81_0000], false);
    // ds_nop ; s_endpgm
    let ds_nop = build(&[0xD850_0000u32, 0x0000_0000, 0xBF81_0000], false);
    // ds_read_b64 v[2:3], v0 ; s_endpgm
    let ds_read64 = build(&[0xD9D8_0000u32, 0x0200_0000, 0xBF81_0000], false);
    // s_barrier ; s_endpgm
    let barrier = build(&[0xBF8A_0000u32, 0xBF81_0000], false);

    assert_eq!(ds_nop.blocks[0].insts[0].name(), "ds_nop");
    assert_eq!(ds_inc.blocks[0].insts[0].name(), "ds_inc_u32");
    assert_eq!(ds_addtid.blocks[0].insts[0].name(), "ds_write_addtid_b32");
    assert_eq!(ds_read64.blocks[0].insts[0].name(), "ds_read_b64");
    assert_eq!(barrier.blocks[0].insts[0].name(), "s_barrier");

    for config in [StageConfig::Vertex, StageConfig::Fragment] {
        for (prog, label) in [
            (&ds_read, "ds_read_b32"),
            (&ds_write, "ds_write_b32"),
            (&ds_add, "ds_add_u32"),
            (&ds_addtid, "ds_write_addtid_b32"),
            (&ds_inc, "ds_inc_u32"),
            (&ds_nop, "ds_nop"),
            (&ds_read64, "ds_read_b64"),
        ] {
            assert_eq!(
                stage_refusal(prog, &no_io(), RootMode::Legacy(0), config),
                "lds in non-compute stage",
                "{label}"
            );
        }
        assert_eq!(
            stage_refusal(&barrier, &no_io(), RootMode::Legacy(0), config),
            "barrier in non-compute stage"
        );

        let trivial = build(&[0xBF81_0000u32], false);
        for (input, expected) in [
            (
                crate::io::Input::ThreadIdInGroup(0),
                "thread id in non-compute stage",
            ),
            (
                crate::io::Input::GroupId(0),
                "group id in non-compute stage",
            ),
            (
                crate::io::Input::GroupInfo,
                "group info in non-compute stage",
            ),
        ] {
            let io = Io {
                inputs: vec![(Value(0), input)],
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            };
            assert_eq!(
                stage_refusal(&trivial, &io, RootMode::Legacy(0), config),
                expected,
                "{input:?}"
            );
        }
    }

    // Compute still accepts ds_nop and s_barrier normally.
    assert!(emit_compute(&ds_nop, &no_io(), 0, [1, 1, 1]).is_ok());
    assert!(emit_compute(&barrier, &no_io(), 0, [1, 1, 1]).is_ok());
}

#[test]
fn non_compute_stages_translate_dpp_inactive_lane_and_keep_partial_wave_scc_guard() {
    // v_mov_b32_dpp v2, v5 quad_perm:[1,1,1,1] fi:1 ; s_endpgm (v5, not
    // V0–V3: those can hold hardware-loaded inputs in the pixel stage)
    let dpp_fi1 = build(
        &[
            0x7E04_02FAu32,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
            0xBF81_0000,
        ],
        false,
    );
    // Vertex and Fragment waves are never known whole, and RFC 0007 section 6.5
    // (#338) reads a lane the wave does not hold as out of bounds. The vertex
    // quad_perm moves the value with a shuffle; the fragment one reads with
    // quad operations only, so it reports no shuffle.
    let vertex =
        emit_stage(&dpp_fi1, &no_io(), RootMode::Legacy(0), StageConfig::Vertex).expect("emit");
    assert!(vertex.uses_subgroup_shuffle);
    // The pixel stage accepts only a helper-exact source: the same quad read
    // of the unwritten `v5` refuses there, while a constant written under a
    // WQM bracket translates and reports no shuffle.
    assert_eq!(
        stage_refusal(
            &dpp_fi1,
            &no_io(),
            RootMode::Legacy(0),
            StageConfig::Fragment
        ),
        "dpp helper lane"
    );
    let fragment_words = build(
        &[
            0xBE8C_047Eu32, // s_mov_b64 s[12:13], exec
            0xBEFE_0A7E,    // s_wqm_b64 exec, exec
            0x7E0A_02F2,    // v_mov_b32 v5, 1.0
            0x87FE_0C7E,    // s_and_b64 exec, exec, s[12:13]
            0x7E04_02FA,
            dpp16_ext(0x055, 0xF, 0xF, false, true, 5),
            0xBF81_0000,
        ],
        false,
    );
    let fragment = emit_stage(
        &fragment_words,
        &no_io(),
        RootMode::Legacy(0),
        StageConfig::Fragment,
    )
    .expect("emit");
    assert!(!fragment.uses_subgroup_shuffle);

    // In wave64, a full-wave compute shader ([64, 1, 1]) allows `s_not_b64`
    // on a compare result into live SCC, while Vertex/Fragment must treat wave
    // occupancy as potentially partial (`lo_unlaunched = true`) and refuse it.
    let mask_scc = build(
        &[
            0x7E00_0280u32, // v_mov_b32 v0, 0
            0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0
            0xBE8E_086A,    // s_not_b64 s[14:15], vcc
            0xBF84_0001,    // s_cbranch_scc0 -> end
            0x7E02_02AA,    // v_mov_b32 v1, 42
            0xBF81_0000,    // s_endpgm
        ],
        true,
    );
    assert!(emit_compute(&mask_scc, &no_io(), 0, [64, 1, 1]).is_ok());
    for config in [StageConfig::Vertex, StageConfig::Fragment] {
        assert_eq!(
            stage_refusal(&mask_scc, &no_io(), RootMode::Legacy(0), config),
            "scc after arithmetic"
        );
    }
}

#[test]
fn non_compute_stages_allow_ds_wave_shuffles_without_lds() {
    // ds_swizzle_b32 v1, v0 offset:0x801B ; ds_bpermute_b32 v2, v0, v1 ; s_endpgm
    let words = [
        0x7E00_0280u32,
        0xD8D4_801B,
        0x0100_0000,
        0xDACC_0000,
        0x0200_0100,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "ds_swizzle_b32");
    assert_eq!(program.blocks[0].insts[2].name(), "ds_bpermute_b32");
    let empty_root = RootBlock {
        fields: Vec::new(),
        sampler_table: None,
        dwords: 0,
    };
    for (stage_name, emit) in [
        (
            "vertex_ds_shuffle",
            emit_vertex_root(
                &program,
                &no_io(),
                &empty_root,
                &[],
                VertexOptions::default(),
            )
            .expect("vertex"),
        ),
        (
            "fragment_ds_shuffle",
            emit_fragment_root(&program, &no_io(), &empty_root, &[]).expect("fragment"),
        ),
    ] {
        dump_module(stage_name, &emit.words);
        assert_eq!(emit.lds_array_bytes, 0);
        assert!(emit.uses_subgroup_shuffle);
        assert!(emit.uses_subgroup_ballot);
        assert_eq!(emit.required_subgroup_size, Some(32));
    }
}
