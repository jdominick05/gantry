//! The `ds_*` load/store and atomic forms, `s_barrier` and the LDS helpers.

use super::*;

#[test]
fn lds_demo_program_emits_one_workgroup_array() {
    let program = build(&lds_demo_words(), false);
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(|inst| inst.name())
            .collect::<Vec<_>>(),
        [
            "v_lshlrev_b32",
            "ds_write_b32",
            "v_add_nc_u32",
            "ds_write2_b32",
            "ds_read_b32",
            "ds_read2_b32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "v_lshlrev_b32",
            "global_store_dword",
            "global_store_dword",
            "global_store_dword",
            "s_endpgm",
        ]
    );
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 is the thread id");
    let io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    // 64 lanes, 16 bytes each: 1024 bytes, 256 dwords.
    let module = emit_compute_with_lds(&program, &io, 2, [64, 1, 1], 1024).expect("emit");
    dump_module("lds_demo", &module.words);
    assert_eq!(module.lds_array_bytes, 1024);

    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let (variable, _array, element, length) = lds_array_decl(&insts);
    assert_eq!(element, u32_type, "the array is [u32]");
    assert_eq!(
        u32_constant_value(&insts, u32_type, length),
        256,
        "the array is the real allocation, not a guess"
    );
    let entry = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, operands)| operands)
        .expect("entry point");
    assert!(
        entry.contains(&variable),
        "the array is an interface global"
    );

    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        3,
        "the LDS load and store helpers and main"
    );
    assert_eq!(
        assert_function_controls("lds_load_store", &module.words),
        (1, 2)
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        4,
        "three global stores and the LDS store helper"
    );
    let accesses = insts
        .iter()
        .filter(|(op, operands)| *op == OP_ACCESS_CHAIN && operands[2] == variable)
        .map(|(_, operands)| *operands)
        .collect::<Vec<_>>();
    assert_eq!(accesses.len(), 2, "one chain per helper");
    assert!(accesses.iter().all(|operands| operands[2] == variable));
    // 1 write + 2 pair writes + 1 read + 2 pair reads.
    assert_eq!(function_calls(&insts).len(), 6);
}

#[test]
fn lds_pair_offsets_are_elements_and_the_single_immediate_is_bytes() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 0
    // ds_read_b32      v3,      v1 offset:8
    // ds_read2_b32     v[4:5],  v1 offset0:2 offset1:3
    // ds_read2st64_b32 v[6:7],  v1 offset0:1 offset1:2
    // s_endpgm
    let program = build(
        &[
            0x7E00_0280,
            0x7E02_0280,
            0xD8D8_0008,
            0x0300_0001,
            0xD8DC_0302,
            0x0400_0001,
            0xD8E0_0201,
            0x0600_0001,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[2].name(), "ds_read_b32");
    let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 4096).expect("emit");
    dump_module("lds_indexes", &module.words);
    assert_eq!(module.lds_array_bytes, 4096);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let two = constant_id(&insts, u32_type, 2);
    let bound = constant_id(&insts, u32_type, 1024);

    // Every index shifts a byte address right by two.
    let shifts = insts
        .iter()
        .filter(|(op, _)| *op == OP_SHIFT_RIGHT_LOGICAL)
        .map(|(_, operands)| *operands)
        .collect::<Vec<_>>();
    assert_eq!(
        shifts.len(),
        2,
        "identical byte-address shifts shared via CSE"
    );
    assert!(shifts.iter().all(|operands| operands[3] == two));

    // The single form's immediate is a byte offset added before the shift.
    let eight = constant_id(&insts, u32_type, 8);
    assert!(shifts.iter().any(|shift| {
        defined_by(&insts, OP_IADD, shift[2]).is_some_and(|add| add[2] == eight || add[3] == eight)
    }));

    // The pair forms add their element offsets after the shift, so `st64`
    // contributes 64/128 and neither form multiplies by four.
    let mut pair_addends = HashSet::new();
    for shift in &shifts {
        for (op, add) in &insts {
            if *op == OP_IADD && add[2] == shift[1] {
                pair_addends.insert(u32_constant_value(&insts, u32_type, add[3]));
            }
        }
    }
    assert_eq!(
        pair_addends,
        [2u32, 3, 64, 128].into_iter().collect::<HashSet<_>>()
    );
    assert!(
        !pair_addends.contains(&8) && !pair_addends.contains(&12),
        "the pair offsets are not multiplied by four"
    );
    // Every access is bounded by the array length.
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_U_LESS_THAN && operands[3] == bound)
            .count(),
        5,
        "one bound per dword (1 + 2 + 2)"
    );
}

#[test]
fn lds_requires_an_allocation_and_a_rounded_array() {
    // v_mov_b32 v0, 0 ; ds_read_b32 v1, v0 ; s_endpgm
    let words = [0x7E00_0280u32, 0xD8D8_0000, 0x0100_0000, 0xBF81_0000];
    let program = build(&words, false);
    assert_eq!(compute_refusal(&program, 4), "lds size");
    assert_eq!(lds_refusal(&program, 0), "lds size");
    assert_eq!(lds_refusal(&program, LDS_MAX_BYTES + 1), "lds size");
    // 6 bytes round up to two dwords.
    let module = emit_compute_with_lds(&program, &no_io(), 4, [1, 1, 1], 6).expect("emit");
    assert_eq!(module.lds_array_bytes, 8);
}

#[test]
fn lds_static_out_of_range_offsets_are_refused() {
    // v_mov_b32 v0, 0
    // ds_read_b32 v1, v0 offset:16 -> dword 4, with four dwords allocated
    let single = build(&[0x7E00_0280, 0xD8D8_0010, 0x0100_0000, 0xBF81_0000], false);
    assert_eq!(lds_refusal(&single, 16), "lds offset");
    // ds_read2_b32 v[1:2], v0 offset0:0 offset1:4
    let pair = build(&[0x7E00_0280, 0xD8DC_0400, 0x0100_0000, 0xBF81_0000], false);
    assert_eq!(lds_refusal(&pair, 16), "lds offset");
    // ds_read2st64_b32 v[1:2], v0 offset0:1 offset1:0 -> dword 64, N = 64.
    let st64 = build(&[0x7E00_0280, 0xD8E0_0001, 0x0100_0000, 0xBF81_0000], false);
    assert_eq!(lds_refusal(&st64, 256), "lds offset");
}

#[test]
fn lds_other_widths_are_refused_by_name() {
    // v_mov_b32 v0, 0, then one unsupported `ds_*` word pair.
    let base = [0x7E00_0280u32];
    for (words, what) in [
        (vec![0xD954_0000, 0x0000_0000], "ds_add_rtn_f32"),
        (vec![0xD980_0000, 0x0100_0000], "ds_add_rtn_u64"),
        (vec![0xDA34_0000, 0x0000_0000], "ds_write_src2_b32"),
        (vec![0xDAC8_0000, 0x0100_0000], "ds_permute_b32"),
    ] {
        let mut program_words = base.to_vec();
        program_words.extend(words);
        program_words.push(0xBF81_0000);
        let program = build(&program_words, false);
        assert_eq!(lds_refusal(&program, 64), what);
    }
}

#[test]
fn lds_nop_needs_no_array() {
    // ds_nop ; s_endpgm
    let program = build(&[0xD850_0000u32, 0x0000_0000, 0xBF81_0000], false);
    assert_eq!(program.blocks[0].insts[0].name(), "ds_nop");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    assert_eq!(module.lds_array_bytes, 0);
    assert!(
        !instructions(&module.words)
            .iter()
            .any(|(op, _)| *op == OP_TYPE_ARRAY),
        "ds_nop declares no Workgroup array"
    );
}

#[test]
fn s_barrier_is_one_workgroup_acq_rel_control_barrier() {
    // s_barrier ; s_endpgm. A barrier is not an LDS access, so the module is
    // accepted with no allocation and declares no Workgroup array (RFC 0007
    // section 5.6).
    let program = build(&[0xBF8A_0000, 0xBF81_0000], false);
    assert_eq!(program.blocks[0].insts[0].name(), "s_barrier");
    let module = emit_compute(&program, &no_io(), 0, [4, 1, 1]).expect("a barrier-only program");
    dump_module("s_barrier_only", &module.words);
    assert_eq!(module.lds_array_bytes, 0);
    assert_eq!(
        module.required_subgroup_size, None,
        "a barrier is not a group operation"
    );

    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let barriers = insts
        .iter()
        .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
        .collect::<Vec<_>>();
    assert_eq!(barriers.len(), 1, "one s_barrier is one OpControlBarrier");
    assert_eq!(
        barriers[0].1,
        &[
            constant_id(&insts, u32_type, 2),
            constant_id(&insts, u32_type, 2),
            constant_id(&insts, u32_type, 0x108),
        ],
        "execution scope, memory scope and semantics"
    );
    assert_eq!(
        u32_constant_value(&insts, u32_type, barriers[0].1[2]),
        MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE
    );
    // SPIR-V's WorkgroupMemory bit is 0x100 (0x200 is CrossWorkgroupMemory);
    // a non-relaxed order needs one Vulkan-supported storage-class bit.
    assert_eq!(MEMORY_SEMANTICS_WORKGROUP_ACQUIRE_RELEASE, 0x108);
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_TYPE_ARRAY || *op == OP_GROUP_NON_UNIFORM_BALLOT),
        "no array and no group operation"
    );
    assert!(
        !insts
            .iter()
            .any(|(op, operands)| *op == OP_VARIABLE && operands[2] == STORAGE_WORKGROUP),
        "no Workgroup variable"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_LABEL).count(),
        1,
        "the barrier adds no block"
    );
    // The five-argument emitter keeps the same rule: a barrier is not an LDS
    // access even when the console allocated storage for the workgroup.
    let with_allocation =
        emit_compute_with_lds(&program, &no_io(), 0, [4, 1, 1], 1024).expect("emit");
    assert_eq!(with_allocation.lds_array_bytes, 0);
    assert!(
        !instructions(&with_allocation.words)
            .iter()
            .any(|(op, _)| *op == OP_TYPE_ARRAY),
        "only the barrier declares no array even with an allocation"
    );
}

#[test]
fn s_barrier_stays_between_the_lds_write_and_read() {
    // v_mov_b32 v1, 0 ; ds_write_b32 v1, v1 ; s_barrier ;
    // ds_read_b32 v2, v1 ; s_endpgm
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xD834_0000, // ds_write_b32 v1, v1
            0x0000_0101,
            0xBF8A_0000, // s_barrier
            0xD8D8_0000, // ds_read_b32 v2, v1
            0x0200_0001,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute_with_lds(&program, &no_io(), 0, [32, 1, 1], 4).expect("emit");
    dump_module("lds_barrier_order", &module.words);
    assert_eq!(module.lds_array_bytes, 4);
    let insts = instructions(&module.words);
    let calls = insts
        .iter()
        .enumerate()
        .filter(|(_, (op, _))| *op == OP_FUNCTION_CALL)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 2, "one store and one load");
    let barrier = insts
        .iter()
        .position(|(op, _)| *op == OP_CONTROL_BARRIER)
        .expect("the barrier");
    assert!(
        calls[0] < barrier && barrier < calls[1],
        "the barrier stays in instruction order between the write and the read"
    );
}

#[test]
fn s_barrier_in_a_loop_is_emitted_inside_it() {
    // s_mov_b32 s4, 0 ; do { s4++ ; s_barrier ; } while (s4 != 3) ; s_endpgm
    let program = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // 4: s_add_u32 s4, s4, 1
            0xBF8A_0000, // 8: s_barrier
            0xBF07_8304, // 12: s_cmp_lg_u32 s4, 3
            0xBF85_FFFC, // 16: s_cbranch_scc1 -> 4
            0xBF81_0000, // 20: s_endpgm
        ],
        false,
    );
    let plan = crate::cfg::plan(&program).expect("structured");
    assert_eq!(plan.loops.len(), 1, "the barrier changes no structure");
    let module = emit_compute(&program, &no_io(), 4, [4, 1, 1]).expect("emit");
    dump_module("s_barrier_loop", &module.words);
    let insts = instructions(&module.words);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
            .count(),
        1,
        "one barrier per iteration, not hoisted or duplicated"
    );
    let merge = insts
        .iter()
        .position(|(op, _)| *op == OP_LOOP_MERGE)
        .expect("the loop");
    let barrier = insts
        .iter()
        .position(|(op, _)| *op == OP_CONTROL_BARRIER)
        .expect("the barrier");
    // The header block's instructions come before its OpLoopMerge, so the
    // barrier is emitted between the loop header's label (the second one) and
    // the merge; a hoist ahead of the loop would put it in the entry block.
    let labels = insts[..barrier]
        .iter()
        .filter(|(op, _)| *op == OP_LABEL)
        .count();
    assert_eq!(labels, 2, "the barrier is in the loop header block");
    assert!(
        barrier < merge,
        "the barrier is inside the loop body, before the header's merge"
    );
}

#[test]
fn lds_transpose_demo_reads_columns_after_one_barrier() {
    let program = build(&lds_transpose_words(), false);
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(|inst| inst.name())
            .collect::<Vec<_>>(),
        [
            "v_lshlrev_b32",
            "v_lshlrev_b32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "ds_write_b32",
            "ds_write_b32",
            "ds_write_b32",
            "ds_write_b32",
            "s_barrier",
            "v_lshlrev_b32",
            "ds_read_b32",
            "ds_read_b32",
            "ds_read_b32",
            "ds_read_b32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "global_store_dword",
            "s_endpgm",
        ]
    );
    let module =
        emit_compute_with_lds(&program, &thread_id_io(&program), 2, [4, 1, 1], 64).expect("emit");
    dump_module("lds_transpose", &module.words);
    // The three sums must read the loaded VGPRs, not an inline constant that
    // happens to share the low byte of the register code: `v7, v7, v8` is
    // SRC0 = v7 (0x107) and VSRC1 = v8, while 0x87 would be the constant 7.
    for (index, (left, right)) in [(16, (7, 8)), (17, (9, 10)), (18, (7, 9))] {
        let Fields::Valu(value) = &program.blocks[0].insts[index].fields else {
            panic!("instruction {index} is VALU");
        };
        let regs = value
            .src
            .iter()
            .map(|operand| match operand {
                crate::gfx10::Operand::Vector { reg, .. } => u8::from(*reg),
                other => panic!("instruction {index} reads {other:?}, not a VGPR"),
            })
            .collect::<Vec<_>>();
        assert_eq!(regs, [left, right], "instruction {index}'s sources");
    }
    assert_eq!(module.lds_array_bytes, 64);
    assert_eq!(
        module.required_subgroup_size, None,
        "the transpose is lane-local"
    );
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let (_, _, element, length) = lds_array_decl(&insts);
    assert_eq!(element, u32_type, "the array is [u32]");
    assert_eq!(
        u32_constant_value(&insts, u32_type, length),
        16,
        "four rows of four dwords"
    );
    let calls = insts
        .iter()
        .enumerate()
        .filter(|(_, (op, _))| *op == OP_FUNCTION_CALL)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 8, "four writes and four reads");
    let barrier = insts
        .iter()
        .position(|(op, _)| *op == OP_CONTROL_BARRIER)
        .expect("the barrier");
    assert!(
        calls[3] < barrier && barrier < calls[4],
        "all four row writes complete before the barrier and every column read starts after it"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_CONTROL_BARRIER)
            .count(),
        1
    );
}

#[test]
fn lds_reduction_demo_orders_both_barriers() {
    let program = build(&lds_reduction_words(), false);
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(|inst| inst.name())
            .collect::<Vec<_>>(),
        [
            "v_cmp_eq_u32",
            "s_and_saveexec_b64",
            "v_mov_b32",
            "ds_write_b32",
            "s_mov_b64",
            "v_mov_b32",
            "s_barrier",
            "ds_add_u32",
            "s_barrier",
            "v_cmpx_eq_u32",
            "ds_read_b32",
            "v_lshlrev_b32",
            "global_store_dword",
            "s_endpgm",
        ]
    );
    let module =
        emit_compute_with_lds(&program, &thread_id_io(&program), 2, [16, 1, 1], 4).expect("emit");
    dump_module("lds_reduction", &module.words);
    assert_eq!(module.lds_array_bytes, 4);
    assert_eq!(
        module.required_subgroup_size, None,
        "barriers and EXEC saves are lane-local"
    );
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let (_, _, _, length) = lds_array_decl(&insts);
    assert_eq!(
        u32_constant_value(&insts, u32_type, length),
        1,
        "one contended dword"
    );
    let calls = insts
        .iter()
        .enumerate()
        .filter(|(_, (op, _))| *op == OP_FUNCTION_CALL)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(
        calls.len(),
        4,
        "the zero write, the add, the read and the guarded global store"
    );
    let barriers = insts
        .iter()
        .enumerate()
        .filter(|(_, (op, _))| *op == OP_CONTROL_BARRIER)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(barriers.len(), 2);
    assert!(
        calls[0] < barriers[0]
            && barriers[0] < calls[1]
            && calls[1] < barriers[1]
            && barriers[1] < calls[2]
            && calls[2] < calls[3],
        "write, barrier, add, barrier, read, store: {calls:?} {barriers:?}"
    );
    for barrier in barriers {
        let operands = insts[barrier].1;
        assert_eq!(
            operands,
            &[
                constant_id(&insts, u32_type, 2),
                constant_id(&insts, u32_type, 2),
                constant_id(&insts, u32_type, 0x108),
            ],
            "both barriers use the LDS acquire-release pair"
        );
    }
}

#[test]
fn lds_accesses_are_guarded_by_exec_and_the_bound() {
    // v_mov_b32 v1, 0 ; v_cmp_gt_u32 vcc, 8, v0 ;
    // s_and_saveexec_b64 s[12:13], vcc ;
    // ds_write_b32 v1, v1 ; ds_read_b32 v2, v1 ; s_endpgm
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xD834_0000, // ds_write_b32 v1, v1
            0x0000_0001,
            0xD8D8_0000, // ds_read_b32 v2, v1
            0x0200_0001,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xD760_0004, // v_readlane_b32 s4, v2, 9 (observes inactive lane)
            (0x89 << 9) | 258,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 64).expect("emit");
    dump_module("lds_exec", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let bound = constant_id(&insts, u32_type, 16);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2, "one store and one load");
    for call in &calls {
        // The helper's `allowed` operand is `exec & (index < N)`.
        let allowed = *call.last().expect("the guard");
        let and = defined_by(&insts, OP_LOGICAL_AND, allowed).expect("the combined guard");
        let in_range = defined_by(&insts, OP_U_LESS_THAN, and[2]).expect("the bound check");
        assert_eq!(in_range[3], bound);
        assert_ne!(and[3], and[2], "the EXEC mask is the other operand");
    }
    // The load's helper result is one operand of an `OpSelect` with the EXEC
    // mask, so a masked-off lane keeps the old destination.
    let load = calls
        .iter()
        .find(|call| call[0] == u32_type)
        .expect("the load call");
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_SELECT
                && (operands[3] == load[1] || operands[4] == load[1])),
        "the loaded value is selected against the old destination"
    );
}

#[test]
fn lds_gds_bit_is_refused() {
    // v_mov_b32 v0, 0 ; ds_read_b32 v1, v0 gds ; s_endpgm
    // GDS is a different memory space; the `gds` bit is refused even on an
    // otherwise supported opcode (RFC 0007 section 7.1).
    let program = build(&[0x7E00_0280, 0xD8DA_0000, 0x0100_0000, 0xBF81_0000], false);
    assert_eq!(lds_refusal(&program, 64), "gds");
}

#[test]
fn lds_store_bitcasts_an_f32_source() {
    // v_mov_b32 v0, 0 ; v_mul_f32 v1, v0, v0 ; ds_write_b32 v0, v1 ; s_endpgm
    // The LDS array is untyped u32, so an f32 source is `OpBitcast`, not a
    // numeric conversion (RFC 0007 section 5.1).
    let program = build(
        &[
            0x7E00_0280,
            0x1002_0100,
            0xD834_0000,
            0x0000_0100,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[1].name(), "v_mul_f32");
    let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 64).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1);
    let stored = calls[0][4];
    let bitcast = defined_by(&insts, OP_BITCAST, stored).expect("the f32 store is a bitcast");
    assert_eq!(bitcast[0], u32_type);
}

#[test]
fn lds_each_dword_atomic_maps_to_its_spirv_opcode() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 1 ; v_mov_b32 v2, 2
    // one instruction per form, then s_endpgm. The compare-store's DATA0 is
    // v1 and DATA1 is v2, so a swap of the two is visible in the call.
    let forms: [(&str, u32, u32); 20] = [
        ("ds_add_u32", 0xD800_0000, 0x0000_0100),
        ("ds_sub_u32", 0xD804_0000, 0x0000_0100),
        ("ds_min_i32", 0xD814_0000, 0x0000_0100),
        ("ds_max_i32", 0xD818_0000, 0x0000_0100),
        ("ds_min_u32", 0xD81C_0000, 0x0000_0100),
        ("ds_max_u32", 0xD820_0000, 0x0000_0100),
        ("ds_and_b32", 0xD824_0000, 0x0000_0100),
        ("ds_or_b32", 0xD828_0000, 0x0000_0100),
        ("ds_xor_b32", 0xD82C_0000, 0x0000_0100),
        ("ds_add_rtn_u32", 0xD880_0000, 0x0300_0100),
        ("ds_sub_rtn_u32", 0xD884_0000, 0x0300_0100),
        ("ds_min_rtn_i32", 0xD894_0000, 0x0300_0100),
        ("ds_max_rtn_i32", 0xD898_0000, 0x0300_0100),
        ("ds_min_rtn_u32", 0xD89C_0000, 0x0300_0100),
        ("ds_max_rtn_u32", 0xD8A0_0000, 0x0300_0100),
        ("ds_and_rtn_b32", 0xD8A4_0000, 0x0300_0100),
        ("ds_or_rtn_b32", 0xD8A8_0000, 0x0300_0100),
        ("ds_xor_rtn_b32", 0xD8AC_0000, 0x0300_0100),
        ("ds_cmpst_b32", 0xD840_0000, 0x0002_0100),
        ("ds_cmpst_rtn_b32", 0xD8C0_0000, 0x0302_0100),
    ];
    let mut words = vec![0x7E00_0280u32, 0x7E02_0281, 0x7E04_0282];
    for (_, w0, w1) in forms {
        words.push(w0);
        words.push(w1);
    }
    words.push(0xBF81_0000);
    let program = build(&words, false);
    let names = program.blocks[0]
        .insts
        .iter()
        .map(Inst::name)
        .collect::<Vec<_>>();
    let mut wanted = vec!["v_mov_b32", "v_mov_b32", "v_mov_b32"];
    wanted.extend(forms.iter().map(|(name, _, _)| *name));
    wanted.push("s_endpgm");
    assert_eq!(names, wanted);

    // The no-return forms write no destination; every return form does.
    for (index, (name, _, _)) in forms.iter().enumerate() {
        let inst = &program.blocks[0].insts[index + 3];
        let returns = name.contains("_rtn_");
        assert_eq!(
            !inst.writes.is_empty(),
            returns,
            "{name}: the return split is the destination"
        );
    }

    let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 64).expect("emit");
    dump_module("lds_atomics", &module.words);
    assert_eq!(module.lds_array_bytes, 64);
    assert_eq!(
        module.required_subgroup_size, None,
        "atomics do not pin the width"
    );
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let scope = constant_id(&insts, u32_type, 2);
    let expected = [
        OP_ATOMIC_COMPARE_EXCHANGE,
        OP_ATOMIC_I_ADD,
        OP_ATOMIC_I_SUB,
        OP_ATOMIC_S_MIN,
        OP_ATOMIC_S_MAX,
        OP_ATOMIC_U_MIN,
        OP_ATOMIC_U_MAX,
        OP_ATOMIC_AND,
        OP_ATOMIC_OR,
        OP_ATOMIC_XOR,
    ];
    let atomics = insts
        .iter()
        .filter(|(op, _)| expected.contains(op))
        .collect::<Vec<_>>();
    assert_eq!(
        atomics.iter().map(|(op, _)| *op).collect::<HashSet<_>>(),
        expected.into_iter().collect::<HashSet<_>>(),
        "one helper per SPIR-V operator"
    );
    for (op, operands) in &atomics {
        assert_eq!(operands[3], scope, "{op}: Workgroup scope");
        assert_eq!(
            u32_constant_value(&insts, u32_type, operands[4]),
            MEMORY_SEMANTICS_RELAXED,
            "{op}: relaxed"
        );
        if *op == OP_ATOMIC_COMPARE_EXCHANGE {
            assert_eq!(
                u32_constant_value(&insts, u32_type, operands[5]),
                MEMORY_SEMANTICS_RELAXED,
                "both semantics operands are the same"
            );
        }
        assert!(
            defined_by(&insts, OP_ACCESS_CHAIN, operands[2]).is_some(),
            "{op}: the pointer is a Workgroup access chain"
        );
    }
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        13,
        "ten atomic helpers, S7a's load and store helpers, and main"
    );
    assert_eq!(
        assert_function_controls("lds_atomics", &module.words),
        (1, 12)
    );
    assert_eq!(
        function_calls(&insts).len(),
        20,
        "one call per console form"
    );
    let (variable, _array, _element, _length) = lds_array_decl(&insts);
    let chains = insts
        .iter()
        .filter(|(op, operands)| *op == OP_ACCESS_CHAIN && operands[2] == variable)
        .count();
    assert_eq!(
        chains, 12,
        "one chain per atomic helper plus S7a's two helpers"
    );
}

#[test]
fn lds_compare_exchange_uses_gfx10_cmp_swap_order() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 0x111 ; v_mov_b32 v2, 0x222 ;
    // ds_cmpst_b32 v0, v1, v2 ; ds_cmpst_rtn_b32 v3, v0, v1, v2 ; s_endpgm
    let program = build(
        &[
            0x7E00_0280,
            0x7E02_02FF,
            0x0000_0111,
            0x7E04_02FF,
            0x0000_0222,
            0xD840_0000,
            0x0002_0100,
            0xD8C0_0000,
            0x0302_0100,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(Inst::name)
            .collect::<Vec<_>>(),
        [
            "v_mov_b32",
            "v_mov_b32",
            "v_mov_b32",
            "ds_cmpst_b32",
            "ds_cmpst_rtn_b32",
            "s_endpgm"
        ]
    );
    let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 64).expect("emit");
    dump_module("lds_cmpst", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2, "the no-return and return forms");
    for call in &calls {
        assert_eq!(call.len(), 7, "value and comparator are both passed");
        // GFX10 is (cmp, swap) = (DATA0, DATA1); SPIR-V's Value is DATA1 and
        // Comparator is DATA0. The no-return form passes both even though it
        // discards the helper's old value.
        assert_eq!(
            u32_constant_value(&insts, u32_type, copy_source(&insts, call[4])),
            0x222
        );
        assert_eq!(
            u32_constant_value(&insts, u32_type, copy_source(&insts, call[5])),
            0x111
        );
    }
    let atomic = insts
        .iter()
        .find(|(op, _)| *op == OP_ATOMIC_COMPARE_EXCHANGE)
        .expect("the atomic");
    let function = calls[0][2];
    assert_eq!(calls[1][2], function, "both forms share one helper");
    let start = insts
        .iter()
        .position(|(op, operands)| *op == OP_FUNCTION && operands[1] == function)
        .expect("the compare-exchange helper");
    let params = insts[start + 1..]
        .iter()
        .take_while(|(op, _)| *op == OP_FUNCTION_PARAMETER)
        .map(|(_, operands)| operands[1])
        .collect::<Vec<_>>();
    assert_eq!(params.len(), 4, "index, value, comparator, allowed");
    assert_eq!(atomic.1[6], params[1], "Value is DATA1");
    assert_eq!(atomic.1[7], params[2], "Comparator is DATA0");
}

#[test]
fn lds_atomic_return_keeps_old_destination_under_exec() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 1 ; v_cmp_gt_u32 vcc, 8, v0 ;
    // s_and_saveexec_b64 s[12:13], vcc ; ds_add_rtn_u32 v2, v0, v1 ; s_endpgm
    let program = build(
        &[
            0x7E00_0280,
            0x7E02_0281,
            0x7D88_0088,
            0xBE8C_246A,
            0xD880_0000,
            0x0200_0100,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xD760_0004, // v_readlane_b32 s4, v2, 9 (observes inactive lane)
            (0x89 << 9) | 258,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 64).expect("emit");
    dump_module("lds_atomic_exec", &module.words);
    let insts = instructions(&module.words);
    let call = function_calls(&insts)
        .into_iter()
        .find(|call| call.len() == 6)
        .expect("the atomic call");
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_SELECT
                && (operands[3] == call[1] || operands[4] == call[1])),
        "the returned old value is selected against the old destination"
    );
    // The atomic itself is guarded by EXEC and the bound, exactly like S7a's
    // load: `allowed = (index < N) & exec`.
    let allowed = call[5];
    let and = defined_by(&insts, OP_LOGICAL_AND, allowed).expect("the combined guard");
    let in_range = defined_by(&insts, OP_U_LESS_THAN, and[2]).expect("the bound check");
    let _ = in_range;
    assert_ne!(and[2], and[3], "the EXEC mask is the other operand");
}

#[test]
fn lds_inc_dec_and_the_other_atomic_families_stay_refused() {
    // v_mov_b32 v0, 0, then one unsupported `ds_*` word pair.
    let forms = [
        ("ds_inc_u32", 0xD80C_0000, 0x0000_0100),
        ("ds_dec_u32", 0xD810_0000, 0x0000_0100),
        ("ds_inc_rtn_u32", 0xD88C_0000, 0x0300_0100),
        ("ds_dec_rtn_u32", 0xD890_0000, 0x0300_0100),
        ("ds_mskor_b32", 0xD830_0000, 0x0002_0100),
        ("ds_add_f32", 0xD854_0000, 0x0000_0100),
        ("ds_add_u64", 0xD900_0000, 0x0002_0100),
        ("ds_ordered_count", 0xD8FC_0000, 0x0000_0001),
        ("ds_add_src2_u32", 0xDA00_0000, 0x0000_0001),
    ];
    for (name, w0, w1) in forms {
        let program = build(&[0x7E00_0280, w0, w1, 0xBF81_0000], false);
        assert_eq!(program.blocks[0].insts[1].name(), name);
        // DATA is a wrap limit, not a step: the emitter names the opcode and
        // never lowers it to a plain add/subtract.
        assert_eq!(lds_refusal(&program, 64), name);
    }
}

#[test]
fn lds_addtid_uses_m0_plus_four_lanes_and_requests_the_width() {
    // v_mov_b32 v0, 0 ; s_mov_b32 m0, 1024 ;
    // ds_write_addtid_b32 v0 ; ds_read_addtid_b32 v1 ; s_endpgm
    let program = build(
        &[
            0x7E00_0280,
            0xBEFC_03FF,
            0x0000_0400,
            0xDAC0_0000,
            0x0000_0000,
            0xDAC4_0000,
            0x0100_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(Inst::name)
            .collect::<Vec<_>>(),
        [
            "v_mov_b32",
            "s_mov_b32",
            "ds_write_addtid_b32",
            "ds_read_addtid_b32",
            "s_endpgm",
        ]
    );
    let module = emit_compute_with_lds(&program, &no_io(), 0, [64, 1, 1], 1280).expect("emit");
    dump_module("lds_addtid", &module.words);
    assert_eq!(module.lds_array_bytes, 1280);
    assert_eq!(
        module.required_subgroup_size,
        Some(32),
        "an add-tid module pins the wave width even with no group operation"
    );
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT),
        "the add-tid address is not a group operation"
    );
    let lane_variable = insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_DECORATE
                && operands[1] == 11 // Decoration BuiltIn
                && operands[2] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
                .then(|| operands[0])
        })
        .expect("SubgroupLocalInvocationId is declared");
    let entry = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, operands)| operands)
        .expect("entry point");
    assert!(
        entry.contains(&lane_variable),
        "the lane input is an interface variable"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_LOAD && operands[2] == lane_variable)
            .count(),
        1,
        "all add-tid instructions share one hoisted lane load"
    );
    let two = constant_id(&insts, u32_type, 2);
    let lane = insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_LOAD && operands[2] == lane_variable).then(|| operands[1])
        })
        .expect("the lane load");
    let lane_bytes = insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_SHIFT_LEFT_LOGICAL && operands[2] == lane && operands[3] == two)
                .then(|| operands[1])
        })
        .expect("4 * lane");
    let m0_base = insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_IADD && (operands[2] == lane_bytes || operands[3] == lane_bytes))
                .then(|| operands[1])
        })
        .expect("m0 + 4*lane");
    let m0 = insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_IADD && operands[1] == m0_base).then(|| {
                if operands[2] == lane_bytes {
                    operands[3]
                } else {
                    operands[2]
                }
            })
        })
        .expect("the m0 operand");
    assert_eq!(
        u32_constant_value(&insts, u32_type, copy_source(&insts, m0)),
        1024,
        "m0 is one scalar value, not a per-lane one"
    );
    // Every access is `(m0 + 4*lane + imm) >> 2`, then the S7a bound guard.
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2, "one add-tid write and one read");
    let bound = constant_id(&insts, u32_type, 320);
    for call in &calls {
        let at = call[3];
        let select = defined_by(&insts, OP_SELECT, at).expect("the safe index select");
        let index = select[3];
        let shift = defined_by(&insts, OP_SHIFT_RIGHT_LOGICAL, index).expect("the /4 shift");
        assert_eq!(shift[3], two);
        let sum = defined_by(&insts, OP_IADD, shift[2]).expect("the byte immediate add");
        assert!(
            defined_by(&insts, OP_IADD, sum[2]).is_some()
                || defined_by(&insts, OP_IADD, sum[3]).is_some(),
            "the immediate is added after m0 + 4*lane"
        );
        let (base, immediate) = if defined_by(&insts, OP_IADD, sum[2]).is_some() {
            (sum[2], sum[3])
        } else {
            (sum[3], sum[2])
        };
        let base_add = defined_by(&insts, OP_IADD, base).expect("m0 + 4*lane");
        assert!(
            base_add[2] == m0 || base_add[3] == m0,
            "m0 is one scalar operand, not a per-lane value"
        );
        let lane_bytes = if base_add[2] == m0 {
            base_add[3]
        } else {
            base_add[2]
        };
        let lane_shift = defined_by(&insts, OP_SHIFT_LEFT_LOGICAL, lane_bytes).expect("4 * lane");
        assert_eq!(lane_shift[3], two);
        assert_eq!(
            u32_constant_value(&insts, u32_type, immediate),
            0,
            "the byte immediate is a scalar addend"
        );
        let allowed = *call.last().expect("the guard");
        let in_range = defined_by(&insts, OP_U_LESS_THAN, allowed)
            .or_else(|| {
                let and = defined_by(&insts, OP_LOGICAL_AND, allowed)?;
                defined_by(&insts, OP_U_LESS_THAN, and[2])
            })
            .expect("the bound check");
        assert_eq!(in_range[3], bound);
    }
}

#[test]
fn lds_addtid_requires_a_defined_m0() {
    // v_mov_b32 v0, 0 ; ds_read_addtid_b32 v1 ; s_endpgm. M0 is read by the
    // IR but never written, so the address has no value.
    let program = build(&[0x7E00_0280, 0xDAC4_0000, 0x0100_0000, 0xBF81_0000], false);
    assert_eq!(lds_refusal(&program, 1280), "m0 is not defined");
}

#[test]
fn lds_addtid_static_offset_and_gds_are_refused() {
    // v_mov_b32 v0, 0 ; s_mov_b32 m0, 0 ;
    // ds_read_addtid_b32 v1 offset:64 (N = 16) ; s_endpgm
    let offset = build(
        &[
            0x7E00_0280,
            0xBEFC_0380,
            0xDAC4_0040,
            0x0100_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(lds_refusal(&offset, 64), "lds offset");
    // ds_read_addtid_b32 v1 gds: a different memory space.
    let gds = build(
        &[
            0x7E00_0280,
            0xBEFC_0380,
            0xDAC6_0000,
            0x0100_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(lds_refusal(&gds, 64), "gds");
}

#[test]
fn ldsatomics_demo_words_decode_and_emit() {
    // The headless ldsatomics demo: 64 lanes add 1 to LDS[0], each stores the
    // returned old value and its successor, then an add-tid write/read and a
    // plain write/add-tid read prove M0 on each direction.
    let words = [
        0x7E02_0280u32, // v_mov_b32 v1, 0
        0x7E04_0281,    // v_mov_b32 v2, 1
        0xD880_0000,    // ds_add_rtn_u32 v3, v1, v2
        0x0300_0201,
        0x4A08_0681, // v_add_nc_u32 v4, 1, v3
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0x7EF8_0500, // v_readfirstlane_b32 m0, v0
        0x8F7C_827C, // s_lshl_b32 m0, m0, 2
        0x807C_FF7C, // s_add_u32 m0, m0, 256
        0x0000_0100,
        0xDAC0_0000, // ds_write_addtid_b32 v0
        0x0000_0000,
        0x4A0E_0CFF, // v_add_nc_u32 v7, 256, v6
        0x0000_0100,
        0xD8D8_0000, // ds_read_b32 v5, v7
        0x0500_0007,
        0x4A14_0CFF, // v_add_nc_u32 v10, 512, v6
        0x0000_0200,
        0xD834_0000, // ds_write_b32 v10, v0
        0x0000_000A,
        0x807C_FF7C, // s_add_u32 m0, m0, 256
        0x0000_0100,
        0xDAC4_0000, // ds_read_addtid_b32 v11
        0x0B00_0000,
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0xDC70_8000, // global_store_dword v8, v3, s[0:1]
        0x0000_0308,
        0xDC70_8004, // global_store_dword v8, v4, s[0:1] offset:4
        0x0000_0408,
        0xDC70_8008, // global_store_dword v8, v5, s[0:1] offset:8
        0x0000_0508,
        0xDC70_800C, // global_store_dword v8, v11, s[0:1] offset:12
        0x0000_0B08,
        0xBF81_0000, // s_endpgm
    ];
    let program = build(&words, false);
    let names = program.blocks[0]
        .insts
        .iter()
        .map(Inst::name)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "v_mov_b32",
            "v_mov_b32",
            "ds_add_rtn_u32",
            "v_add_nc_u32",
            "v_lshlrev_b32",
            "v_readfirstlane_b32",
            "s_lshl_b32",
            "s_add_u32",
            "ds_write_addtid_b32",
            "v_add_nc_u32",
            "ds_read_b32",
            "v_add_nc_u32",
            "ds_write_b32",
            "s_add_u32",
            "ds_read_addtid_b32",
            "v_lshlrev_b32",
            "global_store_dword",
            "global_store_dword",
            "global_store_dword",
            "global_store_dword",
            "s_endpgm",
        ]
    );
    for (index, inst) in program.blocks[0].insts.iter().enumerate() {
        assert!(
            !inst.machine.text(false).is_empty(),
            "instruction {index} prints"
        );
    }
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 is the thread id");
    let io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_with_lds(&program, &io, 2, [64, 1, 1], 1024).expect("emit");
    dump_module("ldsatomics_demo", &module.words);
    assert_eq!(module.lds_array_bytes, 1024);
    assert_eq!(module.required_subgroup_size, Some(32));
}

#[allow(clippy::too_many_arguments)]
fn enc_ds(
    op: u32,
    vdst: u8,
    vaddr: u8,
    data0: u8,
    data1: u8,
    offset0: u8,
    offset1: u8,
    gds: bool,
) -> [u32; 2] {
    [
        0xD800_0000
            | ((op & 0xFF) << 18)
            | (u32::from(gds) << 17)
            | (u32::from(offset1) << 8)
            | u32::from(offset0),
        (u32::from(vdst) << 24)
            | (u32::from(data1) << 16)
            | (u32::from(data0) << 8)
            | u32::from(vaddr),
    ]
}

#[test]
fn lds_wide_pair_subword_rsub_and_wrxchg_standalone_and_behavior() {
    // Verify standalone literal coverage for all new DS opcodes.
    for &op in &[
        0x04D, // ds_write_b64
        0x04E, // ds_write2_b64
        0x04F, // ds_write2st64_b64
        0x0DE, // ds_write_b96
        0x0DF, // ds_write_b128
        0x076, // ds_read_b64
        0x077, // ds_read2_b64
        0x078, // ds_read2st64_b64
        0x0FE, // ds_read_b96
        0x0FF, // ds_read_b128
        0x01E, // ds_write_b8
        0x01F, // ds_write_b16
        0x039, // ds_read_i8
        0x03A, // ds_read_u8
        0x03B, // ds_read_i16
        0x03C, // ds_read_u16
        0x002, // ds_rsub_u32
        0x022, // ds_rsub_rtn_u32
        0x02D, // ds_wrxchg_rtn_b32
    ] {
        let mut words = vec![
            0x7E00_0280u32, // v0 = 0
            0x7E02_0281,    // v1 = 1
            0x7E04_0282,    // v2 = 2
            0x7E06_0283,    // v3 = 3
            0x7E08_0284,    // v4 = 4
        ];
        words.extend(enc_ds(op, 8, 0, 1, 3, 0, 0, false));
        words.push(0xBF81_0000);
        let program = build(&words, false);
        let module = emit_compute_with_lds(&program, &no_io(), 0, [1, 1, 1], 4096)
            .expect("standalone DS emit");
        dump_module(&format!("ds_op_{op:#x}"), &module.words);
    }

    // Functional multi-lane wave test covering:
    // - ds_write_b128 / ds_read_b128, ds_write2st64_b64 / ds_read2st64_b64
    // - ds_write_b8 across 4 lanes into the SAME LDS dword (non-tearing Workgroup CAS)
    // - ds_write_b16 cross-dword at byte 3, ds_read_i8 / ds_read_i16 / ds_read_u16
    // - ds_rsub_rtn_u32 (computes src - old, returns old), ds_wrxchg_rtn_b32, ds_cmpst_rtn_b32
    const OUT_BASE: u64 = 0x1000_0000;
    let mut words = vec![
        // v1 = 0, v2..v5 = [11, 22, 33, 44], v6..v9 = [55, 66, 77, 88]
        0x7E02_0280u32,
        0x7E04_028B,
        0x7E06_0296,
        0x7E08_02A1,
        0x7E0A_02AC,
        0x7E0C_02B7,
        0x7E0E_02FF,
        66,
        0x7E10_02FF,
        77,
        0x7E12_02FF,
        88,
        // Lane 0 only writes b128 @ LDS[0], write2st64_b64 @ LDS[64*8=512] & [65*8=520]
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ];
    words.extend(enc_ds(0x0DF, 0, 1, 2, 0, 0, 0, false)); // ds_write_b128 v1, v[2:5]
    words.extend(enc_ds(0x04F, 0, 1, 6, 8, 2, 3, false)); // ds_write2st64_b64 v1, v[6:7], v[8:9] offset0:2 offset1:3 (bytes 1024, 1536)
    // Initialize LDS byte 64..68 (dword 16): clear to 0, then rsub/wrxchg/cmpst on LDS[20..24] (bytes 80, 84)
    words.extend([
        0x7E14_02FF,
        100, // v10 = 100
        0x7E16_02FF,
        30, // v11 = 30
    ]);
    words.extend(enc_ds(0x00D, 0, 1, 11, 0, 80, 0, false)); // ds_write_b32 LDS[80] = 30
    words.extend(enc_ds(0x022, 12, 1, 10, 0, 80, 0, false)); // ds_rsub_rtn_u32 v12 = old (30), LDS[80] = 100 - 30 = 70
    words.extend(enc_ds(0x02D, 13, 1, 11, 0, 80, 0, false)); // ds_wrxchg_rtn_b32 v13 = 70, LDS[80] = 30
    // cmpst_rtn_b32: data0=v11(30=cmp), data1=v10(100=new) -> hits! returns 30, sets LDS[80] = 100
    words.extend(enc_ds(0x030, 14, 1, 11, 10, 80, 0, false));
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    // All 4 lanes write byte (0xF0 + v0) at byte 64 + v0 concurrently into LDS dword 16!
    words.extend([0x4A20_00FF, 0x0000_00F0]); // v16 = v0 + 0xF0
    words.extend(enc_ds(0x01E, 0, 0, 16, 0, 64, 0, false)); // ds_write_b8 v0, v16 offset:64
    // Barrier so lane 0 sees all 4 bytes & cross-dword write!
    words.push(0xBF8A_0000); // s_barrier
    // Lane 0 writes cross-dword short 0x8123 at byte 67 (spans dword 16 byte 3 & dword 17 byte 0)
    words.extend([
        0x7D84_0080,
        0xBE8C_246A,
        0x7E22_02FF,
        0x0000_8123, // v17 = 0x8123
    ]);
    words.extend(enc_ds(0x01F, 0, 1, 17, 0, 67, 0, false)); // ds_write_b16 v1, v17 offset:67
    words.push(0xBEFE_040C);
    words.push(0xBF8A_0000); // s_barrier
    // Read back from LDS across all lanes:
    words.extend(enc_ds(0x0FE, 20, 1, 0, 0, 0, 0, false)); // ds_read_b128? Wait 0x0FE is b96, 0x0FF is b128! Let's read b128 into v[20:23]
    words.pop();
    words.pop();
    words.extend(enc_ds(0x0FF, 20, 1, 0, 0, 0, 0, false)); // v[20:23] = [11, 22, 33, 44]
    words.extend(enc_ds(0x078, 24, 1, 0, 0, 2, 3, false)); // ds_read2st64_b64 v[24:27] = [55, 66, 77, 88]
    words.extend(enc_ds(0x039, 28, 0, 0, 0, 64, 0, false)); // ds_read_i8 v28, v0 offset:64 (sign-ext 0xF0..0xF2, 0x23)
    words.extend(enc_ds(0x03B, 29, 1, 0, 0, 67, 0, false)); // ds_read_i16 v29, v1 offset:67 (sign-ext 0xFFFF_8123)
    words.extend(enc_ds(0x036, 30, 1, 0, 0, 80, 0, false)); // ds_read_b32 v30, v1 offset:80 (= 100)
    // Store results per lane at OUT + lane * 48
    words.extend([
        0x7E40_02FF,
        48,
        0x2B40_0040, // Wait: use shift 6 (stride 64 bytes/lane): v_lshlrev_b32 v32, 6, v0
    ]);
    words.pop();
    words.pop();
    words.pop();
    words.extend([
        0x3440_0086, // v_lshlrev_b32 v32, 6, v0
        0xDC70_8000,
        0x0000_1720, // OUT+0 = v23 (44)
        0xDC70_8004,
        0x0000_1B20, // OUT+4 = v27 (88)
        0xDC70_8008,
        0x0000_1C20, // OUT+8 = v28 (i8)
        0xDC70_800C,
        0x0000_1D20, // OUT+12 = v29 (i16 = 0xFFFF_8123)
        0xDC70_8010,
        0x0000_1E20, // OUT+16 = v30 (100)
        // Lane 0 also writes v12, v13, v14 (from rsub, wrxchg, cmpst) to OUT+20, +24, +28
        0x7D84_0080,
        0xBE8C_246A,
        0xDC70_8014,
        0x0000_0C20,
        0xDC70_8018,
        0x0000_0D20,
        0xDC70_801C,
        0x0000_0E20,
        0xBEFE_040C,
        0xBF81_0000,
    ]);
    let program = build(&words, false);
    let tid = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .expect("tid");
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute_with_lds(&program, &io, 2, [4, 1, 1], 4096).expect("emit");
    dump_module("lds_sweep_wave", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    // Lane 0:
    assert_eq!(mem[&OUT_BASE], 44);
    assert_eq!(mem[&(OUT_BASE + 4)], 88);
    assert_eq!(mem[&(OUT_BASE + 8)], 0xFFFF_FFF0);
    assert_eq!(mem[&(OUT_BASE + 12)], 0xFFFF_8123);
    assert_eq!(mem[&(OUT_BASE + 16)], 100);
    assert_eq!(mem[&(OUT_BASE + 20)], 30);
    assert_eq!(mem[&(OUT_BASE + 24)], 70);
    assert_eq!(mem[&(OUT_BASE + 28)], 30);
    // Lane 1, 2, 3 byte 64+lane: 0xF1, 0xF2, then byte 67 overwritten by low byte of 0x8123 (= 0x23)!
    assert_eq!(mem[&(OUT_BASE + 64 + 8)], 0xFFFF_FFF1);
    assert_eq!(mem[&(OUT_BASE + 128 + 8)], 0xFFFF_FFF2);
    assert_eq!(mem[&(OUT_BASE + 192 + 8)], 0x0000_0023);
}

#[test]
fn ds_swizzle_and_ds_bpermute_need_no_lds_and_cover_quad_bitmode_oob_exec() {
    // 1. Standalone emit requires 0 LDS bytes (`lds_array_bytes == 0`) even when config has 0 LDS!
    let mut swiz_only = vec![0x7E00_0280u32];
    swiz_only.extend(enc_ds(0x035, 1, 0, 0, 0, 0x1E, 0x80, false)); // quad_perm [2,3,0,1] -> offset0=0x1E? wait [2,3,0,1] = 0b01_00_11_10 = 0x4E
    swiz_only.push(0xBF81_0000);
    let swiz_mod = emit_compute(&build(&swiz_only, false), &no_io(), 0, [32, 1, 1]).expect("swiz");
    assert_eq!(swiz_mod.lds_array_bytes, 0);
    assert!(swiz_mod.uses_subgroup_shuffle);
    assert!(swiz_mod.uses_subgroup_ballot);

    // Unsupported ds_swizzle quad mode (bit 15 == 1 and bits 14:8 != 0) is refused by name!
    let mut bad_swiz = vec![0x7E00_0280u32];
    bad_swiz.extend(enc_ds(0x035, 1, 0, 0, 0, 0, 0x81, false));
    bad_swiz.push(0xBF81_0000);
    assert_eq!(
        compute_refusal(&build(&bad_swiz, false), 0),
        "ds_swizzle mode"
    );

    // Functional 8-lane wave test for ds_swizzle_b32 (quad mode + bit mode) and ds_bpermute_b32:
    // - Lane i carries value `100 + i`
    // - Quad permute `[3,2,1,0]` (`0x801B`): lane 0..3 -> 103..100, lane 4..7 -> 107..104
    // - Bit-mode AND=31, OR=0, XOR=1 (`offset16 = 1 << 10 = 0x0400`): swaps even/odd pairs
    // - Narrow EXEC to lanes 0..6 (lanes >= 6 masked off): ds_bpermute_b32 reading `(7 - lane)*4`:
    //   lane 0 reads lane 7 (inactive -> 0), lane 1 reads lane 6 (inactive -> 0), lanes 2..5 read lanes 5..2!
    const OUT_BASE: u64 = 0x1000_0000;
    let mut words = vec![
        0x4A02_00FF,
        100, // v1 = 100 + v0
    ];
    // ds_swizzle_b32 v2, v1 offset:0x801B (quad_perm [3,2,1,0])
    words.extend(enc_ds(0x035, 2, 1, 0, 0, 0x1B, 0x80, false));
    // ds_swizzle_b32 v3, v1 offset:0x041F (and=31, or=0, xor=1 -> xor with 1!)
    words.extend(enc_ds(0x035, 3, 1, 0, 0, 0x1F, 0x04, false));
    // Narrow EXEC to v0 < 6:
    words.extend([
        0x7D88_0086, // v_cmp_gt_u32 vcc, 6, v0 (6 > v0 <-> v0 < 6)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0 (v4 = lane * 4)
    ]);
    // ds_bpermute_b32 v5, v4, v1 offset:4 (reads lane + 1; lane 5 reads inactive lane 6 -> 0!)
    words.extend(enc_ds(0x0B3, 5, 4, 1, 0, 4, 0, false));
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    // Note lanes 6..7 kept undef/old v5, so store v2, v3 for all 8 lanes and v5 for lanes 0..6:
    words.extend([
        0x340C_0084, // v_lshlrev_b32 v6, 4, v0
        0xDC70_8000,
        0x0000_0206, // OUT+0 = v2 (quad perm)
        0xDC70_8004,
        0x0000_0306, // OUT+4 = v3 (bit xor 1)
        0x7D88_0086,
        0xBE8C_246A,
        0xDC70_8008,
        0x0000_0506, // OUT+8 = v5 (bpermute)
        0xBEFE_040C,
        0xBF81_0000,
    ]);
    let program = build(&words, false);
    let tid = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .expect("tid");
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [32, 1, 1]).expect("emit");
    assert_eq!(module.lds_array_bytes, 0);
    dump_module("ds_wave_shuffles", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 8, &mut mem);
    for lane in 0u32..8 {
        let base = OUT_BASE + u64::from(lane) * 16;
        assert_eq!(mem[&base], 100 + (lane ^ 3));
        assert_eq!(mem[&(base + 4)], 100 + (lane ^ 1));
        if lane < 6 {
            let expected_bp = if lane < 5 { 100 + lane + 1 } else { 0 };
            assert_eq!(mem[&(base + 8)], expected_bp, "lane {lane}");
        }
    }
}

#[test]
fn lds_d16_subword_loads_and_stores_preserve_halves_and_enforce_guards() {
    // 1. Exact word-for-word mirror of `bin/lds.rs::verify_lds_d16_sweep`.
    const OUT_BASE: u64 = 0x1000_0000;
    let mut d16_words = vec![
        0x7E02_0280u32, // v1 = 0
        0x4A04_00FF,
        0x0000_00F0,
        0x3404_0490,
        0x3804_04FF,
        0x0000_ABCD,
    ];
    d16_words.extend(enc_ds(0x0A0, 0, 0, 2, 0, 0, 0, false)); // ds_write_b8_d16_hi
    d16_words.push(0xBF8A_0000);
    d16_words.extend([0x7D84_0080, 0xBE8C_246A, 0x7E06_02FF, 0x8123_4567]);
    d16_words.extend(enc_ds(0x0A1, 0, 1, 3, 0, 3, 0, false)); // ds_write_b16_d16_hi offset:3
    d16_words.push(0xBEFE_040C);
    d16_words.push(0xBF8A_0000);
    for (vreg, lit) in [
        (4u32, 0x1111_2222u32),
        (5, 0x3333_4444),
        (6, 0x5555_6666),
        (7, 0x7777_8888),
        (8, 0x9999_AAAA),
        (9, 0xBBBB_CCCC),
        (10, 0xDEAD_BEEF),
    ] {
        d16_words.extend([0x7E00_02FF | (vreg << 17), lit]);
    }
    d16_words.extend(enc_ds(0x0A2, 4, 0, 0, 0, 0, 0, false));
    d16_words.extend(enc_ds(0x0A3, 5, 0, 0, 0, 0, 0, false));
    d16_words.extend(enc_ds(0x0A4, 6, 0, 0, 0, 0, 0, false));
    d16_words.extend(enc_ds(0x0A5, 7, 0, 0, 0, 0, 0, false));
    d16_words.extend(enc_ds(0x0A6, 8, 1, 0, 0, 3, 0, false));
    d16_words.extend(enc_ds(0x0A7, 9, 1, 0, 0, 3, 0, false));
    d16_words.extend([0x7D88_0082, 0xBE8C_246A]);
    d16_words.extend(enc_ds(0x0A2, 10, 0, 0, 0, 0, 0, false));
    d16_words.push(0xBEFE_040C);
    d16_words.extend([
        0x3416_0085,
        0xDC70_8000,
        0x0000_040B,
        0xDC70_8004,
        0x0000_050B,
        0xDC70_8008,
        0x0000_060B,
        0xDC70_800C,
        0x0000_070B,
        0xDC70_8010,
        0x0000_080B,
        0xDC70_8014,
        0x0000_090B,
        0xDC70_8018,
        0x0000_0A0B,
        0xBF81_0000,
    ]);
    let prog = build(&d16_words, false);
    let tid = prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .expect("tid");
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        ..Io::default()
    };
    let module = emit_compute_with_lds(&prog, &io, 2, [4, 1, 1], 64).expect("emit lds d16");
    dump_module("lds_d16_demo", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    for lane in 0u32..4 {
        let base = OUT_BASE + u64::from(lane) * 32;
        let byte = if lane < 3 { 0xF0 + lane } else { 0x23 };
        let s_byte = if lane < 3 { 0xFF00 | byte } else { byte };
        assert_eq!(mem[&base], 0x1111_0000 | byte);
        assert_eq!(mem[&(base + 4)], (byte << 16) | 0x4444);
        assert_eq!(mem[&(base + 8)], 0x5555_0000 | s_byte);
        assert_eq!(mem[&(base + 12)], (s_byte << 16) | 0x8888);
        assert_eq!(mem[&(base + 16)], 0x9999_8123);
        assert_eq!(mem[&(base + 20)], 0x8123_CCCC);
        let exp_masked = if lane < 2 {
            0xDEAD_0000 | byte
        } else {
            0xDEAD_BEEF
        };
        assert_eq!(mem[&(base + 24)], exp_masked);
    }

    // 2. Runtime OOB guard (OOB read writes 0 to target half & preserves other half; OOB write dropped)
    //    and unwritten destination VGPR (`keeps_old` provides OpUndef cleanly).
    let mut oob_words = vec![
        0x7E00_0280u32, // v0 = 0
        0x7E02_0290,    // v1 = 16 (OOB for 8-byte LDS)
        0x7E04_02FF,
        0xAAAA_BBBB, // v2 = sentinel
        0x7E06_02FF,
        0xCCCC_DDDD, // v3 = sentinel
        0x7E08_02FF,
        0x1234_5678, // v4 = store data
    ];
    oob_words.extend(enc_ds(0x0A1, 0, 1, 4, 0, 0, 0, false)); // ds_write_b16_d16_hi v1, v4 (OOB)
    oob_words.extend(enc_ds(0x0A2, 2, 1, 0, 0, 0, 0, false)); // ds_read_u8_d16 v2, v1 (OOB -> 0xAAAA_0000)
    oob_words.extend(enc_ds(0x0A7, 3, 1, 0, 0, 0, 0, false)); // ds_read_u16_d16_hi v3, v1 (OOB -> 0x0000_DDDD)
    oob_words.extend(enc_ds(0x0A3, 5, 0, 0, 0, 0, 0, false)); // ds_read_u8_d16_hi v5, v0 (unwritten v5)
    oob_words.extend([
        0xDC70_8000,
        0x0000_0200, // OUT+0 = v2
        0xDC70_8004,
        0x0000_0300, // OUT+4 = v3
        0xBF81_0000,
    ]);
    let oob_mod = emit_compute_with_lds(&build(&oob_words, false), &no_io(), 2, [1, 1, 1], 8)
        .expect("emit oob");
    dump_module("lds_d16_oob", &oob_mod.words);
    let mut oob_mem = std::collections::BTreeMap::new();
    eval_spirv(&oob_mod.words, &push, &mut oob_mem);
    assert_eq!(oob_mem[&OUT_BASE], 0xAAAA_0000);
    assert_eq!(oob_mem[&(OUT_BASE + 4)], 0x0000_DDDD);

    // 3. Refusals: static OOB offset, gds=1, and non-compute stage.
    let mut bad_off = vec![0x7E00_0280u32];
    bad_off.extend(enc_ds(0x0A6, 1, 0, 0, 0, 7, 0, false)); // ds_read_u16_d16 at offset 7 in 8-byte LDS
    bad_off.push(0xBF81_0000);
    assert_eq!(lds_refusal(&build(&bad_off, false), 8), "lds offset");

    let mut bad_gds = vec![0x7E00_0280u32];
    bad_gds.extend(enc_ds(0x0A2, 1, 0, 0, 0, 0, 0, true));
    bad_gds.push(0xBF81_0000);
    assert_eq!(lds_refusal(&build(&bad_gds, false), 16), "gds");

    let mut non_compute = vec![0x7E00_0280u32];
    non_compute.extend(enc_ds(0x0A0, 0, 0, 0, 0, 0, 0, false));
    non_compute.push(0xBF81_0000);
    let vert_root = RootBlock::layout(&[], false).unwrap();
    let vert_err = emit_vertex_root(
        &build(&non_compute, false),
        &no_io(),
        &vert_root,
        &[],
        VertexOptions { flip_y: false },
    )
    .unwrap_err();
    assert!(
        matches!(
            vert_err,
            ShaderError::Unsupported {
                what: "lds in non-compute stage",
                ..
            }
        ),
        "{vert_err:?}"
    );
}

#[test]
fn aliased_ds_write_b16_preserves_high_half_address() {
    // Regression test (#484 / P1): when `ds_write_b16 v4, v4` uses `v4` for both
    // `addr` (FULL) and `data` (LO), `HalfLive` must union both roles so
    // `v_cvt_f16_f32 v4, v1` preserves `v4.hi = 0x0001`. Then `addr = 0x0001_4000`
    // is out-of-bounds of 32 KiB LDS and leaves `LDS[0x4000]` untouched (`0xCAFE_BABE`),
    // whereas falsely zeroing `v4.hi` would write `0x4000` to `LDS[0x4000]`.
    const OUT_BASE: u64 = 0x1000_0000;
    let mut words = vec![
        0x7E00_02FF, // v0 = 0x4000
        0x0000_4000,
        0x7E04_02FF, // v2 = 0xCAFE_BABE
        0xCAFE_BABE,
    ];
    words.extend(enc_ds(0x00D, 0, 0, 2, 0, 0, 0, false)); // ds_write_b32 v0, v2 (init LDS[0x4000])
    words.extend([
        0x7E08_02FF, // v_mov_b32 v4, 0x0001_0000 (v4.hi = 1)
        0x0001_0000,
        0x7E02_02F4, // v_mov_b32 v1, 2.0f32
        0x7E08_1501, // v_cvt_f16_f32 v4, v1 (v4.lo = 0x4000, keeps v4.hi = 0x0001)
    ]);
    words.extend(enc_ds(0x01F, 0, 4, 4, 0, 0, 0, false)); // ds_write_b16 v4, v4 (addr=v4, data=v4)
    words.extend(enc_ds(0x036, 3, 0, 0, 0, 0, 0, false)); // ds_read_b32 v3, v0 (read LDS[0x4000])
    words.extend([
        0x7E00_0280, // v0 = 0
        0xDC70_8000, // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000,
    ]);

    let module = emit_compute_with_lds(&build(&words, false), &no_io(), 2, [1, 1, 1], 0x8000)
        .expect("aliased ds_write_b16");
    dump_module("lds_aliased_ds_write_b16_half_live", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv(&module.words, &push, &mut mem);
    assert_eq!(mem[&OUT_BASE], 0xCAFE_BABE);
}

#[test]
fn lds_wrapping_dynamic_address_plus_offset_is_treated_as_oob() {
    // Regression test (gantry#122): dynamic addresses near `u32::MAX` (e.g.
    // `0xFFFF_FFFC` + offset 4 -> 0, `0xFFFF_FFF8` + offset 8 -> 0,
    // `0xFFFF_FFFE` + offset 2 -> 0) must NOT wrap into live workgroup memory.
    // Both stores/atomics (dropped) and loads (return 0, or zero target half
    // for d16) are tested across a 4-lane wave on dword, multi-dword, atomic,
    // subword, and addtid forms, validated with `spirv-val --target-env vulkan1.3`
    // and executed with `eval_spirv_wave`.
    const OUT_BASE: u64 = 0x1000_0000;
    const SENTINEL0: u32 = 0x1111_2222;
    const SENTINEL1: u32 = 0x3333_4444;
    const SENTINEL2: u32 = 0x5555_6666;
    const SENTINEL3: u32 = 0x7777_8888;
    const POISON0: u32 = 0xDEAD_BEEF;
    const POISON1: u32 = 0xBAD0_CAFE;

    let mut words = vec![
        // Lane 0 initializes LDS[0..4] (bytes 0, 4, 8, 12) with sentinels.
        0x7D84_0080u32, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,    // s_and_saveexec_b64 s[12:13], vcc
        0x7E02_0280,    // v_mov_b32 v1, 0
        0x7E04_02FF,
        SENTINEL0, // v2 = SENTINEL0
        0x7E06_02FF,
        SENTINEL1, // v3 = SENTINEL1
        0x7E08_02FF,
        SENTINEL2, // v4 = SENTINEL2
        0x7E0A_02FF,
        SENTINEL3, // v5 = SENTINEL3
    ];
    words.extend(enc_ds(0x00D, 0, 1, 2, 0, 0, 0, false)); // ds_write_b32 LDS[0] = SENTINEL0
    words.extend(enc_ds(0x00D, 0, 1, 3, 0, 4, 0, false)); // ds_write_b32 LDS[4] = SENTINEL1
    words.extend(enc_ds(0x00D, 0, 1, 4, 0, 8, 0, false)); // ds_write_b32 LDS[8] = SENTINEL2
    words.extend(enc_ds(0x00D, 0, 1, 5, 0, 12, 0, false)); // ds_write_b32 LDS[12] = SENTINEL3
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(0xBF8A_0000); // s_barrier

    // Dynamic per-lane addresses:
    // v6 = 0xFFFF_FFFC (wraps to 0 with offset:4, to 4 with offset:8)
    // v7 = 0xFFFF_FFF8 (wraps to 0 with offset:8)
    // v8 = 0xFFFF_FFFE (wraps to 0 with offset:2)
    // v9 = lane == 0 ? 0 : 0xFFFF_FFFC (mixed in-bounds + wrapping lane in one wave)
    words.extend([
        0x7E0C_02FF,
        0xFFFF_FFFC, // v6 = 0xFFFF_FFFC
        0x7E0E_02FF,
        0xFFFF_FFF8, // v7 = 0xFFFF_FFF8
        0x7E10_02FF,
        0xFFFF_FFFE, // v8 = 0xFFFF_FFFE
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0x0212_0C80, // v_cndmask_b32 v9, v6, 0, vcc (wait: src0=0x80=0, src1=v6 -> vcc?v6:0!)
    ]);
    // Fix v9: we want lane 0 -> 0, lanes 1..3 -> v6 (0xFFFF_FFFC).
    // v_cndmask_b32 vdst, src0, vsrc1, vcc computes vcc ? vsrc1 : src0.
    // With v_cmp_ne_u32 vcc, 0, v0 (0x7D8A_0080): lane 0 has vcc=0 -> src0 (0); lanes 1..3 have vcc=1 -> vsrc1 (v6).
    words.pop();
    words.pop();
    words.extend([
        0x7D8A_0080, // v_cmp_ne_u32 vcc, 0, v0
        0x0212_0C80, // v_cndmask_b32 v9, 0, v6, vcc (lane 0: 0, lanes 1..3: 0xFFFF_FFFC)
        0x7E14_02FF,
        POISON0, // v10 = POISON0
        0x7E16_02FF,
        POISON1,     // v11 = POISON1
        0x7E02_0280, // v1 = 0 (all lanes)
    ]);

    // Attempt wrapping stores and atomic across all lanes: ALL must be dropped!
    words.extend(enc_ds(0x00D, 0, 6, 10, 0, 4, 0, false)); // ds_write_b32 v6(0xFFFF_FFFC), v10 offset:4 -> wraps to 0
    words.extend(enc_ds(0x00D, 0, 7, 10, 0, 8, 0, false)); // ds_write_b32 v7(0xFFFF_FFF8), v10 offset:8 -> wraps to 0
    words.extend(enc_ds(0x00D, 0, 6, 10, 0, 8, 0, false)); // ds_write_b32 v6(0xFFFF_FFFC), v10 offset:8 -> wraps to 4
    words.extend(enc_ds(0x04D, 0, 7, 10, 0, 8, 0, false)); // ds_write_b64 v7(0xFFFF_FFF8), v[10:11] offset:8 -> wraps to 0..4
    words.extend(enc_ds(0x01E, 0, 6, 10, 0, 4, 0, false)); // ds_write_b8 v6(0xFFFF_FFFC), v10 offset:4 -> wraps to byte 0
    words.extend(enc_ds(0x01F, 0, 8, 10, 0, 2, 0, false)); // ds_write_b16 v8(0xFFFF_FFFE), v10 offset:2 -> wraps to byte 0
    words.extend(enc_ds(0x01F, 0, 7, 10, 0, 8, 0, false)); // ds_write_b16 v7(0xFFFF_FFF8), v10 offset:8 -> wraps to byte 0
    words.extend(enc_ds(0x020, 12, 6, 10, 0, 4, 0, false)); // ds_add_rtn_u32 v12, v6(0xFFFF_FFFC), v10 offset:4 -> wraps to 0
    words.push(0xBF8A_0000); // s_barrier

    // Attempt wrapping loads: ALL wrapping lanes must observe 0; lane 0 on v9 reads LDS[4] = SENTINEL1.
    words.extend(enc_ds(0x036, 13, 6, 0, 0, 4, 0, false)); // ds_read_b32 v13, v6(0xFFFF_FFFC) offset:4 -> OOB (0)
    words.extend(enc_ds(0x036, 14, 7, 0, 0, 8, 0, false)); // ds_read_b32 v14, v7(0xFFFF_FFF8) offset:8 -> OOB (0)
    words.extend(enc_ds(0x076, 15, 7, 0, 0, 8, 0, false)); // ds_read_b64 v[15:16], v7(0xFFFF_FFF8) offset:8 -> OOB ([0, 0])
    words.extend(enc_ds(0x03A, 17, 6, 0, 0, 4, 0, false)); // ds_read_u8 v17, v6(0xFFFF_FFFC) offset:4 -> OOB (0)
    words.extend(enc_ds(0x03C, 18, 8, 0, 0, 2, 0, false)); // ds_read_u16 v18, v8(0xFFFF_FFFE) offset:2 -> OOB (0)
    words.extend([0x7E26_02FF, 0xAAAA_BBBB]); // v19 = 0xAAAA_BBBB
    words.extend(enc_ds(0x0A7, 19, 7, 0, 0, 8, 0, false)); // ds_read_u16_d16_hi v19, v7(0xFFFF_FFF8) offset:8 -> OOB (0x0000_BBBB)
    words.extend(enc_ds(0x036, 20, 9, 0, 0, 4, 0, false)); // ds_read_b32 v20, v9 offset:4 (lane 0: SENTINEL1, lanes 1..3: 0)

    // Read back LDS[0] and LDS[4] at valid address 0 to confirm no wrapping write/atomic corrupted LDS!
    words.extend(enc_ds(0x036, 21, 1, 0, 0, 0, 0, false)); // ds_read_b32 v21, v1(0) offset:0 (must stay SENTINEL0)
    words.extend(enc_ds(0x036, 22, 1, 0, 0, 4, 0, false)); // ds_read_b32 v22, v1(0) offset:4 (must stay SENTINEL1)

    // Store per-lane results (stride 64 bytes/lane):
    words.extend([
        0x3430_0086, // v_lshlrev_b32 v24, 6, v0
        0xDC70_8000,
        0x0000_0C18, // +0:  v12 (ds_add_rtn_u32 wrapping)
        0xDC70_8004,
        0x0000_0D18, // +4:  v13 (ds_read_b32 0xFFFF_FFFC+4)
        0xDC70_8008,
        0x0000_0E18, // +8:  v14 (ds_read_b32 0xFFFF_FFF8+8)
        0xDC70_800C,
        0x0000_0F18, // +12: v15 (ds_read_b64 lo)
        0xDC70_8010,
        0x0000_1018, // +16: v16 (ds_read_b64 hi)
        0xDC70_8014,
        0x0000_1118, // +20: v17 (ds_read_u8 0xFFFF_FFFC+4)
        0xDC70_8018,
        0x0000_1218, // +24: v18 (ds_read_u16 0xFFFF_FFFE+2)
        0xDC70_801C,
        0x0000_1318, // +28: v19 (ds_read_u16_d16_hi 0xFFFF_FFF8+8)
        0xDC70_8020,
        0x0000_1418, // +32: v20 (mixed lane 0 in-bounds, lanes 1..3 wrap)
        0xDC70_8024,
        0x0000_1518, // +36: v21 (LDS[0] integrity)
        0xDC70_8028,
        0x0000_1618, // +40: v22 (LDS[4] integrity)
        0xBF81_0000, // s_endpgm
    ]);

    let program = build(&words, false);
    let tid = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .expect("tid");
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        ..Io::default()
    };
    let module =
        emit_compute_with_lds(&program, &io, 2, [4, 1, 1], 64).expect("emit lds wrap guard");
    dump_module("lds_wrap_guard", &module.words);
    validate_vulkan_spirv("lds_wrap_guard", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    for lane in 0u32..4 {
        let base = OUT_BASE + u64::from(lane) * 64;
        assert_eq!(mem[&base], 0, "lane {lane}: wrapping ds_add_rtn_u32");
        assert_eq!(mem[&(base + 4)], 0, "lane {lane}: wrapping ds_read_b32 +4");
        assert_eq!(mem[&(base + 8)], 0, "lane {lane}: wrapping ds_read_b32 +8");
        assert_eq!(mem[&(base + 12)], 0, "lane {lane}: wrapping ds_read_b64 lo");
        assert_eq!(mem[&(base + 16)], 0, "lane {lane}: wrapping ds_read_b64 hi");
        assert_eq!(mem[&(base + 20)], 0, "lane {lane}: wrapping ds_read_u8 +4");
        assert_eq!(mem[&(base + 24)], 0, "lane {lane}: wrapping ds_read_u16 +2");
        assert_eq!(
            mem[&(base + 28)],
            0x0000_BBBB,
            "lane {lane}: wrapping ds_read_u16_d16_hi +8"
        );
        let expected_mixed = if lane == 0 { SENTINEL1 } else { 0 };
        assert_eq!(
            mem[&(base + 32)],
            expected_mixed,
            "lane {lane}: mixed valid/wrap ds_read_b32 +4"
        );
        assert_eq!(
            mem[&(base + 36)],
            SENTINEL0,
            "lane {lane}: LDS[0] untouched by wrapping writes/atomic"
        );
        assert_eq!(
            mem[&(base + 40)],
            SENTINEL1,
            "lane {lane}: LDS[4] untouched by wrapping writes"
        );
    }

    // Also verify `ds_write_addtid_b32` / `ds_read_addtid_b32` with `m0 = 0xFFFF_FFFC`
    // cannot wrap into LDS[0] (either via `m0 + 4*lane` for lane 1 or `+ offset:4` for lane 0).
    let mut addtid_words = vec![
        0x7D84_0080u32, // lane 0 initializes LDS[0] = SENTINEL0
        0xBE8C_246A,
        0x7E02_0280,
        0x7E04_02FF,
        SENTINEL0,
    ];
    addtid_words.extend(enc_ds(0x00D, 0, 1, 2, 0, 0, 0, false));
    addtid_words.extend([
        0xBEFE_040C,
        0xBF8A_0000, // s_barrier
        0x7E06_02FF,
        POISON0, // v3 = POISON0
        0xBEFC_03FF,
        0xFFFF_FFFC, // s_mov_b32 m0, 0xFFFF_FFFC
        0xDAC0_0004, // ds_write_addtid_b32 v3 offset:4
        0x0000_0300,
        0xBF8A_0000, // s_barrier
        0xDAC4_0004, // ds_read_addtid_b32 v4 offset:4
        0x0400_0000,
        0x7E02_0280, // v1 = 0
    ]);
    addtid_words.extend(enc_ds(0x036, 5, 1, 0, 0, 0, 0, false)); // ds_read_b32 v5, v1(0)
    addtid_words.extend([
        0x340C_0084, // v_lshlrev_b32 v6, 4, v0
        0xDC70_8000,
        0x0000_0406, // +0: v4 (addtid read)
        0xDC70_8004,
        0x0000_0506, // +4: v5 (LDS[0] integrity)
        0xBF81_0000,
    ]);
    let addtid_prog = build(&addtid_words, false);
    let addtid_tid = addtid_prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .expect("tid");
    let addtid_io = Io {
        inputs: vec![(addtid_tid, crate::io::Input::ThreadIdInGroup(0))],
        ..Io::default()
    };
    let addtid_mod = emit_compute_with_lds(&addtid_prog, &addtid_io, 2, [4, 1, 1], 64)
        .expect("emit addtid wrap guard");
    dump_module("lds_addtid_wrap_guard", &addtid_mod.words);
    validate_vulkan_spirv("lds_addtid_wrap_guard", &addtid_mod.words);
    let mut addtid_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(&addtid_mod.words, &push, 4, &mut addtid_mem);
    for lane in 0u32..4 {
        let base = OUT_BASE + u64::from(lane) * 16;
        assert_eq!(addtid_mem[&base], 0, "lane {lane}: wrapping addtid read");
        assert_eq!(
            addtid_mem[&(base + 4)],
            SENTINEL0,
            "lane {lane}: LDS[0] untouched by wrapping addtid write"
        );
    }

    // Also verify `ds_write_b64` with `data = v255` fails closed instead of
    // panicking/wrapping `reg + w as u8` in `lds_dwords_access`.
    let mut wide_words = vec![0x7E00_0280u32, 0x7E02_0281, 0x7E04_0282];
    wide_words.extend(enc_ds(0x04D, 0, 0, 1, 0, 0, 0, false));
    wide_words.push(0xBF81_0000);
    let mut wide_prog = build(&wide_words, false);
    let v1_val = wide_prog.blocks[0].insts[1].writes[0].1;
    let ds_write = &mut wide_prog.blocks[0].insts[3];
    assert_eq!(ds_write.name(), "ds_write_b64");
    if let Fields::Ds { data, .. } = &mut ds_write.fields {
        data[0] = Operand::Vector {
            reg: 255,
            dwords: 2,
        };
    } else {
        panic!("expected Ds fields");
    }
    ds_write.reads.push((Reg::V(255), v1_val));
    let err = emit_compute_with_lds(&wide_prog, &no_io(), 0, [1, 1, 1], 64).unwrap_err();
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "store value",
                ..
            }
        ),
        "expected Unsupported(store value) for v255 ds_write_b64, got {err:?}"
    );
}

/// Instructions with opcode `op`.
fn operands_of(words: &[u32], op: u32) -> Vec<Vec<u32>> {
    instructions(words)
        .iter()
        .filter(|(found, _)| *found == op)
        .map(|(_, operands)| operands.to_vec())
        .collect()
}

/// The values of the constant ids an instruction takes.
fn u32_values(words: &[u32], ids: &[u32]) -> Vec<u32> {
    let insts = instructions(words);
    let u32_type = type_32(&insts, 21);
    ids.iter()
        .map(|&id| u32_constant_value(&insts, u32_type, id))
        .collect()
}

#[test]
fn s_waitcnt_vscnt_fences_writes_and_the_barrier_after_it_carries_them() {
    // s_waitcnt_vscnt null, 0 ; s_waitcnt 0 ; s_barrier ; s_barrier ; s_endpgm
    let program = build(
        &[
            0xBBFD_0000,
            0xBF8C_0000,
            0xBF8A_0000,
            0xBF8A_0000,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [4, 1, 1]).expect("emit");
    dump_module("vscnt_barrier", &module.words);
    assert!(
        operands_of(&module.words, OP_MEMORY_BARRIER).is_empty(),
        "the barrier carries the fence"
    );
    let barriers: Vec<Vec<u32>> = operands_of(&module.words, OP_CONTROL_BARRIER)
        .iter()
        .map(|b| u32_values(&module.words, b))
        .collect();
    assert_eq!(
        barriers,
        [[2, SCOPE_DEVICE, 0x948], [2, 2, 0x108]],
        "only the one directly after"
    );
}

#[test]
fn s_waitcnt_vscnt_without_a_barrier_is_a_device_fence() {
    // s_waitcnt_vscnt null, 0 (and 3) ; v_mov_b32 v1, 0 ; s_endpgm
    for (word, name) in [(0xBBFD_0000, "vscnt_alone"), (0xBBFD_0003, "vscnt_count")] {
        let program = build(&[word, 0x7E02_0280, 0xBF81_0000], false);
        let module = emit_compute(&program, &no_io(), 0, [4, 1, 1]).expect("emit");
        dump_module(name, &module.words);
        let fences = operands_of(&module.words, OP_MEMORY_BARRIER);
        assert_eq!(fences.len(), 1, "a non-zero count keeps the full fence");
        assert_eq!(u32_values(&module.words, &fences[0]), [SCOPE_DEVICE, 0x848]);
        assert!(operands_of(&module.words, OP_CONTROL_BARRIER).is_empty());
    }
}

#[test]
fn s_waitcnt_vscnt_before_s_endpgm_emits_nothing() {
    // s_waitcnt_vscnt null, 0 ; s_endpgm, against s_endpgm alone
    let module = |words: &[u32]| {
        let program = build(words, false);
        emit_compute(&program, &no_io(), 0, [4, 1, 1]).expect("emit")
    };
    assert_eq!(
        module(&[0xBBFD_0000, 0xBF81_0000]).words,
        module(&[0xBF81_0000]).words
    );
}

#[test]
fn the_other_waits_emit_nothing() {
    // s_waitcnt 0 ; s_waitcnt_vmcnt, _expcnt, _lgkmcnt null, 0 ;
    // s_waitcnt_depctr 0 ; s_barrier ; s_endpgm
    // With no LDS writes/atomics, retained lgkmcnt waits emit no barrier.
    let program = build(
        &[
            0xBF8C_0000,
            0xBC7D_0000,
            0xBCFD_0000,
            0xBD7D_0000,
            0xBFA3_0000,
            0xBF8A_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(Inst::name)
            .collect::<Vec<_>>(),
        ["s_waitcnt", "s_waitcnt_lgkmcnt", "s_barrier", "s_endpgm"]
    );
    let module = emit_compute(&program, &no_io(), 0, [4, 1, 1]).expect("emit");
    assert!(operands_of(&module.words, OP_MEMORY_BARRIER).is_empty());
    let barriers = operands_of(&module.words, OP_CONTROL_BARRIER);
    assert_eq!(barriers.len(), 1);
    assert_eq!(u32_values(&module.words, &barriers[0]), [2, 2, 0x108]);
}

/// Hand-assembled single-wave LDS max reduction using `s_waitcnt lgkmcnt(0)`
/// (no `s_barrier`):
/// lane 0 writes `LDS[0] = 0`, wait, all lanes `ds_max_u32 LDS[0], v0`, wait,
/// lane 0 reads `LDS[0]` and stores it to `s[0:1]`.
fn single_wave_lgkm_wait_reduction_words(wave64: bool, wait_word: u32) -> Vec<u32> {
    let (save_exec, restore_exec) = if wave64 {
        (0xBE8C_246Au32, 0xBEFE_040Cu32) // s_and_saveexec_b64 / s_mov_b64 exec
    } else {
        (0xBE8C_3C6Au32, 0xBEFE_030Cu32) // s_and_saveexec_b32 / s_mov_b32 exec_lo
    };
    let mut words = Vec::new();
    if wave64 {
        // 8x8x1: flatten (tid.x, tid.y) in (v0, v4) into v0 = x | (y << 3).
        words.extend([
            0x3408_0883u32, // v_lshlrev_b32 v4, 3, v4
            0x3800_0104,    // v_or_b32 v0, v4, v0
        ]);
    }
    words.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        save_exec,   // only lane 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000, // ds_write_b32 v1, v1 (LDS[0] = 0)
        0x0000_0101,
        restore_exec, // all lanes active again
        0x7E02_0280,  // v_mov_b32 v1, 0
        wait_word,    // wait for LDS[0] = 0
        0xD820_0000,  // ds_max_u32 v1, v0
        0x0000_0001,
        wait_word,   // wait for all ds_max_u32
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (lane 0)
        0xD8D8_0000, // ds_read_b32 v2, v1
        0x0200_0001,
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000, // global_store_dword v3, v2, s[0:1]
        0x0000_0203,
        0xBF81_0000, // s_endpgm
    ]);
    words
}

fn single_wave_reduction_io(program: &Program, wave64: bool) -> Io {
    let mut io = thread_id_io(program);
    if wave64 {
        let ty = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(4))
            .map(|(_, value)| *value)
            .expect("v4 is thread id y");
        io.inputs.push((ty, crate::io::Input::ThreadIdInGroup(1)));
    }
    io
}

#[test]
fn lds_waitcnt_lgkmcnt_single_wave_reduction_emits_two_subgroup_barriers() {
    for (label, wave64, local_size, wait_word) in [
        ("wave64_8x8x1_lgkm0", true, [8, 8, 1], 0xBF8C_C07Fu32),
        ("wave64_8x8x1_wait0", true, [8, 8, 1], 0xBF8C_0000u32),
        ("wave64_8x8x1_lgkm1", true, [8, 8, 1], 0xBF8C_C17Fu32),
        ("wave64_8x8x1_sopk_lgkm0", true, [8, 8, 1], 0xBD7D_0000u32),
        ("wave32_32x1x1_lgkm0", false, [32, 1, 1], 0xBF8C_C07Fu32),
    ] {
        let words = single_wave_lgkm_wait_reduction_words(wave64, wait_word);
        let program = build(&words, wave64);
        let io = single_wave_reduction_io(&program, wave64);
        let module = emit_compute_with_lds(&program, &io, 2, local_size, 4).expect(label);
        let repeat = emit_compute_with_lds(&program, &io, 2, local_size, 4).expect(label);
        assert_eq!(module.words, repeat.words, "{label}: deterministic output");
        assert_eq!(
            module.required_subgroup_size,
            Some(if wave64 { 64 } else { 32 }),
            "{label}: subgroup barrier pins the wave width"
        );
        validate_vulkan_spirv(label, &module.words);

        let insts = instructions(&module.words);
        let calls: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter(|(_, (op, _))| *op == OP_FUNCTION_CALL)
            .map(|(idx, _)| idx)
            .collect();
        assert_eq!(calls.len(), 4, "{label}: write, max, read, global store");
        let barriers: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter(|(_, (op, _))| *op == OP_CONTROL_BARRIER)
            .map(|(idx, _)| idx)
            .collect();
        assert_eq!(barriers.len(), 2, "{label}: exact two subgroup barriers");
        assert!(
            calls[0] < barriers[0]
                && barriers[0] < calls[1]
                && calls[1] < barriers[1]
                && barriers[1] < calls[2]
                && calls[2] < calls[3],
            "{label}: write, barrier, max, barrier, read, store: {calls:?} {barriers:?}"
        );
        for &b in &barriers {
            assert_eq!(
                u32_values(&module.words, insts[b].1),
                [SCOPE_SUBGROUP, SCOPE_WORKGROUP, 0x108],
                "{label}: OpControlBarrier(Subgroup, Workgroup, AcquireRelease|WorkgroupMemory)"
            );
        }
        assert!(
            operands_of(&module.words, OP_MEMORY_BARRIER).is_empty(),
            "{label}: no stray OpMemoryBarrier"
        );
    }
}

#[test]
fn lds_waitcnt_lgkmcnt_negatives_emit_zero_barriers() {
    // 1. Pure SMEM s_load_dword + s_waitcnt lgkmcnt(0), even with lds_bytes > 0.
    let smem = build(
        &[
            0xF400_0100, // s_load_dword s4, s[0:1], null
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBD7D_0000, // s_waitcnt_lgkmcnt null, 0
            0xBF81_0000,
        ],
        false,
    );
    let smem_mod = emit_compute_with_lds(&smem, &no_io(), 2, [32, 1, 1], 16).expect("smem");
    validate_vulkan_spirv("smem_lgkm_wait", &smem_mod.words);
    assert!(operands_of(&smem_mod.words, OP_CONTROL_BARRIER).is_empty());
    assert_eq!(smem_mod.required_subgroup_size, None);

    // 2. s_waitcnt vmcnt(0) (lgkmcnt == 63) and lgkmcnt(63) and sopk null, 63 after LDS write.
    for (label, wait_word) in [
        ("vmcnt0", 0xBF8C_3F70u32),
        ("lgkm63", 0xBF8C_FF7Fu32),
        ("sopk_lgkm63", 0xBD7D_003Fu32),
    ] {
        let p = build(
            &[
                0x7E02_0280, // v_mov_b32 v1, 0
                0xD834_0000, // ds_write_b32 v1, v1
                0x0000_0101,
                wait_word,
                0xD8D8_0000, // ds_read_b32 v2, v1
                0x0200_0001,
                0xBF81_0000,
            ],
            false,
        );
        let m = emit_compute_with_lds(&p, &no_io(), 0, [32, 1, 1], 4).expect(label);
        validate_vulkan_spirv(label, &m.words);
        assert!(
            operands_of(&m.words, OP_CONTROL_BARRIER).is_empty(),
            "{label}: lgkmcnt == 63 must emit zero barriers"
        );
        assert_eq!(m.required_subgroup_size, None, "{label}");
    }

    // 3. Read-only LDS wait (either no writes at all or after an s_barrier).
    let read_after_barrier = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xD834_0000, // ds_write_b32 v1, v1
            0x0000_0101,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0) -> skipped before s_barrier
            0xBF8A_0000, // s_barrier
            0xD8D8_0000, // ds_read_b32 v2, v1
            0x0200_0001,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0) -> no write since s_barrier
            0xBF81_0000,
        ],
        false,
    );
    let m = emit_compute_with_lds(&read_after_barrier, &no_io(), 0, [32, 1, 1], 4).expect("rab");
    validate_vulkan_spirv("lds_read_after_barrier_wait", &m.words);
    let barriers: Vec<Vec<u32>> = operands_of(&m.words, OP_CONTROL_BARRIER)
        .iter()
        .map(|b| u32_values(&m.words, b))
        .collect();
    assert_eq!(barriers, [[SCOPE_WORKGROUP, SCOPE_WORKGROUP, 0x108]]);
    assert_eq!(m.required_subgroup_size, None);
}

#[test]
fn lds_waitcnt_lgkmcnt_deduplicates_before_barrier_endpgm_and_repeat_waits() {
    // Wait before s_endpgm emits nothing.
    let before_end = build(
        &[
            0x7E02_0280,
            0xD834_0000,
            0x0000_0101,
            0xBF8C_C07F,
            0xBF81_0000,
        ],
        false,
    );
    let m_end = emit_compute_with_lds(&before_end, &no_io(), 0, [32, 1, 1], 4).expect("end");
    validate_vulkan_spirv("lds_wait_before_endpgm", &m_end.words);
    assert!(operands_of(&m_end.words, OP_CONTROL_BARRIER).is_empty());

    // Consecutive waits after LDS write emit only ONE subgroup barrier.
    let double_wait = build(
        &[
            0x7E02_0280,
            0xD834_0000,
            0x0000_0101,
            0xBF8C_C07F,
            0xBF8C_C07F,
            0xBD7D_0000,
            0xD8D8_0000,
            0x0200_0001,
            0xBF81_0000,
        ],
        false,
    );
    let m_dbl = emit_compute_with_lds(&double_wait, &no_io(), 0, [32, 1, 1], 4).expect("dbl");
    validate_vulkan_spirv("lds_double_wait", &m_dbl.words);
    let dbl_barriers: Vec<Vec<u32>> = operands_of(&m_dbl.words, OP_CONTROL_BARRIER)
        .iter()
        .map(|b| u32_values(&m_dbl.words, b))
        .collect();
    assert_eq!(dbl_barriers, [[SCOPE_SUBGROUP, SCOPE_WORKGROUP, 0x108]]);

    // s_waitcnt_vscnt ; s_waitcnt lgkmcnt(0) ; s_barrier with LDS write merges
    // into one [Workgroup, Device, 0x948] barrier.
    let vscnt_lgkm_barrier = build(
        &[
            0x7E02_0280,
            0xD834_0000,
            0x0000_0101,
            0xBBFD_0000, // s_waitcnt_vscnt null, 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0xD8D8_0000,
            0x0200_0001,
            0xBF81_0000,
        ],
        false,
    );
    let m_merged =
        emit_compute_with_lds(&vscnt_lgkm_barrier, &no_io(), 0, [32, 1, 1], 4).expect("merged");
    validate_vulkan_spirv("lds_vscnt_lgkm_barrier", &m_merged.words);
    assert!(operands_of(&m_merged.words, OP_MEMORY_BARRIER).is_empty());
    let merged_barriers: Vec<Vec<u32>> = operands_of(&m_merged.words, OP_CONTROL_BARRIER)
        .iter()
        .map(|b| u32_values(&m_merged.words, b))
        .collect();
    assert_eq!(merged_barriers, [[SCOPE_WORKGROUP, SCOPE_DEVICE, 0x948]]);
}

#[test]
fn lds_waitcnt_lgkmcnt_across_loop_and_back_edge_emits_barrier() {
    // Write inside loop body, wait in successor block.
    let post_loop = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE84_0380, // s_mov_b32 s4, 0
            0xD834_0000, // 8: ds_write_b32 v1, v1
            0x0000_0101,
            0x8004_8104, // s_add_u32 s4, s4, 1
            0xBF07_8304, // s_cmp_lg_u32 s4, 3
            0xBF85_FFFB, // s_cbranch_scc1 -> 8
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xD8D8_0000, // ds_read_b32 v2, v1
            0x0200_0001,
            0xBF81_0000,
        ],
        false,
    );
    let m_post = emit_compute_with_lds(&post_loop, &no_io(), 0, [32, 1, 1], 4).expect("post");
    validate_vulkan_spirv("lds_wait_post_loop", &m_post.words);
    let post_barriers: Vec<Vec<u32>> = operands_of(&m_post.words, OP_CONTROL_BARRIER)
        .iter()
        .map(|b| u32_values(&m_post.words, b))
        .collect();
    assert_eq!(post_barriers, [[SCOPE_SUBGROUP, SCOPE_WORKGROUP, 0x108]]);

    // Wait at top of loop, write after it inside loop (reachable via back-edge).
    let back_edge = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF8C_C07F, // 8: s_waitcnt lgkmcnt(0)
            0xD8D8_0000, // ds_read_b32 v2, v1
            0x0200_0001,
            0xD834_0000, // ds_write_b32 v1, v1
            0x0000_0101,
            0x8004_8104, // s_add_u32 s4, s4, 1
            0xBF07_8304, // s_cmp_lg_u32 s4, 3
            0xBF85_FFF8, // s_cbranch_scc1 -> 8
            0xBF81_0000,
        ],
        false,
    );
    let m_back = emit_compute_with_lds(&back_edge, &no_io(), 0, [32, 1, 1], 4).expect("back");
    validate_vulkan_spirv("lds_wait_loop_back_edge", &m_back.words);
    let back_barriers: Vec<Vec<u32>> = operands_of(&m_back.words, OP_CONTROL_BARRIER)
        .iter()
        .map(|b| u32_values(&m_back.words, b))
        .collect();
    assert_eq!(back_barriers, [[SCOPE_SUBGROUP, SCOPE_WORKGROUP, 0x108]]);
}
