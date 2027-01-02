//! Ballots, mbcnt, readfirstlane/readlane, EXEC masks and DPP.

use super::*;

#[test]
fn a_raw_write_to_vcc_is_refused() {
    // In wave64, `s_mov_b32 vcc_lo, 1` writes only half of VCC, so it stays
    // refused as "raw mask write". (In wave32 it converts bit `lane`.)
    let words = [0xBEEA_0381u32, 0x0204_0300, 0xBF81_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, true, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let error = emit_compute(&program, &io, 0, [1, 1, 1]).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                what: "raw mask write",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_scc_to_vcc_move_is_refused() {
    // s0 = 0 ; s_cmp_eq_u32 s0, 0 ; s_mov_b32 vcc_lo, scc ;
    // v_cndmask_b32 ... The move writes the integer bit pattern 0 or 1
    // into vcc_lo, so only lane 0's mask bit follows SCC; a per-invocation
    // boolean would make every lane select the true source.
    let words = [
        0xBE80_0380u32, // s_mov_b32 s0, 0
        0xBF06_8000,    // s_cmp_eq_u32 s0, 0
        0xBEEA_03FD,    // s_mov_b32 vcc_lo, scc
        0x0204_0300,    // v_cndmask_b32 v2, v0, v1, vcc
        0xBF81_0000,    // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let error = emit_compute(&program, &io, 0, [1, 1, 1]).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                what: "raw mask write",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_scc_to_vcc_64_move_is_refused() {
    // s0 = 0 ; s_cmp_eq_u32 s0, 0 ; s_mov_b64 vcc, scc ; s_endpgm
    // The 64-bit move is refused in general, but a VCC destination must
    // be refused as a whole-mask write even if a 64-bit move is added.
    let words = [
        0xBE80_0380u32, // s_mov_b32 s0, 0
        0xBF06_8000,    // s_cmp_eq_u32 s0, 0
        0xBEEA_04FD,    // s_mov_b64 vcc, scc
        0xBF81_0000,    // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let error = emit_compute(&program, &io, 0, [1, 1, 1]).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                what: "raw mask write",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_cross_half_vcc_move_is_refused() {
    // v0 = 0 ; vcc = (0 == v0) ; s_mov_b32 vcc_lo, vcc_hi ;
    // v_cndmask_b32 ... In wave64 the move takes lanes 32-63's mask bits,
    // not a copy of every invocation's boolean.
    let words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0
        0xBEEA_036B,    // s_mov_b32 vcc_lo, vcc_hi
        0x0204_0300,    // v_cndmask_b32 v2, v0, v1, vcc
        0xBF81_0000,    // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, true, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let error = emit_compute(&program, &io, 0, [1, 1, 1]).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                what: "raw mask write",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_vccz_operand_is_refused() {
    // v0 = 0 ; vcc = (0 == v0) ; s0 = vccz
    // vccz is "the whole mask is zero", not this invocation's bit.
    let words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0
        0xBE80_03FB,    // s_mov_b32 s0, vccz
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let error = emit_compute(&program, &io, 0, [1, 1, 1]).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                what: "mask flag operand",
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_compare_into_an_ordinary_sgpr_is_refused() {
    // v_cmp_eq_u32 s[2:3], 0, 0 ; v_mov_b32 v0, 0 ; v_add_nc_u32 v0, s2, v0
    // A VOP3 compare's aligned SGPR pair destination is a wave mask, so reading
    // its low dword as an ordinary integer via v_add_nc_u32 is refused.
    let words = [
        0xD4C2_0002u32, // v_cmp_eq_u32 s[2:3], 0, 0
        0x0001_0080,    // src0 = 0, src1 = 0
        0x7E00_0280,    // v_mov_b32 v0, 0
        0x4A00_0002,    // v_add_nc_u32 v0, s2, v0
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, true, 256).expect("decode");
    assert_eq!(compute_refusal(&program, 0), "raw mask read");

    // Wave64 odd and special destinations remain refused with "compare destination"
    // (wave32 allows odd SGPRs 0..=105 and VCC_LO = 106).
    for (vdst, wave64) in [
        (3u32, true), // s3 in wave64 (unaligned)
        (107, false), // vcc_hi
        (107, true),
        (108, false), // ttmp0
        (108, true),
        (124, false), // m0
        (124, true),
        (126, false), // exec
        (126, true),
        (127, false), // exec_hi (wave64 is out-of-bounds register range)
    ] {
        let bad = build(&[0xD4C2_0000 | vdst, 0x0001_0080, 0xBF81_0000], wave64);
        assert_eq!(
            compute_refusal(&bad, 0),
            "compare destination",
            "vdst={vdst} wave64={wave64}"
        );
    }
}

#[test]
fn scalar_alu_into_exec_is_refused_and_vcc_lowers() {
    // s_add_u32 exec_lo, 1, 1 ; s_endpgm stays refused as "raw mask write".
    let words = [0x807E_8181u32, 0xBF81_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let error = emit_compute(&program, &io, 0, [1, 1, 1]).unwrap_err();
    assert!(
        matches!(
            error,
            ShaderError::Unsupported {
                what: "write to exec",
                ..
            }
        ),
        "{error:?}"
    );
    // s_add_u32 vcc_lo, 1, 1 ; s_endpgm lowers cleanly as ordinary scalar (#486).
    let vcc_words = [0x806A_8181u32, 0xBF81_0000];
    let vcc_code: Vec<u8> = vcc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let vcc_prog = crate::ir::build(&vcc_code, false, 256).expect("decode");
    emit_compute(&vcc_prog, &io, 0, [1, 1, 1]).expect("s_add_u32 vcc_lo");
}

#[test]
fn a_vector_compare_writes_exec() {
    // v_cmpx_eq_u32 0, v0 ; v_mov_b32 v1, 7 ; s_endpgm
    let compare = 0x7DA4_0080;
    for wave64 in [false, true] {
        let program = build(
            &[
                compare,
                0x7E02_0287,
                0xD760_0004, // v_readlane_b32 s4, v1, 9 (observes inactive lane)
                (0x89 << 9) | 257,
                0xDC70_8000,
                0x0000_0100,
                0xBF81_0000,
            ],
            wave64,
        );
        let instruction = &program.blocks[0].insts[0];
        assert_eq!(instruction.name(), "v_cmpx_eq_u32");
        assert!(instruction.write(Reg::S(crate::ir::EXEC)).is_some());
        assert_eq!(
            instruction.write(Reg::S(crate::ir::EXEC + 1)).is_some(),
            wave64
        );
        let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
        let ops = opcodes(&module.words);
        assert!(ops.contains(&OP_I_EQUAL), "the compare");
        assert!(ops.contains(&OP_SELECT), "the masked v1 write");
    }
}

#[test]
fn mask_pair_operations_lower_to_logical_ops() {
    // v_cmp_eq_u32 vcc, 0, v0 ; <op on exec and vcc> ; s_endpgm
    for (word, name, opcode) in [
        (0x87FE_6A7E, "s_and_b64", OP_LOGICAL_AND),
        (0x88FE_6A7E, "s_or_b64", OP_LOGICAL_OR),
        // SPIR-V has no logical xor; `a != b` is one.
        (0x89FE_6A7E, "s_xor_b64", OP_LOGICAL_NOT_EQUAL),
        (0xBEFE_086A, "s_not_b64", OP_LOGICAL_NOT),
    ] {
        let program = build(&[0x7D84_0080, word, 0xBF81_0000], false);
        assert_eq!(program.blocks[0].insts[1].name(), name);
        // No store follows this snippet, so disable dead-pure pruning to inspect the lowering.
        crate::spirv::prune::KEEP_DEAD_PHIS.set(true);
        let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]);
        crate::spirv::prune::KEEP_DEAD_PHIS.set(false);
        let module = module.expect("emit");
        assert!(
            opcodes(&module.words).contains(&opcode),
            "{name} does not lower to {opcode}"
        );
    }
}

#[test]
fn saveexec_saves_the_mask_and_writes_exec() {
    // v_cmp_eq_u32 vcc, 0, v0 ; s_and_saveexec_b32/b64 s12, vcc ; s_endpgm
    for (word, name) in [
        (0xBE8C_246A, "s_and_saveexec_b64"),
        (0xBE8C_3C6A, "s_and_saveexec_b32"),
    ] {
        let program = build(&[0x7D84_0080, word, 0xBF81_0000], false);
        let instruction = &program.blocks[0].insts[1];
        assert_eq!(instruction.name(), name);
        assert!(instruction.write(Reg::S(crate::ir::EXEC)).is_some());
        // No store follows this snippet, so disable dead-pure pruning to inspect the lowering.
        crate::spirv::prune::KEEP_DEAD_PHIS.set(true);
        let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]);
        crate::spirv::prune::KEEP_DEAD_PHIS.set(false);
        let module = module.expect("emit");
        assert!(opcodes(&module.words).contains(&OP_LOGICAL_AND));
    }
}

#[test]
fn a_wave64_b32_saveexec_is_refused() {
    // v_cmp_eq_u32 vcc, 0, v0 ; s_and_saveexec_b32 s12, vcc ; s_endpgm
    // The b32 form leaves exec_hi untouched, which one boolean cannot hold.
    let program = build(&[0x7D84_0080, 0xBE8C_3C6A, 0xBF81_0000], true);
    assert_eq!(compute_refusal(&program, 0), "wave64 saveexec b32");
}

#[test]
fn a_high_mask_half_is_refused_as_a_b32_saveexec_source() {
    // s_mov_b64 s[12:13], exec ; s_and_saveexec_b32 s14, s13 ; s_endpgm
    // s13 is the saved high half: zero in wave32, not the mask.
    let program = build(&[0xBE8C_047E, 0xBE8E_3C0D, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "saveexec source");
}

#[test]
fn a_high_vcc_or_exec_half_is_refused_as_a_b32_saveexec_source() {
    // s_mov_b64 vcc, exec ; s_and_saveexec_b32 s14, vcc_hi ; s_endpgm
    let program = build(&[0xBEEA_047E, 0xBE8E_3C6B, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "saveexec source");
    // v_cmpx_eq_u32 0, v0 ; s_and_saveexec_b32 s14, exec_hi ; s_endpgm
    let program = build(&[0x7DA4_0080, 0xBE8E_3C7F, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "saveexec source");
}

#[test]
fn a_pair_starting_at_a_high_mask_half_is_refused() {
    // s_mov_b64 s[12:13], exec ; s_mov_b64 s[14:15], exec ;
    // s_and_b64 s[16:17], s[13:14], exec ; s_endpgm
    let program = build(&[0xBE8C_047E, 0xBE8E_047E, 0x8790_7E0D, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "s_and_b64");
}

#[test]
fn a_low_mask_half_is_a_valid_b32_saveexec_source() {
    // s_mov_b64 s[12:13], exec ; s_and_saveexec_b32 s14, s12 ; s_endpgm
    let program = build(&[0xBE8C_047E, 0xBE8E_3C0C, 0xBF81_0000], false);
    emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
}

#[test]
fn a_mask_pair_move_round_trips() {
    // v_cmp_eq_u32 vcc, 0, v0 ; s_mov_b64 s[12:13], exec ;
    // s_mov_b64 exec, s[12:13] ; s_endpgm
    let program = build(&[0x7D84_0080, 0xBE8C_047E, 0xBEFE_040C, 0xBF81_0000], false);
    assert_eq!(program.blocks[0].insts[1].name(), "s_mov_b64");
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    validate_vulkan_spirv("mask_pair_move_round_trips", &module.words);
    let copies = opcodes(&module.words)
        .iter()
        .filter(|&&op| op == OP_COPY_OBJECT)
        .count();
    assert_eq!(
        copies, 0,
        "save, restore, and undecorated entry EXEC copies are elided: {copies}"
    );
}

#[test]
fn wave64_exec_is_one_boolean_in_two_dwords() {
    // v_cmpx_eq_u32 0, v0 ; s_cbranch_execz +1 ; s_endpgm ; s_endpgm
    let program = build(&[0x7DA4_0080, 0xBF88_0001, 0xBF81_0000, 0xBF81_0000], true);
    let compare = &program.blocks[0].insts[0];
    assert_eq!(compare.writes.len(), 2, "exec_lo and exec_hi");
    assert!(compare.writes.iter().all(|(reg, _)| is_exec_reg(*reg)));
    emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
}

#[test]
fn a_shift_under_exec_selects_its_result() {
    // v_cmpx_eq_u32 0, v0 ; v_lshlrev_b32 v6, 33, v7 ; s_endpgm
    // The shift's own result is a temporary; the masked write selects it
    // into v6. (The shift, sin/cos and saturating-convert arms write their
    // own result, so they must write the temporary, not the slot.)
    let program = build(
        &[
            0x7DA4_0080,
            0x340C_0EA1,
            0xD760_0004, // v_readlane_b32 s4, v6, 9 (observes inactive lane)
            (0x89 << 9) | 262,
            0xDC70_8000,
            0x0000_0600,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[1].name(), "v_lshlrev_b32");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let mut shift_result = None;
    let mut selected = Vec::new();
    let mut index = 5;
    while index < module.words.len() {
        let word = module.words[index];
        let count = (word >> 16) as usize;
        let op = word & 0xffff;
        if op == 196 && module.words[index + 1] == u32_type {
            shift_result = Some(module.words[index + 2]);
        }
        if op == OP_SELECT {
            selected.push(module.words[index + 4]);
        }
        index += count;
    }
    let shift_result = shift_result.expect("OpShiftLeftLogical");
    assert!(
        selected.contains(&shift_result),
        "no select consumes the shift result; selected {selected:?}, shift wrote {shift_result}"
    );
}

#[test]
fn a_64_bit_pair_move_that_is_not_a_mask_lowers_and_partial_mask_stays_refused() {
    // s_mov_b64 s[4:5], s[0:1] ; s_endpgm: non-mask 64-bit integer SGPR pair
    // move lowers cleanly without subgroup operations (#442).
    let program = build(&[0xBE84_0400, 0xBF81_0000], false);
    emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("non-mask integer s_mov_b64 (#442)");
    // Reading from vcc_hi (s107) remains refused by name.
    let bad = build(&[0xBE84_046B, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&bad, 8), "s_mov_b64");
    // s_and_b64 s[4:5], s[0:1], s[2:3] is the integer-pair form and emits.
    let program = build(&[0x8784_0200, 0xBF81_0000], false);
    emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("integer-pair s_and_b64 (#379)");
}

#[test]
fn a_vcc_compare_under_exec_zeroes_inactive_lanes() {
    // v_cmpx_eq_u32 0, v0 ; v_cmp_eq_u32 vcc, 0, v1 ; s_endpgm
    // Per RDNA2 ISA, v_cmp_* under narrowed EXEC zeroes inactive lanes instead
    // of reading or preserving the prior VCC bits.
    let ir_only = build(&[0x7DA4_0080, 0x7D84_0280, 0xBF81_0000], false);
    assert_eq!(ir_only.blocks[0].insts[1].name(), "v_cmp_eq_u32");
    assert!(
        !ir_only
            .inputs
            .iter()
            .any(|(reg, _)| *reg == Reg::S(crate::ir::VCC)),
        "v_cmp_* must not read the VCC it overwrites"
    );
    let emitted_ir_only = emit_compute(&ir_only, &no_io(), 0, [1, 1, 1]).expect("emit");
    dump_module("vcc_compare_under_exec_zeroes", &emitted_ir_only.words);

    // Preload VCC to all-true, narrow EXEC to lanes 0..2, run v_cmp_eq_u32 vcc,
    // restore EXEC, and verify via the interpreter that inactive lanes 2..4
    // were forced to 0 instead of preserving the prior true VCC bit.
    let words = [
        0x7E02_0280u32, // v_mov_b32 v1, 0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7E06_0281,    // v_mov_b32 v3, 1
        0x7D84_0280,    // v_cmp_eq_u32 vcc, 0, v1  (preload all-1s vcc)
        0xBE8C_047E,    // s_mov_b64 s[12:13], exec
        0x7DA8_0082,    // v_cmpx_gt_u32 2, v0       (active iff v0 < 2)
        0x7D84_0280,    // v_cmp_eq_u32 vcc, 0, v1
        0xBEFE_040C,    // s_mov_b64 exec, s[12:13]
        0x0208_0702,    // v_cndmask_b32 v4, v2, v3, vcc
        0x3400_0082,    // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000,    // global_store_dword v0, v4, s[0:1]
        0x0000_0400,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let wave_width = if wave64 { 64 } else { 32 };
        let program = build(&words, wave64);
        let module =
            emit_compute(&program, &thread_id_io(&program), 2, [wave_width, 1, 1]).expect("emit");
        dump_module(
            &format!("vcc_cmp_exec_zero_eval_w64_{wave64}"),
            &module.words,
        );
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0], 4, &mut mem);
        let got: Vec<u32> = (0..4).map(|lane| mem[&(0x1000 + lane * 4)]).collect();
        assert_eq!(got, [1, 1, 0, 0], "w64={wave64}");
    }
}

#[test]
fn a_saved_mask_dword_is_refused() {
    // s_mov_b64 s[12:13], exec ; v_mov_b32 v0, 0 ; v_add_nc_u32 v0, s12, v0 ; s_endpgm
    // s12 holds a wave-wide bitmask on the hardware, not one boolean.
    let program = build(&[0xBE8C_047E, 0x7E00_0280, 0x4A00_000C, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "raw mask read");
}

#[test]
fn a_saved_mask_pointer_operand_is_refused() {
    // s_mov_b64 s[12:13], exec ; s_load_dword s4, s[12:13], 0 ; s_endpgm
    // Mask dwords as memory/pointer operands stay refused as "raw mask read".
    let program = build(&[0xBE8C_047E, 0xF400_0106, 0xFA00_0000, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "raw mask read");
}

#[test]
fn a_mask_join_with_a_dword_ballots_the_mask_arm() {
    // if (s0 == 0) s[2:3] = exec else s2 = 5 ; v0 = s2
    // The join mixes a mask pair with an integer (#379): the mask arm
    // reaches the integer phi as its packed lane bits (one ballot), so the
    // program emits and the dword read is exact.
    let program = build(
        &[
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF85_0002, // s_cbranch_scc1 -> 16
            0xBE82_047E, // s_mov_b64 s[2:3], exec
            0xBF82_0001, // s_branch -> 20
            0xBE82_0385, // 16: s_mov_b32 s2, 5
            0x7E00_0202, // 20: v_mov_b32 v0, s2
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("phi mask join emits (#379)");
}

#[test]
fn an_exec_restore_observed_after_the_guard_emits() {
    // The execguard words plus `v_mov_b32 v2, 1` after the merge. The branch
    // is uniform, so every invocation runs the restore; the merge's EXEC phi
    // is the restored wave mask, and both the store and the v2 write use it.
    let program = build(
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz -> 44
            0x7E02_0287, // 20: v_mov_b32 v1, 7
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0x7E02_0289, // v_mov_b32 v1, 9
            0x7DA4_0084, // v_cmpx_eq_u32 4, v0
            0x7E02_028B, // v_mov_b32 v1, 11
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0x7E04_0281, // 52: v_mov_b32 v2, 1 (uses the merged EXEC)
            0xD760_0004, // 56: v_readlane_b32 s4, v2, 9 (observes inactive lane)
            (0x89 << 9) | 258,
            0xDC70_8000, // 64: global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // 72: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_restore_observed_after_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2, "two guarded store calls");
    let guard = calls[0][5];
    assert!(
        defined_by(&insts, OP_PHI, guard).is_some(),
        "the store guard is the merge's EXEC phi"
    );
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_SELECT && operands[2] == guard),
        "the post-merge VGPR write uses the same restored mask"
    );
}

#[test]
fn a_scalar_write_observed_after_the_guard_emits() {
    // saved = exec ; s4 = 7 ; exec = (v0 == 0) ; if (!exec) skip ;
    // s4 = 9 ; exec = saved ; v1 = s4
    // The branch is uniform, so the wave runs the s4 write in the arm it
    // takes; the merge's s4 phi is the value every invocation observes.
    let program = build(
        &[
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xBE84_0387, // s_mov_b32 s4, 7
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xBF88_0001, // s_cbranch_execz -> 20
            0xBE84_0389, // 16: s_mov_b32 s4, 9
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x7E02_0204, // v_mov_b32 v1, s4
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_scalar_observed_after_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_PHI && operands[0] == u32_type)
            .count(),
        1,
        "the merge carries the s4 phi"
    );
}

#[test]
fn a_scalar_vcc_write_observed_after_the_guard_emits() {
    // saved = exec ; vcc = (0 == v0) ; exec = (v0 == 0) ; if (!exec) skip ;
    // vcc = saved ; exec = saved ; v1 = vcc ? v0 : v0
    // `s_mov_b64 vcc, s[12:13]` is a lane-bit copy, exact once the branch is
    // uniform; the merge's VCC phi names the wave's value.
    let program = build(
        &[
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7D84_0080, // 4: v_cmp_eq_u32 vcc, 0, v0
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF88_0001, // 12: s_cbranch_execz -> 20
            0xBEEA_040C, // 16: s_mov_b64 vcc, s[12:13]
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x0202_0100, // 24: v_cndmask_b32 v1, v0, v0, vcc
            0xDC70_8000, // global_store_dword v0, v1, s[0:1] (observe v1)
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_scalar_vcc_after_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let bool_type = bool_type_id(&insts);
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_PHI && operands[0] == bool_type),
        "the merge carries the VCC phi"
    );
}

#[test]
fn a_mask_restore_consumed_inside_the_guard_emits() {
    // v1 = 0 ; saved = exec ; exec = (v0 == 0) ; if (!exec) skip ;
    // exec = saved ; v1 = 9 ; store v1
    // The uniform branch means the whole wave runs the restore, so the store
    // is predicated on each invocation's revived lane bit.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // 4: s_mov_b64 s[12:13], exec
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF88_0002, // 12: s_cbranch_execz -> 24
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 20: v_mov_b32 v1, 9
            0xDC70_8000, // 24: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 32: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_restore_store_in_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    assert!(
        defined_by(&insts, OP_PHI, calls[0][5]).is_some(),
        "the store guard is the merge's restored EXEC phi"
    );
}

#[test]
fn a_scalar_vcc_write_hidden_by_a_compare_emits() {
    // vcc = (0 == v0) ; saved = exec ; exec = (v0 == 0) ; if (!exec) skip ;
    // vcc = saved ; vcc = (0 == v0) ; exec = saved ; v1 = vcc ? v0 : v0
    // The compare preserves the inactive lanes' VCC bit; with a uniform branch
    // those lanes ran the scalar move, so the per-invocation model is exact.
    let program = build(
        &[
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7D84_0080, // 4: v_cmp_eq_u32 vcc, 0, v0
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF88_0002, // 12: s_cbranch_execz -> 24
            0xBEEA_040C, // 16: s_mov_b64 vcc, s[12:13]
            0x7D84_0080, // 20: v_cmp_eq_u32 vcc, 0, v0
            0xBEFE_040C, // 24: s_mov_b64 exec, s[12:13]
            0x0202_0100, // 28: v_cndmask_b32 v1, v0, v0, vcc
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    dump_module("exec_vcc_hidden_by_compare", &module.words);
    assert_wave_branch(&module);
}

#[test]
fn a_zero_exec_arm_restore_emits() {
    // v1 = 0 ; saved = exec ; exec = (v0 == 0) ;
    // if (exec) skip ; exec = saved ; v1 = 9 ; store v1
    // With a uniform branch the wave with a nonzero mask skips the restore and
    // stores 0 through its mask; the empty wave takes the restore and stores 9
    // for the revived lanes. The merge's EXEC phi is the one arm's mask.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // 4: s_mov_b64 s[12:13], exec
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF89_0002, // 12: s_cbranch_execnz -> 24
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 20: v_mov_b32 v1, 9
            0xDC70_8000, // 24: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 32: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_zero_exec_arm_restore", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    assert!(
        defined_by(&insts, OP_PHI, calls[0][5]).is_some(),
        "the store guard is the merge's EXEC phi"
    );
}

#[test]
fn a_restore_after_a_terminal_exec_guard_emits() {
    // v1 = 0 ; saved = exec ; exec = (v0 == 0) ; if (!exec) return ;
    // exec = saved ; v1 = 9 ; store v1
    // The wave with a nonzero mask does not take the early out; the restore
    // runs for the whole wave and the store is predicated on the revived bits.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8C_047E, // 4: s_mov_b64 s[12:13], exec
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF88_0005, // 12: s_cbranch_execz -> 36
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 20: v_mov_b32 v1, 9
            0xDC70_8000, // 24: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 32: s_endpgm (continuing arm)
            0xBF81_0000, // 36: s_endpgm (the early-out)
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_restore_after_terminal_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    assert!(
        defined_by(&insts, OP_COPY_OBJECT, calls[0][5]).is_some()
            || defined_by(&insts, OP_PHI, calls[0][5]).is_some()
            || insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&calls[0][5])),
        "the store guard is the restored lane bit"
    );
}

#[test]
fn a_restored_mask_consumed_by_a_vgpr_in_the_terminal_arm_emits() {
    // if (!exec) { exec = saved ; v1 = 5 ; return } ; v1 = 9 ; end
    // The uniform branch and the restore make the terminal arm's v1 write
    // equivalent to the hardware's wave-wide execution with revived lanes.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz -> 40
            0x7E02_0289, // 16: v_mov_b32 v1, 9 (under narrowed EXEC)
            0xD760_0004, // 20: v_readlane_b32 s4, v1, 9 (observes inactive lane)
            (0x89 << 9) | 257,
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF82_0005, // 36: s_branch -> 60
            0xBEFE_040C, // 32: s_mov_b64 exec, s[12:13]
            0x7E02_0285, // 36: v_mov_b32 v1, 5
            0xDC70_8000, // 40: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 48: s_endpgm
            0xBF80_0000, // 52: s_nop
            0xBF81_0000, // 56: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_terminal_arm_vgpr", &module.words);
    assert_wave_branch(&module);
    assert!(
        opcodes(&module.words).contains(&OP_SELECT),
        "the v1 write stays masked"
    );
}

#[test]
fn a_nested_restore_inside_the_guarded_body_emits() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
    //   saved2 = exec ; exec &= (v0 < 4) ; v1 = 7 ;
    //   exec = saved2 ; v1 = 9 ; store v1
    // #59 shape 4. The inner restore widens EXEC back to the body's incoming
    // mask; every invocation runs it under the uniform guard, so the v1 write
    // and the store are exact.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0007, // s_cbranch_execz -> 44
            0x7D88_0084, // 16: v_cmp_gt_u32 vcc, 4, v0
            0xBE8E_246A, // 20: s_and_saveexec_b64 s[14:15], vcc
            0x7E02_0287, // 24: v_mov_b32 v1, 7
            0xBEFE_040E, // 28: s_mov_b64 exec, s[14:15]
            0x7E02_0289, // 32: v_mov_b32 v1, 9
            0xBF82_0001, // 36: s_branch -> 44
            0xBF80_0000, // 40: s_nop
            0xBEFE_040C, // 44: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 48: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 56: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_nested_restore", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    assert!(
        defined_by(&insts, OP_COPY_OBJECT, calls[0][5]).is_some()
            || defined_by(&insts, OP_PHI, calls[0][5]).is_some()
            || insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&calls[0][5])),
        "the store guard is the restored outer mask"
    );
}

#[test]
fn a_mask_narrowed_widened_and_narrowed_structures() {
    // vcc = (v0 < 8) ; saved = exec ; exec &= vcc ; exec &= (v0 == 0) ;
    // v1 = 7 ; exec = saved ; exec &= (v0 == 4) ; v1 = 9 ; store v1
    // Straight-line narrowing, a full restore, then another narrowing: the
    // last compare is the store's guard and only lane 1 stores.
    let module = emitted(
        "exec_narrow_widen_narrow",
        &[
            0x7E02_0280, // 0: v_mov_b32 v1, 0
            0x7D88_0088, // 4: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 8: s_and_saveexec_b64 s[12:13], vcc
            0x7DA4_0080, // 12: v_cmpx_eq_u32 0, v0
            0x7E02_0287, // 16: v_mov_b32 v1, 7
            0xD760_0004, // 20: v_readlane_b32 s4, v1, 9 (observes inactive lane)
            (0x89 << 9) | 257,
            0xBEFE_040C, // 28: s_mov_b64 exec, s[12:13]
            0x7DA4_0084, // 24: v_cmpx_eq_u32 4, v0
            0x7E02_0289, // 28: v_mov_b32 v1, 9
            0xDC70_8000, // 32: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 40: s_endpgm
        ],
        0,
        1,
    );
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    let guard = calls[0][5];
    let and = defined_by(&insts, OP_LOGICAL_AND, guard).expect("the store guard");
    assert!(
        defined_by(&insts, OP_I_EQUAL, and[3]).is_some(),
        "the last v_cmpx is the guard"
    );
    // The first v_cmpx's result is the condition of the v1 select before the
    // restore, so the widening restore sits between two narrowings.
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_SELECT
            && operands[2] != guard
            && defined_by(&insts, OP_LOGICAL_AND, operands[2]).is_some()),
        "the first narrowing is still consumed"
    );
}

#[test]
fn vcc_taint_through_a_phi_emits() {
    // vcc = (0 == v0) ; saved = exec ; exec = (0 == v0) ; if (!exec) skip ;
    //   if (s0 == 0) vcc = saved else vcc = saved ; v1 = vcc ? v0 : v0
    // Both inner arms write VCC with a lane-bit copy; with a uniform outer
    // branch every invocation runs the arm the wave took, so the phi is exact.
    let program = build(
        &[
            0xBE8C_047E, // 0: s_mov_b64 s[12:13], exec
            0x7D84_0080, // 4: v_cmp_eq_u32 vcc, 0, v0
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF88_0007, // 12: s_cbranch_execz -> 44
            0xBF06_8000, // 16: s_cmp_eq_u32 s0, 0
            0xBF85_0002, // 20: s_cbranch_scc1 -> 32
            0xBEEA_040C, // 24: s_mov_b64 vcc, s[12:13]
            0xBF82_0001, // 28: s_branch -> 36
            0xBEEA_040C, // 32: s_mov_b64 vcc, s[12:13]
            0xBE84_0380, // 36: s_mov_b32 s4, 0
            0xBF80_0000, // 40: s_nop
            0x0202_0100, // 44: v_cndmask_b32 v1, v0, v0, vcc
            0xDC70_8000, // global_store_dword v0, v1, s[0:1] (observe v1)
            0x0000_0100,
            0xBF81_0000, // 48: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_vcc_taint_phi", &module.words);
    assert_wave_branch(&module);
    assert!(
        opcodes(&module.words).contains(&OP_PHI),
        "the VCC/VGPR merges stay"
    );
}

#[test]
fn vcc_taint_through_a_loop_carried_value_emits() {
    // vcc = (0 == v0) ; saved = exec ; exec = (0 == v0) ;
    // while (exec) { vcc = saved } ; exec = saved ; v1 = vcc ? v0 : v0
    // The VCC header phi carries the lane-bit copy out of the loop; the loop
    // branch is the ballot zero test, so every invocation iterates together.
    let program = build(
        &[
            0xBE8C_047E, // 0: s_mov_b64 s[12:13], exec
            0x7D84_0080, // 4: v_cmp_eq_u32 vcc, 0, v0
            0x7DA4_0080, // 8: v_cmpx_eq_u32 0, v0
            0xBF89_0001, // 12: s_cbranch_execnz -> 20
            0xBF82_0002, // 16: s_branch -> 28
            0xBEEA_040C, // 20: s_mov_b64 vcc, s[12:13]
            0xBF82_FFFC, // 24: s_branch -> 12
            0xBEFE_040C, // 28: s_mov_b64 exec, s[12:13]
            0x0202_0100, // 32: v_cndmask_b32 v1, v0, v0, vcc
            0xBF81_0000, // 36: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_vcc_taint_loop", &module.words);
    assert_wave_branch(&module);
    assert_eq!(
        opcodes(&module.words)
            .iter()
            .filter(|&&op| op == OP_LOOP_MERGE)
            .count(),
        1,
        "the mask loop stays structured"
    );
}

#[test]
fn high_mask_halves_and_cross_half_moves_are_refused() {
    // saved = exec ; exec = s[13:14]: a b64 pair starting in the saved high
    // half (zero in wave32, the other lane half in wave64) is not a mask.
    let program = build(&[0xBE8C_047E, 0xBEFE_040D, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "s_mov_b64");

    // s_mov_b32 exec_hi, 0: the high EXEC dword is not a per-invocation bool.
    let program = build(&[0xBEFF_0380, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "write to exec");

    // v_mov_b32 v1, 0 ; v_add_nc_u32 v1, exec_hi, v1: a raw mask dword, not a value.
    let program = build(&[0x7E02_0280, 0x4A02_027F, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "raw mask read");

    // v0 = 0 ; vcc = (0 == v0) ; v_mov_b32 v1, 0 ; v_add_nc_u32 v1, vcc_hi, v1:
    // lane 32-63's bits (wave64 defines the high half), not this invocation's.
    let program = build(
        &[
            0x7E00_0280,
            0x7D84_0080,
            0x7E02_0280,
            0x4A02_026B,
            0xBF81_0000,
        ],
        true,
    );
    assert_eq!(compute_refusal(&program, 0), "raw mask read");

    // Wave32 s_mov_b32 vcc_hi, s0 lowers as ordinary Ty::U32 (#486), while
    // cross-half vcc_lo <-> vcc_hi stays refused as "raw mask write".
    let program = build(&[0xBEEB_0300, 0xBF81_0000], false);
    emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("wave32 vcc_hi u32 move");
    let cross = build(&[0xBEEA_036B, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&cross, 0), "raw mask write");
}

#[test]
fn execwave_demo_cases_emit_and_predicate_the_store() {
    for (name, words) in EXECWAVE_CASES {
        let program = build(words, false);
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, value)| *value)
            .expect("thread id");
        let io = Io {
            inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute(&program, &io, 2, [4, 1, 1])
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        dump_module(
            &format!(
                "execwave_{}",
                name.split_whitespace().next().expect("case id")
            ),
            &module.words,
        );
        assert_eq!(module.required_subgroup_size, Some(32), "{name}");
        assert_wave_branch(&module);
        let insts = instructions(&module.words);
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
            2,
            "{name}: the guarded-store helper and main"
        );
        let calls = function_calls(&insts);
        // W2 has a store in each arm; the others have one. Both calls share
        // the one guarded-store helper, so the module has one OpStore.
        assert!(
            matches!(calls.len(), 1 | 2),
            "{name}: one store per written arm"
        );
        assert_eq!(
            insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
            1,
            "{name}: the helper holds the only store"
        );
        let guard = calls[0][5];
        assert!(
            defined_by(&insts, OP_PHI, guard).is_some()
                || defined_by(&insts, OP_COPY_OBJECT, guard).is_some()
                || insts
                    .iter()
                    .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&guard)),
            "{name}: the store guard is the restored/merge lane bit"
        );
        if name.starts_with("W5") {
            let phi = defined_by(&insts, OP_PHI, guard)
                .expect("W5's store guard is the merge's EXEC phi");
            assert_eq!(phi.len(), 6, "W5: one EXEC argument per arm");
            assert_ne!(phi[2], phi[4], "W5: the arms narrow to different masks");
        }
    }
}

#[test]
fn only_exec_branches_request_a_subgroup_size() {
    // A wave64 EXEC branch requests the 64-lane width, not the default.
    let program = build(&[0x7DA4_0080, 0xBF88_0001, 0xBF81_0000, 0xBF81_0000], true);
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    assert_eq!(module.required_subgroup_size, Some(64));
    assert_wave_branch(&module);

    // A scalar branch loop has no wave decision: no ballot, no request, so it
    // stays lane-local and runs at the device default.
    let program = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_8104, // 4: s_add_u32 s4, s4, 1
            0xBF07_8404, // 8: s_cmp_lg_u32 s4, 4
            0xBF85_FFFD, // 12: s_cbranch_scc1 -> 4
            0xBF81_0000, // 16: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    assert_eq!(module.required_subgroup_size, None);
    assert!(
        !opcodes(&module.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "a scalar branch must not ballot"
    );
}

#[test]
fn mask_writes_to_exec_or_vcc_itself_emit() {
    // s_and_saveexec_b64 exec, vcc / vcc, vcc narrow EXEC by vcc (lane 0 stays
    // active and lane 1 keeps its prior v1 = 3), whereas s_mov_b64 exec, exec
    // leaves EXEC unchanged (both lanes write v1 = 7).
    for (word, name, want) in [
        (0xBEFE_246A, "s_and_saveexec_b64", [7u32, 3u32]),
        (0xBEEA_246A, "s_and_saveexec_b64", [7, 3]),
        (0xBEFE_047E, "s_mov_b64", [7, 7]),
    ] {
        let words = [
            0x3404_0082u32, // v_lshlrev_b32 v2, 2, v0
            0x7E02_0283,    // v_mov_b32 v1, 3
            0xBE8C_047E,    // s_mov_b64 s[12:13], exec
            0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0
            word,           // target mask write
            0x7E02_0287,    // v_mov_b32 v1, 7
            0xBEFE_040C,    // s_mov_b64 exec, s[12:13]
            0xDC70_8000,    // global_store_dword v2, v1, s[0:1]
            0x0000_0102,
            0xBF81_0000,
        ];
        let program = build(&words, false);
        assert_eq!(program.blocks[0].insts[4].name(), name);
        let module = emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1])
            .unwrap_or_else(|error| panic!("{name} {word:#010x}: {error:?}"));
        dump_module(&format!("mask_self_write_{word:08x}"), &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0], 2, &mut mem);
        assert_eq!([mem[&0x1000], mem[&0x1004]], want, "{name} {word:#010x}");
    }
}

#[test]
fn mbcnt_ballots_a_raw_vcc_half() {
    // v_mov_b32 v0, 0 ; v_cmp_eq_u32 vcc, 0, v0 ;
    // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0 ;
    // v_mbcnt_hi_u32_b32 v2, vcc_hi, 0 ; s_endpgm
    // A VCC dword is the whole mask; one ballot per read materialises it, and
    // the instruction counts bits below this lane.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, vcc_lo, 0
            0x0001_006A,
            0xD766_0002, // v_mbcnt_hi_u32_b32 v2, vcc_hi, 0
            0x0001_006B,
            0xDC70_8000, // global_store_dword v0, v1, s[0:1] (observe v1)
            0x0000_0100,
            0xDC70_8004, // global_store_dword v0, v2, s[0:1] offset:4 (observe v2)
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        true,
    );
    assert_eq!(program.blocks[0].insts[2].name(), "v_mbcnt_lo_u32_b32");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("mbcnt_vcc", &module.words);
    assert_eq!(module.required_subgroup_size, Some(64));
    let insts = instructions(&module.words);
    let compare = insts
        .iter()
        .find(|(op, _)| *op == OP_I_EQUAL)
        .map(|(_, operands)| operands[1])
        .expect("the VCC compare");
    let ballots: Vec<_> = insts
        .iter()
        .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
        .collect();
    assert_eq!(ballots.len(), 2, "one ballot per VCC half");
    for (_, operands) in ballots {
        assert_eq!(
            copy_source(&insts, operands[3]),
            compare,
            "the ballot consumes the VCC lane bit"
        );
    }
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_BIT_COUNT).count(),
        2,
        "one popcount per mbcnt"
    );
    assert!(
        subgroup_lane_variable(&insts).is_some(),
        "mbcnt needs SubgroupLocalInvocationId"
    );
}

#[test]
fn mbcnt_pops_the_lane_mask_and_uses_the_lane_index() {
    // v_mbcnt_lo_u32_b32 v1, exec_lo, 0 ;
    // v_mbcnt_hi_u32_b32 v2, exec_hi, v1 ; s_endpgm
    // With no modelled mask EXEC is the entry's all-lanes value, so the ballot
    // is of the constant true; the lane masks are 31/32 and the popcount is
    // `OpBitCount`.
    let program = build(
        &[
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, exec_lo, 0
            0x0001_007E,
            0xD766_0002, // v_mbcnt_hi_u32_b32 v2, exec_hi, v1
            0x0002_027F,
            0x7E00_0280, // v_mov_b32 v0, 0
            0xDC70_8000, // global_store_dword v0, v2, s[0:1] (observe v2 and v1)
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        true,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("mbcnt_exec", &module.words);
    assert_eq!(module.required_subgroup_size, Some(64));
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    for bits in [31, 32] {
        constant_id(&insts, u32_type, bits);
    }
    let ballots: Vec<_> = insts
        .iter()
        .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
        .collect();
    assert_eq!(ballots.len(), 2, "one ballot per EXEC half");
    for (_, operands) in ballots {
        assert!(
            defined_by(&insts, OP_CONSTANT_TRUE, operands[3]).is_some(),
            "the no-mask ballot is of true"
        );
    }
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_BIT_COUNT).count(),
        2,
        "one popcount per mbcnt"
    );
    let lane = subgroup_lane_variable(&insts).expect("SubgroupLocalInvocationId");
    let entry = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, operands)| operands)
        .expect("entry point");
    assert!(
        entry.contains(&lane),
        "SPIR-V 1.6 lists the lane-id input in the entry point"
    );
}

#[test]
fn readfirstlane_broadcasts_lane_zero_without_a_mask() {
    // v_mov_b32 v0, 7 ; v_readfirstlane_b32 s4, v0 ; s_endpgm
    // No EXEC is modelled, so every lane is active and the first lane is 0.
    let program = build(
        &[
            0x7E00_0287,
            0x7E08_0500,
            0x7E04_0204,
            0xDC70_8000,
            0x0000_0200,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("readfirstlane_full", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let broadcasts: Vec<_> = insts
        .iter()
        .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST)
        .collect();
    assert_eq!(broadcasts.len(), 1, "one broadcast");
    assert_eq!(
        u32_constant_value(&insts, u32_type, broadcasts[0].1[4]),
        0,
        "the first active lane is lane 0"
    );
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT),
        "a full mask needs no ballot"
    );
    let (_, store) = insts.iter().find(|(op, _)| *op == OP_STORE).expect("store");
    assert_eq!(
        copy_source(&insts, store[1]),
        broadcasts[0].1[1],
        "the scalar destination receives the broadcast"
    );
}

#[test]
fn readfirstlane_under_a_mask_finds_the_first_active_lane() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 7 ; v_cmpx_eq_u32 0, v0 ;
    // v_readfirstlane_b32 s4, v1 ; s_endpgm
    // The narrowed mask makes the first active lane the ballot's lowest bit,
    // not literal lane 0.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0287, // v_mov_b32 v1, 7
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0x7E08_0501, // v_readfirstlane_b32 s4, v1
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    dump_module("readfirstlane_mask", &module.words);
    let insts = instructions(&module.words);
    let compare = insts
        .iter()
        .find(|(op, _)| *op == OP_I_EQUAL)
        .map(|(_, operands)| operands[1])
        .expect("the EXEC compare");
    let ballot = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
        .map(|(_, operands)| operands[1])
        .expect("the EXEC ballot");
    let ballot_lane = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
        .map(|(_, operands)| operands[3])
        .expect("the EXEC lane bit");
    let narrowing =
        defined_by(&insts, OP_LOGICAL_AND, ballot_lane).expect("v_cmpx writes old EXEC & compare");
    assert!(
        narrowing[2] == compare || narrowing[3] == compare,
        "the ballot consumes the EXEC lane bit"
    );
    let first = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB)
        .map(|(_, operands)| operands[1])
        .expect("BallotFindLSB");
    let broadcast_lane = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST)
        .map(|(_, operands)| operands[4])
        .expect("the broadcast lane");
    let selected =
        defined_by(&insts, OP_SELECT, broadcast_lane).expect("the first-active-lane select");
    assert_eq!(
        selected[3], first,
        "the broadcast reads the first active lane"
    );
    assert!(
        defined_by(&insts, OP_GROUP_NON_UNIFORM_BALLOT, ballot).is_some(),
        "the FindLSB input is the ballot"
    );
}

#[test]
fn readfirstlane_on_an_empty_exec_selects_lane_zero() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 7 ; save exec ;
    // v_cmpx_gt_u32 0, v0 (clears EXEC) ; v_readfirstlane_b32 s4, v1 ;
    // restore exec ; s_endpgm
    // The ISA reads lane 0 when EXEC is zero; BallotFindLSB is undefined for
    // an empty ballot, so the emitter selects zero explicitly.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0287, // v_mov_b32 v1, 7
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA8_0080, // v_cmpx_gt_u32 0, v0 (all lanes false)
            0x7E08_0501, // v_readfirstlane_b32 s4, v1
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    dump_module("readfirstlane_empty_exec", &module.words);
    let insts = instructions(&module.words);
    let first = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB)
        .map(|(_, operands)| operands[1])
        .expect("BallotFindLSB");
    let broadcast = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST)
        .map(|(_, operands)| operands)
        .expect("the lane broadcast");
    let selected = defined_by(&insts, OP_SELECT, broadcast[4])
        .expect("the empty-ballot select feeds the broadcast");
    assert_eq!(selected[3], first, "the select chooses the FindLSB index");
    let u32_type = type_32(&insts, 21);
    assert_eq!(
        u32_constant_value(&insts, u32_type, selected[4]),
        0,
        "an empty ballot selects lane 0"
    );
    let nonzero = defined_by(&insts, OP_GROUP_NON_UNIFORM_ANY, selected[2])
        .expect("the select condition is the subgroup any zero test");
    assert_eq!(
        nonzero[3],
        insts
            .iter()
            .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
            .expect("the EXEC ballot")
            .1[3],
        "the subgroup any consumes the same EXEC lane bit as the ballot"
    );
}

#[test]
fn readlane_broadcasts_an_explicit_lane() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, v0 ; v_readlane_b32 s4, v1, 2 ;
    // s_endpgm
    // v1 has an ordinary use, so `ir::unspill` leaves the readlane alone.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0300, // v_mov_b32 v1, v0
            0xD760_0004, // v_readlane_b32 s4, v1, 2
            0x0001_0501,
            0x7E04_0204, // v_mov_b32 v2, s4
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(
        program.blocks[0].insts[2].name(),
        "v_readlane_b32",
        "the parking pass must not rewrite an ordinary VGPR use"
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("readlane_explicit", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));
    let insts = instructions(&module.words);
    let broadcast = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BROADCAST)
        .map(|(_, operands)| operands)
        .expect("the lane broadcast");
    let and = insts
        .iter()
        .find(|(op, operands)| *op == OP_BITWISE_AND && operands[1] == broadcast[4])
        .map(|(_, operands)| operands)
        .expect("the lane is masked to the wave width");
    let u32_type = type_32(&insts, 21);
    assert_eq!(
        u32_constant_value(&insts, u32_type, and[2]),
        2,
        "the explicit lane index"
    );
    assert_eq!(
        u32_constant_value(&insts, u32_type, and[3]),
        31,
        "a wave32 lane index is masked to five bits"
    );
    let (_, store) = insts.iter().find(|(op, _)| *op == OP_STORE).expect("store");
    assert_eq!(
        copy_source(&insts, store[1]),
        broadcast[1],
        "the scalar destination receives the broadcast"
    );
}

#[test]
fn mbcnt_of_a_saved_pair_low_half_ballots() {
    // v_mov_b32 v0, 0 ; v_cmpx_eq_u32 0, v0 ; s_mov_b64 s[12:13], exec ;
    // v_mbcnt_lo_u32_b32 v1, s12, 0 ; s_endpgm
    // The saved pair's low dword is this invocation's EXEC bit; a ballot
    // recovers the saved mask.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, s12, 0
            0x0001_000C,
            0xDC70_8000, // global_store_dword v0, v1, s[0:1] (observe v1)
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("mbcnt_saved_pair", &module.words);
    assert_eq!(module.required_subgroup_size, Some(32));
    let insts = instructions(&module.words);
    let ballot = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
        .map(|(_, operands)| operands[1])
        .expect("the saved-mask ballot");
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_BIT_COUNT
            && defined_by(&insts, OP_BITWISE_AND, operands[2]).is_some()),
        "the popcount reads the masked ballot half"
    );
    assert!(
        defined_by(&insts, OP_GROUP_NON_UNIFORM_BALLOT, ballot).is_some(),
        "the ballot is in the module"
    );
}

#[test]
fn a_high_saved_mask_half_is_refused_as_a_mbcnt_source() {
    // v_mov_b32 v0, 0 ; v_cmpx_eq_u32 0, v0 ; s_mov_b64 s[12:13], exec ;
    // v_mbcnt_lo_u32_b32 v1, s13, 0 ; s_endpgm
    // s13 is the saved high half: zero in wave32, not the mask.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, s13, 0
            0x0001_000D,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(compute_refusal(&program, 0), "raw mask read");
}

#[test]
fn a_broadcast_into_exec_is_refused_and_vcc_lowers() {
    // v_mov_b32 v0, 0 ; v_readfirstlane_b32 exec_lo, v0 ; s_endpgm stays refused.
    let program = build(&[0x7E00_0280, 0x7EFE_0500, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "raw mask write");
    // v_mov_b32 v0, 0 ; v_readfirstlane_b32 vcc_lo, v0 ; s_endpgm lowers (#486).
    let vcc_program = build(&[0x7E00_0280, 0x7ED4_0500, 0xBF81_0000], false);
    emit_compute(&vcc_program, &no_io(), 0, [1, 1, 1]).expect("v_readfirstlane into vcc_lo");
}

#[test]
fn a_vgpr_readlane_lane_is_refused() {
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, v0 ; v_mov_b32 v2, v0 ;
    // v_readlane_b32 s4, v1, v2 ; s_endpgm
    // A per-invocation lane index makes the broadcast id non-uniform.
    let program = build(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0300, // v_mov_b32 v1, v0
            0x7E04_0300, // v_mov_b32 v2, v0
            0xD760_0004, // v_readlane_b32 s4, v1, v2
            0x0002_0501,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(compute_refusal(&program, 0), "v_readlane lane");
}

#[test]
fn waveops_demo_cases_emit() {
    for (name, words) in [
        (
            "V1 vccnz",
            &[
                0x3400_0082u32,
                0x7E02_0287,
                0x7D88_0088,
                0xBF87_0002,
                0x7E02_0287,
                0xBF82_0001,
                0x7E02_0289,
                0xDC70_8000,
                0x0000_0100,
                0xBF81_0000,
            ][..],
        ),
        (
            "V2 vccz",
            &[
                0x3400_0082u32,
                0x7E02_028B,
                0x7D88_0088,
                0xBF86_0002,
                0x7E02_0287,
                0xBF82_0001,
                0x7E02_028B,
                0xDC70_8000,
                0x0000_0100,
                0xBF81_0000,
            ][..],
        ),
        (
            "V3 mbcnt",
            &[
                0x3400_0082u32,
                0xD765_0001,
                0x0001_007E,
                0xD766_0002,
                0x0002_027E,
                0xDC70_8000,
                0x0000_0200,
                0xBF81_0000,
            ][..],
        ),
        (
            "V4 readfirstlane",
            &[
                0x3400_0082u32,
                0x4A02_0084,
                0x7E08_0501,
                0x7E04_0204,
                0xDC70_8000,
                0x0000_0200,
                0xBF81_0000,
            ][..],
        ),
        (
            "V5 readlane",
            &[
                0x3400_0082u32,
                0x7E02_0300,
                0xD760_0004,
                0x0001_0501,
                0x7E04_0204,
                0xDC70_8000,
                0x0000_0200,
                0xBF81_0000,
            ][..],
        ),
        (
            "V6 readfirstlane narrowed",
            &[
                0x3400_0082u32,
                0x4A02_0084,
                0x7E04_0280,
                0xBE8C_047E,
                0x7DA8_0500,
                0x7E08_0501,
                0xBEFE_040C,
                0x7E04_0204,
                0xDC70_8000,
                0x0000_0200,
                0xBF81_0000,
            ][..],
        ),
        (
            "V7 readfirstlane empty EXEC",
            &[
                0x3400_0082u32,
                0x4A02_0084,
                0xBE8C_047E,
                0x7DA8_0080,
                0x7E08_0501,
                0xBEFE_040C,
                0x7E04_0204,
                0xDC70_8000,
                0x0000_0200,
                0xBF81_0000,
            ][..],
        ),
        (
            "V8 writelane",
            &[
                0x4A02_00BCu32,
                0xBE84_03B7,
                0xBE85_0382,
                0x7D84_0080,
                0xBE8C_246A,
                0xD761_0001,
                0x0000_0A04,
                0xD761_0001,
                0x0001_02A1,
                0xBEFE_040C,
                0x3400_0082,
                0xDC70_8000,
                0x0000_0100,
                0xBF81_0000,
            ][..],
        ),
    ] {
        let program = build(words, false);
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, value)| *value)
            .expect("thread id");
        let io = Io {
            inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute(&program, &io, 2, [4, 1, 1])
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        dump_module(
            &format!("waveops_{}", name.split_whitespace().next().unwrap()),
            &module.words,
        );
        assert_eq!(module.required_subgroup_size, Some(32), "{name}");
        let insts = instructions(&module.words);
        let id = name.split_whitespace().next().expect("case id");
        let count = |op: u32| insts.iter().filter(|(found, _)| *found == op).count();
        match id {
            "V1" | "V2" => assert_wave_branch(&module),
            "V3" => {
                assert_eq!(count(OP_BIT_COUNT), 2, "{name}: lo and hi popcounts");
                assert!(
                    subgroup_lane_variable(&insts).is_some(),
                    "{name}: mbcnt needs the lane index"
                );
            }
            "V4" | "V5" => {
                assert_eq!(count(OP_GROUP_NON_UNIFORM_BROADCAST), 1, "{name}");
                assert_eq!(
                    count(OP_GROUP_NON_UNIFORM_BALLOT),
                    0,
                    "{name}: a full mask needs no ballot"
                );
            }
            "V6" | "V7" => {
                assert_eq!(count(OP_GROUP_NON_UNIFORM_BALLOT), 1, "{name}");
                assert_eq!(count(OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB), 1, "{name}");
                assert_eq!(count(OP_GROUP_NON_UNIFORM_BROADCAST), 1, "{name}");
            }
            "V8" => {
                assert!(!module.uses_subgroup_ballot, "{name}");
                assert_eq!(count(OP_GROUP_NON_UNIFORM_BALLOT), 0, "{name}");
                assert!(
                    subgroup_lane_variable(&insts).is_some(),
                    "{name}: writelane needs SubgroupLocalInvocationId"
                );
            }
            _ => panic!("unknown case {name}"),
        }
    }
}

#[test]
fn dpp16_source_table_matches_the_rfc() {
    // quad_perm:[1,0,3,2] selects the same row's other bank lane.
    for lane in 0..64 {
        let selectors = [1u32, 0, 3, 2];
        let want = (lane & !3) | selectors[(lane & 3) as usize];
        assert_eq!(
            dpp16_source(0x0B1, lane),
            Some((want, true)),
            "quad_perm at lane {lane}"
        );
    }
    // row_shl:1 wraps the in-row index and reports the wrap as out of bounds.
    for (lane, want, in_bounds) in [
        (0, 1, true),
        (14, 15, true),
        (15, 0, false),
        (16, 17, true),
        (30, 31, true),
        (31, 16, false),
        (32, 33, true),
        (46, 47, true),
        (47, 32, false),
        (48, 49, true),
        (62, 63, true),
        (63, 48, false),
    ] {
        assert_eq!(
            dpp16_source(0x101, lane),
            Some((want, in_bounds)),
            "row_shl:1 at lane {lane}"
        );
    }
    // row_shr:1 is out of bounds at the first lane of every row.
    for (lane, want, in_bounds) in [
        (0, 15, false),
        (1, 0, true),
        (15, 14, true),
        (16, 31, false),
        (17, 16, true),
        (31, 30, true),
        (32, 47, false),
        (33, 32, true),
        (47, 46, true),
        (48, 63, false),
        (49, 48, true),
        (63, 62, true),
    ] {
        assert_eq!(
            dpp16_source(0x111, lane),
            Some((want, in_bounds)),
            "row_shr:1 at lane {lane}"
        );
    }
    // row_ror:1 wraps inside its own row and is always in bounds.
    for (lane, want) in [
        (0, 15),
        (1, 0),
        (15, 14),
        (16, 31),
        (31, 30),
        (32, 47),
        (47, 46),
        (48, 63),
        (63, 62),
    ] {
        assert_eq!(
            dpp16_source(0x121, lane),
            Some((want, true)),
            "row_ror:1 at lane {lane}"
        );
    }
    // mirror and half mirror stay inside the row.
    for lane in 0..64 {
        let row = lane & !15;
        assert_eq!(
            dpp16_source(0x140, lane),
            Some((row | ((lane & 15) ^ 15), true))
        );
        assert_eq!(
            dpp16_source(0x141, lane),
            Some((row | ((lane & 15) ^ 7), true))
        );
        assert_eq!(dpp16_source(0x153, lane), Some((row | 3, true)));
        assert_eq!(
            dpp16_source(0x165, lane),
            Some((row | ((lane & 15) ^ 5), true))
        );
    }
    // The 0x100 and 0x142 gaps are not controls.
    assert_eq!(dpp16_source(0x100, 0), None);
    assert_eq!(dpp16_source(0x142, 0), None);
    assert_eq!(dpp16_source(0x170, 0), None);
}

#[test]
fn dpp8_source_table_uses_eight_lane_groups() {
    // dpp8:[0,1,2,3,4,5,6,7] is the identity inside every group of eight.
    let identity = (0..8).fold(0u32, |sel, lane| sel | (lane << (3 * lane)));
    for lane in 0..64 {
        assert_eq!(dpp8_source(identity, lane), lane, "identity at lane {lane}");
    }
    // dpp8:[7,6,5,4,3,2,1,0] reverses each group of eight.
    let reverse = (0..8).fold(0u32, |sel, lane| sel | ((7 - lane) << (3 * lane)));
    for lane in 0..64 {
        let want = (lane & !7) | (7 - (lane & 7));
        assert_eq!(dpp8_source(reverse, lane), want, "reverse at lane {lane}");
    }
}

#[test]
fn dpp_row_shift_emits_one_shuffle_for_the_exact_wave() {
    // v_mov_b32_dpp v2, v0 row_shr:1 bound_ctrl:1 ; global_store_dword v0, v2, s[0:1] ; s_endpgm
    let words = [
        0x7E04_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_row_shr_wave64", &module.words);
    assert!(module.uses_subgroup_shuffle);
    assert!(module.uses_subgroup_ballot);
    assert_eq!(module.required_subgroup_size, Some(64));
    let insts = instructions(&module.words);
    assert!(insts.iter().any(|(op, operands)| *op == OP_CAPABILITY
        && operands[0] == CAPABILITY_GROUP_NON_UNIFORM_SHUFFLE));
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_CAPABILITY
            && operands[0] == CAPABILITY_GROUP_NON_UNIFORM_BALLOT)
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE)
            .count(),
        1,
        "one shuffle per DPP instruction"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
            .count(),
        1
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT)
            .count(),
        1
    );
    // SubgroupLocalInvocationId is an interface global with BuiltIn 41.
    let lane = insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_DECORATE
                && operands[1] == DECORATION_BUILTIN
                && operands[2] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
        })
        .map(|(_, operands)| operands[0])
        .expect("the subgroup lane built-in");
    assert!(
        insts
            .iter()
            .find(|(op, _)| *op == OP_ENTRY_POINT)
            .is_some_and(|(_, operands)| operands.contains(&lane)),
        "the lane built-in is in the entry-point interface"
    );
    // row_shl/shr's separate in-bounds test compares against 16; row_shr:1
    // compares the in-row index with 1.
    let u32_type = type_32(&insts, 21);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_U_LESS_THAN
                && operands[3] == constant_id(&insts, u32_type, 16))
            .count(),
        0,
        "row_shr:1 has no upper bound test"
    );
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_U_GREATER_THAN_EQUAL
                && defined_by(&insts, OP_CONSTANT, operands[3])
                    .is_some_and(|constant| constant[0] == u32_type && constant[2] == 1)),
        "row_shr:1 tests in_row >= 1"
    );
}

#[test]
fn dpp_wave32_reduces_row_mask_to_the_rows_that_exist() {
    // The same row_shr:1 with row_mask:0xD. Wave64 keeps rows 0,2,3; wave32
    // has only rows 0 and 1, so 0xD becomes 0x1 (row 0 only).
    let words = [
        0x7E04_02FA,
        dpp16_ext(0x111, 0xD, 0xF, true, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let wave64 = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_row_mask_wave64", &wave64.words);
    let insts = instructions(&wave64.words);
    let u32_type = type_32(&insts, 21);
    let constants = shifted_constants(&insts, u32_type);
    assert!(constants.contains(&0xD), "wave64 keeps row 3 in the mask");
    assert!(constants.contains(&0xF), "the bank mask is still 0xF");

    let wave32 = dpp_emit(&words, false, [32, 1, 1]);
    dump_module("dpp_row_mask_wave32", &wave32.words);
    let insts = instructions(&wave32.words);
    let u32_type = type_32(&insts, 21);
    let constants = shifted_constants(&insts, u32_type);
    assert!(constants.contains(&0x1), "wave32 uses row_mask & 0x3");
    assert!(!constants.contains(&0xD), "row 3 does not exist in wave32");
    assert!(!constants.contains(&0x5), "the raw mask is not shifted");
}

#[test]
fn dpp_full_masks_omit_the_destination_select() {
    // row_mirror keeps in_bounds true for every lane and 0xF/0xF enables
    // every destination, so the only selects left are the zero-source and
    // bound_ctrl ones.
    let full_words = [
        0x7E04_02FA,
        dpp16_ext(0x140, 0xF, 0xF, true, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let masked_words = [
        0x7E04_02FA,
        dpp16_ext(0x140, 0xF, 0xD, true, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let full = dpp_emit(&full_words, true, [64, 1, 1]);
    let masked = dpp_emit(&masked_words, true, [64, 1, 1]);
    let full = instructions(&full.words);
    let masked = instructions(&masked.words);
    assert_eq!(select_count(&full), 1, "bound_ctrl:1 and a full fetch");
    assert_eq!(
        select_count(&masked),
        2,
        "bank_mask:0xD adds one destination select"
    );
}

#[test]
fn dpp_bound_ctrl_zero_keeps_the_old_destination() {
    // v_add_f32_dpp v2, v0, v1 row_shr:1 bound_ctrl:0 ; s_endpgm
    let words = [
        0x0604_02FA,
        dpp16_ext(0x111, 0xF, 0xF, false, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_bound_ctrl_zero", &module.words);
    let insts = instructions(&module.words);
    let old = insts
        .iter()
        .filter_map(|(op, operands)| (*op == OP_BITCAST).then_some(*operands))
        .find(|bitcast| {
            defined_by(&insts, OP_UNDEF, bitcast[2]).is_some()
                && insts
                    .iter()
                    .any(|(op, select)| *op == OP_SELECT && select[4] == bitcast[1])
        })
        .expect("the old destination is a bitcast of its undef input");
    assert_eq!(old[0], type_32(&insts, 22), "the base op is f32");
    assert!(
        insts.iter().any(|(op, _)| *op == OP_FADD),
        "the base add still lowers through the shared arithmetic"
    );
}

#[test]
fn dpp_bound_ctrl_one_runs_the_base_op_with_a_zero_source() {
    let bound_zero = [
        0x0604_02FA,
        dpp16_ext(0x111, 0xF, 0xF, false, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let bound_one = [
        0x0604_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let zero = dpp_emit(&bound_zero, true, [64, 1, 1]);
    let one = dpp_emit(&bound_one, true, [64, 1, 1]);
    dump_module("dpp_bound_ctrl_one", &one.words);
    let zero_insts = instructions(&zero.words);
    let one_insts = instructions(&one.words);
    assert_eq!(
        select_count(&zero_insts),
        select_count(&one_insts) + 1,
        "bound_ctrl:0 adds the old-destination select"
    );
    // Both still select a zero source on a failed fetch and both run the add.
    assert_eq!(select_count(&one_insts), 1);
    assert!(one_insts.iter().any(|(op, _)| *op == OP_FADD));
}

#[test]
fn dpp_fi_zero_ballots_the_exec_and_fi_one_does_not() {
    // quad_perm:[1,1,1,1] with fi:0 ballots EXEC; with fi:1 it reads lane 1
    // directly. A whole wave is required for fi:1.
    let fi_zero = [
        0x7E04_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, false, 0),
        0xBF81_0000,
    ];
    let fi_one = [
        0x7E04_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 0),
        0xBF81_0000,
    ];
    let zero = dpp_emit(&fi_zero, false, [32, 1, 1]);
    dump_module("dpp_fi_zero", &zero.words);
    let insts = instructions(&zero.words);
    assert!(zero.uses_subgroup_ballot);
    let true_id = insts
        .iter()
        .find(|(op, _)| *op == OP_CONSTANT_TRUE)
        .map(|(_, operands)| operands[1])
        .expect("true");
    let ballot = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
        .map(|(_, operands)| *operands)
        .expect("the fi:0 ballot");
    assert_eq!(ballot[3], true_id, "no modelled EXEC ballots as entry true");

    let one = dpp_emit(&fi_one, false, [32, 1, 1]);
    dump_module("dpp_fi_one", &one.words);
    let insts = instructions(&one.words);
    assert!(!one.uses_subgroup_ballot);
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
    );
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT)
    );
    assert_eq!(one.required_subgroup_size, Some(32));
    assert!(
        insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE)
    );
}

#[test]
fn dpp_fi_one_translates_a_partial_wave() {
    // RFC 0007 section 6.5 (#338): a source lane the group does not hold is out
    // of bounds, so a partial wave is no longer refused. The values are
    // asserted lane by lane in `dpp_partial.rs`.
    let words = [
        0x7E04_02FA,
        dpp16_ext(0x055, 0xF, 0xF, false, true, 0),
        0xBF81_0000,
    ];
    for (wave64, local) in [(false, [1, 1, 1]), (true, [32, 1, 1]), (false, [20, 1, 1])] {
        let module = dpp_emit(&words, wave64, local);
        assert!(module.uses_subgroup_shuffle && module.uses_subgroup_ballot);
    }
    // A whole wave keeps its form: one shuffle and no ballot.
    let module = dpp_emit(&words, true, [128, 1, 1]);
    assert_eq!(module.required_subgroup_size, Some(64));
    assert!(!module.uses_subgroup_ballot);
}

#[test]
fn dpp_unknown_control_is_refused() {
    for ctrl in [0x100u16, 0x110, 0x120, 0x142, 0x170, 0x1FF] {
        let words = [
            0x7E04_02FA,
            dpp16_ext(ctrl, 0xF, 0xF, false, false, 0),
            0xBF81_0000,
        ];
        assert_eq!(
            dpp_refusal(&words, false, [1, 1, 1]),
            "dpp control",
            "ctrl {ctrl:#x}"
        );
    }
}

#[test]
fn dpp_base_op_table_accepts_only_the_rfc_list() {
    for name in [
        "v_mov_b32",
        "v_add_f32",
        "v_sub_f32",
        "v_mul_f32",
        "v_fmac_f32",
        "v_mac_f32",
        "v_add_nc_u32",
        "v_sub_nc_u32",
        "v_and_b32",
        "v_or_b32",
        "v_xor_b32",
        "v_min_f32",
        "v_max_f32",
        "v_min_i32",
        "v_max_i32",
        "v_min_u32",
        "v_max_u32",
        "v_cndmask_b32",
        "v_subrev_f32",
        "v_mul_legacy_f32",
        "v_lshlrev_b32",
        "v_xnor_b32",
        "v_subrev_nc_u32",
        "v_cvt_pkrtz_f16_f32",
        "v_cvt_f32_i32",
        "v_cvt_f16_f32",
        "v_cvt_f32_f16",
        "v_rcp_iflag_f32",
        "v_add_f16",
        "v_subrev_f16",
        "v_fmac_f16",
        "v_pk_fmac_f16",
        "v_sin_f16",
        "v_cvt_f16_u16",
        "v_cvt_i16_f16",
    ] {
        assert!(
            super::emit_compute::dpp_base(name).is_some(),
            "{name} is in the DPP table"
        );
    }
    for name in [
        "v_add_u32",
        "v_add_i32",
        "v_fma_mix_f32",
        "v_mul_hi_u32",
        "v_add_f64",
        "v_fmaak_f32",
        "v_add_co_ci_u32",
        "v_cmp_lt_i16",
    ] {
        assert!(
            super::emit_compute::dpp_base(name).is_none(),
            "{name} is not a DPP base op"
        );
    }
}

#[test]
fn dpp_non_whitelisted_base_op_is_refused_by_name() {
    // v_add_co_ci_u32_dpp v2, v0, v1 row_ror:1: the plain op and SDWA lower,
    // while DPP stays refused as "valu dpp" pending VCC OOB/mask verification.
    let words = [
        0x5004_02FA, // v_add_co_ci_u32_dpp v2, vcc, v0, v1, vcc
        dpp16_ext(0x121, 0xF, 0xF, false, false, 0),
        0xBF81_0000,
    ];
    assert_eq!(dpp_refusal(&words, true, [64, 1, 1]), "valu dpp");
}

#[test]
fn dpp_other_source_modifier_is_refused_by_name() {
    // Integer DPP ops refuse float modifiers, and v_cndmask_b32_dpp refuses clamp/omod.
    let bad_int_neg = [
        0x4A04_02FA, // v_add_nc_u32_dpp v2, -v0, v1
        dpp16_ext(0x121, 0xF, 0xF, false, false, 0) | (1 << 20),
        0xBF81_0000,
    ];
    assert_eq!(dpp_refusal(&bad_int_neg, true, [64, 1, 1]), "valu modifier");

    let mut bad_cnd_clamp = build(
        &[
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0x0204_02FA, // v_cndmask_b32_dpp v2, v0, v1 row_ror:1
            dpp16_ext(0x121, 0xF, 0xF, false, false, 0),
            0xBF81_0000,
        ],
        true,
    );
    if let Fields::Valu(v) = &mut bad_cnd_clamp.blocks[0].insts[1].fields {
        v.clamp = true;
    }
    assert_eq!(compute_refusal(&bad_cnd_clamp, 0), "valu modifier");

    let mut bad_opsel = build(
        &[
            0x7E04_02FA,
            dpp16_ext(0x121, 0xF, 0xF, false, false, 0),
            0xBF81_0000,
        ],
        true,
    );
    if let Fields::Valu(v) = &mut bad_opsel.blocks[0].insts[0].fields {
        v.opsel = 1;
    }
    assert_eq!(compute_refusal(&bad_opsel, 0), "valu modifier");
}

#[test]
fn dpp_float_modifiers_preserve_bound_ctrl_masks_and_exec_semantics() {
    const FILL: u32 = 0xFFFF_FFFF;
    const OUT: u64 = 0x1_0000_0000;
    let dpp16_mod = |ctrl: u16,
                     row_mask: u8,
                     bank_mask: u8,
                     bound_ctrl: bool,
                     fi: bool,
                     s0_neg: bool,
                     s0_abs: bool,
                     s1_neg: bool,
                     s1_abs: bool,
                     src: u8|
     -> u32 {
        dpp16_ext(ctrl, row_mask, bank_mask, bound_ctrl, fi, src)
            | (u32::from(s0_neg) << 20)
            | (u32::from(s0_abs) << 21)
            | (u32::from(s1_neg) << 22)
            | (u32::from(s1_abs) << 23)
    };

    // 1. v_mov_b32_dpp v2, -|v1| row_shr:1 bound_ctrl:1 (with v1 = f32(lane) - 3.5).
    // Lane 0/16 gets bound_ctrl:1 zero source -> -|0.0| = -0.0 (0x8000_0000).
    let mov_prog = build(
        &[
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0x7E06_02FF, // v_mov_b32 v3, lit(-3.5)
            (-3.5f32).to_bits(),
            0x0602_0701, // v_add_f32 v1, v1, v3 -> v1 = lane - 3.5
            0x7E04_02C1, // v_mov_b32 v2, -1 (FILL)
            0x7E04_02FA, // v_mov_b32_dpp v2, -|v1| row_shr:1 bound_ctrl:1
            dpp16_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            0xDC70_8000,
            0x0000_0204,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        mov_prog.blocks[0].insts[5].machine.text(false),
        "v_mov_b32 v2, -abs(v1) row_shr:1 bound_ctrl:1"
    );
    let mov_spv = emit_compute(&mov_prog, &thread_id_io(&mov_prog), 2, [32, 1, 1]).expect("emit");
    dump_module("dpp_mov_abs_neg", &mov_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &mov_spv.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    for lane in 0..32u32 {
        let got = mem[&(OUT + u64::from(lane * 4))];
        let want = if (lane & 15) == 0 {
            0x8000_0000u32 // -|+0.0| = -0.0
        } else {
            (-(((lane - 1) as f32) - 3.5f32).abs()).to_bits()
        };
        assert_eq!(got, want, "dpp_mov_abs_neg lane {lane}");
    }

    // 2. v_add_f32_dpp v2, |v1|, -v3 with row_mask:0xD, bank_mask:0xD, bound_ctrl:0.
    // Disabled rows/banks and lane 0/16/32/48 keep FILL (unclamped/unmodified).
    let add_prog = build(
        &[
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0x7E06_02FF, // v_mov_b32 v3, lit(2.0)
            2.0f32.to_bits(),
            0x7E04_02C1, // v_mov_b32 v2, FILL
            0x0604_06FA, // v_add_f32_dpp v2, |v1|, -v3 row_shr:1 row_mask:0xd bank_mask:0xd
            dpp16_mod(0x111, 0xD, 0xD, false, false, false, true, true, false, 1),
            0xDC70_8000,
            0x0000_0204,
            0xBF81_0000,
        ],
        false,
    );
    let add_spv = emit_compute(&add_prog, &thread_id_io(&add_prog), 2, [32, 1, 1]).expect("emit");
    dump_module("dpp_add_f32_mod", &add_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &add_spv.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    for lane in 0..32u32 {
        let in_row = lane & 15;
        let disabled = (16..32).contains(&lane) || (in_row >> 2) == 1 || in_row == 0;
        let want = if disabled {
            FILL
        } else {
            (((lane - 1) as f32).abs() - 2.0f32).to_bits()
        };
        assert_eq!(
            mem[&(OUT + u64::from(lane * 4))],
            want,
            "dpp_add lane {lane}"
        );
    }

    // 3. v_fmac_f32_dpp with neg, EXEC mask, omod (div:2) and clamp on IR Valu:
    // Inactive EXEC lanes and bound_ctrl:0 out-of-bounds lanes must keep old v2 unclamped/unscaled!
    let mut fmac_prog = build(
        &[
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0x7E06_02F4, // v_mov_b32 v3, 2.0
            0x7E04_02FF, // v_mov_b32 v2, lit(3.0) (outside [0,1]!)
            3.0f32.to_bits(),
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA8_0084, // v_cmpx_gt_u32 exec, 4, v0 -> lanes 0..3 active
            0x5604_06FA, // v_fmac_f32_dpp v2, -v1, v3 row_shr:1 bound_ctrl:0
            dpp16_mod(0x111, 0xF, 0xF, false, false, true, false, false, false, 1),
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000,
            0x0000_0204,
            0xBF81_0000,
        ],
        false,
    );
    let fmac_idx = fmac_prog.blocks[0]
        .insts
        .iter()
        .position(|i| i.name() == "v_fmac_f32")
        .expect("fmac");
    if let Fields::Valu(v) = &mut fmac_prog.blocks[0].insts[fmac_idx].fields {
        v.omod = 3; // * 0.5
        v.clamp = true;
    }
    let fmac_spv =
        emit_compute(&fmac_prog, &thread_id_io(&fmac_prog), 2, [32, 1, 1]).expect("emit");
    dump_module("dpp_fmac_exec_omod_clamp", &fmac_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &fmac_spv.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    for lane in 0..32u32 {
        let want = match lane {
            1 => 1.0f32.to_bits(), // (-0*2 + 3)*0.5 = 1.5 -> clamp 1.0
            2 => 0.5f32.to_bits(), // (-1*2 + 3)*0.5 = 0.5
            3 => 0.0f32.to_bits(), // (-2*2 + 3)*0.5 = -0.5 -> clamp 0.0
            _ => 3.0f32.to_bits(), // lane 0 (bound_ctrl:0) and lanes 4..31 (EXEC=0) keep 3.0
        };
        assert_eq!(mem[&(OUT + u64::from(lane * 4))], want, "fmac lane {lane}");
    }

    // 4. Dpp::Lanes (DPP8) with f32 abs/neg/omod/clamp + v_cndmask_b32_dpp with abs/neg!
    let mut dpp8_prog = build(
        &[
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0x7E06_02F4, // v_mov_b32 v3, 2.0
            0x7E04_02C1, // v_mov_b32 v2, -1
            0x0604_06E9, // v_add_f32_dpp v2, v1, v3 dpp8:[7,6,5,4,3,2,1,0]
            0x0539_7701,
            0xDC70_8000,
            0x0000_0204,
            0xBF81_0000,
        ],
        false,
    );
    if let Fields::Valu(v) = &mut dpp8_prog.blocks[0].insts[4].fields {
        v.abs = 1;
        v.neg = 2; // |src0| + (-2.0)
        v.omod = 3; // * 0.5
        v.clamp = true;
    }
    let dpp8_spv =
        emit_compute(&dpp8_prog, &thread_id_io(&dpp8_prog), 2, [32, 1, 1]).expect("emit");
    dump_module("dpp8_add_f32_mods", &dpp8_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &dpp8_spv.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    for lane in 0..32u32 {
        let src_lane = (lane & !7) | (7 - (lane & 7));
        let val = (((src_lane as f32).abs() - 2.0f32) * 0.5f32).clamp(0.0, 1.0);
        assert_eq!(
            mem[&(OUT + u64::from(lane * 4))],
            val.to_bits(),
            "dpp8 lane {lane}"
        );
    }

    // 5. v_cndmask_b32_dpp with abs/neg on src0 and src1.
    let cnd_prog = build(
        &[
            0x3408_0082, // v_lshlrev_b32 v4, 2, v0
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0x7E06_02FF, // v_mov_b32 v3, lit(-10.0)
            (-10.0f32).to_bits(),
            0x7E04_02C1, // v_mov_b32 v2, FILL
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0 (lanes 0..3 true)
            0x0204_06FA, // v_cndmask_b32_dpp v2, -v1, |v3| row_ror:1
            dpp16_mod(0x121, 0xF, 0xF, false, false, true, false, false, true, 1),
            0xDC70_8000,
            0x0000_0204,
            0xBF81_0000,
        ],
        false,
    );
    let cnd_spv = emit_compute(&cnd_prog, &thread_id_io(&cnd_prog), 2, [32, 1, 1]).expect("emit");
    dump_module("dpp_cndmask_abs_neg", &cnd_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &cnd_spv.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    for lane in 0..32u32 {
        let src_lane = (lane & !15) | (lane.wrapping_sub(1) & 15);
        let want = if lane < 4 {
            10.0f32.to_bits() // true -> |v3| = 10.0
        } else {
            (-(src_lane as f32)).to_bits() // false -> -v1[src_lane]
        };
        assert_eq!(
            mem[&(OUT + u64::from(lane * 4))],
            want,
            "dpp_cndmask lane {lane}"
        );
    }
}

#[test]
fn dpp8_selector_bits_are_not_source_modifiers() {
    // dpp8:[0,1,2,3,4,5,6,7] has sel bits 20-22 set, which the decoder also
    // reports as neg/abs fields; they are selector bits, not modifiers.
    let words = [0x7E04_02E9, 0xFAC68800, 0xBF81_0000];
    let module = dpp_emit(&words, false, [32, 1, 1]);
    dump_module("dpp8_identity", &module.words);
    let insts = instructions(&module.words);
    assert!(module.uses_subgroup_shuffle);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE)
            .count(),
        1
    );
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_CONSTANT && operands[2] == 0x00FA_C688),
        "the DPP8 selector is a static constant"
    );
}

#[test]
fn dpp8_fi_one_in_a_partial_wave_translates() {
    // src0 = 0xEA selects the fi:1 DPP8 form.
    let words = [0x7E04_02EA, 0x05397700, 0xBF81_0000];
    let module = dpp_emit(&words, false, [32, 1, 1]);
    assert!(!module.uses_subgroup_ballot);
    let insts = instructions(&module.words);
    assert!(
        !insts
            .iter()
            .any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_BALLOT)
    );
    // A partial wave ballots the lanes that exist (`dpp_partial.rs` runs it).
    let module = dpp_emit(&words, false, [16, 1, 1]);
    assert!(module.uses_subgroup_ballot);
}

#[test]
fn dpp_fmac_keeps_the_old_destination_as_its_accumulator() {
    // v_fmac_f32_dpp v2, v0, v1 row_shr:1 bound_ctrl:1
    let words = [
        0x5604_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 0),
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_fmac", &module.words);
    let insts = instructions(&module.words);
    let fma = insts
        .iter()
        .find(|(op, operands)| *op == OP_EXT_INST && operands[3] == 50)
        .map(|(_, operands)| *operands)
        .expect("the fused multiply-add");
    assert_eq!(fma.len(), 7, "Fma takes three operands");
}

#[test]
fn dpp_mac_is_the_unfused_legacy_multiply_add() {
    // v_mac_f32_dpp v2, v0, v1 row_shr:1 bound_ctrl:1
    let words = [
        0x3E04_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 0),
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_mac", &module.words);
    let insts = instructions(&module.words);
    assert!(insts.iter().any(|(op, _)| *op == OP_FMUL));
    assert!(insts.iter().any(|(op, _)| *op == OP_FADD));
}

#[test]
fn dpp_cndmask_uses_the_shuffled_first_source() {
    // v_cmp_gt_u32 vcc, 8, v0 ; v_cndmask_b32_dpp v2, v0, v1 row_ror:1
    let words = [
        0x7D88_0088,
        0x0204_02FA,
        dpp16_ext(0x121, 0xF, 0xF, false, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_cndmask", &module.words);
    let insts = instructions(&module.words);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE)
            .count(),
        1
    );
    assert!(insts.iter().any(|(op, _)| *op == OP_SELECT));
}

#[test]
fn dpp_min_u32_uses_the_unsigned_minimum() {
    // v_min_u32_dpp v2, v0, v1 row_ror:1: GLSL UMin is 38.
    let words = [
        0x2604_02FA,
        dpp16_ext(0x121, 0xF, 0xF, false, false, 0),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_min_u32", &module.words);
    let insts = instructions(&module.words);
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_EXT_INST && operands[3] == 38),
        "UMin"
    );
}

#[test]
fn dpp_demo_words_decode_and_emit() {
    const OUT: u64 = 0x1_0000_0000;
    const FILL_U32: u32 = u32::MAX;
    let int_f16 = |f: f32| -> u32 {
        if f == 0.0 {
            return if f.is_sign_negative() { 0x8000 } else { 0 };
        }
        let bits = f.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3FF;
        sign | ((exp as u32) << 10) | mant
    };
    for (name, words) in dpp_demo_cases() {
        for wave in [32u32, 64u32] {
            let program = build(&words, wave == 64);
            let dpp = program.blocks[0]
                .insts
                .iter()
                .find(|inst| matches!(&inst.fields, Fields::Valu(value) if value.dpp.is_some()))
                .unwrap_or_else(|| panic!("{name}: a DPP instruction"));
            assert!(
                matches!(&dpp.fields, Fields::Valu(value) if value.dpp.is_some()),
                "{name}: the decoder keeps the DPP modifier"
            );
            let thread = program
                .inputs
                .iter()
                .find(|(reg, _)| *reg == Reg::V(0))
                .map(|(_, value)| *value)
                .expect("v0");
            let io = Io {
                inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
                interps: Vec::new(),
                exports: Vec::new(),
                initialized_sgprs: None,
            };
            let module = emit_compute(&program, &io, 2, [wave, 1, 1]).expect("emit");
            let safe_name = name.replace([':', ' '], "_");
            dump_module(&format!("dpp_demo_{safe_name}_w{wave}"), &module.words);
            assert_eq!(module.required_subgroup_size, Some(wave), "{name} w{wave}");
            assert!(module.uses_subgroup_shuffle, "{name} w{wave}");
            assert_eq!(
                module.uses_subgroup_ballot,
                name != "P7 fi:1",
                "{name}: only the fi:0 DPP needs a ballot"
            );
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32],
                wave as usize,
                &mut mem,
            );
            for lane in 0..wave {
                let in_row = lane & 15;
                let want = match name {
                    "P0" => lane,
                    "P1" => {
                        if in_row == 0 {
                            0
                        } else {
                            lane - 1
                        }
                    }
                    "P2" => {
                        if in_row == 0 {
                            lane + 15
                        } else {
                            lane - 1
                        }
                    }
                    "P3" => (lane & !15) | 3,
                    "P4" => {
                        if (16..32).contains(&lane) {
                            FILL_U32
                        } else if in_row == 0 {
                            0
                        } else {
                            lane - 1
                        }
                    }
                    "P5" => {
                        if (in_row >> 2) == 1 {
                            FILL_U32
                        } else if in_row == 0 {
                            0
                        } else {
                            lane - 1
                        }
                    }
                    "P6 bound:0" => {
                        if in_row == 0 {
                            FILL_U32
                        } else {
                            lane
                        }
                    }
                    "P6 bound:1" => {
                        if in_row == 0 {
                            1
                        } else {
                            lane
                        }
                    }
                    "P7 fi:0" => FILL_U32,
                    "P7 fi:1" => {
                        if lane == 0 {
                            1
                        } else {
                            FILL_U32
                        }
                    }
                    "P8" => {
                        if in_row == 0 {
                            0x8000_0000
                        } else {
                            (-(((lane - 1) as f32) - 3.5f32).abs()).to_bits()
                        }
                    }
                    "P9" => {
                        let disabled =
                            (16..32).contains(&lane) || (in_row >> 2) == 1 || in_row == 0;
                        if disabled {
                            FILL_U32
                        } else {
                            (((lane - 1) as f32).abs() - 2.0f32).to_bits()
                        }
                    }
                    "P10" => match lane {
                        1..=3 => (-(lane as f32) * 2.0f32 + 3.0f32).to_bits(),
                        _ => 3.0f32.to_bits(),
                    },
                    "P11" => {
                        if lane < 4 {
                            (-2.0f32).to_bits()
                        } else {
                            (-((lane ^ 3) as f32).abs()).to_bits()
                        }
                    }
                    "P21" => {
                        let lo = if in_row == 0 {
                            0x8000
                        } else {
                            int_f16(-((lane - 1) as f32))
                        };
                        0xCAFE_0000 | lo
                    }
                    "P22" => {
                        let lo = match lane {
                            1 => 0x3C00,
                            2 => 0x4200,
                            3 => 0x4500,
                            _ => 0x3C00,
                        };
                        0x5555_0000 | lo
                    }
                    "P23" => {
                        if (1..=3).contains(&lane) {
                            0x4700_4100
                        } else {
                            0x3C00_3800
                        }
                    }
                    "P24" => {
                        let disabled =
                            (16..32).contains(&lane) || (in_row >> 2) == 1 || in_row == 0;
                        if disabled {
                            FILL_U32
                        } else {
                            (-2.0f32 - ((lane - 1) as f32).abs()).to_bits()
                        }
                    }
                    "P25" => {
                        let lo = if in_row == 0 {
                            0x8000
                        } else {
                            int_f16(-((lane - 1) as f32))
                        };
                        0xABCD_0000 | lo
                    }
                    "P26" => (-((lane ^ 3) as f32)).to_bits(),
                    "P27" => (0x4000 << 16) | int_f16(-((lane ^ 3) as f32)),
                    "P28" => 3u32 << (((lane ^ 1) & 3) + 1),
                    other => panic!("unexpected dpp demo case {other}"),
                };
                assert_eq!(
                    mem[&(OUT + u64::from(lane * 4))],
                    want,
                    "{name} w{wave} lane {lane}"
                );
            }
        }
    }
}

#[test]
fn ds_shuffle_demo_cases_decode_emit_and_execute() {
    const OUT: u64 = 0x1_0000_0000;
    const FILL_U32: u32 = u32::MAX;
    let cases: [(&str, Vec<u32>); 4] = [
        (
            "P12 ds_swizzle_quad",
            vec![
                0x3408_0082,
                0x7E04_02C1,
                0xD8D4_801B,
                0x0200_0000,
                0xDC70_8000,
                0x0000_0204,
                0xBF81_0000,
            ],
        ),
        (
            "P13 ds_swizzle_xor1",
            vec![
                0x3408_0082,
                0x7E04_02C1,
                0xD8D4_041F,
                0x0200_0000,
                0xDC70_8000,
                0x0000_0204,
                0xBF81_0000,
            ],
        ),
        (
            "P14 ds_bpermute_exec",
            vec![
                0x3408_0082,
                0x7E04_02C1,
                0x7D88_0086,
                0xBE8C_246A,
                0xDACC_0004,
                0x0200_0004,
                0xBEFE_040C,
                0xDC70_8000,
                0x0000_0204,
                0xBF81_0000,
            ],
        ),
        (
            "P15 ds_bpermute_half_wrap",
            vec![
                0x3408_0082,
                0x7E04_02C1,
                0xDACC_0084,
                0x0200_0004,
                0xDC70_8000,
                0x0000_0204,
                0xBF81_0000,
            ],
        ),
    ];
    for (name, words) in cases {
        for wave in [32u32, 64u32] {
            let program = build(&words, wave == 64);
            let module =
                emit_compute(&program, &thread_id_io(&program), 2, [wave, 1, 1]).expect("emit");
            assert_eq!(module.lds_array_bytes, 0);
            assert_eq!(module.required_subgroup_size, Some(wave));
            assert!(module.uses_subgroup_shuffle);
            assert!(module.uses_subgroup_ballot);
            let safe = name.replace(' ', "_");
            dump_module(&format!("dpp_demo_{safe}_w{wave}"), &module.words);
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32],
                wave as usize,
                &mut mem,
            );
            for lane in 0..wave {
                let want = match name {
                    "P12 ds_swizzle_quad" => lane ^ 3,
                    "P13 ds_swizzle_xor1" => lane ^ 1,
                    "P15 ds_bpermute_half_wrap" => (lane & !31) | ((lane + 1) & 31),
                    _ => {
                        if lane < 5 {
                            lane + 1
                        } else if lane == 5 {
                            0
                        } else {
                            FILL_U32
                        }
                    }
                };
                assert_eq!(
                    mem[&(OUT + u64::from(lane * 4))],
                    want,
                    "{name} w{wave} lane {lane}"
                );
            }
        }
    }
}

#[test]
fn ds_bpermute_and_swizzle_half_wave_isolation_wave32_and_wave64() {
    const OUT: u64 = 0x1_0000_0000;
    // Wave32: v1 = v0 + 100, v2 = 0; narrow EXEC to lanes 0..30 (lane 31 inactive).
    // - ds_bpermute_b32 offset:128 wraps (128 >> 2) & 31 == 0 -> reads lane 0 (100)
    // - ds_bpermute_b32 offset:124 reads (124 >> 2) & 31 == 31 -> inactive -> returns 0
    let w32_words = [
        0x4A02_00FF, // v_add_nc_u32 v1, 100, v0
        100,
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_009F, // v_cmp_gt_u32 vcc, 31, v0 (lanes 0..30)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xDACC_0080, // ds_bpermute_b32 v4, v2, v1 offset:128
        0x0400_0102,
        0xDACC_007C, // ds_bpermute_b32 v5, v2, v1 offset:124
        0x0500_0102,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3410_0083, // v_lshlrev_b32 v8, 3, v0
        0xDC70_8000, // global_store_dword v8, v4, s[0:1]
        0x0000_0408,
        0xDC70_8004, // global_store_dword v8, v5, s[0:1] offset:4
        0x0000_0508,
        0xBF81_0000,
    ];
    let p32 = build(&w32_words, false);
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 2, [32, 1, 1]).expect("emit wave32");
    dump_module("ds_bpermute_w32_wrap", &m32.words);
    let mut mem32 = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m32.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem32,
    );
    for lane in 0u32..31 {
        let base = OUT + u64::from(lane) * 8;
        assert_eq!(mem32[&base], 100, "w32 wrapped bpermute lane {lane}");
        assert_eq!(mem32[&(base + 4)], 0, "w32 inactive source lane {lane}");
    }

    // Wave64: v1 = v0 + 100 (100..163), v2 = 0.
    // - ds_bpermute_b32 v3, v2, v1 offset:0 -> lanes 0..31 read 100, lanes 32..63 read 132
    // - ds_bpermute_b32 v4, v2, v1 offset:128 -> lanes 0..31 read 100, lanes 32..63 read 132
    // - ds_swizzle_b32 v5, v1 offset:0x08A0 (and=0, or=5, xor=2 -> local 7)
    //   -> lanes 0..31 read lane 7 (107), lanes 32..63 read lane 39 (139)
    let w64_words = [
        0x4A02_00FF, // v_add_nc_u32 v1, 100, v0
        100,
        0x7E04_0280, // v_mov_b32 v2, 0
        0xDACC_0000, // ds_bpermute_b32 v3, v2, v1 offset:0
        0x0300_0102,
        0xDACC_0080, // ds_bpermute_b32 v4, v2, v1 offset:128
        0x0400_0102,
        0xD8D4_08A0, // ds_swizzle_b32 v5, v1 offset:0x08A0
        0x0500_0001,
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0xDC70_8000,
        0x0000_0308,
        0xDC70_8004,
        0x0000_0408,
        0xDC70_8008,
        0x0000_0508,
        0xBF81_0000,
    ];
    let p64 = build(&w64_words, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 2, [64, 1, 1]).expect("emit wave64");
    dump_module("ds_shuffle_w64_half_isolation", &m64.words);
    let mut mem64 = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &m64.words,
        &[OUT as u32, (OUT >> 32) as u32],
        64,
        &mut mem64,
    );
    for lane in 0u32..64 {
        let base = OUT + u64::from(lane) * 16;
        let half_first = if lane < 32 { 100 } else { 132 };
        let swizzle_want = if lane < 32 { 107 } else { 139 };
        assert_eq!(mem64[&base], half_first, "w64 offset:0 lane {lane}");
        assert_eq!(mem64[&(base + 4)], half_first, "w64 offset:128 lane {lane}");
        assert_eq!(mem64[&(base + 8)], swizzle_want, "w64 swizzle lane {lane}");
    }
}

#[test]
fn dpp_quad_perm_keeps_the_quad_base() {
    // quad_perm:[0,1,2,3] must be the identity in every four-lane quad. Lane
    // 4 reads lane 4, not lane 0, so the source base is `lane & ~3`.
    for lane in 0..64 {
        assert_eq!(dpp16_source(0x0E4, lane), Some((lane, true)), "lane {lane}");
    }
    let words = [
        0x7E04_02FA,
        dpp16_ext(0x0E4, 0xF, 0xF, false, false, 0),
        0xBF81_0000,
    ];
    let module = dpp_emit(&words, true, [64, 1, 1]);
    dump_module("dpp_quad_identity", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let quad_mask = constant_id(&insts, u32_type, 0xFFFF_FFFC);
    let shuffle = insts
        .iter()
        .find(|(op, _)| *op == OP_GROUP_NON_UNIFORM_SHUFFLE)
        .map(|(_, operands)| *operands)
        .expect("shuffle");
    let source = defined_by(&insts, OP_BITWISE_OR, shuffle[4]).expect("the source lane OR");
    assert!(
        defined_by(&insts, OP_BITWISE_AND, source[2]).is_some_and(|base| base[3] == quad_mask),
        "the source lane OR uses the quad base (lane & ~3)"
    );
}

#[test]
fn vop3_compare_sgpr_pair_feeds_logic_cndmask_and_saveexec() {
    // Push s[0:1] = output addr, s2 = a, s3 = b, s4 = c.
    // v_cmp_gt_u32 s[12:13], s2, 10
    // v_cmp_lt_u32 s[14:15], s3, 20
    // s_and_b64 s[16:17], s[12:13], s[14:15]   -> a > 10 && b < 20
    // s_or_b64  s[18:19], s[12:13], s[14:15]   -> a > 10 || b < 20
    // s_xor_b64 s[20:21], s[12:13], s[14:15]   -> (a > 10) ^ (b < 20)
    // s_andn2_b64 s[22:23], s[12:13], s[14:15] -> (a > 10) && !(b < 20)
    // s_orn2_b64  s[24:25], s[12:13], s[14:15] -> (a > 10) || !(b < 20)
    // s_not_b64   s[26:27], s[12:13]           -> !(a > 10)
    // s_mov_b64   s[28:29], s[16:17]
    // v_cndmask_b32 v1..v7, 0, 1, s[..]
    // s_and_saveexec_b64 s[30:31], s[28:29]    -> narrow EXEC to a > 10 && b < 20
    // v_mov_b32 v8, s4                         -> only written when active (else 0x99)
    // s_mov_b64 exec, s[30:31]
    // store v1..v8 at +0..+28
    let words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7E10_02FF,    // v_mov_b32 v8, lit(0x99)
        0x0000_0099,
        0x7E12_0281, // v_mov_b32 v9, 1
        0xD4C4_000C, // v_cmp_gt_u32 s[12:13], s2, 10
        0x0001_1402, // src0=s2, src1=10 (128+10=138=0x8A -> 0x8A<<9 = 0x11400)
        0xD4C1_000E, // v_cmp_lt_u32 s[14:15], s3, 20
        0x0001_2803, // src0=s3, src1=20 (128+20=148=0x94 -> 0x94<<9 = 0x12800)
        0x8790_0E0C, // s_and_b64 s[16:17], s[12:13], s[14:15]
        0x8892_0E0C, // s_or_b64 s[18:19], s[12:13], s[14:15]
        0x8994_0E0C, // s_xor_b64 s[20:21], s[12:13], s[14:15]
        0x8A96_0E0C, // s_andn2_b64 s[22:23], s[12:13], s[14:15]
        0x8B98_0E0C, // s_orn2_b64 s[24:25], s[12:13], s[14:15]
        0xBE9A_080C, // s_not_b64 s[26:27], s[12:13]
        0xBE9C_0410, // s_mov_b64 s[28:29], s[16:17]
        0xD501_0001, // v_cndmask_b32 v1, v0, v9, s[16:17]
        0x0042_1300,
        0xD501_0002, // v_cndmask_b32 v2, v0, v9, s[18:19]
        0x004A_1300,
        0xD501_0003, // v_cndmask_b32 v3, v0, v9, s[20:21]
        0x0052_1300,
        0xD501_0004, // v_cndmask_b32 v4, v0, v9, s[22:23]
        0x005A_1300,
        0xD501_0005, // v_cndmask_b32 v5, v0, v9, s[24:25]
        0x0062_1300,
        0xD501_0006, // v_cndmask_b32 v6, v0, v9, s[26:27]
        0x006A_1300,
        0xD501_0007, // v_cndmask_b32 v7, v0, v9, s[28:29]
        0x0072_1300,
        0xBE9E_241C, // s_and_saveexec_b64 s[30:31], s[28:29]
        0x7E10_0204, // v_mov_b32 v8, s4
        0xBEFE_041E, // s_mov_b64 exec, s[30:31]
        0xDC70_8000,
        0x0000_0100,
        0xDC70_8004,
        0x0000_0200,
        0xDC70_8008,
        0x0000_0300,
        0xDC70_800C,
        0x0000_0400,
        0xDC70_8010,
        0x0000_0500,
        0xDC70_8014,
        0x0000_0600,
        0xDC70_8018,
        0x0000_0700,
        0xDC70_801C,
        0x0000_0800,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let program = build(&words, wave64);
        assert_eq!(program.blocks[0].insts[3].name(), "v_cmp_gt_u32");
        assert_eq!(program.blocks[0].insts[8].name(), "s_andn2_b64");
        assert_eq!(program.blocks[0].insts[9].name(), "s_orn2_b64");
        let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
        dump_module(&format!("vop3_cmp_sgpr_w64_{wave64}"), &module.words);

        const OUT: u64 = 0x1000;
        for (a, b) in [(5u32, 25u32), (15, 25), (5, 10), (15, 10)] {
            let p = a > 10;
            let q = b < 20;
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32, a, b, 0x777],
                &mut mem,
            );
            assert_eq!(mem[&OUT], u32::from(p && q));
            assert_eq!(mem[&(OUT + 4)], u32::from(p || q));
            assert_eq!(mem[&(OUT + 8)], u32::from(p ^ q));
            assert_eq!(mem[&(OUT + 12)], u32::from(p && !q));
            assert_eq!(mem[&(OUT + 16)], u32::from(p || !q));
            assert_eq!(mem[&(OUT + 20)], u32::from(!p));
            assert_eq!(mem[&(OUT + 24)], u32::from(p && q));
            assert_eq!(mem[&(OUT + 28)], if p && q { 0x777 } else { 0x99 });
        }
    }
}

#[test]
fn vop3_compare_sgpr_pair_under_exec_and_diamond_phi_preserve_and_merge() {
    // Test 1: uninitialized s[12:13] written by v_cmp_gt_u32 under narrowed EXEC.
    // s_mov_b64 s[14:15], exec
    // v_cmpx_eq_u32 1, s2          ; active only if s2 == 1
    // v_cmp_gt_u32 s[12:13], s3, 5 ; writes s[12:13] under narrowed EXEC
    // s_mov_b64 exec, s[14:15]
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, 1 ; v_mov_b32 v2, 0
    // v_cndmask_b32 v3, v0, v1, s[12:13]
    // global_store_dword v2, v3, s[0:1] ; s_endpgm
    let under_exec_words = [
        0x7E08_0202u32, // v_mov_b32 v4, s2
        0x7E0A_0203,    // v_mov_b32 v5, s3
        0xBE8E_047E,    // s_mov_b64 s[14:15], exec
        0x7DA4_0881,    // v_cmpx_eq_u32 1, v4
        0xD4C4_000C,    // v_cmp_gt_u32 s[12:13], v5, 5
        0x0001_0B05,    // src0=v5 (261=0x105), src1=5 (133=0x85 -> 0x85<<9 = 0x10A00)
        0xBEFE_040E,    // s_mov_b64 exec, s[14:15]
        0x7E00_0280,    // v_mov_b32 v0, 0
        0x7E02_0281,    // v_mov_b32 v1, 1
        0xD501_0003,    // v_cndmask_b32 v3, v0, v1, s[12:13]
        0x0032_0300,
        0xDC70_8000, // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000,
    ];
    let prog_exec = build(&under_exec_words, true);
    let mod_exec = emit_compute(&prog_exec, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("vop3_cmp_sgpr_under_exec", &mod_exec.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&mod_exec.words, &[0x1000, 0, 1, 10], &mut mem);
    assert_eq!(mem[&0x1000], 1, "active lane computes 10 > 5");
    eval_spirv(&mod_exec.words, &[0x1000, 0, 0, 10], &mut mem);
    assert_eq!(mem[&0x1000], 0, "inactive lane zeroes s[12:13]");

    // Test 2: Diamond over s_cbranch_scc1 producing s[12:13] in both arms and
    // merging through a Bool phi consumed by v_cndmask_b32.
    // s_cmp_eq_u32 s2, 0
    // s_cbranch_scc1 -> arm1
    // arm0: v_cmp_gt_u32 s[12:13], s3, 5 ; s_branch -> join
    // arm1: v_cmp_lt_u32 s[12:13], s3, 5
    // join: v_cndmask_b32 v3, 0, 1, s[12:13] ; store v3
    let diamond_words = [
        0xBF06_8002u32, // 0: s_cmp_eq_u32 s2, 0
        0xBF85_0003,    // 4: s_cbranch_scc1 -> 20
        0xD4C4_000C,    // 8: v_cmp_gt_u32 s[12:13], s3, 5
        0x0001_0A03,
        0xBF82_0002, // 16: s_branch -> 28
        0xD4C1_000C, // 20: v_cmp_lt_u32 s[12:13], s3, 5
        0x0001_0A03,
        0x7E00_0280, // 28: v_mov_b32 v0, 0
        0x7E02_0281, // 32: v_mov_b32 v1, 1
        0xD501_0003, // 36: v_cndmask_b32 v3, v0, v1, s[12:13]
        0x0032_0300,
        0xDC70_8000, // 44: global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000, // 52: s_endpgm
    ];
    let prog_diamond = build(&diamond_words, true);
    let mod_diamond = emit_compute(&prog_diamond, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("vop3_cmp_sgpr_diamond_phi", &mod_diamond.words);
    assert!(opcodes(&mod_diamond.words).contains(&OP_PHI));
    for (sel, val, want) in [(0, 10, 0), (0, 2, 1), (1, 10, 1), (1, 2, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&mod_diamond.words, &[0x1000, 0, sel, val], &mut mem);
        assert_eq!(mem[&0x1000], want, "sel={sel} val={val}");
    }
}

#[test]
fn mask_pair_logic_and_saveexec_support_live_scc_branching() {
    // v_cmp_gt_u32 s[12:13], v0, s2
    // s_and_b64 s[14:15], s[12:13], exec
    // s_cbranch_scc0 -> skip
    // v_mov_b32 v1, 42
    // skip: store v1 at [s[0:1]]
    let words = [
        0x7E04_0280u32, // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD4C4_000C,    // v_cmp_gt_u32 s[12:13], v0, s2
        0x0000_0500,
        0x878E_7E0C, // s_and_b64 s[14:15], s[12:13], exec
        0xBF84_0001, // s_cbranch_scc0 -> skip
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xDC70_8000, // global_store_dword v2, v1, s[0:1]
        0x0000_0102,
        0xBF81_0000,
    ];
    let program = build(&words, true);
    let module = emit_compute(&program, &thread_id_io(&program), 3, [64, 1, 1]).expect("emit");
    assert_eq!(module.required_subgroup_size, Some(64));
    assert!(module.uses_subgroup_ballot);
    dump_module("mask_pair_scc_branch", &module.words);
    for (threshold, want) in [
        (64u32, 7u32), // empty wave64 mask -> SCC = 0
        (10, 42),      // low + upper halves -> SCC = 1
        (31, 42),      // upper-half-only (lanes 32..63) -> SCC = 1
        (62, 42),      // lane 63 only (bit 63) -> SCC = 1
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0, threshold], 64, &mut mem);
        assert_eq!(mem[&0x1000], want, "s_and_b64 threshold={threshold}");
    }

    // Also test s_and_saveexec_b64 + s_cbranch_scc0 in both wave32 and wave64.
    let saveexec_words = [
        0x7E04_0280u32, // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD4C4_000C,    // v_cmp_gt_u32 s[12:13], v0, s2
        0x0000_0500,
        0xBE8E_240C, // s_and_saveexec_b64 s[14:15], s[12:13]
        0xBF84_0001, // s_cbranch_scc0 -> skip
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xDC70_8000, // global_store_dword v2, v1, s[0:1]
        0x0000_0102,
        0xBF81_0000,
    ];
    let saveexec_w32 = build(&saveexec_words, false);
    let saveexec_w32_mod =
        emit_compute(&saveexec_w32, &thread_id_io(&saveexec_w32), 3, [32, 1, 1]).expect("emit");
    assert_eq!(saveexec_w32_mod.required_subgroup_size, Some(32));
    assert!(saveexec_w32_mod.uses_subgroup_ballot);
    dump_module("saveexec_scc_branch", &saveexec_w32_mod.words);
    for (threshold, want) in [(32u32, 7u32), (30, 42)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &saveexec_w32_mod.words,
            &[0x1000, 0, threshold],
            32,
            &mut mem,
        );
        assert_eq!(mem[&0x1000], want, "saveexec w32 threshold={threshold}");
    }

    let saveexec_w64 = build(&saveexec_words, true);
    let saveexec_w64_mod =
        emit_compute(&saveexec_w64, &thread_id_io(&saveexec_w64), 3, [64, 1, 1]).expect("emit");
    dump_module("saveexec_scc_branch_w64", &saveexec_w64_mod.words);
    for (threshold, want) in [(64u32, 7u32), (31, 42), (62, 42)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &saveexec_w64_mod.words,
            &[0x1000, 0, threshold],
            64,
            &mut mem,
        );
        assert_eq!(mem[&0x1000], want, "saveexec w64 threshold={threshold}");
    }

    // An unaligned cndmask mask source (s[13:14]) stays refused by name; an
    // integer pair mask (s[0:1]) is bit `lane` per invocation (#379).
    let bad_cnd_odd = build(&[0xD501_0003, 0x0035_0280, 0xBF81_0000], true);
    assert_eq!(compute_refusal(&bad_cnd_odd, 0), "cndmask mask");
    let bad_cnd_int = build(&[0xD501_0003, 0x0001_0280, 0xBF81_0000], true);
    emit_compute(&bad_cnd_int, &no_io(), 2, [64, 1, 1]).expect("integer pair cndmask mask (#379)");
}

#[test]
fn compare_old_mask_and_wave32_upper_half_edge_cases_are_handled_soundly() {
    // 1. Push-bound compare destination s[2:3] under narrowed EXEC cleanly
    // overwrites s[2:3] (v_cmp_* never reads its old destination) and zeroes
    // inactive lanes. Both narrowed-EXEC and full-EXEC overwrites emit cleanly.
    let push_cmp_under_exec = [
        0x7E08_0202u32, // v_mov_b32 v4, s2
        0x7E0A_0203,    // v_mov_b32 v5, s3
        0xBE8E_047E,    // s_mov_b64 s[14:15], exec
        0x7DA4_0881,    // v_cmpx_eq_u32 1, v4
        0xD4C4_0002,    // v_cmp_gt_u32 s[2:3], v5, 5
        0x0001_0B05,
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xD501_0003, // v_cndmask_b32 v3, v0, v1, s[2:3]
        0x000A_0300,
        0xDC70_8000, // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000,
    ];
    let prog_push_exec = build(&push_cmp_under_exec, true);
    let mod_push_exec =
        emit_compute(&prog_push_exec, &no_io(), 4, [1, 1, 1]).expect("push overwrite under exec");
    dump_module("vop3_cmp_push_overwrite_under_exec", &mod_push_exec.words);
    for (active, val, want) in [(1u32, 10u32, 1u32), (0, 10, 0), (1, 2, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&mod_push_exec.words, &[0x1000, 0, active, val], &mut mem);
        assert_eq!(mem[&0x1000], want, "active={active} val={val}");
    }

    let push_cmp_no_exec = [
        0xD4C4_0002u32, // v_cmp_gt_u32 s[2:3], s2, 5
        0x0001_0A02,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xD501_0003, // v_cndmask_b32 v3, v0, v1, s[2:3]
        0x000A_0300,
        0xDC70_8000, // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000,
    ];
    let prog_push_no_exec = build(&push_cmp_no_exec, true);
    let mod_push = emit_compute(&prog_push_no_exec, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("vop3_cmp_push_overwrite_no_exec", &mod_push.words);
    for (val, want) in [(2u32, 0u32), (9u32, 1u32)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&mod_push.words, &[0x1000, 0, val, 0], &mut mem);
        assert_eq!(mem[&0x1000], want);
    }

    // 2. Integer-initialized s[12:13] before masked compare under narrowed EXEC
    // is cleanly overwritten and zeroes inactive lanes in both wave64 and wave32.
    let int_init_lo = [
        0xBE8C_0382u32, // s_mov_b32 s12, 2
        0xBE8D_0380,    // s_mov_b32 s13, 0
        0x7E08_0202,    // v_mov_b32 v4, s2
        0x7E0A_0203,    // v_mov_b32 v5, s3
        0xBE8E_047E,    // s_mov_b64 s[14:15], exec
        0x7DA4_0881,    // v_cmpx_eq_u32 1, v4
        0xD4C4_000C,    // v_cmp_gt_u32 s[12:13], v5, 5
        0x0001_0B05,
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xD501_0003, // v_cndmask_b32 v3, v0, v1, s[12:13]
        0x0032_0300,
        0xDC70_8000, // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000,
    ];
    for wave64 in [true, false] {
        let m = emit_compute(&build(&int_init_lo, wave64), &no_io(), 4, [1, 1, 1])
            .expect("integer SGPR pair overwritten by v_cmp under narrowed EXEC");
        dump_module(&format!("vop3_cmp_int_init_lo_w64_{wave64}"), &m.words);
        for (active, val, want) in [(1u32, 10u32, 1u32), (0, 10, 0), (1, 2, 0)] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(&m.words, &[0x1000, 0, active, val], &mut mem);
            assert_eq!(mem[&0x1000], want, "w64={wave64} active={active} val={val}");
        }
    }

    // Same if only the high dword in wave64 was initialized as an integer.
    let int_init_hi = [
        0xD4C4_000Cu32, // v_cmp_gt_u32 s[12:13], s3, 5
        0x0001_0A03,
        0xBE8D_0382, // s_mov_b32 s13, 2
        0x7E08_0202, // v_mov_b32 v4, s2
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7DA4_0881, // v_cmpx_eq_u32 1, v4
        0xD4C4_000C, // v_cmp_gt_u32 s[12:13], s3, 5
        0x0001_0A03,
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xD501_0003, // v_cndmask_b32 v3, v0, v1, s[12:13]
        0x0032_0300,
        0xDC70_8000, // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000,
    ];
    let m_hi = emit_compute(&build(&int_init_hi, true), &no_io(), 4, [1, 1, 1])
        .expect("high-dword int overwrite under narrowed EXEC");
    dump_module("vop3_cmp_int_init_hi", &m_hi.words);
    for (active, val, want) in [(1u32, 10u32, 1u32), (0, 10, 0), (1, 2, 0)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&m_hi.words, &[0x1000, 0, active, val], &mut mem);
        assert_eq!(mem[&0x1000], want, "int_init_hi active={active} val={val}");
    }

    // 3. Wave32 upper-32-bit tracking through mask operations into live SCC:
    // s_not_b64 flips s13=0 into 0xFFFFFFFF; s_and_b64 with itself preserves
    // 0xFFFFFFFF in s17, so live SCC must be refused ("scc after arithmetic").
    let wave32_not_then_and_self = [
        0xBE8D_0380u32, // s_mov_b32 s13, 0
        0x7E00_0280,    // v_mov_b32 v0, 0
        0xD4C2_000C,    // v_cmp_eq_u32 s12, v0, v0
        0x0002_0100,
        0xBE8E_080C, // s_not_b64 s[14:15], s[12:13]
        0x8790_0E0E, // s_and_b64 s[16:17], s[14:15], s[14:15]
        0xBF84_0001, // s_cbranch_scc0 -> end
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xBF81_0000,
    ];
    assert_eq!(
        compute_refusal(&build(&wave32_not_then_and_self, false), 2),
        "scc after arithmetic"
    );

    // Masking with EXEC (upper 32 bits zero) or double-complement restores
    // zero upper bits so live SCC emits cleanly in wave32 and matches both
    // empty and non-empty wave results.
    let wave32_not_then_and_exec = [
        0xBE8D_0380u32, // s_mov_b32 s13, 0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD4C1_000C,    // v_cmp_lt_u32 s12, v0, s2
        0x0000_0500,
        0xBE8E_080C, // s_not_b64 s[14:15], s[12:13]
        0x8790_7E0E, // s_and_b64 s[16:17], s[14:15], exec
        0xBF84_0001, // s_cbranch_scc0 -> store
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xDC70_8000,
        0x0000_0102,
        0xBF81_0000,
    ];
    let prog_exec_clean = build(&wave32_not_then_and_exec, false);
    let mod_exec_clean = emit_compute(
        &prog_exec_clean,
        &thread_id_io(&prog_exec_clean),
        3,
        [32, 1, 1],
    )
    .expect("and with exec clears wave32 upper bits");
    dump_module("wave32_not_and_exec_scc", &mod_exec_clean.words);
    for (threshold, want) in [(32u32, 7u32), (31, 42)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_exec_clean.words, &[0x1000, 0, threshold], 32, &mut mem);
        assert_eq!(mem[&0x1000], want, "wave32 not&exec threshold={threshold}");
    }

    let wave32_double_not_scc = [
        0xBE8D_0380u32, // s_mov_b32 s13, 0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD4C1_000C,    // v_cmp_lt_u32 s12, v0, s2
        0x0000_0500,
        0xBE8E_080C, // s_not_b64 s[14:15], s[12:13]
        0xBE90_080E, // s_not_b64 s[16:17], s[14:15]
        0x8792_1010, // s_and_b64 s[18:19], s[16:17], s[16:17]
        0xBF84_0001, // s_cbranch_scc0 -> store
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xDC70_8000,
        0x0000_0102,
        0xBF81_0000,
    ];
    let prog_double_not = build(&wave32_double_not_scc, false);
    let mod_double_not = emit_compute(
        &prog_double_not,
        &thread_id_io(&prog_double_not),
        3,
        [32, 1, 1],
    )
    .expect("double complement restores zero wave32 upper bits");
    dump_module("wave32_double_not_scc", &mod_double_not.words);
    for (threshold, want) in [(0u32, 7u32), (1, 42)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&mod_double_not.words, &[0x1000, 0, threshold], 32, &mut mem);
        assert_eq!(mem[&0x1000], want, "wave32 !!cmp threshold={threshold}");
    }

    // 4. Wave32 s_and_saveexec_b32 writes a 1-dword low mask (old EXEC_LO, e.g.
    // 0xFFFF_FFFF), NOT an upper-32-bit zero dword; using that saved dword as
    // the high half of a subsequent 64-bit mask op with live SCC must be refused.
    let wave32_saveexec_b32_hi_scc = [
        0xD4C1_000Eu32, // v_cmp_lt_u32 s14, 1, 0
        0x0001_0081,
        0xD4C2_000C, // v_cmp_eq_u32 s12, 0, 0
        0x0001_0080,
        0xBE8F_3C0C, // s_and_saveexec_b32 s15, s12
        0x8790_0E0E, // s_and_b64 s[16:17], s[14:15], s[14:15]
        0xBF84_0001, // s_cbranch_scc0 -> end
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xBF81_0000,
    ];
    assert_eq!(
        compute_refusal(&build(&wave32_saveexec_b32_hi_scc, false), 2),
        "scc after arithmetic"
    );

    // 5. Block-0 loop header (entry_preheader) overwriting push-bound s[4:5]
    // with v_cmp_* inside the loop must refuse the entry U32 -> Bool phi
    // coercion as "phi mask" instead of emitting OP_I_NOT_EQUAL.
    let mut loop_prog = build(
        &[
            0xBE84_0380u32, // 0: s_mov_b32 s4, 0
            0xBF07_8404,    // 4: s_cmp_lg_u32 s4, 4
            0xBF85_0001,    // 8: s_cbranch_scc1 -> 16 (latch)
            0xBF81_0000,    // 12: s_endpgm (exit)
            0xD4C4_0004,    // 16: v_cmp_gt_u32 s[4:5], v0, 5
            0x0001_0B00,
            0xBF82_FFFA, // 24: s_branch -> 4
        ],
        false,
    );
    let init = loop_prog.blocks[0].insts[0].writes[0].1;
    let mut header = loop_prog.blocks.remove(
        loop_prog
            .blocks
            .iter()
            .position(|b| b.offset == 4)
            .expect("header"),
    );
    let mut exit = loop_prog.blocks.remove(
        loop_prog
            .blocks
            .iter()
            .position(|b| b.offset == 12)
            .expect("exit"),
    );
    let mut latch = loop_prog.blocks.remove(
        loop_prog
            .blocks
            .iter()
            .position(|b| b.offset == 16)
            .expect("latch"),
    );
    let cmp_val = latch
        .insts
        .iter()
        .find(|inst| inst.name() == "v_cmp_gt_u32")
        .expect("compare")
        .writes[0]
        .1;
    for phi in &mut header.phis {
        if phi.reg == crate::ir::Reg::S(4) {
            phi.args = vec![cmp_val];
        }
    }
    header.exit = crate::ir::Exit::Branch {
        taken: 2,
        not_taken: 1,
    };
    header.preds = vec![2];
    exit.preds = vec![0];
    latch.exit = crate::ir::Exit::Jump(0);
    latch.preds = vec![0];
    loop_prog.blocks = vec![header, exit, latch];
    loop_prog.inputs.push((crate::ir::Reg::S(4), init));
    assert_eq!(compute_refusal(&loop_prog, 5), "phi mask");

    // 6. Partial-wave workgroups (e.g. [1, 1, 1] in wave64) leave unlaunched
    // bits at 0 in EXEC; s_not_b64 flips those bits to 1 so live SCC must be
    // refused, whereas masking with EXEC or double-complement keeps them 0.
    let partial_wave_not_scc = [
        0xBE8C_047Eu32, // s_mov_b64 s[12:13], exec
        0xBE8E_080C,    // s_not_b64 s[14:15], s[12:13]
        0xBF84_0001,    // s_cbranch_scc0 -> end
        0x7E02_02AA,    // v_mov_b32 v1, 42
        0xBF81_0000,
    ];
    assert_eq!(
        compute_refusal(&build(&partial_wave_not_scc, true), 2),
        "scc after arithmetic"
    );
    assert_eq!(
        compute_refusal(&build(&partial_wave_not_scc, false), 2),
        "scc after arithmetic"
    );

    let partial_wave_not_then_and_exec = [
        0x7E04_0280u32, // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xBE8C_047E,    // s_mov_b64 s[12:13], exec
        0xBE8E_080C,    // s_not_b64 s[14:15], s[12:13]
        0x8790_7E0E,    // s_and_b64 s[16:17], s[14:15], exec
        0xBF84_0001,    // s_cbranch_scc0 -> store
        0x7E02_02AA,    // v_mov_b32 v1, 42
        0xDC70_8000,
        0x0000_0102,
        0xBF81_0000,
    ];
    let mod_partial_and_exec = emit_compute(
        &build(&partial_wave_not_then_and_exec, true),
        &no_io(),
        2,
        [1, 1, 1],
    )
    .expect("and with exec clears partial-wave unlaunched bits");
    dump_module("partial_wave_not_and_exec_scc", &mod_partial_and_exec.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&mod_partial_and_exec.words, &[0x1000, 0], &mut mem);
    assert_eq!(mem[&0x1000], 7, "!(exec) & exec is 0 so SCC == 0");
}

#[test]
fn vcmp_under_narrowed_exec_zeroes_inactive_lanes_vopc_and_vop3_across_wave_widths() {
    // Preload vcc and s[12:13] with all-true masks, and s[14:15] with integer
    // -1, then narrow EXEC to lanes 0..4 and execute v_cmp_eq_u32 (true for
    // all lanes) into each destination. After restoring EXEC, inactive lanes
    // 4..8 must read false (0), proving inactive lanes are forced to zero
    // regardless of prior mask or integer contents.
    let words = [
        0x7E02_0280u32, // v_mov_b32 v1, 0
        0x7E0A_0280,    // v_mov_b32 v5, 0
        0x7E0C_0281,    // v_mov_b32 v6, 1
        0x7D84_0280,    // v_cmp_eq_u32 vcc, 0, v1       (preload all-1s vcc)
        0xD4C2_000C,    // v_cmp_eq_u32 s[12:13], 0, v1   (preload all-1s mask pair)
        0x0002_0280,
        0xBE8E_03C1, // s_mov_b32 s14, -1              (preload integer -1)
        0xBE8F_03C1, // s_mov_b32 s15, -1
        0xBE90_047E, // s_mov_b64 s[16:17], exec
        0x7DA8_0084, // v_cmpx_gt_u32 4, v0            (active iff v0 < 4)
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0xD4C2_000C, // v_cmp_eq_u32 s[12:13], 0, v1
        0x0002_0280,
        0xD4C2_000E, // v_cmp_eq_u32 s[14:15], 0, v1
        0x0002_0280,
        0xBEFE_0410, // s_mov_b64 exec, s[16:17]
        0x0204_0D05, // v_cndmask_b32 v2, v5, v6, vcc
        0xD501_0003, // v_cndmask_b32 v3, v5, v6, s[12:13]
        0x0032_0D05,
        0xD501_0004, // v_cndmask_b32 v4, v5, v6, s[14:15]
        0x003A_0D05,
        0x3400_0084, // v_lshlrev_b32 v0, 4, v0
        0xDC70_8000, // global_store_dword v0, v2, s[0:1] offset:0
        0x0000_0200,
        0xDC70_8004, // global_store_dword v0, v3, s[0:1] offset:4
        0x0000_0300,
        0xDC70_8008, // global_store_dword v0, v4, s[0:1] offset:8
        0x0000_0400,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let wave_width = if wave64 { 64 } else { 32 };
        let program = build(&words, wave64);
        let module =
            emit_compute(&program, &thread_id_io(&program), 2, [wave_width, 1, 1]).expect("emit");
        dump_module(&format!("vcmp_exec_zero_w64_{wave64}"), &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0], 8, &mut mem);
        for lane in 0..8u64 {
            let want = u32::from(lane < 4);
            assert_eq!(
                mem[&(0x1000 + lane * 16)],
                want,
                "w64={wave64} lane={lane} vcc"
            );
            assert_eq!(
                mem[&(0x1000 + lane * 16 + 4)],
                want,
                "w64={wave64} lane={lane} s[12:13]"
            );
            assert_eq!(
                mem[&(0x1000 + lane * 16 + 8)],
                want,
                "w64={wave64} lane={lane} s[14:15]"
            );
        }
    }
}

#[test]
fn vcmp_zeroes_unlaunched_lanes_in_partial_wave_for_live_scc() {
    // In a partial-wave workgroup ([1, 1, 1]), `v_cmp_*` overwrites an
    // all-ones SGPR pair and zeroes unlaunched lanes via `EXEC & cmp`, so
    // `s_and_b64 s[14:15], s[12:13], s[12:13]` + `s_cbranch_scc0` is sound.
    let wave64_words = [
        0xBE8C_03C1u32, // s_mov_b32 s12, -1
        0xBE8D_03C1,    // s_mov_b32 s13, -1
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD4C4_000C,    // v_cmp_gt_u32 s[12:13], s2, v0
        0x0002_0002,
        0x878E_0C0C, // s_and_b64 s[14:15], s[12:13], s[12:13]
        0xBF84_0001, // s_cbranch_scc0 -> store
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xDC70_8000, // global_store_dword v2, v1, s[0:1]
        0x0000_0102,
        0xBF81_0000,
    ];
    let prog64 = build(&wave64_words, true);
    let mod64 =
        emit_compute(&prog64, &thread_id_io(&prog64), 3, [1, 1, 1]).expect("partial wave64 scc");
    dump_module("vcmp_partial_wave64_scc", &mod64.words);
    for (rhs, want) in [(0u32, 7u32), (1, 42)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&mod64.words, &[0x1000, 0, rhs], &mut mem);
        assert_eq!(mem[&0x1000], want, "partial wave64 rhs={rhs}");
    }

    // In wave32 partial-wave with s13=0, v_cmp_gt_u32 s12 zeroes unlaunched
    // lanes 1..32 in s12 so live SCC after s_and_b64 emits cleanly.
    let wave32_words = [
        0xBE8C_03C1u32, // s_mov_b32 s12, -1
        0xBE8D_0380,    // s_mov_b32 s13, 0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0x7E02_0287,    // v_mov_b32 v1, 7
        0xD4C4_000C,    // v_cmp_gt_u32 s12, s2, v0
        0x0002_0002,
        0x878E_0C0C, // s_and_b64 s[14:15], s[12:13], s[12:13]
        0xBF84_0001, // s_cbranch_scc0 -> store
        0x7E02_02AA, // v_mov_b32 v1, 42
        0xDC70_8000, // global_store_dword v2, v1, s[0:1]
        0x0000_0102,
        0xBF81_0000,
    ];
    let prog32 = build(&wave32_words, false);
    let mod32 =
        emit_compute(&prog32, &thread_id_io(&prog32), 3, [1, 1, 1]).expect("partial wave32 scc");
    dump_module("vcmp_partial_wave32_scc", &mod32.words);
    for (rhs, want) in [(0u32, 7u32), (1, 42)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&mod32.words, &[0x1000, 0, rhs], &mut mem);
        assert_eq!(mem[&0x1000], want, "partial wave32 rhs={rhs}");
    }
}

#[test]
fn writelane_writes_target_lane_ignoring_exec_and_refuses_bad_forms() {
    // 1. Mirror of waveops V8 in both wave32 and wave64 (proving EXEC-independent writes).
    let v8_words = [
        0x4A02_00BCu32, // v_add_nc_u32 v1, 60, v0 ([60, 61, 62, 63])
        0xBE84_03B7,    // s_mov_b32 s4, 55
        0xBE85_0382,    // s_mov_b32 s5, 2
        0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0 (lane 0 only)
        0xBE8C_246A,    // s_and_saveexec_b64 s[12:13], vcc
        0xD761_0001,    // v_writelane_b32 v1, s4, s5 (writes lane 2 despite EXEC.2 == 0)
        0x0000_0A04,
        0xD761_0001, // v_writelane_b32 v1, 33, 1 (writes lane 1 despite EXEC.1 == 0)
        0x0001_02A1,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let prog = build(&v8_words, wave64);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [width, 1, 1]).expect("emit V8");
        assert_eq!(module.required_subgroup_size, Some(width));
        assert!(!module.uses_subgroup_ballot);
        dump_module(&format!("writelane_v8_w64_{wave64}"), &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&module.words, &[0x1000, 0], 4, &mut mem);
        let got: Vec<u32> = (0..4u64).map(|i| mem[&(0x1000 + i * 4)]).collect();
        assert_eq!(got, [60, 33, 55, 63], "wave64={wave64}");
    }

    // 2. Lane index wraps modulo wave width (`s2 & (W - 1)`), unwritten dst gets OpUndef
    //    via `keeps_old`, and zero ballot capability is emitted.
    let wrap_words = [
        0x4A02_008A_u32, // v_add_nc_u32 v1, 10, v0
        0xD761_0001,     // v_writelane_b32 v1, s2, s3
        0x0000_0602,
        0xD761_0005, // v_writelane_b32 v5, 42, 0 (unwritten v5 -> keeps_old defines OpUndef)
        0x0001_00AA,
        0x3400_0082, // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000, // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let prog = build(&wrap_words, wave64);
        let module =
            emit_compute(&prog, &thread_id_io(&prog), 4, [width, 1, 1]).expect("emit wrap");
        assert_eq!(module.required_subgroup_size, Some(width));
        assert!(!module.uses_subgroup_ballot);
        let insts = instructions(&module.words);
        assert!(
            !insts
                .iter()
                .any(|(op, a)| *op == OP_CAPABILITY && a[0] == CAPABILITY_GROUP_NON_UNIFORM_BALLOT),
            "v_writelane_b32 must not emit GroupNonUniformBallot"
        );
        dump_module(&format!("writelane_wrap_w64_{wave64}"), &module.words);
        let mut mem = std::collections::BTreeMap::new();
        // s3 = 35 -> lane 3 in wave32 (35 & 31 = 3), lane 35 in wave64 (no change in lanes 0..4).
        eval_spirv_wave(&module.words, &[0x1000, 0, 999, 35], 4, &mut mem);
        let got: Vec<u32> = (0..4u64).map(|i| mem[&(0x1000 + i * 4)]).collect();
        if wave64 {
            assert_eq!(got, [10, 11, 12, 13]);
        } else {
            assert_eq!(got, [10, 11, 12, 999]);
        }
    }

    // 3. Mesh wave-state promotion (no ballot).
    let mesh_words = [
        0xBEFC_0380u32, // s_mov_b32 m0, 0
        0xBF90_0009,    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xD761_0001,    // v_writelane_b32 v1, 7, 0
        0x0001_0087,
        0xBF81_0000,
    ];
    let mesh_prog = build(&mesh_words, false);
    let shape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: crate::spirv::MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let mesh_root = RootBlock::layout(&[], false).unwrap();
    let mesh_mod = emit_mesh_root(
        &mesh_prog,
        &no_io(),
        &mesh_root,
        &[],
        shape,
        MeshOptions { flip_y: false },
    )
    .expect("mesh with v_writelane_b32 promotes to wave-state");
    assert_eq!(mesh_mod.required_subgroup_size, Some(32));
    assert!(!mesh_mod.uses_subgroup_ballot);
    dump_module("writelane_mesh_wave_state", &mesh_mod.words);

    // 4. #351 undefined-input taint check: reading old(v1) from undeclared hardware VGPR v1.
    let frag_words = [
        0xD761_0001u32, // v_writelane_b32 v1, 7, 1 (reads old v1)
        0x0001_0287,
        0x7E00_0301, // v_mov_b32 v0, v1
        0xF800_1C0F, // exp mrt0, v0, v0, v0, v0 done vm compr
        0x0000_0000,
        0xBF81_0000,
    ];
    let frag_prog = build(&frag_words, false);
    let frag_root = RootBlock::layout(&[], false).unwrap();
    let frag_err = emit_fragment_root_with(
        &frag_prog,
        &no_io(),
        &frag_root,
        &[],
        &ParamWidths::default().with_hardware_vgprs(2),
    )
    .unwrap_err();
    assert!(
        matches!(
            frag_err,
            ShaderError::Unsupported {
                what: "undefined input register",
                ..
            }
        ),
        "{frag_err:?}"
    );

    // 5. Refusals: VGPR src0, VGPR src1, and VOP3 modifiers.
    let vgpr_src0 = build(
        &[
            0x7E00_0280u32,
            0x7E02_0280,
            0xD761_0001, // v_writelane_b32 v1, v0, 0
            0x0001_0100,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&vgpr_src0, 0), "v_writelane source");

    let vgpr_src1 = build(
        &[
            0x7E00_0280u32,
            0x7E02_0280,
            0xD761_0001, // v_writelane_b32 v1, 5, v0
            0x0002_0085,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&vgpr_src1, 0), "v_writelane lane");

    for (label, w0_mod, w1_mod) in [
        ("clamp", 1u32 << 15, 0u32),
        ("opsel", 1u32 << 11, 0u32),
        ("omod", 0u32, 1u32 << 27),
        ("neg", 0u32, 1u32 << 29),
    ] {
        let mod_prog = build(
            &[
                0x7E02_0280u32,
                0xD761_0001 | w0_mod,
                0x0001_0085 | w1_mod,
                0xBF81_0000,
            ],
            false,
        );
        assert_eq!(compute_refusal(&mod_prog, 0), "valu modifier", "{label}");
    }
}

#[test]
fn all_16_sibling_saveexec_opcodes_match_isa_model() {
    const EXEC_LO: u32 = 126;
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
    const fn store(addr: u32, data: u32, offset: u32) -> [u32; 2] {
        [0xDC70_8000 | offset, (data << 8) | addr]
    }
    const OUT: u64 = 0x1000;

    // Non-symmetric predicates to distinguish `(S0, old_EXEC)` operand order on
    // `andn1` (`!S0 & old`) vs `andn2` (`S0 & !old`) and `orn1` (`!S0 | old`) vs `orn2` (`S0 | !old`):
    // - `old_mask`: lanes `{0, 2}` (wave32) / `{0, 2, 33}` (wave64), plus all-zero/all-one SCC checks.
    // - `s0_mask`:  lanes `{1, 2}` (wave32) / `{1, 2, 34}` (wave64).
    let ops_b32: [(&str, u32, fn(bool, bool) -> bool); 8] = [
        ("xor_b32", 0x3E, |s0, old| s0 ^ old),
        ("andn2_b32", 0x3F, |s0, old| s0 && !old),
        ("orn2_b32", 0x40, |s0, old| s0 || !old),
        ("nand_b32", 0x41, |s0, old| !(s0 && old)),
        ("nor_b32", 0x42, |s0, old| !(s0 || old)),
        ("xnor_b32", 0x43, |s0, old| !(s0 ^ old)),
        ("andn1_b32", 0x44, |s0, old| !s0 && old),
        ("orn1_b32", 0x45, |s0, old| !s0 || old),
    ];
    let ops_b64: [(&str, u32, fn(bool, bool) -> bool); 8] = [
        ("xor_b64", 0x26, |s0, old| s0 ^ old),
        ("andn2_b64", 0x27, |s0, old| s0 && !old),
        ("orn2_b64", 0x28, |s0, old| s0 || !old),
        ("nand_b64", 0x29, |s0, old| !(s0 && old)),
        ("nor_b64", 0x2A, |s0, old| !(s0 || old)),
        ("xnor_b64", 0x2B, |s0, old| !(s0 ^ old)),
        ("andn1_b64", 0x37, |s0, old| !s0 && old),
        ("orn1_b64", 0x38, |s0, old| !s0 || old),
    ];

    // 1. Test every opcode in Compute (wave32 for `_b32` and wave32+wave64 for `_b64`):
    //    Checks new EXEC mask (`v1 = 10`), saved old_EXEC (`s[20:21]`), and live `SCC`
    //    where `exec_hi` unlaunched bits stay Zero (`_b32` in wave32, all `_b64` in wave64,
    //    and non-inverting `xor`/`andn2`/`andn1_b64` in wave32; inverting `_b64` in wave32
    //    sets upper unlaunched bits to One and MUST refuse live SCC as `"scc after arithmetic"`).
    for (wave64, is_b32_list, width, list) in [
        (false, true, 32usize, &ops_b32[..]),
        (false, false, 32usize, &ops_b64[..]),
        (true, false, 64usize, &ops_b64[..]),
    ] {
        for &(label, op, eval_fn) in list {
            let old_lo = 0x5u32; // {0, 2}
            let old_hi = if wave64 { 0x2u32 } else { 0u32 }; // {33}
            let s0_lo = 0x6u32; // {1, 2}
            let s0_hi = if wave64 { 0x4u32 } else { 0u32 }; // {34}
            let w32_inverting_b64 = !wave64
                && !is_b32_list
                && matches!(
                    label,
                    "orn2_b64" | "nand_b64" | "nor_b64" | "xnor_b64" | "orn1_b64"
                );
            let mut words = vec![
                vop1(1, 2, 256),         // v2 = lane
                vop1(1, 1, 128),         // v1 = 0
                vop1(1, 3, 128),         // v3 = 0
                0x3400_0082,             // v0 = lane * 4
                sop1(0x04, 10, EXEC_LO), // s[10:11] = initial full exec
            ];
            if !w32_inverting_b64 {
                if !wave64 {
                    // Ensure wave32 high dwords s5, s7 are proven Zero unlaunched bits.
                    words.push(sop1(0x03, 5, 128));
                    words.push(sop1(0x03, 7, 128));
                }
                words.extend([
                    sop1(0x04, EXEC_LO, 4),   // exec = s[4:5]
                    sop1(op, 12, 6),          // saveexec s[12:13], s[6:7]
                    sop2(0x0A, 16, 129, 128), // s16 = scc (for (s[6:7], s[4:5]))
                    sop1(0x04, EXEC_LO, 10),  // restore full exec
                ]);
            } else {
                // Verify live SCC from wave32 inverting `_b64` refuses cleanly:
                let live_scc_probe = [
                    sop1(0x04, EXEC_LO, 128),
                    sop1(op, 12, 128),
                    sop2(0x0A, 16, 129, 128),
                    0xBF81_0000,
                ];
                let err = emit_compute(
                    &build(&live_scc_probe, false),
                    &Io::default(),
                    0,
                    [32, 1, 1],
                )
                .expect_err(label);
                assert!(
                    matches!(
                        err,
                        ShaderError::Unsupported {
                            what: "scc after arithmetic",
                            ..
                        }
                    ),
                    "{label}: got {err:?}"
                );
                words.push(sop1(0x03, 16, 128));
            }
            words.extend([
                sop1(0x03, 14, 255), // s14 = old_lo
                old_lo,
                sop1(0x03, 15, 255), // s15 = old_hi
                old_hi,
                sop1(0x04, EXEC_LO, 14), // exec = old
                sop1(0x03, 18, 255),     // s18 = s0_lo
                s0_lo,
                sop1(0x03, 19, 255), // s19 = s0_hi
                s0_hi,
                sop1(op, 20, 18), // s[20:21] = old; exec = eval_fn(s[18:19], old)
                if w32_inverting_b64 {
                    sop1(0x03, 17, 128)
                } else {
                    sop2(0x0A, 17, 129, 128) // s17 = scc (exec != 0)
                },
                vop1(1, 1, 128 + 10), // v1 = 10 on new_EXEC
                // Restore exec = s[20:21] (saved copy of old!) to prove saved dst == old_EXEC:
                sop1(0x04, EXEC_LO, 20),
                vop2(0x25, 1, 129, 1),   // v1 += 1 on saved old_EXEC
                sop1(0x04, EXEC_LO, 10), // restore full exec
                sop2(0x1E, 17, 17, 129), // s17 <<= 1
                sop2(0x10, 16, 16, 17),  // s16 |= s17
                vop2(0x25, 3, 16, 3),    // v3 = packed scc bits
                store(0, 1, 0)[0],
                store(0, 1, 0)[1],
                store(0, 3, 0x100)[0],
                store(0, 3, 0x100)[1],
                0xBF81_0000,
            ]);
            let p = build(&words, wave64);
            let m = emit_compute(&p, &thread_id_io(&p), 8, [width as u32, 1, 1])
                .unwrap_or_else(|e| panic!("{label} w64={wave64}: {e:?}"));
            dump_module(&format!("saveexec_{label}_w64_{wave64}"), &m.words);

            for (probe_old, probe_s0) in [(0u64, 0u64), (u64::MAX, u64::MAX)] {
                let po_lo = probe_old as u32;
                let po_hi = if wave64 { (probe_old >> 32) as u32 } else { 0 };
                let ps_lo = probe_s0 as u32;
                let ps_hi = if wave64 { (probe_s0 >> 32) as u32 } else { 0 };
                let push = [
                    OUT as u32,
                    (OUT >> 32) as u32,
                    0,
                    0,
                    po_lo,
                    po_hi,
                    ps_lo,
                    ps_hi,
                ];
                let mut mem = std::collections::BTreeMap::new();
                eval_spirv_wave(&m.words, &push, width, &mut mem);
                let mut any_new = false;
                for lane in 0..width {
                    let old_on = match lane {
                        0 | 2 => true,
                        33 => wave64,
                        _ => false,
                    };
                    let s0_on = match lane {
                        1 | 2 => true,
                        34 => wave64,
                        _ => false,
                    };
                    let new_on = eval_fn(s0_on, old_on);
                    any_new |= new_on;
                    let want = u32::from(new_on) * 10 + u32::from(old_on);
                    assert_eq!(
                        mem[&(OUT + 4 * lane as u64)],
                        want,
                        "{label} w64={wave64} lane {lane}"
                    );
                }
                if !w32_inverting_b64 {
                    let probe_new = eval_fn(probe_s0 != 0, probe_old != 0);
                    let want_scc_bits = u32::from(probe_new) | (u32::from(any_new) << 1);
                    assert_eq!(
                        mem[&(OUT + 0x100)],
                        want_scc_bits,
                        "{label} w64={wave64} scc probe ({probe_old:#x},{probe_s0:#x})"
                    );
                }
            }
        }
    }

    // 2. Fragment Stage: `_saveexec_b32` (wave32) and `_saveexec_b64` (wave32+wave64) with HelperOff restore,
    //    plus confirming wave64 `_saveexec_b32` stays refused as `"wave64 saveexec b32"`.
    let w64_b32_err = emit_compute(
        &build(&[sop1(0x3E, 4, EXEC_LO), 0xBF81_0000], true),
        &Io::default(),
        2,
        [64, 1, 1],
    )
    .expect_err("wave64 s_xor_saveexec_b32 must refuse");
    assert!(matches!(
        w64_b32_err,
        ShaderError::Unsupported {
            what: "wave64 saveexec b32",
            ..
        }
    ));
}

#[test]
fn dpp_expanded_vop1_vop2_mixed_type_and_reverse_ops_match_rdna2() {
    const OUT: u64 = 0x1_0000_0000;
    let vop1 = |op: u32, vdst: u32, src0: u32| -> u32 { 0x7E00_0000 | vdst << 17 | op << 9 | src0 };
    let vop2 = |op: u32, vdst: u32, src0: u32, vsrc1: u32| -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    };
    let dpp16_mod = |ctrl: u16,
                     row_mask: u8,
                     bank_mask: u8,
                     bound_ctrl: bool,
                     fi: bool,
                     s0_neg: bool,
                     s0_abs: bool,
                     s1_neg: bool,
                     s1_abs: bool,
                     src: u8|
     -> u32 {
        dpp16_ext(ctrl, row_mask, bank_mask, bound_ctrl, fi, src)
            | (u32::from(s0_neg) << 20)
            | (u32::from(s0_abs) << 21)
            | (u32::from(s1_neg) << 22)
            | (u32::from(s1_abs) << 23)
    };
    let store_idx = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([
            vop1(1, 15, 0xFF),
            4 * 64 * idx,
            vop2(0x25, 15, 256 + 4, 15), // v_add_nc_u32 v15, v4, v15
            0xDC70_8000,
            (vreg << 8) | 15,
        ]);
    };

    let int_f32_to_f16 = |f: f32| -> u32 {
        if f == 0.0 {
            return if f.is_sign_negative() { 0x8000 } else { 0 };
        }
        let bits = f.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3FF;
        sign | ((exp as u32) << 10) | mant
    };
    for wave64 in [false, true] {
        let wave = if wave64 { 64u32 } else { 32u32 };
        let mut w = vec![
            0x3408_0082,        // v_lshlrev_b32 v4, 2, v0
            vop1(0x06, 1, 256), // v1 = f32(lane)
            vop1(1, 3, 0xFF),
            (-2.0f32).to_bits(), // v3 = -2.0
            vop1(1, 5, 0xFF),
            0x4200_C000, // v5 = {hi: 3.0h, lo: -2.0h}
            vop1(1, 6, 0xFF),
            0x0123_4567, // v6 for ubyte2 / ffbh
            vop1(1, 7, 0xFF),
            0xAAAA_0000, // old_dst for v_cvt_f16_f32
        ];
        // slot 0: v_subrev_f32_dpp v2, -|v1|, -v3 row_shr:1 bound_ctrl:1 -> (-v3) - (-|s0|) = 2.0 - (-|s0|)
        w.push(vop2(0x05, 2, 0xFA, 3));
        w.push(dpp16_mod(
            0x111, 0xF, 0xF, true, false, true, true, true, false, 1,
        ));
        store_idx(&mut w, 2, 0);

        // slot 1: v_mul_legacy_f32_dpp v2, v1, v8 row_shr:1 bound_ctrl:1 (v8 = +Inf -> 0 * Inf = +0.0!)
        w.extend([vop1(1, 8, 0xFF), f32::INFINITY.to_bits()]);
        w.push(vop2(0x07, 2, 0xFA, 8));
        w.push(dpp16_ext(0x111, 0xF, 0xF, true, false, 1));
        store_idx(&mut w, 2, 1);

        // slot 2: v_cvt_f16_f32_dpp v7, -|v1| row_shr:1 bound_ctrl:1 (OOB -> 0x8000, preserves v7.hi=0xAAAA)
        w.push(vop1(0x0A, 7, 0xFA));
        w.push(dpp16_mod(
            0x111, 0xF, 0xF, true, false, true, true, false, false, 1,
        ));
        store_idx(&mut w, 7, 2);

        // slot 3: v_cvt_f32_f16_dpp v2, -|v5| row_shr:1 bound_ctrl:1 (16-bit abs/neg: OOB -> -0.0f32, in-row -> -2.0f32)
        w.push(vop1(0x0B, 2, 0xFA));
        w.push(dpp16_mod(
            0x111, 0xF, 0xF, true, false, true, true, false, false, 5,
        ));
        store_idx(&mut w, 2, 3);

        // slot 4: v_cvt_u32_f32_dpp v2, |v9| row_shr:1 bound_ctrl:1 (v9 = -4.0)
        w.extend([vop1(1, 9, 0xFF), (-4.0f32).to_bits()]);
        w.push(vop1(0x07, 2, 0xFA));
        w.push(dpp16_mod(
            0x111, 0xF, 0xF, true, false, false, true, false, false, 9,
        ));
        store_idx(&mut w, 2, 4);

        // slot 5: v_cvt_f32_u32_dpp v2, v0 row_shr:1 bound_ctrl:1
        w.push(vop1(0x06, 2, 0xFA));
        w.push(dpp16_ext(0x111, 0xF, 0xF, true, false, 0));
        store_idx(&mut w, 2, 5);

        // slot 6: v_cvt_f32_ubyte2_dpp v2, v6 row_shr:1 bound_ctrl:1
        w.push(vop1(0x13, 2, 0xFA));
        w.push(dpp16_ext(0x111, 0xF, 0xF, true, false, 6));
        store_idx(&mut w, 2, 6);

        // slot 7: v_cvt_pkrtz_f16_f32_dpp v2, -v1, |v3| quad_perm:[3,2,1,0]
        w.push(vop2(0x2F, 2, 0xFA, 3));
        w.push(dpp16_mod(
            0x01B, 0xF, 0xF, false, false, true, false, false, true, 1,
        ));
        store_idx(&mut w, 2, 7);

        // slot 8: v_rcp_f32_dpp v2, v1 row_shr:1 bound_ctrl:1
        w.push(vop1(0x2A, 2, 0xFA));
        w.push(dpp16_ext(0x111, 0xF, 0xF, true, false, 1));
        store_idx(&mut w, 2, 8);

        // slot 9: v_sin_f32_dpp v2, v10 quad_perm:[1,0,3,2] (v10 = 0.25 -> sin=1.0)
        w.extend([vop1(1, 10, 0xFF), 0.25f32.to_bits()]);
        w.push(vop1(0x35, 2, 0xFA));
        w.push(dpp16_ext(0x0B1, 0xF, 0xF, false, false, 10));
        store_idx(&mut w, 2, 9);

        // slot 10: v_subrev_nc_u32_dpp v2, v0, v11 row_shr:1 bound_ctrl:1 (v11 = 100)
        w.extend([vop1(1, 11, 0xFF), 100]);
        w.push(vop2(0x27, 2, 0xFA, 11));
        w.push(dpp16_ext(0x111, 0xF, 0xF, true, false, 0));
        store_idx(&mut w, 2, 10);

        // slot 11: v_lshlrev_b32_dpp v2, v12, v13 quad_perm:[1,0,3,2] (v12 = (lane & 3) + 1, v13 = 3)
        w.extend([
            vop2(0x1B, 12, 128 + 3, 0), // v12 = v0 & 3
            vop2(0x25, 12, 129, 12),    // v12 += 1
            vop1(1, 13, 0x83),          // v13 = 3
            vop2(0x1A, 2, 0xFA, 13),    // v_lshlrev_b32_dpp v2, v12, v13
            dpp16_ext(0x0B1, 0xF, 0xF, false, false, 12),
        ]);
        store_idx(&mut w, 2, 11);

        // slot 12: v_ffbh_u32_dpp v2, v6 row_shr:1 bound_ctrl:1 (v6 = 0x0123_4567 -> clz = 7, OOB 0 -> 0xFFFF_FFFF)
        w.push(vop1(0x39, 2, 0xFA));
        w.push(dpp16_ext(0x111, 0xF, 0xF, true, false, 6));
        store_idx(&mut w, 2, 12);

        w.push(0xBF81_0000);
        let prog = build(&w, wave64);
        let module = emit_compute(&prog, &thread_id_io(&prog), 2, [wave, 1, 1]).expect("emit");
        dump_module(&format!("dpp_expanded_w{wave}"), &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32],
            wave as usize,
            &mut mem,
        );
        for lane in 0..wave {
            let in_row = lane & 15;
            let s = |slot: u32| mem[&(OUT + u64::from(4 * (64 * slot + lane)))];
            // 0: v_subrev_f32_dpp -|v1|, -v3 -> 2.0 - (-|src0|) = 2.0 + |src0|
            let w0 = if in_row == 0 {
                2.0f32.to_bits()
            } else {
                (2.0f32 + ((lane - 1) as f32).abs()).to_bits()
            };
            assert_eq!(s(0), w0, "w{wave} slot0 lane {lane}");
            // 1: v_mul_legacy_f32_dpp -> 0.0 * Inf = +0.0 (only lane 1 reads lane 0's 0.0, and in_row == 0 gets bound_ctrl:1 zero), else +Inf
            let w1 = if in_row == 0 || lane == 1 {
                0.0f32.to_bits()
            } else {
                f32::INFINITY.to_bits()
            };
            assert_eq!(s(1), w1, "w{wave} slot1 lane {lane}");
            // 2: v_cvt_f16_f32_dpp -|v1| -> OOB -0.0h (0x8000), preserves 0xAAAA
            let lo2 = if in_row == 0 {
                0x8000u32
            } else {
                int_f32_to_f16(-((lane - 1) as f32).abs())
            };
            assert_eq!(s(2), 0xAAAA_0000 | lo2, "w{wave} slot2 lane {lane}");
            // 3: v_cvt_f32_f16_dpp -|v5| (v5.lo = -2.0h) -> OOB -0.0f32, else -2.0f32
            let w3 = if in_row == 0 {
                0x8000_0000
            } else {
                (-2.0f32).to_bits()
            };
            assert_eq!(s(3), w3, "w{wave} slot3 lane {lane}");
            // 4: v_cvt_u32_f32_dpp |v9| -> OOB 0, else 4
            assert_eq!(
                s(4),
                if in_row == 0 { 0 } else { 4 },
                "w{wave} slot4 lane {lane}"
            );
            // 5: v_cvt_f32_u32_dpp v0 -> OOB 0.0, else f32(lane-1)
            let w5 = if in_row == 0 {
                0.0f32.to_bits()
            } else {
                ((lane - 1) as f32).to_bits()
            };
            assert_eq!(s(5), w5, "w{wave} slot5 lane {lane}");
            // 6: v_cvt_f32_ubyte2_dpp 0x0123_4567 -> OOB 0.0, else 0x23 as f32
            let w6 = if in_row == 0 {
                0.0f32.to_bits()
            } else {
                (0x23u32 as f32).to_bits()
            };
            assert_eq!(s(6), w6, "w{wave} slot6 lane {lane}");
            // 7: v_cvt_pkrtz_f16_f32_dpp -v1, |v3| quad_perm:[3,2,1,0]
            let src_l = lane ^ 3;
            let lo7 = int_f32_to_f16(-(src_l as f32));
            let hi7 = int_f32_to_f16(2.0f32);
            assert_eq!(s(7), (hi7 << 16) | lo7, "w{wave} slot7 lane {lane}");
            // 8: v_rcp_f32_dpp
            let w8 = if in_row == 0 {
                f32::INFINITY.to_bits()
            } else {
                (1.0f32 / ((lane - 1) as f32)).to_bits()
            };
            assert_eq!(s(8), w8, "w{wave} slot8 lane {lane}");
            // 9: v_sin_f32_dpp 0.25 -> ~1.0
            let got_sin = f32::from_bits(s(9));
            assert!(
                (got_sin - 1.0).abs() < 1e-5,
                "w{wave} slot9 lane {lane}: {got_sin}"
            );
            // 10: v_subrev_nc_u32_dpp -> 100 - src0
            let w10 = if in_row == 0 { 100 } else { 100 - (lane - 1) };
            assert_eq!(s(10), w10, "w{wave} slot10 lane {lane}");
            // 11: v_lshlrev_b32_dpp -> 3 << (((lane ^ 1) & 3) + 1)
            let sh = ((lane ^ 1) & 3) + 1;
            assert_eq!(s(11), 3u32 << sh, "w{wave} slot11 lane {lane}");
            // 12: v_ffbh_u32_dpp 0x0123_4567 -> OOB 0 -> -1, else 7
            assert_eq!(
                s(12),
                if in_row == 0 { u32::MAX } else { 7 },
                "w{wave} slot12 lane {lane}"
            );
        }
    }

    // 2. Partial-wave fi:1 set.inactive uniform fill feeding mixed-type conversions
    //    (proves `setup.rs` puts HelperUniform::Const into `spec.args[0]`'s constant pool!).
    for wave64 in [false, true] {
        let save_exec = if wave64 { 0xBE8C_047E } else { 0xBE8C_037E };
        let not_exec = if wave64 { 0xBEFE_087E } else { 0xBEFE_077E };
        let restore = if wave64 { 0xBEFE_040C } else { 0xBEFE_030C };
        let w = vec![
            0x3408_0082,        // v_lshlrev_b32 v4, 2, v0
            vop1(0x06, 1, 256), // v1 = f32(lane)
            vop1(0x01, 3, 256), // v3 = lane
            save_exec,
            not_exec,
            vop1(0x01, 1, 255),
            3.5f32.to_bits(), // unlaunched v1 = 3.5f32 (must land in f32 constant pool!)
            vop1(0x01, 3, 255),
            7u32, // unlaunched v3 = 7u32 (must land in u32 constant pool!)
            restore,
            vop1(0x01, 2, 0xC1), // v2 = -1
            vop1(0x07, 2, 0xFA), // v_cvt_u32_f32_dpp v2, v1 row_shl:1 fi:1
            dpp16_ext(0x101, 0xF, 0xF, false, true, 1),
            0xDC70_8000,
            0x0000_0204,
            vop1(0x01, 5, 0xC1),
            vop1(0x06, 5, 0xFA), // v_cvt_f32_u32_dpp v5, v3 row_shl:1 fi:1
            dpp16_ext(0x101, 0xF, 0xF, false, true, 3),
            0xDC70_8020,
            0x0000_0504,
            0xBF81_0000,
        ];
        let prog = build(&w, wave64);
        let thread = prog
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, val)| *val)
            .expect("v0");
        let io = Io {
            inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let m = emit_compute(&prog, &io, 2, [5, 1, 1]).expect("partial wave mixed dpp");
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(&m.words, &[OUT as u32, (OUT >> 32) as u32], 5, &mut mem);
        for lane in 0..5u64 {
            // row_shl:1 of 5 lanes: lanes 0..3 read lane+1; lane 4 reads unlaunched fill (3.5 -> 3u32, 7 -> 7.0f32).
            let want_u32 = if lane < 4 { lane as u32 + 1 } else { 3 };
            let want_f32 = if lane < 4 {
                ((lane + 1) as f32).to_bits()
            } else {
                7.0f32.to_bits()
            };
            assert_eq!(mem[&(OUT + 4 * lane)], want_u32, "partial u32 lane {lane}");
            assert_eq!(
                mem[&(OUT + 32 + 4 * lane)],
                want_f32,
                "partial f32 lane {lane}"
            );
        }
    }
}

#[test]
fn phi_mask_vcc_const_arm_and_wave64_missing_partner_lift_cleanly() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
    }
    const OUT: u64 = 0x1_0000_0000;
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }

    // 1. VCC phi joining `s_mov_b32 vcc_lo, 0` (const 0 arm) and `v_cmp_eq_u32 vcc, 0, v0`
    //    (Ty::Bool arm) consumed by `v_cndmask_b32`.
    let vcc_const_phi = [
        vop1(1, 0, 128),           // v0 = 0
        vop1(1, 1, 128 + 10),      // v1 = 10
        vop1(1, 2, 128 + 20),      // v2 = 20
        sop1(3, 106, 128),         // s_mov_b32 vcc_lo, 0
        sopc(0, 2, 128),           // s_cmp_eq_i32 s2, 0
        0xBF84_0001,               // s_cbranch_scc0 -> merge
        0x7D84_0080,               // v_cmp_eq_u32 vcc, 0, v0
        vop2(0x01, 3, 256 + 1, 2), // v_cndmask_b32 v3, v1, v2, vcc
        0xDC70_8000,
        0x0000_0300, // store v3 -> OUT
        0xBF81_0000,
    ];
    let p_vcc = build(&vcc_const_phi, false);
    let m_vcc = emit_compute(&p_vcc, &no_io(), 3, [1, 1, 1])
        .expect("VCC phi with constant 0 arm must emit cleanly");
    for (s2, want) in [(0u32, 20u32), (1, 10)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &m_vcc.words,
            &[OUT as u32, (OUT >> 32) as u32, s2],
            &mut mem,
        );
        assert_eq!(mem[&OUT], want);
    }

    // 2. Wave64 `phi` on `s[4:5]` where one branch sets `s_mov_b64 s[4:5], 0` and
    //    overwrites only `s4`, while the other runs `v_cmp_eq_u32` (Bool pair),
    //    leaving `s5` invariant / missing from `block.phis` (`value_at_end` fallback).
    let w64_missing_hi = [
        vop1(1, 0, 128),      // v0 = 0
        vop1(1, 1, 128 + 10), // v1 = 10
        vop1(1, 2, 128 + 20), // v2 = 20
        0xBE84_0480,          // s_mov_b64 s[4:5], 0
        sopc(0, 2, 128),      // s_cmp_eq_i32 s2, 0
        0xBF84_0003,          // s_cbranch_scc0 -> else (+3)
        0x7D84_0080,          // v_cmp_eq_u32 vcc, 0, v0
        0xBE84_046A,          // s_mov_b64 s[4:5], vcc
        0xBF82_0001,          // s_branch -> merge (+1)
        sop1(3, 4, 128),      // s_mov_b32 s4, 0 (s5 remains 0, no phi for s5!)
        0xD501_0003,
        (4 << 18) | (258 << 9) | 257, // v_cndmask_b32 v3, v1, v2, s[4:5]
        0xDC70_8000,
        0x0000_0300,
        0xBF81_0000,
    ];
    let p_w64 = build(&w64_missing_hi, true);
    let m_w64 = emit_compute(&p_w64, &no_io(), 3, [64, 1, 1])
        .expect("wave64 phi with missing partner s5 must emit cleanly");
    for (s2, want) in [(0u32, 20u32), (1, 10)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m_w64.words,
            &[OUT as u32, (OUT >> 32) as u32, s2],
            64,
            &mut mem,
        );
        assert_eq!(mem[&OUT], want);
    }
}

#[test]
fn wave64_unspill_odd_typed_f32_u32_pair_via_s_mov_b64() {
    use super::root::{v_readlane, v_writelane};
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn sop1_lit(sdst: u32, lit: u32) -> [u32; 2] {
        [0xBE80_03FF | (sdst << 16), lit]
    }
    const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [
            0xD500_0000 | (op << 16) | vdst,
            (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    const OUT: u64 = 0x1_0000_0000;

    // Odd SGPR pair s[3:4]: s3 holds f32 (2.5), s4 holds u32 (0x1357_9BDF).
    // Spilled to adjacent inline-constant lanes 0 and 1 of v5 so `ir::unspill`
    // folds both save and reload into synthetic `s_mov_b64` instructions on
    // odd-aligned pairs.
    let f_a: f32 = 2.5;
    let f_b: f32 = 3.0;
    let f_c: f32 = 1.25;
    let tag: u32 = 0x1357_9BDF;
    let mut words = Vec::new();
    words.extend(sop1_lit(3, f_a.to_bits())); // s3 = 2.5f32
    words.extend(sop1_lit(4, tag)); // s4 = 0x1357_9BDF
    words.extend(v_writelane(5, 3, 128)); // spill s3 -> v5 lane 0
    words.extend(v_writelane(5, 4, 129)); // spill s4 -> v5 lane 1
    words.extend(sop1_lit(3, 0)); // clobber s3
    words.extend(sop1_lit(4, 0)); // clobber s4
    words.extend(v_readlane(3, 5, 128)); // reload s3 <- v5 lane 0
    words.extend(v_readlane(4, 5, 129)); // reload s4 <- v5 lane 1
    words.push(vop1(1, 0, 255)); // v0 = 3.0f32
    words.push(f_b.to_bits());
    words.push(vop1(1, 1, 255)); // v1 = 1.25f32
    words.push(f_c.to_bits());
    words.extend(vop3(0x14B, 2, 3, 256 + 0, 256 + 1)); // v_fma_f32 v2, s3, v0, v1
    words.push(vop1(1, 6, 128)); // v6 = 0 (addr offset)
    words.push(0xDC70_8000); // global_store_dword v6, v2, s[0:1] offset:0
    words.push(0x0000_0206);
    words.push(vop1(1, 7, 4)); // v7 = s4 (u32 sibling)
    words.push(0xDC70_8004); // global_store_dword v6, v7, s[0:1] offset:4
    words.push(0x0000_0706);
    words.push(0xBF81_0000); // s_endpgm

    let prog = build(&words, true);
    let has_folded_pair = prog
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| inst.name() == "s_mov_b64");
    assert!(
        has_folded_pair,
        "expected ir::unspill to fold adjacent lanes into s_mov_b64"
    );
    let module = emit_compute(&prog, &no_io(), 2, [64, 1, 1])
        .expect("odd typed s_mov_b64 unspill pair must emit cleanly");
    assert_eq!(module.required_subgroup_size, None);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        64,
        &mut mem,
    );
    let want_f = f_a * f_b + f_c;
    assert_eq!(f32::from_bits(mem[&OUT]), want_f);
    assert_eq!(mem[&(OUT + 4)], tag);
}

#[test]
fn entry_scc_phi_merges_with_scc_writer_across_wave_widths() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
    }
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }
    const OUT: u64 = 0x1_0000_0000;

    // 1. Live `Reg::Scc` phi joining an entry-reaching path (branches on VCC
    //    without writing SCC) with a path writing SCC (`s_cmp_eq_u32 s3, 1`),
    //    consumed by `s_cselect_b32`.
    let cselect_words = [
        vop1(1, 0, 128),                   // v0 = 0
        0x7D84_0002,                       // v_cmp_eq_u32 vcc, s2, v0 (true iff s2 == 0)
        0xBF86_0001,                       // s_cbranch_vccz -> merge (skip s_cmp_eq_u32)
        sopc(6, 3, 129),                   // s_cmp_eq_u32 s3, 1 (writes SCC)
        sop2(0x0A, 4, 128 + 10, 128 + 20), // s_cselect_b32 s4, 10, 20
        vop1(1, 1, 4),                     // v1 = s4
        0xDC70_8000,                       // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000,
    ];
    // 2. Same entry-reaching `Reg::Scc` phi consumed by `s_cbranch_scc1`.
    let cbranch_words = [
        vop1(1, 0, 128),      // v0 = 0
        vop1(1, 1, 128 + 7),  // v1 = 7
        0x7D84_0002,          // v_cmp_eq_u32 vcc, s2, v0
        0xBF86_0001,          // s_cbranch_vccz -> merge
        sopc(6, 3, 129),      // s_cmp_eq_u32 s3, 1
        0xBF85_0001,          // s_cbranch_scc1 -> taken (+1 -> v1 = 42)
        0xBF82_0001,          // s_branch -> store (+1)
        vop1(1, 1, 128 + 42), // v1 = 42
        0xDC70_8000,          // global_store_dword v0, v1, s[0:1]
        0x0000_0100,
        0xBF81_0000,
    ];
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let prog_sel = build(&cselect_words, wave64);
        let mod_sel = emit_compute(&prog_sel, &no_io(), 4, [width, 1, 1])
            .expect("entry SCC phi + s_cselect_b32 must emit cleanly");
        dump_module(&format!("entry_scc_phi_cselect_w{width}"), &mod_sel.words);
        for (s2, s3, want) in [(0u32, 1u32, 10u32), (0, 0, 20), (1, 1, 20)] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(
                &mod_sel.words,
                &[OUT as u32, (OUT >> 32) as u32, s2, s3],
                width as usize,
                &mut mem,
            );
            assert_eq!(mem[&OUT], want, "cselect w{width} s2={s2} s3={s3}");
        }

        let prog_br = build(&cbranch_words, wave64);
        let mod_br = emit_compute(&prog_br, &no_io(), 4, [width, 1, 1])
            .expect("entry SCC phi + s_cbranch_scc1 must emit cleanly");
        dump_module(&format!("entry_scc_phi_cbranch_w{width}"), &mod_br.words);
        for (s2, s3, want) in [(0u32, 1u32, 42u32), (0, 0, 7), (1, 1, 7)] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv_wave(
                &mod_br.words,
                &[OUT as u32, (OUT >> 32) as u32, s2, s3],
                width as usize,
                &mut mem,
            );
            assert_eq!(mem[&OUT], want, "cbranch w{width} s2={s2} s3={s3}");
        }
    }

    // 3. Negative control: directly reading uninitialized entry SCC without a
    //    phi must still refuse cleanly.
    let direct_uninit_scc = [
        vop1(1, 0, 128),
        sop2(0x0A, 4, 128 + 10, 128 + 20), // s_cselect_b32 reading uninit SCC
        vop1(1, 1, 4),
        0xDC70_8000,
        0x0000_0100,
        0xBF81_0000,
    ];
    assert_eq!(
        compute_refusal(&build(&direct_uninit_scc, false), 2),
        "scc operand is not defined"
    );
}

#[test]
fn compute_vcc_bool_phi_accepts_non_constant_u32_arm_while_graphics_refuses() {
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
    const OUT: u64 = 0x1_0000_0000;

    // 1. Wave32 compute: VCC Ty::Bool phi joining `v_cmp_gt_u32 vcc, 4, v0`
    //    and non-constant `s_mov_b32 vcc_lo, s3`, lowered via per-lane bit
    //    extraction (`put_int_to_mask_phi_arm`) with zero subgroup ballots.
    let w32_words = [
        vop1(1, 1, 128 + 10),      // v1 = 10
        vop1(1, 2, 128 + 20),      // v2 = 20
        sopc(6, 2, 128),           // s_cmp_eq_u32 s2, 0
        0xBF84_0002,               // s_cbranch_scc0 -> else (+2)
        0x7D88_0084,               // v_cmp_gt_u32 vcc, 4, v0 (lanes < 4)
        0xBF82_0001,               // s_branch -> merge (+1)
        sop1(3, 106, 3),           // s_mov_b32 vcc_lo, s3 (non-constant U32)
        vop2(0x01, 3, 256 + 1, 2), // v_cndmask_b32 v3, v1, v2, vcc
        0x3408_0082,               // v_lshlrev_b32 v4, 2, v0
        0xDC70_8000,               // global_store_dword v4, v3, s[0:1]
        0x0000_0304,
        0xBF81_0000,
    ];
    let p32 = build(&w32_words, false);
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 4, [32, 1, 1])
        .expect("wave32 compute VCC phi with non-constant s3 must emit");
    assert!(!m32.uses_subgroup_ballot);
    assert_eq!(m32.required_subgroup_size, Some(32));
    dump_module("compute_vcc_nonconst_phi_w32", &m32.words);
    let mask_lo = 0x5555_AAAAu32;
    for (s2, want_mask) in [(0u32, 0x0000_000Fu32), (1, mask_lo)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, mask_lo],
            32,
            &mut mem,
        );
        for lane in 0..32u32 {
            let want = if ((want_mask >> lane) & 1) != 0 {
                20
            } else {
                10
            };
            assert_eq!(
                mem[&(OUT + u64::from(lane * 4))],
                want,
                "w32 s2={s2} lane={lane}"
            );
        }
    }

    // 2. Wave64 compute: VCC Ty::Bool phi joining `v_cmp_gt_u32 vcc, 4, v0`
    //    and non-constant `(vcc_lo = s3, vcc_hi = s4)`.
    let w64_words = [
        vop1(1, 1, 128 + 10),      // v1 = 10
        vop1(1, 2, 128 + 20),      // v2 = 20
        sopc(6, 2, 128),           // s_cmp_eq_u32 s2, 0
        0xBF84_0002,               // s_cbranch_scc0 -> else (+2)
        0x7D88_0084,               // v_cmp_gt_u32 vcc, 4, v0 (lanes < 4)
        0xBF82_0002,               // s_branch -> merge (+2)
        sop1(3, 106, 3),           // s_mov_b32 vcc_lo, s3
        sop1(3, 107, 4),           // s_mov_b32 vcc_hi, s4
        vop2(0x01, 3, 256 + 1, 2), // v_cndmask_b32 v3, v1, v2, vcc
        0x3408_0082,               // v_lshlrev_b32 v4, 2, v0
        0xDC70_8000,               // global_store_dword v4, v3, s[0:1]
        0x0000_0304,
        0xBF81_0000,
    ];
    let p64 = build(&w64_words, true);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 5, [64, 1, 1])
        .expect("wave64 compute VCC phi with non-constant s3/s4 must emit");
    assert!(!m64.uses_subgroup_ballot);
    assert_eq!(m64.required_subgroup_size, Some(64));
    dump_module("compute_vcc_nonconst_phi_w64", &m64.words);
    let lo64 = 0x1234_5678u32;
    let hi64 = 0x9ABC_DEF0u32;
    for (s2, want_bits) in [
        (0u32, 0x0000_000Fu64),
        (1, u64::from(lo64) | (u64::from(hi64) << 32)),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, lo64, hi64],
            64,
            &mut mem,
        );
        for lane in 0..64u32 {
            let want = if ((want_bits >> lane) & 1) != 0 {
                20
            } else {
                10
            };
            assert_eq!(
                mem[&(OUT + u64::from(lane * 4))],
                want,
                "w64 s2={s2} lane={lane}"
            );
        }
    }

    // 3. Negative controls: graphics stages (Fragment & Vertex) must still
    //    refuse a non-constant Ty::U32 arm into a Ty::Bool VCC phi as "phi mask",
    //    while continuing to accept a constant-0 arm cleanly.
    let gfx_root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let gfx_bind = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let frag_nonconst_words = [
        vop1(1, 0, 128),           // v0 = 0
        vop1(1, 1, 242),           // v1 = 1.0
        vop1(1, 2, 128),           // v2 = 0.0
        sopc(6, 0, 128),           // s_cmp_eq_u32 s0, 0
        0xBF84_0002,               // s_cbranch_scc0 -> else (+2)
        0x7D84_0080,               // v_cmp_eq_u32 vcc, 0, v0
        0xBF82_0001,               // s_branch -> merge (+1)
        sop1(3, 106, 1),           // s_mov_b32 vcc_lo, s1 (non-constant!)
        vop2(0x01, 3, 256 + 1, 2), // v_cndmask_b32 v3, v1, v2, vcc
        0xF800_180F,               // exp mrt0 v3, v3, v3, v3 done vm
        0x0303_0303,
        0xBF81_0000,
    ];
    let frag_nonconst = build(&frag_nonconst_words, false);
    let frag_err = emit_fragment_root(&frag_nonconst, &no_io(), &gfx_root, &gfx_bind)
        .expect_err("fragment must still refuse non-constant VCC phi arm");
    assert!(
        matches!(
            frag_err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask in fragment, got {frag_err:?}"
    );

    let vert_nonconst_words = [
        vop1(1, 0, 128),
        vop1(1, 1, 242),
        vop1(1, 2, 128),
        sopc(6, 0, 128),
        0xBF84_0002,
        0x7D84_0080,
        0xBF82_0001,
        sop1(3, 106, 1),
        vop2(0x01, 3, 256 + 1, 2),
        0xF800_08CF, // exp pos0 v3, v3, v3, v3 done
        0x0303_0303,
        0xBF81_0000,
    ];
    let vert_nonconst = build(&vert_nonconst_words, false);
    let vert_err = emit_vertex_root(
        &vert_nonconst,
        &no_io(),
        &gfx_root,
        &gfx_bind,
        VertexOptions::default(),
    )
    .expect_err("vertex must still refuse non-constant VCC phi arm");
    assert!(
        matches!(
            vert_err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask in vertex, got {vert_err:?}"
    );

    // Positive control in Fragment: `s_mov_b64 vcc, 0` (inline constant 0
    // mask) still emits cleanly with zero subgroup reads/ballots.
    let mut frag_const_words = frag_nonconst_words;
    frag_const_words[7] = sop1(4, 106, 128); // s_mov_b64 vcc, 0
    let frag_const = build(&frag_const_words, false);
    let frag_const_mod = emit_fragment_root(&frag_const, &no_io(), &gfx_root, &gfx_bind)
        .expect("fragment constant-0 VCC phi arm must emit cleanly");
    assert!(!frag_const_mod.uses_subgroup_ballot);
    assert_eq!(frag_const_mod.required_subgroup_size, None);
    dump_module("fragment_vcc_const_zero_phi_w32", &frag_const_mod.words);
}

#[test]
fn wave64_mask_phi_uninit_entry_sgpr_partner_resolves_to_zero_and_negatives_refuse() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
    }
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }
    const OUT: u64 = 0x1_0000_0000;

    // 1. Positive (even defined, odd partner uninitialized entry SGPR s5 -> 0u).
    let lo_def_hi_uninit = [
        vop1(1, 1, 128 + 10), // v1 = 10
        vop1(1, 2, 128 + 20), // v2 = 20
        sopc(6, 2, 128),      // s_cmp_eq_u32 s2, 0
        0xBF84_0003,          // s_cbranch_scc0 -> else (+3)
        0xD4C4_0004,          // v_cmp_gt_u32 s[4:5], 5, v0 (lanes < 5)
        0x0002_0085,
        0xBF82_0001,   // s_branch -> merge (+1)
        sop1(3, 4, 3), // s_mov_b32 s4, s3 (s5 left uninitialized from entry!)
        0xD501_0003,   // v_cndmask_b32 v3, v1, v2, s[4:5]
        (4 << 18) | (258 << 9) | 257,
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0xDC70_8000, // global_store_dword v4, v3, s[0:1]
        0x0000_0304,
        0xBF81_0000,
    ];
    let prog_hi_uninit = build(&lo_def_hi_uninit, true);
    let mod_hi_uninit = emit_compute(
        &prog_hi_uninit,
        &thread_id_io(&prog_hi_uninit),
        4,
        [64, 1, 1],
    )
    .expect("wave64 mask phi with uninit entry s5 partner must emit cleanly");
    dump_module("wave64_mask_phi_uninit_entry_hi", &mod_hi_uninit.words);
    let mask_lo = 0xA5A5_000Fu32;
    for (s2, want_bits) in [(0u32, 0x0000_001Fu64), (1, u64::from(mask_lo))] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &mod_hi_uninit.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, mask_lo],
            64,
            &mut mem,
        );
        for lane in 0..64u32 {
            let want = if ((want_bits >> lane) & 1) != 0 {
                20
            } else {
                10
            };
            assert_eq!(
                mem[&(OUT + u64::from(lane * 4))],
                want,
                "hi_uninit s2={s2} lane={lane}"
            );
        }
    }

    // 2. Positive (odd defined, even partner uninitialized entry SGPR s4 -> 0u).
    let mut hi_def_lo_uninit = lo_def_hi_uninit;
    hi_def_lo_uninit[7] = sop1(3, 5, 3); // s_mov_b32 s5, s3 (s4 left uninitialized from entry!)
    let prog_lo_uninit = build(&hi_def_lo_uninit, true);
    let mod_lo_uninit = emit_compute(
        &prog_lo_uninit,
        &thread_id_io(&prog_lo_uninit),
        4,
        [64, 1, 1],
    )
    .expect("wave64 mask phi with uninit entry s4 partner must emit cleanly");
    dump_module("wave64_mask_phi_uninit_entry_lo", &mod_lo_uninit.words);
    let mask_hi = 0x00F0_5A5Au32;
    for (s2, want_bits) in [(0u32, 0x0000_001Fu64), (1, u64::from(mask_hi) << 32)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &mod_lo_uninit.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, mask_hi],
            64,
            &mut mem,
        );
        for lane in 0..64u32 {
            let want = if ((want_bits >> lane) & 1) != 0 {
                20
            } else {
                10
            };
            assert_eq!(
                mem[&(OUT + u64::from(lane * 4))],
                want,
                "lo_uninit s2={s2} lane={lane}"
            );
        }
    }

    // 3. Negative: both halves uninitialized on the else path must refuse.
    let mut both_uninit = lo_def_hi_uninit;
    both_uninit[7] = sop1(3, 6, 3); // s_mov_b32 s6, s3 (neither s4 nor s5 written!)
    let prog_both_uninit = build(&both_uninit, true);
    let both_err = emit_compute(
        &prog_both_uninit,
        &thread_id_io(&prog_both_uninit),
        4,
        [64, 1, 1],
    )
    .expect_err("wave64 mask phi with both halves uninitialized must refuse");
    assert!(
        matches!(
            both_err,
            ShaderError::Unsupported {
                what: "phi argument is not defined",
                ..
            }
        ),
        "expected phi argument is not defined, got {both_err:?}"
    );

    // 4. Negative: non-entry undefined partner half must refuse.
    let merge_idx = prog_hi_uninit
        .blocks
        .iter()
        .position(|b| b.phis.iter().any(|p| p.reg == Reg::S(4)))
        .expect("merge block");
    let mut non_entry_partner = build(&lo_def_hi_uninit, true);
    for phi in &mut non_entry_partner.blocks[merge_idx].phis {
        if phi.reg == Reg::S(5) {
            let entry_s5 = non_entry_partner
                .inputs
                .iter()
                .find(|&&(r, _)| r == Reg::S(5))
                .map(|&(_, v)| v)
                .expect("entry s5");
            for arg in &mut phi.args {
                if *arg == entry_s5 {
                    *arg = crate::ir::Value(999_999);
                }
            }
        }
    }
    let non_entry_err = emit_compute(
        &non_entry_partner,
        &thread_id_io(&non_entry_partner),
        4,
        [64, 1, 1],
    )
    .expect_err("non-entry undefined partner half must refuse");
    assert!(
        matches!(
            non_entry_err,
            ShaderError::Unsupported {
                what: "phi argument is not defined",
                ..
            }
        ),
        "expected phi argument is not defined, got {non_entry_err:?}"
    );

    // 5. Negative: root pointer partner half (`TablePtr32`) must refuse as
    //    "table pointer read as data".
    let ptr_root =
        RootBlock::layout(&[RootShape::Constants(4), RootShape::Table(1)], false).expect("root");
    let ptr_bind = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
        (5u8, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let ptr_err = emit_compute_root(
        &prog_hi_uninit,
        &thread_id_io(&prog_hi_uninit),
        &ptr_root,
        &ptr_bind,
        [64, 1, 1],
        0,
    )
    .expect_err("root pointer partner half must refuse");
    assert!(
        matches!(
            ptr_err,
            ShaderError::Unsupported {
                what: "table pointer read as data",
                ..
            }
        ),
        "expected table pointer read as data, got {ptr_err:?}"
    );
}

#[test]
fn compute_exec_phi_nonconst_u32_arm_and_graphics_refusals() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
    }
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }
    const OUT: u64 = 0x1_0000_0000;
    const EXEC_LO: Reg = Reg::S(crate::ir::EXEC);
    const EXEC_HI: Reg = Reg::S(crate::ir::EXEC + 1);

    let rewire_exec_arm = |prog: &mut crate::ir::Program,
                           merge_off: usize,
                           exec_reg: Reg,
                           else_off: usize,
                           new_arm: crate::ir::Value| {
        let else_idx = prog
            .blocks
            .iter()
            .position(|b| b.offset == else_off)
            .expect("else block");
        let merge = prog
            .blocks
            .iter_mut()
            .find(|b| b.offset == merge_off)
            .expect("merge block");
        let pos = merge
            .preds
            .iter()
            .position(|&p| p == else_idx)
            .expect("else pred");
        let phi = merge
            .phis
            .iter_mut()
            .find(|p| p.reg == exec_reg)
            .expect("exec phi");
        phi.args[pos] = new_arm;
    };

    let find_written = |prog: &crate::ir::Program, block_off: usize, reg: Reg| {
        prog.blocks
            .iter()
            .find(|b| b.offset == block_off)
            .expect("block")
            .insts
            .iter()
            .rev()
            .find_map(|inst| {
                inst.writes
                    .iter()
                    .find_map(|&(r, v)| (r == reg).then_some(v))
            })
            .expect("written value")
    };

    // 1. Wave32 compute: EXEC_LO phi joining `s_and_saveexec_b32` (Ty::Bool)
    //    and a non-constant Ty::U32 arm (`s10` copied from `s3`), with masked
    //    `v_add_nc_u32` and `v_readlane_b32` in the join body.
    let w32_words = [
        vop1(1, 1, 128 + 10),      // 0: v1 = 10
        sopc(6, 2, 128),           // 4: s_cmp_eq_u32 s2, 0
        0xBF84_0003,               // 8: s_cbranch_scc0 -> 24 (else)
        0x7D88_0084,               // 12: v_cmp_gt_u32 vcc, 4, v0 (lanes < 4)
        0xBE8C_3C6A,               // 16: s_and_saveexec_b32 s12, vcc
        0xBF82_0002,               // 20: s_branch -> 32 (merge)
        sop1(3, 10, 3),            // 24: s_mov_b32 s10, s3 (Ty::U32)
        sop1(3, 126, 3),           // 28: s_mov_b32 exec_lo, s3 (rewired to s10)
        vop2(0x25, 1, 1, 128 + 5), // 32: v_add_nc_u32 v1, 5, v1 (masked)
        0xD760_000E,               // 36: v_readlane_b32 s14, v1, 0
        (128 << 9) | (256 + 1),    //
        sop1(3, 126, 193),         // 44: s_mov_b32 exec_lo, -1 (restore for store)
        vop1(1, 3, 14),            // 48: v_mov_b32 v3, s14
        0x3408_0082,               // 52: v_lshlrev_b32 v4, 2, v0
        0xDC70_8000,               // 56: global_store_dword v4, v1, s[0:1]
        0x0000_0104,               //
        0xDC70_8100,               // 64: global_store_dword v4+256, v3, s[0:1]
        0x0000_0304,               //
        0xBF81_0000,               // 72: s_endpgm
    ];
    let mut p32 = build(&w32_words, false);
    let s10_val = find_written(&p32, 24, Reg::S(10));
    rewire_exec_arm(&mut p32, 32, EXEC_LO, 24, s10_val);
    let types32 = super::alu_spec::value_types(
        &p32,
        &std::collections::HashSet::new(),
        false,
        &std::collections::HashSet::new(),
    );
    let exec_phi32 = p32
        .blocks
        .iter()
        .find(|b| b.offset == 32)
        .expect("merge")
        .phis
        .iter()
        .find(|p| p.reg == EXEC_LO)
        .expect("exec phi")
        .value;
    assert!(
        matches!(types32.get(&exec_phi32), Some(super::alu_spec::Ty::Bool)),
        "EXEC_LO phi with mixed Bool/U32 arms must stay pinned to Ty::Bool"
    );
    let m32 = emit_compute(&p32, &thread_id_io(&p32), 4, [32, 1, 1])
        .expect("wave32 compute EXEC phi with non-constant Ty::U32 arm must emit");
    validate_vulkan_spirv("compute_exec_nonconst_phi_w32", &m32.words);
    assert!(
        !opcodes(&m32.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "wave32 EXEC phi edge cast must not emit OpGroupNonUniformBallot"
    );
    assert_eq!(m32.required_subgroup_size, Some(32));
    dump_module("compute_exec_nonconst_phi_w32", &m32.words);
    let mask_lo = 0x5555_AAABu32;
    for (s2, want_mask) in [(0u32, 0x0000_000Fu32), (1, mask_lo)] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m32.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, mask_lo],
            32,
            &mut mem,
        );
        for lane in 0..32u32 {
            let want = if ((want_mask >> lane) & 1) != 0 {
                15
            } else {
                10
            };
            assert_eq!(
                mem.get(&(OUT + u64::from(lane * 4))).copied(),
                Some(want),
                "w32 s2={s2} lane={lane}"
            );
        }
        assert_eq!(
            mem.get(&(OUT + 256)).copied(),
            Some(15),
            "w32 readlane0 s2={s2}"
        );
    }

    // 2. Wave64 compute: EXEC_LO/EXEC_HI phis joining `s_and_saveexec_b64`
    //    (Ty::Bool pair) with non-constant Ty::U32 arms `(s10, s11)` copied
    //    from `(s3, s4)`, plus masked `v_add_nc_u32` and `v_readlane_b32`.
    let w64_words = [
        vop1(1, 1, 128 + 10),      // 0: v1 = 10
        sopc(6, 2, 128),           // 4: s_cmp_eq_u32 s2, 0
        0xBF84_0003,               // 8: s_cbranch_scc0 -> 24 (else)
        0x7D88_0084,               // 12: v_cmp_gt_u32 vcc, 4, v0 (lanes < 4)
        0xBE8C_246A,               // 16: s_and_saveexec_b64 s[12:13], vcc
        0xBF82_0004,               // 20: s_branch -> 40 (merge)
        sop1(3, 10, 3),            // 24: s_mov_b32 s10, s3 (Ty::U32)
        sop1(3, 11, 4),            // 28: s_mov_b32 s11, s4 (Ty::U32)
        sop1(3, 126, 3),           // 32: s_mov_b32 exec_lo, s3 (rewired to s10)
        sop1(3, 127, 4),           // 36: s_mov_b32 exec_hi, s4 (rewired to s11)
        vop2(0x25, 1, 1, 128 + 5), // 40: v_add_nc_u32 v1, 5, v1 (masked)
        0xD760_000E,               // 44: v_readlane_b32 s14, v1, 0
        (128 << 9) | (256 + 1),    //
        sop1(4, 126, 193),         // 52: s_mov_b64 exec, -1 (restore for store)
        vop1(1, 3, 14),            // 56: v_mov_b32 v3, s14
        0x3408_0082,               // 60: v_lshlrev_b32 v4, 2, v0
        0xDC70_8000,               // 64: global_store_dword v4, v1, s[0:1]
        0x0000_0104,               //
        0xDC70_8100,               // 72: global_store_dword v4+256, v3, s[0:1]
        0x0000_0304,               //
        0xBF81_0000,               // 80: s_endpgm
    ];
    let mut p64 = build(&w64_words, true);
    let s10_64 = find_written(&p64, 24, Reg::S(10));
    let s11_64 = find_written(&p64, 24, Reg::S(11));
    rewire_exec_arm(&mut p64, 40, EXEC_LO, 24, s10_64);
    rewire_exec_arm(&mut p64, 40, EXEC_HI, 24, s11_64);
    let m64 = emit_compute(&p64, &thread_id_io(&p64), 5, [64, 1, 1])
        .expect("wave64 compute EXEC phi with non-constant Ty::U32 pair must emit");
    validate_vulkan_spirv("compute_exec_nonconst_phi_w64", &m64.words);
    assert!(
        !opcodes(&m64.words).contains(&OP_GROUP_NON_UNIFORM_BALLOT),
        "wave64 EXEC phi edge cast must not emit OpGroupNonUniformBallot"
    );
    assert_eq!(m64.required_subgroup_size, Some(64));
    dump_module("compute_exec_nonconst_phi_w64", &m64.words);
    let lo64 = 0x1234_5679u32;
    let hi64 = 0x9ABC_DEF0u32;
    for (s2, want_bits) in [
        (0u32, 0x0000_000Fu64),
        (1, u64::from(lo64) | (u64::from(hi64) << 32)),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave(
            &m64.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, lo64, hi64],
            64,
            &mut mem,
        );
        for lane in 0..64u32 {
            let want = if ((want_bits >> lane) & 1) != 0 {
                15
            } else {
                10
            };
            assert_eq!(
                mem.get(&(OUT + u64::from(lane * 4))).copied(),
                Some(want),
                "w64 s2={s2} lane={lane}"
            );
        }
        assert_eq!(
            mem.get(&(OUT + 256)).copied(),
            Some(15),
            "w64 readlane0 s2={s2}"
        );
    }

    // 3. Wave64 partner-less EXEC_HI Ty::U32 -> Ty::Bool phi must refuse as "phi mask".
    let partnerless_words = [
        sopc(6, 2, 128),     // 0: s_cmp_eq_u32 s2, 0
        0xBF84_0002,         // 4: s_cbranch_scc0 -> 16 (else)
        sop1(3, 127, 193),   // 8: s_mov_b32 exec_hi, -1
        0xBF82_0002,         // 12: s_branch -> 24 (merge)
        sop1(3, 11, 4),      // 16: s_mov_b32 s11, s4 (Ty::U32)
        sop1(3, 127, 4),     // 20: s_mov_b32 exec_hi, s4 (rewired to s11)
        vop1(1, 1, 128 + 1), // 24: v_mov_b32 v1, 1 (keeps EXEC_HI phi live)
        0xBF81_0000,         // 28: s_endpgm
    ];
    let mut partnerless = build(&partnerless_words, true);
    let p_s11 = find_written(&partnerless, 16, Reg::S(11));
    rewire_exec_arm(&mut partnerless, 24, EXEC_HI, 16, p_s11);
    partnerless.inputs.retain(|&(r, _)| r != EXEC_LO);
    let err = emit_compute(&partnerless, &no_io(), 5, [64, 1, 1])
        .expect_err("partner-less Wave64 EXEC_HI Ty::U32 arm must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask for partner-less EXEC_HI, got {err:?}"
    );

    // 4. Wave32 compute loop header (entry_preheader path): EXEC_LO phi merges
    //    entry EXEC (Ty::Bool) with a non-constant Ty::U32 latch arm.
    let loop_words = [
        vop1(1, 1, 128 + 10),      // 0: v1 = 10
        sop1(3, 10, 3),            // 4: s_mov_b32 s10, s3 (Ty::U32)
        sop1(3, 11, 128),          // 8: s_mov_b32 s11, 0 (counter)
        vop2(0x25, 1, 1, 128 + 1), // 12: loop header: v_add_nc_u32 v1, 1, v1
        sop1(3, 126, 3),           // 16: s_mov_b32 exec_lo, s3 (rewired to s10)
        0x800B_810B,               // 20: s_add_u32 s11, s11, 1
        sopc(6, 11, 128 + 2),      // 24: s_cmp_eq_u32 s11, 2
        0xBF84_FFFB,               // 28: s_cbranch_scc0 -> 12
        sop1(3, 126, 193),         // 32: s_mov_b32 exec_lo, -1 (restore for store)
        0x3408_0082,               // 36: v_lshlrev_b32 v4, 2, v0
        0xDC70_8000,               // 40: global_store_dword v4, v1, s[0:1]
        0x0000_0104,               //
        0xBF81_0000,               // 48: s_endpgm
    ];
    let mut loop_prog = build(&loop_words, false);
    let loop_s10 = find_written(&loop_prog, 0, Reg::S(10));
    let hdr_idx = loop_prog
        .blocks
        .iter()
        .position(|b| b.offset == 12)
        .expect("header");
    let latch_pos = loop_prog.blocks[hdr_idx]
        .preds
        .iter()
        .position(|&p| p == hdr_idx)
        .expect("self latch");
    loop_prog.blocks[hdr_idx]
        .phis
        .iter_mut()
        .find(|p| p.reg == EXEC_LO)
        .expect("exec phi")
        .args[latch_pos] = loop_s10;
    let loop_mod = emit_compute(&loop_prog, &thread_id_io(&loop_prog), 4, [32, 1, 1])
        .expect("wave32 loop EXEC phi with non-constant Ty::U32 arm must emit");
    validate_vulkan_spirv("compute_exec_nonconst_loop_w32", &loop_mod.words);
    assert!(!loop_mod.uses_subgroup_ballot);
    let mut loop_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &loop_mod.words,
        &[OUT as u32, (OUT >> 32) as u32, 0, 0x0000_00F0],
        32,
        &mut loop_mem,
    );
    for lane in 0..32u32 {
        let want = if (4..8).contains(&lane) { 12 } else { 11 };
        assert_eq!(
            loop_mem.get(&(OUT + u64::from(lane * 4))).copied(),
            Some(want),
            "loop w32 lane={lane}"
        );
    }

    // 5. Negative controls: Fragment, Vertex, and Mesh must still refuse a
    //    non-constant Ty::U32 arm into an EXEC phi as "phi mask", while
    //    constant 0/-1 arms emit validly.
    let gfx_root = RootBlock::layout(&[RootShape::Constants(2)], false).expect("root");
    let gfx_bind = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    let frag_words = [
        vop1(1, 0, 128),           // 0: v0 = 0
        vop1(1, 1, 242),           // 4: v1 = 1.0
        sopc(6, 0, 128),           // 8: s_cmp_eq_u32 s0, 0
        0xBF84_0003,               // 12: s_cbranch_scc0 -> 28 (else)
        0x7D84_0080,               // 16: v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_3C6A,               // 20: s_and_saveexec_b32 s12, vcc
        0xBF82_0002,               // 24: s_branch -> 36 (merge)
        sop1(3, 10, 1),            // 28: s_mov_b32 s10, s1 (non-constant Ty::U32)
        sop1(3, 126, 1),           // 32: s_mov_b32 exec_lo, s1 (rewired to s10)
        vop2(0x25, 1, 1, 128 + 1), // 36: v_add_nc_u32 v1, 1, v1
        0xF800_180F,               // 40: exp mrt0 v1, v1, v1, v1 done vm
        0x0101_0101,               //
        0xBF81_0000,               // 48: s_endpgm
    ];
    let mut frag_nonconst = build(&frag_words, false);
    let frag_s10 = find_written(&frag_nonconst, 28, Reg::S(10));
    rewire_exec_arm(&mut frag_nonconst, 36, EXEC_LO, 28, frag_s10);
    let frag_err = emit_fragment_root(&frag_nonconst, &no_io(), &gfx_root, &gfx_bind)
        .expect_err("fragment must refuse non-constant EXEC phi arm");
    assert!(
        matches!(
            frag_err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask in fragment, got {frag_err:?}"
    );

    let mut vert_words = frag_words;
    vert_words[10] = 0xF800_08CF; // exp pos0 v1, v1, v1, v1 done
    let mut vert_nonconst = build(&vert_words, false);
    let vert_s10 = find_written(&vert_nonconst, 28, Reg::S(10));
    rewire_exec_arm(&mut vert_nonconst, 36, EXEC_LO, 28, vert_s10);
    let vert_err = emit_vertex_root(
        &vert_nonconst,
        &no_io(),
        &gfx_root,
        &gfx_bind,
        VertexOptions::default(),
    )
    .expect_err("vertex must refuse non-constant EXEC phi arm");
    assert!(
        matches!(
            vert_err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask in vertex, got {vert_err:?}"
    );

    let mroot = RootBlock::layout(&[RootShape::Constants(2)], true).expect("mesh root");
    let mut mesh_words = vec![0xBEFC_0380, 0xBF90_0009]; // 0: s_mov_b32 m0, 0; s_sendmsg 9
    mesh_words.extend_from_slice(&frag_words[..10]); // 8..48
    mesh_words.push(0xBF81_0000); // 48: s_endpgm
    let mut mesh_nonconst = build(&mesh_words, false);
    let mesh_s10 = find_written(&mesh_nonconst, 36, Reg::S(10));
    rewire_exec_arm(&mut mesh_nonconst, 44, EXEC_LO, 36, mesh_s10);
    let mshape = MeshShape {
        group_size: 32,
        max_vertices: 3,
        max_primitives: 1,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    };
    let mesh_err = emit_mesh_root(
        &mesh_nonconst,
        &no_io(),
        &mroot,
        &gfx_bind,
        mshape,
        MeshOptions::default(),
    )
    .expect_err("mesh must refuse non-constant EXEC phi arm");
    assert!(
        matches!(
            mesh_err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask in mesh, got {mesh_err:?}"
    );

    // Positive controls: constant-0 and constant--1 Ty::U32 arms in Fragment
    // emit validly (saving entry EXEC and ANDing it back before `exp` keeps
    // unlaunched lanes inactive for the side-effect check).
    let const_frag_words = [
        sop1(3, 13, 126),          // 0: s_mov_b32 s13, exec_lo (save entry EXEC)
        vop1(1, 0, 128),           // 4: v0 = 0
        vop1(1, 1, 242),           // 8: v1 = 1.0
        sopc(6, 0, 128),           // 12: s_cmp_eq_u32 s0, 0
        0xBF84_0003,               // 16: s_cbranch_scc0 -> 32 (else)
        0x7D84_0080,               // 20: v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_3C6A,               // 24: s_and_saveexec_b32 s12, vcc
        0xBF82_0002,               // 28: s_branch -> 40 (merge)
        sop1(3, 10, 128),          // 32: s_mov_b32 s10, 0 (or -1)
        sop1(3, 126, 128),         // 36: s_mov_b32 exec_lo, 0 (rewired to s10)
        0x877E_0D7E,               // 40: s_and_b32 exec_lo, exec_lo, s13
        vop2(0x25, 1, 1, 128 + 1), // 44: v_add_nc_u32 v1, 1, v1
        0xF800_180F,               // 48: exp mrt0 v1, v1, v1, v1 done vm
        0x0101_0101,               //
        0xBF81_0000,               // 56: s_endpgm
    ];
    for (label, imm) in [("zero", 128u32), ("all_ones", 193u32)] {
        let mut fc_words = const_frag_words;
        fc_words[8] = sop1(3, 10, imm); // s_mov_b32 s10, 0 or -1
        let mut fc_prog = build(&fc_words, false);
        let fc_s10 = find_written(&fc_prog, 32, Reg::S(10));
        rewire_exec_arm(&mut fc_prog, 40, EXEC_LO, 32, fc_s10);
        let fc_mod = emit_fragment_root(&fc_prog, &no_io(), &gfx_root, &gfx_bind)
            .unwrap_or_else(|e| panic!("fragment constant-{label} EXEC phi must emit: {e:?}"));
        validate_vulkan_spirv(
            &format!("fragment_exec_const_{label}_phi_w32"),
            &fc_mod.words,
        );
        assert!(!fc_mod.uses_subgroup_ballot);
    }

    // 6. Negative control: Wave64 Fragment with constant-0 EXEC_LO and
    //    non-constant Ty::U32 EXEC_HI partner must refuse as "phi mask".
    let frag_w64_words = [
        vop1(1, 0, 128),           // 0: v0 = 0
        vop1(1, 1, 242),           // 4: v1 = 1.0
        sopc(6, 0, 128),           // 8: s_cmp_eq_u32 s0, 0
        0xBF84_0003,               // 12: s_cbranch_scc0 -> 28 (else)
        0x7D84_0080,               // 16: v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A,               // 20: s_and_saveexec_b64 s[12:13], vcc
        0xBF82_0003,               // 24: s_branch -> 40 (merge)
        sop1(3, 10, 128),          // 28: s_mov_b32 s10, 0 (const Ty::U32)
        sop1(3, 11, 1),            // 32: s_mov_b32 s11, s1 (non-const Ty::U32)
        sop1(4, 126, 128),         // 36: s_mov_b64 exec, 0 (rewired to s10/s11)
        vop2(0x25, 1, 1, 128 + 1), // 40: v_add_nc_u32 v1, 1, v1
        0xF800_180F,               // 44: exp mrt0 v1, v1, v1, v1 done vm
        0x0101_0101,               //
        0xBF81_0000,               // 52: s_endpgm
    ];
    let mut frag_w64 = build(&frag_w64_words, true);
    let f64_s10 = find_written(&frag_w64, 28, Reg::S(10));
    let f64_s11 = find_written(&frag_w64, 28, Reg::S(11));
    rewire_exec_arm(&mut frag_w64, 40, EXEC_LO, 28, f64_s10);
    rewire_exec_arm(&mut frag_w64, 40, EXEC_HI, 28, f64_s11);
    let f64_err = emit_fragment_root(&frag_w64, &no_io(), &gfx_root, &gfx_bind)
        .expect_err("wave64 fragment with non-const EXEC_HI partner must refuse");
    assert!(
        matches!(
            f64_err,
            ShaderError::Unsupported {
                what: "phi mask",
                ..
            }
        ),
        "expected phi mask in wave64 fragment, got {f64_err:?}"
    );
}

#[test]
fn speculative_ladder_rollback_restores_hoisted_lane_ops() {
    // Structurized ladder where step B1 calls `lane_bit_mask` (via reading a
    // saved mask SGPR in a VGPR op / `v_cndmask_b32` with `s12`) and exceeds
    // MAX_PRED_SPIRV_INSTS so `try_speculate_ladder_step` rolls back.
    // Without restoring `hoisted_lane_*`, scratch IDs leaked into
    // `hoisted_lane_ops` collide with IDs re-issued by the real writer.
    let mut words = vec![
        0x7E02_0280u32,           // 0: B0: v_mov_b32 v1, 0
        0xBE8C_047E,              // 1:     s_mov_b64 s[12:13], exec
        0x7D84_0080,              // 2:     v_cmp_eq_u32 vcc, 0, v0
        0xBE8E_246A,              // 3:     s_and_saveexec_b64 s[14:15], vcc
        0xBF06_8002,              // 4:     s_cmp_eq_u32 s2, 0
        0xBF85_0000,              // 5:     s_cbranch_scc1 -> B2 (patched below)
    ];
    let b1_start = words.len();
    // B1: trigger `lane_bit_mask` (by reading push-constant `s[2:3]` as a raw
    // integer lane mask in `v_cndmask_b32_e64`) followed by enough ALU ops to
    // exceed MAX_PRED_SPIRV_INSTS (16) and force speculative rollback.
    words.push(0xD501_0002); // v_cndmask_b32_e64 v2, v1, v0, s[2:3]
    words.push((2 << 18) | (256 << 9) | 257);
    for _ in 0..16 {
        words.push(0x4A04_0481); // v_add_nc_u32 v2, 1, v2
    }
    words.push(0xBF06_8003); // s_cmp_eq_u32 s3, 0
    let b1_br = words.len();
    words.push(0xBF85_0000); // s_cbranch_scc1 -> B3 (patched below)
    // B2:
    let b2_start = words.len();
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(0x3408_0082); // v_lshlrev_b32 v4, 2, v0
    words.push(0xDC70_8000); // global_store_dword v4, v2, s[0:1]
    words.push(0x0000_0204);
    words.push(0xBF81_0000); // s_endpgm
    // B3:
    let b3_start = words.len();
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    words.push(0x3408_0082); // v_lshlrev_b32 v4, 2, v0
    words.push(0x7E06_0285); // v_mov_b32 v3, 5
    words.push(0xDC70_8000); // global_store_dword v4, v3, s[0:1]
    words.push(0x0000_0304);
    words.push(0xBF81_0000); // s_endpgm

    let b0_br = 5usize;
    words[b0_br] = 0xBF85_0000 | ((b2_start - b0_br - 1) as u32);
    words[b1_br] = 0xBF85_0000 | ((b3_start - b1_br - 1) as u32);
    let _ = b1_start;

    let program = build(&words, false);
    let plan = crate::cfg::plan(&program).expect("plan ladder");
    assert!(
        !plan.ladders.is_empty(),
        "test CFG must exercise a structurized ladder, got {plan:?}"
    );
    let module = emit_compute(&program, &thread_id_io(&program), 4, [32, 1, 1])
        .expect("emit ladder with hoisted lane rollback");
    let insts = instructions(&module.words);
    assert!(
        insts.iter().any(|(op, _)| *op == OP_SHIFT_LEFT_LOGICAL),
        "test must exercise lane_bit_mask hoisting (`1 << (lane & 31)`)"
    );
    assert!(
        subgroup_lane_variable(&insts).is_some(),
        "test must declare SubgroupLocalInvocationId"
    );
    validate_vulkan_spirv("ladder_rollback_hoisted_lane_ops", &module.words);
}
