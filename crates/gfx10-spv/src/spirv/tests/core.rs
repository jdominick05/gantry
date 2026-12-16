//! Module header, entry points, I/O, stage selection and exports, and the
//! address probe.

use super::*;
use std::collections::HashMap;

#[test]
fn header_is_spirv_1_6() {
    let module = emit(&program(vec![empty_block(0, Exit::End)]), Stage::Vertex).unwrap();
    assert_eq!(module.words[0], MAGIC);
    assert_eq!(module.words[1], VERSION);
    assert!(module.words[3] > 1, "id bound is set");
}

#[test]
fn vertical_shader_emits_one_return() {
    let module = emit(&program(vec![empty_block(0, Exit::End)]), Stage::Fragment).unwrap();
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_ENTRY_POINT));
    assert_eq!(ops.iter().filter(|&&op| op == OP_RETURN).count(), 1);
    assert_eq!(ops.last(), Some(&OP_FUNCTION_END));
}

#[test]
fn two_blocks_emit_a_branch() {
    let module = emit(
        &program(vec![
            empty_block(0, Exit::Jump(1)),
            empty_block(8, Exit::End),
        ]),
        Stage::Vertex,
    )
    .unwrap();
    let ops = opcodes(&module.words);
    assert_eq!(ops.iter().filter(|&&op| op == OP_LABEL).count(), 2);
    assert_eq!(ops.iter().filter(|&&op| op == OP_BRANCH).count(), 1);
}

#[test]
fn stage_selects_the_execution_model() {
    for (stage, model) in [
        (Stage::Vertex, 0),
        (Stage::Fragment, 4),
        (Stage::Compute, 5),
    ] {
        let module = emit(&program(vec![empty_block(0, Exit::End)]), stage).unwrap();
        let mut index = 5;
        let mut found = None;
        while index < module.words.len() {
            let word = module.words[index];
            let count = (word >> 16) as usize;
            if word & 0xffff == OP_ENTRY_POINT {
                found = Some(module.words[index + 1]);
            }
            index += count;
        }
        assert_eq!(found, Some(model), "{stage:?}");
    }
}

#[test]
fn instructions_are_rejected() {
    let block = Block {
        offset: 0,
        preds: Vec::new(),
        phis: Vec::new(),
        insts: Vec::new(),
        exit: Exit::Branch {
            taken: 0,
            not_taken: 0,
        },
    };
    let error = emit(&program(vec![block]), Stage::Vertex).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "conditional branch",
            ..
        }
    ));
}

#[test]
fn constant_fragment_shader_exports_a_colour() {
    let program = constant_shader();
    assert_eq!(program.blocks[0].insts[0].name(), "v_mov_b32");
    let value = program.blocks[0].insts[0]
        .write(Reg::V(0))
        .expect("v0 is written");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: vec![crate::io::Export {
            site: (0, 0),
            target: Target::Color(0),
            values: [Some(value), Some(value), Some(value), Some(value)],
            compressed: false,
            done: true,
        }],
        initialized_sgprs: None,
    };
    let module = emit_io(&program, &io, Stage::Fragment).unwrap();
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_COMPOSITE_CONSTRUCT), "builds the colour");
    assert!(ops.contains(&OP_STORE), "stores it to the output");

    // One Output variable decorated with Location 0, listed by the entry point.
    let mut location_decoration = false;
    let mut index = 5;
    while index < module.words.len() {
        let word = module.words[index];
        let count = (word >> 16) as usize;
        if word & 0xffff == OP_DECORATE
            && module.words[index + 2] == DECORATION_LOCATION
            && module.words[index + 3] == 0
        {
            location_decoration = true;
        }
        index += count;
    }
    assert!(location_decoration, "location 0 is decorated");
}

#[test]
fn add_shader_emits_fadd() {
    let words = [0x7E00_02F0u32, 0x7E02_02F0, 0x0604_0300, 0xBF81_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 1).expect("decode");
    assert_eq!(program.blocks[0].insts[2].name(), "v_add_f32");
    let value = program.blocks[0].insts[2]
        .write(Reg::V(2))
        .expect("v2 is written");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: vec![crate::io::Export {
            site: (0, 0),
            target: Target::Color(0),
            values: [Some(value), Some(value), Some(value), Some(value)],
            compressed: false,
            done: true,
        }],
        initialized_sgprs: None,
    };
    let module = emit_io(&program, &io, Stage::Fragment).unwrap();
    assert!(
        opcodes(&module.words).contains(&129),
        "0.5 + 0.5 becomes OpFAdd"
    );
}

#[test]
fn address_probe_uses_physical_storage() {
    let module = emit_address_probe();
    let ops = opcodes(&module.words);
    assert!(ops.contains(&120), "OpConvertUToPtr");
    assert!(ops.contains(&128), "OpIAdd");
    let mut index = 5;
    let mut physical = false;
    while index < module.words.len() {
        let word = module.words[index];
        let count = (word >> 16) as usize;
        if word & 0xffff == OP_CAPABILITY && module.words[index + 1] == 5347 {
            physical = true;
        }
        index += count;
    }
    assert!(physical, "PhysicalStorageBufferAddresses capability");
}

#[test]
fn compute_copies_with_global_load_and_store() {
    // v_mov_b32 v5, 0 ; global_load_dword v6, v5, s[0:1] ;
    // global_store_dword v5, v6, s[2:3] ; s_endpgm
    let words = [
        0x7E0A_0280u32,
        0xDC30_8000,
        0x0600_0005,
        0xDC70_8000,
        0x0002_0605,
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 1).expect("decode");
    assert_eq!(program.blocks[0].insts[1].name(), "global_load_dword");
    assert_eq!(program.blocks[0].insts[2].name(), "global_store_dword");
    for _inst in &program.blocks[0].insts {}
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    assert!(ops.contains(&120), "OpConvertUToPtr");
    assert!(ops.contains(&61), "OpLoad");
    assert!(ops.contains(&62), "OpStore");
}

#[test]
fn execution_modes_match_the_stage() {
    fn modes(words: &[u32]) -> Vec<u32> {
        let mut found = Vec::new();
        let mut index = 5;
        while index < words.len() {
            let word = words[index];
            let count = (word >> 16) as usize;
            if word & 0xffff == OP_EXECUTION_MODE {
                found.push(words[index + 2]);
            }
            index += count;
        }
        found
    }
    let vertex = emit(&program(vec![empty_block(0, Exit::End)]), Stage::Vertex).unwrap();
    assert!(modes(&vertex.words).is_empty());
    let fragment = emit(&program(vec![empty_block(0, Exit::End)]), Stage::Fragment).unwrap();
    assert_eq!(modes(&fragment.words), [EXECUTION_MODE_ORIGIN_UPPER_LEFT]);
    let compute = emit(&program(vec![empty_block(0, Exit::End)]), Stage::Compute).unwrap();
    assert_eq!(modes(&compute.words), [EXECUTION_MODE_LOCAL_SIZE]);
}

#[test]
fn unknown_export_value_is_rejected() {
    let program = constant_shader();
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: vec![crate::io::Export {
            site: (0, 0),
            target: Target::Color(0),
            values: [Some(Value(999)), None, None, None],
            compressed: false,
            done: true,
        }],
        initialized_sgprs: None,
    };
    let error = emit_io(&program, &io, Stage::Fragment).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "export value",
            ..
        }
    ));
}

#[test]
fn emit_io_refuses_a_dpp_move() {
    // The one-block I/O emitter has no shuffle wrapper: a DPP move must be a
    // named refusal, not the base move with the modifier dropped.
    let words = [
        0x7E04_02FA,
        dpp16_ext(0x111, 0xF, 0xF, true, false, 0),
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let error = emit_io(&program, &no_io(), Stage::Fragment).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "valu dpp",
            ..
        }
    ));
}

#[test]
fn a_literal_missing_from_the_pre_pass_is_malformed() {
    // The pre-pass writes the constants section before the body, so a body
    // arm that reads a literal it did not collect breaks the emitter's
    // invariant. That is a named `Malformed`, not a shader refusal; a literal
    // the pre-pass did collect must keep its id.
    let table = HashMap::from([(0xDEAD_BEEFu32, 42u32)]);
    assert_eq!(constant_from(&table, 0xDEAD_BEEF, 0x40), Ok(42));
    let error = constant_from(&HashMap::new(), 0xDEAD_BEEF, 0x40).unwrap_err();
    assert_eq!(
        error,
        ShaderError::Malformed("literal missing from the pre-pass"),
        "{error:?}"
    );
}
