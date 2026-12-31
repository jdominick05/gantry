//! `image_load`, `image_sample`, and the fixed T#/S# texture set.

use super::*;

#[test]
fn texload_demo_program_declares_the_fixed_texture_set() {
    let (program, module) = texload_module(&TEXLOAD_WORDS);
    let names: Vec<&str> = program.blocks[0]
        .insts
        .iter()
        .map(|inst| inst.name())
        .collect();
    assert_eq!(
        names[..8],
        [
            "v_and_b32",
            "v_lshrrev_b32",
            "v_mov_b32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "v_add_nc_u32",
            "s_load_dwordx8",
            "image_load",
        ]
    );
    assert_eq!(
        module.texture,
        Some(TextureReflection {
            uses_storage_images: true,
            ..TextureReflection::image_only()
        }),
        "the image and storage-read halves of the fixed ABI"
    );
    assert_eq!(module.texture.expect("texture").set, 0);
    assert_eq!(module.texture.expect("texture").sampler_binding, 1);
    assert_eq!(module.texture.expect("texture").storage_image_binding, 2);
    assert!(module.texture.expect("texture").uses_storage_images);
    assert_eq!(TextureReflection::STORAGE_IMAGE_BINDING, 2);

    let insts = instructions(&module.words);
    // The capabilities RFC 0005 section 4.3 requires for this shape (including
    // binding-2 storage image read support for storage T# records).
    for capability in [55, 5301, 5302, 5307, 5309] {
        assert!(
            insts.iter().any(|(op, operands)| {
                *op == OP_CAPABILITY && operands.first() == Some(&capability)
            }),
            "capability {capability}"
        );
    }
    assert!(
        !insts
            .iter()
            .any(|(op, operands)| { *op == OP_CAPABILITY && operands.first() == Some(&56) }),
        "image_load alone must not declare StorageImageWriteWithoutFormat"
    );
    // Aliased binding-0 sampled image arrays (%float, %uint, %int) and binding-2
    // storage image arrays are UniformConstant, decorated DescriptorSet 0 and
    // Binding 0 or 2, and listed in OpEntryPoint.
    let variables: Vec<u32> = insts
        .iter()
        .filter(|(op, operands)| {
            *op == OP_VARIABLE && operands.get(2) == Some(&STORAGE_UNIFORM_CONSTANT)
        })
        .map(|(_, operands)| operands[1])
        .collect();
    assert!(!variables.is_empty(), "at least one image array variable");
    let decorated = |var: u32, decoration: u32, value: Option<u32>| {
        insts.iter().any(|(op, operands)| {
            *op == OP_DECORATE
                && operands.first() == Some(&var)
                && operands.get(1) == Some(&decoration)
                && value.is_none_or(|value| operands.get(2) == Some(&value))
        })
    };
    let mut saw_binding_0 = false;
    let mut saw_binding_2 = false;
    for &variable in &variables {
        assert!(decorated(variable, 34, Some(0)), "DescriptorSet 0");
        let b0 = decorated(variable, 33, Some(0));
        let b2 = decorated(variable, 33, Some(2));
        assert!(b0 || b2, "variable {variable} must have Binding 0 or 2");
        saw_binding_0 |= b0;
        saw_binding_2 |= b2;
    }
    assert!(saw_binding_0 && saw_binding_2, "both binding 0 and 2");
    // NonUniform sits on every loaded image and T# slot indexing a binding-0/2 array.
    let non_uniform: HashSet<u32> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands.get(1) == Some(&5300))
        .map(|(_, operands)| operands[0])
        .collect();
    for (op, operands) in &insts {
        if *op == OP_ACCESS_CHAIN && variables.contains(&operands[2]) {
            assert!(
                non_uniform.contains(&operands[3]),
                "image array index {} must be NonUniform",
                operands[3]
            );
        }
        if *op == OP_IMAGE_FETCH {
            assert!(
                non_uniform.contains(&operands[2]),
                "fetched image {} must be NonUniform",
                operands[2]
            );
        }
        if *op == 98 {
            assert!(
                non_uniform.contains(&operands[2]),
                "read storage image {} must be NonUniform",
                operands[2]
            );
        }
    }
    // The entry point lists every interface global (SPIR-V 1.6).
    let entry = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, operands)| operands)
        .expect("entry point");
    for &variable in &variables {
        assert!(entry.contains(&variable), "interface global {variable}");
    }

    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_IMAGE_FETCH), "OpImageFetch");
    assert!(ops.contains(&98), "OpImageRead for storage T# branch");
    assert!(!ops.contains(&86), "OpSampledImage must not appear");
    assert!(!ops.contains(&106), "Capability ImageQuery ops must not appear in image_load");
    dump_module("texload_demo", &module.words);
}

#[test]
fn the_t_sharp_decode_reads_the_slot_and_both_extent_fields() {
    let (_, module) = texload_module(&TEXLOAD_WORDS);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21); // OpTypeInt
    // Push-constant member indices are u32 constants too, so one value can
    // name more than one id; any of them satisfies the decode's constant.
    let constants = |bits: u32| -> HashSet<u32> {
        insts
            .iter()
            .filter(|(op, operands)| {
                *op == OP_CONSTANT && operands[0] == u32_type && operands[2] == bits
            })
            .map(|(_, operands)| operands[1])
            .collect()
    };
    let with_constant = |op: u32, bits: u32| {
        let ids = constants(bits);
        assert!(!ids.is_empty(), "constant {bits:#x}");
        insts.iter().any(|(found, operands)| {
            *found == op && operands.iter().any(|operand| ids.contains(operand))
        })
    };
    // width - 1 = w1 [31:30] | (w2 [13:0] << 2); height - 1 = w2 [29:14].
    assert!(with_constant(194, 30), "w1 >> 30");
    assert!(with_constant(199, 3), "the two width bits");
    assert!(with_constant(199, 0x3FFF), "w2 width bits");
    assert!(with_constant(196, 2), "the width shift");
    assert!(with_constant(194, 14), "w2 >> 14");
    assert!(with_constant(199, 0xFFFF), "the height mask");
    // The two masked width halves are joined by the only u32 `OpBitwiseOr`
    // in the module, and `UMin` clamps x against exactly that value.
    let joins: Vec<u32> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_BITWISE_OR && operands[0] == u32_type)
        .map(|(_, operands)| operands[1])
        .collect();
    assert_eq!(joins.len(), 1, "one width join");
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_EXT_INST
            && operands.get(3) == Some(&38)
            && operands.get(5) == Some(&joins[0])),
        "UMin clamps against the decoded width"
    );
    // `UMin` clamps each coordinate for the fetch: exactly two calls.
    let umin = insts
        .iter()
        .filter(|(op, operands)| *op == OP_EXT_INST && operands.get(3) == Some(&38))
        .count();
    assert_eq!(umin, 2, "GLSL UMin per coordinate");
    // Every fetch is at LOD 0 (image operand Lod = 2) and selects zero outside
    // the extent.
    let fetches: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, _)| *op == OP_IMAGE_FETCH)
        .map(|(_, operands)| *operands)
        .collect();
    assert!(!fetches.is_empty(), "OpImageFetch must appear");
    for fetch in &fetches {
        assert_eq!(fetch[4], 2, "Lod image operand");
        assert!(
            constants(0).contains(&fetch[5]),
            "the fetch's LOD is the u32 zero"
        );
    }
    let uvec4_type = insts
        .iter()
        .find(|(op, operands)| *op == 23 && operands[1] == u32_type && operands[2] == 4)
        .map(|(_, operands)| operands[0])
        .expect("uvec4 type");
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_SELECT && operands.first() == Some(&uvec4_type)),
        "the out-of-bounds select on uvec4"
    );
    let variables: Vec<u32> = insts
        .iter()
        .filter(|(op, operands)| {
            *op == OP_VARIABLE && operands.get(2) == Some(&STORAGE_UNIFORM_CONSTANT)
        })
        .map(|(_, operands)| operands[1])
        .collect();
    assert!(!variables.is_empty(), "binding-0 array variables");
    let chains: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_ACCESS_CHAIN && variables.contains(&operands[2]))
        .map(|(_, operands)| *operands)
        .collect();
    assert!(!chains.is_empty(), "at least one binding-0 OpAccessChain");
    let decorated: HashSet<u32> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands.get(1) == Some(&5300))
        .map(|(_, operands)| operands[0])
        .collect();
    for fetch in &fetches {
        assert!(decorated.contains(&fetch[2]));
    }
    for chain in &chains {
        assert!(decorated.contains(&chain[3]));
    }
    let call = insts
        .iter()
        .find(|(op, operands)| *op == 57 && operands[0] == uvec4_type)
        .map(|(_, operands)| operands)
        .expect("load helper OpFunctionCall");
    assert!(decorated.contains(&call[3]), "helper call passes decorated T# slot");
}

#[test]
fn image_shapes_outside_s5e1_are_refused_by_name() {
    let load = |dim: u32, dmask: u32, flags: u32| mimg_word0(dim, dmask, flags);
    for (word, what) in [
        (load(1, 0x0, 0), "image dmask"),
        (load(1, 0xF, 1 << 15), "image r128"),
        (load(1, 0xF, 1 << 16), "image tfe"),
        (load(1, 0xF, 1 << 17), "image lwe"),
        (load(3, 0xF, 0), "cube image"),
        (load(6, 0xF, 0), "2D MSAA image"),
        (load(7, 0xF, 0), "2D MSAA array image"),
    ] {
        assert_eq!(image_refusal(&with_word(9, word)), what);
    }
    // `d16` on `image_load` is now accepted; `d16` on `image_get_resinfo`,
    // `image_get_lod`, and `image_atomic_add` stays refused as `"image d16"`.
    let resinfo_d16_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        mimg_word0_op(0x00E, 1, 0xF, false),
        mimg_word1(4, 0, 0, false) | (1 << 31),
        0xBF81_0000,
    ];
    assert_eq!(image_refusal(&resinfo_d16_words), "image d16");

    let get_lod_d16_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7E02_0280,    // v_mov_b32 v1, 0
        mimg_word0_op(0x060, 1, 0x3, false),
        mimg_word1(4, 0, 0, false) | (2 << 21) | (1 << 31),
        0xBF81_0000,
    ];
    let get_lod_d16 = build(&get_lod_d16_words, false);
    let (frag_root, frag_binds) = push_root_constants(12);
    assert_eq!(
        emit_fragment_root(&get_lod_d16, &no_io(), &frag_root, &frag_binds).unwrap_err(),
        ShaderError::Unsupported {
            offset: 8,
            what: "image d16",
        }
    );

    let atomic_d16_words = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7E02_0280,    // v_mov_b32 v1, 0
        0x7E04_0281,    // v_mov_b32 v2, 1
        mimg_word0_op(0x012, 1, 0x1, false),
        mimg_word1(2, 0, 0, false) | (1 << 31),
        0xBF81_0000,
    ];
    assert_eq!(image_refusal(&atomic_d16_words), "image d16");
}

#[test]
fn other_image_opcodes_are_refused_by_name() {
    // The opcode lives in word 0 bits 24:18 (plus bit 0 for bit 7).
    let with_opcode = |opcode: u32| {
        let word =
            (TEXLOAD_WORDS[9] & !((0x7F << 18) | 1)) | ((opcode & 0x7F) << 18) | (opcode >> 7);
        with_word(9, word)
    };
    for (opcode, what) in [
        (0x002, "image_load_pck"),
        (0x003, "image_load_pck_sgn"),
        (0x004, "image_load_mip_pck"),
        (0x005, "image_load_mip_pck_sgn"),
        (0x00a, "image_store_pck"),
        (0x00b, "image_store_mip_pck"),
        (0x061, "image_gather4h"),
        (0x080, "image_msaa_load"),
    ] {
        assert_eq!(image_refusal(&with_opcode(opcode)), what, "{opcode:#x}");
    }
}

#[test]
fn a_module_without_images_declares_no_set_or_binding() {
    let program = build(&[0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    assert!(module.texture.is_none());
    let insts = instructions(&module.words);
    assert!(
        !insts
            .iter()
            .any(|(op, operands)| *op == OP_DECORATE
                && matches!(operands.get(1), Some(33) | Some(34))),
        "a module with no image instruction declares no set"
    );
    assert!(!opcodes(&module.words).contains(&OP_IMAGE_FETCH));
}

/// `split_irreducible` copies a block and keeps its instructions'
/// `machine.offset` (`ir::Block::offset` is documented as shared by a block
/// and its copies). Two `image_load`s at one offset must still get their own
/// loaded-image id, or the second `OpLoad` redefines the first.
#[test]
fn a_cloned_image_load_gets_its_own_image_id() {
    let words = [
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xF000_0F08, // image_load v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
        0x0002_0604,
        0xBF81_0000, // s_endpgm
    ];
    let first = build(&words, false);
    let mut copied = build(&words, false);
    // Rename the copy's values so the two blocks are a valid SSA program with
    // distinct destinations, as a cloned block is.
    const BY: u32 = 10_000;
    for inst in &mut copied.blocks[0].insts {
        for (_, value) in &mut inst.reads {
            *value = Value(value.0 + BY);
        }
        for (_, value) in &mut inst.writes {
            *value = Value(value.0 + BY);
        }
    }
    for (_, value) in &mut copied.inputs {
        *value = Value(value.0 + BY);
    }

    let mut program = first;
    program.blocks[0].exit = Exit::Jump(1);
    let mut second = copied.blocks.remove(0);
    assert_eq!(second.offset, program.blocks[0].offset, "shared offset");
    second.preds = vec![0];
    second.exit = Exit::End;
    program.blocks.push(second);
    program.inputs.extend(copied.inputs);

    let module = emit_compute(&program, &no_io(), 16, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let call_results: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == 57)
        .map(|(_, operands)| operands[1])
        .collect();
    assert_eq!(call_results.len(), 2, "one helper call per block");
    assert_ne!(call_results[0], call_results[1], "the two calls have distinct result ids");
    let images: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == OP_IMAGE_FETCH)
        .map(|(_, operands)| operands[2])
        .collect();
    assert!(!images.is_empty(), "at least one OpImageFetch image");
    for image in &images {
        assert_eq!(
            insts
                .iter()
                .filter(|(op, operands)| *op == OP_LOAD && operands[1] == *image)
                .count(),
            1,
            "image {image} is defined once"
        );
        assert!(
            insts
                .iter()
                .any(|(op, operands)| *op == OP_DECORATE && operands == &[*image, 5300])
        );
    }
    let non_uniform: HashSet<u32> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands.get(1) == Some(&5300))
        .map(|(_, operands)| operands[0])
        .collect();
    let call_slots: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == 57)
        .map(|(_, operands)| operands[3])
        .collect();
    assert_eq!(call_slots.len(), 2, "two distinct T# slot operands");
    assert_ne!(call_slots[0], call_slots[1]);
    for slot in call_slots {
        assert!(non_uniform.contains(&slot), "slot {slot} is decorated");
    }
}

/// Two `image_load`s of one T# read the same slot value: the slot carries one
/// `NonUniform` decoration, and each load its own image decoration.
#[test]
fn two_image_loads_share_one_slot_decoration() {
    let words = [
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xF000_0F08, // image_load v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
        0x0002_0604,
        0xF000_0F08, // image_load v[10:13], v[4:5], s[8:15]
        0x0002_0A04,
        0xBF81_0000, // s_endpgm
    ];
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 16, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let non_uniform: Vec<u32> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands.get(1) == Some(&5300))
        .map(|(_, operands)| operands[0])
        .collect();
    let calls: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == 57)
        .map(|(_, operands)| operands[3])
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0], calls[1], "both loads pass the same T# slot value");
    assert_eq!(
        non_uniform.iter().filter(|&&id| id == calls[0]).count(),
        1,
        "the slot is decorated once"
    );
    dump_module("two_image_loads_one_slot", &module.words);
}

/// A T# whose words are not defined is refused by name: the shader would
/// otherwise name an undefined id for the slot or the extent.
#[test]
fn image_descriptor_words_must_be_defined() {
    // v_mov_b32 v4, 0 ; v_mov_b32 v5, 0 ;
    // image_load v[6:9], v[4:5], s[4:11] ; s_endpgm
    // s4-s11 are not push constants (only s0-s3 are), so the T# word 0 read
    // is an undefined descriptor, not a defined slot.
    let load = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF000_0F08, // image_load v[6:9], v[4:5], s[4:11] dmask:0xf dim:2D
            0x0001_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(
        image_refusal_for(&load, 4),
        "texture descriptor is not defined"
    );
    // The same program as image_sample: the T# is checked before the S#.
    let sample = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[12:15]
            0x0061_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(
        image_refusal_for(&sample, 4),
        "texture descriptor is not defined"
    );
    // A defined T# (s8..s15 from s[0:1]) with an undefined S# (s16..s19)
    // names the sampler descriptor instead.
    let sampler = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
            0xFA00_0000,
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19]
            0x0082_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(
        image_refusal_for(&sampler, 4),
        "sampler descriptor is not defined"
    );
}

/// S5e1 does not lower a guarded image access: the descriptor load and the
/// fetch would run for every lane, so a narrowed EXEC is refused by name
/// instead of touching a descriptor the masked lanes did not select.
#[test]
fn a_masked_image_load_is_refused() {
    let program = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xF000_0F08, // image_load v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
            0x0002_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let error = emit_compute(&program, &no_io(), 16, [1, 1, 1]).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "masked image load",
            ..
        }
    ));
}

#[test]
fn texsample_demo_program_declares_the_sampler_half() {
    let (program, module) = texsample_module(&TEXSAMPLE_WORDS);
    let names: Vec<&str> = program.blocks[0]
        .insts
        .iter()
        .map(|inst| inst.name())
        .collect();
    assert_eq!(
        names[10..15],
        ["image_sample"; 5],
        "one sample per translated S#"
    );
    assert_eq!(
        module.texture,
        Some(TextureReflection::image_and_sampler()),
        "both halves of the fixed ABI"
    );
    let reflection = module.texture.expect("texture");
    assert_eq!(reflection.image_binding, 0);
    assert_eq!(reflection.sampler_binding, 1);
    assert!(reflection.uses_images && reflection.uses_samplers);

    let insts = instructions(&module.words);
    // The three capabilities RFC 0005 section 4.3 requires remain the same
    // for the sampler half.
    for capability in [5301, 5302, 5307] {
        assert!(
            insts.iter().any(|(op, operands)| {
                *op == OP_CAPABILITY && operands.first() == Some(&capability)
            }),
            "capability {capability}"
        );
    }
    let variables: Vec<u32> = insts
        .iter()
        .filter(|(op, operands)| {
            *op == OP_VARIABLE && operands.get(2) == Some(&STORAGE_UNIFORM_CONSTANT)
        })
        .map(|(_, operands)| operands[1])
        .collect();
    assert!(variables.len() >= 2, "image and sampler variables");
    let binding_of = |variable: u32| {
        insts
            .iter()
            .find(|(op, operands)| {
                *op == OP_DECORATE
                    && operands.first() == Some(&variable)
                    && operands.get(1) == Some(&33)
            })
            .map(|(_, operands)| operands[2])
            .expect("binding decoration")
    };
    let mut bindings: Vec<u32> = variables.iter().map(|&v| binding_of(v)).collect();
    bindings.sort_unstable();
    bindings.dedup();
    assert_eq!(bindings, [0, 1]);
    // The entry point lists every interface global (SPIR-V 1.6).
    let entry = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, operands)| operands)
        .expect("entry point");
    for variable in &variables {
        assert!(entry.contains(variable), "interface global {variable}");
    }

    let ops = opcodes(&module.words);
    assert!(
        ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD),
        "explicit-LOD sample present"
    );
    assert!(ops.contains(&OP_SAMPLED_IMAGE), "OpSampledImage joins each pair");
    assert!(!ops.contains(&OP_IMAGE_FETCH), "no OpImageFetch");
    assert!(!ops.contains(&98), "OpImageRead must not appear");
    dump_module("texsample_demo", &module.words);
}

#[test]
fn the_s_sharp_decode_reads_the_slot_and_joins_the_sampled_image() {
    let (_, module) = texsample_module(&TEXSAMPLE_WORDS);
    let insts = instructions(&module.words);
    let non_uniform: HashSet<u32> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands.get(1) == Some(&5300))
        .map(|(_, operands)| operands[0])
        .collect();

    // The sampler variable is the UniformConstant variable decorated Binding 1.
    let insts_vec = &insts;
    let sampler_variable = insts_vec
        .iter()
        .find(|(op, operands)| {
            *op == OP_DECORATE
                && operands.get(1) == Some(&33)
                && operands.get(2) == Some(&1)
                && insts_vec.iter().any(|(var_op, var_operands)| {
                    *var_op == OP_VARIABLE
                        && var_operands[1] == operands[0]
                        && var_operands.get(2) == Some(&STORAGE_UNIFORM_CONSTANT)
                })
        })
        .map(|(_, operands)| operands[0])
        .expect("sampler array variable");
    let sampler_type = insts
        .iter()
        .find(|(op, _)| *op == 26)
        .map(|(_, operands)| operands[0])
        .expect("OpTypeSampler");
    // The 5 identical-signature samples share one deduplicated helper whose
    // sampler access chain indexes the NonUniform sampler parameter, while
    // each call site passes a distinct NonUniform S# word 0 slot.
    let chains: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, operands)| *op == OP_ACCESS_CHAIN && operands[2] == sampler_variable)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(chains.len(), 1, "one sampler load in shared helper");
    assert!(
        non_uniform.contains(&chains[0][3]),
        "the sampler slot parameter is decorated NonUniform"
    );
    let sample_calls: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_FUNCTION_CALL && ops.len() > 4)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(sample_calls.len(), 5, "one helper call per sample");
    let helper_fn = sample_calls[0][2];
    assert!(
        sample_calls.iter().all(|c| c[2] == helper_fn),
        "all 5 identical-signature samples share one helper"
    );
    for (index, call) in sample_calls.iter().enumerate() {
        let s_slot = call[6];
        assert!(
            !sample_calls[..index].iter().any(|other| other[6] == s_slot),
            "distinct S# slots"
        );
        assert!(
            non_uniform.contains(&s_slot),
            "the sampler slot is decorated NonUniform"
        );
    }
    // Each OpSampledImage joins a loaded image and its loaded sampler.
    let sampled: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, _)| *op == OP_SAMPLED_IMAGE)
        .map(|(_, operands)| *operands)
        .collect();
    assert!(!sampled.is_empty(), "OpSampledImage joins image and sampler");
    for operands in &sampled {
        assert!(
            non_uniform.contains(&operands[1]),
            "the sampled image is decorated NonUniform"
        );
        assert!(non_uniform.contains(&operands[2]), "the image is decorated");
        assert!(
            non_uniform.contains(&operands[3]),
            "the sampler is decorated"
        );
        // The sampler operand is an OpLoad of OpTypeSampler from one of the
        // sampler access chains.
        let load = insts
            .iter()
            .find(|(op, load)| *op == OP_LOAD && load[1] == operands[3])
            .map(|(_, load)| load)
            .expect("OpLoad of the sampler");
        assert_eq!(load[0], sampler_type, "OpTypeSampler");
        assert!(chains.iter().any(|chain| chain[1] == load[2]));
    }
    // Each sample consumes a sampled image, a v2float coordinate and
    // the f32 zero explicit LOD.
    let f32_type = type_32(&insts, 22);
    let zero = constant_id(&insts, f32_type, 0);
    let samples: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, _)| *op == OP_IMAGE_SAMPLE_EXPLICIT_LOD)
        .map(|(_, operands)| *operands)
        .collect();
    assert!(!samples.is_empty(), "OpImageSampleExplicitLod present");
    for operands in &samples {
        assert!(
            sampled.iter().any(|pair| pair[1] == operands[2]),
            "the sample consumes an OpSampledImage result"
        );
        assert_eq!(operands[4], 2, "Lod image operand");
        assert_eq!(operands[5], zero, "explicit LOD 0");
    }
    dump_module("texsample_descriptors", &module.words);
}

#[test]
fn image_sample_shapes_outside_s5e2_are_refused_by_name() {
    let with_word0 = |word: u32| {
        let mut words = TEXSAMPLE_WORDS.to_vec();
        words[18] = word;
        words
    };
    for (word, what) in [
        (sample_word0(1, 0x0, 0), "image dmask"),
        (sample_word0(3, 0xF, 1 << 12), "image unorm"),
        (sample_word0(1, 0xF, 1 << 15), "image r128"),
        (sample_word0(1, 0xF, 1 << 16), "image tfe"),
        (sample_word0(1, 0xF, 1 << 17), "image lwe"),
        (sample_word0(1, 0xF, 1 << 25), "image slc"),
        (sample_word0(6, 0xF, 0), "2D MSAA image"),
        (sample_word0(7, 0xF, 0), "2D MSAA array image"),
    ] {
        assert_eq!(sample_refusal(&with_word0(word)), what);
    }
    // `d16` on `image_get_lod` stays refused (`a16` on `image_get_resinfo` is lowered).
    let get_lod_d16_words = [
        0x7E00_0280u32,
        0x7E02_0280,
        mimg_word0_op(0x060, 1, 0x3, false),
        mimg_word1(4, 0, 0, false) | (2 << 21) | (1 << 31),
        0xBF81_0000,
    ];
    let get_lod_prog = build(&get_lod_d16_words, false);
    let (frag_root, frag_binds) = push_root_constants(12);
    assert_eq!(
        emit_fragment_root(&get_lod_prog, &no_io(), &frag_root, &frag_binds).unwrap_err(),
        ShaderError::Unsupported {
            offset: 8,
            what: "image d16",
        }
    );
}

#[test]
fn every_other_sampler_opcode_is_refused_by_name() {
    // The opcode lives in word 0 bits 24:18 (plus bit 0 for bit 7).
    let with_opcode = |opcode: u32| {
        let mut words = TEXSAMPLE_WORDS.to_vec();
        words[18] =
            (TEXSAMPLE_WORDS[18] & !((0x7F << 18) | 1)) | ((opcode & 0x7F) << 18) | (opcode >> 7);
        words
    };
    for (opcode, what) in [
        (0x021, "non-fragment implicit lod"),
        (0x025, "non-fragment implicit lod"),
        (0x060, "non-fragment implicit lod"),
        (0x00a, "image_store_pck"),
        (0x061, "image_gather4h"),
    ] {
        assert_eq!(sample_refusal(&with_opcode(opcode)), what, "{opcode:#x}");
    }
}

/// The mask need not come from `s_and_saveexec_*`: `v_cmpx_*` writes EXEC
/// directly, and the image access sees the same narrowed mask. A load or
/// non-Fragment `image_sample` (which lowers to `OpImageSampleExplicitLod(...,
/// Lod, 0.0)`) whose descriptors are wave-uniform translates under it; a
/// lane-varying descriptor still refuses by name.
#[test]
fn a_v_cmpx_image_load_and_non_fragment_sample_translate_and_lane_varying_refuses() {
    let load = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xF000_0F08, // image_load v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
            0x0002_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let io = thread_id_io(&load);
    emit_compute(&load, &io, 16, [32, 1, 1]).expect("a uniform descriptor under v_cmpx");
    let sample = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19]
            0x0082_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let sample_io = thread_id_io(&sample);
    let sample_mod = emit_compute(&sample, &sample_io, 20, [32, 1, 1])
        .expect("non-fragment image_sample with uniform descriptors under v_cmpx");
    dump_module("v_cmpx_compute_image_sample", &sample_mod.words);
    assert!(opcodes(&sample_mod.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));

    let bad_sample = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xBE88_047E, // s_mov_b64 s[8:9], exec (lane-varying T# mask)
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19]
            0x0082_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(image_refusal_for(&bad_sample, 20), "masked image sample");
}

/// Non-Fragment `image_sample` with wave-uniform descriptors translates under
/// `s_and_saveexec_b64`, whereas a lane-varying mask inside T# or S# stays
/// refused as `"masked image sample"`.
#[test]
fn a_masked_compute_image_sample_accepts_uniform_and_refuses_lane_mask() {
    let uniform = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc (outside T#/S#)
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19] dmask:0xf dim:2D
            0x0082_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let m = emit_compute(&uniform, &no_io(), 20, [1, 1, 1])
        .expect("compute image_sample with uniform T#/S#");
    dump_module("masked_compute_image_sample_uniform", &m.words);
    assert!(opcodes(&m.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));

    let bad = build(
        &[
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc (lands in T#)
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19] dmask:0xf dim:2D
            0x0082_0604,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let error = emit_compute(&bad, &no_io(), 20, [1, 1, 1]).unwrap_err();
    assert!(matches!(
        error,
        ShaderError::Unsupported {
            what: "masked image sample",
            ..
        }
    ));
}

// ---------------------------------------------------------------------------
// Value-based SPIR-V interpreter and #212 tests (`image_store`, `unorm`/`a16`,
// EXEC + slot-0 guard, and `Input::GroupId`).

pub(super) const fn mimg_word0_op(opcode: u32, dim: u32, dmask: u32, unorm: bool) -> u32 {
    0xF000_0000
        | ((opcode & 0x7F) << 18)
        | ((opcode >> 7) & 1)
        | (dim << 3)
        | (dmask << 8)
        | if unorm { 1 << 12 } else { 0 }
}

pub(super) const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8, a16: bool) -> u32 {
    (vaddr as u32)
        | ((vdata as u32) << 8)
        | (((rsrc as u32) >> 2) << 16)
        | if a16 { 1 << 30 } else { 0 }
}

const fn image_load_inst(
    vdata: u8,
    vaddr: u8,
    rsrc: u8,
    dim: u32,
    unorm: bool,
    a16: bool,
) -> [u32; 2] {
    [
        mimg_word0_op(0x000, dim, 0xF, unorm),
        mimg_word1(vdata, vaddr, rsrc, a16),
    ]
}

const fn image_store_inst(
    vdata: u8,
    vaddr: u8,
    rsrc: u8,
    dim: u32,
    unorm: bool,
    a16: bool,
) -> [u32; 2] {
    [
        mimg_word0_op(0x008, dim, 0xF, unorm),
        mimg_word1(vdata, vaddr, rsrc, a16),
    ]
}

/// Minimal SPIR-V interpreter for testing `image_load`, `image_store`,
/// `WorkgroupId`, `LocalInvocationId`, and the EXEC + slot-0 selection guard.
pub(super) mod interp {
    use std::collections::HashMap;

    #[derive(Clone, Debug)]
    pub enum Val {
        Bits(u64, u32),
        Bool(bool),
        Comp(Vec<Val>),
        Ptr(Ptr),
        Image(u32, u32, u32, u32), // (binding, slot, dim, arrayed)
        SampledImage(u32, u32, u32, u32),
    }

    impl Val {
        fn u32(&self) -> u32 {
            match *self {
                Val::Bits(v, 32) => v as u32,
                _ => panic!("expected u32, got {self:?}"),
            }
        }
        fn u64(&self) -> u64 {
            match *self {
                Val::Bits(v, 64) => v,
                _ => panic!("expected u64, got {self:?}"),
            }
        }
        fn f32(&self) -> f32 {
            match *self {
                Val::Bits(v, 32) => f32::from_bits(v as u32),
                _ => panic!("expected f32, got {self:?}"),
            }
        }
        fn bool(&self) -> bool {
            match *self {
                Val::Bool(b) => b,
                _ => panic!("expected bool, got {self:?}"),
            }
        }
    }

    #[derive(Clone, Debug)]
    pub enum Ptr {
        Push(u32, Vec<u32>),
        Input(u32),
        Phys(u64),
        ImageElem(u32, u32, u32, u32), // (binding, slot, dim, arrayed)
        ImageTexel(u32, Vec<u32>),     // (slot, coords)
        Output(u32),                   // location
    }

    #[derive(Clone, Debug)]
    enum Type {
        Void,
        Bool,
        Int(u32),
        Float,
        Vector(u32, u32),
        Struct(Vec<u32>),
        Pointer(u32, u32),              // (storage, pointee)
        Image(u32, u32, u32, u32, u32), // (dim, arrayed, sampled, scalar_ty, format)
        SampledImage(u32),              // image_ty
        RuntimeArray(u32),
        Other,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ImageScalar {
        Float,
        Uint,
        Sint,
    }

    #[derive(Default)]
    pub struct Env {
        pub push: Vec<u32>,
        pub local_id: [u32; 3],
        pub group_id: [u32; 3],
        pub frag_coord: [u32; 4],
        pub memory: HashMap<u64, u32>,
        pub fetch_kinds: Vec<(u32, ImageScalar)>,
        pub resinfo_kinds: Vec<(u32, ImageScalar)>,
        pub sample_kinds: Vec<(u32, ImageScalar)>,
        pub gather_kinds: Vec<(u32, ImageScalar)>,
        pub query_lod_kinds: Vec<(u32, ImageScalar)>,
        pub write_kinds: Vec<(u32, ImageScalar, u32)>,
        /// binding 0: slot -> (width, texels as [f32_bits; 4])
        pub sampled_1d: HashMap<u32, (u32, Vec<[u32; 4]>)>,
        /// binding 0: slot -> (width, layers, texels as [f32_bits; 4])
        pub sampled_1d_array: HashMap<u32, (u32, u32, Vec<[u32; 4]>)>,
        /// binding 0: slot -> (width, height, texels as [f32_bits; 4])
        pub sampled_2d: HashMap<u32, (u32, u32, Vec<[u32; 4]>)>,
        /// binding 0: slot -> (width, height, layers, texels as [f32_bits; 4])
        pub sampled_2d_array: HashMap<u32, (u32, u32, u32, Vec<[u32; 4]>)>,
        /// binding 0: slot -> (width, height, depth, texels as [f32_bits; 4])
        pub sampled_3d: HashMap<u32, (u32, u32, u32, Vec<[u32; 4]>)>,
        /// Recorded binding-2 1D writes: (slot, x, [f32_bits; 4])
        pub writes_1d: Vec<(u32, u32, [u32; 4])>,
        /// Recorded binding-2 1DArray writes: (slot, x, layer, [f32_bits; 4])
        pub writes_1d_array: Vec<(u32, u32, u32, [u32; 4])>,
        /// Recorded binding-2 2D writes: (slot, x, y, [f32_bits; 4])
        pub writes_2d: Vec<(u32, u32, u32, [u32; 4])>,
        /// Recorded binding-2 2DArray writes: (slot, x, y, layer, [f32_bits; 4])
        pub writes_2d_array: Vec<(u32, u32, u32, u32, [u32; 4])>,
        /// Recorded binding-2 3D writes: (slot, x, y, z, [f32_bits; 4])
        pub writes_3d: Vec<(u32, u32, u32, u32, [u32; 4])>,
        /// Optional per-mip sampled data for `OpImageFetch ... Lod` / `OpImageQuerySizeLod`.
        pub sampled_mips: HashMap<(u32, u32), (u32, u32, u32, Vec<[u32; 4]>)>,
        /// Mip counts per slot for `OpImageQueryLevels` (defaults to 1).
        pub mip_levels: HashMap<u32, u32>,
        /// Cube sampled images: slot -> (size, mips, 6*size*size texels).
        pub sampled_cube: HashMap<u32, (u32, u32, Vec<[u32; 4]>)>,
        /// CubeArray sampled images: slot -> (size, cubes, mips, cubes*6*size*size texels).
        pub sampled_cube_array: HashMap<u32, (u32, u32, u32, Vec<[u32; 4]>)>,
        /// Storage image R32ui texels for `image_atomic_*`: (slot, coords) -> u32.
        pub storage_atomic: HashMap<(u32, Vec<u32>), u32>,
        /// Storage image R64ui texels for 64-bit `image_atomic_*`: (slot, coords) -> u64.
        pub storage_atomic64: HashMap<(u32, Vec<u32>), u64>,
        /// QueryLod override per sampler slot -> (clamped, unclamped).
        pub query_lod: HashMap<u32, (f32, f32)>,
        /// Last image operands observed by `OpImageSample*` / `OpImageGather*`.
        pub last_lod: Option<f32>,
        pub last_bias: Option<f32>,
        pub last_min_lod: Option<f32>,
        pub last_offset: Option<Vec<i32>>,
        pub last_grad: Option<(Vec<f32>, Vec<f32>)>,
        pub outputs: HashMap<u32, [u32; 4]>,
    }

    fn cube_face_uv(rx: f32, ry: f32, rz: f32) -> (u32, f32, f32) {
        let (ax, ay, az) = (rx.abs(), ry.abs(), rz.abs());
        let (face, sc, tc, ma) = if az >= ax && az >= ay {
            if rz < 0.0 {
                (5, -rx, -ry, az)
            } else {
                (4, rx, -ry, az)
            }
        } else if ay >= ax {
            if ry < 0.0 {
                (3, rx, -rz, ay)
            } else {
                (2, rx, rz, ay)
            }
        } else if rx < 0.0 {
            (1, rz, -ry, ax)
        } else {
            (0, -rz, -ry, ax)
        };
        let u = 0.5 * (sc / ma + 1.0);
        let v = 0.5 * (tc / ma + 1.0);
        (face, u, v)
    }

    fn extract_coords_u32(val: &Val) -> Vec<u32> {
        match val {
            Val::Bits(v, 32) => vec![*v as u32],
            Val::Comp(c) => c.iter().map(Val::u32).collect(),
            other => panic!("unexpected u32 coord {other:?}"),
        }
    }

    fn extract_coords_i32(val: &Val) -> Vec<i32> {
        match val {
            Val::Bits(v, 32) => vec![*v as u32 as i32],
            Val::Comp(c) => c.iter().map(|v| v.u32() as i32).collect(),
            other => panic!("unexpected i32 coord {other:?}"),
        }
    }

    fn extract_floats(val: &Val) -> Vec<f32> {
        match val {
            Val::Bits(v, 32) => vec![f32::from_bits(*v as u32)],
            Val::Comp(c) => c.iter().map(Val::f32).collect(),
            other => panic!("unexpected float vec {other:?}"),
        }
    }

    fn sample_texel(
        env: &mut Env,
        img_slot: u32,
        dim: u32,
        arrayed: u32,
        coord: &Val,
        lod: Option<f32>,
        off: &[i32],
    ) -> [u32; 4] {
        let ox = off.first().copied().unwrap_or(0);
        let oy = off.get(1).copied().unwrap_or(0);
        let oz = off.get(2).copied().unwrap_or(0);
        match (dim, arrayed) {
            (0, 0) => {
                let u = coord.f32();
                let (w, texels) = &env.sampled_1d[&img_slot];
                let x = ((u * *w as f32).floor() as i32 + ox).clamp(0, (*w - 1) as i32) as u32;
                texels[x as usize]
            }
            (0, 1) => {
                let coords = extract_floats(coord);
                let (w, layers, texels) = &env.sampled_1d_array[&img_slot];
                let x =
                    ((coords[0] * *w as f32).floor() as i32 + ox).clamp(0, (*w - 1) as i32) as u32;
                let slice = coords[1].round_ties_even().clamp(0.0, (*layers - 1) as f32) as u32;
                texels[(slice * w + x) as usize]
            }
            (1, 0) => {
                let coords = extract_floats(coord);
                let mip = lod.map(|l| l.max(0.0).round_ties_even() as u32);
                let (w, h, texels) = if let Some(m) = mip
                    && let Some((mw, mh, _, mtexels)) = env
                        .sampled_mips
                        .get(&(img_slot, m))
                        .filter(|_| m > 0 || !env.sampled_2d.contains_key(&img_slot))
                {
                    (*mw, *mh, mtexels)
                } else {
                    let (w, h, texels) = &env.sampled_2d[&img_slot];
                    (*w, *h, texels)
                };
                let x =
                    ((coords[0] * w as f32).floor() as i32 + ox).clamp(0, (w - 1) as i32) as u32;
                let y =
                    ((coords[1] * h as f32).floor() as i32 + oy).clamp(0, (h - 1) as i32) as u32;
                texels[(y * w + x) as usize]
            }
            (1, 1) => {
                let coords = extract_floats(coord);
                let mip = lod.map(|l| l.max(0.0).round_ties_even() as u32);
                let (w, h, layers, texels) = if let Some(m) = mip
                    && let Some((mw, mh, mlayers, mtexels)) = env
                        .sampled_mips
                        .get(&(img_slot, m))
                        .filter(|_| m > 0 || !env.sampled_2d_array.contains_key(&img_slot))
                {
                    (*mw, *mh, *mlayers, mtexels)
                } else {
                    let (w, h, layers, texels) = &env.sampled_2d_array[&img_slot];
                    (*w, *h, *layers, texels)
                };
                let x =
                    ((coords[0] * w as f32).floor() as i32 + ox).clamp(0, (w - 1) as i32) as u32;
                let y =
                    ((coords[1] * h as f32).floor() as i32 + oy).clamp(0, (h - 1) as i32) as u32;
                let slice = coords[2].round_ties_even().clamp(0.0, (layers - 1) as f32) as u32;
                texels[((slice * h + y) * w + x) as usize]
            }
            (2, 0) => {
                let coords = extract_floats(coord);
                let (w, h, d, texels) = &env.sampled_3d[&img_slot];
                let x =
                    ((coords[0] * *w as f32).floor() as i32 + ox).clamp(0, (*w - 1) as i32) as u32;
                let y =
                    ((coords[1] * *h as f32).floor() as i32 + oy).clamp(0, (*h - 1) as i32) as u32;
                let z =
                    ((coords[2] * *d as f32).floor() as i32 + oz).clamp(0, (*d - 1) as i32) as u32;
                texels[((z * h + y) * w + x) as usize]
            }
            (3, 0) => {
                let coords = extract_floats(coord);
                let (face, u, v) = cube_face_uv(coords[0], coords[1], coords[2]);
                let (size, _, texels) = &env.sampled_cube[&img_slot];
                let x = (u * *size as f32).floor().clamp(0.0, (*size - 1) as f32) as u32;
                let y = (v * *size as f32).floor().clamp(0.0, (*size - 1) as f32) as u32;
                texels[((face * size + y) * size + x) as usize]
            }
            (3, 1) => {
                let coords = extract_floats(coord);
                let (face, u, v) = cube_face_uv(coords[0], coords[1], coords[2]);
                let (size, cubes, _, texels) = &env.sampled_cube_array[&img_slot];
                let cube = coords[3].round_ties_even().clamp(0.0, (*cubes - 1) as f32) as u32;
                let x = (u * *size as f32).floor().clamp(0.0, (*size - 1) as f32) as u32;
                let y = (v * *size as f32).floor().clamp(0.0, (*size - 1) as f32) as u32;
                texels[(((cube * 6 + face) * size + y) * size + x) as usize]
            }
            other => panic!("unexpected image sample shape {other:?}"),
        }
    }

    fn gather_2x2(
        env: &Env,
        img_slot: u32,
        dim: u32,
        arrayed: u32,
        coord: &Val,
        off: &[i32],
    ) -> [[u32; 4]; 4] {
        let ox = off.first().copied().unwrap_or(0);
        let oy = off.get(1).copied().unwrap_or(0);
        match (dim, arrayed) {
            (1, 0) => {
                let coords = extract_floats(coord);
                let (w, h, texels) = &env.sampled_2d[&img_slot];
                let fx = coords[0] * *w as f32 - 0.5;
                let fy = coords[1] * *h as f32 - 0.5;
                let i = fx.floor() as i32 + ox;
                let j = fy.floor() as i32 + oy;
                let at = |x: i32, y: i32| {
                    let cx = x.clamp(0, (*w - 1) as i32) as u32;
                    let cy = y.clamp(0, (*h - 1) as i32) as u32;
                    texels[(cy * w + cx) as usize]
                };
                // SPIR-V OpImageGather order: (i, j+1), (i+1, j+1), (i+1, j), (i, j)
                [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)]
            }
            (1, 1) => {
                let coords = extract_floats(coord);
                let (w, h, layers, texels) = &env.sampled_2d_array[&img_slot];
                let fx = coords[0] * *w as f32 - 0.5;
                let fy = coords[1] * *h as f32 - 0.5;
                let i = fx.floor() as i32 + ox;
                let j = fy.floor() as i32 + oy;
                let slice = coords[2].round_ties_even().clamp(0.0, (*layers - 1) as f32) as u32;
                let at = |x: i32, y: i32| {
                    let cx = x.clamp(0, (*w - 1) as i32) as u32;
                    let cy = y.clamp(0, (*h - 1) as i32) as u32;
                    texels[((slice * h + cy) * w + cx) as usize]
                };
                [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)]
            }
            (3, 0) => {
                let coords = extract_floats(coord);
                let (face, u, v) = cube_face_uv(coords[0], coords[1], coords[2]);
                let (size, _, texels) = &env.sampled_cube[&img_slot];
                let fx = u * *size as f32 - 0.5;
                let fy = v * *size as f32 - 0.5;
                let i = fx.floor() as i32;
                let j = fy.floor() as i32;
                let at = |x: i32, y: i32| {
                    let cx = x.clamp(0, (*size - 1) as i32) as u32;
                    let cy = y.clamp(0, (*size - 1) as i32) as u32;
                    texels[((face * size + cy) * size + cx) as usize]
                };
                [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)]
            }
            (3, 1) => {
                let coords = extract_floats(coord);
                let (face, u, v) = cube_face_uv(coords[0], coords[1], coords[2]);
                let (size, cubes, _, texels) = &env.sampled_cube_array[&img_slot];
                let cube = coords[3].round_ties_even().clamp(0.0, (*cubes - 1) as f32) as u32;
                let fx = u * *size as f32 - 0.5;
                let fy = v * *size as f32 - 0.5;
                let i = fx.floor() as i32;
                let j = fy.floor() as i32;
                let at = |x: i32, y: i32| {
                    let cx = x.clamp(0, (*size - 1) as i32) as u32;
                    let cy = y.clamp(0, (*size - 1) as i32) as u32;
                    texels[(((cube * 6 + face) * size + cy) * size + cx) as usize]
                };
                [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)]
            }
            other => panic!("unexpected OpImageGather shape {other:?}"),
        }
    }

    fn parse_image_operands(
        a: &[u32],
        start: usize,
        regs: &HashMap<u32, Val>,
        env: &mut Env,
    ) -> (Option<f32>, Vec<i32>) {
        let Some(&mask) = a.get(start) else {
            return (None, Vec::new());
        };
        let mut cursor = start + 1;
        let mut lod = None;
        let mut off = Vec::new();
        if mask & 1 != 0 {
            env.last_bias = Some(regs[&a[cursor]].f32());
            cursor += 1;
        }
        if mask & 2 != 0 {
            let v = regs[&a[cursor]].f32();
            lod = Some(v);
            env.last_lod = Some(v);
            cursor += 1;
        }
        if mask & 4 != 0 {
            let dx = extract_floats(&regs[&a[cursor]]);
            let dy = extract_floats(&regs[&a[cursor + 1]]);
            env.last_grad = Some((dx, dy));
            cursor += 2;
        }
        if mask & 8 != 0 {
            off = extract_coords_i32(&regs[&a[cursor]]);
            env.last_offset = Some(off.clone());
            cursor += 1;
        }
        if mask & 16 != 0 {
            off = extract_coords_i32(&regs[&a[cursor]]);
            env.last_offset = Some(off.clone());
            cursor += 1;
        }
        if mask & 128 != 0 {
            env.last_min_lod = Some(regs[&a[cursor]].f32());
        }
        (lod, off)
    }

    pub fn run(words: &[u32], env: &mut Env) {
        assert_eq!(words[0], 0x0723_0203);
        let mut insts = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            insts.push((words[at] & 0xFFFF, words[at + 1..at + count].to_vec()));
            at += count;
        }

        let mut types: HashMap<u32, Type> = HashMap::new();
        let mut int_signed: HashMap<u32, bool> = HashMap::new();
        let mut reg_types: HashMap<u32, u32> = HashMap::new();
        let mut globals: HashMap<u32, Val> = HashMap::new();
        let mut builtins: HashMap<u32, u32> = HashMap::new();
        let mut bindings: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut functions: HashMap<u32, usize> = HashMap::new();
        let mut entry = 0u32;

        for (idx, (op, a)) in insts.iter().enumerate() {
            if matches!(
                *op,
                1 | 41..=44 | 55 | 59 | 60 | 61 | 65 | 80 | 81 | 86 | 169 | 245
            ) && a.len() >= 2
            {
                reg_types.insert(a[1], a[0]);
            }
            match *op {
                15 => entry = a[1],
                19 => _ = types.insert(a[0], Type::Void),
                20 => _ = types.insert(a[0], Type::Bool),
                21 => {
                    types.insert(a[0], Type::Int(a[1]));
                    int_signed.insert(a[0], a.get(2).copied().unwrap_or(0) == 1);
                }
                22 => _ = types.insert(a[0], Type::Float),
                23 => _ = types.insert(a[0], Type::Vector(a[1], a[2])),
                25 => _ = types.insert(a[0], Type::Image(a[2], a[4], a[6], a[1], a[7])),
                27 => _ = types.insert(a[0], Type::SampledImage(a[1])),
                29 => _ = types.insert(a[0], Type::RuntimeArray(a[1])),
                30 => _ = types.insert(a[0], Type::Struct(a[1..].to_vec())),
                32 => _ = types.insert(a[0], Type::Pointer(a[1], a[2])),
                26 | 33 => _ = types.insert(a[0], Type::Other),
                1 => _ = globals.insert(a[1], default_val(&types[&a[0]], &types)),
                41 => _ = globals.insert(a[1], Val::Bool(true)),
                42 => _ = globals.insert(a[1], Val::Bool(false)),
                43 => {
                    let v = match types[&a[0]] {
                        Type::Int(64) => Val::Bits(u64::from(a[2]) | (u64::from(a[3]) << 32), 64),
                        _ => Val::Bits(u64::from(a[2]), 32),
                    };
                    globals.insert(a[1], v);
                }
                44 => {
                    let elems: Vec<Val> = a[2..].iter().map(|id| globals[id].clone()).collect();
                    globals.insert(a[1], Val::Comp(elems));
                }
                71 => match a[1] {
                    11 => _ = builtins.insert(a[0], a[2]),
                    30 => _ = builtins.insert(a[0], a[2]), // Location stored in builtins for Output vars
                    33 => _ = bindings.entry(a[0]).or_default().1 = a[2],
                    34 => _ = bindings.entry(a[0]).or_default().0 = a[2],
                    _ => {}
                },
                59 => {
                    let val = match a[2] {
                        9 => {
                            let Type::Pointer(_, struct_ty) = types[&a[0]] else {
                                panic!("PushConstant var not pointer");
                            };
                            Val::Ptr(Ptr::Push(struct_ty, Vec::new()))
                        }
                        1 => Val::Ptr(Ptr::Input(a[1])),
                        3 => Val::Ptr(Ptr::Output(*builtins.get(&a[1]).unwrap_or(&0))),
                        0 => {
                            let Type::Pointer(_, arr_ty) = types[&a[0]] else {
                                panic!("UniformConstant var not pointer");
                            };
                            let Type::RuntimeArray(elem_ty) = types[&arr_ty] else {
                                panic!("UniformConstant var not runtime array");
                            };
                            let (dim, arrayed) = match types[&elem_ty] {
                                Type::Image(dim, arrayed, _, _, _) => (dim, arrayed),
                                _ => (u32::MAX, u32::MAX),
                            };
                            Val::Ptr(Ptr::ImageElem(bindings[&a[1]].1, u32::MAX, dim, arrayed))
                        }
                        _ => panic!("unsupported storage class {}", a[2]),
                    };
                    globals.insert(a[1], val);
                }
                54 => _ = functions.insert(a[1], idx),
                _ => {}
            }
        }

        exec_fn(
            entry,
            &[],
            &insts,
            &types,
            &int_signed,
            &reg_types,
            &globals,
            &builtins,
            &bindings,
            &functions,
            env,
        );
    }

    fn default_val(ty: &Type, types: &HashMap<u32, Type>) -> Val {
        match ty {
            Type::Bool => Val::Bool(false),
            Type::Int(w) => Val::Bits(0, *w),
            Type::Float => Val::Bits(0, 32),
            Type::Vector(elem, n) => Val::Comp(vec![default_val(&types[elem], types); *n as usize]),
            _ => Val::Bits(0, 32),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_fn(
        fn_id: u32,
        args: &[Val],
        insts: &[(u32, Vec<u32>)],
        types: &HashMap<u32, Type>,
        int_signed: &HashMap<u32, bool>,
        reg_types: &HashMap<u32, u32>,
        globals: &HashMap<u32, Val>,
        builtins: &HashMap<u32, u32>,
        bindings: &HashMap<u32, (u32, u32)>,
        functions: &HashMap<u32, usize>,
        env: &mut Env,
    ) -> Option<Val> {
        let start = functions[&fn_id];
        let mut regs = globals.clone();
        let mut pc = start + 1;
        let mut arg_idx = 0;
        while insts[pc].0 == 55 {
            regs.insert(insts[pc].1[1], args[arg_idx].clone());
            arg_idx += 1;
            pc += 1;
        }
        let mut blocks: HashMap<u32, usize> = HashMap::new();
        let mut scan = pc;
        while insts[scan].0 != 56 {
            if insts[scan].0 == 248 {
                blocks.insert(insts[scan].1[0], scan);
            }
            scan += 1;
        }

        let mut prev_block = 0u32;
        let mut cur_block = insts[pc].1[0];
        pc += 1;

        loop {
            let (op, a) = &insts[pc];
            match *op {
                1 => {
                    regs.insert(a[1], default_val(&types[&a[0]], types));
                }
                12 => {
                    // GLSL.std.450
                    match a[3] {
                        1 | 2 => {
                            let v = regs[&a[4]].f32().round_ties_even();
                            regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                        }
                        4 => {
                            let bits = regs[&a[4]].u32();
                            regs.insert(a[1], Val::Bits(u64::from(bits & 0x7FFF_FFFF), 32));
                        }
                        8 => {
                            let v = regs[&a[4]].f32().floor();
                            regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                        }
                        37 | 79 => {
                            let x = regs[&a[4]].f32();
                            let y = regs[&a[5]].f32();
                            let v = if x.is_nan() {
                                y
                            } else if y.is_nan() {
                                x
                            } else {
                                x.min(y)
                            };
                            regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                        }
                        38 => {
                            // UMin
                            let v = regs[&a[4]].u32().min(regs[&a[5]].u32());
                            regs.insert(a[1], Val::Bits(u64::from(v), 32));
                        }
                        39 => {
                            // SMin
                            let v = (regs[&a[4]].u32() as i32).min(regs[&a[5]].u32() as i32) as u32;
                            regs.insert(a[1], Val::Bits(u64::from(v), 32));
                        }
                        40 | 80 => {
                            let x = regs[&a[4]].f32();
                            let y = regs[&a[5]].f32();
                            let v = if x.is_nan() {
                                y
                            } else if y.is_nan() {
                                x
                            } else {
                                x.max(y)
                            };
                            regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                        }
                        41 => {
                            // UMax
                            let v = regs[&a[4]].u32().max(regs[&a[5]].u32());
                            regs.insert(a[1], Val::Bits(u64::from(v), 32));
                        }
                        42 => {
                            // SMax
                            let v = (regs[&a[4]].u32() as i32).max(regs[&a[5]].u32() as i32) as u32;
                            regs.insert(a[1], Val::Bits(u64::from(v), 32));
                        }
                        50 => {
                            let v = regs[&a[4]]
                                .f32()
                                .mul_add(regs[&a[5]].f32(), regs[&a[6]].f32());
                            regs.insert(a[1], Val::Bits(u64::from(v.to_bits()), 32));
                        }
                        58 => {
                            // PackHalf2x16
                            let Val::Comp(parts) = &regs[&a[4]] else {
                                panic!("PackHalf2x16 operand");
                            };
                            let to_f16 = |f: f32| -> u32 {
                                let b = f.to_bits();
                                let sign = (b >> 16) & 0x8000;
                                let exp = ((b >> 23) & 0xFF) as i32;
                                let mant = b & 0x7F_FFFF;
                                if exp == 255 {
                                    sign | 0x7C00 | if mant != 0 { (mant >> 13).max(1) } else { 0 }
                                } else if exp == 0 {
                                    sign
                                } else {
                                    let he = exp - 112;
                                    if he >= 31 {
                                        sign | 0x7C00
                                    } else if he <= 0 {
                                        sign
                                    } else {
                                        sign | ((he as u32) << 10) | (mant >> 13)
                                    }
                                }
                            };
                            let lo = to_f16(parts[0].f32());
                            let hi = to_f16(parts[1].f32());
                            regs.insert(a[1], Val::Bits(u64::from(lo | (hi << 16)), 32));
                        }
                        62 => {
                            // UnpackHalf2x16
                            let f16_bits = |h: u32| -> u32 {
                                let (s, e, m) = ((h & 0x8000) << 16, (h >> 10) & 0x1F, h & 0x3FF);
                                if e == 0 {
                                    if m == 0 {
                                        s
                                    } else {
                                        let sh = m.leading_zeros() - 21;
                                        s | ((113 - sh) << 23) | ((m << (sh + 13)) & 0x7F_FFFF)
                                    }
                                } else if e == 31 {
                                    s | 0x7F80_0000 | (m << 13)
                                } else {
                                    s | ((e + 112) << 23) | (m << 13)
                                }
                            };
                            let bits = regs[&a[4]].u32();
                            regs.insert(
                                a[1],
                                Val::Comp(vec![
                                    Val::Bits(u64::from(f16_bits(bits & 0xFFFF)), 32),
                                    Val::Bits(u64::from(f16_bits(bits >> 16)), 32),
                                ]),
                            );
                        }
                        other => panic!("unsupported GLSL ext inst {other}"),
                    }
                }
                60 => {
                    // OpImageTexelPointer
                    let Val::Ptr(Ptr::ImageElem(binding, slot, _, _)) = &regs[&a[2]] else {
                        panic!("OpImageTexelPointer non-ImageElem");
                    };
                    let Type::Pointer(_, img_ty) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageTexelPointer non-pointer image elem type");
                    };
                    let Type::Image(_, _, _, scalar_ty, format) = types[&img_ty] else {
                        panic!("OpImageTexelPointer pointee not OpTypeImage");
                    };
                    assert!(
                        (matches!(types[&scalar_ty], Type::Int(32)) && format == 33)
                            || (matches!(types[&scalar_ty], Type::Int(64)) && format == 40),
                        "OpImageTexelPointer must target R32ui or R64ui storage image, got ({:?}, format={format})",
                        types[&scalar_ty]
                    );
                    assert_eq!(*binding, 2);
                    assert_ne!(*slot, 0, "OpImageTexelPointer must never run on slot 0");
                    let coords = extract_coords_u32(&regs[&a[3]]);
                    regs.insert(a[1], Val::Ptr(Ptr::ImageTexel(*slot, coords)));
                }
                57 => {
                    let call_args: Vec<Val> = a[3..].iter().map(|id| regs[id].clone()).collect();
                    let ret = exec_fn(
                        a[2], &call_args, insts, types, int_signed, reg_types, globals, builtins,
                        bindings, functions, env,
                    );
                    if let Some(v) = ret {
                        regs.insert(a[1], v);
                    }
                }
                61 => {
                    // OpLoad
                    let ptr = match &regs[&a[2]] {
                        Val::Ptr(p) => p.clone(),
                        other => panic!("OpLoad non-pointer {other:?}"),
                    };
                    let val = match ptr {
                        Ptr::Push(struct_ty, path) => {
                            let Type::Struct(ref members) = types[&struct_ty] else {
                                panic!("PushConstant pointee not struct");
                            };
                            let mut off = 0usize;
                            for &m in &members[..path[0] as usize] {
                                off += match types[&m] {
                                    Type::Vector(_, n) => n as usize,
                                    _ => 1,
                                };
                            }
                            if path.len() == 2 {
                                off += path[1] as usize;
                            }
                            match types[&a[0]] {
                                Type::Vector(_, n) => Val::Comp(
                                    (0..n as usize)
                                        .map(|j| Val::Bits(u64::from(env.push[off + j]), 32))
                                        .collect(),
                                ),
                                _ => Val::Bits(u64::from(env.push[off]), 32),
                            }
                        }
                        Ptr::Input(var) => {
                            if builtins[&var] == 23 {
                                Val::Bool(false)
                            } else {
                                let arr: &[u32] = match builtins[&var] {
                                    15 => &env.frag_coord,
                                    26 => &env.group_id,
                                    27 => &env.local_id,
                                    b => panic!("unsupported builtin {b}"),
                                };
                                Val::Comp(
                                    arr.iter().map(|&c| Val::Bits(u64::from(c), 32)).collect(),
                                )
                            }
                        }
                        Ptr::Phys(addr) => match types[&a[0]] {
                            Type::Vector(_, n) => Val::Comp(
                                (0..n as usize)
                                    .map(|j| {
                                        Val::Bits(
                                            u64::from(
                                                *env.memory
                                                    .get(&(addr + 4 * j as u64))
                                                    .unwrap_or(&0),
                                            ),
                                            32,
                                        )
                                    })
                                    .collect(),
                            ),
                            _ => Val::Bits(u64::from(*env.memory.get(&addr).unwrap_or(&0)), 32),
                        },
                        Ptr::ImageElem(binding, slot, dim, arrayed) => {
                            if binding != 1 {
                                assert_ne!(
                                    slot, 0,
                                    "binding {binding} slot 0 must never be loaded!"
                                );
                            }
                            Val::Image(binding, slot, dim, arrayed)
                        }
                        Ptr::ImageTexel(_, _) => panic!("OpLoad on ImageTexel"),
                        Ptr::Output(_) => panic!("OpLoad on Output"),
                    };
                    regs.insert(a[1], val);
                }
                62 => {
                    // OpStore
                    match &regs[&a[0]] {
                        Val::Ptr(Ptr::Phys(addr)) => {
                            env.memory.insert(*addr, regs[&a[1]].u32());
                        }
                        Val::Ptr(Ptr::Output(loc)) => {
                            let Val::Comp(ref vec) = regs[&a[1]] else {
                                panic!("OpStore Output non-vec");
                            };
                            env.outputs.insert(
                                *loc,
                                [vec[0].u32(), vec[1].u32(), vec[2].u32(), vec[3].u32()],
                            );
                        }
                        other => panic!("OpStore unsupported ptr {other:?}"),
                    }
                }
                65 => {
                    // OpAccessChain
                    let base = match &regs[&a[2]] {
                        Val::Ptr(p) => p.clone(),
                        other => panic!("OpAccessChain non-ptr {other:?}"),
                    };
                    let idx = regs[&a[3]].u32();
                    let ptr = match base {
                        Ptr::Push(struct_ty, mut path) => {
                            path.push(idx);
                            Ptr::Push(struct_ty, path)
                        }
                        Ptr::ImageElem(binding, _, dim, arrayed) => {
                            // RFC 0013 VH1 writes slot 0 of the sampler array (the
                            // point/clamp sampler a zero S# names); the image arrays'
                            // slot 0 is still never indexed.
                            if binding != 1 {
                                assert_ne!(
                                    idx, 0,
                                    "binding {binding} slot 0 must never be indexed!"
                                );
                            }
                            Ptr::ImageElem(binding, idx, dim, arrayed)
                        }
                        _ => panic!("unsupported OpAccessChain base {base:?}"),
                    };
                    regs.insert(a[1], Val::Ptr(ptr));
                }
                80 => {
                    let comps: Vec<Val> = a[2..].iter().map(|id| regs[id].clone()).collect();
                    regs.insert(a[1], Val::Comp(comps));
                }
                81 => {
                    let Val::Comp(ref comps) = regs[&a[2]] else {
                        panic!("OpCompositeExtract non-comp");
                    };
                    regs.insert(a[1], comps[a[3] as usize].clone());
                }
                83 => _ = regs.insert(a[1], regs[&a[2]].clone()),
                86 => {
                    // OpSampledImage
                    let Val::Image(0, img_slot, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpSampledImage non-image");
                    };
                    let Val::Image(1, samp_slot, _, _) = regs[&a[3]] else {
                        panic!("OpSampledImage non-sampler");
                    };
                    regs.insert(a[1], Val::SampledImage(img_slot, samp_slot, dim, arrayed));
                }
                87 | 88 => {
                    // OpImageSampleImplicitLod / OpImageSampleExplicitLod
                    let (lod, off) = parse_image_operands(a, 4, &regs, env);
                    let Val::SampledImage(img_slot, _, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpImageSample* non-sampled-image");
                    };
                    let Type::SampledImage(img_ty) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageSample* operand 2 not OpTypeSampledImage");
                    };
                    let Type::Image(_, _, _, scalar_ty, _) = types[&img_ty] else {
                        panic!("OpImageSample* image type not OpTypeImage");
                    };
                    let Type::Vector(res_elem_ty, 4) = types[&a[0]] else {
                        panic!("OpImageSample* result not vec4");
                    };
                    assert_eq!(
                        res_elem_ty, scalar_ty,
                        "OpImageSample* result numeric type must match OpTypeImage Sampled Type"
                    );
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageSample* sampled type {other:?}"),
                    };
                    env.sample_kinds.push((img_slot, kind));
                    let t = sample_texel(env, img_slot, dim, arrayed, &regs[&a[3]], lod, &off);
                    regs.insert(
                        a[1],
                        Val::Comp(t.iter().map(|&b| Val::Bits(u64::from(b), 32)).collect()),
                    );
                }
                89 | 90 => {
                    // OpImageSampleDrefImplicitLod / OpImageSampleDrefExplicitLod
                    let (lod, off) = parse_image_operands(a, 5, &regs, env);
                    let Val::SampledImage(img_slot, _, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpImageSampleDref* non-sampled-image");
                    };
                    let Type::SampledImage(img_ty) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageSampleDref* operand 2 not OpTypeSampledImage");
                    };
                    let Type::Image(_, _, _, scalar_ty, _) = types[&img_ty] else {
                        panic!("OpImageSampleDref* image type not OpTypeImage");
                    };
                    assert!(
                        matches!(types[&scalar_ty], Type::Float),
                        "OpImageSampleDref* must target %float OpTypeImage"
                    );
                    let dref = regs[&a[4]].f32();
                    let t = sample_texel(env, img_slot, dim, arrayed, &regs[&a[3]], lod, &off);
                    let r = f32::from_bits(t[0]);
                    let res = if dref < r { 1.0f32 } else { 0.0f32 };
                    regs.insert(a[1], Val::Bits(u64::from(res.to_bits()), 32));
                }
                95 => {
                    // OpImageFetch
                    let Val::Image(binding, slot, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpImageFetch non-image");
                    };
                    assert_eq!(binding, 0);
                    let Type::Image(_, _, _, scalar_ty, _) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageFetch operand 2 not OpTypeImage");
                    };
                    let Type::Vector(res_elem_ty, 4) = types[&a[0]] else {
                        panic!("OpImageFetch result not vec4");
                    };
                    assert_eq!(
                        res_elem_ty, scalar_ty,
                        "OpImageFetch result numeric type must match OpTypeImage Sampled Type"
                    );
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageFetch sampled type {other:?}"),
                    };
                    env.fetch_kinds.push((slot, kind));
                    let mip = if a.get(4) == Some(&2) {
                        regs[&a[5]].u32()
                    } else {
                        0
                    };
                    let t = if mip > 0 || env.sampled_mips.contains_key(&(slot, mip)) {
                        let (w, h, d, ref texels) = env.sampled_mips[&(slot, mip)];
                        let coords = extract_coords_u32(&regs[&a[3]]);
                        match (dim, arrayed) {
                            (0, 0) => texels[coords[0] as usize],
                            (0, 1) | (1, 0) => texels[(coords[1] * w + coords[0]) as usize],
                            (1, 1) | (2, 0) => {
                                let _ = d;
                                texels[((coords[2] * h + coords[1]) * w + coords[0]) as usize]
                            }
                            other => panic!("unexpected mip fetch shape {other:?}"),
                        }
                    } else {
                        match (dim, arrayed) {
                            (0, 0) => {
                                let x = regs[&a[3]].u32();
                                let (w, texels) = &env.sampled_1d[&slot];
                                assert!(x < *w, "OpImageFetch 1D out of bounds {x} >= {w}");
                                texels[x as usize]
                            }
                            (0, 1) => {
                                let Val::Comp(ref coords) = regs[&a[3]] else {
                                    panic!("OpImageFetch 1DArray non-vec coord");
                                };
                                let (x, slice) = (coords[0].u32(), coords[1].u32());
                                let (w, layers, texels) = &env.sampled_1d_array[&slot];
                                assert!(
                                    x < *w && slice < *layers,
                                    "OpImageFetch 1DArray out of bounds ({x}, {slice}) >= ({w}, {layers})"
                                );
                                texels[(slice * w + x) as usize]
                            }
                            (1, 0) => {
                                let Val::Comp(ref coords) = regs[&a[3]] else {
                                    panic!("OpImageFetch 2D non-vec coord");
                                };
                                let (x, y) = (coords[0].u32(), coords[1].u32());
                                let (w, h, texels) = &env.sampled_2d[&slot];
                                assert!(
                                    x < *w && y < *h,
                                    "OpImageFetch out of bounds ({x}, {y}) >= ({w}, {h})"
                                );
                                texels[(y * w + x) as usize]
                            }
                            (1, 1) => {
                                let Val::Comp(ref coords) = regs[&a[3]] else {
                                    panic!("OpImageFetch 2DArray non-vec coord");
                                };
                                let (x, y, slice) =
                                    (coords[0].u32(), coords[1].u32(), coords[2].u32());
                                let (w, h, layers, texels) = &env.sampled_2d_array[&slot];
                                assert!(
                                    x < *w && y < *h && slice < *layers,
                                    "OpImageFetch 2DArray out of bounds ({x}, {y}, {slice}) >= ({w}, {h}, {layers})"
                                );
                                texels[((slice * h + y) * w + x) as usize]
                            }
                            (2, 0) => {
                                let Val::Comp(ref coords) = regs[&a[3]] else {
                                    panic!("OpImageFetch 3D non-vec coord");
                                };
                                let (x, y, z) = (coords[0].u32(), coords[1].u32(), coords[2].u32());
                                let (w, h, d, texels) = &env.sampled_3d[&slot];
                                assert!(
                                    x < *w && y < *h && z < *d,
                                    "OpImageFetch 3D out of bounds ({x}, {y}, {z}) >= ({w}, {h}, {d})"
                                );
                                texels[((z * h + y) * w + x) as usize]
                            }
                            other => panic!("unexpected OpImageFetch shape {other:?}"),
                        }
                    };
                    regs.insert(
                        a[1],
                        Val::Comp(t.iter().map(|&b| Val::Bits(u64::from(b), 32)).collect()),
                    );
                }
                96 => {
                    // OpImageGather
                    let (_, off) = parse_image_operands(a, 5, &regs, env);
                    let Val::SampledImage(img_slot, _, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpImageGather non-sampled-image");
                    };
                    let Type::SampledImage(img_ty) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageGather operand 2 not OpTypeSampledImage");
                    };
                    let Type::Image(_, _, _, scalar_ty, _) = types[&img_ty] else {
                        panic!("OpImageGather image type not OpTypeImage");
                    };
                    let Type::Vector(res_elem_ty, 4) = types[&a[0]] else {
                        panic!("OpImageGather result not vec4");
                    };
                    assert_eq!(
                        res_elem_ty, scalar_ty,
                        "OpImageGather result numeric type must match OpTypeImage Sampled Type"
                    );
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageGather sampled type {other:?}"),
                    };
                    env.gather_kinds.push((img_slot, kind));
                    let comp = regs[&a[4]].u32() as usize;
                    let quad = gather_2x2(env, img_slot, dim, arrayed, &regs[&a[3]], &off);
                    regs.insert(
                        a[1],
                        Val::Comp(
                            quad.iter()
                                .map(|tx| Val::Bits(u64::from(tx[comp]), 32))
                                .collect(),
                        ),
                    );
                }
                97 => {
                    // OpImageDrefGather
                    let (_, off) = parse_image_operands(a, 5, &regs, env);
                    let Val::SampledImage(img_slot, _, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpImageDrefGather non-sampled-image");
                    };
                    let Type::SampledImage(img_ty) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageDrefGather operand 2 not OpTypeSampledImage");
                    };
                    let Type::Image(_, _, _, scalar_ty, _) = types[&img_ty] else {
                        panic!("OpImageDrefGather image type not OpTypeImage");
                    };
                    assert!(
                        matches!(types[&scalar_ty], Type::Float),
                        "OpImageDrefGather must target %float OpTypeImage"
                    );
                    let dref = regs[&a[4]].f32();
                    let quad = gather_2x2(env, img_slot, dim, arrayed, &regs[&a[3]], &off);
                    regs.insert(
                        a[1],
                        Val::Comp(
                            quad.iter()
                                .map(|tx| {
                                    let r = f32::from_bits(tx[0]);
                                    let v = if dref < r { 1.0f32 } else { 0.0f32 };
                                    Val::Bits(u64::from(v.to_bits()), 32)
                                })
                                .collect(),
                        ),
                    );
                }
                103 => {
                    // OpImageQuerySizeLod
                    let Val::Image(binding, slot, dim, arrayed) = regs[&a[2]] else {
                        panic!("OpImageQuerySizeLod non-image");
                    };
                    assert_eq!(binding, 0);
                    let Type::Image(_, _, _, scalar_ty, _) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageQuerySizeLod operand 2 not OpTypeImage");
                    };
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageQuerySizeLod sampled type {other:?}"),
                    };
                    env.resinfo_kinds.push((slot, kind));
                    let mip = regs[&a[3]].u32();
                    let out = if let Some(&(w, h, d, _)) = env.sampled_mips.get(&(slot, mip)) {
                        match (dim, arrayed) {
                            (0, 0) => Val::Bits(u64::from(w), 32),
                            (0, 1) | (1, 0) | (3, 0) => Val::Comp(vec![
                                Val::Bits(u64::from(w), 32),
                                Val::Bits(u64::from(h), 32),
                            ]),
                            _ => Val::Comp(vec![
                                Val::Bits(u64::from(w), 32),
                                Val::Bits(u64::from(h), 32),
                                Val::Bits(u64::from(d), 32),
                            ]),
                        }
                    } else {
                        let base_ext = match (dim, arrayed) {
                            (0, 0) => (env.sampled_1d[&slot].0, 1, 1),
                            (0, 1) => {
                                let (w, l, _) = env.sampled_1d_array[&slot];
                                (w, l, 1)
                            }
                            (1, 0) => {
                                let (w, h, _) = env.sampled_2d[&slot];
                                (w, h, 1)
                            }
                            (1, 1) => {
                                let (w, h, l, _) = env.sampled_2d_array[&slot];
                                (w, h, l)
                            }
                            (2, 0) => {
                                let (w, h, d, _) = env.sampled_3d[&slot];
                                (w, h, d)
                            }
                            (3, 0) => {
                                let s = env.sampled_cube[&slot].0;
                                (s, s, 1)
                            }
                            (3, 1) => {
                                let (s, cubes, _, _) = env.sampled_cube_array[&slot];
                                (s, s, cubes)
                            }
                            other => panic!("unexpected OpImageQuerySizeLod {other:?}"),
                        };
                        let mw = (base_ext.0 >> mip).max(1);
                        let mh = if arrayed == 1 && dim == 0 {
                            base_ext.1
                        } else {
                            (base_ext.1 >> mip).max(1)
                        };
                        let md = if arrayed == 1 {
                            base_ext.2
                        } else {
                            (base_ext.2 >> mip).max(1)
                        };
                        match (dim, arrayed) {
                            (0, 0) => Val::Bits(u64::from(mw), 32),
                            (0, 1) | (1, 0) | (3, 0) => Val::Comp(vec![
                                Val::Bits(u64::from(mw), 32),
                                Val::Bits(u64::from(mh), 32),
                            ]),
                            _ => Val::Comp(vec![
                                Val::Bits(u64::from(mw), 32),
                                Val::Bits(u64::from(mh), 32),
                                Val::Bits(u64::from(md), 32),
                            ]),
                        }
                    };
                    regs.insert(a[1], out);
                }
                105 => {
                    // OpImageQueryLod
                    let Val::SampledImage(img_slot, samp_slot, _, _) = regs[&a[2]] else {
                        panic!("OpImageQueryLod non-sampled-image");
                    };
                    let Type::SampledImage(img_ty) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageQueryLod operand 2 not OpTypeSampledImage");
                    };
                    let Type::Image(_, _, _, scalar_ty, _) = types[&img_ty] else {
                        panic!("OpImageQueryLod image type not OpTypeImage");
                    };
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageQueryLod sampled type {other:?}"),
                    };
                    env.query_lod_kinds.push((img_slot, kind));
                    let (clamped, unclamped) =
                        env.query_lod.get(&samp_slot).copied().unwrap_or((1.0, 1.5));
                    regs.insert(
                        a[1],
                        Val::Comp(vec![
                            Val::Bits(u64::from(clamped.to_bits()), 32),
                            Val::Bits(u64::from(unclamped.to_bits()), 32),
                        ]),
                    );
                }
                106 => {
                    // OpImageQueryLevels
                    let Val::Image(binding, slot, _, _) = regs[&a[2]] else {
                        panic!("OpImageQueryLevels non-image");
                    };
                    assert_eq!(binding, 0);
                    let Type::Image(_, _, _, scalar_ty, _) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageQueryLevels operand 2 not OpTypeImage");
                    };
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageQueryLevels sampled type {other:?}"),
                    };
                    env.resinfo_kinds.push((slot, kind));
                    let levels = env.mip_levels.get(&slot).copied().unwrap_or(1);
                    regs.insert(a[1], Val::Bits(u64::from(levels), 32));
                }
                99 => {
                    // OpImageWrite
                    let Val::Image(binding, slot, dim, arrayed) = regs[&a[0]] else {
                        panic!("OpImageWrite non-image");
                    };
                    let Type::Image(_, _, _, scalar_ty, format) = types[&reg_types[&a[0]]] else {
                        panic!("OpImageWrite operand 0 not OpTypeImage");
                    };
                    let Type::Vector(texel_elem_ty, 4) = types[&reg_types[&a[2]]] else {
                        panic!("OpImageWrite texel not vec4");
                    };
                    assert_eq!(
                        texel_elem_ty, scalar_ty,
                        "OpImageWrite texel numeric type must match OpTypeImage Sampled Type"
                    );
                    assert!(
                        matches!(
                            (&types[&scalar_ty], format),
                            (Type::Float, 0) | (Type::Int(32), 0) | (Type::Int(32), 33)
                        ),
                        "OpImageWrite expects Float/Unknown, Int32/Unknown, or Int32/R32ui, got ({:?}, format={format})",
                        types[&scalar_ty]
                    );
                    let kind = match &types[&scalar_ty] {
                        Type::Float => ImageScalar::Float,
                        Type::Int(32) if int_signed[&scalar_ty] => ImageScalar::Sint,
                        Type::Int(32) => ImageScalar::Uint,
                        other => panic!("unexpected OpImageWrite sampled type {other:?}"),
                    };
                    env.write_kinds.push((slot, kind, format));
                    assert_eq!(binding, 2);
                    assert_ne!(slot, 0, "OpImageWrite must never execute on slot 0!");
                    let Val::Comp(ref texel) = regs[&a[2]] else {
                        panic!("OpImageWrite non-vec texel");
                    };
                    let data = [
                        texel[0].u32(),
                        texel[1].u32(),
                        texel[2].u32(),
                        texel[3].u32(),
                    ];
                    match (dim, arrayed) {
                        (0, 0) => env.writes_1d.push((slot, regs[&a[1]].u32(), data)),
                        (0, 1) => {
                            let Val::Comp(ref coords) = regs[&a[1]] else {
                                panic!("OpImageWrite 1DArray non-vec coord");
                            };
                            env.writes_1d_array.push((
                                slot,
                                coords[0].u32(),
                                coords[1].u32(),
                                data,
                            ));
                        }
                        (1, 0) => {
                            let Val::Comp(ref coords) = regs[&a[1]] else {
                                panic!("OpImageWrite 2D non-vec coord");
                            };
                            env.writes_2d
                                .push((slot, coords[0].u32(), coords[1].u32(), data));
                        }
                        (1, 1) => {
                            let Val::Comp(ref coords) = regs[&a[1]] else {
                                panic!("OpImageWrite 2DArray non-vec coord");
                            };
                            env.writes_2d_array.push((
                                slot,
                                coords[0].u32(),
                                coords[1].u32(),
                                coords[2].u32(),
                                data,
                            ));
                        }
                        (2, 0) => {
                            let Val::Comp(ref coords) = regs[&a[1]] else {
                                panic!("OpImageWrite 3D non-vec coord");
                            };
                            env.writes_3d.push((
                                slot,
                                coords[0].u32(),
                                coords[1].u32(),
                                coords[2].u32(),
                                data,
                            ));
                        }
                        other => panic!("unexpected OpImageWrite shape {other:?}"),
                    }
                }
                109 => {
                    // OpConvertFToU (scalar or vector)
                    let val = match &regs[&a[2]] {
                        Val::Comp(parts) => Val::Comp(
                            parts
                                .iter()
                                .map(|p| Val::Bits(u64::from(p.f32() as u32), 32))
                                .collect(),
                        ),
                        v => Val::Bits(u64::from(v.f32() as u32), 32),
                    };
                    regs.insert(a[1], val);
                }
                111 => {
                    // OpConvertSToF (scalar or vector)
                    let val = match &regs[&a[2]] {
                        Val::Comp(parts) => Val::Comp(
                            parts
                                .iter()
                                .map(|p| {
                                    Val::Bits(u64::from(((p.u32() as i32) as f32).to_bits()), 32)
                                })
                                .collect(),
                        ),
                        v => Val::Bits(u64::from(((v.u32() as i32) as f32).to_bits()), 32),
                    };
                    regs.insert(a[1], val);
                }
                112 => {
                    // OpConvertUToF (scalar or vector)
                    let val = match &regs[&a[2]] {
                        Val::Comp(parts) => Val::Comp(
                            parts
                                .iter()
                                .map(|p| Val::Bits(u64::from((p.u32() as f32).to_bits()), 32))
                                .collect(),
                        ),
                        v => Val::Bits(u64::from((v.u32() as f32).to_bits()), 32),
                    };
                    regs.insert(a[1], val);
                }
                113 => {
                    // OpUConvert
                    let v = match &regs[&a[2]] {
                        Val::Bits(bits, _) => *bits,
                        _ => panic!("OpUConvert non-int"),
                    };
                    let width = match types[&a[0]] {
                        Type::Int(w) => w,
                        _ => panic!("OpUConvert dst not int"),
                    };
                    let masked = if width == 32 { v & 0xFFFF_FFFF } else { v };
                    regs.insert(a[1], Val::Bits(masked, width));
                }
                120 => {
                    // OpConvertUToPtr
                    regs.insert(a[1], Val::Ptr(Ptr::Phys(regs[&a[2]].u64())));
                }
                124 => {
                    // OpBitcast
                    match &regs[&a[2]] {
                        Val::Bits(bits, _) => {
                            let width = match types[&a[0]] {
                                Type::Int(w) => w,
                                _ => 32,
                            };
                            regs.insert(a[1], Val::Bits(*bits, width));
                        }
                        Val::Comp(parts) => {
                            regs.insert(a[1], Val::Comp(parts.clone()));
                        }
                        other => panic!("OpBitcast {other:?}"),
                    }
                }
                127 => {
                    let f = -regs[&a[2]].f32();
                    regs.insert(a[1], Val::Bits(u64::from(f.to_bits()), 32));
                }
                128 => {
                    // OpIAdd
                    match types[&a[0]] {
                        Type::Int(64) => {
                            let sum = regs[&a[2]].u64().wrapping_add(regs[&a[3]].u64());
                            regs.insert(a[1], Val::Bits(sum, 64));
                        }
                        _ => {
                            let sum = regs[&a[2]].u32().wrapping_add(regs[&a[3]].u32());
                            regs.insert(a[1], Val::Bits(u64::from(sum), 32));
                        }
                    }
                }
                130 => match types[&a[0]] {
                    Type::Int(64) => {
                        let diff = regs[&a[2]].u64().wrapping_sub(regs[&a[3]].u64());
                        regs.insert(a[1], Val::Bits(diff, 64));
                    }
                    _ => {
                        let diff = regs[&a[2]].u32().wrapping_sub(regs[&a[3]].u32());
                        regs.insert(a[1], Val::Bits(u64::from(diff), 32));
                    }
                },
                129 => {
                    let sum = regs[&a[2]].f32() + regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bits(u64::from(sum.to_bits()), 32));
                }
                132 => match types[&a[0]] {
                    Type::Int(64) => {
                        let prod = regs[&a[2]].u64().wrapping_mul(regs[&a[3]].u64());
                        regs.insert(a[1], Val::Bits(prod, 64));
                    }
                    _ => {
                        let prod = regs[&a[2]].u32().wrapping_mul(regs[&a[3]].u32());
                        regs.insert(a[1], Val::Bits(u64::from(prod), 32));
                    }
                },
                133 => {
                    let prod = regs[&a[2]].f32() * regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bits(u64::from(prod.to_bits()), 32));
                }
                131 => {
                    let diff = regs[&a[2]].f32() - regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bits(u64::from(diff.to_bits()), 32));
                }
                136 => {
                    let val = match (&regs[&a[2]], &regs[&a[3]]) {
                        (Val::Comp(ls), Val::Comp(rs)) => Val::Comp(
                            ls.iter()
                                .zip(rs.iter())
                                .map(|(l, r)| {
                                    Val::Bits(u64::from((l.f32() / r.f32()).to_bits()), 32)
                                })
                                .collect(),
                        ),
                        (l, r) => Val::Bits(u64::from((l.f32() / r.f32()).to_bits()), 32),
                    };
                    regs.insert(a[1], val);
                }
                166 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() || regs[&a[3]].bool())),
                167 => _ = regs.insert(a[1], Val::Bool(regs[&a[2]].bool() && regs[&a[3]].bool())),
                168 => _ = regs.insert(a[1], Val::Bool(!regs[&a[2]].bool())),
                169 => {
                    let cond = regs[&a[2]].bool();
                    let val = if cond { &regs[&a[3]] } else { &regs[&a[4]] };
                    regs.insert(a[1], val.clone());
                }
                170 | 171 | 172 | 174 | 176 | 178 => {
                    let (lhs, rhs) = match (&regs[&a[2]], &regs[&a[3]]) {
                        (Val::Bits(l, 64), Val::Bits(r, 64)) => (*l, *r),
                        (Val::Bits(l, 32), Val::Bits(r, 32)) => (*l, *r),
                        other => panic!("int compare operands {other:?}"),
                    };
                    let res = match *op {
                        170 => lhs == rhs,
                        171 => lhs != rhs,
                        172 => lhs > rhs,
                        174 => lhs >= rhs,
                        176 => lhs < rhs,
                        178 => lhs <= rhs,
                        _ => unreachable!(),
                    };
                    regs.insert(a[1], Val::Bool(res));
                }
                180 => {
                    let res = regs[&a[2]].f32() == regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bool(res));
                }
                184 => {
                    let res = regs[&a[2]].f32() < regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bool(res));
                }
                186 => {
                    let res = regs[&a[2]].f32() > regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bool(res));
                }
                188 => {
                    let res = regs[&a[2]].f32() <= regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bool(res));
                }
                190 => {
                    let res = regs[&a[2]].f32() >= regs[&a[3]].f32();
                    regs.insert(a[1], Val::Bool(res));
                }
                194 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64().wrapping_shr(regs[&a[3]].u32() & 63);
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32().wrapping_shr(regs[&a[3]].u32() & 31);
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                195 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = (regs[&a[2]].u64() as i64).wrapping_shr(regs[&a[3]].u32() & 63)
                            as u64;
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v =
                            (regs[&a[2]].u32() as i32).wrapping_shr(regs[&a[3]].u32() & 31) as u32;
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                196 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64().wrapping_shl(regs[&a[3]].u32() & 63);
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32().wrapping_shl(regs[&a[3]].u32() & 31);
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                197 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() | regs[&a[3]].u64();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() | regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                198 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() ^ regs[&a[3]].u64();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() ^ regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                199 => match types[&a[0]] {
                    Type::Int(64) => {
                        let v = regs[&a[2]].u64() & regs[&a[3]].u64();
                        regs.insert(a[1], Val::Bits(v, 64));
                    }
                    _ => {
                        let v = regs[&a[2]].u32() & regs[&a[3]].u32();
                        regs.insert(a[1], Val::Bits(u64::from(v), 32));
                    }
                },
                200 => match types[&a[0]] {
                    Type::Int(64) => {
                        regs.insert(a[1], Val::Bits(!regs[&a[2]].u64(), 64));
                    }
                    _ => {
                        regs.insert(a[1], Val::Bits(u64::from(!regs[&a[2]].u32()), 32));
                    }
                },
                227 => {
                    let Val::Ptr(Ptr::ImageTexel(slot, ref coords)) = regs[&a[2]] else {
                        panic!("atomic load on non-ImageTexel");
                    };
                    let key = (slot, coords.clone());
                    match types[&a[0]] {
                        Type::Int(64) => {
                            let old = env.storage_atomic64.get(&key).copied().unwrap_or(0);
                            regs.insert(a[1], Val::Bits(old, 64));
                        }
                        _ => {
                            let old = env.storage_atomic.get(&key).copied().unwrap_or(0);
                            regs.insert(a[1], Val::Bits(u64::from(old), 32));
                        }
                    }
                }
                229 | 230 | 234..=242 => {
                    let Val::Ptr(Ptr::ImageTexel(slot, ref coords)) = regs[&a[2]] else {
                        panic!("atomic on non-ImageTexel");
                    };
                    let key = (slot, coords.clone());
                    match types[&a[0]] {
                        Type::Int(64) => {
                            let old = env.storage_atomic64.get(&key).copied().unwrap_or(0);
                            let new = match *op {
                                229 => regs[&a[5]].u64(),
                                230 => {
                                    let val = regs[&a[6]].u64();
                                    let cmp = regs[&a[7]].u64();
                                    if old == cmp { val } else { old }
                                }
                                234 => old.wrapping_add(regs[&a[5]].u64()),
                                235 => old.wrapping_sub(regs[&a[5]].u64()),
                                236 => ((old as i64).min(regs[&a[5]].u64() as i64)) as u64,
                                237 => old.min(regs[&a[5]].u64()),
                                238 => ((old as i64).max(regs[&a[5]].u64() as i64)) as u64,
                                239 => old.max(regs[&a[5]].u64()),
                                240 => old & regs[&a[5]].u64(),
                                241 => old | regs[&a[5]].u64(),
                                242 => old ^ regs[&a[5]].u64(),
                                _ => unreachable!(),
                            };
                            env.storage_atomic64.insert(key, new);
                            regs.insert(a[1], Val::Bits(old, 64));
                        }
                        _ => {
                            let old = env.storage_atomic.get(&key).copied().unwrap_or(0);
                            let new = match *op {
                                229 => regs[&a[5]].u32(),
                                230 => {
                                    let val = regs[&a[6]].u32();
                                    let cmp = regs[&a[7]].u32();
                                    if old == cmp { val } else { old }
                                }
                                234 => old.wrapping_add(regs[&a[5]].u32()),
                                235 => old.wrapping_sub(regs[&a[5]].u32()),
                                236 => ((old as i32).min(regs[&a[5]].u32() as i32)) as u32,
                                237 => old.min(regs[&a[5]].u32()),
                                238 => ((old as i32).max(regs[&a[5]].u32() as i32)) as u32,
                                239 => old.max(regs[&a[5]].u32()),
                                240 => old & regs[&a[5]].u32(),
                                241 => old | regs[&a[5]].u32(),
                                242 => old ^ regs[&a[5]].u32(),
                                _ => unreachable!(),
                            };
                            env.storage_atomic.insert(key, new);
                            regs.insert(a[1], Val::Bits(u64::from(old), 32));
                        }
                    }
                }
                245 => {
                    // OpPhi
                    let mut chosen = None;
                    for pair in a[2..].chunks_exact(2) {
                        if pair[1] == prev_block {
                            chosen = Some(regs[&pair[0]].clone());
                            break;
                        }
                    }
                    regs.insert(a[1], chosen.expect("phi predecessor"));
                }
                246 | 247 => {} // OpLoopMerge / OpSelectionMerge
                249 => {
                    prev_block = cur_block;
                    cur_block = a[0];
                    pc = blocks[&cur_block] + 1;
                    continue;
                }
                250 => {
                    let target = if regs[&a[0]].bool() { a[1] } else { a[2] };
                    prev_block = cur_block;
                    cur_block = target;
                    pc = blocks[&cur_block] + 1;
                    continue;
                }
                253 => return None,
                254 => return Some(regs[&a[0]].clone()),
                366 => _ = regs.insert(a[1], regs[&a[3]].clone()),
                other => panic!("unsupported SPIR-V opcode {other}"),
            }
            pc += 1;
        }
    }
}

#[test]
fn image_store_2d_and_3d_declare_only_used_dims_and_execute() {
    // 2D-only store (unorm=false and unorm=true), writing v[2:5] to (v0, v1).
    for (name, unorm) in [
        ("image_store_2d_norm", false),
        ("image_store_2d_unorm", true),
    ] {
        let mut words = vec![
            0x7E00_0282, // v_mov_b32 v0, 2
            0x7E02_0281, // v_mov_b32 v1, 1
            0x7E04_02F2, // v_mov_b32 v2, 1.0
            0x7E06_02F0, // v_mov_b32 v3, 0.5
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E0A_02F2, // v_mov_b32 v5, 1.0
        ];
        words.extend(image_store_inst(2, 0, 0, 1, unorm, false));
        words.push(0xBF81_0000);

        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
        dump_module(name, &module.words);

        let reflection = module.texture.expect("storage reflection");
        assert_eq!(reflection, TextureReflection::storage_only());
        assert!(!reflection.uses_images);
        assert!(!reflection.uses_samplers);
        assert!(reflection.uses_storage_images);
        assert_eq!(reflection.storage_image_binding, 2);

        // Only the 2D storage image variables (Unknown float + R32ui uint) are declared.
        let insts = instructions(&module.words);
        let mut images: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, _)| *op == 25)
            .map(|(_, a)| (a[2], a[7]))
            .collect();
        images.sort_unstable();
        assert_eq!(
            images,
            [(1, 0), (1, 0), (1, 0), (1, 33)],
            "only 2D OpTypeImage variants declared"
        );

        let mut env = interp::Env {
            push: vec![3, 0, 0, 0x9000_0FAC, 0, 0, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        assert_eq!(
            env.writes_2d,
            vec![(
                3,
                2,
                1,
                [1.0f32.to_bits(), 0.5f32.to_bits(), 0, 1.0f32.to_bits()]
            )]
        );
        assert!(env.writes_3d.is_empty());
    }

    // 3D-only store (unorm=true, a16=false), writing v[4:7] to (v0, v1, v2).
    {
        let mut words = vec![
            0x7E00_0283, // v_mov_b32 v0, 3
            0x7E02_0281, // v_mov_b32 v1, 1
            0x7E04_0282, // v_mov_b32 v2, 2
            0x7E08_02F0, // v_mov_b32 v4, 0.5
            0x7E0A_02F2, // v_mov_b32 v5, 1.0
            0x7E0C_0280, // v_mov_b32 v6, 0
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
        ];
        words.extend(image_store_inst(4, 0, 0, 2, true, false));
        words.push(0xBF81_0000);

        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
        dump_module("image_store_3d", &module.words);
        assert_eq!(module.texture, Some(TextureReflection::storage_only()));

        let insts = instructions(&module.words);
        let mut images: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, _)| *op == 25)
            .map(|(_, a)| (a[2], a[7]))
            .collect();
        images.sort_unstable();
        assert_eq!(
            images,
            [(2, 0), (2, 0), (2, 0), (2, 33)],
            "only 3D OpTypeImage variants declared"
        );

        let mut env = interp::Env {
            push: vec![5, 0, 0, 0xA000_0FAC, 0, 0, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        assert_eq!(
            env.writes_3d,
            vec![(
                5,
                3,
                1,
                2,
                [0.5f32.to_bits(), 1.0f32.to_bits(), 0, 1.0f32.to_bits()]
            )]
        );
    }
}

#[test]
fn image_store_2d_and_3d_aliased_in_one_module_pass_spirv_val() {
    // Same shader uses 2D image_store (rsrc s[0:7]) AND 3D image_store (rsrc s[8:15])
    // with packed a16 coordinates.
    let mut words = vec![
        0x7E00_02FF, // v_mov_b32 v0, (2 << 16) | 1  (x=1, y=2)
        0x0002_0001,
        0x7E02_0282, // v_mov_b32 v1, 2              (z=2, upper 16 bits ignored)
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0x7E0A_02F0, // v_mov_b32 v5, 0.5
        0x7E0C_02F1, // v_mov_b32 v6, -0.5
        0x7E0E_0280, // v_mov_b32 v7, 0
    ];
    words.extend(image_store_inst(4, 0, 0, 1, true, true));
    words.extend(image_store_inst(4, 0, 8, 2, true, true));
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 16, [1, 1, 1]).expect("emit");
    dump_module("image_store_2d_3d_aliased", &module.words);

    let insts = instructions(&module.words);
    let mut dims: Vec<(u32, u32)> = insts
        .iter()
        .filter(|(op, _)| *op == 25)
        .map(|(_, a)| (a[2], a[7]))
        .collect();
    dims.sort_unstable();
    assert_eq!(
        dims,
        [(1, 0), (1, 0), (1, 0), (1, 33), (2, 0), (2, 0), (2, 0), (2, 33)],
        "aliased 2D and 3D storage image variables (Unknown + R32ui)"
    );

    let mut push = vec![0u32; 16];
    push[0] = 2; // 2D slot
    push[3] = 0x9000_0FAC;
    push[8] = 4; // 3D slot
    push[11] = 0xA000_0FAC;
    let mut env = interp::Env {
        push,
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(
        env.writes_2d,
        vec![(
            2,
            1,
            2,
            [1.0f32.to_bits(), 0.5f32.to_bits(), (-0.5f32).to_bits(), 0]
        )]
    );
    assert_eq!(
        env.writes_3d,
        vec![(
            4,
            1,
            2,
            2,
            [1.0f32.to_bits(), 0.5f32.to_bits(), (-0.5f32).to_bits(), 0]
        )]
    );
}

#[test]
fn image_store_guards_inactive_exec_lanes_and_slot_zero() {
    // v_cmpx_gt_u32 3, v0  (active iff v0 < 3)
    // image_store v[4:7], v[1:2], s[0:7] dmask:0xf dim:2D unorm:1
    // s_endpgm
    let mut words = vec![
        0x7E02_0300, // v_mov_b32 v1, v0 (x = tid)
        0x7E04_0281, // v_mov_b32 v2, 1  (y = 1)
        0x7E08_02F2, // v_mov_b32 v4, 1.0
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7DA8_0083, // v_cmpx_gt_u32 3, v0
    ];
    words.extend(image_store_inst(4, 1, 0, 1, true, false));
    words.push(0xBF81_0000);

    let program = build(&words, false);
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
    let module = emit_compute(&program, &io, 8, [6, 1, 1]).expect("emit");
    dump_module("image_store_exec_slot0_guard", &module.words);

    // Run 6 lanes with slot=7: only lanes 0, 1, 2 write.
    let mut writes = Vec::new();
    for tid in 0..6 {
        let mut env = interp::Env {
            push: vec![7, 0, 0, 0x9000_0FAC, 0, 0, 0, 0],
            local_id: [tid, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        writes.extend(env.writes_2d);
    }
    let xs: Vec<u32> = writes.iter().map(|w| w.1).collect();
    assert_eq!(xs, [0, 1, 2], "only active EXEC lanes wrote");

    // Run with slot=0 (even on active lanes): interpreter panics if slot 0 is
    // ever indexed/loaded/written!
    for tid in 0..6 {
        let mut env = interp::Env {
            push: vec![0; 8],
            local_id: [tid, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        assert!(env.writes_2d.is_empty());
    }
}

#[test]
fn image_load_unorm_and_a16_unpacks_16bit_coords_and_clamps_oob() {
    // v_mov_b32 v1, v0                 ; x in low 16 bits, y in high 16 bits
    // image_load v[4:7], v1, s[0:7] dmask:0xf dim:2D unorm:1 a16:1
    // v_lshlrev_b32 v8, 4, v0          ; out = tid * 16
    // global_store_dword v8, v4, s[8:9] ...
    let mut words = vec![0x7E02_0300];
    words.extend(image_load_inst(4, 1, 0, 1, true, true));
    words.extend([
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0xDC70_8000,
        0x0008_0408,
        0xDC70_8004,
        0x0008_0508,
        0xDC70_8008,
        0x0008_0608,
        0xDC70_800C,
        0x0008_0708,
        0xBF81_0000,
    ]);

    let program = build(&words, false);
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
    let module = emit_compute(&program, &io, 10, [1, 1, 1]).expect("emit");
    dump_module("image_load_unorm_a16", &module.words);

    // 3x2 texture, width-1=2, height-1=1 -> T# word1 = 2 << 30, word2 = 1 << 14.
    let texels = vec![
        [10u32, 20, 30, 40],
        [11, 21, 31, 41],
        [12, 22, 32, 42],
        [13, 23, 33, 43],
        [14, 24, 34, 44],
        [15, 25, 35, 45],
    ];
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (3, 2, texels.clone()));
    let push = vec![
        1,           // slot
        2 << 30,     // width-1 lo
        1 << 14,     // height-1
        0x9000_0FAC, // T# word3
        0,
        0,
        0,
        0,
        0x1000, // out addr lo
        0,      // out addr hi
    ];

    // Test packed (x=2, y=1) -> texel (2, 1) = texels[5], and OOB (x=3, y=1) -> 0.
    for (packed, expected) in [((1 << 16) | 2, texels[5]), ((1 << 16) | 3, [0; 4])] {
        let mut env = interp::Env {
            push: push.clone(),
            local_id: [packed, 0, 0],
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let base = u64::from(packed) * 16 + 0x1000;
        let got = [
            env.memory[&base],
            env.memory[&(base + 4)],
            env.memory[&(base + 8)],
            env.memory[&(base + 12)],
        ];
        assert_eq!(got, expected, "packed={packed:#x}");
    }
}

#[test]
fn group_id_inputs_wire_workgroup_id_and_refuse_invalid_component() {
    // Push constants in s[0:1] (push_dwords = 2), GroupId(0..2) in s[6:8] (beyond push_dwords!).
    // v_mov_b32 v0, s6 ; v_mov_b32 v1, s7 ; v_mov_b32 v2, s8
    // v_mov_b32 v3, 0
    // global_store_dword v3, v0, s[0:1]
    // global_store_dword v3, v1, s[0:1] offset:4
    // global_store_dword v3, v2, s[0:1] offset:8
    // s_endpgm
    let words = [
        0x7E00_0206, // v_mov_b32 v0, s6
        0x7E02_0207, // v_mov_b32 v1, s7
        0x7E04_0208, // v_mov_b32 v2, s8
        0x7E06_0280, // v_mov_b32 v3, 0
        0xDC70_8000,
        0x0000_0003,
        0xDC70_8004,
        0x0000_0103,
        0xDC70_8008,
        0x0000_0203,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let sgpr_val = |code: u8| {
        program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::S(code))
            .map(|(_, value)| *value)
            .expect("group id sgpr")
    };
    let io = Io {
        inputs: vec![
            (sgpr_val(6), crate::io::Input::GroupId(0)),
            (sgpr_val(7), crate::io::Input::GroupId(1)),
            (sgpr_val(8), crate::io::Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [1, 1, 1]).expect("emit");
    dump_module("group_id_xyz", &module.words);

    let mut env = interp::Env {
        push: vec![0x2000, 0],
        group_id: [11, 22, 33],
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x2000], 11);
    assert_eq!(env.memory[&0x2004], 22);
    assert_eq!(env.memory[&0x2008], 33);

    // GroupId(3) must be refused cleanly.
    let bad_io = Io {
        inputs: vec![(sgpr_val(6), crate::io::Input::GroupId(3))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let err = emit_compute(&program, &bad_io, 2, [1, 1, 1]).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: 0,
            what: "group id component"
        }
    );
}

#[test]
fn image_store_refuses_unsupported_shapes_by_name() {
    let base = |word0: u32, word1: u32| -> Vec<u32> {
        vec![
            0x7E00_0280, // v0 = 0
            0x7E02_0280, // v1 = 0
            0x7E04_0280, // v2 = 0
            0x7E08_0280, // v4 = 0
            0x7E0A_0280, // v5 = 0
            0x7E0C_0280, // v6 = 0
            0x7E0E_0280, // v7 = 0
            word0,
            word1,
            0xBF81_0000,
        ]
    };
    for (dim, dmask, flags, d16, what) in [
        (1, 0x0, 0, false, "image dmask"),
        (1, 0x0, 0, true, "image dmask"),
        (1, 0xF, 1 << 15, false, "image r128"),
        (1, 0xF, 1 << 16, false, "image tfe"),
        (1, 0xF, 1 << 17, false, "image lwe"),
        (3, 0xF, 0, false, "cube image"),
        (6, 0xF, 0, false, "2D MSAA image"),
        (7, 0xF, 0, false, "2D MSAA array image"),
    ] {
        let w0 = 0xF020_0000 | (dim << 3) | (dmask << 8) | flags;
        let w1 = mimg_word1(4, 0, 0, false) | if d16 { 1 << 31 } else { 0 };
        let program = build(&base(w0, w1), false);
        assert_eq!(image_refusal_for(&program, 8), what);
    }

    // Undefined T# descriptor on image_store (s[8:15] outside push_dwords=4).
    let undef_t = build(
        &base(
            mimg_word0_op(0x008, 1, 0xF, true),
            mimg_word1(4, 0, 8, false),
        ),
        false,
    );
    assert_eq!(
        image_refusal_for(&undef_t, 4),
        "texture descriptor is not defined"
    );

    // Undefined vdata on image_store (v[10:13] never written).
    let undef_data = build(
        &base(
            mimg_word0_op(0x008, 1, 0xF, true),
            mimg_word1(10, 0, 0, false),
        ),
        false,
    );
    assert_eq!(
        image_refusal_for(&undef_data, 8),
        "image data is not defined"
    );
}

#[test]
fn load_plus_store_and_sample_plus_store_reflections() {
    let mut load_store = vec![
        0x7E00_0280, // v0 = 0
        0x7E02_0280, // v1 = 0
    ];
    load_store.extend(image_load_inst(4, 0, 0, 1, true, false));
    load_store.extend(image_store_inst(4, 0, 8, 1, true, false));
    load_store.push(0xBF81_0000);
    let m1 = emit_compute(&build(&load_store, false), &no_io(), 16, [1, 1, 1]).expect("emit");
    assert_eq!(
        m1.texture,
        Some(TextureReflection {
            set: 0,
            image_binding: 0,
            sampler_binding: 1,
            storage_image_binding: 2,
            uses_images: true,
            uses_samplers: false,
            uses_storage_images: true,
        })
    );
    dump_module("image_load_plus_store", &m1.words);

    let mut sample_store = vec![
        0x7E00_0280, // v0 = 0
        0x7E02_0280, // v1 = 0
    ];
    sample_store.extend([
        0xF080_0F08, // image_sample v[4:7], v[0:1], s[0:7], s[16:19] dim:2D
        0x0080_0400,
    ]);
    sample_store.extend(image_store_inst(4, 0, 8, 2, true, true));
    sample_store.push(0xBF81_0000);
    let m2 = emit_compute(&build(&sample_store, false), &no_io(), 20, [1, 1, 1]).expect("emit");
    assert_eq!(
        m2.texture,
        Some(TextureReflection {
            set: 0,
            image_binding: 0,
            sampler_binding: 1,
            storage_image_binding: 2,
            uses_images: true,
            uses_samplers: true,
            uses_storage_images: true,
        })
    );
    dump_module("image_sample_plus_store", &m2.words);
}

/// `bin/texstore.rs`'s `GFX10_PROGRAM`, duplicated here so the unit suite
/// validates its emitted SPIR-V with `spirv-val` and executes it across
/// multiple `(WorkgroupId, LocalInvocationId)` threads. Change both together.
const TEXSTORE_GFX10_WORDS: [u32; 57] = [
    0x7E06_0202,
    0x3406_0681,
    0x3806_0103,
    0x7E08_0203,
    0x3408_0881,
    0x3808_0304,
    0x7E0A_0204,
    0x340A_0A81,
    0x380A_0505,
    0x340C_0890,
    0x380C_0706,
    0x7E0E_0305,
    0xF40C_0200,
    0xFA00_0000,
    0xF40C_0400,
    0xFA00_0020,
    0xF40C_0600,
    0xFA00_0040,
    0xF40C_0800,
    0xFA00_0060,
    0xF000_1F08,
    0x4002_0806,
    0xF020_1F08,
    0x4008_0806,
    0x7D84_0A80,
    0xBEA8_246A,
    0x4A18_0903,
    0x7D88_1886,
    0xBEAA_246A,
    0xF020_1F08,
    0x0004_0803,
    0xBEFE_0428,
    0x7DA8_0A83,
    0x4A18_0903,
    0x4A18_0B0C,
    0x7DA8_1888,
    0x7E1C_0D03,
    0x101C_1CFF,
    0x3E80_0000,
    0x061C_1CFF,
    0x3E00_0000,
    0x7E1E_0D04,
    0x101E_1EFF,
    0x3E80_0000,
    0x061E_1EFF,
    0x3E00_0000,
    0x7E20_0D05,
    0x1020_20F0,
    0x0620_20FF,
    0x3E00_0000,
    0x7E22_0D05,
    0x1022_22FF,
    0x3E80_0000,
    0x0622_230B,
    0xF020_1F10,
    0x4006_0E06,
    0xBF81_0000,
];

#[test]
fn texstore_demo_program_emits_and_executes() {
    let program = build(&TEXSTORE_GFX10_WORDS, false);
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .expect("input reg")
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0)), crate::io::Input::ThreadIdInGroup(0)),
            (input(Reg::V(1)), crate::io::Input::ThreadIdInGroup(1)),
            (input(Reg::V(2)), crate::io::Input::ThreadIdInGroup(2)),
            (input(Reg::S(2)), crate::io::Input::GroupId(0)),
            (input(Reg::S(3)), crate::io::Input::GroupId(1)),
            (input(Reg::S(4)), crate::io::Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [2, 2, 2]).expect("emit");
    dump_module("texstore_gfx10_demo", &module.words);
    assert_eq!(
        module.texture,
        Some(TextureReflection {
            set: 0,
            image_binding: 0,
            sampler_binding: 1,
            storage_image_binding: 2,
            uses_images: true,
            uses_samplers: false,
            uses_storage_images: true,
        })
    );

    let mut memory = HashMap::new();
    // Table at 0x1000:
    // +0: 2D SRV T# (slot 1, 4x4: w-1=3 in w1[31:30], h-1=3 in w2[29:14])
    // +32: 2D UAV T# (slot 2)
    // +64: 3D UAV T# (slot 3)
    // +96: null T# (slot 0)
    memory.insert(0x1000, 1);
    memory.insert(0x1004, 3 << 30);
    memory.insert(0x1008, 3 << 14);
    memory.insert(0x100C, 0x9000_0FAC);
    memory.insert(0x1020, 2);
    memory.insert(0x102C, 0x9000_0FAC);
    memory.insert(0x1040, 3);
    memory.insert(0x104C, 0xA000_0FAC);
    memory.insert(0x1060, 0);

    let mut texels = Vec::with_capacity(16);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let a = if ((x ^ y) & 1) != 0 { 1.0f32 } else { 0.0f32 };
            texels.push([
                (x as f32 * 0.1).to_bits(),
                (y as f32 * 0.2).to_bits(),
                0.5f32.to_bits(),
                a.to_bits(),
            ]);
        }
    }
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (4, 4, texels.clone()));

    let mut writes_2d = Vec::new();
    let mut writes_3d = Vec::new();
    for gz in 0..2 {
        for gy in 0..2 {
            for gx in 0..2 {
                for tz in 0..2 {
                    for ty in 0..2 {
                        for tx in 0..2 {
                            let mut env = interp::Env {
                                push: vec![0x1000, 0],
                                local_id: [tx, ty, tz],
                                group_id: [gx, gy, gz],
                                memory: memory.clone(),
                                sampled_2d: sampled_2d.clone(),
                                ..Default::default()
                            };
                            interp::run(&module.words, &mut env);
                            writes_2d.extend(env.writes_2d);
                            writes_3d.extend(env.writes_3d);
                        }
                    }
                }
            }
        }
    }
    // 15/16 2D writes (excluding (3,3)) and 47/48 3D writes (excluding (3,3,2) and z==3).
    assert_eq!(writes_2d.len(), 15);
    assert!(!writes_2d.iter().any(|w| w.1 == 3 && w.2 == 3));
    assert_eq!(writes_3d.len(), 47);
    assert!(
        !writes_3d
            .iter()
            .any(|w| w.3 >= 3 || (w.1 == 3 && w.2 == 3 && w.3 == 2))
    );
}

#[test]
fn image_load_partial_dmask_packs_selected_channels_in_order() {
    let texels = vec![
        [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444],
        [0xAAAA_AAA1, 0xBBBB_BBB2, 0xCCCC_CCC3, 0xDDDD_DDD4],
    ];
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (2, 1, texels.clone()));
    let push = vec![
        1,           // slot 1
        1 << 30,     // width-1 = 1
        0,           // height-1 = 0
        0x9000_0FAC, // T# word3
        0,
        0,
        0,
        0,
        0x2000, // out addr lo
        0,      // out addr hi
    ];

    for (dmask, a16, unorm) in [
        (0x1u32, false, false),
        (0x3, false, false),
        (0x5, false, false),
        (0x7, false, false),
        (0xA, false, false),
        (0xF, false, false),
        (0x3, true, true),
        (0x5, true, true),
    ] {
        let count = dmask.count_ones();
        let mut words = Vec::new();
        if a16 {
            // v1 = packed (y=0 << 16) | x = v0
            words.push(0x7E02_0300u32);
        } else {
            // v1 = x = v0, v2 = y = 0
            words.push(0x7E02_0300u32);
            words.push(0x7E04_0280u32);
        }
        words.push(mimg_word0_op(0x000, 1, dmask, unorm));
        words.push(mimg_word1(4, 1, 0, a16));
        words.push(0x3410_0084); // v_lshlrev_b32 v8, 4, v0
        for i in 0..count {
            words.push(0xDC70_8000 | (i * 4));
            words.push(0x0008_0008 | ((4 + i) << 8));
        }
        words.push(0xBF81_0000);

        let program = build(&words, false);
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
        let module = emit_compute(&program, &io, 10, [1, 1, 1]).expect("emit");
        dump_module(
            &format!("image_load_dmask_{dmask:x}_a16_{a16}"),
            &module.words,
        );

        let selected: Vec<usize> = (0..4).filter(|&ch| (dmask >> ch) & 1 != 0).collect();
        for (x, expected_texel) in [(1u32, texels[1]), (2u32, [0u32; 4])] {
            let mut env = interp::Env {
                push: push.clone(),
                local_id: [x, 0, 0],
                sampled_2d: sampled_2d.clone(),
                ..Default::default()
            };
            interp::run(&module.words, &mut env);
            let base = 0x2000 + u64::from(x) * 16;
            for (i, &ch) in selected.iter().enumerate() {
                assert_eq!(
                    env.memory[&(base + (i as u64) * 4)],
                    expected_texel[ch],
                    "dmask={dmask:#x} a16={a16} x={x} write={i} ch={ch}"
                );
            }
            for i in selected.len()..4 {
                assert!(
                    !env.memory.contains_key(&(base + (i as u64) * 4)),
                    "dmask={dmask:#x} wrote extra dword {i}"
                );
            }
        }
    }

    // Mismatched write count on a hand-built IR instruction is refused.
    let mut bad_program = build(
        &[
            0x7E02_0280,
            0x7E04_0280,
            mimg_word0_op(0x000, 1, 0x3, false),
            mimg_word1(4, 1, 0, false),
            0xBF81_0000,
        ],
        false,
    );
    bad_program.blocks[0].insts[2].writes.pop();
    assert_eq!(image_refusal_for(&bad_program, 8), "image write count");
}

#[test]
fn image_sample_partial_dmask_packs_selected_channels_in_order() {
    let texels = vec![
        [0x3F80_0000u32, 0x3F00_0000, 0x3E80_0000, 0x3E00_0000],
        [0x4000_0000, 0x4040_0000, 0x4080_0000, 0x40A0_0000],
    ];
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (2, 1, texels.clone()));
    let push = vec![
        1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, // T# slot 1 at s[0:7]
        1, 0, 0, 0, // S# slot 1 at s[8:11]
        0x3000, 0, // out addr at s[12:13]
    ];

    for dmask in [0x1u32, 0x3, 0x5, 0x7, 0xC, 0xF] {
        let count = dmask.count_ones();
        // v1 = 0.75 (x=1 center), v2 = 0.5 (y=0 center)
        let mut words = vec![
            0x7E02_02FF,
            0x3F40_0000, // v1 = 0.75
            0x7E04_02F0, // v2 = 0.5
            mimg_word0_op(0x020, 1, dmask, false),
            mimg_word1(4, 1, 0, false) | (2 << 21), // sampler s[8:11]
            0x7E00_0280,                            // v0 = 0
        ];
        for i in 0..count {
            words.push(0xDC70_8000 | (i * 4));
            words.push(0x000C_0000 | ((4 + i) << 8));
        }
        words.push(0xBF81_0000);

        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 14, [1, 1, 1]).expect("emit");
        dump_module(&format!("image_sample_dmask_{dmask:x}"), &module.words);

        let mut env = interp::Env {
            push: push.clone(),
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let selected: Vec<usize> = (0..4).filter(|&ch| (dmask >> ch) & 1 != 0).collect();
        for (i, &ch) in selected.iter().enumerate() {
            assert_eq!(
                env.memory[&(0x3000 + (i as u64) * 4)],
                texels[1][ch],
                "sample dmask={dmask:#x} write={i} ch={ch}"
            );
        }
        for i in selected.len()..4 {
            assert!(
                !env.memory.contains_key(&(0x3000 + (i as u64) * 4)),
                "sample dmask={dmask:#x} wrote extra dword {i}"
            );
        }
    }
}

/// Mirrored word-for-word from `bin/texsample.rs`'s `PARTIAL_DMASK_PROGRAM`.
const PARTIAL_DMASK_DEMO_WORDS: [u32; 30] = [
    0x3608_0087, // v_and_b32 v4, 7, v0
    0x2C0A_0083, // v_lshrrev_b32 v5, 3, v0
    0x7E02_02FF, // v_mov_b32 v1, -1
    0xFFFF_FFFF,
    0x4A08_0304, // v_add_nc_u32 v4, v4, v1
    0x4A08_0304, // v_add_nc_u32 v4, v4, v1
    0x4A0A_0305, // v_add_nc_u32 v5, v5, v1
    0x3404_0083, // v_lshlrev_b32 v2, 3, v0
    0x3406_0084, // v_lshlrev_b32 v3, 4, v0
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
    0xFA00_0000,
    0xF408_0400, // s_load_dwordx4 s[16:19], s[0:1], 32
    0xFA00_0020,
    0xDC30_8000, // global_load_dword v6, v2, s[4:5]
    0x0604_0002,
    0xDC30_8004, // global_load_dword v7, v2, s[4:5] offset:4
    0x0704_0002,
    0xF000_0308, // image_load v[8:9], v[4:5], s[8:15] dmask:0x3 dim:2D
    0x0002_0804,
    0xF080_0508, // image_sample v[10:11], v[6:7], s[8:15], s[16:19] dmask:0x5 dim:2D
    0x0082_0A06,
    0xDC70_8000, // global_store_dword v3, v8, s[2:3]
    0x0002_0803,
    0xDC70_8004, // global_store_dword v3, v9, s[2:3] offset:4
    0x0002_0903,
    0xDC70_8008, // global_store_dword v3, v10, s[2:3] offset:8
    0x0002_0A03,
    0xDC70_800C, // global_store_dword v3, v11, s[2:3] offset:12
    0x0002_0B03,
    0xBF81_0000, // s_endpgm
];

#[test]
fn texsample_partial_dmask_demo_program_emits_and_executes() {
    let program = build(&PARTIAL_DMASK_DEMO_WORDS, false);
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
    let module = emit_compute(&program, &io, 6, [48, 1, 1]).expect("emit");
    assert_eq!(
        module.texture,
        Some(TextureReflection {
            uses_storage_images: true,
            ..TextureReflection::image_and_sampler()
        })
    );
    dump_module("texsample_partial_dmask_demo", &module.words);

    let mut memory = HashMap::new();
    // Table at 0x1000: T# (slot 1, 4x4) + S# (slot 1 at +32).
    memory.insert(0x1000, 1);
    memory.insert(0x1004, 3 << 30);
    memory.insert(0x1008, 3 << 14);
    memory.insert(0x100C, 0x9000_0FAC);
    memory.insert(0x1020, 1);
    let mut texels = Vec::new();
    for i in 0..16u32 {
        texels.push([
            (i as f32 / 16.0).to_bits(),
            ((i + 1) as f32 / 32.0).to_bits(),
            ((15 - i) as f32 / 16.0).to_bits(),
            1.0f32.to_bits(),
        ]);
    }
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (4, 4, texels.clone()));
    for tid in 0..48u32 {
        let x = (tid as i32 & 7) - 2;
        let y = (tid as i32 >> 3) - 1;
        let u = (2 * x + 1) as f32 / 8.0;
        let v = (2 * y + 1) as f32 / 8.0;
        let mut env = interp::Env {
            push: vec![0x1000, 0, 0x2000, 0, 0x3000, 0],
            local_id: [tid, 0, 0],
            memory: memory.clone(),
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        env.memory.insert(0x3000 + u64::from(tid) * 8, u.to_bits());
        env.memory
            .insert(0x3000 + u64::from(tid) * 8 + 4, v.to_bits());
        interp::run(&module.words, &mut env);

        let out = 0x2000 + u64::from(tid) * 16;
        let in_bounds = (0..4).contains(&x) && (0..4).contains(&y);
        let load_idx = y.clamp(0, 3) as usize * 4 + x.clamp(0, 3) as usize;
        let (exp_load_r, exp_load_g) = if in_bounds {
            (texels[load_idx][0], texels[load_idx][1])
        } else {
            (0, 0)
        };
        assert_eq!(env.memory[&out], exp_load_r, "tid={tid} load R");
        assert_eq!(env.memory[&(out + 4)], exp_load_g, "tid={tid} load G");
        assert_eq!(
            env.memory[&(out + 8)],
            texels[load_idx][0],
            "tid={tid} sample R"
        );
        assert_eq!(
            env.memory[&(out + 12)],
            texels[load_idx][2],
            "tid={tid} sample B"
        );
    }
}

const fn mimg_nsa_word0(opcode: u32, dim: u32, dmask: u32, unorm: bool, nsize: u32) -> u32 {
    mimg_word0_op(opcode, dim, dmask, unorm) | ((nsize & 3) << 1)
}

#[test]
fn image_load_nsa_2d_emits_and_executes() {
    // Non-contiguous VGPRs [v5, v2]: x in v5, y in v2.
    // v_mov_b32 v5, v0 ; v_mov_b32 v2, 1
    // image_load v[6:9], [v5, v2], s[0:7] dmask:0xf dim:2D nsize:1
    // global_store_dword v10, v[6..9], s[8:9]
    let words = [
        0x7E0A_0300, // v_mov_b32 v5, v0 (x)
        0x7E04_0281, // v_mov_b32 v2, 1  (y)
        mimg_nsa_word0(0x000, 1, 0xF, false, 1),
        mimg_word1(6, 5, 0, false),
        0x0000_0002, // vaddr1 = v2
        0x3414_0084, // v_lshlrev_b32 v10, 4, v0
        0xDC70_8000,
        0x0008_060A,
        0xDC70_8004,
        0x0008_070A,
        0xDC70_8008,
        0x0008_080A,
        0xDC70_800C,
        0x0008_090A,
        0xBF81_0000,
    ];
    let program = build(&words, false);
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
    let module = emit_compute(&program, &io, 10, [1, 1, 1]).expect("emit");
    dump_module("image_load_nsa_2d", &module.words);

    let texels = vec![
        [10u32, 20, 30, 40],
        [11, 21, 31, 41],
        [12, 22, 32, 42],
        [13, 23, 33, 43],
        [14, 24, 34, 44],
        [15, 25, 35, 45],
    ];
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (3, 2, texels.clone()));
    let push = vec![1, 2 << 30, 1 << 14, 0x9000_0FAC, 0, 0, 0, 0, 0x1000, 0];

    for (x, expected) in [(2u32, texels[5]), (3u32, [0u32; 4])] {
        let mut env = interp::Env {
            push: push.clone(),
            local_id: [x, 0, 0],
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let base = 0x1000 + u64::from(x) * 16;
        assert_eq!(
            [
                env.memory[&base],
                env.memory[&(base + 4)],
                env.memory[&(base + 8)],
                env.memory[&(base + 12)],
            ],
            expected,
            "x={x}"
        );
    }
}

#[test]
fn image_store_nsa_3d_and_a16_emit_and_execute() {
    // 3D NSA image_store with unorm=true, a16=false, non-contiguous [v7, v3, v9].
    let words = [
        0x7E0E_0282, // v_mov_b32 v7, 2 (x)
        0x7E06_0281, // v_mov_b32 v3, 1 (y)
        0x7E12_0283, // v_mov_b32 v9, 3 (z)
        0x7E18_02F2, // v_mov_b32 v12, 1.0
        0x7E1A_02F0, // v_mov_b32 v13, 0.5
        0x7E1C_02F1, // v_mov_b32 v14, -0.5
        0x7E1E_0280, // v_mov_b32 v15, 0
        mimg_nsa_word0(0x008, 2, 0xF, true, 1),
        mimg_word1(12, 7, 0, false),
        0x0000_0903, // vaddr1=v3, vaddr2=v9
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("image_store_nsa_3d", &module.words);

    let mut env = interp::Env {
        push: vec![6, 0, 0, 0xA000_0FAC, 0, 0, 0, 0],
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(
        env.writes_3d,
        vec![(
            6,
            2,
            1,
            3,
            [1.0f32.to_bits(), 0.5f32.to_bits(), (-0.5f32).to_bits(), 0]
        )]
    );

    // 3D NSA a16=true image_store with non-contiguous [v5, v2] (2 packed dwords).
    let a16_words = [
        0x7E0A_02FF, // v_mov_b32 v5, (3 << 16) | 1  (x=1, y=3)
        0x0003_0001,
        0x7E04_0282, // v_mov_b32 v2, 2              (z=2)
        0x7E18_02F0, // v_mov_b32 v12, 0.5
        0x7E1A_02F2, // v_mov_b32 v13, 1.0
        0x7E1C_0280, // v_mov_b32 v14, 0
        0x7E1E_02F2, // v_mov_b32 v15, 1.0
        mimg_nsa_word0(0x008, 2, 0xF, true, 1),
        mimg_word1(12, 5, 0, true),
        0x0000_0002, // vaddr1=v2
        0xBF81_0000,
    ];
    let a16_program = build(&a16_words, false);
    let a16_module = emit_compute(&a16_program, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("image_store_nsa_3d_a16", &a16_module.words);

    let mut a16_env = interp::Env {
        push: vec![7, 0, 0, 0xA000_0FAC, 0, 0, 0, 0],
        ..Default::default()
    };
    interp::run(&a16_module.words, &mut a16_env);
    assert_eq!(
        a16_env.writes_3d,
        vec![(
            7,
            1,
            3,
            2,
            [0.5f32.to_bits(), 1.0f32.to_bits(), 0, 1.0f32.to_bits()]
        )]
    );
}

#[test]
fn image_sample_nsa_2d_emits_and_executes() {
    // Non-contiguous [v4, v1]: u=0.75 in v4, v=0.5 in v1.
    let words = [
        0x7E08_02FF,
        0x3F40_0000, // v4 = 0.75 (u)
        0x7E02_02F0, // v1 = 0.5  (v)
        mimg_nsa_word0(0x020, 1, 0xF, false, 1),
        mimg_word1(6, 4, 0, false) | (2 << 21), // vdata=v[6:9], vaddr0=v4, rsrc=s[0:7], sampler=s[8:11]
        0x0000_0001,                            // vaddr1=v1
        0x7E00_0280,                            // v0 = 0
        0xDC70_8000,
        0x000C_0600,
        0xDC70_8004,
        0x000C_0700,
        0xDC70_8008,
        0x000C_0800,
        0xDC70_800C,
        0x000C_0900,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 14, [1, 1, 1]).expect("emit");
    dump_module("image_sample_nsa_2d", &module.words);

    let texels = vec![
        [0x3F80_0000u32, 0x3F00_0000, 0x3E80_0000, 0x3E00_0000],
        [0x4000_0000, 0x4040_0000, 0x4080_0000, 0x40A0_0000],
    ];
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (2, 1, texels.clone()));
    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0x3000, 0],
        sampled_2d,
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x3000],
            env.memory[&0x3004],
            env.memory[&0x3008],
            env.memory[&0x300C],
        ],
        texels[1]
    );
}

#[test]
fn image_store_nsa_mixed_trailing_sequential_vgprs_emit_and_execute() {
    // Mixed NSA + trailing sequential VGPR 3D image_store:
    // [v7 (dwords=1), v3..v4 (dwords=2)] -> x=v7, y=v3, z=v4.
    let mut program = build(
        &[
            0x7E0E_0282, // v7 = 2 (x)
            0x7E06_0281, // v3 = 1 (y)
            0x7E08_0283, // v4 = 3 (z)
            0x7E18_02F2, // v12 = 1.0
            0x7E1A_02F0, // v13 = 0.5
            0x7E1C_02F1, // v14 = -0.5
            0x7E1E_0280, // v15 = 0
            mimg_nsa_word0(0x008, 2, 0xF, true, 1),
            mimg_word1(12, 7, 0, false),
            0x0000_0403, // vaddr1=v3, vaddr2=v4 (all 3 reads already tracked in IR)
            0xBF81_0000,
        ],
        false,
    );
    let Fields::Image { addr, .. } = &mut program.blocks[0].insts[7].fields else {
        panic!("expected Fields::Image");
    };
    *addr = vec![
        crate::gfx10::Operand::Vector { reg: 7, dwords: 1 },
        crate::gfx10::Operand::Vector { reg: 3, dwords: 2 },
    ];
    let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("image_store_nsa_mixed_trailing", &module.words);

    let mut env = interp::Env {
        push: vec![9, 0, 0, 0xA000_0FAC, 0, 0, 0, 0],
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(
        env.writes_3d,
        vec![(
            9,
            2,
            1,
            3,
            [1.0f32.to_bits(), 0.5f32.to_bits(), (-0.5f32).to_bits(), 0]
        )]
    );
}

#[test]
fn image_nsa_invalid_address_shapes_are_refused() {
    use crate::gfx10::Operand;

    let mut base_load = build(
        &[
            0x7E08_0280,
            0x7E0A_0280,
            mimg_word0_op(0x000, 1, 0xF, false),
            mimg_word1(6, 4, 0, false),
            0xBF81_0000,
        ],
        false,
    );
    let mut base_store_3d = build(
        &[
            0x7E00_0280,
            0x7E02_0280,
            0x7E04_0280,
            0x7E08_0280,
            0x7E0A_0280,
            0x7E0C_0280,
            0x7E0E_0280,
            mimg_word0_op(0x008, 2, 0xF, true),
            mimg_word1(4, 0, 0, false),
            0xBF81_0000,
        ],
        false,
    );
    let mut base_sample = build(
        &[
            0x7E08_0280,
            0x7E0A_0280,
            mimg_word0_op(0x020, 1, 0xF, false),
            mimg_word1(6, 4, 0, false) | (2 << 21),
            0xBF81_0000,
        ],
        false,
    );

    // Mismatched VGPR counts, zero dwords, non-vector operand, and u8 overflow.
    for bad_addr in [
        vec![],
        vec![Operand::Vector { reg: 4, dwords: 1 }],
        vec![
            Operand::Vector { reg: 4, dwords: 1 },
            Operand::Vector { reg: 5, dwords: 1 },
            Operand::Vector { reg: 6, dwords: 1 },
        ],
        vec![
            Operand::Vector { reg: 4, dwords: 0 },
            Operand::Vector { reg: 5, dwords: 2 },
        ],
        vec![
            Operand::Vector { reg: 4, dwords: 1 },
            Operand::Scalar { code: 0, dwords: 1 },
        ],
        vec![Operand::Vector {
            reg: 255,
            dwords: 2,
        }],
    ] {
        if let Fields::Image { addr, .. } = &mut base_load.blocks[0].insts[2].fields {
            *addr = bad_addr.clone();
        }
        assert_eq!(image_refusal_for(&base_load, 16), "image address");

        if let Fields::Image { addr, .. } = &mut base_sample.blocks[0].insts[2].fields {
            *addr = bad_addr;
        }
        assert_eq!(image_refusal_for(&base_sample, 16), "image address");
    }

    for bad_3d_addr in [
        vec![
            Operand::Vector { reg: 0, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
        ],
        vec![
            Operand::Vector { reg: 0, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
            Operand::Vector { reg: 2, dwords: 1 },
            Operand::Vector { reg: 3, dwords: 1 },
        ],
        vec![
            Operand::Vector { reg: 0, dwords: 1 },
            Operand::Vector {
                reg: 255,
                dwords: 2,
            },
        ],
    ] {
        if let Fields::Image { addr, .. } = &mut base_store_3d.blocks[0].insts[7].fields {
            *addr = bad_3d_addr;
        }
        assert_eq!(image_refusal_for(&base_store_3d, 16), "image address");
    }
}

/// `bin/texstore.rs`'s `GFX10_NSA_PROGRAM`, duplicated here so the unit suite
/// validates its emitted SPIR-V with `spirv-val` and executes it across
/// multiple `(WorkgroupId, LocalInvocationId)` threads. Change both together.
const TEXSTORE_GFX10_NSA_WORDS: [u32; 42] = [
    0x7E0E_0202, // v_mov_b32 v7, s2
    0x340E_0E81, // v_lshlrev_b32 v7, 1, v7
    0x380E_0107, // v_or_b32 v7, v7, v0                      ; x = (wg_x << 1) | tid_x
    0x7E06_0203, // v_mov_b32 v3, s3
    0x3406_0681, // v_lshlrev_b32 v3, 1, v3
    0x3806_0303, // v_or_b32 v3, v3, v1                      ; y = (wg_y << 1) | tid_y
    0x7E12_0204, // v_mov_b32 v9, s4
    0x3412_1281, // v_lshlrev_b32 v9, 1, v9
    0x3812_0509, // v_or_b32 v9, v9, v2                      ; z = (wg_z << 1) | tid_z
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null     ; 2D SRV T#
    0xFA00_0000,
    0xF40C_0400, // s_load_dwordx8 s[16:23], s[0:1], 32      ; 3D UAV T#
    0xFA00_0020,
    0xF000_1F0A, // image_load v[10:13], [v7, v3], s[8:15] dmask:0xf dim:2D unorm:1 nsize:1
    0x0002_0A07,
    0x0000_0003,
    0x7DA8_1283, // v_cmpx_gt_u32 3, v9
    0x4A18_0707, // v_add_nc_u32 v12, v7, v3
    0x4A18_130C, // v_add_nc_u32 v12, v12, v9
    0x7DA8_1888, // v_cmpx_gt_u32 8, v12
    0x7E1C_0D07, // v_cvt_f32_u32 v14, v7
    0x101C_1CFF, // v_mul_f32 v14, lit(0.25), v14
    0x3E80_0000,
    0x061C_1CFF, // v_add_f32 v14, lit(0.125), v14
    0x3E00_0000,
    0x7E1E_0D03, // v_cvt_f32_u32 v15, v3
    0x101E_1EFF, // v_mul_f32 v15, lit(0.25), v15
    0x3E80_0000,
    0x061E_1EFF, // v_add_f32 v15, lit(0.125), v15
    0x3E00_0000,
    0x7E20_0D09, // v_cvt_f32_u32 v16, v9
    0x1020_20F0, // v_mul_f32 v16, 0.5, v16
    0x0620_20FF, // v_add_f32 v16, lit(0.125), v16
    0x3E00_0000,
    0x7E22_0D09, // v_cvt_f32_u32 v17, v9
    0x1022_22FF, // v_mul_f32 v17, lit(0.25), v17
    0x3E80_0000,
    0x0622_230D, // v_add_f32 v17, v13, v17
    0xF020_1F12, // image_store v[14:17], [v7, v3, v9], s[16:23] dmask:0xf dim:3D unorm:1 nsize:1
    0x0004_0E07,
    0x0000_0903,
    0xBF81_0000, // s_endpgm
];

#[test]
fn texstore_gfx10_nsa_program_emits_and_executes() {
    let program = build(&TEXSTORE_GFX10_NSA_WORDS, false);
    let input = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .expect("input reg")
    };
    let io = Io {
        inputs: vec![
            (input(Reg::V(0)), crate::io::Input::ThreadIdInGroup(0)),
            (input(Reg::V(1)), crate::io::Input::ThreadIdInGroup(1)),
            (input(Reg::V(2)), crate::io::Input::ThreadIdInGroup(2)),
            (input(Reg::S(2)), crate::io::Input::GroupId(0)),
            (input(Reg::S(3)), crate::io::Input::GroupId(1)),
            (input(Reg::S(4)), crate::io::Input::GroupId(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [2, 2, 2]).expect("emit");
    dump_module("texstore_gfx10_nsa_demo", &module.words);
    assert_eq!(
        module.texture,
        Some(TextureReflection {
            set: 0,
            image_binding: 0,
            sampler_binding: 1,
            storage_image_binding: 2,
            uses_images: true,
            uses_samplers: false,
            uses_storage_images: true,
        })
    );

    let mut memory = HashMap::new();
    memory.insert(0x1000, 1);
    memory.insert(0x1004, 3 << 30);
    memory.insert(0x1008, 3 << 14);
    memory.insert(0x100C, 0x9000_0FAC);
    memory.insert(0x1020, 2);
    memory.insert(0x102C, 0xA000_0FAC);

    let mut texels = Vec::with_capacity(16);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let a = if ((x ^ y) & 1) != 0 { 1.0f32 } else { 0.0f32 };
            texels.push([
                (x as f32 * 0.1).to_bits(),
                (y as f32 * 0.2).to_bits(),
                0.5f32.to_bits(),
                a.to_bits(),
            ]);
        }
    }
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(1, (4, 4, texels));

    let mut writes_3d = Vec::new();
    for gz in 0..2 {
        for gy in 0..2 {
            for gx in 0..2 {
                for tz in 0..2 {
                    for ty in 0..2 {
                        for tx in 0..2 {
                            let mut env = interp::Env {
                                push: vec![0x1000, 0],
                                local_id: [tx, ty, tz],
                                group_id: [gx, gy, gz],
                                memory: memory.clone(),
                                sampled_2d: sampled_2d.clone(),
                                ..Default::default()
                            };
                            interp::run(&module.words, &mut env);
                            writes_3d.extend(env.writes_3d);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(writes_3d.len(), 47);
    assert!(
        !writes_3d
            .iter()
            .any(|w| w.3 >= 3 || (w.1 == 3 && w.2 == 3 && w.3 == 2))
    );
}

#[test]
fn image_sample_3d_contiguous_nsa_and_partial_dmask_emit_and_execute() {
    // 1. Contiguous 3D image_sample (v[4:6], dmask:0xf, dim:3D).
    // s[0:7] = T#, s[8:11] = S#, s[12:13] = output buffer.
    let contiguous_words = [
        0x7E08_02FF,
        0x3EC0_0000, // v4 = 0.375 (x=1 of 4)
        0x7E0A_02FF,
        0x3F20_0000, // v5 = 0.625 (y=2 of 4)
        0x7E0C_02FF,
        0x3F60_0000, // v6 = 0.875 (z=3 of 4)
        mimg_word0_op(0x020, 2, 0xF, false),
        mimg_word1(8, 4, 0, false) | (2 << 21), // vdata=v[8:11], vaddr=v[4:6], s[0:7], s[8:11]
        0x7E00_0280,                            // v0 = 0
        0xDC70_8000,
        0x000C_0800,
        0xDC70_8004,
        0x000C_0900,
        0xDC70_8008,
        0x000C_0A00,
        0xDC70_800C,
        0x000C_0B00,
        0xBF81_0000,
    ];
    let program = build(&contiguous_words, false);
    let module = emit_compute(&program, &no_io(), 14, [1, 1, 1]).expect("emit 3D sample");
    assert_eq!(module.texture, Some(TextureReflection::image_and_sampler()));
    dump_module("image_sample_3d_contiguous", &module.words);

    let insts = instructions(&module.words);
    let mut dims: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == 25)
        .map(|(_, a)| a[2])
        .collect();
    dims.sort_unstable();
    dims.dedup();
    assert_eq!(dims, [2], "3D-only image_sample declares only Dim=3D");

    let mut texels = Vec::with_capacity(64);
    for z in 0..4u32 {
        for y in 0..4u32 {
            for x in 0..4u32 {
                texels.push([
                    (z as f32 * 0.25).to_bits(),
                    (x as f32 * 0.25).to_bits(),
                    (y as f32 * 0.25).to_bits(),
                    1.0f32.to_bits(),
                ]);
            }
        }
    }
    let mut sampled_3d = HashMap::new();
    sampled_3d.insert(3, (4, 4, 4, texels.clone()));
    let mut env = interp::Env {
        push: vec![3, 0, 0, 0xA000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0x3000, 0],
        sampled_3d: sampled_3d.clone(),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    let want = texels[(3 * 4 + 2) * 4 + 1];
    assert_eq!(
        [
            env.memory[&0x3000],
            env.memory[&0x3004],
            env.memory[&0x3008],
            env.memory[&0x300C],
        ],
        want
    );

    // 2. NSA 3D image_sample [v7, v3, v9] with partial dmask:0x5 (R, B).
    let nsa_words = [
        0x7E0E_02FF,
        0x3F60_0000, // v7 = 0.875 (x=3 of 4)
        0x7E06_02FF,
        0x3E00_0000, // v3 = 0.125 (y=0 of 4)
        0x7E12_02FF,
        0x3EC0_0000, // v9 = 0.375 (z=1 of 4)
        mimg_nsa_word0(0x020, 2, 0x5, false, 1),
        mimg_word1(10, 7, 0, false) | (2 << 21), // vdata=v[10:11], vaddr0=v7, s[0:7], s[8:11]
        0x0000_0903,                             // vaddr1=v3, vaddr2=v9
        0x7E00_0280,                             // v0 = 0
        0xDC70_8000,
        0x000C_0A00,
        0xDC70_8004,
        0x000C_0B00,
        0xBF81_0000,
    ];
    let nsa_program = build(&nsa_words, false);
    let nsa_module = emit_compute(&nsa_program, &no_io(), 14, [1, 1, 1]).expect("emit 3D NSA");
    dump_module("image_sample_3d_nsa_dmask5", &nsa_module.words);

    let mut nsa_env = interp::Env {
        push: vec![3, 0, 0, 0xA000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0x4000, 0],
        sampled_3d,
        ..Default::default()
    };
    interp::run(&nsa_module.words, &mut nsa_env);
    let nsa_want = texels[(1 * 4 + 0) * 4 + 3];
    assert_eq!(nsa_env.memory[&0x4000], nsa_want[0]);
    assert_eq!(nsa_env.memory[&0x4004], nsa_want[2]);
    assert!(!nsa_env.memory.contains_key(&0x4008));
}

#[test]
fn image_sample_2d_and_3d_aliased_in_one_module_pass_spirv_val() {
    // 2D image_sample from s[0:7] at v[0:1] -> v[4:7], and
    // 3D image_sample from s[8:15] at v[1:3] -> v[8:11], sharing sampler s[16:19],
    // storing 2D R,G and 3D R,B to s[20:21].
    let words = [
        0x7E00_02FF,
        0x3F40_0000, // v0 = 0.75 (2D u -> x=1 of 2)
        0x7E02_02FF,
        0x3EC0_0000, // v1 = 0.375 (2D v -> y=0 of 2; also 3D u -> x=1 of 4)
        0x7E04_02FF,
        0x3F20_0000, // v2 = 0.625 (3D v -> y=2 of 4)
        0x7E06_02FF,
        0x3F60_0000, // v3 = 0.875 (3D w -> z=3 of 4)
        mimg_word0_op(0x020, 1, 0xF, false),
        mimg_word1(4, 0, 0, false) | (4 << 21), // 2D: s[0:7], s[16:19]
        mimg_word0_op(0x020, 2, 0xF, false),
        mimg_word1(8, 1, 8, false) | (4 << 21), // 3D: s[8:15], s[16:19]
        0x7E18_0280,                            // v12 = 0
        0xDC70_8000,
        0x0014_040C, // store v4 (2D R)
        0xDC70_8004,
        0x0014_050C, // store v5 (2D G)
        0xDC70_8008,
        0x0014_080C, // store v8 (3D R)
        0xDC70_800C,
        0x0014_0A0C, // store v10 (3D B)
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 22, [1, 1, 1]).expect("emit aliased 2D+3D");
    assert_eq!(module.texture, Some(TextureReflection::image_and_sampler()));
    dump_module("image_sample_2d_3d_aliased", &module.words);

    let insts = instructions(&module.words);
    let mut dims: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == 25)
        .map(|(_, a)| a[2])
        .collect();
    dims.sort_unstable();
    dims.sort_unstable();
    dims.dedup();
    assert_eq!(dims, [1, 2], "aliased 2D and 3D sampled image variables");

    let texels_2d = vec![
        [0x3F80_0000, 0x3F00_0000, 0, 0x3F80_0000],
        [0x3E80_0000, 0x3E00_0000, 0, 0x3F80_0000],
        [0x3F40_0000, 0x3EC0_0000, 0, 0x3F80_0000],
        [0x3F20_0000, 0x3EA0_0000, 0, 0x3F80_0000],
    ];
    let mut texels_3d = Vec::with_capacity(64);
    for z in 0..4u32 {
        for y in 0..4u32 {
            for x in 0..4u32 {
                texels_3d.push([
                    (0.1 + 0.2 * z as f32).to_bits(),
                    (0.05 * x as f32).to_bits(),
                    (0.05 * y as f32).to_bits(),
                    1.0f32.to_bits(),
                ]);
            }
        }
    }
    let mut push = vec![0u32; 22];
    push[0] = 2; // 2D T# slot 2
    push[3] = 0x9000_0FAC;
    push[8] = 5; // 3D T# slot 5
    push[11] = 0xA000_0FAC;
    push[16] = 1; // S# slot 1
    push[20] = 0x5000;
    let mut env = interp::Env {
        push,
        sampled_2d: HashMap::from([(2, (2, 2, texels_2d.clone()))]),
        sampled_3d: HashMap::from([(5, (4, 4, 4, texels_3d.clone()))]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    let want_3d = texels_3d[(3 * 4 + 2) * 4 + 1];
    assert_eq!(env.memory[&0x5000], texels_2d[1][0]);
    assert_eq!(env.memory[&0x5004], texels_2d[1][1]);
    assert_eq!(env.memory[&0x5008], want_3d[0]);
    assert_eq!(env.memory[&0x500C], want_3d[2]);
}

#[test]
fn image_sample_3d_invalid_shapes_and_addresses_are_refused() {
    use crate::gfx10::Operand;

    let mut base = build(
        &[
            0x7E00_0280,
            0x7E02_0280,
            0x7E04_0280,
            mimg_word0_op(0x020, 2, 0xF, false),
            mimg_word1(6, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ],
        false,
    );

    for bad_3d_addr in [
        vec![
            Operand::Vector { reg: 0, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
        ],
        vec![
            Operand::Vector { reg: 0, dwords: 1 },
            Operand::Vector { reg: 1, dwords: 1 },
            Operand::Vector { reg: 2, dwords: 1 },
            Operand::Vector { reg: 3, dwords: 1 },
        ],
    ] {
        if let Fields::Image { addr, .. } = &mut base.blocks[0].insts[3].fields {
            *addr = bad_3d_addr;
        }
        assert_eq!(image_refusal_for(&base, 16), "image address");
    }

    let masked_uniform = build(
        &[
            0x7E00_0280,
            0x7E02_0280,
            0x7E04_0280,
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            mimg_word0_op(0x020, 2, 0xF, false),
            mimg_word1(6, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ],
        false,
    );
    let masked_mod = emit_compute(&masked_uniform, &no_io(), 16, [1, 1, 1])
        .expect("3D compute image_sample with uniform descriptors under v_cmpx");
    dump_module("masked_3d_compute_image_sample", &masked_mod.words);
    assert!(opcodes(&masked_mod.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));

    let masked_bad = build(
        &[
            0x7E00_0280,
            0x7E02_0280,
            0x7E04_0280,
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xBE80_047E, // s_mov_b64 s[0:1], exec (lane-varying T#)
            mimg_word0_op(0x020, 2, 0xF, false),
            mimg_word1(6, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(image_refusal_for(&masked_bad, 16), "masked image sample");
}

#[test]
fn image_sample_implicit_in_fragment_and_explicit_lz_and_l_across_stages() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let zero_io = no_io();
    let emit_all = |words: &[u32], tag: &str| {
        let prog = build(words, false);
        let compute = emit_compute(&prog, &zero_io, 16, [1, 1, 1]).expect("compute");
        let vertex = emit_vertex_root(&prog, &zero_io, &root, &[], VertexOptions::default())
            .expect("vertex");
        let fragment = emit_fragment_root(&prog, &zero_io, &root, &[]).expect("fragment");
        dump_module(&format!("{tag}_compute"), &compute.words);
        dump_module(&format!("{tag}_vertex"), &vertex.words);
        dump_module(&format!("{tag}_fragment"), &fragment.words);
        (compute, vertex, fragment)
    };

    // 1. Plain 2D `image_sample` using push-constant T#/S# (s[0:7], s[8:11]):
    //    Compute & Vertex -> OpImageSampleExplicitLod (88) with LOD 0.0
    //    Fragment -> OpImageSampleImplicitLod (87)
    let sample_words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0x7E02_02F2,    // v_mov_b32 v1, 1.0
        mimg_word0_op(0x020, 1, 0xF, false),
        mimg_word1(2, 0, 0, false) | (2 << 21),
        0xBF81_0000,
    ];
    let prog = build(&sample_words, false);
    let sample_root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root");
    let sample_bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let m_c = emit_compute(&prog, &zero_io, 12, [1, 1, 1]).expect("compute sample");
    let m_v = emit_vertex_root(
        &prog,
        &zero_io,
        &sample_root,
        &sample_bindings,
        VertexOptions::default(),
    )
    .expect("vertex sample");
    let m_f = emit_fragment_root(&prog, &zero_io, &sample_root, &sample_bindings)
        .expect("fragment sample");
    dump_module("image_sample_compute", &m_c.words);
    dump_module("image_sample_vertex", &m_v.words);
    dump_module("image_sample_fragment", &m_f.words);
    assert!(opcodes(&m_c.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!opcodes(&m_c.words).contains(&OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(opcodes(&m_v.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!opcodes(&m_v.words).contains(&OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(opcodes(&m_f.words).contains(&OP_IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(!opcodes(&m_f.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));

    // 2. `image_sample_lz`: 2D & 3D, contiguous & NSA, partial dmask -> ExplicitLod 0.0 across all stages.
    let lz_2d_nsa = [
        0x7E00_02F2u32, // v0 = 1.0
        0x7E04_02F2,    // v2 = 1.0
        0xF40C_0000,    // s_load_dwordx8 s[0:7], s[0:1], null (never mind; reuse push s[0:11])
        0xFA00_0000,
    ];
    let _ = lz_2d_nsa;
    let lz_2d = build(
        &[
            0x7E00_02F2u32,                                 // v0 = 1.0
            0x7E04_02F2,                                    // v2 = 1.0
            mimg_word0_op(0x027, 1, 0x5, false) | (1 << 1), // nsize=1 NSA 2D partial dmask 0x5
            mimg_word1(4, 0, 0, false) | (2 << 21),
            0x0000_0002, // addr[1] = v2
            0xBF81_0000,
        ],
        false,
    );
    for (stage_name, m) in [
        (
            "lz_2d_c",
            emit_compute(&lz_2d, &zero_io, 12, [1, 1, 1]).expect("c"),
        ),
        (
            "lz_2d_v",
            emit_vertex_root(
                &lz_2d,
                &zero_io,
                &sample_root,
                &sample_bindings,
                VertexOptions::default(),
            )
            .expect("v"),
        ),
        (
            "lz_2d_f",
            emit_fragment_root(&lz_2d, &zero_io, &sample_root, &sample_bindings).expect("f"),
        ),
    ] {
        dump_module(stage_name, &m.words);
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0],
            sampled_2d: HashMap::from([(1, (1, 1, vec![[0x3F80_0000; 4]]))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(env.last_lod, Some(0.0), "{stage_name}: LOD 0.0");
    }

    // 3. `image_sample_l`: 3D contiguous -> ExplicitLod with explicit LOD VGPR operand (2.0).
    let l_3d = build(
        &[
            0x7E00_02F0u32,                      // v0 = 0.5
            0x7E02_02F0,                         // v1 = 0.5
            0x7E04_02F0,                         // v2 = 0.5
            0x7E06_02F4,                         // v3 = 2.0 (explicit LOD)
            mimg_word0_op(0x024, 2, 0x9, false), // 3D partial dmask 0x9
            mimg_word1(4, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ],
        false,
    );
    for (stage_name, m) in [
        (
            "l_3d_c",
            emit_compute(&l_3d, &zero_io, 12, [1, 1, 1]).expect("c"),
        ),
        (
            "l_3d_v",
            emit_vertex_root(
                &l_3d,
                &zero_io,
                &sample_root,
                &sample_bindings,
                VertexOptions::default(),
            )
            .expect("v"),
        ),
        (
            "l_3d_f",
            emit_fragment_root(&l_3d, &zero_io, &sample_root, &sample_bindings).expect("f"),
        ),
    ] {
        dump_module(stage_name, &m.words);
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0xA000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0],
            sampled_3d: HashMap::from([(1, (1, 1, 1, vec![[0x3F80_0000; 4]]))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(env.last_lod, Some(2.0), "{stage_name}: explicit LOD 2.0");
    }
    let _ = emit_all;
}

/// Build an 8-word T# with explicit `width`, `height`, `depth_or_last`, and `base_array`.
fn t_sharp(slot: u32, width: u32, height: u32, depth_or_last: u32, base_array: u32) -> [u32; 8] {
    let w1 = width - 1;
    let h1 = height - 1;
    [
        slot,
        (w1 & 3) << 30,
        ((w1 >> 2) & 0x3FFF) | (h1 << 14) | (1 << 31),
        0x9000_0FAC,
        (depth_or_last & 0x1FFF) | ((base_array & 0x1FFF) << 16),
        0,
        0,
        0,
    ]
}

fn store_vec4_push10(vdata: u8) -> Vec<u32> {
    let mut words = vec![0x7E00_0280u32]; // v0 = 0
    for i in 0..4u32 {
        words.push(0xDC70_8000 | (i * 4));
        words.push(0x000A_0000 | (u32::from(vdata) + i) << 8);
    }
    words.push(0xBF81_0000);
    words
}

#[test]
fn image_load_1d_1darray_2darray_3d_execute_and_clamp_oob() {
    let texel = |i: u32| {
        [
            0x3F80_0000 + i,
            0x4000_0000 + i,
            0x4040_0000 + i,
            0x4080_0000 + i,
        ]
    };
    let store = store_vec4_push10(8);

    // 1. 1D image_load (dim=0): contiguous (v2) and a16 (v2 low 16 bits).
    for (tag, a16, coord_val, x_limit) in [
        ("load_1d", false, 2u32, 4u32),
        ("load_1d_oob", false, 4, 4),
        ("load_1d_a16", true, 0xABCD_0001, 4),
    ] {
        let mut words = vec![0x7E04_02FF, coord_val]; // v2 = coord_val
        words.extend(image_load_inst(8, 2, 0, 0, false, a16));
        words.extend_from_slice(&store);
        let module = emit_compute(&build(&words, false), &no_io(), 12, [1, 1, 1]).expect(tag);
        dump_module(tag, &module.words);
        assert_eq!(
            module.texture,
            Some(TextureReflection {
                uses_storage_images: true,
                ..TextureReflection::image_only()
            })
        );
        let mut push = t_sharp(1, x_limit, 1, 0, 0).to_vec();
        push.extend([0, 0, 0x1000, 0]);
        let texels: Vec<[u32; 4]> = (0..x_limit).map(texel).collect();
        let mut env = interp::Env {
            push,
            sampled_1d: HashMap::from([(1, (x_limit, texels.clone()))]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let x = if a16 { coord_val & 0xFFFF } else { coord_val };
        let want = if x < x_limit {
            texels[x as usize]
        } else {
            [0; 4]
        };
        assert_eq!(
            [
                env.memory[&0x1000],
                env.memory[&0x1004],
                env.memory[&0x1008],
                env.memory[&0x100C]
            ],
            want,
            "{tag}"
        );
    }

    // 2. 1DArray image_load (dim=4): contiguous, NSA, a16, and base_array/last_array bounds.
    for (tag, x, slice, last_arr, base_arr, in_bounds) in [
        ("load_1da_in", 2u32, 1u32, 4u32, 2u32, true),
        ("load_1da_last", 3, 2, 4, 2, true),
        ("load_1da_oob_slice", 1, 3, 4, 2, false),
        ("load_1da_oob_x", 4, 0, 4, 2, false),
        ("load_1da_empty_view", 0, 0, 1, 3, false),
    ] {
        let mut words = vec![0x7E04_02FF, x, 0x7E06_02FF, slice]; // v2=x, v3=slice
        words.extend(image_load_inst(8, 2, 0, 4, true, false));
        words.extend_from_slice(&store);
        let module = emit_compute(&build(&words, false), &no_io(), 12, [1, 1, 1]).expect(tag);
        dump_module(tag, &module.words);
        let mut push = t_sharp(2, 4, 1, last_arr, base_arr).to_vec();
        push.extend([0, 0, 0x1000, 0]);
        let texels: Vec<[u32; 4]> = (0..12).map(texel).collect();
        let mut env = interp::Env {
            push,
            sampled_1d_array: HashMap::from([(2, (4, 3, texels.clone()))]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        let want = if in_bounds {
            texels[(slice * 4 + x) as usize]
        } else {
            [0; 4]
        };
        assert_eq!(
            [
                env.memory[&0x1000],
                env.memory[&0x1004],
                env.memory[&0x1008],
                env.memory[&0x100C]
            ],
            want,
            "{tag}"
        );
    }

    // 1DArray a16.
    let mut a16_1da = vec![0x7E04_02FF, 0x0002_0001];
    a16_1da.extend(image_load_inst(8, 2, 0, 4, false, true));
    a16_1da.extend_from_slice(&store);
    let m_a16_1da =
        emit_compute(&build(&a16_1da, false), &no_io(), 12, [1, 1, 1]).expect("a16 1da");
    dump_module("load_1da_a16", &m_a16_1da.words);
    let mut push = t_sharp(2, 4, 1, 2, 0).to_vec();
    push.extend([0, 0, 0x1000, 0]);
    let texels_1da: Vec<[u32; 4]> = (0..12).map(texel).collect();
    let mut env = interp::Env {
        push,
        sampled_1d_array: HashMap::from([(2, (4, 3, texels_1da.clone()))]),
        ..Default::default()
    };
    interp::run(&m_a16_1da.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x1000],
            env.memory[&0x1004],
            env.memory[&0x1008],
            env.memory[&0x100C]
        ],
        texels_1da[2 * 4 + 1]
    );

    // 3. 2DArray (dim=5) and 3D (dim=2) image_load: NSA, a16, and OOB clamping.
    for (tag, dim, nsa, a16, c0, c1, c2, oob) in [
        ("load_2da_nsa", 5u8, true, false, 1u32, 2u32, 1u32, false),
        ("load_2da_oob", 5, false, false, 1, 2, 2, true),
        (
            "load_2da_a16",
            5,
            false,
            true,
            0x0002_0001,
            0x9999_0001,
            0,
            false,
        ),
        ("load_3d_nsa", 2, true, false, 2, 1, 1, false),
        ("load_3d_oob", 2, false, false, 0, 0, 2, true),
        (
            "load_3d_a16",
            2,
            false,
            true,
            0x0001_0002,
            0x1234_0001,
            0,
            false,
        ),
    ] {
        let mut words = Vec::new();
        if nsa {
            words.extend([0x7E0E_02FF, c0, 0x7E06_02FF, c1, 0x7E12_02FF, c2]); // v7, v3, v9
            words.push(mimg_nsa_word0(0x000, u32::from(dim), 0xF, false, 1));
            words.push(mimg_word1(8, 7, 0, false));
            words.push(0x0000_0903);
        } else {
            words.extend([0x7E04_02FF, c0, 0x7E06_02FF, c1, 0x7E08_02FF, c2]);
            words.extend(image_load_inst(8, 2, 0, u32::from(dim), true, a16));
        }
        words.extend_from_slice(&store);
        let module = emit_compute(&build(&words, false), &no_io(), 12, [1, 1, 1]).expect(tag);
        dump_module(tag, &module.words);

        let (x, y, z) = if a16 {
            (c0 & 0xFFFF, c0 >> 16, c1 & 0xFFFF)
        } else {
            (c0, c1, c2)
        };
        let texels: Vec<[u32; 4]> = (0..(4 * 3 * 2)).map(texel).collect();
        let (last_or_depth, base_arr) = if dim == 5 { (2, 1) } else { (1, 0) };
        let mut push = t_sharp(4, 4, 3, last_or_depth, base_arr).to_vec();
        push.extend([0, 0, 0x1000, 0]);
        let mut env = interp::Env {
            push,
            ..Default::default()
        };
        if dim == 5 {
            env.sampled_2d_array.insert(4, (4, 3, 2, texels.clone()));
        } else {
            env.sampled_3d.insert(4, (4, 3, 2, texels.clone()));
        }
        interp::run(&module.words, &mut env);
        let want = if oob {
            [0; 4]
        } else {
            texels[((z * 3 + y) * 4 + x) as usize]
        };
        assert_eq!(
            [
                env.memory[&0x1000],
                env.memory[&0x1004],
                env.memory[&0x1008],
                env.memory[&0x100C]
            ],
            want,
            "{tag}"
        );
    }
}

#[test]
fn image_sample_1d_1darray_2darray_and_aliased_all_dims_execute() {
    let texel = |i: u32| {
        [
            0x3F00_0000 + i,
            0x3F80_0000 + i,
            0x4000_0000 + i,
            0x4040_0000,
        ]
    };
    let store = store_vec4_push10(8);

    // 1. 1D image_sample (dim=0) & image_sample_l (dim=0, explicit LOD=1.5).
    for (tag, op, lod_bits) in [
        ("sample_1d", 0x020u32, None),
        ("sample_1d_lz", 0x027, None),
        ("sample_1d_l", 0x024, Some(1.5f32.to_bits())),
    ] {
        let mut words = vec![0x7E04_02FF, 0.625f32.to_bits()]; // v2 = 0.625 -> x=2 of 4
        if let Some(lod) = lod_bits {
            words.extend([0x7E06_02FF, lod]);
        }
        words.push(mimg_word0_op(op, 0, 0xF, false));
        words.push(mimg_word1(8, 2, 0, false) | (2 << 21));
        words.extend_from_slice(&store);
        let m = emit_compute(&build(&words, false), &no_io(), 12, [1, 1, 1]).expect(tag);
        dump_module(tag, &m.words);
        let texels: Vec<[u32; 4]> = (0..4).map(texel).collect();
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0x8000_0FAC, 0, 0, 0, 0, 1, 0, 0x1000, 0],
            sampled_1d: HashMap::from([(1, (4, texels.clone()))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(
            [
                env.memory[&0x1000],
                env.memory[&0x1004],
                env.memory[&0x1008],
                env.memory[&0x100C]
            ],
            texels[2],
            "{tag}"
        );
        assert_eq!(env.last_lod, Some(lod_bits.map_or(0.0, f32::from_bits)));
    }

    // 2. 1DArray (dim=4) & 2DArray (dim=5) image_sample / image_sample_l (NSA + contiguous).
    let words_1da = [
        0x7E0E_02FF,
        0.375f32.to_bits(), // v7 = u = 0.375 -> x=1 of 4
        0x7E06_02FF,
        2.0f32.to_bits(), // v3 = layer = 2.0
        mimg_nsa_word0(0x020, 4, 0xF, false, 1),
        mimg_word1(8, 7, 0, false) | (2 << 21),
        0x0000_0003,
    ];
    let mut full_1da = words_1da.to_vec();
    full_1da.extend_from_slice(&store);
    let m_1da =
        emit_compute(&build(&full_1da, false), &no_io(), 12, [1, 1, 1]).expect("1da sample");
    dump_module("sample_1da_nsa", &m_1da.words);
    let texels_1da: Vec<[u32; 4]> = (0..12).map(texel).collect();
    let mut env = interp::Env {
        push: vec![2, 0, 0, 0xC000_0FAC, 0, 0, 0, 0, 1, 0, 0x1000, 0],
        sampled_1d_array: HashMap::from([(2, (4, 3, texels_1da.clone()))]),
        ..Default::default()
    };
    interp::run(&m_1da.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x1000],
            env.memory[&0x1004],
            env.memory[&0x1008],
            env.memory[&0x100C]
        ],
        texels_1da[2 * 4 + 1]
    );

    // 2DArray image_sample_l (dim=5) with explicit LOD=2.5 across Compute/Vertex/Fragment.
    let mut words_2da = vec![
        0x7E04_02FF,
        0.875f32.to_bits(), // v2 = u -> x=3
        0x7E06_02FF,
        0.625f32.to_bits(), // v3 = v -> y=2
        0x7E08_02FF,
        1.0f32.to_bits(), // v4 = layer -> 1
        0x7E0A_02FF,
        2.5f32.to_bits(), // v5 = lod = 2.5
        mimg_word0_op(0x024, 5, 0xF, false),
        mimg_word1(8, 2, 0, false) | (2 << 21),
    ];
    words_2da.extend_from_slice(&store);
    let prog_2da = build(&words_2da, false);
    let m_2da = emit_compute(&prog_2da, &no_io(), 12, [1, 1, 1]).expect("2da sample_l");
    dump_module("sample_2da_l", &m_2da.words);
    let texels_2da: Vec<[u32; 4]> = (0..32).map(texel).collect();
    let mut env = interp::Env {
        push: vec![3, 0, 0, 0xD000_0FAC, 0, 0, 0, 0, 1, 0, 0x1000, 0],
        sampled_2d_array: HashMap::from([(3, (4, 4, 2, texels_2da.clone()))]),
        ..Default::default()
    };
    interp::run(&m_2da.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x1000],
            env.memory[&0x1004],
            env.memory[&0x1008],
            env.memory[&0x100C]
        ],
        texels_2da[(1 * 4 + 2) * 4 + 3]
    );
    assert_eq!(env.last_lod, Some(2.5));

    // Also verify invalid coordinate counts are cleanly refused.
    let mut bad_1d = build(
        &[
            0x7E00_0280,
            mimg_word0_op(0x020, 0, 0xF, false),
            mimg_word1(4, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ],
        false,
    );
    if let Fields::Image { addr, .. } = &mut bad_1d.blocks[0].insts[1].fields {
        *addr = vec![
            crate::gfx10::Operand::Vector { reg: 0, dwords: 1 },
            crate::gfx10::Operand::Vector { reg: 1, dwords: 1 },
        ];
    }
    assert_eq!(image_refusal_for(&bad_1d, 12), "image address");
}

#[test]
fn image_store_1d_1darray_2darray_and_aliased_execute_with_guards() {
    // 1D (dim=0), 1DArray (dim=4, NSA), 2DArray (dim=5, a16) aliased in one module,
    // guarded by EXEC (v0 < 2).
    let mut words = vec![
        0x7E02_0300, // v1 = v0 (x)
        0x7E04_0281, // v2 = 1 (y or layer)
        0x7E06_0282, // v3 = 2 (layer for 2DArray)
        0x7E08_02FF,
        0x0001_0002, // v4 = (y=1 << 16) | x=2 (for a16 2DArray)
        0x7E0A_0281, // v5 = 1 (layer for a16 2DArray)
        0x7E10_02F2, // v8 = 1.0
        0x7E12_02F0, // v9 = 0.5
        0x7E14_0280, // v10 = 0.0
        0x7E16_02F4, // v11 = 2.0
        0x7DA8_0082, // v_cmpx_gt_u32 2, v0 (active iff v0 < 2)
    ];
    // 1D store: s[0:7], addr v1
    words.extend(image_store_inst(8, 1, 0, 0, true, false));
    // 1DArray store (NSA): s[0:7], addr [v1, v2]
    words.extend([
        mimg_nsa_word0(0x008, 4, 0xF, true, 1),
        mimg_word1(8, 1, 0, false),
        0x0000_0002,
    ]);
    // 2DArray store (a16): s[0:7], addr v[4:5]
    words.extend(image_store_inst(8, 4, 0, 5, true, true));
    words.push(0xBF81_0000);

    let program = build(&words, false);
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
    let module = emit_compute(&program, &io, 8, [4, 1, 1]).expect("aliased 1D/1DA/2DA store");
    dump_module("store_1d_1da_2da_aliased", &module.words);
    assert_eq!(module.texture, Some(TextureReflection::storage_only()));

    let mut w1d = Vec::new();
    let mut w1da = Vec::new();
    let mut w2da = Vec::new();
    for tid in 0..4 {
        let mut env = interp::Env {
            push: vec![5, 0, 0, 0x9000_0FAC, 0, 0, 0, 0],
            local_id: [tid, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        w1d.extend(env.writes_1d);
        w1da.extend(env.writes_1d_array);
        w2da.extend(env.writes_2d_array);
    }
    let want_texel = [1.0f32.to_bits(), 0.5f32.to_bits(), 0, 2.0f32.to_bits()];
    assert_eq!(w1d, vec![(5, 0, want_texel), (5, 1, want_texel)]);
    assert_eq!(w1da, vec![(5, 0, 1, want_texel), (5, 1, 1, want_texel)]);
    assert_eq!(
        w2da,
        vec![(5, 2, 1, 1, want_texel), (5, 2, 1, 1, want_texel)]
    );

    // Slot 0 must never be indexed or written.
    for tid in 0..4 {
        let mut env = interp::Env {
            push: vec![0; 8],
            local_id: [tid, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        assert!(env.writes_1d.is_empty());
        assert!(env.writes_1d_array.is_empty());
        assert!(env.writes_2d_array.is_empty());
    }
}

#[test]
fn demo_dimension_programs_mirror_and_execute() {
    use crate::spirv::{RootBlock, RootShape, SgprBinding, emit_compute_root};

    // Mirrors `LOAD_DIMS_PROGRAM` in `crates/gantry-host/src/bin/texload.rs`.
    const LOAD_DIMS_PROGRAM: [u32; 32] = [
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0203, // s_load_dwordx8 s[8:15], s[6:7], 0
        0xFA00_0000,
        0xF40C_0403, // s_load_dwordx8 s[16:23], s[6:7], 32
        0xFA00_0020,
        0xF40C_0603, // s_load_dwordx8 s[24:31], s[6:7], 64
        0xFA00_0040,
        0xF40C_0803, // s_load_dwordx8 s[32:39], s[6:7], 96
        0xFA00_0060,
        0xF408_0A03, // s_load_dwordx4 s[40:43], s[6:7], 128
        0xFA00_0080,
        0xE038_2000, // buffer_load_dwordx4 v[4:7], v0, s[40:43], null idxen
        0x7D0A_0400,
        0xF000_0F00, // image_load v[8:11], v4, s[8:15] dmask:0xf dim:1D
        0x0002_0804,
        0xF000_0F20, // image_load v[12:15], v[4:5], s[16:23] dmask:0xf dim:1D_ARRAY
        0x0004_0C04,
        0xF000_0F28, // image_load v[16:19], v[4:6], s[24:31] dmask:0xf dim:2D_ARRAY
        0x0006_1004,
        0xF000_0F10, // image_load v[20:23], v[4:6], s[32:39] dmask:0xf dim:3D
        0x0008_1404,
        0x3402_0086, // v_lshlrev_b32 v1, 6, v0
        0xE078_1000, // buffer_store_dwordx4 v[8:11], v1, s[0:3], null offen offset:0
        0x7D00_0801,
        0xE078_1010, // buffer_store_dwordx4 v[12:15], v1, s[0:3], null offen offset:16
        0x7D00_0C01,
        0xE078_1020, // buffer_store_dwordx4 v[16:19], v1, s[0:3], null offen offset:32
        0x7D00_1001,
        0xE078_1030, // buffer_store_dwordx4 v[20:23], v1, s[0:3], null offen offset:48
        0x7D00_1401,
        0xBF81_0000, // s_endpgm
    ];

    // Mirrors `SAMPLED_DIMS_ROOT_PROGRAM` in `crates/gantry-host/src/bin/texsample.rs`.
    const SAMPLED_DIMS_ROOT_PROGRAM: [u32; 30] = [
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0203, // s_load_dwordx8 s[8:15], s[6:7], 0
        0xFA00_0000,
        0xF40C_0403, // s_load_dwordx8 s[16:23], s[6:7], 32
        0xFA00_0020,
        0xF40C_0603, // s_load_dwordx8 s[24:31], s[6:7], 64
        0xFA00_0040,
        0xF408_0803, // s_load_dwordx4 s[32:35], s[6:7], 96
        0xFA00_0060,
        0xBEA8_0305, // s_mov_b32 s40, s5
        0xBEA9_0380, // s_mov_b32 s41, 0
        0xF408_0914, // s_load_dwordx4 s[36:39], s[40:41], null
        0xFA00_0000,
        0xE038_2000, // buffer_load_dwordx4 v[4:7], v0, s[32:35], null idxen
        0x7D08_0400,
        0xF080_0F00, // image_sample v[8:11], v4, s[8:15], s[36:39] dmask:0xf dim:1D
        0x0122_0804,
        0xF080_0F20, // image_sample v[12:15], v[4:5], s[16:23], s[36:39] dmask:0xf dim:1D_ARRAY
        0x0124_0C04,
        0xF080_0F28, // image_sample v[16:19], v[4:6], s[24:31], s[36:39] dmask:0xf dim:2D_ARRAY
        0x0126_1004,
        0x3402_0086, // v_lshlrev_b32 v1, 6, v0
        0xE078_1000, // buffer_store_dwordx4 v[8:11], v1, s[0:3], null offen offset:0
        0x7D00_0801,
        0xE078_1010, // buffer_store_dwordx4 v[12:15], v1, s[0:3], null offen offset:16
        0x7D00_0C01,
        0xE078_1020, // buffer_store_dwordx4 v[16:19], v1, s[0:3], null offen offset:32
        0x7D00_1001,
        0xBF81_0000, // s_endpgm
    ];

    // Mirrors `STORE_DIMS_PROGRAM` in `crates/gantry-host/src/bin/texstore.rs`.
    const STORE_DIMS_PROGRAM: [u32; 27] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0
        0xFA00_0000,
        0xF40C_0402, // s_load_dwordx8 s[16:23], s[4:5], 32
        0xFA00_0020,
        0xF40C_0602, // s_load_dwordx8 s[24:31], s[4:5], 64
        0xFA00_0040,
        0x7E10_0D00, // v_cvt_f32_u32 v8, v0
        0x1010_10FF, // v_mul_f32 v8, 0.25, v8
        0x3E80_0000,
        0x7E12_0D01, // v_cvt_f32_u32 v9, v1
        0x1012_12FF, // v_mul_f32 v9, 0.25, v9
        0x3E80_0000,
        0x7E14_0D02, // v_cvt_f32_u32 v10, v2
        0x1014_14F0, // v_mul_f32 v10, 0.5, v10
        0x7E16_02F2, // v_mov_b32 v11, 1.0
        0xF020_1F28, // image_store v[8:11], v[0:2], s[24:31] dmask:0xf dim:2D_ARRAY unorm:1
        0x0006_0800,
        0x7DA4_0480, // v_cmpx_eq_u32 0, v2
        0x7DA8_0283, // v_cmpx_gt_u32 3, v1
        0xF020_1F20, // image_store v[8:11], v[0:1], s[16:23] dmask:0xf dim:1D_ARRAY unorm:1
        0x0004_0800,
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1
        0xF020_1F00, // image_store v[8:11], v0, s[8:15] dmask:0xf dim:1D unorm:1
        0x0002_0800,
        0xBF81_0000, // s_endpgm
    ];

    let texel = |i: u32| {
        [
            0x3F80_0000 + i,
            0x4000_0000 + i,
            0x4040_0000 + i,
            0x4080_0000 + i,
        ]
    };
    let write_words = |mem: &mut HashMap<u64, u32>, base: u64, words: &[u32]| {
        for (i, &w) in words.iter().enumerate() {
            mem.insert(base + (i as u64) * 4, w);
        }
    };
    let t_words = |slot: u32, w: u32, h: u32, d: u32| -> [u32; 8] {
        [
            slot,
            ((w - 1) & 3) << 30,
            (((w - 1) >> 2) & 0xFFF) | ((h - 1) << 14),
            0x9000_0FAC,
            d - 1,
            0,
            0,
            0,
        ]
    };

    // 1. LOAD_DIMS_PROGRAM (emit_compute_root + interp::run).
    let load_prog = build(&LOAD_DIMS_PROGRAM, false);
    let load_v0 = load_prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
        .expect("load_dims v0");
    let load_io = Io {
        inputs: vec![(load_v0, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let load_root =
        RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false).expect("load root");
    let load_binds = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let load_mod = emit_compute_root(&load_prog, &load_io, &load_root, &load_binds, [6, 1, 1], 0)
        .expect("emit load_dims");
    dump_module("demo_load_dims", &load_mod.words);
    assert_eq!(
        load_mod.texture,
        Some(TextureReflection {
            uses_storage_images: true,
            ..TextureReflection::image_only()
        })
    );
    {
        let mut memory = HashMap::new();
        let table = 0x1000u64;
        let coords = 0x2000u64;
        let out = 0x3000u64;
        write_words(&mut memory, table, &t_words(1, 4, 1, 1));
        write_words(&mut memory, table + 32, &t_words(2, 4, 1, 3));
        write_words(&mut memory, table + 64, &t_words(3, 4, 4, 2));
        write_words(&mut memory, table + 96, &t_words(4, 4, 4, 3));
        // Structured coord V#: stride = 16, num_records = 2
        write_words(&mut memory, table + 128, &[coords as u32, 16 << 16, 2, 0]);
        write_words(&mut memory, coords, &[2, 1, 1, 0]); // thread 0: in-bounds
        write_words(&mut memory, coords + 16, &[5, 3, 3, 0]); // thread 1: OOB -> 0
        let t1d: Vec<[u32; 4]> = (0..4).map(texel).collect();
        let t1da: Vec<[u32; 4]> = (10..22).map(texel).collect();
        let t2da: Vec<[u32; 4]> = (30..62).map(texel).collect();
        let t3d: Vec<[u32; 4]> = (70..118).map(texel).collect();
        for tid in 0..2u32 {
            let mut env = interp::Env {
                push: vec![out as u32, 0, 128, 0, table as u32, 0],
                local_id: [tid, 0, 0],
                memory: memory.clone(),
                sampled_1d: HashMap::from([(1, (4, t1d.clone()))]),
                sampled_1d_array: HashMap::from([(2, (4, 3, t1da.clone()))]),
                sampled_2d_array: HashMap::from([(3, (4, 4, 2, t2da.clone()))]),
                sampled_3d: HashMap::from([(4, (4, 4, 3, t3d.clone()))]),
                ..Default::default()
            };
            interp::run(&load_mod.words, &mut env);
            let base = out + u64::from(tid) * 64;
            let read4 = |off: u64| {
                [
                    env.memory[&(base + off)],
                    env.memory[&(base + off + 4)],
                    env.memory[&(base + off + 8)],
                    env.memory[&(base + off + 12)],
                ]
            };
            if tid == 0 {
                assert_eq!(read4(0), t1d[2]);
                assert_eq!(read4(16), t1da[4 + 2]);
                assert_eq!(read4(32), t2da[(1 * 4 + 1) * 4 + 2]);
                assert_eq!(read4(48), t3d[(1 * 4 + 1) * 4 + 2]);
            } else {
                assert_eq!(read4(0), [0; 4]);
                assert_eq!(read4(16), [0; 4]);
                assert_eq!(read4(32), [0; 4]);
                assert_eq!(read4(48), [0; 4]);
            }
        }
    }

    // 2. SAMPLED_DIMS_ROOT_PROGRAM (emit_compute_root + interp::run).
    let samp_prog = build(&SAMPLED_DIMS_ROOT_PROGRAM, false);
    let samp_v0 = samp_prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
        .expect("sampled_dims v0");
    let samp_io = Io {
        inputs: vec![(samp_v0, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let samp_root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true)
        .expect("sampled root");
    let samp_binds = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (5, SgprBinding::SamplerTablePtr32),
    ];
    let samp_mod = emit_compute_root(&samp_prog, &samp_io, &samp_root, &samp_binds, [6, 1, 1], 0)
        .expect("emit sampled_dims");
    dump_module("demo_sampled_dims", &samp_mod.words);
    assert_eq!(
        samp_mod.texture,
        Some(TextureReflection::image_and_sampler())
    );
    {
        let mut memory = HashMap::new();
        let table = 0x1000u64;
        let samp_table = 0x1800u64;
        let coords = 0x2000u64;
        let out = 0x3000u64;
        write_words(&mut memory, table, &t_words(1, 4, 1, 1));
        write_words(&mut memory, table + 32, &t_words(2, 4, 1, 3));
        write_words(&mut memory, table + 64, &t_words(3, 4, 4, 2));
        write_words(&mut memory, table + 96, &[coords as u32, 16 << 16, 1, 0]);
        write_words(&mut memory, samp_table, &[1, 0, 0, 0]);
        // u=0.625 (x=2), v/layer=1.0 (y=3 / layer=1), slice=1.0
        write_words(
            &mut memory,
            coords,
            &[0.625f32.to_bits(), 0.375f32.to_bits(), 1.0f32.to_bits(), 0],
        );
        let t1d: Vec<[u32; 4]> = (0..4).map(texel).collect();
        let t1da: Vec<[u32; 4]> = (10..22).map(texel).collect();
        let t2da: Vec<[u32; 4]> = (30..62).map(texel).collect();
        let mut env = interp::Env {
            push: vec![out as u32, 0, 64, 0, table as u32, 0, samp_table as u32, 0],
            local_id: [0, 0, 0],
            memory,
            sampled_1d: HashMap::from([(1, (4, t1d.clone()))]),
            sampled_1d_array: HashMap::from([(2, (4, 3, t1da.clone()))]),
            sampled_2d_array: HashMap::from([(3, (4, 4, 2, t2da.clone()))]),
            ..Default::default()
        };
        interp::run(&samp_mod.words, &mut env);
        let read4 = |off: u64| {
            [
                env.memory[&(out + off)],
                env.memory[&(out + off + 4)],
                env.memory[&(out + off + 8)],
                env.memory[&(out + off + 12)],
            ]
        };
        assert_eq!(read4(0), t1d[2]);
        assert_eq!(read4(16), t1da[2]); // layer round(0.375) = 0, x = 2
        assert_eq!(read4(32), t2da[(1 * 4 + 1) * 4 + 2]); // layer 1, y = 1, x = 2
    }

    // 3. STORE_DIMS_PROGRAM (emit_compute_root + interp::run).
    let store_prog = build(&STORE_DIMS_PROGRAM, false);
    let inp = |reg: Reg| {
        store_prog
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .expect("store_dims input")
    };
    let store_io = Io {
        inputs: vec![
            (inp(Reg::V(0)), crate::io::Input::ThreadIdInGroup(0)),
            (inp(Reg::V(1)), crate::io::Input::ThreadIdInGroup(1)),
            (inp(Reg::V(2)), crate::io::Input::ThreadIdInGroup(2)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let store_root = RootBlock::layout(&[RootShape::Table(1)], false).expect("store root");
    let store_binds = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let store_mod = emit_compute_root(
        &store_prog,
        &store_io,
        &store_root,
        &store_binds,
        [4, 4, 2],
        0,
    )
    .expect("emit store_dims");
    dump_module("demo_store_dims", &store_mod.words);
    assert_eq!(store_mod.texture, Some(TextureReflection::storage_only()));
    {
        let mut memory = HashMap::new();
        let table = 0x1000u64;
        write_words(&mut memory, table, &t_words(5, 4, 1, 1));
        write_words(&mut memory, table + 32, &t_words(6, 4, 1, 3));
        write_words(&mut memory, table + 64, &t_words(7, 4, 4, 2));
        // Thread (2, 0, 0) writes all 3 targets; (2, 1, 0) writes 2DArray + 1DArray; (2, 1, 1) writes 2DArray only.
        for &(x, y, z, w1d, w1da) in &[
            (2u32, 0u32, 0u32, true, true),
            (2, 1, 0, false, true),
            (2, 1, 1, false, false),
        ] {
            let mut env = interp::Env {
                push: vec![table as u32, 0],
                local_id: [x, y, z],
                memory: memory.clone(),
                ..Default::default()
            };
            interp::run(&store_mod.words, &mut env);
            let want = [
                (x as f32 * 0.25).to_bits(),
                (y as f32 * 0.25).to_bits(),
                (z as f32 * 0.5).to_bits(),
                1.0f32.to_bits(),
            ];
            assert_eq!(env.writes_2d_array, vec![(7, x, y, z, want)]);
            assert_eq!(
                env.writes_1d_array,
                if w1da { vec![(6, x, y, want)] } else { vec![] }
            );
            assert_eq!(env.writes_1d, if w1d { vec![(5, x, want)] } else { vec![] });
        }
    }
}

#[test]
fn cube_and_cube_array_sampling_reconstructs_all_6_faces_and_slices() {
    // Pipeline: v_cubeid/sc/tc/ma + v_rcp + 1.5 bias round-trip into image_sample_l (dim=3),
    // plus direct CubeArray (TYPE=13) slice sampling + image_get_resinfo (dim=3).
    const fn vop3(op: u32, vdst: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
        [0xD400_0000 | (op << 16) | vdst, (s2 << 18) | (s1 << 9) | s0]
    }
    const fn vop3_abs(op: u32, vdst: u32, s0: u32) -> [u32; 2] {
        [0xD400_0100 | (op << 16) | vdst, s0]
    }
    let texel = |n: u32| [n, n + 1, n + 2, n + 3];
    let cube_texels: Vec<[u32; 4]> = (0..(6 * 4 * 4)).map(texel).collect();
    let cube_arr_texels: Vec<[u32; 4]> = (1000..(1000 + 2 * 6 * 4 * 4)).map(texel).collect();

    // Directions pointing cleanly into unique texels across all 6 faces (+X, -X, +Y, -Y, +Z, -Z):
    // Choosing (u, v) = (-0.25, +0.25) -> x = floor(0.375 * 4) = 1, y = floor(0.625 * 4) = 2.
    let dirs = [
        (4.0f32, -1.0f32, 1.0f32),   // +X: u=-1/4=-0.25, v=1/4=+0.25
        (-4.0f32, -1.0f32, -1.0f32), // -X: u=-1/4=-0.25, v=1/4=+0.25
        (-1.0f32, 4.0f32, 1.0f32),   // +Y: u=-0.25, v=+0.25
        (-1.0f32, -4.0f32, -1.0f32), // -Y: u=-0.25, v=+0.25
        (-1.0f32, -1.0f32, 4.0f32),  // +Z: u=-0.25, v=+0.25
        (1.0f32, -1.0f32, -4.0f32),  // -Z: u=-0.25, v=+0.25
    ];

    // Push SGPRs: s[0:7] = Cube T# (TYPE=11), s[8:11] = S#, s[12:19] = CubeArray T# (TYPE=13),
    // s[20:21] = output pointer.
    let mut w = Vec::new();
    let mov_f = |w: &mut Vec<u32>, vreg: u32, val: f32| {
        w.extend([
            (0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF,
            val.to_bits(),
        ]);
    };
    let store_v4 = |w: &mut Vec<u32>, src: u32, byte_off: u32| {
        w.extend([
            0x7E00_02FF,
            byte_off,
            0xDC70_8000,
            (src << 8) | (20 << 16), // s[20:21]
        ]);
    };

    // For each direction: compute s = cubesc * rcp(|cubema|) + 1.5, t = cubetc * rcp(|cubema|) + 1.5,
    // face = cubeid, then sample Cube T# s[0:7] with image_sample_l (v[20:23]).
    for (idx, &(dx, dy, dz)) in dirs.iter().enumerate() {
        mov_f(&mut w, 1, dx);
        mov_f(&mut w, 2, dy);
        mov_f(&mut w, 3, dz);
        w.extend(vop3(0x145, 4, 257, 258, 259)); // v4 = sc
        w.extend(vop3(0x146, 5, 257, 258, 259)); // v5 = tc
        w.extend(vop3(0x147, 6, 257, 258, 259)); // v6 = ma
        w.extend(vop3_abs(0x1AA, 6, 262)); // v6 = rcp(|ma|) (VOP3 v_rcp_f32 abs(v6))
        // v10 = s = v_fma_f32(v4, v6, 1.5)
        mov_f(&mut w, 14, 1.5);
        w.extend(vop3(0x14B, 10, 260, 262, 270)); // v10 = s
        w.extend(vop3(0x14B, 11, 261, 262, 270)); // v11 = t
        w.extend(vop3(0x144, 12, 257, 258, 259)); // v12 = face_id
        mov_f(&mut w, 13, 0.0); // v13 = lod
        w.extend([
            mimg_word0_op(0x024, 3, 0xF, false),
            mimg_word1(16, 10, 0, false) | (2 << 21), // s[0:7], s[8:11], v[10:13] -> v[16:19]
        ]);
        for ch in 0..4u32 {
            store_v4(&mut w, 16 + ch, (idx as u32 * 4 + ch) * 4);
        }
    }
    // CubeArray sample at slice=1, face=2 (+Y), u=-0.25 (s=1.375), v=+0.25 (t=1.625) -> face_id = 8*1 + 2 = 10.0
    mov_f(&mut w, 10, 1.375);
    mov_f(&mut w, 11, 1.625);
    mov_f(&mut w, 12, 10.0);
    mov_f(&mut w, 13, 0.0);
    w.extend([
        mimg_word0_op(0x024, 3, 0xF, false),
        mimg_word1(16, 10, 12, false) | (2 << 21), // s[12:19], s[8:11]
    ]);
    for ch in 0..4u32 {
        store_v4(&mut w, 16 + ch, (24 + ch) * 4);
    }
    // Cube resinfo + CubeArray resinfo (mip 0)
    w.push(0x7E14_0280); // v10 = 0
    w.extend([
        mimg_word0_op(0x00e, 3, 0xF, false),
        mimg_word1(16, 10, 0, false),
    ]);
    for ch in 0..4u32 {
        store_v4(&mut w, 16 + ch, (28 + ch) * 4);
    }
    w.extend([
        mimg_word0_op(0x00e, 3, 0xF, false),
        mimg_word1(16, 10, 12, false),
    ]);
    for ch in 0..4u32 {
        store_v4(&mut w, 16 + ch, (32 + ch) * 4);
    }
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 22, [1, 1, 1]).expect("emit cube");
    dump_module("cube_round_trip", &module.words);

    let mut env = interp::Env {
        push: vec![
            1,
            0,
            0,
            11 << 28,
            0,
            0,
            0,
            0, // s[0:7] Cube slot 1 (TYPE=11)
            2,
            0,
            0,
            0, // s[8:11] Sampler slot 2
            3,
            0,
            0,
            13 << 28,
            11,
            0,
            0,
            0, // s[12:19] CubeArray slot 3 (TYPE=13, 2 cubes = 12 layers)
            0x2000,
            0, // s[20:21] OUT
        ],
        sampled_cube: HashMap::from([(1, (4, 3, cube_texels.clone()))]),
        sampled_cube_array: HashMap::from([(3, (4, 2, 2, cube_arr_texels.clone()))]),
        mip_levels: HashMap::from([(1, 3), (3, 2)]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);

    for face in 0..6u32 {
        let got = [
            env.memory[&(0x2000 + u64::from(face * 16))],
            env.memory[&(0x2000 + u64::from(face * 16 + 4))],
            env.memory[&(0x2000 + u64::from(face * 16 + 8))],
            env.memory[&(0x2000 + u64::from(face * 16 + 12))],
        ];
        assert_eq!(
            got,
            cube_texels[((face * 4 + 2) * 4 + 1) as usize],
            "face {face}"
        );
    }
    let got_arr = [
        env.memory[&(0x2000 + 24 * 4)],
        env.memory[&(0x2000 + 25 * 4)],
        env.memory[&(0x2000 + 26 * 4)],
        env.memory[&(0x2000 + 27 * 4)],
    ];
    assert_eq!(
        got_arr,
        cube_arr_texels[(((1 * 6 + 2) * 4 + 2) * 4 + 1) as usize]
    );
    let cube_info = [
        env.memory[&(0x2000 + 28 * 4)],
        env.memory[&(0x2000 + 29 * 4)],
        env.memory[&(0x2000 + 30 * 4)],
        env.memory[&(0x2000 + 31 * 4)],
    ];
    assert_eq!(cube_info, [4, 4, 6, 3]);
    let arr_info = [
        env.memory[&(0x2000 + 32 * 4)],
        env.memory[&(0x2000 + 33 * 4)],
        env.memory[&(0x2000 + 34 * 4)],
        env.memory[&(0x2000 + 35 * 4)],
    ];
    assert_eq!(arr_info, [4, 4, 12, 2]);
}

#[test]
fn image_sample_gather_query_mip_and_atomics_execute_and_guard() {
    // 1. Test Fragment implicit-LOD ops: image_sample_b_cl_o, image_sample_c_b, image_get_lod.
    let frag_words = [
        // v1 = packed offset (-1, +2) -> 0x3F | (2 << 8) = 0x023F
        0x7E02_02FF,
        0x0000_023F,
        // v2 = bias (0.5), v3 = u (0.375 -> x=1, + (-1) = 0), v4 = v (0.125 -> y=0, + 2 = 2), v5 = min_lod (0.25)
        0x7E04_02FF,
        0.5f32.to_bits(),
        0x7E06_02FF,
        0.375f32.to_bits(),
        0x7E08_02FF,
        0.125f32.to_bits(),
        0x7E0A_02FF,
        0.25f32.to_bits(),
        // image_sample_b_cl_o (0x036) v[10:13], v[1:5], s[0:7], s[8:11] dmask:0xf dim:2D
        mimg_word0_op(0x036, 1, 0xF, false),
        mimg_word1(10, 1, 0, false) | (2 << 21),
        // image_get_lod (0x060) v[14:15], v[3:4], s[0:7], s[8:11] dmask:0x3 dim:2D
        mimg_word0_op(0x060, 1, 0x3, false),
        mimg_word1(14, 3, 0, false) | (2 << 21),
        // image_sample_c_lz (0x02f) v16, v[1:3], s[0:7], s[8:11] dmask:0x4 dim:2D (lowest active ch=2)
        // v2=bias unused -> use v1=dref(0.25), v2=u(0.375), v3=v(0.625)
        0x7E02_02FF,
        0.25f32.to_bits(),
        0x7E04_02FF,
        0.375f32.to_bits(),
        0x7E06_02FF,
        0.625f32.to_bits(),
        mimg_word0_op(0x02f, 1, 0x4, false),
        mimg_word1(16, 1, 0, false) | (2 << 21),
        // Export color target 0: mrtz/exp0 <- (v10, v14, v15, v16)
        0xF800_000F,
        (16 << 24) | (15 << 16) | (14 << 8) | 10,
        0xBF81_0000,
    ];
    let frag_prog = build(&frag_words, false);
    let frag_io = no_io();
    let frag_root = RootBlock::layout(&[RootShape::Constants(14)], false).unwrap();
    let frag_binds: Vec<_> = (0..14u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();
    let frag_mod =
        emit_fragment_root(&frag_prog, &frag_io, &frag_root, &frag_binds).expect("emit frag");
    dump_module("frag_sample_b_cl_o_get_lod", &frag_mod.words);
    {
        let mut tex2d = vec![[0u32; 4]; 16];
        tex2d[2 * 4 + 0] = [0.75f32.to_bits(), 0, 0, 0];
        tex2d[2 * 4 + 1] = [0.5f32.to_bits(), 0, 0, 0]; // 0.25 < 0.5 -> dref = 1.0
        let mut env = interp::Env {
            push: vec![1, 0, 0, 9 << 28, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0],
            sampled_2d: HashMap::from([(1, (4, 4, tex2d))]),
            query_lod: HashMap::from([(2, (1.25, 1.75))]),
            ..Default::default()
        };
        interp::run(&frag_mod.words, &mut env);
        assert_eq!(env.last_bias, Some(0.5));
        assert_eq!(env.last_min_lod, Some(0.25));
        assert_eq!(env.last_offset, Some(vec![-1, 2]));
        assert_eq!(env.outputs[&0][0], 0.75f32.to_bits());
        assert_eq!(env.outputs[&0][1], 1.25f32.to_bits());
        assert_eq!(env.outputs[&0][2], 1.75f32.to_bits());
        assert_eq!(env.outputs[&0][3], 1.0f32.to_bits());
    }

    // 2. Compute: image_gather4 (dmask 0x2 = G channel) + const offset (1,1) + image_gather4_c_o + image_load_mip + image_get_resinfo + image_atomic_add/cmpswap (glc=1 & glc=0).
    let mut cw = Vec::new();
    let mov_u = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let store_u = |w: &mut Vec<u32>, src: u32, byte_off: u32| {
        w.extend([
            0x7E06_02FF,
            byte_off,
            0xDC70_8000,
            (src << 8) | (12 << 16) | 3, // s[12:13], addr=v3
        ]);
    };
    mov_u(&mut cw, 1, 0x0101); // static constant offset (+1, +1) -> ConstOffset
    mov_u(&mut cw, 2, 0.25f32.to_bits()); // u = 0.25 (pixel 0.5)
    mov_u(&mut cw, 3, 0.25f32.to_bits()); // v = 0.25 (pixel 0.5)
    // image_gather4_o (0x050) v[20:23], v[1:3], s[0:7], s[8:11] dmask:0x2 dim:2D
    cw.extend([
        mimg_word0_op(0x050, 1, 0x2, false),
        mimg_word1(20, 1, 0, false) | (2 << 21),
    ]);
    for i in 0..4u32 {
        store_u(&mut cw, 20 + i, i * 4);
    }
    // image_gather4_c_o (0x058) with const offset (v4=0, v5=dref 0.5, v6=0.25, v7=0.25) -> dmask:0x1 -> v[20:23]
    mov_u(&mut cw, 4, 0);
    mov_u(&mut cw, 5, 0.5f32.to_bits());
    mov_u(&mut cw, 6, 0.25f32.to_bits());
    mov_u(&mut cw, 7, 0.25f32.to_bits());
    cw.extend([
        mimg_word0_op(0x058, 1, 0x1, false),
        mimg_word1(20, 4, 0, false) | (2 << 21),
    ]);
    for i in 0..4u32 {
        store_u(&mut cw, 20 + i, (4 + i) * 4);
    }
    // image_load_mip (0x001) at (x=1, y=0, mip=1) -> v[20:23]
    mov_u(&mut cw, 4, 1);
    mov_u(&mut cw, 5, 0);
    mov_u(&mut cw, 6, 1);
    cw.extend([
        mimg_word0_op(0x001, 1, 0xF, false),
        mimg_word1(20, 4, 0, false),
    ]);
    for i in 0..4u32 {
        store_u(&mut cw, 20 + i, (8 + i) * 4);
    }
    // image_get_resinfo (0x00e) at mip=1 -> v[20:23]
    mov_u(&mut cw, 4, 1);
    cw.extend([
        mimg_word0_op(0x00e, 1, 0xF, false),
        mimg_word1(20, 4, 0, false),
    ]);
    for i in 0..4u32 {
        store_u(&mut cw, 20 + i, (12 + i) * 4);
    }
    // image_atomic_add (0x011) glc=1 at (2, 3), vdata=v24 (7) -> returns old in v24
    mov_u(&mut cw, 4, 2);
    mov_u(&mut cw, 5, 3);
    mov_u(&mut cw, 24, 7);
    cw.extend([
        mimg_word0_op(0x011, 1, 0x1, false) | (1 << 13), // glc=1
        mimg_word1(24, 4, 0, false),
    ]);
    store_u(&mut cw, 24, 16 * 4);
    // image_atomic_cmpswap (0x010) glc=1 dmask=0x3 at (2, 3): v25=src(99), v26=cmp(17) -> returns old(17) in v25
    mov_u(&mut cw, 25, 99);
    mov_u(&mut cw, 26, 17);
    cw.extend([
        mimg_word0_op(0x010, 1, 0x3, false) | (1 << 13), // glc=1
        mimg_word1(25, 4, 0, false),
    ]);
    store_u(&mut cw, 25, 17 * 4);
    // Guarded atomic: v_cmpx_gt_u32 1, v0 (active iff v0 < 1 -> thread 0 active; thread 1 skips!)
    cw.push(0x7DA8_0081); // v_cmpx_gt_u32 1, v0
    mov_u(&mut cw, 27, 5);
    cw.extend([
        mimg_word0_op(0x011, 1, 0x1, false), // glc=0
        mimg_word1(27, 4, 0, false),
    ]);
    cw.push(0xBF81_0000);

    let cp = build(&cw, false);
    let tid = cp
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .unwrap();
    let cio = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let cm = emit_compute(&cp, &cio, 14, [2, 1, 1]).expect("emit compute mimg");
    dump_module("compute_mimg_sweep", &cm.words);
    {
        let mut mip0 = Vec::with_capacity(16);
        for i in 0..16u32 {
            let f = (i as f32) / 16.0;
            mip0.push([f.to_bits(), i + 10, 0, 0]);
        }
        let mip1 = vec![
            [100, 101, 102, 103],
            [110, 111, 112, 113],
            [120, 121, 122, 123],
            [130, 131, 132, 133],
        ];
        let mut env = interp::Env {
            push: vec![1, 0, 0, 9 << 28, 0, 0, 0, 0, 2, 0, 0, 0, 0x3000, 0],
            local_id: [0, 0, 0],
            sampled_2d: HashMap::from([(1, (4, 4, mip0))]),
            sampled_mips: HashMap::from([((1, 1), (2, 2, 1, mip1.clone()))]),
            mip_levels: HashMap::from([(1, 2)]),
            storage_atomic: HashMap::from([((1, vec![2, 3]), 10)]),
            ..Default::default()
        };
        interp::run(&cm.words, &mut env);
        // Gather4_o(dmask=0x2, offset=(1,1)): 2x2 around (1,1)->[(1,2),(2,2),(2,1),(1,1)] G channels
        assert_eq!(
            [
                env.memory[&0x3000],
                env.memory[&0x3004],
                env.memory[&0x3008],
                env.memory[&0x300C]
            ],
            [19, 20, 16, 15]
        );
        // Gather4_c_o(dref=0.5, offset=(0,0)): texels (0,1)=4/16, (1,1)=5/16, (1,0)=1/16, (0,0)=0/16 -> all < 0.5 -> all 0.0
        for off in 0..4u64 {
            assert_eq!(env.memory[&(0x3010 + off * 4)], 0.0f32.to_bits());
        }
        // image_load_mip(1, 0, mip=1)
        assert_eq!(
            [
                env.memory[&0x3020],
                env.memory[&0x3024],
                env.memory[&0x3028],
                env.memory[&0x302C]
            ],
            mip1[1]
        );
        // image_get_resinfo(mip=1) -> (2, 2, 0, 2)
        assert_eq!(
            [
                env.memory[&0x3030],
                env.memory[&0x3034],
                env.memory[&0x3038],
                env.memory[&0x303C]
            ],
            [2, 2, 0, 2]
        );
        // Atomic add (10 + 7 = 17, returned 10), cmpswap (17 == 17 -> 99, returned 17), thread 0 add 5 -> 104
        assert_eq!(env.memory[&0x3040], 10);
        assert_eq!(env.memory[&0x3044], 17);
        assert_eq!(env.storage_atomic[&(1, vec![2, 3])], 104);

        // Thread 1 (masked out at final atomic add): storage_atomic stays 104 if re-run from 10!
        let mut env1 = interp::Env {
            push: vec![1, 0, 0, 9 << 28, 0, 0, 0, 0, 2, 0, 0, 0, 0x3000, 0],
            local_id: [1, 0, 0],
            sampled_2d: env.sampled_2d.clone(),
            sampled_mips: env.sampled_mips.clone(),
            mip_levels: env.mip_levels.clone(),
            storage_atomic: HashMap::from([((1, vec![2, 3]), 10)]),
            ..Default::default()
        };
        interp::run(&cm.words, &mut env1);
        assert_eq!(env1.storage_atomic[&(1, vec![2, 3])], 99);
    }

    // 3. Adversarial refusals: multi-bit gather dmask, non-zero store_mip, WQM atomic, dynamic sample_o.
    let bad_gather_dmask = [
        0x7E00_0280u32,
        0x7E02_0280,
        mimg_word0_op(0x040, 1, 0x3, false),
        mimg_word1(8, 0, 0, false) | (2 << 21),
        0xBF81_0000,
    ];
    assert_eq!(
        image_refusal_for(&build(&bad_gather_dmask, false), 12),
        "image dmask"
    );
    // No component at all, on a 2D image and on a cube.
    for dim in [1, 3] {
        let no_gather_dmask = [
            0x7E00_0280u32,
            0x7E02_0280,
            0x7E04_0280,
            mimg_word0_op(0x047, dim, 0x0, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ];
        assert_eq!(
            image_refusal_for(&build(&no_gather_dmask, false), 12),
            "image dmask"
        );
    }

    let bad_store_mip = [
        0x7E00_0280u32,
        0x7E02_0280,
        0x7E04_0281, // mip = 1
        0x7E10_0280,
        0x7E12_0280,
        0x7E14_0280,
        0x7E16_0280,
        mimg_word0_op(0x009, 1, 0xF, false),
        mimg_word1(8, 0, 0, false),
        0xBF81_0000,
    ];
    assert_eq!(
        image_refusal_for(&build(&bad_store_mip, false), 8),
        "non-zero mip image store"
    );

    let ok_store_mip0 = [
        0x7E00_0280u32,
        0x7E02_0280,
        0x7E04_0280, // mip = 0
        0x7E10_02F2,
        0x7E12_0280,
        0x7E14_0280,
        0x7E16_02F2,
        mimg_word0_op(0x009, 1, 0xF, false),
        mimg_word1(8, 0, 0, false),
        0xBF81_0000,
    ];
    let sm0 =
        emit_compute(&build(&ok_store_mip0, false), &no_io(), 8, [1, 1, 1]).expect("mip 0 store");
    dump_module("store_mip0", &sm0.words);
    let mut env_sm0 = interp::Env {
        push: vec![5, 0, 0, 0x9000_0FAC, 0, 0, 0, 0],
        ..Default::default()
    };
    interp::run(&sm0.words, &mut env_sm0);
    assert_eq!(
        env_sm0.writes_2d,
        vec![(5, 0, 0, [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()])]
    );
}

#[test]
fn single_shape_image_sample_d_and_variants_never_panic_on_missing_vector_types() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let store_u = |w: &mut Vec<u32>, src: u32, byte_off: u32| {
        w.extend([
            0x7E1E_02FF,
            byte_off,
            0xDC70_8000,
            (src << 8) | (12 << 16) | 15, // s[12:13], addr=v15
        ]);
    };
    let root = RootBlock::layout(&[RootShape::Constants(14)], false).expect("root");
    let bindings: Vec<_> = (0..14u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();

    // 1. Standalone D2Array-only image_sample_d (dim=5: 3 coords, 2 grad components -> needs v2float!)
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0.1f32.to_bits()); // dx.x
        mov_lit(&mut w, 1, 0.2f32.to_bits()); // dx.y
        mov_lit(&mut w, 2, 0.3f32.to_bits()); // dy.x
        mov_lit(&mut w, 3, 0.4f32.to_bits()); // dy.y
        mov_lit(&mut w, 4, 0.6f32.to_bits()); // u
        mov_lit(&mut w, 5, 0.3f32.to_bits()); // v
        mov_lit(&mut w, 6, 1.0f32.to_bits()); // slice
        w.extend([
            mimg_word0_op(0x022, 5, 0xF, false),
            mimg_word1(16, 0, 0, false) | (2 << 21),
        ]);
        for i in 0..4u32 {
            store_u(&mut w, 16 + i, i * 4);
        }
        w.push(0xBF81_0000);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("standalone D2Array image_sample_d");
        dump_module("standalone_d2array_sample_d", &m.words);
        let mut texels = vec![[0u32; 4]; 8];
        texels[4 + 1] = [11, 22, 33, 44]; // slice=1, x=1, y=0
        let mut env = interp::Env {
            push: vec![1, 0, 0, 13 << 28, 0, 0, 0, 0, 2, 0, 0, 0, 0x4000, 0],
            sampled_2d_array: HashMap::from([(1, (2, 2, 2, texels))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(
            [
                env.memory[&0x4000],
                env.memory[&0x4004],
                env.memory[&0x4008],
                env.memory[&0x400C]
            ],
            [11, 22, 33, 44]
        );
        let (dx, dy) = env.last_grad.expect("grad");
        assert_eq!(dx, vec![0.1, 0.2]);
        assert_eq!(dy, vec![0.3, 0.4]);
    }

    // 2. Standalone D2Array-only image_sample_c_d + image_sample_d_o + image_sample_c_d_cl
    for (label, op, regs, dmask, min_lod) in [
        (
            "d2a_c_d",
            0x02A,
            vec![
                0.4f32.to_bits(),
                0.1f32.to_bits(),
                0.2f32.to_bits(),
                0.3f32.to_bits(),
                0.4f32.to_bits(),
                0.6f32.to_bits(),
                0.3f32.to_bits(),
                1.0f32.to_bits(),
            ],
            0x1,
            None,
        ),
        (
            "d2a_d_o",
            0x032,
            vec![
                0x0000_0100,
                0.1f32.to_bits(),
                0.2f32.to_bits(),
                0.3f32.to_bits(),
                0.4f32.to_bits(),
                0.1f32.to_bits(),
                0.1f32.to_bits(),
                1.0f32.to_bits(),
            ],
            0xF,
            None,
        ),
        (
            "d2a_c_d_cl",
            0x02B,
            vec![
                0.4f32.to_bits(),
                0.1f32.to_bits(),
                0.2f32.to_bits(),
                0.3f32.to_bits(),
                0.4f32.to_bits(),
                0.6f32.to_bits(),
                0.3f32.to_bits(),
                1.0f32.to_bits(),
                0.5f32.to_bits(),
            ],
            0x1,
            Some(0.5f32),
        ),
    ] {
        let mut w = Vec::new();
        for (i, &val) in regs.iter().enumerate() {
            mov_lit(&mut w, i as u32, val);
        }
        w.extend([
            mimg_word0_op(op, 5, dmask, false),
            mimg_word1(16, 0, 0, false) | (2 << 21),
        ]);
        store_u(&mut w, 16, 0);
        w.push(0xBF81_0000);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect(label);
        dump_module(&format!("standalone_{label}"), &m.words);
        let mut texels = vec![[0u32; 4]; 8];
        texels[4 + 2] = [0.75f32.to_bits(), 0, 0, 0]; // slice=1, x=0, y=1
        texels[4 + 1] = [0.75f32.to_bits(), 0, 0, 0]; // slice=1, x=1, y=0
        let mut env = interp::Env {
            push: vec![1, 0, 0, 13 << 28, 0, 0, 0, 0, 2, 0, 0, 0, 0x4100, 0],
            sampled_2d_array: HashMap::from([(1, (2, 2, 2, texels))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        if let Some(expected_cl) = min_lod {
            assert_eq!(env.last_min_lod, Some(expected_cl));
        }
        if op == 0x032 {
            assert_eq!(env.last_offset, Some(vec![0, 1]));
            assert_eq!(env.memory[&0x4100], 0.75f32.to_bits());
        } else {
            assert_eq!(env.memory[&0x4100], 1.0f32.to_bits());
        }
    }

    // 3. Standalone D1Array-only, D3-only, and Cube-only image_sample_d
    for (label, dim, push3, regs) in [
        (
            "d1a_d",
            4u32,
            12u32 << 28,
            vec![
                0.1f32.to_bits(),
                0.2f32.to_bits(),
                0.6f32.to_bits(),
                1.0f32.to_bits(),
            ],
        ),
        (
            "d3_d",
            2u32,
            10u32 << 28,
            vec![
                0.1f32.to_bits(),
                0.2f32.to_bits(),
                0.3f32.to_bits(),
                0.4f32.to_bits(),
                0.5f32.to_bits(),
                0.6f32.to_bits(),
                0.6f32.to_bits(),
                0.2f32.to_bits(),
                0.7f32.to_bits(),
            ],
        ),
        (
            "cube_d",
            3u32,
            11u32 << 28,
            vec![
                0.1f32.to_bits(),
                0.2f32.to_bits(),
                0.3f32.to_bits(),
                0.4f32.to_bits(),
                1.5f32.to_bits(),
                1.5f32.to_bits(),
                0.0f32.to_bits(),
            ],
        ),
    ] {
        let mut w = Vec::new();
        for (i, &val) in regs.iter().enumerate() {
            mov_lit(&mut w, i as u32, val);
        }
        w.extend([
            mimg_word0_op(0x022, dim, 0xF, false),
            mimg_word1(16, 0, 0, false) | (2 << 21),
        ]);
        store_u(&mut w, 16, 0);
        w.push(0xBF81_0000);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect(label);
        dump_module(&format!("standalone_{label}"), &m.words);
        let mut env = interp::Env {
            push: vec![1, 0, 0, push3, 0, 0, 0, 0, 2, 0, 0, 0, 0x4200, 0],
            sampled_1d_array: HashMap::from([(1, (2, 2, vec![[99, 0, 0, 0]; 4]))]),
            sampled_3d: HashMap::from([(1, (2, 2, 2, vec![[88, 0, 0, 0]; 8]))]),
            sampled_cube: HashMap::from([(1, (2, 1, vec![[77, 0, 0, 0]; 24]))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        let want = match dim {
            4 => 99,
            2 => 88,
            _ => 77,
        };
        assert_eq!(env.memory[&0x4200], want, "{label}");
    }
}

#[test]
fn image_gather4_lod_and_fragment_implicit_modifiers_are_refused() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root");
    let bindings: Vec<_> = (0..12u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();

    // Non-_l LOD modifiers (bias/clamp) remain refused across 2D and Cube;
    // explicit `_l` (`0x044`/`0x04C`/`0x054`/`0x05C`) remains refused on Cube
    // and now lowers cleanly on 2D and 2DArray via 4-tap explicit-LOD sampling.
    let lod_ops = [
        (0x041u32, 3u32, 0x1u32), // image_gather4_cl
        (0x044, 3, 0x1),          // image_gather4_l
        (0x045, 3, 0x1),          // image_gather4_b
        (0x046, 4, 0x1),          // image_gather4_b_cl
        (0x049, 4, 0x1),          // image_gather4_c_cl
        (0x04C, 4, 0x1),          // image_gather4_c_l
        (0x04D, 4, 0x1),          // image_gather4_c_b
        (0x04E, 5, 0x1),          // image_gather4_c_b_cl
        (0x051, 4, 0x1),          // image_gather4_cl_o
        (0x054, 4, 0x1),          // image_gather4_l_o
        (0x055, 4, 0x1),          // image_gather4_b_o
        (0x056, 5, 0x1),          // image_gather4_b_cl_o
        (0x059, 5, 0x1),          // image_gather4_c_cl_o
        (0x05C, 5, 0x1),          // image_gather4_c_l_o
        (0x05D, 5, 0x1),          // image_gather4_c_b_o
        (0x05E, 6, 0x1),          // image_gather4_c_b_cl_o
    ];
    for (op, nregs, dmask) in lod_ops {
        let is_explicit_l = matches!(op, 0x044 | 0x04C | 0x054 | 0x05C);
        let mut dims = vec![(1u32, 0u32)];
        if is_explicit_l {
            dims.push((5, 1)); // 2DArray also succeeds via 4-tap
        }
        if (op & 0x10) == 0 {
            dims.push((3, 1)); // Cube (dim=3) for non-_o variants still refuses
        }
        for (dim, extra) in dims {
            let total_regs = nregs + extra;
            let mut w = Vec::new();
            for r in 0..total_regs {
                let imm = if is_explicit_l && r + 1 == total_regs {
                    1.0f32.to_bits()
                } else {
                    0
                };
                mov_lit(&mut w, r, imm);
            }
            w.extend([
                mimg_word0_op(op, dim, dmask, false),
                mimg_word1(8, 0, 0, false) | (2 << 21),
                0xBF81_0000,
            ]);
            let prog = build(&w, false);
            if is_explicit_l && dim != 3 {
                let m = emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0)
                    .unwrap_or_else(|e| panic!("op={op:#05x} dim={dim} failed: {e:?}"));
                let ops = opcodes(&m.words);
                assert!(ops.contains(&OP_IMAGE_QUERY_LEVELS), "op={op:#05x}");
                assert!(ops.contains(&OP_IMAGE_QUERY_SIZE_LOD), "op={op:#05x}");
                let want_op = if matches!(op, 0x04C | 0x05C) {
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                } else {
                    OP_IMAGE_SAMPLE_EXPLICIT_LOD
                };
                assert!(ops.contains(&want_op), "op={op:#05x} dim={dim}");
                assert!(!ops.contains(&OP_IMAGE_GATHER), "op={op:#05x} dim={dim}");
                assert!(
                    !ops.contains(&OP_IMAGE_DREF_GATHER),
                    "op={op:#05x} dim={dim}"
                );
            } else {
                let err =
                    emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0).unwrap_err();
                assert_eq!(
                    err,
                    ShaderError::Unsupported {
                        offset: total_regs as usize * 8,
                        what: "image_gather4 lod modifier",
                    },
                    "op={op:#05x} dim={dim}"
                );
            }
        }
    }

    // Fragment non-_lz image_gather4* must be refused; Fragment _lz forms succeed and pass spirv-val.
    let frag_export = |w: &mut Vec<u32>, src_base: u32| {
        w.extend([
            0xF800_1C0Fu32,
            ((src_base + 3) << 24) | ((src_base + 2) << 16) | ((src_base + 1) << 8) | src_base,
            0xBF81_0000,
        ]);
    };
    for (op, dim, nregs) in [
        (0x040u32, 1u32, 2u32), // image_gather4 2D
        (0x048, 1, 3),          // image_gather4_c 2D
        (0x050, 1, 3),          // image_gather4_o 2D
        (0x058, 1, 4),          // image_gather4_c_o 2D
        (0x040, 3, 3),          // image_gather4 Cube
        (0x048, 3, 4),          // image_gather4_c Cube
    ] {
        let mut w = Vec::new();
        for r in 0..nregs {
            mov_lit(&mut w, r, 0);
        }
        w.extend([
            mimg_word0_op(op, dim, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
        ]);
        frag_export(&mut w, 8);
        let err = emit_fragment_root(&build(&w, false), &no_io(), &root, &bindings).unwrap_err();
        assert_eq!(
            err,
            ShaderError::Unsupported {
                offset: nregs as usize * 8,
                what: "image_gather4 implicit lod",
            },
            "fragment non-lz op={op:#05x} dim={dim}"
        );
    }

    for (label, op, dim, regs) in [
        (
            "frag_gather4_lz",
            0x047u32,
            1u32,
            vec![0.25f32.to_bits(), 0.25f32.to_bits()],
        ),
        (
            "frag_gather4_lz_o",
            0x057,
            1,
            vec![0x0000_0101, 0.25f32.to_bits(), 0.25f32.to_bits()],
        ),
        (
            "frag_gather4_c_lz",
            0x04F,
            1,
            vec![0.5f32.to_bits(), 0.25f32.to_bits(), 0.25f32.to_bits()],
        ),
        (
            "frag_gather4_c_lz_o",
            0x05F,
            1,
            vec![
                0x0000_0101,
                0.5f32.to_bits(),
                0.25f32.to_bits(),
                0.25f32.to_bits(),
            ],
        ),
        (
            "frag_gather4_lz_cube",
            0x047,
            3,
            vec![1.5f32.to_bits(), 1.5f32.to_bits(), 0.0f32.to_bits()],
        ),
        (
            "frag_gather4_c_lz_cube",
            0x04F,
            3,
            vec![
                0.5f32.to_bits(),
                1.5f32.to_bits(),
                1.5f32.to_bits(),
                0.0f32.to_bits(),
            ],
        ),
    ] {
        let mut w = Vec::new();
        for (i, &val) in regs.iter().enumerate() {
            mov_lit(&mut w, i as u32, val);
        }
        w.extend([
            mimg_word0_op(op, dim, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
        ]);
        frag_export(&mut w, 8);
        let m = emit_fragment_root(&build(&w, false), &no_io(), &root, &bindings).expect(label);
        dump_module(label, &m.words);
    }
}

#[test]
fn image_const_offset_enforces_vulkan_minus8_to_7_limits() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let pack = |x: i32, y: i32, z: i32| -> u32 {
        (x as u32 & 0x3F) | ((y as u32 & 0x3F) << 8) | ((z as u32 & 0x3F) << 16)
    };
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root");
    let bindings: Vec<_> = (0..12u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();

    // Valid [-8, 7] boundaries succeed, pass spirv-val, and populate interp::Env::last_offset.
    // For 2D (dim=1), out-of-range unused Z bits (z=15) must not trigger false rejection.
    for (label, dim, op, packed, extra_coords, want_off) in [
        (
            "const_off_1d_min",
            0u32,
            0x034u32, // image_sample_l_o
            pack(-8, 12, 15),
            vec![0.5f32.to_bits(), 0.0f32.to_bits()],
            vec![-8],
        ),
        (
            "const_off_1d_max",
            0,
            0x034,
            pack(7, -15, -16),
            vec![0.5f32.to_bits(), 0.0f32.to_bits()],
            vec![7],
        ),
        (
            "const_off_2d_minmax",
            1,
            0x034,
            pack(-8, 7, 15),
            vec![0.5f32.to_bits(), 0.5f32.to_bits(), 0.0f32.to_bits()],
            vec![-8, 7],
        ),
        (
            "const_off_3d_minmax",
            2,
            0x034,
            pack(7, -8, 7),
            vec![
                0.5f32.to_bits(),
                0.5f32.to_bits(),
                0.5f32.to_bits(),
                0.0f32.to_bits(),
            ],
            vec![7, -8, 7],
        ),
        (
            "const_off_gather4_minmax",
            1,
            0x050, // image_gather4_o
            pack(-8, 7, 0),
            vec![0.5f32.to_bits(), 0.5f32.to_bits()],
            vec![-8, 7],
        ),
    ] {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, packed);
        for (i, &c) in extra_coords.iter().enumerate() {
            mov_lit(&mut w, 1 + i as u32, c);
        }
        let dmask = if op == 0x050 { 0x1 } else { 0xF };
        w.extend([
            mimg_word0_op(op, dim, dmask, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ]);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect(label);
        dump_module(label, &m.words);
        let mut env = interp::Env {
            push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 2, 0, 0, 0],
            sampled_1d: HashMap::from([(1, (2, vec![[1, 2, 3, 4]; 2]))]),
            sampled_2d: HashMap::from([(1, (2, 2, vec![[1, 2, 3, 4]; 4]))]),
            sampled_3d: HashMap::from([(1, (2, 2, 2, vec![[1, 2, 3, 4]; 8]))]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(env.last_offset, Some(want_off), "{label}");
    }

    // Out-of-range offsets (+8 and -9) must be refused cleanly.
    for (dim, op, packed, coord_regs, expected_msg) in [
        (
            0u32,
            0x034u32,
            pack(8, 0, 0),
            2u32,
            "image_sample offset out of range",
        ),
        (
            0,
            0x034,
            pack(-9, 0, 0),
            2,
            "image_sample offset out of range",
        ),
        (
            1,
            0x034,
            pack(0, 8, 0),
            3,
            "image_sample offset out of range",
        ),
        (
            1,
            0x034,
            pack(0, -9, 0),
            3,
            "image_sample offset out of range",
        ),
        (
            2,
            0x034,
            pack(0, 0, 8),
            4,
            "image_sample offset out of range",
        ),
        (
            2,
            0x034,
            pack(0, 0, -9),
            4,
            "image_sample offset out of range",
        ),
    ] {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, packed);
        for i in 0..coord_regs {
            mov_lit(&mut w, 1 + i, 0.5f32.to_bits());
        }
        w.extend([
            mimg_word0_op(op, dim, 0xF, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .unwrap_err();
        assert_eq!(
            err,
            ShaderError::Unsupported {
                offset: (1 + coord_regs) as usize * 8,
                what: expected_msg,
            },
            "dim={dim} op={op:#05x} packed={packed:#x}"
        );
    }

    // Out-of-range (+8 / -9) and dynamic offsets on 2D `image_gather4_o` / `image_gather4_c_o`
    // in Compute lower via 4-tap `OpImageSample*ExplicitLod` (no `OpImageGather`).
    for packed in [pack(8, 0, 0), pack(0, -9, 0)] {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, packed);
        mov_lit(&mut w, 1, 0.5f32.to_bits());
        mov_lit(&mut w, 2, 0.5f32.to_bits());
        w.extend([
            mimg_word0_op(0x050, 1, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ]);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("2D gather4_o OOB offset lowers via 4-tap");
        let ops = opcodes(&m.words);
        assert!(ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
        assert!(!ops.contains(&OP_IMAGE_GATHER));
    }

    for (op, dmask, extra_coords) in [
        (0x050u32, 0x2u32, vec![0.25f32.to_bits(), 0.25f32.to_bits()]), // image_gather4_o
        (
            0x058,
            0x1,
            vec![0.5f32.to_bits(), 0.25f32.to_bits(), 0.25f32.to_bits()],
        ), // image_gather4_c_o
    ] {
        let mut w = Vec::new();
        mov_lit(&mut w, 18, 0x0100);
        w.push(0x4A02_2481); // v_add_nc_u32 v1, 1, v18 (non-constant offset in v1)
        for (i, &c) in extra_coords.iter().enumerate() {
            mov_lit(&mut w, 2 + i as u32, c);
        }
        w.extend([
            mimg_word0_op(op, 1, dmask, false),
            mimg_word1(8, 1, 0, false) | (2 << 21),
            0xBF81_0000,
        ]);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .unwrap_or_else(|e| panic!("op={op:#05x} dynamic offset failed: {e:?}"));
        let ops = opcodes(&m.words);
        let want_op = if op == 0x058 {
            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        } else {
            OP_IMAGE_SAMPLE_EXPLICIT_LOD
        };
        assert!(ops.contains(&want_op), "op={op:#05x}");
        assert!(!ops.contains(&OP_IMAGE_GATHER), "op={op:#05x}");
        assert!(!ops.contains(&OP_IMAGE_DREF_GATHER), "op={op:#05x}");
    }
}

#[test]
fn standalone_1d_a16_image_load_and_store_emit_and_execute() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let root = RootBlock::layout(&[RootShape::Constants(10)], false).expect("root");
    let bindings: Vec<_> = (0..10u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();

    // 1. Standalone 1D a16=true image_store (no other literal 16 in shader).
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0xBEEF_0002); // low 16 bits = x = 2
        mov_lit(&mut w, 4, 0.25f32.to_bits());
        mov_lit(&mut w, 5, 0.5f32.to_bits());
        mov_lit(&mut w, 6, 0.75f32.to_bits());
        mov_lit(&mut w, 7, 1.0f32.to_bits());
        w.extend([
            mimg_word0_op(0x008, 0, 0xF, false),    // image_store dim:1D
            mimg_word1(4, 0, 0, false) | (1 << 30), // a16=1
            0xBF81_0000,
        ]);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("standalone 1D a16 image_store");
        dump_module("standalone_1d_a16_store", &m.words);
        let mut env = interp::Env {
            push: vec![5, 0, 0, 8 << 28, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(
            env.writes_1d,
            vec![(
                5,
                2,
                [
                    0.25f32.to_bits(),
                    0.5f32.to_bits(),
                    0.75f32.to_bits(),
                    1.0f32.to_bits()
                ]
            )]
        );
    }

    // 2. Standalone 1D a16=true image_load (no other literal 16 in shader).
    {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0xCAFE_0001); // low 16 bits = x = 1
        w.extend([
            mimg_word0_op(0x000, 0, 0xF, false),    // image_load dim:1D
            mimg_word1(4, 0, 0, false) | (1 << 30), // a16=1
        ]);
        for i in 0..4u32 {
            w.extend([
                0x7E00_02FF,
                i * 4,
                0xDC70_8000,
                ((4 + i) << 8) | (8 << 16), // s[8:9] OUT, addr=v0
            ]);
        }
        w.push(0xBF81_0000);
        let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("standalone 1D a16 image_load");
        dump_module("standalone_1d_a16_load", &m.words);
        let mut env = interp::Env {
            push: vec![1, 3 << 30, 0, 8 << 28, 0, 0, 0, 0, 0x5000, 0], // width = 4
            sampled_1d: HashMap::from([(
                1,
                (
                    4,
                    vec![
                        [1, 2, 3, 4],
                        [11, 22, 33, 44],
                        [5, 6, 7, 8],
                        [9, 10, 11, 12],
                    ],
                ),
            )]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        assert_eq!(
            [
                env.memory[&0x5000],
                env.memory[&0x5004],
                env.memory[&0x5008],
                env.memory[&0x500C]
            ],
            [11, 22, 33, 44]
        );
    }
}

#[test]
fn image_store_dispatches_float_unknown_vs_r32_uint_by_t_sharp_format() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };

    let mut w = Vec::new();
    // 1. Float 2D store (s[0:7], T# word 1 FORMAT == 0) at (1, 2) = [0.25, 0.5, 0.75, 1.0]
    mov_lit(&mut w, 0, 1);
    mov_lit(&mut w, 1, 2);
    mov_lit(&mut w, 4, 0.25f32.to_bits());
    mov_lit(&mut w, 5, 0.5f32.to_bits());
    mov_lit(&mut w, 6, 0.75f32.to_bits());
    mov_lit(&mut w, 7, 1.0f32.to_bits());
    w.extend(image_store_inst(4, 0, 0, 1, false, false));

    // 2. R32Uint 2D image_store (s[8:15], T# word 1 FORMAT == 0x14 << 20) at (3, 1) = [0x1234_5678, 0, 0, 0]
    mov_lit(&mut w, 2, 3);
    mov_lit(&mut w, 3, 1);
    mov_lit(&mut w, 8, 0x1234_5678);
    mov_lit(&mut w, 9, 0);
    mov_lit(&mut w, 10, 0);
    mov_lit(&mut w, 11, 0);
    w.extend(image_store_inst(8, 2, 8, 1, false, false));

    // 3. R32Uint 2DArray image_store_mip (s[16:23], T# word 1 FORMAT == 0x14 << 20, mip=0)
    //    at (2, 1, layer=4) = [42, 0, 0, 0]
    mov_lit(&mut w, 12, 2);
    mov_lit(&mut w, 13, 1);
    mov_lit(&mut w, 14, 4);
    mov_lit(&mut w, 15, 0); // mip = 0
    mov_lit(&mut w, 16, 42);
    mov_lit(&mut w, 17, 0);
    mov_lit(&mut w, 18, 0);
    mov_lit(&mut w, 19, 0);
    w.extend([
        mimg_word0_op(0x009, 5, 0xF, false), // image_store_mip dim:2DArray
        mimg_word1(16, 12, 16, false),
    ]);
    w.push(0xBF81_0000);

    let m = emit_compute(&build(&w, false), &no_io(), 24, [1, 1, 1])
        .expect("mixed float and uint image_store");
    dump_module("image_store_float_vs_r32_uint", &m.words);

    let mut push = vec![0u32; 24];
    push[0] = 2; // float 2D slot
    push[1] = 0; // FORMAT = 0 (float/unorm)
    push[3] = 0x9000_0FAC;
    push[8] = 3; // R32Uint 2D slot
    push[9] = 0x14 << 20; // FORMAT_R32_UINT
    push[11] = 0x9000_0FAC;
    push[16] = 4; // R32Uint 2DArray slot
    push[17] = 0x14 << 20; // FORMAT_R32_UINT
    push[19] = 0xD000_0FAC;
    let mut env = interp::Env {
        push,
        ..Default::default()
    };
    interp::run(&m.words, &mut env);

    assert_eq!(
        env.writes_2d,
        vec![
            (
                2,
                1,
                2,
                [
                    0.25f32.to_bits(),
                    0.5f32.to_bits(),
                    0.75f32.to_bits(),
                    1.0f32.to_bits(),
                ]
            ),
            (3, 3, 1, [0x1234_5678, 0, 0, 0]),
        ]
    );
    assert_eq!(env.writes_2d_array, vec![(4, 2, 1, 4, [42, 0, 0, 0])]);
}

#[test]
fn image_gather4_and_sample_c_refuse_disallowed_spirv_dimensions() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };

    // Per SPIR-V 1.6: OpImageGather / OpImageDrefGather allow 2D/2DArray/Cube only
    // (1D, 1DArray, and 3D are invalid SPIR-V).
    for (dim, op, dmask) in [
        (0, 0x040, 0x1), // image_gather4 dim:1D
        (4, 0x040, 0x1), // image_gather4 dim:1DArray
        (2, 0x040, 0x1), // image_gather4 dim:3D
        (0, 0x044, 0x1), // image_gather4_lz dim:1D
        (2, 0x054, 0x1), // image_gather4_c_lz dim:3D
    ] {
        let mut w = Vec::new();
        mov_lit(&mut w, 0, 0);
        mov_lit(&mut w, 1, 0);
        mov_lit(&mut w, 2, 0);
        mov_lit(&mut w, 3, 0);
        w.extend([
            mimg_word0_op(op, dim, dmask, false),
            mimg_word1(4, 0, 0, false) | (2 << 21), // sampler s[8:11]
        ]);
        w.push(0xBF81_0000);
        let err = emit_compute(&build(&w, false), &no_io(), 12, [1, 1, 1])
            .expect_err("gather4 non-2D/Cube must be refused");
        assert!(
            matches!(
                err,
                crate::spirv::ShaderError::Unsupported {
                    what: "image_gather4 dimension",
                    ..
                }
            ),
            "dim={dim} op={op:#x} -> {err:?}"
        );
    }

    // Per SPIR-V 1.6: OpImageSampleDref* forbids 3D images.
    for op in [
        0x028, // image_sample_c
        0x02c, // image_sample_c_l
        0x02f, // image_sample_c_lz
        0x038, // image_sample_c_o
    ] {
        let mut w = Vec::new();
        for v in 0..5u32 {
            mov_lit(&mut w, v, 0);
        }
        w.extend([
            mimg_word0_op(op, 2, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21), // sampler s[8:11]
        ]);
        w.push(0xBF81_0000);
        let err = emit_compute(&build(&w, false), &no_io(), 12, [1, 1, 1])
            .expect_err("3D shadow compare must be refused");
        assert!(
            matches!(
                err,
                crate::spirv::ShaderError::Unsupported {
                    what: "image_sample_c 3d",
                    ..
                }
            ),
            "op={op:#x} -> {err:?}"
        );
    }
}

#[test]
fn standalone_cube_image_get_resinfo_returns_face_counts_and_zero_on_null_or_oob() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let store_v4 = |w: &mut Vec<u32>, src_base: u32, off: u32| {
        for i in 0..4u32 {
            w.extend([
                0x7E00_02FF,
                off + i * 4,
                0xDC70_8000,
                ((src_base + i) << 8) | (16 << 16), // s[16:17], addr=v0
            ]);
        }
    };

    // Standalone shader with NO other literal 6: verifies pre-pass registers 6 for
    // dim:Cube image_get_resinfo, Cube returns z=6, CubeArray returns z=cubes*6,
    // OOB mip returns z=0, and null slot 0 returns (0, 0, 0, 0).
    let mut w = Vec::new();
    mov_lit(&mut w, 1, 0); // mip = 0
    w.extend([
        mimg_word0_op(0x00E, 3, 0xF, false),
        mimg_word1(4, 1, 0, false),
    ]); // Cube (s[0:7])
    store_v4(&mut w, 4, 0);
    w.extend([
        mimg_word0_op(0x00E, 3, 0xF, false),
        mimg_word1(4, 1, 8, false),
    ]); // CubeArray or null (s[8:15])
    store_v4(&mut w, 4, 16);
    mov_lit(&mut w, 1, 9); // mip = 9 (OOB)
    w.extend([
        mimg_word0_op(0x00E, 3, 0xF, false),
        mimg_word1(4, 1, 0, false),
    ]);
    store_v4(&mut w, 4, 32);
    w.push(0xBF81_0000);

    let m =
        emit_compute(&build(&w, false), &no_io(), 18, [1, 1, 1]).expect("standalone cube resinfo");
    dump_module("standalone_cube_resinfo", &m.words);

    // Run 1: valid Cube + valid CubeArray (2 cubes -> 12 faces) + OOB mip
    let mut env = interp::Env {
        push: vec![
            1,
            0,
            0,
            11 << 28,
            0,
            0,
            0,
            0, // s[0:7] Cube slot 1
            3,
            0,
            0,
            13 << 28,
            0,
            0,
            0,
            0, // s[8:15] CubeArray slot 3
            0x4000,
            0,
        ],
        sampled_cube: HashMap::from([(1, (8, 3, Vec::new()))]),
        sampled_cube_array: HashMap::from([(3, (8, 2, 2, Vec::new()))]),
        mip_levels: HashMap::from([(1, 3), (3, 2)]),
        ..Default::default()
    };
    interp::run(&m.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x4000],
            env.memory[&0x4004],
            env.memory[&0x4008],
            env.memory[&0x400C]
        ],
        [8, 8, 6, 3],
        "Cube resinfo z must be 6"
    );
    assert_eq!(
        [
            env.memory[&0x4010],
            env.memory[&0x4014],
            env.memory[&0x4018],
            env.memory[&0x401C]
        ],
        [8, 8, 12, 2],
        "CubeArray resinfo z must be cubes * 6"
    );
    assert_eq!(
        [
            env.memory[&0x4020],
            env.memory[&0x4024],
            env.memory[&0x4028],
            env.memory[&0x402C]
        ],
        [0, 0, 0, 3],
        "OOB mip resinfo must zero x, y, z"
    );

    // Run 2: null slot 0 on s[8:15] -> must return (0, 0, 0, 0) without dereferencing slot 0
    let mut null_env = interp::Env {
        push: vec![
            1,
            0,
            0,
            11 << 28,
            0,
            0,
            0,
            0, // s[0:7] Cube slot 1
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0, // s[8:15] null slot 0
            0x4000,
            0,
        ],
        sampled_cube: HashMap::from([(1, (8, 3, Vec::new()))]),
        mip_levels: HashMap::from([(1, 3)]),
        ..Default::default()
    };
    interp::run(&m.words, &mut null_env);
    assert_eq!(
        [
            null_env.memory[&0x4010],
            null_env.memory[&0x4014],
            null_env.memory[&0x4018],
            null_env.memory[&0x401C],
        ],
        [0, 0, 0, 0],
        "null slot 0 Cube resinfo must return zeros"
    );
}

#[test]
fn a_null_t_sharp_returns_zeros_and_a_zero_s_sharp_is_sampler_slot_zero() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let store_v4 = |w: &mut Vec<u32>, src_base: u32, off: u32| {
        for i in 0..4u32 {
            w.extend([
                0x7E00_02FF,
                off + i * 4,
                0xDC70_8000,
                ((src_base + i) << 8) | (16 << 16), // s[16:17], addr=v0
            ]);
        }
    };

    // 1. Compute: non-cube image_get_resinfo (1D, 2D, 3D), image_load_mip (2D),
    //    image_gather4_lz (2D), image_sample_l (2D) + Cube image_sample_l (s[8:15], s[12:15]).
    let mut cw = Vec::new();
    mov_lit(&mut cw, 1, 0); // mip = 0
    mov_lit(&mut cw, 2, 0); // y = 0
    mov_lit(&mut cw, 3, 0); // mip = 0
    for (i, dim) in [(0u32, 0u32), (16, 1), (32, 2)] {
        cw.extend([
            mimg_word0_op(0x00E, dim, 0xF, false),
            mimg_word1(4, 1, 0, false),
        ]);
        store_v4(&mut cw, 4, i);
    }
    // image_load_mip dim:2D at (v1, v2, mip=v3)
    cw.extend([
        mimg_word0_op(0x001, 1, 0xF, false),
        mimg_word1(4, 1, 0, false),
    ]);
    store_v4(&mut cw, 4, 48);
    // image_gather4_lz dim:2D s[0:7] + sampler s[8:11]
    mov_lit(&mut cw, 1, 0.5f32.to_bits());
    mov_lit(&mut cw, 2, 0.5f32.to_bits());
    cw.extend([
        mimg_word0_op(0x047, 1, 0x1, false),
        mimg_word1(4, 1, 0, false) | (2 << 21), // sampler s[8:11]
    ]);
    store_v4(&mut cw, 4, 64);
    // image_sample_l dim:2D s[0:7] + sampler s[8:11] (u, v, lod)
    mov_lit(&mut cw, 3, 0.0f32.to_bits());
    cw.extend([
        mimg_word0_op(0x024, 1, 0xF, false),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut cw, 4, 80);
    // image_sample_l dim:Cube s[0:7] + sampler s[8:11] (s, t, face_id, lod)
    mov_lit(&mut cw, 4, 0.0f32.to_bits());
    cw.extend([
        mimg_word0_op(0x024, 3, 0xF, false),
        mimg_word1(12, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut cw, 12, 96);
    cw.push(0xBF81_0000);

    let cm =
        emit_compute(&build(&cw, false), &no_io(), 18, [1, 1, 1]).expect("emit null guard compute");
    dump_module("null_guard_compute", &cm.words);

    // Run 1a: T# slot = 0, S# slot = 1 -> all outputs must be zero without touching slot 0.
    let mut env_null_tex = interp::Env {
        push: vec![
            0, 0, 0, 0, 0, 0, 0, 0, // T# slot 0
            1, 0, 0, 0, // S# slot 1
            0, 0, 0, 0, // padding s[12:15]
            0x6000, 0,
        ],
        ..Default::default()
    };
    interp::run(&cm.words, &mut env_null_tex);
    for off in (0..112u64).step_by(4) {
        assert_eq!(
            env_null_tex.memory[&(0x6000 + off)],
            0,
            "null tex off={off}"
        );
    }

    // Run 1b: T# slot = 1 with S# slot 0 and with S# slot 1. A zero S# is
    // sampler slot 0, the point/clamp sampler the host writes (RFC 0013
    // section 7.3), so every sample reads exactly what it reads through any
    // other sampler slot; only a null T# returns zeros without indexing.
    let env_for = |smp_slot: u32| interp::Env {
        push: vec![
            1,
            0,
            0,
            9 << 28,
            0,
            0,
            0,
            0, // T# slot 1 (valid)
            smp_slot,
            0,
            0,
            0, // S#
            0,
            0,
            0,
            0,
            0x6000,
            0,
        ],
        sampled_1d: HashMap::from([(1, (4, vec![[1, 2, 3, 4]; 4]))]),
        sampled_2d: HashMap::from([(
            1,
            (
                2,
                2,
                vec![[0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]; 4],
            ),
        )]),
        sampled_3d: HashMap::from([(1, (2, 2, 2, vec![[1, 2, 3, 4]; 8]))]),
        sampled_cube: HashMap::from([(1, (2, 1, vec![[5, 6, 7, 8]; 24]))]),
        sampled_mips: HashMap::from([(
            (1, 0),
            (
                2,
                2,
                1,
                vec![[0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]; 4],
            ),
        )]),
        mip_levels: HashMap::from([(1, 1)]),
        ..Default::default()
    };
    let mut env_null_smp = env_for(0);
    interp::run(&cm.words, &mut env_null_smp);
    let mut env_smp_one = env_for(1);
    interp::run(&cm.words, &mut env_smp_one);
    // resinfo 2D at +16 must still return [2, 2, 0, 1]
    assert_eq!(
        [
            env_null_smp.memory[&0x6010],
            env_null_smp.memory[&0x6014],
            env_null_smp.memory[&0x6018],
            env_null_smp.memory[&0x601C],
        ],
        [2, 2, 0, 1]
    );
    // load_mip 2D at +48 must return texel
    assert_eq!(env_null_smp.memory[&0x6030], 0x3F80_0000);
    // gather4_lz, sample_l 2D, and sample_l Cube (+64..+112) through S# slot 0
    // equal the same samples through S# slot 1, and are not zero.
    let mut nonzero = false;
    for off in (64..112u64).step_by(4) {
        let zero_slot = env_null_smp.memory[&(0x6000 + off)];
        assert_eq!(
            zero_slot,
            env_smp_one.memory[&(0x6000 + off)],
            "S# slot 0 off={off}"
        );
        nonzero |= zero_slot != 0;
    }
    assert!(nonzero, "the sample through S# slot 0 read the image");

    // 2. Fragment: image_get_lod (2D & Cube) on null T# slot 0 / null S# slot 0 returns (0, 0, 0, 0).
    let mut fw = Vec::new();
    mov_lit(&mut fw, 1, 0.5f32.to_bits());
    mov_lit(&mut fw, 2, 0.5f32.to_bits());
    fw.extend([
        mimg_word0_op(0x060, 1, 0x3, false), // image_get_lod dim:2D -> v[4:5]
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut fw, 3, 1.5f32.to_bits());
    fw.extend([
        mimg_word0_op(0x060, 3, 0x3, false), // image_get_lod dim:Cube -> v[6:7]
        mimg_word1(6, 1, 0, false) | (2 << 21),
        0xF800_000F, // exp mrt0 v4, v5, v6, v7
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    let frag_root = RootBlock::layout(&[RootShape::Constants(12)], false).unwrap();
    let frag_binds: Vec<_> = (0..12u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();
    let fm = emit_fragment_root(&build(&fw, false), &no_io(), &frag_root, &frag_binds)
        .expect("emit null guard frag get_lod");
    dump_module("null_guard_frag_get_lod", &fm.words);
    // A null T# returns zeros; a zero S# queries like any other sampler slot.
    let lod_of = |tex_slot: u32, smp_slot: u32| {
        let mut fenv = interp::Env {
            push: vec![tex_slot, 0, 0, 9 << 28, 0, 0, 0, 0, smp_slot, 0, 0, 0],
            ..Default::default()
        };
        interp::run(&fm.words, &mut fenv);
        fenv.outputs[&0]
    };
    assert_eq!(lod_of(0, 1), [0; 4], "null T#");
    assert_eq!(lod_of(1, 0), lod_of(1, 1), "zero S#");
}

#[test]
fn image_load_integer_and_stencil_dispatch_and_preserve_raw_bits() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let store_v4 = |w: &mut Vec<u32>, src: u32, byte_off: u32| {
        w.extend([
            0x7E00_02FF,
            byte_off,
            0xDC70_8000,
            (src << 8) | (8 << 16), // s[8:9]
        ]);
    };

    let mut w = Vec::new();
    mov_lit(&mut w, 1, 1); // x = 1
    mov_lit(&mut w, 2, 0); // y = 0
    w.extend(image_load_inst(4, 1, 0, 1, false, false)); // s[0:7], v[1:2] -> v[4:7]
    for ch in 0..4u32 {
        store_v4(&mut w, 4 + ch, ch * 4);
    }
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 10, [1, 1, 1]).expect("emit image_load");
    dump_module("image_load_typed_dispatch", &module.words);
    assert!(
        !opcodes(&module.words).contains(&106),
        "image_load must not emit Capability ImageQuery ops"
    );

    let raw_snan = 0x7F80_0001u32;
    let neg_one = (-1i32) as u32;
    let i32_min = i32::MIN as u32;
    let texels_float = vec![
        [0; 4],
        [0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000],
    ];
    let texels_uint = vec![[0; 4], [11, 22, 33, 44]];
    let texels_stencil = vec![[0; 4], [0x5A, 0xDE, 0xAD, 0xFF]];
    let texels_sint = vec![[0; 4], [neg_one, i32_min, raw_snan, 7]];

    let run_case = |slot: u32, fmt: u32, texels: Vec<[u32; 4]>| {
        let mut env = interp::Env {
            push: vec![
                slot,
                fmt << 20,
                1 << 14, // height - 1 = 1 (extent 2x2: width-1=1 in w1[31:30])
                0x9000_0FAC,
                0,
                0,
                0,
                0,
                0x4000,
                0,
            ],
            sampled_2d: HashMap::from([(slot, (2, 2, texels))]),
            ..Default::default()
        };
        // width - 1 = 1 sits in w1[31:30]:
        env.push[1] |= 1 << 30;
        env.push[2] = 1 << 14;
        interp::run(&module.words, &mut env);
        (
            [
                env.memory[&0x4000],
                env.memory[&0x4004],
                env.memory[&0x4008],
                env.memory[&0x400C],
            ],
            env.fetch_kinds,
        )
    };

    assert_eq!(
        run_case(1, 0, texels_float.clone()),
        (
            [0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000],
            vec![(1, interp::ImageScalar::Float)]
        )
    );
    assert_eq!(
        run_case(2, 0x14, texels_uint.clone()),
        ([11, 22, 33, 44], vec![(2, interp::ImageScalar::Uint)])
    );
    assert_eq!(
        run_case(3, 0x3C, texels_uint),
        ([11, 22, 33, 44], vec![(3, interp::ImageScalar::Uint)])
    );
    assert_eq!(
        run_case(4, 0x05, texels_stencil),
        ([0, 0x5A, 0, 1], vec![(4, interp::ImageScalar::Uint)])
    );
    assert_eq!(
        run_case(5, 0x15, texels_sint),
        (
            [neg_one, i32_min, raw_snan, 7],
            vec![(5, interp::ImageScalar::Sint)]
        )
    );

    // Slot 0 (null sentinel) with integer/stencil word1 bits still falls into %float slot 0
    // and returns (0, 0, 0, 0), preserving heap_waterfall slot-0 fetch behavior.
    for fmt in [0u32, 0x14, 0x3C, 0x05, 0x15] {
        let mut push = vec![0u32; 10];
        push[1] = (fmt << 20) | (1 << 30);
        push[2] = 1 << 14;
        push[8] = 0x5000;
        let mut mem = std::collections::BTreeMap::new();
        let mut images = crate::spirv::tests::WaveImages::default();
        images
            .sampled_2d
            .insert(0, (2, 2, vec![[0u32; 4]; 4]));
        eval_spirv_wave_images(&module.words, &push, 4, &mut mem, &mut images);
        for lane in 0..4u64 {
            assert_eq!(
                [
                    mem[&0x5000],
                    mem[&0x5004],
                    mem[&0x5008],
                    mem[&0x500C],
                ],
                [0, 0, 0, 0],
                "slot 0 fmt {fmt:#x} lane {lane}"
            );
        }
        assert!(
            images.fetches.iter().all(|&(_, slot, ..)| slot == 0),
            "slot 0 fetches slot 0"
        );
    }
}

#[test]
fn image_load_mip_and_resinfo_dispatch_integer_and_stencil_and_guard_slot_zero() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let store_v4 = |w: &mut Vec<u32>, src: u32, byte_off: u32| {
        w.extend([
            0x7E00_02FF,
            byte_off,
            0xDC70_8000,
            (src << 8) | (16 << 16), // s[16:17]
        ]);
    };

    let mut w = Vec::new();
    // 1. 2D image_load_mip on s[0:7] at (1, 0, mip=1) -> v[4:7], stored at +0..+12
    mov_lit(&mut w, 1, 1);
    mov_lit(&mut w, 2, 0);
    mov_lit(&mut w, 3, 1);
    w.extend([
        mimg_word0_op(0x001, 1, 0xF, false), // image_load_mip dim:2D
        mimg_word1(4, 1, 0, false),
    ]);
    for ch in 0..4u32 {
        store_v4(&mut w, 4 + ch, ch * 4);
    }
    // 2. 2D image_get_resinfo on s[0:7] at mip=0 -> v[8:11], stored at +16..+28 (use v1 since store_v4 writes v0)
    mov_lit(&mut w, 1, 0);
    w.extend([
        mimg_word0_op(0x00e, 1, 0xF, false), // image_get_resinfo dim:2D
        mimg_word1(8, 1, 0, false),
    ]);
    for ch in 0..4u32 {
        store_v4(&mut w, 8 + ch, 16 + ch * 4);
    }
    // 3. Cube/CubeArray image_get_resinfo on s[8:15] at mip=0 -> v[12:15], stored at +32..+44
    w.extend([
        mimg_word0_op(0x00e, 3, 0xF, false), // image_get_resinfo dim:Cube
        mimg_word1(12, 1, 8, false),
    ]);
    for ch in 0..4u32 {
        store_v4(&mut w, 12 + ch, 32 + ch * 4);
    }
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 18, [1, 1, 1]).expect("emit load_mip/resinfo");
    dump_module("image_load_mip_resinfo_typed", &module.words);

    let raw_snan = 0x7F80_0001u32;
    let neg_seven = (-7i32) as u32;
    let mip1_uint = vec![[1, 2, 3, 4], [99, 88, 77, 66]];
    let mip1_stencil = vec![[0; 4], [0xA5, 0x11, 0x22, 0x33]];
    let mip1_sint = vec![[0; 4], [neg_seven, raw_snan, -1i32 as u32, 123]];
    let mip1_float = vec![[0; 4], [0.5f32.to_bits(), 1.0f32.to_bits(), 0, 1]];

    let run_case = |slot: u32, fmt: u32, cube_slot: u32, cube_fmt: u32, is_cube_arr: bool, mip1: Vec<[u32; 4]>| {
        let cube_type = if is_cube_arr { 13u32 } else { 11u32 };
        let mut env = interp::Env {
            push: vec![
                slot,
                fmt << 20,
                0,
                9 << 28,
                0,
                0,
                0,
                0,
                cube_slot,
                cube_fmt << 20,
                0,
                cube_type << 28,
                0,
                0,
                0,
                0,
                0x6000,
                0,
            ],
            sampled_2d: HashMap::from([(slot, (4, 4, vec![[0; 4]; 16]))]),
            sampled_mips: HashMap::from([(
                (slot, 1),
                (2, 2, 1, mip1),
            )]),
            sampled_cube: HashMap::from([(cube_slot, (8, 3, vec![]))]),
            sampled_cube_array: HashMap::from([(cube_slot, (8, 2, 2, vec![]))]),
            mip_levels: HashMap::from([(slot, 2), (cube_slot, 3)]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        (
            [
                env.memory[&0x6000],
                env.memory[&0x6004],
                env.memory[&0x6008],
                env.memory[&0x600C],
            ],
            [
                env.memory[&0x6010],
                env.memory[&0x6014],
                env.memory[&0x6018],
                env.memory[&0x601C],
            ],
            [
                env.memory[&0x6020],
                env.memory[&0x6024],
                env.memory[&0x6028],
                env.memory[&0x602C],
            ],
            env.fetch_kinds,
            env.resinfo_kinds,
        )
    };

    let assert_resinfo_semantics =
        |resinfos: &[(u32, interp::ImageScalar)], expected: &[(u32, interp::ImageScalar)]| {
            for &(slot, kind) in expected {
                assert!(
                    resinfos.iter().any(|&pair| pair == (slot, kind)),
                    "missing resinfo query for slot {slot} with {kind:?} in {resinfos:?}"
                );
                assert!(
                    resinfos
                        .iter()
                        .filter(|&&(s, _)| s == slot)
                        .all(|&(_, k)| k == kind),
                    "inconsistent resinfo scalar class for slot {slot}: {resinfos:?}"
                );
            }
        };

    let (loaded, res2d, rescube, fetches, resinfos) =
        run_case(2, 0x14, 3, 0x3C, false, mip1_uint.clone());
    assert_eq!(loaded, [99, 88, 77, 66]);
    assert_eq!(res2d, [4, 4, 0, 2]);
    assert_eq!(rescube, [8, 8, 6, 3]);
    assert_eq!(fetches, vec![(2, interp::ImageScalar::Uint)]);
    assert_resinfo_semantics(
        &resinfos,
        &[
            (2, interp::ImageScalar::Uint),
            (3, interp::ImageScalar::Uint),
        ],
    );

    let (loaded, res2d, rescube, fetches, resinfos) = run_case(4, 0x05, 5, 0x15, true, mip1_stencil);
    assert_eq!(loaded, [0, 0xA5, 0, 1]);
    assert_eq!(res2d, [4, 4, 0, 2]);
    assert_eq!(rescube, [8, 8, 12, 3]);
    assert_eq!(fetches, vec![(4, interp::ImageScalar::Uint)]);
    assert_resinfo_semantics(
        &resinfos,
        &[
            (4, interp::ImageScalar::Uint),
            (5, interp::ImageScalar::Sint),
        ],
    );

    let (loaded, res2d, rescube, fetches, resinfos) = run_case(6, 0x15, 7, 0x05, false, mip1_sint);
    assert_eq!(loaded, [neg_seven, raw_snan, -1i32 as u32, 123]);
    assert_eq!(res2d, [4, 4, 0, 2]);
    assert_eq!(rescube, [8, 8, 6, 3]);
    assert_eq!(fetches, vec![(6, interp::ImageScalar::Sint)]);
    assert_resinfo_semantics(
        &resinfos,
        &[
            (6, interp::ImageScalar::Sint),
            (7, interp::ImageScalar::Uint),
        ],
    );

    let (loaded, res2d, rescube, fetches, resinfos) = run_case(8, 0, 9, 0, true, mip1_float);
    assert_eq!(loaded, [0.5f32.to_bits(), 1.0f32.to_bits(), 0, 1]);
    assert_eq!(res2d, [4, 4, 0, 2]);
    assert_eq!(rescube, [8, 8, 12, 3]);
    assert_eq!(fetches, vec![(8, interp::ImageScalar::Float)]);
    assert_resinfo_semantics(
        &resinfos,
        &[
            (8, interp::ImageScalar::Float),
            (9, interp::ImageScalar::Float),
        ],
    );

    // Null T# slot 0 with integer/stencil format bits must never index slot 0 and returns zeros.
    for fmt in [0x14u32, 0x3C, 0x05, 0x15] {
        let (loaded, res2d, rescube, fetches, resinfos) =
            run_case(0, fmt, 0, fmt, false, mip1_uint.clone());
        assert_eq!(loaded, [0; 4]);
        assert_eq!(res2d, [0; 4]);
        assert_eq!(rescube, [0; 4]);
        assert!(fetches.is_empty());
        assert!(resinfos.is_empty());
    }
}

#[test]
fn image_store_and_store_mip_dispatch_uint_unknown_and_sint_and_guard_slot_zero() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };

    let mut w = Vec::new();
    // 1. 2D image_store via s[0:7] at (1, 2) = [v4, v5, v6, v7]
    mov_lit(&mut w, 0, 1);
    mov_lit(&mut w, 1, 2);
    mov_lit(&mut w, 4, (-42i32) as u32);
    mov_lit(&mut w, 5, i32::MIN as u32);
    mov_lit(&mut w, 6, 0x7F80_0001);
    mov_lit(&mut w, 7, 99);
    w.extend(image_store_inst(4, 0, 0, 1, false, false));

    // 2. 2D image_store_mip (mip=0) via s[8:15] at (3, 1, mip=0) = [v12..v15]
    mov_lit(&mut w, 8, 3);
    mov_lit(&mut w, 9, 1);
    mov_lit(&mut w, 10, 0); // mip = 0
    mov_lit(&mut w, 12, 0xDEAD_BEEF);
    mov_lit(&mut w, 13, 0x1234_5678);
    mov_lit(&mut w, 14, (-1i32) as u32);
    mov_lit(&mut w, 15, 7);
    w.extend([
        mimg_word0_op(0x009, 1, 0xF, false), // image_store_mip dim:2D
        mimg_word1(12, 8, 8, false),
    ]);
    w.push(0xBF81_0000);

    let m = emit_compute(&build(&w, false), &no_io(), 16, [1, 1, 1])
        .expect("emit uint_unknown/sint image_store");
    dump_module("image_store_uint_unknown_and_sint", &m.words);

    let data1 = [(-42i32) as u32, i32::MIN as u32, 0x7F80_0001, 99];
    let data2 = [0xDEAD_BEEF, 0x1234_5678, (-1i32) as u32, 7];

    // Uint Unknown (0x3C) + Sint Unknown (0x15)
    let mut env = interp::Env {
        push: vec![
            2,
            0x3C << 20,
            0,
            0x9000_0FAC,
            0,
            0,
            0,
            0,
            3,
            0x15 << 20,
            0,
            0x9000_0FAC,
            0,
            0,
            0,
            0,
        ],
        ..Default::default()
    };
    interp::run(&m.words, &mut env);
    assert_eq!(env.writes_2d, vec![(2, 1, 2, data1), (3, 3, 1, data2)]);
    assert_eq!(
        env.write_kinds,
        vec![
            (2, interp::ImageScalar::Uint, 0),
            (3, interp::ImageScalar::Sint, 0),
        ]
    );

    // R32Uint (0x14, format=33) + Float Unknown (0, format=0)
    let mut env2 = interp::Env {
        push: vec![
            4,
            0x14 << 20,
            0,
            0x9000_0FAC,
            0,
            0,
            0,
            0,
            5,
            0,
            0,
            0x9000_0FAC,
            0,
            0,
            0,
            0,
        ],
        ..Default::default()
    };
    interp::run(&m.words, &mut env2);
    assert_eq!(env2.writes_2d, vec![(4, 1, 2, data1), (5, 3, 1, data2)]);
    assert_eq!(
        env2.write_kinds,
        vec![
            (4, interp::ImageScalar::Uint, 33),
            (5, interp::ImageScalar::Float, 0),
        ]
    );

    // Slot 0 guard for Uint Unknown & Sint Unknown must never execute OpImageWrite.
    let mut env0 = interp::Env {
        push: vec![
            0,
            0x3C << 20,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0x15 << 20,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        ..Default::default()
    };
    interp::run(&m.words, &mut env0);
    assert!(env0.writes_2d.is_empty());
    assert!(env0.write_kinds.is_empty());
}

#[test]
fn image_sample_gather_and_get_lod_dispatch_integer_stencil_and_guard_compare_and_slot_zero() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let s_mov_lit = |w: &mut Vec<u32>, s: u32, imm: u32| {
        w.extend([0xBE80_03FF | (s << 16), imm]);
    };

    // 1. Compute: image_sample_lz (2D), image_gather4_lz (2D dmask 0x1/0x2/0x8),
    //    and image_sample_c_lz / image_gather4_c_lz (2D compare guarded on int/stencil).
    let mut cw = Vec::new();
    // s[0:7] = T#, s[8:11] = S# (push constants: 12 dwords)
    mov_lit(&mut cw, 0, 0.25f32.to_bits());
    mov_lit(&mut cw, 1, 0.75f32.to_bits());
    mov_lit(&mut cw, 2, 0.5f32.to_bits()); // dref = 0.5
    // v[4:7] = image_sample_lz dim:2D v[0:1], s[0:7], s[8:11]
    cw.extend([mimg_word0_op(0x027, 1, 0xF, false), mimg_word1(4, 0, 0, false) | (2 << 21)]);
    // v[8:11] = image_gather4_lz dmask:0x1 (R) dim:2D v[0:1], s[0:7], s[8:11]
    cw.extend([mimg_word0_op(0x047, 1, 0x1, false), mimg_word1(8, 0, 0, false) | (2 << 21)]);
    // v[12:15] = image_gather4_lz dmask:0x2 (G) dim:2D v[0:1], s[0:7], s[8:11]
    cw.extend([mimg_word0_op(0x047, 1, 0x2, false), mimg_word1(12, 0, 0, false) | (2 << 21)]);
    // v[16:19] = image_gather4_lz dmask:0x8 (A) dim:2D v[0:1], s[0:7], s[8:11]
    cw.extend([mimg_word0_op(0x047, 1, 0x8, false), mimg_word1(16, 0, 0, false) | (2 << 21)]);
    // v20 = image_sample_c_lz dmask:0x1 dim:2D v[21:23] (dref=0.5, u=0.25, v=0.75)
    mov_lit(&mut cw, 21, 0.5f32.to_bits());
    mov_lit(&mut cw, 22, 0.25f32.to_bits());
    mov_lit(&mut cw, 23, 0.75f32.to_bits());
    cw.extend([mimg_word0_op(0x02F, 1, 0x1, false), mimg_word1(20, 21, 0, false) | (2 << 21)]);
    // v[24:27] = image_gather4_c_lz dmask:0x1 dim:2D v[21:23], s[0:7], s[8:11]
    cw.extend([mimg_word0_op(0x04F, 1, 0x1, false), mimg_word1(24, 21, 0, false) | (2 << 21)]);

    // Store all 6 results into physical buffer at s[12:13] = 0x6000_u64.
    s_mov_lit(&mut cw, 12, 0x6000);
    s_mov_lit(&mut cw, 13, 0);
    mov_lit(&mut cw, 30, 0);
    let store4 = |cw: &mut Vec<u32>, v_base: u32, off: u32| {
        cw.extend([
            0xDC70_8000 | off,
            (v_base << 8) | (12 << 16) | 30,
            0xDC70_8000 | (off + 4),
            ((v_base + 1) << 8) | (12 << 16) | 30,
            0xDC70_8000 | (off + 8),
            ((v_base + 2) << 8) | (12 << 16) | 30,
            0xDC70_8000 | (off + 12),
            ((v_base + 3) << 8) | (12 << 16) | 30,
        ]);
    };
    store4(&mut cw, 4, 0x00);
    store4(&mut cw, 8, 0x10);
    store4(&mut cw, 12, 0x20);
    store4(&mut cw, 16, 0x30);
    cw.extend([0xDC70_8000 | 0x40, (20 << 8) | (12 << 16) | 30]);
    store4(&mut cw, 24, 0x50);
    cw.push(0xBF81_0000);

    let cm = emit_compute(&build(&cw, false), &no_io(), 12, [1, 1, 1])
        .expect("emit sample/gather/compare integer & stencil");
    dump_module("image_sample_gather_int_stencil", &cm.words);

    let raw_snan = 0x7F80_0001u32;
    let neg_seven = (-7i32) as u32;
    // 2x2 image: (0,0)=[10,20,30,40], (1,0)=[11,21,31,41], (0,1)=[12,22,32,42], (1,1)=[13,23,33,43]
    let uint_texels = vec![
        [10, 20, 30, 40],
        [11, 21, 31, 41],
        [12, 22, 32, 42],
        [13, 23, 33, 43],
    ];
    let stencil_texels = vec![
        [0x11, 0, 0, 0],
        [0x22, 0, 0, 0],
        [0x33, 0, 0, 0],
        [0x44, 0, 0, 0],
    ];
    let sint_texels = vec![
        [neg_seven, raw_snan, (-1i32) as u32, 100],
        [neg_seven - 1, raw_snan + 1, (-2i32) as u32, 101],
        [neg_seven - 2, raw_snan + 2, (-3i32) as u32, 102],
        [neg_seven - 3, raw_snan + 3, (-4i32) as u32, 103],
    ];
    let float_texels = vec![
        [0.25f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()],
        [0.8f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()],
        [0.9f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()],
        [0.1f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()],
    ];
    let mut sampled_2d = HashMap::new();
    sampled_2d.insert(2, (2, 2, uint_texels));
    sampled_2d.insert(4, (2, 2, stencil_texels));
    sampled_2d.insert(6, (2, 2, sint_texels));
    sampled_2d.insert(8, (2, 2, float_texels));

    let run_c = |slot: u32, fmt: u32| {
        let mut env = interp::Env {
            push: vec![slot, fmt << 20, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0],
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        interp::run(&cm.words, &mut env);
        let read4 = |off: u64| [env.memory[&off], env.memory[&(off + 4)], env.memory[&(off + 8)], env.memory[&(off + 12)]];
        (
            read4(0x6000),
            read4(0x6010),
            read4(0x6020),
            read4(0x6030),
            env.memory[&0x6040],
            read4(0x6050),
            env.sample_kinds,
            env.gather_kinds,
        )
    };

    let assert_kind_semantics =
        |kinds: &[(u32, interp::ImageScalar)], slot: u32, expected: interp::ImageScalar| {
            assert!(
                kinds.iter().any(|&pair| pair == (slot, expected)),
                "missing expected scalar class {expected:?} for slot {slot} in {kinds:?}"
            );
            assert!(
                kinds.iter().filter(|&&(s, _)| s == slot).all(|&(_, k)| k == expected),
                "inconsistent scalar class for slot {slot} in {kinds:?}"
            );
        };

    // UV (0.25, 0.75) in 2x2: nearest texel = (0, 1); gather_2x2 at u=0.25,v=0.75 has i=0,j=1:
    // quad = [(0,2->1), (1,2->1), (1,1), (0,1)] = [(0,1), (1,1), (1,1), (0,1)].
    // Note: R32Uint (0x3C) samples/gathers with ImageScalar::Uint, compare ops return 0.
    let (s, gr, gg, ga, sc, gc, sk, gk) = run_c(2, 0x3C);
    assert_eq!(s, [12, 22, 32, 42]);
    assert_eq!(gr, [12, 13, 13, 12]);
    assert_eq!(gg, [22, 23, 23, 22]);
    assert_eq!(ga, [42, 43, 43, 42]);
    assert_eq!(sc, 0);
    assert_eq!(gc, [0; 4]);
    assert_kind_semantics(&sk, 2, interp::ImageScalar::Uint);
    assert_kind_semantics(&gk, 2, interp::ImageScalar::Uint);

    // Stencil (0x05): sample_lz swizzles (0, s, 0, 1); gather4 R/B -> [0;4], G -> comp 0, A -> [1;4].
    let (s, gr, gg, ga, sc, gc, sk, gk) = run_c(4, 0x05);
    assert_eq!(s, [0, 0x33, 0, 1]);
    assert_eq!(gr, [0, 0, 0, 0]);
    assert_eq!(gg, [0x33, 0x44, 0x44, 0x33]);
    assert_eq!(ga, [1, 1, 1, 1]);
    assert_eq!(sc, 0);
    assert_eq!(gc, [0; 4]);
    assert_kind_semantics(&sk, 4, interp::ImageScalar::Uint);
    assert_kind_semantics(&gk, 4, interp::ImageScalar::Uint);

    // Sint (0x15): bit-exact including negative & sNaN bits!
    let (s, gr, gg, ga, sc, gc, sk, gk) = run_c(6, 0x15);
    assert_eq!(s, [neg_seven - 2, raw_snan + 2, (-3i32) as u32, 102]);
    assert_eq!(gr, [neg_seven - 2, neg_seven - 3, neg_seven - 3, neg_seven - 2]);
    assert_eq!(gg, [raw_snan + 2, raw_snan + 3, raw_snan + 3, raw_snan + 2]);
    assert_eq!(ga, [102, 103, 103, 102]);
    assert_eq!(sc, 0);
    assert_eq!(gc, [0; 4]);
    assert_kind_semantics(&sk, 6, interp::ImageScalar::Sint);
    assert_kind_semantics(&gk, 6, interp::ImageScalar::Sint);

    // Float (0): normal float sample, gather, and compare ops execute on %float.
    let (s, gr, _gg, _ga, sc, gc, sk, gk) = run_c(8, 0);
    assert_eq!(s, [0.9f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()]);
    assert_eq!(
        gr,
        [0.9f32.to_bits(), 0.1f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits()]
    );
    assert_eq!(sc, 1.0f32.to_bits()); // 0.5 < 0.9 is true -> 1.0
    assert_eq!(
        gc,
        [
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits()
        ]
    );
    assert_kind_semantics(&sk, 8, interp::ImageScalar::Float);
    assert_kind_semantics(&gk, 8, interp::ImageScalar::Float);

    // Float-only sampler (S# word 1 bit 0 = SAMPLER_FLOAT_ONLY) blocks %uint/%int
    // sample/gather and returns zero without touching descriptors, while %float works.
    let run_c_sampler = |slot: u32, fmt: u32, sampler_word1: u32| {
        let mut env = interp::Env {
            push: vec![slot, fmt << 20, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, sampler_word1, 0, 0],
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        interp::run(&cm.words, &mut env);
        let read4 = |off: u64| [env.memory[&off], env.memory[&(off + 4)], env.memory[&(off + 8)], env.memory[&(off + 12)]];
        (
            read4(0x6000),
            read4(0x6010),
            read4(0x6020),
            read4(0x6030),
            env.memory[&0x6040],
            read4(0x6050),
            env.sample_kinds,
            env.gather_kinds,
        )
    };
    for fmt in [0x14u32, 0x3C, 0x05, 0x15] {
        let slot = match fmt {
            0x05 => 4,
            0x15 => 6,
            _ => 2,
        };
        let (s, gr, gg, ga, sc, gc, sk, gk) = run_c_sampler(slot, fmt, SAMPLER_FLOAT_ONLY);
        assert_eq!(s, [0; 4]);
        assert_eq!(gr, [0; 4]);
        assert_eq!(gg, [0; 4]);
        assert_eq!(ga, [0; 4]);
        assert_eq!(sc, 0);
        assert_eq!(gc, [0; 4]);
        assert!(sk.is_empty());
        assert!(gk.is_empty());
    }
    let (s, gr, _gg, _ga, sc, gc, sk, gk) = run_c_sampler(8, 0, SAMPLER_FLOAT_ONLY);
    assert_eq!(s, [0.9f32.to_bits(), 0.5f32.to_bits(), 0.75f32.to_bits(), 1.0f32.to_bits()]);
    assert_eq!(
        gr,
        [0.9f32.to_bits(), 0.1f32.to_bits(), 0.1f32.to_bits(), 0.9f32.to_bits()]
    );
    assert_eq!(sc, 1.0f32.to_bits());
    assert_eq!(
        gc,
        [
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits()
        ]
    );
    assert_kind_semantics(&sk, 8, interp::ImageScalar::Float);
    assert_kind_semantics(&gk, 8, interp::ImageScalar::Float);

    // Slot 0 with integer/stencil format bits returns zeros and executes no sample/gather.
    for fmt in [0x14u32, 0x3C, 0x05, 0x15] {
        let (s, gr, gg, ga, sc, gc, sk, gk) = run_c(0, fmt);
        assert_eq!(s, [0; 4]);
        assert_eq!(gr, [0; 4]);
        assert_eq!(gg, [0; 4]);
        assert_eq!(ga, [0; 4]);
        assert_eq!(sc, 0);
        assert_eq!(gc, [0; 4]);
        assert!(sk.is_empty());
        assert!(gk.is_empty());
    }

    // 2. Fragment: image_get_lod (2D) dispatches %uint / %int / %float.
    let mut fw = Vec::new();
    mov_lit(&mut fw, 0, 0.5f32.to_bits());
    mov_lit(&mut fw, 1, 0.5f32.to_bits());
    fw.extend([
        mimg_word0_op(0x060, 1, 0x3, false),
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xF800_000F, // exp mrt0 v4, v5, v4, v5
        (5 << 24) | (4 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    let frag_root = RootBlock::layout(&[RootShape::Constants(12)], false).unwrap();
    let frag_binds: Vec<_> = (0..12u8)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();
    let fm = emit_fragment_root(&build(&fw, false), &no_io(), &frag_root, &frag_binds)
        .expect("emit frag get_lod");
    dump_module("image_get_lod_int_stencil", &fm.words);

    for (slot, fmt, expected_kind) in [
        (2u32, 0x3C, interp::ImageScalar::Uint),
        (4, 0x05, interp::ImageScalar::Uint),
        (6, 0x15, interp::ImageScalar::Sint),
        (8, 0, interp::ImageScalar::Float),
    ] {
        let mut fenv = interp::Env {
            push: vec![slot, fmt << 20, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0],
            query_lod: HashMap::from([(1, (0.5, 0.75))]),
            ..Default::default()
        };
        interp::run(&fm.words, &mut fenv);
        assert_eq!(
            fenv.outputs[&0][0..2],
            [0.5f32.to_bits(), 0.75f32.to_bits()]
        );
        assert_eq!(fenv.query_lod_kinds, vec![(slot, expected_kind)]);

        // With SAMPLER_FLOAT_ONLY, integer/stencil image_get_lod returns (0.0, 0.0)
        // and does not query, while float executes normally.
        let mut fenv_fo = interp::Env {
            push: vec![slot, fmt << 20, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, SAMPLER_FLOAT_ONLY, 0, 0],
            query_lod: HashMap::from([(1, (0.5, 0.75))]),
            ..Default::default()
        };
        interp::run(&fm.words, &mut fenv_fo);
        if expected_kind == interp::ImageScalar::Float {
            assert_eq!(
                fenv_fo.outputs[&0][0..2],
                [0.5f32.to_bits(), 0.75f32.to_bits()]
            );
            assert_eq!(fenv_fo.query_lod_kinds, vec![(slot, expected_kind)]);
        } else {
            assert_eq!(fenv_fo.outputs[&0][0..2], [0, 0]);
            assert!(fenv_fo.query_lod_kinds.is_empty());
        }
    }
}

pub(super) fn push_root_constants(count: u8) -> (RootBlock, Vec<(u8, SgprBinding)>) {
    let root = RootBlock::layout(&[RootShape::Constants(u32::from(count))], false).unwrap();
    let bindings = (0..count)
        .map(|s| {
            (
                s,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(s),
                },
            )
        })
        .collect();
    (root, bindings)
}

pub(super) fn store_dwords_to_buf(
    w: &mut Vec<u32>,
    out_base_vgpr: u32,
    src_vgpr_start: u32,
    count: u32,
    addr_sgpr: u8,
) {
    // Store `count` VGPRs from `src_vgpr_start` to `s[addr_sgpr:addr_sgpr+1]` + `out_base_vgpr`.
    for i in 0..count {
        w.extend([
            0xDC70_8000 | (i * 4), // global_store_dword
            (u32::from(addr_sgpr) << 16) | ((src_vgpr_start + i) << 8) | out_base_vgpr,
        ]);
    }
}

pub(super) fn assert_no_16bit_caps(words: &[u32]) {
    let insts = instructions(words);
    assert!(
        !insts
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && (a[0] == 9 || a[0] == 21)),
        "emitted SPIR-V must not declare Float16 (9) or Int16 (21) capabilities"
    );
}

#[test]
fn image_load_and_load_mip_d16_pack_float_uint_sint_and_preserve_inactive_lanes() {
    let (root, bindings) = push_root_constants(10);
    // Shader: s[0:7] = T#, s[8:9] = output buffer base.
    // Performs:
    //  - image_load dmask:0x1 d16:1 -> v10 (1 VGPR, hi16 zeroed) at (1, 0)
    //  - image_load dmask:0x3 d16:1 -> v11 (1 VGPR) at (1, 0)
    //  - image_load dmask:0x7 d16:1 -> v[12:13] (2 VGPRs, hi16 of v13 zeroed) at (1, 0)
    //  - image_load dmask:0xF d16:1 -> v[14:15] (2 VGPRs) at (1, 0)
    //  - image_load_mip dmask:0xF d16:1 -> v[16:17] (2 VGPRs) at (0, 0, mip=1)
    let mov_lit = |w: &mut Vec<u32>, r: u32, lit: u32| {
        w.extend([0x7E00_02FF | (r << 17), lit]);
    };
    let mut w = Vec::new();
    mov_lit(&mut w, 0, 1); // x = 1
    mov_lit(&mut w, 1, 0); // y = 0
    w.extend([
        mimg_word0_op(0x000, 1, 0x1, true),
        mimg_word1(10, 0, 0, false) | (1 << 31),
        mimg_word0_op(0x000, 1, 0x3, true),
        mimg_word1(11, 0, 0, false) | (1 << 31),
        mimg_word0_op(0x000, 1, 0x7, true),
        mimg_word1(12, 0, 0, false) | (1 << 31),
        mimg_word0_op(0x000, 1, 0xF, true),
        mimg_word1(14, 0, 0, false) | (1 << 31),
    ]);
    mov_lit(&mut w, 2, 0); // mip x = 0
    mov_lit(&mut w, 3, 0); // mip y = 0
    mov_lit(&mut w, 4, 1); // mip = 1
    w.extend([
        mimg_word0_op(0x001, 1, 0xF, true),
        mimg_word1(16, 2, 0, false) | (1 << 31),
    ]);
    mov_lit(&mut w, 5, 0x6000);
    store_dwords_to_buf(&mut w, 5, 10, 8, 8);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit d16 image_load + load_mip");
    assert_no_16bit_caps(&module.words);
    dump_module("image_load_d16_all_formats", &module.words);

    // 2x1 base + 1x1 mip 1
    let run_fmt = |slot: u32, fmt: u32, texel_10: [u32; 4], mip1_texel: [u32; 4]| {
        let sampled_2d = HashMap::from([(
            slot,
            (
                2u32,
                1u32,
                vec![[0, 0, 0, 0], texel_10],
            ),
        )]);
        let sampled_mips = HashMap::from([
            ((slot, 0), (2u32, 1u32, 1u32, vec![[0, 0, 0, 0], texel_10])),
            ((slot, 1), (1u32, 1u32, 1u32, vec![mip1_texel])),
        ]);
        let t_word1 = (fmt << 20) | (1 << 30); // width - 1 = 1
        let t_word2 = 0; // width_low = 0 (since width-1=1 -> [31:30]=1), height-1=0
        let mut env = interp::Env {
            push: vec![slot, t_word1, t_word2, 0x9000_0FAC, 0, 0, 0, 0, 0, 0],
            sampled_2d,
            sampled_mips,
            mip_levels: HashMap::from([(slot, 2)]),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        (0..8)
            .map(|i| env.memory[&(0x6000 + i * 4)])
            .collect::<Vec<_>>()
    };

    // Float (0): f32 -> f16 RNE packed
    let out_f = run_fmt(
        1,
        0,
        [
            0.5f32.to_bits(),
            (-1.5f32).to_bits(),
            2.0f32.to_bits(),
            0.25f32.to_bits(),
        ],
        [
            1.0f32.to_bits(),
            3.0f32.to_bits(),
            (-0.5f32).to_bits(),
            4.0f32.to_bits(),
        ],
    );
    assert_eq!(out_f[0], 0x3800); // dmask:0x1 -> (0.5, 0)
    assert_eq!(out_f[1], 0xBE00_3800); // dmask:0x3 -> (0.5, -1.5)
    assert_eq!(out_f[2], 0xBE00_3800); // dmask:0x7[0] -> (0.5, -1.5)
    assert_eq!(out_f[3], 0x4000); // dmask:0x7[1] -> (2.0, 0)
    assert_eq!(out_f[4], 0xBE00_3800); // dmask:0xF[0]
    assert_eq!(out_f[5], 0x3400_4000); // dmask:0xF[1] -> (2.0, 0.25)
    assert_eq!(out_f[6], 0x4200_3C00); // mip1 (1.0, 3.0)
    assert_eq!(out_f[7], 0x4400_B800); // mip1 (-0.5, 4.0)

    // UINT (0x3C): saturating UMin(x, 0xFFFF)
    let out_u = run_fmt(2, 0x3C, [17, 70000, 0xFFFF, 100000], [1, 2, 3, 65536]);
    assert_eq!(out_u[0], 17);
    assert_eq!(out_u[1], 0xFFFF_0011);
    assert_eq!(out_u[2], 0xFFFF_0011);
    assert_eq!(out_u[3], 0xFFFF);
    assert_eq!(out_u[4], 0xFFFF_0011);
    assert_eq!(out_u[5], 0xFFFF_FFFF);
    assert_eq!(out_u[6], 0x0002_0001);
    assert_eq!(out_u[7], 0xFFFF_0003);

    // Stencil (0x05): swizzled [0, s, 0, 1]
    let out_st = run_fmt(3, 0x05, [0x42, 0, 0, 0], [0x99, 0, 0, 0]);
    assert_eq!(out_st[4], 0x0042_0000);
    assert_eq!(out_st[5], 0x0001_0000);
    assert_eq!(out_st[6], 0x0099_0000);
    assert_eq!(out_st[7], 0x0001_0000);

    // SINT (0x15): clamping [-32768, 32767] & 0xFFFF
    let out_s = run_fmt(
        4,
        0x15,
        [(-42i32) as u32, 40000, (-40000i32) as u32, 32767],
        [(-1i32) as u32, (-32768i32) as u32, 5, 6],
    );
    assert_eq!(out_s[0], 0xFFD6);
    assert_eq!(out_s[1], 0x7FFF_FFD6);
    assert_eq!(out_s[3], 0x8000);
    assert_eq!(out_s[5], 0x7FFF_8000);
    assert_eq!(out_s[6], 0x8000_FFFF);
    assert_eq!(out_s[7], 0x0006_0005);

    // EXEC-masked `image_load d16=1`: inactive lanes keep pre-populated v10.
    let mut mw = Vec::new();
    mov_lit(&mut mw, 0, 0);
    mov_lit(&mut mw, 1, 0);
    mov_lit(&mut mw, 10, 0xCAFE_BABE); // old v10
    // v_mbcnt_lo_u32_b32 v2, -1, 0 (lane id)
    mw.extend([0xD765_0002, (128 << 9) | 193]);
    // s_mov_b64 s[22:23], exec
    mw.push(0xBE96_047E);
    // v_cmpx_eq_u32 0, v2 (only lane 0 active)
    mw.push(0x7DA4_0480);
    mw.extend([
        mimg_word0_op(0x000, 1, 0x3, true),
        mimg_word1(10, 0, 0, false) | (1 << 31),
    ]);
    // s_mov_b64 exec, s[22:23]
    mw.push(0xBEFE_0416);
    // global_store_dword v2*4 + 0x7000, v10, s[8:9]
    mw.extend([0x3406_0482, 0x4A06_06FF, 0x0000_7000]); // v3 = (lane<<2)+0x7000
    store_dwords_to_buf(&mut mw, 3, 10, 1, 8);
    mw.push(0xBF81_0000);

    let m_mod = emit_compute_root(&build(&mw, false), &no_io(), &root, &bindings, [2, 1, 1], 0)
        .expect("emit exec-masked d16 image_load");
    assert_no_16bit_caps(&m_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let mut wimg = WaveImages {
        sampled_2d: HashMap::from([(
            1,
            (
                1u32,
                1u32,
                vec![[0.5f32.to_bits(), 1.0f32.to_bits(), 0, 0]],
            ),
        )]),
        ..Default::default()
    };
    eval_spirv_wave_images(
        &m_mod.words,
        &[1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 0, 0],
        2,
        &mut mem,
        &mut wimg,
    );
    assert_eq!(mem[&0x7000], 0x3C00_3800);
    assert_eq!(mem[&0x7004], 0xCAFE_BABE);
}

#[test]
fn image_sample_and_gather4_d16_pack_float_uint_sint_and_compare() {
    let (root, bindings) = push_root_constants(14);
    // s[0:7] = T#, s[8:11] = S#, s[12:13] = output buffer.
    let mov_lit = |w: &mut Vec<u32>, r: u32, lit: u32| {
        w.extend([0x7E00_02FF | (r << 17), lit]);
    };
    let mut w = Vec::new();
    mov_lit(&mut w, 0, 0.25f32.to_bits()); // u
    mov_lit(&mut w, 1, 0.75f32.to_bits()); // v
    // 1. image_sample_lz v10, v[0:1], s[0:7], s[8:11] dmask:0x1 d16:1
    w.extend([
        mimg_word0_op(0x027, 1, 0x1, false),
        mimg_word1(10, 0, 0, false) | (2 << 21) | (1 << 31),
    ]);
    // 2. image_sample_lz v[11:12], v[0:1], s[0:7], s[8:11] dmask:0x7 d16:1
    w.extend([
        mimg_word0_op(0x027, 1, 0x7, false),
        mimg_word1(11, 0, 0, false) | (2 << 21) | (1 << 31),
    ]);
    // 3. image_gather4_lz v[13:14], v[0:1], s[0:7], s[8:11] dmask:0x1 d16:1
    w.extend([
        mimg_word0_op(0x047, 1, 0x1, false),
        mimg_word1(13, 0, 0, false) | (2 << 21) | (1 << 31),
    ]);
    // 4. image_sample_c_lz v15, v[2:4], s[0:7], s[8:11] dmask:0x3 d16:1 (v2=dref, v3=u, v4=v)
    mov_lit(&mut w, 2, 0.5f32.to_bits());
    mov_lit(&mut w, 3, 0.25f32.to_bits());
    mov_lit(&mut w, 4, 0.75f32.to_bits());
    w.extend([
        mimg_word0_op(0x02F, 1, 0x3, false),
        mimg_word1(15, 2, 0, false) | (2 << 21) | (1 << 31),
    ]);
    // 5. image_gather4_c_lz v[16:17], v[2:4], s[0:7], s[8:11] dmask:0x1 d16:1
    w.extend([
        mimg_word0_op(0x04F, 1, 0x1, false),
        mimg_word1(16, 2, 0, false) | (2 << 21) | (1 << 31),
    ]);
    mov_lit(&mut w, 5, 0x6000);
    store_dwords_to_buf(&mut w, 5, 10, 8, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit d16 sample + gather4 + compare");
    assert_no_16bit_caps(&module.words);
    dump_module("image_sample_gather_d16", &module.words);

    let sampled_2d = HashMap::from([
        (
            1u32,
            (
                2u32,
                2u32,
                vec![
                    [0.25f32.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 1.5f32.to_bits()],
                    [0.5f32.to_bits(), 1.0f32.to_bits(), 1.5f32.to_bits(), 2.0f32.to_bits()],
                    [0.9f32.to_bits(), (-1.0f32).to_bits(), 2.5f32.to_bits(), 3.0f32.to_bits()],
                    [0.1f32.to_bits(), 4.0f32.to_bits(), 5.0f32.to_bits(), (-2.0f32).to_bits()],
                ],
            ),
        ),
        (
            2u32,
            (
                2u32,
                2u32,
                vec![
                    [10, 20, 30, 40],
                    [11, 21, 31, 41],
                    [12, 70000, 32, 42],
                    [13, 23, 33, 43],
                ],
            ),
        ),
        (
            3u32,
            (
                2u32,
                2u32,
                vec![
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [(-50000i32) as u32, 40000, (-7i32) as u32, 0],
                    [50, 0, 0, 0],
                ],
            ),
        ),
    ]);

    let run = |slot: u32, fmt: u32| {
        let mut env = interp::Env {
            push: vec![slot, fmt << 20, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            sampled_2d: sampled_2d.clone(),
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        (0..8)
            .map(|i| env.memory[&(0x6000 + i * 4)])
            .collect::<Vec<_>>()
    };

    let f_out = run(1, 0);
    // At (0.25, 0.75) in 2x2: texel (0, 1) = [0.9, -1.0, 2.5, 3.0]
    // 0.9f32 -> f16 RNE = 0x3B33
    assert_eq!(f_out[0], 0x3B33);
    assert_eq!(f_out[1], 0xBC00_3B33);
    assert_eq!(f_out[2], 0x4100);
    // gather4_lz R at (0.25, 0.75) -> quad [(0,1)=0.9, (1,1)=0.1, (1,1)=0.1, (0,1)=0.9]
    // 0.1f32 -> f16 RNE = 0x2E66
    assert_eq!(f_out[3], 0x2E66_3B33);
    assert_eq!(f_out[4], 0x3B33_2E66);
    // sample_c_lz (dref=0.5 < 0.9 -> 1.0f16=0x3C00; dmask:0x3 -> ch1=0.0)
    assert_eq!(f_out[5], 0x0000_3C00);
    // gather4_c_lz (dref=0.5 < [0.9, 0.1, 0.1, 0.9] -> [1.0, 0.0, 0.0, 1.0])
    assert_eq!(f_out[6], 0x0000_3C00);
    assert_eq!(f_out[7], 0x3C00_0000);

    let u_out = run(2, 0x3C);
    assert_eq!(u_out[0], 12);
    assert_eq!(u_out[1], 0xFFFF_000C);
    assert_eq!(u_out[2], 32);
    assert_eq!(u_out[3], 0x000D_000C);
    assert_eq!(u_out[4], 0x000C_000D);
    assert_eq!(u_out[5], 0);
    assert_eq!(u_out[6], 0);
    assert_eq!(u_out[7], 0);

    let s_out = run(3, 0x15);
    assert_eq!(s_out[0], 0x8000);
    assert_eq!(s_out[1], 0x7FFF_8000);
    assert_eq!(s_out[2], 0xFFF9);
    assert_eq!(s_out[3], 0x0032_8000);
    assert_eq!(s_out[4], 0x8000_0032);
}

#[test]
fn image_store_and_store_mip_d16_unpack_float_uint_sint() {
    let (root, bindings) = push_root_constants(8);
    let mov_lit = |w: &mut Vec<u32>, r: u32, lit: u32| {
        w.extend([0x7E00_02FF | (r << 17), lit]);
    };
    let mut w = Vec::new();
    // image_store d16=1 at (1, 2): v[2:3]
    mov_lit(&mut w, 0, 1);
    mov_lit(&mut w, 1, 2);
    mov_lit(&mut w, 2, 0xBC00_3800); // (0.5f16, -1.0f16) or (0x3800, 0xBC00)
    mov_lit(&mut w, 3, 0x8000_7FFF); // (32767, -32768) or (0x7FFF, 0x8000)
    w.extend([
        mimg_word0_op(0x008, 1, 0xF, true),
        mimg_word1(2, 0, 0, false) | (1 << 31),
    ]);
    // image_store_mip d16=1, a16=1 at (x=2, y=1, mip=0): v[4:5] packed coords (2 | 1<<16), mip=0
    mov_lit(&mut w, 4, (1 << 16) | 2);
    mov_lit(&mut w, 5, 0);
    mov_lit(&mut w, 6, 0xFFFF_002A); // (42, 65535 / -1)
    mov_lit(&mut w, 7, 0xFED4_0005); // (5, -300)
    w.extend([
        mimg_word0_op(0x009, 1, 0xF, true),
        mimg_word1(6, 4, 0, true) | (1 << 31),
    ]);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit d16 image_store + image_store_mip");
    assert_no_16bit_caps(&module.words);
    dump_module("image_store_d16_all_formats", &module.words);

    let run = |slot: u32, fmt: u32| {
        let mut env = interp::Env {
            push: vec![slot, fmt << 20, 0, 0x9000_0FAC, 0, 0, 0, 0],
            ..Default::default()
        };
        interp::run(&module.words, &mut env);
        (env.writes_2d, env.write_kinds)
    };

    // Float (0): f16 -> f32
    let (wf, kf) = run(1, 0);
    assert_eq!(
        wf,
        vec![
            (
                1,
                1,
                2,
                [
                    0.5f32.to_bits(),
                    (-1.0f32).to_bits(),
                    0x7FC0_0000, // 0x7FFF is f16 NaN -> canonical qNaN
                    (-0.0f32).to_bits(), // 0x8000 is f16 -0.0
                ]
            ),
            (
                1,
                2,
                1,
                [
                    0x3628_0000, // 0x002A = 42 * 2^-24
                    0xFFC0_0000, // 0xFFFF = -qNaN
                    0x34A0_0000, // 0x0005 = 5 * 2^-24
                    0xFFC0_0000, // 0xFED4 = -qNaN
                ]
            ),
        ]
    );
    assert_eq!(kf, vec![(1, interp::ImageScalar::Float, 0), (1, interp::ImageScalar::Float, 0)]);

    // UINT (0x3C / FORMAT_UINT_UNKNOWN): zero-extended u16
    let (wu, ku) = run(2, 0x3C);
    assert_eq!(
        wu,
        vec![
            (2, 1, 2, [0x3800, 0xBC00, 0x7FFF, 0x8000]),
            (2, 2, 1, [42, 0xFFFF, 5, 0xFED4]),
        ]
    );
    assert_eq!(ku, vec![(2, interp::ImageScalar::Uint, 0), (2, interp::ImageScalar::Uint, 0)]);

    // SINT (0x15 / FORMAT_SINT_UNKNOWN): sign-extended i16!
    let (ws, ks) = run(3, 0x15);
    assert_eq!(
        ws,
        vec![
            (3, 1, 2, [0x3800, (-0x4400i32) as u32, 32767, (-32768i32) as u32]),
            (3, 2, 1, [42, (-1i32) as u32, 5, (-300i32) as u32]),
        ]
    );
    assert_eq!(ks, vec![(3, interp::ImageScalar::Sint, 0), (3, interp::ImageScalar::Sint, 0)]);
}

#[test]
fn image_sample_get_lod_and_atomic_a16_follow_table44_layout() {
    let (root, bindings) = push_root_constants(14);
    let mov_lit = |w: &mut Vec<u32>, r: u32, lit: u32| {
        w.extend([0x7E00_02FF | (r << 17), lit]);
    };
    let pack16 = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);

    // Compute test covering:
    //  1. 1D image_sample_l a16=1: v0 = (u=0.25, lod=0.0) (1 VGPR!)
    //  2. 2D image_sample_l_o a16=1: v1 = offset(dx=1,dy=0), v2 = (u=0.25, v=0.25), v3 = (lod=0.0, pad)
    //  3. 3D image_sample_d a16=1 (GFX10.3: 32-bit derivatives in v[40:45], 16-bit coords in v[46:47])
    //  4. 2DArray image_sample_lz a16=1: v[10:11] = [(0.25, 0.75), (2.0, 0)]
    //  5. Cube image_sample_lz a16=1: v[12:13] = [(0.5, 0.5), (2.0, 0)]
    //  6. 2D image_atomic_add a16=1 unorm=1 glc=1: v14 = (x=3 | y<<16=1<<16), v15 = 7
    let mut w = Vec::new();
    mov_lit(&mut w, 0, pack16(0x3400, 0x0000)); // 1D u=0.25, lod=0.0
    w.extend([
        mimg_word0_op(0x024, 0, 0xF, false),
        mimg_word1(16, 0, 0, true) | (2 << 21),
    ]);
    mov_lit(&mut w, 1, 1); // offset dx = +1 (32-bit whole VGPR!)
    mov_lit(&mut w, 2, pack16(0x3400, 0x3400)); // 2D (0.25, 0.25)
    mov_lit(&mut w, 3, pack16(0x0000, 0x0000)); // lod=0.0
    w.extend([
        mimg_word0_op(0x034, 1, 0xF, false),
        mimg_word1(20, 1, 0, true) | (2 << 21),
    ]);
    mov_lit(&mut w, 40, 0.5f32.to_bits());
    mov_lit(&mut w, 41, 0.25f32.to_bits());
    mov_lit(&mut w, 42, 0.125f32.to_bits());
    mov_lit(&mut w, 43, 0.25f32.to_bits());
    mov_lit(&mut w, 44, 0.5f32.to_bits());
    mov_lit(&mut w, 45, 0.25f32.to_bits());
    mov_lit(&mut w, 46, pack16(0x3400, 0x3800));
    mov_lit(&mut w, 47, pack16(0x3A00, 0x0000));
    w.extend([
        mimg_word0_op(0x022, 2, 0xF, false),
        mimg_word1(24, 40, 0, true) | (2 << 21),
    ]);
    mov_lit(&mut w, 10, pack16(0x3400, 0x3A00));
    mov_lit(&mut w, 11, pack16(0x4000, 0x0000)); // slice = 2.0
    w.extend([
        mimg_word0_op(0x027, 5, 0xF, false),
        mimg_word1(28, 10, 0, true) | (2 << 21),
    ]);
    mov_lit(&mut w, 12, pack16(0x3E00, 0x3E00)); // s=1.5, t=1.5 (face center)
    mov_lit(&mut w, 13, pack16(0x4000, 0x0000)); // face = 2.0
    w.extend([
        mimg_word0_op(0x027, 3, 0xF, false),
        mimg_word1(32, 12, 0, true) | (2 << 21),
    ]);
    mov_lit(&mut w, 14, (1 << 16) | 3); // x=3, y=1
    mov_lit(&mut w, 15, 7);
    w.extend([
        mimg_word0_op(0x011, 1, 0x1, true) | (1 << 13), // image_atomic_add unorm=1 glc=1
        mimg_word1(15, 14, 0, true),
    ]);
    mov_lit(&mut w, 36, 0x6000);
    store_dwords_to_buf(&mut w, 36, 16, 4, 12);
    mov_lit(&mut w, 36, 0x6010);
    store_dwords_to_buf(&mut w, 36, 20, 4, 12);
    mov_lit(&mut w, 36, 0x6020);
    store_dwords_to_buf(&mut w, 36, 24, 4, 12);
    mov_lit(&mut w, 36, 0x6030);
    store_dwords_to_buf(&mut w, 36, 28, 4, 12);
    mov_lit(&mut w, 36, 0x6040);
    store_dwords_to_buf(&mut w, 36, 32, 4, 12);
    mov_lit(&mut w, 36, 0x6050);
    store_dwords_to_buf(&mut w, 36, 15, 1, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit a16 sample + atomic");
    assert_no_16bit_caps(&module.words);
    dump_module("image_sample_atomic_a16", &module.words);

    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_1d: HashMap::from([(1, (4, vec![[1, 2, 3, 4], [11, 12, 13, 14], [21, 22, 23, 24], [31, 32, 33, 34]]))]),
        sampled_2d: HashMap::from([(
            1,
            (
                2,
                2,
                vec![
                    [100, 0, 0, 1],
                    [200, 0, 0, 1], // (1, 0)
                    [300, 0, 0, 1],
                    [400, 0, 0, 1],
                ],
            ),
        )]),
        sampled_3d: HashMap::from([(
            1,
            (
                2,
                2,
                2,
                vec![
                    [0; 4], [0; 4], [0; 4], [0; 4],
                    [0; 4], [0; 4], [55, 66, 77, 88], [0; 4], // (0, 1, 1)
                ],
            ),
        )]),
        sampled_2d_array: HashMap::from([(
            1,
            (
                2,
                2,
                3,
                vec![
                    [0; 4], [0; 4], [0; 4], [0; 4],
                    [0; 4], [0; 4], [0; 4], [0; 4],
                    [0; 4], [0; 4], [91, 92, 93, 94], [0; 4], // slice 2, (0, 1)
                ],
            ),
        )]),
        sampled_cube: HashMap::from([(
            1,
            (
                1,
                1,
                vec![
                    [1, 0, 0, 0],
                    [2, 0, 0, 0],
                    [3, 0, 0, 0], // face 2
                    [4, 0, 0, 0],
                    [5, 0, 0, 0],
                    [6, 0, 0, 0],
                ],
            ),
        )]),
        storage_atomic: HashMap::from([((1, vec![3, 1]), 5)]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x6000], 11); // 1D texel 1
    assert_eq!(env.memory[&0x6010], 200); // 2D (0+1, 0) = (1, 0)
    assert_eq!(env.memory[&0x6020], 55); // 3D (0, 1, 1)
    assert_eq!(env.memory[&0x6030], 91); // 2DArray slice 2 (0, 1)
    assert_eq!(env.memory[&0x6040], 3); // Cube face 2
    assert_eq!(env.memory[&0x6050], 5); // atomic old value
    assert_eq!(env.storage_atomic[&(1, vec![3, 1])], 12); // 5 + 7

    // Fragment: image_get_lod a16=1, image_sample_b a16=1, image_sample_c_l a16=1, image_sample_cl a16=1,
    // plus masked_implicit helper-exact a16=1 acceptance vs non-exact refusal!
    let mut fw = Vec::new();
    mov_lit(&mut fw, 0, pack16(0x3800, 0x3800)); // 2D (0.5, 0.5)
    fw.extend([
        mimg_word0_op(0x060, 1, 0x3, false), // image_get_lod a16=1
        mimg_word1(4, 0, 0, true) | (2 << 21),
        mimg_word0_op(0x025, 1, 0x3, false), // image_sample_b a16=1 (v1=bias, v2=packed)
    ]);
    mov_lit(&mut fw, 1, 0.5f32.to_bits()); // bias (unpacked 32-bit!)
    mov_lit(&mut fw, 2, pack16(0x3800, 0x3800));
    fw.extend([
        mimg_word0_op(0x025, 1, 0x3, false),
        mimg_word1(6, 1, 0, true) | (2 << 21),
        0xF800_000F,
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    // Fix stray duplicate word from above: build clean fragment program.
    fw.clear();
    mov_lit(&mut fw, 0, pack16(0x3800, 0x3800));
    mov_lit(&mut fw, 1, 0.5f32.to_bits());
    mov_lit(&mut fw, 2, pack16(0x3800, 0x3800));
    fw.extend([
        mimg_word0_op(0x060, 1, 0x3, false),
        mimg_word1(4, 0, 0, true) | (2 << 21),
        mimg_word0_op(0x025, 1, 0x3, false),
        mimg_word1(6, 1, 0, true) | (2 << 21),
        0xF800_000F,
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    let f_mod = emit_fragment_root(&build(&fw, false), &no_io(), &root, &bindings)
        .expect("emit fragment get_lod + sample_b a16");
    assert_no_16bit_caps(&f_mod.words);
    dump_module("image_frag_a16", &f_mod.words);

    // Masked implicit sample under s_wqm + narrowed EXEC with a16=1:
    // helper-exact packed coord VGPR (under s_wqm) succeeds; unbracketed VGPR refuses.
    let masked_ok = [
        0xBE8E_047Eu32, // s_mov_b64 s[14:15], exec
        0xBEFE_0A7E,    // s_wqm_b64 exec, exec
        0x7E00_02FF,
        pack16(0x3800, 0x3800),
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0 (narrow EXEC)
        mimg_word0_op(0x020, 1, 0xF, false),
        mimg_word1(4, 0, 0, true) | (2 << 21),
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xF800_000F,
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ];
    emit_fragment_root(&build(&masked_ok, false), &no_io(), &root, &bindings)
        .expect("helper-exact a16 masked implicit sample");

    let masked_bad = [
        0xBE8E_047Eu32, // s_mov_b64 s[14:15], exec
        0x7E02_0280,    // v_mov_b32 v1, 0
        0x7DA4_0280,    // v_cmpx_eq_u32 0, v1 (narrows EXEC first!)
        0x7E00_02FF,
        pack16(0x3800, 0x3800), // written under narrowed EXEC -> NOT helper_exact!
        mimg_word0_op(0x020, 1, 0xF, false),
        mimg_word1(4, 0, 0, true) | (2 << 21),
        0xBEFE_040E,
        0xF800_000F,
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ];
    let err = emit_fragment_root(&build(&masked_bad, false), &no_io(), &root, &bindings).unwrap_err();
    assert_eq!(
        err,
        ShaderError::Unsupported {
            offset: 20,
            what: "masked image sample helper lane",
        }
    );
}

#[test]
fn image_sample_gather4_get_lod_and_atomic_unorm_normalize_spatial_coords() {
    let (root, bindings) = push_root_constants(14);
    let mov_lit = |w: &mut Vec<u32>, r: u32, lit: u32| {
        w.extend([0x7E00_02FF | (r << 17), lit]);
    };
    let pack16 = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);

    // Compute:
    //  1. 1D image_sample_lz unorm=1: v0 = 2.5 (on width=5 -> 0.5)
    //  2. 1DArray image_sample_lz unorm=1: v1 = 3.5 (on width=5 -> 0.7), v2 = 2.0 (slice NOT normalized!)
    //  3. 2D image_sample_lz unorm=1: v3 = 4.5 (width=6 -> 0.75), v4 = 1.5 (height=4 -> 0.375)
    //  4. 2DArray image_sample_lz unorm=1: v5 = 2.5 (width=5), v6 = 1.5 (height=3), v7 = 2.0 (slice=2 NOT normalized!)
    //  5. 3D image_sample_lz unorm=1: v8 = 1.5 (w=2), v9 = 2.5 (h=4), v10 = 1.5 (d=3)
    //  6. 2D image_sample_d unorm=1: ddx=(2.0, 1.0), ddy=(0.5, 2.0), coords=(1.5, 2.5)
    //  7. 2DArray image_gather4_lz unorm=1 a16=1 d16=1: v[17:18] = [(3.0, 2.0), (1.0, 0)] -> v[34:35]
    let mut w = Vec::new();
    mov_lit(&mut w, 0, 2.5f32.to_bits());
    w.extend([
        mimg_word0_op(0x027, 0, 0xF, true),
        mimg_word1(20, 0, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut w, 1, 3.5f32.to_bits());
    mov_lit(&mut w, 2, 2.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x027, 4, 0xF, true),
        mimg_word1(24, 1, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut w, 3, 4.5f32.to_bits());
    mov_lit(&mut w, 4, 1.5f32.to_bits());
    w.extend([
        mimg_word0_op(0x027, 1, 0xF, true),
        mimg_word1(28, 3, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut w, 5, 2.5f32.to_bits());
    mov_lit(&mut w, 6, 1.5f32.to_bits());
    mov_lit(&mut w, 7, 2.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x027, 5, 0xF, true),
        mimg_word1(32, 5, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut w, 8, 1.5f32.to_bits());
    mov_lit(&mut w, 9, 2.5f32.to_bits());
    mov_lit(&mut w, 10, 1.5f32.to_bits());
    w.extend([
        mimg_word0_op(0x027, 2, 0xF, true),
        mimg_word1(36, 8, 0, false) | (2 << 21),
    ]);
    mov_lit(&mut w, 11, 2.0f32.to_bits());
    mov_lit(&mut w, 12, 1.0f32.to_bits());
    mov_lit(&mut w, 13, 0.5f32.to_bits());
    mov_lit(&mut w, 14, 2.0f32.to_bits());
    mov_lit(&mut w, 15, 1.5f32.to_bits());
    mov_lit(&mut w, 16, 2.5f32.to_bits());
    w.extend([
        mimg_word0_op(0x022, 1, 0xF, true),
        mimg_word1(40, 11, 0, false) | (2 << 21),
    ]);
    // 2DArray gather4_lz unorm=1 a16=1 d16=1 at (3.0, 2.0, slice=1.0) on 5x3x3
    mov_lit(&mut w, 17, pack16(0x4200, 0x4000)); // 3.0, 2.0
    mov_lit(&mut w, 18, pack16(0x3C00, 0x0000)); // slice = 1.0
    w.extend([
        mimg_word0_op(0x047, 5, 0x1, true),
        mimg_word1(44, 17, 0, true) | (2 << 21) | (1 << 31),
    ]);

    mov_lit(&mut w, 50, 0x6000);
    store_dwords_to_buf(&mut w, 50, 20, 4, 12);
    mov_lit(&mut w, 50, 0x6010);
    store_dwords_to_buf(&mut w, 50, 24, 4, 12);
    mov_lit(&mut w, 50, 0x6020);
    store_dwords_to_buf(&mut w, 50, 28, 4, 12);
    mov_lit(&mut w, 50, 0x6030);
    store_dwords_to_buf(&mut w, 50, 32, 4, 12);
    mov_lit(&mut w, 50, 0x6040);
    store_dwords_to_buf(&mut w, 50, 36, 4, 12);
    mov_lit(&mut w, 50, 0x6050);
    store_dwords_to_buf(&mut w, 50, 40, 4, 12);
    mov_lit(&mut w, 50, 0x6060);
    store_dwords_to_buf(&mut w, 50, 44, 2, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit unorm sample + gather4");
    assert_no_16bit_caps(&module.words);
    assert!(
        instructions(&module.words)
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 50),
        "unorm=1 must declare OpCapability ImageQuery (50)"
    );
    dump_module("image_sample_unorm_all_dims", &module.words);

    // Ensure non-unorm `image_sample_lz` does NOT emit ImageQuery.
    let mut norm_w = Vec::new();
    mov_lit(&mut norm_w, 0, 0.5f32.to_bits());
    mov_lit(&mut norm_w, 1, 0.5f32.to_bits());
    norm_w.extend([
        mimg_word0_op(0x027, 1, 0xF, false),
        mimg_word1(2, 0, 0, false) | (2 << 21),
        0xBF81_0000,
    ]);
    let norm_mod = emit_compute_root(&build(&norm_w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit non-unorm");
    assert!(
        !instructions(&norm_mod.words)
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 50),
        "non-unorm sample must not declare OpCapability ImageQuery (50)"
    );

    let tex1d: Vec<[u32; 4]> = (0..5).map(|x| [100 + x, 0, 0, 0]).collect();
    let tex1da: Vec<[u32; 4]> = (0..3)
        .flat_map(|s| (0..5).map(move |x| [s * 10 + x, 0, 0, 0]))
        .collect();
    let tex2d: Vec<[u32; 4]> = (0..4)
        .flat_map(|y| (0..6).map(move |x| [y * 10 + x, 0, 0, 0]))
        .collect();
    let tex2da: Vec<[u32; 4]> = (0..3)
        .flat_map(|s| {
            (0..3).flat_map(move |y| {
                (0..5).map(move |x| [((s * 100 + y * 10 + x) as f32).to_bits(), 0, 0, 0])
            })
        })
        .collect();
    let tex3d: Vec<[u32; 4]> = (0..3)
        .flat_map(|z| {
            (0..4).flat_map(move |y| (0..2).map(move |x| [z * 100 + y * 10 + x, 0, 0, 0]))
        })
        .collect();

    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_1d: HashMap::from([(1, (5, tex1d))]),
        sampled_1d_array: HashMap::from([(1, (5, 3, tex1da))]),
        sampled_2d: HashMap::from([(1, (6, 4, tex2d))]),
        sampled_2d_array: HashMap::from([(1, (5, 3, 3, tex2da))]),
        sampled_3d: HashMap::from([(1, (2, 4, 3, tex3d))]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(env.memory[&0x6000], 102); // 1D x=2
    assert_eq!(env.memory[&0x6010], 23); // 1DArray slice=2, x=3
    assert_eq!(env.memory[&0x6020], 14); // 2D (4, 1)
    assert_eq!(env.memory[&0x6030], 212.0f32.to_bits()); // 2DArray slice=2, (2, 1)
    assert_eq!(env.memory[&0x6040], 121); // 3D (1, 2, 1)
    assert_eq!(env.memory[&0x6050], 21); // 2D _d (1, 2)
    // Verify _d gradients were normalized by (6, 4): ddx=(2/6, 1/4), ddy=(0.5/6, 2/4)
    let (dx, dy) = env.last_grad.expect("last_grad");
    assert!((dx[0] - 2.0 / 6.0).abs() < 1e-6 && (dx[1] - 0.25).abs() < 1e-6);
    assert!((dy[0] - 0.5 / 6.0).abs() < 1e-6 && (dy[1] - 0.5).abs() < 1e-6);
    // 2DArray gather4_lz unorm=1 a16=1 d16=1 at (3.0, 2.0, slice=1) -> u=3/5, v=2/3 -> i=2, j=1
    // quad = [(2,2)=122, (3,2)=123, (3,1)=113, (2,1)=112] in f16!
    assert_eq!(env.memory[&0x6060], pack16(0x57A0, 0x57B0)); // 122.0f16, 123.0f16
    assert_eq!(env.memory[&0x6064], pack16(0x5710, 0x5700)); // 113.0f16, 112.0f16

    // Fragment: image_get_lod unorm=1 on 2DArray (slice NOT included in get_lod coords!)
    let mut fw = Vec::new();
    mov_lit(&mut fw, 0, 2.5f32.to_bits());
    mov_lit(&mut fw, 1, 1.5f32.to_bits());
    mov_lit(&mut fw, 2, 1.0f32.to_bits());
    fw.extend([
        mimg_word0_op(0x060, 5, 0x3, true), // image_get_lod 2DArray unorm=1
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xF800_000F,
        (5 << 24) | (4 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    let f_mod = emit_fragment_root(&build(&fw, false), &no_io(), &root, &bindings)
        .expect("emit frag image_get_lod 2DArray unorm");
    assert!(instructions(&f_mod.words)
        .iter()
        .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 50));
    dump_module("image_frag_get_lod_unorm", &f_mod.words);
}

#[test]
fn image_gather4_l_const_zero_lowers_and_nonzero_or_dynamic_refuses() {
    let (root, bindings) = push_root_constants(14);
    let mov_lit = |w: &mut Vec<u32>, r: u32, lit: u32| {
        w.extend([0x7E00_02FF | (r << 17), lit]);
    };
    let pack16 = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);

    // 1. Compute: all 4 const-0 `_l` variants (+0.0 and -0.0, a16=0 and a16=1)
    let mut w = Vec::new();
    // image_gather4_l 2D (+0.0, a16=0)
    mov_lit(&mut w, 0, 0.25f32.to_bits());
    mov_lit(&mut w, 1, 0.75f32.to_bits());
    mov_lit(&mut w, 2, 0x0000_0000);
    w.extend([
        mimg_word0_op(0x044, 1, 0x2, false), // G channel
        mimg_word1(20, 0, 0, false) | (2 << 21),
    ]);
    // image_gather4_l_o 2D (-0.0, a16=1, lod in lo16 of last VGPR!)
    mov_lit(&mut w, 3, (1 << 8) | 1); // dx=1, dy=1
    mov_lit(&mut w, 4, pack16(0x3400, 0x3A00)); // u=0.25, v=0.75
    mov_lit(&mut w, 5, pack16(0x8000, 0x3C00)); // lod=-0.0 in lo16, junk in pad hi16!
    w.extend([
        mimg_word0_op(0x054, 1, 0x1, false),
        mimg_word1(24, 3, 0, true) | (2 << 21),
    ]);
    // image_gather4_c_l 2D (-0.0, a16=0)
    mov_lit(&mut w, 6, 0.5f32.to_bits()); // dref
    mov_lit(&mut w, 7, 0.25f32.to_bits());
    mov_lit(&mut w, 8, 0.75f32.to_bits());
    mov_lit(&mut w, 9, 0x8000_0000); // -0.0
    w.extend([
        mimg_word0_op(0x04C, 1, 0x1, false),
        mimg_word1(28, 6, 0, false) | (2 << 21),
    ]);
    // image_gather4_c_l_o 2DArray (a16=1, lod=+0.0 in hi16 of last VGPR!)
    mov_lit(&mut w, 10, 0); // offset=0
    mov_lit(&mut w, 11, 0.5f32.to_bits()); // dref
    mov_lit(&mut w, 12, pack16(0x3400, 0x3A00)); // (0.25, 0.75)
    mov_lit(&mut w, 13, pack16(0x3C00, 0x0000)); // slice=1.0, lod=+0.0 in hi16!
    w.extend([
        mimg_word0_op(0x05C, 5, 0x1, false),
        mimg_word1(32, 10, 0, true) | (2 << 21),
    ]);
    // image_gather4_l Cube (a16=1, lod=-0.0 in hi16 of last VGPR!)
    mov_lit(&mut w, 14, pack16(0x3E00, 0x3E00)); // s=1.5, t=1.5 (face center)
    mov_lit(&mut w, 15, pack16(0x4000, 0x8000)); // face=2.0, lod=-0.0 in hi16!
    w.extend([
        mimg_word0_op(0x044, 3, 0x1, false),
        mimg_word1(36, 14, 0, true) | (2 << 21),
    ]);

    mov_lit(&mut w, 40, 0x6000);
    store_dwords_to_buf(&mut w, 40, 20, 4, 12);
    mov_lit(&mut w, 40, 0x6010);
    store_dwords_to_buf(&mut w, 40, 24, 4, 12);
    mov_lit(&mut w, 40, 0x6020);
    store_dwords_to_buf(&mut w, 40, 28, 4, 12);
    mov_lit(&mut w, 40, 0x6030);
    store_dwords_to_buf(&mut w, 40, 32, 4, 12);
    mov_lit(&mut w, 40, 0x6040);
    store_dwords_to_buf(&mut w, 40, 36, 4, 12);
    w.push(0xBF81_0000);

    let module = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit const-0 gather4_l variants");
    dump_module("image_gather4_l_const_zero", &module.words);

    let t2d = vec![
        [0.1f32.to_bits(), 10, 0, 0],
        [0.2f32.to_bits(), 20, 0, 0],
        [0.9f32.to_bits(), 30, 0, 0],
        [0.3f32.to_bits(), 40, 0, 0],
    ];
    let t2da = vec![
        [0; 4], [0; 4], [0; 4], [0; 4],
        [0.8f32.to_bits(); 4], [0.2f32.to_bits(); 4], [0.9f32.to_bits(); 4], [0.4f32.to_bits(); 4],
    ];
    let tcube: Vec<[u32; 4]> = (0..6).map(|f| [100 + f, 0, 0, 0]).collect();
    let mut env = interp::Env {
        push: vec![1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        sampled_2d: HashMap::from([(1, (2, 2, t2d))]),
        sampled_2d_array: HashMap::from([(1, (2, 2, 2, t2da))]),
        sampled_cube: HashMap::from([(1, (1, 1, tcube))]),
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    // 2D at (0.25, 0.75): i=0, j=1 -> [(0,1)=30, (1,1)=40, (1,1)=40, (0,1)=30]
    assert_eq!(
        [env.memory[&0x6000], env.memory[&0x6004], env.memory[&0x6008], env.memory[&0x600C]],
        [30, 40, 40, 30]
    );
    // 2D _o (+1,+1) at (0.25, 0.75): i=1, j=2 -> clamped (1,1)=0.3
    assert_eq!(
        [env.memory[&0x6010], env.memory[&0x6014], env.memory[&0x6018], env.memory[&0x601C]],
        [0.3f32.to_bits(); 4]
    );
    // 2D _c_l dref=0.5 < [0.9, 0.3, 0.3, 0.9] -> [1.0, 0.0, 0.0, 1.0]
    assert_eq!(
        [env.memory[&0x6020], env.memory[&0x6024], env.memory[&0x6028], env.memory[&0x602C]],
        [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()]
    );
    // 2DArray slice 1 _c_l_o dref=0.5 < [0.9, 0.4, 0.4, 0.9] -> [1.0, 0.0, 0.0, 1.0]
    assert_eq!(
        [env.memory[&0x6030], env.memory[&0x6034], env.memory[&0x6038], env.memory[&0x603C]],
        [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()]
    );
    // Cube face 2
    assert_eq!(
        [env.memory[&0x6040], env.memory[&0x6044], env.memory[&0x6048], env.memory[&0x604C]],
        [102; 4]
    );

    // 2. Fragment: const-0 image_gather4_l succeeds and passes spirv-val.
    let mut fw = Vec::new();
    mov_lit(&mut fw, 0, 0.25f32.to_bits());
    mov_lit(&mut fw, 1, 0.75f32.to_bits());
    mov_lit(&mut fw, 2, 0x8000_0000);
    fw.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xF800_1C0F,
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        0xBF81_0000,
    ]);
    let f_mod = emit_fragment_root(&build(&fw, false), &no_io(), &root, &bindings)
        .expect("emit fragment const-0 gather4_l");
    dump_module("image_frag_gather4_l_const_zero", &f_mod.words);

    // 3. Dynamic LOD and non-zero a16 LOD on 2D and 2DArray lower cleanly via 4-tap
    //    `OpImageSampleExplicitLod` (not `OpImageGather`), while Cube explicit-LOD still refuses.
    let dyn_w = [
        0x7E00_0280u32, // v0 = 0
        0x7E02_0280,    // v1 = 0
        0x7E24_02FF,    // v18 = 1.0f32
        1.0f32.to_bits(),
        0x4A04_2480, // v_add_nc_u32 v2, 0, v18 (non-constant dynamic LOD in v2)
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xBF81_0000,
    ];
    let dyn_mod =
        emit_compute_root(&build(&dyn_w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("dynamic LOD gather4_l lowers via 4-tap");
    let dyn_ops = opcodes(&dyn_mod.words);
    assert!(dyn_ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!dyn_ops.contains(&OP_IMAGE_GATHER));

    // Non-zero a16 LOD (0x3C00 = 1.0f16) on 2D and 2DArray:
    let mut a16_nz = Vec::new();
    mov_lit(&mut a16_nz, 0, pack16(0x3800, 0x3800));
    mov_lit(&mut a16_nz, 1, pack16(0x3C00, 0x0000)); // lod=1.0 in lo16
    a16_nz.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 0, 0, true) | (2 << 21),
        0xBF81_0000,
    ]);
    let a16_2d_mod =
        emit_compute_root(&build(&a16_nz, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("2D a16 non-zero LOD gather4_l lowers via 4-tap");
    let a16_2d_ops = opcodes(&a16_2d_mod.words);
    assert!(a16_2d_ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!a16_2d_ops.contains(&OP_IMAGE_GATHER));

    let mut a16_arr_nz = Vec::new();
    mov_lit(&mut a16_arr_nz, 0, pack16(0x3800, 0x3800));
    mov_lit(&mut a16_arr_nz, 1, pack16(0x0000, 0x3C00)); // slice=0.0, lod=1.0 in hi16!
    a16_arr_nz.extend([
        mimg_word0_op(0x044, 5, 0x1, false),
        mimg_word1(4, 0, 0, true) | (2 << 21),
        0xBF81_0000,
    ]);
    let a16_arr_mod = emit_compute_root(
        &build(&a16_arr_nz, false),
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("2DArray a16 non-zero LOD gather4_l lowers via 4-tap");
    let a16_arr_ops = opcodes(&a16_arr_mod.words);
    assert!(a16_arr_ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!a16_arr_ops.contains(&OP_IMAGE_GATHER));
}

#[test]
fn sweep2_demo_programs_emit_and_execute() {
    // Mirrors the exact machine words of `texload::d16_load_program`,
    // `texstore::d16_store_program`, and `texsample::vkhost::img_mods_sample_program`
    // (AGENTS.md hand-encoded shader parity rule).
    let sload_x8 = |sdata: u32, base: u32, offset: u32| {
        [
            0xF40C_0000 | ((sdata & 0x7F) << 6) | (base >> 1),
            0xFA00_0000 | offset,
        ]
    };
    let sload_x4 = |sdata: u32, base: u32, offset: u32| {
        [
            0xF408_0000 | ((sdata & 0x7F) << 6) | (base >> 1),
            0xFA00_0000 | offset,
        ]
    };
    let mov_lit = |w: &mut Vec<u32>, v: u32, lit: u32| {
        w.extend([0x7E00_02FF | (v << 17), lit]);
    };
    let pack16 = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);

    // 1. texload::d16_load_program
    let mut load_w = vec![0xBE86_0304, 0xBE87_0380];
    load_w.extend_from_slice(&sload_x8(8, 6, 0));
    load_w.extend_from_slice(&sload_x8(16, 6, 32));
    load_w.extend_from_slice(&sload_x8(24, 6, 64));
    load_w.extend_from_slice(&sload_x8(32, 6, 96));
    load_w.extend_from_slice(&sload_x8(40, 6, 128));
    load_w.extend_from_slice(&[
        0x7E02_0280,
        0x7E08_02FF,
        0xDEAD_BEEF,
        0x7E0C_02FF,
        0xDEAD_BEEF,
        0x7E28_0280,
        0x7E2A_0280,
        0x7E2C_0300,
    ]);
    for (op, dmask, vdata, vaddr, srsrc) in [
        (0x000u32, 0x1u32, 4u32, 0u32, 8u32),
        (0x000, 0x7, 5, 0, 8),
        (0x001, 0xF, 7, 20, 16),
        (0x000, 0x1, 9, 0, 24),
        (0x000, 0x1, 10, 0, 32),
        (0x000, 0x1, 11, 0, 40),
    ] {
        load_w.extend_from_slice(&[
            mimg_word0_op(op, 1, dmask, false),
            mimg_word1(vdata as u8, vaddr as u8, srsrc as u8, false) | (1 << 31),
        ]);
    }
    load_w.extend_from_slice(&[
        0x3418_0085,
        0xE078_1000,
        0x7D00_040C,
        0xE078_1010,
        0x7D00_080C,
        0xBF81_0000,
    ]);
    let load_prog = build(&load_w, false);
    let load_v0 = load_prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
        .unwrap();
    let load_io = Io {
        inputs: vec![(load_v0, crate::io::Input::ThreadIdInGroup(0))],
        ..Io::default()
    };
    let load_root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false).unwrap();
    let load_binds = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let load_mod =
        emit_compute_root(&load_prog, &load_io, &load_root, &load_binds, [2, 1, 1], 0)
            .expect("emit texload d16 demo");
    assert_no_16bit_caps(&load_mod.words);
    dump_module("texload_d16_demo", &load_mod.words);

    // 2. texstore::d16_store_program
    let mut store_w = vec![0xBE8A_0300, 0xBE8B_0380];
    store_w.extend_from_slice(&sload_x8(16, 10, 0));
    store_w.extend_from_slice(&sload_x8(24, 10, 32));
    store_w.extend_from_slice(&sload_x8(32, 10, 64));
    store_w.extend_from_slice(&sload_x8(40, 10, 96));
    store_w.extend_from_slice(&[0x3406_0290, 0x3804_0700]);
    mov_lit(&mut store_w, 4, 0xBE00_3800);
    mov_lit(&mut store_w, 5, 0x3400_4000);
    store_w.extend([
        mimg_word0_op(0x008, 1, 0xF, false),
        mimg_word1(4, 2, 16, true) | (1 << 31),
    ]);
    store_w.push(0x7E10_0302);
    mov_lit(&mut store_w, 9, 0);
    mov_lit(&mut store_w, 6, 0x4200_3C00);
    mov_lit(&mut store_w, 7, 0x4400_B800);
    store_w.extend([
        mimg_word0_op(0x008, 2, 0xF, false),
        mimg_word1(6, 8, 24, true) | (1 << 31),
    ]);
    mov_lit(&mut store_w, 9, 1);
    mov_lit(&mut store_w, 6, 0x3000_C000);
    mov_lit(&mut store_w, 7, 0x3A00_3E00);
    store_w.extend([
        mimg_word0_op(0x008, 2, 0xF, false),
        mimg_word1(6, 8, 24, true) | (1 << 31),
    ]);
    mov_lit(&mut store_w, 10, 0x0000_D431);
    mov_lit(&mut store_w, 11, 0);
    store_w.extend([
        mimg_word0_op(0x008, 1, 0xF, false),
        mimg_word1(10, 2, 32, true) | (1 << 31),
    ]);
    mov_lit(&mut store_w, 12, 0x0000_CFC7);
    mov_lit(&mut store_w, 13, 0);
    store_w.extend([0xBE8C_047E, 0x7DA4_0080]);
    store_w.extend([
        mimg_word0_op(0x008, 1, 0xF, false),
        mimg_word1(12, 2, 40, true) | (1 << 31),
    ]);
    store_w.extend([0xBEFE_040C, 0x7DA4_0081]);
    mov_lit(&mut store_w, 12, 0x0000_7FFF);
    store_w.extend([
        mimg_word0_op(0x008, 1, 0xF, false),
        mimg_word1(12, 2, 40, true) | (1 << 31),
    ]);
    store_w.extend([0xBEFE_040C, 0xBF81_0000]);
    let store_prog = build(&store_w, false);
    let store_in = |r: Reg| {
        store_prog
            .inputs
            .iter()
            .find(|(reg, _)| *reg == r)
            .map(|(_, v)| *v)
            .unwrap()
    };
    let store_io = Io {
        inputs: vec![
            (store_in(Reg::V(0)), crate::io::Input::ThreadIdInGroup(0)),
            (store_in(Reg::V(1)), crate::io::Input::ThreadIdInGroup(1)),
        ],
        ..Io::default()
    };
    let store_root = RootBlock::layout(&[RootShape::Table(1)], false).unwrap();
    let store_binds = [(0, SgprBinding::TablePtr32 { field: 0, range: 0 })];
    let store_mod =
        emit_compute_root(&store_prog, &store_io, &store_root, &store_binds, [2, 2, 1], 0)
            .expect("emit texstore d16 demo");
    assert_no_16bit_caps(&store_mod.words);
    dump_module("texstore_d16_demo", &store_mod.words);

    // 3. texsample::vkhost::img_mods_sample_program
    let mut samp_w = vec![0xBE86_0304, 0xBE87_0380, 0xBEB8_0305, 0xBEB9_0380];
    samp_w.extend_from_slice(&sload_x8(8, 6, 0));
    samp_w.extend_from_slice(&sload_x8(16, 6, 32));
    samp_w.extend_from_slice(&sload_x8(24, 6, 64));
    samp_w.extend_from_slice(&sload_x8(32, 6, 96));
    samp_w.extend_from_slice(&sload_x8(40, 6, 128));
    samp_w.extend_from_slice(&sload_x4(48, 56, 0));
    samp_w.extend_from_slice(&sload_x4(52, 56, 16));
    let emit_s = |w: &mut Vec<u32>,
                  op: u32,
                  dmask: u32,
                  dim: u32,
                  unorm: bool,
                  vdata: u8,
                  vaddr: u8,
                  srsrc: u8,
                  ssamp: u8,
                  a16: bool,
                  d16: bool| {
        w.extend([
            mimg_word0_op(op, dim, dmask, unorm),
            mimg_word1(vdata, vaddr, srsrc, a16)
                | ((u32::from(ssamp) >> 2) << 21)
                | if d16 { 1 << 31 } else { 0 },
        ]);
    };
    mov_lit(&mut samp_w, 0, pack16(0x3400, 0x3900));
    emit_s(&mut samp_w, 0x027, 0xF, 1, false, 20, 0, 8, 48, true, true);
    mov_lit(&mut samp_w, 1, pack16(0x3400, 0x3800));
    mov_lit(&mut samp_w, 2, pack16(0x4000, 0x0000));
    emit_s(&mut samp_w, 0x027, 0xF, 5, false, 22, 1, 16, 48, true, true);
    mov_lit(&mut samp_w, 3, pack16(0x3400, 0x3A00));
    mov_lit(&mut samp_w, 4, pack16(0x3A00, 0x0000));
    emit_s(&mut samp_w, 0x027, 0xF, 2, false, 24, 3, 24, 48, true, true);
    mov_lit(&mut samp_w, 5, pack16(0x3E00, 0x3E00));
    mov_lit(&mut samp_w, 6, pack16(0x4000, 0x0000));
    emit_s(&mut samp_w, 0x027, 0xF, 3, false, 26, 5, 32, 48, true, true);
    mov_lit(&mut samp_w, 7, 4.5f32.to_bits());
    mov_lit(&mut samp_w, 8, 2.5f32.to_bits());
    emit_s(&mut samp_w, 0x027, 0xF, 1, true, 28, 7, 8, 48, false, true);
    mov_lit(&mut samp_w, 9, 3.5f32.to_bits());
    mov_lit(&mut samp_w, 10, 1.5f32.to_bits());
    mov_lit(&mut samp_w, 11, 2.0f32.to_bits());
    emit_s(&mut samp_w, 0x027, 0xF, 5, true, 30, 9, 16, 48, false, true);
    mov_lit(&mut samp_w, 12, 0.5f32.to_bits());
    mov_lit(&mut samp_w, 13, 0.5f32.to_bits());
    mov_lit(&mut samp_w, 14, 0.5f32.to_bits());
    mov_lit(&mut samp_w, 15, 0.5f32.to_bits());
    mov_lit(&mut samp_w, 16, 1.5f32.to_bits());
    mov_lit(&mut samp_w, 17, 2.5f32.to_bits());
    emit_s(&mut samp_w, 0x022, 0xF, 1, true, 32, 12, 8, 48, false, true);
    mov_lit(&mut samp_w, 7, 0.25f32.to_bits());
    mov_lit(&mut samp_w, 8, 0.75f32.to_bits());
    mov_lit(&mut samp_w, 9, 0x8000_0000);
    emit_s(&mut samp_w, 0x044, 0x1, 1, false, 34, 7, 8, 48, false, false);
    emit_s(&mut samp_w, 0x047, 0x1, 1, false, 38, 7, 8, 48, false, false);
    mov_lit(&mut samp_w, 10, 0.5f32.to_bits());
    mov_lit(&mut samp_w, 11, pack16(0x3400, 0x3A00));
    mov_lit(&mut samp_w, 12, pack16(0x0000, 0x0000));
    emit_s(&mut samp_w, 0x04C, 0x1, 1, false, 42, 10, 40, 52, true, false);
    emit_s(&mut samp_w, 0x04F, 0x1, 1, false, 46, 10, 40, 52, true, false);
    mov_lit(&mut samp_w, 18, 0);
    for idx in 0..30u32 {
        let vreg = 20 + idx;
        samp_w.extend([0xE070_1000 | (idx * 4), 0x7D00_0012 | (vreg << 8)]);
    }
    samp_w.push(0xBF81_0000);
    let samp_root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], true).unwrap();
    let samp_binds = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
        (5, SgprBinding::SamplerTablePtr32),
    ];
    let samp_mod = emit_compute_root(
        &build(&samp_w, false),
        &Io::default(),
        &samp_root,
        &samp_binds,
        [1, 1, 1],
        0,
    )
    .expect("emit texsample img mods demo");
    assert_no_16bit_caps(&samp_mod.words);
    dump_module("texsample_img_mods_demo", &samp_mod.words);

    let write_words = |mem: &mut HashMap<u64, u32>, base: u64, words: &[u32]| {
        for (i, &word) in words.iter().enumerate() {
            mem.insert(base + (i as u64) * 4, word);
        }
    };
    let t_sharp = |slot: u32, fmt: u32, w: u32, h: u32, mips: u32| -> [u32; 8] {
        let w1 = (fmt << 20) | (((w - 1) & 3) << 30);
        let w2 = ((w - 1) >> 2) | ((h - 1) << 14);
        let w3 = 0x9000_0FAC | ((mips - 1) << 16);
        [slot, w1, w2, w3, 0, 0, 0, 0]
    };

    // Execute texload::d16_load_program for lanes 0 and 1.
    {
        let out_base = 0x1000_0000u64;
        let tbl_base = 0x2000_0000u64;
        let mut mem = HashMap::new();
        write_words(&mut mem, tbl_base, &t_sharp(1, 0, 4, 1, 1));
        write_words(&mut mem, tbl_base + 32, &t_sharp(2, 0, 4, 2, 2));
        write_words(&mut mem, tbl_base + 64, &t_sharp(3, 0x3C, 4, 1, 1));
        write_words(&mut mem, tbl_base + 96, &t_sharp(4, 0x3C, 4, 1, 1));
        write_words(&mut mem, tbl_base + 128, &t_sharp(5, 0x15, 4, 1, 1));

        let push = vec![
            out_base as u32,
            (out_base >> 32) as u32,
            64,
            0,
            tbl_base as u32,
            (tbl_base >> 32) as u32,
        ];
        for lane in 0..2u32 {
            let mut env = interp::Env {
                push: push.clone(),
                local_id: [lane, 0, 0],
                memory: mem.clone(),
                ..Default::default()
            };
            env.sampled_2d.insert(
                1,
                (
                    4,
                    1,
                    vec![
                        [0.5f32.to_bits(), (-1.0f32).to_bits(), 2.0f32.to_bits(), 0.25f32.to_bits()],
                        [(-0.5f32).to_bits(), 1.5f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
                        [0; 4],
                        [0; 4],
                    ],
                ),
            );
            env.mip_levels.insert(2, 2);
            env.sampled_2d.insert(
                2,
                (
                    4,
                    2,
                    vec![
                        [
                            1.0f32.to_bits(),
                            2.0f32.to_bits(),
                            (-0.5f32).to_bits(),
                            0.5f32.to_bits(),
                        ],
                        [0; 4],
                        [0; 4],
                        [0; 4],
                        [0; 4],
                        [0; 4],
                        [0; 4],
                        [0; 4],
                    ],
                ),
            );
            env.sampled_mips.insert(
                (2, 1),
                (
                    2,
                    1,
                    1,
                    vec![
                        [4.0f32.to_bits(), (-2.0f32).to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits()],
                        [0.5f32.to_bits(), 3.0f32.to_bits(), (-0.5f32).to_bits(), 2.0f32.to_bits()],
                    ],
                ),
            );
            env.sampled_2d
                .insert(3, (4, 1, vec![[42, 0, 0, 0], [65535, 0, 0, 0], [0; 4], [0; 4]]));
            env.sampled_2d
                .insert(4, (4, 1, vec![[70000, 0, 0, 0], [u32::MAX, 0, 0, 0], [0; 4], [0; 4]]));
            env.sampled_2d.insert(
                5,
                (
                    4,
                    1,
                    vec![
                        [(-50000i32) as u32, 0, 0, 0],
                        [50000, 0, 0, 0],
                        [0; 4],
                        [0; 4],
                    ],
                ),
            );
            interp::run(&load_mod.words, &mut env);
            mem = env.memory;
        }
        let read_lane = |lane: u64, i: u64| mem[&(out_base + lane * 32 + i * 4)];
        // Lane 0: dmask 0x1 -> 0x0000_3800, dmask 0x7 -> [0xBC00_3800, 0x0000_4000]
        assert_eq!(read_lane(0, 0), 0x0000_3800);
        assert_eq!(read_lane(0, 1), 0xBC00_3800);
        assert_eq!(read_lane(0, 2), 0x0000_4000);
        assert_eq!(read_lane(0, 3), 0x4000_3C00); // mip0 (0,0): (1.0, 2.0)
        assert_eq!(read_lane(0, 4), 0x3800_B800); // mip0 (0,0): (-0.5, 0.5)
        assert_eq!(read_lane(0, 5), 42);
        assert_eq!(read_lane(0, 6), 65535);
        assert_eq!(read_lane(0, 7), 0x8000);
        // Lane 1: dmask 0x1 -> 0x0000_B800, dmask 0x7 -> [0x3E00_B800, 0x0000_0000]
        assert_eq!(read_lane(1, 0), 0x0000_B800);
        assert_eq!(read_lane(1, 1), 0x3E00_B800);
        assert_eq!(read_lane(1, 2), 0x0000_0000);
        assert_eq!(read_lane(1, 3), 0xC000_4400); // mip1 (0,0): (4.0, -2.0)
        assert_eq!(read_lane(1, 4), 0x3C00_3400); // mip1 (0,0): (0.25, 1.0)
        assert_eq!(read_lane(1, 5), 65535);
        assert_eq!(read_lane(1, 6), 65535);
        assert_eq!(read_lane(1, 7), 0x7FFF);
    }

    // Execute texstore::d16_store_program across all 4 workgroup lanes.
    {
        let tbl_base = 0x2000_0000u64;
        let mut mem = HashMap::new();
        write_words(&mut mem, tbl_base, &t_sharp(1, 0, 2, 2, 1));
        write_words(&mut mem, tbl_base + 32, &t_sharp(2, 0, 2, 2, 1));
        write_words(&mut mem, tbl_base + 64, &t_sharp(3, 0x3C, 2, 2, 1));
        write_words(&mut mem, tbl_base + 96, &t_sharp(4, 0x15, 2, 2, 1));
        let mut writes_2d = Vec::new();
        let mut writes_3d = Vec::new();
        for y in 0..2u32 {
            for x in 0..2u32 {
                let mut env = interp::Env {
                    push: vec![tbl_base as u32, (tbl_base >> 32) as u32],
                    local_id: [x, y, 0],
                    memory: mem.clone(),
                    ..Default::default()
                };
                interp::run(&store_mod.words, &mut env);
                writes_2d.extend(env.writes_2d);
                writes_3d.extend(env.writes_3d);
            }
        }
        assert!(writes_2d.contains(&(
            1,
            0,
            0,
            [
                0.5f32.to_bits(),
                (-1.5f32).to_bits(),
                2.0f32.to_bits(),
                0.25f32.to_bits(),
            ]
        )));
        assert!(writes_2d.contains(&(3, 1, 0, [0xD431, 0, 0, 0])));
        assert!(writes_2d.contains(&(4, 0, 0, [(-12345i32) as u32, 0, 0, 0])));
        assert!(writes_2d.contains(&(4, 1, 0, [32767, 0, 0, 0])));
        assert!(writes_2d.contains(&(4, 0, 1, [(-12345i32) as u32, 0, 0, 0])));
        assert!(writes_2d.contains(&(4, 1, 1, [32767, 0, 0, 0])));
        assert!(writes_3d.contains(&(
            2,
            0,
            0,
            0,
            [
                1.0f32.to_bits(),
                3.0f32.to_bits(),
                (-0.5f32).to_bits(),
                4.0f32.to_bits(),
            ]
        )));
        assert!(writes_3d.contains(&(
            2,
            1,
            0,
            1,
            [
                (-2.0f32).to_bits(),
                0.125f32.to_bits(),
                1.5f32.to_bits(),
                0.75f32.to_bits(),
            ]
        )));
    }

    // Execute texsample::vkhost::img_mods_sample_program.
    {
        let out_base = 0x1000_0000u64;
        let tbl_base = 0x2000_0000u64;
        let samp_base = 0x3000_0000u64;
        let mut mem = HashMap::new();
        write_words(&mut mem, tbl_base, &t_sharp(1, 0, 6, 4, 1));
        write_words(&mut mem, tbl_base + 32, &t_sharp(2, 0, 5, 3, 1));
        write_words(&mut mem, tbl_base + 64, &t_sharp(3, 0, 4, 4, 1));
        write_words(&mut mem, tbl_base + 96, &t_sharp(4, 0, 4, 4, 1));
        write_words(&mut mem, tbl_base + 128, &t_sharp(5, 0, 4, 4, 1));
        write_words(&mut mem, samp_base, &[1, 0, 0, 0]);
        write_words(&mut mem, samp_base + 16, &[2, 0, 0, 0]);

        let mut tex_2d = Vec::with_capacity(24);
        for y in 0..4u32 {
            for x in 0..6u32 {
                tex_2d.push([
                    (x as f32).to_bits(),
                    (y as f32).to_bits(),
                    ((y * 6 + x) as f32 * 0.25).to_bits(),
                    1.0f32.to_bits(),
                ]);
            }
        }
        let mut tex_2da = Vec::with_capacity(45);
        for l in 0..3u32 {
            for y in 0..3u32 {
                for x in 0..5u32 {
                    tex_2da.push([
                        (x as f32).to_bits(),
                        (y as f32).to_bits(),
                        (l as f32).to_bits(),
                        1.0f32.to_bits(),
                    ]);
                }
            }
        }
        let mut tex_3d = Vec::with_capacity(64);
        for z in 0..4u32 {
            for y in 0..4u32 {
                for x in 0..4u32 {
                    tex_3d.push([
                        (x as f32).to_bits(),
                        (y as f32).to_bits(),
                        (z as f32).to_bits(),
                        1.0f32.to_bits(),
                    ]);
                }
            }
        }
        let mut tex_cube = Vec::with_capacity(96);
        for f in 0..6u32 {
            for _ in 0..16u32 {
                tex_cube.push([
                    (f as f32).to_bits(),
                    0.5f32.to_bits(),
                    1.0f32.to_bits(),
                    2.0f32.to_bits(),
                ]);
            }
        }
        let mut tex_depth = Vec::with_capacity(16);
        for i in 0..16u32 {
            let v = if i % 2 == 0 { 0.75f32 } else { 0.25f32 };
            tex_depth.push([v.to_bits(), 0, 0, 0]);
        }

        let mut env = interp::Env {
            push: vec![
                out_base as u32,
                (out_base >> 32) as u32,
                256,
                0,
                tbl_base as u32,
                (tbl_base >> 32) as u32,
                samp_base as u32,
                (samp_base >> 32) as u32,
            ],
            memory: mem,
            ..Default::default()
        };
        env.sampled_2d.insert(1, (6, 4, tex_2d));
        env.sampled_2d_array.insert(2, (5, 3, 3, tex_2da));
        env.sampled_3d.insert(3, (4, 4, 4, tex_3d));
        env.sampled_cube.insert(4, (4, 1, tex_cube));
        env.sampled_2d.insert(5, (4, 4, tex_depth));

        interp::run(&samp_mod.words, &mut env);
        let out: Vec<u32> = (0..30u64).map(|i| env.memory[&(out_base + i * 4)]).collect();
        // v28..29 (unorm 2D at (4.5, 2.5) on 6x4 -> texel (4, 2) = [4.0, 2.0, 4.0, 1.0])
        assert_eq!(out[8], 0x4000_4400); // (4.0, 2.0)
        assert_eq!(out[9], 0x3C00_4400); // (4.0, 1.0)
        // v30..31 (unorm 2DArray at (3.5, 1.5, 2.0) on 5x3x3 -> texel (3, 1, 2) = [3.0, 1.0, 2.0, 1.0])
        assert_eq!(out[10], 0x3C00_4200); // (3.0, 1.0)
        assert_eq!(out[11], 0x3C00_4000); // (2.0, 1.0)
        // v32..33 (unorm 2D _d at (1.5, 2.5) -> texel (1, 2) = [1.0, 2.0, 3.25, 1.0])
        assert_eq!(out[12], 0x4000_3C00); // (1.0, 2.0)
        assert_eq!(out[13], 0x3C00_4280); // (3.25, 1.0)
        // gather4_l (lod=-0.0) == gather4_lz, gather4_c_l (lod=-0.0) == gather4_c_lz
        assert_eq!(out[14..18], out[18..22]);
        assert_eq!(out[22..26], out[26..30]);
    }
}

#[test]
fn image_store_and_store_mip_partial_dmask_and_demo_mirror() {
    let (root, bindings) = push_root_constants(10);
    let mov_lit = |w: &mut Vec<u32>, v: u32, lit: u32| {
        w.extend([0x7E00_02FF | (v << 17), lit]);
    };

    // 1. All partial dmasks across {0x1, 0x2, 0x3, 0x5, 0x7, 0x8, 0xB, 0xE} with d16=false and d16=true,
    //    both `image_store` and `image_store_mip` (mip=0), across 1D, 1DArray, 2D, 2DArray, 3D.
    for d16 in [false, true] {
        for mip in [false, true] {
            let op = if mip { 0x009 } else { 0x008 };
            for (dim, coord_regs) in [(0u32, 1u32), (4, 2), (1, 2), (5, 3), (2, 3)] {
                for dmask in [0x1u32, 0x2, 0x3, 0x5, 0x7, 0x8, 0xB, 0xE] {
                    let count = dmask.count_ones();
                    let dwords = if d16 { count.div_ceil(2) } else { count };
                    let mut w = Vec::new();
                    for c in 0..coord_regs {
                        mov_lit(&mut w, c, c + 1);
                    }
                    if mip {
                        mov_lit(&mut w, coord_regs, 0); // mip = 0
                    }
                    let mut data_vals = Vec::new();
                    if d16 {
                        let halves = [0x3800u16, 0xBE00, 0x4000, 0x3400]; // 0.5, -1.5, 2.0, 0.25
                        for d in 0..dwords as usize {
                            let lo = halves[2 * d];
                            let hi = if 2 * d + 1 < count as usize {
                                halves[2 * d + 1]
                            } else {
                                0xDEAD
                            };
                            let packed = u32::from(lo) | (u32::from(hi) << 16);
                            data_vals.push(packed);
                            mov_lit(&mut w, 8 + d as u32, packed);
                        }
                    } else {
                        for k in 0..dwords {
                            let f = (k as f32 + 1.0) * 0.25;
                            data_vals.push(f.to_bits());
                            mov_lit(&mut w, 8 + k, f.to_bits());
                        }
                    }
                    w.extend([
                        mimg_word0_op(op, dim, dmask, false),
                        mimg_word1(8, 0, 0, false) | if d16 { 1 << 31 } else { 0 },
                        0xBF81_0000,
                    ]);
                    let m = emit_compute_root(
                        &build(&w, false),
                        &no_io(),
                        &root,
                        &bindings,
                        [1, 1, 1],
                        0,
                    )
                    .unwrap_or_else(|e| {
                        panic!("d16={d16} mip={mip} dim={dim} dmask={dmask:#x}: {e:?}")
                    });
                    assert_no_16bit_caps(&m.words);
                    dump_module(
                        &format!("partial_store_d16_{d16}_mip_{mip}_dim_{dim}_m{dmask:x}"),
                        &m.words,
                    );
                    let mut env = interp::Env {
                        push: vec![3, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    };
                    interp::run(&m.words, &mut env);
                    let mut want = [0u32; 4];
                    let mut k = 0usize;
                    let expected_f = [0.25f32, 0.5, 0.75, 1.0];
                    let expected_d16_f = [0.5f32, -1.5, 2.0, 0.25];
                    for ch in 0..4usize {
                        if (dmask >> ch) & 1 != 0 {
                            want[ch] = if d16 {
                                expected_d16_f[k].to_bits()
                            } else {
                                expected_f[k].to_bits()
                            };
                            k += 1;
                        }
                    }
                    match dim {
                        0 => assert_eq!(env.writes_1d, vec![(3, 1, want)]),
                        4 => assert_eq!(env.writes_1d_array, vec![(3, 1, 2, want)]),
                        1 => assert_eq!(env.writes_2d, vec![(3, 1, 2, want)]),
                        5 => assert_eq!(env.writes_2d_array, vec![(3, 1, 2, 3, want)]),
                        2 => assert_eq!(env.writes_3d, vec![(3, 1, 2, 3, want)]),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }

    // 2. Wrong VDATA register count for partial dmask refuses as "image data".
    let bad_vdata = [
        0x7E00_0280u32,
        0x7E02_0280,
        0x7E08_0280,
        0x7E0A_0280,
        0xF020_0308, // dim=1, dmask=0x3 (wants 2 dwords), vdata=v4 (2 dwords) -> force 1 dword below via d16=1 + 2-dword vdata:
        mimg_word1(4, 0, 0, false) | (1 << 31),
        0xBF81_0000,
    ];
    let mut bad_prog = build(&bad_vdata, false);
    if let Fields::Image { data, .. } = &mut bad_prog.blocks[0].insts[4].fields {
        *data = Operand::Vector { reg: 4, dwords: 2 };
    }
    assert_eq!(image_refusal_for(&bad_prog, 8), "image data");

    // 3. Exact word-for-word mirror of `texstore/partial.rs::partial_store_program`.
    let mut pw = Vec::new();
    let sload_x8 = |w: &mut Vec<u32>, sdst: u8, sbase: u8, byte_off: u32| {
        w.extend([
            0xF40C_0000 | (u32::from(sdst) << 6) | u32::from(sbase >> 1),
            0xFA00_0000 | (byte_off & 0x1F_FFFF),
        ]);
    };
    let image_store =
        |w: &mut Vec<u32>, mip: bool, dmask: u8, dim: u32, vdata: u8, vaddr: u8, rsrc: u8, d16: bool| {
            let op_bits = if mip { 0xF024_0000 } else { 0xF020_0000 };
            w.extend([
                op_bits | (dim << 3) | (u32::from(dmask) << 8),
                u32::from(vaddr)
                    | (u32::from(vdata) << 8)
                    | ((u32::from(rsrc) >> 2) << 16)
                    | (u32::from(d16) << 31),
            ]);
        };
    pw.push(0xBE8A_0300);
    pw.push(0xBE8B_0380);
    sload_x8(&mut pw, 16, 10, 0);
    sload_x8(&mut pw, 24, 10, 32);
    sload_x8(&mut pw, 32, 10, 64);
    sload_x8(&mut pw, 40, 10, 96);
    pw.push(0x7E04_0280);
    mov_lit(&mut pw, 4, 0x1234_5678);
    pw.extend([0xBE8C_047E, 0x7DA4_0080]);
    image_store(&mut pw, false, 0x1, 1, 4, 0, 16, false);
    pw.push(0xBEFE_040C);
    mov_lit(&mut pw, 5, 0xBE00_3800);
    image_store(&mut pw, false, 0x3, 1, 5, 0, 24, true);
    mov_lit(&mut pw, 6, 0.5f32.to_bits());
    mov_lit(&mut pw, 7, 1.0f32.to_bits());
    image_store(&mut pw, false, 0x5, 1, 6, 0, 32, false);
    mov_lit(&mut pw, 8, 0x4000_3C00);
    mov_lit(&mut pw, 9, 0x0000_B800);
    image_store(&mut pw, true, 0xB, 1, 8, 0, 40, true);
    pw.push(0xBF81_0000);

    let p_prog = build(&pw, false);
    let p_input = |reg: Reg| {
        p_prog
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .unwrap()
    };
    let p_io = Io {
        inputs: vec![
            (p_input(Reg::V(0)), crate::io::Input::ThreadIdInGroup(0)),
            (p_input(Reg::V(1)), crate::io::Input::ThreadIdInGroup(1)),
        ],
        ..Io::default()
    };
    let p_root = RootBlock::layout(&[RootShape::Table(1)], false).unwrap();
    let p_mod = emit_compute_root(
        &p_prog,
        &p_io,
        &p_root,
        &[(0, SgprBinding::TablePtr32 { field: 0, range: 0 })],
        [2, 2, 1],
        0,
    )
    .expect("emit texstore partial demo");
    assert_no_16bit_caps(&p_mod.words);
    dump_module("texstore_partial_demo", &p_mod.words);

    let mut heap_mem = HashMap::new();
    let heap_base: u64 = 0x2000_0000;
    // Slot 1 (R32Uint -> fmt=1), Slot 2 (RGBA16F -> fmt=0), Slot 3 (RGBA8 -> fmt=0), Slot 4 (RGBA16F -> fmt=0)
    for (idx, (slot, fmt)) in [(0u64, (1u32, 1u32)), (1, (2, 0)), (2, (3, 0)), (3, (4, 0))] {
        let base = heap_base + idx * 32;
        heap_mem.insert(base, slot);
        heap_mem.insert(base + 4, fmt << 20);
        for w in 2..8u64 {
            heap_mem.insert(base + w * 4, if w == 3 { 0x9000_0FAC } else { 0 });
        }
    }
    let mut writes_2d = Vec::new();
    for y in 0..2u32 {
        for x in 0..2u32 {
            let mut env = interp::Env {
                push: vec![heap_base as u32, (heap_base >> 32) as u32],
                local_id: [x, y, 0],
                memory: heap_mem.clone(),
                ..Default::default()
            };
            interp::run(&p_mod.words, &mut env);
            writes_2d.extend(env.writes_2d);
        }
    }
    assert_eq!(
        writes_2d.iter().filter(|w| w.0 == 1).count(),
        2,
        "only x == 0 writes slot 1"
    );
    assert!(writes_2d.contains(&(1, 0, 0, [0x1234_5678, 0, 0, 0])));
    assert!(writes_2d.contains(&(1, 0, 1, [0x1234_5678, 0, 0, 0])));
    for y in 0..2u32 {
        for x in 0..2u32 {
            assert!(writes_2d.contains(&(
                2,
                x,
                y,
                [0.5f32.to_bits(), (-1.5f32).to_bits(), 0, 0]
            )));
            assert!(writes_2d.contains(&(
                3,
                x,
                y,
                [0.5f32.to_bits(), 0, 1.0f32.to_bits(), 0]
            )));
            assert!(writes_2d.contains(&(
                4,
                x,
                y,
                [1.0f32.to_bits(), 2.0f32.to_bits(), 0, (-0.5f32).to_bits()]
            )));
        }
    }
}


#[test]
fn aliased_image_a16_nsa_preserves_high_half_coord() {
    // Regression test (#484 / P1): 3D `a16=true` NSA `image_load` with aliased
    // `addr = [v4, v4]` reads `(x, y)` from `addr[0]` (`FULL`) and `z` from the
    // trailing `addr[1]` (`LO`). `HalfLive` must union both slots so writing `v4.lo`
    // via `v_cvt_f16_f32` preserves `v4.hi = 1` (`y = 1`) instead of loading `y = 0`.
    let words = [
        0x7E08_02FF, // v_mov_b32 v4, 0x0001_FFFF (y = 1 in hi)
        0x0001_FFFF,
        0x7E08_1480, // v_cvt_f16_f32 v4, 0.0f32 (v4.lo = 0 -> x = 0, z = 0; keeps v4.hi = 1)
        mimg_nsa_word0(0x000, 2, 0xF, true, 1), // image_load dim:3D unorm a16 nsize:1
        mimg_word1(6, 4, 0, true),              // vdata=v[6:9], vaddr0=v4, rsrc=s[0:7], a16=true
        0x0000_0004,                            // vaddr1=v4 (trailing z in .lo!)
        0x7E00_0280,                            // v0 = 0
        0xDC70_8000,
        0x0008_0600, // store v6..v9 at s[8:9]
        0xDC70_8004,
        0x0008_0700,
        0xDC70_8008,
        0x0008_0800,
        0xDC70_800C,
        0x0008_0900,
        0xBF81_0000,
    ];
    let module = emit_compute(&build(&words, false), &no_io(), 10, [1, 1, 1])
        .expect("aliased a16 NSA image_load");
    dump_module("image_aliased_a16_nsa_half_live", &module.words);

    let wrong = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let right = [0xAAAA_1111u32, 0xBBBB_2222, 0xCCCC_3333, 0xDDDD_4444];
    let mut sampled_3d = HashMap::new();
    // 2x2x2: index (z*2 + y)*2 + x -> (0,0,0)=0, (0,1,0)=2
    sampled_3d.insert(1, (2, 2, 2, vec![wrong, wrong, right, wrong, wrong, wrong, wrong, wrong]));
    let mut push = t_sharp(1, 2, 2, 1, 0).to_vec();
    push.extend([0x3000, 0]);
    let mut env = interp::Env {
        push,
        sampled_3d,
        ..Default::default()
    };
    interp::run(&module.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x3000],
            env.memory[&0x3004],
            env.memory[&0x3008],
            env.memory[&0x300C],
        ],
        right
    );
}

#[test]
fn aliased_image_a16_load_mip_and_sample_l_preserve_high_half() {
    // Regression test (#484 / Round 3 P1):
    // 1. 1D `a16=true` `image_load_mip` packs `(coord, mip)` into 1 dword (`total = 2`),
    //    so `v4.hi` holds `mip = 1`. Writing `v4.lo` via `v_cvt_f16_f32` must preserve `v4.hi`.
    let load_words = [
        0x7E08_02FF, // v_mov_b32 v4, 0x0001_FFFF (mip = 1 in .hi)
        0x0001_FFFF,
        0x7E08_1480, // v_cvt_f16_f32 v4, 0.0f32 (v4.lo = 0, keeps v4.hi = 1)
        mimg_word0_op(0x001, 0, 0xF, true), // image_load_mip dim:1D unorm a16
        mimg_word1(6, 4, 0, true),          // vdata=v[6:9], vaddr=v4, rsrc=s[0:7], a16=true
        0x7E00_0280,                        // v0 = 0
        0xDC70_8000,
        0x0008_0600, // store v6..v9 at s[8:9]
        0xDC70_8004,
        0x0008_0700,
        0xDC70_8008,
        0x0008_0800,
        0xDC70_800C,
        0x0008_0900,
        0xBF81_0000,
    ];
    let load_mod = emit_compute(&build(&load_words, false), &no_io(), 10, [1, 1, 1])
        .expect("1D a16 image_load_mip");
    dump_module("image_1d_a16_load_mip_half_live", &load_mod.words);

    let wrong = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let right = [0xAAAA_1111u32, 0xBBBB_2222, 0xCCCC_3333, 0xDDDD_4444];
    let mut mip_levels = HashMap::new();
    mip_levels.insert(1, 2);
    let mut sampled_mips = HashMap::new();
    sampled_mips.insert((1, 0), (2, 1, 1, vec![wrong, wrong]));
    sampled_mips.insert((1, 1), (1, 1, 1, vec![right]));
    let mut load_push = t_sharp(1, 2, 1, 0, 0).to_vec();
    load_push.extend([0x3000, 0]);
    let mut load_env = interp::Env {
        push: load_push,
        mip_levels,
        sampled_mips,
        ..Default::default()
    };
    interp::run(&load_mod.words, &mut load_env);
    assert_eq!(
        [
            load_env.memory[&0x3000],
            load_env.memory[&0x3004],
            load_env.memory[&0x3008],
            load_env.memory[&0x300C],
        ],
        right
    );

    // 2. 1D `a16=true` `image_sample_l` packs `(u, lod)` into 1 dword (`packed_count = 2`),
    //    so `v4.hi` holds `lod = 1.0h` (`0x3C00`). Writing `v4.lo` via `v_cvt_f16_f32`
    //    must preserve `v4.hi = 0x3C00` (`env.last_lod == Some(1.0)`).
    let sample_words = [
        0x7E08_02FF, // v_mov_b32 v4, 0x3C00_FFFF (lod = 1.0h in .hi)
        0x3C00_FFFF,
        0x7E08_1480, // v_cvt_f16_f32 v4, 0.0f32 (v4.lo = 0.0h, keeps v4.hi = 1.0h)
        mimg_word0_op(0x024, 0, 0xF, false), // image_sample_l dim:1D a16
        mimg_word1(6, 4, 0, true) | (2 << 21), // vdata=v[6:9], vaddr=v4, rsrc=s[0:7], samp=s[8:11]
        0x7E00_0280,
        0xDC70_8000,
        0x000C_0600,
        0xDC70_8004,
        0x000C_0700,
        0xDC70_8008,
        0x000C_0800,
        0xDC70_800C,
        0x000C_0900,
        0xBF81_0000,
    ];
    let sample_mod = emit_compute(&build(&sample_words, false), &no_io(), 14, [1, 1, 1])
        .expect("1D a16 image_sample_l");
    dump_module("image_1d_a16_sample_l_half_live", &sample_mod.words);

    let mut sampled_1d = HashMap::new();
    sampled_1d.insert(1, (2, vec![right, wrong]));
    let mut sample_push = t_sharp(1, 2, 1, 0, 0).to_vec();
    sample_push.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut sample_env = interp::Env {
        push: sample_push,
        sampled_1d,
        ..Default::default()
    };
    interp::run(&sample_mod.words, &mut sample_env);
    assert_eq!(sample_env.last_lod, Some(1.0));
    assert_eq!(
        [
            sample_env.memory[&0x3000],
            sample_env.memory[&0x3004],
            sample_env.memory[&0x3008],
            sample_env.memory[&0x300C],
        ],
        right
    );
}

#[test]
fn masked_compute_image_sample_variants_and_refusals() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let store_v4_lane = |w: &mut Vec<u32>, vdata: u32, dwords: u32| {
        w.push(0x3404_0084); // v_lshlrev_b32 v2, 4, v0
        for c in 0..dwords {
            w.extend([0xDC70_8000, ((vdata + c) << 8) | (16 << 16) | 2]); // s[16:17], addr=v2
            if c + 1 < dwords {
                w.push(0x4A04_0484); // v_add_nc_u32 v2, 4, v2
            }
        }
    };
    let texels: Vec<[u32; 4]> = (0..16u32)
        .map(|idx| {
            [
                (0.1f32 * (idx as f32 + 1.0)).to_bits(),
                0x2000_0000 | idx,
                0x3000_0000 | idx,
                0x4000_0000 | idx,
            ]
        })
        .collect();
    let mut images = WaveImages::default();
    images.sampled_2d.insert(1, (4, 4, texels.clone()));
    let mut push = vec![
        1, 0, 0, 0x9000_0FAC, 0, 0, 0, 0, // s[0:7] 2D slot 1
        2, 0, 0, 0, // s[8:11] sampler slot 2
        0, 0, 0, 0, // s[12:15] unused
        0x4000, 0, // s[16:17] out ptr
    ];
    push.resize(18, 0);

    // 1. image_sample (0x20), image_sample_c (0x28), image_sample_o (0x30), image_sample_c_o (0x38)
    for (op, name, has_off, has_cmp) in [
        (0x020u32, "sample", false, false),
        (0x028, "sample_c", false, true),
        (0x030, "sample_o", true, false),
        (0x038, "sample_c_o", true, true),
    ] {
        let mut w = vec![
            0x3606_0083, // v_and_b32 v3, 3, v0
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1006_06FF, // v_mul_f32 v3, 0.25, v3
            0.25f32.to_bits(),
            0x0606_06FF, // v_add_f32 v3, 0.125, v3
            0.125f32.to_bits(),
        ];
        mov_lit(&mut w, 4, 0.25f32.to_bits()); // v = 0.25 (y = 1)
        let mut idx = 3u32;
        if has_cmp {
            idx = 2;
            mov_lit(&mut w, 2, 0.55f32.to_bits()); // dref = 0.55
        }
        if has_off {
            idx -= 1;
            let off_bits = (1u32 & 0x3F) | ((1u32 & 0x3F) << 8); // offset (+1, +1)
            mov_lit(&mut w, idx, off_bits);
        }
        for k in 6..10u32 {
            mov_lit(&mut w, k, 0xDEAD_0000 | k);
        }
        w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
        w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (lanes 0..3 active)
        let dmask = if has_cmp { 0x1 } else { 0xF };
        w.extend([
            mimg_word0_op(op, 1, dmask, false),
            mimg_word1(6, idx as u8, 0, false) | (2 << 21), // sampler s[8:11]
        ]);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        store_v4_lane(&mut w, 6, 4);
        w.push(0xBF81_0000);

        let prog = build(&w, false);
        let m = emit_compute(&prog, &thread_id_io(&prog), 18, [8, 1, 1])
            .unwrap_or_else(|e| panic!("{name} failed: {e:?}"));
        dump_module(&format!("masked_compute_{name}"), &m.words);
        assert!(opcodes(&m.words).contains(&if has_cmp {
            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        } else {
            OP_IMAGE_SAMPLE_EXPLICIT_LOD
        }));
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave_images(&m.words, &push, 8, &mut mem, &mut images);
        for lane in 0..8usize {
            let base = 0x4000u64 + (lane as u64) * 16;
            let got = [
                mem[&base],
                mem[&(base + 4)],
                mem[&(base + 8)],
                mem[&(base + 12)],
            ];
            if lane < 4 {
                let x = (lane as u32 + u32::from(has_off)).clamp(0, 3);
                let y = (1u32 + u32::from(has_off)).clamp(0, 3);
                let tx = texels[(y * 4 + x) as usize];
                if has_cmp {
                    let r = f32::from_bits(tx[0]);
                    let want = if 0.55 < r { 1.0f32 } else { 0.0f32 }.to_bits();
                    assert_eq!(got[0], want, "{name} lane {lane}");
                    assert_eq!(got[1..], [0xDEAD_0007, 0xDEAD_0008, 0xDEAD_0009]);
                } else {
                    assert_eq!(got, tx, "{name} lane {lane}");
                }
            } else {
                assert_eq!(
                    got,
                    [0xDEAD_0006, 0xDEAD_0007, 0xDEAD_0008, 0xDEAD_0009],
                    "{name} inactive lane {lane}"
                );
            }
        }
    }

    // 2. Mandatory refusals: lane-varying Ty::Bool in S# -> "masked image sample",
    //    and Fragment unfaithful implicit-LOD -> "masked image sample helper lane".
    let bad_smp = build(
        &[
            0x7E08_0280,
            0x7E0A_0280,
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE90_246A, // s_and_saveexec_b64 s[16:17], vcc (lands in S# s[16:19])
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19]
            0x0082_0604,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(image_refusal_for(&bad_smp, 20), "masked image sample");

    let bad_frag = build(
        &[
            0x7E08_02FF, // v_mov_b32 v4, 0.25 (before narrow, wait: uninitialized v5 under narrow)
            0x3E80_0000,
            0x7DA8_0084, // v_cmpx_gt_u32 exec, 4, v0
            0x7E0A_0280, // v_mov_b32 v5, 0 (written under narrowed EXEC -> helper unfaithful)
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[8:15], s[16:19]
            0x0082_0604,
            0xBF81_0000,
        ],
        false,
    );
    let root = RootBlock::layout(&[RootShape::Constants(20)], false).expect("root");
    let bindings: Vec<_> = (0..20u8)
        .map(|i| {
            (
                i,
                SgprBinding::Constant {
                    field: 0,
                    dword: u32::from(i),
                },
            )
        })
        .collect();
    let v0 = bad_frag
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .expect("v0");
    let frag_io = Io {
        inputs: vec![(v0, crate::io::Input::Position(0))],
        ..no_io()
    };
    let err = emit_fragment_root(&bad_frag, &frag_io, &root, &bindings).unwrap_err();
    assert!(matches!(
        err,
        ShaderError::Unsupported {
            what: "masked image sample helper lane",
            ..
        }
    ));
}

#[test]
fn masked_image_get_resinfo_all_shapes_null_oob_and_refusal() {
    let mov_lit = |w: &mut Vec<u32>, v: u32, imm: u32| {
        w.extend([0x7E00_02FF | (v << 17), imm]);
    };
    let store_v4_lane = |w: &mut Vec<u32>, vdata: u32| {
        w.push(0x3404_0084); // v_lshlrev_b32 v2, 4, v0
        for c in 0..4u32 {
            w.extend([0xDC70_8000, ((vdata + c) << 8) | (16 << 16) | 2]); // s[16:17]
            if c < 3 {
                w.push(0x4A04_0484); // v_add_nc_u32 v2, 4, v2
            }
        }
    };

    let cases = [
        ("2d", 1u32, 0u32, 1u32, [8u32, 4, 0, 3]),
        ("2d_oob", 1, 9, 1, [0, 0, 0, 3]),
        ("2d_array", 5, 0, 2, [16, 8, 5, 2]),
        ("3d", 2, 0, 3, [12, 6, 4, 2]),
        ("cube", 3, 0, 4, [8, 8, 6, 3]),
        ("cube_array", 3, 0, 5, [8, 8, 12, 2]),
        ("null_slot0", 1, 0, 0, [0, 0, 0, 0]),
    ];
    let rsrc_type_word = |slot: u32| match slot {
        2 => 10u32 << 28, // 2DArray
        3 => 12 << 28,    // 3D
        4 => 11 << 28,    // Cube
        5 => 13 << 28,    // CubeArray
        _ => 9 << 28,     // 2D
    };
    let mut images = WaveImages::default();
    images.sampled_2d.insert(1, (8, 4, Vec::new()));
    images.sampled_2d_array.insert(2, (16, 8, 5));
    images.sampled_3d.insert(3, (12, 6, 4));
    images.sampled_cube.insert(4, (8, 3));
    images.sampled_cube_array.insert(5, (8, 2, 2));
    images.mip_levels = HashMap::from([(1, 3), (2, 2), (3, 2), (4, 3), (5, 2)]);

    for (tag, dim, mip, slot, want) in cases {
        let mut w = Vec::new();
        mov_lit(&mut w, 1, mip);
        for k in 4..8u32 {
            mov_lit(&mut w, k, 0xDEAD_0000 | k);
        }
        w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
        w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (lanes 0..3 active)
        w.extend([
            mimg_word0_op(0x00E, dim, 0xF, false),
            mimg_word1(4, 1, 0, false), // T# s[0:7]
        ]);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        store_v4_lane(&mut w, 4);
        w.push(0xBF81_0000);

        let prog = build(&w, false);
        let m = emit_compute(&prog, &thread_id_io(&prog), 18, [8, 1, 1])
            .unwrap_or_else(|e| panic!("masked resinfo {tag} failed: {e:?}"));
        dump_module(&format!("masked_resinfo_{tag}"), &m.words);

        let mut push = vec![0u32; 18];
        push[0] = slot;
        push[3] = rsrc_type_word(slot);
        push[16] = 0x4000;
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave_images(&m.words, &push, 8, &mut mem, &mut images);
        for lane in 0..8usize {
            let base = 0x4000u64 + (lane as u64) * 16;
            let got = [
                mem[&base],
                mem[&(base + 4)],
                mem[&(base + 8)],
                mem[&(base + 12)],
            ];
            if lane < 4 {
                assert_eq!(got, want, "resinfo {tag} lane {lane}");
            } else {
                assert_eq!(
                    got,
                    [0xDEAD_0004, 0xDEAD_0005, 0xDEAD_0006, 0xDEAD_0007],
                    "resinfo {tag} inactive lane {lane}"
                );
            }
        }
    }

    // Mandatory refusal: lane-varying Ty::Bool mask dword in T# on image_get_resinfo -> "masked image load".
    let bad = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE88_246A, // s_and_saveexec_b64 s[8:9], vcc (lands in T# s[8:15])
            mimg_word0_op(0x00E, 1, 0xF, false),
            mimg_word1(4, 1, 8, false),
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(image_refusal_for(&bad, 16), "masked image load");
}

#[test]
fn gather4_4tap_explicit_lod_2d_and_2darray_executes_exact_quad_and_dmask() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let dyn_copy_v0 = |w: &mut Vec<u32>, vdst: u32, vsrc: u32| {
        // v_add_nc_u32 vdst, vsrc, v0 (v0 == 0 in lane 0, preventing constant folding)
        w.push((0x25 << 25) | (vdst << 17) | (0x100 + vsrc));
    };
    let store_v4 = |w: &mut Vec<u32>, vdata: u32, addr_base: u32| {
        mov_lit(w, 15, addr_base);
        for c in 0..4u32 {
            w.extend([0xDC70_8000 | (c * 4), ((vdata + c) << 8) | (12 << 16) | 15]);
        }
    };
    let t_sharp = |slot: u32, fmt: u32, w: u32, h: u32, mips: u32| -> [u32; 8] {
        let w1 = (fmt << 20) | (((w - 1) & 3) << 30);
        let w2 = ((w - 1) >> 2) | ((h - 1) << 14);
        let w3 = 0x9000_0FAC | ((mips - 1) << 16);
        [slot, w1, w2, w3, 0, 0, 0, 0]
    };
    let f = |n: u32| (n as f32).to_bits();

    // Synthetic 2D mip chain: mip0 8x8, mip1 4x4 (distinct RGBA per texel), mip2 2x2.
    let mip0: Vec<[u32; 4]> = (0..64u32)
        .map(|i| [f(1000 + i), f(1100 + i), f(1200 + i), f(1300 + i)])
        .collect();
    let mip1: Vec<[u32; 4]> = (0..16u32)
        .map(|i| [f(10 + i), f(110 + i), f(210 + i), f(310 + i)])
        .collect();
    let mip2: Vec<[u32; 4]> = (0..4u32)
        .map(|i| [f(500 + i), f(510 + i), f(520 + i), f(530 + i)])
        .collect();

    // Test 2D dynamic LOD (1.0, fractional 0.6 -> 1, negative -2.0 -> 0, huge 99.0 -> max_mip=2)
    // and dmask channel selection (0x1 R, 0x2 G, 0x4 B, 0x8 A) with const LOD=1.0.
    // At (u, v) = (0.625, 0.375) on 4x4 mip1: t = (2.0, 1.0) -> corners (2,2)=10, (3,2)=11, (3,1)=7, (2,1)=6.
    let mut w = Vec::new();
    mov_lit(&mut w, 1, 0.625f32.to_bits());
    mov_lit(&mut w, 2, 0.375f32.to_bits());
    mov_lit(&mut w, 18, 1.0f32.to_bits());
    dyn_copy_v0(&mut w, 3, 18); // dynamic lod = 1.0
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 4, 0x00);

    mov_lit(&mut w, 18, 0.6f32.to_bits());
    dyn_copy_v0(&mut w, 3, 18); // roundEven(0.6) -> 1
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 4, 0x10);

    mov_lit(&mut w, 18, (-2.0f32).to_bits());
    dyn_copy_v0(&mut w, 3, 18); // clamped -> mip 0 (8x8: (0.625*8-0.5, 0.375*8-0.5) = (4.5, 2.5) -> floor (4,2))
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 4, 0x20);

    mov_lit(&mut w, 1, 0.5f32.to_bits());
    mov_lit(&mut w, 2, 0.5f32.to_bits());
    mov_lit(&mut w, 18, 99.0f32.to_bits());
    dyn_copy_v0(&mut w, 3, 18); // clamped -> max_mip 2 (2x2: (0,1)=2, (1,1)=3, (1,0)=1, (0,0)=0)
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 4, 0x30);

    // Channel selection at (0.625, 0.375), const lod = 1.0 for G (0x2), B (0x4), A (0x8):
    mov_lit(&mut w, 1, 0.625f32.to_bits());
    mov_lit(&mut w, 2, 0.375f32.to_bits());
    mov_lit(&mut w, 3, 1.0f32.to_bits());
    for (idx, dmask) in [0x2u32, 0x4, 0x8].into_iter().enumerate() {
        w.extend([
            mimg_word0_op(0x044, 1, dmask, false),
            mimg_word1(4, 1, 0, false) | (2 << 21),
        ]);
        store_v4(&mut w, 4, 0x40 + (idx as u32) * 0x10);
    }
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let m = emit_compute(&prog, &thread_id_io(&prog), 14, [1, 1, 1]).expect("2D gather4_l");
    dump_module("gather4_4tap_2d_lod_and_dmask", &m.words);
    let ops = opcodes(&m.words);
    assert!(ops.contains(&OP_IMAGE_QUERY_LEVELS));
    assert!(ops.contains(&OP_IMAGE_QUERY_SIZE_LOD));
    assert!(ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!ops.contains(&OP_IMAGE_GATHER));
    // The LOD clamp must define NaN: GLSL.std.450 NMax (80) then NMin (79),
    // never FMin (37) or FMax (40).
    let mut ext = std::collections::BTreeSet::new();
    let mut at = 5;
    while at < m.words.len() {
        let len = (m.words[at] >> 16) as usize;
        if m.words[at] & 0xFFFF == 12 {
            ext.insert(m.words[at + 4]);
        }
        at += len;
    }
    assert!(ext.contains(&79) && ext.contains(&80), "{ext:?}");
    assert!(!ext.contains(&37) && !ext.contains(&40), "{ext:?}");

    let mut push = t_sharp(1, 0, 8, 8, 3).to_vec();
    push.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut env = interp::Env {
        push,
        sampled_2d: HashMap::from([(1, (8, 8, mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((1, 0), (8, 8, 1, mip0)),
            ((1, 1), (4, 4, 1, mip1.clone())),
            ((1, 2), (2, 2, 1, mip2)),
        ]),
        mip_levels: HashMap::from([(1, 3)]),
        ..Default::default()
    };
    interp::run(&m.words, &mut env);
    let read4 = |off: u64| {
        [
            env.memory[&(0x3000 + off)],
            env.memory[&(0x3000 + off + 4)],
            env.memory[&(0x3000 + off + 8)],
            env.memory[&(0x3000 + off + 12)],
        ]
    };
    assert_eq!(read4(0x00), [f(20), f(21), f(17), f(16)], "2D lod=1.0 R");
    assert_eq!(read4(0x10), [f(20), f(21), f(17), f(16)], "2D lod=0.6 R");
    // mip0 (4, 2) quad: (4,3)=28, (5,3)=29, (5,2)=21, (4,2)=20
    assert_eq!(
        read4(0x20),
        [f(1028), f(1029), f(1021), f(1020)],
        "2D lod=-2.0 clamps to mip0"
    );
    assert_eq!(
        read4(0x30),
        [f(502), f(503), f(501), f(500)],
        "2D lod=99.0 clamps to mip2"
    );
    assert_eq!(read4(0x40), [f(120), f(121), f(117), f(116)], "dmask 0x2 G");
    assert_eq!(read4(0x50), [f(220), f(221), f(217), f(216)], "dmask 0x4 B");
    assert_eq!(read4(0x60), [f(320), f(321), f(317), f(316)], "dmask 0x8 A");

    // 2DArray image_gather4_l (dim = 5): layer 1, mip 1, dynamic LOD = 1.0, dmask = 0x2 (G).
    let arr_mip0: Vec<[u32; 4]> = (0..128u32)
        .map(|i| [f(2000 + i), f(2200 + i), 0, 0])
        .collect();
    let arr_mip1: Vec<[u32; 4]> = (0..32u32)
        .map(|i| [f(700 + i), f(800 + i), 0, 0])
        .collect();
    let mut aw = Vec::new();
    mov_lit(&mut aw, 1, 0.625f32.to_bits()); // u
    mov_lit(&mut aw, 2, 0.375f32.to_bits()); // v
    mov_lit(&mut aw, 3, 1.0f32.to_bits()); // layer = 1
    mov_lit(&mut aw, 18, 1.0f32.to_bits());
    dyn_copy_v0(&mut aw, 4, 18); // dynamic lod = 1.0
    aw.extend([
        mimg_word0_op(0x044, 5, 0x2, false),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut aw, 4, 0x00);
    aw.push(0xBF81_0000);

    let aprog = build(&aw, false);
    let am = emit_compute(&aprog, &thread_id_io(&aprog), 14, [1, 1, 1]).expect("2DArray gather4_l");
    dump_module("gather4_4tap_2darray_lod", &am.words);
    assert!(opcodes(&am.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!opcodes(&am.words).contains(&OP_IMAGE_GATHER));

    let mut apush = t_sharp(2, 0, 8, 8, 2).to_vec();
    apush.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut aenv = interp::Env {
        push: apush,
        sampled_2d_array: HashMap::from([(2, (8, 8, 2, arr_mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((2, 0), (8, 8, 2, arr_mip0)),
            ((2, 1), (4, 4, 2, arr_mip1)),
        ]),
        mip_levels: HashMap::from([(2, 2)]),
        ..Default::default()
    };
    interp::run(&am.words, &mut aenv);
    // Layer 1 starts at index 16 in 4x4x2 mip1 -> indices 16+10=26, 16+11=27, 16+7=23, 16+6=22
    assert_eq!(
        [
            aenv.memory[&0x3000],
            aenv.memory[&0x3004],
            aenv.memory[&0x3008],
            aenv.memory[&0x300C],
        ],
        [f(826), f(827), f(823), f(822)],
        "2DArray layer 1 mip 1 G channel"
    );
}

#[test]
fn gather4_4tap_offsets_depth_and_dynamic_lz_o_execute_accurately() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let dyn_copy_v0 = |w: &mut Vec<u32>, vdst: u32, vsrc: u32| {
        w.push((0x25 << 25) | (vdst << 17) | (0x100 + vsrc));
    };
    let store_v4 = |w: &mut Vec<u32>, vdata: u32, addr_base: u32| {
        mov_lit(w, 15, addr_base);
        for c in 0..4u32 {
            w.extend([0xDC70_8000 | (c * 4), ((vdata + c) << 8) | (12 << 16) | 15]);
        }
    };
    let pack_off = |ox: i32, oy: i32| -> u32 { (((oy as u32) & 0x3F) << 8) | ((ox as u32) & 0x3F) };
    let t_sharp = |slot: u32, fmt: u32, w: u32, h: u32, mips: u32| -> [u32; 8] {
        let w1 = (fmt << 20) | (((w - 1) & 3) << 30);
        let w2 = ((w - 1) >> 2) | ((h - 1) << 14);
        let w3 = 0x9000_0FAC | ((mips - 1) << 16);
        [slot, w1, w2, w3, 0, 0, 0, 0]
    };
    let f = |n: u32| (n as f32).to_bits();

    // 16x16 mip 0 + 8x8 mip 1 + 4x4 mip 2 (slot 1, mips = 3)
    let mip0: Vec<[u32; 4]> = (0..256u32).map(|i| [f(1000 + i), 0, 0, 0]).collect();
    let mip1: Vec<[u32; 4]> = (0..64u32).map(|i| [f(100 + i), 0, 0, 0]).collect();
    let mip2: Vec<[u32; 4]> = (0..16u32).map(|i| [f(10 + i), 0, 0, 0]).collect();

    let mut w = Vec::new();
    // 1) image_gather4_l_o (0x054) with dynamic negative-X positive-Y offset (-2, +1) on mip 2 (4x4):
    //    (0.625, 0.375) -> base (2, 1) + (-2, +1) = (0, 2) -> (0,3)=12, (1,3)=13, (1,2)=9, (0,2)=8.
    mov_lit(&mut w, 18, pack_off(-2, 1));
    dyn_copy_v0(&mut w, 1, 18);
    mov_lit(&mut w, 2, 0.625f32.to_bits());
    mov_lit(&mut w, 3, 0.375f32.to_bits());
    mov_lit(&mut w, 4, 2.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x054, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x00);

    // 2) image_gather4_l_o (0x054) with constant (-1, -2) offset on mip 2 (4x4):
    //    base (2, 1) + (-1, -2) = (1, -1) clamped to y>=0 -> (1,0)=1, (2,0)=2, (2,0)=2, (1,0)=1.
    mov_lit(&mut w, 1, pack_off(-1, -2));
    w.extend([
        mimg_word0_op(0x054, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x10);

    // 3) image_gather4_lz_o (0x057) with dynamic OOB 6-bit offset (+8, -9) on mip 0 (16x16):
    //    (0.0625, 0.9375) -> t=(0.5, 14.5) -> floor=(0, 14) + (8, -9) = (8, 5)
    //    -> (8,6)=104, (9,6)=105, (9,5)=89, (8,5)=88.
    mov_lit(&mut w, 18, pack_off(8, -9));
    dyn_copy_v0(&mut w, 1, 18);
    mov_lit(&mut w, 2, 0.0625f32.to_bits());
    mov_lit(&mut w, 3, 0.9375f32.to_bits());
    w.extend([
        mimg_word0_op(0x057, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x20);

    // 4) Compute image_gather4_o (0x050) with dynamic offset (+2, -1) on mip 0 (16x16):
    //    base (0, 14) + (2, -1) = (2, 13) -> (2,14)=226, (3,14)=227, (3,13)=211, (2,13)=210.
    mov_lit(&mut w, 18, pack_off(2, -1));
    dyn_copy_v0(&mut w, 1, 18);
    w.extend([
        mimg_word0_op(0x050, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x30);

    // 5) Depth compare image_gather4_c_l (0x04C) on mip 2 (dref = 18.5 vs [20, 21, 17, 16] -> [1,1,0,0])
    mov_lit(&mut w, 1, 18.5f32.to_bits());
    mov_lit(&mut w, 2, 0.625f32.to_bits());
    mov_lit(&mut w, 3, 0.375f32.to_bits());
    mov_lit(&mut w, 4, 2.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x04C, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x40);

    // 6) Depth compare image_gather4_c_l_o (0x05C) with dynamic offset (-2, +1) (dref = 20.5 vs [22, 23, 19, 18] -> [1,1,0,0])
    mov_lit(&mut w, 18, pack_off(-2, 1));
    dyn_copy_v0(&mut w, 1, 18);
    mov_lit(&mut w, 2, 20.5f32.to_bits());
    mov_lit(&mut w, 3, 0.625f32.to_bits());
    mov_lit(&mut w, 4, 0.375f32.to_bits());
    mov_lit(&mut w, 5, 2.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x05C, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x50);

    // 7) Depth compare image_gather4_c_lz_o (0x05F) with dynamic offset (+8, -9) on mip 0 (16x16):
    //    dref = 1096.5 vs [1104, 1105, 1089, 1088] -> [1, 1, 0, 0]
    mov_lit(&mut w, 18, pack_off(8, -9));
    dyn_copy_v0(&mut w, 1, 18);
    mov_lit(&mut w, 2, 1096.5f32.to_bits());
    mov_lit(&mut w, 3, 0.0625f32.to_bits());
    mov_lit(&mut w, 4, 0.9375f32.to_bits());
    w.extend([
        mimg_word0_op(0x05F, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x60);

    // 8) Compute image_gather4_c_o (0x058) with dynamic offset (+2, -1) on mip 0 (16x16):
    //    dref = 1218.5 vs [1226, 1227, 1211, 1210] -> [1, 1, 0, 0]
    mov_lit(&mut w, 18, pack_off(2, -1));
    dyn_copy_v0(&mut w, 1, 18);
    mov_lit(&mut w, 2, 1218.5f32.to_bits());
    w.extend([
        mimg_word0_op(0x058, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 8, 0x70);
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let m = emit_compute(&prog, &thread_id_io(&prog), 14, [1, 1, 1])
        .expect("gather4 4tap offsets and compare");
    dump_module("gather4_4tap_offsets_and_compare", &m.words);
    let ops = opcodes(&m.words);
    assert!(ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(ops.contains(&OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(!ops.contains(&OP_IMAGE_GATHER));
    assert!(!ops.contains(&OP_IMAGE_DREF_GATHER));

    let mut push = t_sharp(1, 0, 16, 16, 3).to_vec();
    push.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut env = interp::Env {
        push,
        sampled_2d: HashMap::from([(1, (16, 16, mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((1, 0), (16, 16, 1, mip0)),
            ((1, 1), (8, 8, 1, mip1)),
            ((1, 2), (4, 4, 1, mip2)),
        ]),
        mip_levels: HashMap::from([(1, 3)]),
        ..Default::default()
    };
    interp::run(&m.words, &mut env);
    let read4 = |off: u64| {
        [
            env.memory[&(0x3000 + off)],
            env.memory[&(0x3000 + off + 4)],
            env.memory[&(0x3000 + off + 8)],
            env.memory[&(0x3000 + off + 12)],
        ]
    };
    assert_eq!(read4(0x00), [f(22), f(23), f(19), f(18)], "l_o dyn (-2,+1)");
    assert_eq!(read4(0x10), [f(11), f(12), f(12), f(11)], "l_o const (-1,-2)");
    assert_eq!(
        read4(0x20),
        [f(1104), f(1105), f(1089), f(1088)],
        "lz_o dyn OOB (+8,-9)"
    );
    assert_eq!(
        read4(0x30),
        [f(1226), f(1227), f(1211), f(1210)],
        "compute o dyn (+2,-1)"
    );
    let (z, one_f) = (0.0f32.to_bits(), 1.0f32.to_bits());
    assert_eq!(read4(0x40), [one_f, one_f, z, z], "c_l");
    assert_eq!(read4(0x50), [one_f, one_f, z, z], "c_l_o dyn");
    assert_eq!(read4(0x60), [one_f, one_f, z, z], "c_lz_o dyn OOB");
    assert_eq!(read4(0x70), [one_f, one_f, z, z], "compute c_o dyn");

    // 9) 2DArray depth compare image_gather4_c_l (0x04C) & image_gather4_c_l_o (0x05C)
    let arr_mip0: Vec<[u32; 4]> = (0..128u32).map(|i| [f(2000 + i), 0, 0, 0]).collect();
    let arr_mip1: Vec<[u32; 4]> = (0..32u32).map(|i| [f(700 + i), 0, 0, 0]).collect();
    let mut caw = Vec::new();
    mov_lit(&mut caw, 1, 724.5f32.to_bits()); // layer 1 mip1: [726, 727, 723, 722] -> [1,1,0,0]
    mov_lit(&mut caw, 2, 0.625f32.to_bits());
    mov_lit(&mut caw, 3, 0.375f32.to_bits());
    mov_lit(&mut caw, 4, 1.0f32.to_bits()); // layer 1
    mov_lit(&mut caw, 5, 1.0f32.to_bits()); // lod 1
    caw.extend([
        mimg_word0_op(0x04C, 5, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut caw, 8, 0x00);

    mov_lit(&mut caw, 18, pack_off(-2, 1)); // layer 1 base (2,1)+(-2,+1)=(0,2) -> 16+{12,13,9,8} -> [728,729,725,724]
    dyn_copy_v0(&mut caw, 1, 18);
    mov_lit(&mut caw, 2, 726.5f32.to_bits());
    mov_lit(&mut caw, 3, 0.625f32.to_bits());
    mov_lit(&mut caw, 4, 0.375f32.to_bits());
    mov_lit(&mut caw, 5, 1.0f32.to_bits());
    mov_lit(&mut caw, 6, 1.0f32.to_bits());
    caw.extend([
        mimg_word0_op(0x05C, 5, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut caw, 8, 0x10);
    caw.push(0xBF81_0000);

    let caprog = build(&caw, false);
    let cam = emit_compute(&caprog, &thread_id_io(&caprog), 14, [1, 1, 1])
        .expect("2DArray c_l / c_l_o");
    assert!(opcodes(&cam.words).contains(&OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(!opcodes(&cam.words).contains(&OP_IMAGE_DREF_GATHER));
    let mut capush = t_sharp(2, 0, 8, 8, 2).to_vec();
    capush.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut caenv = interp::Env {
        push: capush,
        sampled_2d_array: HashMap::from([(2, (8, 8, 2, arr_mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((2, 0), (8, 8, 2, arr_mip0)),
            ((2, 1), (4, 4, 2, arr_mip1)),
        ]),
        mip_levels: HashMap::from([(2, 2)]),
        ..Default::default()
    };
    interp::run(&cam.words, &mut caenv);
    assert_eq!(
        [
            caenv.memory[&0x3000],
            caenv.memory[&0x3004],
            caenv.memory[&0x3008],
            caenv.memory[&0x300C],
        ],
        [one_f, one_f, z, z],
        "2DArray c_l"
    );
    assert_eq!(
        [
            caenv.memory[&0x3010],
            caenv.memory[&0x3014],
            caenv.memory[&0x3018],
            caenv.memory[&0x301C],
        ],
        [one_f, one_f, z, z],
        "2DArray c_l_o dyn"
    );
}

#[test]
fn gather4_4tap_a16_unorm_d16_typed_stencil_and_fragment_paths() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let dyn_copy_v0 = |w: &mut Vec<u32>, vdst: u32, vsrc: u32| {
        w.push((0x25 << 25) | (vdst << 17) | (0x100 + vsrc));
    };
    let pack16 = |lo: u16, hi: u16| -> u32 { u32::from(lo) | (u32::from(hi) << 16) };
    let store_v4 = |w: &mut Vec<u32>, vdata: u32, addr_base: u32| {
        mov_lit(w, 15, addr_base);
        for c in 0..4u32 {
            w.extend([0xDC70_8000 | (c * 4), ((vdata + c) << 8) | (12 << 16) | 15]);
        }
    };
    let t_sharp = |slot: u32, fmt: u32, w: u32, h: u32, mips: u32| -> [u32; 8] {
        let w1 = (fmt << 20) | (((w - 1) & 3) << 30);
        let w2 = ((w - 1) >> 2) | ((h - 1) << 14);
        let w3 = 0x9000_0FAC | ((mips - 1) << 16);
        [slot, w1, w2, w3, 0, 0, 0, 0]
    };
    let f = |n: u32| (n as f32).to_bits();

    // f16 encodings: 0.375h = 0x3600, 0.625h = 0x3900, 1.0h = 0x3C00
    // 1) a16 2D image_gather4_l + a16 2DArray image_gather4_l + unorm 2D image_gather4_l + d16 2D image_gather4_l
    let mut w = Vec::new();
    mov_lit(&mut w, 1, pack16(0x3900, 0x3600)); // u=0.625h, v=0.375h
    mov_lit(&mut w, 2, pack16(0x3C00, 0x0000)); // lod=1.0h in lo16
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 1, 0, true) | (2 << 21),
    ]);
    store_v4(&mut w, 4, 0x00);

    // 2D unorm (UNRM=1) at base-level texel coord (5.0, 3.0) on 8x8 -> norm (0.625, 0.375),
    // lod = 1.0 -> (2.5, 1.5) -> taps (2,2), (3,2), (3,1), (2,1) on mip 1 (4x4), matching image_sample_l.
    mov_lit(&mut w, 1, 5.0f32.to_bits());
    mov_lit(&mut w, 2, 3.0f32.to_bits());
    mov_lit(&mut w, 3, 1.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, true),
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut w, 4, 0x10);

    // 2D d16 image_gather4_l -> packs 4 f16 values into v[4:5]
    mov_lit(&mut w, 1, 0.625f32.to_bits());
    mov_lit(&mut w, 2, 0.375f32.to_bits());
    mov_lit(&mut w, 3, 1.0f32.to_bits());
    w.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 1, 0, false) | (2 << 21) | (1 << 31),
    ]);
    mov_lit(&mut w, 15, 0x20);
    w.extend([0xDC70_8000, (4 << 8) | (12 << 16) | 15]);
    w.extend([0xDC70_8004, (5 << 8) | (12 << 16) | 15]);
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let m = emit_compute(&prog, &no_io(), 14, [1, 1, 1]).expect("a16/unorm/d16 gather4_l");
    dump_module("gather4_4tap_a16_unorm_d16", &m.words);
    assert!(opcodes(&m.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!opcodes(&m.words).contains(&OP_IMAGE_GATHER));

    let mip0: Vec<[u32; 4]> = (0..64u32).map(|i| [f(100 + i), 0, 0, 0]).collect();
    let mip1: Vec<[u32; 4]> = (0..16u32).map(|i| [f(10 + i), 0, 0, 0]).collect();
    let mut push = t_sharp(1, 0, 8, 8, 2).to_vec();
    push.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut env = interp::Env {
        push,
        sampled_2d: HashMap::from([(1, (8, 8, mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((1, 0), (8, 8, 1, mip0.clone())),
            ((1, 1), (4, 4, 1, mip1.clone())),
        ]),
        mip_levels: HashMap::from([(1, 2)]),
        ..Default::default()
    };
    interp::run(&m.words, &mut env);
    assert_eq!(
        [
            env.memory[&0x3000],
            env.memory[&0x3004],
            env.memory[&0x3008],
            env.memory[&0x300C],
        ],
        [f(20), f(21), f(17), f(16)],
        "a16 2D gather4_l"
    );
    assert_eq!(
        [
            env.memory[&0x3010],
            env.memory[&0x3014],
            env.memory[&0x3018],
            env.memory[&0x301C],
        ],
        [f(20), f(21), f(17), f(16)],
        "unorm 2D gather4_l"
    );
    // f16(20)=0x4D00, f16(21)=0x4D40, f16(17)=0x4C40, f16(16)=0x4C00
    assert_eq!(
        [env.memory[&0x3020], env.memory[&0x3024]],
        [pack16(0x4D00, 0x4D40), pack16(0x4C40, 0x4C00)],
        "d16 2D gather4_l"
    );

    // 2) a16 2DArray (slice=1.0h in lo16, lod=1.0h in hi16 -> exercises helper_lane.rs coord_half_need)
    let mut w_a16_arr = Vec::new();
    mov_lit(&mut w_a16_arr, 1, pack16(0x3900, 0x3600));
    mov_lit(&mut w_a16_arr, 2, pack16(0x3C00, 0x3C00));
    w_a16_arr.extend([
        mimg_word0_op(0x044, 5, 0x1, false),
        mimg_word1(4, 1, 0, true) | (2 << 21),
    ]);
    store_v4(&mut w_a16_arr, 4, 0x00);
    w_a16_arr.push(0xBF81_0000);
    let prog_a16_arr = build(&w_a16_arr, false);
    let m_a16_arr =
        emit_compute(&prog_a16_arr, &no_io(), 14, [1, 1, 1]).expect("a16 2DArray gather4_l");
    let arr_mip0: Vec<[u32; 4]> = (0..128u32).map(|i| [f(200 + i), 0, 0, 0]).collect();
    let arr_mip1: Vec<[u32; 4]> = (0..32u32).map(|i| [f(300 + i), 0, 0, 0]).collect();
    let mut apush = t_sharp(2, 0, 8, 8, 2).to_vec();
    apush.extend([1, 0, 0, 0, 0x3000, 0]);
    let mut aenv = interp::Env {
        push: apush,
        sampled_2d_array: HashMap::from([(2, (8, 8, 2, arr_mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((2, 0), (8, 8, 2, arr_mip0)),
            ((2, 1), (4, 4, 2, arr_mip1)),
        ]),
        mip_levels: HashMap::from([(2, 2)]),
        ..Default::default()
    };
    interp::run(&m_a16_arr.words, &mut aenv);
    assert_eq!(
        [
            aenv.memory[&0x3000],
            aenv.memory[&0x3004],
            aenv.memory[&0x3008],
            aenv.memory[&0x300C],
        ],
        [f(326), f(327), f(323), f(322)],
        "a16 2DArray gather4_l"
    );

    // 3) %uint (0x3C), %sint (0x15), and stencil (0x05) 4-tap gather4_l
    let mut wt = Vec::new();
    mov_lit(&mut wt, 1, 0.625f32.to_bits());
    mov_lit(&mut wt, 2, 0.375f32.to_bits());
    mov_lit(&mut wt, 3, 1.0f32.to_bits());
    wt.extend([
        mimg_word0_op(0x044, 1, 0x2, false), // G channel (stencil hits channel 0!)
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut wt, 4, 0x00);
    wt.extend([
        mimg_word0_op(0x044, 1, 0x1, false), // R channel (stencil returns [0; 4])
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut wt, 4, 0x10);
    wt.extend([
        mimg_word0_op(0x044, 1, 0x4, false), // B channel (negative sint bits!)
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut wt, 4, 0x20);
    wt.extend([
        mimg_word0_op(0x044, 1, 0x8, false), // A channel (sNaN sint bits & stencil [1;4]!)
        mimg_word1(4, 1, 0, false) | (2 << 21),
    ]);
    store_v4(&mut wt, 4, 0x30);
    wt.push(0xBF81_0000);
    let mt = emit_compute(&build(&wt, false), &no_io(), 14, [1, 1, 1]).expect("typed gather4_l");

    let neg_base = (-100i32) as u32;
    let snan = 0x7F80_0001u32;
    let typed_mip0 = vec![[1, 2, 3, 4]; 64];
    let typed_mip1: Vec<[u32; 4]> = (0..16u32)
        .map(|i| [100 + i, 200 + i, neg_base.wrapping_sub(i), snan + i])
        .collect();
    let run_typed = |fmt: u32| {
        let mut tpush = t_sharp(1, fmt, 8, 8, 2).to_vec();
        tpush.extend([1, 0, 0, 0, 0x3000, 0]);
        let mut tenv = interp::Env {
            push: tpush,
            sampled_2d: HashMap::from([(1, (8, 8, typed_mip0.clone()))]),
            sampled_mips: HashMap::from([
                ((1, 0), (8, 8, 1, typed_mip0.clone())),
                ((1, 1), (4, 4, 1, typed_mip1.clone())),
            ]),
            mip_levels: HashMap::from([(1, 2)]),
            ..Default::default()
        };
        interp::run(&mt.words, &mut tenv);
        let read = |off: u64| {
            [
                tenv.memory[&off],
                tenv.memory[&(off + 4)],
                tenv.memory[&(off + 8)],
                tenv.memory[&(off + 12)],
            ]
        };
        (
            [read(0x3000), read(0x3010), read(0x3020), read(0x3030)],
            tenv.sample_kinds,
        )
    };
    let ([ug, ur, ub, ua], ukinds) = run_typed(0x3C);
    assert_eq!(ug, [210, 211, 207, 206]);
    assert_eq!(ur, [110, 111, 107, 106]);
    assert_eq!(
        ub,
        [
            neg_base.wrapping_sub(10),
            neg_base.wrapping_sub(11),
            neg_base.wrapping_sub(7),
            neg_base.wrapping_sub(6),
        ]
    );
    assert_eq!(ua, [snan + 10, snan + 11, snan + 7, snan + 6]);
    assert!(ukinds.iter().all(|&(_, k)| k == interp::ImageScalar::Uint));

    let ([sg, sr, _sb, sa], skinds) = run_typed(0x05);
    assert_eq!(sg, [110, 111, 107, 106], "stencil G gathers channel 0");
    assert_eq!(sr, [0, 0, 0, 0], "stencil R returns [0;4]");
    assert_eq!(sa, [1, 1, 1, 1], "stencil A returns [1;4]");
    assert!(skinds.iter().all(|&(_, k)| k == interp::ImageScalar::Uint));

    let ([ig, ir, ib, ia], ikinds) = run_typed(0x15);
    assert_eq!(ig, [210, 211, 207, 206]);
    assert_eq!(ir, [110, 111, 107, 106]);
    assert_eq!(
        ib,
        [
            neg_base.wrapping_sub(10),
            neg_base.wrapping_sub(11),
            neg_base.wrapping_sub(7),
            neg_base.wrapping_sub(6),
        ],
        "sint preserves negative values"
    );
    assert_eq!(
        ia,
        [snan + 10, snan + 11, snan + 7, snan + 6],
        "sint preserves sNaN bits"
    );
    assert!(ikinds.iter().all(|&(_, k)| k == interp::ImageScalar::Sint));

    // 4) Fragment stage gather4_l (0x044) & gather4_lz_o (0x057 dynamic offset)
    let (frag_root, frag_binds) = push_root_constants(12);
    let mut fw = Vec::new();
    mov_lit(&mut fw, 1, 0.625f32.to_bits());
    mov_lit(&mut fw, 2, 0.375f32.to_bits());
    mov_lit(&mut fw, 3, 1.0f32.to_bits());
    fw.extend([
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    fw.extend([0xF800_000Fu32, (11 << 24) | (10 << 16) | (9 << 8) | 8, 0xBF81_0000]);
    let fm = emit_fragment_root(&build(&fw, false), &no_io(), &frag_root, &frag_binds)
        .expect("fragment gather4_l");
    assert!(opcodes(&fm.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!opcodes(&fm.words).contains(&OP_IMAGE_GATHER));
    let mut fpush = t_sharp(1, 0, 8, 8, 2).to_vec();
    fpush.extend([1, 0, 0, 0]);
    let mut fenv = interp::Env {
        push: fpush,
        sampled_2d: HashMap::from([(1, (8, 8, mip0.clone()))]),
        sampled_mips: HashMap::from([
            ((1, 0), (8, 8, 1, mip0.clone())),
            ((1, 1), (4, 4, 1, mip1.clone())),
        ]),
        mip_levels: HashMap::from([(1, 2)]),
        ..Default::default()
    };
    interp::run(&fm.words, &mut fenv);
    assert_eq!(
        fenv.outputs[&0],
        [f(20), f(21), f(17), f(16)],
        "fragment gather4_l output"
    );

    let mut fw_lzo = Vec::new();
    mov_lit(&mut fw_lzo, 18, 0x0101); // (+1, +1)
    dyn_copy_v0(&mut fw_lzo, 1, 18); // non-constant offset
    mov_lit(&mut fw_lzo, 2, 0.0625f32.to_bits());
    mov_lit(&mut fw_lzo, 3, 0.0625f32.to_bits());
    fw_lzo.extend([
        mimg_word0_op(0x057, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
    ]);
    fw_lzo.extend([0xF800_1C0Fu32, (11 << 24) | (10 << 16) | (9 << 8) | 8, 0xBF81_0000]);
    let fprog_lzo = build(&fw_lzo, false);
    let v0_id = fprog_lzo.blocks[0].insts[1]
        .read(Reg::V(0))
        .expect("v0 dyn offset");
    let fio = Io {
        inputs: vec![(v0_id, crate::io::Input::Position(0))],
        ..no_io()
    };
    let fm_lzo = emit_fragment_root(&fprog_lzo, &fio, &frag_root, &frag_binds)
        .expect("fragment dynamic lz_o");
    assert!(opcodes(&fm_lzo.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
    assert!(!opcodes(&fm_lzo.words).contains(&OP_IMAGE_GATHER));

    // 5) Fast-path preservation: lz, const [-8, 7] lz_o, and const 0.0 _l keep OpImageGather.
    for (label, op, regs) in [
        ("lz", 0x047u32, vec![0.25f32.to_bits(), 0.25f32.to_bits()]),
        (
            "lz_o_const",
            0x057,
            vec![0x0738, 0.25f32.to_bits(), 0.25f32.to_bits()], // (-8, +7)
        ),
        (
            "l_const_pos0",
            0x044,
            vec![0.25f32.to_bits(), 0.25f32.to_bits(), 0.0f32.to_bits()],
        ),
        (
            "l_const_neg0",
            0x044,
            vec![0.25f32.to_bits(), 0.25f32.to_bits(), (-0.0f32).to_bits()],
        ),
    ] {
        let mut fp = Vec::new();
        for (i, &imm) in regs.iter().enumerate() {
            mov_lit(&mut fp, i as u32, imm);
        }
        fp.extend([
            mimg_word0_op(op, 1, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
        ]);
        fp.extend([0xF800_1C0Fu32, (11 << 24) | (10 << 16) | (9 << 8) | 8, 0xBF81_0000]);
        let m_fp = emit_fragment_root(&build(&fp, false), &no_io(), &frag_root, &frag_binds)
            .unwrap_or_else(|e| panic!("fast path {label} failed: {e:?}"));
        let fp_ops = opcodes(&m_fp.words);
        assert!(fp_ops.contains(&OP_IMAGE_GATHER), "{label} must use OpImageGather");
        assert!(
            !fp_ops.contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD),
            "{label} must not emit 4-tap OpImageSampleExplicitLod"
        );
    }
}

#[test]
fn gather4_4tap_masked_exec_and_refusals() {
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };
    let store_v4_lane = |w: &mut Vec<u32>, vdata: u32| {
        w.push(0x3404_0084); // v_lshlrev_b32 v2, 4, v0
        for c in 0..4u32 {
            w.extend([0xDC70_8000, ((vdata + c) << 8) | (12 << 16) | 2]); // s[12:13]
            if c < 3 {
                w.push(0x4A04_0484); // v_add_nc_u32 v2, 4, v2
            }
        }
    };
    let f = |n: u32| (n as f32).to_bits();

    // Masked-EXEC (lanes 0..3 active, 4..7 inactive preserve 0xDEAD_000k) on dynamic-offset lz_o
    // and explicit-LOD gather4_l (1-mip clamped to mip 0).
    let tex4x4: Vec<[u32; 4]> = (0..16u32).map(|i| [f(10 + i), 0, 0, 0]).collect();
    for (tag, op, init_vregs) in [
        (
            "masked_dyn_lz_o",
            0x057u32,
            vec![(1u32, 0x013Fu32), (2, 0.375f32.to_bits()), (3, 0.375f32.to_bits())], // offset (-1,+1) at (1,1)->(0,2)
        ),
        (
            "masked_gather4_l",
            0x044,
            vec![(1, 0.375f32.to_bits()), (2, 0.375f32.to_bits()), (3, 1.0f32.to_bits())], // clamped to mip0 (1,1)
        ),
    ] {
        let mut w = Vec::new();
        for &(vr, imm) in &init_vregs {
            mov_lit(&mut w, vr, imm);
        }
        if op == 0x057 {
            // Make v1 lane-dependent-proven non-constant via v_add_nc_u32 v1, v1, v0 (0 in lane 0..3? no: zero out v0 or compare)
            // Keep v1 non-constant using v_and_b32 v1, 0xFFFF, v1? v_add_nc_u32 v1, 0, v1 is not folded;
            // even better: v_mul_lo_u32 v14, v0, 0 -> v_add_nc_u32 v1, v1, v14 guarantees v1 == 0x013F on all lanes!
            mov_lit(&mut w, 14, 0);
            w.push((0x25 << 25) | (1 << 17) | (14 << 9) | (0x100 + 1)); // v_add_nc_u32 v1, v1, v14
        }
        for k in 4..8u32 {
            mov_lit(&mut w, k, 0xDEAD_0000 | k);
        }
        w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
        w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (lanes 0..3 active)
        w.extend([
            mimg_word0_op(op, 1, 0x1, false),
            mimg_word1(4, 1, 0, false) | (2 << 21),
        ]);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        store_v4_lane(&mut w, 4);
        w.push(0xBF81_0000);

        let prog = build(&w, false);
        let m = emit_compute(&prog, &thread_id_io(&prog), 14, [8, 1, 1])
            .unwrap_or_else(|e| panic!("{tag} failed: {e:?}"));
        dump_module(tag, &m.words);
        assert!(opcodes(&m.words).contains(&OP_IMAGE_SAMPLE_EXPLICIT_LOD));
        assert!(!opcodes(&m.words).contains(&OP_IMAGE_GATHER));

        let mut push = vec![0u32; 14];
        push[0] = 1;
        push[3] = 0x9000_0FAC;
        push[8] = 1;
        push[12] = 0x4000;
        let mut mem = std::collections::BTreeMap::new();
        let mut images = WaveImages {
            sampled_2d: HashMap::from([(1, (4, 4, tex4x4.clone()))]),
            mip_levels: HashMap::from([(1, 1)]),
            ..Default::default()
        };
        eval_spirv_wave_images(&m.words, &push, 8, &mut mem, &mut images);
        let want_active = if op == 0x057 {
            // (0,2)->(0,3)=12, (1,3)=13, (1,2)=9, (0,2)=8
            [f(22), f(23), f(19), f(18)]
        } else {
            // (1,1)->(1,2)=9, (2,2)=10, (2,1)=6, (1,1)=5
            [f(19), f(20), f(16), f(15)]
        };
        for lane in 0..8usize {
            let base = 0x4000u64 + (lane as u64) * 16;
            let got = [mem[&base], mem[&(base + 4)], mem[&(base + 8)], mem[&(base + 12)]];
            if lane < 4 {
                assert_eq!(got, want_active, "{tag} active lane {lane}");
            } else {
                assert_eq!(
                    got,
                    [0xDEAD_0004, 0xDEAD_0005, 0xDEAD_0006, 0xDEAD_0007],
                    "{tag} inactive lane {lane}"
                );
            }
        }
    }

    // Preserved refusals:
    // - 1D gather4_l -> "image_gather4 dimension"
    // - Cube gather4_l -> "image_gather4 lod modifier"
    // - Cube gather4_o -> "cube image offset"
    // - gather4_b / _cl / _b_cl -> "image_gather4 lod modifier"
    // - Fragment implicit image_gather4_o even with dynamic offset -> "image_gather4 implicit lod"
    let (root, bindings) = push_root_constants(12);
    for (label, op, dim, nregs, want_err) in [
        ("1d_l", 0x044u32, 0u32, 2u32, "image_gather4 dimension"),
        ("cube_l", 0x044, 3, 4, "image_gather4 lod modifier"),
        ("cube_o", 0x050, 3, 4, "cube image offset"),
        ("b", 0x045, 1, 3, "image_gather4 lod modifier"),
        ("cl", 0x041, 1, 3, "image_gather4 lod modifier"),
        ("b_cl", 0x046, 1, 4, "image_gather4 lod modifier"),
    ] {
        let mut w = Vec::new();
        for r in 0..nregs {
            mov_lit(&mut w, r, if op == 0x044 { 1.0f32.to_bits() } else { 0 });
        }
        w.extend([
            mimg_word0_op(op, dim, 0x1, false),
            mimg_word1(8, 0, 0, false) | (2 << 21),
            0xBF81_0000,
        ]);
        let err = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .unwrap_err();
        assert_eq!(
            err,
            ShaderError::Unsupported {
                offset: nregs as usize * 8,
                what: want_err,
            },
            "{label}"
        );
    }

    // Fragment dynamic-offset `image_gather4_o` (without `_l`/`_lz`) still refuses implicit LOD.
    let mut frag_dyn_o = Vec::new();
    mov_lit(&mut frag_dyn_o, 18, 0x0101);
    frag_dyn_o.push(0x4A02_2481); // v_add_nc_u32 v1, 1, v18
    mov_lit(&mut frag_dyn_o, 2, 0.25f32.to_bits());
    mov_lit(&mut frag_dyn_o, 3, 0.25f32.to_bits());
    frag_dyn_o.extend([
        mimg_word0_op(0x050, 1, 0x1, false),
        mimg_word1(8, 1, 0, false) | (2 << 21),
        0xF800_1C0Fu32,
        (11 << 24) | (10 << 16) | (9 << 8) | 8,
        0xBF81_0000,
    ]);
    let frag_err =
        emit_fragment_root(&build(&frag_dyn_o, false), &no_io(), &root, &bindings).unwrap_err();
    assert_eq!(
        frag_err,
        ShaderError::Unsupported {
            offset: 28,
            what: "image_gather4 implicit lod",
        }
    );
}

#[test]
fn image_get_resinfo_queries_lod0_and_scales_spatial_extents_across_all_shapes() {
    let assert_all_query_size_lod_zero = |words: &[u32], tag: &str| {
        let insts = instructions(words);
        let u32_ty = type_32(&insts, 21); // OpTypeInt
        let zero_ids: Vec<u32> = insts
            .iter()
            .filter(|(op, a)| *op == OP_CONSTANT && a.len() == 3 && a[0] == u32_ty && a[2] == 0)
            .map(|(_, a)| a[1])
            .collect();
        let queries: Vec<&[u32]> = insts
            .iter()
            .filter(|(op, _)| *op == OP_IMAGE_QUERY_SIZE_LOD)
            .map(|(_, a)| *a)
            .collect();
        assert!(
            !queries.is_empty(),
            "{tag}: expected at least one OpImageQuerySizeLod"
        );
        for a in queries {
            assert!(
                zero_ids.contains(&a[3]),
                "{tag}: OpImageQuerySizeLod lod operand {} must be constant 0 ({zero_ids:?})",
                a[3]
            );
        }
    };

    let store_v4_lane = |w: &mut Vec<u32>, vdata: u32| {
        w.push(0x3404_0084); // v_lshlrev_b32 v2, 4, v0
        for c in 0..4u32 {
            w.extend([0xDC70_8000, ((vdata + c) << 8) | (16 << 16) | 2]); // s[16:17]
            if c < 3 {
                w.push(0x4A04_0484); // v_add_nc_u32 v2, 4, v2
            }
        }
    };

    // Part 1: Multi-lane lane-varying mip (`v1 = v0`, mips 0..=4 on 4-level NPOT images)
    // across 2D, 2DArray, 3D, Cube, and CubeArray.
    let mut wave_imgs = WaveImages::default();
    wave_imgs.sampled_2d.insert(1, (7, 3, Vec::new()));
    wave_imgs.sampled_2d_array.insert(2, (7, 3, 5));
    wave_imgs.sampled_3d.insert(3, (9, 5, 3));
    wave_imgs.sampled_cube.insert(4, (6, 4));
    wave_imgs.sampled_cube_array.insert(5, (6, 3, 4));
    wave_imgs.mip_levels = HashMap::from([(1, 4), (2, 4), (3, 4), (4, 4), (5, 4)]);

    let wave_cases: [(&str, u32, u32, u32, [[u32; 4]; 5]); 5] = [
        (
            "2d",
            1,
            1,
            9 << 28,
            [
                [7, 3, 0, 4],
                [3, 1, 0, 4],
                [1, 1, 0, 4],
                [1, 1, 0, 4],
                [0, 0, 0, 4],
            ],
        ),
        (
            "2d_array",
            5,
            2,
            10 << 28,
            [
                [7, 3, 5, 4],
                [3, 1, 5, 4],
                [1, 1, 5, 4],
                [1, 1, 5, 4],
                [0, 0, 0, 4],
            ],
        ),
        (
            "3d",
            2,
            3,
            12 << 28,
            [
                [9, 5, 3, 4],
                [4, 2, 1, 4],
                [2, 1, 1, 4],
                [1, 1, 1, 4],
                [0, 0, 0, 4],
            ],
        ),
        (
            "cube",
            3,
            4,
            11 << 28,
            [
                [6, 6, 6, 4],
                [3, 3, 6, 4],
                [1, 1, 6, 4],
                [1, 1, 6, 4],
                [0, 0, 0, 4],
            ],
        ),
        (
            "cube_array",
            3,
            5,
            13 << 28,
            [
                [6, 6, 18, 4],
                [3, 3, 18, 4],
                [1, 1, 18, 4],
                [1, 1, 18, 4],
                [0, 0, 0, 4],
            ],
        ),
    ];

    for (tag, dim, slot, rsrc_word3, expected) in wave_cases {
        let mut w = vec![
            0x7E02_0300, // v_mov_b32 v1, v0 (lane-varying mip 0..=4)
            mimg_word0_op(0x00E, dim, 0xF, false),
            mimg_word1(4, 1, 0, false), // T# s[0:7]
        ];
        store_v4_lane(&mut w, 4);
        w.push(0xBF81_0000);
        let prog = build(&w, false);
        let m = emit_compute(&prog, &thread_id_io(&prog), 18, [5, 1, 1])
            .unwrap_or_else(|e| panic!("wave resinfo {tag}: {e:?}"));
        dump_module(&format!("resinfo_lod0_{tag}"), &m.words);
        assert_all_query_size_lod_zero(&m.words, tag);

        let mut push = vec![0u32; 18];
        push[0] = slot;
        push[3] = rsrc_word3;
        push[16] = 0x4000;
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_wave_images(&m.words, &push, 5, &mut mem, &mut wave_imgs);
        for (lane, want) in expected.iter().enumerate() {
            let base = 0x4000u64 + (lane as u64) * 16;
            let got = [
                mem[&base],
                mem[&(base + 4)],
                mem[&(base + 8)],
                mem[&(base + 12)],
            ];
            assert_eq!(got, *want, "wave resinfo {tag} lane {lane}");
        }
    }

    // Part 2: 1D and 1DArray NPOT + clamped-to-1 + OOB mip (plus layers unshifted).
    let mov_s8 = |w: &mut Vec<u32>, v: u32, s: u32| {
        w.push(0x7E00_0200 | (v << 17) | s);
    };
    let store_s16 = |w: &mut Vec<u32>, src_base: u32, off: u32| {
        for i in 0..4u32 {
            w.extend([
                0x7E00_02FF,
                off + i * 4,
                0xDC70_8000,
                ((src_base + i) << 8) | (16 << 16),
            ]);
        }
    };
    let single_cases: [(&str, u32, u32, u32, [[u32; 4]; 5]); 2] = [
        (
            "1d",
            0,
            1,
            8 << 28,
            [
                [5, 0, 0, 4],
                [2, 0, 0, 4],
                [1, 0, 0, 4],
                [1, 0, 0, 4],
                [0, 0, 0, 4],
            ],
        ),
        (
            "1d_array",
            4,
            2,
            9 << 28,
            [
                [5, 7, 0, 4],
                [2, 7, 0, 4],
                [1, 7, 0, 4],
                [1, 7, 0, 4],
                [0, 0, 0, 4],
            ],
        ),
    ];
    for (tag, dim, slot, rsrc_word3, expected) in single_cases {
        let mut w = Vec::new();
        mov_s8(&mut w, 1, 8); // mip from s8
        w.extend([
            mimg_word0_op(0x00E, dim, 0xF, false),
            mimg_word1(4, 1, 0, false),
        ]);
        store_s16(&mut w, 4, 0);
        w.push(0xBF81_0000);
        let m = emit_compute(&build(&w, false), &no_io(), 18, [1, 1, 1])
            .unwrap_or_else(|e| panic!("single resinfo {tag}: {e:?}"));
        dump_module(&format!("resinfo_lod0_{tag}"), &m.words);
        assert_all_query_size_lod_zero(&m.words, tag);

        for (mip, want) in expected.iter().enumerate() {
            let mut push = vec![0u32; 18];
            push[0] = slot;
            push[3] = rsrc_word3;
            push[8] = mip as u32;
            push[16] = 0x4000;
            let mut env = interp::Env {
                push,
                sampled_1d: HashMap::from([(1, (5, Vec::new()))]),
                sampled_1d_array: HashMap::from([(2, (5, 7, Vec::new()))]),
                mip_levels: HashMap::from([(1, 4), (2, 4)]),
                ..Default::default()
            };
            interp::run(&m.words, &mut env);
            let got = [
                env.memory[&0x4000],
                env.memory[&0x4004],
                env.memory[&0x4008],
                env.memory[&0x400C],
            ];
            assert_eq!(got, *want, "single resinfo {tag} mip {mip}");
        }
    }

    // Part 3: Verify `image_load_mip` and 4-tap `image_gather4_l` also query LOD 0.
    let load_mip_words = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0281, // v_mov_b32 v3, 1
        mimg_word0_op(0x001, 1, 0xF, false),
        mimg_word1(4, 1, 0, false),
        0xBF81_0000,
    ];
    let load_mip_mod =
        emit_compute(&build(&load_mip_words, false), &no_io(), 16, [1, 1, 1]).expect("load_mip");
    assert_all_query_size_lod_zero(&load_mip_mod.words, "image_load_mip");

    let gather_4tap_words = [
        0x7E00_02FF,
        0.25f32.to_bits(),
        0x7E02_02FF,
        0.25f32.to_bits(),
        0x7E04_02FF,
        1.0f32.to_bits(),
        mimg_word0_op(0x044, 1, 0x1, false),
        mimg_word1(4, 0, 0, false) | (2 << 21),
        0xBF81_0000,
    ];
    let (root, bindings) = push_root_constants(12);
    let gather_mod = emit_compute_root(
        &build(&gather_4tap_words, false),
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("gather4_l");
    assert_all_query_size_lod_zero(&gather_mod.words, "gather4_4tap");
}

#[test]
fn storage_image_load_dispatches_to_binding2_across_shapes_and_formats() {
    let store_s16 = |w: &mut Vec<u32>, src_base: u32, off: u32| {
        for i in 0..4u32 {
            w.extend([
                0x7E00_02FF,
                off + i * 4,
                0xDC70_8000,
                ((src_base + i) << 8) | (16 << 16),
            ]);
        }
    };
    let mov_v_s = |w: &mut Vec<u32>, v: u32, s: u32| {
        w.push(0x7E00_0200 | (v << 17) | s);
    };

    let shapes: &[(&str, u32, u32, u32, u32, u32, u32)] = &[
        // (tag, mimg_dim, spirv_dim, arrayed, width, height, depth_or_layers)
        ("1d", 0, 0, 0, 4, 1, 1),
        ("1d_array", 4, 0, 1, 4, 1, 3),
        ("2d", 1, 1, 0, 4, 3, 1),
        ("2d_array", 5, 1, 1, 4, 3, 2),
        ("3d", 2, 2, 0, 4, 3, 2),
    ];
    let formats: &[(&str, u32, u32)] = &[
        // (tag, word1 format field, expected SPIR-V OpTypeImage format)
        ("float", 0, 0),
        ("r32ui", FORMAT_R32_UINT, 33),
        ("uint_unk", FORMAT_UINT_UNKNOWN, 0),
        ("sint", FORMAT_SINT_UNKNOWN, 0),
    ];

    for &(shape_tag, mimg_dim, spv_dim, arrayed, width, height, depth) in shapes {
        let mut w = Vec::new();
        mov_v_s(&mut w, 1, 8);
        mov_v_s(&mut w, 2, 9);
        mov_v_s(&mut w, 3, 10);
        w.extend([
            mimg_word0_op(0x000, mimg_dim, 0xF, false),
            mimg_word1(4, 1, 0, false),
        ]);
        store_s16(&mut w, 4, 0);
        w.push(0xBF81_0000);
        let module = emit_compute(&build(&w, false), &no_io(), 18, [1, 1, 1])
            .unwrap_or_else(|e| panic!("image_load {shape_tag}: {e:?}"));
        dump_module(&format!("storage_load_{shape_tag}"), &module.words);

        let insts = instructions(&module.words);
        let has_cap = |cap: u32| {
            insts
                .iter()
                .any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&cap))
        };
        assert!(has_cap(55), "{shape_tag}: StorageImageReadWithoutFormat");
        assert!(!has_cap(56), "{shape_tag}: must not emit WriteWithoutFormat");
        assert!(has_cap(5309), "{shape_tag}: StorageImageArrayNonUniform");
        if spv_dim == 0 {
            assert!(has_cap(44), "{shape_tag}: Image1D");
        }
        let non_uniform: HashSet<u32> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops.get(1) == Some(&5300))
            .map(|(_, ops)| ops[0])
            .collect();
        for (op, ops) in &insts {
            if *op == 98 {
                assert!(
                    non_uniform.contains(&ops[2]),
                    "{shape_tag}: OpImageRead image id {} must be NonUniform",
                    ops[2]
                );
            }
        }
        assert!(
            module.texture.is_some_and(|t| t.uses_images && t.uses_storage_images),
            "{shape_tag}: reflection must report both images and storage images"
        );

        let storage_texel = [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888];
        let sampled_texel = [0xAAAA_BBBBu32, 0xCCCC_DDDD, 0xEEEE_FFFF, 0x9999_0000];
        let total = (width * height * depth) as usize;
        let mut storage_data = vec![[0u32; 4]; total];
        let target_x = 1u32;
        let target_y = if matches!(mimg_dim, 1 | 2 | 5) { 1u32 } else { 0u32 };
        let target_z = if matches!(mimg_dim, 2 | 5) {
            1u32
        } else if mimg_dim == 4 {
            1u32
        } else {
            0u32
        };
        let storage_idx = match (spv_dim, arrayed) {
            (0, 0) => target_x,
            (0, 1) => target_z * width + target_x,
            (1, 0) => target_y * width + target_x,
            (1, 1) | (2, 0) => (target_z * height + target_y) * width + target_x,
            _ => unreachable!(),
        } as usize;
        storage_data[storage_idx] = storage_texel;

        let make_push = |slot: u32, fmt: u32, is_storage: bool, x: u32, y: u32, z: u32| {
            let wm1 = width - 1;
            let hm1 = height - 1;
            let dm1 = depth - 1;
            let mut push = vec![0u32; 18];
            push[0] = slot;
            push[1] = ((wm1 & 3) << 30) | ((fmt & 0x1FF) << 20) | if is_storage { STORAGE_IMAGE_FLAG } else { 0 };
            push[2] = ((wm1 >> 2) & 0xFFF) | (hm1 << 14) | (1 << 31);
            push[3] = 0x9000_0FAC;
            push[4] = dm1;
            push[8] = x;
            push[9] = if mimg_dim == 4 { z } else { y };
            push[10] = z;
            push[16] = 0x4000;
            push
        };

        for &(fmt_tag, fmt_field, want_spv_fmt) in formats {
            // Storage bit SET -> binding 2 OpImageRead
            let push = make_push(1, fmt_field, true, target_x, target_y, target_z);
            let mut mem = std::collections::BTreeMap::new();
            let mut imgs = WaveImages::default();
            imgs.storage_images
                .insert((spv_dim, arrayed, 1), (width, height, depth, storage_data.clone()));
            eval_spirv_wave_images(&module.words, &push, 1, &mut mem, &mut imgs);
            let got = [mem[&0x4000], mem[&0x4004], mem[&0x4008], mem[&0x400C]];
            assert_eq!(got, storage_texel, "{shape_tag}/{fmt_tag} storage load");
            assert_eq!(imgs.storage_reads.len(), 1, "{shape_tag}/{fmt_tag} read count");
            assert_eq!(imgs.storage_reads[0].1, 2, "{shape_tag}/{fmt_tag} binding 2");
            assert_eq!(imgs.storage_reads[0].2, 1, "{shape_tag}/{fmt_tag} slot 1");
            assert_eq!(imgs.storage_reads[0].5, want_spv_fmt, "{shape_tag}/{fmt_tag} spv format");
            assert!(imgs.fetches.is_empty(), "{shape_tag}/{fmt_tag} must not fetch binding 0");

            // OOB coordinate with storage bit SET -> zeros
            let push_oob = make_push(1, fmt_field, true, width, target_y, target_z);
            let mut mem_oob = std::collections::BTreeMap::new();
            let mut imgs_oob = WaveImages::default();
            imgs_oob
                .storage_images
                .insert((spv_dim, arrayed, 1), (width, height, depth, storage_data.clone()));
            eval_spirv_wave_images(&module.words, &push_oob, 1, &mut mem_oob, &mut imgs_oob);
            let got_oob = [
                mem_oob[&0x4000],
                mem_oob[&0x4004],
                mem_oob[&0x4008],
                mem_oob[&0x400C],
            ];
            assert_eq!(got_oob, [0, 0, 0, 0], "{shape_tag}/{fmt_tag} OOB storage load");

            // Null slot 0 with storage bit SET -> zeros, no binding-2 read
            let push_null = make_push(0, fmt_field, true, target_x, target_y, target_z);
            let mut mem_null = std::collections::BTreeMap::new();
            let mut imgs_null = WaveImages::default();
            eval_spirv_wave_images(&module.words, &push_null, 1, &mut mem_null, &mut imgs_null);
            let got_null = [
                mem_null[&0x4000],
                mem_null[&0x4004],
                mem_null[&0x4008],
                mem_null[&0x400C],
            ];
            assert_eq!(got_null, [0, 0, 0, 0], "{shape_tag}/{fmt_tag} null slot");
            assert!(imgs_null.storage_reads.is_empty(), "{shape_tag}/{fmt_tag} null slot must not read binding 2");
        }

        // For 2D, also verify bit 29 CLEAR stays on binding 0 OpImageFetch (with sentinel!)
        if mimg_dim == 1 {
            let push_sampled = make_push(1, 0, false, target_x, target_y, 0);
            let mut mem = std::collections::BTreeMap::new();
            let mut imgs = WaveImages::default();
            let mut sampled_data = vec![[0u32; 4]; total];
            sampled_data[storage_idx] = sampled_texel;
            imgs.sampled_2d.insert(1, (width, height, sampled_data));
            imgs.storage_images
                .insert((spv_dim, arrayed, 1), (width, height, depth, storage_data));
            eval_spirv_wave_images(&module.words, &push_sampled, 1, &mut mem, &mut imgs);
            let got = [mem[&0x4000], mem[&0x4004], mem[&0x4008], mem[&0x400C]];
            assert_eq!(got, sampled_texel, "2d bit-29 clear must read binding 0 sentinel");
            assert!(imgs.storage_reads.is_empty(), "2d bit-29 clear must not read binding 2");
            assert_eq!(imgs.fetches.len(), 1, "2d bit-29 clear must fetch binding 0");
        }
    }
}

#[test]
fn storage_image_load_mip_and_resinfo_dispatch_to_binding2() {
    let store_s16 = |w: &mut Vec<u32>, src_base: u32, off: u32| {
        for i in 0..4u32 {
            w.extend([
                0x7E00_02FF,
                off + i * 4,
                0xDC70_8000,
                ((src_base + i) << 8) | (16 << 16),
            ]);
        }
    };
    let mov_v_s = |w: &mut Vec<u32>, v: u32, s: u32| {
        w.push(0x7E00_0200 | (v << 17) | s);
    };

    // 1. image_load_mip on 2D: bit 29 set vs clear, mip 0 vs mip 1, OOB, slot 0
    let mut lm = Vec::new();
    mov_v_s(&mut lm, 1, 8);
    mov_v_s(&mut lm, 2, 9);
    mov_v_s(&mut lm, 3, 10);
    lm.extend([
        mimg_word0_op(0x001, 1, 0xF, false),
        mimg_word1(4, 1, 0, false),
    ]);
    store_s16(&mut lm, 4, 0);
    lm.push(0xBF81_0000);
    let lm_mod = emit_compute(&build(&lm, false), &no_io(), 18, [1, 1, 1]).expect("load_mip");
    dump_module("storage_load_mip_2d", &lm_mod.words);
    let lm_insts = instructions(&lm_mod.words);
    assert!(lm_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&55)));
    assert!(!lm_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&56)));
    assert!(lm_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&5309)));

    let storage_texel = [0x1234_5678u32, 0x9ABC_DEF0, 0x0102_0304, 0x0506_0708];
    let sampled_texel = [0xDEAD_BEEFu32, 0xCAFE_BABE, 0xFEED_FACE, 0x1337_0000];
    let mut st_data = vec![[0u32; 4]; 6];
    st_data[1 * 3 + 2] = storage_texel;
    let mut smp_data = vec![[0u32; 4]; 6];
    smp_data[1 * 3 + 2] = sampled_texel;

    for (tag, slot, is_storage, fmt, x, y, mip, want, want_b2) in [
        ("sampled", 1, false, 0, 2, 1, 0, sampled_texel, false),
        ("float_m0", 1, true, 0, 2, 1, 0, storage_texel, true),
        ("r32ui_m0", 1, true, FORMAT_R32_UINT, 2, 1, 0, storage_texel, true),
        ("sint_m0", 1, true, FORMAT_SINT_UNKNOWN, 2, 1, 0, storage_texel, true),
        ("float_m1", 1, true, 0, 2, 1, 1, [0; 4], true),
        ("float_oob", 1, true, 0, 3, 1, 0, [0; 4], true),
        ("null_slot", 0, true, 0, 2, 1, 0, [0; 4], false),
    ] {
        let mut push = vec![0u32; 18];
        push[0] = slot;
        push[1] = (fmt << 20) | if is_storage { STORAGE_IMAGE_FLAG } else { 0 };
        push[3] = 0x9000_0FAC;
        push[8] = x;
        push[9] = y;
        push[10] = mip;
        push[16] = 0x4000;
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        imgs.sampled_2d.insert(1, (3, 2, smp_data.clone()));
        imgs.storage_images.insert((1, 0, 1), (3, 2, 1, st_data.clone()));
        eval_spirv_wave_images(&lm_mod.words, &push, 1, &mut mem, &mut imgs);
        let got = [mem[&0x4000], mem[&0x4004], mem[&0x4008], mem[&0x400C]];
        assert_eq!(got, want, "load_mip {tag}");
        assert_eq!(!imgs.storage_reads.is_empty(), want_b2, "load_mip {tag} binding-2 read");
        assert_eq!(!imgs.storage_queries.is_empty(), want_b2, "load_mip {tag} OpImageQuerySize");
    }

    // 2. image_get_resinfo across all 5 storage-capable shapes: no cap 55, no cap 56!
    let resinfo_shapes: &[(&str, u32, u32, u32, u32, u32, u32, [u32; 4])] = &[
        ("1d", 0, 0, 0, 5, 1, 1, [5, 0, 0, 1]),
        ("1d_array", 4, 0, 1, 5, 1, 7, [5, 7, 0, 1]),
        ("2d", 1, 1, 0, 5, 6, 1, [5, 6, 0, 1]),
        ("2d_array", 5, 1, 1, 5, 6, 7, [5, 6, 7, 1]),
        ("3d", 2, 2, 0, 5, 6, 7, [5, 6, 7, 1]),
    ];
    for &(tag, mimg_dim, spv_dim, arrayed, width, height, depth, want_m0) in resinfo_shapes {
        let mut ri = Vec::new();
        mov_v_s(&mut ri, 1, 8);
        ri.extend([
            mimg_word0_op(0x00E, mimg_dim, 0xF, false),
            mimg_word1(4, 1, 0, false),
        ]);
        store_s16(&mut ri, 4, 0);
        ri.push(0xBF81_0000);
        let ri_mod = emit_compute(&build(&ri, false), &no_io(), 18, [1, 1, 1])
            .unwrap_or_else(|e| panic!("resinfo {tag}: {e:?}"));
        dump_module(&format!("storage_resinfo_{tag}"), &ri_mod.words);
        let ri_insts = instructions(&ri_mod.words);
        assert!(
            !ri_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&55)),
            "resinfo {tag} must not require StorageImageReadWithoutFormat"
        );
        assert!(
            !ri_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&56)),
            "resinfo {tag} must not require StorageImageWriteWithoutFormat"
        );
        assert!(
            ri_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&5309)),
            "resinfo {tag} must declare StorageImageArrayNonUniform"
        );
        if spv_dim == 0 {
            assert!(
                ri_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&44)),
                "resinfo {tag} must declare Image1D"
            );
        }

        // mip 0 -> (w, h, d_or_layers, 1)
        let mut push0 = vec![0u32; 18];
        push0[0] = 1;
        push0[1] = STORAGE_IMAGE_FLAG;
        push0[3] = 0x9000_0FAC;
        push0[8] = 0;
        push0[16] = 0x4000;
        let mut mem0 = std::collections::BTreeMap::new();
        let mut imgs0 = WaveImages::default();
        imgs0
            .storage_images
            .insert((spv_dim, arrayed, 1), (width, height, depth, Vec::new()));
        eval_spirv_wave_images(&ri_mod.words, &push0, 1, &mut mem0, &mut imgs0);
        assert_eq!(
            [mem0[&0x4000], mem0[&0x4004], mem0[&0x4008], mem0[&0x400C]],
            want_m0,
            "resinfo {tag} mip 0"
        );
        assert_eq!(imgs0.storage_queries.len(), 1, "resinfo {tag} mip 0 queried binding 2");

        // mip 1 -> (0, 0, 0, 1)
        let mut push1 = push0.clone();
        push1[8] = 1;
        let mut mem1 = std::collections::BTreeMap::new();
        let mut imgs1 = WaveImages::default();
        imgs1
            .storage_images
            .insert((spv_dim, arrayed, 1), (width, height, depth, Vec::new()));
        eval_spirv_wave_images(&ri_mod.words, &push1, 1, &mut mem1, &mut imgs1);
        assert_eq!(
            [mem1[&0x4000], mem1[&0x4004], mem1[&0x4008], mem1[&0x400C]],
            [0, 0, 0, 1],
            "resinfo {tag} mip 1"
        );

        // slot 0 -> (0, 0, 0, 0)
        let mut push_null = push0.clone();
        push_null[0] = 0;
        let mut mem_n = std::collections::BTreeMap::new();
        let mut imgs_n = WaveImages::default();
        eval_spirv_wave_images(&ri_mod.words, &push_null, 1, &mut mem_n, &mut imgs_n);
        assert_eq!(
            [mem_n[&0x4000], mem_n[&0x4004], mem_n[&0x4008], mem_n[&0x400C]],
            [0, 0, 0, 0],
            "resinfo {tag} slot 0"
        );
        assert!(imgs_n.storage_queries.is_empty(), "resinfo {tag} slot 0 must not query binding 2");
    }

    // 3. image_store alone emits cap 56, NOT cap 55
    let store_words = [
        0x7E02_0280,
        0x7E04_0280,
        0x7E08_0280,
        0x7E0A_0280,
        0x7E0C_0280,
        0x7E0E_0280,
        mimg_word0_op(0x008, 1, 0xF, false),
        mimg_word1(4, 1, 0, false),
        0xBF81_0000,
    ];
    let store_mod = emit_compute(&build(&store_words, false), &no_io(), 8, [1, 1, 1]).expect("store");
    let store_insts = instructions(&store_mod.words);
    assert!(store_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&56)));
    assert!(!store_insts.iter().any(|(op, ops)| *op == OP_CAPABILITY && ops.first() == Some(&55)));
}

#[test]
fn storage_image_load_d16_with_storage_flag() {
    let words = [
        0x7E02_0280, // v1 = 0 (x)
        0x7E04_0280, // v2 = 0 (y)
        mimg_word0_op(0x000, 1, 0x3, false),
        mimg_word1(4, 1, 0, false) | (1 << 31), // d16=1
        0x7E00_02FF,
        0x0000,
        0xDC70_8000,
        (4 << 8) | (16 << 16),
        0xBF81_0000,
    ];
    let module = emit_compute(&build(&words, false), &no_io(), 18, [1, 1, 1]).expect("d16 storage load");
    dump_module("storage_load_d16", &module.words);

    for (tag, fmt, texel, want) in [
        ("float", 0, [1.0f32.to_bits(), (-2.0f32).to_bits(), 0, 0], 0xC000_3C00u32),
        ("r32ui", FORMAT_R32_UINT, [0x1_2345, 7, 0, 0], 0x0007_FFFFu32),
        ("sint", FORMAT_SINT_UNKNOWN, [(-42i32) as u32, 0x7FFF_FFFF, 0, 0], 0x7FFF_FFD6u32),
    ] {
        let mut push = vec![0u32; 18];
        push[0] = 1;
        push[1] = (fmt << 20) | STORAGE_IMAGE_FLAG;
        push[2] = 1 << 31;
        push[3] = 0x9000_0FAC;
        push[16] = 0x4000;
        let mut mem = std::collections::BTreeMap::new();
        let mut imgs = WaveImages::default();
        imgs.storage_images.insert((1, 0, 1), (1, 1, 1, vec![texel]));
        eval_spirv_wave_images(&module.words, &push, 1, &mut mem, &mut imgs);
        assert_eq!(mem[&0x4000], want, "d16 storage load {tag}");
        assert_eq!(imgs.storage_reads.len(), 1, "d16 storage load {tag} hit binding 2");
    }
}
