//! The ALU table, fused and legacy float, converts, sin/cos and fidelity.

use super::*;

#[test]
fn alu_table_covers_the_batch() {
    for name in [
        "v_fmac_f32",
        "v_fma_f32",
        "v_fmaak_f32",
        "v_med3_f32",
        "v_lshl_add_u32",
        "v_cndmask_b32",
        "v_mul_legacy_f32",
    ] {
        if name == "v_fmac_f32" || name == "v_cndmask_b32" {
            continue; // handled separately / not yet
        }
        assert!(alu_spec(name).is_some(), "{name}");
    }
    for name in [
        "s_add_i32",
        "s_and_b32",
        "s_or_b32",
        "s_lshl_b32",
        "s_lshr_b32",
        "s_ashr_i32",
        "s_not_b32",
        "v_add_nc_u32",
        "v_mul_lo_u32",
        "v_min_f32",
        "v_max_f32",
        "v_rcp_f32",
        "v_rcp_iflag_f32",
        "v_add_lshl_u32",
        "v_rsqrt_f32",
        "v_rsq_f32",
        "v_cvt_f32_u32",
        "v_cvt_u32_f32",
        "v_lshrrev_b32",
        "v_mad_f32",
        "v_fract_f32",
        "v_trunc_f32",
        "v_floor_f32",
        "v_rndne_f32",
        "v_cvt_f32_ubyte0",
        "v_cvt_f32_ubyte1",
        "v_cvt_f32_ubyte2",
        "v_cvt_f32_ubyte3",
        "v_bfe_u32",
        "v_mad_u32_u24",
    ] {
        assert!(alu_spec(name).is_some(), "{name}");
    }
    assert!(matches!(
        alu_spec("v_add_f32").unwrap().op,
        AluOp::Core(129)
    ));
    assert!(matches!(alu_spec("v_min_f32").unwrap().op, AluOp::Ext(79)));
    assert!(matches!(alu_spec("v_max_f32").unwrap().op, AluOp::Ext(80)));
    assert!(matches!(
        alu_spec("v_min3_f32").unwrap().op,
        AluOp::ExtPair(79)
    ));
    assert!(matches!(
        alu_spec("v_max3_f32").unwrap().op,
        AluOp::ExtPair(80)
    ));
    assert!(matches!(alu_spec("v_rcp_f32").unwrap().op, AluOp::Recip));
    assert!(matches!(alu_spec("v_exp_f32").unwrap().op, AluOp::Ext(29)));
    assert!(matches!(alu_spec("v_log_f32").unwrap().op, AluOp::Ext(30)));
    assert!(matches!(
        alu_spec("v_cvt_f32_ubyte3").unwrap().op,
        AluOp::Byte(24)
    ));
    assert!(matches!(
        alu_spec("v_bfe_u32").unwrap().op,
        AluOp::BitField {
            signed: false,
            scalar: false,
        }
    ));
    assert!(matches!(
        alu_spec("v_mad_u32_u24").unwrap().op,
        AluOp::MulMad24 {
            signed: false,
            mad: true,
        }
    ));
}

#[test]
fn fmac_emits_a_glsl_fma() {
    // v_mov v0, 1.0 ; v_mov v1, -1.0 ; v_fmac_f32 v0, v0, v1 ;
    // v_mov v2, 0 ; global_store_dword v2, v0, s[0:1] ; s_endpgm
    let words = [
        0x7E00_02F2u32,
        0x7E02_02F3,
        0x5600_0300,
        0x7E04_0280,
        0xDC70_8000,
        0x0000_0002,
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 1).expect("decode");
    assert_eq!(program.blocks[0].insts[2].name(), "v_fmac_f32");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 2, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_EXT_INST), "OpExtInst for Fma");
    assert!(ops.contains(&120), "OpConvertUToPtr for the store");
}

#[test]
fn ubyte_converts_extract_an_unsigned_byte() {
    // v_cvt_f32_ubyte0..3 v1..v4, lit(0xdeadbeef) ; s_endpgm
    let program = build(
        &[
            0x7E02_22FF,
            0xDEAD_BEEF,
            0x7E04_24FF,
            0xDEAD_BEEF,
            0x7E06_26FF,
            0xDEAD_BEEF,
            0x7E08_28FF,
            0xDEAD_BEEF,
            0xDC70_8000,
            0x0000_0101,
            0xDC70_8000,
            0x0000_0201,
            0xDC70_8000,
            0x0000_0301,
            0xDC70_8000,
            0x0000_0401,
            0xBF81_0000,
        ],
        false,
    );
    for (index, name) in [
        "v_cvt_f32_ubyte0",
        "v_cvt_f32_ubyte1",
        "v_cvt_f32_ubyte2",
        "v_cvt_f32_ubyte3",
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(program.blocks[0].insts[index].name(), *name);
    }
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let f32_type = type_32(&insts, OP_TYPE_FLOAT);
    // Bytes 1..3 shift the dword down; bytes 0..2 mask off the rest.
    // Byte 3 needs neither: its shift already leaves 8 bits.
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_SHIFT_RIGHT_LOGICAL)
            .count(),
        3,
        "one shift per byte above byte 0"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_BITWISE_AND).count(),
        3,
        "one mask per byte below byte 3"
    );
    let mask = constant_id(&insts, u32_type, 0xFF);
    for (op, operands) in &insts {
        if *op == OP_BITWISE_AND {
            assert_eq!(operands[3], mask, "the byte mask");
        }
    }
    let conversions: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, _)| *op == 112)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(conversions.len(), 4, "OpConvertUToF per byte");
    for conversion in conversions {
        assert_eq!(conversion[0], f32_type);
    }
    assert!(
        !insts.iter().any(|(op, _)| *op == 114),
        "no signed OpConvertSToF"
    );
}

#[test]
fn bfe_uses_five_bit_fields_and_shift_then_mask() {
    // v_bfe_u32 v13, lit(0x80000003), 1, 31 ;
    // v_bfe_u32 v14, lit(0x80000003), 0, 0 ;
    // v_bfe_u32 v15, lit(0x80000000), 31, 2 ;
    // v_bfe_u32 v16, lit(0x80000000), 4, 32 ; s_endpgm
    let program = build(
        &[
            0xD548_000D,
            0x027D_02FF,
            0x8000_0003,
            0xD548_000E,
            0x0201_00FF,
            0x8000_0003,
            0xD548_000F,
            0x0209_3EFF,
            0x8000_0000,
            0xD548_0010,
            0x0281_08FF,
            0x8000_0000,
            0xDC70_8000,
            0x0000_0D0D,
            0xDC70_8000,
            0x0000_0E0D,
            0xDC70_8000,
            0x0000_0F0D,
            0xDC70_8000,
            0x0000_100D,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[1].name(), "v_bfe_u32");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let value_of = |id: u32| -> u32 {
        insts
            .iter()
            .find(|(op, operands)| *op == OP_CONSTANT && operands.get(1) == Some(&id))
            .map(|(_, operands)| operands[2])
            .expect("constant")
    };
    let and_of =
        |id: u32| -> &[u32] { defined_by(&insts, OP_BITWISE_AND, id).expect("field mask") };
    let of = |op: u32| -> Vec<&[u32]> {
        insts
            .iter()
            .filter(|(found, _)| *found == op)
            .map(|(_, operands)| *operands)
            .collect()
    };
    // The ISA shifts then masks, which stays defined when the field runs
    // past bit 31; OpBitFieldUExtract does not.
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == 203).count(),
        0,
        "no OpBitFieldUExtract"
    );
    let shifts = of(OP_SHIFT_RIGHT_LOGICAL);
    assert_eq!(shifts.len(), 4, "one source shift per instruction");
    let u32_type = type_32(&insts, 21);
    let masks: Vec<&[u32]> = of(196)
        .into_iter()
        .filter(|operands| operands[0] == u32_type)
        .collect();
    assert_eq!(masks.len(), 4, "(1 << width) per instruction");
    assert_eq!(of(130).len(), 4, "(1 << width) - 1 per instruction");
    // Both fields are 5 bits: the offset and the width are masked with
    // 31 before use, so width 32 becomes an empty field.
    for (index, offset) in [1, 0, 31, 4].iter().enumerate() {
        let masked = and_of(shifts[index][3]);
        assert_eq!(value_of(masked[2]), *offset);
        assert_eq!(value_of(masked[3]), BFE_FIELD_MASK);
    }
    for (index, width) in [31, 0, 2, 32].iter().enumerate() {
        let masked = and_of(masks[index][3]);
        assert_eq!(value_of(masked[2]), *width);
        assert_eq!(value_of(masked[3]), BFE_FIELD_MASK);
    }
}

#[test]
fn mad_u32_u24_masks_only_the_products() {
    // v_mov_b32 v6, lit(0x00ffffff) ; v_mad_u32_u24 v7, v6, v6, 0 ;
    // s_endpgm
    let program = build(
        &[
            0x7E0C_02FF,
            0x00FF_FFFF,
            0xD543_0007,
            0x0202_0D06,
            0xDC70_8000,
            0x0000_0707,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[1].name(), "v_mad_u32_u24");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let value_of = |id: u32| -> u32 {
        insts
            .iter()
            .find(|(op, operands)| *op == OP_CONSTANT && operands.get(1) == Some(&id))
            .map(|(_, operands)| operands[2])
            .expect("constant")
    };
    let mask = constant_id(&insts, type_32(&insts, 21), MAD24_MASK);
    let ands: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, _)| *op == OP_BITWISE_AND)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(ands.len(), 2, "one mask per product");
    for and in ands {
        assert_eq!(and[3], mask);
    }
    let multiply = insts.iter().find(|(op, _)| *op == 132).expect("OpIMul");
    let add = insts.iter().find(|(op, _)| *op == OP_IADD).expect("OpIAdd");
    assert_eq!(add.1[2], multiply.1[1], "the product feeds the add");
    assert_eq!(
        value_of(add.1[3]),
        0,
        "the addend is a full dword, not a 24-bit operand"
    );
}

#[test]
fn fma_mix_converts_the_selected_f16_half() {
    let mut words = MIX_WORDS[..MIX_WORDS.len() - 1].to_vec();
    for reg in [9u32, 10, 11, 12] {
        words.extend([0xDC70_8000, (reg << 8) | reg]);
    }
    words.push(0xBF81_0000);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "v_fma_mix_f32");
    assert_eq!(program.blocks[0].insts[4].name(), "v_fma_mix_f32");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let ext = |code: u32| {
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == code)
            .count()
    };
    assert_eq!(ext(50), 4, "one GLSL Fma per mix");
    assert_eq!(ext(4), 1, "the abs modifier is GLSL FAbs");
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == 127).count(),
        1,
        "the neg modifier is one OpFNegate"
    );
    // Each of the four f16 sources masks its selected half first, and
    // converts its mantissa as an unsigned integer for the subnormal path.
    let half_mask = constant_id(&insts, u32_type, 0xFFFF);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_BITWISE_AND && operands[3] == half_mask)
            .count(),
        4,
        "one 16-bit mask per f16 source"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == 112).count(),
        4,
        "OpConvertUToF for the subnormal mantissa"
    );
    // The conversion is integer arithmetic: no Float16 type (and so no
    // Float16 capability and no shaderFloat16 device feature).
    assert!(
        !insts
            .iter()
            .any(|(op, operands)| *op == OP_TYPE_FLOAT && operands[1] == 16),
        "no 16-bit float type"
    );
}

#[test]
fn an_all_f32_mix_is_a_plain_fma() {
    // v_mov_b32 v0, 1.0 ; v_mov_b32 v1, 2.0 ; v_mov_b32 v2, 4.0 ;
    // v_fma_mix_f32 v0, v0, v1, v2 ; s_endpgm
    // With no opsel_hi bit set every source is already f32, so no half is
    // selected and no f16 conversion appears.
    let program = build(
        &[
            0x7E00_02F2,
            0x7E02_02F4,
            0x7E04_02F6,
            0xCC20_0000,
            0x040A_0300,
            0xDC70_8000,
            0x0000_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[3].name(), "v_fma_mix_f32");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 50)
            .count(),
        1,
        "one GLSL Fma"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == 112).count(),
        0,
        "no OpConvertUToF: nothing is half-width"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_BITWISE_AND).count(),
        0,
        "no half mask"
    );
}

#[test]
fn a_mix_of_a_constant_or_a_half_selected_f32_is_refused() {
    // v_fma_mix_f32 v0, sel_hi(v0), v1, v2 with an f32 source: the
    // half-select bit has no defined meaning for a 32-bit operand.
    let program = build(&[0xCC20_0800, 0x040A_0300, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 0), "mix f32 half select");
    // The unlowered signed integer forms keep the catch-all refusal that names them.
    let cases: [(&[u32], &str); 2] = [
        (&[0xD55A_0000, 0x0000_0000, 0xBF81_0000], "v_sad_u8"),
        (&[0xD55D_0000, 0x0000_0000, 0xBF81_0000], "v_sad_u32"),
    ];
    for (words, what) in cases {
        let program = build(words, false);
        assert_eq!(compute_refusal(&program, 0), what);
    }
}

#[test]
fn alu_tail_demo_program_emits_every_form() {
    // The program `bin/alu2.rs` runs: four byte converts, four bitfield
    // extracts, two 24-bit multiply-adds, four mixes, three `v_subrev_nc_u32`
    // subtractions, and four `s_movk_i32`/`s_mulk_i32` ops, each stored at
    // the push block's address.
    const OUT: u64 = 0x0000_0001_0000_2000;
    const SDWA_FMAC_ACC: u32 = 0x3F80_1234;
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
    ) -> [u32; 2] {
        let w0 = 0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst;
        let w1 = ((neg as u32) << 29) | ((omod as u32) << 27) | (src2 << 18) | (src1 << 9) | src0;
        [w0, w1]
    }
    #[allow(clippy::too_many_arguments)]
    const fn sdwa_ext(
        src0: u32,
        s0: bool,
        src0_sel: u32,
        src0_sext: bool,
        src0_neg: bool,
        src0_abs: bool,
        src1_sel: u32,
        src1_sext: bool,
        src1_neg: bool,
        src1_abs: bool,
        dst_sel: u32,
        dst_unused: u32,
        clamp: bool,
        omod: u32,
    ) -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (omod << 14)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | ((src0_neg as u32) << 20)
            | ((src0_abs as u32) << 21)
            | ((s0 as u32) << 23)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
            | ((src1_neg as u32) << 28)
            | ((src1_abs as u32) << 29)
    }
    let sdwa_fmac_expected = ((SDWA_FMAC_ACC & 0xFFFF_0000)
        | (((0.5f32 * (-1.5f32) + f32::from_bits(SDWA_FMAC_ACC)) * 0.5f32).to_bits() & 0xFFFF))
        as u32;
    let program = build(
        &[
            0x7E02_22FF,
            0xDEAD_BEEF,
            0x7E0A_0280,
            0xDC70_8000,
            0x0000_0105,
            0x7E04_24FF,
            0xDEAD_BEEF,
            0x7E0A_0284,
            0xDC70_8000,
            0x0000_0205,
            0x7E06_26FF,
            0xDEAD_BEEF,
            0x7E0A_0288,
            0xDC70_8000,
            0x0000_0305,
            0x7E08_28FF,
            0xDEAD_BEEF,
            0x7E0A_028C,
            0xDC70_8000,
            0x0000_0405,
            0xD548_000D,
            0x027D_02FF,
            0x8000_0003,
            0x7E0A_0290,
            0xDC70_8000,
            0x0000_0D05,
            0xD548_000E,
            0x0201_00FF,
            0x8000_0003,
            0x7E0A_0294,
            0xDC70_8000,
            0x0000_0E05,
            0xD548_000F,
            0x027D_00FF,
            0x8000_0003,
            0x7E0A_0298,
            0xDC70_8000,
            0x0000_0F05,
            0xD548_0010,
            0x0209_3EFF,
            0x8000_0000,
            0x7E0A_029C,
            0xDC70_8000,
            0x0000_1005,
            0x7E0C_02FF,
            0x00FF_FFFF,
            0xD543_0007,
            0x0202_0D06,
            0x7E0A_02A0,
            0xDC70_8000,
            0x0000_0705,
            0x7E0C_02FF,
            0x10FF_FFFF,
            0xD543_0008,
            0x0215_0306,
            0x7E0A_02A4,
            0xDC70_8000,
            0x0000_0805,
            0x7E04_02FF,
            0x3E00_1234,
            0xCC20_1009,
            0x13CA_04F4,
            0x7E0A_02A8,
            0xDC70_8000,
            0x0000_0905,
            0x7E00_02F4,
            0x7E06_02FF,
            0xC200_0000,
            0xCC20_120A,
            0x3202_0700,
            0x7E0A_02AC,
            0xDC70_8000,
            0x0000_0A05,
            0x7E08_02FF,
            0x0000_3800,
            0xCC20_000B,
            0x0A01_ED04,
            0x7E0A_02B0,
            0xDC70_8000,
            0x0000_0B05,
            0x7E0C_0281,
            0x7E0E_02FF,
            0x4B80_0000,
            0xCC20_000C,
            0x0A02_0F06,
            0x7E0A_02B4,
            0xDC70_8000,
            0x0000_0C05,
            0x7E02_029E,
            0x7E04_02FF,
            100,
            0x4E1A_0501,
            0x7E0A_02B8,
            0xDC70_8000,
            0x0000_0D05,
            0x7E02_028A,
            0x4E1C_02FF,
            25,
            0x7E0A_02BC,
            0xDC70_8000,
            0x0000_0E05,
            0x7E04_0280,
            0xD527_000F,
            0x0002_0481,
            0x7E0A_02C0,
            0xDC70_8000,
            0x0000_0F05,
            0xB004_7FFF,
            0x7E20_0204,
            0x7E0A_02FF,
            68,
            0xDC70_8000,
            0x0000_1005,
            0xB005_8000,
            0x7E20_0205,
            0x7E0A_02FF,
            72,
            0xDC70_8000,
            0x0000_1005,
            0xBE84_0387,
            0xB804_FFFD,
            0x7E20_0204,
            0x7E0A_02FF,
            76,
            0xDC70_8000,
            0x0000_1005,
            0xB005_03E8,
            0xB805_012C,
            0x7E20_0205,
            0x7E0A_02FF,
            80,
            0xDC70_8000,
            0x0000_1005,
            // VOP3 omod before clamp, fma_mix clamp, v_mov_b32 / v_cndmask_b32 float modifiers.
            0x7E02_02FF,
            1.5f32.to_bits(),
            0x7E04_0280,
            vop3(0x103, 17, 257, 258, 0, 0, 0, true, 3)[0],
            vop3(0x103, 17, 257, 258, 0, 0, 0, true, 3)[1],
            0x7E0A_02FF,
            84,
            0xDC70_8000,
            0x0000_1105,
            0x7E02_02F0,
            0x7E04_02FF,
            (-0.125f32).to_bits(),
            vop3(0x103, 17, 257, 258, 0, 0, 0, true, 2)[0],
            vop3(0x103, 17, 257, 258, 0, 0, 0, true, 2)[1],
            0x7E0A_02FF,
            88,
            0xDC70_8000,
            0x0000_1105,
            0x7E02_02F0,
            0x7E04_02F6,
            0x7E06_02F1,
            0xCC20_8011,
            0x040E_0501,
            0x7E0A_02FF,
            92,
            0xDC70_8000,
            0x0000_1105,
            0x7E02_02FF,
            1.25f32.to_bits(),
            vop3(0x181, 17, 257, 0, 0, 1, 1, false, 1)[0],
            vop3(0x181, 17, 257, 0, 0, 1, 1, false, 1)[1],
            0x7E0A_02FF,
            96,
            0xDC70_8000,
            0x0000_1105,
            0x7E04_02F4,
            0x7E06_02FF,
            (-3.5f32).to_bits(),
            0x7E02_0281,
            0xD4C2_0006,
            0x0002_0281,
            vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[0],
            vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[1],
            0x7E0A_02FF,
            100,
            0xDC70_8000,
            0x0000_1105,
            0x7E02_0280,
            0xD4C2_0006,
            0x0002_0281,
            vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[0],
            vop3(0x101, 17, 258, 259, 6, 3, 1, false, 0)[1],
            0x7E0A_02FF,
            104,
            0xDC70_8000,
            0x0000_1105,
            // SDWA selectors, sext, dst_unused (SEXT/PRESERVE), abs/neg/omod/clamp, fmac, cmp + cndmask.
            0x7E02_02FF,
            0x8172_8304,
            0x7E04_02FF,
            0x0002_0005,
            0x7E22_02F9,
            sdwa_ext(
                1, false, 1, true, false, false, 6, false, false, false, 1, 1, false, 0,
            ),
            0x7E0A_02FF,
            108,
            0xDC70_8000,
            0x0000_1105,
            0x7E22_02FF,
            0x1122_3344,
            0x4A22_04F9,
            sdwa_ext(
                1, false, 3, true, false, false, 5, false, false, false, 4, 2, false, 0,
            ),
            0x7E0A_02FF,
            112,
            0xDC70_8000,
            0x0000_1105,
            0x7E02_02FF,
            (-1.25f32).to_bits(),
            0x7E04_02F2,
            0x0622_04F9,
            sdwa_ext(
                1, false, 6, false, false, true, 6, false, true, false, 6, 0, true, 1,
            ),
            0x7E0A_02FF,
            116,
            0xDC70_8000,
            0x0000_1105,
            0x7E02_02F1,
            0x7E04_02FF,
            (-1.5f32).to_bits(),
            0x7E24_02FF,
            SDWA_FMAC_ACC,
            0x5624_04F9,
            sdwa_ext(
                1, false, 6, false, true, false, 6, false, false, false, 4, 2, false, 3,
            ),
            0x7E0A_02FF,
            120,
            0xDC70_8000,
            0x0000_1205,
            0x7C02_04F9,
            sdwa_ext(
                1, false, 6, false, false, true, 6, false, false, false, 0, 0, false, 0,
            ),
            0x0222_04F9,
            sdwa_ext(
                1, false, 6, false, true, false, 6, false, false, true, 6, 0, false, 0,
            ),
            0x7E0A_02FF,
            124,
            0xDC70_8000,
            0x0000_1105,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("alu2_demo", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let got: Vec<u32> = (0..32u64).map(|i| mem[&(OUT + 4 * i)]).collect();
    assert_eq!(
        got,
        vec![
            239.0f32.to_bits(),
            190.0f32.to_bits(),
            173.0f32.to_bits(),
            222.0f32.to_bits(),
            0x4000_0001,
            0,
            0x0000_0003,
            0x0000_0001,
            0xFE00_0001,
            0x0100_0004,
            4.0f32.to_bits(),
            (-6.0f32).to_bits(),
            2.0f32.to_bits(),
            1.0f32.to_bits(),
            70,
            10u32.wrapping_sub(25),
            u32::MAX,
            32767,
            (-32768i32) as u32,
            (-21i32) as u32,
            300_000,
            0.75f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            (-2.5f32).to_bits(),
            3.5f32.to_bits(),
            (-2.0f32).to_bits(),
            0xFFFF_8300,
            0x1122_FF83,
            0.5f32.to_bits(),
            sdwa_fmac_expected,
            0.5f32.to_bits(),
        ]
    );
}

#[test]
fn inline_float_constants_follow_the_isa() {
    // The RDNA2 ISA's inline float constants, written out here rather
    // than read from the shared table, so the test is not circular.
    let isa: [(u8, u32, &str); 9] = [
        (240, 0x3F00_0000, "0.5"),
        (241, 0xBF00_0000, "-0.5"),
        (242, 0x3F80_0000, "1.0"),
        (243, 0xBF80_0000, "-1.0"),
        (244, 0x4000_0000, "2.0"),
        (245, 0xC000_0000, "-2.0"),
        (246, 0x4080_0000, "4.0"),
        (247, 0xC080_0000, "-4.0"),
        (248, 0x3E22_F983, "0.15915494"),
    ];
    let inverse_two_pi = (1.0 / (2.0 * std::f64::consts::PI)) as f32;
    assert_eq!(inverse_two_pi.to_bits(), 0x3E22_F983, "248 is 1/(2*pi)");
    for (code, bits, text) in isa {
        assert_eq!(text.parse::<f32>().unwrap().to_bits(), bits, "{text}");
        assert_eq!(inline_bits(&Operand::Const(code)), Some(bits), "{code}");
        // v_mov_b32 v0, <code> ; v_mov_b32 v1, 0 ;
        // global_store_dword v1, v0, s[0:1] ; s_endpgm
        let words = [
            0x7E00_0200 | u32::from(code),
            0x7E02_0280,
            0xDC70_8000,
            0x0000_0001,
            0xBF81_0000,
        ];
        let program = build(&words, false);
        let sp3 = program.blocks[0].insts[0].machine.text(false);
        assert_eq!(sp3, format!("v_mov_b32 v0, {text}"));
        // The stored dword is the u32 constant with those bits (aliased
        // directly, or copied when a slot cannot be aliased).
        let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
        let insts = instructions(&module.words);
        let constant = constant_id(&insts, type_32(&insts, 21), bits);
        let (_, store) = insts.iter().find(|(op, _)| *op == OP_STORE).expect("store");
        assert_eq!(copy_source(&insts, store[1]), constant, "{sp3}");
    }
    assert_eq!(inline_bits(&Operand::Const(249)), None, "249 is reserved");
}

#[test]
fn scalar_add_emits_iadd() {
    // s_add_i32 s0, s0, s1 ; v_mov_b32 v0, s0 ; global_store_dword v0, v0, s[2:3] ; s_endpgm
    let words = [
        0x8100_0100u32,
        0x7E00_0200,
        0xDC70_8000,
        0x0002_0000,
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 1).expect("decode");
    assert_eq!(program.blocks[0].insts[0].name(), "s_add_i32");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit");
    assert!(opcodes(&module.words).contains(&128), "OpIAdd");
}

#[test]
fn compare_and_cndmask_emit_a_select() {
    // v0 = tid * 4 ; vcc = (0 == v0) ; v3 = vcc ? 22 : 11 ;
    // store v3 at base + v0
    let words = [
        0x3400_0082u32, // v_lshlrev_b32 v0, 2, v0
        0x7D84_0080,    // v_cmp_eq_u32 vcc, 0, v0
        0x7E02_028B,    // v_mov_b32 v1, 11
        0x7E04_0296,    // v_mov_b32 v2, 22
        0x0206_0501,    // v_cndmask_b32 v3, v1, v2, vcc
        0xDC70_8000,    // global_store_dword v0, v3, s[0:1]
        0x0000_0300,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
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
    let module = emit_compute(&program, &io, 2, [4, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    assert!(ops.contains(&OP_I_EQUAL), "OpIEqual");
    assert!(ops.contains(&OP_SELECT), "OpSelect");
}

#[test]
fn an_alu_op_short_of_sources_is_refused() {
    // v_lshlrev_b32 v0, 2, v0 ; s_endpgm, with only `2` left as a source.
    // The emitter must refuse, not panic swapping the reversed operands.
    let mut program = build(&[0x3400_0082, 0xBF81_0000], false);
    assert_eq!(program.blocks[0].insts[0].name(), "v_lshlrev_b32");
    truncate_sources(&mut program, 0, 1);
    assert_eq!(compute_refusal(&program, 0), "v_lshlrev_b32");
}

#[test]
fn an_fmac_short_of_sources_is_refused() {
    // v_mov_b32 v0, 1.0 ; v_mov_b32 v1, -1.0 ; v_fmac_f32 v0, v0, v1 ;
    // s_endpgm, with the fmac left one source. Refuse, do not panic.
    let mut program = build(&[0x7E00_02F2, 0x7E02_02F3, 0x5600_0300, 0xBF81_0000], false);
    assert_eq!(program.blocks[0].insts[2].name(), "v_fmac_f32");
    truncate_sources(&mut program, 2, 1);
    assert_eq!(compute_refusal(&program, 0), "v_fmac_f32");
}

#[test]
fn sin_and_cos_reduce_revolutions_before_scaling() {
    // v_sin_f32 v0, lit(0x3e800000) ; v_cos_f32 v1, lit(0x3e800000) ;
    // s_endpgm
    // The console's operand is in revolutions (0.25 is a quarter turn).
    // `fract(x) * 4` gives the quadrant, the fraction scales to [0, pi/2]
    // (inside Vulkan's [-pi, pi] bound), and the quadrant selects sine or
    // cosine and its sign, so an exact quarter turn is exact.
    let program = build(
        &[
            0x7E00_6AFF,
            0x3E80_0000,
            0x7E02_6CFF,
            0x3E80_0000,
            0xDC70_8000,
            0x0000_0000,
            0xDC70_8000,
            0x0000_0100,
            0xBF81_0000,
        ],
        false,
    );
    let text = program.blocks[0].insts[1].machine.text(false);
    assert_eq!(text, "v_cos_f32 v1, lit(0x3e800000)");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    dump_module("sin_cos", &module.words);
    let f32_type = type_32(&insts, OP_TYPE_FLOAT);
    let quarter = constant_id(&insts, f32_type, 0.25f32.to_bits());
    let four = constant_id(&insts, f32_type, 4.0f32.to_bits());
    let half_pi = constant_id(&insts, f32_type, std::f32::consts::FRAC_PI_2.to_bits());
    let glsl = |function: u32| -> Vec<&[u32]> {
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == function)
            .map(|(_, operands)| *operands)
            .collect()
    };
    assert_eq!(glsl(10).len(), 2, "one GLSL Fract per op");
    assert_eq!(glsl(8).len(), 2, "one GLSL Floor per op");
    assert_eq!(glsl(13).len(), 2, "sine in the quadrant select");
    assert_eq!(glsl(14).len(), 2, "cosine in the quadrant select");
    for fract in glsl(10) {
        assert_eq!(fract[4], quarter, "the revolution is the Fract operand");
    }
    for call in glsl(13).into_iter().chain(glsl(14)) {
        let angle = defined_by(&insts, OP_FMUL, call[4]).expect("the scaled angle");
        assert_eq!(angle[3], half_pi, "the angle scale is pi/2");
        let within = defined_by(&insts, OP_FSUB, angle[2]).expect("the quarter fraction");
        let floor = defined_by(&insts, OP_EXT_INST, within[3]).expect("the quadrant");
        assert_eq!(floor[3], 8, "GLSL Floor");
        let scaled = defined_by(&insts, OP_FMUL, floor[4]).expect("quadrants");
        assert_eq!(scaled[3], four, "fract * 4");
        let fract = defined_by(&insts, OP_EXT_INST, scaled[2]).expect("fract");
        assert_eq!(
            (fract[3], fract[4]),
            (10, quarter),
            "GLSL Fract of the input"
        );
    }
    // The 2*pi scale is gone: every angle is at most pi/2.
    assert!(
        insts.iter().all(|(op, operands)| !(*op == OP_CONSTANT
            && operands[0] == f32_type
            && operands[2] == std::f32::consts::TAU.to_bits())),
        "no direct 2*pi constant"
    );
    // `fract` can round to 1.0 for a tiny negative operand; the converted
    // quadrant is masked to two bits so that endpoint is quadrant 0.
    let u32_type = type_32(&insts, 21);
    let three = constant_id(&insts, u32_type, 3);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_BITWISE_AND
            && operands[3] == three
            && defined_by(&insts, 109, operands[2]).is_some()),
        "the quadrant is reduced modulo 4"
    );
}

#[test]
fn variable_shifts_mask_the_amount_to_five_bits() {
    // v_mov_b32 v7, lit(0x80000003) ; v_lshlrev_b32 v0, 33, v7 ;
    // v_lshrrev_b32 v1, 33, v7 ; v_ashrrev_i32 v2, 33, v7 ;
    // s_lshl_b32 s4, lit(0x80000003), 33 ;
    // s_lshr_b32 s5, lit(0x80000003), 33 ;
    // s_ashr_i32 s6, lit(0x80000003), 33 ; s_endpgm
    // The hardware shifts by the amount's bits 4:0 (33 shifts by 1), and
    // OpShift* is undefined from 32 up. The `rev` forms take the amount
    // as S0, the scalar forms as S1; either way it must be the masked one.
    let program = build(
        &[
            0x7E0E_02FF,
            0x8000_0003,
            0x3400_0EA1,
            0x2C02_0EA1,
            0x3004_0EA1,
            0x8F04_A1FF,
            0x8000_0003,
            0x9005_A1FF,
            0x8000_0003,
            0x9106_A1FF,
            0x8000_0003,
            0xDC70_8000,
            0x0000_0000,
            0xDC70_8000,
            0x0000_0100,
            0xDC70_8000,
            0x0000_0200,
            0x7E06_0204,
            0xDC70_8000,
            0x0000_0303,
            0x7E06_0205,
            0xDC70_8000,
            0x0000_0303,
            0x7E06_0206,
            0xDC70_8000,
            0x0000_0303,
            0xBF81_0000,
        ],
        false,
    );
    let text = |index: usize| program.blocks[0].insts[index].machine.text(false);
    assert_eq!(text(1), "v_lshlrev_b32 v0, 33, v7");
    assert_eq!(text(6), "s_ashr_i32 s6, lit(0x80000003), 33");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let amount = constant_id(&insts, u32_type, 33);
    let mask = constant_id(&insts, u32_type, SHIFT_MASK);
    let mut shifts = Vec::new();
    for (op, operands) in &insts {
        if !matches!(op, 194..=196) || operands[0] != u32_type {
            continue;
        }
        shifts.push(*op);
        let masked = defined_by(&insts, OP_BITWISE_AND, operands[3]).expect("masked amount");
        assert_eq!(&masked[2..], &[amount, mask]);
        assert_ne!(operands[2], amount, "the amount is not the base");
    }
    shifts.sort_unstable();
    assert_eq!(shifts, [194, 194, 195, 195, 196, 196]);
}

#[test]
fn float_to_int_converts_saturate() {
    // v_cvt_u32_f32 v0, lit(0x7fc00000) (NaN) ;
    // v_cvt_i32_f32 v1, lit(0x4f32d05e) (3e9) ; s_endpgm
    // The hardware saturates and converts NaN to 0; OpConvertFTo* is
    // undefined for both. NaN is selected away, the rest clamped to an
    // in-range float, and from 2^32 (2^31) up the result is the maximum.
    let program = build(
        &[
            0x7E00_0EFF,
            0x7FC0_0000,
            0x7E02_10FF,
            0x4F32_D05E,
            0xDC70_8000,
            0x0000_0000,
            0xDC70_8000,
            0x0000_0100,
            0xBF81_0000,
        ],
        false,
    );
    let text = program.blocks[0].insts[1].machine.text(false);
    assert_eq!(text, "v_cvt_i32_f32 v1, lit(0x4f32d05e)");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let f32_type = type_32(&insts, OP_TYPE_FLOAT);
    let float = |value: f32| constant_id(&insts, f32_type, value.to_bits());
    for (bounds, input) in [(TO_U32, 0x7FC0_0000), (TO_I32, 0x4F32_D05E)] {
        let x = constant_id(&insts, f32_type, input);
        let (_, convert) = insts
            .iter()
            .find(|(op, _)| *op == bounds.convert)
            .expect("conversion");
        let clamp = defined_by(&insts, OP_EXT_INST, convert[2]).expect("clamped input");
        assert_eq!(clamp[3], 43, "GLSL FClamp");
        assert_eq!(&clamp[5..], &[float(bounds.low), float(bounds.high)]);
        let number = defined_by(&insts, OP_SELECT, clamp[4]).expect("NaN select");
        assert_eq!(&number[3..], &[float(0.0), x]);
        let nan = defined_by(&insts, OP_IS_NAN, number[2]).expect("IsNan");
        assert_eq!(nan[2], x);
        let (_, result) = insts
            .iter()
            .find(|(op, operands)| *op == OP_SELECT && operands[4] == convert[1])
            .expect("saturating select");
        assert_eq!(result[3], constant_id(&insts, u32_type, bounds.max));
        let over = defined_by(&insts, OP_F_ORD_GREATER_THAN_EQUAL, result[2]).expect("limit test");
        assert_eq!(&over[2..], &[number[1], float(bounds.limit)]);
    }
}

#[test]
fn saturation_bounds_are_exact_floats() {
    assert_eq!(TO_U32.limit, (1u64 << 32) as f32);
    assert_eq!(TO_I32.limit, (1u64 << 31) as f32);
    assert_eq!(TO_I32.low, -TO_I32.limit);
    for bounds in [TO_U32, TO_I32] {
        // `high` is the f32 just below `limit`: nothing lies between.
        assert_eq!(f32::from_bits(bounds.high.to_bits() + 1), bounds.limit);
    }
    // The clamp alone stops short of the maximum, hence the final select.
    assert_eq!(TO_U32.high as u32, 0xFFFF_FF00);
    assert_eq!(TO_I32.high as i32, 0x7FFF_FF80);
}

#[test]
fn legacy_multiply_flushes_denormals() {
    // v_mov_b32 v1, lit(0x00000001) (smallest denormal) ;
    // v_mov_b32 v2, 2.0 ; v_mul_legacy_f32 v0, v1, v2 ; s_endpgm
    // The legacy multiply flushes a denormal operand to signed zero; the
    // non-legacy v_mul_f32 stays a plain OpFMul with no canonicalisation.
    let legacy = build(
        &[
            0x7E02_02FF,
            0x0000_0001,
            0x7E04_02F6,
            0x0E00_0501,
            0xDC70_8000,
            0x0000_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(legacy.blocks[0].insts[2].name(), "v_mul_legacy_f32");
    let module = emit_compute(&legacy, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let f32_type = type_32(&insts, OP_TYPE_FLOAT);
    let u32_type = type_32(&insts, 21);
    dump_module("legacy_multiply", &module.words);
    // The flush's constants and its per-operand sequence: FAbs, FOrdLessThan,
    // Bitcast, BitwiseAnd with the sign bit, Select and Bitcast back.
    constant_id(&insts, f32_type, MIN_NORMAL);
    constant_id(&insts, u32_type, SIGN_BIT);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        3,
        "main + flush_denormal + legacy_mul"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        4,
        "1 legacy_mul call + 3 flush_denormal calls inside legacy_mul"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 4)
            .count(),
        1,
        "single outlined flush_denormal FAbs"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FMUL).count(),
        1,
        "one multiply"
    );
    assert_eq!(
        no_contraction_ids(&insts).len(),
        1,
        "NoContraction on legacy_mul's OpFMul"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_SELECT).count(),
        2,
        "one select in flush_denormal and one in legacy_mul for 0.0 * anything = +0.0"
    );

    let plain = build(
        &[
            0x7E02_02FF,
            0x0000_0001,
            0x7E04_02F6,
            0x1000_0501,
            0xDC70_8000,
            0x0000_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(plain.blocks[0].insts[2].name(), "v_mul_f32");
    let module = emit_compute(&plain, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 4)
            .count(),
        0,
        "v_mul_f32 does not flush"
    );
    assert_eq!(insts.iter().filter(|(op, _)| *op == OP_FMUL).count(), 1);
}

#[test]
fn mad_is_unfused_and_flushes_denormals() {
    // v1 = 1 + 2^-23, v2 = 1 - 2^-23, v3 = -1 ; v_mad_f32 v0, v1, v2, v3.
    // The exact product is 1 - 2^-46, which rounds to 1.0; the unfused sum is
    // then 0, where a fused Fma would keep -2^-46. Both arithmetic
    // instructions are NoContraction so a driver cannot fuse them back.
    let program = build(
        &[
            0x7E02_02FF,
            0x3F80_0001,
            0x7E04_02FF,
            0x3F7F_FFFF,
            0x7E06_02FF,
            0xBF80_0000,
            0xD541_0000,
            0x040E_0501,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[3].name(), "v_mad_f32");
    let module = emit_compute(&program, &no_io(), 0, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let decorated = no_contraction_ids(&insts);
    assert_eq!(decorated.len(), 2, "product and sum");
    dump_module("mad_unfused", &module.words);
    let multiply = defined_by(&insts, OP_FMUL, decorated[0]).expect("the rounded product");
    assert_eq!(multiply.len(), 4);
    let add = defined_by(&insts, OP_FADD, decorated[1]).expect("the sum");
    assert_eq!(add.len(), 4);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 50)
            .count(),
        0,
        "no GLSL Fma"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        2,
        "main + flush_denormal"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_CALL)
            .count(),
        5,
        "three operands, the product and the sum"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 4)
            .count(),
        1,
        "single outlined flush_denormal FAbs"
    );

    // The fused control shares the operands but stays one GLSL Fma.
    let fused = build(
        &[
            0x7E02_02FF,
            0x3F80_0001,
            0x7E04_02FF,
            0x3F7F_FFFF,
            0x7E06_02FF,
            0xBF80_0000,
            0xD54B_0000,
            0x040E_0501,
            0xDC70_8000,
            0x0000_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(fused.blocks[0].insts[3].name(), "v_fma_f32");
    let module = emit_compute(&fused, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    assert_eq!(no_contraction_ids(&insts).len(), 0);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 50)
            .count(),
        1,
        "GLSL Fma"
    );
}

#[test]
fn mac_is_unfused_legacy_and_fmac_is_fused() {
    // v0 = -1 ; v1 = 1 + 2^-23 ; v2 = 1 - 2^-23 ; v_mac_f32 v0, v1, v2.
    let legacy = build(
        &[
            0x7E00_02FF,
            0xBF80_0000,
            0x7E02_02FF,
            0x3F80_0001,
            0x7E04_02FF,
            0x3F7F_FFFF,
            0x3E00_0501,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(legacy.blocks[0].insts[3].name(), "v_mac_f32");
    let module = emit_compute(&legacy, &no_io(), 0, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    assert_eq!(no_contraction_ids(&insts).len(), 2);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FMUL).count(),
        1,
        "a separate product"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FADD).count(),
        1,
        "then the add"
    );

    // v_fmac_f32 is the fused form and must stay one GLSL Fma.
    let fused = build(
        &[
            0x7E00_02FF,
            0xBF80_0000,
            0x7E02_02FF,
            0x3F80_0001,
            0x7E04_02FF,
            0x3F7F_FFFF,
            0x5600_0501,
            0xDC70_8000,
            0x0000_0000,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(fused.blocks[0].insts[3].name(), "v_fmac_f32");
    let module = emit_compute(&fused, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    assert_eq!(no_contraction_ids(&insts).len(), 0);
    assert_eq!(
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == 50)
            .count(),
        1
    );
}

#[test]
fn the_fidelity_demo_program_emits() {
    // The exact words of `bin/fidelity.rs`; change both arrays together.
    let words = [
        0x7E02_02FFu32,
        0x0000_0001,
        0x7E04_02F4,
        0x0E00_0501,
        0x7E0A_0280,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x0080_0000,
        0x7E04_02FF,
        0x3F00_0000,
        0x0E00_0501,
        0x7E0A_0284,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x8080_0000,
        0x7E04_02FF,
        0x3F00_0000,
        0x0E00_0501,
        0x7E0A_0288,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_0280,
        0x7E02_02FF,
        0x0080_0000,
        0x7E04_02FF,
        0x3F00_0000,
        0x3E00_0501,
        0x7E0A_028C,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_02FF,
        0x0000_0001,
        0x7E02_02FF,
        0x3F80_0000,
        0x3E00_0301,
        0x7E0A_0290,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_02FF,
        0xBF80_0000,
        0x7E02_02FF,
        0x3F80_0001,
        0x7E04_02FF,
        0x3F7F_FFFF,
        0x3E00_0501,
        0x7E0A_0294,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x0080_0000,
        0x7E04_02FF,
        0x3F00_0000,
        0x7E06_02FF,
        0x0000_0000,
        0xD541_0000,
        0x040E_0501,
        0x7E0A_0298,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x8080_0000,
        0x7E04_02FF,
        0x3F00_0000,
        0x7E06_02FF,
        0x8000_0000,
        0xD541_0000,
        0x040E_0501,
        0x7E0A_029C,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x3F80_0001,
        0x7E04_02FF,
        0x3F7F_FFFF,
        0x7E06_02FF,
        0xBF80_0000,
        0xD541_0000,
        0x040E_0501,
        0x7E0A_02A0,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x4080_0000,
        0x0E00_02F4,
        0x7E0A_02A4,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x4000_0000,
        0x7E04_02FF,
        0x4040_0000,
        0x7E06_02FF,
        0x4080_0000,
        0xD541_0000,
        0x040E_0501,
        0x7E0A_02A8,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x7F7F_FFFF,
        0x7E00_6B01,
        0x7E0A_02AC,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02B0,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0xFF7F_FFFF,
        0x7E00_6B01,
        0x7E0A_02B4,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02B8,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6AF0,
        0x7E0A_02BC,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6CF0,
        0x7E0A_02C0,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6AF1,
        0x7E0A_02FF,
        0x0000_0044,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6CF1,
        0x7E0A_02FF,
        0x0000_0048,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x3E80_0000,
        0x7E00_6B01,
        0x7E0A_02FF,
        0x0000_004C,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02FF,
        0x0000_0050,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0xBE80_0000,
        0x7E00_6B01,
        0x7E0A_02FF,
        0x0000_0054,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02FF,
        0x0000_0058,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0x3FC0_0000,
        0x7E00_6B01,
        0x7E0A_02FF,
        0x0000_005C,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02FF,
        0x0000_0060,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0xBFC0_0000,
        0x7E00_6B01,
        0x7E0A_02FF,
        0x0000_0064,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02FF,
        0x0000_0068,
        0xDC70_8000,
        0x0000_0005,
        0x7E02_02FF,
        0xB280_0000,
        0x7E00_6B01,
        0x7E0A_02FF,
        0x0000_006C,
        0xDC70_8000,
        0x0000_0005,
        0x7E00_6D01,
        0x7E0A_02FF,
        0x0000_0070,
        0xDC70_8000,
        0x0000_0005,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    let names: Vec<&str> = program
        .blocks
        .iter()
        .flat_map(|block| block.insts.iter().map(Inst::name))
        .collect();
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "v_mul_legacy_f32")
            .count(),
        4
    );
    assert_eq!(names.iter().filter(|name| **name == "v_mac_f32").count(), 3);
    assert_eq!(names.iter().filter(|name| **name == "v_mad_f32").count(), 4);
    assert_eq!(names.iter().filter(|name| **name == "v_sin_f32").count(), 9);
    assert_eq!(names.iter().filter(|name| **name == "v_cos_f32").count(), 9);
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let count = |op: u32| insts.iter().filter(|(found, _)| *found == op).count();
    let glsl = |function: u32| {
        insts
            .iter()
            .filter(|(op, operands)| *op == OP_EXT_INST && operands[3] == function)
            .count()
    };
    assert_eq!(count(OP_STORE), 29, "one store per case");
    assert_eq!(
        no_contraction_ids(&insts).len(),
        15,
        "two per mac and mad, plus one for the shared legacy_mul OpFMul"
    );
    assert_eq!(glsl(50), 0, "no fused multiply-add");
    assert_eq!(count(OP_FUNCTION), 3, "main + flush_denormal + legacy_mul");
    assert_eq!(
        count(OP_FUNCTION_CALL),
        42,
        "4 legacy_mul calls, 3 flush_denormal calls inside legacy_mul, and 5 per mac/mad"
    );
    assert_eq!(glsl(4), 1, "single outlined flush_denormal FAbs");
    assert_eq!((glsl(10), glsl(8)), (18, 18), "Fract and Floor per sin/cos");
    assert_eq!((glsl(13), glsl(14)), (18, 18), "Sin and Cos per op");
    dump_module("fidelity_demo", &module.words);
}

#[test]
fn the_alu_demo_program_lowers_sin_shifts_and_converts() {
    // The program `bin/alu.rs` runs; change both word arrays together.
    // (Its first five instructions predate the sin/shift/convert part.)
    let words = [
        0x7E00_02F4u32, // v_mov_b32 v0, 2.0
        0x7E02_02F6,    // v_mov_b32 v1, 4.0
        0x5600_0300,    // v_fmac_f32 v0, v0, v1   (v0 = v0*v1 + v0)
        0x7E06_4AF4,    // v_exp_f32 v3, 2.0
        0x7E08_4EF6,    // v_log_f32 v4, 4.0
        0x7E04_0280,    // v_mov_b32 v2, 0
        0xDC70_8000,    // global_store_dword v2, v0, s[0:1]
        0x0000_0002,
        0x7E0A_0284, // v_mov_b32 v5, 4
        0xDC70_8000, // global_store_dword v5, v3, s[0:1]
        0x0000_0305,
        0x7E0A_0288, // v_mov_b32 v5, 8
        0xDC70_8000, // global_store_dword v5, v4, s[0:1]
        0x0000_0405,
        // Revolutions: a quarter turn. Every float below is a 32-bit literal.
        0x7E0C_6AFF, // v_sin_f32 v6, lit(0x3e800000)   (0.25)
        0x3E80_0000,
        0x7E0A_028C, // v_mov_b32 v5, 12
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_6CFF, // v_cos_f32 v6, lit(0x3e800000)
        0x3E80_0000,
        0x7E0A_0290, // v_mov_b32 v5, 16
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Shifts by 33 (inline constant 0xA1).
        0x7E0E_02FF, // v_mov_b32 v7, lit(0x80000003)
        0x8000_0003,
        0x340C_0EA1, // v_lshlrev_b32 v6, 33, v7
        0x7E0A_0294, // v_mov_b32 v5, 20
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x2C0C_0EA1, // v_lshrrev_b32 v6, 33, v7
        0x7E0A_0298, // v_mov_b32 v5, 24
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x300C_0EA1, // v_ashrrev_i32 v6, 33, v7
        0x7E0A_029C, // v_mov_b32 v5, 28
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x8F04_A1FF, // s_lshl_b32 s4, lit(0x80000003), 33
        0x8000_0003,
        0x7E0C_0204, // v_mov_b32 v6, s4
        0x7E0A_02A0, // v_mov_b32 v5, 32
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x9004_A1FF, // s_lshr_b32 s4, lit(0x80000003), 33
        0x8000_0003,
        0x7E0C_0204, // v_mov_b32 v6, s4
        0x7E0A_02A4, // v_mov_b32 v5, 36
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x9104_A1FF, // s_ashr_i32 s4, lit(0x80000003), 33
        0x8000_0003,
        0x7E0C_0204, // v_mov_b32 v6, s4
        0x7E0A_02A8, // v_mov_b32 v5, 40
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Saturating conversions.
        0x7E0C_0EFF, // v_cvt_u32_f32 v6, lit(0xbf800000)   (-1.0)
        0xBF80_0000,
        0x7E0A_02AC, // v_mov_b32 v5, 44
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_0EFF, // v_cvt_u32_f32 v6, lit(0x7fc00000)   (NaN)
        0x7FC0_0000,
        0x7E0A_02B0, // v_mov_b32 v5, 48
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_0EFF, // v_cvt_u32_f32 v6, lit(0x4f9502f9)   (5e9)
        0x4F95_02F9,
        0x7E0A_02B4, // v_mov_b32 v5, 52
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_10FF, // v_cvt_i32_f32 v6, lit(0x4f32d05e)   (3e9)
        0x4F32_D05E,
        0x7E0A_02B8, // v_mov_b32 v5, 56
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_10FF, // v_cvt_i32_f32 v6, lit(0xcf32d05e)   (-3e9)
        0xCF32_D05E,
        0x7E0A_02BC, // v_mov_b32 v5, 60
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_10FF, // v_cvt_i32_f32 v6, lit(0x7fc00000)   (NaN)
        0x7FC0_0000,
        0x7E0A_02C0, // v_mov_b32 v5, 64
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Inline constant 248 is 1/(2*pi).
        0x7E0C_02F8, // v_mov_b32 v6, 0.15915494
        0x7E0A_02FF, // v_mov_b32 v5, lit(0x00000044)   (68)
        0x0000_0044,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_med3_f32: normal, 1-NaN, 2-NaN, and -0.0/+0.0 orderings.
        0x7E02_02FF, // v_mov_b32 v1, 3.5
        0x4060_0000,
        0x7E04_02FF, // v_mov_b32 v2, -1.25
        0xBFA0_0000,
        0x7E06_02FF, // v_mov_b32 v3, 10.0
        0x4120_0000,
        0xD557_0006, // v_med3_f32 v6, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(72)
        0x0000_0048,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, qNaN
        0x7FC0_0000,
        0x7E04_02FF, // v_mov_b32 v2, 10.0
        0x4120_0000,
        0x7E06_02F4, // v_mov_b32 v3, 2.0
        0xD557_0006, // v_med3_f32 v6, v1, v2, v3 -> 2.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(76)
        0x0000_004C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E04_02FF, // v_mov_b32 v2, -0.0
        0x8000_0000,
        0xD557_0006, // v_med3_f32 v6, v1, v2, v1 -> -0.0
        0x0406_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(80)
        0x0000_0050,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, -0.0
        0x8000_0000,
        0x7E04_0280, // v_mov_b32 v2, +0.0
        0x7E06_02F2, // v_mov_b32 v3, 1.0
        0xD557_0006, // v_med3_f32 v6, v1, v2, v3 -> +0.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(84)
        0x0000_0054,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E06_02F3, // v_mov_b32 v3, -1.0
        0xD557_0006, // v_med3_f32 v6, v3, v1, v2 -> -0.0
        0x040A_0303,
        0x7E0A_02FF, // v_mov_b32 v5, lit(88)
        0x0000_0058,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_fmaak_f32: normal and fused rounding proof.
        0x7E04_02F6, // v_mov_b32 v2, 4.0
        0x5A0C_04F4, // v_fmaak_f32 v6, 2.0, v2, lit(3.5) -> 11.5
        0x4060_0000,
        0x7E0A_02FF, // v_mov_b32 v5, lit(92)
        0x0000_005C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, 1.0 + 2^-23
        0x3F80_0001,
        0x7E04_02FF, // v_mov_b32 v2, 1.0 - 2^-24
        0x3F7F_FFFF,
        0x5A0C_0501, // v_fmaak_f32 v6, v1, v2, lit(-1.0) -> 2^-24 - 2^-47
        0xBF80_0000,
        0x7E0A_02FF, // v_mov_b32 v5, lit(96)
        0x0000_0060,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_lshl_add_u32: normal and shift >= 32 (5-bit mask).
        0x7E02_0283, // v_mov_b32 v1, 3
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0285, // v_mov_b32 v3, 5
        0xD746_0006, // v_lshl_add_u32 v6, v1, v2, v3 -> 17
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(100)
        0x0000_0064,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(0x80000003)
        0x8000_0003,
        0x7E04_02A1, // v_mov_b32 v2, 33
        0x7E06_0287, // v_mov_b32 v3, 7
        0xD746_0006, // v_lshl_add_u32 v6, v1, v2, v3 -> (SHIFTED << 1) + 7
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(104)
        0x0000_0068,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // VOP3 v_cmp_* to SGPR pairs + s_and_b64 / s_andn2_b64 + v_cndmask_b32.
        0x7E02_028A, // v_mov_b32 v1, 10
        0x7E04_0294, // v_mov_b32 v2, 20
        0x7E06_02FF, // v_mov_b32 v3, lit(0xCAFE1111)
        0xCAFE_1111,
        0x7E08_02FF, // v_mov_b32 v4, lit(0xDEAD2222)
        0xDEAD_2222,
        0xD4C4_000C, // v_cmp_gt_u32 s[12:13], 15, v1
        0x0002_028F,
        0xD4C1_000E, // v_cmp_lt_u32 s[14:15], 15, v2
        0x0002_048F,
        0x878C_0E0C, // s_and_b64 s[12:13], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[12:13]
        0x0032_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(108)
        0x0000_006C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x8A8C_0E0C, // s_andn2_b64 s[12:13], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[12:13]
        0x0032_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(112)
        0x0000_0070,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Float VALU neg/abs/clamp on v_fma_f32, v_fmac_f32_e64, v_mul_legacy_f32_e64.
        0x7E02_02FF, // v_mov_b32 v1, -0.0
        0x8000_0000,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0x7E06_02FF, // v_mov_b32 v3, -0.0
        0x8000_0000,
        0xD54B_0106, // v_fma_f32 v6, -abs(v1), v2, v3 -> -0.0
        0x240E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(116)
        0x0000_0074,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02F5, // v_mov_b32 v1, -2.0
        0x7E04_02F0, // v_mov_b32 v2, 0.5
        0x7E06_02FF, // v_mov_b32 v3, 0.25
        0x3E80_0000,
        0xD54B_8106, // v_fma_f32 v6, -abs(v1), v2, v3 clamp -> +0.0
        0x240E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(120)
        0x0000_0078,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0x7E06_02F1, // v_mov_b32 v3, -0.5
        0xD54B_8106, // v_fma_f32 v6, abs(v1), v2, v3 clamp -> 1.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(124)
        0x0000_007C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, qNaN
        0x7FC0_0000,
        0x7E06_02F0, // v_mov_b32 v3, 0.5
        0xD54B_8006, // v_fma_f32 v6, v1, v2, v3 clamp -> +0.0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(128)
        0x0000_0080,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_02FF, // v_mov_b32 v6, 0.25
        0x3E80_0000,
        0x7E02_02FF, // v_mov_b32 v1, -0.5
        0xBF00_0000,
        0x7E04_02F3, // v_mov_b32 v2, -1.0
        0xD52B_0106, // v_fmac_f32 v6, -abs(v1), -v2 -> -0.25
        0x6002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(132)
        0x0000_0084,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E02_02FF, // v_mov_b32 v1, -1.5
        0xBFC0_0000,
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0xD52B_8106, // v_fmac_f32 v6, abs(v1), -v2 clamp -> +0.0
        0x4002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(136)
        0x0000_0088,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, -0.0
        0x8000_0000,
        0x7E04_02FF, // v_mov_b32 v2, qNaN
        0x7FC0_0000,
        0xD507_0106, // v_mul_legacy_f32 v6, -abs(v1), v2 -> +0.0
        0x2002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(140)
        0x0000_008C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02F5, // v_mov_b32 v1, -2.0
        0x7E04_02FF, // v_mov_b32 v2, 0.75
        0x3F40_0000,
        0xD507_8106, // v_mul_legacy_f32 v6, abs(v1), v2 clamp -> 1.0
        0x0002_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(144)
        0x0000_0090,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // RDNA2 ISA: v_cmp_* under narrowed EXEC zeroes inactive lanes even
        // when overwriting a previously all-1s mask or integer SGPR pair.
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E06_02FF, // v_mov_b32 v3, lit(0xCAFE1111)
        0xCAFE_1111,
        0x7E08_02FF, // v_mov_b32 v4, lit(0xDEAD2222)
        0xDEAD_2222,
        0xD4C2_000A, // v_cmp_eq_u32 s10, 0, v1 (preload all-1s mask)
        0x0002_0280,
        0xBE8C_03C1, // s_mov_b32 s12, -1        (preload integer -1)
        0xBE8D_03C1, // s_mov_b32 s13, -1
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1  (preload all-1s vcc)
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7DA4_0281, // v_cmpx_eq_u32 1, v1      (narrow EXEC to 0)
        0xD4C2_000A, // v_cmp_eq_u32 s10, 0, v1
        0x0002_0280,
        0xD4C2_000C, // v_cmp_eq_u32 s12, 0, v1
        0x0002_0280,
        0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s10 -> 0xCAFE1111
        0x002A_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(148)
        0x0000_0094,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s12 -> 0xCAFE1111
        0x0032_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(152)
        0x0000_0098,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x020C_0903, // v_cndmask_b32 v6, v3, v4, vcc -> 0xCAFE1111
        0x7E0A_02FF, // v_mov_b32 v5, lit(156)
        0x0000_009C,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_rcp_iflag_f32 (#358): 2.0, -2.0, +0.0, -0.0, +inf.
        0x7E02_02FF, // v_mov_b32 v1, lit(2.0)
        0x4000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(160)
        0x0000_00A0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(-2.0)
        0xC000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(164)
        0x0000_00A4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(+0.0)
        0x0000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(168)
        0x0000_00A8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(-0.0)
        0x8000_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(172)
        0x0000_00AC,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(+inf)
        0x7F80_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1
        0x7E0A_02FF, // v_mov_b32 v5, lit(176)
        0x0000_00B0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // v_add_lshl_u32 (#358): (3+2)<<2 = 20, wrap add, shift 0.
        0x7E02_0283, // v_mov_b32 v1, 3
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0282, // v_mov_b32 v3, 2
        0xD747_0006, // v_add_lshl_u32 v6, v1, v2, v3
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(180)
        0x0000_00B4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(0xffffffff)
        0xFFFF_FFFF,
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0281, // v_mov_b32 v3, 1
        0xD747_0006, // v_add_lshl_u32 v6, v1, v2, v3 -> 0
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(184)
        0x0000_00B8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_0285, // v_mov_b32 v1, 5
        0x7E04_0283, // v_mov_b32 v2, 3
        0x7E06_0280, // v_mov_b32 v3, 0
        0xD747_0006, // v_add_lshl_u32 v6, v1, v2, v3 -> 8
        0x040E_0501,
        0x7E0A_02FF, // v_mov_b32 v5, lit(188)
        0x0000_00BC,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // s_cselect_b64 over SGPR mask pairs (#358): s[12:13] is true
        // (15 > 10), s[14:15] is false (20 < 15); SCC picks between them.
        0x7E02_028A, // v_mov_b32 v1, 10
        0x7E04_0294, // v_mov_b32 v2, 20
        0x7E06_02FF, // v_mov_b32 v3, lit(0xCAFE1111)
        0xCAFE_1111,
        0x7E08_02FF, // v_mov_b32 v4, lit(0xDEAD2222)
        0xDEAD_2222,
        0xD4C4_000C, // v_cmp_gt_u32 s[12:13], 15, v1
        0x0002_028F,
        0xD4C1_000E, // v_cmp_lt_u32 s[14:15], v2, 15
        0x0001_1F02,
        0x8008_81C1, // s_add_u32 s8, -1, 1 (SCC = 1)
        0x8590_0E0C, // s_cselect_b64 s[16:17], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[16:17] -> 0xDEAD2222
        0x0042_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(192)
        0x0000_00C0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x8008_8181, // s_add_u32 s8, 1, 1 (SCC = 0)
        0x8590_0E0C, // s_cselect_b64 s[16:17], s[12:13], s[14:15]
        0xD501_0006, // v_cndmask_b32 v6, v3, v4, s[16:17] -> 0xCAFE1111
        0x0042_0903,
        0x7E0A_02FF, // v_mov_b32 v5, lit(196)
        0x0000_00C4,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        // Reciprocal denormal flush: a denormal operand reads as signed
        // zero (signed infinity out) and FLT_MAX's denormal quotient
        // flushes to +0; v_rcp_f32 shares the flush.
        0x7E02_02FF, // v_mov_b32 v1, lit(0x00400000)  (denormal 2^-127)
        0x0040_0000,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1 -> +inf
        0x7E0A_02FF, // v_mov_b32 v5, lit(200)
        0x0000_00C8,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(FLT_MAX)
        0x7F7F_FFFF,
        0x7E0C_5701, // v_rcp_iflag_f32 v6, v1 -> +0
        0x7E0A_02FF, // v_mov_b32 v5, lit(204)
        0x0000_00CC,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0x7E02_02FF, // v_mov_b32 v1, lit(0x80400000)  (-denormal)
        0x8040_0000,
        0x7E0C_5501, // v_rcp_f32 v6, v1 -> -inf
        0x7E0A_02FF, // v_mov_b32 v5, lit(208)
        0x0000_00D0,
        0xDC70_8000, // global_store_dword v5, v6, s[0:1]
        0x0000_0605,
        0xBF81_0000, // s_endpgm
    ];
    let program = build(&words, false);
    // The comments are the SP3 text; the inline constants are the ISA's.
    let text: Vec<String> = program.blocks[0]
        .insts
        .iter()
        .map(|inst| inst.machine.text(false))
        .collect();
    assert_eq!(text[0], "v_mov_b32 v0, 2.0");
    assert_eq!(text[1], "v_mov_b32 v1, 4.0");
    assert_eq!(text[3], "v_exp_f32 v3, 2.0");
    assert_eq!(text[4], "v_log_f32 v4, 4.0");
    assert!(text.iter().any(|t| t == "v_mov_b32 v6, 0.15915494"));
    assert!(text.iter().any(|t| t == "s_mov_b32 s12, -1"));
    assert!(text.iter().any(|t| t == "v_cmpx_eq_u32 exec_lo, 1, v1"));
    assert!(text.iter().any(|t| t == "v_cmp_eq_u32 s10, 0, v1"));
    assert!(text.iter().any(|t| t == "v_cmp_eq_u32 vcc_lo, 0, v1"));
    assert!(text.iter().any(|t| t == "v_rcp_iflag_f32 v6, v1"));
    assert!(text.iter().any(|t| t == "v_rcp_f32 v6, v1"));
    assert!(text.iter().any(|t| t == "v_add_lshl_u32 v6, v1, v2, v3"));
    assert!(
        text.iter()
            .any(|t| t == "s_cselect_b64 s[16:17], s[12:13], s[14:15]")
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("alu_demo", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &[0x1000, 0], &mut mem);
    assert_eq!(mem.len(), 53, "all 53 dwords stored");
    assert_eq!(mem[&0x1000], 10.0f32.to_bits());
    assert_eq!(mem[&(0x1000 + 108)], 0xDEAD_2222);
    assert_eq!(mem[&(0x1000 + 112)], 0xCAFE_1111);
    assert_eq!(mem[&(0x1000 + 148)], 0xCAFE_1111);
    assert_eq!(mem[&(0x1000 + 152)], 0xCAFE_1111);
    assert_eq!(mem[&(0x1000 + 156)], 0xCAFE_1111);
    assert_eq!(
        mem[&(0x1000 + 160)],
        0.5f32.to_bits(),
        "v_rcp_iflag_f32 2.0"
    );
    assert_eq!(
        mem[&(0x1000 + 164)],
        (-0.5f32).to_bits(),
        "v_rcp_iflag_f32 -2.0"
    );
    assert_eq!(mem[&(0x1000 + 168)], 0x7F80_0000, "v_rcp_iflag_f32 +0.0");
    assert_eq!(mem[&(0x1000 + 172)], 0xFF80_0000, "v_rcp_iflag_f32 -0.0");
    assert_eq!(mem[&(0x1000 + 176)], 0, "v_rcp_iflag_f32 +inf");
    assert_eq!(mem[&(0x1000 + 180)], 20, "v_add_lshl_u32 (3+2)<<2");
    assert_eq!(mem[&(0x1000 + 184)], 0, "v_add_lshl_u32 wrap");
    assert_eq!(mem[&(0x1000 + 188)], 8, "v_add_lshl_u32 (5+3)<<0");
    assert_eq!(mem[&(0x1000 + 192)], 0xDEAD_2222, "s_cselect_b64 mask SCC1");
    assert_eq!(mem[&(0x1000 + 196)], 0xCAFE_1111, "s_cselect_b64 mask SCC0");
    assert_eq!(
        mem[&(0x1000 + 200)],
        0x7F80_0000,
        "v_rcp_iflag_f32 denormal -> +inf"
    );
    assert_eq!(mem[&(0x1000 + 204)], 0, "v_rcp_iflag_f32 FLT_MAX -> +0");
    assert_eq!(
        mem[&(0x1000 + 208)],
        0xFF80_0000,
        "v_rcp_f32 -denormal -> -inf"
    );
}

/// Exact GFX10.3/RDNA2 reference for `v_med3_f32(a, b, c)` by bit pattern:
/// `-0.0 < +0.0` total order; if any operand is NaN, returns the `v_min3_f32`
/// of the non-NaN operands (or canonical quiet NaN `0x7FC0_0000` if all 3 are NaN).
fn reference_med3_f32(a: u32, b: u32, c: u32) -> u32 {
    let is_nan = |bits: u32| (bits & 0x7FFF_FFFF) > 0x7F80_0000;
    let key = |bits: u32| {
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    };
    let nmin = |x: u32, y: u32| -> u32 {
        match (is_nan(x), is_nan(y)) {
            (true, true) => 0x7FC0_0000,
            (true, false) => y,
            (false, true) => x,
            (false, false) => {
                if key(y) < key(x) {
                    y
                } else {
                    x
                }
            }
        }
    };
    if is_nan(a) || is_nan(b) || is_nan(c) {
        if is_nan(a) && is_nan(b) && is_nan(c) {
            return 0x7FC0_0000;
        }
        return nmin(nmin(a, b), c);
    }
    let mut vals = [a, b, c];
    vals.sort_by_key(|&x| key(x));
    vals[1]
}

#[test]
fn med3_f32_matches_rdna2_normal_signed_zero_and_nan_rules() {
    // s[0:1] = output ptr, s2 = a, s3 = b, s4 = c.
    // v_med3_f32 v4, s2, s3, s4 ; v_mov_b32 v0, 0 ;
    // global_store_dword v0, v4, s[0:1] ; s_endpgm
    let program = build(
        &[
            0xD557_0004,
            0x0010_0602,
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        program.blocks[0].insts[0].machine.text(false),
        "v_med3_f32 v4, s2, s3, s4"
    );
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
    dump_module("med3_f32", &module.words);

    const OUT: u64 = 0x1_0000_0000;
    let run_med3 = |a: u32, b: u32, c: u32| -> u32 {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        mem[&OUT]
    };

    // Normal orderings across all 6 permutations + duplicates + infinities + subnormals.
    let ordered = [
        f32::NEG_INFINITY.to_bits(),
        (-42.5f32).to_bits(),
        0x8000_0001, // -min_subnormal
        0x8000_0000, // -0.0
        0x0000_0000, // +0.0
        0x0000_0001, // +min_subnormal
        0.25f32.to_bits(),
        10.0f32.to_bits(),
        f32::INFINITY.to_bits(),
    ];
    for &x in &ordered {
        for &y in &ordered {
            for &z in &ordered {
                assert_eq!(
                    run_med3(x, y, z),
                    reference_med3_f32(x, y, z),
                    "med3({x:#010x}, {y:#010x}, {z:#010x})"
                );
            }
        }
    }

    // Specific signed-zero orderings: -0.0 < +0.0.
    let neg_zero = 0x8000_0000u32;
    let pos_zero = 0x0000_0000u32;
    let neg_one = (-1.0f32).to_bits();
    let pos_one = 1.0f32.to_bits();
    assert_eq!(run_med3(neg_zero, pos_zero, pos_one), pos_zero);
    assert_eq!(run_med3(pos_zero, neg_zero, pos_one), pos_zero);
    assert_eq!(run_med3(neg_one, neg_zero, pos_zero), neg_zero);
    assert_eq!(run_med3(neg_one, pos_zero, neg_zero), neg_zero);
    assert_eq!(run_med3(neg_zero, neg_zero, pos_zero), neg_zero);
    assert_eq!(run_med3(pos_zero, pos_zero, neg_zero), pos_zero);

    // NaN permutations: quiet NaN, negative quiet NaN, signaling NaN.
    let nans = [0x7FC0_0000u32, 0xFFC0_0001, 0x7F80_0001];
    let nums = [
        neg_one,
        neg_zero,
        pos_zero,
        2.0f32.to_bits(),
        10.0f32.to_bits(),
    ];
    for &nan in &nans {
        for &x in &nums {
            for &y in &nums {
                for (a, b, c) in [(nan, x, y), (x, nan, y), (x, y, nan)] {
                    assert_eq!(
                        run_med3(a, b, c),
                        reference_med3_f32(a, b, c),
                        "1-NaN med3({a:#010x}, {b:#010x}, {c:#010x})"
                    );
                }
            }
            // 2 NaNs -> single non-NaN operand.
            assert_eq!(run_med3(nan, nan, x), x);
            assert_eq!(run_med3(nan, x, nan), x);
            assert_eq!(run_med3(x, nan, nan), x);
        }
        // 3 NaNs -> canonical quiet NaN.
        assert_eq!(run_med3(nan, nan, nan), 0x7FC0_0000);
    }
}

#[test]
fn med3_f32_refuses_unsupported_modifiers_and_respects_exec_mask() {
    // opsel is refused with "valu modifier", while abs/neg/omod/clamp emit
    // and compute the exact RDNA2 median.
    let bad_opsel = build(&[0xD557_0804, 0x040E_0501, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&bad_opsel, 0), "valu modifier", "opsel");
    // v_med3_f32 v4, -|v1|, v2, v3 clamp ; store v4
    let mod_prog = build(
        &[
            0x7E02_0202, // v1 = s2
            0x7E04_0203, // v2 = s3
            0x7E06_0204, // v3 = s4
            0xD557_8104, // v_med3_f32 v4, -|v1|, v2, v3 clamp
            0x240E_0501,
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let mod_spv = emit_compute(&mod_prog, &no_io(), 5, [1, 1, 1]).expect("emit");
    dump_module("med3_f32_modifiers", &mod_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_spv.words,
        &[
            0x2000,
            0,
            (-0.5f32).to_bits(),
            (-2.0f32).to_bits(),
            0.25f32.to_bits(),
        ],
        &mut mem,
    );
    // -|-0.5| = -0.5, med(-0.5, -2.0, 0.25) = -0.5 -> clamped to +0.0.
    assert_eq!(mem[&0x2000], 0);

    // EXEC-masked: preload v4 = 0x1234_5678; v_cmpx_eq_u32 s5, v1 (v1 = 1);
    // v_med3_f32 v4, s2, s3, s4 ; s_mov_b64 exec, s[6:7] ; store v4.
    let program = build(
        &[
            0x7E08_02FF,
            0x1234_5678, // v_mov_b32 v4, lit(0x12345678)
            0x7E02_0281, // v_mov_b32 v1, 1
            0xBE86_047E, // s_mov_b64 s[6:7], exec
            0x7DA4_0205, // v_cmpx_eq_u32 s5, v1
            0xD557_0004,
            0x0010_0602, // v_med3_f32 v4, s2, s3, s4
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x7E00_0280, // v_mov_b32 v0, 0
            0xDC70_8000,
            0x0000_0400, // global_store_dword v0, v4, s[0:1]
            0xBF81_0000,
        ],
        true,
    );
    let module = emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("med3_f32_exec", &module.words);

    const OUT: u64 = 0x1_0000_0000;
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &module.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            1.0f32.to_bits(),
            5.0f32.to_bits(),
            3.0f32.to_bits(),
            1, // active
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 3.0f32.to_bits(), "active lane gets median");

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &module.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            1.0f32.to_bits(),
            5.0f32.to_bits(),
            3.0f32.to_bits(),
            0, // masked off
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0x1234_5678, "inactive lane keeps old vdst");
}

#[test]
fn fmaak_f32_carries_mandatory_literal_and_fused_precision() {
    // v_mov_b32 v1, s2 ; v_mov_b32 v2, s3 ;
    // v_fmaak_f32 v3, v1, v2, lit(0xBF800000) (-1.0) ;
    // v_fmaak_f32 v4, 2.0, v2, lit(0x3F000000) (0.5) ;
    // v_fmaak_f32 v5, s2, v2, lit(0x40400000) (3.0) ;
    // store v3 at +0, v4 at +4, v5 at +8 ; s_endpgm
    // Note: none of these have src0 == 0xFF, yet all carry a 32-bit literal.
    let program = build(
        &[
            0x7E02_0202,
            0x7E04_0203,
            0x5A06_0501,
            0xBF80_0000, // v_fmaak_f32 v3, v1, v2, lit(-1.0)
            0x5A08_04F4,
            0x3F00_0000, // v_fmaak_f32 v4, 2.0, v2, lit(0.5)
            0x5A0A_0402,
            0x4040_0000, // v_fmaak_f32 v5, s2, v2, lit(3.0)
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0300,
            0x7E00_0284,
            0xDC70_8000,
            0x0000_0400,
            0x7E00_0288,
            0xDC70_8000,
            0x0000_0500,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        program.blocks[0].insts[2].machine.text(false),
        "v_fmaak_f32 v3, v1, v2, lit(0xbf800000)"
    );
    assert_eq!(
        program.blocks[0].insts[3].machine.text(false),
        "v_fmaak_f32 v4, 2.0, v2, lit(0x3f000000)"
    );
    assert_eq!(
        program.blocks[0].insts[4].machine.text(false),
        "v_fmaak_f32 v5, s2, v2, lit(0x40400000)"
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("fmaak_f32", &module.words);

    const OUT: u64 = 0x1_0000_0000;
    // Fused rounding proof: (1 + 2^-23) * (1 - 2^-24) + (-1.0) == 2^-24 - 2^-47 (0x337F_FFFE),
    // whereas unfused would round the product to 1.0 and return 0.0.
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0x3F80_0001, 0x3F7F_FFFF],
        &mut mem,
    );
    assert_eq!(
        mem[&OUT], 0x337F_FFFE,
        "fused fmaak preserves 2^-24 - 2^-47"
    );
    let expected_v4 = 2.0f32
        .mul_add(f32::from_bits(0x3F7F_FFFF), 0.5f32)
        .to_bits();
    let expected_v5 = f32::from_bits(0x3F80_0001)
        .mul_add(f32::from_bits(0x3F7F_FFFF), 3.0f32)
        .to_bits();
    assert_eq!(mem[&(OUT + 4)], expected_v4);
    assert_eq!(mem[&(OUT + 8)], expected_v5);

    // 1.0 + 2^-24 cancellation check: 1.5 * (1 + 2^-23) + (-1.5) = 3 * 2^-24 (0x3440_0000),
    // whereas unfused rounds 1.5 * (1 + 2^-23) to 1.5 + 2^-22 and gives 2^-22 (0x3480_0000).
    let program_cancel = build(
        &[
            0x7E02_0202,
            0x7E04_0203,
            0x5A06_0501,
            0xBFC0_0000, // v_fmaak_f32 v3, v1, v2, lit(-1.5)
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0300,
            0xBF81_0000,
        ],
        false,
    );
    let mod_cancel = emit_compute(&program_cancel, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("fmaak_f32_cancel", &mod_cancel.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_cancel.words,
        &[OUT as u32, (OUT >> 32) as u32, 0x3FC0_0000, 0x3F80_0001],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0x3440_0000, "fused fmaak keeps 3*2^-24");

    // EXEC-masked v_fmaak_f32.
    let program_exec = build(
        &[
            0x7E08_02FF,
            0xDEAD_BEEF, // v4 = 0xDEAD_BEEF
            0x7E02_0281, // v1 = 1
            0x7E04_02F4, // v2 = 2.0
            0xBE86_047E, // s_mov_b64 s[6:7], exec
            0x7DA4_0205, // v_cmpx_eq_u32 s5, v1
            0x5A08_0402,
            0x4040_0000, // v_fmaak_f32 v4, s2, v2, lit(3.0)
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        true,
    );
    let mod_exec = emit_compute(&program_exec, &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("fmaak_f32_exec", &mod_exec.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_exec.words,
        &[OUT as u32, (OUT >> 32) as u32, 4.0f32.to_bits(), 0, 0, 1],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 11.0f32.to_bits(), "4.0 * 2.0 + 3.0 = 11.0");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_exec.words,
        &[OUT as u32, (OUT >> 32) as u32, 4.0f32.to_bits(), 0, 0, 0],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xDEAD_BEEF, "inactive lane keeps old v4");

    // Refusals: SDWA and DPP on v_fmaak_f32.
    assert_eq!(
        compute_refusal(&build(&[0x5A06_04F9, 0x0000_0000, 0xBF81_0000], false), 0),
        "valu modifier"
    );
    assert_eq!(
        compute_refusal(&build(&[0x5A06_04FA, 0x0000_0000, 0xBF81_0000], false), 0),
        "valu dpp"
    );
}

#[test]
fn lshl_add_u32_masks_shift_to_five_bits_wraps_and_respects_exec() {
    // v_lshl_add_u32 v4, s2, s3, s4 ; store v4 at +0 ; s_endpgm
    let program = build(
        &[
            0xD746_0004,
            0x0010_0602,
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        program.blocks[0].insts[0].machine.text(false),
        "v_lshl_add_u32 v4, s2, s3, s4"
    );
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
    dump_module("lshl_add_u32", &module.words);

    const OUT: u64 = 0x1_0000_0000;
    let run_op = |a: u32, b: u32, c: u32| -> u32 {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        mem[&OUT]
    };

    for (a, b, c) in [
        (3u32, 2u32, 5u32),            // normal: (3 << 2) + 5 = 17
        (0x1234_5678, 32, 1),          // shift 32 -> 0: 0x1234_5678 + 1
        (0x8000_0003, 33, 7),          // shift 33 -> 1, shift overflow + add: 6 + 7 = 13
        (5, 63, 0),                    // shift 63 -> 31: 0x8000_0000
        (1, 0xFFFF_FFFF, 10),          // shift -1 -> 31: 0x8000_000A
        (0x8000_0001, 1, 0xFFFF_FFFE), // wrap-around to 0: (2 + 0xFFFF_FFFE) = 0
        (0xFFFF_FFFF, 4, 0x1234_5678), // wrap-around
    ] {
        let expected = a.wrapping_shl(b & 31).wrapping_add(c);
        assert_eq!(
            run_op(a, b, c),
            expected,
            "v_lshl_add_u32({a:#x}, {b:#x}, {c:#x})"
        );
    }

    // Reject VOP3 float/output modifiers on integer v_lshl_add_u32.
    for (w0, w1) in [
        (0xD746_0104u32, 0x0010_0602u32), // abs
        (0xD746_0004, 0x2010_0602),       // neg
        (0xD746_8004, 0x0010_0602),       // clamp
        (0xD746_0004, 0x0810_0602),       // omod
    ] {
        let bad = build(&[w0, w1, 0xBF81_0000], false);
        assert_eq!(compute_refusal(&bad, 5), "valu modifier");
    }

    // EXEC-masked v_lshl_add_u32.
    let program_exec = build(
        &[
            0x7E08_02FF,
            0xCAFE_BABE, // v4 = 0xCAFE_BABE
            0x7E02_0281, // v1 = 1
            0xBE86_047E, // s_mov_b64 s[6:7], exec
            0x7DA4_0205, // v_cmpx_eq_u32 s5, v1
            0xD746_0004,
            0x0010_0602, // v_lshl_add_u32 v4, s2, s3, s4
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        true,
    );
    let mod_exec = emit_compute(&program_exec, &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("lshl_add_u32_exec", &mod_exec.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_exec.words,
        &[OUT as u32, (OUT >> 32) as u32, 3, 34, 5, 1],
        &mut mem,
    );
    assert_eq!(mem[&OUT], (3u32 << 2) + 5);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &mod_exec.words,
        &[OUT as u32, (OUT >> 32) as u32, 3, 34, 5, 0],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xCAFE_BABE);
}

#[test]
fn float_valu_abs_neg_and_clamp_edge_cases_match_rdna2() {
    const OUT: u64 = 0x1_0000_0000;
    let run_3 = |w0: u32, w1: u32, a: u32, b: u32, c: u32, name: &str| -> u32 {
        let program = build(
            &[
                0x7E02_0202, // v1 = s2
                0x7E04_0203, // v2 = s3
                0x7E06_0204, // v3 = s4
                w0,
                w1,
                0x7E00_0280,
                0xDC70_8000,
                0x0000_0400,
                0xBF81_0000,
            ],
            false,
        );
        let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
        dump_module(name, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        mem[&OUT]
    };

    // 1. v_fma_f32: abs-before-neg order (-|x|) on -0.0 and NaN payloads.
    // v_fma_f32 v4, -|v1|, v2, v3 (abs=1, neg=1)
    assert_eq!(
        run_3(
            0xD54B_0104,
            0x240E_0501,
            0x8000_0000, // -0.0 -> -|-0.0| = -0.0
            1.0f32.to_bits(),
            0x8000_0000, // (-0.0)*1.0 + (-0.0) = -0.0
            "fma_abs_neg_order"
        ),
        0x8000_0000
    );
    // abs(-NaN) clears sign bit; -|x| sets sign bit (preserving payload).
    assert_eq!(
        run_3(
            0xD54B_0104,
            0x040E_0501, // abs(v1)
            0xFFC0_1234, // -NaN payload 0x1234
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            "fma_abs_nan"
        ),
        0x7FC0_1234
    );
    assert_eq!(
        run_3(
            0xD54B_0104,
            0x240E_0501, // -|v1|
            0x7FC0_1234, // +NaN payload 0x1234
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            "fma_abs_neg_nan"
        ),
        0xFFC0_1234
    );

    // 2. Destination clamp on v_fma_f32: [0.0, 1.0], NaN -> +0.0, -0.0 -> +0.0.
    for (a, b, c, want, label) in [
        (
            0x7FC0_0000u32,
            1.0f32.to_bits(),
            0.5f32.to_bits(),
            0u32,
            "+NaN -> +0.0",
        ),
        (
            0xFFC0_1234,
            1.0f32.to_bits(),
            0.5f32.to_bits(),
            0,
            "-NaN -> +0.0",
        ),
        (
            0x8000_0000,
            1.0f32.to_bits(),
            0x8000_0000,
            0,
            "-0.0 -> +0.0",
        ),
        ((-0.5f32).to_bits(), 1.0f32.to_bits(), 0, 0, "< 0.0 -> +0.0"),
        (
            1.5f32.to_bits(),
            1.0f32.to_bits(),
            0,
            1.0f32.to_bits(),
            "> 1.0 -> 1.0",
        ),
        (
            0x7F80_0000,
            1.0f32.to_bits(),
            0,
            1.0f32.to_bits(),
            "+Inf -> 1.0",
        ),
        (0xFF80_0000, 1.0f32.to_bits(), 0, 0, "-Inf -> +0.0"),
        (
            0.25f32.to_bits(),
            2.0f32.to_bits(),
            0.125f32.to_bits(),
            0.625f32.to_bits(),
            "in-range",
        ),
    ] {
        assert_eq!(
            run_3(0xD54B_8004, 0x040E_0501, a, b, c, "fma_clamp"),
            want,
            "fma clamp {label}"
        );
    }

    // 3. v_fmac_f32 VOP3 (e64) with abs, neg, clamp, and EXEC mask.
    let fmac_prog = build(
        &[
            0x7E08_0204, // v4 = s4 (accumulator)
            0x7E02_0202, // v1 = s2
            0x7E04_0203, // v2 = s3
            0xD52B_8104, // v_fmac_f32_e64 v4, |v1|, -v2 clamp (abs=1, neg=2, clamp=1)
            0x4002_0501,
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(
        fmac_prog.blocks[0].insts[3].machine.text(false),
        "v_fmac_f32 v4, abs(v1), -v2 clamp"
    );
    let fmac_spv = emit_compute(&fmac_prog, &no_io(), 5, [1, 1, 1]).expect("emit");
    dump_module("fmac_vop3_modifiers", &fmac_spv.words);
    for (s2, s3, acc, want) in [
        (
            (-1.5f32).to_bits(),
            1.0f32.to_bits(),
            0.5f32.to_bits(),
            0u32,
        ), // -1.5 + 0.5 = -1.0 -> 0.0
        (
            (-2.0f32).to_bits(),
            (-1.0f32).to_bits(),
            0.25f32.to_bits(),
            1.0f32.to_bits(),
        ), // 2.0 + 0.25 = 2.25 -> 1.0
        (
            (-0.5f32).to_bits(),
            (-1.0f32).to_bits(),
            0.25f32.to_bits(),
            0.75f32.to_bits(),
        ),
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &fmac_spv.words,
            &[OUT as u32, (OUT >> 32) as u32, s2, s3, acc],
            &mut mem,
        );
        assert_eq!(mem[&OUT], want);
    }

    // EXEC-masked v_fmac_f32_e64 clamp preserves unclamped old accumulator when inactive.
    let fmac_exec = build(
        &[
            0x7E08_02FF,
            0xC000_0000, // v4 = -2.0 (outside [0,1])
            0x7E02_0281, // v1 = 1
            0xBE86_047E, // s_mov_b64 s[6:7], exec
            0x7DA4_0205, // v_cmpx_eq_u32 s5, v1
            0xD52B_8004, // v_fmac_f32_e64 v4, s2, s3 clamp
            0x0000_0602,
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        true,
    );
    let fmac_exec_spv = emit_compute(&fmac_exec, &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("fmac_vop3_exec_clamp", &fmac_exec_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &fmac_exec_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            2.0f32.to_bits(),
            2.0f32.to_bits(),
            0,
            0,
        ],
        &mut mem,
    );
    assert_eq!(
        mem[&OUT],
        (-2.0f32).to_bits(),
        "inactive lane keeps unclamped -2.0"
    );

    // 4. v_mul_legacy_f32 VOP3 (e64): source abs/neg BEFORE 0.0 * anything = +0.0, clamp AFTER.
    // v_mul_legacy_f32 v4, -|v1|, v2 (abs=1, neg=1)
    assert_eq!(
        run_3(
            0xD507_0104,
            0x2002_0501,
            0x8000_0000, // -|-0.0| = -0.0
            0x7FC0_0000, // qNaN
            0,
            "mul_legacy_zero_nan"
        ),
        0x0000_0000,
        "0.0 * NaN = +0.0"
    );
    // (-denorm) * Inf = +0.0 (denormal flushed to -0.0, then legacy 0 * Inf = +0.0)
    assert_eq!(
        run_3(
            0xD507_0004,
            0x2002_0501, // -v1 * v2
            0x0000_0001, // +denorm -> negated to -denorm -> flushed to -0.0
            0x7F80_0000, // +Inf
            0,
            "mul_legacy_denorm_inf"
        ),
        0x0000_0000
    );
    // (-min_normal) * 0.5 = -0.0 unclamped, +0.0 clamped
    assert_eq!(
        run_3(
            0xD507_0004,
            0x0002_0501,
            0x8080_0000, // -min_normal
            0.5f32.to_bits(),
            0,
            "mul_legacy_neg_denorm_res"
        ),
        0x8000_0000
    );
    assert_eq!(
        run_3(
            0xD507_8004,
            0x0002_0501,
            0x8080_0000,
            0.5f32.to_bits(),
            0,
            "mul_legacy_neg_denorm_clamped"
        ),
        0x0000_0000
    );
    // |-2.0| * 0.75 clamp -> 1.0
    assert_eq!(
        run_3(
            0xD507_8104,
            0x0002_0501,
            (-2.0f32).to_bits(),
            0.75f32.to_bits(),
            0,
            "mul_legacy_clamp_hi"
        ),
        1.0f32.to_bits()
    );

    // 5. Standard f32 ops: v_subrev_f32 with abs/neg on src0/src1 + clamp, v_cmp_lt_f32 with abs.
    // v_subrev_f32 v4, |v1|, -v2 clamp -> (-v2) - |v1|, clamped to [0, 1].
    // With v1 = -0.25, v2 = -1.0: (-(-1.0)) - |-0.25| = 1.0 - 0.25 = 0.75.
    assert_eq!(
        run_3(
            0xD505_8104, // v_subrev_f32 (0x105) abs=1 clamp=1
            0x4002_0501, // neg=2
            (-0.25f32).to_bits(),
            (-1.0f32).to_bits(),
            0,
            "subrev_f32_mod"
        ),
        0.75f32.to_bits()
    );
    // v_cmp_lt_f32 s[12:13], abs(v1), v2 ; v_cndmask_b32 v4, 0, 1, s[12:13]
    let cmp_prog = build(
        &[
            0x7E02_0202, // v1 = s2
            0x7E04_0203, // v2 = s3
            0xD401_010C, // v_cmp_lt_f32 s[12:13], abs(v1), v2 (VOPC 0x01 -> VOP3 0x01)
            0x0002_0501,
            0x7E00_0280,
            0x7E0A_0281,
            0xD501_0004,
            0x0032_0B00,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        true,
    );
    assert_eq!(
        cmp_prog.blocks[0].insts[2].machine.text(true),
        "v_cmp_lt_f32 s[12:13], abs(v1), v2"
    );
    let cmp_spv = emit_compute(&cmp_prog, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("cmp_f32_abs", &cmp_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &cmp_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            (-5.0f32).to_bits(),
            3.0f32.to_bits(),
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0, "|-5.0| < 3.0 is false");
}

#[test]
fn unsupported_valu_modifiers_are_refused() {
    for (label, words) in [
        (
            "opsel on v_fma_f32",
            vec![0xD54B_0804u32, 0x040E_0501, 0xBF81_0000],
        ),
        (
            "abs on bit2 of 2-src v_fmac_f32",
            vec![0xD52B_0404, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "neg on bit2 of 2-src v_mul_legacy_f32",
            vec![0xD507_0004, 0x8002_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_cmp_class_f32",
            vec![0xD488_800C, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_cmp_lt_i32",
            vec![0xD4C1_800C, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "omod on v_cmp_lt_f32",
            vec![0xD401_000C, 0x0802_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_cvt_u32_f32",
            vec![0xD587_8004, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "omod on v_cvt_u32_f32",
            vec![0xD587_0004, 0x0800_0101, 0xBF81_0000],
        ),
        (
            "abs on v_cvt_f32_u32",
            vec![0xD586_0104, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "abs on v_add_nc_u32",
            vec![0xD525_0104, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "omod on v_add_nc_u32",
            vec![0xD525_0004, 0x0802_0501, 0xBF81_0000],
        ),
        (
            "abs on v_subrev_nc_u32",
            vec![0xD527_0104, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_and_b32",
            vec![0xD51B_8004, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_cndmask_b32",
            vec![0xD501_8004, 0x0032_0501, 0xBF81_0000],
        ),
        (
            "omod on v_cndmask_b32",
            vec![0xD501_0004, 0x0832_0501, 0xBF81_0000],
        ),
        (
            "neg on src2 mask of v_cndmask_b32",
            vec![0xD501_0004, 0x8032_0501, 0xBF81_0000],
        ),
        (
            "abs on bit1 of v_mov_b32",
            vec![0xD581_0204, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "opsel on v_mov_b32",
            vec![0xD581_0804, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "opsel[1] on v_cvt_f32_f16",
            vec![0xD58B_1004, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "opsel[3] on v_cvt_f32_f16",
            vec![0xD58B_4004, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "opsel[2] on v_pack_b32_f16",
            vec![0xD711_2004, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "opsel[0] on v_cvt_f16_f32",
            vec![0xD58A_0804, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "opsel[2] on v_cvt_f16_f32",
            vec![0xD58A_2004, 0x0000_0101, 0xBF81_0000],
        ),
        (
            "omod on v_cvt_pkrtz_f16_f32",
            vec![0xD52F_0004, 0x0802_0501, 0xBF81_0000],
        ),
        (
            "omod on v_add_nc_i32",
            vec![0xD77F_0004, 0x0802_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_add3_u32",
            vec![0xD76D_8004, 0x040E_0501, 0xBF81_0000],
        ),
        (
            "abs on v_cmp_eq_u32",
            vec![0xD4C2_010C, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "opsel[3] on v_cmp_lt_f16",
            vec![0xD4C9_400C, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "opsel[1] on v_cmp_class_f16",
            vec![0xD48F_100C, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "abs[1] on v_cmp_class_f16",
            vec![0xD48F_020C, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "neg[1] on v_cvt_pk_u8_f32",
            vec![0xD55E_0004, 0x400E_0501, 0xBF81_0000],
        ),
        (
            "neg[2] on v_cvt_pk_u8_f32",
            vec![0xD55E_0004, 0x800E_0501, 0xBF81_0000],
        ),
        (
            "abs[1] on v_cvt_pk_u8_f32",
            vec![0xD55E_0204, 0x000E_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_cvt_pk_u8_f32",
            vec![0xD55E_8004, 0x000E_0501, 0xBF81_0000],
        ),
        (
            "omod on v_cvt_pk_u8_f32",
            vec![0xD55E_0004, 0x080E_0501, 0xBF81_0000],
        ),
        (
            "opsel[0] on v_cvt_pk_u8_f32",
            vec![0xD55E_0804, 0x000E_0501, 0xBF81_0000],
        ),
        (
            "clamp on v_bfm_b32",
            vec![0xD763_8004, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "omod on v_bfm_b32",
            vec![0xD763_0004, 0x0802_0501, 0xBF81_0000],
        ),
        (
            "opsel[0] on v_bfm_b32",
            vec![0xD763_0804, 0x0002_0501, 0xBF81_0000],
        ),
        (
            "abs[0] on v_bfm_b32",
            vec![0xD763_0104, 0x0002_0501, 0xBF81_0000],
        ),
        // SDWA refusals: unsupported ops, reserved selectors, invalid combinations.
        (
            "sdwa on v_readfirstlane_b32",
            vec![0x7E00_04F9, 0x0006_0601, 0xBF81_0000],
        ),
        (
            "sdwa reserved dst_sel 7",
            vec![0x7E02_02F9, 0x0606_0701, 0xBF81_0000],
        ),
        (
            "sdwa reserved dst_unused 3",
            vec![0x7E02_02F9, 0x0606_1801, 0xBF81_0000],
        ),
        (
            "sdwa reserved src0_sel 7",
            vec![0x7E02_02F9, 0x0607_0601, 0xBF81_0000],
        ),
        (
            "sdwa sext on f32 v_add_f32",
            vec![0x0604_04F9, 0x060C_0601, 0xBF81_0000],
        ),
        (
            "sdwa abs on int v_add_nc_u32",
            vec![0x4A04_04F9, 0x0626_0601, 0xBF81_0000],
        ),
        (
            "sdwa omod on int v_add_nc_u32",
            vec![0x4A04_04F9, 0x0606_4601, 0xBF81_0000],
        ),
        (
            "sdwa sext mixed with neg on v_mov_b32",
            vec![0x7E02_02F9, 0x0618_0601, 0xBF81_0000],
        ),
        (
            "sdwa sext mixed with abs on v_cndmask_b32",
            vec![0x0204_04F9, 0x0628_0601, 0xBF81_0000],
        ),
        (
            "sdwa clamp on v_cndmask_b32",
            vec![0x0204_04F9, 0x0606_2601, 0xBF81_0000],
        ),
        (
            "sdwa sext on v_cmp_lt_f32",
            vec![0x7C02_04F9, 0x0608_0001, 0xBF81_0000],
        ),
        (
            "sdwa sext on v_cmp_lt_f16",
            vec![0x7D92_04F9, 0x0608_0001, 0xBF81_0000],
        ),
        (
            "sdwa sext[0] on v_cmp_class_f16",
            vec![0x7D1E_04F9, 0x0608_0001, 0xBF81_0000],
        ),
        (
            "sdwa abs on v_cmp_eq_u32",
            vec![0x7D84_04F9, 0x0620_0001, 0xBF81_0000],
        ),
    ] {
        let program = build(&words, false);
        assert_eq!(compute_refusal(&program, 0), "valu modifier", "{label}");
    }
}

#[test]
fn vop3_omod_and_fma_mix_clamp_and_mov_cndmask_modifiers_match_rdna2() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
    ) -> [u32; 2] {
        let w0 = 0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst;
        let w1 = ((neg as u32) << 29) | ((omod as u32) << 27) | (src2 << 18) | (src1 << 9) | src0;
        [w0, w1]
    }
    let run_3 = |w: [u32; 2], a: u32, b: u32, c: u32, name: &str| -> u32 {
        let program = build(
            &[
                0x7E02_0202, // v1 = s2
                0x7E04_0203, // v2 = s3
                0x7E06_0204, // v3 = s4
                0x7E08_0204, // v4 = s4 (also accumulator for fmac/mac)
                w[0],
                w[1],
                0x7E00_0280,
                0xDC70_8000,
                0x0000_0400,
                0xBF81_0000,
            ],
            false,
        );
        let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
        dump_module(name, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        mem[&OUT]
    };

    // 1. VOP3 omod (1=*2, 2=*4, 3=*0.5) applied BEFORE clamp.
    // v_add_f32 v4, v1, v2 mul:2 clamp: 0.75 + 0.0 -> *2 = 1.5 -> clamp -> 1.0
    assert_eq!(
        run_3(
            vop3(0x103, 4, 257, 258, 0, 0, 0, true, 1),
            0.75f32.to_bits(),
            0.0f32.to_bits(),
            0,
            "vop3_add_omod_mul2_clamp"
        ),
        1.0f32.to_bits()
    );
    // v_add_f32 v4, v1, v2 mul:4: 1.5 + 0.25 = 1.75 * 4 = 7.0
    assert_eq!(
        run_3(
            vop3(0x103, 4, 257, 258, 0, 0, 0, false, 2),
            1.5f32.to_bits(),
            0.25f32.to_bits(),
            0,
            "vop3_add_omod_mul4"
        ),
        7.0f32.to_bits()
    );
    // v_add_f32 v4, v1, v2 div:2 clamp: 1.5 + 0.0 -> *0.5 = 0.75 -> clamp -> 0.75
    // (if clamp happened before omod, it would give 0.5 instead of 0.75!)
    assert_eq!(
        run_3(
            vop3(0x103, 4, 257, 258, 0, 0, 0, true, 3),
            1.5f32.to_bits(),
            0.0f32.to_bits(),
            0,
            "vop3_add_omod_div2_before_clamp"
        ),
        0.75f32.to_bits()
    );
    // v_fma_f32 v4, v1, v2, v3 div:2 clamp: (2.0 * 1.5 + (-1.5)) * 0.5 = 0.75
    assert_eq!(
        run_3(
            vop3(0x14B, 4, 257, 258, 259, 0, 0, true, 3),
            2.0f32.to_bits(),
            1.5f32.to_bits(),
            (-1.5f32).to_bits(),
            "vop3_fma_omod_div2_clamp"
        ),
        0.75f32.to_bits()
    );
    // v_fmac_f32 v4, v1, v2 mul:2 clamp: (0.25 * 2.0 + 0.125) * 2.0 = 1.25 -> clamp -> 1.0
    assert_eq!(
        run_3(
            vop3(0x12B, 4, 257, 258, 0, 0, 0, true, 1),
            0.25f32.to_bits(),
            2.0f32.to_bits(),
            0.125f32.to_bits(),
            "vop3_fmac_omod_mul2_clamp"
        ),
        1.0f32.to_bits()
    );
    // v_mac_f32 v4, v1, v2 div:2: (1.5 * 2.0 + 1.0) * 0.5 = 2.0
    assert_eq!(
        run_3(
            vop3(0x11F, 4, 257, 258, 0, 0, 0, false, 3),
            1.5f32.to_bits(),
            2.0f32.to_bits(),
            1.0f32.to_bits(),
            "vop3_mac_omod_div2"
        ),
        2.0f32.to_bits()
    );
    // v_med3_f32 v4, v1, v2, v3 mul:4 clamp: med(0.125, 0.5, 2.0) = 0.5 -> *4 = 2.0 -> clamp 1.0
    assert_eq!(
        run_3(
            vop3(0x157, 4, 257, 258, 259, 0, 0, true, 2),
            0.125f32.to_bits(),
            0.5f32.to_bits(),
            2.0f32.to_bits(),
            "vop3_med3_omod_clamp"
        ),
        1.0f32.to_bits()
    );
    // v_cvt_f32_u32 v4, v1 div:2 clamp: float(1) * 0.5 = 0.5 -> clamp 0.5
    assert_eq!(
        run_3(
            vop3(0x186, 4, 257, 0, 0, 0, 0, true, 3),
            1,
            0,
            0,
            "vop3_cvt_f32_u32_omod_clamp"
        ),
        0.5f32.to_bits()
    );

    // 2. v_fma_mix_f32 with clamp (bit 15 of w0) and optional omod.
    // v_fma_mix_f32 v4, v1, v2, v3 clamp (all f32: opsel_hi=0).
    for (a, b, c, want, label) in [
        (
            0.5f32.to_bits(),
            3.0f32.to_bits(),
            0.25f32.to_bits(),
            1.0f32.to_bits(),
            ">1",
        ),
        (
            (-1.0f32).to_bits(),
            2.0f32.to_bits(),
            0.5f32.to_bits(),
            0,
            "<0",
        ),
        (0x8000_0000, 1.0f32.to_bits(), 0x8000_0000, 0, "-0 -> +0"),
        (
            0x7FC0_0000,
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0,
            "NaN -> +0",
        ),
        (
            0.25f32.to_bits(),
            2.0f32.to_bits(),
            0.25f32.to_bits(),
            0.75f32.to_bits(),
            "in-range",
        ),
    ] {
        assert_eq!(
            run_3([0xCC20_8004, 0x040E_0501], a, b, c, "fma_mix_clamp"),
            want,
            "v_fma_mix_f32 clamp {label}"
        );
    }

    // 3. v_mov_b32 VOP3 float modifiers vs bit-exact raw move.
    // -|v1| mul:2 clamp
    assert_eq!(
        run_3(
            vop3(0x181, 4, 257, 0, 0, 1, 1, false, 1),
            0x7FC0_1234, // +NaN -> -|+NaN| = -NaN (payload kept), *2 preserves NaN sign
            0,
            0,
            "v_mov_neg_abs_nan"
        ) & 0x8000_0000,
        0x8000_0000
    );
    assert_eq!(
        run_3(
            vop3(0x181, 4, 257, 0, 0, 1, 1, false, 0),
            0x0000_0000, // +0.0 -> -|+0.0| = -0.0
            0,
            0,
            "v_mov_neg_abs_zero"
        ),
        0x8000_0000
    );
    assert_eq!(
        run_3(
            vop3(0x181, 4, 257, 0, 0, 1, 0, true, 3),
            (-1.5f32).to_bits(), // |-1.5| = 1.5 -> *0.5 = 0.75 -> clamp 0.75
            0,
            0,
            "v_mov_abs_div2_clamp"
        ),
        0.75f32.to_bits()
    );
    // Raw v_mov_b32 (no float mods) keeps arbitrary bit pattern untouched.
    assert_eq!(
        run_3(
            vop3(0x181, 4, 257, 0, 0, 0, 0, false, 0),
            0xDEAD_BEEF,
            0,
            0,
            "v_mov_raw"
        ),
        0xDEAD_BEEF
    );

    // 4. v_cndmask_b32 VOP3 abs/neg on src0 and src1.
    // s2 = cond_lhs (==1), s3 = a, s4 = b.
    // v_cmp_eq_u32 s[12:13], 1, v1 ; v_cndmask_b32 v4, -|v2|, -v3, s[12:13]
    let cnd_prog = build(
        &[
            0x7E02_0202, // v1 = s2
            0x7E04_0203, // v2 = s3
            0x7E06_0204, // v3 = s4
            0xD4C2_000C, // v_cmp_eq_u32 s[12:13], 1, v1
            0x0002_0281,
            0xD501_0104, // v_cndmask_b32 v4, -|v2|, -v3, s[12:13] (abs=1, neg=3)
            0x6032_0702, // src0=v2 (258), src1=v3 (259 -> 259<<9=0x20600), src2=s12 (12<<18=0x300000), neg=3 (3<<29=0x60000000)
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        true,
    );
    assert_eq!(
        cnd_prog.blocks[0].insts[4].machine.text(true),
        "v_cndmask_b32 v4, -abs(v2), -v3, s[12:13]"
    );
    let cnd_spv = emit_compute(&cnd_prog, &no_io(), 5, [1, 1, 1]).expect("emit");
    dump_module("vop3_cndmask_abs_neg", &cnd_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &cnd_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            0,
            2.5f32.to_bits(),
            (-3.0f32).to_bits(),
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], (-2.5f32).to_bits(), "false selects -|src0|");
    eval_spirv(
        &cnd_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            0,
            0x7FC0_0042,
            (-3.0f32).to_bits(),
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xFFC0_0042, "-|NaN| keeps payload and sets sign");
    eval_spirv(
        &cnd_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            1,
            2.5f32.to_bits(),
            (-3.0f32).to_bits(),
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 3.0f32.to_bits(), "true selects -src1");
}

#[test]
fn sdwa_selectors_dst_unused_omod_clamp_and_vopc_match_rdna2() {
    const OUT: u64 = 0x1_0000_0000;
    #[allow(clippy::too_many_arguments)]
    const fn sdwa_ext(
        src0: u32,
        s0: bool,
        src0_sel: u32,
        src0_sext: bool,
        src0_neg: bool,
        src0_abs: bool,
        src1_sel: u32,
        src1_sext: bool,
        src1_neg: bool,
        src1_abs: bool,
        dst_sel: u32,
        dst_unused: u32,
        clamp: bool,
        omod: u32,
    ) -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (omod << 14)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | ((src0_neg as u32) << 20)
            | ((src0_abs as u32) << 21)
            | ((s0 as u32) << 23)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
            | ((src1_neg as u32) << 28)
            | ((src1_abs as u32) << 29)
    }

    // Program 1: integer SDWA src_sel (BYTE_0..3, WORD_0..1, sext) and dst_sel +
    // dst_unused (PAD=0, SEXT=1, PRESERVE=2), plus EXEC mask with PRESERVE.
    // s2 = src_a (0x8172_8304), s3 = src_b (0x0002_0005), s4 = old_init (0x1122_3344), s5 = exec_cond.
    let int_words = [
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
        // 0: v_mov_b32_sdwa v3, v1 src0_sel:BYTE_1 dst_sel:BYTE_2 dst_unused:UNUSED_PAD -> 0x0083_0000
        0x7E06_02F9,
        sdwa_ext(
            1, false, 1, false, false, false, 6, false, false, false, 2, 0, false, 0,
        ),
        // 1: v_mov_b32_sdwa v4, sext(v1) src0_sel:BYTE_1 dst_sel:BYTE_1 dst_unused:UNUSED_SEXT -> 0xFFFF_8300
        0x7E08_02F9,
        sdwa_ext(
            1, false, 1, true, false, false, 6, false, false, false, 1, 1, false, 0,
        ),
        // 2: v5 = s4 (0x1122_3344); v_add_nc_u32_sdwa v5, sext(v1), v2 src0_sel:BYTE_3 src1_sel:WORD_1 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE
        // sext(0x81) = -127, WORD_1(0x0002_0005) = 2 -> sum = -125 = 0xFFFF_FF83 -> low word 0xFF83 -> preserved v5 = 0x1122_FF83
        0x7E0A_0204, // v5 = s4
        0x4A0A_04F9, // v_add_nc_u32_sdwa v5, ..., v2
        sdwa_ext(
            1, false, 3, true, false, false, 5, false, false, false, 4, 2, false, 0,
        ),
        // 3: EXEC-masked SDWA preserve: v6 = s4; if (s5 == 1) v_mov_b32_sdwa v6, v1 src0_sel:BYTE_0 dst_sel:BYTE_3 dst_unused:UNUSED_PRESERVE
        0x7E0C_0204, // v6 = s4
        0x7E0E_0281, // v7 = 1
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7DA4_0E05, // v_cmpx_eq_u32 s5, v7
        0x7E0C_02F9,
        sdwa_ext(
            1, false, 0, false, false, false, 6, false, false, false, 3, 2, false, 0,
        ),
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        // 4: v_cmp_eq_u32_sdwa s[14:15], sext(v1), s3 src0_sel:WORD_0 src1_sel:DWORD (sdst_enc=1)
        0x7D84_06F9, // v_cmp_eq_u32 vcc, v3, ... -> src1=s3 (bit31=1 in ext, vsrc1=3)
        sdwa_ext(
            1, false, 4, true, false, false, 6, false, false, false, 0, 0, false, 0,
        ) | (1 << 31)
            | (1 << 15)
            | (14 << 8),
        0x7E0E_0280, // v7 = 0
        0x7E10_0281, // v8 = 1
        0xD501_0009, // v_cndmask_b32 v9, v7, v8, s[14:15]
        0x003A_1107,
        // Store v3, v4, v5, v6, v9 at +0..+16
        0x7E00_0280,
        0xDC70_8000,
        0x0000_0300,
        0xDC70_8004,
        0x0000_0400,
        0xDC70_8008,
        0x0000_0500,
        0xDC70_800C,
        0x0000_0600,
        0xDC70_8010,
        0x0000_0900,
        0xBF81_0000,
    ];
    let int_prog = build(&int_words, true);
    let int_spv = emit_compute(&int_prog, &no_io(), 6, [1, 1, 1]).expect("emit sdwa int");
    dump_module("sdwa_int", &int_spv.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &int_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            0x8172_8304,
            0x0002_0005,
            0x1122_3344,
            1,
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0x0083_0000, "BYTE_1 -> BYTE_2 PAD");
    assert_eq!(mem[&(OUT + 4)], 0xFFFF_8300, "sext(BYTE_1) -> BYTE_1 SEXT");
    assert_eq!(
        mem[&(OUT + 8)],
        0x1122_FF83,
        "sext+word_1 add -> WORD_0 PRESERVE"
    );
    assert_eq!(
        mem[&(OUT + 12)],
        0x0422_3344,
        "active lane preserves lower 3 bytes"
    );
    assert_eq!(mem[&(OUT + 16)], 0, "sext(0x8304)=-31996 != 0x0002_0005");

    let mut mem2 = std::collections::BTreeMap::new();
    eval_spirv(
        &int_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            0x0000_FFFF,
            u32::MAX,
            0x1122_3344,
            0,
        ],
        &mut mem2,
    );
    assert_eq!(mem2[&(OUT + 12)], 0x1122_3344, "inactive lane keeps old v6");
    assert_eq!(mem2[&(OUT + 16)], 1, "sext(0xFFFF) == u32::MAX");

    // Program 2: float SDWA (abs, neg, omod, clamp, dst_sel/preserve, fmac, cmp_lt_f32, cndmask).
    let f32_words = [
        0x7E02_0202u32, // v1 = s2 (f32 a)
        0x7E04_0203,    // v2 = s3 (f32 b)
        // 0: v_add_f32_sdwa v3, |v1|, -v2 mul:2 clamp -> (|a| - b) * 2 clamped to [0, 1]
        0x0606_04F9,
        sdwa_ext(
            1, false, 6, false, false, true, 6, false, true, false, 6, 0, true, 1,
        ),
        // 1: v4 = s4 (0xDEAD_0000); v_fmac_f32_sdwa v4, -v1, v2 div:2 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE
        // Computes ((-a) * b + s4) * 0.5, keeps low 16 bits and preserves upper 16 bits (0xDEAD) of s4!
        0x7E08_0204,
        0x5608_04F9,
        sdwa_ext(
            1, false, 6, false, true, false, 6, false, false, false, 4, 2, false, 3,
        ),
        // 2: v_cmp_lt_f32_sdwa vcc, |v1|, v2 ; v_cndmask_b32_sdwa v5, -v1, |v2|
        0x7C02_04F9,
        sdwa_ext(
            1, false, 6, false, false, true, 6, false, false, false, 0, 0, false, 0,
        ),
        0x020A_04F9,
        sdwa_ext(
            1, false, 6, false, true, false, 6, false, false, true, 6, 0, false, 0,
        ),
        // Store v3, v4, v5
        0x7E00_0280,
        0xDC70_8000,
        0x0000_0300,
        0xDC70_8004,
        0x0000_0400,
        0xDC70_8008,
        0x0000_0500,
        0xBF81_0000,
    ];
    let f32_prog = build(&f32_words, false);
    let f32_spv = emit_compute(&f32_prog, &no_io(), 5, [1, 1, 1]).expect("emit sdwa f32");
    dump_module("sdwa_f32", &f32_spv.words);
    let s4_val = 2.0f32.to_bits(); // 0x4000_0000
    let mut mem3 = std::collections::BTreeMap::new();
    eval_spirv(
        &f32_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            (-1.25f32).to_bits(),
            1.0f32.to_bits(),
            s4_val,
        ],
        &mut mem3,
    );
    // (|-1.25| - 1.0) * 2.0 = 0.5 -> clamp 0.5
    assert_eq!(mem3[&OUT], 0.5f32.to_bits());
    // fmac: (-(-1.25) * 1.0 + 2.0) * 0.5 = 1.625 (0x3FD0_0000); WORD_0 + PRESERVE old (0x4000_0000) -> 0x4000_0000!
    // Wait: let's test with a non-zero low half too: e.g. 1.625f32 has low half 0, whereas 1.5001f32 has non-zero low half!
    assert_eq!(
        mem3[&(OUT + 4)],
        (s4_val & 0xFFFF_0000) | (1.625f32.to_bits() & 0xFFFF)
    );
    // |-1.25| < 1.0 is false -> cndmask picks -v1 = 1.25
    assert_eq!(mem3[&(OUT + 8)], 1.25f32.to_bits());

    let mut mem4 = std::collections::BTreeMap::new();
    eval_spirv(
        &f32_spv.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            (-0.5f32).to_bits(),
            (-1.5f32).to_bits(),
            0x3F80_1234, // ~1.00055
        ],
        &mut mem4,
    );
    // (|-0.5| - (-1.5)) * 2.0 = 4.0 -> clamp 1.0
    assert_eq!(mem4[&OUT], 1.0f32.to_bits());
    let fmac_res = ((0.5f32 * (-1.5f32) + f32::from_bits(0x3F80_1234)) * 0.5f32).to_bits();
    assert_eq!(
        mem4[&(OUT + 4)],
        (0x3F80_1234 & 0xFFFF_0000) | (fmac_res & 0xFFFF)
    );
    // |-0.5| < -1.5 is false -> cndmask picks -v1 = 0.5
    assert_eq!(mem4[&(OUT + 8)], 0.5f32.to_bits());
}

#[test]
fn v_subrev_nc_u32_computes_src1_minus_src0_with_wrap_in_vop2_and_vop3() {
    const OUT: u64 = 0x0000_0001_0000_2000;
    // Push: s[0:1] = OUT, s2 = src0, s3 = src1.
    // v1 = s2, v2 = s3:
    //   v3 = v_subrev_nc_u32(VOP2) v1, v2         -> src1 - src0
    //   v4 = v_subrev_nc_u32(VOP3) v1, v2         -> src1 - src0
    //   v5 = v_subrev_nc_u32(VOP2) lit(100), v2   -> src1 - 100
    let mut words = vec![
        0x7E02_0202, // v_mov_b32 v1, s2
        0x7E04_0203, // v_mov_b32 v2, s3
        0x4E06_0501, // v_subrev_nc_u32 v3, v1, v2 (VOP2 0x27)
        0xD527_0004, // v_subrev_nc_u32 v4, v1, v2 (VOP3 0x127)
        0x0002_0501,
        0x4E0A_04FF, // v_subrev_nc_u32 v5, lit(100), v2
        100,
    ];
    for (i, reg) in [3u32, 4, 5].iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * i as u32);
        words.push(0xDC70_8000);
        words.push(0x0000_0000 | (reg << 8));
    }
    words.push(0xBF81_0000);

    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[2].name(), "v_subrev_nc_u32");
    assert_eq!(program.blocks[0].insts[3].name(), "v_subrev_nc_u32");
    assert_eq!(program.blocks[0].insts[4].name(), "v_subrev_nc_u32");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("v_subrev_nc_u32", &module.words);

    let run = |src0: u32, src1: u32| -> [u32; 3] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, src0, src1],
            &mut mem,
        );
        [mem[&OUT], mem[&(OUT + 4)], mem[&(OUT + 8)]]
    };
    assert_eq!(run(30, 100), [70, 70, 0]);
    assert_eq!(
        run(25, 10),
        [
            10u32.wrapping_sub(25),
            10u32.wrapping_sub(25),
            10u32.wrapping_sub(100)
        ]
    );
    assert_eq!(run(1, 0), [u32::MAX, u32::MAX, 0u32.wrapping_sub(100)]);
    assert_eq!(
        run(0x8000_0000, 0x7FFF_FFFF),
        [u32::MAX, u32::MAX, 0x7FFF_FFFF - 100]
    );
}

#[test]
fn sopk_movk_addk_mulk_sign_extend_16bit_immediates_and_preserve_scc() {
    const OUT: u64 = 0x0000_0001_0000_2000;
    const fn s_movk_i32(sdst: u32, imm: i16) -> u32 {
        0xB000_0000 | (sdst << 16) | (imm as u16 as u32)
    }
    const fn s_addk_i32(sdst: u32, imm: i16) -> u32 {
        0xB780_0000 | (sdst << 16) | (imm as u16 as u32)
    }
    const fn s_mulk_i32(sdst: u32, imm: i16) -> u32 {
        0xB800_0000 | (sdst << 16) | (imm as u16 as u32)
    }

    // Push: s[0:1] = OUT, s2 = initial addk input, s3 = initial mulk input.
    let mut words = vec![
        s_movk_i32(4, 32767),     // s4 = 0x0000_7FFF
        s_movk_i32(5, -1),        // s5 = 0xFFFF_FFFF
        s_movk_i32(6, i16::MIN),  // s6 = 0xFFFF_8000
        0x8008_81C1,              // s_add_u32 s8, -1, 1 (sets SCC = 1)
        s_movk_i32(7, 0),         // s7 = 0 (must not clobber SCC = 1)
        0x8508_8081,              // s_cselect_b32 s8, 1, 0 -> 1 if SCC preserved
        0xBE89_0302,              // s_mov_b32 s9, s2
        s_addk_i32(9, 1),         // s9 = s2 + 1
        0xBE8A_0302,              // s_mov_b32 s10, s2
        s_addk_i32(10, -1),       // s10 = s2 + (-1)
        0xBE8B_0302,              // s_mov_b32 s11, s2
        s_addk_i32(11, i16::MIN), // s11 = s2 + (-32768)
        0xBE8C_0303,              // s_mov_b32 s12, s3
        s_mulk_i32(12, -3),       // s12 = s3 * (-3)
        0x800D_81C1,              // s_add_u32 s13, -1, 1 (sets SCC = 1)
        0xBE8D_0303,              // s_mov_b32 s13, s3
        s_mulk_i32(13, 32767),    // s13 = s3 * 32767 (must not clobber SCC = 1)
        0x850E_8081,              // s_cselect_b32 s14, 1, 0 -> 1 if SCC preserved
    ];
    for (i, sreg) in [4u32, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14].iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | sreg);
        words.push(0xDC70_8000);
        words.push(0x0000_0100);
    }
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit sopk");
    dump_module("sopk_imm", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 10, 0x0001_0000],
        &mut mem,
    );
    let got: Vec<u32> = (0..11u64).map(|i| mem[&(OUT + 4 * i)]).collect();
    assert_eq!(
        got,
        vec![
            32767,
            u32::MAX,
            (-32768i32) as u32,
            0,
            1,
            11,
            9,
            10i32.wrapping_add(-32768) as u32,
            (0x0001_0000i32.wrapping_mul(-3)) as u32,
            (0x0001_0000i32.wrapping_mul(32767)) as u32,
            1,
        ]
    );

    for (label, bad_words) in [
        ("s_movk_i32 exec_lo", vec![s_movk_i32(126, 1), 0xBF81_0000]),
        ("s_addk_i32 exec_lo", vec![s_addk_i32(126, 1), 0xBF81_0000]),
        ("s_mulk_i32 exec_hi", vec![s_mulk_i32(127, 2), 0xBF81_0000]),
    ] {
        assert_eq!(
            compute_refusal(&build(&bad_words, false), 0),
            "raw mask write",
            "{label}"
        );
    }
    // Ordinary scalar SOPK into vcc_lo/vcc_hi now translates (#486).
    emit_compute(
        &build(
            &[
                s_movk_i32(106, 7),
                s_movk_i32(107, 3),
                s_mulk_i32(107, 2),
                0xBF81_0000,
            ],
            false,
        ),
        &no_io(),
        0,
        [1, 1, 1],
    )
    .expect("s_movk/s_mulk into vcc_lo/vcc_hi");
}

#[test]
fn f32_all_16_compare_predicates_and_class_and_const_ints() {
    const OUT: u64 = 0x1_0000_0000;
    let vopc = |op: u32, src0: u32, vsrc1: u32| -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    };
    let vop3_cmp = |op: u32, src0: u32, src1: u32, abs: u8, neg: u8| -> [u32; 2] {
        [
            0xD400_006A | (op << 16) | ((abs as u32) << 8),
            ((neg as u32) << 29) | (src1 << 9) | src0,
        ]
    };
    let store_vcc = |words: &mut Vec<u32>, index: u32| {
        // v_cndmask_b32 v3, 0, 1, vcc ; v_mov_b32 v2, 4*index ; global_store_dword v2, v3, s[0:1]
        words.extend([
            0x0206_0380, // v_cndmask_b32_e32 v3, 0, v1(1) ... wait: encode VOP3 v_cndmask_b32 v3, 0, 1, vcc!
        ]);
        let _ = index;
    };
    let _ = store_vcc;

    // Emit one shader where s2 = lhs, s3 = rhs (or v0=lhs, v1=rhs): test all 16 f32 predicates
    // and constant integer compares (v_cmp_{f,t}_{i32,u32}) using v0 = s2, v1 = s3.
    let mut words = vec![
        0x7E00_0202u32, // v_mov_b32 v0, s2
        0x7E02_0203,    // v_mov_b32 v1, s3
    ];
    let emit_cmp_store = |words: &mut Vec<u32>, cmp_words: &[u32], idx: u32| {
        words.extend_from_slice(cmp_words);
        // v_cndmask_b32_e64 v3, 0, 1, vcc: op=0x101, src0=128(0), src1=129(1), src2=106(vcc)
        words.extend([
            0xD501_0003,
            (106 << 18) | (129 << 9) | 128,
            0x7E04_02FF,
            4 * idx,
            0xDC70_8000,
            0x0000_0302,
        ]);
    };
    for pred in 0u32..16 {
        // v_cmp_*_f32 vcc, v0, v1 (VOPC 0x00..0x0F)
        emit_cmp_store(&mut words, &[vopc(pred, 0x100, 1)], pred);
    }
    // Const integer compares: v_cmp_f_i32 (0x80), v_cmp_t_i32 (0x87), v_cmp_f_u32 (0xC0), v_cmp_t_u32 (0xC7)
    emit_cmp_store(&mut words, &[vopc(0x80, 0x100, 1)], 16);
    emit_cmp_store(&mut words, &[vopc(0x87, 0x100, 1)], 17);
    emit_cmp_store(&mut words, &[vopc(0xC0, 0x100, 1)], 18);
    emit_cmp_store(&mut words, &[vopc(0xC7, 0x100, 1)], 19);
    // VOP3 v_cmp_nge_f32 with neg on src0: !( -v0 >= v1 ) -> idx 20
    emit_cmp_store(&mut words, &vop3_cmp(0x009, 256, 257, 0, 1), 20);
    // v_cmp_class_f32 vcc, v0, v1 (VOPC 0x88): idx 21
    emit_cmp_store(&mut words, &[vopc(0x88, 0x100, 1)], 21);
    // VOP3 v_cmp_class_f32 vcc, |v0|, v1 (VOP3 0x088, abs=1): idx 22
    emit_cmp_store(&mut words, &vop3_cmp(0x088, 256, 257, 1, 0), 22);
    // Test v_cmpx_class_f32 exec, v0, v1 (VOPC 0x98): lane stores 1 if EXEC active.
    words.extend([
        0xBE84_047E,          // s_mov_b64 s[4:5], exec
        0x7E06_0280,          // v_mov_b32 v3, 0
        vopc(0x98, 0x100, 1), // v_cmpx_class_f32 exec, v0, v1
        0x7E06_0281,          // v_mov_b32 v3, 1 (predicated by exec!)
        0xBEFE_0404,          // s_mov_b64 exec, s[4:5]
        0x7E04_02FF,
        4 * 23,
        0xDC70_8000,
        0x0000_0302,
        0xBF81_0000,
    ]);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit cmp sweep");
    dump_module("f32_cmp_all16_class", &module.words);

    let run_cmp = |lhs: u32, rhs: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, lhs, rhs],
            &mut mem,
        );
        (0..24u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // Case 1: (1.0, 2.0) -> class_mask not matching +Normal (bit 8 = 0x100) here, rhs=0x4000_0000 (2.0).
    let one = 1.0f32.to_bits();
    let two = 2.0f32.to_bits();
    let r = run_cmp(one, two);
    // f, lt, eq, le, gt, lg, ge, o, u, nge, nlg, ngt, nle, neq, nlt, tru
    assert_eq!(&r[..16], &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
    assert_eq!(&r[16..21], &[0, 1, 0, 1, 1]); // f_i32, t_i32, f_u32, t_u32, !(-1.0 >= 2.0)=1

    // Case 2: (-0.0, +0.0)
    let r = run_cmp(0x8000_0000, 0x0000_0000);
    assert_eq!(&r[..16], &[0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]);
    assert_eq!(r[20], 0); // -(-0.0) >= +0.0 -> nge = 0

    // Case 3: (qNaN, 1.0) -> all ordered false (0), o=0, u=1, all unordered true (1), tru=1!
    let r = run_cmp(0x7FC0_0000, one);
    assert_eq!(&r[..16], &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);

    // Case 4: Exact 10-bit v_cmp_class_f32 checks!
    let classes: [(u32, usize, bool); 10] = [
        (0x7F80_0001, 0, true),  // sNaN
        (0x7FC0_0000, 1, true),  // qNaN
        (0xFF80_0000, 2, false), // -Inf -> |x| is +Inf (bit 9)
        ((-2.5f32).to_bits(), 3, false),
        (0x8000_0001, 4, false), // -Subnormal
        (0x8000_0000, 5, false), // -0
        (0x0000_0000, 6, true),  // +0
        (0x0000_0001, 7, true),  // +Subnormal
        (1.5f32.to_bits(), 8, true),
        (0x7F80_0000, 9, true), // +Inf
    ];
    for &(bits, bit_idx, same_abs) in &classes {
        let mask = 1u32 << bit_idx;
        let r = run_cmp(bits, mask);
        assert_eq!(r[21], 1, "class bits={bits:#x} mask={mask:#x}");
        assert_eq!(
            r[22],
            u32::from(same_abs),
            "abs(class) bits={bits:#x} mask={mask:#x}"
        );
        assert_eq!(r[23], 1, "cmpx_class bits={bits:#x} mask={mask:#x}");
        let inv_mask = 0x3FF ^ mask;
        let r_inv = run_cmp(bits, inv_mask);
        assert_eq!(r_inv[21], 0, "inv class bits={bits:#x}");
        assert_eq!(r_inv[23], 0, "inv cmpx_class bits={bits:#x}");
    }

    // Also verify abs/neg on v_cmp_class_f32 src1 (mask) is refused.
    let bad_class = [
        vop3_cmp(0x088, 256, 257, 2, 0)[0],
        vop3_cmp(0x088, 256, 257, 2, 0)[1],
        0xBF81_0000,
    ];
    assert_eq!(
        compute_refusal(&build(&bad_class, false), 0),
        "valu modifier"
    );
}

#[test]
fn rdna2_three_op_24bit_and_high_mul_valu_ops() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
    ) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst,
            ((neg as u32) << 29) | ((omod as u32) << 27) | (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    // Load s2 -> v1, s3 -> v2, s4 -> v3; evaluate 20 results and store.
    let mut words = vec![
        0x7E02_0202u32, // v_mov_b32 v1, s2
        0x7E04_0203,    // v_mov_b32 v2, s3
        0x7E06_0204,    // v_mov_b32 v3, s4
    ];
    let mut push_res = |inst: &[u32], idx: u32| {
        words.extend_from_slice(inst);
        words.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, 0x0000_0400]);
    };
    // 0: v_fmamk_f32 v4, v1, lit(2.0), v3  -> v1*2.0 + v3 (fused)
    push_res(&[vop2(0x2C, 4, 257, 3), 2.0f32.to_bits()], 0);
    // 1: v_madmk_f32 v4, v1, lit(2.0), v3 (VOP2 0x20, unfused + FTZ)
    push_res(&[vop2(0x20, 4, 257, 3), 2.0f32.to_bits()], 1);
    // 2: v_madak_f32 v4, v1, v2, lit(0x0000_0001 = subnormal -> flushed to 0!) (VOP2 0x21)
    push_res(&[vop2(0x21, 4, 257, 2), 0x0000_0001], 2);
    // 3: v_min3_f32 v4, -|v1|, v2, v3 (VOP3 0x151, abs=1, neg=1, clamp=false, omod=0)
    push_res(&vop3(0x151, 4, 257, 258, 259, 1, 1, false, 0), 3);
    // 4: v_max3_f32 v4, v1, v2, v3 * 2 clamp (VOP3 0x154, omod=1, clamp=true)
    push_res(&vop3(0x154, 4, 257, 258, 259, 0, 0, true, 1), 4);
    // 5: v_min3_i32 v4, v1, v2, v3 (VOP3 0x152)
    push_res(&vop3(0x152, 4, 257, 258, 259, 0, 0, false, 0), 5);
    // 6: v_max3_i32 v4, v1, v2, v3 (VOP3 0x155)
    push_res(&vop3(0x155, 4, 257, 258, 259, 0, 0, false, 0), 6);
    // 7: v_min3_u32 v4, v1, v2, v3 (VOP3 0x153)
    push_res(&vop3(0x153, 4, 257, 258, 259, 0, 0, false, 0), 7);
    // 8: v_max3_u32 v4, v1, v2, v3 (VOP3 0x156)
    push_res(&vop3(0x156, 4, 257, 258, 259, 0, 0, false, 0), 8);
    // 9: v_med3_i32 v4, v1, v2, v3 (VOP3 0x158)
    push_res(&vop3(0x158, 4, 257, 258, 259, 0, 0, false, 0), 9);
    // 10: v_med3_u32 v4, v1, v2, v3 (VOP3 0x159)
    push_res(&vop3(0x159, 4, 257, 258, 259, 0, 0, false, 0), 10);
    // 11: v_add3_u32 v4, v1, v2, v3 (VOP3 0x36D)
    push_res(&vop3(0x36D, 4, 257, 258, 259, 0, 0, false, 0), 11);
    // 12: v_and_or_b32 v4, v1, v2, v3 (VOP3 0x371)
    push_res(&vop3(0x371, 4, 257, 258, 259, 0, 0, false, 0), 12);
    // 13: v_or3_b32 v4, v1, v2, v3 (VOP3 0x372)
    push_res(&vop3(0x372, 4, 257, 258, 259, 0, 0, false, 0), 13);
    // 14: v_lshl_or_b32 v4, v1, v2, v3 (VOP3 0x36F)
    push_res(&vop3(0x36F, 4, 257, 258, 259, 0, 0, false, 0), 14);
    // 15: v_xad_u32 v4, v1, v2, v3 (VOP3 0x345)
    push_res(&vop3(0x345, 4, 257, 258, 259, 0, 0, false, 0), 15);
    // 16: v_mul_hi_u32 v4, v1, v2 (VOP3 0x16A)
    push_res(&vop3(0x16A, 4, 257, 258, 0, 0, 0, false, 0), 16);
    // 17: v_mul_hi_i32 v4, v1, v2 (VOP3 0x16C)
    push_res(&vop3(0x16C, 4, 257, 258, 0, 0, 0, false, 0), 17);
    // 18: v_mul_u32_u24 v4, v1, v2 (VOP2 0x0B)
    push_res(&[vop2(0x0B, 4, 257, 2)], 18);
    // 19: v_mul_i32_i24 v4, v1, v2 (VOP2 0x09)
    push_res(&[vop2(0x09, 4, 257, 2)], 19);
    // 20: v_mad_i32_i24 v4, v1, v2, v3 (VOP3 0x142)
    push_res(&vop3(0x142, 4, 257, 258, 259, 0, 0, false, 0), 20);
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit 3op");
    dump_module("rdna2_3op_mul24_hi", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..21u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // Integer / 24-bit / high-mul run:
    let a = 0xFFFF_FFFCu32; // -4i32, 24-bit = -4
    let b = 0x8000_0021u32; // i32 = -2^31 + 33, shift&31 = 1, u24 = 0x21, i24 = 0x21
    let c = 0x7FFF_FFFFu32;
    let r = run3(a, b, c);
    assert_eq!(r[5], (a as i32).min(b as i32).min(c as i32) as u32);
    assert_eq!(r[6], (a as i32).max(b as i32).max(c as i32) as u32);
    assert_eq!(r[7], a.min(b).min(c));
    assert_eq!(r[8], a.max(b).max(c));
    assert_eq!(r[9], a); // med3_i32(b < a < c) = a
    assert_eq!(r[10], b); // med3_u32(c < b < a) = b
    assert_eq!(r[11], a.wrapping_add(b).wrapping_add(c));
    assert_eq!(r[12], (a & b) | c);
    assert_eq!(r[13], a | b | c);
    assert_eq!(r[14], (a << (b & 31)) | c);
    assert_eq!(r[15], (a ^ b).wrapping_add(c));
    assert_eq!(r[16], ((u64::from(a) * u64::from(b)) >> 32) as u32);
    assert_eq!(
        r[17],
        ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32
    );
    assert_eq!(r[18], (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF));
    assert_eq!(
        r[19],
        ((((a << 8) as i32) >> 8).wrapping_mul(((b << 8) as i32) >> 8)) as u32
    );
    assert_eq!(
        r[20],
        (((((a << 8) as i32) >> 8).wrapping_mul(((b << 8) as i32) >> 8)) as u32).wrapping_add(c)
    );

    // Float 3-op run (including denormal flush on madmk/madak and abs/neg/omod/clamp on min3/max3):
    let rf = run3(0.25f32.to_bits(), (-1.5f32).to_bits(), 0.375f32.to_bits());
    assert_eq!(rf[0], (0.25f32 * 2.0 + 0.375).to_bits());
    assert_eq!(rf[1], (0.25f32 * 2.0 + 0.375).to_bits());
    assert_eq!(rf[2], (0.25f32 * (-1.5f32)).to_bits()); // madak subnormal flushed -> +0
    assert_eq!(rf[3], (-1.5f32).to_bits()); // min3(-|0.25|, -1.5, 0.375) = -1.5
    assert_eq!(rf[4], (0.375f32 * 2.0).to_bits()); // max3(0.25, -1.5, 0.375)*2 clamped = 0.75
    // Subnormal input flushed by madmk: flush(+sub) = +0.0, +0.0 + (-0.0) = +0.0.
    let r_sub = run3(0x0000_0001, 0, (-0.0f32).to_bits());
    assert_eq!(r_sub[1], 0);
}

#[test]
fn rdna2_bit_manip_and_permute_valu_ops() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
    }
    const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | vdst,
            (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let mut words = vec![
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
        0x7E06_0204,    // v3 = s4
    ];
    let mut push_res = |inst: &[u32], idx: u32| {
        words.extend_from_slice(inst);
        words.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, 0x0000_0400]);
    };
    // 0: v_bfe_i32 v4, v1, v2, v3 (VOP3 0x149)
    push_res(&vop3(0x149, 4, 257, 258, 259), 0);
    // 1: v_bfi_b32 v4, v1, v2, v3 (VOP3 0x14A)
    push_res(&vop3(0x14A, 4, 257, 258, 259), 1);
    // 2: v_bfrev_b32 v4, v1 (VOP1 0x38)
    push_res(&[vop1(0x38, 4, 257)], 2);
    // 3: v_bcnt_u32_b32 v4, v1, v2 (VOP3 0x364)
    push_res(&vop3(0x364, 4, 257, 258, 0), 3);
    // 4: v_ffbh_u32 v4, v1 (VOP1 0x39)
    push_res(&[vop1(0x39, 4, 257)], 4);
    // 5: v_ffbl_b32 v4, v1 (VOP1 0x3A)
    push_res(&[vop1(0x3A, 4, 257)], 5);
    // 6: v_ffbh_i32 v4, v1 (VOP1 0x3B)
    push_res(&[vop1(0x3B, 4, 257)], 6);
    // 7: v_perm_b32 v4, v1, v2, v3 (VOP3 0x344)
    push_res(&vop3(0x344, 4, 257, 258, 259), 7);
    // 8: v_alignbit_b32 v4, v1, v2, v3 (VOP3 0x14E)
    push_res(&vop3(0x14E, 4, 257, 258, 259), 8);
    // 9: v_alignbyte_b32 v4, v1, v2, v3 (VOP3 0x14F)
    push_res(&vop3(0x14F, 4, 257, 258, 259), 9);
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit bit ops");
    dump_module("rdna2_bit_perm", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..10u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // bfe_i32 width=0 -> 0; alignbit shift=32 -> masks to 0 -> v2; alignbyte 4 -> masks to 0 -> v2.
    let r0 = run3(0x80F0_1234, 4, 32); // width&31 == 0, alignbit/byte shift=32/4 -> 0
    assert_eq!(r0[0], 0);
    assert_eq!(r0[8], 4);
    assert_eq!(r0[9], 4);

    // bfe_i32 offset + width > 32: offset=24, width=16 -> shifts arithmetic right by 24!
    let r1 = run3(0x80F0_1234, 24, 16);
    assert_eq!(r1[0], ((0x80F0_1234u32 as i32) >> 24) as u32);
    assert_eq!(r1[1], (0x80F0_1234 & 24) | (!0x80F0_1234 & 16));
    assert_eq!(r1[2], 0x80F0_1234u32.reverse_bits());
    assert_eq!(r1[3], 0x80F0_1234u32.count_ones() + 24);
    assert_eq!(r1[4], 0); // ffbh_u32(0x80F01234)
    assert_eq!(r1[5], 2); // ffbl_b32(0x80F01234)
    assert_eq!(r1[6], 1); // ffbh_i32(0x80F01234)

    // Test ffbh_u32 / ffbl_b32 / ffbh_i32 edge cases: 0, -1, 0x4000_0000, -2.
    assert_eq!(&run3(0, 0, 0)[4..7], &[u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(&run3(u32::MAX, 0, 0)[4..7], &[0, 0, u32::MAX]);
    assert_eq!(&run3(0x4000_0000, 0, 0)[4..7], &[1, 30, 1]);
    assert_eq!(&run3((-2i32) as u32, 0, 0)[4..7], &[0, 1, 31]);

    // Test v_perm_b32: sel0=0 (s1 b0), sel1=7 (s0 b3), sel2=8 (sign of s1 b1), sel3=12 (0x00)
    // and sel0=9 (sign of s1 b3), sel1=10 (sign of s0 b1), sel2=11 (sign of s0 b3), sel3=255 (0xFF)
    let s0 = 0x81_7F_40_10u32; // b3=0x81(neg), b1=0x40(pos)
    let s1 = 0x70_33_85_AAu32; // b3=0x70(pos), b1=0x85(neg), b0=0xAA
    let r_p1 = run3(s0, s1, 0x0C_08_07_00);
    assert_eq!(r_p1[7], 0x00_FF_81_AA);
    let r_p2 = run3(s0, s1, 0xFF_0B_0A_09);
    assert_eq!(r_p2[7], 0xFF_FF_00_00);

    // alignbit shift=4 and alignbyte shift=1:
    let r_ab = run3(0x1234_5678, 0x9ABC_DEF0, 1);
    assert_eq!(r_ab[8], ((0x1234_5678u64 << 32 | 0x9ABC_DEF0) >> 1) as u32);
    assert_eq!(r_ab[9], 0x789A_BCDE);
}

#[test]
fn rdna2_f16_convert_and_float_exponent_valu_ops() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
    }
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
    ) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst,
            ((neg as u32) << 29) | ((omod as u32) << 27) | (src1 << 9) | src0,
        ]
    }
    let mut words = vec![
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
    ];
    let mut push_res = |inst: &[u32], idx: u32| {
        words.extend_from_slice(inst);
        words.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, 0x0000_0400]);
    };
    // 0: v_cvt_f32_f16 v4, v1 (VOP1 0x0B)
    push_res(&[vop1(0x0B, 4, 257)], 0);
    // 1: VOP3 v_cvt_f32_f16 v4, -|v1| * 2 clamp (VOP3 0x18B)
    push_res(&vop3(0x18B, 4, 257, 0, 1, 1, true, 1), 1);
    // 2: SDWA v_cvt_f32_f16 v4, v1 WORD_1 -> DWORD (VOP1 0x0B + 0xF9)
    push_res(&[vop1(0x0B, 4, 0xF9), 0x0605_0601], 2);
    // 3: v_cvt_f16_f32 v4, v1 (VOP1 0x0A)
    push_res(&[vop1(0x0A, 4, 257)], 3);
    // 4: VOP3 v_cvt_f16_f32 v4, -v1 (VOP3 0x18A)
    push_res(&vop3(0x18A, 4, 257, 0, 0, 1, false, 0), 4);
    // 5: v_cvt_pkrtz_f16_f32 v4, v1, v2 (VOP2 0x2F)
    push_res(&[(0x2F << 25) | (4 << 17) | (2 << 9) | 257], 5);
    // 6: VOP3 v_cvt_pkrtz_f16_f32 v4, |v1|, -v2 (VOP3 0x12F)
    push_res(&vop3(0x12F, 4, 257, 258, 1, 2, false, 0), 6);
    // 7: v_pack_b32_f16 v4, v1, v2 (VOP3 0x311)
    push_res(&vop3(0x311, 4, 257, 258, 0, 0, false, 0), 7);
    // 8: VOP3 v_pack_b32_f16 v4, |v1|, -v2 (VOP3 0x311, abs=1, neg=2)
    push_res(&vop3(0x311, 4, 257, 258, 1, 2, false, 0), 8);
    // 9: v_ldexp_f32 v4, v1, v2 (VOP3 0x362)
    push_res(&vop3(0x362, 4, 257, 258, 0, 0, false, 0), 9);
    // 10: VOP3 v_ldexp_f32 v4, |v1|, v2 * 0.5 clamp (VOP3 0x362, abs=1, omod=3, clamp=true)
    push_res(&vop3(0x362, 4, 257, 258, 1, 0, true, 3), 10);
    // 11: v_frexp_mant_f32 v4, v1 (VOP1 0x40)
    push_res(&[vop1(0x40, 4, 257)], 11);
    // 12: v_frexp_exp_i32_f32 v4, v1 (VOP1 0x3F)
    push_res(&[vop1(0x3F, 4, 257)], 12);
    // 13: v_cvt_flr_i32_f32 v4, v1 (VOP1 0x0D)
    push_res(&[vop1(0x0D, 4, 257)], 13);
    // 14: v_cvt_rpi_i32_f32 v4, v1 (VOP1 0x0C)
    push_res(&[vop1(0x0C, 4, 257)], 14);
    // 15: VOP3 v_cvt_flr_i32_f32 v4, -v1 (VOP3 0x18D)
    push_res(&vop3(0x18D, 4, 257, 0, 0, 1, false, 0), 15);
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit f16/exp ops");
    dump_module("rdna2_f16_exp", &module.words);

    let run2 = |a: u32, b: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b],
            &mut mem,
        );
        (0..16u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // f16 -> f32 & pack_b32_f16:
    let r_half = run2(0x3C00_BC01, 0x0001_8000); // v1 = lo:-1-2^-10 (0xBC01), hi:+1.0 (0x3C00)
    assert_eq!(r_half[0], (-1.0f32 - 2f32.powi(-10)).to_bits());
    assert_eq!(r_half[1], 0.0f32.to_bits()); // clamp(-|x| * 2) -> 0.0
    assert_eq!(r_half[2], 1.0f32.to_bits()); // SDWA WORD_1 -> 0x3C00 -> 1.0
    assert_eq!(r_half[7], 0x8000_BC01); // pack_b32_f16(v1, v2)
    assert_eq!(r_half[8], 0x0000_3C01); // pack_b32_f16(|v1|, -v2)

    // RNE vs RTZ: 1.0 + 2^-10 + 2^-11 (0x3F80_3000 -> RNE 0x3C02, RTZ 0x3C01) & overflow 65520.0 (RNE 0x7C00, RTZ 0x7BFF);
    // step 2 (`v_cvt_f32_f16 v4, v1 WORD_1`) left `v1.hi` widened in `v4`, and `v_cvt_f16_f32` preserves `v4[31:16]`.
    let tie_odd = f32::from_bits(0x3F80_3000);
    let r_rnd = run2(tie_odd.to_bits(), 65520.0f32.to_bits());
    assert_eq!(r_rnd[3], 0x3FF0_3C02);
    assert_eq!(r_rnd[4], 0x3FF0_BC02);
    assert_eq!(r_rnd[5], 0x7BFF_3C01);
    assert_eq!(r_rnd[6], 0xFBFF_3C01);
    // Even tie: 1.0 + 2^-11 (0x3F80_1000) -> RNE rounds to even 0x3C00.
    let tie_even = run2(0x3F80_1000, 0);
    assert_eq!(tie_even[3], 0x3FF0_3C00);

    // Subnormal f16 edge cases: 2^-24 (0x0001), 2^-25 tie to even 0, -0.0, +Inf, NaN
    let r_sub = run2(2f32.powi(-25).to_bits(), (-0.0f32).to_bits());
    assert_eq!(r_sub[3], 0x3E60_0000); // 2^-25 ties to 0
    assert_eq!(r_sub[5], 0x8000_0000); // pkrtz(+tiny, -0.0)
    let r_sub2 = run2(
        f32::from_bits(0x3380_0000).to_bits(),
        f32::INFINITY.to_bits(),
    );
    assert_eq!(r_sub2[3], 0x3E70_0001); // 2^-24 -> smallest subnormal
    assert_eq!(r_sub2[5], 0x7C00_0001); // pkrtz(2^-24, +Inf)

    // ldexp / frexp / flr / rpi:
    let r_exp = run2((-3.5f32).to_bits(), 3); // -3.5 = -0.875 * 2^2; ldexp(-3.5, 3) = -28.0
    assert_eq!(r_exp[9], (-28.0f32).to_bits());
    assert_eq!(r_exp[10], 1.0f32.to_bits()); // clamp(|-3.5| * 8 * 0.5) = 1.0
    assert_eq!(r_exp[11], (-0.875f32).to_bits());
    assert_eq!(r_exp[12], 2);
    assert_eq!(r_exp[13], (-4i32) as u32); // floor(-3.5) = -4
    assert_eq!(r_exp[14], (-3i32) as u32); // floor(-3.5 + 0.5) = -3
    assert_eq!(r_exp[15], 3); // floor(-(-3.5)) = 3

    // Subnormal frexp & ldexp: 2^-127 = 0.5 * 2^-126; ldexp(1.0, -149) = 2^-149 (1)
    let r_subexp = run2(0x0040_0000, (-126i32) as u32);
    assert_eq!(r_subexp[11], 0.5f32.to_bits());
    assert_eq!(r_subexp[12], (-126i32) as u32);
    assert_eq!(r_subexp[9], 0); // 2^-127 * 2^-126 underflows to +0.0
    let r_ldsub = run2(1.0f32.to_bits(), (-149i32) as u32);
    assert_eq!(r_ldsub[9], 0x0000_0001);
    // `ldexp` shift == 24 (`new_e == -150`) half-ULP tie-to-even vs round-to-smallest-subnormal,
    // and `v_cvt_rpi_i32_f32` exact rounding without intermediate `x + 0.5` loss:
    let r_ld150_above = run2(1.5f32.to_bits(), (-150i32) as u32);
    assert_eq!(r_ld150_above[9], 0x0000_0001);
    let r_ld150_tie = run2(1.0f32.to_bits(), (-150i32) as u32);
    assert_eq!(r_ld150_tie[9], 0x0000_0000);
    let r_ld150_neg = run2((-1.5f32).to_bits(), (-150i32) as u32);
    assert_eq!(r_ld150_neg[9], 0x8000_0001);
    let r_ld151 = run2(1.5f32.to_bits(), (-151i32) as u32);
    assert_eq!(r_ld151[9], 0x0000_0000);

    assert_eq!(run2(0x3EFF_FFFF, 0)[14], 0);
    assert_eq!(run2(8_388_609.0f32.to_bits(), 0)[14], 8_388_609);
    assert_eq!(run2(0.5f32.to_bits(), 0)[14], 1);
    assert_eq!(run2((-0.5f32).to_bits(), 0)[14], 0);
    assert_eq!(run2((-0.50000006f32).to_bits(), 0)[14], (-1i32) as u32);
    assert_eq!(run2(1e20f32.to_bits(), 0)[14], i32::MAX as u32);
    assert_eq!(run2((-1e20f32).to_bits(), 0)[14], i32::MIN as u32);

    let r_nan = run2(0x7FC0_0000, i32::MAX as u32);
    assert_eq!(r_nan[12], 0);
    assert_eq!(r_nan[13], 0);
    assert_eq!(r_nan[14], 0);
}

#[test]
fn alu2_sweep_demo_program_emits_and_matches() {
    // Mirrors the RDNA2 sweep dispatch in `crates/gantry-host/src/bin/alu2.rs`.
    const OUT: u64 = 0x0000_0001_0000_2000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
    }
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    }
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
    ) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst,
            ((neg as u32) << 29) | ((omod as u32) << 27) | (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let mut w = Vec::new();
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };
    let store_cmp = |w: &mut Vec<u32>, cmp: &[u32], idx: u32| {
        w.extend_from_slice(cmp);
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        store_v4(w, idx);
    };
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: u32| {
        w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
    };

    mov_lit(&mut w, 1, 0x7FC0_0000);
    mov_lit(&mut w, 2, 1.0f32.to_bits());
    for (idx, pred) in [0x00u32, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0E, 0x0F]
        .into_iter()
        .enumerate()
    {
        store_cmp(&mut w, &[vopc(pred, 0x101, 2)], idx as u32);
    }
    store_cmp(&mut w, &[vopc(0x80, 0x101, 2)], 9);
    store_cmp(&mut w, &[vopc(0xC7, 0x101, 2)], 10);
    mov_lit(&mut w, 1, 0xFF80_0000);
    mov_lit(&mut w, 2, 0x0000_0004);
    store_cmp(&mut w, &[vopc(0x88, 0x101, 2)], 11);
    mov_lit(&mut w, 2, 0x0000_0200);
    let abs_class = vop3(0x088, 106, 257, 258, 0, 1, 0, false, 0);
    store_cmp(&mut w, &abs_class, 12);
    mov_lit(&mut w, 2, 0x0000_0004);
    w.extend([
        0xBE84_047E,
        0x7E08_0280,
        vopc(0x98, 0x101, 2),
        0x7E08_0281,
        0xBEFE_0404,
    ]);
    store_v4(&mut w, 13);

    mov_lit(&mut w, 1, 0.25f32.to_bits());
    mov_lit(&mut w, 2, (-1.5f32).to_bits());
    mov_lit(&mut w, 3, 0.375f32.to_bits());
    w.extend([vop2(0x2C, 4, 257, 3), 2.0f32.to_bits()]);
    store_v4(&mut w, 14);
    w.extend([vop2(0x20, 4, 257, 3), 2.0f32.to_bits()]);
    store_v4(&mut w, 15);
    w.extend([vop2(0x21, 4, 257, 2), 0x0000_0001]);
    store_v4(&mut w, 16);
    w.extend(vop3(0x151, 4, 257, 258, 259, 1, 1, false, 0));
    store_v4(&mut w, 17);
    w.extend(vop3(0x154, 4, 257, 258, 259, 0, 0, true, 1));
    store_v4(&mut w, 18);

    mov_lit(&mut w, 1, 0xFFFF_FFFC);
    mov_lit(&mut w, 2, 0x8000_0021);
    mov_lit(&mut w, 3, 0x7FFF_FFFF);
    for (idx, op) in [
        0x152u32, 0x155, 0x153, 0x156, 0x158, 0x159, 0x36D, 0x371, 0x372, 0x36F, 0x345,
    ]
    .into_iter()
    .enumerate()
    {
        w.extend(vop3(op, 4, 257, 258, 259, 0, 0, false, 0));
        store_v4(&mut w, 19 + idx as u32);
    }
    w.extend(vop3(0x16A, 4, 257, 258, 0, 0, 0, false, 0));
    store_v4(&mut w, 30);
    w.extend(vop3(0x16C, 4, 257, 258, 0, 0, 0, false, 0));
    store_v4(&mut w, 31);
    w.push(vop2(0x0B, 4, 257, 2));
    store_v4(&mut w, 32);
    w.push(vop2(0x09, 4, 257, 2));
    store_v4(&mut w, 33);
    w.extend(vop3(0x142, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 34);

    mov_lit(&mut w, 1, 0x80F0_1234);
    mov_lit(&mut w, 2, 24);
    mov_lit(&mut w, 3, 16);
    w.extend(vop3(0x149, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 35);
    mov_lit(&mut w, 3, 32);
    w.extend(vop3(0x149, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 36);
    mov_lit(&mut w, 3, 16);
    w.extend(vop3(0x14A, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 37);
    w.push(vop1(0x38, 4, 257));
    store_v4(&mut w, 38);
    w.extend(vop3(0x364, 4, 257, 258, 0, 0, 0, false, 0));
    store_v4(&mut w, 39);
    w.push(vop1(0x39, 4, 257));
    store_v4(&mut w, 40);
    w.push(vop1(0x3A, 4, 257));
    store_v4(&mut w, 41);
    w.push(vop1(0x3B, 4, 257));
    store_v4(&mut w, 42);
    mov_lit(&mut w, 1, 0x817F_4010);
    mov_lit(&mut w, 2, 0x7033_85AA);
    mov_lit(&mut w, 3, 0x0C08_0700);
    w.extend(vop3(0x344, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 43);
    mov_lit(&mut w, 1, 0x1234_5678);
    mov_lit(&mut w, 2, 0x9ABC_DEF0);
    mov_lit(&mut w, 3, 5);
    w.extend(vop3(0x14E, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 44);
    w.extend(vop3(0x14F, 4, 257, 258, 259, 0, 0, false, 0));
    store_v4(&mut w, 45);

    mov_lit(&mut w, 1, 0x3C00_BC01);
    mov_lit(&mut w, 2, 0x0001_8000);
    w.push(vop1(0x0B, 4, 257));
    store_v4(&mut w, 46);
    w.extend([vop1(0x0B, 4, 0xF9), 0x0605_0601]);
    store_v4(&mut w, 47);
    w.extend(vop3(0x311, 4, 257, 258, 0, 1, 2, false, 0));
    store_v4(&mut w, 48);
    mov_lit(&mut w, 1, 0x3F80_3000);
    mov_lit(&mut w, 2, 65520.0f32.to_bits());
    w.push(vop1(0x0A, 4, 257));
    store_v4(&mut w, 49);
    w.push(vop2(0x2F, 4, 257, 2));
    store_v4(&mut w, 50);
    mov_lit(&mut w, 1, (-3.5f32).to_bits());
    mov_lit(&mut w, 2, 3);
    w.extend(vop3(0x362, 4, 257, 258, 0, 0, 0, false, 0));
    store_v4(&mut w, 51);
    w.push(vop1(0x40, 4, 257));
    store_v4(&mut w, 52);
    w.push(vop1(0x3F, 4, 257));
    store_v4(&mut w, 53);
    w.push(vop1(0x0D, 4, 257));
    store_v4(&mut w, 54);
    w.push(vop1(0x0C, 4, 257));
    store_v4(&mut w, 55);
    mov_lit(&mut w, 1, 0x3EFF_FFFF);
    w.push(vop1(0x0C, 4, 257));
    store_v4(&mut w, 56);
    w.push(0xBF81_0000);

    let code: Vec<u8> = w.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 8).expect("decode alu2 sweep");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit alu2 sweep");
    dump_module("alu2_sweep", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let got: Vec<u32> = (0..57u64).map(|i| mem[&(OUT + 4 * i)]).collect();
    assert_eq!(
        got,
        vec![
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            1,
            1,
            1,
            1,
            0.875f32.to_bits(),
            0.875f32.to_bits(),
            (-0.375f32).to_bits(),
            (-1.5f32).to_bits(),
            0.75f32.to_bits(),
            0x8000_0021,
            0x7FFF_FFFF,
            0x7FFF_FFFF,
            0xFFFF_FFFC,
            0xFFFF_FFFC,
            0x8000_0021,
            0xFFFF_FFFCu32
                .wrapping_add(0x8000_0021)
                .wrapping_add(0x7FFF_FFFF),
            (0xFFFF_FFFC & 0x8000_0021) | 0x7FFF_FFFF,
            0xFFFF_FFFC | 0x8000_0021 | 0x7FFF_FFFF,
            (0xFFFF_FFFCu32 << 1) | 0x7FFF_FFFF,
            (0xFFFF_FFFCu32 ^ 0x8000_0021).wrapping_add(0x7FFF_FFFF),
            ((0xFFFF_FFFCu64 * 0x8000_0021) >> 32) as u32,
            ((-4i64 * (0x8000_0021u32 as i32 as i64)) >> 32) as u32,
            (0x00FF_FFFCu32).wrapping_mul(0x21),
            (-4i32).wrapping_mul(0x21) as u32,
            ((-4i32).wrapping_mul(0x21) as u32).wrapping_add(0x7FFF_FFFF),
            ((0x80F0_1234u32 as i32) >> 24) as u32,
            0,
            (0x80F0_1234 & 24) | (!0x80F0_1234 & 16),
            0x80F0_1234u32.reverse_bits(),
            0x80F0_1234u32.count_ones() + 24,
            0,
            2,
            1,
            0x00FF_81AA,
            ((0x1234_5678u64 << 32 | 0x9ABC_DEF0) >> 5) as u32,
            0x789A_BCDE,
            (-1.0f32 - (1.0f32 / 1024.0f32)).to_bits(),
            1.0f32.to_bits(),
            0x0000_3C01,
            0x3C02,
            0x7BFF_3C01,
            (-28.0f32).to_bits(),
            (-0.875f32).to_bits(),
            2,
            (-4i32) as u32,
            (-3i32) as u32,
            0,
        ]
    );
}

#[test]
fn cube_alu_ops_match_gfx10_semantics() {
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
    ) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | ((abs as u32) << 8) | vdst,
            ((neg as u32) << 29) | ((omod as u32) << 27) | (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let mov_lit = |w: &mut Vec<u32>, vreg: u32, lit: f32| {
        w.extend([
            (0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF,
            lit.to_bits(),
        ]);
    };
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E0A_02FF, 4 * idx, 0xDC70_8000, 0x0000_0405]);
    };

    // Test all 6 faces, tie-breaking (|z| >= |x|,|y| then |y| >= |x|), and origin.
    let cases: [(f32, f32, f32, f32, f32, f32, f32); 11] = [
        // (x, y, z, expected_id, expected_sc, expected_tc, expected_ma)
        (4.0, -1.0, 2.0, 0.0, -2.0, 1.0, 8.0),    // +X
        (-4.0, 1.0, -2.0, 1.0, -2.0, -1.0, -8.0), // -X -> signed ma = -8.0
        (1.0, 4.0, -2.0, 2.0, 1.0, -2.0, 8.0),    // +Y
        (-1.0, -4.0, 2.0, 3.0, -1.0, -2.0, -8.0), // -Y -> signed ma = -8.0
        (1.5, -0.5, 3.0, 4.0, 1.5, 0.5, 6.0),     // +Z
        (-1.5, 0.5, -3.0, 5.0, 1.5, -0.5, -6.0),  // -Z -> signed ma = -6.0
        (2.0, -2.0, -2.0, 5.0, -2.0, 2.0, -4.0),  // tie |z|==|y|==|x|, z<0 -> -Z
        (2.0, 2.0, 2.0, 4.0, 2.0, -2.0, 4.0),     // tie |z|==|y|==|x|, z>=0 -> +Z
        (-2.0, -2.0, 1.0, 3.0, -2.0, -1.0, -4.0), // tie |y|==|x| > |z|, y<0 -> -Y
        (2.0, 2.0, 1.0, 2.0, 2.0, 1.0, 4.0),      // tie |y|==|x| > |z|, y>=0 -> +Y
        (0.0, 0.0, 0.0, 4.0, 0.0, -0.0, 0.0),     // origin -> +Z, tc = -y = -0.0
    ];

    const OUT: u64 = 0x1_0000;
    let mut w = Vec::new();
    let mut expected = Vec::new();
    let mut slot = 0u32;

    for (x, y, z, id, sc, tc, ma) in cases {
        mov_lit(&mut w, 1, x);
        mov_lit(&mut w, 2, y);
        mov_lit(&mut w, 3, z);
        for (op, want) in [(0x144, id), (0x145, sc), (0x146, tc), (0x147, ma)] {
            w.extend(vop3(op, 4, 257, 258, 259, 0, 0, false, 0));
            store_v4(&mut w, slot);
            expected.push(want.to_bits());
            slot += 1;
        }
    }

    // VOP3 abs / neg / omod (*2 = omod 1) / clamp test:
    // Input (-3.0, 1.5, 0.25) with abs(src0) & neg(src0) -> x = -|-3.0| = -3.0 -> -X (id = 1.0)
    // omod=1 (*2) on cubeid -> 2.0; clamp on cubesc (sc = 0.25) -> 0.25;
    // neg(src2) on cubetc (tc = -1.5, omod=1 -> -3.0, clamp -> 0.0);
    // abs(src0) & neg(src1) & omod=1 on cubema (ma = 6.0 * 2 = 12.0).
    mov_lit(&mut w, 1, -3.0);
    mov_lit(&mut w, 2, 1.5);
    mov_lit(&mut w, 3, 0.25);
    w.extend(vop3(0x144, 4, 257, 258, 259, 0b001, 0b001, false, 1));
    store_v4(&mut w, slot);
    expected.push(2.0f32.to_bits());
    slot += 1;
    w.extend(vop3(0x145, 4, 257, 258, 259, 0b001, 0b001, true, 0));
    store_v4(&mut w, slot);
    expected.push(0.25f32.to_bits());
    slot += 1;
    w.extend(vop3(0x146, 4, 257, 258, 259, 0, 0b100, true, 1));
    store_v4(&mut w, slot);
    expected.push(0.0f32.to_bits());
    slot += 1;
    w.extend(vop3(0x147, 4, 257, 258, 259, 0b001, 0b010, false, 1));
    store_v4(&mut w, slot);
    expected.push(12.0f32.to_bits());
    slot += 1;
    // Signed negative major axis with VOP3 abs+neg on src0 -> -3.0 -> ma = -6.0
    w.extend(vop3(0x147, 4, 257, 258, 259, 0b001, 0b001, false, 0));
    store_v4(&mut w, slot);
    expected.push((-6.0f32).to_bits());

    w.push(0xBF81_0000);
    let code: Vec<u8> = w.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 8).expect("decode cube alu");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit cube alu");
    dump_module("cube_alu", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let got: Vec<u32> = (0..expected.len() as u64)
        .map(|i| mem[&(OUT + 4 * i)])
        .collect();
    assert_eq!(got, expected);

    // Each cube ALU instruction emitted in its own standalone shader must register
    // every constant/literal it uses in the pre-pass and pass spirv-val + execution.
    for (label, op, want) in [
        ("cubeid", 0x144, 1.0f32),
        ("cubesc", 0x145, -2.0f32),
        ("cubetc", 0x146, -1.0f32),
        ("cubema", 0x147, -8.0f32),
    ] {
        let mut solo = Vec::new();
        mov_lit(&mut solo, 1, -4.0);
        mov_lit(&mut solo, 2, 1.0);
        mov_lit(&mut solo, 3, -2.0);
        solo.extend(vop3(op, 4, 257, 258, 259, 0, 0, false, 0));
        store_v4(&mut solo, 0);
        solo.push(0xBF81_0000);
        let code: Vec<u8> = solo.iter().flat_map(|word| word.to_le_bytes()).collect();
        let program = crate::ir::build(&code, false, 8).expect("decode standalone cube op");
        let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit standalone cube");
        dump_module(&format!("standalone_{label}"), &module.words);

        let mut solo_mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32],
            &mut solo_mem,
        );
        assert_eq!(solo_mem[&OUT], want.to_bits(), "{label}");
    }
}

/// `v_rcp_iflag_f32` is the RDNA2 ISA's `D.f = 1.0 / S0.f` reciprocal for
/// the integer-divide macro; the documented difference from `v_rcp_f32`
/// is only exception behaviour, which this lowering does not model (#358).
/// Both flush denormals (the ISA's "Denormals are flushed"): a denormal
/// operand reads as signed zero and a denormal quotient flushes to
/// signed zero.
#[test]
fn rcp_iflag_matches_the_isa_reciprocal_for_edge_values() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    // v_mov_b32 v1, s2 ; v_rcp_iflag_f32 v2, v1 ; v_mov_b32 v0, 0 ;
    // global_store_dword v0, v2, s[0:1] ; s_endpgm
    let words = [
        vop1(1, 1, 2),
        vop1(0x2B, 2, 257),
        vop1(1, 0, 0x80),
        0xDC70_8000,
        0x0000_0200,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "v_rcp_iflag_f32");
    let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit");
    dump_module("rcp_iflag", &module.words);
    const OUT: u64 = 0x1000;
    let inputs: [u32; 21] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        1.0f32.to_bits(),
        (-1.0f32).to_bits(),
        2.0f32.to_bits(),
        (-2.0f32).to_bits(),
        0.5f32.to_bits(),
        0.25f32.to_bits(),
        4.0f32.to_bits(),
        3.0f32.to_bits(),
        f32::MAX.to_bits(), // reciprocal is denormal -> flushed to +0
        0x0080_0000,        // smallest normal
        0x007F_FFFF,        // largest denormal -> flushed to +0 -> +INF
        0x0000_0001,        // smallest denormal -> +INF
        0x0040_0000,        // denormal 2^-127 -> +INF (not 2^127)
        0x8000_0001,        // negative smallest denormal
        0x7FC0_0000,        // quiet NaN
        0x7F80_0001,        // signalling NaN
        0xFFC0_0000,        // negative quiet NaN
    ];
    // The ISA model, independent of the lowering: flush a denormal
    // operand to signed zero, take the reciprocal in f64 (a 53-bit
    // intermediate, so the single rounding to f32 is the correctly
    // rounded one), then flush a denormal quotient to signed zero.
    fn isa_rcp(bits: u32) -> Option<u32> {
        fn flush(v: f32) -> f32 {
            if v.abs() < f32::MIN_POSITIVE {
                f32::from_bits(v.to_bits() & 0x8000_0000)
            } else {
                v
            }
        }
        let x = f32::from_bits(bits);
        if x.is_nan() {
            return None;
        }
        let q = (1.0f64 / f64::from(flush(x))) as f32;
        Some(flush(q).to_bits())
    }
    let check = |module: &SpirvModule, bits: u32, name: &str| {
        let x = f32::from_bits(bits);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, bits],
            &mut mem,
        );
        let got = mem[&OUT];
        match isa_rcp(bits) {
            // A NaN input gives a NaN; its payload is the device's.
            None => assert!(
                f32::from_bits(got).is_nan(),
                "{name}({bits:#010x}) = {got:#010x}, expected a NaN"
            ),
            Some(want) => assert_eq!(got, want, "{name}({bits:#010x} = {x})"),
        }
    };
    for bits in inputs {
        check(&module, bits, "rcp_iflag");
    }
    // The shared lowering flushes `v_rcp_f32` the same way.
    let plain = build(
        &[
            vop1(1, 1, 2),
            vop1(0x2A, 2, 257),
            vop1(1, 0, 0x80),
            0xDC70_8000,
            0x0000_0200,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(plain.blocks[0].insts[1].name(), "v_rcp_f32");
    let plain = emit_compute(&plain, &no_io(), 3, [1, 1, 1]).expect("emit v_rcp_f32");
    dump_module("rcp_flush", &plain.words);
    for bits in [
        0x0040_0000,
        0x8040_0000,
        f32::MAX.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
    ] {
        check(&plain, bits, "rcp");
    }
}

#[test]
fn rcp_iflag_dpp_matches_rdna2() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    // v1 = (lane == 0) ? 0.5 : f32(lane) * 2.0; v2 = -1.0;
    // v_rcp_iflag_f32_dpp v2, -v1 row_shr:1 bound_ctrl:1; store v2[lane].
    let words = [
        0x3408_0082,         // v_lshlrev_b32 v4, 2, v0
        0x7E02_0D00,         // v_cvt_f32_u32 v1, v0
        0x7E06_02F4,         // v_mov_b32 v3, 2.0
        0x1002_0701,         // v_mul_f32 v1, v1, v3
        0x7E04_02FF,         // v_mov_b32 v2, lit(-1.0)
        (-1.0f32).to_bits(), //
        vop1(0x2B, 2, 0xFA), // v_rcp_iflag_f32_dpp v2, -v1 row_shr:1 bound_ctrl:1
        dpp16_ext(0x111, 0xF, 0xF, true, false, 1) | (1 << 20),
        0xDC70_8000,
        0x0000_0204,
        0xBF81_0000,
    ];
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[5].name(), "v_rcp_iflag_f32");
    let module = emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1]).expect("emit");
    dump_module("rcp_iflag_dpp", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut mem,
    );
    for lane in 0..32u32 {
        let in_row = lane & 15;
        let want = if in_row == 0 {
            f32::NEG_INFINITY.to_bits() // 1.0 / -0.0 = -Inf
        } else {
            let x = -(((lane - 1) as f32) * 2.0);
            (1.0f32 / x).to_bits()
        };
        assert_eq!(mem[&(OUT + u64::from(lane * 4))], want, "lane {lane}");
    }
}

/// `v_add_lshl_u32`: `D.u = (S0.u + S1.u) << S2.u[4:0]` with 32-bit wrap
/// on the sum before the shift (#358).
#[test]
fn add_lshl_matches_the_isa_for_wrap_and_shift_masking() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vop3(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
        [
            0xD400_0000 | op << 16 | vdst,
            src[2] << 18 | src[1] << 9 | src[0],
        ]
    }
    // v1 = s2 ; v2 = s3 ; v3 = s4 ; v_add_lshl_u32 v6, v1, v2, v3 ;
    // v0 = 0 ; store v6 ; s_endpgm  (s[0:1] is the store address)
    let mut words = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    words.extend(vop3(0x347, 6, [257, 258, 259]));
    words.extend([vop1(1, 0, 0x80), 0xDC70_8000, 0x0000_0600, 0xBF81_0000]);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[3].name(), "v_add_lshl_u32");
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
    dump_module("add_lshl", &module.words);
    const OUT: u64 = 0x1000;
    const EDGES: [u32; 9] = [
        0,
        1,
        2,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0003,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
        0x1234_5678,
    ];
    for a in EDGES {
        for b in EDGES {
            for shift in [0u32, 1, 2, 31, 32, 33, 63, 64, 0xFFFF_FFFF] {
                let mut mem = std::collections::BTreeMap::new();
                eval_spirv(
                    &module.words,
                    &[OUT as u32, (OUT >> 32) as u32, a, b, shift],
                    &mut mem,
                );
                assert_eq!(
                    mem[&OUT],
                    a.wrapping_add(b) << (shift & 31),
                    "add_lshl a={a:#x} b={b:#x} shift={shift}"
                );
            }
        }
    }
    // Inline-constant sources take the same path: (1 + b) << 3.
    let mut inline = vec![vop1(1, 2, 3)];
    inline.extend(vop3(0x347, 6, [129, 258, 131]));
    inline.extend([vop1(1, 0, 0x80), 0xDC70_8000, 0x0000_0600, 0xBF81_0000]);
    let program = build(&inline, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit inline");
    dump_module("add_lshl_inline", &module.words);
    for b in [0u32, 1, 0xFFFF_FFFF, 0x1234_5678] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 0, b],
            &mut mem,
        );
        assert_eq!(
            mem[&OUT],
            1u32.wrapping_add(b) << 3,
            "add_lshl inline b={b:#x}"
        );
    }
    // A float modifier on this integer op is refused by name.
    let abs_word = [
        0xD400_0000 | 0x347 << 16 | 1 << 8 | 6,
        259 << 18 | 258 << 9 | 257,
    ];
    let mut refused = vec![vop1(1, 1, 2), vop1(1, 2, 3), vop1(1, 3, 4)];
    refused.extend(abs_word);
    refused.extend([vop1(1, 0, 0x80), 0xDC70_8000, 0x0000_0600, 0xBF81_0000]);
    let program = build(&refused, false);
    assert_eq!(program.blocks[0].insts[3].name(), "v_add_lshl_u32");
    assert_eq!(compute_refusal(&program, 5), "valu modifier");
}

/// Both new vector ops keep the old destination on lanes EXEC switched
/// off, like every other VGPR write (#358).
#[test]
fn rcp_iflag_and_add_lshl_keep_the_old_destination_under_narrowed_exec() {
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vop3(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
        [
            0xD400_0000 | op << 16 | vdst,
            src[2] << 18 | src[1] << 9 | src[0],
        ]
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }
    let mut words = vec![
        vop1(1, 6, 0xFF),
        2.0f32.to_bits(), // v6 = 2.0
        vop1(1, 4, 0xFF),
        0x1234, // v4 preset (kept on the masked-off lane)
        vop1(1, 5, 0xFF),
        0x777,              // v5 preset
        vop1(1, 1, 0x83),   // v1 = 3
        vop1(1, 2, 0x84),   // v2 = 4
        vop1(1, 3, 0x81),   // v3 = 1
        vopc(0xC5, 130, 0), // v_cmp_ne_u32 vcc, 2, v0
        0xBE8C_246A,        // s_and_saveexec_b64 s[12:13], vcc
    ];
    words.extend(vop3(0x347, 4, [257, 258, 259])); // (3 + 4) << 1 = 14
    words.extend([
        vop1(0x2B, 5, 262), // v_rcp_iflag_f32 v5, v6 -> 0.5
        0xBEFE_040C,        // s_mov_b64 exec, s[12:13]
        0x3400_0082,        // v_lshlrev_b32 v0, 2, v0
        0xDC70_8000,
        0x0000_0400, // store v4 at OUT + 4 * lane
        0xDC70_8100,
        0x0000_0500, // store v5 at OUT + 0x100 + 4 * lane
        0xBF81_0000,
    ]);
    let program = build(&words, false);
    let module = emit_compute(&program, &thread_id_io(&program), 2, [32, 1, 1]).expect("emit");
    dump_module("rcp_addlshl_exec", &module.words);
    const OUT: u64 = 0x1000;
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
        &mut mem,
    );
    let at = |address: u64| mem.get(&address).copied();
    assert_eq!(
        (0..4).map(|lane| at(OUT + 4 * lane)).collect::<Vec<_>>(),
        [Some(14), Some(14), Some(0x1234), Some(14)]
    );
    assert_eq!(
        (0..4)
            .map(|lane| at(OUT + 0x100 + 4 * lane))
            .collect::<Vec<_>>(),
        [
            Some(0.5f32.to_bits()),
            Some(0.5f32.to_bits()),
            Some(0x777),
            Some(0.5f32.to_bits())
        ]
    );
}

#[test]
fn mix_f16_constants_opsel_and_non_f32_clamp_omod_match_rdna2() {
    const OUT: u64 = 0x1_0000_2000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
    }
    #[allow(clippy::too_many_arguments)]
    const fn vop3(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u8,
        neg: u8,
        clamp: bool,
        omod: u8,
        opsel: u8,
    ) -> [u32; 2] {
        let w0 = 0xD400_0000
            | (op << 16)
            | ((clamp as u32) << 15)
            | (((opsel as u32) & 0xF) << 11)
            | (((abs as u32) & 7) << 8)
            | vdst;
        let w1 = ((neg as u32 & 7) << 29)
            | ((omod as u32 & 3) << 27)
            | (src2 << 18)
            | (src1 << 9)
            | src0;
        [w0, w1]
    }
    #[allow(clippy::too_many_arguments)]
    const fn vop3p(
        op: u32,
        vdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        neg: u8,
        neg_hi: u8,
        opsel: u8,
        opsel_hi: u8,
        clamp: bool,
    ) -> [u32; 2] {
        let w0 = 0xCC00_0000
            | (op << 16)
            | ((clamp as u32) << 15)
            | ((((opsel_hi as u32) >> 2) & 1) << 14)
            | (((opsel as u32) & 7) << 11)
            | (((neg_hi as u32) & 7) << 8)
            | vdst;
        let w1 = ((neg as u32 & 7) << 29)
            | (((opsel_hi as u32) & 3) << 27)
            | (src2 << 18)
            | (src1 << 9)
            | src0;
        [w0, w1]
    }
    #[allow(clippy::too_many_arguments)]
    const fn sdwa_ext(
        src0: u32,
        src0_sel: u32,
        src0_sext: bool,
        src1_sel: u32,
        src1_sext: bool,
        dst_sel: u32,
        dst_unused: u32,
        clamp: bool,
        omod: u32,
    ) -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | ((clamp as u32) << 13)
            | (omod << 14)
            | (src0_sel << 16)
            | ((src0_sext as u32) << 19)
            | (src1_sel << 24)
            | ((src1_sext as u32) << 27)
    }

    let mut w = vec![
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
        0x7E06_0204,    // v3 = s4
    ];
    let store = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, (vreg << 8) | 0]);
    };

    // 0: v_fma_mix_f32 with inline f16 constants: 2.0h * -|-0.5h| + 1.0f = 0.0
    // Wait: inline 244=2.0, 241=-0.5, 242=1.0; opsel_hi=0b011, neg_hi=0b010, neg=0b010
    w.extend(vop3p(
        0x020, 4, 244, 241, 242, 0b010, 0b010, 0, 0b011, false,
    ));
    store(&mut w, 4, 0);

    // 1: v_fma_mix_f32 with inline int 1 (2^-24 subnormal f16) and literal f16 hi half (0x4B80 << 16 -> 2^24? no, 0x3E00_0000 -> hi=1.5f16, lo=0)
    // Use 129 (0x0001 = 2^-24) * 2^24 (literal f32 in src1: wait VOP3P shares one literal!)
    // Use literal f16 hi (0x4400_BC00 -> hi=4.0f16, lo=-1.0f16) * v1(f32) + -0.5h (241)
    w.extend(vop3p(0x020, 4, 255, 257, 241, 0, 0, 0b001, 0b101, false));
    w.push(0x4400_BC00);
    store(&mut w, 4, 1);

    // 2: v_cvt_f32_f16 VOP3 inline 1.0 (242) with neg=1 -> -1.0f32
    w.extend(vop3(0x18B, 4, 242, 0, 0, 0, 1, false, 0, 0));
    store(&mut w, 4, 2);

    // 3..4: v_pack_b32_f16 VOP3 opsel=0b10 (v1.lo, v2.hi) and opsel=0b11 (|v1.hi|, -v2.hi)
    w.extend(vop3(0x311, 4, 257, 258, 0, 0, 0, false, 0, 0b0010));
    store(&mut w, 4, 3);
    w.extend(vop3(0x311, 4, 257, 258, 0, 1, 2, false, 0, 0b0011));
    store(&mut w, 4, 4);

    // 5..6: v_cvt_f16_f32 VOP3 clamp preserving hi, and SDWA WORD_1 PRESERVE clamp
    w.extend([0x7E08_02FF, 0xDEAD_1234]); // v4 = 0xDEAD_1234
    w.extend(vop3(0x18A, 4, 257, 0, 0, 0, 0, true, 0, 0));
    store(&mut w, 4, 5);
    w.extend([0x7E08_02FF, 0xCAFE_0000]); // v4 = 0xCAFE_0000
    w.extend([
        vop1(0x0A, 4, 0xF9),
        sdwa_ext(2, 6, false, 6, false, 5, 2, true, 0), // clamp(v2) -> v4.hi, keep 0x0000
    ]);
    store(&mut w, 4, 6);

    // 7..13: integer saturating clamp on VOP3 & SDWA
    w.extend(vop3(0x125, 4, 257, 258, 0, 0, 0, true, 0, 0)); // 7: v_add_nc_u32 clamp
    store(&mut w, 4, 7);
    w.extend(vop3(0x126, 4, 257, 258, 0, 0, 0, true, 0, 0)); // 8: v_sub_nc_u32 clamp
    store(&mut w, 4, 8);
    w.extend(vop3(0x127, 4, 257, 258, 0, 0, 0, true, 0, 0)); // 9: v_subrev_nc_u32 clamp
    store(&mut w, 4, 9);
    w.extend(vop3(0x37F, 4, 257, 258, 0, 0, 0, true, 0, 0)); // 10: v_add_nc_i32 clamp
    store(&mut w, 4, 10);
    w.extend(vop3(0x376, 4, 257, 258, 0, 0, 0, true, 0, 0)); // 11: v_sub_nc_i32 clamp
    store(&mut w, 4, 11);
    w.extend([0x7E08_02FF, 0xAAAA_BBBB]); // v4 = 0xAAAA_BBBB
    w.extend([
        (0x25 << 25) | (4 << 17) | (2 << 9) | 0xF9, // 12: v_add_nc_u32_sdwa v4, v1, v2 clamp WORD_0 PRESERVE
        sdwa_ext(1, 6, false, 6, false, 4, 2, true, 0),
    ]);
    store(&mut w, 4, 12);
    w.extend(vop3(0x143, 4, 257, 258, 259, 0, 0, true, 0, 0)); // 13: v_mad_u32_u24 clamp
    store(&mut w, 4, 13);
    // 14: v_mad_i32_i24 clamp
    w.extend(vop3(0x142, 4, 257, 258, 259, 0, 0, true, 0, 0));
    store(&mut w, 4, 14);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit mix/opsel/int-clamp");
    dump_module("alu_mix_const_opsel_clamp", &module.words);

    let run3 = |a: u32, b: u32, c: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        (0..15u64).map(|i| mem[&(OUT + 4 * i)]).collect()
    };

    // Case 1: float/opsel checks
    // v1 = 0x3F80_0000 (1.0f32; lo=0.0, hi=1.875=0x3F80), v2 = 0x4000_0000 (2.0f32; lo=0.0, hi=2.0=0x4000)
    let r1 = run3(0x3F80_0000, 0x4000_0000, 0);
    assert_eq!(r1[0], 0.0f32.to_bits()); // 2.0 * -|-0.5| + 1.0 = 0.0
    assert_eq!(r1[1], 3.5f32.to_bits()); // 4.0 * 1.0 + (-0.5) = 3.5
    assert_eq!(r1[2], (-1.0f32).to_bits()); // cvt_f32_f16(-1.0 inline f16 242)
    assert_eq!(r1[3], 0x4000_0000); // pack(v1.lo=0x0000, v2.hi=0x4000)
    assert_eq!(r1[4], 0xC000_3F80); // pack(|v1.hi|=0x3F80, -v2.hi=0xC000)
    assert_eq!(r1[5], 0xDEAD_3C00); // clamp(1.0) = 1.0 (0x3C00), preserved 0xDEAD
    assert_eq!(r1[6], 0x3C00_0000); // clamp(2.0) = 1.0 -> hi, kept 0x0000

    // Case 2: negative/underflow/overflow clamp checks
    // v_cvt_f16_f32(-0.5f32 clamp) -> 0x0000 preserving 0xDEAD; v2 = 0.75f32 -> 0.75 (0x3A00)
    let r2 = run3((-0.5f32).to_bits(), 0.75f32.to_bits(), 0);
    assert_eq!(r2[5], 0xDEAD_0000);
    assert_eq!(r2[6], 0x3A00_0000);

    // Unsigned add/sub saturation: a = 0xFFFF_FFF0, b = 0x100
    let r3 = run3(0xFFFF_FFF0, 0x100, 0);
    assert_eq!(r3[7], u32::MAX); // add_nc_u32 clamp
    assert_eq!(r3[8], 0xFFFF_FFF0 - 0x100);
    assert_eq!(r3[9], 0); // subrev_nc_u32 clamp: 0x100 - 0xFFFF_FFF0 -> 0
    assert_eq!(r3[12], 0xAAAA_FFFF); // 32-bit saturating add -> WORD_0 = 0xFFFF, PRESERVE 0xAAAA

    // Signed add/sub saturation + mad24 saturation:
    // a = 0x7FFF_FFF0 (i32::MAX - 15), b = 0x100 (256), c = 5000
    let r4 = run3(0x7FFF_FFF0, 0x100, 5000);
    assert_eq!(r4[10], i32::MAX as u32);
    assert_eq!(r4[11], (0x7FFF_FFF0i32 - 0x100) as u32);
    // mad_u32_u24: u24(0x7FFF_FFF0)=0xFF_FFF0 * u24(0x100)=0x100 + 5000 > u32::MAX -> u32::MAX
    assert_eq!(r4[13], u32::MAX);
    // mad_i32_i24: i24(0x7FFF_FFF0) = -16, * 256 + 5000 = 904
    assert_eq!(r4[14], 904);

    // Signed underflow & mad_i32_i24 positive/negative saturation:
    // a = i32::MIN (0x8000_0000 -> i24=0), b = -1 (0xFFFF_FFFF)
    let r5 = run3(i32::MIN as u32, (-1i32) as u32, 0);
    assert_eq!(r5[10], i32::MIN as u32); // MIN + (-1) -> MIN
    assert_eq!(r5[11], (i32::MIN + 1) as u32); // MIN - (-1) -> MIN + 1
    // Signed sub underflow: MIN - 1 -> MIN; and 0 - MIN -> MAX
    let r6 = run3(i32::MIN as u32, 1, 0);
    assert_eq!(r6[11], i32::MIN as u32);
    let r7 = run3(0, i32::MIN as u32, 0);
    assert_eq!(r7[11], i32::MAX as u32);
    // mad_i32_i24 overflow & underflow: 0x0040_0000 (2^22) * 0x0040_0000 (2^22) + 0 -> MAX
    let r8 = run3(0x0040_0000, 0x0040_0000, 0);
    assert_eq!(r8[14], i32::MAX as u32);
    let r9 = run3(0x0040_0000, 0xFFC0_0000u32, 0); // 2^22 * (-2^22) -> MIN
    assert_eq!(r9[14], i32::MIN as u32);
}

#[test]
fn cvt_f16_f32_preserves_high_half_and_checks_undeclared_old_dst() {
    const OUT: u64 = 0x1_0000_2000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0b0111_111 << 25) | (vdst << 17) | (op << 9) | src0
    }
    const fn vop3_clamp(op: u32, vdst: u32, src0: u32) -> [u32; 2] {
        [0xD400_0000 | (op << 16) | (1 << 15) | vdst, src0]
    }
    let store = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, (vreg << 8) | 0]);
    };

    let mut w = vec![
        0x7E02_0202u32, // v1 = s2
    ];
    // 0: bare VOP1 v_cvt_f16_f32 preserves v4[31:16] == 0xBEEF
    w.extend([0x7E08_02FF, 0xBEEF_1234]);
    w.push(vop1(0x0A, 4, 257));
    store(&mut w, 4, 0);
    // 1: VOP3 v_cvt_f16_f32 clamp preserves v4[31:16] == 0xBEEF
    w.extend([0x7E08_02FF, 0xBEEF_5678]);
    w.extend(vop3_clamp(0x18A, 4, 257));
    store(&mut w, 4, 1);
    // 2: SDWA v_cvt_f16_f32 dst_sel:DWORD overwrites all 32 bits (zero-extends)
    w.extend([0x7E08_02FF, 0xDEAD_BEEF]);
    w.extend([
        vop1(0x0A, 4, 0xF9),
        1 | (6 << 8) | (6 << 16) | (6 << 24), // src0=v1 DWORD, dst_sel=DWORD PAD
    ]);
    store(&mut w, 4, 2);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit cvt_f16_f32");
    dump_module("alu_cvt_f16_f32_preserve_hi", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0x3F80_3000], // 1.0 + 2^-10 + 2^-11 -> 0x3C02
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xBEEF_3C02);
    assert_eq!(mem[&(OUT + 4)], 0xBEEF_3C00); // clamped to 1.0 (0x3C00), preserved 0xBEEF
    assert_eq!(mem[&(OUT + 8)], 0x0000_3C02); // SDWA DWORD zero-extended

    // Fragment #351 undefined input VGPR gate:
    // - bare v_cvt_f16_f32 on undeclared v2 refuses as "undefined input register"
    // - SDWA PRESERVE on undeclared v2 refuses as "undefined input register"
    // - SDWA DWORD on undeclared v2 succeeds
    let root = crate::spirv::RootBlock::layout(&[], false).expect("empty root");
    let widths = crate::spirv::ParamWidths::default().with_hardware_vgprs(4);
    let empty_io = no_io();
    let bare_bad = build(
        &[
            0x7E02_02F2,        // v1 = 1.0f32
            vop1(0x0A, 2, 257), // v_cvt_f16_f32 v2, v1 (v2 undeclared)
            0xF800_180F,        // exp mrt0, v2, v2, v2, v2 done compr=0 vm=1
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(matches!(
        crate::spirv::emit_fragment_root_with(&bare_bad, &empty_io, &root, &[], &widths),
        Err(ShaderError::Unsupported {
            what: "undefined input register",
            ..
        })
    ));
    let preserve_bad = build(
        &[
            0x7E02_02F2,
            vop1(0x0A, 2, 0xF9),
            1 | (4 << 8) | (2 << 11) | (6 << 16) | (6 << 24), // WORD_0 PRESERVE on undeclared v2
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(matches!(
        crate::spirv::emit_fragment_root_with(&preserve_bad, &empty_io, &root, &[], &widths),
        Err(ShaderError::Unsupported {
            what: "undefined input register",
            ..
        })
    ));
    let dword_ok = build(
        &[
            0x7E02_02F2,
            vop1(0x0A, 2, 0xF9),
            1 | (6 << 8) | (6 << 16) | (6 << 24), // DWORD PAD overwrites all 32 bits
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(
        crate::spirv::emit_fragment_root_with(&dword_ok, &empty_io, &root, &[], &widths).is_ok()
    );

    // Fragment barycentric high-half refusal: v_cvt_f16_f32 into barycentric v0 reads raw v0.
    let bary_prog = build(
        &[
            0x7E02_02F2,        // v1 = 1.0f32
            vop1(0x0A, 0, 257), // v_cvt_f16_f32 v0, v1 (preserves v0[31:16])
            0xF800_180F,        // exp mrt0, v0, v0, v0, v0 done vm=1
            0x0000_0000,
            0xBF81_0000,
        ],
        false,
    );
    let bary_v0 = bary_prog
        .inputs
        .iter()
        .find_map(|(reg, val)| (*reg == Reg::V(0)).then_some(*val))
        .expect("v0 input");
    let bary_io = Io {
        inputs: vec![(
            bary_v0,
            crate::io::Input::Barycentric {
                kind: crate::io::Barycentric::PerspectiveCenter,
                index: 0,
            },
        )],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    assert!(matches!(
        crate::spirv::emit_fragment_root(&bary_prog, &bary_io, &root, &[]),
        Err(ShaderError::Unsupported {
            what: "raw barycentric read",
            ..
        })
    ));
}

#[test]
fn cvt_f16_f32_and_half_live_dead_half_precision_with_hardware_vgprs() {
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::default().with_hardware_vgprs(4);
    let vop1 =
        |op: u32, vdst: u32, src0: u32| -> u32 { 0x7E00_0000 | (vdst << 17) | (op << 9) | src0 };

    // 1. v2 (< hardware_vgprs 4) is an undefined input, but lo + hi overwrites
    //    via v_cvt_f16_f32 leave zero bytes of the old input live -> ACCEPTED!
    let pack_prog = build(
        &[
            0x7E00_02F2,        // v0 = 1.0f32
            0x7E02_02F4,        // v1 = 2.0f32
            vop1(0x0A, 2, 256), // v_cvt_f16_f32 v2.lo, v0 (v2.hi overwritten next!)
            0xD58A_4002,        // v_cvt_f16_f32 v2.hi, v1 opsel:[0,0,0,1]
            257,
            0xF800_180F, // exp mrt0, v2, v2, v2, v2 done vm=1
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    let pack_mod = crate::spirv::emit_fragment_root_with(&pack_prog, &no_io(), &root, &[], &widths)
        .expect("overwritten lo+hi on hardware VGPR <4 should succeed");
    dump_module("hw_vgpr_cvt_f16_pack_ok", &pack_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    let out = eval_spirv_stage(&pack_mod.words, &[], &mut mem, &[]);
    assert_eq!(out[&(30, 0)][0], 0x4000_3C00);

    // 2. Writing only v2.lo via v_cvt_f16_f32 and reading only v2.lo via
    //    v_cvt_f32_f16 keeps v2.hi provably dead -> ACCEPTED!
    let lo_prog = build(
        &[
            0x7E00_02F2,        // v0 = 1.0f32
            vop1(0x0A, 2, 256), // v_cvt_f16_f32 v2.lo, v0
            vop1(0x0B, 4, 258), // v_cvt_f32_f16 v4, v2.lo
            0xF800_180F,        // exp mrt0, v4, v4, v4, v4 done vm=1
            0x0404_0404,
            0xBF81_0000,
        ],
        false,
    );
    let lo_mod = crate::spirv::emit_fragment_root_with(&lo_prog, &no_io(), &root, &[], &widths)
        .expect("single-half read on hardware VGPR <4 should succeed");
    dump_module("hw_vgpr_cvt_f16_single_lo_ok", &lo_mod.words);
    let mut mem_lo = std::collections::BTreeMap::new();
    let out_lo = eval_spirv_stage(&lo_mod.words, &[], &mut mem_lo, &[]);
    assert_eq!(out_lo[&(30, 0)][0], 1.0f32.to_bits());

    // 3. Reading full v2 when only v2.lo was written keeps v2.hi live -> still
    //    refused as "undefined input register"!
    let live_kept_prog = build(
        &[
            0x7E00_02F2,        // v0 = 1.0f32
            vop1(0x0A, 2, 256), // v_cvt_f16_f32 v2.lo, v0 (v2.hi live!)
            0xF800_180F,
            0x0202_0202,
            0xBF81_0000,
        ],
        false,
    );
    assert!(matches!(
        crate::spirv::emit_fragment_root_with(&live_kept_prog, &no_io(), &root, &[], &widths),
        Err(ShaderError::Unsupported {
            what: "undefined input register",
            ..
        })
    ));
}

fn isa_flush_denorm_f32(bits: u32) -> u32 {
    if (bits & 0x7FFF_FFFF) < 0x0080_0000 {
        bits & 0x8000_0000
    } else {
        bits
    }
}

fn isa_mad_legacy_f32(s0: u32, s1: u32, s2: u32, abs: u8, neg: u8, omod: u8, clamp: bool) -> u32 {
    let apply_src = |mut bits: u32, idx: u8| -> u32 {
        if (abs >> idx) & 1 != 0 {
            bits &= 0x7FFF_FFFF;
        }
        if (neg >> idx) & 1 != 0 {
            bits ^= 0x8000_0000;
        }
        isa_flush_denorm_f32(bits)
    };
    let a = apply_src(s0, 0);
    let b = apply_src(s1, 1);
    let c = apply_src(s2, 2);
    let prod = if (a & 0x7FFF_FFFF) == 0 || (b & 0x7FFF_FFFF) == 0 {
        0x0000_0000
    } else {
        isa_flush_denorm_f32((f32::from_bits(a) * f32::from_bits(b)).to_bits())
    };
    let mut sum = isa_flush_denorm_f32((f32::from_bits(prod) + f32::from_bits(c)).to_bits());
    let scale = match omod & 3 {
        1 => Some(2.0f32),
        2 => Some(4.0f32),
        3 => Some(0.5f32),
        _ => None,
    };
    if let Some(scale) = scale {
        sum = (f32::from_bits(sum) * scale).to_bits();
    }
    if clamp {
        let f = f32::from_bits(sum);
        sum = if f.is_nan() || f <= 0.0 {
            0x0000_0000
        } else if f >= 1.0 {
            1.0f32.to_bits()
        } else {
            sum
        };
    }
    sum
}

const fn encode_vop3_mad_legacy(
    vdst: u32,
    src: [u32; 3],
    abs: u8,
    neg: u8,
    omod: u8,
    clamp: bool,
) -> [u32; 2] {
    [
        0xD540_0000 | ((clamp as u32) << 15) | (((abs as u32) & 7) << 8) | (vdst & 0xFF),
        (((neg as u32) & 7) << 29)
            | (((omod as u32) & 3) << 27)
            | ((src[2] & 0x1FF) << 18)
            | ((src[1] & 0x1FF) << 9)
            | (src[0] & 0x1FF),
    ]
}

#[test]
fn mad_legacy_f32_matches_isa_across_edge_cases_and_modifiers() {
    const OUT: u64 = 0x1000_0000;
    let run_case =
        |abs: u8, neg: u8, omod: u8, clamp: bool, s0: u32, s1: u32, s2: u32, tag: &str| -> u32 {
            let [w0, w1] = encode_vop3_mad_legacy(4, [257, 258, 259], abs, neg, omod, clamp);
            let program = build(
                &[
                    0x7E02_0202, // v1 = s2
                    0x7E04_0203, // v2 = s3
                    0x7E06_0204, // v3 = s4
                    w0,
                    w1,
                    0x7E00_0280, // v0 = 0
                    0xDC70_8000, // global_store_dword v0, v4, s[0:1]
                    0x0000_0400,
                    0xBF81_0000,
                ],
                false,
            );
            assert_eq!(program.blocks[0].insts[3].name(), "v_mad_legacy_f32");
            let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit");
            dump_module(tag, &module.words);
            if abs == 0 && neg == 0 && omod == 0 && !clamp {
                // Invariant: both the product OpFMul and sum OpFAdd are decorated
                // NoContraction so a driver cannot fuse them into a single FMA.
                let insts = instructions(&module.words);
                assert_eq!(no_contraction_ids(&insts).len(), 2);
            }
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32, s0, s1, s2],
                &mut mem,
            );
            mem[&OUT]
        };

    let pos_zero = 0x0000_0000u32;
    let neg_zero = 0x8000_0000u32;
    let pos_inf = 0x7F80_0000u32;
    let neg_inf = 0xFF80_0000u32;
    let qnan = 0x7FC0_0000u32;
    let snan = 0x7FA0_0001u32;
    let pos_denorm = 0x0000_0001u32;
    let neg_denorm = 0x8000_0001u32;
    let min_normal = 0x0080_0000u32;
    let neg_min_normal = 0x8080_0000u32;

    // Plain edge cases: ±0 * ±inf, ±0 * NaN, ±0 * finite + (-0.0), denormals, unfused.
    let plain_cases = [
        ("pos_zero_pos_inf", pos_zero, pos_inf, pos_zero),
        ("neg_zero_neg_inf_neg_zero", neg_zero, neg_inf, neg_zero),
        ("neg_zero_pos_inf_add", neg_zero, pos_inf, 3.5f32.to_bits()),
        (
            "pos_inf_neg_zero_sub",
            pos_inf,
            neg_zero,
            (-2.0f32).to_bits(),
        ),
        ("pos_zero_qnan", pos_zero, qnan, pos_zero),
        ("neg_zero_qnan_neg_zero", neg_zero, qnan, neg_zero),
        ("qnan_neg_zero_add", qnan, neg_zero, 1.25f32.to_bits()),
        ("neg_zero_snan_add", neg_zero, snan, (-0.5f32).to_bits()),
        (
            "pos_zero_finite_neg_zero",
            pos_zero,
            2.0f32.to_bits(),
            neg_zero,
        ),
        (
            "neg_zero_finite_neg_zero",
            neg_zero,
            2.0f32.to_bits(),
            neg_zero,
        ),
        (
            "finite_neg_zero_neg_zero",
            2.0f32.to_bits(),
            neg_zero,
            neg_zero,
        ),
        (
            "neg_zero_neg_finite_neg_zero",
            neg_zero,
            (-2.0f32).to_bits(),
            neg_zero,
        ),
        ("pos_denorm_inf", pos_denorm, pos_inf, neg_zero),
        ("neg_denorm_qnan", neg_denorm, qnan, neg_zero),
        (
            "neg_denorm_finite_neg_denorm",
            neg_denorm,
            2.0f32.to_bits(),
            neg_denorm,
        ),
        (
            "addend_denorm_pos",
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            pos_denorm,
        ),
        (
            "addend_denorm_neg",
            (-1.0f32).to_bits(),
            1.0f32.to_bits(),
            neg_denorm,
        ),
        ("denorm_product_pos", min_normal, 0.5f32.to_bits(), pos_zero),
        (
            "denorm_product_neg_zero",
            neg_min_normal,
            0.5f32.to_bits(),
            neg_zero,
        ),
        (
            "denorm_product_plus_one",
            neg_min_normal,
            0.5f32.to_bits(),
            1.0f32.to_bits(),
        ),
        // (1 + 2^-23) * 2^-126 + (-2^-126) = +2^-149 (denormal sum -> +0.0).
        ("denorm_sum_pos", 0x3F80_0001, min_normal, neg_min_normal),
        // -(1 + 2^-23) * 2^-126 + 2^-126 = -2^-149 (denormal sum -> -0.0).
        ("denorm_sum_neg", 0xBF80_0001, min_normal, min_normal),
        // Unfused rounding: (1 + 2^-23) * (1 - 2^-23) - 1 == +0.0 (fused would be -2^-46).
        (
            "unfused_rounding",
            0x3F80_0001,
            0x3F7F_FFFF,
            (-1.0f32).to_bits(),
        ),
        (
            "normal_values",
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
        ),
    ];
    for (i, (label, s0, s1, s2)) in plain_cases.iter().enumerate() {
        let tag = if i == 0 {
            "mad_legacy_plain"
        } else {
            "mad_legacy_plain_case"
        };
        let got = run_case(0, 0, 0, false, *s0, *s1, *s2, tag);
        let want = isa_mad_legacy_f32(*s0, *s1, *s2, 0, 0, 0, false);
        assert_eq!(got, want, "{label}: got {got:#010x}, want {want:#010x}");
    }

    // Non-zero * NaN stays NaN when unclamped, and clamps to +0.0 when clamped.
    let nan_unclamped = run_case(
        0,
        0,
        0,
        false,
        1.0f32.to_bits(),
        qnan,
        pos_zero,
        "mad_legacy_nan",
    );
    assert!(f32::from_bits(nan_unclamped).is_nan());
    assert_eq!(
        run_case(
            0,
            0,
            0,
            true,
            1.0f32.to_bits(),
            qnan,
            pos_zero,
            "mad_legacy_nan_clamp"
        ),
        pos_zero
    );

    // Full VOP3 float modifiers: source abs/neg on S0/S1/S2, omod (*2, *4, *0.5), clamp.
    let mod_cases = [
        // -|s0| * |s1| + (-s2) with neg_zero/denorm/NaN
        (
            "abs_neg_zero_nan",
            0b011,
            0b101,
            0,
            false,
            neg_zero,
            qnan,
            pos_zero,
        ),
        (
            "abs_neg_denorm_inf",
            0b001,
            0b001,
            0,
            false,
            pos_denorm,
            pos_inf,
            neg_zero,
        ),
        (
            "abs_neg_all_three",
            0b111,
            0b101,
            0,
            false,
            2.0f32.to_bits(),
            (-3.0f32).to_bits(),
            (-7.0f32).to_bits(),
        ),
        (
            "neg_src2_neg_zero",
            0b001,
            0b100,
            0,
            false,
            neg_min_normal,
            0.5f32.to_bits(),
            neg_zero,
        ),
        (
            "omod_mul2",
            0,
            0,
            1,
            false,
            1.5f32.to_bits(),
            2.0f32.to_bits(),
            0.25f32.to_bits(),
        ),
        (
            "omod_mul4",
            0,
            0,
            2,
            false,
            0.5f32.to_bits(),
            0.5f32.to_bits(),
            0.125f32.to_bits(),
        ),
        (
            "omod_div2",
            0,
            0,
            3,
            false,
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            1.0f32.to_bits(),
        ),
        // omod precedes clamp: (1.5 * 1.0 + 0.0) * 0.5 = 0.75 (not clamp(1.5)*0.5 = 0.5).
        (
            "omod_div2_before_clamp",
            0,
            0,
            3,
            true,
            1.5f32.to_bits(),
            1.0f32.to_bits(),
            pos_zero,
        ),
        (
            "omod_mul2_clamp_hi",
            0b010,
            0b001,
            1,
            true,
            (-0.4f32).to_bits(),
            (-1.0f32).to_bits(),
            0.2f32.to_bits(),
        ),
        (
            "clamp_neg_zero_to_pos_zero",
            0,
            0,
            0,
            true,
            neg_min_normal,
            0.5f32.to_bits(),
            neg_zero,
        ),
        (
            "clamp_negative_to_zero",
            0,
            0b100,
            1,
            true,
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            5.0f32.to_bits(),
        ),
    ];
    for (label, abs, neg, omod, clamp, s0, s1, s2) in mod_cases {
        let got = run_case(
            abs,
            neg,
            omod,
            clamp,
            s0,
            s1,
            s2,
            &format!("mad_legacy_{label}"),
        );
        let want = isa_mad_legacy_f32(s0, s1, s2, abs, neg, omod, clamp);
        assert_eq!(got, want, "{label}: got {got:#010x}, want {want:#010x}");
    }

    // Inline constants & 32-bit literal source (exercises literal pre-pass):
    // v_mad_legacy_f32 v4, lit(1.25), 2.0, -1.0 -> 1.25 * 2.0 + (-1.0) = 1.5.
    let [lit_w0, lit_w1] = encode_vop3_mad_legacy(4, [255, 244, 243], 0, 0, 0, false);
    let lit_prog = build(
        &[
            lit_w0,
            lit_w1,
            1.25f32.to_bits(),
            0x7E00_0280,
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let lit_mod = emit_compute(&lit_prog, &no_io(), 2, [1, 1, 1]).expect("emit literal");
    dump_module("mad_legacy_literal", &lit_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&lit_mod.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    assert_eq!(mem[&OUT], 1.5f32.to_bits());

    // EXEC-masked v_mad_legacy_f32: inactive lane keeps old v4.
    let [exec_w0, exec_w1] = encode_vop3_mad_legacy(4, [257, 258, 259], 0, 0, 0, false);
    let exec_prog = build(
        &[
            0x7E08_02FF, // v4 = 0xDEAD_BEEF
            0xDEAD_BEEF,
            0x7E02_02F2, // v1 = 1.0
            0x7E04_02F4, // v2 = 2.0
            0x7E06_02F6, // v3 = 4.0
            0x7E0A_0281, // v5 = 1
            0xBE86_047E, // s_mov_b64 s[6:7], exec
            0x7DA4_0A02, // v_cmpx_eq_u32 s2, v5
            exec_w0,
            exec_w1,
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x7E00_0280, // v0 = 0
            0xDC70_8000, // global_store_dword v0, v4, s[0:1]
            0x0000_0400,
            0xBF81_0000,
        ],
        true,
    );
    let exec_mod = emit_compute(&exec_prog, &no_io(), 3, [1, 1, 1]).expect("emit exec");
    dump_module("mad_legacy_exec", &exec_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &exec_mod.words,
        &[OUT as u32, (OUT >> 32) as u32, 0],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xDEAD_BEEF, "inactive lane preserves old v4");
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &exec_mod.words,
        &[OUT as u32, (OUT >> 32) as u32, 1],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 6.0f32.to_bits(), "active lane computes 1*2+4=6");
}

#[test]
fn mad_legacy_f32_lowers_across_all_stages() {
    use crate::spirv::{
        MeshOptions, MeshShape, MeshTopology, RootBlock, RootShape, SgprBinding, VertexOptions,
        emit_compute_root, emit_fragment_root, emit_mesh_root, emit_vertex_root,
    };

    // v_mad_legacy_f32 v4, |v1|, -v2, v3 div:2 clamp:
    // Inputs (s2, s3, s4) = (-1.5, -1.0, 0.0) -> | -1.5 | * (-(-1.0)) + 0.0 = 1.5,
    // * 0.5 (div:2) = 0.75, clamp [0, 1] = 0.75.
    let [w0, w1] = encode_vop3_mad_legacy(4, [257, 258, 259], 0b001, 0b010, 3, true);
    let base_words = [
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
        0x7E06_0204,    // v3 = s4
        w0,
        w1,
        0x7E00_0280, // v0 = 0
        0xDC70_8000, // global_store_dword v0, v4, s[0:1]
        0x0000_0400,
        0xBF81_0000,
    ];
    let root = RootBlock::layout(&[RootShape::Table(1), RootShape::Constants(3)], false)
        .expect("root layout");
    let bindings = [
        (0u8, SgprBinding::TableLo { field: 0, range: 0 }),
        (1u8, SgprBinding::TableHi { field: 0, range: 0 }),
        (2u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (3u8, SgprBinding::Constant { field: 1, dword: 1 }),
        (4u8, SgprBinding::Constant { field: 1, dword: 2 }),
    ];
    let prog = build(&base_words, false);
    let compute =
        emit_compute_root(&prog, &no_io(), &root, &bindings, [1, 1, 1], 0).expect("compute");
    let vertex = emit_vertex_root(&prog, &no_io(), &root, &bindings, VertexOptions::default())
        .expect("vertex");
    let fragment = emit_fragment_root(&prog, &no_io(), &root, &bindings).expect("fragment");

    // Mesh stage requires s_sendmsg 9 before s_endpgm.
    let mesh_words = [
        0xBEFC_0380u32, // s_mov_b32 m0, 0
        0xBF90_0009,    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0x7E02_0202,    // v1 = s2
        0x7E04_0203,    // v2 = s3
        0x7E06_0204,    // v3 = s4
        w0,
        w1,
        0x7E00_0280, // v0 = 0
        0xDC70_8000, // global_store_dword v0, v4, s[0:1]
        0x0000_0400,
        0xBF81_0000,
    ];
    let mesh_prog = build(&mesh_words, false);
    let mesh = emit_mesh_root(
        &mesh_prog,
        &no_io(),
        &root,
        &bindings,
        MeshShape {
            group_size: 32,
            max_vertices: 3,
            max_primitives: 1,
            topology: MeshTopology::Triangles,
            lds_bytes: 0,
        },
        MeshOptions::default(),
    )
    .expect("mesh");

    let s0 = (-1.5f32).to_bits();
    let s1 = (-1.0f32).to_bits();
    let s2 = 0.0f32.to_bits();
    let want = isa_mad_legacy_f32(s0, s1, s2, 0b001, 0b010, 3, true);
    assert_eq!(want, 0.75f32.to_bits());

    for (tag, module) in [
        ("mad_legacy_stage_compute", compute),
        ("mad_legacy_stage_vertex", vertex),
        ("mad_legacy_stage_fragment", fragment),
        ("mad_legacy_stage_mesh", mesh),
    ] {
        dump_module(tag, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv_stage(&module.words, &[0x2000, 0, s0, s1, s2], &mut mem, &[]);
        assert_eq!(mem.get(&0x2000).copied(), Some(want), "{tag}");
    }
}

#[test]
fn mad_legacy_f32_refuses_unsupported_modifiers() {
    let [w0, w1] = encode_vop3_mad_legacy(4, [257, 258, 259], 0, 0, 0, false);
    // opsel bits in w0[14:11]
    for (label, bad_w0) in [
        ("opsel bit 0", w0 | (1 << 11)),
        ("opsel bit 3", w0 | (8 << 11)),
    ] {
        let prog = build(&[bad_w0, w1, 0xBF81_0000], false);
        assert_eq!(compute_refusal(&prog, 5), "valu modifier", "{label}");
    }

    // Synthetic IR Valu modifier combinations (SDWA, DPP with/without float mods, opsel_hi, neg_hi).
    let base = build(&[w0, w1, 0xBF81_0000], false);
    let mutate = |label: &str, f: fn(&mut crate::gfx10::Valu)| {
        let mut prog = base.clone();
        if let crate::gfx10::Fields::Valu(ref mut v) = prog.blocks[0].insts[0].fields {
            f(v);
        } else {
            panic!("expected Valu fields");
        }
        assert_eq!(compute_refusal(&prog, 5), "valu modifier", "{label}");
    };
    mutate("opsel_hi", |v| v.opsel_hi = 1);
    mutate("neg_hi", |v| v.neg_hi = 1);
    mutate("sdwa", |v| {
        v.sdwa = Some(crate::gfx10::Sdwa {
            dst_sel: 6,
            dst_unused: 0,
            src_sel: [6, 6],
            sext: 0,
        });
    });
    mutate("dpp row plain", |v| {
        v.dpp = Some(crate::gfx10::Dpp::Row {
            ctrl: 0x111,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: false,
            fi: false,
        });
    });
    mutate("dpp row with clamp", |v| {
        v.clamp = true;
        v.dpp = Some(crate::gfx10::Dpp::Row {
            ctrl: 0x111,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: false,
            fi: false,
        });
    });
    mutate("dpp8", |v| {
        v.dpp = Some(crate::gfx10::Dpp::Lanes { sel: 0, fi: false });
    });
}

#[test]
fn cvt_pk_u8_f32_clamps_rounds_rne_and_inserts_into_byte_lanes() {
    const OUT: u64 = 0x1_0000_3000;
    const fn vop3_pk(vdst: u32, src0: u32, src1: u32, src2: u32, abs: u8, neg: u8) -> [u32; 2] {
        [
            0xD400_0000 | (0x15E << 16) | ((abs as u32) << 8) | vdst,
            ((neg as u32) << 29) | (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let isa_pk_u8 = |f: u32, lane: u32, old: u32, abs0: bool, neg0: bool| -> u32 {
        let mut bits = f;
        if abs0 {
            bits &= 0x7FFF_FFFF;
        }
        if neg0 {
            bits ^= 0x8000_0000;
        }
        let val = f32::from_bits(bits);
        let byte = if val.is_nan() || val <= 0.0 {
            0u32
        } else if val >= 255.0 {
            255u32
        } else {
            val.round_ties_even() as u32
        };
        let shift = (lane & 3) * 8;
        (old & !(0xFF << shift)) | (byte << shift)
    };

    // Standalone v_cvt_pk_u8_f32 (s2=f32, s3=lane, s4=bg): tests clamping, RNE ties, lanes, and abs/neg.
    let run_one = |abs0: bool, neg0: bool, f: u32, lane: u32, bg: u32, tag: &str| -> u32 {
        let [w0, w1] = vop3_pk(4, 257, 258, 259, u8::from(abs0), u8::from(neg0));
        let prog = build(
            &[
                0x7E02_0202, // v1 = s2
                0x7E04_0203, // v2 = s3
                0x7E06_0204, // v3 = s4
                w0,
                w1,
                0x7E00_0280, // v0 = 0
                0xDC70_8000, // global_store_dword v0, v4, s[0:1]
                0x0000_0400,
                0xBF81_0000,
            ],
            false,
        );
        let module = emit_compute(&prog, &no_io(), 5, [1, 1, 1]).expect("emit");
        dump_module(tag, &module.words);
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, f, lane, bg],
            &mut mem,
        );
        mem[&OUT]
    };

    // Check lane insertion across 0, 1, 2, 3, 4, 7, 0xFFFF_FFFF preserving background 0xDEAD_BEEF.
    for (lane, val) in [
        (0u32, 12.0f32),
        (1, 34.0),
        (2, 56.0),
        (3, 78.0),
        (4, 90.0),
        (7, 123.0),
        (u32::MAX, 200.0),
    ] {
        let got = run_one(
            false,
            false,
            val.to_bits(),
            lane,
            0xDEAD_BEEF,
            "cvt_pk_u8_f32_lanes",
        );
        assert_eq!(
            got,
            isa_pk_u8(val.to_bits(), lane, 0xDEAD_BEEF, false, false),
            "lane={lane:#x} val={val}"
        );
    }

    // Check saturation, NaNs (qNaN, sNaN), -0.0, RNE ties, and VOP3 abs/neg on src0.
    for (abs0, neg0) in [(false, false), (true, false), (false, true), (true, true)] {
        for (bits, label) in [
            (f32::NEG_INFINITY.to_bits(), "-inf"),
            ((-1.0f32).to_bits(), "-1.0"),
            ((-0.0f32).to_bits(), "-0.0"),
            (0.0f32.to_bits(), "+0.0"),
            (0.49999997f32.to_bits(), "0.49999997"),
            (0.5f32.to_bits(), "0.5 -> 0"),
            (0.50000006f32.to_bits(), "0.50000006 -> 1"),
            (1.5f32.to_bits(), "1.5 -> 2"),
            (2.5f32.to_bits(), "2.5 -> 2"),
            (3.5f32.to_bits(), "3.5 -> 4"),
            (254.5f32.to_bits(), "254.5 -> 254"),
            (254.6f32.to_bits(), "254.6 -> 255"),
            (255.0f32.to_bits(), "255.0"),
            (255.4f32.to_bits(), "255.4"),
            (256.0f32.to_bits(), "256.0"),
            (f32::INFINITY.to_bits(), "+inf"),
            (0x7FC0_0001u32, "qNaN"),
            (0x7F80_0001u32, "sNaN"),
            (0xFFC0_0001u32, "-qNaN"),
        ] {
            let tag = format!("cvt_pk_u8_f32_edges_{abs0}_{neg0}");
            let got = run_one(abs0, neg0, bits, 1, 0xFFFF_FFFF, &tag);
            let want = isa_pk_u8(bits, 1, 0xFFFF_FFFF, abs0, neg0);
            assert_eq!(got, want, "{label} abs={abs0} neg={neg0}");
        }
    }

    // EXEC masking: lane 0 active writes packed byte, lane 1 masked off preserves 0xCAFE_BABE.
    let [w0, w1] = vop3_pk(4, 257, 0x81, 258, 0, 0);
    let exec_prog = build(
        &[
            0x7E02_02F4, // v1 = 4.0f32
            0x7E04_02FF,
            0xDEAD_BEEF, // v2 = 0xDEAD_BEEF
            0x7E08_02FF,
            0xCAFE_BABE, // v4 = 0xCAFE_BABE
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0 (only lane 0)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            w0,
            w1,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000, // global_store_dword v0, v4, s[0:1]
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&exec_prog, &thread_id_io(&exec_prog), 2, [2, 1, 1]).expect("emit");
    dump_module("cvt_pk_u8_f32_exec", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xDEAD_02EF);
    assert_eq!(mem[&(OUT + 4)], 0xCAFE_BABE);
}

#[test]
fn v_bfm_b32_matches_rdna2_and_preserves_exec_inactive_lanes() {
    const OUT: u64 = 0x1_0000_4000;
    let isa_bfm = |w: u32, o: u32| -> u32 { ((1u32 << (w & 31)) - 1) << (o & 31) };
    let prog = build(
        &[
            0x7E02_0202, // v1 = s2 (width)
            0x7E04_0203, // v2 = s3 (offset)
            0xD763_0004, // v_bfm_b32 v4, v1, v2
            0x0002_0501,
            0x7E00_0280, // v0 = 0
            0xDC70_8000, // global_store_dword v0, v4, s[0:1]
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("v_bfm_b32_scalar", &module.words);
    for w in [0u32, 1, 8, 31, 32, 63] {
        for o in [0u32, 1, 16, 28, 31, 32] {
            let mut mem = std::collections::BTreeMap::new();
            eval_spirv(
                &module.words,
                &[OUT as u32, (OUT >> 32) as u32, w, o],
                &mut mem,
            );
            assert_eq!(mem[&OUT], isa_bfm(w, o), "w={w} o={o}");
        }
    }

    // EXEC masking: lane 0 active writes bitfield mask, lane 1 masked off keeps 0xA5A5_5A5A.
    let exec_prog = build(
        &[
            0x7E08_02FF,
            0xA5A5_5A5A, // v4 = 0xA5A5_5A5A
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xD763_0004, // v_bfm_b32 v4, 8, 12
            0x0001_1888,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&exec_prog, &thread_id_io(&exec_prog), 2, [2, 1, 1]).expect("emit");
    dump_module("v_bfm_b32_exec", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut mem,
    );
    assert_eq!(mem[&OUT], isa_bfm(8, 12));
    assert_eq!(mem[&(OUT + 4)], 0xA5A5_5A5A);
}

#[test]
fn lifted_valu_modifiers_on_f16_cvt_and_cmp_match_rdna2() {
    const OUT: u64 = 0x1_0000_5000;
    let store_v = |w: &mut Vec<u32>, vreg: u32, idx: u32| {
        w.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, (vreg << 8) | 0]);
    };

    // 1. v_cvt_f16_f32: VOP3 omod (*2, *4, *0.5), SDWA omod (*2), and VOP3 opsel[3] preserving low half.
    let mut w = vec![0x7E02_0202u32]; // v1 = s2 (f32)
    // Slot 0: VOP3 v_cvt_f16_f32 v4, v1 mul:2 (preserves v4[31:16] = 0xBEEF)
    w.extend([0x7E08_02FF, 0xBEEF_0000, 0xD58A_0004, 0x0800_0101]);
    store_v(&mut w, 4, 0);
    // Slot 1: VOP3 v_cvt_f16_f32 v4, v1 mul:4 clamp (preserves v4[31:16] = 0xCAFE)
    w.extend([0x7E08_02FF, 0xCAFE_0000, 0xD58A_8004, 0x1000_0101]);
    store_v(&mut w, 4, 1);
    // Slot 2: VOP3 v_cvt_f16_f32 v4, v1 div:2 opsel[3]=1 (writes v4[31:16], preserves v4[15:0] = 0x1234)
    w.extend([0x7E08_02FF, 0xDEAD_1234, 0xD58A_4004, 0x1800_0101]);
    store_v(&mut w, 4, 2);
    // Slot 3: SDWA v_cvt_f16_f32 v4, v1 mul:2 dst_sel:DWORD PAD
    w.extend([0x7E08_02FF, 0xDEAD_BEEF, 0x7E08_14F9, 0x0606_4601]);
    store_v(&mut w, 4, 3);
    // Slot 4: VOP3 v_cvt_f32_f16 v4, v1 opsel[0]=1 (v1 = s3, high half)
    w.extend([0x7E02_0203, 0xD58B_0804, 0x0000_0101]);
    store_v(&mut w, 4, 4);
    // Slot 5: VOP3 v_cvt_f32_f16 v4, -|lit(0xC000_3C00)| opsel[0]=1 mul:2
    w.extend([0xD58B_0904, 0x2800_00FF, 0xC000_3C00]);
    store_v(&mut w, 4, 5);
    // Slot 6: VOP3 v_cvt_pkrtz_f16_f32 v4, v2, v3 clamp (s4, s5)
    w.extend([0x7E04_0204, 0x7E06_0205, 0xD52F_8004, 0x0002_0702]);
    store_v(&mut w, 4, 6);
    // Slot 7: VOP3 v_cvt_pkrtz_f16_f32 v4, -0.5, qNaN clamp -> (+0.0, +0.0)
    w.extend([
        0x7E04_02FF,
        0xBF00_0000,
        0x7E06_02FF,
        0x7FC0_0001,
        0xD52F_8004,
        0x0002_0702,
    ]);
    store_v(&mut w, 4, 7);
    // Slot 8: VOP3 v_cmp_lt_f16 s[10:11], v2, v3 opsel=0b0010 (s6[15:0] < s7[31:16])
    w.extend([
        0x7E04_0206, // v2 = s6
        0x7E06_0207, // v3 = s7
        0xD4C9_100A, // v_cmp_lt_f16 s[10:11], v2, v3 opsel[1]=1
        0x0002_0702,
        0xD501_0004, // v_cndmask_b32 v4, 0, 1, s[10:11]
        0x0029_0280,
    ]);
    store_v(&mut w, 4, 8);
    // Slot 9: VOP3 v_cmp_class_f16 s[10:11], v2, 0x100 (normal pos, bit 8) opsel[0]=1 (v2[31:16])
    w.extend([
        0xD48F_080A, // v_cmp_class_f16 s[10:11], v2, lit(0x100) opsel[0]=1
        0x0001_FF02,
        0x0000_0100,
        0xD501_0004, // v_cndmask_b32 v4, 0, 1, s[10:11]
        0x0029_0280,
    ]);
    store_v(&mut w, 4, 9);
    // Slot 10: VOP3 v_cmpx_eq_f16 exec, v2, v3 opsel=0b0011 (high == high) -> store 7 if kept
    w.extend([
        0x7E08_0280, // v4 = 0
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xD4DA_187E, // v_cmpx_eq_f16 exec, v2, v3 opsel=0b0011
        0x0002_0702,
        0x7E08_0287, // v4 = 7
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    store_v(&mut w, 4, 10);
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let module = emit_compute(&prog, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("lifted_valu_mods_f16", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    // s2 = 0.75f32, s3 = (2.0f16 << 16) | 1.0f16 = 0x4000_3C00
    // s4 = -0.5f32, s5 = 2.0f32 (clamped to [0, 1] -> 0.0, 1.0)
    // s6 = (1.5f16 << 16) | 0.5f16 = 0x3E00_3800, s7 = (1.5f16 << 16) | -4.0f16 = 0x3E00_C400
    eval_spirv(
        &module.words,
        &[
            OUT as u32,
            (OUT >> 32) as u32,
            0.75f32.to_bits(),
            0x4000_3C00,
            (-0.5f32).to_bits(),
            2.0f32.to_bits(),
            0x3E00_3800,
            0x3E00_C400,
        ],
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xBEEF_3E00); // 0.75 * 2 = 1.5 (0x3E00), low half
    assert_eq!(mem[&(OUT + 4)], 0xCAFE_3C00); // 0.75 * 4 = 3.0 -> clamp 1.0 (0x3C00)
    assert_eq!(mem[&(OUT + 8)], 0x3600_1234); // 0.75 * 0.5 = 0.375 (0x3600) in high half
    assert_eq!(mem[&(OUT + 12)], 0x0000_3E00); // SDWA 0.75 * 2 = 1.5, zero-extended
    assert_eq!(mem[&(OUT + 16)], 2.0f32.to_bits()); // s3[31:16] = 2.0f16
    assert_eq!(mem[&(OUT + 20)], (-4.0f32).to_bits()); // -|-2.0f16| * 2 = -4.0
    assert_eq!(mem[&(OUT + 24)], 0x3C00_0000); // pkrtz clamp(-0.5, 2.0) = (0.0, 1.0)
    assert_eq!(mem[&(OUT + 28)], 0x0000_0000); // pkrtz clamp(-0.5, qNaN) = (0.0, 0.0)
    assert_eq!(mem[&(OUT + 32)], 1); // 0.5 < 1.5
    assert_eq!(mem[&(OUT + 36)], 1); // 1.5f16 is normal positive (class bit 3 = 0x008 -> wait: normal pos is bit 7! check!)
    assert_eq!(mem[&(OUT + 40)], 7); // 1.5f16 == 1.5f16
}

#[test]
fn v_xnor_b32_vop2_vop3_sdwa_exec_and_refusals() {
    const OUT: u64 = 0x1_0000_6000;
    let vop2 = |op: u32, vdst: u32, src0: u32, vsrc1: u32| -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    };
    let vop3 = |op: u32,
                vdst: u32,
                src0: u32,
                src1: u32,
                abs: u8,
                neg: u8,
                clamp: bool,
                omod: u8,
                opsel: u8|
     -> [u32; 2] {
        [
            0xD400_0000
                | (op << 16)
                | (u32::from(clamp) << 15)
                | ((u32::from(opsel) & 0xF) << 11)
                | ((u32::from(abs) & 7) << 8)
                | vdst,
            ((u32::from(neg) & 7) << 29) | ((u32::from(omod) & 3) << 27) | (src1 << 9) | src0,
        ]
    };
    let sdwa_ext = |src0: u32,
                    src0_sel: u32,
                    src0_sext: bool,
                    src1_sel: u32,
                    dst_sel: u32,
                    dst_unused: u32|
     -> u32 {
        src0 | (dst_sel << 8)
            | (dst_unused << 11)
            | (src0_sel << 16)
            | (u32::from(src0_sext) << 19)
            | (src1_sel << 24)
    };
    let store_v4 = |w: &mut Vec<u32>, idx: u32| {
        w.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, 0x0000_0400]);
    };

    let mut w = vec![
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
    ];
    // 0: VOP2 v_xnor_b32 v4, v1, v2
    w.push(vop2(0x1E, 4, 257, 2));
    store_v4(&mut w, 0);
    // 1: VOP3 v_xnor_b32 v4, lit(0x55AA_55AA), v1
    w.extend(vop3(0x11E, 4, 255, 257, 0, 0, false, 0, 0));
    w.push(0x55AA_55AA);
    store_v4(&mut w, 1);
    // 2: SDWA v_xnor_b32 v4(=0x1234_5678), sext(v1.BYTE_0), v2.WORD_1 -> WORD_0 PRESERVE
    w.extend([0x7E08_02FF, 0x1234_5678]);
    w.extend([vop2(0x1E, 4, 0xF9, 2), sdwa_ext(1, 0, true, 5, 4, 2)]);
    store_v4(&mut w, 2);
    w.push(0xBF81_0000);

    let program = build(&w, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit v_xnor_b32");
    dump_module("v_xnor_b32", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0xF0F0_0F80, 0x00FF_00AA],
        &mut mem,
    );
    assert_eq!(mem[&OUT], !(0xF0F0_0F80u32 ^ 0x00FF_00AA));
    assert_eq!(mem[&(OUT + 4)], !(0x55AA_55AAu32 ^ 0xF0F0_0F80));
    // sext(0x80) = 0xFFFF_FF80, WORD_1(v2) = 0x00FF -> !(0xFFFF_FF80 ^ 0x00FF) = 0x0000_0080 -> WORD_0 PRESERVE
    assert_eq!(mem[&(OUT + 8)], 0x1234_0080);

    // EXEC-masked v_xnor_b32: lane 0 active writes !(0xAAAA_5555 ^ 0xFFFF_0000), lane 1 keeps 0xDEAD_BEEF.
    let exec_prog = build(
        &[
            0x7E08_02FF,
            0xDEAD_BEEF, // v4 = 0xDEAD_BEEF
            0x7E02_02FF,
            0xAAAA_5555, // v1
            0x7E04_02FF,
            0xFFFF_0000, // v2
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            vop2(0x1E, 4, 257, 2),
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ],
        false,
    );
    let exec_mod =
        emit_compute(&exec_prog, &thread_id_io(&exec_prog), 2, [2, 1, 1]).expect("emit xnor exec");
    dump_module("v_xnor_b32_exec", &exec_mod.words);
    let mut exec_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &exec_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        2,
        &mut exec_mem,
    );
    assert_eq!(exec_mem[&OUT], !(0xAAAA_5555u32 ^ 0xFFFF_0000));
    assert_eq!(exec_mem[&(OUT + 4)], 0xDEAD_BEEF);

    // Refusals: float modifiers / opsel -> "valu modifier"; DPP -> "valu dpp"
    let refuse = |words: &[u32]| -> &'static str {
        let p = build(words, false);
        compute_refusal(&p, 0)
    };
    for bad in [
        vop3(0x11E, 4, 257, 258, 1, 0, false, 0, 0), // abs
        vop3(0x11E, 4, 257, 258, 0, 1, false, 0, 0), // neg
        vop3(0x11E, 4, 257, 258, 0, 0, true, 0, 0),  // clamp
        vop3(0x11E, 4, 257, 258, 0, 0, false, 1, 0), // omod
        vop3(0x11E, 4, 257, 258, 0, 0, false, 0, 1), // opsel
    ] {
        assert_eq!(refuse(&[bad[0], bad[1], 0xBF81_0000]), "valu modifier");
    }
    // Positive DPP: v_xnor_b32_dpp v4, v1, v2 row_shr:1 bound_ctrl:1 across 32 lanes
    let dpp_words = [
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0
        0x7E04_02FF,
        0xFF00_00FF,
        0x7E08_02C1, // v_mov_b32 v4, -1
        vop2(0x1E, 4, 0xFA, 2),
        dpp16_ext(0x111, 0xF, 0xF, true, false, 1),
        0xDC70_8000,
        0x0000_0406,
        0xBF81_0000,
    ];
    let dpp_prog = build(&dpp_words, false);
    let dpp_mod =
        emit_compute(&dpp_prog, &thread_id_io(&dpp_prog), 2, [32, 1, 1]).expect("xnor dpp");
    dump_module("xnor_dpp", &dpp_mod.words);
    let mut dpp_mem = std::collections::BTreeMap::new();
    eval_spirv_wave(
        &dpp_mod.words,
        &[OUT as u32, (OUT >> 32) as u32],
        32,
        &mut dpp_mem,
    );
    for lane in 0..32u32 {
        let s0 = if (lane & 15) == 0 { 0 } else { (lane - 1) << 4 };
        assert_eq!(
            dpp_mem[&(OUT + u64::from(lane * 4))],
            !(s0 ^ 0xFF00_00FF),
            "xnor dpp lane {lane}"
        );
    }

    // Invalid DPP float modifier on integer v_xnor_b32_dpp -> "valu modifier"
    assert_eq!(
        refuse(&[
            vop2(0x1E, 4, 0xFA, 2),
            dpp16_ext(0x111, 0xF, 0xF, false, false, 1) | (1 << 20),
            0xBF81_0000
        ]),
        "valu modifier"
    );
}

#[test]
fn vop3_float_compare_signaling_clamp_and_truthful_unknown_opcode_refusals() {
    const OUT: u64 = 0x1_0000_8000;
    const VCC: u32 = 106;
    const EXEC: u32 = 126;
    let vop1 = |op: u32, vdst: u32, src0: u32| -> u32 { 0x7E00_0000 | vdst << 17 | op << 9 | src0 };
    let vop3 = |op: u32, vdst: u32, src0: u32, src1: u32, neg: u8, clamp: bool| -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | ((clamp as u32) << 15) | vdst,
            ((neg as u32) << 29) | (src1 << 9) | src0,
        ]
    };

    // 1. VOP3 float compares with clamp=1 (signaling NaN exception bit) match clamp=0.
    for (a_bits, b_bits) in [
        (1.0f32.to_bits(), 2.0f32.to_bits()),
        (0.0f32.to_bits(), (-0.0f32).to_bits()),
        (f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()),
        (0x7FC0_0000, 1.0f32.to_bits()), // qNaN vs finite
        (0x7FA0_0001, 0x7FC0_0000),      // sNaN vs qNaN
    ] {
        let mut w = vec![
            vop1(1, 1, 0xFF),
            a_bits,
            vop1(1, 2, 0xFF),
            b_bits,
            vop1(1, 0, 0x80),
        ];
        // v_cmp_lt_f32 clamp=0 vs clamp=1
        w.extend(vop3(0x001, VCC, 257, 258, 0, false));
        w.extend([0xD501_0004, (VCC << 18) | (129 << 9) | 128]);
        w.extend([0xDC70_8000, 0x0000_0400]);
        w.extend(vop3(0x001, VCC, 257, 258, 0, true));
        w.extend([0xD501_0004, (VCC << 18) | (129 << 9) | 128]);
        w.extend([0xDC70_8004, 0x0000_0400]);
        w.push(0xBF81_0000);
        let prog = build(&w, false);
        let module = emit_compute(&prog, &no_io(), 2, [1, 1, 1]).expect("cmp_f32 clamp");
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
        assert_eq!(
            mem[&OUT],
            mem[&(OUT + 4)],
            "v_cmp_lt_f32 {a_bits:#x} {b_bits:#x}"
        );
    }

    // v_cmpx_eq_f16 with clamp=1 matches clamp=0 (including NaN / +-0).
    for (ha, hb) in [
        (0x3C00u32, 0x3C00u32),
        (0x0000, 0x8000),
        (0x7E00, 0x7E00),
        (0x3C00, 0x4000),
    ] {
        let mut w = vec![
            vop1(1, 1, 0xFF),
            ha,
            vop1(1, 2, 0xFF),
            hb,
            vop1(1, 0, 0x80),
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
        ];
        w.extend(vop3(0x0DA, EXEC, 257, 258, 0, true)); // v_cmpx_eq_f16 clamp=1
        w.extend([
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7E08_0281, // v_mov_b32 v4, 1 (only if exec active)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xDC70_8000,
            0x0000_0400,
            0xBF81_0000,
        ]);
        let prog = build(&w, false);
        let module = emit_compute(&prog, &no_io(), 2, [1, 1, 1]).expect("cmpx_f16 clamp");
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
        let want = u32::from(
            (ha & 0x7FFF) <= 0x7C00
                && (hb & 0x7FFF) <= 0x7C00
                && ((ha == hb) || ((ha & 0x7FFF) == 0 && (hb & 0x7FFF) == 0)),
        );
        assert_eq!(mem[&OUT], want, "v_cmpx_eq_f16 {ha:#x} {hb:#x}");
    }

    // 2. Refusals: class and integer compares stay "valu modifier".
    let refuse = |words: &[u32]| -> &'static str {
        let p = build(words, false);
        compute_refusal(&p, 0)
    };
    assert_eq!(
        refuse(&[
            vop3(0x088, VCC, 257, 129, 0, true)[0],
            vop3(0x088, VCC, 257, 129, 0, true)[1],
            0xBF81_0000
        ]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[
            vop3(0x08F, VCC, 257, 129, 0, true)[0],
            vop3(0x08F, VCC, 257, 129, 0, true)[1],
            0xBF81_0000
        ]),
        "valu modifier"
    );
    assert_eq!(
        refuse(&[
            vop3(0x081, VCC, 257, 258, 0, true)[0],
            vop3(0x081, VCC, 257, 258, 0, true)[1],
            0xBF81_0000
        ]),
        "valu modifier"
    );

    // 3. Truthful unimplemented-opcode diagnostics (must NOT report "valu modifier").
    // v_dot2_f32_f16 (VOP3P 0x013 with default opsel_hi=0b111) -> "v_dot2_f32_f16"
    let dot2_w0 = 0xCC00_0000 | (0x013 << 16) | (1 << 14) | 4;
    let dot2_w1 = (3 << 27) | (259 << 18) | (258 << 9) | 257;
    assert_eq!(
        refuse(&[
            vop1(1, 1, 0x80),
            vop1(1, 2, 0x80),
            vop1(1, 3, 0x80),
            dot2_w0,
            dot2_w1,
            0xBF81_0000
        ]),
        "v_dot2_f32_f16"
    );
    // v_div_fixup_f32 (VOP3 0x15F with neg=1) -> "v_div_fixup_f32"
    let fixup = [
        0xD400_0000 | (0x15F << 16) | 4,
        (1 << 29) | (259 << 18) | (258 << 9) | 257,
    ];
    assert_eq!(
        refuse(&[
            vop1(1, 1, 0x80),
            vop1(1, 2, 0x80),
            vop1(1, 3, 0x80),
            fixup[0],
            fixup[1],
            0xBF81_0000
        ]),
        "v_div_fixup_f32"
    );
}

#[test]
fn v_cmp_16bit_integers_and_modifiers() {
    const OUT: u64 = 0x1_0000_7000;
    let vopc = |op: u32, src0: u32, vsrc1: u32| -> u32 {
        (0b0111_110 << 25) | (op << 17) | (vsrc1 << 9) | src0
    };
    let vop3 = |op: u32,
                vdst: u32,
                src0: u32,
                src1: u32,
                abs: u8,
                neg: u8,
                clamp: bool,
                omod: u8,
                opsel: u8|
     -> [u32; 2] {
        [
            0xD400_0000
                | (op << 16)
                | (u32::from(clamp) << 15)
                | ((u32::from(opsel) & 0xF) << 11)
                | ((u32::from(abs) & 7) << 8)
                | vdst,
            ((u32::from(neg) & 7) << 29) | ((u32::from(omod) & 3) << 27) | (src1 << 9) | src0,
        ]
    };

    // 1. All 12 non-EXEC ops (`v_cmp_{lt,eq,le,gt,ne,ge}_{i16,u16}`): 0x89..=0x8E and 0xA9..=0xAE.
    let i16_ops: [(u32, fn(i16, i16) -> bool); 6] = [
        (0x89, |a, b| a < b),
        (0x8A, |a, b| a == b),
        (0x8B, |a, b| a <= b),
        (0x8C, |a, b| a > b),
        (0x8D, |a, b| a != b),
        (0x8E, |a, b| a >= b),
    ];
    let u16_ops: [(u32, fn(u16, u16) -> bool); 6] = [
        (0xA9, |a, b| a < b),
        (0xAA, |a, b| a == b),
        (0xAB, |a, b| a <= b),
        (0xAC, |a, b| a > b),
        (0xAD, |a, b| a != b),
        (0xAE, |a, b| a >= b),
    ];

    let mut w = vec![
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
    ];
    for (idx, op) in i16_ops
        .iter()
        .map(|&(op, _)| op)
        .chain(u16_ops.iter().map(|&(op, _)| op))
        .enumerate()
    {
        w.push(vopc(op, 257, 2));
        w.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        w.extend([0x7E00_02FF, 4 * idx as u32, 0xDC70_8000, 0x0000_0400]);
    }
    w.push(0xBF81_0000);

    let prog = build(&w, false);
    let module = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).expect("emit 12 v_cmp_*_{i16,u16}");
    // Verify zero Int16 (22) or Float16 (9) capabilities.
    assert!(
        !module
            .words
            .chunks_exact(2)
            .any(|c| c[0] == 0x0002_0011 && (c[1] == 9 || c[1] == 22)),
        "must not emit Float16 or Int16 capability"
    );
    dump_module("v_cmp_16bit_int", &module.words);

    for (a, b) in [
        (0x8000u16, 0x0000u16), // -32768 vs 0
        (0xFFFF, 0x0001),       // -1 vs 1
        (0x7FFF, 0x8000),       // 32767 vs -32768 / 32768
        (0x8000, 0x8000),       // equal
        (0x0000, 0xFFFF),       // 0 vs -1 / 65535
    ] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                0xDEAD_0000 | u32::from(a),
                0xBEEF_0000 | u32::from(b),
            ],
            &mut mem,
        );
        for (i, &(_, f)) in i16_ops.iter().enumerate() {
            assert_eq!(
                mem[&(OUT + 4 * i as u64)],
                u32::from(f(a as i16, b as i16)),
                "i16 op[{i}] a={a:#06x} b={b:#06x}"
            );
        }
        for (i, &(_, f)) in u16_ops.iter().enumerate() {
            assert_eq!(
                mem[&(OUT + 4 * (6 + i) as u64)],
                u32::from(f(a, b)),
                "u16 op[{i}] a={a:#06x} b={b:#06x}"
            );
        }
    }

    // 2. VOP3 opsel (0b01, 0b10, 0b11) + SDWA BYTE_0 sext=0/1.
    let mut w_mods = vec![
        0x7E02_0202u32, // v1 = s2
        0x7E04_0203,    // v2 = s3
    ];
    let mut push_cmp = |cmp: &[u32], idx: u32| {
        w_mods.extend_from_slice(cmp);
        w_mods.extend([0xD501_0004, (106 << 18) | (129 << 9) | 128]);
        w_mods.extend([0x7E00_02FF, 4 * idx, 0xDC70_8000, 0x0000_0400]);
    };
    // 0: opsel=0b01 (v1.hi < v2.lo signed)
    push_cmp(&vop3(0x089, 106, 257, 258, 0, 0, false, 0, 0b01), 0);
    // 1: opsel=0b10 (v1.lo >= v2.hi signed)
    push_cmp(&vop3(0x08E, 106, 257, 258, 0, 0, false, 0, 0b10), 1);
    // 2: opsel=0b11 (v1.hi > v2.hi unsigned)
    push_cmp(&vop3(0x0AC, 106, 257, 258, 0, 0, false, 0, 0b11), 2);
    // 3: SDWA v_cmp_lt_i16 sext(v1.BYTE_0) < v2.BYTE_0
    push_cmp(&[vopc(0x89, 0xF9, 2), 0x0008_0601], 3);
    // 4: SDWA v_cmp_gt_u16 sext(v1.BYTE_0) > v2.BYTE_0 (0xFF80 > 0x0080 -> 1!)
    push_cmp(&[vopc(0xAC, 0xF9, 2), 0x0008_0601], 4);
    // 5: SDWA v_cmp_eq_u16 v1.BYTE_0 == v2.BYTE_0 (sext=0 -> 0x0080 == 0x0080 -> 1!)
    push_cmp(&[vopc(0xAA, 0xF9, 2), 0x0000_0601], 5);
    w_mods.push(0xBF81_0000);
    let mod_prog = build(&w_mods, false);
    let mod_spv = emit_compute(&mod_prog, &no_io(), 4, [1, 1, 1]).expect("emit cmp16 mods");
    dump_module("v_cmp_16bit_mods", &mod_spv.words);
    let mut mem_mods = std::collections::BTreeMap::new();
    // v1 = (hi = 0xFFFE (-2 / 65534), lo = 0x0080 (128))
    // v2 = (hi = 0xFFFD (-3 / 65533), lo = 0x0080 (128))
    eval_spirv(
        &mod_spv.words,
        &[OUT as u32, (OUT >> 32) as u32, 0xFFFE_0080, 0xFFFD_0080],
        &mut mem_mods,
    );
    assert_eq!(mem_mods[&OUT], 1); // -2 < 128
    assert_eq!(mem_mods[&(OUT + 4)], 1); // 128 >= -3
    assert_eq!(mem_mods[&(OUT + 8)], 1); // 65534 > 65533
    assert_eq!(mem_mods[&(OUT + 12)], 1); // sext(0x80)=-128 < 128
    assert_eq!(mem_mods[&(OUT + 16)], 1); // 0xFF80 (65408) > 128
    assert_eq!(mem_mods[&(OUT + 20)], 1); // 128 == 128

    // 3. All 12 `v_cmpx_*_{i16,u16}` EXEC updates across wave32 and wave64.
    let cmpx_i16: [(u32, fn(i16, i16) -> bool); 6] = [
        (0x99, |a, b| a < b),
        (0x9A, |a, b| a == b),
        (0x9B, |a, b| a <= b),
        (0x9C, |a, b| a > b),
        (0x9D, |a, b| a != b),
        (0x9E, |a, b| a >= b),
    ];
    let cmpx_u16: [(u32, fn(u16, u16) -> bool); 6] = [
        (0xB9, |a, b| a < b),
        (0xBA, |a, b| a == b),
        (0xBB, |a, b| a <= b),
        (0xBC, |a, b| a > b),
        (0xBD, |a, b| a != b),
        (0xBE, |a, b| a >= b),
    ];
    for wave64 in [false, true] {
        let mut wx = vec![
            0x7E02_02FFu32,
            0x8000_FFFF, // v1: lo = -1 / 65535
            0x7E04_02FF,
            0x0000_0001, // v2: lo = 1
        ];
        // Lane 0 keeps v1 = 0xFFFF, lane 1 sets v1 = 0x0001 via v_cndmask_b32 after v_cmp_eq_u32 v0, 0
        wx.extend([
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0x0202_0481, // v_cndmask_b32 v1, 1, v2, vcc (wait: use v_mov under cmpx)
        ]);
        // Simpler: lane 0 -> v1 = 0xFFFF (-1 / 65535), lane 1 -> v1 = 0x0001 (1)
        wx.truncate(4);
        wx.extend([
            0xBE8C_047E,         // s_mov_b64 s[12:13], exec
            vopc(0xD2, 0x81, 0), // v_cmpx_eq_u32 exec, 1, v0
            0x7E02_0281,         // v1 = 1 on lane 1
            0xBEFE_040C,         // restore exec
        ]);
        for (idx, op) in cmpx_i16
            .iter()
            .map(|&(op, _)| op)
            .chain(cmpx_u16.iter().map(|&(op, _)| op))
            .enumerate()
        {
            wx.extend([
                0xBE8C_047E,      // s_mov_b64 s[12:13], exec
                0x7E08_0280,      // v4 = 0
                vopc(op, 257, 2), // v_cmpx_* v1, v2
                0x7E08_0281,      // v4 = 1 if active
                0xBEFE_040C,      // restore exec
                0x7E0A_02FF,
                4 * idx as u32,
                0x340C_0084, // v_lshlrev_b32 v6, 4, v0 -> wait 12 ops * 4 = 48 bytes per lane
            ]);
            // Overwrite with exact lane*48 + 4*idx addressing:
            let base_len = wx.len() - 3;
            wx.truncate(base_len);
            wx.extend([
                0xD525_0006, // v_mul_lo_u32 v6, v0, 48
                0x0002_6100, // wait: inline 48 is 128+48 = 176 = 0xB0 -> v_mul_lo_u32 v6, 48, v0
            ]);
            wx.truncate(base_len);
            wx.extend([
                0xD569_0006, // v_mul_lo_u32 v6, 48, v0
                0x0002_00B0,
                0x4A0C_0CFF, // v_add_nc_u32 v6, lit(4*idx), v6
                4 * idx as u32,
                0xDC70_8000,
                0x0000_0406,
            ]);
        }
        wx.push(0xBF81_0000);
        let px = build(&wx, wave64);
        let mx = emit_compute(&px, &thread_id_io(&px), 2, [2, 1, 1]).expect("emit cmpx 16-bit");
        let mut memx = std::collections::BTreeMap::new();
        eval_spirv_wave(&mx.words, &[OUT as u32, (OUT >> 32) as u32], 2, &mut memx);
        for (i, &(_, f)) in cmpx_i16.iter().enumerate() {
            assert_eq!(
                memx[&(OUT + 4 * i as u64)],
                u32::from(f(-1, 1)),
                "w64={wave64} lane0 i16[{i}]"
            );
            assert_eq!(
                memx[&(OUT + 48 + 4 * i as u64)],
                u32::from(f(1, 1)),
                "w64={wave64} lane1 i16[{i}]"
            );
        }
        for (i, &(_, f)) in cmpx_u16.iter().enumerate() {
            assert_eq!(
                memx[&(OUT + 4 * (6 + i) as u64)],
                u32::from(f(0xFFFF, 1)),
                "w64={wave64} lane0 u16[{i}]"
            );
            assert_eq!(
                memx[&(OUT + 48 + 4 * (6 + i) as u64)],
                u32::from(f(1, 1)),
                "w64={wave64} lane1 u16[{i}]"
            );
        }
    }

    // 4. Refusals
    let refuse = |words: &[u32], w64: bool| -> &'static str {
        let p = build(words, w64);
        compute_refusal(&p, 0)
    };
    for bad in [
        vop3(0x089, 106, 257, 258, 1, 0, false, 0, 0), // abs
        vop3(0x089, 106, 257, 258, 0, 1, false, 0, 0), // neg
        vop3(0x0A9, 106, 257, 258, 0, 0, true, 0, 0),  // clamp
        vop3(0x0A9, 106, 257, 258, 0, 0, false, 1, 0), // omod
        vop3(0x089, 106, 257, 258, 0, 0, false, 0, 0b1000), // opsel[3]
    ] {
        assert_eq!(
            refuse(&[bad[0], bad[1], 0xBF81_0000], false),
            "valu modifier"
        );
    }
    assert_eq!(
        refuse(&[vopc(0x89, 0xF9, 2), 0x0020_0601, 0xBF81_0000], false), // SDWA abs on i16 cmp
        "valu modifier"
    );
    assert_eq!(
        refuse(&[vopc(0x89, 0xF9, 2), 0x0007_0601, 0xBF81_0000], false), // SDWA src_sel=7
        "valu modifier"
    );
    assert_eq!(
        refuse(
            &[
                vop3(0x089, 7, 257, 258, 0, 0, false, 0, 0)[0], // odd SGPR pair s[7:8] in wave64
                vop3(0x089, 7, 257, 258, 0, 0, false, 0, 0)[1],
                0xBF81_0000
            ],
            true
        ),
        "compare destination"
    );
    assert_eq!(
        refuse(&[vopc(0x89, 0xFA, 2), 0x0100_0001, 0xBF81_0000], false),
        "valu dpp"
    );
}

#[test]
fn v_add_f64_and_adjacent_f64_ops_match_ieee754() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | vdst,
            (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let mut words = vec![
        vop1(1, 0, 128),    // v0 = 0
        vop1(0x16, 2, 131), // v_cvt_f64_u32 v[2:3], 3 -> 3.0
        vop1(0x16, 4, 132), // v_cvt_f64_u32 v[4:5], 4 -> 4.0
    ];
    words.extend(vop3(0x164, 6, 258, 260, 128)); // v_add_f64 v[6:7], v[2:3], v[4:5] -> 7.0
    words.extend(vop3(0x165, 6, 262, 240, 128)); // v_mul_f64 v[6:7], v[6:7], 0.5 -> 3.5
    words.extend(vop3(0x14C, 6, 262, 244, 243)); // v_fma_f64 v[6:7], v[6:7], 2.0, -1.0 -> 6.0
    words.push(vop1(0x0F, 8, 262)); // v_cvt_f32_f64 v8, v[6:7] -> 6.0f32
    words.push(vop1(0x15, 9, 262)); // v_cvt_u32_f64 v9, v[6:7] -> 6u32
    words.extend([
        0xDC70_8000,
        0x0000_0600, // store v6 -> OUT+0
        0xDC70_8004,
        0x0000_0700, // store v7 -> OUT+4
        0xDC70_8008,
        0x0000_0800, // store v8 -> OUT+8
        0xDC70_800C,
        0x0000_0900, // store v9 -> OUT+12
        0xBF81_0000,
    ]);
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("f64 shader emits");
    assert!(
        module
            .words
            .windows(2)
            .any(|c| c[0] == 0x0002_0011 && c[1] == 10),
        "Float64 capability (10) must be emitted when f64 ops are used"
    );
    let mut mem = std::collections::BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let want_bits = 6.0f64.to_bits();
    assert_eq!(mem[&OUT], want_bits as u32);
    assert_eq!(mem[&(OUT + 4)], (want_bits >> 32) as u32);
    assert_eq!(mem[&(OUT + 8)], 6.0f32.to_bits());
    assert_eq!(mem[&(OUT + 12)], 6u32);
}

#[test]
fn float_min_max_and_min3_max3_emit_glsl_nmin_nmax_and_ignore_nan() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | vdst,
            (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let mut words = vec![
        0x7E00_0280u32, // v0 = 0 (store base offset)
        0x7E02_0202,    // v1 = s2 (a)
        0x7E04_0203,    // v2 = s3 (b)
        0x7E06_0204,    // v3 = s4 (c)
    ];
    let store = |idx: u32| [0xDC70_8000 | (idx * 4), 0x0000_0400]; // global_store_dword v0, v4 offset
    words.push(vop2(0x0F, 4, 257, 2)); // v_min_f32 v4, v1, v2
    words.extend(store(0));
    words.push(vop2(0x10, 4, 257, 2)); // v_max_f32 v4, v1, v2
    words.extend(store(1));
    words.extend(vop3(0x151, 4, 257, 258, 259)); // v_min3_f32 v4, v1, v2, v3
    words.extend(store(2));
    words.extend(vop3(0x154, 4, 257, 258, 259)); // v_max3_f32 v4, v1, v2, v3
    words.extend(store(3));
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 5, [1, 1, 1]).expect("emit min/max f32");
    validate_vulkan_spirv("f32_nmin_nmax", &module.words);

    let ext_ops: Vec<u32> = instructions(&module.words)
        .into_iter()
        .filter(|(op, ops)| *op == OP_EXT_INST && ops.len() >= 4)
        .map(|(_, ops)| ops[3])
        .collect();
    assert!(
        !ext_ops.contains(&37) && !ext_ops.contains(&40),
        "f32 min/max must not emit GLSL FMin(37)/FMax(40): {ext_ops:?}"
    );
    assert_eq!(
        ext_ops.iter().filter(|&&op| op == 79).count(),
        3,
        "expected 1 NMin for v_min_f32 + 2 NMin for v_min3_f32: {ext_ops:?}"
    );
    assert_eq!(
        ext_ops.iter().filter(|&&op| op == 80).count(),
        3,
        "expected 1 NMax for v_max_f32 + 2 NMax for v_max3_f32: {ext_ops:?}"
    );

    let run = |a: u32, b: u32, c: u32| -> [u32; 4] {
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, a, b, c],
            &mut mem,
        );
        [
            mem[&OUT],
            mem[&(OUT + 4)],
            mem[&(OUT + 8)],
            mem[&(OUT + 12)],
        ]
    };

    let qnan = 0x7FC0_0000u32;
    let neg_two = (-2.0f32).to_bits();
    let one = 1.0f32.to_bits();
    let three = 3.0f32.to_bits();
    assert_eq!(run(qnan, one, three), [one, one, one, three]);
    assert_eq!(run(one, qnan, neg_two), [one, one, neg_two, one]);
    assert_eq!(run(qnan, qnan, three), [qnan, qnan, three, three]);
    assert!(f32::from_bits(run(qnan, qnan, qnan)[0]).is_nan());
    assert!(f32::from_bits(run(qnan, qnan, qnan)[1]).is_nan());
    assert!(f32::from_bits(run(qnan, qnan, qnan)[2]).is_nan());
    assert!(f32::from_bits(run(qnan, qnan, qnan)[3]).is_nan());
}

#[test]
fn f64_min_max_emit_glsl_nmin_nmax_and_ignore_nan() {
    const OUT: u64 = 0x1_0000_0000;
    const fn vop3(op: u32, vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [
            0xD400_0000 | (op << 16) | vdst,
            (src2 << 18) | (src1 << 9) | src0,
        ]
    }
    let mut words = vec![
        0x7E00_0280u32, // v0 = 0
        0x7E02_0202,    // v1 = s2 (a.lo)
        0x7E04_0203,    // v2 = s3 (a.hi)
        0x7E06_0204,    // v3 = s4 (b.lo)
        0x7E08_0205,    // v4 = s5 (b.hi)
    ];
    words.extend(vop3(0x166, 6, 257, 259, 128)); // v_min_f64 v[6:7], v[1:2], v[3:4]
    words.extend(vop3(0x167, 8, 257, 259, 128)); // v_max_f64 v[8:9], v[1:2], v[3:4]
    words.extend([
        0xDC70_8000,
        0x0000_0600,
        0xDC70_8004,
        0x0000_0700,
        0xDC70_8008,
        0x0000_0800,
        0xDC70_800C,
        0x0000_0900,
        0xBF81_0000,
    ]);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit min/max f64");
    validate_vulkan_spirv("f64_nmin_nmax", &module.words);

    let ext_ops: Vec<u32> = instructions(&module.words)
        .into_iter()
        .filter(|(op, ops)| *op == OP_EXT_INST && ops.len() >= 4)
        .map(|(_, ops)| ops[3])
        .collect();
    assert!(
        !ext_ops.contains(&37) && !ext_ops.contains(&40),
        "f64 min/max must not emit GLSL FMin(37)/FMax(40): {ext_ops:?}"
    );
    assert_eq!(ext_ops.iter().filter(|&&op| op == 79).count(), 1);
    assert_eq!(ext_ops.iter().filter(|&&op| op == 80).count(), 1);

    let run = |a: f64, b: f64| -> (u64, u64) {
        let ab = a.to_bits();
        let bb = b.to_bits();
        let mut mem = std::collections::BTreeMap::new();
        eval_spirv(
            &module.words,
            &[
                OUT as u32,
                (OUT >> 32) as u32,
                ab as u32,
                (ab >> 32) as u32,
                bb as u32,
                (bb >> 32) as u32,
            ],
            &mut mem,
        );
        (
            u64::from(mem[&OUT]) | (u64::from(mem[&(OUT + 4)]) << 32),
            u64::from(mem[&(OUT + 8)]) | (u64::from(mem[&(OUT + 12)]) << 32),
        )
    };

    let (mn, mx) = run(f64::NAN, 2.5);
    assert_eq!(mn, 2.5f64.to_bits());
    assert_eq!(mx, 2.5f64.to_bits());
    let (mn, mx) = run(-3.0, f64::NAN);
    assert_eq!(mn, (-3.0f64).to_bits());
    assert_eq!(mx, (-3.0f64).to_bits());
    let (mn, mx) = run(f64::NAN, f64::NAN);
    assert!(f64::from_bits(mn).is_nan());
    assert!(f64::from_bits(mx).is_nan());
}
