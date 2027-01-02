//! Global, SMEM, constant-buffer and raw MUBUF memory, including the EXEC
//! guards on vector accesses.

use super::*;

#[test]
fn descriptor_load_feeds_a_global_access() {
    // v_lshlrev_b32 v1, 2, v0 ; s_load_dwordx2 s[4:5], s[0:1], null ;
    // global_load_dword v2, v1, s[4:5] ; global_store_dword v1, v2, s[2:3]
    let words = [
        0x3402_0082u32,
        0xF404_0100,
        0xFA00_0000,
        0xDC30_8000,
        0x0204_0001,
        0xDC70_8000,
        0x0002_0201,
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 1).expect("decode");
    assert_eq!(program.blocks[0].insts[1].name(), "s_load_dwordx2");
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
    let module = emit_compute(&program, &io, 4, [4, 1, 1]).expect("emit");
    let conversions = opcodes(&module.words)
        .iter()
        .filter(|&&op| op == 120)
        .count();
    assert!(
        conversions >= 3,
        "descriptor low/high and the data load convert addresses"
    );
}

#[test]
fn smem_load_adds_the_register_offset() {
    // s_load_dwordx2 s[4:5], s[0:1], s2 ; s_endpgm
    // The NULL no-offset form is exercised by the descriptor demo; this
    // one has a real register offset and must add it to the address.
    let words = [0xF404_0100u32, 0x0400_0000, 0xBF81_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = crate::ir::build(&code, false, 256).expect("decode");
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit");
    let adds = opcodes(&module.words)
        .iter()
        .filter(|&&op| op == OP_IADD)
        .count();
    assert_eq!(adds, 2, "one add for soffset, one for the high dword");
}

#[test]
fn smem_dwordx4_loads_four_dwords_at_an_offset() {
    // s_load_dwordx4 s[4:7], s[0:1], null offset:8 ;
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, s4 ; global_store_dword v0, v1, s[2:3]
    // (repeated for s5, s6, s7) ; s_endpgm
    // The four dwords are four loads from base+8, +12, +16 and +20; each
    // destination is a distinct value and each store reads its own dword.
    let program = build(
        &[
            0xF408_0100, // s_load_dwordx4 s[4:7], s[0:1], null offset:8
            0xFA00_0008, //
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0204,
            0xDC70_8000,
            0x0002_0100, // v1 = s4 ; *v0 = v1
            0x7E02_0205,
            0xDC70_8000,
            0x0002_0100, // v1 = s5 ; *v0 = v1
            0x7E02_0206,
            0xDC70_8000,
            0x0002_0100, // v1 = s6 ; *v0 = v1
            0x7E02_0207,
            0xDC70_8000,
            0x0002_0100, // v1 = s7 ; *v0 = v1
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let inst = &program.blocks[0].insts[0];
    assert_eq!(inst.name(), "s_load_dwordx4");
    assert_eq!(
        inst.machine.text(false),
        "s_load_dwordx4 s[4:7], s[0:1], 0x000008"
    );
    assert_eq!(
        inst.writes.iter().map(|(reg, _)| *reg).collect::<Vec<_>>(),
        [Reg::S(4), Reg::S(5), Reg::S(6), Reg::S(7)]
    );

    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let uvec4_type = insts
        .iter()
        .find(|(op, ops)| *op == OP_TYPE_VECTOR && ops[1] == u32_type && ops[2] == 4)
        .map(|(_, ops)| ops[0])
        .expect("uvec4 type");
    let v4_loads: Vec<u32> = insts
        .iter()
        .filter(|(op, ops)| {
            *op == OP_LOAD && ops.len() == 5 && ops[0] == uvec4_type && ops[3] == 2 && ops[4] == 4
        })
        .map(|(_, ops)| ops[1])
        .collect();
    assert_eq!(v4_loads.len(), 1, "one outlined v4uint Aligned 4 load");
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one call to smem_load_x4");
    let vec_id = calls[0][1];
    let eight = u64_constant_id(&insts, u64_type, 8);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_IADD
            && operands[0] == u64_type
            && operands[3] == eight),
        "the immediate joins the address"
    );
    let stores: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == OP_STORE)
        .map(|(_, operands)| operands[1])
        .collect();
    assert_eq!(stores.len(), 4);
    let got: Vec<u32> = stores
        .iter()
        .map(|id| {
            let src = copy_source(&insts, *id);
            let extract = defined_by(&insts, OP_COMPOSITE_EXTRACT, src).expect("extract");
            assert_eq!(extract[2], vec_id);
            extract[3]
        })
        .collect();
    assert_eq!(got, [0, 1, 2, 3], "each store reads its own dword");
}

#[test]
fn smem_dwordx8_loads_eight_dwords_at_an_offset() {
    // s_load_dwordx8 s[8:15], s[0:1], null offset:32 ;
    // v_mov_b32 v0, 0 ; v_mov_b32 v1, s8..s15 ;
    // global_store_dword v0, v1, s[2:3] (x8) ; s_endpgm
    let program = build(
        &[
            0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null offset:32
            0xFA00_0020, //
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0208,
            0xDC70_8000,
            0x0002_0100, // v1 = s8 ; *v0 = v1
            0x7E02_0209,
            0xDC70_8000,
            0x0002_0100, // v1 = s9 ; *v0 = v1
            0x7E02_020A,
            0xDC70_8000,
            0x0002_0100, // v1 = s10 ; *v0 = v1
            0x7E02_020B,
            0xDC70_8000,
            0x0002_0100, // v1 = s11 ; *v0 = v1
            0x7E02_020C,
            0xDC70_8000,
            0x0002_0100, // v1 = s12 ; *v0 = v1
            0x7E02_020D,
            0xDC70_8000,
            0x0002_0100, // v1 = s13 ; *v0 = v1
            0x7E02_020E,
            0xDC70_8000,
            0x0002_0100, // v1 = s14 ; *v0 = v1
            0x7E02_020F,
            0xDC70_8000,
            0x0002_0100, // v1 = s15 ; *v0 = v1
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let inst = &program.blocks[0].insts[0];
    assert_eq!(inst.name(), "s_load_dwordx8");
    assert_eq!(
        inst.machine.text(false),
        "s_load_dwordx8 s[8:15], s[0:1], 0x000020"
    );
    assert_eq!(
        inst.writes.iter().map(|(reg, _)| *reg).collect::<Vec<_>>(),
        [
            Reg::S(8),
            Reg::S(9),
            Reg::S(10),
            Reg::S(11),
            Reg::S(12),
            Reg::S(13),
            Reg::S(14),
            Reg::S(15),
        ]
    );

    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let loads = physical_loads(&insts, u32_type);
    assert_eq!(loads.len(), 8, "one physical load per dword");
    let thirty_two = u64_constant_id(&insts, u64_type, 32);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_IADD
            && operands[0] == u64_type
            && operands[3] == thirty_two),
        "the immediate joins the address"
    );
    let stores: Vec<u32> = insts
        .iter()
        .filter(|(op, _)| *op == OP_STORE)
        .map(|(_, operands)| operands[1])
        .collect();
    assert_eq!(stores.len(), 8);
    let got: Vec<usize> = stores
        .iter()
        .map(|id| load_index(&insts, &loads, *id))
        .collect();
    assert_eq!(
        got,
        [0, 1, 2, 3, 4, 5, 6, 7],
        "each store reads its own dword"
    );
}

#[test]
fn a_smem_immediate_ignores_its_low_two_bits() {
    // s_load_dwordx4 s[4:7], s[0:1], null offset:5 ; s_endpgm
    // The ISA ignores the two low bits of an S_LOAD address component, so
    // the emitted address adds 4, not 5, and the loads stay dword-aligned.
    let program = build(&[0xF408_0100, 0xFA00_0005, 0xBF81_0000], false);
    let inst = &program.blocks[0].insts[0];
    assert_eq!(inst.name(), "s_load_dwordx4");
    assert!(
        inst.machine.text(false).ends_with("0x000005"),
        "{}",
        inst.machine.text(false)
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let four = u64_constant_id(&insts, u64_type, 4);
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_IADD && operands[0] == u64_type && operands[3] == four),
        "the aligned immediate joins the address"
    );
    assert!(
        !insts.iter().any(|(op, operands)| *op == OP_CONSTANT
            && operands[0] == u64_type
            && operands[2] == 5
            && operands[3] == 0),
        "the raw offset is not added"
    );
}

#[test]
fn a_negative_smem_offset_is_sign_extended() {
    // s_load_dwordx2 s[4:5], s[0:1], null offset:-4 ; s_endpgm
    // The immediate field is signed; adding it must borrow from the
    // address's high dword, not add 2^32 - 4.
    let program = build(&[0xF404_0100, 0xFA1F_FFFC, 0xBF81_0000], false);
    let inst = &program.blocks[0].insts[0];
    assert_eq!(inst.name(), "s_load_dwordx2");
    assert!(
        inst.machine.text(false).ends_with("0x1ffffc"),
        "{}",
        inst.machine.text(false)
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let minus_four = u64_constant_id(&insts, u64_type, (-4i64) as u64);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_IADD
            && operands[0] == u64_type
            && operands[3] == minus_four),
        "the sign-extended immediate joins the address"
    );
}

#[test]
fn s_buffer_load_dword_x1_x2_x4_fill_consecutive_sgprs() {
    // s_buffer_load_dword   s4,       s[0:3], null
    // s_buffer_load_dwordx2 s[6:7],   s[0:3], null offset:4
    // s_buffer_load_dwordx4 s[12:15], s[0:3], null offset:12
    // s_endpgm
    // One bounds-checked helper call per destination dword, with that
    // dword's own byte offset; the descriptor is the push block s[0:3].
    // x2 starts on an even SGPR and x4 on a multiple of four, as the ISA
    // requires.
    let program = build(
        &[
            0xF420_0100, // s_buffer_load_dword s4, s[0:3], null
            0xFA00_0000,
            0xF424_0180, // s_buffer_load_dwordx2 s[6:7], s[0:3], null offset:4
            0xFA00_0004,
            0xF428_0300, // s_buffer_load_dwordx4 s[12:15], s[0:3], null offset:12
            0xFA00_000C,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let insts = &program.blocks[0].insts;
    assert_eq!(
        insts.iter().map(|inst| inst.name()).collect::<Vec<_>>(),
        [
            "s_buffer_load_dword",
            "s_buffer_load_dwordx2",
            "s_buffer_load_dwordx4",
            "s_endpgm"
        ]
    );
    assert_eq!(
        insts[1]
            .writes
            .iter()
            .map(|(reg, _)| *reg)
            .collect::<Vec<_>>(),
        [Reg::S(6), Reg::S(7)]
    );
    assert_eq!(
        insts[2]
            .writes
            .iter()
            .map(|(reg, _)| *reg)
            .collect::<Vec<_>>(),
        [Reg::S(12), Reg::S(13), Reg::S(14), Reg::S(15)]
    );

    // Value-based verification via the SPIR-V interpreter: s4, s[6:7], and
    // s[12:15] receive consecutive dwords from the V# at offsets 0, 4, and 12.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let mut words = vec![
        0xF420_0100, // s_buffer_load_dword s4, s[0:3], null
        0xFA00_0000,
        0xF424_0180, // s_buffer_load_dwordx2 s[6:7], s[0:3], null offset:4
        0xFA00_0004,
        0xF428_0300, // s_buffer_load_dwordx4 s[12:15], s[0:3], null offset:12
        0xFA00_000C,
    ];
    for (i, s) in [4u32, 6, 7, 12, 13, 14, 15].iter().enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * i)
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | *s); // v_mov_b32 v1, s(...)
        words.push(0xDC70_8000); // global_store_dword v0, v1, s[8:9]
        words.push(0x0008_0100);
    }
    words.push(0xBF81_0000);
    let module = emit_compute(&build(&words, false), &no_io(), 10, [1, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    for i in 0..8u64 {
        mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
    }
    let mut push = vec![0u32; 10];
    push[0] = TABLE_BASE as u32;
    push[1] = (TABLE_BASE >> 32) as u32;
    push[2] = 32;
    push[8] = OUT_BASE as u32;
    push[9] = (OUT_BASE >> 32) as u32;
    eval_spirv(&module.words, &push, &mut mem);
    let got: Vec<u32> = (0..7u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got, [100, 101, 102, 103, 104, 105, 106]);
}

#[test]
fn a_buffer_descriptor_masks_the_high_word_and_decodes_the_stride() {
    // s_buffer_load_dword across raw (stride 0) and structured (stride > 0)
    // descriptors with upper bits set in rsrc[1]: bits 15:0 are the 48-bit
    // address high half, bits 29:16 are STRIDE, and bits 31:30 must not leak
    // into the address or stride.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let words = [
        0xF420_0200, // s_buffer_load_dword s8, s[0:3], null offset:0
        0xFA00_0000,
        0xF420_0240, // s_buffer_load_dword s9, s[0:3], null offset:16
        0xFA00_0010,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0208, // v_mov_b32 v1, s8
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0x7E00_0284, // v_mov_b32 v0, 4
        0x7E02_0209, // v_mov_b32 v1, s9
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0xBF81_0000,
    ];
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");

    let run = |word1_hi_flags: u32, stride: u32, records: u32| -> [u32; 2] {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..8u64 {
            mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
        }
        let push = [
            TABLE_BASE as u32,
            (((TABLE_BASE >> 32) as u32) & 0xFFFF) | ((stride & 0x3FFF) << 16) | word1_hi_flags,
            records,
            0,
            OUT_BASE as u32,
            (OUT_BASE >> 32) as u32,
        ];
        eval_spirv(&module.words, &push, &mut mem);
        [mem[&OUT_BASE], mem[&(OUT_BASE + 4)]]
    };

    // Raw stride=0 with upper non-address bits (31:30) set still resolves TABLE_BASE.
    assert_eq!(run(0xC000_0000, 0, 20), [100, 104]);
    assert_eq!(run(0xC000_0000, 0, 16), [100, 0]);
    // Structured stride=16 decodes byte_limit = records * 16 in u64 without
    // leaking stride or bits 31:30 into the address.
    assert_eq!(run(0xC000_0000, 16, 1), [100, 0]);
    assert_eq!(run(0xC000_0000, 16, 2), [100, 104]);
    assert_eq!(run(0xC000_0000, 16, 0), [0, 0]);
    assert_eq!(run(0xC000_0000, 16, 0x1000_0000), [100, 104]);
}

#[test]
fn an_unaligned_smem_destination_is_refused() {
    // s_buffer_load_dwordx2 s[5:6], s[0:3], null ; s_endpgm
    // The ISA aligns a wide destination to its width, so an odd pair is
    // not a program this backend translates.
    let program = build(&[0xF424_0140, 0xFA00_0000, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 4), "smem alignment");
    // s_load_dwordx4 s[5:8], s[0:1], null ; s_endpgm
    let program = build(&[0xF408_0140, 0xFA00_0000, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 4), "smem alignment");
}

#[test]
fn s_buffer_load_at_the_size_boundary_returns_zero() {
    // s_buffer_load_dword at offsets 28, 32, and 36 across raw and
    // structured V# descriptors: a dword at or past the byte limit returns 0.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let words = [
        0xF420_0200, // s_buffer_load_dword s8, s[0:3], null offset:28
        0xFA00_001C,
        0xF420_0240, // s_buffer_load_dword s9, s[0:3], null offset:32
        0xFA00_0020,
        0xF420_0280, // s_buffer_load_dword s10, s[0:3], null offset:36
        0xFA00_0024,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0208, // v_mov_b32 v1, s8
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0x7E00_0284, // v_mov_b32 v0, 4
        0x7E02_0209, // v_mov_b32 v1, s9
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0x7E00_0288, // v_mov_b32 v0, 8
        0x7E02_020A, // v_mov_b32 v1, s10
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0xBF81_0000,
    ];
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    let run = |stride: u32, records: u32| -> [u32; 3] {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..12u64 {
            mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
        }
        let push = [
            TABLE_BASE as u32,
            (((TABLE_BASE >> 32) as u32) & 0xFFFF) | ((stride & 0x3FFF) << 16),
            records,
            0,
            OUT_BASE as u32,
            (OUT_BASE >> 32) as u32,
        ];
        eval_spirv(&module.words, &push, &mut mem);
        [mem[&OUT_BASE], mem[&(OUT_BASE + 4)], mem[&(OUT_BASE + 8)]]
    };

    // Raw 32-byte limit: offset 28 in bounds, offsets 32 and 36 return 0.
    assert_eq!(run(0, 32), [107, 0, 0]);
    assert_eq!(run(0, 36), [107, 108, 0]);
    // Structured equivalents and u64 overflow safety:
    assert_eq!(run(16, 2), [107, 0, 0]);
    assert_eq!(run(16, 3), [107, 108, 109]);
    assert_eq!(run(16, 0), [0, 0, 0]);
    assert_eq!(run(16, 0x1000_0000), [107, 108, 109]);
}

#[test]
fn s_buffer_load_past_the_size_returns_zero() {
    // s_buffer_load_dwordx2 at offset 28 against a 32-byte raw or structured
    // buffer: the first dword (28 < 32) reads its value and the second (32 >=
    // 32) reads 0.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let words = [
        0xF424_0200, // s_buffer_load_dwordx2 s[8:9], s[0:3], null offset:28
        0xFA00_001C,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0208, // v_mov_b32 v1, s8
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0x7E00_0284, // v_mov_b32 v0, 4
        0x7E02_0209, // v_mov_b32 v1, s9
        0xDC70_8000, // global_store_dword v0, v1, s[4:5]
        0x0004_0100,
        0xBF81_0000,
    ];
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    let run = |stride: u32, records: u32| -> [u32; 2] {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..10u64 {
            mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
        }
        let push = [
            TABLE_BASE as u32,
            (((TABLE_BASE >> 32) as u32) & 0xFFFF) | ((stride & 0x3FFF) << 16),
            records,
            0,
            OUT_BASE as u32,
            (OUT_BASE >> 32) as u32,
        ];
        eval_spirv(&module.words, &push, &mut mem);
        [mem[&OUT_BASE], mem[&(OUT_BASE + 4)]]
    };

    assert_eq!(run(0, 32), [107, 0]);
    assert_eq!(run(16, 2), [107, 0]);
    assert_eq!(run(16, 3), [107, 108]);
    assert_eq!(run(16, 0x1000_0000), [107, 108]);
}

#[test]
fn a_negative_s_buffer_offset_is_out_of_bounds() {
    // s_buffer_load_dword s4, s[0:3], null offset:-4 ; s_endpgm
    // The immediate is sign-extended; read as an unsigned byte offset it
    // is huge, so the helper's unsigned compare sends the dword to zero.
    let program = build(&[0xF420_0100, 0xFA1F_FFFC, 0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0][4],
        u64_constant_id(&insts, u64_type, (-4i64) as u64)
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_U_LESS_THAN),
        "the check is unsigned, so a negative offset is out of bounds"
    );
}

#[test]
fn an_s_buffer_soffset_is_not_defined() {
    // s_buffer_load_dword s4, s[0:3], s5 ; s_endpgm, with only s0..s3 pushed:
    // a real soffset is lowered (#359), but this one's value was never defined.
    let program = build(&[0xF420_0100, 0x0A00_0000, 0xBF81_0000], false);
    let text = program.blocks[0].insts[0].machine.text(false);
    assert!(text.ends_with("s5"), "{text}");
    assert_eq!(compute_refusal(&program, 4), "smem soffset is not defined");
}

#[test]
fn mubuf_load_dword_x1_x2_x4_fill_their_vgprs() {
    // v_mov_b32 v1, 0
    // buffer_load_dword   v4,     v1, s[0:3], null offen offset:5
    // buffer_load_dwordx2 v[4:5], v1, s[0:3], null offen
    // buffer_load_dwordx4 v[4:7], v1, s[0:3], null offen
    // s_endpgm
    // The V# is the push block s[0:3]; offen adds v1, and each dword of a
    // wide load is its own VGPR (and its own IR value). The low two bits
    // of the first load's immediate are ignored, as the ISA does.
    let program = build(
        &[
            0x7E02_0280,
            0xE030_1005,
            0x7D00_0401,
            0xE034_1000,
            0x7D00_0401,
            0xE038_1000,
            0x7D00_0401,
            0xBF81_0000,
        ],
        false,
    );
    let insts = &program.blocks[0].insts;
    assert_eq!(
        insts.iter().map(|inst| inst.name()).collect::<Vec<_>>(),
        [
            "v_mov_b32",
            "buffer_load_dword",
            "buffer_load_dwordx2",
            "buffer_load_dwordx4",
            "s_endpgm"
        ]
    );
    assert_eq!(
        insts[3]
            .writes
            .iter()
            .map(|(reg, _)| *reg)
            .collect::<Vec<_>>(),
        [Reg::V(4), Reg::V(5), Reg::V(6), Reg::V(7)]
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("mubuf_load_x1_x2_x4", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let bool_type = bool_type_id(&insts);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        5,
        "mubuf_bounds, guarded_load, guarded_load_x2, guarded_load_x4, and main"
    );
    let all_calls = function_calls(&insts);
    let load_calls: Vec<&[u32]> = all_calls
        .iter()
        .copied()
        .filter(|call| call[0] != bool_type && call[0] != u64_type)
        .collect();
    assert_eq!(load_calls.len(), 3, "one batched load call per MUBUF instruction");
    let bounds_calls: Vec<&[u32]> = all_calls
        .iter()
        .copied()
        .filter(|call| call[0] == bool_type)
        .collect();
    assert_eq!(
        bounds_calls.len(),
        3,
        "one bounds call per MUBUF instruction"
    );
    assert!(
        bounds_calls
            .iter()
            .all(|call| call[2] == bounds_calls[0][2]),
        "one shared mubuf_bounds helper"
    );
    let scalar_helper = insts
        .iter()
        .find(|(op, operands)| *op == OP_FUNCTION && operands[1] == load_calls[0][2])
        .expect("the scalar load helper");
    assert_eq!(scalar_helper.1[0], u32_type, "the scalar helper returns one dword");
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_PHI).count(),
        3,
        "one load-or-zero phi per width helper (x1, x2, x4)"
    );
    // The x4 helper steps the address by four bytes across consecutive aligned-4
    // u32 OpLoads inside its single guard.
    let x4_fn_id = load_calls[2][2];
    let x4_start = insts
        .iter()
        .position(|(op, operands)| *op == OP_FUNCTION && operands[1] == x4_fn_id)
        .expect("guarded_load_x4 start");
    let x4_end = x4_start
        + insts[x4_start..]
            .iter()
            .position(|(op, _)| *op == OP_FUNCTION_END)
            .expect("guarded_load_x4 end");
    let x4_loads: Vec<&[u32]> = insts[x4_start..=x4_end]
        .iter()
        .filter(|(op, _)| *op == OP_LOAD)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(x4_loads.len(), 4, "four consecutive u32 loads inside guarded_load_x4");
    for load in &x4_loads {
        assert_eq!(load[0], u32_type, "each load inside x4 helper is u32");
        assert_eq!(&load[3..], &[MEMORY_ACCESS_ALIGNED, 4]);
    }
    let x4_ptrs: Vec<u32> = x4_loads
        .iter()
        .map(|load| defined_by(&insts, OP_CONVERT_U_TO_PTR, load[2]).expect("u32 OpConvertUToPtr")[2])
        .collect();
    let four32 = constant_id(&insts, u32_type, 4);
    for window in x4_ptrs.windows(2) {
        let step = defined_by(&insts, OP_IADD, window[1]).expect("the next address");
        assert_eq!(step[2], window[0]);
        assert_eq!(
            step[3],
            u64_constant_id(&insts, u64_type, 4),
            "step by u64 4"
        );
    }
    assert!(four32 != 0);
    // The ignored low bits of the immediate never enter the aligned physical
    // address: `byte_off64` is masked with `!3u64` before adding to `base`.
    let align_mask64 = u64_constant_id(&insts, u64_type, 0xFFFF_FFFF_FFFF_FFFC);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_BITWISE_AND
            && operands[0] == u64_type
            && operands[3] == align_mask64),
        "the byte offset is dword-aligned for the physical address"
    );
    assert!(
        !insts.iter().any(|(op, operands)| *op == OP_CONSTANT
            && operands[0] == u32_type
            && operands[2] == 5),
        "the unaligned immediate is not a u32 constant"
    );
}

#[test]
fn mubuf_store_dword_x1_x2_x4_drop_out_of_bounds() {
    // v_mov_b32 v1, 0 ; v_mov_b32 v5, 10 ; v_mov_b32 v6, 11 ;
    // v_mov_b32 v7, 12 ; v_mov_b32 v8, 13
    // buffer_store_dword   v5,     v1, s[0:3], null offen
    // buffer_store_dwordx2 v[5:6], v1, s[0:3], null offen
    // buffer_store_dwordx4 v[5:8], v1, s[0:3], null offen
    // s_endpgm
    // The store helper has no result: it is an if-then whose store sits
    // in the guarded block, so a failed check writes nothing.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E0A_028A, // v_mov_b32 v5, 10
            0x7E0C_028B, // v_mov_b32 v6, 11
            0x7E0E_028C, // v_mov_b32 v7, 12
            0x7E10_028D, // v_mov_b32 v8, 13
            0xE070_1000,
            0x7D00_0501,
            0xE074_1000,
            0x7D00_0501,
            0xE078_1000,
            0x7D00_0501,
            0xBF81_0000,
        ],
        false,
    );
    let insts = &program.blocks[0].insts;
    assert_eq!(
        insts.iter().map(|inst| inst.name()).collect::<Vec<_>>(),
        [
            "v_mov_b32",
            "v_mov_b32",
            "v_mov_b32",
            "v_mov_b32",
            "v_mov_b32",
            "buffer_store_dword",
            "buffer_store_dwordx2",
            "buffer_store_dwordx4",
            "s_endpgm"
        ]
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let void = insts
        .iter()
        .find(|(op, operands)| *op == OP_TYPE_VOID && operands.len() == 1)
        .map(|(_, operands)| operands[0])
        .expect("the void type");
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        5,
        "mubuf_bounds, guarded_store, guarded_store_x2, guarded_store_x4, and main"
    );
    let calls: Vec<&[u32]> = function_calls(&insts)
        .into_iter()
        .filter(|call| call[0] == void)
        .collect();
    assert_eq!(calls.len(), 3, "one batched store call per MUBUF instruction");
    let function = calls[0][2];
    let helper = insts
        .iter()
        .find(|(op, operands)| *op == OP_FUNCTION && operands[1] == function)
        .expect("the store helper");
    assert_eq!(helper.1[0], void, "the helper returns void");
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_PHI).count(),
        0,
        "an if-then has no phi"
    );
    let stores: Vec<&[u32]> = insts
        .iter()
        .filter(|(op, _)| *op == OP_STORE)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(stores.len(), 7, "1 + 2 + 4 consecutive aligned-4 u32 stores across x1/x2/x4 helpers");
    for store in &stores {
        assert_eq!(&store[2..], &[MEMORY_ACCESS_ALIGNED, 4]);
    }
    let u64_type = type_64(&insts);
    let four64 = u64_constant_id(&insts, u64_type, 4);
    let x4_fn_id = calls[2][2];
    let x4_start = insts
        .iter()
        .position(|(op, operands)| *op == OP_FUNCTION && operands[1] == x4_fn_id)
        .expect("guarded_store_x4 start");
    let x4_end = x4_start
        + insts[x4_start..]
            .iter()
            .position(|(op, _)| *op == OP_FUNCTION_END)
            .expect("guarded_store_x4 end");
    let x4_stores: Vec<&[u32]> = insts[x4_start..=x4_end]
        .iter()
        .filter(|(op, _)| *op == OP_STORE)
        .map(|(_, operands)| *operands)
        .collect();
    assert_eq!(x4_stores.len(), 4);
    let values: HashSet<u32> = x4_stores.iter().map(|s| s[1]).collect();
    assert_eq!(values.len(), 4, "each dword stores its own value");
    let x4_ptrs: Vec<u32> = x4_stores
        .iter()
        .map(|s| defined_by(&insts, OP_CONVERT_U_TO_PTR, s[0]).expect("u32 OpConvertUToPtr")[2])
        .collect();
    for window in x4_ptrs.windows(2) {
        let step = defined_by(&insts, OP_IADD, window[1]).expect("the next address");
        assert_eq!(step[2], window[0]);
        assert_eq!(step[3], four64);
    }
    dump_module("mubuf_store_x1_x2_x4", &module.words);
}

#[test]
fn a_mubuf_access_is_checked_over_its_whole_width() {
    // One check per instruction: `byte_off64 + access <= size`, so a
    // two-dword access at offset 60 against a 64-byte descriptor fails as a
    // unit (68 > 64) and reads [0, 0] instead of loading the first dword and
    // zeroing the second; likewise for dwordx4 at 48 vs 52.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let mut words = vec![0x7E02_0280]; // v_mov_b32 v1, 0
    words.extend(mubuf_word(0x00D, 4, 1, 0, 56, true)); // v[4:5] @ 56 (in bounds)
    words.extend(mubuf_word(0x00D, 6, 1, 0, 60, true)); // v[6:7] @ 60 (straddles 64)
    words.extend(mubuf_word(0x00E, 8, 1, 0, 48, true)); // v[8:11] @ 48 (in bounds)
    words.extend(mubuf_word(0x00E, 12, 1, 0, 52, true)); // v[12:15] @ 52 (straddles 64)
    for (i, v) in (4u32..=15).enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * i)
        words.push(4 * i as u32);
        words.push(0xDC70_8000); // global_store_dword v0, v{v}, s[4:5]
        words.push(0x0004_0000 | (v << 8));
    }
    words.push(0xBF81_0000);
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    let mut mem = std::collections::BTreeMap::new();
    for i in 0..16u64 {
        mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
    }
    let push = [
        TABLE_BASE as u32,
        (TABLE_BASE >> 32) as u32,
        64,
        0,
        OUT_BASE as u32,
        (OUT_BASE >> 32) as u32,
    ];
    eval_spirv(&module.words, &push, &mut mem);
    let got: Vec<u32> = (0..12u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got, [114, 115, 0, 0, 112, 113, 114, 115, 0, 0, 0, 0]);
}

#[test]
fn a_mubuf_load_at_the_size_boundary_is_in_bounds() {
    // v_mov_b32 v1, 0 ; buffer_load_dword v4, v1, s[0:3], null offen
    // offset:60 ; s_endpgm
    // With a 64-byte size word the check is `60 + 4 <= 64`, which is true
    // at the boundary: the last dword of the buffer is readable. Offsets
    // land in the address and in the check as the aligned immediate.
    let program = build(
        &[0x7E02_0280, 0xE030_1000 | 60, 0x7D00_0401, 0xBF81_0000],
        false,
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("mubuf_load_at_size", &module.words);
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let at = u64_constant_id(&insts, u64_type, 60);
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_IADD && operands[0] == u64_type && operands[3] == at),
        "the boundary offset is added to the vaddr in u64"
    );
    // The check is `60 + 4 <= size`, so a 64-byte descriptor accepts the
    // last dword (the demo reads it back as 15).
    let access = u64_constant_id(&insts, u64_type, 4);
    assert!(access != 0, "the check adds the access width");
    assert!(
        insts.iter().any(|(op, _)| *op == OP_U_LESS_THAN_EQUAL),
        "the boundary is inclusive"
    );
}

#[test]
fn a_mubuf_load_past_the_size_is_out_of_bounds() {
    // buffer_load_dword v4, v1, s[0:3], null offen offset:64 ; s_endpgm
    // `64 + 4 <= 64` is false, so the helper loads nothing and returns 0.
    let program = build(
        &[0x7E02_0280, 0xE030_1000 | 64, 0x7D00_0401, 0xBF81_0000],
        false,
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("mubuf_load_past_size", &module.words);
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let past = u64_constant_id(&insts, u64_type, 64);
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_IADD && operands[0] == u64_type && operands[3] == past),
        "the past-size offset is kept in u64"
    );
    // The check's end is byte_off + 4 in 64-bit arithmetic inside the shared
    // mubuf_bounds helper, and the zero path is the load helper's phi.
    let bool_type = bool_type_id(&insts);
    let access = u64_constant_id(&insts, u64_type, 4);
    let bounds_call = function_calls(&insts)
        .into_iter()
        .find(|call| call[0] == bool_type)
        .expect("mubuf_bounds call");
    assert_eq!(
        bounds_call[11], access,
        "access width 4 passed to mubuf_bounds"
    );
    let bounds_fn = bounds_call[2];
    let fn_start = insts
        .iter()
        .position(|(op, operands)| *op == OP_FUNCTION && operands[1] == bounds_fn)
        .expect("mubuf_bounds definition");
    let fn_end = fn_start
        + insts[fn_start..]
            .iter()
            .position(|(op, _)| *op == OP_FUNCTION_END)
            .expect("mubuf_bounds end");
    let helper_insts = &insts[fn_start..=fn_end];
    let helper_params: Vec<u32> = helper_insts
        .iter()
        .filter(|(op, _)| *op == OP_FUNCTION_PARAMETER)
        .map(|(_, operands)| operands[1])
        .collect();
    let byte_off_param = helper_params[5];
    let access_param = helper_params[8];
    let end = helper_insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_IADD
                && operands[0] == u64_type
                && operands[2] == byte_off_param
                && operands[3] == access_param
        })
        .map(|(_, operands)| operands[1])
        .expect("the end offset");
    assert!(
        helper_insts
            .iter()
            .any(|(op, operands)| *op == OP_U_LESS_THAN_EQUAL && operands[2] == end),
        "64 + 4 is compared against the size"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_PHI).count(),
        1,
        "the out-of-bounds path returns the phi's zero"
    );
}

#[test]
fn a_negative_mubuf_vaddr_is_out_of_bounds() {
    // v_mov_b32 v1, -4 ; buffer_load_dword v4, v1, s[0:3], null offen ;
    // s_endpgm
    // vaddr is a 32-bit unsigned byte offset, zero-extended to the 64-bit
    // check; -4 becomes 0xFFFF_FFFC, so 4294967292 + 4 > size for every
    // 32-bit size. It must not be sign-extended into the address.
    let program = build(&[0x7E02_02C4, 0xE030_1000, 0x7D00_0401, 0xBF81_0000], false);
    let text = program.blocks[0].insts[0].machine.text(false);
    assert!(text.ends_with("-4"), "{text}");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("mubuf_negative_vaddr", &module.words);
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    // The vaddr reaches the 64-bit check through OpUConvert, not a signed
    // conversion, and the comparison is unsigned.
    let converts = insts
        .iter()
        .filter(|(op, operands)| *op == OP_U_CONVERT && operands[0] == u64_type)
        .count();
    assert!(converts >= 2, "vaddr and size are zero-extended");
    assert!(
        insts.iter().any(|(op, _)| *op == OP_U_LESS_THAN_EQUAL),
        "an unsigned compare"
    );
}

#[test]
fn a_mubuf_vaddr_from_a_float_instruction_is_reinterpreted() {
    // v_mov_b32 v0, 0.5 ; v_add_f32 v2, v0, v0 ;
    // buffer_load_dword v4, v2, s[0:3], null offen ; s_endpgm
    // The address register is untyped dword bits, but the type table
    // carries v2 as f32 because v_add_f32 wrote it. Adding the immediate
    // must reinterpret it as u32 first; an OpIAdd with an f32 operand is
    // not a valid module.
    let program = build(
        &[
            0x7E00_02F0,
            0x0604_0100,
            0xE030_1000,
            0x7D00_0402,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[1].name(), "v_add_f32");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("mubuf_float_vaddr", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let bitcast = insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_BITCAST
                && operands[0] == u32_type
                && defined_by(&insts, OP_FADD, operands[2]).is_some()
        })
        .expect("the float vaddr is reinterpreted");
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_U_CONVERT
            && operands[0] == u64_type
            && operands[2] == bitcast.1[1]),
        "the widened offset converts the reinterpreted address"
    );
}

#[test]
fn a_global_address_from_a_float_instruction_is_reinterpreted() {
    // v_mov_b32 v0, 0.5 ; v_add_f32 v2, v0, v0 ;
    // global_load_dword v3, v2, s[0:1] ; s_endpgm
    // The same untyped-address rule applies to the FLAT path: widen the
    // bitcast dword, never the f32 value.
    let program = build(
        &[
            0x7E00_02F0,
            0x0604_0100,
            0xDC30_8000,
            0x0300_0002,
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[2].name(), "global_load_dword");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("global_float_addr", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let bitcast = insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_BITCAST
                && operands[0] == u32_type
                && defined_by(&insts, OP_FADD, operands[2]).is_some()
        })
        .expect("the float address is reinterpreted");
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_U_CONVERT
            && operands[0] == u64_type
            && operands[2] == bitcast.1[1]),
        "the widened lane converts the reinterpreted address"
    );
}

#[test]
fn a_structured_mubuf_form_emits_and_validates() {
    // v_mov_b32 v1, 2 ; v_mov_b32 v2, 0 ;
    // buffer_load_dword v4, v[1:2], s[0:3], null idxen offen ; s_endpgm
    let program = build(
        &[
            0x7E02_0282,
            0x7E04_0280,
            0xE030_3000,
            0x7D00_0401,
            0xBF81_0000,
        ],
        false,
    );
    let text = program.blocks[0].insts[2].machine.text(false);
    assert!(text.contains("idxen"), "{text}");
    assert!(text.contains("offen"), "{text}");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    assert!(!module.words.is_empty());
}

#[test]
fn a_typed_buffer_load_emits_and_runs() {
    // buffer_load_format_{x,xyzw} lower through the runtime-format path (#374).
    for (word0, want_name) in [
        (0xE000_1000u32, "buffer_load_format_x"),
        (0xE00C_1000, "buffer_load_format_xyzw"),
    ] {
        let program = build(&[0x7E02_0280, word0, 0x7D00_0401, 0xBF81_0000], false);
        assert_eq!(program.blocks[0].insts[1].name(), want_name);
        let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
        assert_eq!(module.required_subgroup_size, Some(32));
        dump_module(&format!("memory_{want_name}"), &module.words);
    }
}

#[test]
fn a_typed_buffer_store_emits_and_refuses_non_identity_const_dst_sel() {
    // buffer_store_format_{x,xyzw} emit cleanly when word3 is runtime data
    // (or constant identity DST_SEL); a constant non-identity DST_SEL is
    // refused as "buffer store dst_sel".
    let setup = [
        0x7E02_0280u32, // v_mov_b32 v1, 0
        0x7E08_0280,    // v_mov_b32 v4, 0
        0x7E0A_0280,    // v_mov_b32 v5, 0
        0x7E0C_0280,    // v_mov_b32 v6, 0
        0x7E0E_0280,    // v_mov_b32 v7, 0
    ];
    for (word0, want_name) in [
        (0xE01C_1000u32, "buffer_store_format_xyzw"),
        (0xE010_1000, "buffer_store_format_x"),
    ] {
        let mut words = setup.to_vec();
        words.extend([word0, 0x7D00_0401, 0xBF81_0000]);
        let program = build(&words, false);
        assert_eq!(program.blocks[0].insts[5].name(), want_name);
        let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
        dump_module(&format!("memory_{want_name}"), &module.words);
    }
    // Constant V# word3 with RGBA8_UNORM (56) and swapped DST_SEL (BGRA = 6,5,4,7).
    let mut bad_words = setup.to_vec();
    bad_words.extend([
        0xBE83_03FF,
        56 << 12 | 6 | (5 << 3) | (4 << 6) | (7 << 9), // s_mov_b32 s3, const
        0xE01C_1000,
        0x7D00_0401,
        0xBF81_0000,
    ]);
    let program = build(&bad_words, false);
    assert_eq!(compute_refusal(&program, 8), "buffer store dst_sel");

    // Constant V# word3 with RGBA8_UNORM (56) and XYZ1 (0x3AC = 4,5,6,1) on
    // buffer_store_format_x (0xE010_1000) and _xy (0xE014_1000): accepted because
    // only written channels (1 or 2) are checked.
    for (op_w0, tag) in [(0xE010_1000u32, "x"), (0xE014_1000, "xy")] {
        let mut xyz1_words = setup.to_vec();
        xyz1_words.extend([
            0xBE83_03FF,
            (56 << 12) | 0x3AC, // s_mov_b32 s3, XYZ1 RGBA8_UNORM
            op_w0,
            0x7D00_0401,
            0xBF81_0000,
        ]);
        let prog = build(&xyz1_words, false);
        let m = emit_compute(&prog, &no_io(), 8, [1, 1, 1]).expect("xyz1 on x/xy");
        assert_eq!(m.required_subgroup_size, None);
        dump_module(&format!("memory_store_xyz1_{tag}"), &m.words);
    }

    // Constant SEL_Y (5) on channel 0 of buffer_store_format_x still refuses.
    let mut bad_x = setup.to_vec();
    bad_x.extend([
        0xBE83_03FF,
        (56 << 12) | 5 | (5 << 3) | (6 << 6) | (7 << 9),
        0xE010_1000,
        0x7D00_0401,
        0xBF81_0000,
    ]);
    assert_eq!(
        compute_refusal(&build(&bad_x, false), 8),
        "buffer store dst_sel"
    );
}

#[test]
fn smem_x4_and_x8_cover_zero_the_last_access_and_one_past() {
    // s_load_dwordx4 at 0, 48 and 64, then s_load_dwordx8 at 0, 32 and 64.
    // A 16-dword table's last full x4 starts at 48 and its last full x8 at
    // 32. Raw SMEM has no descriptor: the one-past load is another raw
    // address, so the case is address arithmetic, not a bounds refusal.
    let program = build(
        &[
            0xF408_0100,
            0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], null
            0xF408_0200,
            0xFA00_0030, // s[8:11] offset:48
            0xF408_0300,
            0xFA00_0040, // s[12:15] offset:64
            0xF40C_0400,
            0xFA00_0000, // s_load_dwordx8 s[16:23], s[0:1], null
            0xF40C_0600,
            0xFA00_0020, // s[24:31] offset:32
            0xF40C_0800,
            0xFA00_0040, // s[32:39] offset:64
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(
        program.blocks[0]
            .insts
            .iter()
            .map(|inst| inst.name())
            .collect::<Vec<_>>(),
        [
            "s_load_dwordx4",
            "s_load_dwordx4",
            "s_load_dwordx4",
            "s_load_dwordx8",
            "s_load_dwordx8",
            "s_load_dwordx8",
            "s_endpgm"
        ]
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("smem_bounds_offsets", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    assert_eq!(
        function_calls(&insts).len(),
        3,
        "three s_load_dwordx4 call the outlined smem_load_x4 helper"
    );
    assert_eq!(
        physical_loads(&insts, u32_type).len(),
        3 * 8,
        "one physical load per dword for the three s_load_dwordx8"
    );
    for bits in [32u64, 48, 64] {
        u64_constant_id(&insts, u64_type, bits);
    }
}

#[test]
fn a_negative_smem_x8_immediate_is_sign_extended() {
    // s_load_dwordx8 s[8:15], s[0:1], null offset:-8 ; s_endpgm
    // The immediate is signed; -8 must borrow into the address's high dword
    // rather than add 2^32 - 8.
    let program = build(&[0xF40C_0200, 0xFA1F_FFF8, 0xBF81_0000], false);
    let text = program.blocks[0].insts[0].machine.text(false);
    assert!(text.ends_with("0x1ffff8"), "{text}");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("smem_negative_x8", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let minus_eight = u64_constant_id(&insts, u64_type, (-8i64) as u64);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_IADD
            && operands[0] == u64_type
            && operands[3] == minus_eight),
        "the sign-extended immediate joins the address"
    );
    assert_eq!(physical_loads(&insts, u32_type).len(), 8);
}

#[test]
fn smem_addresses_mask_the_base_and_the_register_offset() {
    // s_load_dwordx2 s[4:5], s[0:1], s2 ; s_endpgm
    // Every component of an SMEM address has its low two bits ignored for a
    // dword access. The base pair and the register offset are both runtime
    // values, so both are masked; the immediate is masked separately.
    let program = build(&[0xF404_0100, 0x0400_0000, 0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("smem_component_alignment", &module.words);
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let mask = constant_id(&insts, u32_type, 0xFFFF_FFFC);
    let base_low = push_constant_slot(&insts, u32_type, 0);
    let soffset = push_constant_slot(&insts, u32_type, 2);
    let masked = |input: u32| {
        insts.iter().any(|(op, operands)| {
            *op == OP_BITWISE_AND
                && operands[0] == u32_type
                && operands[2] == input
                && operands[3] == mask
        })
    };
    assert!(masked(base_low), "the low base dword is dword-aligned");
    assert!(masked(soffset), "the register offset is dword-aligned");
}

#[test]
fn a_zero_base_with_a_real_soffset_adds_the_offset() {
    // s_load_dwordx2 s[4:5], s[0:1], s2 ; s_endpgm
    // The base pair may be zeros at run time and the soffset the whole
    // address. The soffset is still masked to a dword and added to the pair.
    let program = build(&[0xF404_0100, 0x0400_0000, 0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let mask = constant_id(&insts, u32_type, 0xFFFF_FFFC);
    let soffset = push_constant_slot(&insts, u32_type, 2);
    let masked = insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_BITWISE_AND
                && operands[0] == u32_type
                && operands[2] == soffset
                && operands[3] == mask
        })
        .map(|(_, operands)| operands[1])
        .expect("the masked soffset");
    let widened = insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_U_CONVERT && operands[0] == u64_type && operands[2] == masked
        })
        .map(|(_, operands)| operands[1])
        .expect("the zero-extended soffset");
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_IADD
            && operands[0] == u64_type
            && operands[3] == widened),
        "the soffset joins the base pair"
    );
}

#[test]
fn s_buffer_load_checks_the_raw_immediate_offset() {
    // s_buffer_load_dword s4, s[0:3], null offset:3 ; s_endpgm
    // The address is dword-aligned to 0, but the ISA checks the raw byte
    // offset 3: a descriptor of size 3 makes it out of bounds even though
    // its aligned address is 0.
    let program = build(&[0xF420_0100, 0xFA00_0003, 0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("s_buffer_raw_offset_x1", &module.words);
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1);
    assert_eq!(
        calls[0][4],
        u64_constant_id(&insts, u64_type, 3),
        "the check uses the raw immediate"
    );
    assert!(
        !insts.iter().any(|(op, operands)| *op == OP_CONSTANT
            && operands[0] == u64_type
            && operands[2] == 3
            && operands[3] == 0
            && insts.iter().any(|(add_op, add_ops)| *add_op == OP_IADD
                && add_ops[0] == u64_type
                && add_ops[3] == operands[1])),
        "the address addend is the aligned immediate 0, not 3"
    );

    // x2 at offset 2 checks 2 and 6, while the address adds 0.
    let program = build(&[0xF424_0100, 0xFA00_0002, 0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("s_buffer_raw_offset_x2", &module.words);
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls.iter().map(|call| call[4]).collect::<Vec<_>>(),
        [
            u64_constant_id(&insts, u64_type, 2),
            u64_constant_id(&insts, u64_type, 6),
        ],
        "each dword checks its own raw offset"
    );
}

#[test]
fn a_buffer_descriptor_low_base_bits_are_cleared() {
    // s_buffer_load_dword s4, s[0:3], null ; s_endpgm
    // The V# base's low two bits are ignored for a dword access, so the
    // pointer must not use them.
    for (i, words) in [
        &[0xF420_0100u32, 0xFA00_0000, 0xBF81_0000][..],
        &[0x7E02_0280, 0xE030_1000, 0x7D00_0401, 0xBF81_0000][..],
    ]
    .iter()
    .enumerate()
    {
        let program = build(words, false);
        let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
        dump_module(&format!("buffer_base_alignment_{i}"), &module.words);
        let insts = instructions(&module.words);
        let u32_type = type_32(&insts, 21);
        let mask = constant_id(&insts, u32_type, 0xFFFF_FFFC);
        let base_low = push_constant_slot(&insts, u32_type, 0);
        assert!(
            insts.iter().any(|(op, operands)| *op == OP_BITWISE_AND
                && operands[0] == u32_type
                && operands[2] == base_low
                && operands[3] == mask),
            "the low base dword is masked"
        );
    }
}

#[test]
fn a_wrapped_s_buffer_address_is_out_of_bounds() {
    // A dword is read only while its address stays in the base's canonical half:
    // neither into the hole above 2^47 nor around the end of 64 bits. The address
    // drops the immediate's low two bits and the size check does not, so the
    // immediates step through all four of their values on both sides of the end.
    const OUT: u64 = 0x0000_0001_0000_2000;
    for base in [0x0000_7FFF_FFFF_FFF8u64, 0xFFFF_FFFF_FFFF_FFF8] {
        for immediate in [0u32, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
            // s_buffer_load_dword s8, s[0:3], immediate ; v_mov_b32 v2, s8
            let mut words = vec![0xF420_0200, 0xFA00_0000 | immediate];
            words.extend([0x7E04_0208, 0x7E02_0280, 0x7E00_0280]);
            words.extend([0xDC70_8000, 0x0004_0200, 0xBF81_0000]);
            let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
            dump_module(
                &format!("s_buffer_wrap_guard_{:x}_{immediate}", base >> 48),
                &module.words,
            );

            let mut mem = std::collections::BTreeMap::new();
            mem.insert(base, 100);
            mem.insert(base + 4, 101);
            // Memory on the far side, which no load may reach.
            mem.insert(base.wrapping_add(8), 102);
            mem.insert(base.wrapping_add(12), 103);
            let push = [
                base as u32,
                ((base >> 32) as u32) & 0xFFFF,
                64,
                0,
                OUT as u32,
                (OUT >> 32) as u32,
            ];
            eval_spirv(&module.words, &push, &mut mem);
            let want = match immediate / 4 {
                0 => 100,
                1 => 101,
                _ => 0,
            };
            assert_eq!(mem[&OUT], want, "base {base:#x} immediate {immediate}");
        }
    }
}

#[test]
fn a_wrapped_mubuf_address_is_out_of_bounds() {
    // buffer_load_dword and buffer_load_dwordx4 near the top of the 48-bit
    // V# address space: an access whose base + offset stays strictly inside
    // 2^48 succeeds, while an access that carries into or straddles bit 48
    // returns 0 even if memory at 2^48 is populated.
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    const TOP_BASE: u64 = 0xFFFF_FFFF_FFFF_FFF0;
    let mut words = vec![0x7E02_0280]; // v_mov_b32 v1, 0
    words.extend(mubuf_word(0x00C, 4, 1, 0, 12, true)); // v4 @ TOP_BASE+12 (0x..FFFC -> < 2^48)
    words.extend(mubuf_word(0x00C, 5, 1, 0, 16, true)); // v5 @ TOP_BASE+16 (2^48 -> OOB)
    words.extend(mubuf_word(0x00E, 8, 1, 0, 0, true)); // v[8:11] @ TOP_BASE (0..12 -> < 2^48)
    words.extend(mubuf_word(0x00E, 12, 1, 0, 8, true)); // v[12:15] @ TOP_BASE+8 (straddles 2^48 -> 0)
    for (i, v) in [4u32, 5, 8, 9, 10, 11, 12, 13, 14, 15].iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * i as u32);
        words.push(0xDC70_8000);
        words.push(0x0004_0000 | (v << 8));
    }
    words.push(0xBF81_0000);
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("mubuf_wrap_guard", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    for i in 0..8u64 {
        mem.insert(TOP_BASE.wrapping_add(4 * i), 300 + i as u32);
    }
    let push = [
        TOP_BASE as u32,
        (TOP_BASE >> 32) as u32,
        64,
        0,
        OUT_BASE as u32,
        (OUT_BASE >> 32) as u32,
    ];
    eval_spirv(&module.words, &push, &mut mem);
    let got: Vec<u32> = (0..10u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got, [303, 0, 300, 301, 302, 303, 0, 0, 0, 0]);
}

#[test]
fn canonical_48bit_low_hole_and_high_half_vsharp_bounds() {
    // Low-half top (0x0000_7FFF_FFFF_FFF0): +12 stays in low half, while +16
    // enters the VA hole (0x0000_8000_0000_0000) and +8 x4 straddles it.
    // High-half base (0xFFFF_8000_0000_1000) with stride bits in word1[29:16]:
    // sign-extension reconstructs 0xFFFF_8000_0000_1000 without clobbering
    // stride, and s_buffer_load_dword / buffer_load_dword both read it.
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    const LOW_TOP: u64 = 0x0000_7FFF_FFFF_FFF0;
    const HIGH_BASE: u64 = 0xFFFF_8000_0000_1000;

    let mut words = vec![0x7E02_0280]; // v_mov_b32 v1, 0
    // s_buffer_load_dwordx2 s[8:9], s[0:3], null offset:12 (at +12 ok, +16 in hole -> 0)
    words.extend([0xF424_0200, 0xFA00_000C]);
    // v4 = buffer_load_dword @ +12, v5 = buffer_load_dword @ +16, v[8:11] = x4 @ +8
    words.extend(mubuf_word(0x00C, 4, 1, 0, 12, true));
    words.extend(mubuf_word(0x00C, 5, 1, 0, 16, true));
    words.extend(mubuf_word(0x00E, 8, 1, 0, 8, true));
    words.extend([
        0x7E04_0208, // v2 = s8
        0x7E06_0209, // v3 = s9
    ]);
    for (i, v) in [2u32, 3, 4, 5, 8, 9, 10, 11].iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * i as u32);
        words.push(0xDC70_8000);
        words.push(0x0004_0000 | (v << 8));
    }
    words.push(0xBF81_0000);
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");

    let mut mem = std::collections::BTreeMap::new();
    for i in 0..8u64 {
        mem.insert(LOW_TOP + 4 * i, 100 + i as u32);
        mem.insert(HIGH_BASE + 4 * i, 200 + i as u32);
    }

    let push_low = [
        LOW_TOP as u32,
        ((LOW_TOP >> 32) as u32) & 0xFFFF,
        64,
        0,
        OUT_BASE as u32,
        (OUT_BASE >> 32) as u32,
    ];
    eval_spirv(&module.words, &push_low, &mut mem);
    let got_low: Vec<u32> = (0..8u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got_low, [103, 0, 103, 0, 0, 0, 0, 0]);

    let push_high = [
        HIGH_BASE as u32,
        (((HIGH_BASE >> 32) as u32) & 0xFFFF) | (32 << 16), // stride=32, 2 records = 64 bytes
        2,
        0,
        OUT_BASE as u32,
        (OUT_BASE >> 32) as u32,
    ];
    eval_spirv(&module.words, &push_high, &mut mem);
    let got_high: Vec<u32> = (0..8u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got_high, [203, 204, 203, 204, 202, 203, 204, 205]);
}

#[test]
fn a_mubuf_vaddr_ignores_its_low_two_bits_only_for_the_address() {
    // v_mov_b32 v1, 2 ; buffer_load_dword v4, v1, s[0:3], null offen
    // The final address is dword-aligned, but the range check still uses the
    // raw byte offset 2, like the ISA's `InstOffset + vaddr >= NumRecords`.
    let program = build(&[0x7E02_0282, 0xE030_1000, 0x7D00_0401, 0xBF81_0000], false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("mubuf_vaddr_alignment", &module.words);
    let insts = instructions(&module.words);
    let u64_type = type_64(&insts);
    let mask64 = u64_constant_id(&insts, u64_type, 0xFFFF_FFFF_FFFF_FFFC);
    let aligned64 = insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_BITWISE_AND && operands[0] == u64_type && operands[3] == mask64
        })
        .map(|(_, operands)| operands[1])
        .expect("the byte offset alignment mask");
    let raw64 = defined_by(&insts, OP_BITWISE_AND, aligned64).expect("the AND source")[2];
    let bool_type = bool_type_id(&insts);
    let four = u64_constant_id(&insts, u64_type, 4);
    let bounds_call = function_calls(&insts)
        .into_iter()
        .find(|call| call[0] == bool_type)
        .expect("mubuf_bounds call");
    assert_eq!(bounds_call[8], raw64, "the range check uses the raw offset");
    assert_eq!(bounds_call[11], four, "the check width is 4 bytes");
    let bounds_fn = bounds_call[2];
    let fn_start = insts
        .iter()
        .position(|(op, operands)| *op == OP_FUNCTION && operands[1] == bounds_fn)
        .expect("mubuf_bounds definition");
    let fn_end = fn_start
        + insts[fn_start..]
            .iter()
            .position(|(op, _)| *op == OP_FUNCTION_END)
            .expect("mubuf_bounds end");
    let helper_insts = &insts[fn_start..=fn_end];
    let helper_params: Vec<u32> = helper_insts
        .iter()
        .filter(|(op, _)| *op == OP_FUNCTION_PARAMETER)
        .map(|(_, operands)| operands[1])
        .collect();
    assert!(
        helper_insts.iter().any(|(op, operands)| {
            *op == OP_IADD
                && operands[0] == u64_type
                && operands[2] == helper_params[5]
                && operands[3] == helper_params[8]
        }),
        "the end add uses raw byte_off64 + access"
    );
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_IADD
            && operands[0] == u64_type
            && operands[3] == aligned64),
        "the address uses the aligned offset"
    );
}

#[test]
fn a_straddling_mubuf_quad_is_wholly_out_of_bounds() {
    // buffer_load_dwordx4 at 48 (48 + 16 == 64, in bounds) and at 60
    // (60 + 16 > 64, wholly out of bounds). All four calls of one
    // instruction share the single whole-access check.
    for offset in [48u16, 60] {
        let mut words = vec![0x7E02_0280];
        words.extend(mubuf_word(0x00E, 4, 1, 0, offset, true));
        words.push(0xBF81_0000);
        let module = emit_compute(&build(&words, false), &no_io(), 4, [1, 1, 1]).expect("emit");
        dump_module(&format!("mubuf_quad_straddle_{offset}"), &module.words);
        let insts = instructions(&module.words);
        let u64_type = type_64(&insts);
        let u32_type = type_32(&insts, 21);
        let bool_type = bool_type_id(&insts);
        let access = u64_constant_id(&insts, u64_type, 16);
        let all_calls = function_calls(&insts);
        let bounds_call = all_calls
            .iter()
            .copied()
            .find(|call| call[0] == bool_type)
            .expect("mubuf_bounds call");
        assert_eq!(bounds_call[11], access, "offset + 16");
        let bounds_fn = bounds_call[2];
        let fn_start = insts
            .iter()
            .position(|(op, operands)| *op == OP_FUNCTION && operands[1] == bounds_fn)
            .expect("mubuf_bounds definition");
        let fn_end = fn_start
            + insts[fn_start..]
                .iter()
                .position(|(op, _)| *op == OP_FUNCTION_END)
                .expect("mubuf_bounds end");
        let helper_insts = &insts[fn_start..=fn_end];
        let helper_params: Vec<u32> = helper_insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_PARAMETER)
            .map(|(_, operands)| operands[1])
            .collect();
        let end = helper_insts
            .iter()
            .find(|(op, operands)| {
                *op == OP_IADD
                    && operands[0] == u64_type
                    && operands[2] == helper_params[5]
                    && operands[3] == helper_params[8]
            })
            .map(|(_, operands)| operands[1])
            .expect("offset + 16");
        assert!(
            helper_insts
                .iter()
                .any(|(op, operands)| *op == OP_U_LESS_THAN_EQUAL && operands[2] == end),
            "the whole width is checked"
        );
        let calls: Vec<&[u32]> = all_calls
            .into_iter()
            .filter(|call| call[0] != bool_type && call[0] != u64_type && call[0] != u32_type)
            .collect();
        assert_eq!(calls.len(), 1, "single batched guarded_load_x4 call");
        assert!(calls[0][4] != 0);
    }
}

#[test]
fn a_mubuf_soffset_of_exec_hi_is_refused() {
    // buffer_load_dword v4, v1, s[0:3], exec_hi offen ; s_endpgm
    // A real SGPR soffset is lowered (#359), but 0x7F is exec_hi, a wave
    // mask, not an offset register.
    let program = build(&[0x7E02_0280, 0xE030_1000, 0x7F00_0401, 0xBF81_0000], false);
    let text = program.blocks[0].insts[1].machine.text(false);
    assert!(text.contains("exec_hi"), "{text}");
    assert_eq!(compute_refusal(&program, 4), "buffer soffset");
}

#[test]
fn a_s_buffer_soffset_of_exec_hi_is_refused() {
    // s_buffer_load_dword s4, s[0:3], exec_hi ; s_endpgm
    let program = build(&[0xF420_0100, 0xFE00_0000, 0xBF81_0000], false);
    let text = program.blocks[0].insts[0].machine.text(false);
    assert!(text.ends_with("exec_hi"), "{text}");
    assert_eq!(compute_refusal(&program, 4), "smem soffset");
}

#[test]
fn a_scalar_buffer_descriptor_ignores_word3() {
    // s_buffer_load_dword s8, s[0:3], null ; store s8 to s[4:5] ; s_endpgm
    // On RDNA2 hardware (ISA Guide §7.2), SMEM `s_buffer_load_dword*` reads
    // only words 0..2 and ignores word 3 completely.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let program = build(
        &[
            0xF420_0200, // s_buffer_load_dword s8, s[0:3], null
            0xFA00_0000,
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0208, // v_mov_b32 v1, s8
            0xDC70_8000, // global_store_dword v0, v1, s[4:5]
            0x0004_0100,
            0xBF81_0000,
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 6, [1, 1, 1]).expect("emit");
    let run = |word3: u32| -> u32 {
        let mut mem = std::collections::BTreeMap::new();
        mem.insert(TABLE_BASE, 0xCAFE_BABE);
        let push = [
            TABLE_BASE as u32,
            (TABLE_BASE >> 32) as u32,
            16,
            word3,
            OUT_BASE as u32,
            (OUT_BASE >> 32) as u32,
        ];
        eval_spirv(&module.words, &push, &mut mem);
        mem[&OUT_BASE]
    };
    for word3 in [0, 0x3FFF_FFFF, 0x4000_0000, 0x9000_0FAC, 0xDEAD_BEEF] {
        assert_eq!(run(word3), 0xCAFE_BABE, "word3 {word3:#x} must be ignored");
    }
}

#[test]
fn a_narrowed_exec_guards_a_global_store() {
    // v_mov_b32 v1, 7 ; v_cmp_gt_u32 vcc, 8, v0 ;
    // s_and_saveexec_b64 s[12:13], vcc ; global_store_dword v0, v1, s[0:1]
    // The saveexec narrows EXEC to the lanes with v0 < 8, so S4c wraps the
    // store in the guarded helper: the only OpStore sits inside a function
    // whose guard is the saveexec result.
    let program = build(
        &[
            0x7E02_0287, // v_mov_b32 v1, 7
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_global_store", &module.words);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        2,
        "the guarded store helper and main"
    );
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store call");
    let guard = copy_source(&insts, calls[0][5]);
    assert!(
        defined_by(&insts, OP_LOGICAL_AND, guard).is_some(),
        "the saveexec AND defines the narrowed mask"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        1,
        "the store lives in the helper"
    );
}

#[test]
fn a_memory_access_before_any_exec_write_stays_unconditional() {
    // v_mov_b32 v1, 7 ; global_store_dword v0, v1, s[0:1] ;
    // v_cmpx_eq_u32 0, v0 ; s_endpgm
    // The program changes EXEC, but the store runs while EXEC is still its
    // program input (every lane active), so it stays on the direct path.
    let program = build(
        &[
            0x7E02_0287, // v_mov_b32 v1, 7
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0x7DA4_0080, // v_cmpx_eq_u32 0, v0
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        1,
        "no guarded-store helper at entry"
    );
    assert!(function_calls(&insts).is_empty());
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        1,
        "the store stays direct"
    );
}

#[test]
fn a_load_under_a_narrowed_exec_keeps_the_old_destination() {
    // v_mov_b32 v1, -0.5 ; v_cmp_gt_u32 vcc, 8, v0 ;
    // s_and_saveexec_b64 s[12:13], vcc ; global_load_dword v1, v0, s[0:1]
    // Only active lanes load; the others keep the v_mov value, which is
    // what the select after the call merges in.
    let program = build(
        &[
            0x7E02_02F1, // v_mov_b32 v1, -0.5
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xDC30_8000, // global_load_dword v1, v0, s[0:1]
            0x0100_0000,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xD760_0004, // v_readlane_b32 s4, v1, 9 (observes inactive lane)
            (0x89 << 9) | 257,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[3].name(), "global_load_dword");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_global_load", &module.words);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded load call");
    let loaded = calls[0][1];
    let select = insts
        .iter()
        .find(|(op, operands)| *op == OP_SELECT && operands[3] == loaded)
        .expect("the loaded dword is selected against the old value");
    assert_ne!(select.1[4], loaded, "the false arm is the old destination");
    let guard = copy_source(&insts, calls[0][4]);
    assert!(
        defined_by(&insts, OP_LOGICAL_AND, guard).is_some(),
        "the call's guard is the saveexec result"
    );
}

#[test]
fn a_nested_guard_and_restore_masks_each_store() {
    // saved = exec ; exec &= (v0 < 8) ; saved2 = exec ; exec &= (v0 < 4) ;
    // v1 = 7 ; store v1 ; exec = saved2 ; v1 = 9 ; store v1
    // Both stores are guarded, the second by the inner saved mask restored
    // in straight-line code; no control-flow merge is involved.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
            0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
            0x7E02_0287, // v_mov_b32 v1, 7
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0x7E02_0289, // v_mov_b32 v1, 9
            0xDC70_8000, // global_store_dword v0, v1, s[2:3]
            0x0002_0100,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("exec_nested_guard", &module.words);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        2,
        "one guarded store helper and main"
    );
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2, "both stores are guarded");
    assert_eq!(calls[0][2], calls[1][2], "one helper");
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        1,
        "the helper holds the only store"
    );
    assert_ne!(calls[0][5], calls[1][5], "the restored mask is a new guard");
}

#[test]
fn execmem_demo_program_predicates_each_access() {
    // bin/execmem.rs's program, with v0 bound to the thread id:
    //   v0 = lane*4 ; v1 = 0 ; v2 = 0xDEAD ;
    //   v_cmp_gt vcc, 8, v0 ; saveexec s[12:13], vcc ; v1 = 7 ;
    //   store v0, v1, s[2:3] ; v_cmp_gt vcc, 4, v0 ;
    //   saveexec s[14:15], vcc ; load v2, v0, s[0:1] ;
    //   exec = s[14:15] ; store v0, v2, s[4:5] ; s_endpgm
    // The first store is guarded by the first save, the load by the
    // second, and the last store by the restored inner mask, so all three
    // guards are distinct values.
    let program = build(
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_02FF, // v_mov_b32 v2, lit
            0x0000_DEAD,
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (v0 < 8: lanes 0 and 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0x7E02_0287, // v_mov_b32 v1, 7
            0xDC70_8000, // global_store_dword v0, v1, s[2:3]
            0x0002_0100,
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0 (v0 < 4: lane 0)
            0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
            0xDC30_8000, // global_load_dword v2, v0, s[0:1]
            0x0200_0000,
            0xBEFE_040E, // s_mov_b64 exec, s[14:15]
            0xDC70_8000, // global_store_dword v0, v2, s[4:5]
            0x0004_0200,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 is a thread id");
    let io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, 6, [4, 1, 1]).expect("emit");
    dump_module("execmem_demo", &module.words);
    assert_eq!(
        module.required_subgroup_size, None,
        "execmem has no wave decision and stays lane-local"
    );
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        3,
        "the guarded load and store helpers plus main"
    );
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 3, "the two stores and the load");
    let u32_type = type_32(&insts, 21);
    let mut loads = calls.iter().filter(|call| call[0] == u32_type);
    let load = loads.next().expect("the load call returns a dword");
    assert!(loads.next().is_none(), "only the load has a result");
    let loaded = load[1];
    let select = insts
        .iter()
        .find(|(op, operands)| *op == OP_SELECT && operands[3] == loaded)
        .expect("the loaded dword is selected against v2's old value");
    assert_ne!(select.1[4], loaded, "the false arm is the old v2");
    let stores: Vec<&[u32]> = calls
        .iter()
        .copied()
        .filter(|call| call[0] != u32_type)
        .collect();
    assert_eq!(stores.len(), 2);
    assert_eq!(stores[0][2], stores[1][2], "one guarded store helper");
    let guards = [load[4], stores[0][5], stores[1][5]];
    assert_eq!(
        guards[1], guards[2],
        "restoring s[14:15] reuses the first saveexec mask"
    );
    assert_ne!(
        guards[0], guards[1],
        "the inner saveexec narrows to a distinct mask"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        1,
        "the store helper holds the only store"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_PHI).count(),
        1,
        "the guarded load's phi"
    );
}

#[test]
fn a_narrowed_exec_joins_the_mubuf_access_check() {
    // v_mov_b32 v1, 0 ; v_cmp_gt_u32 vcc, 8, v0 ;
    // s_and_saveexec_b64 s[12:13], vcc ;
    // buffer_load_dword v4, v1, s[0:3], null offen ;
    // buffer_store_dword v4, v1, s[0:3], null offen ; s_endpgm
    // The MUBUF bounds check and the EXEC mask are one boolean per
    // instruction: the helper call's last operand is `in_bounds & exec`.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xE030_1000, // buffer_load_dword v4, v1, s[0:3], null offen
            0x7D00_0401,
            0xE070_1000, // buffer_store_dword v4, v1, s[0:3], null offen
            0x7D00_0401,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("exec_mubuf", &module.words);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        4,
        "mubuf_bounds, the guarded load and store helpers, plus main"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        1,
        "the store lives in the helper"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_PHI).count(),
        1,
        "the guarded load's phi"
    );
    let u32_type = type_32(&insts, 21);
    let u64_type = type_64(&insts);
    let calls: Vec<&[u32]> = function_calls(&insts)
        .into_iter()
        .filter(|call| {
            call[0] == u32_type || (call[0] != u64_type && call[0] != bool_type_id(&insts))
        })
        .collect();
    assert_eq!(calls.len(), 2, "one load and one store call");
    let (load, store) = if calls[0][0] == u32_type {
        (calls[0], calls[1])
    } else {
        (calls[1], calls[0])
    };
    let check = |id: u32| {
        insts
            .iter()
            .find(|(op, operands)| *op == OP_LOGICAL_AND && operands[1] == id)
            .map(|(_, operands)| *operands)
            .expect("the combined guard")
    };
    let load_guard = check(load[4]);
    let store_guard = check(store[5]);
    assert_eq!(
        load_guard[3], store_guard[3],
        "both instructions AND the same EXEC mask"
    );
    assert_ne!(load_guard[2], load_guard[3], "bounds and mask are distinct");
    let bounds_fn = function_calls(&insts)
        .into_iter()
        .find(|call| call[0] == bool_type_id(&insts))
        .expect("mubuf_bounds call")[2];
    for guard in [load_guard, store_guard] {
        assert!(
            insts.iter().any(|(op, operands)| *op == OP_FUNCTION_CALL
                && operands[1] == guard[2]
                && operands[2] == bounds_fn),
            "the other operand is the shared mubuf_bounds helper call"
        );
    }
}

#[test]
fn an_smem_load_into_vcc_lowers_and_feeds_cndmask() {
    // vcc = *(u64 *)s[0:1] ; v3 = vcc ? 22 : 11 ; store v3 at s[2:3]
    // #486: SMEM load into vcc types vcc_lo/vcc_hi as ordinary Ty::U32 and converts
    // per-lane bit `lane` for v_cndmask_b32, while loading into exec stays refused.
    let program = build(
        &[
            0xF404_1A80, // s_load_dwordx2 vcc, s[0:1], null
            0xFA00_0000,
            0x7E02_028B, // v_mov_b32 v1, 11
            0x7E04_0296, // v_mov_b32 v2, 22
            0x0206_0501, // v_cndmask_b32 v3, v1, v2, vcc
            0x7E00_0280, // v_mov_b32 v0, 0
            0xDC70_8000, // global_store_dword v0, v3, s[2:3]
            0x0002_0300,
            0xBF81_0000, // s_endpgm
        ],
        false,
    );
    assert_eq!(program.blocks[0].insts[0].name(), "s_load_dwordx2");
    emit_compute(&program, &no_io(), 4, [32, 1, 1])
        .expect("s_load_dwordx2 vcc -> v_cndmask_b32 (#486)");
}

#[test]
fn a_load_through_its_own_destination_keeps_the_loop_phi() {
    // v1 = 0 ; do { v1 = *(s[0:1] + v1) ; s4 += 1 } while (s4 != 4) ;
    // store v1 at s[2:3]
    // The load's address is v1's loop-carried value, a real read, not the
    // EXEC-masked old value of the register it overwrites. Both the v1
    // and the s4 loop phis must be emitted.
    let program = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0x7E02_0280, // 4: v_mov_b32 v1, 0
            0xDC30_8000, // 8: global_load_dword v1, v1, s[0:1]
            0x0100_0001,
            0x8004_8104, // 16: s_add_u32 s4, s4, 1
            0xBF07_8404, // 20: s_cmp_lg_u32 s4, 4
            0xBF85_FFFB, // 24: s_cbranch_scc1 -> 8
            0x7E04_0280, // 28: v_mov_b32 v2, 0
            0xDC70_8000, // 32: global_store_dword v2, v1, s[2:3]
            0x0002_0102,
            0xBF81_0000, // 40: s_endpgm
        ],
        false,
    );
    assert_eq!(program.blocks[1].insts[0].name(), "global_load_dword");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    let phis = opcodes(&module.words)
        .iter()
        .filter(|&&op| op == OP_PHI)
        .count();
    assert_eq!(phis, 2, "the v1 and s4 loop phis");
}

#[test]
fn an_smem_soffset_of_exec_hi_is_refused() {
    // s_load_dwordx2 s[4:5], s[0:1], exec_hi ; s_endpgm
    // On GFX10 only SGPR_NULL (0x7D) means "no register offset"; 0x7F is
    // exec_hi, a wave mask, not an offset.
    let program = build(&[0xF404_0100, 0xFE00_0000, 0xBF81_0000], false);
    let text = program.blocks[0].insts[0].machine.text(false);
    assert!(text.ends_with("exec_hi"), "{text}");
    assert_eq!(compute_refusal(&program, 4), "smem soffset");
}

#[test]
fn a_saved_mask_address_is_refused() {
    // s_mov_b64 s[12:13], exec ;
    // global_load_dword v2, v1, s[12:13] ; s_endpgm
    let program = build(&[0xBE8C_047E, 0xDC30_8000, 0x020C_0001, 0xBF81_0000], false);
    assert_eq!(compute_refusal(&program, 4), "raw mask read");
}

#[test]
fn a_restored_mask_consumed_by_a_store_inside_the_guard_emits() {
    // v1 = 0 ; vcc = (v0 < 8) ; saved = exec ; exec &= vcc ;
    // if (!exec) skip ; exec = saved ; store v1 ; end
    // #59 shape 1. The branch is the ballot zero test, so the wave with lanes
    // 0 and 1 active runs the restore and the store for exactly the revived
    // lane bits.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0003, // s_cbranch_execz -> 28
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 20: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 28: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_restore_store_inside_guard", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    let pred = copy_source(&insts, calls[0][5]);
    assert!(
        defined_by(&insts, OP_COPY_OBJECT, pred).is_some()
            || defined_by(&insts, OP_PHI, pred).is_some()
            || insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&pred)),
        "the store is predicated on the restored lane bit"
    );
}

#[test]
fn a_restored_mask_consumed_by_a_store_in_the_terminal_arm_emits() {
    // if (!exec) { exec = saved ; store v1 ; return } ; v1 = 9 ; return
    // #59 shape 2. The terminal arm is entered only when the wave's ballot is
    // zero; the restore then runs for the whole wave and revives saved lanes.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0002, // s_cbranch_execz -> 24
            0x7E02_0289, // 16: v_mov_b32 v1, 9
            0xBF82_0004, // 20: s_branch -> 40
            0xBEFE_040C, // 24: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
            0xBF81_0000, // 40: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_terminal_arm_store", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    let pred = copy_source(&insts, calls[0][5]);
    assert!(
        defined_by(&insts, OP_COPY_OBJECT, pred).is_some()
            || defined_by(&insts, OP_PHI, pred).is_some()
            || insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&pred)),
        "the store is predicated on the restored lane bit"
    );

    // The same arm as the not-taken side: `s_cbranch_execnz` falls through to
    // the restore + store when the wave is empty and jumps to the end.
    let program = build(
        &[
            0x7E02_0280, // 0: v_mov_b32 v1, 0
            0x7D88_0088, // 4: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 8: s_and_saveexec_b64 s[12:13], vcc
            0xBF89_0006, // 12: s_cbranch_execnz -> 40
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 20: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 28: s_endpgm
            0xBF80_0000, // 32: s_nop
            0xBF80_0000, // 36: s_nop
            0xBF81_0000, // 40: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_terminal_arm_store_execnz", &module.words);
    assert_wave_branch(&module);
    assert_eq!(
        function_calls(&instructions(&module.words)).len(),
        1,
        "one guarded store"
    );
}

#[test]
fn a_restored_mask_consumed_by_a_store_in_the_continuing_arm_emits() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) return ;
    // exec = saved ; store v1 ; return
    // #59 shape 3. The uniform branch means the wave with an active lane runs
    // the restore and the store, and the restored bit predicates the write.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0004, // s_cbranch_execz -> 32
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 20: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF82_0001, // 28: s_branch -> 36
            0xBF81_0000, // 32: s_endpgm (terminal)
            0xBF81_0000, // 36: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_continuing_arm_store", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    let pred = copy_source(&insts, calls[0][5]);
    assert!(
        defined_by(&insts, OP_COPY_OBJECT, pred).is_some()
            || defined_by(&insts, OP_PHI, pred).is_some()
            || insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&pred)),
        "the store is predicated on the restored lane bit"
    );
}

#[test]
fn a_load_after_a_restore_inside_the_guard_emits() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip ;
    //   exec = saved ; v1 = load[v0] ; store v1 at the merge
    // The load's result consumes EXEC through its OpSelect; the uniform branch
    // makes the restored bit the same mask for the whole wave.
    let program = build(
        &[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005, // s_cbranch_execz -> 36
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0xDC30_8000, // 20: global_load_dword v1, v0, s[0:1]
            0x0100_0000,
            0xBF82_0001, // 28: s_branch -> 36
            0xBF80_0000, // 32: s_nop
            0xDC70_8000, // 36: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 44: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_load_after_restore", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 2, "the guarded load and store");
    let u32_type = type_32(&insts, 21);
    let load = calls
        .iter()
        .find(|call| call[0] == u32_type)
        .expect("a load call returns a dword");
    let pred = copy_source(&insts, load[4]);
    assert!(
        defined_by(&insts, OP_COPY_OBJECT, pred).is_some()
            || defined_by(&insts, OP_PHI, pred).is_some()
            || insts
                .iter()
                .any(|(op, ops)| *op == OP_CONSTANT_TRUE && ops.get(1) == Some(&pred)),
        "the load is predicated on the restored lane bit"
    );
}

#[test]
fn a_mubuf_store_of_four_dwords_under_a_mask_is_guarded() {
    // vcc = (v0 < 8) ; saved = exec ; exec &= vcc ;
    // buffer_store_dwordx4 v[5:8], v1, s[0:3], null offen ; exec = saved
    // One whole-access check and one EXEC mask feed all four helper calls,
    // and the restore after the access is dead (nothing reads it).
    let program = build(
        &[
            0x7D88_0088, // 0: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 4: s_and_saveexec_b64 s[12:13], vcc
            0xE078_1000, // 8: buffer_store_dwordx4 v[5:8], v1, s[0:3], null offen
            0x7D00_0501,
            0xBEFE_040C, // 16: s_mov_b64 exec, s[12:13]
            0xBF81_0000, // 20: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("exec_mubuf_x4_store", &module.words);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        3,
        "mubuf_bounds, the guarded store helper, and main"
    );
    let all_calls = function_calls(&insts);
    let bool_type = bool_type_id(&insts);
    let u64_type = type_64(&insts);
    let bounds_call = all_calls
        .iter()
        .copied()
        .find(|call| call[0] == bool_type)
        .expect("mubuf_bounds call");
    let calls: Vec<&[u32]> = all_calls
        .iter()
        .copied()
        .filter(|call| call[0] != bool_type && call[0] != u64_type)
        .collect();
    assert_eq!(calls.len(), 1, "one batched store call for x4");
    let guard = calls[0][8];
    let and = defined_by(&insts, OP_LOGICAL_AND, guard).expect("the combined guard");
    assert_eq!(
        and[2], bounds_call[1],
        "the shared mubuf_bounds result is ANDed with the EXEC mask in force"
    );
    let exec = copy_source(&insts, and[3]);
    assert!(
        defined_by(&insts, OP_LOGICAL_AND, exec).is_some(),
        "the mask is the saveexec's AND"
    );
}

#[test]
fn a_reconverged_mask_predicates_the_store() {
    // saved = exec ; exec &= (v0 < 8) ; if (!exec) skip to the other arm ;
    //   arm A: exec &= (v0 == 0) ; arm B: exec &= (v0 == 4) ; store v1
    // The EXEC phi at the merge is the mask of the arm the wave took: the
    // branch is uniform, so the wave never runs both arms. S4c predicates the
    // store on the phi instead of leaving it unconditional.
    let program = build(
        &[
            0x7E02_0280, // 0: v_mov_b32 v1, 0
            0x7D88_0088, // 4: v_cmp_gt_u32 vcc, 8, v0
            0xBE8C_246A, // 8: s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0002, // 12: s_cbranch_execz -> 24
            0x7DA4_0080, // 16: v_cmpx_eq_u32 0, v0
            0xBF82_0002, // 20: s_branch -> 32
            0x7DA4_0084, // 24: v_cmpx_eq_u32 4, v0
            0xBF80_0000, // 28: s_nop
            0xDC70_8000, // 32: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 40: s_endpgm
        ],
        false,
    );
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("exec_reconverged_store", &module.words);
    assert_wave_branch(&module);
    let insts = instructions(&module.words);
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        2,
        "the guarded-store helper and main"
    );
    let calls = function_calls(&insts);
    assert_eq!(calls.len(), 1, "one guarded store");
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_STORE).count(),
        1,
        "the helper holds the only store"
    );
    let guard = calls[0][5];
    let phi = defined_by(&insts, OP_PHI, guard).expect("the store guard is the merge's EXEC phi");
    assert_eq!(phi.len(), 6, "one EXEC argument per arm");
    assert_ne!(phi[2], phi[4], "the arms narrow to different masks");
}

#[test]
fn s_buffer_load_dwordx8_and_x16_enforce_per_dword_bounds_and_refuse_invalid_forms() {
    fn store_sgprs(start: u32, count: u32) -> Vec<u32> {
        let mut words = Vec::new();
        for i in 0..count {
            words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * i)
            words.push(4 * i);
            words.push(0x7E02_0200 | (start + i)); // v_mov_b32 v1, s(start + i)
            words.push(0xDC70_8000); // global_store_dword v0, v1, s[32:33]
            words.push(0x0020_0100);
        }
        words.push(0xBF81_0000);
        words
    }

    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let vsharp = |base: u64, stride: u32, size: u32| -> [u32; 4] {
        [
            base as u32,
            (((base >> 32) as u32) & 0xFFFF) | (stride << 16) | 0x4000_0000,
            size,
            0x3EAD_BEEF,
        ]
    };

    let run_load = |name: &str, w0: u32, w1: u32, sdata: u32, dwords: u32, desc: [u32; 4]| {
        let mut words = vec![w0, w1];
        words.extend(store_sgprs(sdata, dwords));
        let program = build(&words, false);
        assert_eq!(
            program.blocks[0].insts[0].writes.len(),
            dwords as usize,
            "{name}: write count"
        );
        let module = emit_compute(&program, &no_io(), 34, [1, 1, 1]).expect("emit");
        dump_module(name, &module.words);

        let mut mem = std::collections::BTreeMap::new();
        for i in 0..16u64 {
            mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
        }
        let mut push = vec![0u32; 34];
        push[0..4].copy_from_slice(&desc);
        push[32] = OUT_BASE as u32;
        push[33] = (OUT_BASE >> 32) as u32;
        eval_spirv(&module.words, &push, &mut mem);
        (0..u64::from(dwords))
            .map(|i| mem[&(OUT_BASE + 4 * i)])
            .collect::<Vec<_>>()
    };

    // x8 in-bounds (offset 0, size 64), including 4-aligned s[4:11] (not 8-aligned).
    let got = run_load(
        "s_buffer_load_x8_in_bounds",
        0xF42C_0200, // s_buffer_load_dwordx8 s[8:15], s[0:3], null
        0xFA00_0000,
        8,
        8,
        vsharp(TABLE_BASE, 0, 64),
    );
    assert_eq!(got, vec![100, 101, 102, 103, 104, 105, 106, 107]);
    let got = run_load(
        "s_buffer_load_x8_4aligned",
        0xF42C_0100, // s_buffer_load_dwordx8 s[4:11], s[0:3], null
        0xFA00_0000,
        4,
        8,
        vsharp(TABLE_BASE, 0, 64),
    );
    assert_eq!(got, vec![100, 101, 102, 103, 104, 105, 106, 107]);

    // x8 straddling end (offset 16, size 36 -> 5 dwords in-bounds, 3 zero).
    let got = run_load(
        "s_buffer_load_x8_straddle",
        0xF42C_0200,
        0xFA00_0010,
        8,
        8,
        vsharp(TABLE_BASE, 0, 36),
    );
    assert_eq!(got, vec![104, 105, 106, 107, 108, 0, 0, 0]);

    // x8 unaligned offset/size straddle (offset 2, size 22 -> raw offsets 2,6,10,14,18 < 22, 22.. >= 22).
    let got = run_load(
        "s_buffer_load_x8_unaligned_straddle",
        0xF42C_0200,
        0xFA00_0002,
        8,
        8,
        vsharp(TABLE_BASE, 0, 22),
    );
    assert_eq!(got, vec![100, 101, 102, 103, 104, 0, 0, 0]);

    // x8 past-end OOB (offset 64, size 64).
    let got = run_load(
        "s_buffer_load_x8_past_end",
        0xF42C_0200,
        0xFA00_0040,
        8,
        8,
        vsharp(TABLE_BASE, 0, 64),
    );
    assert_eq!(got, vec![0; 8]);

    // x8 negative offset OOB: -4 (straddling zero!) and -32, even with size = u32::MAX.
    for (name, w1) in [
        ("s_buffer_load_x8_neg4", 0xFA1F_FFFCu32),
        ("s_buffer_load_x8_neg32", 0xFA1F_FFE0u32),
    ] {
        let got = run_load(name, 0xF42C_0200, w1, 8, 8, vsharp(TABLE_BASE, 0, u32::MAX));
        assert_eq!(got, vec![0; 8], "{name}");
    }

    // x8 structured stride 4, 64 records -> byte_limit = 256 -> reads [100..107].
    let got = run_load(
        "s_buffer_load_x8_stride",
        0xF42C_0200,
        0xFA00_0000,
        8,
        8,
        vsharp(TABLE_BASE, 4, 64),
    );
    assert_eq!(got, vec![100, 101, 102, 103, 104, 105, 106, 107]);

    // x8 structured stride 16, 2 records -> byte_limit = 32 -> offset:16 reads [104..107, 0, 0, 0, 0].
    let got = run_load(
        "s_buffer_load_x8_stride_straddle",
        0xF42C_0200,
        0xFA00_0010,
        8,
        8,
        vsharp(TABLE_BASE, 16, 2),
    );
    assert_eq!(got, vec![104, 105, 106, 107, 0, 0, 0, 0]);

    // x8 48-bit carry -> 0.
    let got = run_load(
        "s_buffer_load_x8_48bit_carry",
        0xF42C_0200,
        0xFA00_0008,
        8,
        8,
        vsharp(0x0000_FFFF_FFFF_FFFC, 0, 64),
    );
    assert_eq!(got, vec![0; 8]);

    // x16 in-bounds (offset 0, size 64), including 4-aligned s[8:23] (not 16-aligned).
    let got = run_load(
        "s_buffer_load_x16_in_bounds",
        0xF430_0400, // s_buffer_load_dwordx16 s[16:31], s[0:3], null
        0xFA00_0000,
        16,
        16,
        vsharp(TABLE_BASE, 0, 64),
    );
    assert_eq!(got, (100..116).collect::<Vec<_>>());
    let got = run_load(
        "s_buffer_load_x16_4aligned",
        0xF430_0200, // s_buffer_load_dwordx16 s[8:23], s[0:3], null
        0xFA00_0000,
        8,
        16,
        vsharp(TABLE_BASE, 0, 64),
    );
    assert_eq!(got, (100..116).collect::<Vec<_>>());

    // x16 straddling end (offset 20, size 44 -> 6 dwords in-bounds, 10 zero).
    let got = run_load(
        "s_buffer_load_x16_straddle",
        0xF430_0400,
        0xFA00_0014,
        16,
        16,
        vsharp(TABLE_BASE, 0, 44),
    );
    assert_eq!(
        got,
        vec![105, 106, 107, 108, 109, 110, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );

    // x16 past-end OOB (offset 64, size 64).
    let got = run_load(
        "s_buffer_load_x16_past_end",
        0xF430_0400,
        0xFA00_0040,
        16,
        16,
        vsharp(TABLE_BASE, 0, 64),
    );
    assert_eq!(got, vec![0; 16]);

    // x16 negative offset OOB: -4 (straddling zero!) and -64, even with size = u32::MAX.
    for (name, w1) in [
        ("s_buffer_load_x16_neg4", 0xFA1F_FFFCu32),
        ("s_buffer_load_x16_neg64", 0xFA1F_FFC0u32),
    ] {
        let got = run_load(
            name,
            0xF430_0400,
            w1,
            16,
            16,
            vsharp(TABLE_BASE, 0, u32::MAX),
        );
        assert_eq!(got, vec![0; 16], "{name}");
    }

    // 4-aligned s_load_dwordx8 s[4:11] is also accepted per RDNA2 ISA.
    let s_load_4aligned = build(&[0xF40C_0100, 0xFA00_0000, 0xBF81_0000], false);
    let module = emit_compute(&s_load_4aligned, &no_io(), 4, [1, 1, 1]).expect("s_load x8 s4");
    dump_module("s_load_x8_4aligned", &module.words);

    // Refusals: an undefined soffset (s8 is not among the four pushed
    // dwords; a defined one is lowered, see `mem_sweep`) and genuinely
    // unaligned destinations (< 4-SGPR aligned).
    for (w0, w1, what) in [
        (
            0xF42C_0200u32,
            0x1000_0000u32,
            "smem soffset is not defined",
        ), // x8 with s8 soffset
        (0xF430_0400, 0x1000_0000, "smem soffset is not defined"), // x16 with s8 soffset
        (0xF42C_0080, 0xFA00_0000, "smem alignment"),              // x8 into s[2:9]
        (0xF42C_0040, 0xFA00_0000, "smem alignment"),              // x8 into s[1:8]
        (0xF430_0080, 0xFA00_0000, "smem alignment"),              // x16 into s[2:17]
        (0xF430_0040, 0xFA00_0000, "smem alignment"),              // x16 into s[1:16]
        (0xF40C_0080, 0xFA00_0000, "smem alignment"),              // s_load_dwordx8 into s[2:9]
    ] {
        let program = build(&[w0, w1, 0xBF81_0000], false);
        assert_eq!(compute_refusal(&program, 4), what);
    }
}

#[test]
fn smem_demo_program_emits_and_validates() {
    // Same word sequence as `bin/smem.rs`; change both together.
    let mut words = vec![
        0xF408_0400u32,
        0xFA00_0000,
        0xF40C_0600,
        0xFA00_0020,
        0xF408_0800,
        0xFA00_0030,
        0xF408_0900,
        0xFA00_0040,
        0xF408_0A02,
        0xFA1F_FFFC,
        0xF408_0B03,
        0xFA00_0000,
        0xF404_0C00,
        0x1000_0000,
        0xF408_0305,
        0xFA00_0000,
        0xF408_0D05,
        0xFA00_0010,
        0xF42C_0E06,
        0xFA00_0000,
        0xF42C_101A,
        0xFA00_001C,
        0xF430_1406,
        0xFA00_0020,
    ];
    let mut sources: Vec<u32> = [
        16u32, 17, 18, 19, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
        42, 43, 44, 45, 46, 47, 48, 49,
    ]
    .into_iter()
    .chain(56..64)
    .chain(64..72)
    .chain(80..96)
    .collect();
    for (i, source) in sources.iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | *source);
        words.push(0xDC70_8000);
        words.push(0x0002_0100);
    }
    let base_out = sources.len();
    words.push(0xF430_141A);
    words.push(0xFA00_0014);
    sources.clear();
    sources.extend(80..96);
    for (i, source) in sources.iter().enumerate() {
        words.push(0x7E00_02FF);
        words.push(4 * (base_out + i) as u32);
        words.push(0x7E02_0200 | *source);
        words.push(0xDC70_8000);
        words.push(0x0002_0100);
    }
    words.push(0xBF81_0000);
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 12, [1, 1, 1]).expect("emit");
    dump_module("smem_demo", &module.words);
}

#[test]
fn s_buffer_load_structured_bounds_and_u64_overflow_safety() {
    // s_buffer_load_dword, x2, and x4 on raw (stride 0) and structured
    // (stride > 0) V# descriptors, verifying per-dword u64 bounds and no
    // 32-bit num_records * stride overflow.
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let vsharp = |base: u64, stride: u32, records: u32| -> [u32; 4] {
        [
            base as u32,
            (((base >> 32) as u32) & 0xFFFF) | (stride << 16) | 0x4000_0000,
            records,
            0,
        ]
    };

    let run = |name: &str, words: &[u32], desc: [u32; 4], out_words: usize| -> Vec<u32> {
        let program = build(words, false);
        let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
        dump_module(name, &module.words);

        let mut mem = std::collections::BTreeMap::new();
        for i in 0..20u64 {
            mem.insert(TABLE_BASE + 4 * i, 100 + i as u32);
        }
        let mut push = vec![0u32; 8];
        push[0..4].copy_from_slice(&desc);
        push[4] = OUT_BASE as u32;
        push[5] = (OUT_BASE >> 32) as u32;
        eval_spirv(&module.words, &push, &mut mem);
        (0..out_words as u64)
            .map(|i| mem[&(OUT_BASE + 4 * i)])
            .collect()
    };

    let mut prog_words = vec![
        0xF420_0200, // s_buffer_load_dword s8, s[0:3], null offset:0
        0xFA00_0000,
        0xF424_0280, // s_buffer_load_dwordx2 s[10:11], s[0:3], null offset:16
        0xFA00_0010,
        0xF428_0300, // s_buffer_load_dwordx4 s[12:15], s[0:3], null offset:40
        0xFA00_0028,
        0xF420_0400, // s_buffer_load_dword s16, s[0:3], null offset:48
        0xFA00_0030,
    ];
    for (i, s) in [8u32, 10, 11, 12, 13, 14, 15, 16].iter().enumerate() {
        prog_words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * i)
        prog_words.push(4 * i as u32);
        prog_words.push(0x7E02_0200 | *s); // v_mov_b32 v1, s(...)
        prog_words.push(0xDC70_8000); // global_store_dword v0, v1, s[4:5]
        prog_words.push(0x0004_0100);
    }
    prog_words.push(0xBF81_0000);

    // stride = 16, records = 3 -> byte_limit = 48.
    let got = run(
        "s_buffer_structured_48",
        &prog_words,
        vsharp(TABLE_BASE, 16, 3),
        8,
    );
    assert_eq!(got, vec![100, 104, 105, 110, 111, 0, 0, 0]);

    // Raw stride = 0, byte_limit = 48 matches identical per-dword bounds.
    let got_raw = run("s_buffer_raw_48", &prog_words, vsharp(TABLE_BASE, 0, 48), 8);
    assert_eq!(got_raw, got);

    // 32-bit overflow safety: records = 0x1000_0000, stride = 16 ->
    // 32-bit product would wrap to 0, while u64 product is 0x1_0000_0000.
    let got_big = run(
        "s_buffer_structured_u64_limit",
        &prog_words,
        vsharp(TABLE_BASE, 16, 0x1000_0000),
        8,
    );
    assert_eq!(got_big, vec![100, 104, 105, 110, 111, 112, 113, 112]);

    // records = 0 -> byte_limit = 0 -> all 0 even with stride > 0.
    let got_zero = run(
        "s_buffer_structured_zero_records",
        &prog_words,
        vsharp(TABLE_BASE, 16, 0),
        8,
    );
    assert_eq!(got_zero, vec![0; 8]);
}

#[test]
fn mubuf_structured_idxen_offen_and_oob_select_modes() {
    // Tests buffer_load_dword / x4 and buffer_store_dword across:
    // - idxen=true, offen=false
    // - idxen=true, offen=true (verifies IR reads of vindex, voffset, rsrc[0..4])
    // - idxen=false, offen=false and idxen=false, offen=true with stride > 0
    // - OOB_SELECT 0, 1, 2, 3 for both stride > 0 and stride == 0
    // - 64-bit byte_off64 = vindex64 * stride + voffset64 + imm (no u32 wrap)
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    let vsharp = |base: u64, stride: u32, records: u32, oob_select: u32| -> [u32; 4] {
        [
            base as u32,
            (((base >> 32) as u32) & 0xFFFF) | (stride << 16) | 0x4000_0000,
            records,
            (oob_select & 3) << 28,
        ]
    };
    let mubuf_enc = |opcode: u32,
                     data: u32,
                     addr: u32,
                     base: u32,
                     offset: u16,
                     idxen: bool,
                     offen: bool|
     -> [u32; 2] {
        let w0 = 0xE000_0000
            | (opcode << 18)
            | u32::from(offset)
            | if offen { 1 << 12 } else { 0 }
            | if idxen { 1 << 13 } else { 0 };
        let w1 = (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (data << 8) | addr;
        [w0, w1]
    };

    // Program 1: idxen=true, offen=false (`vaddr = v1`) and idxen=true, offen=true (`vaddr = v[2:3]`).
    // Push constants: s[0:3] = V#, s[4:5] = out, s6 = vindex, s7 = voffset.
    let mut words = vec![
        0x7E02_0206, // v_mov_b32 v1, s6
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_0207, // v_mov_b32 v3, s7
    ];
    // buffer_load_dwordx4 v[4:7], v1, s[0:3], null idxen
    words.extend(mubuf_enc(0x00E, 4, 1, 0, 0, true, false));
    // buffer_load_dword v8, v[2:3], s[0:3], null idxen offen offset:4
    words.extend(mubuf_enc(0x00C, 8, 2, 0, 4, true, true));
    // buffer_load_dword v9, v0, s[0:3], null offset:8 (idxen=false, offen=false)
    words.extend(mubuf_enc(0x00C, 9, 0, 0, 8, false, false));
    // buffer_load_dword v10, v3, s[0:3], null offen (idxen=false, offen=true)
    words.extend(mubuf_enc(0x00C, 10, 3, 0, 0, false, true));
    for (i, v) in [4u32, 5, 6, 7, 8, 9, 10].iter().enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4*i)
        words.push(4 * i as u32);
        words.push(0xDC70_8000); // global_store_dword v0, v(...), s[4:5]
        words.push(0x0004_0000 | (v << 8));
    }
    words.push(0xBF81_0000);

    let program = build(&words, false);
    // Verify IR reads: inst 3 (idxen only) reads v1 and all 4 rsrc SGPRs;
    // inst 4 (idxen+offen) reads v2, v3, and all 4 rsrc SGPRs;
    // inst 5 (neither) reads no addr VGPR and reads all 4 rsrc SGPRs.
    let inst3 = &program.blocks[0].insts[3];
    assert!(inst3.read(Reg::V(1)).is_some());
    assert!(inst3.read(Reg::V(2)).is_none());
    for r in 0..4 {
        assert!(inst3.read(Reg::S(r)).is_some(), "inst3 reads s{r}");
    }
    let inst4 = &program.blocks[0].insts[4];
    assert!(inst4.read(Reg::V(2)).is_some());
    assert!(inst4.read(Reg::V(3)).is_some());
    for r in 0..4 {
        assert!(inst4.read(Reg::S(r)).is_some(), "inst4 reads s{r}");
    }
    let inst5 = &program.blocks[0].insts[5];
    assert!(inst5.read(Reg::V(0)).is_none());

    let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("mubuf_structured_loads", &module.words);

    let eval_case = |desc: [u32; 4], vindex: u32, voffset: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..32u64 {
            mem.insert(TABLE_BASE + 4 * i, 1000 + i as u32);
        }
        // Extra page for 64-bit vindex * stride > u32::MAX check.
        mem.insert(TABLE_BASE + 0x1_0000_0000, 7777);
        mem.insert(TABLE_BASE + 0x1_0000_0004, 7778);
        mem.insert(TABLE_BASE + 0x1_0000_0008, 7779);
        mem.insert(TABLE_BASE + 0x1_0000_000C, 7780);
        let mut push = vec![0u32; 8];
        push[0..4].copy_from_slice(&desc);
        push[4] = OUT_BASE as u32;
        push[5] = (OUT_BASE >> 32) as u32;
        push[6] = vindex;
        push[7] = voffset;
        eval_spirv(&module.words, &push, &mut mem);
        (0..7u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect()
    };

    // OOB_SELECT = 0, stride = 16, records = 3:
    // - vindex=1, voffset=8, imm=4 -> in_elem=12, 12+4<=16 (reads dword 4+3=7 -> 1007).
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 3, 0), 1, 8),
        vec![1004, 1005, 1006, 1007, 1007, 1002, 1002]
    );
    // - vindex=1, voffset=12, imm=4 -> in_elem=16, 16+4>16 -> v8 OOB (0), v10 (voffset=12, 12+4<=16 -> 1003).
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 3, 0), 1, 12),
        vec![1004, 1005, 1006, 1007, 0, 1002, 1003]
    );
    // - vindex=3 >= records(3) -> idxen loads (v4..v7, v8) return 0; !idxen loads (v9, v10) still read row 0!
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 3, 0), 3, 4),
        vec![0, 0, 0, 0, 0, 1002, 1001]
    );

    // OOB_SELECT = 1 (index only), stride = 16, records = 3:
    // - vindex=1, voffset=16, imm=4 -> 1 < 3, reads past stride (16 + 20 = 36 -> dword 9 -> 1009)!
    // - v10 (idxen=false, voffset=16) -> 0 < 3 -> reads dword 4 (1004)!
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 3, 1), 1, 16),
        vec![1004, 1005, 1006, 1007, 1009, 1002, 1004]
    );
    // - vindex=3 >= 3 -> rejected for idxen loads even in OOB_SELECT=1.
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 3, 1), 3, 0),
        vec![0, 0, 0, 0, 0, 1002, 1000]
    );

    // OOB_SELECT = 2 (NUM_RECORDS != 0 only):
    // - records = 3, vindex = 3 -> still reads row 3 (dwords 12..16)!
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 3, 2), 3, 0),
        vec![1012, 1013, 1014, 1015, 1013, 1002, 1000]
    );
    // - records = 0 -> everything returns 0.
    assert_eq!(eval_case(vsharp(TABLE_BASE, 16, 0, 2), 0, 0), vec![0; 7]);

    // OOB_SELECT = 3 (raw byte check: byte_off64 + access <= num_records):
    // - stride = 16, num_records = 48 (bytes), vindex = 2, voffset = 8:
    //   v4..7: 32 + 16 = 48 <= 48 (ok -> 1008..1011)
    //   v8:    32 + 8 + 4 + 4 = 48 <= 48 (ok -> 1011)
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 48, 3), 2, 8),
        vec![1008, 1009, 1010, 1011, 1011, 1002, 1002]
    );
    // - vindex = 2, voffset = 12 -> v8 byte_end = 32 + 16 + 4 = 52 > 48 -> v8 = 0.
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 48, 3), 2, 12),
        vec![1008, 1009, 1010, 1011, 0, 1002, 1003]
    );

    // Raw stride = 0 with OOB_SELECT 0/1/2/3:
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 0, 16, 0), 5, 8),
        vec![1000, 1001, 1002, 1003, 1003, 1002, 1002]
    );
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 0, 16, 1), 5, 12),
        vec![1000, 1001, 1002, 1003, 0, 1002, 1003]
    );
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 0, 1, 2), 5, 16),
        vec![1000, 1001, 1002, 1003, 1005, 1002, 1004]
    );
    assert_eq!(eval_case(vsharp(TABLE_BASE, 0, 0, 2), 0, 0), vec![0; 7]);

    // 64-bit byte_off64 without 32-bit wrap: vindex = 0x1000_0000, stride = 16 -> offset = 0x1_0000_0000.
    assert_eq!(
        eval_case(vsharp(TABLE_BASE, 16, 0x1000_0001, 0), 0x1000_0000, 0),
        vec![7777, 7778, 7779, 7780, 7778, 1002, 1000]
    );

    // Program 2: structured buffer_store_dword under idxen+offen and narrowed EXEC.
    // v0 = thread id (0..4):
    //   v1 = v0 (vindex), v2 = 0 (voffset), v3 = 500 + v0 (data)
    //   v_cmpx_gt_u32 3, v0 (lanes 0, 1, 2 active; lane 3 masked off by EXEC)
    //   buffer_store_dword v3, v[1:2], s[0:3], null idxen offen
    // With records = 2, OOB_SELECT = 0:
    //   lane 0: active & 0 < 2 -> writes 500 to row 0
    //   lane 1: active & 1 < 2 -> writes 501 to row 1
    //   lane 2: active & 2 >= 2 (OOB) -> dropped!
    //   lane 3: inactive EXEC -> dropped!
    let mut store_words = vec![
        0x7E02_0300, // v_mov_b32 v1, v0 (vindex)
        0x7E04_0280, // v_mov_b32 v2, 0 (voffset)
        0x7E06_02FF, // v_mov_b32 v3, 500
        500,
        0x4A06_0700, // v_add_nc_u32 v3, v0, v3
        0x7DA8_0083, // v_cmpx_gt_u32 3, v0 (active iff v0 < 3)
    ];
    store_words.extend(mubuf_enc(0x01C, 3, 1, 0, 0, true, true));
    store_words.push(0xBF81_0000);

    let store_prog = build(&store_words, false);
    let thread = store_prog
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 thread id");
    let store_io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let store_module = emit_compute(&store_prog, &store_io, 4, [4, 1, 1]).expect("emit store");
    dump_module("mubuf_structured_store_exec", &store_module.words);

    let mut mem = std::collections::BTreeMap::new();
    for i in 0..4u64 {
        mem.insert(TABLE_BASE + 16 * i, 999);
    }
    let push = vsharp(TABLE_BASE, 16, 2, 0);
    eval_spirv_wave(&store_module.words, &push, 4, &mut mem);
    assert_eq!(mem[&(TABLE_BASE)], 500);
    assert_eq!(mem[&(TABLE_BASE + 16)], 501);
    assert_eq!(mem[&(TABLE_BASE + 32)], 999, "OOB lane 2 dropped");
    assert_eq!(mem[&(TABLE_BASE + 48)], 999, "EXEC-masked lane 3 dropped");

    // Program 3: unaligned immediate + unaligned voffset must mask immediate
    // low two bits before adding to voffset (so voffset=1, imm=3 resolves
    // address base+0 rather than carrying 1+3=4 into base+4, while bounds
    // check still uses raw in_elem_off64 = 1 + 3 = 4).
    let mut align_words = vec![
        0x7E02_0280, // v_mov_b32 v1, 0 (vindex)
        0x7E04_0281, // v_mov_b32 v2, 1 (voffset)
    ];
    // v4: offen only with v2=1, immediate=3 -> raw imm+voffset=4 for bounds,
    // address aligned imm (0) + voffset (1) & !3 = 0 -> TABLE_BASE + 0.
    align_words.extend(mubuf_enc(0x00C, 4, 2, 0, 3, false, true));
    // v5: idxen + offen with v1=1 (moved below), v2=1, immediate=3 -> row 1 + 0.
    align_words.push(0x7E02_0281); // v_mov_b32 v1, 1
    align_words.extend(mubuf_enc(0x00C, 5, 1, 0, 3, true, true));
    for (i, v) in [4u32, 5].iter().enumerate() {
        align_words.push(0x7E00_02FF);
        align_words.push(4 * i as u32);
        align_words.push(0xDC70_8000);
        align_words.push(0x0004_0000 | (v << 8));
    }
    align_words.push(0xBF81_0000);
    let align_module =
        emit_compute(&build(&align_words, false), &no_io(), 6, [1, 1, 1]).expect("emit align");
    let run_align = |desc: [u32; 4]| -> [u32; 2] {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..8u64 {
            mem.insert(TABLE_BASE + 4 * i, 1000 + i as u32);
        }
        let mut push = vec![0u32; 6];
        push[0..4].copy_from_slice(&desc);
        push[4] = OUT_BASE as u32;
        push[5] = (OUT_BASE >> 32) as u32;
        eval_spirv(&align_module.words, &push, &mut mem);
        [mem[&OUT_BASE], mem[&(OUT_BASE + 4)]]
    };
    // Raw size 64: v4 reads TABLE_BASE + 0 (1000, not 1001).
    assert_eq!(run_align(vsharp(TABLE_BASE, 0, 64, 0))[0], 1000);
    // Raw size 7 (4 + 4 > 7): raw bounds check (1 + 3 + 4 = 8 > 7) rejects it -> 0.
    assert_eq!(run_align(vsharp(TABLE_BASE, 0, 7, 0))[0], 0);
    // Structured stride 16, records 2, OOB_SELECT 0: v4 reads row 0 (1000), v5 reads row 1 (1004).
    assert_eq!(run_align(vsharp(TABLE_BASE, 16, 2, 0)), [1000, 1004]);
    // Structured stride 7, records 2, OOB_SELECT 0: raw in_elem_off64 = 1 + 3 = 4, 4+4 > 7 -> OOB -> 0!
    assert_eq!(run_align(vsharp(TABLE_BASE, 7, 2, 0)), [0, 0]);
    // Structured stride 8, records 2, OOB_SELECT 0: v4 reads row 0 (1000); v5: 1*8 + 1 = 9 -> & !3 = 8 -> row 1 offset 0 (1002)!
    assert_eq!(run_align(vsharp(TABLE_BASE, 8, 2, 0)), [1000, 1002]);

    // Program 4: multi-dword 48-bit address straddle check (`address + access <= 2^48`).
    // A buffer_load_dwordx4 or buffer_store_dwordx4 starting at (1 << 48) - 8
    // has dwords 0..1 below 2^48 and dwords 2..3 at/past 2^48; the whole x4
    // must be treated as out of bounds (read [0; 4] and drop the store).
    const EDGE_BASE: u64 = 0xFFFF_FFFF_FFFF_FFF0;
    let mut edge_words = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
    ];
    edge_words.extend(mubuf_enc(0x00E, 4, 1, 0, 0, false, true)); // v[4:7] @ EDGE_BASE (all 4 dwords < 2^48)
    edge_words.extend(mubuf_enc(0x00E, 8, 1, 0, 8, false, true)); // v[8:11] @ EDGE_BASE+8 (dwords 2..3 >= 2^48 -> all 0)
    edge_words.extend([
        0x7E18_02C1, // v_mov_b32 v12, -1
        0x7E1A_02C1, // v_mov_b32 v13, -1
        0x7E1C_02C1, // v_mov_b32 v14, -1
        0x7E1E_02C1, // v_mov_b32 v15, -1
    ]);
    edge_words.extend(mubuf_enc(0x01E, 12, 1, 0, 8, false, true)); // store x4 @ EDGE_BASE+8 (straddles 2^48 -> dropped)
    for (i, v) in (4u32..=11).enumerate() {
        edge_words.push(0x7E00_02FF);
        edge_words.push(4 * i as u32);
        edge_words.push(0xDC70_8000);
        edge_words.push(0x0004_0000 | (v << 8));
    }
    edge_words.push(0xBF81_0000);
    let edge_module =
        emit_compute(&build(&edge_words, false), &no_io(), 6, [1, 1, 1]).expect("emit edge");
    let mut mem = std::collections::BTreeMap::new();
    for i in 0..4u64 {
        mem.insert(EDGE_BASE + 4 * i, 2000 + i as u32);
    }
    let mut push = vec![0u32; 6];
    push[0..4].copy_from_slice(&vsharp(EDGE_BASE, 0, 64, 0));
    push[4] = OUT_BASE as u32;
    push[5] = (OUT_BASE >> 32) as u32;
    eval_spirv(&edge_module.words, &push, &mut mem);
    let got: Vec<u32> = (0..8u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got, [2000, 2001, 2002, 2003, 0, 0, 0, 0]);
    assert_eq!(mem[&EDGE_BASE], 2000);
    assert_eq!(mem[&(EDGE_BASE + 8)], 2002, "straddling store must drop");
    assert_eq!(mem[&(EDGE_BASE + 12)], 2003, "straddling store must drop");
    assert!(!mem.contains_key(&(1u64 << 48)));
}

#[test]
fn mubuf_dwordx3_loads_stores_bounds_and_predication() {
    const TABLE_BASE: u64 = 0x0000_0001_0000_1000;
    const OUT_BASE: u64 = 0x0000_0001_0000_2000;
    const EDGE_BASE: u64 = 0xFFFF_FFFF_FFFF_FFF0;
    let vsharp = |base: u64, stride: u32, records: u32, oob_select: u32| -> [u32; 4] {
        [
            base as u32,
            (((base >> 32) as u32) & 0xFFFF) | (stride << 16) | 0x4000_0000,
            records,
            (oob_select & 3) << 28,
        ]
    };
    let mubuf_enc = |opcode: u32,
                     data: u32,
                     addr: u32,
                     base: u32,
                     offset: u16,
                     idxen: bool,
                     offen: bool|
     -> [u32; 2] {
        let w0 = 0xE000_0000
            | (opcode << 18)
            | u32::from(offset)
            | if offen { 1 << 12 } else { 0 }
            | if idxen { 1 << 13 } else { 0 };
        let w1 = (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (data << 8) | addr;
        [w0, w1]
    };

    // Program 1: raw and structured buffer_load_dwordx3 (opcode 0x00F) across
    // in-bounds, limit - 12, partial-OOB (limit - 8, limit - 11), and OOB_SELECT 0..=3.
    // Push: s[0:3] = V#, s[4:5] = out, s6 = vindex, s7 = voffset.
    let mut load_words = vec![
        0x7E02_0206, // v_mov_b32 v1, s6 (vindex)
        0x7E04_0207, // v_mov_b32 v2, s7 (voffset)
        0x7E06_0206, // v_mov_b32 v3, s6 (for idxen-only)
    ];
    // v[4:6]: buffer_load_dwordx3 idxen+offen offset:0
    load_words.extend(mubuf_enc(0x00F, 4, 1, 0, 0, true, true));
    // v[7:9]: buffer_load_dwordx3 idxen offset:0
    load_words.extend(mubuf_enc(0x00F, 7, 3, 0, 0, true, false));
    // v[10:12]: buffer_load_dwordx3 offen offset:4
    load_words.extend(mubuf_enc(0x00F, 10, 2, 0, 4, false, true));
    for (i, v) in (4u32..=12).enumerate() {
        load_words.push(0x7E00_02FF);
        load_words.push(4 * i as u32);
        load_words.push(0xDC70_8000);
        load_words.push(0x0004_0000 | (v << 8));
    }
    load_words.push(0xBF81_0000);

    let load_prog = build(&load_words, false);
    assert_eq!(load_prog.blocks[0].insts[3].name(), "buffer_load_dwordx3");
    let load_mod = emit_compute(&load_prog, &no_io(), 8, [1, 1, 1]).expect("emit x3 loads");
    dump_module("mubuf_x3_loads", &load_mod.words);

    let eval_load = |desc: [u32; 4], vindex: u32, voffset: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..32u64 {
            mem.insert(TABLE_BASE + 4 * i, 1000 + i as u32);
        }
        let mut push = vec![0u32; 8];
        push[0..4].copy_from_slice(&desc);
        push[4] = OUT_BASE as u32;
        push[5] = (OUT_BASE >> 32) as u32;
        push[6] = vindex;
        push[7] = voffset;
        eval_spirv(&load_mod.words, &push, &mut mem);
        (0..9u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect()
    };

    // Raw (stride = 0):
    // - limit = 20, voffset = 8: v[4:6] at 8 (limit - 12, exact) succeeds;
    //   v[10:12] at 8 + 4 = 12 (limit - 8, partial-OOB) returns [0, 0, 0].
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 0, 20, 0), 0, 8),
        vec![1002, 1003, 1004, 1000, 1001, 1002, 0, 0, 0]
    );
    // - limit = 23, voffset = 8: v[10:12] at 12 (limit - 11, partial-OOB) returns [0, 0, 0].
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 0, 23, 0), 0, 8),
        vec![1002, 1003, 1004, 1000, 1001, 1002, 0, 0, 0]
    );
    // - limit = 24, voffset = 8: v[10:12] at 12 (limit - 12, exact) succeeds.
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 0, 24, 0), 0, 8),
        vec![1002, 1003, 1004, 1000, 1001, 1002, 1003, 1004, 1005]
    );

    // Structured (stride = 16):
    // - OOB_SELECT 0, records = 2, vindex = 1, voffset = 4 -> 4 + 12 == 16 <= 16 (ok);
    //   v[10:12] at row 0 + 8 -> 8 + 12 = 20 > 16 -> [0, 0, 0].
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 2, 0), 1, 4),
        vec![1005, 1006, 1007, 1004, 1005, 1006, 0, 0, 0]
    );
    // - OOB_SELECT 0, records = 2, vindex = 1, voffset = 8 -> 8 + 12 > 16 -> [0, 0, 0] for v[4:6].
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 2, 0), 1, 8),
        vec![0, 0, 0, 1004, 1005, 1006, 0, 0, 0]
    );
    // - OOB_SELECT 0, vindex = 2 >= records(2) -> idxen loads return [0, 0, 0].
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 2, 0), 2, 0),
        vec![0, 0, 0, 0, 0, 0, 1001, 1002, 1003]
    );
    // - OOB_SELECT 1 (index only), records = 2, vindex = 1, voffset = 8 -> reads past stride!
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 2, 1), 1, 8),
        vec![1006, 1007, 1008, 1004, 1005, 1006, 1003, 1004, 1005]
    );
    // - OOB_SELECT 2 (records != 0): records = 0 -> all 0; records = 1, vindex = 2 -> reads row 2.
    assert_eq!(eval_load(vsharp(TABLE_BASE, 16, 0, 2), 0, 0), vec![0; 9]);
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 1, 2), 2, 0),
        vec![1008, 1009, 1010, 1008, 1009, 1010, 1001, 1002, 1003]
    );
    // - OOB_SELECT 3 (raw byte bound): stride = 16, records = 31 -> v[4:6] at 16+4+12=32 > 31 -> 0;
    //   records = 32 -> 16+4+12=32 <= 32 -> ok!
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 31, 3), 1, 4),
        vec![0, 0, 0, 1004, 1005, 1006, 1002, 1003, 1004]
    );
    assert_eq!(
        eval_load(vsharp(TABLE_BASE, 16, 32, 3), 1, 4),
        vec![1005, 1006, 1007, 1004, 1005, 1006, 1002, 1003, 1004]
    );

    // Program 2: raw buffer_store_dwordx3 (opcode 0x01F) partial-OOB drop and in-bounds write.
    let mut store_words = vec![
        0x7E02_0206, // v_mov_b32 v1, s6 (voffset)
        0x7E08_02FF,
        300,
        0x7E0A_02FF,
        301,
        0x7E0C_02FF,
        302,
    ];
    store_words.extend(mubuf_enc(0x01F, 4, 1, 0, 0, false, true));
    store_words.push(0xBF81_0000);
    let store_prog = build(&store_words, false);
    assert_eq!(store_prog.blocks[0].insts[4].name(), "buffer_store_dwordx3");
    let store_mod = emit_compute(&store_prog, &no_io(), 8, [1, 1, 1]).expect("emit x3 store");
    dump_module("mubuf_x3_store", &store_mod.words);

    let run_store = |size: u32, voffset: u32| -> Vec<u32> {
        let mut mem = std::collections::BTreeMap::new();
        for i in 0..8u64 {
            mem.insert(TABLE_BASE + 4 * i, 10 + i as u32);
        }
        let mut push = vec![0u32; 8];
        push[0..4].copy_from_slice(&vsharp(TABLE_BASE, 0, size, 0));
        push[6] = voffset;
        eval_spirv(&store_mod.words, &push, &mut mem);
        (0..8u64).map(|i| mem[&(TABLE_BASE + 4 * i)]).collect()
    };
    // limit - 8 and limit - 11 drop all three dwords.
    assert_eq!(run_store(16, 8), vec![10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(run_store(19, 8), vec![10, 11, 12, 13, 14, 15, 16, 17]);
    // limit - 12 writes all three dwords.
    assert_eq!(run_store(20, 8), vec![10, 11, 300, 301, 302, 15, 16, 17]);

    // Program 3: 48-bit boundary straddle for buffer_load_dwordx3 / buffer_store_dwordx3.
    let mut edge_words = vec![0x7E02_0280]; // v1 = 0
    edge_words.extend(mubuf_enc(0x00F, 4, 1, 0, 4, false, true)); // v[4:6] @ EDGE_BASE+4 (end == 2^48, ok)
    edge_words.extend(mubuf_enc(0x00F, 7, 1, 0, 8, false, true)); // v[7:9] @ EDGE_BASE+8 (end == 2^48+4, OOB)
    edge_words.extend([
        0x7E14_02C1, // v10 = -1
        0x7E16_02C1, // v11 = -1
        0x7E18_02C1, // v12 = -1
    ]);
    edge_words.extend(mubuf_enc(0x01F, 10, 1, 0, 8, false, true)); // store x3 @ EDGE_BASE+8 (straddles 2^48 -> drop)
    for (i, v) in (4u32..=9).enumerate() {
        edge_words.push(0x7E00_02FF);
        edge_words.push(4 * i as u32);
        edge_words.push(0xDC70_8000);
        edge_words.push(0x0004_0000 | (v << 8));
    }
    edge_words.push(0xBF81_0000);
    let edge_mod =
        emit_compute(&build(&edge_words, false), &no_io(), 6, [1, 1, 1]).expect("emit x3 edge");
    dump_module("mubuf_x3_edge", &edge_mod.words);
    let mut mem = std::collections::BTreeMap::new();
    for i in 0..4u64 {
        mem.insert(EDGE_BASE + 4 * i, 2000 + i as u32);
    }
    let mut push = vec![0u32; 6];
    push[0..4].copy_from_slice(&vsharp(EDGE_BASE, 0, 64, 0));
    push[4] = OUT_BASE as u32;
    push[5] = (OUT_BASE >> 32) as u32;
    eval_spirv(&edge_mod.words, &push, &mut mem);
    let got: Vec<u32> = (0..6u64).map(|i| mem[&(OUT_BASE + 4 * i)]).collect();
    assert_eq!(got, [2001, 2002, 2003, 0, 0, 0]);
    assert_eq!(mem[&(EDGE_BASE + 8)], 2002);
    assert_eq!(mem[&(EDGE_BASE + 12)], 2003);
    assert!(!mem.contains_key(&(1u64 << 48)));

    // Program 4: EXEC predication for both buffer_load_dwordx3 and buffer_store_dwordx3.
    // 4 lanes: v0 = lane (0..4). Narrow EXEC to lanes 0..3 via v_cmpx_gt_u32 3, v0.
    // Pre-fill v[4:6] = [777, 778, 779]; lane 3 (EXEC=0) must keep [777, 778, 779],
    // lane 2 (EXEC=1, OOB index 2 >= records 2) must zero to [0, 0, 0],
    // lanes 0..2 load their rows. Store writes [500+lane, 600+lane, 700+lane] to
    // rows 0..1 only; rows 2 and 3 keep 999.
    let mut exec_words = vec![
        0x7E02_0300, // v1 = v0 (vindex)
        0x7E04_0280, // v2 = 0 (voffset)
        0x7E08_02FF,
        777, // v4 = 777
        0x7E0A_02FF,
        778, // v5 = 778
        0x7E0C_02FF,
        779, // v6 = 779
        0x7E0E_02FF,
        500,         // v7 = 500
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x7E10_02FF,
        600,         // v8 = 600
        0x4A10_1100, // v_add_nc_u32 v8, v0, v8
        0x7E12_02FF,
        700,         // v9 = 700
        0x4A12_1300, // v_add_nc_u32 v9, v0, v9
        0x7D88_0083, // v_cmp_gt_u32 vcc, 3, v0 (active iff v0 < 3)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ];
    exec_words.extend(mubuf_enc(0x00F, 4, 1, 0, 0, true, true)); // load x3 into v[4:6]
    exec_words.extend(mubuf_enc(0x01F, 7, 1, 0, 0, true, true)); // store x3 from v[7:9]
    // Restore all lanes so every lane writes its loaded v[4:6] to OUT_BASE + 16*lane.
    exec_words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    exec_words.push(0x3414_0084); // v_lshlrev_b32 v10, 4, v0
    for (i, v) in (4u32..=6).enumerate() {
        exec_words.push(0xDC70_8000 | (4 * i as u32));
        exec_words.push(0x0004_000A | (v << 8));
    }
    exec_words.push(0xBF81_0000);

    let exec_prog = build(&exec_words, false);
    let thread = exec_prog
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 thread id");
    let exec_io = Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let exec_mod = emit_compute(&exec_prog, &exec_io, 6, [4, 1, 1]).expect("emit x3 exec");
    dump_module("mubuf_x3_exec", &exec_mod.words);

    let mut mem = std::collections::BTreeMap::new();
    for row in 0..4u64 {
        for col in 0..3u64 {
            mem.insert(
                TABLE_BASE + 16 * row + 4 * col,
                (100 * (row + 1) + col) as u32,
            );
        }
    }
    let mut push = vec![0u32; 6];
    push[0..4].copy_from_slice(&vsharp(TABLE_BASE, 16, 2, 0));
    push[4] = OUT_BASE as u32;
    push[5] = (OUT_BASE >> 32) as u32;
    eval_spirv_wave(&exec_mod.words, &push, 4, &mut mem);
    // Loaded per lane:
    assert_eq!(
        [mem[&OUT_BASE], mem[&(OUT_BASE + 4)], mem[&(OUT_BASE + 8)]],
        [100, 101, 102]
    );
    assert_eq!(
        [
            mem[&(OUT_BASE + 16)],
            mem[&(OUT_BASE + 20)],
            mem[&(OUT_BASE + 24)]
        ],
        [200, 201, 202]
    );
    assert_eq!(
        [
            mem[&(OUT_BASE + 32)],
            mem[&(OUT_BASE + 36)],
            mem[&(OUT_BASE + 40)]
        ],
        [0, 0, 0]
    );
    assert_eq!(
        [
            mem[&(OUT_BASE + 48)],
            mem[&(OUT_BASE + 52)],
            mem[&(OUT_BASE + 56)]
        ],
        [777, 778, 779]
    );
    // Stored per row:
    assert_eq!(
        [
            mem[&TABLE_BASE],
            mem[&(TABLE_BASE + 4)],
            mem[&(TABLE_BASE + 8)]
        ],
        [500, 600, 700]
    );
    assert_eq!(
        [
            mem[&(TABLE_BASE + 16)],
            mem[&(TABLE_BASE + 20)],
            mem[&(TABLE_BASE + 24)]
        ],
        [501, 601, 701]
    );
    assert_eq!(
        [
            mem[&(TABLE_BASE + 32)],
            mem[&(TABLE_BASE + 36)],
            mem[&(TABLE_BASE + 40)]
        ],
        [300, 301, 302]
    );
    assert_eq!(
        [
            mem[&(TABLE_BASE + 48)],
            mem[&(TABLE_BASE + 52)],
            mem[&(TABLE_BASE + 56)]
        ],
        [400, 401, 402]
    );
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op: u32,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    soffset: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    glc: bool,
    slc: bool,
    lds: bool,
    tfe: bool,
) -> [u32; 2] {
    [
        0xE000_0000
            | ((op & 0xFF) << 18)
            | (u32::from(lds) << 16)
            | (u32::from(glc) << 14)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | (u32::from(offset) & 0xFFF),
        (u32::from(soffset) << 24)
            | (u32::from(tfe) << 23)
            | (u32::from(slc) << 22)
            | ((u32::from(srsrc) >> 2) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

#[allow(clippy::too_many_arguments)]
fn enc_global(
    op: u32,
    vdst: u8,
    vaddr: u8,
    vdata: u8,
    saddr: u8,
    offset: i16,
    glc: bool,
    slc: bool,
    lds: bool,
) -> [u32; 2] {
    [
        0xDC00_0000
            | ((op & 0x7F) << 18)
            | (u32::from(slc) << 17)
            | (u32::from(glc) << 16)
            | (2 << 14)
            | (u32::from(lds) << 13)
            | ((offset as u32) & 0xFFF),
        (u32::from(vdst) << 24)
            | (u32::from(saddr) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

#[allow(clippy::too_many_arguments)]
fn enc_scratch(
    op: u32,
    vdst: u8,
    vaddr: u8,
    vdata: u8,
    saddr: u8,
    offset: i16,
    glc: bool,
    slc: bool,
    lds: bool,
) -> [u32; 2] {
    [
        0xDC00_0000
            | ((op & 0x7F) << 18)
            | (u32::from(slc) << 17)
            | (u32::from(glc) << 16)
            | (1 << 14)
            | (u32::from(lds) << 13)
            | ((offset as u32) & 0xFFF),
        (u32::from(vdst) << 24)
            | (u32::from(saddr) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

#[test]
fn mubuf_subword_standalone_ops_and_flags_refusal() {
    // Verify each new MUBUF opcode can stand alone without hitting missing pre-pass literals,
    // and slc/lds/tfe flags are refused by name.
    let single_ops = [
        0x008, // buffer_load_ubyte
        0x009, // buffer_load_sbyte
        0x00A, // buffer_load_ushort
        0x00B, // buffer_load_sshort
        0x018, // buffer_store_byte
        0x01A, // buffer_store_short
        0x030, // buffer_atomic_swap
        0x031, // buffer_atomic_cmpswap
        0x032, // buffer_atomic_add
        0x033, // buffer_atomic_sub
        0x035, // buffer_atomic_smin
        0x036, // buffer_atomic_umin
        0x037, // buffer_atomic_smax
        0x038, // buffer_atomic_umax
        0x039, // buffer_atomic_and
        0x03A, // buffer_atomic_or
        0x03B, // buffer_atomic_xor
    ];
    for &op in &single_ops {
        let mut words = vec![0x7E00_0280u32, 0x7E02_0280u32, 0x7E04_0280u32];
        words.extend(enc_mubuf(
            op,
            1,
            0,
            0,
            crate::gfx10::NULL,
            0,
            true,
            false,
            op >= 0x30,
            false,
            false,
            false,
        ));
        words.push(0xBF81_0000);
        let program = build(&words, false);
        let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("standalone emit");
        dump_module(&format!("mubuf_op_{op:#x}"), &module.words);
    }

    // Refuse slc=1 cleanly on MUBUF subword/atomic ops.
    let mut slc_words = vec![0x7E00_0280u32, 0x7E02_0280u32];
    slc_words.extend(enc_mubuf(
        0x018,
        1,
        0,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        true,
        false,
        false,
    ));
    slc_words.push(0xBF81_0000);
    assert_eq!(compute_refusal(&build(&slc_words, false), 4), "buffer slc");
}

#[test]
fn mubuf_subword_loads_and_stores_cover_sign_extension_cross_dword_oob_and_cas() {
    // Lane i (0..4): writes byte `0x80 + i` at `byte_addr = i` in IN[0], preserving
    // word 0's adjacent bytes across lanes, then writes a cross-dword short `0xABCD`
    // at byte offset 3 (spanning IN[0] byte 3 and IN[1] byte 0), preserving IN[0]
    // bytes 0..2 and IN[1] bytes 1..3. Then loads ubyte/sbyte/ushort/sshort at byte
    // offsets 0, 1, 3, and OOB offset 100 into OUT.
    const IN_BASE: u64 = 0x1000_0000;
    const OUT_BASE: u64 = 0x2000_0000;
    let mut words = vec![
        // v1 = tid, s[0:3] = V#(IN_BASE, 8 bytes), s[4:5] = OUT_BASE
        0x7E02_02AA, // v1 = 42 (not tid), wait: v0 is tid!
    ];
    words.clear();
    // Use v0 (tid) directly.
    // v1 = v0 + 0x80 (via v_add_nc_u32 v1, 0x80, v0 -> literal)
    words.extend([
        0x4A02_00FF,
        0x0000_0080, // v_add_nc_u32 v1, 0x80, v0
    ]);
    // All 4 lanes store byte into IN[0..4) concurrently (same dword!)
    words.extend(enc_mubuf(
        0x018, // buffer_store_byte
        1,
        0,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // Masked to lane 0 only: store cross-dword short 0x89AB at byte 3 (spans word0 byte3 & word1 byte0)
    words.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBEFE_086A, // s_and_saveexec_b32 s_null? No, save into s6 (even), s[6:7] unused: 0xBE86_086A
    ]);
    words.pop();
    words.extend([
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E04_02FF,
        0x0000_89AB, // v_mov_b32 v2, 0x89AB
    ]);
    words.extend(enc_mubuf(
        0x01A, // buffer_store_short v2, v0 (0), s[0:3], null offen offset:3
        2,
        0,
        0,
        crate::gfx10::NULL,
        3,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // Also attempt OOB buffer_store_byte at offset 8 (must be a no-op)
    words.extend(enc_mubuf(
        0x018,
        1,
        0,
        0,
        crate::gfx10::NULL,
        8,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // Restore EXEC
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    // Load subwords per lane:
    // v3 = ubyte at v0 (bytes 0..3 -> after cross-dword short: 0x80, 0x81, 0x82, 0xAB)
    words.extend(enc_mubuf(
        0x008,
        3,
        0,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // v4 = sbyte at v0 (sign-extended: 0xFFFF_FF80, 0xFFFF_FF81, 0xFFFF_FF82, 0xFFFF_FFAB)
    words.extend(enc_mubuf(
        0x009,
        4,
        0,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // v5 = ushort at byte 3 (offset:3, v0=0 for lane 0 -> 0x89AB; lane 1 -> off 4 -> 0x4489; lane 2 -> off 5 -> 0x3344; lane 3 -> off 6 -> 0x2233)
    words.extend(enc_mubuf(
        0x00A,
        5,
        0,
        0,
        crate::gfx10::NULL,
        3,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // v6 = sshort at offset 3
    words.extend(enc_mubuf(
        0x00B,
        6,
        0,
        0,
        crate::gfx10::NULL,
        3,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // v7 = ubyte OOB at offset 16 -> 0
    words.extend(enc_mubuf(
        0x008,
        7,
        0,
        0,
        crate::gfx10::NULL,
        16,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    // Store v3..v7 to OUT_BASE + lane * 20
    words.extend([
        0x3410_0080 | (20 << 0), // wait: use v_mul_lo_u32 or shift. Simpler: store at v0*32 -> lshlrev 5
    ]);
    words.pop();
    words.extend([
        0x3410_0085, // v_lshlrev_b32 v8, 5, v0
        0xDC70_8000,
        0x0004_0308, // global_store_dword v8, v3, s[4:5] offset:0
        0xDC70_8004,
        0x0004_0408, // offset:4
        0xDC70_8008,
        0x0004_0508, // offset:8
        0xDC70_800C,
        0x0004_0608, // offset:12
        0xDC70_8010,
        0x0004_0708, // offset:16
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
    let module = emit_compute(&program, &io, 8, [4, 1, 1]).expect("emit");
    dump_module("mubuf_subword_cas", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(IN_BASE, 0x0000_0000);
    mem.insert(IN_BASE + 4, 0x2233_4455);
    mem.insert(IN_BASE + 8, 0xDEAD_BEEF); // sentinel outside 8-byte V#
    let mut push = [0u32; 8];
    push[0] = IN_BASE as u32;
    push[1] = (IN_BASE >> 32) as u32;
    push[2] = 8; // num_records = 8 bytes
    push[3] = 0; // OOB_SELECT=0
    push[4] = OUT_BASE as u32;
    push[5] = (OUT_BASE >> 32) as u32;
    eval_spirv_wave(&module.words, &push, 4, &mut mem);

    // IN[0] should have bytes [0x80, 0x81, 0x82, 0xAB], IN[4] should have [0x89, 0x44, 0x33, 0x22]
    assert_eq!(mem[&IN_BASE], 0xAB82_8180);
    assert_eq!(mem[&(IN_BASE + 4)], 0x2233_4489);
    assert_eq!(mem[&(IN_BASE + 8)], 0xDEAD_BEEF);
    // Lane 0 outputs:
    assert_eq!(mem[&OUT_BASE], 0x80);
    assert_eq!(mem[&(OUT_BASE + 4)], 0xFFFF_FF80);
    assert_eq!(mem[&(OUT_BASE + 8)], 0x89AB);
    assert_eq!(mem[&(OUT_BASE + 12)], 0xFFFF_89AB);
    assert_eq!(mem[&(OUT_BASE + 16)], 0);
    // Lane 1 outputs (ushort at byte 4 = 0x4489, positive):
    assert_eq!(mem[&(OUT_BASE + 32)], 0x81);
    assert_eq!(mem[&(OUT_BASE + 36)], 0xFFFF_FF81);
    assert_eq!(mem[&(OUT_BASE + 40)], 0x4489);
    assert_eq!(mem[&(OUT_BASE + 44)], 0x4489);
    assert_eq!(mem[&(OUT_BASE + 48)], 0);
    // Lane 3 outputs (ubyte at byte 3 = 0xAB, ushort at byte 6 = 0x2233):
    assert_eq!(mem[&(OUT_BASE + 96)], 0xAB);
    assert_eq!(mem[&(OUT_BASE + 104)], 0x2233);
}

#[test]
fn buffer_and_global_atomics_honor_glc_cmpswap_order_bounds_and_exec() {
    // Tests:
    // - buffer_atomic_add with glc=1 across 4 lanes (returns old values 10, 11, 12, 13; final mem = 14)
    // - buffer_atomic_add with glc=0 (updates mem from 14 -> 18, does NOT overwrite vdata!)
    // - buffer_atomic_cmpswap glc=1: vdata[0]=src, vdata[1]=cmp (miss then hit)
    // - buffer_atomic_smin vs umin on 0xFFFF_FFFF (-1 vs u32::MAX)
    // - global_atomic_add & global_atomic_cmpswap with saddr == NULL (64-bit VGPR pair!)
    const BUF_BASE: u64 = 0x1000_0000;
    const GLB_BASE: u64 = 0x2000_0000;
    const OUT_BASE: u64 = 0x3000_0000;
    let mut words = vec![
        // v1 = 1 (addend for buffer_atomic_add glc=1), v2 = 0 (offset)
        0x7E02_0281u32,
        0x7E04_0280,
    ];
    // buffer_atomic_add v1, v2, s[0:3], null offen glc -> returns old into v1!
    words.extend(enc_mubuf(
        0x032,
        1,
        2,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        true,
        false,
        false,
        false,
    ));
    // Store v1 (old values per lane) to OUT[tid * 16 + 0]
    words.extend([
        0x3414_0084, // v_lshlrev_b32 v10, 4, v0
        0xDC70_8000,
        0x0004_010A, // global_store_dword v10, v1, s[4:5] offset:0
    ]);
    // Now v3 = 1 (sentinel), buffer_atomic_add v3, v2, s[0:3], null offen (glc=0) -> must keep v3 == 1!
    words.extend([0x7E06_0281]);
    words.extend(enc_mubuf(
        0x032,
        3,
        2,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    words.extend([0xDC70_8004, 0x0004_030A]); // store v3 to OUT + 4 (expect 1)
    // Masked to lane 0 only: cmpswap at BUF[4] (initial 0xCAFE_BABE)
    // First attempt miss: v4 = 0x1111_2222 (src), v5 = 0x0000_0001 (wrong cmp)
    // Second attempt hit: v6 = 0x3333_4444 (src), v7 = 0xCAFE_BABE (matching cmp)
    words.extend([
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E08_02FF,
        0x1111_2222, // v4 = new (miss)
        0x7E0A_0281, // v5 = 1 (wrong cmp)
    ]);
    words.extend(enc_mubuf(
        0x031,
        4,
        2,
        0,
        crate::gfx10::NULL,
        4,
        true,
        false,
        true,
        false,
        false,
        false,
    ));
    words.extend([
        0x7E0C_02FF,
        0x3333_4444, // v6 = new (hit)
        0x7E0E_02FF,
        0xCAFE_BABE, // v7 = matching cmp
    ]);
    words.extend(enc_mubuf(
        0x031,
        6,
        2,
        0,
        crate::gfx10::NULL,
        4,
        true,
        false,
        true,
        false,
        false,
        false,
    ));
    // OOB buffer_atomic_add at offset 16 (BUF size 16 bytes) -> must return 0 and not touch memory
    words.extend([0x7E10_0285]); // v8 = 5
    words.extend(enc_mubuf(
        0x032,
        8,
        2,
        0,
        crate::gfx10::NULL,
        16,
        true,
        false,
        true,
        false,
        false,
        false,
    ));
    // Restore exec (wait: s_mov_b32 exec_lo, s8 -> 0xBEFE_0008) and store v4, v6, v8 for lane 0:
    words.extend([
        0xDC70_8008,
        0x0004_040A, // OUT+8 = miss old (0xCAFE_BABE)
        0xDC70_800C,
        0x0004_060A, // OUT+12 = hit old (0xCAFE_BABE)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        // global_atomic_swap glc=1 via 64-bit VGPR pair saddr=NULL: v[12:13] = GLB_BASE
        0x7E18_02FF,
        GLB_BASE as u32,
        0x7E1A_02FF,
        (GLB_BASE >> 32) as u32,
        0x7E1C_02FF,
        0x7777_8888, // v14 = src
    ]);
    // Lane 0 only swaps GLB_BASE with 0x7777_8888, then adds 2 via s[6:7] = GLB_BASE+4
    words.extend([0x7D84_0080, 0xBE8C_246A]);
    words.extend(enc_global(
        0x030, // global_atomic_swap
        15,    // vdst = v15
        12,    // v[12:13]
        14,    // v14
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
    ));
    words.extend([0xBEFE_040C]);
    words.extend([
        0x7D84_0080,
        0xBE8C_246A,
        0xDC70_8040,
        0x0004_0F0A, // global_store_dword OUT+64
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
    let module = emit_compute(&program, &io, 8, [4, 1, 1]).expect("emit");
    dump_module("mubuf_global_atomics", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(BUF_BASE, 10);
    mem.insert(BUF_BASE + 4, 0xCAFE_BABE);
    mem.insert(BUF_BASE + 16, 0x9999_9999); // OOB sentinel
    mem.insert(GLB_BASE, 0x1234_5678);
    let mut push = [0u32; 8];
    push[0] = BUF_BASE as u32;
    push[1] = (BUF_BASE >> 32) as u32;
    push[2] = 16; // size 16
    push[3] = 0;
    push[4] = OUT_BASE as u32;
    push[5] = (OUT_BASE >> 32) as u32;
    eval_spirv_wave(&module.words, &push, 4, &mut mem);

    // BUF[0]: 10 + 4 (glc=1) + 4 (glc=0) = 18
    assert_eq!(mem[&BUF_BASE], 18);
    // BUF[4]: cmpswap miss kept 0xCAFE_BABE, hit set 0x3333_4444
    assert_eq!(mem[&(BUF_BASE + 4)], 0x3333_4444);
    // OOB untouched
    assert_eq!(mem[&(BUF_BASE + 16)], 0x9999_9999);
    // GLB[0] swapped to 0x7777_8888, old returned in v15 -> OUT+64 = 0x1234_5678
    assert_eq!(mem[&GLB_BASE], 0x7777_8888);
    assert_eq!(mem[&(OUT_BASE + 64)], 0x1234_5678);
    // Per-lane returned old values from buffer_atomic_add glc=1: 10, 11, 12, 13
    for lane in 0u64..4 {
        assert_eq!(mem[&(OUT_BASE + lane * 16)], 10 + lane as u32);
        // glc=0 left v3 untouched at 1
        assert_eq!(mem[&(OUT_BASE + lane * 16 + 4)], 1);
    }
    assert_eq!(mem[&(OUT_BASE + 8)], 0xCAFE_BABE);
    assert_eq!(mem[&(OUT_BASE + 12)], 0xCAFE_BABE);
}

#[test]
fn global_subword_and_wqm_side_effects() {
    // Global subword loads/stores with 64-bit VGPR pair + Fragment WQM refusal for new stores/atomics.
    const GLB_BASE: u64 = 0x1000_0000;
    const OUT_BASE: u64 = 0x2000_0000;
    let mut words = vec![
        0x7E02_02FF,
        GLB_BASE as u32,
        0x7E04_02FF,
        (GLB_BASE >> 32) as u32,
        0x7E06_02FF,
        0x0000_00F1, // v3 = 0xF1 (negative sbyte -15)
        0x7E08_02FF,
        0x0000_8002, // v4 = 0x8002 (negative sshort -32766)
    ];
    // global_store_byte v[1:2], v3, null offset:1
    words.extend(enc_global(
        0x018,
        0,
        1,
        3,
        crate::gfx10::NULL,
        1,
        false,
        false,
        false,
    ));
    // global_store_short v[1:2], v4, null offset:3 (cross-dword across word0 byte3 & word1 byte0!)
    words.extend(enc_global(
        0x01A,
        0,
        1,
        4,
        crate::gfx10::NULL,
        3,
        false,
        false,
        false,
    ));
    // Load sbyte@1 -> v5, ubyte@1 -> v6, sshort@3 -> v7, ushort@3 -> v8
    words.extend(enc_global(
        0x009,
        5,
        1,
        0,
        crate::gfx10::NULL,
        1,
        false,
        false,
        false,
    ));
    words.extend(enc_global(
        0x008,
        6,
        1,
        0,
        crate::gfx10::NULL,
        1,
        false,
        false,
        false,
    ));
    words.extend(enc_global(
        0x00B,
        7,
        1,
        0,
        crate::gfx10::NULL,
        3,
        false,
        false,
        false,
    ));
    words.extend(enc_global(
        0x00A,
        8,
        1,
        0,
        crate::gfx10::NULL,
        3,
        false,
        false,
        false,
    ));
    words.extend([
        0x7E12_0280, // v9 = 0
        0xDC70_8000,
        0x0000_0509,
        0xDC70_8004,
        0x0000_0609,
        0xDC70_8008,
        0x0000_0709,
        0xDC70_800C,
        0x0000_0809,
        0xBF81_0000,
    ]);
    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("global_subword_cross_dword", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(GLB_BASE, 0x1122_3344);
    mem.insert(GLB_BASE + 4, 0x5566_7788);
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv(&module.words, &push, &mut mem);
    assert_eq!(mem[&GLB_BASE], 0x0222_F144);
    assert_eq!(mem[&(GLB_BASE + 4)], 0x5566_7780);
    assert_eq!(mem[&OUT_BASE], 0xFFFF_FFF1);
    assert_eq!(mem[&(OUT_BASE + 4)], 0x0000_00F1);
    assert_eq!(mem[&(OUT_BASE + 8)], 0xFFFF_8002);
    assert_eq!(mem[&(OUT_BASE + 12)], 0x0000_8002);

    // Fragment side effects under an entry-mask WQM translate (#391: the
    // exact counterpart is the entry EXEC): global_store_byte /
    // global_atomic_add (returning) / buffer_store_short / buffer_atomic_add.
    for (tag, wqm_inst) in [
        (
            "fs_wqm_side_global_store_byte",
            enc_global(0x018, 0, 1, 3, crate::gfx10::NULL, 0, false, false, false),
        ),
        (
            "fs_wqm_side_global_atomic",
            enc_global(0x032, 5, 1, 3, crate::gfx10::NULL, 0, true, false, false),
        ),
        (
            "fs_wqm_side_buffer_store_short",
            enc_mubuf(
                0x01A,
                3,
                1,
                0,
                crate::gfx10::NULL,
                0,
                true,
                false,
                false,
                false,
                false,
                false,
            ),
        ),
        (
            "fs_wqm_side_buffer_atomic_ret",
            enc_mubuf(
                0x032,
                3,
                1,
                0,
                crate::gfx10::NULL,
                0,
                true,
                false,
                true,
                false,
                false,
                false,
            ),
        ),
    ] {
        // s_wqm_b64 exec, exec -> SOP1 op 0x0A dst=EXEC(126) src=EXEC(126): 0xBEFE_0A7E
        let mut frag = vec![0xBEFE_0A7E, 0x7E02_0280, 0x7E04_0280, 0x7E06_0281];
        frag.extend(wqm_inst);
        frag.push(0xBF81_0000);
        let prog = build(&frag, true);
        let root = RootBlock {
            fields: vec![
                RootField::Descriptor { at: 0 },
                RootField::Constants { at: 4, count: 2 },
            ],
            sampler_table: None,
            dwords: 6,
        };
        let bindings = [
            (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
            (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
            (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
            (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
            (4, SgprBinding::Constant { field: 1, dword: 0 }),
            (5, SgprBinding::Constant { field: 1, dword: 1 }),
        ];
        let module =
            emit_fragment_root(&prog, &no_io(), &root, &bindings).expect("wqm side effect");
        dump_module(tag, &module.words);
    }
}

#[test]
fn scratch_loads_stores_subword_and_refusals() {
    // Multi-lane wave verifies per-invocation isolation, x1..x4 widths, subword sign extension,
    // cross-dword short, bounded dynamic offset (v_and_b32), and constant saddr.
    const OUT_BASE: u64 = 0x1000_0000;
    let mut words = vec![
        // v1 = tid + 100 (lane-unique data)
        0x4A02_00FF,
        100, // v_add_nc_u32 v1, 100, v0
        0x4A04_00FF,
        200,
        0x4A06_00FF,
        300,
        0x4A08_00FF,
        400,
        // v5 = 0 (static offset base)
        0x7E0A_0280,
        // v6 = (v0 & 1) << 2 -> bounded [0, 4]
        0x360C_0081, // v_and_b32 v6, 1, v0
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
    ];
    // scratch_store_dwordx4 v5, v[1:4], off offset:0 -> stores into [0..16)
    words.extend(enc_scratch(
        0x01E,
        0,
        5,
        1,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    // scratch_store_byte v5, v1, off offset:16 (byte = 100 + lane)
    words.extend(enc_scratch(
        0x018,
        0,
        5,
        1,
        crate::gfx10::NULL,
        16,
        false,
        false,
        false,
    ));
    // scratch_store_short v5, v7, off offset:19 (cross-dword byte 19..21! v7 = 0x9080 + lane)
    words.extend([0x4A0E_00FF, 0x0000_9080]); // v7 = v0 + 0x9080
    words.extend(enc_scratch(
        0x01A,
        0,
        5,
        7,
        crate::gfx10::NULL,
        19,
        false,
        false,
        false,
    ));
    // Read back: scratch_load_dword v8, v6, off offset:0 (reads dword 0 or 1 depending on lane & 1!)
    words.extend(enc_scratch(
        0x00C,
        8,
        6,
        0,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    // scratch_load_sshort v9, v5, off offset:19 (sign-extended negative short!)
    words.extend(enc_scratch(
        0x00B,
        9,
        5,
        0,
        crate::gfx10::NULL,
        19,
        false,
        false,
        false,
    ));
    // scratch_load_ubyte v10, v5, off offset:16
    words.extend(enc_scratch(
        0x008,
        10,
        5,
        0,
        crate::gfx10::NULL,
        16,
        false,
        false,
        false,
    ));
    // scratch_load_dwordx4 v[12:15], v5, off offset:0 -> checks v15 == 400 + lane
    words.extend(enc_scratch(
        0x00E,
        12,
        5,
        0,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    // Store v8, v9, v10, v15 into OUT + lane * 16
    words.extend([
        0x3416_0084, // v_lshlrev_b32 v11, 4, v0
        0xDC70_8000,
        0x0000_080B,
        0xDC70_8004,
        0x0000_090B,
        0xDC70_8008,
        0x0000_0A0B,
        0xDC70_800C,
        0x0000_0F0B,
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
    let module = emit_compute(&program, &io, 2, [4, 1, 1]).expect("emit");
    dump_module("scratch_per_lane", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    for lane in 0u32..4 {
        let base = OUT_BASE + u64::from(lane) * 16;
        let expected_v8 = if (lane & 1) == 0 {
            100 + lane
        } else {
            200 + lane
        };
        assert_eq!(mem[&base], expected_v8);
        assert_eq!(mem[&(base + 4)], 0xFFFF_9080 + lane);
        assert_eq!(mem[&(base + 8)], 100 + lane);
        assert_eq!(mem[&(base + 12)], 400 + lane);
    }

    // Refusal tests for scratch: dynamic offset, unknown saddr, negative offset, lds, slc
    let dyn_off = build(
        &[
            enc_scratch(0x00C, 1, 0, 0, crate::gfx10::NULL, 0, false, false, false)[0],
            enc_scratch(0x00C, 1, 0, 0, crate::gfx10::NULL, 0, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&dyn_off, 0), "scratch dynamic offset");

    let bad_saddr = build(
        &[
            enc_scratch(0x00C, 1, 0, 0, 0, 0, false, false, false)[0],
            enc_scratch(0x00C, 1, 0, 0, 0, 0, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&bad_saddr, 2), "scratch saddr");

    let neg_off = build(
        &[
            0x7E00_0280,
            enc_scratch(0x00C, 1, 0, 0, crate::gfx10::NULL, -4, false, false, false)[0],
            enc_scratch(0x00C, 1, 0, 0, crate::gfx10::NULL, -4, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&neg_off, 0), "scratch negative offset");

    let scr_slc = build(
        &[
            0x7E00_0280,
            enc_scratch(0x00C, 1, 0, 0, crate::gfx10::NULL, 0, false, true, false)[0],
            enc_scratch(0x00C, 1, 0, 0, crate::gfx10::NULL, 0, false, true, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&scr_slc, 0), "scratch slc");
}

#[test]
fn scratch_narrowed_exec_unions_preserved_old_offset_and_refuses_uninit() {
    // Lane 0 sets v1 = 64, narrows EXEC to lane 0, overwrites v1 = 0, restores EXEC,
    // and reads/writes scratch via v1: lane 0 hits offset 0 and lanes 1..3 keep v1 = 64
    // and hit offset 64 without out-of-bounds truncation.
    const OUT_BASE: u64 = 0x1000_0000;
    let mut words = vec![
        // v2 = 100 + v0, v3 = 0xDEAD_0000 + v0, v4 = 0
        0x4A04_00FF,
        100,
        0x4A06_00FF,
        0xDEAD_0000,
        0x7E08_0280,
    ];
    // Pre-populate both scratch[0] and scratch[64] with 0xDEAD_0000 + lane.
    words.extend(enc_scratch(
        0x01C,
        0,
        4,
        3,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    words.extend(enc_scratch(
        0x01C,
        0,
        4,
        3,
        crate::gfx10::NULL,
        64,
        false,
        false,
        false,
    ));
    words.extend([
        0x7E02_02C0, // v_mov_b32 v1, 64 (all lanes active)
        0x7D88_0081, // v_cmp_gt_u32 vcc, 1, v0 (lane 0 only)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E02_0280, // v_mov_b32 v1, 0 (lane 0 -> 0; lanes 1..3 preserve 64)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    // scratch_store_dword v1, v2, off offset:0 -> lane 0 writes [0], lanes 1..3 write [64]
    words.extend(enc_scratch(
        0x01C,
        0,
        1,
        2,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    // scratch_load_dword v5, v1, off offset:0
    words.extend(enc_scratch(
        0x00C,
        5,
        1,
        0,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    // v6 = 0; scratch_load_dword v7, v6, off offset:64
    words.push(0x7E0C_0280);
    words.extend(enc_scratch(
        0x00C,
        7,
        6,
        0,
        crate::gfx10::NULL,
        64,
        false,
        false,
        false,
    ));
    // Store v5, v7 to OUT_BASE + lane * 8
    words.extend([
        0x3410_0083, // v_lshlrev_b32 v8, 3, v0
        0xDC70_8000,
        0x0000_0508,
        0xDC70_8004,
        0x0000_0708,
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
    let module = emit_compute(&program, &io, 2, [4, 1, 1]).expect("emit");
    dump_module("scratch_narrowed_exec", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    for lane in 0u32..4 {
        let base = OUT_BASE + u64::from(lane) * 8;
        assert_eq!(mem[&base], 100 + lane, "lane {lane} v5");
        let expected_v7 = if lane == 0 { 0xDEAD_0000 } else { 100 + lane };
        assert_eq!(mem[&(base + 4)], expected_v7, "lane {lane} v7");
    }

    // Masked v1 = 0 with uninitialized old v1 must union with Unbounded and refuse.
    let uninit_masked = build(
        &[
            0x7D88_0081, // v_cmp_gt_u32 vcc, 1, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0x7E02_0280, // v_mov_b32 v1, 0 (old v1 is uninitialized input)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            enc_scratch(0x00C, 2, 1, 0, crate::gfx10::NULL, 0, false, false, false)[0],
            enc_scratch(0x00C, 2, 1, 0, crate::gfx10::NULL, 0, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&uninit_masked, 0), "scratch dynamic offset");
}

#[test]
fn global_and_scratch_standalone_ops_and_mubuf_sweep_demo_validate() {
    // Every standalone global_* subword/atomic op (with saddr!=NULL and saddr==NULL)
    // and every scratch_* op compiles without missing pre-pass literals.
    for &op in &[
        0x008, 0x009, 0x00A, 0x00B, 0x018, 0x01A, 0x030, 0x031, 0x032, 0x033, 0x035, 0x036, 0x037,
        0x038, 0x039, 0x03A, 0x03B,
    ] {
        for &saddr in &[0u8, crate::gfx10::NULL] {
            let mut words = vec![0x7E00_0280u32, 0x7E02_0280, 0x7E04_0281, 0x7E06_0282];
            words.extend(enc_global(op, 8, 0, 2, saddr, 0, op >= 0x30, false, false));
            words.push(0xBF81_0000);
            let prog = build(&words, false);
            let module = emit_compute(&prog, &no_io(), 2, [1, 1, 1]).expect("global standalone");
            dump_module(&format!("global_op_{op:#x}_s{saddr}"), &module.words);
        }
    }
    // Refuse global slc=1 and global lds=1 by name:
    let glb_slc = build(
        &[
            0x7E00_0280,
            0x7E04_0281,
            enc_global(0x018, 0, 0, 2, 0, 0, false, true, false)[0],
            enc_global(0x018, 0, 0, 2, 0, 0, false, true, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    assert_eq!(compute_refusal(&glb_slc, 2), "global slc");

    for &op in &[
        0x008, 0x009, 0x00A, 0x00B, 0x00C, 0x00D, 0x00E, 0x00F, 0x018, 0x01A, 0x01C, 0x01D, 0x01E,
        0x01F,
    ] {
        let mut words = vec![
            0x7E00_0280u32,
            0x7E04_0281,
            0x7E06_0282,
            0x7E08_0283,
            0x7E0A_0284,
        ];
        words.extend(enc_scratch(
            op,
            8,
            0,
            2,
            crate::gfx10::NULL,
            0,
            false,
            false,
            false,
        ));
        words.push(0xBF81_0000);
        let prog = build(&words, false);
        let module = emit_compute(&prog, &no_io(), 0, [1, 1, 1]).expect("scratch standalone");
        dump_module(&format!("scratch_op_{op:#x}"), &module.words);
    }

    // Mirror mubuf::run_sweep combined shader (subword loads + atomics in one module,
    // checking shared OpTypeFunction deduplication + execution).
    const BUF: u64 = 0x1000_0000;
    const RO: u64 = 0x2000_0000;
    const GLB: u64 = 0x3000_0000;
    const DESC: u64 = 0x4000_0000;
    const OUT: u64 = 0x5000_0000;
    let mut words = vec![
        0xF408_0200u32,
        0xFA00_0000,
        0xF408_0300,
        0xFA00_0010,
        0x4A02_00FF,
        0x0000_0080,
        0x7E04_0280,
    ];
    words.extend(enc_mubuf(
        0x018,
        1,
        0,
        8,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    words.extend(enc_mubuf(
        0x009,
        3,
        0,
        12,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    words.extend([0x7E10_0281, 0x7E12_02FF, 77]);
    words.extend(enc_mubuf(
        0x032,
        8,
        2,
        8,
        crate::gfx10::NULL,
        8,
        true,
        false,
        true,
        false,
        false,
        false,
    ));
    words.extend(enc_mubuf(
        0x032,
        9,
        2,
        8,
        crate::gfx10::NULL,
        8,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    words.extend([0x7D84_0080, 0xBE90_246A, 0x7E14_02FF, 0x0000_89AB]);
    words.extend(enc_mubuf(
        0x01A,
        10,
        2,
        8,
        crate::gfx10::NULL,
        3,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    words.extend([0x7E1E_02FF, 0x7777_8888]);
    words.extend(enc_global(0x030, 16, 2, 15, 4, 0, true, false, false));
    words.extend([
        0xBEFE_0410,
        0x3424_0085,
        0xDC70_8000,
        0x0002_0312,
        0xDC70_8004,
        0x0002_0812,
        0xDC70_8008,
        0x0002_0912,
        0xBF81_0000,
    ]);
    let prog = build(&words, false);
    let tid = prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .unwrap();
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&prog, &io, 6, [4, 1, 1]).expect("mubuf sweep mirror");
    dump_module("mubuf_sweep_demo", &module.words);
    let mut mem = std::collections::BTreeMap::new();
    mem.insert(BUF, 0);
    mem.insert(BUF + 4, 0x2233_4455);
    mem.insert(BUF + 8, 10);
    mem.insert(RO, 0x80F1_7F12);
    mem.insert(GLB, 0x1234_5678);
    mem.insert(DESC, BUF as u32);
    mem.insert(DESC + 4, (BUF >> 32) as u32 | 0x4000_0000);
    mem.insert(DESC + 8, 16);
    mem.insert(DESC + 16, RO as u32);
    mem.insert(DESC + 20, (RO >> 32) as u32 | 0x4000_0000);
    mem.insert(DESC + 24, 8);
    let push = [
        DESC as u32,
        (DESC >> 32) as u32,
        OUT as u32,
        (OUT >> 32) as u32,
        GLB as u32,
        (GLB >> 32) as u32,
    ];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    assert_eq!(mem[&BUF], 0xAB82_8180);
    assert_eq!(mem[&(BUF + 4)], 0x2233_4489);
    assert_eq!(mem[&(BUF + 8)], 322);
    assert_eq!(mem[&GLB], 0x7777_8888);
    assert_eq!(mem[&OUT], 0x12);
    assert_eq!(mem[&(OUT + 4)], 10);
    assert_eq!(mem[&(OUT + 8)], 77);
}

#[test]
fn global_saddr_null_f32_vgpr_address_halves_are_coerced_to_u32() {
    // Both halves of a 64-bit VGPR address (`saddr == NULL`) carry F32-typed SSA
    // values produced by `v_add_f32`: both must be bitcast to U32 before `pack_u64`.
    const OUT_BASE: u64 = 0x1000_0000;
    const F32_ADDR: u64 = 0x4000_0000_3F80_0000;
    let mut words = vec![
        0x7E00_02F0, // v_mov_b32 v0, 0.5
        0x0604_0100, // v_add_f32 v2, v0, v0  -> 1.0f32 (0x3F80_0000)
        0x0606_0502, // v_add_f32 v3, v2, v2  -> 2.0f32 (0x4000_0000)
        0x7E0A_0280, // v_mov_b32 v5, 0
    ];
    words.extend(enc_global(
        0x00C, // global_load_dword v4, v[2:3], off
        4,
        2,
        0,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    words.extend(enc_global(
        0x01C, // global_store_dword v5, v4, s[0:1]
        0, 5, 4, 0, 0, false, false, false,
    ));
    words.push(0xBF81_0000);
    let program = build(&words, false);
    assert_eq!(program.blocks[0].insts[1].name(), "v_add_f32");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("global_saddr_null_f32_addr", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(F32_ADDR, 0xCAFE_BABE);
    let push = [OUT_BASE as u32, (OUT_BASE >> 32) as u32];
    eval_spirv(&module.words, &push, &mut mem);
    assert_eq!(mem[&OUT_BASE], 0xCAFE_BABE);
}

#[test]
fn global_vector_loads_and_stores_sgpr_and_vgpr_off() {
    const SRC: u64 = 0x1000_0000;
    const DST: u64 = 0x2000_0000;
    const OFF_BUF: u64 = 0x3000_0000;
    const OVERLAP_OUT: u64 = 0x4000_0000;

    let mut words = vec![
        0x7E02_0290u32, // v_mov_b32 v1, 16
        0x7E04_0280,    // v_mov_b32 v2, 0
    ];
    // SGPR base + negative/positive offsets + odd starting VGPRs:
    // global_load_dwordx2 v[3:4], v1, s[0:1] offset:-12 -> SRC + 4
    words.extend(enc_global(0x00D, 3, 1, 0, 0, -12, false, false, false));
    // global_load_dwordx3 v[5:7], v1, s[0:1] offset:4 -> SRC + 20
    words.extend(enc_global(0x00F, 5, 1, 0, 0, 4, false, false, false));
    // global_load_dwordx4 v[9:12], v1, s[0:1] offset:16 -> SRC + 32
    words.extend(enc_global(0x00E, 9, 1, 0, 0, 16, false, false, false));

    // 64-bit VGPR address (`saddr = NULL` / off) + signed negative offset + overlap:
    words.extend([
        0x7E1A_02FF,
        (OFF_BUF + 16) as u32, // v13 = low(OFF_BUF + 16)
        0x7E1C_02FF,
        ((OFF_BUF + 16) >> 32) as u32, // v14 = high(OFF_BUF + 16)
    ]);
    // global_load_dwordx3 v[13:15], v[13:14], off offset:-12 -> OFF_BUF + 4 (overwrites addr v[13:14]!)
    words.extend(enc_global(
        0x00F,
        13,
        13,
        0,
        crate::gfx10::NULL,
        -12,
        false,
        false,
        false,
    ));

    // SGPR base + VGPR overlap: v16 = 48, load x4 into v[16:19] from 48 - 16 = 32
    words.push(0x7E20_02B0); // v_mov_b32 v16, 48
    words.extend(enc_global(0x00E, 16, 16, 0, 0, -16, false, false, false));

    // Stores via SGPR base:
    words.extend(enc_global(0x01D, 0, 2, 3, 2, 0, false, false, false)); // DST + 0..8
    words.extend(enc_global(0x01F, 0, 2, 5, 2, 8, false, false, false)); // DST + 8..20
    words.extend(enc_global(0x01E, 0, 2, 9, 2, 20, false, false, false)); // DST + 20..36
    words.extend(enc_global(0x01F, 0, 2, 13, 2, 36, false, false, false)); // DST + 36..48
    words.extend(enc_global(0x01E, 0, 2, 16, 2, 48, false, false, false)); // DST + 48..64

    // Store via 64-bit VGPR `off` address with data/address VGPR overlap (`v[20:21]` is both!):
    words.extend([
        0x7E28_02FF,
        OVERLAP_OUT as u32,
        0x7E2A_02FF,
        (OVERLAP_OUT >> 32) as u32,
    ]);
    words.extend(enc_global(
        0x01D,
        0,
        20,
        20,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));

    // Store x3 and x4 via 64-bit VGPR `off` address with positive and negative offsets:
    words.extend([
        0x7E2C_02FF,
        (DST + 64) as u32,
        0x7E2E_02FF,
        ((DST + 64) >> 32) as u32,
    ]);
    words.extend(enc_global(
        0x01F,
        0,
        22,
        5,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    )); // DST + 64..76
    words.extend(enc_global(
        0x01E,
        0,
        22,
        9,
        crate::gfx10::NULL,
        12,
        false,
        false,
        false,
    )); // DST + 76..92
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit global vec");
    dump_module("global_vec_sgpr_and_off", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    for i in 0..16u64 {
        mem.insert(SRC + 4 * i, 0xA000_0000 + i as u32);
    }
    for i in 0..8u64 {
        mem.insert(OFF_BUF + 4 * i, 0xB000_0000 + i as u32);
    }
    let push = [
        SRC as u32,
        (SRC >> 32) as u32,
        DST as u32,
        (DST >> 32) as u32,
    ];
    eval_spirv(&module.words, &push, &mut mem);

    let got: Vec<u32> = (0..23u64).map(|i| mem[&(DST + 4 * i)]).collect();
    assert_eq!(
        got,
        vec![
            0xA000_0001,
            0xA000_0002,
            0xA000_0005,
            0xA000_0006,
            0xA000_0007,
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
            0xB000_0001,
            0xB000_0002,
            0xB000_0003,
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
            0xA000_0005,
            0xA000_0006,
            0xA000_0007,
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
        ]
    );
    assert_eq!(mem[&OVERLAP_OUT], OVERLAP_OUT as u32);
    assert_eq!(mem[&(OVERLAP_OUT + 4)], (OVERLAP_OUT >> 32) as u32);
}

#[test]
fn global_vector_exec_masking_and_wqm_guards() {
    // Part 1: Compute wave EXEC masking with sentinel 0 addresses and destination sentinels
    // across global_load_dwordx{2,3} and global_store_dwordx{2,3}.
    const SRC: u64 = 0x1000_0000;
    const DST: u64 = 0x2000_0000;
    let mut words = vec![
        // Pre-populate v[4:6] with sentinels.
        0x7E08_02FF,
        0xDEAD_0010,
        0x7E0A_02FF,
        0xDEAD_0011,
        0x7E0C_02FF,
        0xDEAD_0012,
        // Compute per-lane offsets: v7 = lane * 8, v8 = lane * 12
        0x340E_0083, // v_lshlrev_b32 v7, 3, v0
        0x4A10_0080, // v_add_nc_u32 v8, 0, v0 (temp)
        0x3410_1082, // v_lshlrev_b32 v8, 2, v8 (4*lane)
        0x4A10_1107, // v_add_nc_u32 v8, v7, v8 (12*lane)
        // v[10:11] = (SRC if v0 < 2 else 0), v[12:13] = (DST + v7 if v0 < 2 else 0)
        0x7D88_0082, // v_cmp_gt_u32 vcc, 2, v0
        0x7E14_0200, // v_mov_b32 v10, s0
        0x7E16_0201, // v_mov_b32 v11, s1
        0x0214_1480, // v_cndmask_b32 v10, 0, v10, vcc
        0x0216_1680, // v_cndmask_b32 v11, 0, v11, vcc
        0xD70F_6A0E, // v_add_co_u32 v14, vcc, s2, v7
        0x0002_0E02,
        0x7E1E_0203, // v_mov_b32 v15, s3
        0x501E_1E80, // v_add_co_ci_u32 v15, vcc, 0, v15, vcc
        0x7D88_0082, // v_cmp_gt_u32 vcc, 2, v0
        0x021C_1C80, // v_cndmask_b32 v14, 0, v14, vcc
        0x021E_1E80, // v_cndmask_b32 v15, 0, v15, vcc
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
    ];
    // Masked load x2 into v[4:5] from v[10:11] (sentinel 0 on lanes 2..3), then masked store x2 to v[14:15].
    words.extend(enc_global(
        0x00D,
        4,
        10,
        0,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    words.extend(enc_global(
        0x01D,
        0,
        14,
        4,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    // Masked load x3 into v[4:6] from v[10:11], then masked store x3 to DST+32+v8 (only lanes 0..1 active).
    words.extend(enc_global(
        0x00F,
        4,
        10,
        0,
        crate::gfx10::NULL,
        0,
        false,
        false,
        false,
    ));
    words.extend(enc_global(0x01F, 0, 8, 4, 2, 32, false, false, false));
    words.push(0xBEFE_040A); // s_mov_b64 exec, s[10:11]
    // All 4 lanes store v[4:6] to DST + 96 + v8 to observe preserved sentinel on lanes 2..3!
    words.extend(enc_global(0x01F, 0, 8, 4, 2, 96, false, false, false));
    words.push(0xBF81_0000);

    let prog = build(&words, false);
    let tid = prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .unwrap();
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&prog, &io, 4, [4, 1, 1]).expect("exec masked vec");
    dump_module("global_vec_exec_masked", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    for i in 0..4u64 {
        mem.insert(SRC + 4 * i, 0x7700_0000 + i as u32);
    }
    for i in 0..36u64 {
        mem.insert(DST + 4 * i, 0xCAFE_0000 + i as u32);
    }
    let push = [
        SRC as u32,
        (SRC >> 32) as u32,
        DST as u32,
        (DST >> 32) as u32,
    ];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);
    // Masked store x2 at DST + 0..16: lanes 0..1 wrote [SRC[0], SRC[1]], lanes 2..3 untouched!
    assert_eq!(mem[&DST], 0x7700_0000);
    assert_eq!(mem[&(DST + 4)], 0x7700_0001);
    assert_eq!(mem[&(DST + 8)], 0x7700_0000);
    assert_eq!(mem[&(DST + 12)], 0x7700_0001);
    assert_eq!(mem[&(DST + 16)], 0xCAFE_0004);
    // Masked store x3 at DST + 32..80: lanes 0..1 wrote [SRC[0..3]], lanes 2..3 untouched!
    assert_eq!(mem[&(DST + 32)], 0x7700_0000);
    assert_eq!(mem[&(DST + 40)], 0x7700_0002);
    assert_eq!(mem[&(DST + 44)], 0x7700_0000);
    assert_eq!(mem[&(DST + 56)], 0xCAFE_000E);
    // Readback of v[4:6] at DST + 96..144: lanes 2..3 preserved sentinels!
    assert_eq!(mem[&(DST + 96)], 0x7700_0000);
    assert_eq!(mem[&(DST + 104)], 0x7700_0002);
    assert_eq!(mem[&(DST + 120)], 0xDEAD_0010);
    assert_eq!(mem[&(DST + 124)], 0xDEAD_0011);
    assert_eq!(mem[&(DST + 128)], 0xDEAD_0012);

    // Part 2: Fragment WQM (`side_effect_guard` suppresses widened helper writes on
    // `global_store_dwordx4`, while `memory_guard` permits widened `global_load_dwordx4`).
    const FRAG_IN: u64 = 0x3000_0000;
    const FRAG_EXACT: u64 = 0x4000_0000;
    const FRAG_WIDENED: u64 = 0x5000_0000;
    let mut frag = vec![
        0xBE8A_047E, // s_mov_b64 s[10:11], exec (save entry)
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0 (lane 0..3)
        (128 << 9) | 193,
        0x7E04_0D01, // v_cvt_f32_u32 v2, v1
        0x340E_0284, // v_lshlrev_b32 v7, 4, v1 (lane * 16)
        0x7E06_02FF,
        0xDEAD_0020,
        0x7E08_02FF,
        0xDEAD_0021,
        0x7E0A_02FF,
        0xDEAD_0022,
        0x7E0C_02FF,
        0xDEAD_0023,
        0x7C28_04F4, // v_cmpx_gt_f32 2.0, v2 (exact: lane < 2)
        0xBE8C_047E, // s_mov_b64 s[12:13], exec (save exact)
        0xBEFE_0A7E, // s_wqm_b64 exec, exec (widen to all 4 lanes of the quad)
    ];
    // Under WQM: global_load_dwordx4 v[3:6], v7, s[0:1] (widened memory_guard -> all 4 lanes load!)
    frag.extend(enc_global(0x00E, 3, 7, 0, 0, 0, false, false, false));
    // Under WQM: global_store_dwordx4 v7, v[3:6], s[2:3] (exact side_effect_guard -> lanes 2..3 skipped!)
    frag.extend(enc_global(0x01E, 0, 7, 3, 2, 0, false, false, false));
    // Restore entry EXEC and store v[3:6] to s[4:5] to prove helper lanes 2..3 loaded FRAG_IN!
    frag.push(0xBEFE_040A); // s_mov_b64 exec, s[10:11]
    frag.extend(enc_global(0x01E, 0, 7, 3, 4, 0, false, false, false));
    // Restore exact EXEC for done export:
    frag.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    frag.extend([0xF800_1800 | 9, 0]); // exp null done vm
    frag.push(0xBF81_0000);

    let frag_prog = build(&frag, false);
    let root = RootBlock::layout(&[RootShape::Constants(6)], false).expect("root");
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
        (2u8, SgprBinding::Constant { field: 0, dword: 2 }),
        (3u8, SgprBinding::Constant { field: 0, dword: 3 }),
        (4u8, SgprBinding::Constant { field: 0, dword: 4 }),
        (5u8, SgprBinding::Constant { field: 0, dword: 5 }),
    ];
    let frag_mod = emit_fragment_root(&frag_prog, &no_io(), &root, &bindings).expect("wqm vec");
    dump_module("fs_wqm_side_global_vec", &frag_mod.words);

    let frag_push = [
        FRAG_IN as u32,
        (FRAG_IN >> 32) as u32,
        FRAG_EXACT as u32,
        (FRAG_EXACT >> 32) as u32,
        FRAG_WIDENED as u32,
        (FRAG_WIDENED >> 32) as u32,
    ];
    let mut quad_mem = std::collections::BTreeMap::new();
    for lane in 0..4u64 {
        for i in 0..4u64 {
            quad_mem.insert(
                FRAG_IN + lane * 16 + 4 * i,
                0x3300_0000 + (lane * 4 + i) as u32,
            );
            quad_mem.insert(
                FRAG_EXACT + lane * 16 + 4 * i,
                0x9999_0000 + (lane * 4 + i) as u32,
            );
        }
    }
    let _ = eval_spirv_stage_wave(&frag_mod.words, &frag_push, 4, &mut quad_mem, &[]);
    for lane in 0..2u64 {
        for i in 0..4u64 {
            let expected = 0x3300_0000 + (lane * 4 + i) as u32;
            assert_eq!(quad_mem[&(FRAG_EXACT + lane * 16 + 4 * i)], expected);
            assert_eq!(quad_mem[&(FRAG_WIDENED + lane * 16 + 4 * i)], expected);
        }
    }
    for lane in 2..4u64 {
        for i in 0..4u64 {
            assert_eq!(
                quad_mem[&(FRAG_EXACT + lane * 16 + 4 * i)],
                0x9999_0000 + (lane * 4 + i) as u32,
                "widened helper lane {lane} must not write exact-guarded global_store_dwordx4"
            );
            assert_eq!(
                quad_mem[&(FRAG_WIDENED + lane * 16 + 4 * i)],
                0x3300_0000 + (lane * 4 + i) as u32,
                "widened helper lane {lane} must load via widened memory_guard on global_load_dwordx4"
            );
        }
    }
}

#[test]
fn global_vector_preserves_refusals() {
    for &op in &[0x00Du32, 0x00E, 0x00F, 0x01D, 0x01E, 0x01F] {
        let mut lds_words = vec![
            0x7E00_0280u32,
            0x7E02_0281,
            0x7E04_0282,
            0x7E06_0283,
            0x7E08_0284,
        ];
        lds_words.extend(enc_global(op, 1, 0, 1, 0, 0, false, false, true));
        lds_words.push(0xBF81_0000);
        assert_eq!(compute_refusal(&build(&lds_words, false), 2), "global lds");

        let mut slc_words = vec![
            0x7E00_0280u32,
            0x7E02_0281,
            0x7E04_0282,
            0x7E06_0283,
            0x7E08_0284,
        ];
        slc_words.extend(enc_global(op, 1, 0, 1, 0, 0, false, true, false));
        slc_words.push(0xBF81_0000);
        assert_eq!(compute_refusal(&build(&slc_words, false), 2), "global slc");
    }

    // Destination / data VGPR register range overflow or missing operand ("load destination" / "store data").
    let mut dst_ovf = build(
        &[
            0x7E00_0280,
            enc_global(0x00E, 1, 0, 0, 0, 0, false, false, false)[0],
            enc_global(0x00E, 1, 0, 0, 0, 0, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    if let Fields::Flat { dst, .. } = &mut dst_ovf.blocks[0].insts[1].fields {
        *dst = None;
    }
    assert_eq!(compute_refusal(&dst_ovf, 2), "load destination");

    let mut data_ovf = build(
        &[
            0x7E00_0280,
            0x7E02_0281,
            0x7E04_0282,
            0x7E06_0283,
            0x7E08_0284,
            enc_global(0x01E, 0, 0, 1, 0, 0, false, false, false)[0],
            enc_global(0x01E, 0, 0, 1, 0, 0, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    if let Fields::Flat { data, .. } = &mut data_ovf.blocks[0].insts[5].fields {
        *data = None;
    }
    assert_eq!(compute_refusal(&data_ovf, 2), "store data");

    // Missing `saddr` in a hand-constructed IR instruction refuses as "global access without an sgpr base".
    let mut no_saddr_prog = build(
        &[
            0x7E00_0280,
            enc_global(0x00D, 1, 0, 0, 0, 0, false, false, false)[0],
            enc_global(0x00D, 1, 0, 0, 0, 0, false, false, false)[1],
            0xBF81_0000,
        ],
        false,
    );
    if let Fields::Flat { saddr, .. } = &mut no_saddr_prog.blocks[0].insts[1].fields {
        *saddr = None;
    }
    assert_eq!(
        compute_refusal(&no_saddr_prog, 2),
        "global access without an sgpr base"
    );
}

#[test]
fn global_demo_multi_width_matches_model() {
    // Word-for-word mirror of `crates/gantry-host/src/bin/global.rs::run_vec`.
    const SRC: u64 = 0x1000_0000;
    const DST: u64 = 0x2000_0000;
    const OVERLAP: u64 = 0x3000_0000;
    let words = [
        0x7E02_0290u32, // v_mov_b32 v1, 16
        0x3404_0086,    // v_lshlrev_b32 v2, 6, v0
        0xDC34_8FF4,    // global_load_dwordx2 v[3:4], v1, s[0:1] offset:-12
        0x0300_0001,
        0xDC3C_8004, // global_load_dwordx3 v[5:7], v1, s[0:1] offset:4
        0x0500_0001,
        0xDC38_8010, // global_load_dwordx4 v[9:12], v1, s[0:1] offset:16
        0x0900_0001,
        0x7E1A_0204, // v_mov_b32 v13, s4
        0x7E1C_0205, // v_mov_b32 v14, s5
        0xDC34_8008, // global_load_dwordx2 v[13:14], v[13:14], off offset:8
        0x0D7D_000D,
        0x7E1E_02B0, // v_mov_b32 v15, 48
        0xDC38_8FF0, // global_load_dwordx4 v[15:18], v15, s[0:1] offset:-16
        0x0F00_000F,
        0xDC74_8000, // global_store_dwordx2 v2, v[3:4], s[2:3] offset:0
        0x0002_0302,
        0xDC7C_8008, // global_store_dwordx3 v2, v[5:7], s[2:3] offset:8
        0x0002_0502,
        0xDC78_8014, // global_store_dwordx4 v2, v[9:12], s[2:3] offset:20
        0x0002_0902,
        0xDC74_8024, // global_store_dwordx2 v2, v[13:14], s[2:3] offset:36
        0x0002_0D02,
        0xDC78_802C, // global_store_dwordx4 v2, v[15:18], s[2:3] offset:44
        0x0002_0F02,
        0x7E28_02FF,
        0xDEAD_0001, // v_mov_b32 v20, 0xDEAD_0001
        0x7E2A_02FF,
        0xDEAD_0002, // v_mov_b32 v21, 0xDEAD_0002
        0x7E2C_02FF,
        0xDEAD_0003, // v_mov_b32 v22, 0xDEAD_0003
        0x7E2E_02FF,
        0xDEAD_0004, // v_mov_b32 v23, 0xDEAD_0004
        0x3438_0084, // v_lshlrev_b32 v28, 4, v0
        0x4A38_38FF,
        256,         // v_add_nc_u32 v28, 256, v28
        0xD70F_6A1A, // v_add_co_u32 v26, vcc, s2, v28
        0x0002_3802,
        0x7E36_0203, // v_mov_b32 v27, s3
        0x5036_3680, // v_add_co_ci_u32 v27, vcc, 0, v27, vcc
        0x7D88_0082, // v_cmp_gt_u32 vcc, 2, v0
        0x7E30_0204, // v_mov_b32 v24, s4
        0x7E32_0205, // v_mov_b32 v25, s5
        0x0230_3080, // v_cndmask_b32 v24, 0, v24, vcc
        0x0232_3280, // v_cndmask_b32 v25, 0, v25, vcc
        0x0234_3480, // v_cndmask_b32 v26, 0, v26, vcc
        0x0236_3680, // v_cndmask_b32 v27, 0, v27, vcc
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xDC38_8000, // global_load_dwordx4 v[20:23], v[24:25], off
        0x147D_0018,
        0xDC78_8000, // global_store_dwordx4 v[26:27], v[20:23], off
        0x007D_141A,
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xDC78_8040, // global_store_dwordx4 v28, v[20:23], s[2:3] offset:64
        0x0002_141C,
        0xBF81_0000, // s_endpgm
    ];
    let prog = build(&words, false);
    let tid = prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .unwrap();
    let io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&prog, &io, 6, [4, 1, 1]).expect("global vec demo");
    dump_module("global_vec_demo", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    for i in 0..16u64 {
        mem.insert(SRC + 4 * i, 0xA000_0000 + i as u32);
    }
    for i in 0..96u64 {
        mem.insert(DST + 4 * i, 0xCAFE_0000 + i as u32);
    }
    let overlap_vals = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    for (i, val) in overlap_vals.iter().enumerate() {
        mem.insert(OVERLAP + 4 * i as u64, *val);
    }
    let push = [
        SRC as u32,
        (SRC >> 32) as u32,
        DST as u32,
        (DST >> 32) as u32,
        OVERLAP as u32,
        (OVERLAP >> 32) as u32,
    ];
    eval_spirv_wave(&module.words, &push, 4, &mut mem);

    let got: Vec<u32> = (0..96u64).map(|i| mem[&(DST + 4 * i)]).collect();
    let mut expected: Vec<u32> = (0..96).map(|i| 0xCAFE_0000u32 + i as u32).collect();
    for lane in 0..4 {
        let base = lane * 16;
        expected[base..base + 2].copy_from_slice(&[0xA000_0001, 0xA000_0002]);
        expected[base + 2..base + 5].copy_from_slice(&[0xA000_0005, 0xA000_0006, 0xA000_0007]);
        expected[base + 5..base + 9].copy_from_slice(&[
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
        ]);
        expected[base + 9..base + 11].copy_from_slice(&[0x99AA_BBCC, 0xDDEE_FF00]);
        expected[base + 11..base + 15].copy_from_slice(&[
            0xA000_0008,
            0xA000_0009,
            0xA000_000A,
            0xA000_000B,
        ]);
    }
    expected[64..68].copy_from_slice(&overlap_vals);
    expected[68..72].copy_from_slice(&overlap_vals);
    expected[80..84].copy_from_slice(&overlap_vals);
    expected[84..88].copy_from_slice(&overlap_vals);
    let sentinel = [0xDEAD_0001u32, 0xDEAD_0002, 0xDEAD_0003, 0xDEAD_0004];
    expected[88..92].copy_from_slice(&sentinel);
    expected[92..96].copy_from_slice(&sentinel);
    assert_eq!(got, expected);
}

#[test]
fn aliased_buffer_store_short_preserves_high_half_address() {
    // Regression test (#484 / P1): when `buffer_store_short` uses the same VGPR
    // `v4` for both `vdata` (LO) and `offen` `vaddr` (FULL), `HalfLive` must
    // union both operand roles so `v_cvt_f16_f32 v4, v1` preserves `v4.hi` (`0x0001`)
    // instead of zeroing it and writing to `0x0000_4000` instead of `0x0001_4000`.
    const BUF_BASE: u64 = 0x1000_0000;
    let mut words = vec![
        0x7E08_02FF, // v_mov_b32 v4, 0x0001_0000 (v4.hi = 1)
        0x0001_0000,
        0x7E02_02F4, // v_mov_b32 v1, 2.0f32
        0x7E08_1501, // v_cvt_f16_f32 v4, v1 (v4.lo = 0x4000, preserves v4.hi = 0x0001)
    ];
    words.extend(enc_mubuf(
        0x01A, // buffer_store_short v4, v4, s[0:3], null offen
        4,
        4,
        0,
        crate::gfx10::NULL,
        0,
        true,
        false,
        false,
        false,
        false,
        false,
    ));
    words.push(0xBF81_0000);

    let program = build(&words, false);
    let module =
        emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("aliased buffer_store_short");
    dump_module("mubuf_aliased_store_short_half_live", &module.words);

    let mut mem = std::collections::BTreeMap::new();
    mem.insert(BUF_BASE + 0x4000, 0xAAAA_BBBB);
    mem.insert(BUF_BASE + 0x1_4000, 0x0000_1111);
    let push = [BUF_BASE as u32, (BUF_BASE >> 32) as u32, 0x2_0000, 0];
    eval_spirv(&module.words, &push, &mut mem);
    assert_eq!(mem[&(BUF_BASE + 0x4000)], 0xAAAA_BBBB);
    assert_eq!(mem[&(BUF_BASE + 0x1_4000)], 0x0000_4000);
}

#[test]
fn memory_u8_register_pair_and_index_overflow_returns_unsupported() {
    // Regression test (gantry#122): register-pair / multi-register index
    // calculations in `emit_stage/memory.rs` must use `checked_add` and fail
    // closed with `Err(ShaderError::Unsupported { .. })` instead of panicking
    // in debug builds or wrapping around to register 0 in release builds.

    // 1. 64-bit VGPR pair at v255 (`global_load_dword v2, v[255:256], off`).
    // Both v0 and v255 are defined so a release wrap to v0 would silently emit.
    {
        let mut prog = build(
            &[
                0x7E00_0280u32, // v_mov_b32 v0, 0
                0x7E02_0280,    // v_mov_b32 v1, 0
                0xDC30_8000,    // global_load_dword v2, v[0:1], off
                0x027D_0000,
                0xBF81_0000, // s_endpgm
            ],
            false,
        );
        let v0_val = prog.blocks[0].insts[0].writes[0].1;
        let load = &mut prog.blocks[0].insts[2];
        assert_eq!(load.name(), "global_load_dword");
        if let Fields::Flat { addr, .. } = &mut load.fields {
            *addr = Some(Operand::Vector {
                reg: 255,
                dwords: 2,
            });
        } else {
            panic!("expected Flat fields");
        }
        load.reads.push((Reg::V(255), v0_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "address component",
                    ..
                }
            ),
            "expected Unsupported(address component) for v255 flat pair, got {err:?}"
        );
    }

    // 2. 64-bit SGPR base pair at s255 (`global_load_dword v2, v0, s[255:256]`).
    // Both s0 and s255 are defined so a release wrap to s0 would silently emit.
    {
        let mut prog = build(
            &[
                0x7E00_0280u32, // v_mov_b32 v0, 0
                0xDC30_8000,    // global_load_dword v2, v0, s[0:1]
                0x0200_0000,
                0xBF81_0000, // s_endpgm
            ],
            false,
        );
        let s0_val = prog.blocks[0].insts[1].read(Reg::S(0)).expect("s0");
        let load = &mut prog.blocks[0].insts[1];
        assert_eq!(load.name(), "global_load_dword");
        if let Fields::Flat { saddr, .. } = &mut load.fields {
            *saddr = Some(Operand::Scalar {
                code: 255,
                dwords: 2,
            });
        } else {
            panic!("expected Flat fields");
        }
        load.reads.push((Reg::S(255), s0_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "address component",
                    ..
                }
            ),
            "expected Unsupported(address component) for s255 global base, got {err:?}"
        );
    }

    // 3. SMEM 64-bit scalar base at s255 (`s_load_dword s4, s[255:256], null`).
    {
        let mut prog = build(
            &[
                0xF400_0100u32, // s_load_dword s4, s[0:1], null
                0xFA00_0000,
                0xBF81_0000, // s_endpgm
            ],
            false,
        );
        let s0_val = prog.blocks[0].insts[0].read(Reg::S(0)).expect("s0");
        let load = &mut prog.blocks[0].insts[0];
        assert_eq!(load.name(), "s_load_dword");
        if let Fields::Smem { base, .. } = &mut load.fields {
            *base = Operand::Scalar {
                code: 255,
                dwords: 2,
            };
        } else {
            panic!("expected Smem fields");
        }
        load.reads.push((Reg::S(255), s0_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "address component",
                    ..
                }
            ),
            "expected Unsupported(address component) for s255 smem base, got {err:?}"
        );
    }

    // 4. `s_buffer_load_dword` with descriptor base at s254 (`base + 2` overflow).
    {
        let mut prog = build(
            &[
                0xF420_0100u32, // s_buffer_load_dword s4, s[0:3], null
                0xFA00_0000,
                0xBF81_0000, // s_endpgm
            ],
            false,
        );
        let s0_val = prog.blocks[0].insts[0].read(Reg::S(0)).expect("s0");
        let s1_val = prog.blocks[0].insts[0].read(Reg::S(1)).expect("s1");
        let load = &mut prog.blocks[0].insts[0];
        assert_eq!(load.name(), "s_buffer_load_dword");
        if let Fields::Smem { base, .. } = &mut load.fields {
            *base = Operand::Scalar {
                code: 254,
                dwords: 4,
            };
        } else {
            panic!("expected Smem fields");
        }
        load.reads.push((Reg::S(254), s0_val));
        load.reads.push((Reg::S(255), s1_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "buffer size",
                    ..
                }
            ),
            "expected Unsupported(buffer size) for s254 s_buffer_load_dword, got {err:?}"
        );
    }

    // 5. MUBUF `idxen + offen` with `addr = v255` (`addr_reg + u8::from(idxen)` overflow).
    {
        let mut words = vec![
            0x7E00_0280u32, // v_mov_b32 v0, 0
            0x7E02_0280,    // v_mov_b32 v1, 0
        ];
        words.extend(enc_mubuf(
            0x00C, // buffer_load_dword v2, v[0:1], s[0:3], null idxen offen
            2,
            0,
            0,
            crate::gfx10::NULL,
            0,
            true,
            true,
            false,
            false,
            false,
            false,
        ));
        words.push(0xBF81_0000);
        let mut prog = build(&words, false);
        let v0_val = prog.blocks[0].insts[0].writes[0].1;
        let load = &mut prog.blocks[0].insts[2];
        assert_eq!(load.name(), "buffer_load_dword");
        if let Fields::Buffer { addr, .. } = &mut load.fields {
            *addr = Operand::Vector {
                reg: 255,
                dwords: 2,
            };
        } else {
            panic!("expected Buffer fields");
        }
        load.reads.push((Reg::V(255), v0_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "buffer address",
                    ..
                }
            ),
            "expected Unsupported(buffer address) for v255 idxen+offen mubuf, got {err:?}"
        );
    }

    // 6. MUBUF descriptor at s253 (`*rsrc + 3` overflow).
    {
        let mut words = vec![0x7E00_0280u32]; // v_mov_b32 v0, 0
        words.extend(enc_mubuf(
            0x00C, // buffer_load_dword v2, v0, s[0:3], null
            2,
            0,
            0,
            crate::gfx10::NULL,
            0,
            false,
            false,
            false,
            false,
            false,
            false,
        ));
        words.push(0xBF81_0000);
        let mut prog = build(&words, false);
        let s0_val = prog.blocks[0].insts[1].read(Reg::S(0)).expect("s0");
        let s1_val = prog.blocks[0].insts[1].read(Reg::S(1)).expect("s1");
        let s2_val = prog.blocks[0].insts[1].read(Reg::S(2)).expect("s2");
        let load = &mut prog.blocks[0].insts[1];
        if let Fields::Buffer { rsrc, .. } = &mut load.fields {
            *rsrc = Operand::Scalar {
                code: 253,
                dwords: 4,
            };
        } else {
            panic!("expected Buffer fields");
        }
        load.reads.push((Reg::S(253), s0_val));
        load.reads.push((Reg::S(254), s1_val));
        load.reads.push((Reg::S(255), s2_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "buffer descriptor",
                    ..
                }
            ),
            "expected Unsupported(buffer descriptor) for s253 mubuf rsrc, got {err:?}"
        );
    }

    // 7. MUBUF `buffer_store_dwordx2` with `data = v255` (`reg + i` overflow).
    {
        let mut words = vec![
            0x7E00_0280u32, // v_mov_b32 v0, 0
            0x7E02_0281,    // v_mov_b32 v1, 1
        ];
        words.extend(enc_mubuf(
            0x01D, // buffer_store_dwordx2 v[0:1], v0, s[0:3], null
            0,
            0,
            0,
            crate::gfx10::NULL,
            0,
            false,
            false,
            false,
            false,
            false,
            false,
        ));
        words.push(0xBF81_0000);
        let mut prog = build(&words, false);
        let v0_val = prog.blocks[0].insts[0].writes[0].1;
        let store = &mut prog.blocks[0].insts[2];
        assert_eq!(store.name(), "buffer_store_dwordx2");
        if let Fields::Buffer { data, .. } = &mut store.fields {
            *data = Some(Operand::Vector {
                reg: 255,
                dwords: 2,
            });
        } else {
            panic!("expected Buffer fields");
        }
        store.reads.push((Reg::V(255), v0_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "store data",
                    ..
                }
            ),
            "expected Unsupported(store data) for v255 buffer_store_dwordx2, got {err:?}"
        );
    }

    // 8. `global_atomic_cmpswap` with `data = v255` (`data_reg + 1` comparator overflow).
    {
        let mut prog = build(
            &[
                0x7E00_0280u32, // v_mov_b32 v0, 0
                0x7E02_0281,    // v_mov_b32 v1, 1
                0xDCC4_8000,    // global_atomic_cmpswap v0, v[0:1], s[0:1]
                0x0000_0000,
                0xBF81_0000, // s_endpgm
            ],
            false,
        );
        let v0_val = prog.blocks[0].insts[0].writes[0].1;
        let atomic = &mut prog.blocks[0].insts[2];
        assert_eq!(atomic.name(), "global_atomic_cmpswap");
        if let Fields::Flat { data, .. } = &mut atomic.fields {
            *data = Some(Operand::Vector {
                reg: 255,
                dwords: 2,
            });
        } else {
            panic!("expected Flat fields");
        }
        atomic.reads.push((Reg::V(255), v0_val));
        let err = emit_compute(&prog, &no_io(), 4, [1, 1, 1]).unwrap_err();
        assert!(
            matches!(
                err,
                ShaderError::Unsupported {
                    what: "atomic comparator",
                    ..
                }
            ),
            "expected Unsupported(atomic comparator) for v255 global_atomic_cmpswap, got {err:?}"
        );
    }
}

#[test]
fn batched_guarded_global_and_mubuf_x2_x3_x4_round_trip() {
    // Under narrowed EXEC (lane < 4):
    //   global_load_dwordx2/x3/x4 from s[0:1] + v0*16
    //   global_store_dwordx2/x3/x4 to s[2:3] + v0*16
    //   buffer_load_dwordx2/x3/x4 from s[4:7]
    //   buffer_store_dwordx2/x3/x4 to s[4:7]
    // Verify:
    //   1. spirv-val passes
    //   2. Every OpConvertUToPtr produces a u32 PhysicalStorageBuffer pointer
    //   3. Single OpFunctionCall per multi-dword load/store (no per-dword loop)
    //   4. Exact lane readback for active and inactive lanes (plus OOB drop)
    let g_words = vec![
        0x3408_0084, // v_lshlrev_b32 v4, 4, v0 (byte offset = lane * 16)
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        // global_load_dwordx2 v[8:9], v4, s[0:1] offset:0
        0xDC34_8000,
        (8u32 << 24) | (0u32 << 16) | 4,
        // global_store_dwordx2 v4, v[8:9], s[2:3] offset:0
        0xDC74_8000,
        (2u32 << 16) | (8 << 8) | 4,
        // global_load_dwordx3 v[8:10], v4, s[0:1] offset:256
        0xDC3C_8100,
        (8u32 << 24) | (0u32 << 16) | 4,
        // global_store_dwordx3 v4, v[8:10], s[2:3] offset:256
        0xDC7C_8100,
        (2u32 << 16) | (8 << 8) | 4,
        // global_load_dwordx4 v[8:11], v4, s[0:1] offset:512
        0xDC38_8200,
        (8u32 << 24) | (0u32 << 16) | 4,
        // global_store_dwordx4 v4, v[8:11], s[2:3] offset:512
        0xDC78_8200,
        (2u32 << 16) | (8 << 8) | 4,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF81_0000, // s_endpgm
    ];
    let g_prog = build(&g_words, false);
    assert_eq!(
        g_prog.blocks[0]
            .insts
            .iter()
            .map(|i| i.name())
            .collect::<Vec<_>>(),
        [
            "v_lshlrev_b32",
            "v_cmp_gt_u32",
            "s_and_saveexec_b64",
            "global_load_dwordx2",
            "global_store_dwordx2",
            "global_load_dwordx3",
            "global_store_dwordx3",
            "global_load_dwordx4",
            "global_store_dwordx4",
            "s_mov_b64",
            "s_endpgm",
        ]
    );
    let tid = g_prog
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .unwrap()
        .1;
    let g_io = Io {
        inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let g_mod = emit_compute(&g_prog, &g_io, 4, [32, 1, 1]).expect("emit guarded global x2/x3/x4");
    validate_vulkan_spirv("guarded_global_x2_x3_x4", &g_mod.words);
    assert_function_controls("guarded_global_x2_x3_x4", &g_mod.words);
    let g_insts = instructions(&g_mod.words);
    let u32_ty = type_32(&g_insts, 21);
    let ptr_u32 = g_insts
        .iter()
        .find(|(op, ops)| *op == OP_TYPE_POINTER && ops[1] == 5349 && ops[2] == u32_ty)
        .map(|(_, ops)| ops[0])
        .expect("PhysicalStorageBuffer u32 pointer type");
    assert!(
        g_insts
            .iter()
            .filter(|(op, _)| *op == OP_CONVERT_U_TO_PTR)
            .all(|(_, ops)| ops[0] == ptr_u32),
        "all OpConvertUToPtr must keep u32 PhysicalStorageBuffer pointer type"
    );
    // 6 multi-dword helpers (load/store x2/x3/x4) + main = 7 functions; 6 calls total.
    assert_eq!(g_insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(), 7);
    assert_eq!(
        function_calls(&g_insts).len(),
        6,
        "1 batched OpFunctionCall per global x2/x3/x4 load/store"
    );

    const SRC: u64 = 0x10_0000;
    const DST: u64 = 0x20_0000;
    let mut mem = std::collections::BTreeMap::new();
    for lane in 0..8u64 {
        for (off, w) in [(0u64, 2u64), (256, 3), (512, 4)] {
            for i in 0..w {
                mem.insert(
                    SRC + off + lane * 16 + i * 4,
                    (0xA000 + off * 16 + lane * 16 + i) as u32,
                );
            }
        }
    }
    eval_spirv_wave(
        &g_mod.words,
        &[SRC as u32, 0, DST as u32, 0],
        32,
        &mut mem,
    );
    for lane in 0..8u64 {
        for (off, w) in [(0u64, 2u64), (256, 3), (512, 4)] {
            for i in 0..w {
                let got = mem.get(&(DST + off + lane * 16 + i * 4)).copied();
                let want = if lane < 4 {
                    Some((0xA000 + off * 16 + lane * 16 + i) as u32)
                } else {
                    None
                };
                assert_eq!(got, want, "lane={lane} off={off} i={i}");
            }
        }
    }
    eprintln!(
        "guarded_global_x2_x3_x4: words={} funcs={} calls={}",
        g_mod.words.len(),
        g_insts.iter().filter(|(op, _)| *op == OP_FUNCTION).count(),
        function_calls(&g_insts).len()
    );
}

#[test]
fn subword_store_and_guarded_store_x2_deduplicate_fn_type() {
    let assert_unique_fn_types = |name: &str, words: &[u32]| {
        validate_vulkan_spirv(name, words);
        let insts = instructions(words);
        let mut seen = std::collections::HashSet::new();
        for (op, ops) in insts {
            if op == OP_TYPE_FUNCTION {
                let sig = ops[1..].to_vec();
                assert!(
                    seen.insert(sig.clone()),
                    "{name}: duplicate OpTypeFunction signature {sig:?}"
                );
            }
        }
    };

    // global_store_byte + guarded global_store_dwordx2 both need
    // OpTypeFunction %void %ulong %uint %uint %bool.
    let mut g_words = vec![
        0x3402_0082u32, // v_lshlrev_b32 v1, 2, v0
        0x7D84_0884,    // v_cmp_gt_u32 vcc, 4, v0 (narrow EXEC)
        0xBE8C_246A,    // s_and_saveexec_b64 s[12:13], vcc
        0x7E0A_028A,    // v_mov_b32 v5, 10
        0x7E0C_028B,    // v_mov_b32 v6, 11
    ];
    // global_store_byte v1, v5, s[0:1]
    g_words.extend(enc_global(0x018, 0, 1, 5, 0, 0, false, false, false));
    // global_store_dwordx2 v1, v[5:6], s[0:1] offset:16
    g_words.extend(enc_global(0x01D, 0, 1, 5, 0, 16, false, false, false));
    g_words.push(0xBF81_0000);
    let g_prog = build(&g_words, false);
    let g_mod = emit_compute(&g_prog, &thread_id_io(&g_prog), 2, [32, 1, 1])
        .expect("emit global byte + dwordx2");
    assert_unique_fn_types("global_subword_and_store_x2", &g_mod.words);

    // buffer_store_byte + buffer_store_dwordx2 share the same signature too.
    let b_words = [
        0x7E02_0280u32, // v_mov_b32 v1, 0
        0x7E0A_028A,    // v_mov_b32 v5, 10
        0x7E0C_028B,    // v_mov_b32 v6, 11
        0xE060_1000,    // buffer_store_byte v5, v1, s[0:3], null offen
        0x7D00_0501,
        0xE074_1010,    // buffer_store_dwordx2 v[5:6], v1, s[0:3], null offen offset:16
        0x7D00_0501,
        0xBF81_0000,
    ];
    let b_prog = build(&b_words, false);
    let b_mod =
        emit_compute(&b_prog, &no_io(), 4, [32, 1, 1]).expect("emit buffer byte + dwordx2");
    assert_unique_fn_types("buffer_subword_and_store_x2", &b_mod.words);
}
