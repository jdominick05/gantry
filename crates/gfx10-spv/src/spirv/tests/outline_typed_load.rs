//! Tests and size measurements for outlining runtime typed buffer format loads
//! (`buffer_load_format_*`) into shared `OpFunction` helper(s).

use super::*;
use std::collections::BTreeMap;

const OUT: u64 = 0x0000_0001_0000_1000;
const BUF: u64 = 0x0000_0002_0000_0100;
const S_ENDPGM: u32 = 0xBF81_0000;

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

fn global_store(data: u32, addr_reg: u32, offset: u32) -> [u32; 2] {
    [0xDC70_8000 | offset, (data << 8) | addr_reg]
}

fn mubuf_format_off(
    op: u32,
    vdata: u32,
    vaddr: u32,
    rsrc: u32,
    offen: bool,
    idxen: bool,
    imm: u16,
    soffset: u8,
) -> [u32; 2] {
    [
        0xE000_0000
            | (op << 18)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(imm & 0x0FFF),
        (u32::from(soffset) << 24) | ((rsrc / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

fn mubuf_format(op: u32, vdata: u32, vaddr: u32, rsrc: u32, offen: bool, idxen: bool) -> [u32; 2] {
    mubuf_format_off(op, vdata, vaddr, rsrc, offen, idxen, 0, crate::gfx10::NULL)
}

fn mtbuf(
    op: u32,
    format: u32,
    vdata: u32,
    vaddr: u32,
    rsrc: u32,
    offen: bool,
    idxen: bool,
) -> [u32; 2] {
    [
        0xE800_0000
            | (format << 19)
            | ((op & 7) << 16)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12),
        (u32::from(crate::gfx10::NULL) << 24)
            | (((op >> 3) & 1) << 21)
            | ((rsrc / 4) << 16)
            | (vdata << 8)
            | vaddr,
    ]
}

fn vsharp(stride: u32, records: u32, word3: u32) -> [u32; 4] {
    [
        BUF as u32,
        (BUF >> 32) as u32 | (stride << 16),
        records,
        word3,
    ]
}

fn put_bytes(mem: &mut BTreeMap<u64, u32>, address: u64, bytes: &[u8]) {
    for (i, byte) in bytes.iter().enumerate() {
        let at = address + i as u64;
        let word = mem.entry(at & !3).or_insert(0);
        let shift = (at & 3) * 8;
        *word = (*word & !(0xFF << shift)) | (u32::from(*byte) << shift);
    }
}

fn push_with_desc(desc: [u32; 4]) -> Vec<u32> {
    vec![
        OUT as u32,
        (OUT >> 32) as u32,
        0,
        0,
        desc[0],
        desc[1],
        desc[2],
        desc[3],
    ]
}

fn multi_site_load_module(op: u32, comps: u32, sites: usize) -> SpirvModule {
    let mut words = vec![vop1(1, 0, 0x80)]; // v0 = 0 (OUT base offset)
    for i in 0..sites {
        let off_reg = 1;
        let dst_reg = 4 + ((i as u32) % 8) * 4;
        words.push(vop1(1, off_reg, 128 + ((i as u32) % 16)));
        words.extend(mubuf_format(op, dst_reg, off_reg, 4, true, false));
        for c in 0..comps {
            let store_reg = if op >= 0x80 {
                dst_reg + c / 2
            } else {
                dst_reg + c
            };
            words.extend(global_store(store_reg, 0, (i as u32) * 16 + c * 4));
        }
    }
    words.push(S_ENDPGM);
    let program = build(&words, false);
    emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit multi-site runtime load")
}

fn count_op(insts: &[(u32, &[u32])], opcode: u32) -> usize {
    insts.iter().filter(|(op, _)| *op == opcode).count()
}

fn helper_functions_by_sig(insts: &[(u32, &[u32])]) -> (Vec<u32>, Vec<u32>) {
    let u32_ty = type_32(insts, 21);
    let u64_ty = type_64(insts);
    let bool_ty = bool_type_id(insts);
    let uvec4_ty = insts.iter().find_map(|(op, ops)| {
        (*op == OP_TYPE_VECTOR && ops.get(1) == Some(&u32_ty) && ops.get(2) == Some(&4))
            .then(|| ops[0])
    });

    let mut rt_load_fns = Vec::new();
    let mut rt_d16_fns = Vec::new();
    for (op, ops) in insts {
        if *op != OP_FUNCTION {
            continue;
        }
        let fn_id = ops[1];
        let fn_ty = ops[3];
        let Some(ty_ops) = insts
            .iter()
            .find(|(top, tops)| *top == OP_TYPE_FUNCTION && tops[0] == fn_ty)
            .map(|(_, tops)| *tops)
        else {
            continue;
        };
        if let Some(u4) = uvec4_ty
            && ty_ops.len() == 11
            && ty_ops[1] == u4
            && ty_ops[2..6] == [u32_ty; 4]
            && ty_ops[6..10] == [u64_ty; 4]
            && ty_ops[10] == bool_ty
        {
            rt_load_fns.push(fn_id);
        }
        if ty_ops.len() == 4 && ty_ops[1..4] == [u32_ty; 3] {
            // Distinguish `rt_load_d16_half(bits, word3) -> u32` from unrelated
            // `(u32, u32) -> u32` helpers by checking whether the function reads
            // a Private `[uvec4; 128]` array (format table).
            let mut in_fn = false;
            let mut loads_table = false;
            for (fop, fops) in insts {
                if *fop == OP_FUNCTION && fops[1] == fn_id {
                    in_fn = true;
                } else if in_fn && *fop == OP_FUNCTION_END {
                    break;
                } else if in_fn
                    && *fop == OP_ACCESS_CHAIN
                    && let Some(u4) = uvec4_ty
                    && let Some(ptr_ops) = insts
                        .iter()
                        .find(|(pop, pops)| *pop == OP_TYPE_POINTER && pops[0] == fops[0])
                        .map(|(_, pops)| *pops)
                    && ptr_ops[1] == STORAGE_PRIVATE
                    && ptr_ops[2] == u4
                {
                    loads_table = true;
                    break;
                }
            }
            if loads_table {
                rt_d16_fns.push(fn_id);
            }
        }
    }
    (rt_load_fns, rt_d16_fns)
}

#[test]
fn multi_site_buffer_load_format_outlines_and_reduces_words() {
    let m1 = multi_site_load_module(0, 1, 1);
    let m16 = multi_site_load_module(0, 1, 16);
    let m32 = multi_site_load_module(0, 1, 32);
    let m16_xyzw = multi_site_load_module(3, 4, 16);
    let m16_d16 = multi_site_load_module(0x80, 1, 16);

    for (label, m) in [
        ("rt_load_x_1", &m1),
        ("rt_load_x_16", &m16),
        ("rt_load_x_32", &m32),
        ("rt_load_xyzw_16", &m16_xyzw),
        ("rt_load_d16_x_16", &m16_d16),
    ] {
        validate_vulkan_spirv(label, &m.words);
        // A load of one component takes no helper for bytes and halves of a dword.
        let expected_helpers = match label {
            "rt_load_d16_x_16" => 7,
            "rt_load_xyzw_16" => 8,
            _ => 6,
        };
        assert_eq!(
            assert_function_controls(label, &m.words),
            (1, expected_helpers)
        );
    }

    let insts_1 = instructions(&m1.words);
    let insts_16 = instructions(&m16.words);
    let insts_32 = instructions(&m32.words);
    let insts_xyzw = instructions(&m16_xyzw.words);
    let insts_d16 = instructions(&m16_d16.words);

    let (rt_16, d16_16) = helper_functions_by_sig(&insts_16);
    let (rt_32, d16_32) = helper_functions_by_sig(&insts_32);
    let (rt_xyzw, d16_xyzw) = helper_functions_by_sig(&insts_xyzw);
    let (rt_d16, d16_helpers) = helper_functions_by_sig(&insts_d16);

    assert_eq!(rt_16.len(), 1, "expected 1 rt_load helper in x_16");
    assert_eq!(d16_16.len(), 0, "expected 0 d16 helpers in x_16");
    assert_eq!(rt_32.len(), 1, "expected 1 rt_load helper in x_32");
    assert_eq!(d16_32.len(), 0, "expected 0 d16 helpers in x_32");
    assert_eq!(rt_xyzw.len(), 1, "expected 1 rt_load helper in xyzw_16");
    assert_eq!(d16_xyzw.len(), 0, "expected 0 d16 helpers in xyzw_16");
    assert_eq!(rt_d16.len(), 1, "expected 1 rt_load helper in d16_16");
    assert_eq!(d16_helpers.len(), 1, "expected 1 d16 helper in d16_16");

    // Each added buffer_load_format_x site emits exactly 1 OpFunctionCall
    // (down from 12 per site inline).
    assert_eq!(
        count_op(&insts_32, OP_FUNCTION_CALL) - count_op(&insts_16, OP_FUNCTION_CALL),
        16,
        "expected exactly 1 call per added buffer_load_format_x site"
    );
    assert_eq!(
        count_op(&insts_16, OP_FUNCTION_CALL) - count_op(&insts_1, OP_FUNCTION_CALL),
        15,
        "expected 15 additional calls from x_1 to x_16"
    );

    // Function count stays constant regardless of site count.
    assert_eq!(count_op(&insts_1, OP_FUNCTION), 7);
    assert_eq!(count_op(&insts_16, OP_FUNCTION), 7);
    assert_eq!(count_op(&insts_32, OP_FUNCTION), 7);

    // Baseline inline counts were: x_16=15823w, x_32=27807w, xyzw_16=21616w,
    // d16_x_16=18581w, with 749 words/site (including test global_store).
    assert!(
        m16.words.len() < 10_000,
        "x_16 should stay well below inline baseline 15823w, got {}w",
        m16.words.len()
    );
    assert!(
        m32.words.len() < 12_000,
        "x_32 should stay well below inline baseline 27807w, got {}w",
        m32.words.len()
    );
    assert!(
        m16_xyzw.words.len() < 12_000,
        "xyzw_16 should stay well below inline baseline 21616w, got {}w",
        m16_xyzw.words.len()
    );
    assert!(
        m16_d16.words.len() < 10_000,
        "d16_x_16 should stay well below inline baseline 18581w, got {}w",
        m16_d16.words.len()
    );
    let per_site_growth = (m32.words.len() - m16.words.len()) / 16;
    assert!(
        per_site_growth < 120,
        "marginal words/site should drop from 749 to <120, got {per_site_growth}"
    );
}

#[test]
fn shaders_without_runtime_typed_loads_emit_no_rt_load_helpers() {
    // 1. Plain compute shader (no typed buffers).
    let plain = emit_compute(&constant_shader(), &no_io(), 0, [1, 1, 1]).expect("plain");
    let plain_insts = instructions(&plain.words);
    assert_eq!(helper_functions_by_sig(&plain_insts), (vec![], vec![]));
    validate_vulkan_spirv("rt_absent_plain", &plain.words);

    // 2. Static tbuffer_load_format_x only.
    let mut tb = vec![vop1(1, 1, 0x80)];
    tb.extend(mtbuf(0, 20, 2, 1, 4, true, false));
    tb.push(S_ENDPGM);
    let tb_mod = emit_compute(&build(&tb, false), &no_io(), 8, [1, 1, 1]).expect("tbuffer");
    let tb_insts = instructions(&tb_mod.words);
    assert_eq!(helper_functions_by_sig(&tb_insts), (vec![], vec![]));
    validate_vulkan_spirv("rt_absent_tbuffer", &tb_mod.words);

    // 3. Runtime buffer_store_format_x only (no load).
    let mut st = vec![vop1(1, 1, 0x80), vop1(1, 2, 0x81)];
    st.extend(mubuf_format(4, 2, 1, 4, true, false));
    st.push(S_ENDPGM);
    let st_mod = emit_compute(&build(&st, false), &no_io(), 8, [1, 1, 1]).expect("rt store");
    let st_insts = instructions(&st_mod.words);
    assert_eq!(helper_functions_by_sig(&st_insts), (vec![], vec![]));
    validate_vulkan_spirv("rt_absent_store_only", &st_mod.words);
}

#[test]
fn outlined_rt_load_preserves_formats_dst_sel_oob_unbound_and_d16() {
    // Load 4 components with dynamic V# (stride, records, format, dst_sel).
    let mut load4 = vec![vop1(1, 0, 0x80), vop1(1, 1, 0x80)];
    load4.extend(mubuf_format_off(
        3,
        4,
        1,
        4,
        true,
        false,
        0,
        crate::gfx10::NULL,
    ));
    for c in 0..4u32 {
        load4.extend(global_store(4 + c, 0, c * 4));
    }
    load4.push(S_ENDPGM);
    let m4 = emit_compute(&build(&load4, false), &no_io(), 8, [1, 1, 1]).expect("load4");
    validate_vulkan_spirv("rt_outline_load4", &m4.words);

    // Representative format codes:
    // - 56: 8_8_8_8_UNORM (4 bytes)
    // - 60: 8_8_8_8_UINT (4 bytes)
    // - 1: 8_UNORM (1 byte subword)
    // - 13: 16_FLOAT (2 bytes subword)
    // - 36: 11_11_10_FLOAT (4 bytes packed float)
    // - 75: 32_32_32_32_UINT (16 bytes)
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0, 128, 255, 64]);
    eval_spirv(
        &m4.words,
        &push_with_desc(vsharp(4, 2, (56 << 12) | 0xFAC)),
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0.0f32.to_bits());
    assert_eq!(mem[&(OUT + 4)], (128.0f32 / 255.0).to_bits());
    assert_eq!(mem[&(OUT + 8)], 1.0f32.to_bits());
    assert_eq!(mem[&(OUT + 12)], (64.0f32 / 255.0).to_bits());

    // Swapped DST_SEL = (B, G, 0, 1) on 8_8_8_8_UINT.
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[10, 20, 30, 40]);
    eval_spirv(
        &m4.words,
        &push_with_desc(vsharp(
            4,
            2,
            (60 << 12) | 6 | (5 << 3) | (0 << 6) | (1 << 9),
        )),
        &mut mem,
    );
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [30, 20, 0, 1]
    );

    // 1-byte subword 8_UNORM with DST_SEL = (X, 0, 1, X).
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0xFF]);
    eval_spirv(
        &m4.words,
        &push_with_desc(vsharp(1, 4, (1 << 12) | 4 | (0 << 3) | (1 << 6) | (4 << 9))),
        &mut mem,
    );
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [0x3F80_0000, 0, 0x3F80_0000, 0x3F80_0000]
    );

    // 2-byte subword 16_FLOAT (1.0h = 0x3C00).
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0x00, 0x3C]);
    eval_spirv(
        &m4.words,
        &push_with_desc(vsharp(2, 4, (13 << 12) | 0xFAC)),
        &mut mem,
    );
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [0x3F80_0000, 0, 0, 0]
    );

    // Packed 11_11_10_FLOAT (all ones = 1.0f, 1.0f, 1.0f).
    let p11_11_10 = 0x3C0u32 | (0x3C0 << 11) | (0x1E0 << 22);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &p11_11_10.to_le_bytes());
    eval_spirv(
        &m4.words,
        &push_with_desc(vsharp(4, 4, (36 << 12) | 0xFAC)),
        &mut mem,
    );
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [0x3F80_0000, 0x3F80_0000, 0x3F80_0000, 0]
    );

    // 16-byte 32_32_32_32_UINT.
    let mut mem = BTreeMap::new();
    for i in 0..4u32 {
        put_bytes(&mut mem, BUF + u64::from(i * 4), &(0x100 + i).to_le_bytes());
    }
    eval_spirv(
        &m4.words,
        &push_with_desc(vsharp(16, 2, (75 << 12) | 0xFAC)),
        &mut mem,
    );
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [0x100, 0x101, 0x102, 0x103]
    );

    // OOB with DST_SEL = (0, 1, X, 1) across all 4 OOB_SELECT modes.
    let sel_01x1 = 0 | (1 << 3) | (4 << 6) | (1 << 9);
    for oob_sel in 0..=3u32 {
        let mut mem = BTreeMap::new();
        eval_spirv(
            &m4.words,
            &push_with_desc(vsharp(4, 0, (oob_sel << 28) | (56 << 12) | sel_01x1)),
            &mut mem,
        );
        assert_eq!(
            (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
            [0, 0x3F80_0000, 0, 0x3F80_0000],
            "oob_sel {oob_sel}"
        );
    }

    // Unbound (FORMAT=0, invalid code=78, TYPE=1) must return all zeros even with DST_SEL=1111.
    let sel_1111 = 1 | (1 << 3) | (1 << 6) | (1 << 9);
    for w3 in [
        sel_1111,
        (78 << 12) | sel_1111,
        (1 << 30) | (56 << 12) | sel_1111,
    ] {
        let mut mem = BTreeMap::new();
        for i in 0..4u64 {
            mem.insert(OUT + 4 * i, 0xDEAD_BEEF);
        }
        eval_spirv(&m4.words, &push_with_desc(vsharp(4, 4, w3)), &mut mem);
        assert_eq!(
            (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
            [0, 0, 0, 0],
            "unbound w3 {w3:#x}"
        );
    }

    // Unaligned immediate + inline integer soffset + EXEC masking.
    let mut imm_soff = vec![
        vop1(1, 0, 0x80), // v0 = 0
        vop1(1, 1, 0x80), // v1 = 0
    ];
    imm_soff.extend(mubuf_format_off(0, 4, 1, 4, true, false, 1, 128 + 4)); // imm=1, soffset=4
    imm_soff.extend(global_store(4, 0, 0));
    imm_soff.push(S_ENDPGM);
    let m_imm = emit_compute(&build(&imm_soff, false), &no_io(), 8, [1, 1, 1]).expect("imm+soff");
    validate_vulkan_spirv("rt_outline_imm_soff", &m_imm.words);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[10, 20, 30, 40, 50, 60, 70, 80]);
    eval_spirv(
        &m_imm.words,
        &push_with_desc(vsharp(0, 8, (6 << 12) | 0xFAC)), // raw 8B, 8_SINT at byte 1+4 = 5 -> 60
        &mut mem,
    );
    assert_eq!(mem[&OUT], 60);

    // Narrowed EXEC leaves destination VGPR untouched and skips memory access.
    let mut exec_words = vec![
        vop1(1, 0, 0x80), // v0 = 0 (OUT offset)
        vop1(1, 1, 0x80), // v1 = 0
        0x7E08_02FF,
        0x1234_5678,                                  // v4 = sentinel
        0x7C00_0000 | (0xC4 << 17) | (1 << 9) | 0x80, // v_cmp_gt_u32 vcc, 0, v1 (false)
        0xBE8C_246A,                                  // s_and_saveexec_b64 s[12:13], vcc
    ];
    exec_words.extend(mubuf_format(0, 4, 1, 4, true, false)); // masked-off load
    exec_words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    exec_words.extend(global_store(4, 0, 0));
    exec_words.push(S_ENDPGM);
    let m_exec = emit_compute(&build(&exec_words, false), &no_io(), 8, [1, 1, 1]).expect("exec");
    validate_vulkan_spirv("rt_outline_exec_masked", &m_exec.words);
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &0xDEAD_BEEFu32.to_le_bytes());
    eval_spirv(
        &m_exec.words,
        &push_with_desc(vsharp(4, 4, (20 << 12) | 0xFAC)),
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0x1234_5678);

    // d16_x keeps upper half and truncates f32 -> f16 toward zero.
    let mut d16 = vec![
        vop1(1, 0, 0x80),
        vop1(1, 1, 0x80),
        0x7E08_02FF,
        0xCAFE_1111, // v4 = 0xCAFE_1111
    ];
    d16.extend(mubuf_format(0x80, 4, 1, 4, true, false)); // buffer_load_format_d16_x
    d16.extend(global_store(4, 0, 0));
    d16.push(S_ENDPGM);
    let m_d16 = emit_compute(&build(&d16, false), &no_io(), 8, [1, 1, 1]).expect("d16_x");
    validate_vulkan_spirv("rt_outline_d16_x", &m_d16.words);
    assert_eq!(
        assert_function_controls("rt_outline_d16_x", &m_d16.words).0,
        1
    );
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &0x3F80_1001u32.to_le_bytes()); // truncates to 0x3C00
    eval_spirv(
        &m_d16.words,
        &push_with_desc(vsharp(4, 4, (22 << 12) | 0xFAC)), // 32_FLOAT
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0xCAFE_3C00);
}

#[test]
fn rt_load_gives_each_output_the_component_its_dst_sel_names() {
    let mut words = vec![vop1(1, 0, 0x80), vop1(1, 1, 0x80)];
    words.extend(mubuf_format_off(
        3,
        4,
        1,
        4,
        true,
        false,
        0,
        crate::gfx10::NULL,
    ));
    for c in 0..4u32 {
        words.extend(global_store(4 + c, 0, c * 4));
    }
    words.push(S_ENDPGM);
    let module = emit_compute(&build(&words, false), &no_io(), 8, [1, 1, 1]).expect("emit");

    // 8_UINT, 8_8_UINT, 32_32_32_UINT and 8_8_8_8_UINT: one to four stored components.
    for (format, bytes, count) in [(5u32, 1u32, 1u32), (18, 1, 2), (72, 4, 3), (60, 1, 4)] {
        let stride = bytes * count;
        let stored: Vec<u32> = (0..count).map(|c| 11 + c).collect();
        for first in 0..8u32 {
            let selects: Vec<u32> = (0..4).map(|k| (first + k) % 8).collect();
            let dst_sel = (0..4).fold(0, |word, k| word | (selects[k] << (3 * k)));
            let mut mem = BTreeMap::new();
            for (c, value) in stored.iter().enumerate() {
                let at = BUF + u64::from(c as u32 * bytes);
                put_bytes(&mut mem, at, &value.to_le_bytes()[..bytes as usize]);
            }
            eval_spirv(
                &module.words,
                &push_with_desc(vsharp(stride, 4, (format << 12) | dst_sel)),
                &mut mem,
            );
            let want: Vec<u32> = selects
                .iter()
                .map(|&select| match select {
                    1 => 1,
                    4..=7 => stored.get(select as usize - 4).copied().unwrap_or(0),
                    _ => 0,
                })
                .collect();
            let got: Vec<u32> = (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect();
            assert_eq!(got, want, "format {format} dst_sel {selects:?}");
        }
    }
}

/// A load of `comps` components from a runtime format, stored from `OUT` on.
fn single_load_module(op: u32, comps: u32) -> SpirvModule {
    let mut words = vec![vop1(1, 0, 0x80), vop1(1, 1, 0x80)];
    words.extend(mubuf_format(op, 4, 1, 4, true, false));
    for c in 0..comps {
        words.extend(global_store(4 + c, 0, c * 4));
    }
    words.push(S_ENDPGM);
    emit_compute(&build(&words, false), &no_io(), 8, [1, 1, 1]).expect("one load")
}

fn is_nan_bits(bits: u32) -> bool {
    f32::from_bits(bits).is_nan()
}

#[test]
fn a_load_of_one_component_equals_the_first_of_four_for_every_format() {
    let one = single_load_module(0, 1);
    let four = single_load_module(3, 4);
    validate_vulkan_spirv("rt_load_one", &one.words);
    let bytes: Vec<u8> = (0..48u32)
        .map(|i| (i.wrapping_mul(0x9E37_79B9) >> 13) as u8 | u8::from(i % 5 == 0) << 7)
        .collect();
    let mut nonzero = 0;
    for format in 0..128u32 {
        for sel in 0..8u32 {
            for start in 0..4u64 {
                let word3 = (format << 12) | (0xFAC & !7) | sel;
                let mut desc = vsharp(0, 32, word3);
                desc[0] += start as u32;
                let run = |module: &SpirvModule| {
                    let mut mem = BTreeMap::new();
                    put_bytes(&mut mem, BUF, &bytes);
                    eval_spirv(&module.words, &push_with_desc(desc), &mut mem);
                    mem[&OUT]
                };
                let (a, b) = (run(&one), run(&four));
                assert!(
                    a == b || is_nan_bits(a) && is_nan_bits(b),
                    "format {format} dst_sel {sel} start {start}: {a:#x} against {b:#x}"
                );
                nonzero += u32::from(a != 0);
            }
        }
    }
    assert!(nonzero > 800, "only {nonzero} loads returned something");
}

#[test]
fn a_load_of_one_component_past_the_end_reads_nothing() {
    let one = single_load_module(0, 1);
    for (format, records) in [(1u32, 0u32), (13, 1), (22, 3), (75, 15)] {
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &[0xFF; 32]);
        let desc = vsharp(0, records, (format << 12) | 0xFAC);
        eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
        assert_eq!(mem[&OUT], 0, "format {format} with {records} bytes");
    }
}

#[test]
fn a_load_of_one_component_handles_null_stride0_oob_unbound_and_d16_hi() {
    let one = single_load_module(0, 1);
    let sel_x = 4u32;
    let sel_0 = 0u32;
    let sel_1 = 1u32;

    // Null base with nonzero records and all OOB_SELECT modes returns 0 without faulting.
    for oob_sel in 0..=3u32 {
        for format in [1u32, 13, 20, 22, 75] {
            let desc = [0, 0, 16, (oob_sel << 28) | (format << 12) | sel_x];
            let mut mem = BTreeMap::new();
            mem.insert(OUT, 0xDEAD_BEEF);
            eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
            assert_eq!(mem[&OUT], 0, "null base format {format} oob_sel {oob_sel}");
        }
    }

    // Stride-0 raw buffer: reads exact byte offset 0 and crosses dword boundary at byte 3.
    let bytes = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    for (format, start, want) in [
        (5u32, 0u32, 0x11u32), // 8_UINT at byte 0
        (5, 3, 0x44),          // 8_UINT at byte 3
        (12, 3, 0x5544),       // 16_UINT crossing dword boundary (bytes 3..5)
        (18, 3, 0x44),         // 8_8_UINT comp 0 at byte 3
        (20, 3, 0x4433_2211),  // 32_UINT aligns down to byte 0
    ] {
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &bytes);
        let mut desc = vsharp(0, 8, (format << 12) | sel_x);
        desc[0] += start;
        eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
        assert_eq!(mem[&OUT], want, "stride0 format {format} start {start}");
    }

    // Stride-0 raw buffer with DST_SEL=1 on OOB returns 1/1.0f; DST_SEL=0 or X returns 0.
    for (format, one_bits) in [(5u32, 1u32), (22, 0x3F80_0000)] {
        for (sel, want) in [(sel_0, 0), (sel_1, one_bits), (sel_x, 0)] {
            let mut mem = BTreeMap::new();
            mem.insert(OUT, 0xDEAD_BEEF);
            let desc = vsharp(0, 0, (format << 12) | sel);
            eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
            assert_eq!(mem[&OUT], want, "oob format {format} sel {sel}");
        }
    }

    // Unbound (FORMAT=0, invalid code=78, TYPE=1) returns 0 even with DST_SEL=1.
    for w3 in [sel_1, (78 << 12) | sel_1, (1 << 30) | (20 << 12) | sel_1] {
        let mut mem = BTreeMap::new();
        mem.insert(OUT, 0xDEAD_BEEF);
        eval_spirv(&one.words, &push_with_desc(vsharp(4, 4, w3)), &mut mem);
        assert_eq!(mem[&OUT], 0, "unbound w3 {w3:#x}");
    }

    // d16_hi_x uses the 1-component helper and preserves the lower 16 bits.
    let mut d16_hi = vec![
        vop1(1, 0, 0x80),
        vop1(1, 1, 0x80),
        0x7E08_02FF,
        0x1111_BEEF, // v4 = 0x1111_BEEF
    ];
    d16_hi.extend(mubuf_format(0x26, 4, 1, 4, true, false)); // buffer_load_format_d16_hi_x
    d16_hi.extend(global_store(4, 0, 0));
    d16_hi.push(S_ENDPGM);
    let m_d16_hi = emit_compute(&build(&d16_hi, false), &no_io(), 8, [1, 1, 1]).expect("d16_hi_x");
    validate_vulkan_spirv("rt_outline_d16_hi_x", &m_d16_hi.words);
    assert_eq!(
        assert_function_controls("rt_outline_d16_hi_x", &m_d16_hi.words),
        (1, 7)
    );
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &0x3F80_1001u32.to_le_bytes()); // truncates to 0x3C00
    eval_spirv(
        &m_d16_hi.words,
        &push_with_desc(vsharp(4, 4, (22 << 12) | sel_x)),
        &mut mem,
    );
    assert_eq!(mem[&OUT], 0x3C00_BEEF);
}

#[test]
fn multi_component_loads_use_four_component_helper_and_match_all_channels() {
    let bytes: Vec<u8> = [0x11u32, 0x22, 0x33, 0x44]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for (op, comps, want) in [
        (1u32, 2usize, vec![0x11u32, 0x22]),
        (2, 3, vec![0x11, 0x22, 0x33]),
        (3, 4, vec![0x11, 0x22, 0x33, 0x44]),
    ] {
        let module = single_load_module(op, comps as u32);
        validate_vulkan_spirv(&format!("rt_multi_{comps}"), &module.words);
        let insts = instructions(&module.words);
        let (rt_fns, _) = helper_functions_by_sig(&insts);
        assert_eq!(
            rt_fns.len(),
            1,
            "expected 1 rt_load helper for {comps} comps"
        );
        // 4-component helper still includes the 2 subword load helpers (8 total).
        assert_eq!(
            assert_function_controls(&format!("rt_multi_{comps}"), &module.words),
            (1, 8)
        );
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &bytes);
        eval_spirv(
            &module.words,
            &push_with_desc(vsharp(16, 2, (75 << 12) | 0xFAC)),
            &mut mem,
        );
        let got: Vec<u32> = (0..comps as u64).map(|i| mem[&(OUT + 4 * i)]).collect();
        assert_eq!(got, want, "comps {comps}");
    }
}

#[test]
fn mixed_one_and_four_component_with_d16_and_lds_validates_and_is_deterministic() {
    // Combine 1-comp, 4-comp, d16_x, and LDS in one module to verify
    // OpTypeFunction deduplication, helper coexistence, and determinism.
    let mut words = vec![
        vop1(1, 0, 0x80), // v0 = 0
        vop1(1, 1, 0x80), // v1 = 0
        // ds_write_b32 v0, v1
        0xD834_0000,
        0x0000_0100,
        // ds_read_b32 v2, v0
        0xD8D8_0000,
        0x0200_0000,
    ];
    words.extend(mubuf_format(0, 4, 1, 4, true, false)); // x (1-comp)
    words.extend(mubuf_format(3, 8, 1, 4, true, false)); // xyzw (4-comp)
    words.extend(mubuf_format(0x80, 12, 1, 4, true, false)); // d16_x (1-comp d16)
    words.extend(global_store(2, 0, 0));
    words.extend(global_store(4, 0, 4));
    for c in 0..4u32 {
        words.extend(global_store(8 + c, 0, 8 + c * 4));
    }
    words.extend(global_store(12, 0, 24));
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let m1 = emit_compute_with_lds(&program, &no_io(), 8, [1, 1, 1], 64).expect("mixed emit 1");
    let m2 = emit_compute_with_lds(&program, &no_io(), 8, [1, 1, 1], 64).expect("mixed emit 2");
    assert_eq!(m1.words, m2.words, "mixed emission must be deterministic");
    validate_vulkan_spirv("rt_mixed_1_4_d16_lds", &m1.words);

    let insts = instructions(&m1.words);
    let (rt_fns, d16_fns) = helper_functions_by_sig(&insts);
    assert_eq!(
        rt_fns.len(),
        2,
        "expected both 1-comp and 4-comp rt_load helpers"
    );
    assert_eq!(d16_fns.len(), 1, "expected 1 d16 half helper");

    let one_1 = single_load_module(0, 1);
    let one_2 = single_load_module(0, 1);
    assert_eq!(
        one_1.words, one_2.words,
        "1-comp emission must be deterministic"
    );
}

#[test]
fn packed_floats_widen_exactly() {
    // Bits of an unsigned float with a 5-bit exponent and `m` mantissa bits as `f32`.
    let widen = |field: u32, m: u32| -> u32 {
        let (e, f) = (field >> m, field & ((1 << m) - 1));
        match e {
            0 => (f as f32 * 2f32.powi(-14 - m as i32)).to_bits(),
            31 if f == 0 => f32::INFINITY.to_bits(),
            31 => f32::NAN.to_bits(),
            _ => ((e + 112) << 23) | (f << (23 - m)),
        }
    };
    let module = single_load_module(3, 4);
    for i in 0..2048u32 {
        let (x, y, z) = (i, i ^ 0x2A5, (i * 7) & 0x3FF);
        let mut mem = BTreeMap::new();
        put_bytes(&mut mem, BUF, &(x | y << 11 | z << 22).to_le_bytes());
        let desc = vsharp(4, 1, (36 << 12) | 0xFAC);
        eval_spirv(&module.words, &push_with_desc(desc), &mut mem);
        for (c, want) in [widen(x, 6), widen(y, 6), widen(z, 5)]
            .into_iter()
            .enumerate()
        {
            let got = mem[&(OUT + 4 * c as u64)];
            assert!(
                got == want || is_nan_bits(got) && is_nan_bits(want),
                "component {c} of {i:#x}: {got:#x}, not {want:#x}"
            );
        }
    }
}

/// Words of each helper with every call in it replaced by the called body, largest first.
fn inlined_helper_words(words: &[u32]) -> Vec<(usize, usize)> {
    let insts = instructions(words);
    let mut functions: Vec<(u32, usize, Vec<u32>)> = Vec::new();
    let mut inside = false;
    for (op, ops) in &insts {
        if *op == OP_FUNCTION {
            functions.push((ops[1], 0, Vec::new()));
            inside = true;
        }
        if inside {
            let last = functions.last_mut().expect("a function");
            last.1 += ops.len() + 1;
            if *op == OP_FUNCTION_CALL {
                last.2.push(ops[2]);
            }
        }
        inside &= *op != OP_FUNCTION_END;
    }
    fn whole(functions: &[(u32, usize, Vec<u32>)], id: u32) -> usize {
        let (_, own, calls) = functions.iter().find(|f| f.0 == id).expect("callee");
        own + calls.iter().map(|&c| whole(functions, c)).sum::<usize>()
    }
    let main = functions
        .iter()
        .max_by_key(|f| whole(&functions, f.0))
        .expect("main")
        .0;
    let mut sizes: Vec<_> = functions
        .iter()
        .filter(|f| f.0 != main)
        .map(|f| (whole(&functions, f.0), f.1))
        .collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    sizes
}

#[test]
fn a_load_of_one_component_stays_small_when_a_driver_inlines_it() {
    // A shader may load from a runtime format thousands of times, and drivers inline each call.
    let one = inlined_helper_words(&single_load_module(0, 1).words);
    let four = inlined_helper_words(&single_load_module(3, 4).words);
    println!("one {one:?} four {four:?}");
    // Structured wave-uniform control flow adds a small fixed label/phi/switch
    // overhead in exchange for skipping 6/7 format classes and unused loads/decodes.
    assert!(one[0].0 < 1650, "{one:?}");
    assert!(four[0].0 < 3850, "{four:?}");
    assert!(one[0].0 * 2 < four[0].0, "one {one:?} four {four:?}");
}

#[test]
fn atomic_wait_loop_uses_one_component_atomic_helper() {
    // Wait loop polling a 1-component runtime-format flag with `glc` until it reads 1.
    let mut words = vec![
        0xBE88_0380,      // 0: s_mov_b32 s8, 0 (iteration counter)
        vop1(1, 0, 0x80), // 1: v_mov_b32 v0, 0 (OUT offset)
        vop1(1, 1, 0x80), // 2: v_mov_b32 v1, 0 (buffer offset)
        vop1(1, 4, 0x80), // 3: v_mov_b32 v4, 0 (flag)
    ];
    // 4..=5: loop: buffer_load_format_x v4, v1, s[4:7], 0 offen glc
    let mut load = mubuf_format(0, 4, 1, 4, true, false);
    load[0] |= 1 << 14; // glc
    words.extend(load);
    words.extend([
        0xBF8C_0000, // 6: s_waitcnt vmcnt(0)
        0x8008_8108, // 7: s_add_u32 s8, s8, 1
        0xBF09_9008, // 8: s_cmp_ge_u32 s8, 16 (inline 144 = 16)
        0x850A_80C1, // 9: s_cselect_b32 s10, -1, 0 (timed out?)
    ]);
    // 10..=11: v_cmp_eq_u32 s9, 1, v4
    words.extend([0xD4C2_0009, (260 << 9) | 0x81]);
    words.extend([
        0x880A_090A,   // 12: s_or_b32 s10, s10, s9 (done = timed_out | (v4 == 1))
        0xBF84_FFF6,   // 13: s_cbranch_scc0 loop (word 4: 4 - 14 = -10 = 0xFFF6)
        vop1(1, 5, 8), // 14: v_mov_b32 v5, s8
    ]);
    words.extend(global_store(4, 0, 0)); // flag -> OUT + 0
    words.extend(global_store(5, 0, 4)); // iters -> OUT + 4
    words.push(S_ENDPGM);

    let program = build(&words, false);
    let wait = crate::ir::coherent_wait_loads(&program).expect("wait analysis");
    assert_eq!(wait.len(), 1, "expected 1 coherent wait load");

    let module = emit_compute(&program, &no_io(), 8, [1, 1, 1]).expect("emit wait 1-comp");
    validate_vulkan_spirv("rt_load_one_atomic_wait", &module.words);

    let insts = instructions(&module.words);
    let (rt_fns, d16_fns) = helper_functions_by_sig(&insts);
    assert_eq!(rt_fns.len(), 1, "expected 1-comp atomic rt_load helper");
    assert_eq!(d16_fns.len(), 0, "expected no d16 helper");
    // 1-component helper omits the 2 subword load helpers (6 helpers total).
    assert_eq!(
        assert_function_controls("rt_load_one_atomic_wait", &module.words),
        (1, 6)
    );

    // Assert the helper chain uses Device+Acquire OpAtomicLoad and no plain
    // PhysicalStorageBuffer OpLoad.
    let u32_ty = type_32(&insts, 21);
    let atomic_loads: Vec<(u32, u32)> = insts
        .iter()
        .filter(|(op, _)| *op == OP_ATOMIC_LOAD)
        .map(|(_, a)| {
            (
                u32_constant_value(&insts, u32_ty, a[3]),
                u32_constant_value(&insts, u32_ty, a[4]),
            )
        })
        .collect();
    assert_eq!(
        atomic_loads,
        vec![(SCOPE_DEVICE, MEMORY_SEMANTICS_DEVICE_ACQUIRE)],
        "expected Device+Acquire OpAtomicLoad"
    );
    assert!(
        physical_loads(&insts, u32_ty).is_empty(),
        "1-comp wait load must not emit plain PhysicalStorageBuffer OpLoad"
    );

    // Verify exact readback and loop exit for 32_UINT (format 20) and 16_UINT
    // crossing a dword boundary at byte 3 (format 12).
    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &1u32.to_le_bytes());
    eval_spirv(
        &module.words,
        &push_with_desc(vsharp(4, 4, (20 << 12) | 4)),
        &mut mem,
    );
    assert_eq!(mem[&OUT], 1, "32_UINT flag");
    assert_eq!(mem[&(OUT + 4)], 1, "32_UINT iters");

    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0, 0, 0, 1, 0, 0, 0, 0]);
    let mut desc = vsharp(0, 8, (12 << 12) | 4);
    desc[0] += 3;
    eval_spirv(&module.words, &push_with_desc(desc), &mut mem);
    assert_eq!(mem[&OUT], 1, "16_UINT crossing flag");
    assert_eq!(mem[&(OUT + 4)], 1, "16_UINT crossing iters");
}

#[test]
fn one_component_load_handles_unaligned_4b_and_8b_formats() {
    let one = single_load_module(0, 1);

    // R8G8B8A8_UNORM (code 56, 4B texel, 1B align) at byte +1, DST_SEL X/Y/Z/W.
    let rgba: [u8; 4] = [0x00, 0x40, 0x80, 0xFF];
    for comp in 0..4u32 {
        let mut mem = BTreeMap::new();
        let mut buf = vec![0xA5u8; 16];
        buf[1..5].copy_from_slice(&rgba);
        put_bytes(&mut mem, BUF, &buf);
        let mut desc = vsharp(0, 8, (56 << 12) | (4 + comp));
        desc[0] += 1;
        eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
        let want = (f32::from(rgba[comp as usize]) / 255.0).to_bits();
        assert_eq!(mem[&OUT], want, "R8G8B8A8_UNORM at +1 comp {comp}");
    }

    // R16G16_UNORM (code 23, 4B texel, 2B align) at byte +2, DST_SEL X/Y.
    let rg16: [u16; 2] = [0x4000, 0xFFFF];
    for comp in 0..2u32 {
        let mut mem = BTreeMap::new();
        let mut buf = vec![0xA5u8; 16];
        buf[2..4].copy_from_slice(&rg16[0].to_le_bytes());
        buf[4..6].copy_from_slice(&rg16[1].to_le_bytes());
        put_bytes(&mut mem, BUF, &buf);
        let mut desc = vsharp(0, 8, (23 << 12) | (4 + comp));
        desc[0] += 2;
        eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
        let want = (f32::from(rg16[comp as usize]) / 65535.0).to_bits();
        assert_eq!(mem[&OUT], want, "R16G16_UNORM at +2 comp {comp}");
    }

    // R16G16B16A16_SNORM (code 66, 8B texel, 2B align) at byte +2, DST_SEL Z/W.
    let rgba16: [i16; 4] = [0x7FFF, -0x8000, 0x4000, -0x4000];
    for comp in 0..4u32 {
        let mut mem = BTreeMap::new();
        let mut buf = vec![0xA5u8; 16];
        for i in 0..4usize {
            buf[2 + 2 * i..4 + 2 * i].copy_from_slice(&rgba16[i].to_le_bytes());
        }
        put_bytes(&mut mem, BUF, &buf);
        let mut desc = vsharp(0, 12, (66 << 12) | (4 + comp));
        desc[0] += 2;
        eval_spirv(&one.words, &push_with_desc(desc), &mut mem);
        let want = (f32::from(rgba16[comp as usize]) / 32767.0)
            .max(-1.0)
            .to_bits();
        assert_eq!(mem[&OUT], want, "R16G16B16A16_SNORM at +2 comp {comp}");
    }
}

fn fn_opcodes(insts: &[(u32, &[u32])], fn_id: u32) -> Vec<u32> {
    let mut in_fn = false;
    let mut ops = Vec::new();
    for (op, operands) in insts {
        if *op == OP_FUNCTION && operands[1] == fn_id {
            in_fn = true;
        } else if in_fn && *op == OP_FUNCTION_END {
            break;
        } else if in_fn {
            ops.push(*op);
        }
    }
    ops
}

fn find_fn_by_param_count(insts: &[(u32, &[u32])], count: usize) -> Option<u32> {
    let mut cur_id = None;
    let mut params = 0usize;
    for (op, operands) in insts {
        match *op {
            OP_FUNCTION => {
                cur_id = Some(operands[1]);
                params = 0;
            }
            55 => params += 1,
            OP_FUNCTION_END => {
                if params == count {
                    return cur_id;
                }
                cur_id = None;
            }
            _ => {}
        }
    }
    None
}

fn find_typed_encode(insts: &[(u32, &[u32])]) -> Option<u32> {
    let u32_ty = type_32(insts, 21);
    for (op, operands) in insts {
        if *op != OP_FUNCTION {
            continue;
        }
        let fn_id = operands[1];
        let fn_ty = operands[3];
        let Some(ty_ops) = insts
            .iter()
            .find(|(top, tops)| *top == OP_TYPE_FUNCTION && tops[0] == fn_ty)
            .map(|(_, tops)| *tops)
        else {
            continue;
        };
        if ty_ops.len() == 5 && ty_ops[1..5] == [u32_ty; 4] {
            return Some(fn_id);
        }
    }
    None
}

#[test]
fn typed_helpers_and_runtime_store_use_structured_control_flow() {
    let one = single_load_module(0, 1);
    let four = single_load_module(3, 4);
    let d16 = single_load_module(0x80, 1);
    validate_vulkan_spirv("rt_cf_one", &one.words);
    validate_vulkan_spirv("rt_cf_four", &four.words);
    validate_vulkan_spirv("rt_cf_d16", &d16.words);

    for (label, module) in [("one", &one), ("four", &four), ("d16", &d16)] {
        let insts = instructions(&module.words);
        let decode_id = find_fn_by_param_count(&insts, 8).expect("typed_decode");
        let dec_ops = fn_opcodes(&insts, decode_id);
        assert!(
            dec_ops.contains(&OP_SWITCH),
            "{label}: typed_decode should emit OpSwitch"
        );
        assert!(
            dec_ops.contains(&OP_SELECTION_MERGE)
                && dec_ops.contains(&OP_BRANCH_CONDITIONAL)
                && dec_ops.contains(&OP_PHI),
            "{label}: typed_decode should emit structured CF with OpPhi"
        );

        let (rt_fns, d16_fns) = helper_functions_by_sig(&insts);
        let rt_ops = fn_opcodes(&insts, rt_fns[0]);
        assert!(
            rt_ops.contains(&OP_SELECTION_MERGE)
                && rt_ops.contains(&OP_BRANCH_CONDITIONAL)
                && rt_ops.contains(&OP_PHI),
            "{label}: rt_load_helper should emit structured CF with OpPhi"
        );
        if label == "d16" {
            let d16_ops = fn_opcodes(&insts, d16_fns[0]);
            assert!(
                d16_ops.contains(&OP_SELECTION_MERGE)
                    && d16_ops.contains(&OP_BRANCH_CONDITIONAL)
                    && d16_ops.contains(&OP_PHI),
                "rt_load_d16_half_helper should emit structured CF with OpPhi"
            );
        }
    }

    // Runtime buffer_store_format_xyzw in a straight-line block:
    // typed_encode emits OpSwitch and main emits structured store branching.
    let mut st = vec![vop1(1, 1, 0x80)];
    for i in 0..4u32 {
        st.push(vop1(1, 2 + i, 8 + i));
    }
    st.extend(mubuf_format(7, 2, 1, 4, true, false));
    st.push(S_ENDPGM);
    let st_mod = emit_compute(&build(&st, false), &no_io(), 12, [1, 1, 1]).expect("rt store");
    validate_vulkan_spirv("rt_cf_store", &st_mod.words);
    let st_insts = instructions(&st_mod.words);
    let encode_id = find_typed_encode(&st_insts).expect("typed_encode");
    let enc_ops = fn_opcodes(&st_insts, encode_id);
    assert!(
        enc_ops.contains(&OP_SWITCH)
            && enc_ops.contains(&OP_SELECTION_MERGE)
            && enc_ops.contains(&OP_BRANCH_CONDITIONAL)
            && enc_ops.contains(&OP_PHI),
        "typed_encode should emit OpSwitch + structured CF with OpPhi"
    );
    let main_id = st_insts
        .iter()
        .find_map(|(op, ops)| (*op == 15 && ops.len() >= 2).then(|| ops[1]))
        .expect("main entry");
    let main_ops = fn_opcodes(&st_insts, main_id);
    assert!(
        main_ops.contains(&OP_SELECTION_MERGE) && main_ops.contains(&OP_BRANCH_CONDITIONAL),
        "straight-line runtime buffer_store_format should emit structured branching in main"
    );
}

#[test]
fn runtime_buffer_store_in_loop_header_validates_and_executes() {
    // Single-block loop (header == latch with live OpPhi counter s8):
    // verifies the unsplit fallback keeps OpPhi predecessors and OpLoopMerge valid.
    let mut words = vec![
        0xBE88_0380,      // 0: s_mov_b32 s8, 0 (index)
        vop1(1, 2, 0x80), // 1: v2 = 0
    ];
    // loop (word 2):
    words.extend([
        vop1(1, 1, 8), // 2: v1 = s8 (idxen)
        0x4A04_048A,   // 3: v_add_nc_u32 v2, 10, v2 (0x8A = 10)
    ]);
    // 4..=5: buffer_store_format_x v2, v1, s[4:7], 0 idxen
    words.extend(mubuf_format(4, 2, 1, 4, false, true));
    words.extend([
        0x8008_8108, // 6: s_add_u32 s8, s8, 1
        0xBF0A_8408, // 7: s_cmp_lt_u32 s8, 4 (inline 132 = 4)
        0xBF85_FFF9, // 8: s_cbranch_scc1 loop (word 2: 2 - 9 = -7 = 0xFFF9)
        S_ENDPGM,    // 9
    ]);
    let module = emit_compute(&build(&words, false), &no_io(), 8, [1, 1, 1]).expect("loop store");
    validate_vulkan_spirv("rt_store_in_loop_header", &module.words);

    let mut mem = BTreeMap::new();
    put_bytes(&mut mem, BUF, &[0u8; 16]);
    eval_spirv(
        &module.words,
        &push_with_desc(vsharp(4, 4, (20 << 12) | 0xFAC)), // 32_UINT
        &mut mem,
    );
    let got: Vec<u32> = (0..4u64).map(|i| mem[&(BUF + 4 * i)]).collect();
    assert_eq!(got, vec![10, 20, 30, 40]);
}
