//! #359: a real `soffset` SGPR on MUBUF and `s_buffer_load_*`.
//!
//! The ISA model (RDNA2 guide, independent of the emitter): for SMEM
//! buffers section 7.2.1 defines the checked offset as "offset = OFFSET +
//! SOFFSET", so dword `i` is checked at raw `imm + (soffset & !3) + 4i`
//! (a negative immediate is always out of bounds). For MUBUF, Table 35
//! mode 3's note says "Raw: In this mode, num_records is reduced by
//! sgpr_offset" — the raw byte check is `byte_off + soffset + access <=
//! num_records` — while the structured mode-0 check is "(index >=
//! NumRecords) | (offset >= stride)" with `sgpr_offset` outside the
//! `offset` term (section 8.1.5: "Final Address = const_base +
//! sgpr_offset + buffer_offset"). Raw mode 2 and structured mode 3 with a
//! real soffset are unsettled by that text and are out of bounds.
//!
//! Every case executes the emitted module with the interpreter in
//! `tests/mod.rs` and compares the loaded/stored dwords with that model
//! written out in each case. The address is the V# base (low two bits
//! ignored for a dword access) plus the dword-aligned immediate and
//! voffset, plus the soffset (dword-aligned for a dword access, exact for
//! a byte access), and the final address must stay inside the V#'s 48
//! bits. The MUBUF soffset program (OOB_SELECT 3 in its descriptor word 3)
//! is the same words as the `mubuf` demo's soffset section
//! (`bin/mubuf.rs`); the `s_buffer_load` program is the `smem` demo's
//! (`bin/smem.rs`).
use super::*;
use std::collections::BTreeMap;

const TABLE: u64 = 0x0000_0002_0000_0000;
const OUT: u64 = 0x0000_0003_0000_0000;
const TOP: u64 = 0xFFFF_FFFF_FFFF_F000;
const NULL: u32 = crate::gfx10::NULL as u32;
const S_ENDPGM: u32 = 0xBF81_0000;

fn v_mov_lit(reg: u32, value: u32) -> [u32; 2] {
    [0x7E00_0200 | (reg << 17) | 0x2FF, value]
}

/// `buffer_<op> vdata, vaddr, s[base:base+4], s<soffset> offen offset:<imm>`.
fn mubuf_soff(op: u32, data: u32, addr: u32, base: u32, soffset: u32, imm: u16) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | u32::from(imm) | (1 << 12),
        (soffset << 24) | ((base / 4) << 16) | (data << 8) | addr,
    ]
}

/// `global_store_dword v<data>, v0, s[out:out+2] offset:<off>` (v0 is the
/// byte offset a preceding `v_mov_lit(0, ..)` set, or the literal form below).
fn global_store_lit(data: u32, out_saddr: u32, off: u32) -> [u32; 2] {
    [0xDC70_8000 | off, (out_saddr << 16) | (data << 8)]
}

fn table_memory(base: u64) -> BTreeMap<u64, u32> {
    let mut mem = BTreeMap::new();
    for i in 0..64u64 {
        mem.insert(base + 4 * i, 1000 + i as u32);
    }
    mem
}

fn push_desc(base: u64, size: u32, soff_a: u32, soff_b: u32) -> Vec<u32> {
    push_desc_w3(base, size, soff_a, soff_b, 0)
}

fn push_desc_w3(base: u64, size: u32, soff_a: u32, soff_b: u32, word3: u32) -> Vec<u32> {
    vec![
        base as u32,
        ((base >> 32) as u32) & 0xFFFF,
        size,
        word3,
        OUT as u32,
        (OUT >> 32) as u32,
        soff_a,
        soff_b,
    ]
}

/// The MUBUF soffset program: descriptor in s0..s3, output pair s4..s5,
/// soffsets s6/s7. Loads v4 (imm 4), v[5:6] (imm 60, x2), v7 (soff B, imm 0)
/// and v8 (imm 5) come before the stores v10=99 (soff A, imm 8) and v11=77
/// (soff B, imm 0); every loaded dword is stored to OUT in order. The same
/// words as the `mubuf` demo's soffset section.
fn mubuf_soffset_words() -> Vec<u32> {
    let mut words = vec![0x7E00_0280, 0x7E04_0280]; // v_mov_b32 v0, 0 ; v_mov_b32 v2, 0
    words.extend(mubuf_soff(0x00C, 4, 2, 0, 6, 4)); // buffer_load_dword v4, s6 off:4
    words.extend(mubuf_soff(0x00D, 5, 2, 0, 6, 60)); // buffer_load_dwordx2 v[5:6], s6 off:60
    words.extend(mubuf_soff(0x00C, 7, 2, 0, 7, 0)); // buffer_load_dword v7, s7
    words.extend(mubuf_soff(0x00C, 8, 2, 0, 6, 5)); // buffer_load_dword v8, s6 off:5
    words.extend(v_mov_lit(10, 99));
    words.extend(v_mov_lit(11, 77));
    words.extend(mubuf_soff(0x01C, 10, 2, 0, 6, 8)); // buffer_store_dword v10, s6 off:8
    words.extend(mubuf_soff(0x01C, 11, 2, 0, 7, 0)); // buffer_store_dword v11, s7
    for (i, reg) in [4u32, 5, 6, 7, 8].iter().enumerate() {
        words.extend(global_store_lit(*reg, 4, 4 * i as u32));
    }
    words.push(S_ENDPGM);
    words
}

fn run_mubuf_soffset(base: u64, soff_a: u32, soff_b: u32) -> (Vec<u32>, BTreeMap<u64, u32>) {
    let module = emit_compute(
        &build(&mubuf_soffset_words(), false),
        &no_io(),
        8,
        [1, 1, 1],
    )
    .expect("the soffset program translates");
    dump_module("mubuf_soffset", &module.words);
    let mut mem = table_memory(base);
    if base == TOP {
        mem.insert(TOP, 4242);
        mem.insert(TOP + 4, 4243);
    }
    // OOB_SELECT 3: the documented raw mode ("num_records is reduced by
    // sgpr_offset"), so the raw byte check counts the soffset. At TOP the
    // size is u32::MAX so only the 48-bit space check can drop the access.
    let size = if base == TOP { 0xFFFF_FFFF } else { 64 };
    let push = push_desc_w3(base, size, soff_a, soff_b, 3 << 28);
    eval_spirv(&module.words, &push, &mut mem);
    let outs = (0..5u64).map(|i| mem[&(OUT + 4 * i)]).collect();
    (outs, mem)
}

#[test]
fn a_mubuf_soffset_counts_toward_the_raw_byte_check() {
    // Raw mode 3, soff A=8, B=200: the check is byte_off + soffset + access
    // <= 64. v4 at imm 4 (4+8+4 <= 64) reads dword 3; the x2 at imm 60
    // (60+8+8 > 64) is wholly out of bounds; v7 at soffset 200 is past the
    // size and reads 0; the store at imm 8 + soffset 8 lands, the store at
    // soffset 200 is dropped.
    let (outs, mem) = run_mubuf_soffset(TABLE, 8, 200);
    assert_eq!(outs, [1003, 0, 0, 0, 1003]);
    assert_eq!(mem[&(TABLE + 16)], 99, "store at imm 8 + soffset 8");
    assert_eq!(mem[&(TABLE + 200)], 1050, "store at soffset 200 dropped");
    assert_eq!(mem[&TABLE], 1000);

    // soff A=0x42 aligns to 0x40 as its own component: v4's check is
    // 4+64+4 > 64, so it and the imm-8 store are out of bounds, while the
    // soffset-0 load and store at imm 0 still land.
    let (outs, mem) = run_mubuf_soffset(TABLE, 0x42, 0);
    assert_eq!(outs, [0, 0, 0, 1000, 0]);
    assert_eq!(
        mem[&(TABLE + 72)],
        1018,
        "store at imm 8 + aligned 0x40 dropped"
    );
    assert_eq!(mem[&TABLE], 77, "store at soffset 0");

    // soff A=3 aligns to 0 as its own component: imm 5 reads dword 1, not
    // dword 2 (which a sum-then-align would give).
    let (outs, mem) = run_mubuf_soffset(TABLE, 3, 0);
    assert_eq!(outs, [1001, 0, 0, 1000, 1001]);
    assert_eq!(mem[&(TABLE + 8)], 99, "store at imm 8 + aligned 0");
}

#[test]
fn a_mubuf_soffset_past_the_48_bit_space_is_out_of_bounds() {
    // Base TOP with soffset 0x1000: the final address is exactly 2^48, so
    // the space check drops the access even though the imm bounds pass,
    // while the null-soffset load at TOP still reads.
    let (outs, mem) = run_mubuf_soffset(TOP, 0x1000, 0);
    assert_eq!(outs, [0, 0, 0, 4242, 0]);
    assert_eq!(mem[&TOP], 77, "the soffset-0 store at TOP landed");
    assert!(
        !mem.contains_key(&TOP.wrapping_add(0x1008)),
        "the out-of-space store wrote nothing"
    );
}

/// `s_buffer_load_dword* sdata, s[0:3], s<soffset> offset:<imm>`.
fn smem_buf(op: u32, sdata: u32, base: u32, soffset: u32, imm: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (base >> 1),
        (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
    ]
}

/// The `s_buffer_load` soffset program: descriptor in s0..s3, output pair
/// s4..s5, soffsets s6/s7. The same words as the `smem` demo's
/// `s_buffer_load` soffset section.
fn s_buffer_soffset_words() -> Vec<u32> {
    let mut words = Vec::new();
    words.extend(smem_buf(9, 8, 0, 6, 4)); // s_buffer_load_dwordx2 s[8:9], s6 off:4
    words.extend(smem_buf(8, 10, 0, 7, 0)); // s_buffer_load_dword s10, s7
    words.extend(smem_buf(9, 12, 0, 6, 60)); // s_buffer_load_dwordx2 s[12:13], s6 off:60
    words.extend(smem_buf(8, 14, 0, 6, -4)); // s_buffer_load_dword s14, s6 off:-4
    words.extend(smem_buf(8, 16, 0, 6, 5)); // s_buffer_load_dword s16, s6 off:5
    for (i, src) in [8u32, 9, 10, 12, 13, 14, 16].iter().enumerate() {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4*i)
        words.push(4 * i as u32);
        words.push(0x7E02_0200 | *src); // v_mov_b32 v1, s<src>
        words.extend(global_store_lit(1, 4, 0));
    }
    words.push(S_ENDPGM);
    words
}

fn run_s_buffer_soffset(base: u64, soff_a: u32, soff_b: u32) -> Vec<u32> {
    let module = emit_compute(
        &build(&s_buffer_soffset_words(), false),
        &no_io(),
        8,
        [1, 1, 1],
    )
    .expect("the s_buffer soffset program translates");
    dump_module("s_buffer_soffset", &module.words);
    let mut mem = table_memory(base);
    if base == TOP {
        mem.insert(TOP, 4242);
        mem.insert(TOP + 4, 4243);
    }
    // At TOP the size is u32::MAX so only the 48-bit space check drops it.
    let size = if base == TOP { 0xFFFF_FFFF } else { 64 };
    let push = push_desc(base, size, soff_a, soff_b);
    eval_spirv(&module.words, &push, &mut mem);
    (0..7u64).map(|i| mem[&(OUT + 4 * i)]).collect()
}

#[test]
fn an_s_buffer_soffset_is_part_of_the_checked_offset() {
    // Section 7.2.1: offset = OFFSET + SOFFSET, checked per dword at
    // imm + (soffset & !3) + 4i against 64. A=8, B=200: x2 at imm 4 reads
    // dwords 3,4 (4+8 and 8+8 in bounds); B at imm 0 is past the size
    // (200 >= 64) and reads 0; x2 at imm 60 is past it too (68, 72 >= 64);
    // imm -4 reads zero even with a real soffset; imm 5 with A=8 reads
    // dword 3 (checked 5+8, addressed 4+8).
    assert_eq!(
        run_s_buffer_soffset(TABLE, 8, 200),
        [1003, 1004, 0, 0, 0, 0, 1003]
    );
    // A=3 aligns to 0 as its own component: imm 5 reads dword 1, and the
    // x2 at 60 reads dword 15 (not 17).
    assert_eq!(
        run_s_buffer_soffset(TABLE, 3, 0),
        [1001, 1002, 1000, 1015, 0, 0, 1001]
    );
    // A=0x1000 at TOP puts the address at 2^48: out of bounds, while the
    // null-soffset load at TOP reads.
    assert_eq!(
        run_s_buffer_soffset(TOP, 0x1000, 0),
        [0, 0, 4242, 0, 0, 0, 0]
    );
}

#[test]
fn a_subword_mubuf_soffset_is_exact_not_aligned() {
    // buffer_load_ubyte/store_byte keep the exact byte offset: soffset 3
    // with imm 1 reads byte 4 (0xE9, the low byte of dword 1 = 1001), and
    // the store at imm 2 lands on byte 5. With soffset 0 they read and
    // write bytes 1 and 2 of dword 0 (1000 = 0x3E8).
    fn words() -> Vec<u32> {
        let mut w = vec![0x7E00_0280, 0x7E04_0280]; // v0 = 0 ; v2 = 0
        w.extend(mubuf_soff(0x008, 4, 2, 0, 6, 1)); // buffer_load_ubyte v4, s6 off:1
        w.extend(v_mov_lit(10, 0xAB));
        w.extend(mubuf_soff(0x018, 10, 2, 0, 6, 2)); // buffer_store_byte v10, s6 off:2
        w.extend(global_store_lit(4, 4, 0));
        w.push(S_ENDPGM);
        w
    }
    let module = emit_compute(&build(&words(), false), &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("mubuf_subword_soffset", &module.words);
    for (soff, want_byte, want_dword0, want_dword1) in [
        (3u32, 0xE9u32, 1000u32, 0x0000_ABE9u32),
        (0, 0x03, 0x00AB_03E8, 1001),
    ] {
        let mut mem = table_memory(TABLE);
        eval_spirv(&module.words, &push_desc(TABLE, 64, soff, 0), &mut mem);
        assert_eq!(mem[&OUT], want_byte, "soff {soff}");
        assert_eq!(mem[&TABLE], want_dword0, "soff {soff} dword 0");
        assert_eq!(mem[&(TABLE + 4)], want_dword1, "soff {soff} dword 1");
    }
}

#[test]
fn a_mubuf_and_s_buffer_soffset_of_an_undefined_or_mask_register_is_refused() {
    // s6 is real but not pushed (push_dwords = 4): not defined.
    let mut words = vec![0x7E04_0280];
    words.extend(mubuf_soff(0x00C, 4, 2, 0, 6, 0));
    words.push(S_ENDPGM);
    let program = build(&words, false);
    assert_eq!(
        compute_refusal(&program, 4),
        "buffer soffset is not defined"
    );
    // s5 as an s_buffer soffset with only the descriptor pushed.
    let program = build(
        &smem_buf(8, 4, 0, 5, 0)
            .iter()
            .copied()
            .chain([S_ENDPGM])
            .collect::<Vec<_>>(),
        false,
    );
    assert_eq!(compute_refusal(&program, 4), "smem soffset is not defined");
    // VCC (106) and exec_hi (127) are masks, not offset registers.
    for code in [106u32, 127] {
        let mut words = vec![0x7E04_0280];
        words.extend(mubuf_soff(0x00C, 4, 2, 0, code, 0));
        words.push(S_ENDPGM);
        assert_eq!(
            compute_refusal(&build(&words, false), 8),
            "buffer soffset",
            "code {code}"
        );
        let program = build(
            &smem_buf(8, 4, 0, code, 0)
                .iter()
                .copied()
                .chain([S_ENDPGM])
                .collect::<Vec<_>>(),
            false,
        );
        assert_eq!(compute_refusal(&program, 8), "smem soffset", "code {code}");
    }
    // Inline float constants (240..=248), vccz/execz (251/252), literal (255),
    // and unmodeled M0 (124) stay refused as "buffer soffset" / "smem soffset".
    for code in [124u32, 240, 242, 248, 251, 252, 255] {
        let mut words = vec![0x7E04_0280];
        words.extend(mubuf_soff(0x00C, 4, 2, 0, code, 0));
        words.push(S_ENDPGM);
        assert_eq!(
            compute_refusal(&build(&words, false), 8),
            "buffer soffset",
            "mubuf code {code}"
        );
    }
    // Same refusal on runtime-format buffer_load_format_x (opcode 0x000) and
    // static MTBUF tbuffer_load_format_x (242 = 1.0).
    let mut rt_words = vec![0x7E04_0280];
    rt_words.extend(mubuf_soff(0x000, 4, 2, 0, 242, 0));
    rt_words.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&rt_words, false), 8),
        "buffer soffset"
    );
    let mtbuf_float = [
        0xE800_0000 | (22 << 19) | (1 << 12),
        (242 << 24) | (2 << 8) | 1,
    ];
    let mut tb_words = vec![0x7E02_0280];
    tb_words.extend(mtbuf_float);
    tb_words.push(S_ENDPGM);
    assert_eq!(
        compute_refusal(&build(&tb_words, false), 8),
        "buffer soffset"
    );
    // SMEM machine encoding has a 7-bit SOFFSET field (0..=127), so unmodeled
    // M0 (124) decodes directly while inline float Const(242) is exercised on
    // `Fields::Smem`.
    let mut m0_smem = build(
        &smem_buf(8, 4, 0, 124, 0)
            .into_iter()
            .chain([S_ENDPGM])
            .collect::<Vec<_>>(),
        false,
    );
    assert_eq!(compute_refusal(&m0_smem, 8), "smem soffset");
    if let crate::gfx10::Fields::Smem { soffset, .. } = &mut m0_smem.blocks[0].insts[0].fields {
        *soffset = crate::gfx10::Operand::Const(242);
    }
    assert_eq!(compute_refusal(&m0_smem, 8), "smem soffset");
}

#[test]
fn a_buffer_atomic_soffset_counts_toward_the_raw_check() {
    // buffer_atomic_add (glc: old value returned in v4) with soffset s6=8
    // at imm 8: the raw check is 8+8+4 <= 64, and the atomic lands on
    // dword 4 (imm 8 + soffset 8).
    let mut words = vec![0x7E00_0280u32, 0x7E04_0280]; // v0 = 0 ; v2 = 0
    words.extend(v_mov_lit(4, 5));
    // buffer_atomic_add v4, v2, s[0:3], s6 offen glc offset:8 (opcode 0x32)
    words.extend([
        0xE000_0000 | (0x32 << 18) | (1 << 14) | (1 << 12) | 8,
        (6 << 24) | (4 << 8) | 2,
    ]);
    words.extend(global_store_lit(4, 4, 0));
    words.push(S_ENDPGM);
    let module = emit_compute(&build(&words, false), &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("mubuf_atomic_soffset", &module.words);
    let mut mem = table_memory(TABLE);
    eval_spirv(&module.words, &push_desc(TABLE, 64, 8, 0), &mut mem);
    assert_eq!(mem[&OUT], 1004, "old value from dword 4");
    assert_eq!(mem[&(TABLE + 16)], 1009, "dword 4 += 5");

    // Out of bounds under the raw check (8+200+4 > 64): no RMW is
    // performed and the glc return is 0.
    let mut mem = table_memory(TABLE);
    eval_spirv(&module.words, &push_desc(TABLE, 64, 200, 0), &mut mem);
    assert_eq!(mem[&OUT], 0, "OOB atomic returns 0");
    assert_eq!(mem[&(TABLE + 208)], 1052, "OOB atomic wrote nothing");
    assert_eq!(mem[&(TABLE + 16)], 1004, "dword 4 untouched");
}

#[test]
fn a_tbuffer_soffset_counts_toward_the_raw_check() {
    // MTBUF with a real soffset shares the MUBUF address path: format 22
    // (32_FLOAT), load at imm 4 + soffset, store at imm 8 + soffset.
    fn mtbuf_soff(
        op: u32,
        format: u32,
        vdata: u32,
        vaddr: u32,
        soffset: u32,
        imm: u32,
    ) -> [u32; 2] {
        [
            0xE800_0000 | format << 19 | (op & 7) << 16 | (1 << 12) | imm,
            (soffset << 24) | (op >> 3 & 1) << 21 | (0 << 16) | (vdata << 8) | vaddr,
        ]
    }
    let mut words = vec![0x7E00_0280, 0x7E02_0280]; // v0 = 0 ; v1 = 0
    words.extend(v_mov_lit(3, 0x4049_0FDB));
    words.extend(mtbuf_soff(0, 22, 2, 1, 6, 4)); // tbuffer_load_format_x v2, s6 off:4
    words.extend(mtbuf_soff(4, 22, 3, 1, 6, 8)); // tbuffer_store_format_x v3, s6 off:8
    words.extend(global_store_lit(2, 4, 0));
    words.push(S_ENDPGM);
    let module = emit_compute(&build(&words, false), &no_io(), 7, [1, 1, 1]).expect("emit");
    dump_module("tbuffer_soffset", &module.words);
    for (soff, want_load, want_table4) in [
        (8u32, 0x3F80_0000u32, 0x4049_0FDB),
        (0, 1001, 0x4049_0FDB),
        // Raw check past the size (4+200+4 > 64): the load reads 0 and
        // the store at imm 8 + 200 is dropped.
        (200, 0, 1052),
    ] {
        let mut mem = table_memory(TABLE);
        mem.insert(TABLE + 12, 0x3F80_0000); // dword 3: 1.0f
        let mut push = push_desc(TABLE, 64, soff, 0);
        push.truncate(7);
        eval_spirv(&module.words, &push, &mut mem);
        assert_eq!(mem[&OUT], want_load, "soff {soff}");
        let at = TABLE + u64::from(soff) + 8;
        assert_eq!(mem[&at], want_table4, "soff {soff} stored dword");
    }
    let _ = NULL;
}

/// `buffer_<op> vdata, vindex, s[base:base+4], s<soffset> idxen` (no offen).
fn buf_idx(op: u32, data: u32, idx: u32, base: u32, soffset: u32) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (1 << 13),
        (soffset << 24) | ((base / 4) << 16) | (data << 8) | idx,
    ]
}

#[test]
fn a_structured_soffset_is_outside_the_structured_check() {
    // Structured mode 0, "(index >= NumRecords) | (offset >= stride)":
    // sgpr_offset is not part of the offset term, so a soffset of 200 does
    // not fail the check and the access lands at base + index*stride + 200
    // in the backing. An index at NumRecords is out of bounds as usual.
    fn words(index: u32) -> Vec<u32> {
        let mut w = vec![0x7E00_0280]; // v0 = 0
        w.extend(v_mov_lit(1, index));
        w.extend(buf_idx(0x00C, 4, 1, 0, 6)); // buffer_load_dword v4, v1 idxen s6
        w.extend(v_mov_lit(10, 77));
        w.extend(buf_idx(0x01C, 10, 1, 0, 6)); // buffer_store_dword v10, v1 idxen s6
        w.extend(global_store_lit(4, 4, 0));
        w.push(S_ENDPGM);
        w
    }
    let module = |index: u32| {
        let m = emit_compute(&build(&words(index), false), &no_io(), 8, [1, 1, 1])
            .expect("structured soffset program translates");
        dump_module(&format!("mubuf_structured_soffset_i{index}"), &m.words);
        m
    };
    let push_struct = |soff: u32| {
        vec![
            TABLE as u32,
            ((TABLE >> 32) as u32) & 0xFFFF | (16 << 16),
            4,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
            soff,
            0,
        ]
    };
    let mut mem = table_memory(TABLE);
    eval_spirv(&module(0).words, &push_struct(200), &mut mem);
    assert_eq!(mem[&OUT], 1050, "index 0 + soffset 200 reads dword 50");
    assert_eq!(mem[&(TABLE + 200)], 77, "structured store at +200 landed");
    let mut mem = table_memory(TABLE);
    eval_spirv(&module(2).words, &push_struct(8), &mut mem);
    assert_eq!(mem[&OUT], 1010, "index 2*16 + soffset 8 reads dword 10");
    assert_eq!(mem[&(TABLE + 40)], 77);
    let mut mem = table_memory(TABLE);
    eval_spirv(&module(4).words, &push_struct(0), &mut mem);
    assert_eq!(mem[&OUT], 0, "index 4 >= NumRecords 4 is out of bounds");
    assert_eq!(mem[&(TABLE + 64)], 1016, "the OOB store wrote nothing");
}

#[test]
fn a_soffset_is_outside_raw_mode_2_and_the_structured_checks() {
    // Structured mode 3 with a real soffset: the reduction note is
    // raw-scoped, so structured mode 3 keeps its formula (byte_off =
    // index*stride + offset; 0 + 4 <= NUM_RECORDS 4) with the soffset
    // outside it: index 0 + soffset 8 reads dword 2.
    fn struct_words() -> Vec<u32> {
        let mut w = vec![0x7E00_0280, 0x7E02_0280]; // v0 = 0 ; v1 = 0 (index)
        w.extend(buf_idx(0x00C, 4, 1, 0, 6));
        w.extend(global_store_lit(4, 4, 0));
        w.push(S_ENDPGM);
        w
    }
    let module =
        emit_compute(&build(&struct_words(), false), &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("mubuf_structured_mode3_soffset", &module.words);
    let mut push = push_desc_w3(TABLE, 4, 8, 0, 3 << 28);
    push[1] |= 16 << 16; // stride 16: NUM_RECORDS 4 is a record count here
    let mut mem = table_memory(TABLE);
    eval_spirv(&module.words, &push, &mut mem);
    assert_eq!(
        mem[&OUT], 1002,
        "structured mode 3 + soffset 8 reads dword 2"
    );

    // Raw mode 2: Table 35 row 2 is `(NumRecords == 0)`, "do not check
    // bounds" - no offset term, so soffset 8 at off 0 reads dword 2.
    let mut words = vec![0x7E00_0280, 0x7E04_0280]; // v0 = 0 ; v2 = 0
    words.extend(mubuf_soff(0x00C, 4, 2, 0, 6, 0));
    words.extend(global_store_lit(4, 4, 0));
    words.push(S_ENDPGM);
    let module = emit_compute(&build(&words, false), &no_io(), 8, [1, 1, 1]).expect("emit");
    dump_module("mubuf_raw_mode2_soffset", &module.words);
    let mut mem = table_memory(TABLE);
    eval_spirv(
        &module.words,
        &push_desc_w3(TABLE, 64, 8, 0, 2 << 28),
        &mut mem,
    );
    assert_eq!(mem[&OUT], 1002, "raw mode 2 + soffset 8 reads dword 2");

    // The raw reduced limit uses the full sgpr_offset (the same module;
    // word 3 is runtime data): N=5, off 0, access 4, soffset 3 ->
    // 3+4 > 5 is out of bounds (the dword-aligned address component
    // would be 0); soffset 1 fits (1+4 <= 5) and reads dword 0.
    for (soff, want) in [(3u32, 0u32), (1, 1000)] {
        let mut mem = table_memory(TABLE);
        eval_spirv(
            &module.words,
            &push_desc_w3(TABLE, 5, soff, 0, 3 << 28),
            &mut mem,
        );
        assert_eq!(mem[&OUT], want, "full soffset {soff} against N=5");
    }

    // Raw mode 2 without a soffset reads dword 0.
    let mut words = vec![0x7E00_0280, 0x7E04_0280];
    words.extend(mubuf_soff(0x00C, 4, 2, 0, NULL, 0));
    words.extend(global_store_lit(4, 4, 0));
    words.push(S_ENDPGM);
    let module = emit_compute(&build(&words, false), &no_io(), 8, [1, 1, 1]).expect("emit");
    let mut mem = table_memory(TABLE);
    eval_spirv(
        &module.words,
        &push_desc_w3(TABLE, 64, 8, 0, 2 << 28),
        &mut mem,
    );
    assert_eq!(mem[&OUT], 1000, "raw mode 2 without soffset reads dword 0");
}

#[test]
fn inline_integer_soffset_zero_matches_null_and_offsets_mubuf_ops() {
    // Const(128) (inline 0) must emit the exact same SPIR-V words as NULL.
    let make_single = |soff: u32| {
        let mut w = vec![0x7E00_0280u32, 0x7E04_0280];
        w.extend(mubuf_soff(0x00C, 4, 2, 0, soff, 8));
        w.extend(global_store_lit(4, 4, 0));
        w.push(S_ENDPGM);
        emit_compute(&build(&w, false), &no_io(), 6, [1, 1, 1]).expect("emit")
    };
    let null_mod = make_single(NULL);
    let zero_mod = make_single(128);
    assert_eq!(zero_mod.words, null_mod.words, "Const(128) matches NULL");

    // Inline integer soffsets across buffer_load_dword, buffer_store_dword,
    // and buffer_atomic_add (glc=1):
    // - Const(128) = 0: load dword 0 (1000)
    // - Const(132) = 4: load dword 1 (1001)
    // - Const(144) = 16: load dword 4 (1004)
    // - Const(144) = 16 at imm 48: 48+16+4 = 68 > 64 -> raw mode 3 OOB (0)
    // - Const(132) = 4: store 91 at dword 1 (byte 4), Const(144) = 16: store 92 at dword 4 (byte 16)
    // - Const(144) = 16 at imm 52: 52+16+4 = 72 > 64 -> store dropped
    // - Const(132) = 4: atomic_add 5 at dword 1 (was 91 -> returns 91, becomes 96)
    // - Const(144) = 16: atomic_add 7 at dword 4 (was 92 -> returns 92, becomes 99)
    // - Const(208) = -16 (0xFFFF_FFF0) at imm 0: raw mode 3 OOB -> atomic returns 0, load returns 0
    let mut words = vec![0x7E00_0280u32, 0x7E04_0280];
    words.extend(mubuf_soff(0x00C, 4, 2, 0, 128, 0)); // v4 = table[0]
    words.extend(mubuf_soff(0x00C, 5, 2, 0, 132, 0)); // v5 = table[1]
    words.extend(mubuf_soff(0x00C, 6, 2, 0, 144, 0)); // v6 = table[4]
    words.extend(mubuf_soff(0x00C, 7, 2, 0, 144, 48)); // v7 = OOB (48+16+4 > 64)
    words.extend(mubuf_soff(0x00C, 8, 2, 0, 208, 0)); // v8 = OOB (0xFFFF_FFF0)
    words.extend(v_mov_lit(10, 91));
    words.extend(v_mov_lit(11, 92));
    words.extend(mubuf_soff(0x01C, 10, 2, 0, 132, 0)); // store 91 at +4
    words.extend(mubuf_soff(0x01C, 11, 2, 0, 144, 0)); // store 92 at +16
    words.extend(mubuf_soff(0x01C, 11, 2, 0, 144, 52)); // OOB store dropped
    words.extend(v_mov_lit(12, 5));
    words.extend([
        0xE000_0000 | (0x32 << 18) | (1 << 14) | (1 << 12),
        (132 << 24) | (12 << 8) | 2, // atomic_add v12, soff=4 -> old 91, mem 96
    ]);
    words.extend(v_mov_lit(13, 7));
    words.extend([
        0xE000_0000 | (0x32 << 18) | (1 << 14) | (1 << 12),
        (144 << 24) | (13 << 8) | 2, // atomic_add v13, soff=16 -> old 92, mem 99
    ]);
    words.extend(v_mov_lit(14, 11));
    words.extend([
        0xE000_0000 | (0x32 << 18) | (1 << 14) | (1 << 12),
        (208 << 24) | (14 << 8) | 2, // OOB atomic_add (0xFFFF_FFF0) -> returns 0
    ]);
    for (i, reg) in [4u32, 5, 6, 7, 8, 12, 13, 14].iter().enumerate() {
        words.extend(global_store_lit(*reg, 4, 4 * i as u32));
    }
    words.push(S_ENDPGM);
    let module = emit_compute(&build(&words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("mubuf_inline_soffset", &module.words);

    let mut mem = table_memory(TABLE);
    let mut push = push_desc_w3(TABLE, 64, 0, 0, 3 << 28);
    push.truncate(6);
    eval_spirv(&module.words, &push, &mut mem);
    let outs: Vec<u32> = (0..8u64).map(|i| mem[&(OUT + 4 * i)]).collect();
    assert_eq!(outs, [1000, 1001, 1004, 0, 0, 91, 92, 0]);
    assert_eq!(mem[&(TABLE + 4)], 96);
    assert_eq!(mem[&(TABLE + 16)], 99);
    assert_eq!(mem[&(TABLE + 68)], 1017, "OOB store at 52+16 dropped");
}

#[test]
fn inline_negative_soffset_is_unsigned_u32_across_raw_and_structured_modes() {
    // Const(193) = -1 (0xFFFF_FFFF) and Const(208) = -16 (0xFFFF_FFF0) are
    // zero-extended unsigned 32-bit byte offsets, not signed subtraction.
    // Raw mode 3 drops them; raw mode 2 and structured mode 0 keep soffset
    // outside the bounds check and wrap/advance unsigned to base + soffset
    // unless that exceeds the 48-bit address space (TOP).
    let mut raw_words = vec![0x7E00_0280u32, 0x7E04_0280];
    raw_words.extend(mubuf_soff(0x00C, 4, 2, 0, 193, 0)); // soff = 0xFFFF_FFFF (aligns to 0xFFFF_FFFC)
    raw_words.extend(mubuf_soff(0x00C, 5, 2, 0, 208, 0)); // soff = 0xFFFF_FFF0
    raw_words.extend(v_mov_lit(6, 0x5555_6666));
    raw_words.extend(mubuf_soff(0x01C, 6, 2, 0, 193, 0)); // store 0x5555_6666 at 0xFFFF_FFFC
    raw_words.extend(global_store_lit(4, 4, 0));
    raw_words.extend(global_store_lit(5, 4, 4));
    raw_words.push(S_ENDPGM);
    let raw_mod = emit_compute(&build(&raw_words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("mubuf_inline_soffset_neg_raw", &raw_mod.words);

    // Raw mode 3 with size 64: both 0xFFFF_FFFF and 0xFFFF_FFF0 fail raw check.
    let mut mem = table_memory(TABLE);
    mem.insert(TABLE + 0xFFFF_FFFC, 0xAAAA_1111);
    mem.insert(TABLE + 0xFFFF_FFF0, 0xBBBB_2222);
    let mut push3 = push_desc_w3(TABLE, 64, 0, 0, 3 << 28);
    push3.truncate(6);
    eval_spirv(&raw_mod.words, &push3, &mut mem);
    assert_eq!(mem[&OUT], 0, "raw mode 3 drops Const(193)");
    assert_eq!(mem[&(OUT + 4)], 0, "raw mode 3 drops Const(208)");
    assert_eq!(
        mem[&(TABLE + 0xFFFF_FFFC)],
        0xAAAA_1111,
        "raw mode 3 store dropped"
    );

    // Raw mode 2 (OOB_SELECT 2, num_records 64 != 0): accesses base + unsigned u32 soffset.
    let mut mem = table_memory(TABLE);
    mem.insert(TABLE + 0xFFFF_FFFC, 0xAAAA_1111);
    mem.insert(TABLE + 0xFFFF_FFF0, 0xBBBB_2222);
    let mut push2 = push_desc_w3(TABLE, 64, 0, 0, 2 << 28);
    push2.truncate(6);
    eval_spirv(&raw_mod.words, &push2, &mut mem);
    assert_eq!(mem[&OUT], 0xAAAA_1111, "Const(193) reads +0xFFFF_FFFC");
    assert_eq!(
        mem[&(OUT + 4)],
        0xBBBB_2222,
        "Const(208) reads +0xFFFF_FFF0"
    );
    assert_eq!(
        mem[&(TABLE + 0xFFFF_FFFC)],
        0x5555_6666,
        "raw mode 2 store wrote 0x5555_6666 at +0xFFFF_FFFC"
    );

    // Raw mode 2 at TOP: TOP + 0xFFFF_FFF0 > 2^48 -> dropped by 48-bit space check.
    let mut mem = BTreeMap::new();
    let mut push_top = push_desc_w3(TOP, 64, 0, 0, 2 << 28);
    push_top.truncate(6);
    eval_spirv(&raw_mod.words, &push_top, &mut mem);
    assert_eq!(mem[&OUT], 0, "TOP + 0xFFFF_FFFC exceeds 2^48");
    assert_eq!(mem[&(OUT + 4)], 0, "TOP + 0xFFFF_FFF0 exceeds 2^48");

    // Structured mode 0 (stride=16, num_records=4): soffset stays outside the
    // structured check (index=1 < 4, in_elem=0+4 <= 16).
    let mut struct_words = vec![0x7E00_0280u32, 0x7E02_0281]; // v0 = 0 ; v1 = 1 (index)
    struct_words.extend(buf_idx(0x00C, 4, 1, 0, 128)); // +0 -> dword 4 (offset 16)
    struct_words.extend(buf_idx(0x00C, 5, 1, 0, 132)); // +4 -> dword 5 (offset 20)
    struct_words.extend(buf_idx(0x00C, 6, 1, 0, 144)); // +16 -> dword 8 (offset 32)
    struct_words.extend(buf_idx(0x00C, 7, 1, 0, 208)); // +0xFFFF_FFF0
    for (i, reg) in [4u32, 5, 6, 7].iter().enumerate() {
        struct_words.extend(global_store_lit(*reg, 4, 4 * i as u32));
    }
    struct_words.push(S_ENDPGM);
    let struct_mod =
        emit_compute(&build(&struct_words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("mubuf_inline_soffset_struct", &struct_mod.words);

    let mut mem = table_memory(TABLE);
    mem.insert(TABLE + 16 + 0xFFFF_FFF0, 0xCCCC_3333);
    let push_struct = |base: u64| {
        vec![
            base as u32,
            ((base >> 32) as u32) & 0xFFFF | (16 << 16),
            4,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ]
    };
    eval_spirv(&struct_mod.words, &push_struct(TABLE), &mut mem);
    assert_eq!(
        (0..4u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [1004, 1005, 1008, 0xCCCC_3333]
    );
    let mut mem = BTreeMap::new();
    mem.insert(TOP + 16, 555);
    eval_spirv(&struct_mod.words, &push_struct(TOP), &mut mem);
    assert_eq!(mem[&OUT], 555);
    assert_eq!(
        mem[&(OUT + 12)],
        0,
        "structured TOP + 16 + 0xFFFF_FFF0 exceeds 2^48"
    );
}

#[test]
fn inline_integer_soffset_works_on_tbuffer_format_and_s_buffer_load() {
    // Runtime-format `buffer_load_format_x` (op 0) & `buffer_store_format_xyzw` (op 7),
    // plus static MTBUF `tbuffer_load_format_x` & `tbuffer_store_format_x` (format 20 = 32_UINT).
    let mut fmt_words = vec![0x7E00_0280u32, 0x7E04_0280]; // v0=0, v2=0
    fmt_words.extend(mubuf_soff(0x000, 4, 2, 0, 128, 0)); // buffer_load_format_x v4, soff=0
    fmt_words.extend(mubuf_soff(0x000, 5, 2, 0, 132, 0)); // buffer_load_format_x v5, soff=4
    fmt_words.extend(mubuf_soff(0x000, 6, 2, 0, 144, 0)); // buffer_load_format_x v6, soff=16
    fmt_words.extend(mubuf_soff(0x000, 7, 2, 0, 208, 0)); // buffer_load_format_x v7, soff=0xFFFF_FFF0 (OOB)
    for (reg, val) in [(10u32, 301u32), (11, 302), (12, 303), (13, 304)] {
        fmt_words.extend(v_mov_lit(reg, val));
    }
    // buffer_store_format_xyzw v[10:13], v2, s[0:3], 16 offen (opcode 7)
    fmt_words.extend(mubuf_soff(0x007, 10, 2, 0, 144, 0));
    // buffer_store_format_xyzw v[10:13], v2, s[0:3], -16 offen (OOB in raw mode 3)
    fmt_words.extend(mubuf_soff(0x007, 10, 2, 0, 208, 0));
    // MTBUF tbuffer_load_format_x v8, v2, s[0:3], 4 offen format:[32_UINT] (op=0, fmt=20)
    fmt_words.extend([
        0xE800_0000 | (20 << 19) | (1 << 12),
        (132 << 24) | (8 << 8) | 2,
    ]);
    // MTBUF tbuffer_store_format_x v10, v2, s[0:3], 4 offen format:[32_UINT] (op=4, fmt=20)
    fmt_words.extend([
        0xE800_0000 | (20 << 19) | (4 << 16) | (1 << 12),
        (132 << 24) | (10 << 8) | 2,
    ]);
    for (i, reg) in [4u32, 5, 6, 7, 8].iter().enumerate() {
        fmt_words.extend(global_store_lit(*reg, 4, 4 * i as u32));
    }
    fmt_words.push(S_ENDPGM);
    let fmt_mod = emit_compute(&build(&fmt_words, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("mubuf_format_inline_soffset", &fmt_mod.words);

    let mut mem = table_memory(TABLE);
    mem.insert(TABLE + 0xFFFF_FFF0, 0xDEAD_BEEF);
    // Word 3: FORMAT = 75 (32_32_32_32_UINT, 16-byte texel), DST_SEL = XYZW (0xFAC), OOB_SELECT = 3.
    let mut push = push_desc_w3(TABLE, 64, 0, 0, (3 << 28) | (75 << 12) | 0xFAC);
    push.truncate(6);
    eval_spirv(&fmt_mod.words, &push, &mut mem);
    assert_eq!(
        (0..5u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [1000, 1001, 1004, 0, 1001]
    );
    assert_eq!(mem[&(TABLE + 4)], 301, "tbuffer_store_format_x at +4");
    assert_eq!(
        (0..4u64)
            .map(|i| mem[&(TABLE + 16 + 4 * i)])
            .collect::<Vec<_>>(),
        [301, 302, 303, 304],
        "buffer_store_format_xyzw at +16"
    );
    assert_eq!(
        mem[&(TABLE + 0xFFFF_FFF0)],
        0xDEAD_BEEF,
        "OOB Const(208) store dropped"
    );

    // `s_buffer_load_dword` with inline constant soffsets (Fields::Smem adjusted
    // directly because SMEM hardware encoding uses a 7-bit SOFFSET field).
    let mut smem_words = Vec::new();
    for (dst, imm) in [(8u32, 0i32), (9, 0), (10, 0), (11, 48), (12, 0), (13, 0)] {
        smem_words.extend(smem_buf(8, dst, 0, NULL as u32, imm));
    }
    for (i, reg) in (8u32..=13).enumerate() {
        smem_words.push(0x7E00_02FF);
        smem_words.push(4 * i as u32);
        smem_words.push(0x7E02_0200 | reg);
        smem_words.extend(global_store_lit(1, 4, 0));
    }
    smem_words.push(S_ENDPGM);
    let mut smem_prog = build(&smem_words, false);
    for (idx, code) in [128u8, 132, 144, 144, 193, 208].into_iter().enumerate() {
        if let crate::gfx10::Fields::Smem { soffset, .. } =
            &mut smem_prog.blocks[0].insts[idx].fields
        {
            *soffset = crate::gfx10::Operand::Const(code);
        }
    }
    let smem_mod = emit_compute(&smem_prog, &no_io(), 6, [1, 1, 1]).expect("emit smem");
    dump_module("s_buffer_inline_soffset", &smem_mod.words);
    let mut mem = table_memory(TABLE);
    let mut push = push_desc(TABLE, 64, 0, 0);
    push.truncate(6);
    eval_spirv(&smem_mod.words, &push, &mut mem);
    assert_eq!(
        (0..6u64).map(|i| mem[&(OUT + 4 * i)]).collect::<Vec<_>>(),
        [1000, 1001, 1004, 0, 0, 0]
    );
    // Defined M0 (s_mov_b32 m0, 8) is explicitly modeled as u32 and works as soffset.
    let mut m0_words = vec![0x7E00_0280u32, 0x7E04_0280, 0xBEFC_0388]; // s_mov_b32 m0, 8
    m0_words.extend(mubuf_soff(0x00C, 4, 2, 0, 124, 0));
    m0_words.extend(global_store_lit(4, 4, 0));
    m0_words.push(S_ENDPGM);
    let m0_mod = emit_compute(&build(&m0_words, false), &no_io(), 6, [1, 1, 1]).expect("emit m0");
    dump_module("mubuf_defined_m0_soffset", &m0_mod.words);
    let mut mem = table_memory(TABLE);
    eval_spirv(&m0_mod.words, &push, &mut mem);
    assert_eq!(mem[&OUT], 1002, "defined M0=8 reads dword 2");
}
