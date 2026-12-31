//! SW-C1: `s_getpc_b64`/`s_setpc_b64` far jumps and PC-relative `.rodata`
//! SMEM loads (`spirv/pc_rel.rs` + `spirv/emit_stage/pc_rel.rs`).
//!
//! Mirrors the hand-encoded `branches` far-jump program and both `smem --rodata`
//! programs word-for-word, checks emitted values through the SPIR-V
//! interpreter (`dump_module` runs `spirv-val --target-env vulkan1.3` when
//! `GANTRY_SPV_DIR` is set), verifies zero `StorageClass::Private` variables
//! on static-folded `.rodata` loads, and asserts every mandatory refusal by
//! exact `Unsupported { what }` string.

use super::*;
use std::collections::BTreeMap;

const OUT: u64 = 0x1_0000_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const S_NOP: u32 = 0xBF80_0000;
const NULL: u32 = crate::gfx10::NULL as u32;

const fn s_getpc_b64(sdst: u32) -> u32 {
    0xBE80_1F00 | (sdst << 16)
}

const fn s_setpc_b64(ssrc: u32) -> u32 {
    0xBE80_2000 | ssrc
}

const fn s_swappc_b64(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_2100 | (sdst << 16) | ssrc
}

const fn s_branch(simm16: i16) -> u32 {
    0xBF82_0000 | (simm16 as u16 as u32)
}

const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | (simm16 as u16 as u32)
}

const fn s_cbranch_execnz(simm16: i16) -> u32 {
    0xBF89_0000 | (simm16 as u16 as u32)
}

const fn s_mov_const(sdst: u32, code: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | code
}

const fn s_mov_sgpr(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | ssrc
}

const fn s_load(op: u32, sdata: u32, sbase: u32, soffset: u32, imm: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
    ]
}

const fn s_store(op: u32, sdata: u32, sbase: u32, soffset: u32, imm: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
    ]
}

const fn global_store(vaddr: u32, vdata: u32, saddr: u32) -> [u32; 2] {
    [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
}

const fn global_atomic_add(vaddr: u32, vdata: u32, saddr: u32) -> [u32; 2] {
    [0xDCC8_8000, (saddr << 16) | (vdata << 8) | vaddr]
}

const fn mubuf_store_dword(vdata: u32, vaddr: u32, srsrc: u32, soffset: u32) -> [u32; 2] {
    [
        0xE070_0000,
        (soffset << 24) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

const fn mubuf_atomic_add(vdata: u32, vaddr: u32, srsrc: u32, soffset: u32) -> [u32; 2] {
    [
        0xE0C8_0000,
        (soffset << 24) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

fn push_store_out(words: &mut Vec<u32>, src_start: u32, count: u32, out_idx: &mut u32) {
    for j in 0..count {
        words.push(0x7E00_02FF); // v_mov_b32 v0, lit
        words.push(4 * *out_idx);
        words.push(0x7E02_0200 | (src_start + j)); // v_mov_b32 v1, s<src>
        words.extend(global_store(0, 1, 0));
        *out_idx += 1;
    }
}

fn code_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn build_with_code(words: &[u32]) -> Result<Program, ShaderError> {
    crate::ir::build(&code_bytes(words), false, 1)
}

fn run_compute_push(name: &str, words: &[u32], push: &[u32]) -> Vec<u32> {
    let program = build_with_code(words).expect("build");
    let module = emit_compute(&program, &no_io(), push.len() as u32, [1, 1, 1]).expect("emit");
    dump_module(name, &module.words);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, push, &mut mem);
    let max_idx = mem
        .keys()
        .filter(|&&addr| addr >= OUT)
        .map(|&addr| ((addr - OUT) / 4) as usize + 1)
        .max()
        .unwrap_or(0);
    (0..max_idx)
        .map(|i| mem.get(&(OUT + 4 * i as u64)).copied().unwrap_or(0))
        .collect()
}

fn private_var_count(module: &SpirvModule) -> usize {
    instructions(&module.words)
        .into_iter()
        .filter(|(op, ops)| *op == OP_VARIABLE && ops.get(2) == Some(&STORAGE_PRIVATE))
        .count()
}

fn assert_refusal(words: &[u32], push_sgprs: u32, expected: &'static str) {
    let err = match build_with_code(words) {
        Ok(program) => emit_compute(&program, &no_io(), push_sgprs, [1, 1, 1]).unwrap_err(),
        Err(e) => e,
    };
    match err {
        ShaderError::Unsupported { what, .. } => {
            assert_eq!(what, expected, "refusal mismatch");
        }
        other => panic!("expected Unsupported({expected:?}), got {other:?}"),
    }
}

/// Exact mirror of Program 21 in `crates/gantry-host/src/bin/branches.rs`.
#[test]
fn demo_branches_far_jump_executes_forward_and_backward() {
    let far_jump_words: [u32; 21] = [
        0xBF06_8000, //  0: s_cmp_eq_u32 s0, 0
        0xBF85_0005, //  1: s_cbranch_scc1 -> 7
        0xBE88_1F00, //  2: s_getpc_b64 s[8:9] (pc4 = 12)
        0x8008_08B0, //  3: s_add_u32 s8, 48, s8 -> 60 (word 15)
        0x8209_8009, //  4: s_addc_u32 s9, s9, 0
        0xBE80_2008, //  5: s_setpc_b64 s[8:9]
        0xDEAD_BEEF, //  6: skipped poison word
        0xBE85_0383, //  7: s_mov_b32 s5, 3
        0x8005_B205, //  8: join: s_add_u32 s5, s5, 50
        0x7E00_0205, //  9: v_mov_b32 v0, s5
        0x7E02_0280, // 10: v_mov_b32 v1, 0
        0xDC70_8000, // 11: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 12
        0xBF81_0000, // 13: s_endpgm
        0xBAD0_C0DE, // 14: skipped poison word
        0xBE85_038B, // 15: s_mov_b32 s5, 11
        0xBE88_1F00, // 16: s_getpc_b64 s[8:9] (pc4 = 68)
        0xBF80_0000, // 17: s_nop 0
        0x808A_A408, // 18: s_sub_u32 s10, s8, 36 -> 32 (word 8)
        0x828B_8009, // 19: s_subb_u32 s11, s9, 0
        0xBE80_200A, // 20: s_setpc_b64 s[10:11]
    ];
    let program = crate::ir::build(&code_bytes(&far_jump_words), false, 256).expect("build");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("pc_rel_demo_branches_far_jump", &module.words);
    assert_eq!(private_var_count(&module), 0);

    for (s0, expected) in [(0u32, 53u32), (1, 61)] {
        let mut mem = BTreeMap::new();
        eval_spirv(
            &module.words,
            &[s0, 0, OUT as u32, (OUT >> 32) as u32],
            &mut mem,
        );
        assert_eq!(mem.get(&OUT).copied(), Some(expected), "s0={s0}");
    }
}

#[test]
fn far_jump_lookback_commuted_distinct_pair_and_execnz_execute() {
    // s_cbranch_execnz around a forward far jump with 5 intervening instructions,
    // distinct dest pair s[10:11], inline const offset, and backward s_add_u32/-1.
    let words = [
        s_cbranch_execnz(1), // 0: execnz -> word 2 (branch over jump-skip)
        s_branch(10),        // 1: else skip to 12
        s_getpc_b64(8),      // 2: pc4 = 12
        S_NOP,               // 3
        S_NOP,               // 4
        0x800A_08AC,         // 5: s_add_u32 s10, 44, s8 -> 56 (word 14)
        0xBE8C_0387,         // 6: s_mov_b32 s12, 7
        0x820B_8009,         // 7: s_addc_u32 s11, s9, 0
        S_NOP,               // 8
        s_setpc_b64(10),     // 9: jump to word 14
        0xDEAD_BEEF,         // 10: poison
        S_ENDPGM,            // 11
        0xBE8C_0382,         // 12: s_mov_b32 s12, 2
        s_branch(3),         // 13 -> word 17
        0x800C_940C,         // 14: s_add_u32 s12, s12, 20 -> 27
        S_NOP,               // 15
        s_branch(0),         // 16 -> 17
        // 17: store s12 to s[0:1]
        0x7E00_0280, // 17: v_mov_b32 v0, 0
        0x7E02_020C, // 18: v_mov_b32 v1, s12
        0xDC70_8000, // 19
        0x0000_0100, // 20
        S_ENDPGM,    // 21
    ];
    let got = run_compute_push(
        "pc_rel_far_jump_lookback_execnz",
        &words,
        &[OUT as u32, (OUT >> 32) as u32],
    );
    assert_eq!(got, vec![27]);

    // Backward jump using s_add_u32 literal + s_addc_u32 -1.
    let backward = [
        s_branch(1),    // 0 -> 2
        s_branch(5),    // 1 -> 7 (after backward target)
        s_getpc_b64(6), // 2: pc4 = 12
        0x800E_FF06,
        (-8i32) as u32,  // 3..4: s_add_u32 s14, s6, -8 -> byte 4 (word 1)
        0x820F_C107,     // 5: s_addc_u32 s15, s7, -1
        s_setpc_b64(14), // 6 -> word 1
        0xBE84_03AA,     // 7: s_mov_b32 s4, 42 (128+42 = 170 = 0xAA)
        0x7E00_0280,     // 8
        0x7E02_0204,     // 9
        0xDC70_8000,     // 10
        0x0000_0100,     // 11
        S_ENDPGM,        // 12
    ];
    let back_got = run_compute_push(
        "pc_rel_far_jump_backward_addc",
        &backward,
        &[OUT as u32, (OUT >> 32) as u32],
    );
    assert_eq!(back_got, vec![42]);
}

/// Exact mirror of `static_rodata_words()` in `gantry-host/src/bin/smem/rodata.rs`.
#[test]
fn demo_smem_rodata_static_all_widths_fold_to_constants() {
    let static_data: Vec<u32> = (0..31u32).map(|i| 0xCA00_0000 + i).collect();
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let pc4 = words.len() * 4;
    let specs = [(0u32, 1u32), (1, 2), (2, 4), (3, 8), (4, 16)];
    let mut load_fixups = Vec::new();
    let mut out_idx = 0u32;
    let mut data_byte = 0i32;
    for (op, count) in specs {
        let idx = words.len();
        words.extend(s_load(op, 16, 4, NULL, 0));
        load_fixups.push((idx + 1, data_byte));
        push_store_out(&mut words, 16, count, &mut out_idx);
        data_byte += 4 * count as i32;
    }
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    for (word_idx, rel) in load_fixups {
        let imm = (rodata_off as i32 - pc4 as i32) + rel;
        words[word_idx] = (NULL << 25) | ((imm as u32) & 0x001F_FFFF);
    }
    words.extend(&static_data);

    let program = build_with_code(&words).expect("build");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    dump_module("pc_rel_demo_smem_rodata_static", &module.words);
    assert_eq!(
        private_var_count(&module),
        0,
        "static folded .rodata must emit zero OpVariable Private"
    );

    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    let got: Vec<u32> = (0..static_data.len())
        .map(|i| mem.get(&(OUT + 4 * i as u64)).copied().unwrap_or(0))
        .collect();
    assert_eq!(got, static_data);
}

/// Exact mirror of `dynamic_rodata_words()` in `gantry-host/src/bin/smem/rodata.rs`.
#[test]
fn demo_smem_rodata_dynamic_soffset_and_addc_execute() {
    let dynamic_data: Vec<u32> = (0..8u32).map(|i| 0xA000_0000 + i).collect();
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let pc4 = words.len() * 4;
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rodata_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
    words.extend(s_load(1, 8, 6, 2, 0)); // s_load_dwordx2 s[8:9], s[6:7], s2 offset:0
    words.push(0x800A_0306); // s_add_u32 s10, s6, s3
    words.push(0x820B_8007); // s_addc_u32 s11, s7, 0
    words.extend(s_load(1, 12, 10, NULL, 0)); // s_load_dwordx2 s[12:13], s[10:11], null
    let mut out_idx = 0u32;
    push_store_out(&mut words, 8, 2, &mut out_idx);
    push_store_out(&mut words, 12, 2, &mut out_idx);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - pc4) as u32;
    words.extend(&dynamic_data);

    let program = build_with_code(&words).expect("build");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("pc_rel_demo_smem_rodata_dynamic", &module.words);
    assert!(
        assert_function_controls("pc_rel_demo_smem_rodata_dynamic", &module.words).1 >= 1,
        "rodata_load_helper must carry DontInline"
    );
    assert_eq!(
        private_var_count(&module),
        1,
        "one trimmed Private rodata table"
    );

    for (soff, add_lo, expected) in [
        (
            0u32,
            4u32,
            [0xA000_0000, 0xA000_0001, 0xA000_0001, 0xA000_0002],
        ),
        (24, 28, [0xA000_0006, 0xA000_0007, 0xA000_0007, 0]),
        (28, 32, [0xA000_0007, 0, 0, 0]),
        (0xFFFF_FFFC, 0xFFFF_FFFC, [0, 0, 0, 0]),
    ] {
        let mut mem = BTreeMap::new();
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, soff, add_lo],
            &mut mem,
        );
        let got = [
            mem[&OUT],
            mem[&(OUT + 4)],
            mem[&(OUT + 8)],
            mem[&(OUT + 12)],
        ];
        assert_eq!(got, expected, "soff={soff:#x} add_lo={add_lo:#x}");
    }
}

#[test]
fn static_rodata_exceeding_16384_dwords_folds_and_negative_imm_works() {
    // 16385 trailing words (exceeding MAX_RODATA_DWORDS for dynamic, fine for static!)
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let add_lit = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <mid_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
    // Negative immediate reading back to the very first .rodata dword.
    words.extend(s_load(1, 8, 6, NULL, -8));
    let mut out_idx = 0u32;
    push_store_out(&mut words, 8, 2, &mut out_idx);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[add_lit] = (rodata_off + 8 - 4) as u32;
    words.push(0x1111_AAAA);
    words.push(0x2222_BBBB);
    words.resize(words.len() + 16385, 0x3333_CCCC);

    let program = build_with_code(&words).expect("build");
    let module = emit_compute(&program, &no_io(), 2, [1, 1, 1]).expect("emit");
    assert_eq!(private_var_count(&module), 0);
    let mut mem = BTreeMap::new();
    eval_spirv(&module.words, &[OUT as u32, (OUT >> 32) as u32], &mut mem);
    assert_eq!([mem[&OUT], mem[&(OUT + 4)]], [0x1111_AAAA, 0x2222_BBBB]);
}

#[test]
fn static_rodata_works_in_vertex_and_fragment_stages() {
    let root = RootBlock::layout(&[], false).expect("root layout");
    // s_getpc_b64 -> static s_load_dword -> v_mov_b32 -> exp pos0 / mrt0.
    let mut vs_words = vec![
        s_getpc_b64(4), // off 0 -> pc4 = 4
        0,
        0,           // placeholder s_load_dword s6, s[4:5], null offset:...
        0x7E00_0206, // v_mov_b32 v0, s6
        0xF800_08CF, // exp pos0 v0, v0, v0, v0 done
        0x0000_0000,
        S_ENDPGM,
    ];
    let vs_rodata = vs_words.len() * 4;
    let load_vs = s_load(0, 6, 4, NULL, (vs_rodata - 4) as i32);
    vs_words[1] = load_vs[0];
    vs_words[2] = load_vs[1];
    vs_words.push(0x4120_0000); // 10.0f bit pattern

    let vs_prog = build_with_code(&vs_words).expect("vs build");
    let vs_mod = emit_vertex_root(
        &vs_prog,
        &no_io(),
        &root,
        &[],
        VertexOptions { flip_y: false },
    )
    .expect("vs emit");
    dump_module("pc_rel_vertex_static_rodata", &vs_mod.words);
    assert_eq!(private_var_count(&vs_mod), 0);
    let mut vs_mem = BTreeMap::new();
    let out = eval_spirv_stage(&vs_mod.words, &[], &mut vs_mem, &[]);
    assert_eq!(out[&(11, 0)], vec![0x4120_0000; 4]);

    let mut fs_words = vec![
        s_getpc_b64(4),
        0,
        0,
        0x7E00_0206,
        0xF800_080F, // exp mrt0 v0, v0, v0, v0 done
        0x0000_0000,
        S_ENDPGM,
    ];
    let fs_rodata = fs_words.len() * 4;
    let load_fs = s_load(0, 6, 4, NULL, (fs_rodata - 4) as i32);
    fs_words[1] = load_fs[0];
    fs_words[2] = load_fs[1];
    fs_words.push(0x3F80_0000);

    let fs_prog = build_with_code(&fs_words).expect("fs build");
    let fs_mod = emit_fragment_root(&fs_prog, &no_io(), &root, &[]).expect("fs emit");
    dump_module("pc_rel_fragment_static_rodata", &fs_mod.words);
    assert_eq!(private_var_count(&fs_mod), 0);
    let mut fs_mem = BTreeMap::new();
    let fs_out = eval_spirv_stage(&fs_mod.words, &[], &mut fs_mem, &[]);
    assert_eq!(fs_out[&(30, 0)], vec![0x3F80_0000; 4]);
}

#[test]
fn dynamic_rodata_wide_loads_and_split_islands_respect_holes() {
    // Two islands separated by a reachable code block in the middle:
    // code at [0..end1), island1 (2 words), middle reachable code, island2 (4 words).
    // A dynamic load targeting island1 hitting past island1 into middle code MUST return 0!
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // 0: pc4 = 4
    let add1 = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <isl1_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
    let br_to_mid = words.len();
    words.push(s_branch(0)); // jump over island1 to mid_code!
    let isl1_off = words.len() * 4;
    words.extend([0x1111_0000, 0x1111_0001]); // island1 (8 bytes)
    let mid_off = words.len() * 4;
    words[br_to_mid] = s_branch(((mid_off - (br_to_mid * 4 + 4)) / 4) as i16);
    // mid_code: dynamic load through island1 (with soffset s2) then store x2 + dynamic x4 from island2!
    let pc4_mid = mid_off + 4;
    words.push(s_getpc_b64(14)); // pc4 = pc4_mid
    let add2 = words.len() + 1;
    words.extend([0x8008_FF0E, 0]); // s_add_u32 s8, s14, <isl2_rel>
    words.push(0x8209_800F); // s_addc_u32 s9, s15, 0
    words.extend(s_load(1, 10, 6, 2, 0)); // s_load_dwordx2 s[10:11], s[6:7], s2
    words.extend(s_load(2, 16, 8, 3, -4)); // s_load_dwordx4 s[16:19], s[8:9], s3 offset:-4
    let mut out_idx = 0u32;
    push_store_out(&mut words, 10, 2, &mut out_idx);
    push_store_out(&mut words, 16, 4, &mut out_idx);
    words.push(S_ENDPGM);
    let isl2_off = words.len() * 4;
    words[add1] = (isl1_off - 4) as u32;
    words[add2] = (isl2_off - pc4_mid) as u32;
    words.extend([0x2222_0000, 0x2222_0001, 0x2222_0002, 0x2222_0003]); // island2 (16 bytes)

    let program = build_with_code(&words).expect("build");
    let module = emit_compute(&program, &no_io(), 4, [1, 1, 1]).expect("emit");
    dump_module("pc_rel_split_islands", &module.words);

    // Case 1: s2=0 reads island1[0..2]; s3=8 with imm=-4 reads offset 4 of island2[1..4] + OOB 0!
    let mut mem = BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 0, 8],
        &mut mem,
    );
    assert_eq!(
        [
            mem[&OUT],
            mem[&(OUT + 4)],
            mem[&(OUT + 8)],
            mem[&(OUT + 12)],
            mem[&(OUT + 16)],
            mem[&(OUT + 20)],
        ],
        [
            0x1111_0000,
            0x1111_0001,
            0x2222_0001,
            0x2222_0002,
            0x2222_0003,
            0
        ]
    );

    // Case 2: s2=8 tries to walk past island1 into middle code! Must return [0, 0]!
    let mut mem2 = BTreeMap::new();
    eval_spirv(
        &module.words,
        &[OUT as u32, (OUT >> 32) as u32, 8, 4],
        &mut mem2,
    );
    assert_eq!(
        [
            mem2[&OUT],
            mem2[&(OUT + 4)],
            mem2[&(OUT + 8)],
            mem2[&(OUT + 12)],
            mem2[&(OUT + 16)],
            mem2[&(OUT + 20)],
        ],
        [0, 0, 0x2222_0000, 0x2222_0001, 0x2222_0002, 0x2222_0003]
    );
}

#[test]
fn refuses_all_mandatory_pc_rel_violations() {
    // 1. "indirect branch"
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x8004_9004, // s_add_u32 s4, s4, 16
            0x8205_8105, // s_addc_u32 s5, s5, 1 (wrong carry ext!)
            s_setpc_b64(4),
            S_ENDPGM,
        ],
        2,
        "indirect branch",
    );

    // 2. "s_swappc_b64"
    assert_refusal(
        &[s_getpc_b64(4), s_swappc_b64(6, 4), S_ENDPGM],
        2,
        "s_swappc_b64",
    );

    // 3. "pc pointer write": s_store_dword, global_store addr, global_atomic addr, buffer_store/atomic
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_store(0x10, 0, 4, NULL, 0)[0],
            s_store(0x10, 0, 4, NULL, 0)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            global_store(0, 1, 4)[0],
            global_store(0, 1, 4)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0280,
            0x7E02_0281,
            global_atomic_add(0, 1, 4)[0],
            global_atomic_add(0, 1, 4)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0280,
            0x7E02_0280,
            mubuf_store_dword(1, 0, 4, NULL)[0],
            mubuf_store_dword(1, 0, 4, NULL)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0280,
            0x7E02_0281,
            mubuf_atomic_add(1, 0, 4, NULL)[0],
            mubuf_atomic_add(1, 0, 4, NULL)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );

    // 4. "pc pointer read as data": VALU read, special SGPR move, mixed phi
    assert_refusal(
        &[s_getpc_b64(4), 0x7E00_0204, S_ENDPGM],
        2,
        "pc pointer read as data",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_sgpr(crate::ir::M0 as u32, 4),
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );
    // Mixed phi: if s0 == 0 { s6 = pc } else { s6 = 0 }; load or use
    assert_refusal(
        &[
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            s_cbranch_scc1(2),
            s_getpc_b64(6),
            s_branch(1),
            s_mov_const(6, 128), // s6 = 0
            0x7E00_0206,         // v_mov_b32 v0, s6
            0x7E02_0280,
            global_store(0, 0, 0)[0],
            global_store(0, 0, 0)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );

    // 5. "pc pointer arithmetic": mul, cmp, lshl, dynamic s_add_i32, pc as soffset
    assert_refusal(
        &[s_getpc_b64(4), 0x9306_8204, S_ENDPGM], // s_mul_i32 s6, s4, 2
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[s_getpc_b64(4), 0xBF06_8004, S_ENDPGM], // s_cmp_eq_u32 s4, 0
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[s_getpc_b64(4), 0x8F06_8104, S_ENDPGM], // s_lshl_b32 s6, s4, 1
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[s_getpc_b64(4), 0x8106_0204, S_ENDPGM], // s_add_i32 s6, s4, s2
        3,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_load(0, 6, 0, 4, 0)[0], // pc reg s4 as soffset!
            s_load(0, 6, 0, 4, 0)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );

    // 6. "rodata aliases code"
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_load(0, 6, 4, NULL, 0)[0], // reads offset 4 (code!)
            s_load(0, 6, 4, NULL, 0)[1],
            S_ENDPGM,
            0x1234_5678,
        ],
        2,
        "rodata aliases code",
    );

    // 7. "rodata out of bounds" (past code end, negative, straddling)
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_load(0, 6, 4, NULL, 64)[0],
            s_load(0, 6, 4, NULL, 64)[1],
            S_ENDPGM,
        ],
        2,
        "rodata out of bounds",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_load(0, 6, 4, NULL, -16)[0],
            s_load(0, 6, 4, NULL, -16)[1],
            S_ENDPGM,
        ],
        2,
        "rodata out of bounds",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_load(2, 8, 4, NULL, 12)[0], // x4 starting at 16, only 8 rodata bytes exist!
            s_load(2, 8, 4, NULL, 12)[1],
            S_ENDPGM,
            0x1111_2222,
            0x3333_4444,
        ],
        2,
        "rodata out of bounds",
    );

    // 8. "rodata base not constant": dynamic base without resolved rodata island
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x8006_0204, // s_add_u32 s6, s4, s2 (starts at code pc4=4, no island!)
            0x8207_8005,
            s_load(0, 8, 6, NULL, 0)[0],
            s_load(0, 8, 6, NULL, 0)[1],
            S_ENDPGM,
            0xAAAA_BBBB,
        ],
        3,
        "rodata base not constant",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_sgpr(5, 2), // replace high word s5 with non-PcRel push SGPR s2!
            s_load(0, 6, 4, NULL, 12)[0],
            s_load(0, 6, 4, NULL, 12)[1],
            S_ENDPGM,
            0xAAAA_BBBB,
        ],
        3,
        "rodata base not constant",
    );

    // 9. "rodata table too large": dynamic .rodata > 16384 dwords
    let mut big_dyn = vec![
        s_getpc_b64(4), // off 0, pc4 = 4
        0x8006_8C04,    // off 4: s_add_u32 s6, s4, 12 -> byte 16 (.rodata start)
        0x8207_8005,    // off 8
        0,
        0,        // off 12..20: s_load_dword s8, s[6:7], s2 offset:0
        S_ENDPGM, // off 20
    ];
    let ld = s_load(0, 8, 6, 2, 0);
    big_dyn[1] = 0x8006_9404; // 4 + 20 = 24 (.rodata starts at byte 24)
    big_dyn[3] = ld[0];
    big_dyn[4] = ld[1];
    big_dyn.resize(big_dyn.len() + 16385, 0x1234_5678);
    assert_refusal(&big_dyn, 3, "rodata table too large");

    // 10. Non-constant `s_setpc_b64` via phi of two `s_getpc_b64` sites.
    assert_refusal(
        &[
            s_getpc_b64(8),    // off 0: pc4 = 4
            0xBF06_8000,       // off 4: s_cmp_eq_u32 s0, 0
            s_cbranch_scc1(1), // off 8: skip second s_getpc_b64 when s0 == 0
            s_getpc_b64(8),    // off 12: pc4 = 16
            0x8008_9008,       // off 16: s_add_u32 s8, s8, 16
            0x8209_8009,       // off 20: s_addc_u32 s9, s9, 0
            s_setpc_b64(8),    // off 24: target 32 if from 12, 20 if from 0!
            0xDEAD_BEEF,       // off 28
            S_ENDPGM,          // off 32
        ],
        2,
        "indirect branch",
    );

    // 11. Dropped `s_nop` bytes still belong to code intervals.
    assert_refusal(
        &[
            s_getpc_b64(4),              // off 0: pc4 = 4
            S_NOP,                       // off 4: dropped before IR block.insts!
            s_load(0, 6, 4, NULL, 0)[0], // off 8..16: reads off 4 (s_nop!)
            s_load(0, 6, 4, NULL, 0)[1],
            S_ENDPGM,
        ],
        2,
        "rodata aliases code",
    );
}

const fn s_buffer_load(op: u32, sdata: u32, sbase: u32, soffset: u32, imm: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | (imm & 0x001F_FFFF),
    ]
}

const fn global_load(op: u32, vdst: u32, addr: u32, saddr: u32, offset: i32) -> [u32; 2] {
    [
        0xDC00_8000 | (op << 18) | ((offset as u32) & 0x0FFF),
        (vdst << 24) | (saddr << 16) | addr,
    ]
}

const fn buf_load(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc: u32,
    imm: u32,
    offen: bool,
    idxen: bool,
) -> [u32; 2] {
    [
        0xE000_0000
            | (opcode << 18)
            | ((idxen as u32) << 13)
            | ((offen as u32) << 12)
            | (imm & 0x0FFF),
        (NULL << 24) | ((srsrc / 4) << 16) | (vdata << 8) | vaddr,
    ]
}

fn run_compute_wave(name: &str, words: &[u32], push: &[u32], lanes: usize) -> BTreeMap<u64, u32> {
    let program = build_with_code(words).expect("build");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, crate::io::Input::ThreadIdInGroup(0)));
    }
    let io = crate::io::Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module =
        emit_compute(&program, &io, push.len() as u32, [lanes as u32, 1, 1]).expect("emit");
    dump_module(name, &module.words);
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, push, lanes, &mut mem);
    mem
}

/// Mirror of `smem --rodata`'s SW-C2 vector & `s_buffer_load` compute shader
/// word-for-word, run under the multi-lane SPIR-V interpreter.
#[test]
fn demo_smem_rodata_vector_and_sbuffer_program() {
    const VECTOR_DATA: [u32; 8] = [
        0x80F1_7F12,
        0x9080_4455,
        0xA000_0002,
        0xA000_0003,
        0xA000_0004,
        0xA000_0005,
        0xA000_0006,
        0xA000_0007,
    ];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4));
    let pc4 = words.len() * 4;
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]);
    words.push(0x8207_8005);

    words.extend([0xBE88_0306, 0xBE89_0307, 0xBE8A_039C, 0xBE8B_0380]);
    words.extend(s_buffer_load(0x08, 12, 8, NULL, 0));
    words.extend(s_buffer_load(0x08, 13, 8, NULL, 28));

    words.extend([
        0xBE90_0306,
        0x8811_FF07,
        0x0008_0000,
        0xBE92_0383,
        0xBE93_03FF,
        0x1000_0000,
    ]);
    words.extend(s_buffer_load(0x09, 20, 16, NULL, 16));
    words.extend(s_buffer_load(0x09, 22, 16, NULL, 24));

    words.push(0x3402_0082);
    words.extend(global_load(0x0C, 2, 1, 6, 0));

    words.push(0x3406_0083);
    words.push(0x7E0C_0280);
    words.extend([0xD70F_6A04, (259 << 9) | 6]);
    words.push(0x500A_0C07);
    words.extend(global_load(0x0D, 4, 4, NULL, 0));
    words.extend(global_load(0x0C, 7, 1, 6, 28));

    words.extend(global_load(0x08, 8, 0, 6, 0));
    words.extend(global_load(0x09, 9, 0, 6, 0));
    words.extend(global_load(0x0A, 10, 0, 6, 3));
    words.extend(global_load(0x0B, 11, 0, 6, 3));

    words.extend([0x7E18_02FF, 0xDEAD_BEEF]);
    words.push(0x7D88_0082);
    words.push(0xBE98_246A);
    words.extend(global_load(0x0C, 12, 1, 6, 0));
    words.push(0xBEFE_0418);

    words.push(0x341C_0086);
    let scalar_srcs = [12u32, 13, 20, 21, 22, 23];
    for (slot, ssrc) in scalar_srcs.iter().enumerate() {
        words.push(0x7E1A_0200 | ssrc);
        words.extend(global_store(14, 13, 0).map(|w| w));
        let len = words.len();
        words[len - 2] |= 4 * slot as u32;
    }
    let vec_srcs = [2u32, 4, 5, 7, 8, 9, 10, 11, 12];
    for (idx, vsrc) in vec_srcs.iter().enumerate() {
        let slot = scalar_srcs.len() + idx;
        words.extend([0xDC70_8000 | (4 * slot as u32), (vsrc << 8) | 14]);
    }
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - pc4) as u32;
    words.extend(VECTOR_DATA);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mem = run_compute_wave("pc_rel_demo_smem_vector", &words, &push, 4);
    let expected_ub = [0x12u32, 0x7F, 0xF1, 0x80];
    let expected_sb = [0x12u32, 0x7F, 0xFFFF_FFF1, 0xFFFF_FF80];
    let expected_us = [0x5580u32, 0x4455, 0x8044, 0x9080];
    let expected_ss = [0x5580u32, 0x4455, 0xFFFF_8044, 0xFFFF_9080];
    for lane in 0..4usize {
        let base = OUT + (lane as u64) * 64;
        let expected = [
            VECTOR_DATA[0],
            0,
            VECTOR_DATA[4],
            VECTOR_DATA[5],
            0,
            0,
            VECTOR_DATA[lane],
            VECTOR_DATA[2 * lane],
            VECTOR_DATA[2 * lane + 1],
            if lane == 0 { VECTOR_DATA[7] } else { 0 },
            expected_ub[lane],
            expected_sb[lane],
            expected_us[lane],
            expected_ss[lane],
            if lane < 2 {
                VECTOR_DATA[lane]
            } else {
                0xDEAD_BEEF
            },
        ];
        let got: Vec<u32> = (0..15).map(|i| mem[&(base + 4 * i as u64)]).collect();
        assert_eq!(got, expected, "lane {lane}");
    }
}

/// Mirror of `mubuf`'s `run_rodata` compute shader word-for-word.
#[test]
fn demo_mubuf_rodata_program() {
    const RODATA: [u32; 8] = [
        0x80F1_7F12,
        0x9080_4455,
        0xCA00_0002,
        0xCA00_0003,
        0xCA00_0004,
        0xCA00_0005,
        0xCA00_0006,
        0xCA00_0007,
    ];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4));
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]);
    words.push(0x8207_8005);

    words.extend([0xBE88_0306, 0xBE89_0307, 0xBE8A_039C, 0xBE8B_0380]);
    words.extend([
        0xBE8C_0306,
        0x880D_FF07,
        0x0008_0000,
        0xBE8E_0383,
        0xBE8F_03FF,
        0x2000_0000,
    ]);

    words.push(0x3402_0082);
    words.extend(buf_load(0x00C, 2, 1, 8, 16, true, false));
    words.extend(buf_load(0x00D, 3, 0, 12, 0, false, true));
    words.push(0x4A0A_0084);
    words.extend(buf_load(0x00C, 6, 5, 12, 0, false, true));

    words.extend(buf_load(0x008, 7, 0, 8, 0, true, false));
    words.extend(buf_load(0x009, 8, 0, 8, 0, true, false));
    words.extend(buf_load(0x00A, 9, 0, 8, 3, true, false));
    words.extend(buf_load(0x00B, 10, 0, 8, 3, true, false));

    words.extend([0x7E16_02FF, 0xAAAA_BBBB]);
    words.extend([0x7E18_02FF, 0x1111_2222]);
    words.extend([0x7E1A_02FF, 0x3333_4444]);
    words.extend([0x7E1C_02FF, 0x5555_6666]);
    words.extend(buf_load(0x020, 11, 0, 8, 0, true, false));
    words.extend(buf_load(0x023, 12, 0, 8, 0, true, false));
    words.extend(buf_load(0x024, 13, 0, 8, 3, true, false));
    words.extend(buf_load(0x025, 14, 0, 8, 28, true, false));

    words.extend([0x7E1E_02FF, 0xDEAD_BEEF]);
    words.push(0x3620_0081);
    words.push(0x7D84_2081);
    words.push(0xBE90_246A);
    words.extend(buf_load(0x00C, 15, 1, 8, 0, true, false));
    words.push(0xBEFE_0410);

    // Dynamic-stride V# via s_lshl_b32 (push[2] << 18) + s_or_b32 -> s[20:23], reading v19 = RODATA[2 * lane].
    words.push(0x8F12_9202);
    words.extend([
        0xBE94_0306,
        0x8815_1207,
        0xBE96_0383,
        0xBE97_03FF,
        0x2000_0000,
    ]);
    words.extend(buf_load(0x00C, 19, 0, 20, 0, false, true));

    // Reuse-overwriting narrowed-EXEC VGPR PC write, v_lshl_add_u32, v_sub_co/co_ci_u32,
    // v_cndmask_b32, in-place global_load_dwordx2, and dead-PC VGPR float VALU reuse
    // (non-wave-state, compatible with llvmpipe).
    words.extend([0x7E28_02FF, 0xDEAD_C0DE]);
    words.extend([0x7E38_02FF, 0xCAFE_0000]);
    words.extend([0x7E3A_02FF, 0xCAFE_0001]);
    words.extend([0x7E3E_02FF, 0xDEAD_F00D]);
    words.push(0x7E2C_0280);
    words.push(0x7E2E_0280);
    words.push(0x8012_9406);
    words.push(0x8213_8007);
    words.push(0x3634_0081);
    words.push(0x7D84_3481);
    words.push(0xBE90_246A);
    words.extend([0xD746_0016, 0x0049_0282]);
    words.push(0x7E2E_0213);
    words.extend([0xD710_6A18, (136 << 9) | 278]);
    words.push(0x7E34_0280);
    words.push(0x5232_3517);
    words.push(0x3634_0082);
    words.push(0x7D84_3482);
    words.push(0x022C_2D18);
    words.push(0x022E_2F19);
    words.extend([0xDC00_8000 | (0x0C << 18), (20 << 24) | (NULL << 16) | 22]);
    words.push(0x7E34_0316);
    words.push(0x7E36_0317);
    words.extend([0xDC00_8000 | (0x0D << 18), (26 << 24) | (NULL << 16) | 26]);
    words.push(0x7E38_031A);
    words.push(0x7E3A_031B);
    words.push(0x7E2C_0B00);
    words.push(0x0E2C_2CF4);
    words.push(0x7E3E_0316);
    words.push(0xBEFE_0410);

    words.push(0x3424_0087);
    let regs = [
        2u32, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 28, 29, 31,
    ];
    for (slot, reg) in regs.iter().enumerate() {
        words.extend([0xDC70_8000 | (4 * slot as u32), (reg << 8) | 18]);
    }
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let push = [OUT as u32, (OUT >> 32) as u32, 2];
    let mem = run_compute_wave("pc_rel_demo_mubuf_rodata", &words, &push, 4);
    let exp_ub = [0x12u32, 0x7F, 0xF1, 0x80];
    let exp_sb = [0x12u32, 0x7F, 0xFFFF_FFF1, 0xFFFF_FF80];
    let exp_us = [0x5580u32, 0x4455, 0x8044, 0x9080];
    let exp_ss = [0x5580u32, 0x4455, 0xFFFF_8044, 0xFFFF_9080];
    for lane in 0..4usize {
        let base = OUT + (lane as u64) * 128;
        let expected = [
            if lane < 3 { RODATA[4 + lane] } else { 0 },
            RODATA[2 * lane],
            RODATA[2 * lane + 1],
            0,
            exp_ub[lane],
            exp_sb[lane],
            exp_us[lane],
            exp_ss[lane],
            0xAAAA_0000 | (exp_ub[lane] & 0xFFFF),
            ((exp_sb[lane] & 0xFFFF) << 16) | 0x2222,
            0x3333_0000 | (exp_us[lane] & 0xFFFF),
            0x0000_6666,
            if lane % 2 == 1 {
                RODATA[lane]
            } else {
                0xDEAD_BEEF
            },
            RODATA[2 * lane],
            match lane {
                1 => RODATA[4],
                3 => RODATA[6],
                _ => 0xDEAD_C0DE,
            },
            match lane {
                1 => RODATA[4],
                3 => RODATA[6],
                _ => 0xCAFE_0000,
            },
            match lane {
                1 => RODATA[5],
                3 => RODATA[7],
                _ => 0xCAFE_0001,
            },
            match lane {
                1 => 2.0f32.to_bits(),
                3 => 6.0f32.to_bits(),
                _ => 0xDEAD_F00D,
            },
        ];
        let got: Vec<u32> = (0..18).map(|i| mem[&(base + 4 * i as u64)]).collect();
        assert_eq!(got, expected, "lane {lane}");
    }

    // Verbatim mirror of the wave32 v_readfirstlane_b32 dispatch in mubuf::run_rodata.
    let mut rfl_words = Vec::new();
    rfl_words.push(0xBE84_1F00u32);
    let rfl_lit_idx = rfl_words.len() + 1;
    rfl_words.extend([0x8006_FF04, 0]);
    rfl_words.push(0x8207_8005);
    rfl_words.push(0x3602_0081);
    rfl_words.push(0x7D84_0281);
    rfl_words.push(0xBE90_246A);
    rfl_words.push(0xBE98_0380);
    rfl_words.push(0xBF88_0007);
    rfl_words.push(0x7E04_0206);
    rfl_words.push(0x7E06_0207);
    rfl_words.push(0x4A04_0490);
    rfl_words.push(0x7E30_0502);
    rfl_words.push(0x7E32_0503);
    rfl_words.extend([0xF400_060C, NULL << 25]);
    rfl_words.push(0xBEFE_0410);
    rfl_words.push(0x340A_0082);
    rfl_words.push(0x7E08_0218);
    rfl_words.extend([0xDC70_8000, (4 << 8) | 5]);
    rfl_words.push(S_ENDPGM);
    let rfl_rodata_off = rfl_words.len() * 4;
    rfl_words[rfl_lit_idx] = (rfl_rodata_off - 4) as u32;
    rfl_words.extend(RODATA);

    let rfl_mem = run_compute_wave(
        "pc_rel_demo_mubuf_rodata_rfl",
        &rfl_words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    for lane in 0..4u64 {
        assert_eq!(rfl_mem[&(OUT + 4 * lane)], RODATA[4], "rfl lane {lane}");
    }
}

/// Multi-dword `global_load_dwordx3`/`x4` (including boundary/OOB + narrowed EXEC),
/// `buffer_load_dwordx3`/`x4` with `OOB_SELECT = 0..3`, unaligned `s_buffer_load_dwordx4`,
/// and `s_nop` code-interval separation.
#[test]
fn wide_global_and_buffer_rodata_loads() {
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // off 0 -> pc4 = 4
    let add_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rodata_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0

    // Raw V# in s[8:11] with NUM_RECORDS = 19 (unaligned!).
    words.extend([0xBE88_0306, 0xBE89_0307, 0xBE8A_0393, 0xBE8B_0380]);
    // Unaligned s_buffer_load_dwordx4 at offset 0: dwords at +0,+4,+8,+12 (max +16 <= 19) -> all 4 in bounds!
    words.extend(s_buffer_load(0x0A, 12, 8, NULL, 0));
    // s_buffer_load_dwordx4 at offset 4: +4,+8,+12,+16 -> dword 3 at offset 16 (16 < 19, reads last dword!)
    // vs offset 8: dword 3 at offset 20 >= 19 -> OOB 0!
    words.extend(s_buffer_load(0x0A, 16, 8, NULL, 8));

    // global_load_dwordx3 v[2:4], v1, s[6:7] (v1 = tid * 4; tid=2 -> offset 8, x3 reads 8,12,16 -> [2,3,4]; tid=3 -> [3,4,0])
    words.push(0x3402_0082); // v1 = tid * 4
    words.extend(global_load(0x0F, 2, 1, 6, 0));
    // global_load_dwordx4 v[5:8], v1, s[6:7] offset:4 (tid=1 -> offset 8..24 OOB after dword 2: [2,3,4,0])
    words.extend(global_load(0x0E, 5, 1, 6, 4));
    // buffer_load_dwordx3 v[9:11], v1, s[8:11] offset:4 (NUM_RECORDS = 19 bytes -> x3 needs 12 bytes: tid=0 off 4..16 ok [1,2,3], tid>=1 OOB [0,0,0])
    words.extend(buf_load(0x00F, 9, 1, 8, 4, true, false)); // x3: needs 12B (lane 0 ok [101,102,103], lane>0 -> 0)
    words.extend(buf_load(0x00E, 12, 1, 8, 4, true, false)); // x4 at off 4: needs 16B; 4+16=20>19 -> ALL lanes 0!

    // Store 18 values per lane at output + tid * 128.
    words.push(0x3424_0087); // v18 = tid * 128
    for (slot, ssrc) in [16u32, 17, 18, 19].iter().enumerate() {
        words.push(0x7E20_0200 | ssrc); // v16 = s<ssrc>
        words.extend([0xDC70_8000 | (4 * slot as u32), (16 << 8) | 18]);
    }
    let vec_regs = [2u32, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    for (idx, vreg) in vec_regs.iter().enumerate() {
        let slot = 4 + idx;
        words.extend([0xDC70_8000 | (4 * slot as u32), (vreg << 8) | 18]);
    }
    words.push(S_ENDPGM);
    // Dropped s_nop inside code before .rodata (5 dwords = 20 bytes).
    let rodata_off = words.len() * 4 + 4;
    words.push(S_NOP);
    words[add_idx] = (rodata_off - 4) as u32;
    let rodata = [100u32, 101, 102, 103, 104];
    words.extend(rodata);

    let push = [OUT as u32, (OUT >> 32) as u32];
    let mem = run_compute_wave("pc_rel_wide_global_buf", &words, &push, 4);
    for lane in 0..4usize {
        let base = OUT + (lane as u64) * 128;
        let got: Vec<u32> = (0..18).map(|i| mem[&(base + 4 * i as u64)]).collect();
        // s_buffer_load_dwordx4 @ +8 vs NUM_RECORDS=19 -> dwords at 8,12,16 ok ([102,103,104]), +20 OOB -> 0
        assert_eq!(&got[0..4], &[102, 103, 104, 0], "lane {lane} sbuf x4");
        // global_load_dwordx3 @ lane*4
        let gx3: Vec<u32> = (0..3)
            .map(|k| rodata.get(lane + k).copied().unwrap_or(0))
            .collect();
        assert_eq!(&got[4..7], &gx3[..], "lane {lane} global x3");
        // global_load_dwordx4 @ 4 + lane*4
        let gx4: Vec<u32> = (0..4)
            .map(|k| rodata.get(1 + lane + k).copied().unwrap_or(0))
            .collect();
        assert_eq!(&got[7..11], &gx4[..], "lane {lane} global x4");
        // buffer_load_dwordx3 @ 4 + lane*4 against NUM_RECORDS=19 (whole 12B check!)
        let bx3 = if lane == 0 {
            [101, 102, 103]
        } else {
            [0, 0, 0]
        };
        assert_eq!(&got[11..14], &bx3[..], "lane {lane} buffer x3");
        // buffer_load_dwordx4 @ 4 + lane*4 against NUM_RECORDS=19 (needs 16B: 4+16>19 -> always 0!)
        assert_eq!(&got[14..18], &[0, 0, 0, 0], "lane {lane} buffer x4");
    }
}

/// Fragment shader reading `.rodata` LUT via `global_load_dword` and
/// `buffer_load_ushort_d16_hi` inside a quad WQM bracket even in the presence
/// of an unrelated mutable `global_store_dword`, feeding both a masked
/// implicit-LOD `image_sample` and a quad DPP (`v_mov_b32_dpp`).
#[test]
fn fragment_rodata_lut_is_helper_faithful_despite_unrelated_global_store() {
    use crate::io::{Barycentric, Input, Io};

    const OLD_BITS: u32 = 7.0f32.to_bits();
    const LEVEL_WORD: [u32; 3] = [111, 222, 333];
    const LUT_U: [f32; 4] = [0.0, 0.25, 0.5, 0.75];
    // 16-bit table storing high halves of [0.0, 0.25, 0.5, 0.75]:
    // [0x0000, 0x3E80, 0x3F00, 0x3F40].
    const LUT_HALF: [u32; 2] = [0x3E80_0000, 0x3F40_3F00];

    let build_frag = |bracket: bool, use_d16: bool| -> Vec<u32> {
        let mut w = Vec::new();
        if bracket {
            w.push(0xBE8C_047E); // s_mov_b64 s[12:13], exec
            w.push(0xBEFE_0A7E); // s_wqm_b64 exec, exec
        }
        w.extend([
            0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
            0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
            0x7E0A_0F04, // v_cvt_u32_f32 v5, v4 (0..3)
            0x340C_0A82, // v_lshlrev_b32 v6, 2, v5 (byte off 0,4,8,12)
        ]);
        w.push(s_getpc_b64(14));
        let pc_off = w.len() * 4;
        let add_idx = w.len() + 1;
        w.extend([0x800E_FF0E, 0]); // s_add_u32 s14, s14, <rel>
        w.push(0x820F_800F); // s_addc_u32 s15, s15, 0

        if use_d16 {
            w.extend([0xBE94_030E, 0xBE95_030F, 0xBE96_0388, 0xBE97_0380]); // NUM_RECORDS = 8
            w.push(0x340E_0A81); // v7 = v5 * 2 (byte offsets 0,2,4,6)
            w.push(0x7E08_0280); // v4 = 0 (faithful low half)
            w.extend(buf_load(0x025, 4, 7, 20, 0, true, false)); // buffer_load_short_d16_hi v4, v7, s[20:23] offen
        } else {
            w.extend(global_load(0x0C, 4, 6, 14, 0)); // global_load_dword v4, v6, s[14:15]
        }
        w.push(0x7E0A_0304); // v_mov_b32 v5, v4 (coord y = coord x)
        if bracket {
            w.extend([0x7E1A_02FA, dpp16_ext(0xB1, 0xF, 0xF, false, true, 4)]); // v_mov_b32_dpp v13, v4 quad_perm:[1,0,3,2] fi:1
        } else {
            w.push(0x7E1A_0304);
        }
        w.push(0x3418_0C82); // v12 = v6 * 4 -> 0, 16, 32, 48
        w.extend([0x7E0C_02FF, OLD_BITS]); // v6 = OLD_BITS
        if bracket {
            w.push(0x87FE_0C7E); // s_and_b64 exec, exec, s[12:13]
        }

        // Unrelated mutable global_store_dword into s[18:19]!
        w.push(0x7E14_0280); // v10 = 0
        w.extend([0x7E16_02FF, 0x1234_5678]); // v11 = 0x1234_5678
        w.extend([0xDC70_8000, (18 << 16) | (11 << 8) | 10]);

        // Narrow EXEC to lane 0 (v5 < 0.1) and perform masked implicit-LOD sample.
        w.extend([0x7C28_0AFF, 0.1f32.to_bits()]); // v_cmpx_gt_f32 0.1, v5
        w.extend([0xF080_0F08, 0x0040_0604]); // image_sample v[6:9], v[4:5], s[0:7], s[8:11]
        if bracket {
            w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
        }
        w.extend([0xDC70_8000, (16 << 16) | (6 << 8) | 12]); // out[lane] + 0 = sample result
        w.extend([0xDC70_8004, (16 << 16) | (13 << 8) | 12]); // out[lane] + 4 = quad DPP result
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[add_idx] = (rodata_off - pc_off) as u32;
        if use_d16 {
            w.extend(LUT_HALF);
        } else {
            w.extend(LUT_U.iter().map(|f| f.to_bits()));
        }
        w
    };

    let emit_frag = |words: &[u32]| -> Result<SpirvModule, ShaderError> {
        let program = build_with_code(words)?;
        let root = RootBlock::layout(&[RootShape::Constants(20)], false).expect("root");
        let bindings: Vec<(u8, SgprBinding)> = (0..20)
            .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
            .collect();
        let find = |reg: Reg| {
            program
                .inputs
                .iter()
                .find(|(r, _)| *r == reg)
                .map(|(_, v)| *v)
                .unwrap()
        };
        let io = Io {
            inputs: vec![
                (
                    find(Reg::V(0)),
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                ),
                (
                    find(Reg::V(1)),
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                ),
            ],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        emit_fragment_root(&program, &io, &root, &bindings)
    };

    // Negative: without WQM bracket, LUT offset isn't helper-exact -> masked sample refuses!
    let err = emit_frag(&build_frag(false, false)).expect_err("unbracketed LUT sample must refuse");
    assert!(
        matches!(
            err,
            ShaderError::Unsupported {
                what: "masked image sample helper lane",
                ..
            }
        ),
        "got {err:?}"
    );

    // Positive (global_load_dword .rodata LUT + DPP + unrelated global_store_dword).
    let module =
        emit_frag(&build_frag(true, false)).expect("bracketed global_load .rodata LUT translates");
    dump_module("pc_rel_frag_rodata_lut", &module.words);

    // Execute across 4 lanes of a quad: lane 0 active, lanes 1..3 masked!
    let mut images = WaveImages::default();
    images.sampled_2d_mips.insert(
        1,
        vec![
            (64, 64, vec![[LEVEL_WORD[0], 0, 0, 0]; 64 * 64]),
            (32, 32, vec![[LEVEL_WORD[1], 0, 0, 0]; 32 * 32]),
            (16, 16, vec![[LEVEL_WORD[2], 0, 0, 0]; 16 * 16]),
        ],
    );
    let mut push = [0u32; 20];
    push[0] = 1;
    push[3] = 0x9000_0FAC;
    push[8] = 1;
    push[16] = OUT as u32;
    push[17] = (OUT >> 32) as u32;
    let scratch_out = OUT + 0x1000;
    push[18] = scratch_out as u32;
    push[19] = (scratch_out >> 32) as u32;
    let lane_inputs: Vec<Vec<(u32, u32, [u32; 4])>> = [0.0f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&idx| vec![(30, 0, [idx.to_bits(), idx.to_bits(), 0, 0])])
        .collect();
    let mut mem = BTreeMap::new();
    eval_spirv_stage_wave_images_with(
        &module.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut images,
        FragmentSimConfig::default(),
    );
    assert_eq!(mem[&scratch_out], 0x1234_5678, "unrelated global_store ran");
    // Lane 0 active gets mip 2 (du = 0.25 * 64 = 16 texels -> lod 4 -> clamped 2 -> 333); lanes 1..3 keep OLD_BITS.
    assert_eq!(mem[&OUT], LEVEL_WORD[2]);
    assert_eq!(mem[&(OUT + 16)], OLD_BITS);
    assert_eq!(mem[&(OUT + 32)], OLD_BITS);
    assert_eq!(mem[&(OUT + 48)], OLD_BITS);
    // Quad DPP swapped quad_perm:[1,0,3,2] of LUT_U across all 4 lanes!
    assert_eq!(mem[&(OUT + 4)], LUT_U[1].to_bits());
    assert_eq!(mem[&(OUT + 20)], LUT_U[0].to_bits());
    assert_eq!(mem[&(OUT + 36)], LUT_U[3].to_bits());
    assert_eq!(mem[&(OUT + 52)], LUT_U[2].to_bits());

    // Positive (buffer_load_short_d16_hi .rodata LUT feeding high half of coordinate -> exact shape!).
    let d16_mod = emit_frag(&build_frag(true, true))
        .expect("d16_hi .rodata LUT translates despite global_store");
    dump_module("pc_rel_frag_rodata_d16_lut", &d16_mod.words);
}

/// Mandatory SW-C2 refusals: `"pc pointer write"`, `"pc pointer read as data"`,
/// `"pc pointer arithmetic"`, `"rodata base not constant"`, and `"rodata aliases code"`.
#[test]
fn sw_c2_mandatory_refusals() {
    // "pc pointer write"
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0204, // v_mov_b32 v0, s4
            0x7E02_0205, // v_mov_b32 v1, s5
            0x7E04_0281, // v_mov_b32 v2, 1
            global_store(0, 2, NULL)[0],
            global_store(0, 2, NULL)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0204,
            0x7E02_0205,
            0x7E04_0281,
            global_atomic_add(0, 2, NULL)[0],
            global_atomic_add(0, 2, NULL)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_const(6, 0x80),
            s_mov_const(7, 0x80),
            0x7E00_0280, // v0 = 0
            mubuf_store_dword(0, 0, 4, NULL)[0],
            mubuf_store_dword(0, 0, 4, NULL)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_const(6, 0x80),
            s_mov_const(7, 0x80),
            0x7E00_0280,
            mubuf_atomic_add(0, 0, 4, NULL)[0],
            mubuf_atomic_add(0, 0, 4, NULL)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer write",
    );

    // "pc pointer read as data"
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0204, // dead VGPR copy
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E04_0204, // v2 = s4 (data)
            global_store(0, 2, 0)[0],
            global_store(0, 2, 0)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_const(6, 0x84),
            s_mov_const(7, 0x80),
            0xE800_0000 | (20 << 19), // tbuffer_load_format_x v0, off, s[4:7], null
            (NULL << 24) | (1 << 16),
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0204,
            0x7E02_0205,
            0xDC30_0000, // flat_load_dword v2, v[0:1] (seg = 0, not global!)
            (2 << 24) | (NULL << 16),
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );

    // "pc pointer arithmetic"
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x8805_FF05,
            0x0000_FFFF, // s_or_b32 s5, s5, 0xFFFF -> destroys [15:0]
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_const(6, 0x80),
            s_mov_const(7, 0x80),
            0x7E00_0204, // v0 = s4 (pc lo passed as MUBUF voff!)
            buf_load(0x00C, 1, 0, 8, 0, true, false)[0],
            buf_load(0x00C, 1, 0, 8, 0, true, false)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );

    // "rodata aliases code" on global_load / buffer_load / s_buffer_load
    assert_refusal(
        &[
            s_getpc_b64(4),
            s_mov_const(6, 0x84),
            s_mov_const(7, 0x80),
            S_NOP,
            buf_load(0x00C, 0, 0, 4, 0, false, false)[0],
            buf_load(0x00C, 0, 0, 4, 0, false, false)[1],
            S_ENDPGM,
        ],
        2,
        "rodata aliases code",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7E00_0280,
            global_load(0x0C, 1, 0, 4, 0)[0],
            global_load(0x0C, 1, 0, 4, 0)[1],
            S_ENDPGM,
        ],
        2,
        "rodata aliases code",
    );
}

/// Regression (#492 Codex R1): `s_load_dword*` and `s_buffer_load_dword*`
/// writing `vcc_lo` against a `.rodata` island translate cleanly instead of
/// panicking in `vsharp_error`/`smem_error`.
#[test]
fn vcc_dst_pc_rel_smem_and_sbuffer_loads_translate_cleanly() {
    const VCC_LO: u32 = 106;
    const RODATA: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // off 0 -> pc4 = 4
    let add_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rodata_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0

    // Raw V# in s[8:11] with NUM_RECORDS = 16 bytes.
    words.extend([0xBE88_0306, 0xBE89_0307, 0xBE8A_0390, 0xBE8B_0380]);

    // 1. Static s_load_dword into vcc_lo (from PC+rel: patch imm after building).
    let static_sload_idx = words.len();
    words.extend(s_load(0, VCC_LO, 4, NULL, 0));
    words.push(0x7E02_0280); // v1 = 0
    words.push(0x7E00_0200 | VCC_LO); // v0 = vcc_lo
    words.extend(global_store(1, 0, 0)); // out[0] = RODATA[1]

    // 2. Dynamic s_load_dword into vcc_lo via s2 offset (push[2]).
    words.extend(s_load(0, VCC_LO, 6, 2, 0));
    words.push(0x7E00_0200 | VCC_LO); // v0 = vcc_lo
    words.extend([0xDC70_8004, 1]); // out[1] = RODATA[2]

    // 3. s_buffer_load_dword into vcc_lo (in-bounds & OOB).
    words.extend(s_buffer_load(0x08, VCC_LO, 8, NULL, 12));
    words.push(0x7E00_0200 | VCC_LO); // v0 = vcc_lo
    words.extend([0xDC70_8008, 1]); // out[2] = RODATA[3]
    words.extend(s_buffer_load(0x08, VCC_LO, 8, NULL, 16));
    words.push(0x7E00_0200 | VCC_LO); // v0 = vcc_lo
    words.extend([0xDC70_800C, 1]); // out[3] = 0 (OOB)

    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[add_idx] = (rodata_off - 4) as u32;
    words[static_sload_idx + 1] = (NULL << 25) | ((rodata_off as u32 - 4 + 4) & 0x001F_FFFF);
    words.extend(RODATA);

    let push = [OUT as u32, (OUT >> 32) as u32, 8];
    let got = run_compute_push("pc_rel_vcc_dst_smem_sbuf", &words, &push);
    assert_eq!(got, [RODATA[1], RODATA[2], RODATA[3], 0]);
}

/// Exact mirror of Programs 22 and 23 in `crates/gantry-host/src/bin/branches.rs`.
#[test]
fn demo_branches_rodata_and_sled_jump_tables_execute() {
    let switch_rodata_words: [u32; 42] = [
        0xBE85_0380,     //  0: s_mov_b32 s5, 0
        0xBF09_8400,     //  1: s_cmp_ge_u32 s0, 4
        0xBF85_000F,     //  2: s_cbranch_scc1 -> 18 (default)
        0xBF82_0002,     //  3: s_branch -> 6 (jt)
        0xBE85_03A8,     //  4: case2: s_mov_b32 s5, 40 (backward target!)
        0xBF82_0014,     //  5: s_branch -> 26 (join)
        0x8F04_8200,     //  6: jt: s_lshl_b32 s4, s0, 2
        0xBE86_1F00,     //  7: s_getpc_b64 s[6:7] (pc4 = 32)
        0x8006_FF06,     //  8: s_add_u32 s6, s6, 120 -> 152 (word 38)
        120,             //  9
        0x8207_8007,     // 10: s_addc_u32 s7, s7, 0
        0xF400_0203,     // 11: s_load_dword s8, s[6:7], s4
        0x0800_0000,     // 12
        0xBE8A_1F00,     // 13: s_getpc_b64 s[10:11] (pc4 = 56)
        0x9109_9F08,     // 14: s_ashr_i32 s9, s8, 31
        0x800A_080A,     // 15: s_add_u32 s10, s10, s8
        0x820B_090B,     // 16: s_addc_u32 s11, s11, s9
        0xBE80_200A,     // 17: s_setpc_b64 s[10:11]
        0xBE85_03FF,     // 18: default: s_mov_b32 s5, 99
        99,              // 19
        0xBF82_0005,     // 20: s_branch -> 26 (join)
        0xBE85_038A,     // 21: case0: s_mov_b32 s5, 10 (falls through to case1)
        0x8005_9405,     // 22: case1: s_add_u32 s5, s5, 20
        0xBF82_0002,     // 23: s_branch -> 26 (join)
        0xBE85_03FF,     // 24: case3: s_mov_b32 s5, 70
        70,              // 25
        0x8005_FF05,     // 26: join: s_add_u32 s5, s5, 100
        100,             // 27
        0x8006_8101,     // 28: s_add_u32 s6, s1, 1
        0x7E00_0205,     // 29: v_mov_b32 v0, s5
        0x7E02_0280,     // 30: v_mov_b32 v1, 0
        0xDC70_8000,     // 31: global_store_dword v1, v0, s[2:3]
        0x0002_0001,     // 32
        0x7E00_0206,     // 33: v_mov_b32 v0, s6
        0x7E02_0284,     // 34: v_mov_b32 v1, 4
        0xDC70_8000,     // 35: global_store_dword v1, v0, s[2:3]
        0x0002_0001,     // 36
        0xBF81_0000,     // 37: s_endpgm
        28,              // 38: table[0] -> 56 + 28 = 84 (word 21)
        32,              // 39: table[1] -> 56 + 32 = 88 (word 22)
        (-40i32) as u32, // 40: table[2] -> 56 - 40 = 16 (word 4)
        40,              // 41: table[3] -> 56 + 40 = 96 (word 24)
    ];
    let rodata_prog =
        crate::ir::build(&code_bytes(&switch_rodata_words), false, 256).expect("build rodata jt");
    let rodata_mod = emit_compute(&rodata_prog, &no_io(), 4, [1, 1, 1]).expect("emit rodata jt");
    dump_module("pc_rel_demo_branches_switch_rodata", &rodata_mod.words);
    for (s0, s1, exp) in [
        (0u32, 10u32, [130u32, 11u32]),
        (1, 10, [120, 11]),
        (2, 10, [140, 11]),
        (3, 10, [170, 11]),
        (4, 10, [199, 11]),
        (99, 7, [199, 8]),
    ] {
        let mut mem = BTreeMap::new();
        eval_spirv(
            &rodata_mod.words,
            &[s0, s1, OUT as u32, (OUT >> 32) as u32],
            &mut mem,
        );
        assert_eq!(
            [mem[&OUT], mem[&(OUT + 4)]],
            exp,
            "rodata switch ({s0}, {s1})"
        );
    }

    let switch_sled_words: [u32; 26] = [
        0x8704_8300, //  0: s_and_b32 s4, s0, 3
        0x8F04_8304, //  1: s_lshl_b32 s4, s4, 3 (stride 8, in-place)
        0xBE86_1F00, //  2: s_getpc_b64 s[6:7] (pc4 = 12)
        0x8006_9406, //  3: s_add_u32 s6, s6, 20 -> 32 (word 8)
        0x8207_8007, //  4: s_addc_u32 s7, s7, 0
        0x8006_0406, //  5: s_add_u32 s6, s6, s4
        0x8207_8007, //  6: s_addc_u32 s7, s7, 0
        0xBE80_2006, //  7: s_setpc_b64 s[6:7]
        0xBE85_038B, //  8: case0: s_mov_b32 s5, 11
        0xBF82_0006, //  9: s_branch -> 16 (join)
        0xBE85_0396, // 10: case1: s_mov_b32 s5, 22
        0xBF82_0004, // 11: s_branch -> 16 (join)
        0xBE85_03A1, // 12: case2: s_mov_b32 s5, 33
        0xBF82_0002, // 13: s_branch -> 16 (join)
        0xBE85_03AC, // 14: case3: s_mov_b32 s5, 44
        0xBF82_0000, // 15: s_branch -> 16 (join)
        0x8005_0105, // 16: join: s_add_u32 s5, s5, s1
        0x7E00_0205, // 17: v_mov_b32 v0, s5
        0x7E02_0280, // 18: v_mov_b32 v1, 0
        0xDC70_8000, // 19: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 20
        0x7E00_0201, // 21: v_mov_b32 v0, s1
        0x7E02_0284, // 22: v_mov_b32 v1, 4
        0xDC70_8000, // 23: global_store_dword v1, v0, s[2:3]
        0x0002_0001, // 24
        0xBF81_0000, // 25: s_endpgm
    ];
    let sled_prog =
        crate::ir::build(&code_bytes(&switch_sled_words), false, 256).expect("build sled jt");
    let sled_mod = emit_compute(&sled_prog, &no_io(), 4, [1, 1, 1]).expect("emit sled jt");
    dump_module("pc_rel_demo_branches_switch_sled", &sled_mod.words);
    for (s0, s1, exp) in [
        (0u32, 5u32, [16u32, 5u32]),
        (1, 5, [27, 5]),
        (2, 5, [38, 5]),
        (3, 5, [49, 5]),
        (4, 5, [16, 5]),
        (7, 5, [49, 5]),
    ] {
        let mut mem = BTreeMap::new();
        eval_spirv(
            &sled_mod.words,
            &[s0, s1, OUT as u32, (OUT >> 32) as u32],
            &mut mem,
        );
        assert_eq!(
            [mem[&OUT], mem[&(OUT + 4)]],
            exp,
            "sled switch ({s0}, {s1})"
        );
    }
}

#[test]
fn rodata_jump_table_8_cases_clamp_and_cmpk_execute() {
    // 8-case .rodata displacement jump table clamped with `s_min_u32 s4, s2, 7`
    // and folded table address (`s_add_u32` + `s_load_dword ... null`).
    let mut words = vec![
        0x8384_8702,    //  0: s_min_u32 s4, s2, 7
        0x8F05_8204,    //  1: s_lshl_b32 s5, s4, 2
        s_getpc_b64(6), // 2: pc4 = 12
        0x8006_FF06,
        0,                           //  3..4: s_add_u32 s6, s6, <table_rel>
        0x8207_8007,                 //  5: s_addc_u32 s7, s7, 0
        0x8006_0506,                 //  6: s_add_u32 s6, s6, s5 (folded dynamic soff into base!)
        0x8207_8007,                 //  7: s_addc_u32 s7, s7, 0
        s_load(0, 8, 6, NULL, 0)[0], // 8..9: s_load_dword s8, s[6:7], null
        s_load(0, 8, 6, NULL, 0)[1],
        s_getpc_b64(10), // 10: pc4 = 44
        0x800A_080A,     // 11: s_add_u32 s10, s10, s8
        0x820B_800B,     // 12: s_addc_u32 s11, s11, 0
        s_setpc_b64(10), // 13
    ];
    let pc4_base = 11 * 4;
    let mut disps = Vec::new();
    let mut br_to_join = Vec::new();
    for k in 0..8u32 {
        disps.push((words.len() * 4) as i32 - pc4_base);
        words.push(0xBE8C_0380 | (128 + (k + 1) * 3)); // s_mov_b32 s12, (k+1)*3
        br_to_join.push(words.len());
        words.push(s_branch(0));
    }
    let join_word = words.len();
    for idx in br_to_join {
        words[idx] = s_branch((join_word - (idx + 1)) as i16);
    }
    words.push(0x7E00_0280); // v0 = 0
    words.push(0x7E02_020C); // v1 = s12
    words.extend(global_store(0, 1, 0));
    words.push(S_ENDPGM);

    let table_off = words.len() * 4;
    words[4] = (table_off - 12) as u32;
    for d in disps {
        words.push(d as u32);
    }

    for idx in [0u32, 1, 3, 5, 7, 99] {
        let got = run_compute_push(
            "pc_rel_rodata_jt_8_min",
            &words,
            &[OUT as u32, (OUT >> 32) as u32, idx],
        );
        let clamped = idx.min(7);
        assert_eq!(got, vec![(clamped + 1) * 3], "idx={idx}");
    }

    // Taken-branch `s_cmpk_lt_u32 s2, 4` -> `s_cbranch_scc1 jt` over default!
    let mut cmpk_words = vec![
        0xB682_0004,       //  0: s_cmpk_lt_u32 s2, 4
        s_cbranch_scc1(2), // 1 -> jt (word 4)
        0xBE8C_03BF,       //  2: default: s_mov_b32 s12, 63
        s_branch(0),       //  3 -> join (patched)
        0x8F05_8202,       //  4: jt: s_lshl_b32 s5, s2, 2
        s_getpc_b64(6),    //  5: pc4 = 24
        0x8006_FF06,
        0,                        //  6..7: s_add_u32 s6, s6, <table_rel>
        0x8207_8007,              //  8: s_addc_u32 s7, s7, 0
        s_load(0, 8, 6, 5, 0)[0], // 9..10
        s_load(0, 8, 6, 5, 0)[1],
        s_getpc_b64(10), // 11: pc4 = 48
        0x800A_080A,     // 12
        0x820B_800B,     // 13
        s_setpc_b64(10), // 14
    ];
    let pc4_cmpk = 12 * 4;
    let mut cdisps = Vec::new();
    let mut cbrs = vec![3usize];
    for k in 0..4u32 {
        cdisps.push((cmpk_words.len() * 4) as i32 - pc4_cmpk);
        cmpk_words.push(0xBE8C_0380 | (128 + 10 + k));
        cbrs.push(cmpk_words.len());
        cmpk_words.push(s_branch(0));
    }
    let cjoin = cmpk_words.len();
    for idx in cbrs {
        cmpk_words[idx] = s_branch((cjoin - (idx + 1)) as i16);
    }
    cmpk_words.push(0x7E00_0280);
    cmpk_words.push(0x7E02_020C);
    cmpk_words.extend(global_store(0, 1, 0));
    cmpk_words.push(S_ENDPGM);
    let ctable = cmpk_words.len() * 4;
    cmpk_words[7] = (ctable - 24) as u32;
    for d in cdisps {
        cmpk_words.push(d as u32);
    }

    for (idx, exp) in [(0u32, 10u32), (1, 11), (2, 12), (3, 13), (4, 63), (50, 63)] {
        let got = run_compute_push(
            "pc_rel_rodata_jt_cmpk",
            &cmpk_words,
            &[OUT as u32, (OUT >> 32) as u32, idx],
        );
        assert_eq!(got, vec![exp], "cmpk idx={idx}");
    }
}

#[test]
fn fixed_stride_sled_mul_and_mask_execute() {
    // JT-2 fixed-stride sled using `s_mul_i32` with non-power-of-two stride 12
    // (3 words per case) and explicit `s_cmp_lt_u32` guard + merge.
    let mut words = vec![
        0xBF0A_8402,       //  0: s_cmp_lt_u32 s2, 4
        s_cbranch_scc1(2), // 1 -> jt (word 4)
        0xBE8C_03BE,       //  2: default: s_mov_b32 s12, 62
        s_branch(19),      //  3 -> join (word 23)
        0x9304_8C02,       //  4: jt: s_mul_i32 s4, s2, 12 (128+12=140=0x8C)
        s_getpc_b64(6),    //  5: pc4 = 24
        0x8006_9406,       //  6: s_add_u32 s6, s6, 20 -> byte 44 (word 11)
        0x8207_8007,       //  7: s_addc_u32 s7, s7, 0
        0x8006_0406,       //  8: s_add_u32 s6, s6, s4
        0x8207_8007,       //  9: s_addc_u32 s7, s7, 0
        s_setpc_b64(6),    // 10
    ];
    // 4 cases * 3 words = 12 words (words 11..23), join at word 23.
    words.extend([
        0xBE8C_0385,
        0x800C_810C,
        s_branch(9), // 11..13: case0: s12 = 5 + 1 = 6 -> 23
        0xBE8C_038A,
        0x800C_820C,
        s_branch(6), // 14..16: case1: s12 = 10 + 2 = 12 -> 23
        0xBE8C_038F,
        0x800C_830C,
        s_branch(3), // 17..19: case2: s12 = 15 + 3 = 18 -> 23
        0xBE8C_0394,
        0x800C_840C,
        s_branch(0), // 20..22: case3: s12 = 20 + 4 = 24 -> 23
        0x7E00_0280, // 23: join: v0 = 0
        0x7E02_020C, // 24: v1 = s12
        global_store(0, 1, 0)[0],
        global_store(0, 1, 0)[1],
        S_ENDPGM,
    ]);
    // Word 10 is s_setpc_b64 -> word 11 is byte 44 = 24 + 20 (`0x94`).
    assert_eq!(words.len(), 28);

    for (idx, exp) in [(0u32, 6u32), (1, 12), (2, 18), (3, 24), (4, 62), (9, 62)] {
        let got = run_compute_push(
            "pc_rel_sled_mul12",
            &words,
            &[OUT as u32, (OUT >> 32) as u32, idx],
        );
        assert_eq!(got, vec![exp], "mul12 idx={idx}");
    }
}

#[test]
fn jump_table_refuses_unbounded_divergent_and_invalid_forms() {
    // 1. Unbounded index (no guard / mask / clamp) -> "indirect branch".
    assert_refusal(
        &[
            0x8F04_8300,    // s_lshl_b32 s4, s0, 3
            s_getpc_b64(6), // pc4 = 8
            0x8006_9406,    // s_add_u32 s6, s6, 20
            0x8207_8007,    // s_addc_u32 s7, s7, 0
            0x8006_0406,    // s_add_u32 s6, s6, s4
            0x8207_8007,    // s_addc_u32 s7, s7, 0
            s_setpc_b64(6),
            S_ENDPGM,
            S_ENDPGM,
        ],
        2,
        "indirect branch",
    );

    // 2. Signed compare guard `s_cmp_lt_i32` does NOT bound unsigned index -> "indirect branch".
    assert_refusal(
        &[
            0xBF04_8200, // s_cmp_lt_i32 s0, 2 (signed!)
            s_cbranch_scc1(2),
            S_ENDPGM,
            S_ENDPGM,
            0x8F04_8300,
            s_getpc_b64(6),
            0x8006_9006,
            0x8207_8007,
            0x8006_0406,
            0x8207_8007,
            s_setpc_b64(6),
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
        ],
        2,
        "indirect branch",
    );

    // 3. SGPR handover (`s_setpc_b64 s[0:1]`) -> "indirect branch".
    assert_refusal(&[s_setpc_b64(0), S_ENDPGM], 2, "indirect branch");

    // 4. Divergent / lane-mask index (`v_cmp_lt_u32 s[4:5], v0, 4` -> `s_cmp_lt_u32 s4, 4`) -> "raw mask read".
    assert_refusal(
        &[
            0x7E00_0280, // v_mov_b32 v0, 0
            0xD4C1_0004, // v_cmp_lt_u32 s[4:5], v0, 4
            0x0001_0900,
            0xBF0A_8404, // s_cmp_lt_u32 s4, 4 -> raw mask read!
            s_cbranch_scc1(1),
            S_ENDPGM,
            0x8F04_8304,    // s_lshl_b32 s4, s4, 3
            s_getpc_b64(6), // pc4 = 32
            0x8006_9406,    // s_add_u32 s6, s6, 20
            0x8207_8007,
            0x8006_0406,
            0x8207_8007,
            s_setpc_b64(6),
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
        ],
        2,
        "raw mask read",
    );

    // 5. `exec_lo` as switch index -> "indirect branch" (and `s_lshl_b32` on `exec_lo` -> "raw mask read").
    assert_refusal(
        &[
            0xBF0A_827E, // s_cmp_lt_u32 exec_lo, 2 (guard directly on exec_lo)
            s_cbranch_scc1(1),
            S_ENDPGM,
            0x8F04_837E, // s_lshl_b32 s4, exec_lo, 3
            s_getpc_b64(6),
            0x8006_9406,
            0x8207_8007,
            0x8006_0406,
            0x8207_8007,
            s_setpc_b64(6),
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
            S_ENDPGM,
        ],
        2,
        "indirect branch",
    );

    // 6. `.rodata` jump table whose table address aliases a decoded instruction literal -> "rodata aliases code".
    assert_refusal(
        &[
            0x8384_8000,              //  0: s_min_u32 s4, s0, 0 (N = 1)
            0x8F04_8204,              //  1: s_lshl_b32 s4, s4, 2
            0xBE8C_03FF, //  2..3: s_mov_b32 s12, 12 (word 3 at byte 12 is inside code_intervals!)
            12,          //  3: literal 12 -> 40 + 12 = 52 (word 13)
            s_getpc_b64(6), //  4: pc4 = 20
            0x8006_C806, //  5: s_add_u32 s6, s6, -8 -> byte 12 (192+8=200=0xC8)
            0x8207_C107, //  6: s_addc_u32 s7, s7, -1 (192+1=193=0xC1)
            s_load(0, 8, 6, 4, 0)[0], // 7..8
            s_load(0, 8, 6, 4, 0)[1],
            s_getpc_b64(10), // 9: pc4 = 40
            0x800A_080A,     // 10: s_add_u32 s10, s10, s8
            0x820B_800B,     // 11: s_addc_u32 s11, s11, 0
            s_setpc_b64(10), // 12
            S_ENDPGM,        // 13 (byte 52)
        ],
        2,
        "rodata aliases code",
    );

    // 7. Zero-extended sled (`s_addc_u32 ..., 0`) with negative `s_addk_i32` wraps `2^32 - 8` -> "indirect branch".
    assert_refusal(
        &[
            0x8702_8100,    //  0: s_and_b32 s2, s0, 1
            0x8F04_8302,    //  1: s_lshl_b32 s4, s2, 3
            0xB784_FFF8,    //  2: s_addk_i32 s4, -8 (idx=0 => 0xFFFF_FFF8 under zero-extension)
            s_getpc_b64(6), //  3: pc4 = 16
            0x8006_0406,    //  4: s_add_u32 s6, s6, s4
            0x8207_8007,    //  5: s_addc_u32 s7, s7, 0
            s_setpc_b64(6), //  6
            S_ENDPGM,       //  7
        ],
        2,
        "indirect branch",
    );

    // 8. Negative literal `s_add_u32` adjustment under `s_addc_u32 ..., 0` even when signed targets hit valid blocks -> "indirect branch".
    assert_refusal(
        &[
            0x8702_8100,    //  0: s_and_b32 s2, s0, 1
            0x8F04_8502,    //  1: s_lshl_b32 s4, s2, 5 (stride 32)
            0x8004_FF04,    //  2..3: s_add_u32 s4, s4, -8
            (-8i32) as u32, //  3
            s_branch(1),    //  4 -> word 6
            S_ENDPGM,       //  5 (byte 20: 28 - 8)
            s_getpc_b64(6), //  6: pc4 = 28
            0x8006_0406,    //  7: s_add_u32 s6, s6, s4
            0x8207_8007,    //  8: s_addc_u32 s7, s7, 0
            s_setpc_b64(6), //  9
            S_ENDPGM,       // 10
            S_ENDPGM,       // 11
            S_ENDPGM,       // 12
            S_ENDPGM,       // 13 (byte 52: 28 + 24)
        ],
        2,
        "indirect branch",
    );
}

#[test]
fn sled_negative_and_positive_addk_extension_semantics() {
    // 1. Sign-extended negative `s_addk_i32` (`s_ashr_i32 s5, s4, 31` + `s_addc_u32 s7, s7, s5`)
    // jumps backward for idx=0 and forward for idx=1.
    let sign_ext_words = [
        0x8702_8102,    //  0: s_and_b32 s2, s2, 1
        0x9304_9802,    //  1: s_mul_i32 s4, s2, 24 (0 or 24)
        0xB784_FFF4,    //  2: s_addk_i32 s4, -12 (-12 or +12)
        0x9105_9F04,    //  3: s_ashr_i32 s5, s4, 31
        s_branch(2),    //  4 -> word 7
        0xBE8C_038B,    //  5 (byte 20 = 32 - 12): case0: s12 = 11
        s_branch(6),    //  6 -> word 13 (join)
        s_getpc_b64(6), // 7: pc4 = 32
        0x8006_0406,    //  8: s_add_u32 s6, s6, s4
        0x8207_0507,    //  9: s_addc_u32 s7, s7, s5
        s_setpc_b64(6), // 10
        0xBE8C_0396,    // 11 (byte 44 = 32 + 12): case1: s12 = 22
        s_branch(0),    // 12 -> word 13 (join)
        0x7E00_0280,    // 13: join: v0 = 0
        0x7E02_020C,    // 14: v1 = s12
        global_store(0, 1, 0)[0],
        global_store(0, 1, 0)[1],
        S_ENDPGM,
    ];
    for (idx, exp) in [(0u32, 11u32), (1, 22), (2, 11), (3, 22)] {
        let got = run_compute_push(
            "pc_rel_sled_sign_ext_addk",
            &sign_ext_words,
            &[OUT as u32, (OUT >> 32) as u32, idx],
        );
        assert_eq!(got, vec![exp], "sign-extended addk idx={idx}");
    }

    // 2. Positive `s_lshl3_add_u32` + `s_addk_i32` sled under zero-extension (`s_addc_u32 ..., 0`).
    let pos_words = [
        0x8702_8102,    //  0: s_and_b32 s2, s2, 1
        0x9804_8802,    //  1: s_lshl3_add_u32 s4, s2, 8 (8 or 16)
        0xB784_0004,    //  2: s_addk_i32 s4, 4 (12 or 20)
        s_getpc_b64(6), // 3: pc4 = 16
        0x8006_0406,    //  4: s_add_u32 s6, s6, s4
        0x8207_8007,    //  5: s_addc_u32 s7, s7, 0
        s_setpc_b64(6), // 6
        0xBE8C_03A1,    //  7 (byte 28 = 16 + 12): case0: s12 = 33
        s_branch(2),    //  8 -> word 11 (join)
        0xBE8C_03AC,    //  9 (byte 36 = 16 + 20): case1: s12 = 44
        s_branch(0),    // 10 -> word 11 (join)
        0x7E00_0280,    // 11: join: v0 = 0
        0x7E02_020C,    // 12: v1 = s12
        global_store(0, 1, 0)[0],
        global_store(0, 1, 0)[1],
        S_ENDPGM,
    ];
    for (idx, exp) in [(0u32, 33u32), (1, 44), (2, 33), (3, 44)] {
        let got = run_compute_push(
            "pc_rel_sled_lshl3_addk",
            &pos_words,
            &[OUT as u32, (OUT >> 32) as u32, idx],
        );
        assert_eq!(got, vec![exp], "positive lshl3+addk idx={idx}");
    }
}

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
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

const fn vop3(op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
    [
        0xD400_0000 | (op << 16) | (sdst << 8) | vdst,
        (s2 << 18) | (s1 << 9) | s0,
    ]
}

/// Verbatim mirror of `tail2_rodata_words` in `crates/gantry-host/src/bin/smem/rodata.rs`.
#[test]
fn demo_smem_rodata_tail2_executes() {
    const DATA: [u32; 8] = [
        0xA000_0000,
        0xA000_0001,
        0xA000_0002,
        0xA000_0003,
        0xA000_0004,
        0xA000_0005,
        0xA000_0006,
        0xA000_0007,
    ];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4));
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]);
    words.push(0x8207_8005);
    words.push(0x9788_0602);
    words.push(0x8209_8007);
    words.extend(s_load(0, 10, 8, NULL, 0));
    words.push(0xB788_000C);
    words.push(0x8188_8408);
    words.extend(s_load(0, 11, 8, NULL, 0));
    words.extend([0x880D_FF07, 0x0008_0000]);
    words.extend([0x870D_FF0D, 0x0000_FFFF]);
    words.push(0x806A_8C06);
    words.push(0x820D_800D);
    words.push(0xBE8D_1D93);
    words.extend([0x8A0D_FF0D, 0xFFFF_0000]);
    words.push(0x800E_9406);
    words.push(0x820F_8007);
    words.push(0x8010_8406);
    words.push(0x8211_8007);
    words.push(0xB483_0000);
    words.push(0x850C_0E6A);
    words.extend(s_load(0, 12, 12, NULL, 0));
    words.push(0x8590_0E10);
    words.extend(s_load(0, 13, 16, NULL, 0));
    let mut out_idx = 0u32;
    push_store_out(&mut words, 10, 4, &mut out_idx);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - 4) as u32;
    words.extend(DATA);

    let cases = [
        (
            0u32,
            0u32,
            [0xA000_0000, 0xA000_0002, 0xA000_0003, 0xA000_0001],
        ),
        (0, 1, [0xA000_0000, 0xA000_0002, 0xA000_0005, 0xA000_0005]),
        (5, 1, [0xA000_0005, 0xA000_0007, 0xA000_0005, 0xA000_0005]),
        (7, 0, [0xA000_0007, 0, 0xA000_0003, 0xA000_0001]),
        (0x4000_0000, 0, [0, 0, 0xA000_0003, 0xA000_0001]),
    ];
    for &(idx, cond, expected) in &cases {
        let got = run_compute_push(
            "pc_rel_demo_smem_tail2",
            &words,
            &[OUT as u32, (OUT >> 32) as u32, idx, cond],
        );
        assert_eq!(got, expected, "idx={idx:#x} cond={cond}");
    }
}

#[test]
fn scaled_s_lshl_add_and_signed_displacement_rodata() {
    const RODATA: [u32; 8] = [
        0x1000_0000,
        0x1000_0001,
        0x1000_0002,
        0x1000_0003,
        0x1000_0004,
        0x1000_0005,
        0x1000_0006,
        0x1000_0007,
    ];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let base_lit = words.len() + 1;
    words.extend([sop2(0x00, 6, 4, 255), 0]); // s_add_u32 s6, s4, <rel>
    words.push(sop2(0x04, 7, 5, 0x80)); // s_addc_u32 s7, s5, 0
    // s_lshl{1,2,3,4}_add_u32 against PcLo s6 with s2 = dynamic index.
    words.push(sop2(0x2E, 8, 2, 6)); // s8 = (s2 << 1) + s6
    words.push(sop2(0x04, 9, 7, 0x80));
    words.extend(s_load(0, 16, 8, NULL, 0));
    words.push(sop2(0x2F, 8, 2, 6)); // s8 = (s2 << 2) + s6
    words.push(sop2(0x04, 9, 7, 0x80));
    words.extend(s_load(0, 17, 8, NULL, 0));
    words.push(sop2(0x30, 8, 2, 6)); // s8 = (s2 << 3) + s6
    words.push(sop2(0x04, 9, 7, 0x80));
    words.extend(s_load(0, 18, 8, NULL, 0));
    words.push(sop2(0x31, 8, 2, 6)); // s8 = (s2 << 4) + s6
    words.push(sop2(0x04, 9, 7, 0x80));
    words.extend(s_load(0, 19, 8, NULL, 0));
    // Constant s_addk_i32 (+16, -8 -> +8) and constant s_sub_i32 (-4 -> +4).
    words.push(s_mov_sgpr(10, 6));
    words.push(sopk(0x0F, 10, 16));
    words.push(sopk(0x0F, 10, -8));
    words.push(sop2(0x03, 10, 10, 0x84)); // s_sub_i32 s10, s10, 4 -> +4 bytes (RODATA[1])
    words.push(s_mov_sgpr(11, 7));
    words.extend(s_load(0, 20, 10, NULL, 0));
    let mut out_idx = 0u32;
    push_store_out(&mut words, 16, 5, &mut out_idx);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[base_lit] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let got0 = run_compute_push(
        "pc_rel_lshl_all_widths_0",
        &words,
        &[OUT as u32, (OUT >> 32) as u32, 0],
    );
    assert_eq!(
        got0,
        [RODATA[0], RODATA[0], RODATA[0], RODATA[0], RODATA[1]]
    );

    let got1 = run_compute_push(
        "pc_rel_lshl_all_widths_1",
        &words,
        &[OUT as u32, (OUT >> 32) as u32, 2],
    );
    assert_eq!(got1, [RODATA[1], RODATA[2], RODATA[4], 0, RODATA[1]]);

    // 32-bit wrap via s_lshl2_add_u32 (s2 = 0x4000_0000) carries hi=1 -> OOB 0.
    let got_wrap = run_compute_push(
        "pc_rel_lshl_wrap",
        &words,
        &[OUT as u32, (OUT >> 32) as u32, 0x4000_0000],
    );
    assert_eq!(got_wrap[1], 0);

    // Refusal boundaries: PcLo in S0 of s_lshl1_add_u32, dynamic s_sub_i32, wrapping s_addk_i32.
    assert_refusal(
        &[s_getpc_b64(4), sop2(0x2E, 6, 4, 2), S_ENDPGM],
        3,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[s_getpc_b64(4), sop2(0x03, 6, 4, 2), S_ENDPGM],
        3,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[s_getpc_b64(4), sopk(0x0F, 4, -8), S_ENDPGM],
        2,
        "pc pointer arithmetic",
    );
}

#[test]
fn vsharp_mask_clearing_and_dynamic_stride_or_rodata() {
    const RODATA: [u32; 4] = [0x2200_0000, 0x2200_0001, 0x2200_0002, 0x2200_0003];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let base_lit = words.len() + 1;
    words.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = rodata_lo
    words.push(sop2(0x04, 7, 5, 0x80)); // s7 = rodata_hi

    // 1. s_and_b32 s_hi, s_hi, 0xFFFF clears vsharp_flags so s_addc_u32 succeeds.
    words.extend([sop2(0x10, 9, 7, 255), 0x0008_0000]); // vsharp_flags = true
    words.extend([sop2(0x0E, 9, 9, 255), 0x0000_FFFF]); // clears vsharp_flags = false
    words.push(sop2(0x00, 8, 6, 0x84)); // &RODATA[1]
    words.push(sop2(0x04, 9, 9, 0x80));
    words.extend(s_load(0, 12, 8, NULL, 0)); // RODATA[1]

    // 2. Local constant folding (s_bfm_b32 + s_mov_b64) + s_andn2_b32 + s_bitset1_b32.
    words.push(sop1(0x1D, 9, 0x80 + 19)); // s_bitset1_b32 bit 19 -> sets vsharp_flags
    words.push(sop2(0x24, 10, 0x90, 0x90)); // s_bfm_b32 s10, 16, 16 -> 0xFFFF_0000
    words.push(sop2(0x14, 9, 9, 10)); // s_andn2_b32 s9, s9, s10 -> clears vsharp_flags
    words.push(sop1(0x04, 10, 8)); // s_mov_b64 s[10:11], s[8:9]
    words.push(sop2(0x00, 10, 10, 0x84)); // &RODATA[2]
    words.push(sop2(0x04, 11, 11, 0x80));
    words.extend(s_load(0, 13, 10, NULL, 0)); // RODATA[2]

    // 3. Dynamic-stride s_lshl_b32 (_, 18) -> low16_zero -> s_or_b32 V# s_buffer_load.
    words.push(sop2(0x1E, 14, 2, 0x80 + 18)); // s14 = push[2] << 18 (stride 8 when push[2]==2)
    words.push(sop1(0x03, 16, 6));
    words.push(sop2(0x10, 17, 7, 14)); // low16_zero provenance -> vsharp_flags = true
    words.push(sop1(0x03, 18, 0x82)); // NUM_RECORDS = 2
    words.extend([sop1(0x03, 19, 255), 0x1000_0000]); // OOB_SELECT = 1
    words.extend(s_buffer_load(0x08, 14, 16, NULL, 8)); // stride=8 byte 8 -> RODATA[2]
    words.push(sop1(0x03, 15, 13)); // slot 1 = RODATA[2]
    words.push(sop1(0x03, 13, 12)); // slot 0 = RODATA[1] (pack s[13, 15, 14] -> s12=RODATA[1], s13=RODATA[2], s14=RODATA[2])
    words.push(sop1(0x03, 12, 13));
    words.push(sop1(0x03, 13, 15));
    let mut out_idx = 0u32;
    push_store_out(&mut words, 12, 3, &mut out_idx);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[base_lit] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let got = run_compute_push(
        "pc_rel_mask_clear_dyn_stride_vsharp",
        &words,
        &[OUT as u32, (OUT >> 32) as u32, 2],
    );
    assert_eq!(got, [RODATA[1], RODATA[2], RODATA[2]]);

    // Refusals: s_bitset0_b32 on low bits (<16), s_and_b32 keeping upper flag bit across s_addc,
    // and non-low16_zero dynamic shift in s_or_b32.
    assert_refusal(
        &[s_getpc_b64(4), sop1(0x1B, 5, 0x83), S_ENDPGM],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            sop2(0x10, 5, 5, 255),
            0x0008_0000,
            sop2(0x0E, 5, 5, 255),
            0x0001_FFFF,
            sop2(0x00, 4, 4, 0x84),
            sop2(0x04, 5, 5, 0x80),
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            sop2(0x1E, 6, 2, 0x8F), // shift 15 -> NOT low16_zero
            sop2(0x10, 5, 5, 6),
            S_ENDPGM,
        ],
        3,
        "pc pointer arithmetic",
    );

    // Nonzero high bits [31:16] must be preserved when s_and_b32 / s_andn2_b32 / s_bitset0_b32
    // does NOT actually clear them: s_and_b32(..., -1) keeps 0x10000 -> "rodata out of bounds",
    // whereas s_and_b32(..., 0xFFFF) clears bit 16 and reads RODATA[0].
    let mut oob_hi_words = vec![
        s_getpc_b64(4),
        sop2(0x00, 6, 4, 255),
        0,
        sop2(0x04, 7, 5, 255),
        0x0001_0000,            // exact_hi = 0x1_0000 (OOB!)
        sop2(0x0E, 7, 7, 0xC1), // s_and_b32 s7, s7, -1 -> keeps 0x1_0000!
    ];
    oob_hi_words.extend(s_load(0, 8, 6, NULL, 0));
    oob_hi_words.push(S_ENDPGM);
    let oob_off = (oob_hi_words.len() * 4 - 4) as u32;
    oob_hi_words[2] = oob_off;
    oob_hi_words.extend(RODATA);
    assert_refusal(&oob_hi_words, 2, "rodata out of bounds");

    oob_hi_words[5] = sop2(0x0E, 7, 7, 255);
    oob_hi_words.splice(6..6, [0x0000_FFFFu32]); // s_and_b32 s7, s7, 0xFFFF clears 0x1_0000 -> in bounds!
    oob_hi_words[2] += 4;
    let mut out_fix = oob_hi_words[..oob_hi_words.len() - RODATA.len() - 1].to_vec();
    let mut store_idx = 0u32;
    push_store_out(&mut out_fix, 8, 1, &mut store_idx);
    out_fix.push(S_ENDPGM);
    out_fix[2] = (out_fix.len() * 4 - 4) as u32;
    out_fix.extend(RODATA);
    let got_cleared = run_compute_push(
        "pc_rel_high_bits_cleared_by_0xffff",
        &out_fix,
        &[OUT as u32, (OUT >> 32) as u32],
    );
    assert_eq!(got_cleared, [RODATA[0]]);
}

#[test]
fn vgpr_pc_reuse_under_narrowed_exec_and_readfirstlane() {
    const RODATA: [u32; 4] = [0x3300_0000, 0x3300_0001, 0x3300_0002, 0x3300_0003];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let base_lit = words.len() + 1;
    words.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    words.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi

    // Non-entry writes to v2, v3, v4 before narrowing EXEC (testing relaxed merge_vgpr_write).
    words.push(vop1(0x01, 2, 0x80));
    words.push(vop1(0x01, 3, 0x80));
    words.extend([0x7E08_02FF, 0xBEEF_0000]); // v4 = sentinel for lanes 0,1

    // Narrow EXEC to lanes {2, 3}.
    words.push(0x7D90_0081); // v_cmp_le_u32 vcc, 1, v0? Wait: check 2 <= v0 -> v_cmp_le_u32 2, v0 -> 0x7D86_0082
    words.pop();
    words.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 (lanes 2, 3)
    words.push(sop1(0x24, 16, 106)); // s_and_saveexec_b64 s[16:17], vcc
    words.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback when EXEC==0
    words.push(0xBF88_000E); // s_cbranch_execz +14 (prove EXEC != 0 for v_readfirstlane_b32)
    words.push(0x340A_0082); // v5 = v0 * 4 (lane 2 -> 8, lane 3 -> 12)
    words.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
    words.push(vop1(0x01, 6, 0x80)); // v6 = 0
    words.push(vop2(0x28, 3, 7, 6)); // v_add_co_ci_u32 v3, vcc, s7, v6
    // v_readfirstlane_b32 under matching non-empty narrowed EXEC -> reads lane 2 (&RODATA[2]) -> s_load!
    words.push(vop1(0x02, 8, 256 + 2));
    words.push(vop1(0x02, 9, 256 + 3));
    words.extend(s_load(0, 10, 8, NULL, 0)); // s10 = RODATA[2]
    // Nested sub-EXEC (lane 3 only) reads v[2:3] written at outer narrowed EXEC (exec_parent dominance!).
    words.push(0x7D84_0083); // v_cmp_eq_u32 vcc, 3, v0 (lane 3 only)
    words.push(sop1(0x24, 18, 106)); // s_and_saveexec_b64 s[18:19], vcc
    words.extend(global_load(0x0C, 4, 2, NULL, 0)); // lane 3 loads RODATA[3]; lane 2 keeps v4=0xBEEF_0000
    words.push(sop1(0x04, 126, 18)); // restore outer {2,3}
    words.push(sop1(0x04, 126, 16)); // restore {0,1,2,3}

    // Store [v4, s10] per lane at OUT + 8 * tid.
    words.push(0x340E_0083); // v7 = tid * 8
    words.push(vop1(0x01, 8, 10)); // v8 = s10 (RODATA[2])
    words.extend(global_store(7, 4, 0));
    words.extend([0xDC70_8004, (8 << 8) | 7]);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[base_lit] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let mem = run_compute_wave(
        "pc_rel_vgpr_reuse_narrowed_exec",
        &words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    assert_eq!(mem[&OUT], 0xBEEF_0000);
    assert_eq!(mem[&(OUT + 8)], 0xBEEF_0000);
    assert_eq!(mem[&(OUT + 16)], 0xBEEF_0000);
    assert_eq!(mem[&(OUT + 24)], RODATA[3]);
    for lane in 0..4u64 {
        assert_eq!(mem[&(OUT + 8 * lane + 4)], RODATA[2]);
    }

    // Widened EXEC refusal: restoring EXEC before reading VGPR PC via global_load or v_readfirstlane.
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            sop1(0x24, 16, 106),
            vop1(0x01, 2, 4),
            vop1(0x01, 3, 5),
            sop1(0x04, 126, 16), // restore wider EXEC
            global_load(0x0C, 0, 2, NULL, 0)[0],
            global_load(0x0C, 0, 2, NULL, 0)[1],
            S_ENDPGM,
        ],
        2,
        "rodata base not constant",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            0x7D84_0081,
            sop1(0x24, 16, 106),
            vop1(0x01, 2, 4),
            sop1(0x04, 126, 16),
            vop1(0x02, 8, 256 + 2), // v_readfirstlane_b32 after EXEC restored
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );

    // Unguarded overwrite under possibly-empty narrowed EXEC must refuse v_readfirstlane_b32:
    // initialize v[2:3] to &RODATA[0] at entry, overwrite with &RODATA[1] under v_cmp_gt_u32
    // without s_cbranch_execz, then scalarize (empty EXEC reads lane 0's old &RODATA[0]!).
    let mut empty_exec_rfl = Vec::new();
    empty_exec_rfl.push(s_getpc_b64(4));
    let er_lit = empty_exec_rfl.len() + 1;
    empty_exec_rfl.extend([sop2(0x00, 6, 4, 255), 0]);
    empty_exec_rfl.push(sop2(0x04, 7, 5, 0x80));
    empty_exec_rfl.push(vop1(0x01, 2, 6));
    empty_exec_rfl.push(vop1(0x01, 3, 7));
    empty_exec_rfl.push(0x7D84_0081); // v_cmp_eq_u32 vcc, 1, v0
    empty_exec_rfl.push(sop1(0x24, 16, 106)); // s_and_saveexec_b64 (could be empty!)
    empty_exec_rfl.push(vop2(0x25, 2, 0x84, 2)); // v2 += 4 only on active lanes
    empty_exec_rfl.push(vop1(0x02, 8, 256 + 2)); // unguarded v_readfirstlane_b32
    empty_exec_rfl.push(vop1(0x02, 9, 256 + 3));
    empty_exec_rfl.extend(s_load(0, 10, 8, NULL, 0));
    empty_exec_rfl.push(S_ENDPGM);
    let er_rodata = empty_exec_rfl.len() * 4;
    empty_exec_rfl[er_lit] = (er_rodata - 4) as u32;
    empty_exec_rfl.extend(RODATA);
    assert_refusal(&empty_exec_rfl, 2, "pc pointer read as data");

    // Conversely, v_readfirstlane_b32 reading v[2:3] written under entry all_active EXEC
    // succeeds even under unguarded narrowed (or empty!) EXEC because lane 0 also wrote it.
    let mut entry_write_rfl = Vec::new();
    entry_write_rfl.push(s_getpc_b64(4));
    let ew_lit = entry_write_rfl.len() + 1;
    entry_write_rfl.extend([sop2(0x00, 6, 4, 255), 0]);
    entry_write_rfl.push(sop2(0x04, 7, 5, 0x80));
    entry_write_rfl.push(vop1(0x01, 2, 6)); // entry EXEC write (&RODATA[0])
    entry_write_rfl.push(vop1(0x01, 3, 7));
    entry_write_rfl.push(0x7D84_0089); // v_cmp_eq_u32 vcc, 9, v0 -> EXEC = 0 on 4-lane wave!
    entry_write_rfl.push(sop1(0x24, 16, 106));
    entry_write_rfl.push(vop1(0x02, 8, 256 + 2));
    entry_write_rfl.push(vop1(0x02, 9, 256 + 3));
    entry_write_rfl.extend(s_load(0, 10, 8, NULL, 0));
    entry_write_rfl.push(sop1(0x04, 126, 16));
    entry_write_rfl.push(vop1(0x01, 4, 10));
    entry_write_rfl.push(0x340E_0082); // v7 = tid * 4
    entry_write_rfl.extend(global_store(7, 4, 0));
    entry_write_rfl.push(S_ENDPGM);
    let ew_rodata = entry_write_rfl.len() * 4;
    entry_write_rfl[ew_lit] = (ew_rodata - 4) as u32;
    entry_write_rfl.extend(RODATA);
    let ew_mem = run_compute_wave(
        "pc_rel_entry_write_empty_exec_readfirstlane",
        &entry_write_rfl,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    for lane in 0..4u64 {
        assert_eq!(ew_mem[&(OUT + 4 * lane)], RODATA[0], "ew lane {lane}");
    }
}

#[test]
fn vector_sub_and_non_carrying_rodata_ops() {
    const RODATA: [u32; 4] = [0x4400_0000, 0x4400_0001, 0x4400_0002, 0x4400_0003];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let base_lit = words.len() + 1;
    words.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    words.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
    words.push(sop2(0x00, 8, 6, 0x8C)); // s8 = &RODATA[3]
    words.push(sop2(0x04, 9, 7, 0x80)); // s9 = hi

    // 1. v_subrev_co_u32 + v_subrev_co_ci_u32: (&RODATA[3] - 8) = &RODATA[1].
    words.push(vop1(0x01, 2, 8));
    words.push(vop1(0x01, 3, 9));
    words.extend(vop3(0x319, 4, 106, 0x88, 256 + 2, 0)); // v4 = v2 - 8 (&RODATA[1])
    words.push(vop2(0x2A, 5, 0x80, 3)); // v5 = v3 - 0 - borrow
    words.extend(global_load(0x0C, 10, 4, NULL, 0)); // v10 = RODATA[1]

    // 2. Constant non-carrying v_add_nc_u32 (+4 -> RODATA[2]) & v_subrev_nc_u32 (-4 -> RODATA[0]).
    words.push(vop2(0x25, 6, 0x84, 4)); // v6 = 4 + v4 (&RODATA[2])
    words.push(vop1(0x01, 7, 5));
    words.extend(global_load(0x0C, 11, 6, NULL, 0)); // v11 = RODATA[2]
    words.push(vop2(0x27, 8, 0x84, 4)); // v8 = v4 - 4 (&RODATA[0])
    words.push(vop1(0x01, 9, 5));
    words.extend(global_load(0x0C, 12, 8, NULL, 0)); // v12 = RODATA[0]

    // 3. v_lshl_add_u32 with constant c0 << c1 + PcLo in S2 -> (3 << 2) + s6 = &RODATA[3].
    words.extend(vop3(0x346, 14, 0, 0x83, 0x82, 6));
    words.push(vop1(0x01, 15, 7));
    words.extend(global_load(0x0C, 13, 14, NULL, 0)); // v13 = RODATA[3]

    words.push(vop1(0x01, 16, 0x80)); // addr 0
    for (slot, vreg) in [10u32, 11, 12, 13].iter().enumerate() {
        words.extend([0xDC70_8000 | (4 * slot as u32), (vreg << 8) | 16]);
    }
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[base_lit] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let got = run_compute_push(
        "pc_rel_vector_sub_nc_lshl_add",
        &words,
        &[OUT as u32, (OUT >> 32) as u32],
    );
    assert_eq!(got, [RODATA[1], RODATA[2], RODATA[0], RODATA[3]]);

    // Refusals: non_pc - PcLo in v_sub_co_u32, dynamic v_add_nc_u32, wrapping v_subrev_nc_u32,
    // and dynamic/wrong-slot v_lshl_add_u32.
    assert_refusal(
        &[
            s_getpc_b64(4),
            vop3(0x310, 2, 106, 0x88, 4, 0)[0],
            vop3(0x310, 2, 106, 0x88, 4, 0)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            vop1(0x01, 2, 4),
            vop2(0x25, 3, 256 + 0, 2), // dynamic v0 + pc_lo
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            vop1(0x01, 2, 4),
            vop2(0x27, 3, 0xC0, 2), // v2 - 64 wraps below 0 -> refusal
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            vop3(0x346, 2, 0, 256 + 0, 0x82, 4)[0],
            vop3(0x346, 2, 0, 256 + 0, 0x82, 4)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            vop3(0x346, 2, 0, 4, 0x82, 0x80)[0],
            vop3(0x346, 2, 0, 4, 0x82, 0x80)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer arithmetic",
    );

    // Wave64 VOP3 v_{sub,subrev,add}_co_ci_u32 reading 2-dword s_getpc_b64 pair s[4:5] as carry/borrow predicate
    // and VOP2 v_sub_co_ci_u32 reading PC-tainted implicit VCC must all refuse "pc pointer read as data".
    for op in [0x128u32, 0x129, 0x12A] {
        let words = [
            s_getpc_b64(4),
            vop1(0x01, 2, 4),
            vop1(0x01, 3, 5),
            vop3(op, 3, 106, 256 + 3, 0x80, 4)[0],
            vop3(op, 3, 106, 256 + 3, 0x80, 4)[1],
            global_load(0x0C, 0, 2, NULL, 0)[0],
            global_load(0x0C, 0, 2, NULL, 0)[1],
            S_ENDPGM,
        ];
        let prog = crate::ir::build(&code_bytes(&words), true, 1).expect("build wave64 co_ci");
        match emit_compute(&prog, &no_io(), 2, [1, 1, 1]).unwrap_err() {
            ShaderError::Unsupported { what, .. } => assert_eq!(what, "pc pointer read as data"),
            other => panic!("op {op:#x}: expected pc pointer read as data, got {other:?}"),
        }
    }
    assert_refusal(
        &[
            s_getpc_b64(4),
            sop2(0x00, 106, 4, 0x84), // vcc_lo = PcLo (Ty::U32)
            vop1(0x01, 2, 4),
            vop1(0x01, 3, 5),
            vop1(0x01, 6, 0x80),
            vop2(0x29, 3, 256 + 3, 6), // implicit VCC borrow reads PC-derived vcc_lo
            global_load(0x0C, 0, 2, NULL, 0)[0],
            global_load(0x0C, 0, 2, NULL, 0)[1],
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );

    // Narrowed-EXEC v_sub_co_u32 setting borrow=1 on lane 1 must NOT propagate exact_hi=0xFFFF_FFFF
    // to a v_sub_co_ci_u32 running after wider EXEC is restored (lane 0 was inactive -> borrow[0]=0).
    let mut widen_carry_words = Vec::new();
    widen_carry_words.push(s_getpc_b64(4)); // pc4 = 4
    let wc_lit = widen_carry_words.len() + 1;
    widen_carry_words.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0] (< 256)
    widen_carry_words.push(sop2(0x04, 7, 5, 0x80)); // s7 = 0
    widen_carry_words.extend([sop1(0x03, 10, 255), 256]); // s10 = 256 > s6
    widen_carry_words.push(0x7D84_0081); // v_cmp_eq_u32 vcc, 1, v0 -> lane 1 only (lane 0 inactive!)
    widen_carry_words.push(sop1(0x24, 16, 106)); // s_and_saveexec_b64 s[16:17], vcc
    widen_carry_words.extend(vop3(0x310, 2, 106, 6, 10, 0)); // v_sub_co_u32 vcc, s6 - 256 (borrow=1 in {1}, 0 in lane 0)
    widen_carry_words.push(sop1(0x04, 126, 16)); // restore wider EXEC {0..3}
    widen_carry_words.push(vop1(0x01, 2, 6)); // v2 = &RODATA[0] (all_active)
    widen_carry_words.push(vop1(0x01, 4, 0x80)); // v4 = 0
    widen_carry_words.push(vop2(0x29, 3, 7, 4)); // v3 = s7 - 0 - borrow (0 on lane 0, -1 on lane 1!)
    widen_carry_words.push(vop1(0x02, 8, 256 + 2)); // v_readfirstlane_b32 s8, v2
    widen_carry_words.push(vop1(0x02, 9, 256 + 3)); // v_readfirstlane_b32 s9, v3 -> lane 0 (0)
    widen_carry_words.extend(s_load(0, 12, 8, NULL, 0)); // must read RODATA[0], not fold bogus OOB 0
    widen_carry_words.push(0x3416_0082); // v11 = tid * 4
    widen_carry_words.push(vop1(0x01, 12, 12)); // v12 = s12
    widen_carry_words.extend(global_store(11, 12, 0));
    widen_carry_words.push(S_ENDPGM);
    let wc_rodata = widen_carry_words.len() * 4;
    widen_carry_words[wc_lit] = (wc_rodata - 4) as u32;
    widen_carry_words.extend(RODATA);
    let wc_mem = run_compute_wave(
        "pc_rel_widened_exec_vec_carry_discarded",
        &widen_carry_words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    for lane in 0..4u64 {
        assert_eq!(wc_mem[&(OUT + 4 * lane)], RODATA[0], "wc lane {lane}");
    }
}

#[test]
fn cselect_cndmask_affine_and_vcc_scratch_rodata() {
    const RODATA: [u32; 6] = [
        0x5500_0000,
        0x5500_0001,
        0x5500_0002,
        0x5500_0003,
        0x5500_0004,
        0x5500_0005,
    ];
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // pc4 = 4
    let base_lit = words.len() + 1;
    words.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    words.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi

    // 1. Affine dynamic-before-constant displacement: (rodata + s2) + 8 -> loads RODATA[2 + idx].
    words.push(sop2(0x00, 8, 6, 2)); // dynamic first (s2)
    words.push(sop2(0x04, 9, 7, 0x80));
    words.push(sop2(0x00, 8, 8, 0x88)); // constant +8 after dynamic -> resolves island
    words.extend(s_load(0, 12, 8, NULL, 0));

    // 2. Ordinary Ty::U32 vcc_lo (106) and vcc_hi (107) scalar PC scratch + v_cndmask_b32.
    words.push(sop2(0x00, 106, 6, 0x84)); // vcc_lo = &RODATA[1]
    words.push(sop2(0x00, 107, 6, 0x90)); // vcc_hi = &RODATA[4]
    words.push(vop1(0x01, 2, 106)); // lane even -> RODATA[1]
    words.push(vop1(0x01, 3, 7));
    words.push(vop1(0x01, 4, 107)); // lane odd -> RODATA[4]
    words.push(vop1(0x01, 5, 7));
    words.push(0x360C_0081); // v6 = tid & 1
    words.push(0x7D84_0C81); // v_cmp_eq_u32 vcc, 1, v6
    words.push(vop2(0x01, 2, 256 + 2, 4)); // v_cndmask_b32 v2, v2, v4, vcc
    words.push(vop2(0x01, 3, 256 + 3, 5));
    words.extend(global_load(0x0C, 10, 2, NULL, 0)); // v10 = RODATA[1] (even) / RODATA[4] (odd)

    words.push(0x3416_0083); // v11 = tid * 8
    words.push(vop1(0x01, 12, 12)); // v12 = s12
    words.extend(global_store(11, 12, 0));
    words.extend([0xDC70_8004, (10 << 8) | 11]);
    words.push(S_ENDPGM);
    let rodata_off = words.len() * 4;
    words[base_lit] = (rodata_off - 4) as u32;
    words.extend(RODATA);

    let mem = run_compute_wave(
        "pc_rel_affine_vcc_cndmask",
        &words,
        &[OUT as u32, (OUT >> 32) as u32, 4],
        4,
    );
    for lane in 0..4usize {
        let base = OUT + 8 * lane as u64;
        assert_eq!(mem[&base], RODATA[3]);
        assert_eq!(
            mem[&(base + 4)],
            if lane % 2 == 0 { RODATA[1] } else { RODATA[4] }
        );
    }

    // Refusals: s_cselect_b32/b64 and v_cndmask_b32 mixing PC and non-PC data,
    // plus writing PC pointer into M0 (124) or Ty::Bool vcc.
    assert_refusal(
        &[
            s_getpc_b64(4),
            sop2(0x0A, 6, 4, 2), // s_cselect_b32 mixing PC + non-PC
            S_ENDPGM,
        ],
        3,
        "pc pointer read as data",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            sop2(0x0B, 6, 4, 0), // s_cselect_b64 mixing PC + non-PC
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );
    assert_refusal(
        &[
            s_getpc_b64(4),
            vop1(0x01, 2, 4),
            vop2(0x01, 3, 256 + 2, 0), // v_cndmask_b32 mixing PC + non-PC
            S_ENDPGM,
        ],
        2,
        "pc pointer read as data",
    );
    assert_refusal(
        &[s_getpc_b64(4), sop1(0x03, 124, 4), S_ENDPGM],
        2,
        "pc pointer read as data",
    );

    // Wave64 VOP3 v_cndmask_b32 with two-dword s_getpc_b64 pair s[4:5] as predicate must refuse.
    let wave64_pred_words = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop1(0x01, 3, 5),
        vop3(0x101, 2, 0, 256 + 2, 256 + 2, 4)[0],
        vop3(0x101, 2, 0, 256 + 2, 256 + 2, 4)[1],
        global_load(0x0C, 0, 2, NULL, 0)[0],
        global_load(0x0C, 0, 2, NULL, 0)[1],
        S_ENDPGM,
    ];
    let w64_prog =
        crate::ir::build(&code_bytes(&wave64_pred_words), true, 1).expect("build wave64");
    match emit_compute(&w64_prog, &no_io(), 2, [1, 1, 1]).unwrap_err() {
        ShaderError::Unsupported { what, .. } => assert_eq!(what, "pc pointer read as data"),
        other => panic!("expected pc pointer read as data, got {other:?}"),
    }
}

fn run_compute_wave_cfg(
    name: &str,
    words: &[u32],
    push: &[u32],
    lanes: usize,
    wave64: bool,
) -> (SpirvModule, BTreeMap<u64, u32>) {
    let program = crate::ir::build(&code_bytes(words), wave64, 1).expect("build");
    let mut inputs = Vec::new();
    if let Some(&(_, tid)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
        inputs.push((tid, crate::io::Input::ThreadIdInGroup(0)));
    }
    let io = crate::io::Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module =
        emit_compute(&program, &io, push.len() as u32, [lanes as u32, 1, 1]).expect("emit");
    dump_module(name, &module.words);
    let mut mem = BTreeMap::new();
    eval_spirv_wave(&module.words, push, lanes, &mut mem);
    (module, mem)
}

fn assert_refusal_cfg(words: &[u32], push_sgprs: u32, wave64: bool, expected: &'static str) {
    let err = match crate::ir::build(&code_bytes(words), wave64, 1) {
        Ok(program) => emit_compute(&program, &no_io(), push_sgprs, [4, 1, 1]).unwrap_err(),
        Err(e) => e,
    };
    match err {
        ShaderError::Unsupported { what, .. } => {
            assert_eq!(what, expected, "refusal mismatch (wave64={wave64})");
        }
        other => panic!("expected Unsupported({expected:?}), got {other:?}"),
    }
}

/// Collect `OpSelect` false operands whose type is `OpTypeInt 32 0` or `OpTypeFloat 32`
/// and ensure no `OpConstant u32 <pc_lit>` value from `s_getpc_b64` leaks into an
/// `OpSelect` old_dst slot.
fn assert_no_pc_const_in_select_old_dst(words: &[u32], pc4_lit: u32) {
    const OP_TYPE_INT: u32 = 21;
    let mut u32_ty = None;
    let mut f32_ty = None;
    let mut pc_ids = std::collections::HashSet::new();
    for (op, ops) in instructions(words) {
        match op {
            OP_TYPE_INT if ops.get(1) == Some(&32) && ops.get(2) == Some(&0) => {
                u32_ty = ops.first().copied();
            }
            OP_TYPE_FLOAT if ops.get(1) == Some(&32) => {
                f32_ty = ops.first().copied();
            }
            OP_CONSTANT if Some(ops[0]) == u32_ty && ops.len() >= 3 && ops[2] == pc4_lit => {
                pc_ids.insert(ops[1]);
            }
            OP_COPY_OBJECT if ops.len() >= 3 && pc_ids.contains(&ops[2]) => {
                pc_ids.insert(ops[1]);
            }
            OP_IADD if ops.len() >= 4 && (pc_ids.contains(&ops[2]) || pc_ids.contains(&ops[3])) => {
                pc_ids.insert(ops[1]);
            }
            OP_BITCAST if ops.len() >= 3 && pc_ids.contains(&ops[2]) => {
                pc_ids.insert(ops[1]);
            }
            OP_SELECT if (Some(ops[0]) == u32_ty || Some(ops[0]) == f32_ty) && ops.len() >= 5 => {
                assert!(
                    !pc_ids.contains(&ops[4]),
                    "synthetic PC SSA value {} leaked into OpSelect old_dst operand",
                    ops[4]
                );
            }
            _ => {}
        }
    }
}

/// Like [`assert_no_pc_const_in_select_old_dst`], scoped to `OpSelect`s whose
/// true arm is a load call result (for tests that legitimately pass a live PC
/// pointer through `v_cndmask_b32` before an in-place load).
fn assert_no_pc_const_in_load_select_old_dst(words: &[u32], pc4_lit: u32) {
    const OP_TYPE_INT: u32 = 21;
    let mut u32_ty = None;
    let mut f32_ty = None;
    let mut pc_ids = std::collections::HashSet::new();
    let mut call_ids = std::collections::HashSet::new();
    let mut saw_load_select = 0usize;
    for (op, ops) in instructions(words) {
        match op {
            OP_TYPE_INT if ops.get(1) == Some(&32) && ops.get(2) == Some(&0) => {
                u32_ty = ops.first().copied();
            }
            OP_TYPE_FLOAT if ops.get(1) == Some(&32) => {
                f32_ty = ops.first().copied();
            }
            OP_CONSTANT if Some(ops[0]) == u32_ty && ops.len() >= 3 && ops[2] == pc4_lit => {
                pc_ids.insert(ops[1]);
            }
            OP_COPY_OBJECT if ops.len() >= 3 && pc_ids.contains(&ops[2]) => {
                pc_ids.insert(ops[1]);
            }
            OP_IADD if ops.len() >= 4 && (pc_ids.contains(&ops[2]) || pc_ids.contains(&ops[3])) => {
                pc_ids.insert(ops[1]);
            }
            OP_BITCAST if ops.len() >= 3 && pc_ids.contains(&ops[2]) => {
                pc_ids.insert(ops[1]);
            }
            OP_FUNCTION_CALL if ops.len() >= 3 => {
                call_ids.insert(ops[1]);
            }
            OP_SELECT
                if (Some(ops[0]) == u32_ty || Some(ops[0]) == f32_ty)
                    && ops.len() >= 5
                    && call_ids.contains(&ops[3]) =>
            {
                saw_load_select += 1;
                assert!(
                    !pc_ids.contains(&ops[4]),
                    "synthetic PC SSA value {} leaked into load OpSelect old_dst operand",
                    ops[4]
                );
            }
            _ => {}
        }
    }
    assert!(
        saw_load_select >= 2,
        "expected load OpSelects for global_load_dwordx2"
    );
}

#[test]
fn dead_old_dst_inplace_global_load_wave32_and_wave64() {
    const RODATA: [u32; 6] = [
        0xD000_0000,
        0xD000_0001,
        0xD000_0002,
        0xD000_0003,
        0xD000_0004,
        0xD000_0005,
    ];
    for wave64 in [false, true] {
        let mut words = Vec::new();
        words.extend([0x7E0C_02FF, 0xCAFE_1111]); // v6 = sentinel lo
        words.extend([0x7E0E_02FF, 0xCAFE_2222]); // v7 = sentinel hi
        words.push(s_getpc_b64(4)); // pc4 = 20 (words.len() == 4 before push -> 5*4 = 20)
        let add_lit = words.len() + 1;
        words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rel> (&RODATA[2])
        words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
        words.push(vop1(0x01, 2, 6)); // v2 = s6
        words.push(vop1(0x01, 3, 7)); // v3 = s7
        words.push(vop2(0x1B, 1, 0x81, 0)); // v_and_b32 v1, 1, v0
        words.push(0x7D84_0281); // v_cmp_eq_u32 vcc, 1, v1 -> {1, 3}
        words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        words.push(vop2(0x1B, 8, 0x82, 0)); // v_and_b32 v8, 2, v0
        words.push(0x7D84_1082); // v_cmp_eq_u32 vcc, 2, v8 (lane 3 -> 1)
        words.push(vop2(0x25, 4, 0x88, 2)); // v_add_nc_u32 v4, 8, v2 (&RODATA[4])
        words.push(vop1(0x01, 5, 256 + 3)); // v_mov_b32 v5, v3
        words.push(vop2(0x01, 2, 256 + 2, 4)); // v_cndmask_b32 v2, v2, v4, vcc (lane 1 -> [2], lane 3 -> [4])
        words.push(vop2(0x01, 3, 256 + 3, 5)); // v_cndmask_b32 v3, v3, v5, vcc
        words.extend(global_load(0x0D, 2, 2, NULL, 0)); // global_load_dwordx2 v[2:3], v[2:3], off
        words.push(vop1(0x01, 6, 256 + 2)); // v6 = v2 (under narrowed EXEC)
        words.push(vop1(0x01, 7, 256 + 3)); // v7 = v3 (under narrowed EXEC)
        words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        words.push(vop2(0x1A, 8, 0x83, 0)); // v_lshlrev_b32 v8, 3, v0 (lane * 8)
        words.extend(global_store(8, 6, 0));
        words.extend([0xDC70_8004, (7 << 8) | 8]);
        words.push(S_ENDPGM);
        let rodata_off = words.len() * 4;
        words[add_lit] = (rodata_off - 20 + 8) as u32; // pc4 = 20 -> &RODATA[2]
        words.extend(RODATA);

        let name = if wave64 {
            "pc_rel_dead_old_dst_global_x2_w64"
        } else {
            "pc_rel_dead_old_dst_global_x2_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &words, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_load_select_old_dst(&module.words, 20);
        for lane in 0..4usize {
            let base = OUT + 8 * lane as u64;
            let (exp_lo, exp_hi) = match lane {
                1 => (RODATA[2], RODATA[3]),
                3 => (RODATA[4], RODATA[5]),
                _ => (0xCAFE_1111, 0xCAFE_2222),
            };
            assert_eq!(mem[&base], exp_lo, "wave64={wave64} lane {lane} lo");
            assert_eq!(mem[&(base + 4)], exp_hi, "wave64={wave64} lane {lane} hi");
        }
    }
}

#[test]
fn dead_old_dst_valu_float_phi_and_nested_subexec_wave32_and_wave64() {
    for wave64 in [false, true] {
        // 1) Overwrite dead PC v2 with float VALU (v_cvt_f32_i32, v_mul_legacy_f32, v_fma_f32)
        //    under narrowed EXEC {1, 3}, and overwrite dead PC v3 under exec1 {1, 3} then exec2 {3}
        //    and consume v3 under exec1 {1, 3} (exec2 <= exec1, both dead outside exec1!).
        let mut words = Vec::new();
        words.extend([0x7E0C_02FF, 0xDEAD_1111]); // v6 = sentinel f32
        words.extend([0x7E0E_02FF, 0xDEAD_2222]); // v7 = sentinel sub-exec
        words.push(s_getpc_b64(4)); // pc4 = 20
        words.push(vop1(0x01, 2, 4)); // v2 = s4 (PC lo)
        words.push(vop1(0x01, 3, 5)); // v3 = s5 (PC hi)
        words.push(vop2(0x1B, 1, 0x81, 0)); // v_and_b32 v1, 1, v0
        words.push(0x7D84_0281); // v_cmp_eq_u32 vcc, 1, v1 -> exec1 = {1, 3}
        words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        words.push(vop1(0x05, 2, 256)); // v_cvt_f32_i32 v2, v0 (overwrites dead PC v2)
        words.push(vop2(0x07, 2, 0xF4, 2)); // v_mul_legacy_f32 v2, 2.0, v2
        words.extend(vop3(0x14B, 2, 0, 256 + 2, 0xF2, 0xF2)); // v_fma_f32 v2, v2, 1.0, 1.0 -> 2*lane+1
        words.push(vop1(0x01, 6, 256 + 2)); // v6 = v2
        words.push(vop1(0x01, 3, 0x8A)); // v_mov_b32 v3, 10 (under exec1, overwrites dead PC v3)
        words.push(vop2(0x1B, 8, 0x82, 0)); // v_and_b32 v8, 2, v0
        words.push(0x7D84_1082); // v_cmp_eq_u32 vcc, 2, v8 -> lane 3
        words.push(0xBE92_246A); // s_and_saveexec_b64 s[18:19], vcc -> exec2 = {3}
        words.push(vop1(0x01, 3, 0x94)); // v_mov_b32 v3, 20 (under exec2 <= exec1)
        words.push(0xBEFE_0412); // s_mov_b64 exec, s[18:19] (back to exec1)
        words.push(vop2(0x25, 7, 0x81, 3)); // v_add_nc_u32 v7, 1, v3 (under exec1: lane 1->11, lane 3->21)
        words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        words.push(vop2(0x1A, 8, 0x83, 0)); // v_lshlrev_b32 v8, 3, v0
        words.extend(global_store(8, 6, 0));
        words.extend([0xDC70_8004, (7 << 8) | 8]);
        words.push(S_ENDPGM);

        let name = if wave64 {
            "pc_rel_dead_old_dst_valu_w64"
        } else {
            "pc_rel_dead_old_dst_valu_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &words, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&module.words, 20);
        for lane in 0..4usize {
            let base = OUT + 8 * lane as u64;
            let exp_f = match lane {
                1 => 3.0f32.to_bits(),
                3 => 7.0f32.to_bits(),
                _ => 0xDEAD_1111,
            };
            let exp_sub = match lane {
                1 => 11,
                3 => 21,
                _ => 0xDEAD_2222,
            };
            assert_eq!(mem[&base], exp_f, "wave64={wave64} lane {lane} f32");
            assert_eq!(mem[&(base + 4)], exp_sub, "wave64={wave64} lane {lane} sub");
        }

        // 2) Same-EXEC-dominated diamond Phi on dead PC VGPR consumed strictly inside narrowed EXEC.
        let mut phi_words = Vec::new();
        phi_words.extend([0x7E0C_02FF, 0xBEEF_0000]); // 0..1: v6 = sentinel
        phi_words.push(s_getpc_b64(4)); // 2: pc4 = 12
        phi_words.push(vop1(0x01, 2, 4)); // 3: v2 = s4 (PC lo)
        phi_words.push(vop2(0x1B, 1, 0x81, 0)); // 4: v1 = v0 & 1
        phi_words.push(0x7D84_0281); // 5: vcc = (v1 == 1) -> exec1 = {1, 3}
        phi_words.push(0xBE90_246A); // 6: s_and_saveexec_b64 s[16:17], vcc
        phi_words.push(0xBF06_8002); // 7: s_cmp_eq_i32 s2, 0
        phi_words.push(0xBF85_0002); // 8: s_cbranch_scc1 +2 -> word 11 (else)
        phi_words.push(vop1(0x01, 2, 0xB7)); // 9: v_mov_b32 v2, 55
        phi_words.push(s_branch(1)); // 10: s_branch +1 -> word 12 (join)
        phi_words.push(vop1(0x01, 2, 0xA1)); // 11: v_mov_b32 v2, 33
        phi_words.push(vop1(0x01, 6, 256 + 2)); // 12: v6 = v2 (under exec1!)
        phi_words.push(0xBEFE_0410); // 13: s_mov_b64 exec, s[16:17]
        phi_words.push(vop2(0x1A, 8, 0x82, 0)); // 14: v8 = v0 * 4
        phi_words.extend(global_store(8, 6, 0)); // 15..16
        phi_words.push(S_ENDPGM); // 17

        for (take_else, val) in [(0u32, 33u32), (1u32, 55u32)] {
            let phi_name = if wave64 {
                "pc_rel_dead_old_dst_phi_w64"
            } else {
                "pc_rel_dead_old_dst_phi_w32"
            };
            let (phi_mod, phi_mem) = run_compute_wave_cfg(
                phi_name,
                &phi_words,
                &[OUT as u32, (OUT >> 32) as u32, take_else],
                4,
                wave64,
            );
            assert_no_pc_const_in_select_old_dst(&phi_mod.words, 12);
            for lane in 0..4usize {
                let exp = if lane % 2 == 1 { val } else { 0xBEEF_0000 };
                assert_eq!(
                    phi_mem[&(OUT + 4 * lane as u64)],
                    exp,
                    "phi take_else={take_else} lane {lane}"
                );
            }
        }
    }

    // 3) Non-PC global_load overwriting a dead PC VGPR under narrowed EXEC.
    let mut non_pc_load = Vec::new();
    non_pc_load.extend([0x7E0C_02FF, 0xDEAD_7777]); // v6 = sentinel
    non_pc_load.push(s_getpc_b64(4)); // s[4:5] = PC
    non_pc_load.push(vop1(0x01, 2, 4)); // v2 = s4 (PC lo)
    non_pc_load.push(vop2(0x1B, 1, 0x81, 0));
    non_pc_load.push(0x7D84_0281); // vcc = odd lanes {1, 3}
    non_pc_load.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
    non_pc_load.push(vop2(0x1A, 8, 0x82, 0)); // v8 = lane * 4
    non_pc_load.extend(global_load(0x0C, 2, 8, 0, 0)); // global_load_dword v2, v8, s[0:1] (overwrites dead PC v2)
    non_pc_load.push(vop1(0x01, 6, 256 + 2)); // v6 = v2 under narrowed EXEC
    non_pc_load.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
    non_pc_load.extend(global_store(8, 6, 0));
    non_pc_load.push(S_ENDPGM);
    let np_prog = crate::ir::build(&code_bytes(&non_pc_load), false, 1).expect("build");
    emit_compute(&np_prog, &no_io(), 2, [4, 1, 1]).expect("emit non-pc global_load over dead pc");
}

#[test]
fn dead_old_dst_mandatory_refusals() {
    // R1: in-place global_load_dwordx2 v[2:3], v[2:3], off under narrowed EXEC, then v2 read after EXEC restore.
    let r1 = [
        s_getpc_b64(4),
        0x8006_B804, // s_add_u32 s6, s4, 56 -> .rodata at byte 60
        0x8207_8005, // s_addc_u32 s7, s5, 0
        vop1(0x01, 2, 6),
        vop1(0x01, 3, 7),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A, // narrow EXEC
        global_load(0x0D, 2, 2, NULL, 0)[0],
        global_load(0x0D, 2, 2, NULL, 0)[1],
        0xBEFE_0410,            // restore EXEC
        vop1(0x01, 6, 256 + 2), // read v2 after restore!
        global_store(0, 6, 0)[0],
        global_store(0, 6, 0)[1],
        S_ENDPGM,
        0xDEAD_BEEF,
        0xCAFE_BABE,
    ];
    for wave64 in [false, true] {
        assert_refusal_cfg(&r1, 2, wave64, "pc pointer read as data");
    }

    // R2: float VALU overwriting PC v2 under narrowed EXEC, then v2 stored after EXEC restore.
    let r2 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,            // narrow EXEC
        vop1(0x05, 2, 256),     // v_cvt_f32_i32 v2, v0
        vop2(0x07, 2, 0xF4, 2), // v_mul_legacy_f32 v2, 2.0, v2
        0xBEFE_0410,            // restore EXEC
        global_store(0, 2, 0)[0],
        global_store(0, 2, 0)[1],
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        assert_refusal_cfg(&r2, 2, wave64, "pc pointer arithmetic");
    }

    // R3: PC v2 overwritten under inner exec2, then read under outer (wider) narrowed exec1.
    let r3 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A, // exec1
        vop2(0x1B, 8, 0x82, 0),
        0x7D84_1082,
        0xBE92_246A,            // exec2 <= exec1
        vop1(0x01, 2, 256),     // overwrite PC v2 under exec2 ONLY
        0xBEFE_0412,            // restore to exec1 (wider than exec2!)
        vop1(0x01, 6, 256 + 2), // observe v2 under exec1 -> MUST REFUSE!
        0xBEFE_0410,
        global_store(0, 6, 0)[0],
        global_store(0, 6, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r3, 2, false, "pc pointer read as data");

    // R4: PC v2 overwritten under narrowed EXEC, then consumed by v_readfirstlane_b32.
    let r4 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,
        vop1(0x01, 2, 256),
        vop1(0x02, 8, 256 + 2), // v_readfirstlane_b32 s8, v2 (cross-lane!)
        0xBEFE_0410,
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r4, 2, false, "pc pointer read as data");

    // R5: PC v2 overwritten under narrowed EXEC, then consumed by DPP.
    let r5 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,
        vop1(0x01, 2, 256),
        0x7E0C_02FA, // v_mov_b32_dpp v6, v2 (cross-lane!)
        0xFF00_B102,
        0xBEFE_0410,
        global_store(0, 6, 0)[0],
        global_store(0, 6, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r5, 2, false, "pc pointer read as data");

    // R6: Phi escaping from narrowed EXEC diamond to restored wider EXEC.
    let r6 = [
        s_getpc_b64(4),           // 0
        vop1(0x01, 2, 4),         // 1
        vop2(0x1B, 1, 0x81, 0),   // 2
        0x7D84_0281,              // 3
        0xBE90_246A,              // 4: exec1
        vop2(0x1B, 8, 0x82, 0),   // 5
        0x7D84_1082,              // 6
        0xBF86_0002,              // 7: s_cbranch_vccz +2 -> 10
        vop1(0x01, 2, 0xB7),      // 8
        s_branch(1),              // 9 -> 11
        vop1(0x01, 2, 0xA1),      // 10
        0xBEFE_0410,              // 11: restore EXEC BEFORE reading phi(v2)!
        vop1(0x01, 6, 256 + 2),   // 12: read phi under wider EXEC!
        global_store(0, 6, 0)[0], // 13
        global_store(0, 6, 0)[1], // 14
        S_ENDPGM,                 // 15
    ];
    assert_refusal_cfg(&r6, 2, false, "pc pointer read as data");

    // R7: One-sided diamond overwrite (else leaves PC v2 intact -> mixed Phi).
    let r7 = [
        s_getpc_b64(4),           // 0
        vop1(0x01, 2, 4),         // 1
        vop2(0x1B, 1, 0x81, 0),   // 2
        0x7D84_0281,              // 3
        0xBE90_246A,              // 4: exec1
        vop2(0x1B, 8, 0x82, 0),   // 5
        0x7D84_1082,              // 6
        0xBF86_0001,              // 7: s_cbranch_vccz +1 -> 9 (skip overwrite!)
        vop1(0x01, 2, 0xB7),      // 8
        vop1(0x01, 6, 256 + 2),   // 9: reads phi(v2_new, v2_pc) under exec1
        0xBEFE_0410,              // 10
        global_store(0, 6, 0)[0], // 11
        global_store(0, 6, 0)[1], // 12
        S_ENDPGM,                 // 13
    ];
    assert_refusal_cfg(&r7, 2, false, "pc pointer read as data");

    // R8: Explicit source operand reading PC v2 under narrowed EXEC.
    let r8 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,
        vop2(0x07, 6, 256 + 2, 0), // v_mul_legacy_f32 v6, v2, v0 (explicit source v2!)
        0xBEFE_0410,
        global_store(0, 6, 0)[0],
        global_store(0, 6, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r8, 2, false, "pc pointer arithmetic");

    // R9: v_fmac_f32 v2, v0, v1 explicitly accumulates old_dst v2.
    let r9 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,
        vop2(0x2B, 2, 256, 1), // v_fmac_f32 v2, v0, v1 -> reads old_dst v2!
        0xBEFE_0410,
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r9, 2, false, "pc pointer arithmetic");

    // R10: SDWA PRESERVE (dst_sel = 4, dst_unused = 2) keeps untouched half of PC v2.
    let sdwa_preserve = (4 << 8) | (2 << 11) | (6 << 16) | (6 << 24);
    let r10 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,
        0x7E04_02F9, // v_mov_b32_sdwa v2, v0
        sdwa_preserve,
        0xBEFE_0410,
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r10, 2, false, "pc pointer read as data");

    // R11: buffer_load_ushort_d16_hi into PC v2 preserves kept half of v2.
    let r11 = [
        s_getpc_b64(4),
        0x8008_A404,         // s_add_u32 s8, s4, 36 -> .rodata at byte 40
        0x8209_8005,         // s_addc_u32 s9, s5, 0
        0xBE8A_0388,         // NUM_RECORDS = 8
        0xBE8B_0380,         // RSRC3 = 0
        vop1(0x01, 2, 4),    // v2 = PC lo
        vop1(0x01, 4, 0x80), // v4 = 0
        buf_load(0x025, 2, 4, 8, 0, true, false)[0],
        buf_load(0x025, 2, 4, 8, 0, true, false)[1],
        S_ENDPGM,
        0x1111_2222,
        0x3333_4444,
    ];
    assert_refusal_cfg(&r11, 2, false, "pc pointer read as data");

    // R12: Overwrite under narrowed EXEC, then subsequent write to v2 under WIDER restored EXEC.
    let r12 = [
        s_getpc_b64(4),
        vop1(0x01, 2, 4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,
        vop1(0x01, 2, 0x81), // v2 = 1 under narrowed EXEC
        0xBEFE_0410,         // restore wider EXEC
        vop1(0x01, 2, 0x82), // v2 = 2 under wider EXEC (old_dst comes from narrowed write!)
        global_store(0, 2, 0)[0],
        global_store(0, 2, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&r12, 2, false, "pc pointer read as data");
}

#[test]
fn wave64_split_half_exec_trap1_and_pc_rel_preservation() {
    // 1. VGPR PC written under `exec_hi = 0` (`s_mov_b32 exec_hi, 0`) then restored
    //    `exec_hi = -1` before load MUST NOT bypass exec domination (refused cleanly as
    //    `"rodata base not constant"`).
    let mut bad_pc = vec![
        s_getpc_b64(4),
        0x8006_9804, // s_add_u32 s6, s4, 24 -> .rodata after endpgm
        0x8207_8005, // s_addc_u32 s7, s5, 0
        0xBEFF_0380, // s_mov_b32 exec_hi, 0 (halves active!)
        vop1(0x01, 2, 6),
        vop1(0x01, 3, 7),
        0xBEFF_03C1, // s_mov_b32 exec_hi, -1 (wider!)
    ];
    bad_pc.extend(global_load(0x0C, 4, 2, NULL, 0));
    bad_pc.push(S_ENDPGM);
    bad_pc.push(0xDEAD_BEEF);
    assert_refusal_cfg(&bad_pc, 0, true, "rodata base not constant");

    // 2. When `exec_hi = 0` stays active across VGPR PC write + load, load succeeds!
    let mut ok_pc = vec![
        0xBE8C_047E, // save exec
        0xBEFF_0380, // s_mov_b32 exec_hi, 0
        s_getpc_b64(4),
        0x8006_AC04, // s_add_u32 s6, s4, 44 -> .rodata at byte 56 (12 + 44)
        0x8207_8005, // s_addc_u32 s7, s5, 0
        vop1(0x01, 2, 6),
        vop1(0x01, 3, 7),
    ];
    ok_pc.extend(global_load(0x0C, 4, 2, NULL, 0));
    ok_pc.push(0xBEFE_040C); // restore exec
    ok_pc.push(0x3400_0082); // v0 = lane * 4
    ok_pc.extend(global_store(0, 4, 0));
    ok_pc.push(S_ENDPGM);
    ok_pc.push(0x1234_ABCD);
    let ok_prog = crate::ir::build(&code_bytes(&ok_pc), true, 2).expect("build");
    let m = emit_compute(&ok_prog, &no_io(), 2, [64, 1, 1]).expect("pc_rel exec_hi=0 load");
    dump_module("pc_rel_w64_split_exec_ok", &m.words);

    // 3. Cross-half `s_andn2_b32 exec_hi, exec_lo, exec_hi` (`EXEC_LO & ~EXEC_HI`) can
    //    enable upper lanes 32..63 that were inactive under `exec_hi = 0` when `v[2:3]`
    //    was written, so `build_exec_graph` must NOT record `exec_hi` as narrowed and
    //    the load must refuse as `"rodata base not constant"`.
    let mut cross_andn2_pc = vec![
        s_getpc_b64(4),
        0x8006_9804, // s_add_u32 s6, s4, 24
        0x8207_8005, // s_addc_u32 s7, s5, 0
        0xBEFF_0380, // s_mov_b32 exec_hi, 0 (`exec_lo` stays -1, `exec_hi` = 0)
        vop1(0x01, 2, 6),
        vop1(0x01, 3, 7),
        0x8A7F_7F7E, // s_andn2_b32 exec_hi, exec_lo, exec_hi (`EXEC_LO & ~0` enables 32..63!)
    ];
    cross_andn2_pc.extend(global_load(0x0C, 4, 2, NULL, 0));
    cross_andn2_pc.push(S_ENDPGM);
    cross_andn2_pc.push(0xDEAD_BEEF);
    assert_refusal_cfg(&cross_andn2_pc, 0, true, "rodata base not constant");

    // Same for cross-half `s_and_b32 exec_hi, exec_lo, 1`:
    let mut cross_and_pc = cross_andn2_pc.clone();
    cross_and_pc[6] = 0x877F_817E; // s_and_b32 exec_hi, exec_lo, 1
    assert_refusal_cfg(&cross_and_pc, 0, true, "rodata base not constant");
}

#[test]
fn shadowed_pc_global_load_dword_and_x4_escape_preserve_v_prev() {
    const RODATA: [u32; 8] = [
        0xA100_0000,
        0xA100_0001,
        0xA100_0002,
        0xA100_0003,
        0xA100_0004,
        0xA100_0005,
        0xA100_0006,
        0xA100_0007,
    ];
    for wave64 in [false, true] {
        // 1) global_load_dword v2, v[2:3], off inside s_cbranch_execz-guarded if (exec_if = {1, 3})
        //    with v2 escaping .L_join and read under all-active EXEC.
        //    Inactive lanes {0, 2} MUST preserve v_prev (0xCAFE_1001), NOT zero!
        let mut words = Vec::new();
        words.extend([0x7E04_02FF, 0xCAFE_1001]); // 0..1: v2 = v_prev
        words.extend([0x7E06_02FF, 0xCAFE_1002]); // 2..3: v3 = v_prev_hi
        words.push(s_getpc_b64(4)); // 4: pc4 = 20
        let add_lit = words.len() + 1;
        words.extend([0x8006_FF04, 0]); // 5..6: s6 = &RODATA[0]
        words.push(0x8207_8005); // 7: s7 = hi
        words.push(vop2(0x1B, 1, 0x81, 0)); // 8: v1 = v0 & 1
        words.push(0x7D84_0281); // 9: vcc = (v1 == 1) -> {1, 3}
        words.push(0xBE90_246A); // 10: s_and_saveexec_b64 s[16:17], vcc
        let branch_idx = words.len();
        words.push(0xBF88_0000); // 11: s_cbranch_execz -> .L_join
        words.push(vop2(0x1A, 8, 0x82, 0)); // v8 = tid * 4
        words.extend(vop3(0x30F, 2, 106, 6, 256 + 8, 0)); // v_add_co_u32 v2, vcc, s6, v8 (clobbers v2!)
        words.push(vop1(0x01, 9, 0x80)); // v9 = 0
        words.push(vop2(0x28, 3, 7, 9)); // v_add_co_ci_u32 v3, vcc, s7, v9 (clobbers v3!)
        words.extend(global_load(0x0C, 2, 2, NULL, 0)); // global_load_dword v2, v[2:3], off
        let join_idx = words.len();
        words[branch_idx] = 0xBF88_0000 | (((join_idx - branch_idx - 1) as u32) & 0xFFFF);
        words.push(0xBEFE_0410); // .L_join: s_mov_b64 exec, s[16:17]
        words.push(vop2(0x1A, 8, 0x82, 0)); // v8 = tid * 4
        words.extend(global_store(8, 2, 0)); // store v2 under all-active EXEC
        words.push(S_ENDPGM);
        let rodata_off = words.len() * 4;
        words[add_lit] = (rodata_off - 20) as u32;
        words.extend(RODATA);

        let name = if wave64 {
            "pc_rel_shadowed_global_d1_w64"
        } else {
            "pc_rel_shadowed_global_d1_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &words, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&module.words, 20);
        for lane in 0..4usize {
            let expected = match lane {
                1 | 3 => RODATA[lane],
                _ => 0xCAFE_1001,
            };
            assert_eq!(
                mem[&(OUT + 4 * lane as u64)],
                expected,
                "d1 wave64={wave64} lane {lane}"
            );
        }

        // 2) global_load_dwordx4 v[2:5], v[2:3], off inside guarded if (exec_if = {1, 3})
        //    escaping .L_join. Inactive lanes preserve all 4 v_prev sentinels!
        let mut x4 = Vec::new();
        x4.extend([0x7E04_02FF, 0xCAFE_1001]); // 0..1: v2
        x4.extend([0x7E06_02FF, 0xCAFE_1002]); // 2..3: v3
        x4.extend([0x7E08_02FF, 0xCAFE_1003]); // 4..5: v4
        x4.extend([0x7E0A_02FF, 0xCAFE_1004]); // 6..7: v5
        x4.push(s_getpc_b64(4)); // 8: pc4 = 36
        let x4_lit = x4.len() + 1;
        x4.extend([0x8006_FF04, 0]); // 9..10: s6 = &RODATA[0]
        x4.push(0x8207_8005); // 11: s7 = hi
        x4.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
        x4.push(0x7D84_0281); // vcc = (v1 == 1)
        x4.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        let x4_br = x4.len();
        x4.push(0xBF88_0000); // s_cbranch_execz -> .L_join
        x4.push(vop2(0x1A, 8, 0x84, 0)); // v8 = tid * 16 (lane 1 -> 16, lane 3 -> 48 -> out, so use 0/16)
        x4.pop();
        x4.push(vop2(0x1A, 8, 0x82, 0)); // v8 = tid * 4 (lane 1 -> 4, lane 3 -> 12)
        x4.extend(vop3(0x30F, 2, 106, 6, 256 + 8, 0)); // v2 = s6 + v8
        x4.push(vop1(0x01, 9, 0x80)); // v9 = 0
        x4.push(vop2(0x28, 3, 7, 9)); // v3 = s7 + carry
        x4.extend(global_load(0x0E, 2, 2, NULL, 0)); // global_load_dwordx4 v[2:5], v[2:3], off
        let x4_join = x4.len();
        x4[x4_br] = 0xBF88_0000 | (((x4_join - x4_br - 1) as u32) & 0xFFFF);
        x4.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        x4.push(vop2(0x1A, 8, 0x84, 0)); // v8 = tid * 16
        for k in 0..4u32 {
            x4.extend([0xDC70_8000 | (4 * k), ((2 + k) << 8) | 8]);
        }
        x4.push(S_ENDPGM);
        let x4_rodata = x4.len() * 4;
        x4[x4_lit] = (x4_rodata - 36) as u32;
        x4.extend(RODATA);

        let name4 = if wave64 {
            "pc_rel_shadowed_global_x4_w64"
        } else {
            "pc_rel_shadowed_global_x4_w32"
        };
        let (mod4, mem4) =
            run_compute_wave_cfg(name4, &x4, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&mod4.words, 36);
        for lane in 0..4usize {
            let base = OUT + 16 * lane as u64;
            let expected = match lane {
                1 => [RODATA[1], RODATA[2], RODATA[3], RODATA[4]],
                3 => [RODATA[3], RODATA[4], RODATA[5], RODATA[6]],
                _ => [0xCAFE_1001, 0xCAFE_1002, 0xCAFE_1003, 0xCAFE_1004],
            };
            for k in 0..4usize {
                assert_eq!(
                    mem4[&(base + 4 * k as u64)],
                    expected[k],
                    "x4 wave64={wave64} lane {lane} word {k}"
                );
            }
        }
    }
}

#[test]
fn shadowed_pc_buffer_x3_ds_and_v_sub_f32_escape_preserve_v_prev() {
    const RODATA: [u32; 4] = [0xB200_0000, 0xB200_0001, 0xB200_0002, 0xB200_0003];
    for wave64 in [false, true] {
        // 1) buffer_load_dwordx3 + v_sub_f32 overwriting dead PcVal VGPRs inside if (exec_if)
        //    with results escaping .L_join.
        let mut words = Vec::new();
        words.extend([0x7E04_02FF, 0xAAA1_0001]); // 0..1: v2 = prev2
        words.extend([0x7E06_02FF, 0xAAA1_0002]); // 2..3: v3 = prev3
        words.extend([0x7E08_02FF, 0xAAA1_0003]); // 4..5: v4 = prev4
        words.extend([0x7E0A_02FF, 0xAAA1_0004]); // 6..7: v5 = prev5
        words.push(s_getpc_b64(4)); // 8: pc4 = 36
        let add_lit = words.len() + 1;
        words.extend([0x8008_FF04, 0]); // 9..10: s8 = &RODATA[0]
        words.push(0x8209_8005); // 11: s9 = hi
        words.push(0xBE8A_0390); // 12: s10 = 16 (NUM_RECORDS = 4 dwords)
        words.push(0xBE8B_0380); // 13: s11 = 0
        words.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
        words.push(0x7D84_0281); // vcc = (v1 == 1) -> {1, 3}
        words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        let br = words.len();
        words.push(0xBF88_0000); // s_cbranch_execz -> .L_join
        words.push(vop1(0x01, 2, 8)); // v2 = s8 (PC lo)
        words.push(vop1(0x01, 3, 9)); // v3 = s9 (PC hi)
        words.push(vop1(0x01, 4, 8)); // v4 = s8 (PC lo)
        words.push(vop1(0x01, 5, 8)); // v5 = s8 (PC lo)
        words.push(vop1(0x01, 8, 0x80)); // v8 = 0 (offset)
        words.extend(buf_load(0x00F, 2, 8, 8, 0, true, false)); // buffer_load_dwordx3 v[2:4], v8, s[8:11], 0 offen
        words.push(vop2(0x04, 5, 0xF4, 0)); // v_sub_f32 v5, 2.0, v0 (overwrites dead PC v5!)
        let join = words.len();
        words[br] = 0xBF88_0000 | (((join - br - 1) as u32) & 0xFFFF);
        words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        words.push(vop2(0x1A, 8, 0x84, 0)); // v8 = tid * 16
        for k in 0..4u32 {
            words.extend([0xDC70_8000 | (4 * k), ((2 + k) << 8) | 8]);
        }
        words.push(S_ENDPGM);
        let rodata_off = words.len() * 4;
        words[add_lit] = (rodata_off - 36) as u32;
        words.extend(RODATA);

        let name = if wave64 {
            "pc_rel_shadowed_buf_x3_sub_w64"
        } else {
            "pc_rel_shadowed_buf_x3_sub_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &words, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&module.words, 36);
        for lane in 0..4usize {
            let base = OUT + 16 * lane as u64;
            let expected = match lane {
                1 | 3 => [
                    RODATA[0],
                    RODATA[1],
                    RODATA[2],
                    (2.0f32 - f32::from_bits(lane as u32)).to_bits(),
                ],
                _ => [0xAAA1_0001, 0xAAA1_0002, 0xAAA1_0003, 0xAAA1_0004],
            };
            for k in 0..4usize {
                assert_eq!(
                    mem[&(base + 4 * k as u64)],
                    expected[k],
                    "buf_x3 wave64={wave64} lane {lane} word {k}"
                );
            }
        }

        // 2) ds_read_b32 overwriting dead PcVal VGPR inside if (exec_if) with escaping result.
        let mut ds_words = Vec::new();
        ds_words.extend([0x7E04_02FF, 0xCCC1_0001]); // 0..1: v2 = prev
        ds_words.extend([0x7E0C_02FF, 0x55AA_1234]); // 2..3: v6 = LDS value
        ds_words.push(vop1(0x01, 7, 0x80)); // 4: v7 = 0 (LDS addr)
        ds_words.extend([0xD834_0000, 0x0000_0607]); // 5..6: ds_write_b32 v7, v6
        ds_words.push(s_getpc_b64(4)); // 7: pc4 = 32
        ds_words.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
        ds_words.push(0x7D84_0281); // vcc = (v1 == 1)
        ds_words.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        let ds_br = ds_words.len();
        ds_words.push(0xBF88_0000); // s_cbranch_execz -> .L_join
        ds_words.push(vop1(0x01, 2, 4)); // v2 = s4 (PC lo)
        ds_words.extend([0xD8D8_0000, 0x0200_0007]); // ds_read_b32 v2, v7 (overwrites dead PC v2!)
        let ds_join = ds_words.len();
        ds_words[ds_br] = 0xBF88_0000 | (((ds_join - ds_br - 1) as u32) & 0xFFFF);
        ds_words.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        ds_words.push(vop2(0x1A, 8, 0x82, 0)); // v8 = tid * 4
        ds_words.extend(global_store(8, 2, 0));
        ds_words.push(S_ENDPGM);

        let ds_name = if wave64 {
            "pc_rel_shadowed_ds_read_w64"
        } else {
            "pc_rel_shadowed_ds_read_w32"
        };
        let ds_prog = crate::ir::build(&code_bytes(&ds_words), wave64, 2).expect("build ds");
        let ds_thread = ds_prog
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, value)| *value)
            .expect("v0 is thread id");
        let ds_io = Io {
            inputs: vec![(ds_thread, crate::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let ds_mod = emit_compute_with_lds(
            &ds_prog,
            &ds_io,
            2,
            [if wave64 { 64 } else { 32 }, 1, 1],
            1024,
        )
        .expect("emit ds");
        dump_module(ds_name, &ds_mod.words);
        assert_no_pc_const_in_select_old_dst(&ds_mod.words, 32);
        let mut ds_mem = BTreeMap::new();
        eval_spirv_wave(
            &ds_mod.words,
            &[OUT as u32, (OUT >> 32) as u32],
            4,
            &mut ds_mem,
        );
        for lane in 0..4usize {
            let expected = match lane {
                1 | 3 => 0x55AA_1234,
                _ => 0xCCC1_0001,
            };
            assert_eq!(
                ds_mem[&(OUT + 4 * lane as u64)],
                expected,
                "ds_read wave64={wave64} lane {lane}"
            );
        }
    }
}

#[test]
fn shadowed_pc_image_load_sample_and_typed_mubuf_compile_clean() {
    // 1) image_load overwriting dead PcVal VGPR inside narrowed EXEC.
    let img_load_words = [
        0x7E0C_02FF,
        0xCAFE_5555,     // v6 = v_prev
        s_getpc_b64(12), // s[12:13] = PC
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,         // vcc = (tid & 1) == 1
        0xBE90_246A,         // s_and_saveexec_b64 s[16:17], vcc
        vop1(0x01, 6, 12),   // v6 = PC lo (dead!)
        vop1(0x01, 4, 0x80), // v4 = 0
        vop1(0x01, 5, 0x80), // v5 = 0
        0xF000_0F08,         // image_load v[6:9], v[4:5], s[0:7] dmask:0xf dim:2D
        0x0000_0604,
        0xBEFE_0410, // restore exec
        vop2(0x1A, 10, 0x82, 0),
        global_store(10, 6, 0)[0],
        global_store(10, 6, 0)[1],
        S_ENDPGM,
    ];
    for wave64 in [false, true] {
        let prog = crate::ir::build(&code_bytes(&img_load_words), wave64, 2).expect("build img");
        let m = emit_compute(&prog, &no_io(), 8, [if wave64 { 64 } else { 32 }, 1, 1])
            .expect("image_load shadowed pc");
        dump_module(
            if wave64 {
                "pc_rel_shadowed_image_load_w64"
            } else {
                "pc_rel_shadowed_image_load_w32"
            },
            &m.words,
        );
        assert_no_pc_const_in_select_old_dst(&m.words, 12);
    }

    // 2) image_sample (implicit LOD) overwriting dead PcVal VGPR inside narrowed EXEC (fragment).
    //    Use s_wqm_b64 to preserve quad helper-lane faithfulness for the implicit-LOD sample.
    let img_sample_words = [
        0x7E0C_02FF,
        0xCAFE_6666,     // v6 = v_prev
        s_getpc_b64(12), // s[12:13] = PC
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,         // narrow exec
        0xBEFE_0A7E,         // s_wqm_b64 exec, exec (valid quad derivatives)
        vop1(0x01, 6, 12),   // v6 = PC lo (dead!)
        vop1(0x01, 4, 0x80), // v4 = 0
        vop1(0x01, 5, 0x80), // v5 = 0
        0xF080_0F08,         // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0604,
        0xBEFE_0410, // restore exec
        0xF800_000F, // exp mrt0, v6, v7, v8, v9 done
        0x0908_0706,
        S_ENDPGM,
    ];
    let samp_prog = crate::ir::build(&code_bytes(&img_sample_words), false, 2).expect("build samp");
    let root = RootBlock::layout(&[RootShape::Constants(12)], false).expect("root layout");
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    let sm = emit_fragment_root(&samp_prog, &no_io(), &root, &bindings)
        .expect("image_sample shadowed pc");
    dump_module("pc_rel_shadowed_image_sample_w32", &sm.words);
    assert_no_pc_const_in_select_old_dst(&sm.words, 12);

    // 3) buffer_load_format_x overwriting dead PcVal VGPR inside narrowed EXEC.
    let typed_words = [
        0x7E0C_02FF,
        0xCAFE_7777,     // v6 = v_prev
        s_getpc_b64(12), // s[12:13] = PC
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,         // narrow exec
        vop1(0x01, 6, 12),   // v6 = PC lo (dead!)
        vop1(0x01, 4, 0x80), // v4 = 0
        0xE000_1000,         // buffer_load_format_x v6, v4, s[0:3], 0 offen
        0x8000_0604,
        0xBEFE_0410, // restore exec
        vop2(0x1A, 10, 0x82, 0),
        global_store(10, 6, 0)[0],
        global_store(10, 6, 0)[1],
        S_ENDPGM,
    ];
    let t_prog = crate::ir::build(&code_bytes(&typed_words), false, 2).expect("build typed");
    let tm =
        emit_compute(&t_prog, &no_io(), 4, [32, 1, 1]).expect("buffer_load_format_x shadowed pc");
    dump_module("pc_rel_shadowed_typed_mubuf_w32", &tm.words);
    assert_no_pc_const_in_select_old_dst(&tm.words, 12);
}

#[test]
fn disjoint_lane_and_overwrite_covered_vgpr_mixed_phi_at_join() {
    const RODATA: [u32; 4] = [0xC300_0000, 0xC300_0001, 0xC300_0002, 0xC300_0003];
    for wave64 in [false, true] {
        // (a) Overwrite-covered join mixed_phi: v2 holds v_prev before inner if (W),
        //     temporary PcVal inside inner if (W) used by global_load into v8,
        //     joined at .L_inner_join under enclosing E_outer >= W, then overwritten by
        //     v_sub_f32 under E_outer and escaping .L_outer_join!
        let mut cov = Vec::new();
        cov.extend([0x7E04_02FF, 0xDEAD_AAAA]); // 0..1: v2 = v_prev
        cov.extend([0x7E10_02FF, 0xDEAD_BBBB]); // 2..3: v8 = load sentinel
        cov.push(s_getpc_b64(4)); // 4: pc4 = 20
        let add_lit = cov.len() + 1;
        cov.extend([0x8006_FF04, 0]); // 5..6: s6 = &RODATA[0]
        cov.push(0x8207_8005); // 7: s7 = hi
        cov.push(0x7D86_0081); // vcc = (1 <= v0) -> E_outer = {1, 2, 3}
        cov.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        let outer_br = cov.len();
        cov.push(0xBF88_0000); // s_cbranch_execz -> .L_outer_join
        cov.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
        cov.push(0x7D84_0281); // vcc = (v1 == 1) -> W = {1, 3} <= E_outer
        cov.push(0xBE92_246A); // s_and_saveexec_b64 s[18:19], vcc
        let inner_br = cov.len();
        cov.push(0xBF88_0000); // s_cbranch_execz -> .L_inner_join
        cov.push(vop1(0x01, 2, 6)); // v2 = s6 (PC lo)
        cov.push(vop1(0x01, 3, 7)); // v3 = s7 (PC hi)
        cov.extend(global_load(0x0C, 8, 2, NULL, 0)); // v8 = RODATA[0] (uses v[2:3])
        let inner_join = cov.len();
        cov[inner_br] = 0xBF88_0000 | (((inner_join - inner_br - 1) as u32) & 0xFFFF);
        cov.push(0xBEFE_0412); // .L_inner_join: s_mov_b64 exec, s[18:19] (E_outer >= W!)
        cov.push(vop2(0x04, 2, 0xF6, 0)); // v_sub_f32 v2, 4.0, v0 (overwrites mixed_phi v2!)
        let outer_join = cov.len();
        cov[outer_br] = 0xBF88_0000 | (((outer_join - outer_br - 1) as u32) & 0xFFFF);
        cov.push(0xBEFE_0410); // .L_outer_join: s_mov_b64 exec, s[16:17]
        cov.push(vop2(0x1A, 9, 0x83, 0)); // v9 = tid * 8
        cov.extend(global_store(9, 2, 0));
        cov.extend([0xDC70_8004, (8 << 8) | 9]);
        cov.push(S_ENDPGM);
        let rodata_off = cov.len() * 4;
        cov[add_lit] = (rodata_off - 20) as u32;
        cov.extend(RODATA);

        let name = if wave64 {
            "pc_rel_mixed_phi_overwrite_w64"
        } else {
            "pc_rel_mixed_phi_overwrite_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &cov, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&module.words, 20);
        for lane in 0..4usize {
            let base = OUT + 8 * lane as u64;
            let exp_v2 = match lane {
                0 => 0xDEAD_AAAA,
                _ => (4.0f32 - f32::from_bits(lane as u32)).to_bits(),
            };
            let exp_v8 = match lane {
                1 | 3 => RODATA[0],
                _ => 0xDEAD_BBBB,
            };
            assert_eq!(mem[&base], exp_v2, "cov wave64={wave64} lane {lane} v2");
            assert_eq!(
                mem[&(base + 4)],
                exp_v8,
                "cov wave64={wave64} lane {lane} v8"
            );
        }

        // (b) Disjoint-lane else-branch read via s_xor_b64 exec, exec, s[16:17].
        //     v2 holds 0x1122_3344 before if (W = {1, 3}); inside if (W), v2 holds PC lo
        //     (used by global_load into v8); at .L_else, s_xor_b64 flips exec to {0, 2}
        //     disjoint from W, and stores v2 to output!
        let mut disj = Vec::new();
        disj.extend([0x7E04_02FF, 0x1122_3344]); // 0..1: v2 = v_prev
        disj.extend([0x7E10_02FF, 0x7777_8888]); // 2..3: v8 = load sentinel
        disj.extend([0x7E12_02FF, 0x9999_AAAA]); // 4..5: v9 = else output sentinel
        disj.push(s_getpc_b64(4)); // 6: pc4 = 28
        let d_lit = disj.len() + 1;
        disj.extend([0x8006_FF04, 0]); // 7..8: s6 = &RODATA[0]
        disj.push(0x8207_8005); // 9: s7 = hi
        disj.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
        disj.push(0x7D84_0281); // vcc = (v1 == 1) -> W = {1, 3}
        disj.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        let d_br = disj.len();
        disj.push(0xBF88_0000); // s_cbranch_execz -> .L_else
        disj.push(vop1(0x01, 2, 6)); // v2 = s6 (PC lo)
        disj.push(vop1(0x01, 3, 7)); // v3 = s7 (PC hi)
        disj.extend(global_load(0x0C, 8, 2, NULL, 0)); // v8 = RODATA[0]
        let d_else = disj.len();
        disj[d_br] = 0xBF88_0000 | (((d_else - d_br - 1) as u32) & 0xFFFF);
        disj.push(sop2(0x13, 126, 126, 16)); // s_xor_b64 exec, exec, s[16:17] -> {0, 2}!
        disj.push(vop1(0x01, 9, 256 + 2)); // v9 = v2 (reads mixed_phi on disjoint else lanes!)
        disj.push(0xBEFE_0410); // s_mov_b64 exec, s[16:17]
        disj.push(vop2(0x1A, 10, 0x83, 0)); // v10 = tid * 8
        disj.extend(global_store(10, 9, 0));
        disj.extend([0xDC70_8004, (8 << 8) | 10]);
        disj.push(S_ENDPGM);
        let d_rodata = disj.len() * 4;
        disj[d_lit] = (d_rodata - 28) as u32;
        disj.extend(RODATA);

        let dname = if wave64 {
            "pc_rel_mixed_phi_disjoint_xor_w64"
        } else {
            "pc_rel_mixed_phi_disjoint_xor_w32"
        };
        let (dmod, dmem) =
            run_compute_wave_cfg(dname, &disj, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&dmod.words, 28);
        for lane in 0..4usize {
            let base = OUT + 8 * lane as u64;
            let exp_v9 = match lane {
                0 | 2 => 0x1122_3344,
                _ => 0x9999_AAAA,
            };
            let exp_v8 = match lane {
                1 | 3 => RODATA[0],
                _ => 0x7777_8888,
            };
            assert_eq!(dmem[&base], exp_v9, "disj wave64={wave64} lane {lane} v9");
            assert_eq!(
                dmem[&(base + 4)],
                exp_v8,
                "disj wave64={wave64} lane {lane} v8"
            );
        }
    }

    // (c) Disjoint-lane else-branch read via s_andn2_b32 exec_lo, s16, exec_lo (wave32).
    let mut andn2 = Vec::new();
    andn2.extend([0x7E04_02FF, 0x2233_4455]); // 0..1: v2 = v_prev
    andn2.extend([0x7E10_02FF, 0x6666_7777]); // 2..3: v8 = load sentinel
    andn2.extend([0x7E12_02FF, 0x8888_9999]); // 4..5: v9 = else output sentinel
    andn2.push(s_getpc_b64(4)); // 6: pc4 = 28
    let a2_lit = andn2.len() + 1;
    andn2.extend([0x8006_FF04, 0]); // 7..8: s6 = &RODATA[0]
    andn2.push(0x8207_8005); // 9: s7 = hi
    andn2.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
    andn2.push(0x7D84_0281); // vcc = (v1 == 1) -> W = {1, 3}
    andn2.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let a2_br = andn2.len();
    andn2.push(0xBF88_0000); // s_cbranch_execz -> .L_else
    andn2.push(vop1(0x01, 2, 6)); // v2 = s6 (PC lo)
    andn2.push(vop1(0x01, 3, 7)); // v3 = s7 (PC hi)
    andn2.extend(global_load(0x0C, 8, 2, NULL, 0)); // v8 = RODATA[0]
    let a2_else = andn2.len();
    andn2[a2_br] = 0xBF88_0000 | (((a2_else - a2_br - 1) as u32) & 0xFFFF);
    andn2.push(sop2(0x14, 126, 16, 126)); // s_andn2_b32 exec_lo, s16, exec_lo -> {0, 2}
    andn2.push(vop1(0x01, 9, 256 + 2)); // v9 = v2 (reads mixed_phi on disjoint else lanes!)
    andn2.push(sop1(0x03, 126, 16)); // s_mov_b32 exec_lo, s16
    andn2.push(vop2(0x1A, 10, 0x83, 0)); // v10 = tid * 8
    andn2.extend(global_store(10, 9, 0));
    andn2.extend([0xDC70_8004, (8 << 8) | 10]);
    andn2.push(S_ENDPGM);
    let a2_rodata = andn2.len() * 4;
    andn2[a2_lit] = (a2_rodata - 28) as u32;
    andn2.extend(RODATA);

    let (a2_mod, a2_mem) = run_compute_wave_cfg(
        "pc_rel_mixed_phi_disjoint_andn2_w32",
        &andn2,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
        false,
    );
    assert_no_pc_const_in_select_old_dst(&a2_mod.words, 28);
    for lane in 0..4usize {
        let base = OUT + 8 * lane as u64;
        let exp_v9 = match lane {
            0 | 2 => 0x2233_4455,
            _ => 0x8888_9999,
        };
        let exp_v8 = match lane {
            1 | 3 => RODATA[0],
            _ => 0x6666_7777,
        };
        assert_eq!(a2_mem[&base], exp_v9, "andn2 lane {lane} v9");
        assert_eq!(a2_mem[&(base + 4)], exp_v8, "andn2 lane {lane} v8");
    }
}

#[test]
fn shadowed_pc_and_mixed_phi_negative_controls() {
    // 1) Overwrite under E NOT covering W when dst is read on W \ E lanes -> MUST refuse!
    let uncovered = [
        0x7E04_02FF,
        0xCAFE_0001,    // v2 = v_prev
        s_getpc_b64(4), // s[4:5] = PC
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,      // vcc = {1, 3}
        0xBE90_246A,      // W = {1, 3}
        vop1(0x01, 2, 4), // v2 = PC lo under W
        vop2(0x1B, 8, 0x82, 0),
        0x7D84_1082,              // vcc = {3}
        0xBE92_246A,              // E = {3} (does NOT cover lane 1 in W!)
        vop1(0x01, 2, 0x85),      // v2 = 5 under E
        0xBEFE_0412,              // restore W = {1, 3}
        global_store(0, 2, 0)[0], // read v2 on W \ E (lane 1 still holds PC!)
        global_store(0, 2, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&uncovered, 2, false, "pc pointer read as data");

    // 2) Disagreeing non-PC arms in join mixed_phi -> MUST refuse!
    let disagree = [
        0x7E04_02FF,
        0x1111_1111, // v2 = arm A
        s_getpc_b64(4),
        0xBF06_8002, // s_cmp_eq_i32 s2, 0
        0xBF85_0005, // if s2 == 0 jump to PC branch
        0x7E04_02FF,
        0x2222_2222,      // v2 = arm B (different pre_pc!)
        s_branch(3),      // -> join
        0x7D84_0081,      // PC branch
        0xBE90_246A,      // narrow exec
        vop1(0x01, 2, 4), // v2 = PC lo (old = arm A)
        0xBEFE_0410,      // restore exec
        // join: v2 = phi(arm B, select(W, pc, arm A)) -> arms disagree!
        vop1(0x01, 2, 0x89),
        global_store(0, 2, 0)[0],
        global_store(0, 2, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&disagree, 4, false, "pc pointer read as data");

    // 3) Live SGPR mixed phi reading a PC pointer as data -> MUST refuse!
    let sgpr_mixed = [
        s_getpc_b64(4),
        0xBF06_8002,         // s_cmp_eq_i32 s2, 0
        0xBF85_0002,         // s_cbranch_scc1 +2
        sop1(0x03, 6, 0x81), // s6 = 1
        s_branch(1),
        sop1(0x03, 6, 4), // s6 = PC lo
        vop1(0x01, 2, 6), // v2 = mixed SGPR phi s6
        global_store(0, 2, 0)[0],
        global_store(0, 2, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&sgpr_mixed, 4, false, "pc pointer read as data");

    // 4) Reading mixed_phi in non-disjoint (then) branch -> MUST refuse!
    let non_disjoint_phi = [
        0x7E04_02FF,
        0x1122_3344,
        s_getpc_b64(4),
        vop2(0x1B, 1, 0x81, 0),
        0x7D84_0281,
        0xBE90_246A,      // W = {1, 3}
        0xBF88_0001,      // s_cbranch_execz -> join
        vop1(0x01, 2, 4), // v2 = PC lo
        // join: v2 = phi(v_prev, pc_lo), read under exec = W (NOT disjoint!)
        global_store(0, 2, 0)[0],
        global_store(0, 2, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal_cfg(&non_disjoint_phi, 2, false, "pc pointer read as data");
}

#[test]
fn guarded_readfirstlane_rejoined_and_execnz() {
    const RODATA: [u32; 4] = [0xD400_0000, 0xD400_0001, 0xD400_0002, 0xD400_0003];

    // Case A: wave32 s_and_saveexec_b32 + s_cbranch_execz fallthrough with
    //         v_add_co_u32 + v_add_co_ci_u32 + v_readfirstlane_b32.
    let mut a = Vec::new();
    a.push(s_getpc_b64(4)); // pc4 = 4
    let a_lit = a.len() + 1;
    a.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    a.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
    a.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
    a.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
    a.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let a_br = a.len();
    a.push(0xBF88_0000); // s_cbranch_execz -> end
    a.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
    a.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
    a.push(vop1(0x01, 8, 0x80)); // v8 = 0
    a.push(vop2(0x28, 3, 7, 8)); // v_add_co_ci_u32 v3, vcc, s7, v8
    a.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
    a.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
    a.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[2]
    let a_end = a.len();
    a[a_br] = 0xBF88_0000 | (((a_end - a_br - 1) as u32) & 0xFFFF);
    a.push(sop1(0x03, 126, 16)); // s_mov_b32 exec_lo, s16
    a.push(vop1(0x01, 4, 10));
    a.push(vop2(0x1A, 9, 0x82, 0));
    a.extend(global_store(9, 4, 0));
    a.push(S_ENDPGM);
    let a_rodata = a.len() * 4;
    a[a_lit] = (a_rodata - 4) as u32;
    a.extend(RODATA);

    let a_mem = run_compute_wave(
        "pc_rel_guarded_rfl_w32_b32",
        &a,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    for lane in 0..4u64 {
        assert_eq!(a_mem[&(OUT + 4 * lane)], RODATA[2], "case A lane {lane}");
    }

    // Case B: rejoined block where exec_phi = phi(W1 [B1], W2 [B2]) joins two
    //         s_cbranch_execz-guarded nonempty branches, then computes and lifts
    //         VGPR PcVal with v_readfirstlane_b32 under exec_phi.
    let mut b = Vec::new();
    b.push(s_getpc_b64(4)); // pc4 = 4
    let b_lit = b.len() + 1;
    b.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    b.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
    b.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
    b.push(0xBF06_8002); // s_cmp_eq_i32 s2, 0
    let b_if = b.len();
    b.push(0xBF85_0000); // s_cbranch_scc1 -> branch 2
    // Branch 1: W1 = {1, 2, 3}
    b.push(0x7D86_0081); // vcc = (1 <= v0)
    b.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let b_br1 = b.len();
    b.push(0xBF88_0000); // s_cbranch_execz -> restore_exit
    let b_j1 = b.len();
    b.push(0); // s_branch -> rejoin
    // Branch 2: W2 = {2, 3}
    let b_br2_lbl = b.len();
    b[b_if] = 0xBF85_0000 | (((b_br2_lbl - b_if - 1) as u32) & 0xFFFF);
    b.push(0x7D86_0082); // vcc = (2 <= v0)
    b.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let b_br2 = b.len();
    b.push(0xBF88_0000); // s_cbranch_execz -> restore_exit
    // Rejoin: exec_phi = phi(W1, W2), both nonempty!
    let b_rejoin = b.len();
    b[b_j1] = s_branch((b_rejoin - b_j1 - 1) as i16);
    b.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
    b.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
    b.push(vop1(0x01, 8, 0x80)); // v8 = 0
    b.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
    b.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
    b.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
    b.extend(s_load(0, 10, 12, NULL, 0));
    let b_exit = b.len();
    b[b_br1] = 0xBF88_0000 | (((b_exit - b_br1 - 1) as u32) & 0xFFFF);
    b[b_br2] = 0xBF88_0000 | (((b_exit - b_br2 - 1) as u32) & 0xFFFF);
    b.push(sop1(0x03, 126, 16)); // restore exec
    b.push(vop1(0x01, 4, 10));
    b.push(vop2(0x1A, 9, 0x82, 0));
    b.extend(global_store(9, 4, 0));
    b.push(S_ENDPGM);
    let b_rodata = b.len() * 4;
    b[b_lit] = (b_rodata - 4) as u32;
    b.extend(RODATA);

    for (s2, expected) in [(0u32, RODATA[2]), (1u32, RODATA[1])] {
        let b_mem = run_compute_wave(
            "pc_rel_guarded_rfl_rejoin",
            &b,
            &[OUT as u32, (OUT >> 32) as u32, s2],
            4,
        );
        for lane in 0..4u64 {
            assert_eq!(
                b_mem[&(OUT + 4 * lane)],
                expected,
                "case B s2={s2} lane {lane}"
            );
        }
    }

    // Case C: s_cbranch_execnz taken edge proves nonemptiness.
    let mut c = Vec::new();
    c.push(s_getpc_b64(4)); // pc4 = 4
    let c_lit = c.len() + 1;
    c.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    c.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
    c.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
    c.push(0x7D86_0082); // vcc = (2 <= v0) -> {2, 3}
    c.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let c_nz = c.len();
    c.push(0); // s_cbranch_execnz -> body
    let c_skip = c.len();
    c.push(0); // s_branch -> exit
    let c_body = c.len();
    c[c_nz] = s_cbranch_execnz((c_body - c_nz - 1) as i16);
    c.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
    c.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
    c.push(vop1(0x01, 8, 0x80)); // v8 = 0
    c.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
    c.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
    c.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
    c.extend(s_load(0, 10, 12, NULL, 0));
    let c_exit = c.len();
    c[c_skip] = s_branch((c_exit - c_skip - 1) as i16);
    c.push(sop1(0x03, 126, 16)); // restore exec
    c.push(vop1(0x01, 4, 10));
    c.push(vop2(0x1A, 9, 0x82, 0));
    c.extend(global_store(9, 4, 0));
    c.push(S_ENDPGM);
    let c_rodata = c.len() * 4;
    c[c_lit] = (c_rodata - 4) as u32;
    c.extend(RODATA);

    let c_mem = run_compute_wave(
        "pc_rel_guarded_rfl_execnz",
        &c,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    for lane in 0..4u64 {
        assert_eq!(c_mem[&(OUT + 4 * lane)], RODATA[2], "case C lane {lane}");
    }

    // Case D: unguarded potentially-empty EXEC with v_add_co_u32 + v_add_co_ci_u32
    //         + v_readfirstlane_b32 MUST stay strictly refused!
    let mut d = Vec::new();
    d.push(s_getpc_b64(4)); // pc4 = 4
    let d_lit = d.len() + 1;
    d.extend([sop2(0x00, 6, 4, 255), 0]);
    d.push(sop2(0x04, 7, 5, 0x80));
    d.push(0x7D86_0082); // vcc = (2 <= v0)
    d.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo (NO execz guard!)
    d.push(vop2(0x1A, 5, 0x82, 0));
    d.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
    d.push(vop1(0x01, 8, 0x80));
    d.push(vop2(0x28, 3, 7, 8));
    d.push(vop1(0x02, 12, 256 + 2)); // unguarded v_readfirstlane_b32
    d.push(vop1(0x02, 13, 256 + 3));
    d.extend(s_load(0, 10, 12, NULL, 0));
    d.push(S_ENDPGM);
    let d_rodata = d.len() * 4;
    d[d_lit] = (d_rodata - 4) as u32;
    d.extend(RODATA);
    assert_refusal(&d, 2, "pc pointer read as data");
}

#[test]
fn scc_guarded_readfirstlane_and_widening() {
    const RODATA: [u32; 4] = [0xD500_0000, 0xD500_0001, 0xD500_0002, 0xD500_0003];
    const fn s_cbranch_scc0(simm16: i16) -> u32 {
        0xBF84_0000 | (simm16 as u16 as u32)
    }

    // Helper: wave32 or wave64 s_and_saveexec_b{32,64} + s_cbranch_scc0 (fallthrough)
    //         or s_cbranch_scc1 (inverted taken edge) guarding VGPR PC-rel + rfl.
    let build_scc_guard = |wave64: bool, use_scc1: bool| {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
        let saveexec_op = if wave64 { 0x24 } else { 0x3C };
        let mov_exec_op = if wave64 { 0x04 } else { 0x03 };
        w.push(sop1(saveexec_op, 16, 106)); // s_and_saveexec_b{32,64} s16/s[16:17], vcc
        let br = w.len();
        w.push(0);
        let skip = if use_scc1 {
            let s = w.len();
            w.push(0);
            Some(s)
        } else {
            None
        };
        let body = w.len();
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v_add_co_ci_u32 v3, vcc, s7, v8
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[2]
        let end = w.len();
        if let Some(s) = skip {
            w[br] = s_cbranch_scc1((body - br - 1) as i16);
            w[s] = s_branch((end - s - 1) as i16);
        } else {
            w[br] = s_cbranch_scc0((end - br - 1) as i16);
        }
        w.push(sop1(mov_exec_op, 126, 16)); // restore exec
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        w
    };

    for (label, wave64, use_scc1) in [
        ("pc_rel_scc0_w32", false, false),
        ("pc_rel_scc1_w32", false, true),
        ("pc_rel_scc0_w64", true, false),
        ("pc_rel_scc1_w64", true, true),
    ] {
        let words = build_scc_guard(wave64, use_scc1);
        let (_, mem) = run_compute_wave_cfg(
            label,
            &words,
            &[OUT as u32, (OUT >> 32) as u32],
            4,
            wave64,
        );
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], RODATA[2], "{label} lane {lane}");
        }
    }

    // Waterfall loop (wave32 & wave64): s_andn2_b{32,64} exec, ... + s_cbranch_scc1
    // backedge proves non-empty EXEC at the loop header phi for v_readfirstlane_b32.
    let build_waterfall = |wave64: bool| {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x01, 4, 0x80)); // v4 = 0 output
        if wave64 {
            w.push(sop1(0x04, 16, 126)); // save initial exec
        } else {
            w.push(sop1(0x03, 16, 126)); // save initial exec_lo
        }
        let header = w.len();
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[first_lane]
        if wave64 {
            w.push(sop1(0x14, 18, 126)); // s_ff1_i32_b64 s18, exec
            w.push(sop2(0x1F, 18, 0x81, 18)); // s_lshl_b64 s[18:19], 1, s18
            w.push(sop1(0x24, 20, 18)); // s_and_saveexec_b64 s[20:21], s[18:19]
            w.push(vop1(0x01, 4, 10)); // v4 = s10 on first lane
            w.push(sop1(0x04, 126, 20)); // restore exec
            w.push(sop2(0x15, 126, 126, 18)); // s_andn2_b64 exec, exec, s[18:19]
        } else {
            w.push(sop1(0x13, 18, 126)); // s_ff1_i32_b32 s18, exec_lo
            w.push(sop2(0x1E, 19, 0x81, 18)); // s_lshl_b32 s19, 1, s18
            w.push(sop1(0x3C, 20, 19)); // s_and_saveexec_b32 s20, s19
            w.push(vop1(0x01, 4, 10)); // v4 = s10 on first lane
            w.push(sop1(0x03, 126, 20)); // restore exec
            w.push(sop2(0x14, 126, 126, 19)); // s_andn2_b32 exec_lo, exec_lo, s19
        }
        let back = w.len();
        w.push(s_cbranch_scc1((header as isize - back as isize - 1) as i16));
        if wave64 {
            w.push(sop1(0x04, 126, 16)); // restore initial exec
        } else {
            w.push(sop1(0x03, 126, 16)); // restore initial exec_lo
        }
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        w
    };

    for (label, wave64) in [
        ("pc_rel_waterfall_w32", false),
        ("pc_rel_waterfall_w64", true),
    ] {
        let words = build_waterfall(wave64);
        let (_, mem) = run_compute_wave_cfg(
            label,
            &words,
            &[OUT as u32, (OUT >> 32) as u32],
            4,
            wave64,
        );
        for lane in 0..4u64 {
            assert_eq!(
                mem[&(OUT + 4 * lane)],
                RODATA[lane as usize],
                "{label} lane {lane}"
            );
        }
    }

    // Same-block monotonic widening via s_or_saveexec_b32 and s_or_b32 writing EXEC.
    let build_widen = |use_saveexec: bool| {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
        // Capture lane-0 mask before narrowing so lane 0 is active during the compare.
        w.push(0x7D84_0080); // v_cmp_eq_u32 vcc, 0, v0 -> {0}
        w.push(sop1(0x03, 14, 106)); // s14 = vcc_lo ({0})
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
        w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
        let br = w.len();
        w.push(0); // s_cbranch_scc0 -> end
        // Inside guarded block, EXEC = {2, 3} is known non-empty.
        // Widen to {0, 2, 3} so readfirstlane picks lane 0 (RODATA[0]).
        if use_saveexec {
            w.push(sop1(0x3D, 17, 14)); // s_or_saveexec_b32 s17, s14
        } else {
            w.push(sop2(0x10, 126, 126, 14)); // s_or_b32 exec_lo, exec_lo, s14
        }
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[0]
        let end = w.len();
        w[br] = s_cbranch_scc0((end - br - 1) as i16);
        w.push(sop1(0x03, 126, 16)); // restore exec
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        w
    };

    for (label, use_saveexec) in [
        ("pc_rel_widen_or_saveexec_w32", true),
        ("pc_rel_widen_or_b32_w32", false),
    ] {
        let words = build_widen(use_saveexec);
        let mem = run_compute_wave(label, &words, &[OUT as u32, (OUT >> 32) as u32], 4);
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], RODATA[0], "{label} lane {lane}");
        }
    }

    // Wave64 split-half s_or_b32-to-EXEC monotonic widening:
    // Case 1 widens only exec_lo (preserving exec_hi);
    // Case 2 chains exec_lo widening with exec_hi widening (preserving exec_lo).
    for (label, widen_hi) in [
        ("pc_rel_widen_or_b32_lo_w64", false),
        ("pc_rel_widen_or_b32_lo_hi_w64", true),
    ] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
        // Capture lane-0 mask before narrowing so lane 0 is active during the compare.
        w.push(0x7D84_0080); // v_cmp_eq_u32 vcc, 0, v0 -> {0}
        w.push(sop1(0x04, 14, 106)); // s[14:15] = vcc ({0}, 0)
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
        w.push(sop1(0x24, 16, 106)); // s_and_saveexec_b64 s[16:17], vcc
        let br = w.len();
        w.push(0); // s_cbranch_scc0 -> end
        // Inside guarded block, EXEC = ({2, 3}, 0) is known non-empty.
        w.push(sop2(0x10, 126, 126, 14)); // s_or_b32 exec_lo, exec_lo, s14 -> ({0, 2, 3}, 0)
        if widen_hi {
            w.push(sop2(0x10, 127, 127, 15)); // s_or_b32 exec_hi, exec_hi, s15 -> ({0, 2, 3}, 0)
        }
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[0]
        let end = w.len();
        w[br] = s_cbranch_scc0((end - br - 1) as i16);
        w.push(sop1(0x04, 126, 16)); // restore exec
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let (_, mem) =
            run_compute_wave_cfg(label, &w, &[OUT as u32, (OUT >> 32) as u32], 4, true);
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], RODATA[0], "{label} lane {lane}");
        }
    }

    // Refusal (a): unrelated s_cmp_* clobbering SCC between s_and_saveexec and s_cbranch_scc0.
    let mut scc_clobber = Vec::new();
    scc_clobber.push(s_getpc_b64(4));
    let cl_lit = scc_clobber.len() + 1;
    scc_clobber.extend([sop2(0x00, 6, 4, 255), 0]);
    scc_clobber.push(sop2(0x04, 7, 5, 0x80));
    scc_clobber.push(0x7D86_0082); // vcc = (2 <= v0)
    scc_clobber.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    scc_clobber.push(0xBF06_8002); // s_cmp_eq_i32 s2, 0 (clobbers SCC!)
    let cl_br = scc_clobber.len();
    scc_clobber.push(0);
    scc_clobber.push(vop2(0x1A, 5, 0x82, 0));
    scc_clobber.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
    scc_clobber.push(vop1(0x01, 8, 0x80));
    scc_clobber.push(vop2(0x28, 3, 7, 8));
    scc_clobber.push(vop1(0x02, 12, 256 + 2));
    scc_clobber.push(vop1(0x02, 13, 256 + 3));
    scc_clobber.extend(s_load(0, 10, 12, NULL, 0));
    let cl_end = scc_clobber.len();
    scc_clobber[cl_br] = s_cbranch_scc0((cl_end - cl_br - 1) as i16);
    scc_clobber.push(S_ENDPGM);
    let cl_rodata = scc_clobber.len() * 4;
    scc_clobber[cl_lit] = (cl_rodata - 4) as u32;
    scc_clobber.extend(RODATA);
    assert_refusal_cfg(&scc_clobber, 3, false, "pc pointer read as data");

    // Refusal (b): intervening s_and_b32 exec narrowing EXEC after s_cbranch_scc0.
    let mut narrow_after = Vec::new();
    narrow_after.push(s_getpc_b64(4));
    let na_lit = narrow_after.len() + 1;
    narrow_after.extend([sop2(0x00, 6, 4, 255), 0]);
    narrow_after.push(sop2(0x04, 7, 5, 0x80));
    narrow_after.push(0x7D86_0082); // vcc = (2 <= v0)
    narrow_after.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let na_br = narrow_after.len();
    narrow_after.push(0);
    narrow_after.push(sop2(0x0E, 126, 126, 2)); // s_and_b32 exec_lo, exec_lo, s2 (narrows!)
    narrow_after.push(vop2(0x1A, 5, 0x82, 0));
    narrow_after.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
    narrow_after.push(vop1(0x01, 8, 0x80));
    narrow_after.push(vop2(0x28, 3, 7, 8));
    narrow_after.push(vop1(0x02, 12, 256 + 2));
    narrow_after.push(vop1(0x02, 13, 256 + 3));
    narrow_after.extend(s_load(0, 10, 12, NULL, 0));
    let na_end = narrow_after.len();
    narrow_after[na_br] = s_cbranch_scc0((na_end - na_br - 1) as i16);
    narrow_after.push(S_ENDPGM);
    let na_rodata = narrow_after.len() * 4;
    narrow_after[na_lit] = (na_rodata - 4) as u32;
    narrow_after.extend(RODATA);
    assert_refusal_cfg(&narrow_after, 3, false, "pc pointer read as data");

    // Refusal (c): mask_write_unlaunched_zero failure in partial wave32 (s_xor_saveexec_b64
    //              with arbitrary push SGPR pair s[2:3] pollutes upper/unlaunched bits).
    //              End-to-end emission refuses live SCC in wave.rs ("scc after arithmetic"),
    //              and compute_nonempty_exec independently refuses to prove the SCC==1 edge.
    let mut unlaunched_dirty = Vec::new();
    unlaunched_dirty.push(s_getpc_b64(4));
    let ud_lit = unlaunched_dirty.len() + 1;
    unlaunched_dirty.extend([sop2(0x00, 6, 4, 255), 0]);
    unlaunched_dirty.push(sop2(0x04, 7, 5, 0x80));
    unlaunched_dirty.push(sop1(0x26, 16, 2)); // s_xor_saveexec_b64 s[16:17], s[2:3]
    let ud_br = unlaunched_dirty.len();
    unlaunched_dirty.push(0);
    unlaunched_dirty.push(vop2(0x1A, 5, 0x82, 0));
    unlaunched_dirty.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
    unlaunched_dirty.push(vop1(0x01, 8, 0x80));
    unlaunched_dirty.push(vop2(0x28, 3, 7, 8));
    unlaunched_dirty.push(vop1(0x02, 12, 256 + 2));
    unlaunched_dirty.push(vop1(0x02, 13, 256 + 3));
    unlaunched_dirty.extend(s_load(0, 10, 12, NULL, 0));
    let ud_end = unlaunched_dirty.len();
    unlaunched_dirty[ud_br] = s_cbranch_scc0((ud_end - ud_br - 1) as i16);
    unlaunched_dirty.push(S_ENDPGM);
    let ud_rodata = unlaunched_dirty.len() * 4;
    unlaunched_dirty[ud_lit] = (ud_rodata - 4) as u32;
    unlaunched_dirty.extend(RODATA);
    assert_refusal_cfg(&unlaunched_dirty, 4, false, "scc after arithmetic");
    {
        let prog = crate::ir::build(&code_bytes(&unlaunched_dirty), false, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([4, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let xor_exec_lo = prog.blocks[0]
            .insts
            .iter()
            .find(|i| i.name() == "s_xor_saveexec_b64")
            .and_then(|i| i.write(Reg::S(crate::ir::EXEC)))
            .expect("xor exec write");
        let all_active = std::collections::HashSet::new();
        let hi_all_active = std::collections::HashSet::new();
        assert!(
            !crate::spirv::pc_rel::block_has_nonempty_exec_for_test(
                &prog,
                false,
                true,
                &all_active,
                &hi_all_active,
                &unlaunched,
                1,
                xor_exec_lo,
                None,
            ),
            "mask_write_unlaunched_zero failure must not prove post-xor EXEC nonempty"
        );
    }

    // Refusal (d): wave64 _b32 partial write with s_cbranch_scc0 MUST fail closed.
    let mut w64_b32 = Vec::new();
    w64_b32.push(s_getpc_b64(4));
    let wb_lit = w64_b32.len() + 1;
    w64_b32.extend([sop2(0x00, 6, 4, 255), 0]);
    w64_b32.push(sop2(0x04, 7, 5, 0x80));
    w64_b32.push(0x7D86_0082); // vcc = (2 <= v0)
    w64_b32.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 in wave64 (partial write!)
    let wb_br = w64_b32.len();
    w64_b32.push(0);
    w64_b32.push(vop2(0x1A, 5, 0x82, 0));
    w64_b32.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
    w64_b32.push(vop1(0x01, 8, 0x80));
    w64_b32.push(vop2(0x28, 3, 7, 8));
    w64_b32.push(vop1(0x02, 12, 256 + 2));
    w64_b32.push(vop1(0x02, 13, 256 + 3));
    w64_b32.extend(s_load(0, 10, 12, NULL, 0));
    let wb_end = w64_b32.len();
    w64_b32[wb_br] = s_cbranch_scc0((wb_end - wb_br - 1) as i16);
    w64_b32.push(S_ENDPGM);
    let wb_rodata = w64_b32.len() * 4;
    w64_b32[wb_lit] = (wb_rodata - 4) as u32;
    w64_b32.extend(RODATA);
    assert_refusal_cfg(&w64_b32, 2, true, "wave64 saveexec b32");
    {
        let prog = crate::ir::build(&code_bytes(&w64_b32), true, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([4, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let save_inst = prog.blocks[0]
            .insts
            .iter()
            .find(|i| i.name() == "s_and_saveexec_b32")
            .expect("saveexec b32");
        let lo = save_inst.write(Reg::S(crate::ir::EXEC)).expect("exec lo");
        let hi = save_inst
            .read(Reg::S(crate::ir::EXEC + 1))
            .expect("exec hi");
        let all_active = std::collections::HashSet::new();
        let hi_all_active = std::collections::HashSet::new();
        assert!(
            !crate::spirv::pc_rel::block_has_nonempty_exec_for_test(
                &prog,
                false,
                true,
                &all_active,
                &hi_all_active,
                &unlaunched,
                1,
                lo,
                Some(hi),
            ),
            "wave64 _b32 partial write must fail closed in compute_nonempty_exec"
        );
    }
}

#[test]
fn per_inst_nonempty_exec_snapshot_readfirstlane() {
    const RODATA: [u32; 4] = [0xE100_0000, 0xE100_0001, 0xE100_0002, 0xE100_0003];

    // Positive: inside a guarded block (EXEC = {1, 2, 3}, known non-empty, not all-active),
    // narrow EXEC in-block to {2, 3} (not known non-empty), then widen back in-block via
    // s_or_saveexec_b32 with the saved non-empty mask BEFORE v_readfirstlane_b32.
    let mut ok_words = Vec::new();
    ok_words.push(s_getpc_b64(4)); // pc4 = 4
    let ok_lit = ok_words.len() + 1;
    ok_words.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
    ok_words.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
    ok_words.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
    ok_words.push(0x7D86_0081); // v_cmp_le_u32 vcc, 1, v0 -> {1, 2, 3}
    ok_words.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
    let ok_br = ok_words.len();
    ok_words.push(0xBF88_0000); // s_cbranch_execz -> exit
    // Block 1: EXEC = {1, 2, 3} proven non-empty.
    ok_words.push(sop1(0x03, 17, 126)); // s17 = exec_lo ({1, 2, 3}, aliases non-empty EXEC)
    ok_words.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
    ok_words.push(sop1(0x3C, 18, 106)); // s_and_saveexec_b32 s18, vcc_lo -> EXEC = {2, 3}
    ok_words.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4 (exec = {2, 3}, NOT proven non-empty)
    ok_words.push(sop1(0x3D, 19, 17)); // s_or_saveexec_b32 s19, s17 -> EXEC = {1, 2, 3} (widened!)
    ok_words.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4 under widened EXEC
    ok_words.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v_add_co_u32 v2, vcc, s6, v5
    ok_words.push(vop1(0x01, 8, 0x80)); // v8 = 0
    ok_words.push(vop2(0x28, 3, 7, 8)); // v_add_co_ci_u32 v3, vcc, s7, v8
    ok_words.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2 (picks lane 1!)
    ok_words.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
    ok_words.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[1]
    let ok_exit = ok_words.len();
    ok_words[ok_br] = 0xBF88_0000 | (((ok_exit - ok_br - 1) as u32) & 0xFFFF);
    ok_words.push(sop1(0x03, 126, 16)); // restore exec
    ok_words.push(vop1(0x01, 4, 10));
    ok_words.push(vop2(0x1A, 9, 0x82, 0));
    ok_words.extend(global_store(9, 4, 0));
    ok_words.push(S_ENDPGM);
    let ok_rodata = ok_words.len() * 4;
    ok_words[ok_lit] = (ok_rodata - 4) as u32;
    ok_words.extend(RODATA);

    let ok_mem = run_compute_wave(
        "pc_rel_per_inst_nonempty_widen_ok",
        &ok_words,
        &[OUT as u32, (OUT >> 32) as u32],
        4,
    );
    for lane in 0..4u64 {
        assert_eq!(ok_mem[&(OUT + 4 * lane)], RODATA[1], "lane {lane}");
    }

    // Verify per-instruction snapshot directly: pre-widening site is false, post-widening site is true.
    {
        let prog = build_with_code(&ok_words).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([4, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let b1 = &prog.blocks[1];
        let pre_ii = b1
            .insts
            .iter()
            .position(|i| i.name() == "v_lshlrev_b32")
            .expect("pre-widening v_lshlrev_b32");
        let pre_exec = b1.insts[pre_ii]
            .read(Reg::S(crate::ir::EXEC))
            .expect("pre exec");
        let rfl_ii = b1
            .insts
            .iter()
            .position(|i| i.name() == "v_readfirstlane_b32")
            .expect("post-widening v_readfirstlane_b32");
        let rfl_exec = b1.insts[rfl_ii]
            .read(Reg::S(crate::ir::EXEC))
            .expect("rfl exec");
        let all_active = std::collections::HashSet::new();
        let hi_all_active = std::collections::HashSet::new();
        assert!(
            !crate::spirv::pc_rel::inst_has_nonempty_exec_for_test(
                &prog,
                false,
                true,
                &all_active,
                &hi_all_active,
                &unlaunched,
                1,
                pre_ii,
                pre_exec,
                None,
            ),
            "pre-widening instruction must not be credited as non-empty"
        );
        assert!(
            crate::spirv::pc_rel::inst_has_nonempty_exec_for_test(
                &prog,
                false,
                true,
                &all_active,
                &hi_all_active,
                &unlaunched,
                1,
                rfl_ii,
                rfl_exec,
                None,
            ),
            "post-widening v_readfirstlane_b32 must see non-empty EXEC snapshot"
        );
    }

    // Negative: unguarded v_readfirstlane_b32 BEFORE a same-block widening MUST refuse!
    let mut bad_before_widen = Vec::new();
    bad_before_widen.push(s_getpc_b64(4));
    let bw_lit = bad_before_widen.len() + 1;
    bad_before_widen.extend([sop2(0x00, 6, 4, 255), 0]);
    bad_before_widen.push(sop2(0x04, 7, 5, 0x80));
    bad_before_widen.push(sop1(0x03, 10, 0x80));
    bad_before_widen.push(0x7D86_0081); // {1, 2, 3}
    bad_before_widen.push(sop1(0x3C, 16, 106));
    let bw_br = bad_before_widen.len();
    bad_before_widen.push(0xBF88_0000);
    bad_before_widen.push(sop1(0x03, 17, 126)); // saved non-empty EXEC
    bad_before_widen.push(0x7D86_0082); // {2, 3}
    bad_before_widen.push(sop1(0x3C, 18, 106)); // narrow without guard!
    bad_before_widen.push(vop2(0x1A, 5, 0x82, 0));
    bad_before_widen.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
    bad_before_widen.push(vop1(0x01, 8, 0x80));
    bad_before_widen.push(vop2(0x28, 3, 7, 8));
    bad_before_widen.push(vop1(0x02, 12, 256 + 2)); // BEFORE widening -> MUST refuse!
    bad_before_widen.push(vop1(0x02, 13, 256 + 3));
    bad_before_widen.push(sop1(0x3D, 19, 17)); // widening occurs AFTER the read!
    bad_before_widen.extend(s_load(0, 10, 12, NULL, 0));
    let bw_exit = bad_before_widen.len();
    bad_before_widen[bw_br] = 0xBF88_0000 | (((bw_exit - bw_br - 1) as u32) & 0xFFFF);
    bad_before_widen.push(sop1(0x03, 126, 16));
    bad_before_widen.push(vop1(0x01, 4, 10));
    bad_before_widen.push(vop2(0x1A, 9, 0x82, 0));
    bad_before_widen.extend(global_store(9, 4, 0));
    bad_before_widen.push(S_ENDPGM);
    let bw_rodata = bad_before_widen.len() * 4;
    bad_before_widen[bw_lit] = (bw_rodata - 4) as u32;
    bad_before_widen.extend(RODATA);
    assert_refusal_cfg(&bad_before_widen, 2, false, "pc pointer read as data");
}

#[test]
fn cndmask_all_active_compat_exec_and_refusals() {
    const RODATA: [u32; 4] = [0xE200_0000, 0xE200_0001, 0xE200_0002, 0xE200_0003];

    // Positive A (wave32 & wave64): both PC pairs written under the same narrowed EXEC E1,
    // EXEC restored to all-active, v_cndmask_b32 selects between them under all-active EXEC,
    // recording E1 (not all-active) as destination EXEC, then consumed under E1.
    for wave64 in [false, true] {
        let save_op = if wave64 { 0x24 } else { 0x3C };
        let mov_op = if wave64 { 0x04 } else { 0x03 };
        let mut w = Vec::new();
        w.extend([0x7E0C_02FF, 0xCAFE_1111]); // 0..1: v6 = sentinel
        w.push(s_getpc_b64(4)); // 2: pc4 = 12
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(vop2(0x1B, 1, 0x81, 0)); // v1 = tid & 1
        w.push(0x7D84_0281); // vcc = {1, 3}
        w.push(sop1(save_op, 16, 106)); // E1 = {1, 3}, saved all-active in s16/s[16:17]
        w.push(sop1(mov_op, 18, 126)); // s18/s[18:19] = E1
        w.push(vop1(0x01, 2, 6)); // v2 = &RODATA[0] (vgpr_exec = E1)
        w.push(vop1(0x01, 3, 7)); // v3 = hi (vgpr_exec = E1)
        w.push(vop2(0x25, 4, 0x88, 2)); // v4 = &RODATA[2] (vgpr_exec = E1)
        w.push(vop1(0x01, 5, 256 + 3)); // v5 = hi (vgpr_exec = E1)
        w.push(sop1(mov_op, 126, 16)); // restore ALL-ACTIVE EXEC!
        w.push(vop2(0x1B, 8, 0x82, 0)); // v8 = tid & 2
        w.push(0x7D84_1082); // vcc = {2, 3} (lane 3 -> true, lane 1 -> false)
        w.push(vop2(0x01, 10, 256 + 2, 4)); // v_cndmask_b32 v10, v2, v4, vcc (under all-active!)
        w.push(vop2(0x01, 11, 256 + 3, 5)); // v_cndmask_b32 v11, v3, v5, vcc (under all-active!)
        w.push(sop1(mov_op, 126, 18)); // re-enter E1!
        w.extend(global_load(0x0C, 6, 10, NULL, 0)); // global_load_dword v6, v[10:11], off
        w.push(sop1(mov_op, 126, 16)); // restore all-active
        w.push(vop2(0x1A, 9, 0x82, 0)); // v9 = tid * 4
        w.extend(global_store(9, 6, 0));
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 12) as u32;
        w.extend(RODATA);

        let name = if wave64 {
            "pc_rel_cndmask_all_active_w64"
        } else {
            "pc_rel_cndmask_all_active_w32"
        };
        let (_, mem) = run_compute_wave_cfg(name, &w, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_eq!(mem[&OUT], 0xCAFE_1111, "{name} lane 0");
        assert_eq!(mem[&(OUT + 4)], RODATA[0], "{name} lane 1");
        assert_eq!(mem[&(OUT + 8)], 0xCAFE_1111, "{name} lane 2");
        assert_eq!(mem[&(OUT + 12)], RODATA[2], "{name} lane 3");
    }

    // Positive B: one all-active PC operand + one narrowed-EXEC PC operand selected under
    // all-active EXEC, consumed under the narrowed EXEC.
    {
        let mut w = Vec::new();
        w.extend([0x7E0C_02FF, 0xCAFE_2222]); // 0..1: v6 = sentinel
        w.push(s_getpc_b64(4)); // 2: pc4 = 12
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(vop1(0x01, 2, 6)); // v2 = &RODATA[0] (ALL-ACTIVE)
        w.push(vop1(0x01, 3, 7)); // v3 = hi (ALL-ACTIVE)
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281); // vcc = {1, 3}
        w.push(sop1(0x3C, 16, 106)); // E1 = {1, 3}
        w.push(sop1(0x03, 18, 126)); // s18 = E1
        w.push(vop2(0x25, 4, 0x8C, 2)); // v4 = &RODATA[3] (vgpr_exec = E1)
        w.push(vop1(0x01, 5, 256 + 3)); // v5 = hi (vgpr_exec = E1)
        w.push(sop1(0x03, 126, 16)); // restore ALL-ACTIVE
        w.push(vop2(0x1B, 8, 0x82, 0));
        w.push(0x7D84_1082); // vcc = {2, 3}
        w.push(vop2(0x01, 10, 256 + 2, 4)); // v10 = mix(all-active, E1) -> records E1!
        w.push(vop2(0x01, 11, 256 + 3, 5)); // v11 = mix(all-active, E1) -> records E1!
        w.push(sop1(0x03, 126, 18)); // re-enter E1
        w.extend(global_load(0x0C, 6, 10, NULL, 0));
        w.push(sop1(0x03, 126, 16));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 6, 0));
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 12) as u32;
        w.extend(RODATA);

        let mem = run_compute_wave(
            "pc_rel_cndmask_mixed_all_active_and_narrowed",
            &w,
            &[OUT as u32, (OUT >> 32) as u32],
            4,
        );
        assert_eq!(mem[&OUT], 0xCAFE_2222);
        assert_eq!(mem[&(OUT + 4)], RODATA[0]);
        assert_eq!(mem[&(OUT + 8)], 0xCAFE_2222);
        assert_eq!(mem[&(OUT + 12)], RODATA[3]);
    }

    // Negative A: consuming all-active v_cndmask_b32 output (whose sources were narrowed E1)
    // under ALL-ACTIVE EXEC MUST refuse ("rodata base not constant") — proves destination
    // recorded E1, not all-active!
    {
        let mut w = Vec::new();
        w.push(vop1(0x01, 2, 0x80)); // init v2..v5 so old_dst is defined
        w.push(vop1(0x01, 3, 0x80));
        w.push(vop1(0x01, 4, 0x80));
        w.push(vop1(0x01, 5, 0x80));
        w.push(s_getpc_b64(4)); // pc4 = 20
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281); // {1, 3}
        w.push(sop1(0x3C, 16, 106)); // E1
        w.push(vop1(0x01, 2, 6));
        w.push(vop1(0x01, 3, 7));
        w.push(vop2(0x25, 4, 0x88, 2));
        w.push(vop1(0x01, 5, 256 + 3));
        w.push(sop1(0x03, 126, 16)); // restore ALL-ACTIVE
        w.push(vop2(0x1B, 8, 0x82, 0));
        w.push(0x7D84_1082);
        w.push(vop2(0x01, 10, 256 + 2, 4));
        w.push(vop2(0x01, 11, 256 + 3, 5));
        // Still under ALL-ACTIVE EXEC (does NOT re-enter E1!) -> MUST refuse!
        w.extend(global_load(0x0C, 6, 10, NULL, 0));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 6, 0));
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 20) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 2, false, "rodata base not constant");
    }

    // Negative B: incompatible narrowed EXECs (E1 = {1, 3} vs E2 = {0, 2}) selected under
    // all-active EXEC MUST refuse ("pc pointer read as data")!
    {
        let mut w = Vec::new();
        w.push(vop1(0x01, 2, 0x80));
        w.push(vop1(0x01, 3, 0x80));
        w.push(vop1(0x01, 4, 0x80));
        w.push(vop1(0x01, 5, 0x80));
        w.push(s_getpc_b64(4)); // pc4 = 20
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281); // {1, 3}
        w.push(sop1(0x3C, 16, 106)); // E1 = {1, 3}
        w.push(vop1(0x01, 2, 6));
        w.push(vop1(0x01, 3, 7));
        w.push(sop2(0x12, 126, 126, 16)); // s_xor_b32 exec_lo, exec_lo, s16 -> E2 = {0, 2}!
        w.push(vop1(0x01, 4, 6));
        w.push(vop1(0x01, 5, 7));
        w.push(sop1(0x03, 126, 16)); // restore ALL-ACTIVE
        w.push(vop2(0x01, 10, 256 + 2, 4)); // incompatible E1 vs E2 -> MUST refuse!
        w.push(vop2(0x01, 11, 256 + 3, 5));
        w.extend(global_load(0x0C, 6, 10, NULL, 0));
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 20) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 2, false, "pc pointer read as data");
    }

    // Negative C: PC + non-PC mixing in v_cndmask_b32 under all-active EXEC MUST refuse!
    {
        let mut w = Vec::new();
        w.push(vop1(0x01, 2, 0x80));
        w.push(vop1(0x01, 3, 0x80));
        w.push(s_getpc_b64(4)); // pc4 = 12
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(vop1(0x01, 4, 0x85)); // non-PC!
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281);
        w.push(sop1(0x3C, 16, 106)); // E1
        w.push(vop1(0x01, 2, 6));
        w.push(vop1(0x01, 3, 7));
        w.push(sop1(0x03, 126, 16)); // restore ALL-ACTIVE
        w.push(vop2(0x01, 10, 256 + 2, 4)); // PC + non-PC -> MUST refuse!
        w.push(vop1(0x01, 11, 7));
        w.extend(global_load(0x0C, 6, 10, NULL, 0));
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 12) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 2, false, "pc pointer read as data");
    }

    // Negative D: v_cndmask_b32 selecting between two PC pointers from DIFFERENT .rodata islands
    // MUST refuse ("pc pointer read as data")!
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // 0: pc4 = 4
        let br_over_isl1 = w.len();
        w.push(0); // 1: s_branch -> after island 1
        let isl1_off = w.len() * 4;
        w.extend([0xAAAA_0000, 0xAAAA_0001]); // Island 1
        let resume = w.len();
        w[br_over_isl1] = s_branch((resume - br_over_isl1 - 1) as i16);
        let lit1 = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 -> Island 1
        w.push(sop2(0x04, 7, 5, 0x80));
        let lit2 = w.len() + 1;
        w.extend([sop2(0x00, 8, 4, 255), 0]); // s8 -> Island 2
        w.push(sop2(0x04, 9, 5, 0x80));
        w.push(vop1(0x01, 2, 6));
        w.push(vop1(0x01, 3, 7));
        w.push(vop1(0x01, 4, 8));
        w.push(vop1(0x01, 5, 9));
        w.push(vop1(0x01, 0, 0x81)); // v0 = 1 (defined when uses_exec == false)
        w.push(0x7D84_0081); // vcc
        w.push(vop2(0x01, 10, 256 + 2, 4)); // Island 1 vs Island 2 -> MUST refuse!
        w.push(vop2(0x01, 11, 256 + 3, 5));
        w.extend(global_load(0x0C, 12, 10, NULL, 0));
        w.push(S_ENDPGM);
        let isl2_off = w.len() * 4;
        w[lit1] = (isl1_off - 4) as u32;
        w[lit2] = (isl2_off - 4) as u32;
        w.extend([0xBBBB_0000, 0xBBBB_0001]); // Island 2
        assert_refusal_cfg(&w, 2, false, "pc pointer read as data");
    }
}

#[test]
fn dead_old_dst_mubuf_based_global_and_loop_body_reuse() {
    const RODATA: [u32; 4] = [0xE300_0000, 0xE300_0001, 0xE300_0002, 0xE300_0003];

    // Positive A (wave32 & wave64): planned PC-relative MUBUF (buffer_load_dword) and
    // based global_load_dword (saddr != NULL) overwriting dead PC VGPRs under narrowed EXEC.
    for wave64 in [false, true] {
        let save_op = if wave64 { 0x24 } else { 0x3C };
        let mov_op = if wave64 { 0x04 } else { 0x03 };
        let mut w = Vec::new();
        w.extend([0x7E04_02FF, 0xCAFE_1111]); // 0..1: v2 = sentinel
        w.extend([0x7E06_02FF, 0xCAFE_2222]); // 2..3: v3 = sentinel
        w.extend([0x7E10_02FF, 0xCAFE_3333]); // 4..5: v8 = sentinel
        w.push(s_getpc_b64(4)); // 6: pc4 = 28
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        // Build V# in s[8:11] pointing to RODATA (16 bytes, format/flags in s11)
        w.push(sop1(0x03, 8, 6)); // s8 = lo
        w.push(sop1(0x03, 9, 7)); // s9 = hi
        w.push(sop1(0x03, 10, 0x90)); // s10 = 16 bytes
        w.extend([sop1(0x03, 11, 255), 0x0002_0000]); // s11 = V# word3
        w.push(vop1(0x01, 4, 0x84)); // v4 = byte offset 4 (RODATA[1])
        w.push(vop1(0x01, 5, 0x88)); // v5 = byte offset 8 (RODATA[2])
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281); // vcc = {1, 3}
        w.push(sop1(save_op, 16, 106)); // W = {1, 3}
        w.push(vop1(0x01, 2, 6)); // v2 = PC lo (under W, old = 0xCAFE_1111)
        w.push(vop1(0x01, 3, 7)); // v3 = PC hi (under W, old = 0xCAFE_2222)
        w.extend(global_load(0x0C, 8, 2, NULL, 0)); // v8 = RODATA[0] (consumes v[2:3])
        // Overwrite dead PC v2 via planned PC-relative MUBUF buffer_load_dword:
        w.extend(buf_load(0x00C, 2, 4, 8, 0, true, false)); // v2 = RODATA[1]
        // Overwrite dead PC v3 via planned PC-relative saddr!=NULL global_load_dword:
        w.extend(global_load(0x0C, 3, 5, 6, 0)); // v3 = RODATA[2]
        w.push(sop1(mov_op, 126, 16)); // restore EXEC
        w.push(vop2(0x1A, 9, 0x84, 0)); // v9 = tid * 16
        w.extend(global_store(9, 2, 0));
        w.extend([0xDC70_8004, (3 << 8) | 9]);
        w.extend([0xDC70_8008, (8 << 8) | 9]);
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 28) as u32;
        w.extend(RODATA);

        let name = if wave64 {
            "pc_rel_dead_old_dst_mubuf_based_global_w64"
        } else {
            "pc_rel_dead_old_dst_mubuf_based_global_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &w, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&module.words, 28);
        for lane in 0..4usize {
            let base = OUT + 16 * lane as u64;
            let (e2, e3, e8) = if lane == 1 || lane == 3 {
                (RODATA[1], RODATA[2], RODATA[0])
            } else {
                (0xCAFE_1111, 0xCAFE_2222, 0xCAFE_3333)
            };
            assert_eq!(mem[&base], e2, "{name} lane {lane} v2");
            assert_eq!(mem[&(base + 4)], e3, "{name} lane {lane} v3");
            assert_eq!(mem[&(base + 8)], e8, "{name} lane {lane} v8");
        }
    }

    // Positive B: loop-body inst-defined PC origin overwritten under narrowed EXEC by
    // in-place global_load_dword and buffer_load_dword, where v2/v3 held PC values before
    // the loop (making loop-header phis mixed_phis) and the overwritten values are dead
    // outside the write EXEC.
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // 0: pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 8, 6)); // V# in s[8:11]
        w.push(sop1(0x03, 9, 7));
        w.push(sop1(0x03, 10, 0x90)); // 16 bytes
        w.extend([sop1(0x03, 11, 255), 0x0002_0000]);
        w.push(sop1(0x03, 12, 0x80)); // s12 = 0 loop counter
        w.push(vop1(0x01, 4, 0x84)); // v4 = 4 (RODATA[1])
        w.push(vop1(0x01, 10, 0x80)); // v10 = 0 accumulator
        // Pre-loop PC use leaving v2/v3 holding PcLo/PcHi entering loop header:
        w.push(vop1(0x01, 2, 6));
        w.push(vop1(0x01, 3, 7));
        w.extend(global_load(0x0C, 9, 2, NULL, 0)); // v9 = RODATA[0]
        let loop_hdr = w.len();
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281); // vcc = {1, 3}
        w.push(sop1(0x3C, 16, 106)); // W = {1, 3} (defined in loop body)
        w.push(vop1(0x01, 2, 6)); // loop-body inst-defined PC lo (old = v2_phi)
        w.push(vop1(0x01, 3, 7)); // loop-body inst-defined PC hi (old = v3_phi)
        w.extend(global_load(0x0C, 2, 2, NULL, 0)); // overwrites v2 in-place -> RODATA[0]
        w.push(vop2(0x25, 10, 256 + 10, 2)); // v10 += v2 (under W)
        w.extend(buf_load(0x00C, 3, 4, 8, 0, true, false)); // overwrites v3 -> RODATA[1]
        w.push(vop2(0x25, 10, 256 + 10, 3)); // v10 += v3 (under W)
        w.push(sop1(0x03, 126, 16)); // restore EXEC
        w.push(sop2(0x00, 12, 12, 0x81)); // s12 += 1
        w.push(0xBF0A_820C); // s_cmp_lt_u32 s12, 2
        let back = w.len();
        w.push(s_cbranch_scc1(
            (loop_hdr as isize - back as isize - 1) as i16,
        ));
        w.push(vop2(0x1A, 11, 0x83, 0)); // v11 = tid * 8
        w.extend(global_store(11, 10, 0));
        w.extend([0xDC70_8004, (9 << 8) | 11]);
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 4) as u32;
        w.extend(RODATA);

        let (module, mem) = run_compute_wave_cfg(
            "pc_rel_dead_old_dst_loop_body_inst_origin",
            &w,
            &[OUT as u32, (OUT >> 32) as u32],
            4,
            false,
        );
        assert_no_pc_const_in_select_old_dst(&module.words, 4);
        let expected_acc = RODATA[0].wrapping_add(RODATA[1]).wrapping_mul(2);
        for lane in 0..4usize {
            let base = OUT + 8 * lane as u64;
            let exp_v10 = if lane == 1 || lane == 3 {
                expected_acc
            } else {
                0
            };
            assert_eq!(mem[&base], exp_v10, "loop lane {lane} v10");
            assert_eq!(mem[&(base + 4)], RODATA[0], "loop lane {lane} v9");
        }
    }

    // Negative A: live explicit-address reuse — v2 holds all-active PC, overwritten in-place
    // under narrowed EXEC, then read outside write EXEC -> MUST refuse!
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(vop1(0x01, 2, 6)); // all-active PC lo!
        w.push(vop1(0x01, 3, 7)); // all-active PC hi!
        w.push(vop2(0x1B, 1, 0x81, 0));
        w.push(0x7D84_0281);
        w.push(sop1(0x3C, 16, 106)); // W = {1, 3}
        w.extend(global_load(0x0C, 2, 2, NULL, 0)); // overwrites v2 only on {1, 3}
        w.push(sop1(0x03, 126, 16)); // restore ALL-ACTIVE
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 2, 0)); // reads v2 on {0, 2} where it's still PC!
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit] = (rodata_off - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 2, false, "pc pointer read as data");
    }

    // Negative B: explicit PC offset read in MUBUF / based global_load MUST refuse!
    {
        let mut mubuf_bad_addr = Vec::new();
        mubuf_bad_addr.push(s_getpc_b64(4));
        let lit = mubuf_bad_addr.len() + 1;
        mubuf_bad_addr.extend([sop2(0x00, 6, 4, 255), 0]);
        mubuf_bad_addr.push(sop2(0x04, 7, 5, 0x80));
        mubuf_bad_addr.push(sop1(0x03, 8, 6));
        mubuf_bad_addr.push(sop1(0x03, 9, 7));
        mubuf_bad_addr.push(sop1(0x03, 10, 0x90));
        mubuf_bad_addr.extend([sop1(0x03, 11, 255), 0x0002_0000]);
        mubuf_bad_addr.push(vop1(0x01, 2, 6)); // v2 = PC lo
        mubuf_bad_addr.extend(buf_load(0x00C, 2, 2, 8, 0, true, false)); // v2 as offset!
        mubuf_bad_addr.push(S_ENDPGM);
        let rodata_off = mubuf_bad_addr.len() * 4;
        mubuf_bad_addr[lit] = (rodata_off - 4) as u32;
        mubuf_bad_addr.extend(RODATA);
        assert_refusal(&mubuf_bad_addr, 2, "pc pointer arithmetic");

        let mut global_bad_addr = Vec::new();
        global_bad_addr.push(s_getpc_b64(4));
        let glit = global_bad_addr.len() + 1;
        global_bad_addr.extend([sop2(0x00, 6, 4, 255), 0]);
        global_bad_addr.push(sop2(0x04, 7, 5, 0x80));
        global_bad_addr.push(vop1(0x01, 2, 6)); // v2 = PC lo
        global_bad_addr.extend(global_load(0x0C, 2, 2, 6, 0)); // saddr!=NULL, v2 as offset!
        global_bad_addr.push(S_ENDPGM);
        let grodata_off = global_bad_addr.len() * 4;
        global_bad_addr[glit] = (grodata_off - 4) as u32;
        global_bad_addr.extend(RODATA);
        assert_refusal(&global_bad_addr, 2, "pc pointer arithmetic");
    }

    // Negative C: loop-header-phi origin live outside write EXEC (both direct phi origin and
    // loop-body inst whose old_v traces to loop-header phi) MUST strictly refuse!
    {
        let mut phi_origin = Vec::new();
        phi_origin.push(s_getpc_b64(4));
        let lit = phi_origin.len() + 1;
        phi_origin.extend([sop2(0x00, 6, 4, 255), 0]);
        phi_origin.push(sop2(0x04, 7, 5, 0x80));
        phi_origin.push(sop1(0x03, 8, 6));
        phi_origin.push(sop1(0x03, 9, 7));
        phi_origin.push(sop1(0x03, 10, 0x90));
        phi_origin.extend([sop1(0x03, 11, 255), 0x0002_0000]);
        phi_origin.push(sop1(0x03, 12, 0x80));
        phi_origin.push(vop1(0x01, 4, 0x84));
        phi_origin.push(vop1(0x01, 2, 6)); // PC lo entering loop header!
        let hdr = phi_origin.len();
        phi_origin.push(vop2(0x1B, 1, 0x81, 0));
        phi_origin.push(0x7D84_0281);
        phi_origin.push(sop1(0x3C, 16, 106)); // W = {1, 3}
        // Directly overwrites loop-header phi v2_phi under W:
        phi_origin.extend(buf_load(0x00C, 2, 4, 8, 0, true, false));
        phi_origin.push(sop1(0x03, 126, 16));
        phi_origin.push(sop2(0x00, 12, 12, 0x81));
        phi_origin.push(0xBF0A_820C);
        let back = phi_origin.len();
        phi_origin.push(s_cbranch_scc1((hdr as isize - back as isize - 1) as i16));
        // Read v2 OUTSIDE W -> inactive lanes still hold PC!
        phi_origin.push(vop2(0x1A, 9, 0x82, 0));
        phi_origin.extend(global_store(9, 2, 0));
        phi_origin.push(S_ENDPGM);
        let rodata_off = phi_origin.len() * 4;
        phi_origin[lit] = (rodata_off - 4) as u32;
        phi_origin.extend(RODATA);
        assert_refusal_cfg(&phi_origin, 2, false, "pc pointer read as data");
    }
    {
        let mut loop_body_live_outside = Vec::new();
        loop_body_live_outside.push(s_getpc_b64(4));
        let lit = loop_body_live_outside.len() + 1;
        loop_body_live_outside.extend([sop2(0x00, 6, 4, 255), 0]);
        loop_body_live_outside.push(sop2(0x04, 7, 5, 0x80));
        loop_body_live_outside.push(sop1(0x03, 12, 0x80));
        loop_body_live_outside.push(vop1(0x01, 2, 6));
        loop_body_live_outside.push(vop1(0x01, 3, 7));
        let hdr = loop_body_live_outside.len();
        loop_body_live_outside.push(vop2(0x1B, 1, 0x81, 0));
        loop_body_live_outside.push(0x7D84_0281);
        loop_body_live_outside.push(sop1(0x3C, 16, 106)); // W = {1, 3}
        loop_body_live_outside.push(vop1(0x01, 2, 6));
        loop_body_live_outside.push(vop1(0x01, 3, 7));
        loop_body_live_outside.extend(global_load(0x0C, 2, 2, NULL, 0));
        loop_body_live_outside.push(sop1(0x03, 126, 16));
        loop_body_live_outside.push(sop2(0x00, 12, 12, 0x81));
        loop_body_live_outside.push(0xBF0A_820C);
        let back = loop_body_live_outside.len();
        loop_body_live_outside.push(s_cbranch_scc1((hdr as isize - back as isize - 1) as i16));
        // Read v2 OUTSIDE W after loop -> MUST refuse!
        loop_body_live_outside.push(vop2(0x1A, 9, 0x82, 0));
        loop_body_live_outside.extend(global_store(9, 2, 0));
        loop_body_live_outside.push(S_ENDPGM);
        let rodata_off = loop_body_live_outside.len() * 4;
        loop_body_live_outside[lit] = (rodata_off - 4) as u32;
        loop_body_live_outside.extend(RODATA);
        assert_refusal_cfg(&loop_body_live_outside, 2, false, "pc pointer read as data");
    }
}

#[test]
fn zero_pchi_s_mov_b32_exec_bool_and_refusals() {
    // Positive A: s_mov_b32 exec_lo, s5 (where s5 is PcHi { exact_hi: Some(0), vsharp_flags: false })
    // in wave32 and wave64 (exec_lo + exec_hi).
    for wave64 in [false, true] {
        let mov_op = if wave64 { 0x04 } else { 0x03 };
        let mut w = Vec::new();
        w.extend([0x7E02_02FF, 0xCAFE_5555]); // v1 = sentinel
        w.push(s_getpc_b64(4)); // s5 = PcHi(0)
        w.push(sop1(mov_op, 16, 126)); // save exec
        w.push(sop1(0x03, 126, 5)); // s_mov_b32 exec_lo, s5 -> false!
        if wave64 {
            w.push(sop1(0x03, 127, 5)); // s_mov_b32 exec_hi, s5 -> false!
        }
        w.extend([0x7E02_02FF, 0xDEAD_BEEF]); // must NOT overwrite v1 under EXEC = 0
        w.push(sop1(mov_op, 126, 16)); // restore exec
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 1, 0));
        w.push(S_ENDPGM);

        let name = if wave64 {
            "pc_rel_zero_pchi_mov_exec_w64"
        } else {
            "pc_rel_zero_pchi_mov_exec_w32"
        };
        let (_, mem) = run_compute_wave_cfg(name, &w, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], 0xCAFE_5555, "{name} lane {lane}");
        }
    }

    // Positive B: chaining zero-PcHi through vcc_lo and ordinary SGPR into exec_lo,
    // verifying false_id materialization without copying a U32 slot or extracting lane bits.
    for (label, mid_reg) in [
        ("pc_rel_zero_pchi_via_vcc_to_exec", 106u32),
        ("pc_rel_zero_pchi_via_sgpr_to_exec", 10u32),
    ] {
        let mut w = Vec::new();
        w.extend([0x7E02_02FF, 0xCAFE_6666]); // v1 = sentinel
        w.push(s_getpc_b64(4)); // s5 = PcHi { exact_hi: Some(0), vsharp_flags: false }
        w.push(sop1(0x03, mid_reg, 5)); // s_mov_b32 vcc_lo/s10, s5
        w.push(sop1(0x03, 16, 126)); // save exec_lo
        w.push(sop1(0x03, 126, mid_reg)); // s_mov_b32 exec_lo, vcc_lo/s10 -> false_id!
        w.extend([0x7E02_02FF, 0xDEAD_BEEF]); // skipped under EXEC = 0
        w.push(sop1(0x03, 126, 16)); // restore exec_lo
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 1, 0));
        w.push(S_ENDPGM);

        let (module, mem) =
            run_compute_wave_cfg(label, &w, &[OUT as u32, (OUT >> 32) as u32], 4, false);
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], 0xCAFE_6666, "{label} lane {lane}");
        }
        // Confirm s_mov_b32 exec_lo materialized false_id directly (no int_pair_bit shift).
        let has_shift_right = instructions(&module.words)
            .into_iter()
            .any(|(op, _)| op == OP_SHIFT_RIGHT_LOGICAL);
        assert!(
            !has_shift_right,
            "{label}: zero PcHi move to exec_lo must materialize false_id directly"
        );
    }

    // Negative A: s_mov_b32 exec_lo, s4 (PcLo!) MUST refuse!
    let pclo_exec = [
        s_getpc_b64(4),
        sop1(0x03, 126, 4), // s_mov_b32 exec_lo, s4 (PcLo!)
        S_ENDPGM,
    ];
    assert_refusal(&pclo_exec, 2, "pc pointer read as data");

    // Negative B: s_mov_b32 exec_lo, s5 where s5 is non-zero PcHi { exact_hi: Some(1) } MUST refuse!
    let nonzero_pchi_exec = [
        s_getpc_b64(4),
        sop2(0x00, 4, 4, 0x80), // s_add_u32 s4, s4, 0 (scc = 0)
        sop2(0x04, 5, 5, 0x81), // s_addc_u32 s5, s5, 1 -> PcHi { exact_hi: Some(1), vsharp_flags: false }
        sop1(0x03, 126, 5),     // non-zero PcHi -> MUST refuse!
        S_ENDPGM,
    ];
    assert_refusal(&nonzero_pchi_exec, 2, "pc pointer read as data");

    // Negative C: s_mov_b32 exec_lo, s5 where s5 has vsharp_flags: true MUST refuse!
    let flagged_pchi_exec = [
        s_getpc_b64(4),
        sop2(0x10, 5, 5, 255),
        0x0002_0000, // s_or_b32 s5, s5, 0x0002_0000 -> PcHi { exact_hi: Some(0), vsharp_flags: true }
        sop1(0x03, 126, 5), // flagged PcHi -> MUST refuse!
        S_ENDPGM,
    ];
    assert_refusal(&flagged_pchi_exec, 2, "pc pointer read as data");

    // Negative D: flagged PcHi copied via vcc_lo into exec_lo MUST refuse!
    let flagged_via_vcc = [
        s_getpc_b64(4),
        sop2(0x10, 5, 5, 255),
        0x0002_0000,          // vsharp_flags: true
        sop1(0x03, 106, 5),   // vcc_lo = flagged PcHi
        sop1(0x03, 126, 106), // s_mov_b32 exec_lo, vcc_lo -> MUST refuse!
        S_ENDPGM,
    ];
    assert_refusal(&flagged_via_vcc, 2, "pc pointer read as data");

    // Negative E: s_mov_b32 m0, s5 (non-exec/vcc/Bool destination) MUST refuse!
    let zero_pchi_m0 = [
        s_getpc_b64(4),
        sop1(0x03, 124, 5), // s_mov_b32 m0, s5 -> MUST refuse!
        S_ENDPGM,
    ];
    assert_refusal(&zero_pchi_m0, 2, "pc pointer read as data");
}

#[test]
fn cmp_u32_and_vcc_branch_nonzero_exec_readfirstlane() {
    const RODATA: [u32; 4] = [0xF200_0000, 0xF200_0001, 0xF200_0002, 0xF200_0003];
    const fn s_cbranch_scc0(simm16: i16) -> u32 {
        0xBF84_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_vccz(simm16: i16) -> u32 {
        0xBF86_0000 | (simm16 as u16 as u32)
    }
    const fn s_cbranch_vccnz(simm16: i16) -> u32 {
        0xBF87_0000 | (simm16 as u16 as u32)
    }
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }

    // Positive A/B: wave32 s_cmp_eq_u32 / s_cmp_lg_u32 against zero on saved SGPR
    // restored via s_mov_b32 exec_lo, s17 (and direct s_cmp_{eq,lg}_u32 exec_lo, 0).
    // Check exec_known_nonzero directly (since emit_stage rejects raw Ty::Bool reads in
    // s_cmp_*_u32 with "raw mask read"), and also run an end-to-end full-wave32 Ty::U32
    // mask compare + s_mov_b32 exec_lo, s2 through eval_spirv_wave and spirv-val.
    for (use_lg, direct_exec) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
        w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
        let cmp_reg = if direct_exec {
            126
        } else {
            w.push(sop1(0x03, 17, 126)); // s17 = exec_lo
            17
        };
        w.push(sopc(if use_lg { 0x07 } else { 0x06 }, cmp_reg, 0x80)); // s_cmp_{lg,eq}_u32 reg, 0
        let br = w.len();
        w.push(0);
        let skip = if use_lg {
            let s = w.len();
            w.push(0);
            Some(s)
        } else {
            None
        };
        let body = w.len();
        if !direct_exec {
            w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        }
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[2]
        let end = w.len();
        if let Some(s) = skip {
            w[br] = s_cbranch_scc1((body - br - 1) as i16);
            w[s] = s_branch((end - s - 1) as i16);
        } else {
            // s_cmp_eq_u32 reg, 0: SCC == 1 iff reg == 0, so skip body on scc1.
            w[br] = s_cbranch_scc1((end - br - 1) as i16);
        }
        w.push(sop1(0x03, 126, 16)); // restore exec
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let prog = crate::ir::build(&code_bytes(&w), false, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let types = std::collections::HashMap::new();
        let mask_high = std::collections::HashSet::new();
        let wqm = crate::spirv::wqm::analyze_wqm_with(
            &prog,
            crate::spirv::Stage::Compute,
            false,
            Some([4, 1, 1]),
            &mask_high,
            &types,
        )
        .expect("wqm");
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([4, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let exec_nz = crate::spirv::exec::exec_known_nonzero(
            &prog,
            &wqm,
            false,
            &unlaunched,
            crate::spirv::Stage::Compute,
        );
        let (rbi, rii) = prog
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, b)| {
                b.insts
                    .iter()
                    .enumerate()
                    .find(|(_, i)| i.name() == "v_readfirstlane_b32")
                    .map(|(ii, _)| (bi, ii))
            })
            .expect("rfl site");
        assert!(
            exec_nz.is_nonzero_at(rbi, rii),
            "wave32 s_cmp_{}_u32 (direct_exec={direct_exec}) must prove EXEC nonzero",
            if use_lg { "lg" } else { "eq" }
        );
    }

    // End-to-end full-wave32 s_cmp_{eq,lg}_u32 on Ty::U32 push mask s2 -> s_mov_b32 exec_lo, s2
    // -> v_readfirstlane_b32 -> s_load_dword.
    for (label, use_lg) in [
        ("pc_rel_w32_cmp_eq_u32_push_mask_rfl", false),
        ("pc_rel_w32_cmp_lg_u32_push_mask_rfl", true),
    ] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
        w.push(sopc(if use_lg { 0x07 } else { 0x06 }, 2, 0x80)); // s_cmp_{lg,eq}_u32 s2, 0
        let br = w.len();
        w.push(0);
        let skip = if use_lg {
            let s = w.len();
            w.push(0);
            Some(s)
        } else {
            None
        };
        let body = w.len();
        w.push(sop1(0x03, 16, 126)); // save exec_lo
        w.push(sop1(0x03, 126, 2)); // s_mov_b32 exec_lo, s2 (proven nonzero!)
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[2]
        w.push(sop1(0x03, 126, 16)); // restore exec_lo
        let end = w.len();
        if let Some(s) = skip {
            w[br] = s_cbranch_scc1((body - br - 1) as i16);
            w[s] = s_branch((end - s - 1) as i16);
        } else {
            // s_cmp_eq_u32 s2, 0: SCC == 1 iff s2 == 0, so skip body on scc1.
            w[br] = s_cbranch_scc1((end - br - 1) as i16);
        }
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let prog = crate::ir::build(&code_bytes(&w), false, 1).expect("build");
        let tid = prog
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|&(_, v)| v)
            .expect("v0 tid");
        let io = crate::io::Io {
            inputs: vec![(tid, crate::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute(&prog, &io, 3, [32, 1, 1]).expect("emit");
        dump_module(label, &module.words);
        let mut mem = BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 0x0000_000C],
            4,
            &mut mem,
        );
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], RODATA[2], "{label} lane {lane}");
        }
    }

    // Positive C/D/E: wave32 & wave64 s_cbranch_vccz / s_cbranch_vccnz guarding
    // either s_and_saveexec_b32/b64 narrowing all-active EXEC or s_mov_b32/b64 exec, vcc.
    for (label, wave64, use_vccnz, use_mov) in [
        ("pc_rel_w32_vccz_saveexec_rfl", false, false, false),
        ("pc_rel_w32_vccnz_saveexec_rfl", false, true, false),
        ("pc_rel_w32_vccz_movexec_rfl", false, false, true),
        ("pc_rel_w32_vccnz_movexec_rfl", false, true, true),
        ("pc_rel_w64_vccz_saveexec_rfl", true, false, false),
        ("pc_rel_w64_vccnz_saveexec_rfl", true, true, false),
        ("pc_rel_w64_vccz_movexec_rfl", true, false, true),
        ("pc_rel_w64_vccnz_movexec_rfl", true, true, true),
    ] {
        let saveexec_op = if wave64 { 0x24 } else { 0x3C };
        let mov_exec_op = if wave64 { 0x04 } else { 0x03 };
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(sop1(0x03, 10, 0x80)); // s10 = 0 fallback
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
        let br = w.len();
        w.push(0);
        let skip = if use_vccnz {
            let s = w.len();
            w.push(0);
            Some(s)
        } else {
            None
        };
        let body = w.len();
        if use_mov {
            w.push(sop1(mov_exec_op, 16, 126)); // save exec
            w.push(sop1(mov_exec_op, 126, 106)); // s_mov_b{32,64} exec, vcc
        } else {
            w.push(sop1(saveexec_op, 16, 106)); // s_and_saveexec_b{32,64} s16/s[16:17], vcc
        }
        w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[2]
        w.push(sop1(mov_exec_op, 126, 16)); // restore exec
        let end = w.len();
        if let Some(s) = skip {
            w[br] = s_cbranch_vccnz((body - br - 1) as i16);
            w[s] = s_branch((end - s - 1) as i16);
        } else {
            w[br] = s_cbranch_vccz((end - br - 1) as i16);
        }
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let (_, mem) =
            run_compute_wave_cfg(label, &w, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        for lane in 0..4u64 {
            assert_eq!(mem[&(OUT + 4 * lane)], RODATA[2], "{label} lane {lane}");
        }
    }

    // Negative A: wave32 s_cmp_lg_u32 with dirty unlaunched bit in partial wave MUST NOT prove nonzero.
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.extend([sop1(0x03, 17, 255), 0x0010_0000]); // s17 = unlaunched bit 20
        w.push(sopc(0x07, 17, 0x80)); // s_cmp_lg_u32 s17, 0
        let br = w.len();
        w.push(0);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        let end = w.len();
        w[br] = s_cbranch_scc0((end - br - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let prog = crate::ir::build(&code_bytes(&w), false, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let types = std::collections::HashMap::new();
        let mask_high = std::collections::HashSet::new();
        let wqm = crate::spirv::wqm::analyze_wqm_with(
            &prog,
            crate::spirv::Stage::Compute,
            false,
            Some([2, 1, 1]),
            &mask_high,
            &types,
        )
        .expect("wqm");
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([2, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let exec_nz = crate::spirv::exec::exec_known_nonzero(
            &prog,
            &wqm,
            false,
            &unlaunched,
            crate::spirv::Stage::Compute,
        );
        let (rbi, rii) = prog
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, b)| {
                b.insts
                    .iter()
                    .enumerate()
                    .find(|(_, i)| i.name() == "v_readfirstlane_b32")
                    .map(|(ii, _)| (bi, ii))
            })
            .expect("rfl site");
        assert!(
            !exec_nz.is_nonzero_at(rbi, rii),
            "unlaunched dirty s_cmp_lg_u32 must not prove EXEC nonzero"
        );
    }

    // Negative B: wave32 s_cbranch_vccnz with dirty unlaunched bit in partial wave MUST NOT prove nonzero.
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.extend([sop1(0x03, 106, 255), 0x0010_0000]); // vcc_lo = unlaunched bit 20
        let br = w.len();
        w.push(0);
        w.push(sop1(0x3C, 16, 106)); // s_and_saveexec_b32 s16, vcc_lo
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        let end = w.len();
        w[br] = s_cbranch_vccz((end - br - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let prog = crate::ir::build(&code_bytes(&w), false, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let types = std::collections::HashMap::new();
        let mask_high = std::collections::HashSet::new();
        let wqm = crate::spirv::wqm::analyze_wqm_with(
            &prog,
            crate::spirv::Stage::Compute,
            false,
            Some([2, 1, 1]),
            &mask_high,
            &types,
        )
        .expect("wqm");
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([2, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let exec_nz = crate::spirv::exec::exec_known_nonzero(
            &prog,
            &wqm,
            false,
            &unlaunched,
            crate::spirv::Stage::Compute,
        );
        let (rbi, rii) = prog
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, b)| {
                b.insts
                    .iter()
                    .enumerate()
                    .find(|(_, i)| i.name() == "v_readfirstlane_b32")
                    .map(|(ii, _)| (bi, ii))
            })
            .expect("rfl site");
        assert!(
            !exec_nz.is_nonzero_at(rbi, rii),
            "unlaunched dirty s_cbranch_vccz must not prove EXEC nonzero"
        );
    }

    // Negative C: wave64 s_cmp_lg_u32 against zero MUST NOT prove nonzero (low 32 bits only).
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0
        w.push(sop1(0x24, 16, 106)); // s_and_saveexec_b64 s[16:17], vcc
        w.push(sopc(0x07, 126, 0x80)); // s_cmp_lg_u32 exec_lo, 0 (wave64 partial!)
        let br = w.len();
        w.push(0);
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        let end = w.len();
        w[br] = s_cbranch_scc0((end - br - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let prog = crate::ir::build(&code_bytes(&w), true, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let types = std::collections::HashMap::new();
        let mask_high = std::collections::HashSet::new();
        let wqm = crate::spirv::wqm::analyze_wqm_with(
            &prog,
            crate::spirv::Stage::Compute,
            false,
            Some([4, 1, 1]),
            &mask_high,
            &types,
        )
        .expect("wqm");
        let unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([4, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let exec_nz = crate::spirv::exec::exec_known_nonzero(
            &prog,
            &wqm,
            false,
            &unlaunched,
            crate::spirv::Stage::Compute,
        );
        let (rbi, rii) = prog
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, b)| {
                b.insts
                    .iter()
                    .enumerate()
                    .find(|(_, i)| i.name() == "v_readfirstlane_b32")
                    .map(|(ii, _)| (bi, ii))
            })
            .expect("rfl site");
        assert!(
            !exec_nz.is_nonzero_at(rbi, rii),
            "wave64 s_cmp_lg_u32 must not prove EXEC nonzero"
        );
        assert_refusal_cfg(&w, 2, true, "raw mask read");
    }

    // Negative D: s_and_saveexec_b32/b64 with VCC proven nonzero under ALREADY-narrowed EXEC
    // MUST refuse (EXEC & VCC may be empty).
    for (wave64, saveexec_op) in [(false, 0x3C), (true, 0x24)] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D82_0081); // v_cmp_gt_u32 vcc, 1, v0 -> {0} (narrows EXEC)
        w.push(sop1(saveexec_op, 16, 106)); // EXEC is no longer all-active!
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0 -> {2, 3}
        let br = w.len();
        w.push(0);
        w.push(sop1(saveexec_op, 18, 106)); // narrowed EXEC & vcc -> may be empty!
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        let end = w.len();
        w[br] = s_cbranch_vccz((end - br - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 2, wave64, "pc pointer read as data");
    }

    // Negative F: in Fragment shaders, `wqm.all_active` is HelperOff (covered lanes only),
    // while `s_cbranch_vccnz` can prove a helper-only mask nonzero; `s_and_saveexec` with
    // all-active EXEC MUST NOT prove post-op EXEC nonzero in Fragment (for both wave32 & wave64).
    for (wave64, saveexec_op) in [(false, 0x3C), (true, 0x24)] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0082); // v_cmp_le_u32 vcc, 2, v0
        let br = w.len();
        w.push(0);
        let skip = w.len();
        w.push(0);
        let body = w.len();
        w.push(sop1(saveexec_op, 16, 106)); // s_and_saveexec_b{32,64} with entry EXEC (HelperOff!)
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        let end = w.len();
        w[br] = s_cbranch_vccnz((body - br - 1) as i16);
        w[skip] = s_branch((end - skip - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);

        let prog = crate::ir::build(&code_bytes(&w), wave64, 1).expect("build");
        let const_u32 = crate::spirv::exec::collect_const_u32(&prog, true);
        let types = std::collections::HashMap::new();
        let mask_high = std::collections::HashSet::new();
        let frag_wqm = crate::spirv::wqm::analyze_wqm_with(
            &prog,
            crate::spirv::Stage::Fragment,
            false,
            None,
            &mask_high,
            &types,
        )
        .expect("frag wqm");
        let frag_unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            None,
            crate::spirv::Stage::Fragment,
        );
        let frag_nz = crate::spirv::exec::exec_known_nonzero(
            &prog,
            &frag_wqm,
            false,
            &frag_unlaunched,
            crate::spirv::Stage::Fragment,
        );
        let (rbi, rii) = prog
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, b)| {
                b.insts
                    .iter()
                    .enumerate()
                    .find(|(_, i)| i.name() == "v_readfirstlane_b32")
                    .map(|(ii, _)| (bi, ii))
            })
            .expect("rfl site");
        assert!(
            !frag_nz.is_nonzero_at(rbi, rii),
            "Fragment s_cbranch_vccnz + s_and_saveexec (wave64={wave64}) must not prove EXEC nonzero"
        );
        let comp_wqm = crate::spirv::wqm::analyze_wqm_with(
            &prog,
            crate::spirv::Stage::Compute,
            false,
            Some([4, 1, 1]),
            &mask_high,
            &types,
        )
        .expect("compute wqm");
        let comp_unlaunched = crate::spirv::exec::unlaunched_mask_state(
            &prog,
            &const_u32,
            false,
            Some([4, 1, 1]),
            crate::spirv::Stage::Compute,
        );
        let comp_nz = crate::spirv::exec::exec_known_nonzero(
            &prog,
            &comp_wqm,
            false,
            &comp_unlaunched,
            crate::spirv::Stage::Compute,
        );
        assert!(
            comp_nz.is_nonzero_at(rbi, rii),
            "Compute s_cbranch_vccnz + s_and_saveexec (wave64={wave64}) must prove EXEC nonzero"
        );
    }

    // Negative E: unguarded v_readfirstlane_b32 after s_and_saveexec_b32 MUST refuse.
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0082);
        w.push(sop1(0x3C, 16, 106));
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 2, false, "pc pointer read as data");
    }
}

#[test]
fn generalized_zero_pchi_smem_base_and_refusals() {
    const LOW_DATA_ADDR: u32 = 0x0000_2000;
    const SENTINEL_0: u32 = 0xCAFE_1234;
    const SENTINEL_1: u32 = 0xBEEF_5678;

    // Positive A: wave32 & wave64 s_load_dword / s_load_dwordx2 with non-PC, non-Table, non-Heap
    // low SGPR (push s2 = LOW_DATA_ADDR) paired with CSE-reused PcHi { exact_hi: Some(0), vsharp_flags: false }.
    for (label, wave64, x2) in [
        ("pc_rel_zero_pchi_smem_x1_w32", false, false),
        ("pc_rel_zero_pchi_smem_x2_w32", false, true),
        ("pc_rel_zero_pchi_smem_x1_w64", true, false),
    ] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // s5 = PcHi { exact_hi: Some(0), vsharp_flags: false }
        w.push(sop1(0x03, 6, 2)); // s6 = non-PC low addr (from push s2)
        w.push(sop1(0x03, 7, 5)); // s7 = PcHi(0)
        w.extend(s_load(if x2 { 1 } else { 0 }, 8, 6, NULL, 0)); // s_load_dword[x2] s8[..], s[6:7], null
        w.push(vop1(0x01, 1, 8)); // v1 = s8
        w.push(vop1(0x01, 0, 0x80)); // v0 = 0
        w.extend(global_store(0, 1, 0)); // OUT[0] = s8
        if x2 {
            w.push(vop1(0x01, 1, 9)); // v1 = s9
            w.push(vop1(0x01, 0, 0x84)); // v0 = 4
            w.extend(global_store(0, 1, 0)); // OUT[1] = s9
        }
        w.push(S_ENDPGM);

        let program = crate::ir::build(&code_bytes(&w), wave64, 1).expect("build");
        let module = emit_compute(&program, &no_io(), 3, [1, 1, 1]).expect("emit");
        dump_module(label, &module.words);
        let mut mem = BTreeMap::new();
        mem.insert(u64::from(LOW_DATA_ADDR), SENTINEL_0);
        mem.insert(u64::from(LOW_DATA_ADDR) + 4, SENTINEL_1);
        eval_spirv(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, LOW_DATA_ADDR],
            &mut mem,
        );
        assert_eq!(mem.get(&OUT).copied(), Some(SENTINEL_0), "{label} word 0");
        if x2 {
            assert_eq!(
                mem.get(&(OUT + 4)).copied(),
                Some(SENTINEL_1),
                "{label} word 1"
            );
        }
    }

    // Negative A: (data, PcHi { exact_hi: Some(1), vsharp_flags: false }) MUST refuse!
    let nonzero_hi = [
        s_getpc_b64(4),
        sop2(0x00, 4, 4, 0x80), // scc = 0
        sop2(0x04, 5, 5, 0x81), // s5 = PcHi { exact_hi: Some(1), vsharp_flags: false }
        sop1(0x03, 6, 0),       // s6 = non-PC low addr
        sop1(0x03, 7, 5),       // s7 = PcHi(1)
        s_load(0, 8, 6, NULL, 0)[0],
        s_load(0, 8, 6, NULL, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal(&nonzero_hi, 2, "pc pointer read as data");

    // Negative B: (data, PcHi { exact_hi: Some(0), vsharp_flags: true }) MUST refuse!
    let flagged_hi = [
        s_getpc_b64(4),
        sop2(0x10, 5, 5, 255),
        0x0002_0000,      // s5 = PcHi { exact_hi: Some(0), vsharp_flags: true }
        sop1(0x03, 6, 0), // s6 = non-PC low addr
        sop1(0x03, 7, 5), // s7 = flagged PcHi
        s_load(0, 8, 6, NULL, 0)[0],
        s_load(0, 8, 6, NULL, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal(&flagged_hi, 2, "pc pointer read as data");

    // Negative C: (PcLo, PcHi { exact_hi: Some(0), vsharp_flags: false }) with dynamic PcLo
    // MUST stay on smem_pc_rel_load and refuse (never bypassed as data!).
    let pclo_zero_hi = [
        s_getpc_b64(4),
        sop2(0x00, 6, 4, 0), // s6 = PcLo + dynamic s0
        sop1(0x03, 7, 5),    // s7 = PcHi(0)
        s_load(0, 8, 6, NULL, 0)[0],
        s_load(0, 8, 6, NULL, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal(&pclo_zero_hi, 2, "rodata base not constant");

    // Negative D: (data, PcHi { exact_hi: None, vsharp_flags: false }) (phi of PcHi(0) and PcHi(1))
    // MUST refuse!
    const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
    }
    let mut unknown_hi = Vec::new();
    unknown_hi.push(s_getpc_b64(4)); // s5 = PcHi(0)
    unknown_hi.push(sopc(0x06, 0, 0x80)); // s_cmp_eq_u32 s0, 0
    let br = unknown_hi.len();
    unknown_hi.push(0);
    unknown_hi.push(sop2(0x00, 4, 4, 0x80)); // scc = 0
    unknown_hi.push(sop2(0x04, 5, 5, 0x81)); // s5 = PcHi(1)
    let join = unknown_hi.len();
    unknown_hi[br] = s_cbranch_scc1((join - br - 1) as i16);
    unknown_hi.push(sop1(0x03, 6, 1)); // s6 = non-PC low addr
    unknown_hi.push(sop1(0x03, 7, 5)); // s7 = PcHi { exact_hi: None }
    unknown_hi.extend(s_load(0, 8, 6, NULL, 0));
    unknown_hi.push(S_ENDPGM);
    assert_refusal(&unknown_hi, 2, "pc pointer read as data");

    // Negative E: (data, PcHi(0)) with PC soffset MUST refuse "pc pointer arithmetic"!
    let pc_soffset = [
        s_getpc_b64(4),
        sop1(0x03, 6, 0),
        sop1(0x03, 7, 5),
        s_load(0, 8, 6, 4, 0)[0], // soffset = s4 (PcLo!)
        s_load(0, 8, 6, 4, 0)[1],
        S_ENDPGM,
    ];
    assert_refusal(&pc_soffset, 2, "pc pointer arithmetic");

    // Negative F: mixed Heap/Table + data phi masked with `s_and_b32` and paired with
    // `PcHi { exact_hi: Some(0), vsharp_flags: false }` MUST refuse (must not slip past
    // `root_ptr_data_phi_allowed` into the plain physical SMEM load).
    let mut mixed_root_words = Vec::new();
    mixed_root_words.push(sopc(0x06, 1, 0x80)); // 0: s_cmp_eq_u32 s1, 0
    mixed_root_words.push(s_cbranch_scc1(2)); // 1: -> arm_ptr (word 4)
    mixed_root_words.push(sop1(0x03, 2, 1)); // 2: s2 = data (s1)
    mixed_root_words.push(s_branch(1)); // 3: -> join (word 5)
    mixed_root_words.push(sop1(0x03, 2, 0)); // 4: s2 = Heap/Table ptr (s0)
    mixed_root_words.extend([sop2(0x0E, 6, 2, 255), 0xFFFF_FFFC]); // 5-6: s_and_b32 s6, s2, 0xFFFF_FFFC
    mixed_root_words.push(s_getpc_b64(4)); // 7: s5 = PcHi(0)
    mixed_root_words.push(sop1(0x03, 7, 5)); // 8: s7 = PcHi(0)
    mixed_root_words.extend(s_load(0, 8, 6, NULL, 0)); // 9-10: s_load_dword s8, s[6:7], null
    mixed_root_words.push(S_ENDPGM); // 11
    let mixed_prog = crate::ir::build(&code_bytes(&mixed_root_words), false, 1).expect("build");

    let heap_root = RootBlock::layout(
        &[
            RootShape::Heap(crate::spirv::HeapKind::Resource),
            RootShape::Constants(1),
        ],
        false,
    )
    .expect("heap root");
    let heap_refused = super::root::root_refusal(
        &mixed_prog,
        &no_io(),
        &heap_root,
        &[
            (
                0,
                SgprBinding::Heap(crate::spirv::HeapBinding::Ptr32 { field: 0 }),
            ),
            (1, SgprBinding::Constant { field: 1, dword: 0 }),
        ],
    );
    assert_eq!(heap_refused, "heap pointer read as data");

    let table_root =
        RootBlock::layout(&[RootShape::Table(1), RootShape::Constants(1)], false)
            .expect("table root");
    let table_refused = super::root::root_refusal(
        &mixed_prog,
        &no_io(),
        &table_root,
        &[
            (0, SgprBinding::TablePtr32 { field: 0, range: 0 }),
            (1, SgprBinding::Constant { field: 1, dword: 0 }),
        ],
    );
    assert_eq!(table_refused, "table pointer read as data");
}

#[test]
fn dominated_exec_guarded_readfirstlane_and_refusals() {
    const RODATA: [u32; 4] = [0xF100_0000, 0xF100_0001, 0xF100_0002, 0xF100_0003];
    const SENTINEL: u32 = 0xDEAD_BEEF;
    const OP_BROADCAST: u32 = 337;
    const OP_TYPE_INT_LOCAL: u32 = 21;
    const OP_CONSTANT_LOCAL: u32 = 43;
    const OP_SELECT_LOCAL: u32 = 169;

    // Helper: assert every OpGroupNonUniformBroadcast result feeds an OpSelect
    // whose false arm is the u32 constant 0.
    let assert_broadcast_zero_selected = |words: &[u32], label: &str| {
        let mut u32_ty = None;
        let mut zero_ids = std::collections::HashSet::new();
        let mut broadcasts = Vec::new();
        let mut zero_select_sources = std::collections::HashSet::new();
        for (op, ops) in instructions(words) {
            match op {
                OP_TYPE_INT_LOCAL if ops.get(1) == Some(&32) && ops.get(2) == Some(&0) => {
                    u32_ty = ops.first().copied();
                }
                OP_CONSTANT_LOCAL if Some(ops[0]) == u32_ty && ops.len() >= 3 && ops[2] == 0 => {
                    zero_ids.insert(ops[1]);
                }
                OP_BROADCAST if ops.len() >= 5 => {
                    broadcasts.push(ops[1]);
                }
                OP_SELECT_LOCAL
                    if ops.len() >= 5 && Some(ops[0]) == u32_ty && zero_ids.contains(&ops[4]) =>
                {
                    zero_select_sources.insert(ops[3]);
                }
                _ => {}
            }
        }
        assert!(
            !broadcasts.is_empty(),
            "{label}: expected OpGroupNonUniformBroadcast"
        );
        for b_id in broadcasts {
            assert!(
                zero_select_sources.contains(&b_id),
                "{label}: broadcast id {b_id} must be guarded by OpSelect(any_active, broadcast, 0)"
            );
        }
    };

    // Positive wave32 & wave64: narrow EXEC with push threshold s2 (no s_cbranch_execz!),
    // compute dynamic VGPR PC address, readfirstlane x2, s_load_dword, and consume
    // under the SAME narrowed EXEC.
    let build_pos = |wave64: bool, const_off: bool| {
        let save_op = if wave64 { 0x24 } else { 0x3C };
        let mut w = Vec::new();
        w.push(s_getpc_b64(4)); // pc4 = 4
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]); // s6 = &RODATA[0]
        w.push(sop2(0x04, 7, 5, 0x80)); // s7 = hi
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0 (NO execz guard!)
        w.push(sop1(save_op, 16, 106)); // s_and_saveexec_b{32,64} s16/s[16:17], vcc
        if const_off {
            w.extend(vop3(0x30F, 2, 106, 6, 0x84, 0)); // v2 = s6 + 4
        } else {
            w.push(vop2(0x1A, 5, 0x82, 0)); // v5 = tid * 4
            w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0)); // v2 = s6 + v5
        }
        w.push(vop1(0x01, 8, 0x80)); // v8 = 0
        w.push(vop2(0x28, 3, 7, 8)); // v3 = s7 + carry
        w.push(vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2 (zero-guarded)
        w.push(vop1(0x02, 13, 256 + 3)); // v_readfirstlane_b32 s13, v3 (zero-guarded)
        w.extend(s_load(0, 10, 12, NULL, 0)); // s10 = RODATA[first_active] (or 0 when EXEC==0)
        w.push(vop1(0x01, 4, 10)); // v4 = s10 under narrowed EXEC
        w.push(vop2(0x1A, 9, 0x82, 0)); // v9 = tid * 4
        w.extend(global_store(9, 4, 0)); // store under narrowed EXEC
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        w
    };

    for (label, wave64, const_off, expected_word) in [
        ("pc_rel_domexec_rfl_w32", false, false, RODATA[2]),
        ("pc_rel_domexec_rfl_w64", true, false, RODATA[2]),
        ("pc_rel_domexec_rfl_const_w32", false, true, RODATA[1]),
    ] {
        let words = build_pos(wave64, const_off);
        let (module, mem_active) = run_compute_wave_cfg(
            label,
            &words,
            &[OUT as u32, (OUT >> 32) as u32, 2],
            4,
            wave64,
        );
        assert_eq!(
            private_var_count(&module),
            1,
            "{label}: must use dynamic rodata table (never static folded)"
        );
        assert_broadcast_zero_selected(&module.words, label);
        assert_eq!(mem_active.get(&OUT), None, "{label} lane 0 inactive");
        assert_eq!(mem_active.get(&(OUT + 4)), None, "{label} lane 1 inactive");
        assert_eq!(
            mem_active.get(&(OUT + 8)).copied(),
            Some(expected_word),
            "{label} lane 2 active"
        );
        assert_eq!(
            mem_active.get(&(OUT + 12)).copied(),
            Some(expected_word),
            "{label} lane 3 active"
        );

        // Execute the exact same module with EXEC == 0 (s2 = 99 > all lane ids):
        // zero-guarded readfirstlane yields 0u32, dynamic bounds check returns 0u32,
        // and no lane stores to OUT.
        let mut mem_empty = BTreeMap::new();
        for lane in 0..4u64 {
            mem_empty.insert(OUT + 4 * lane, SENTINEL);
        }
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 99],
            4,
            &mut mem_empty,
        );
        for lane in 0..4u64 {
            assert_eq!(
                mem_empty.get(&(OUT + 4 * lane)).copied(),
                Some(SENTINEL),
                "{label} EXEC==0 lane {lane} must remain untouched"
            );
        }
    }

    // Negative A: widened-EXEC observable use (restore EXEC before v_mov_b32 v4, s10) MUST refuse!
    for (wave64, save_op, mov_op) in [(false, 0x3C, 0x03), (true, 0x24, 0x04)] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0
        w.push(sop1(save_op, 16, 106));
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        w.push(sop1(mov_op, 126, 16)); // restore EXEC -> NOT dominated by ce!
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 3, wave64, "pc pointer read as data");
    }

    // Negative B: s_setpc_b64 reach from guarded v_readfirstlane_b32 MUST refuse!
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0002);
        w.push(sop1(0x3C, 16, 106));
        w.extend(vop3(0x30F, 2, 106, 6, 0x80, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.push(s_setpc_b64(12));
        let target = w.len();
        w.push(S_ENDPGM);
        w[lit] = (target * 4 - 4) as u32;
        assert_refusal_cfg(&w, 3, false, "indirect branch");
    }

    // Negative C: branch condition on loaded .rodata value from guarded v_readfirstlane_b32 MUST refuse!
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0002);
        w.push(sop1(0x3C, 16, 106));
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        w.push(0xBF06_800A); // s_cmp_eq_u32 s10, 0
        let br = w.len();
        w.push(0);
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        let end = w.len();
        w[br] = s_cbranch_scc1((end - br - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 3, false, "pc pointer read as data");
    }

    // Negative D: EXEC-modifying op consuming loaded .rodata value MUST refuse!
    {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0002);
        w.push(sop1(0x3C, 16, 106));
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        w.push(sop1(0x3C, 17, 10)); // s_and_saveexec_b32 s17, s10
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 3, false, "pc pointer read as data");
    }

    // Negative E: v_writelane_b32 writes a VGPR lane ignoring EXEC, so a loaded
    // .rodata scalar written via v_writelane_b32 under narrowed EXEC could escape!
    for (wave64, save_op) in [(false, 0x3C), (true, 0x24)] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(4));
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 6, 4, 255), 0]);
        w.push(sop2(0x04, 7, 5, 0x80));
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0 (no execz guard)
        w.push(sop1(save_op, 16, 106));
        w.push(vop2(0x1A, 5, 0x82, 0));
        w.extend(vop3(0x30F, 2, 106, 6, 256 + 5, 0));
        w.push(vop1(0x01, 8, 0x80));
        w.push(vop2(0x28, 3, 7, 8));
        w.push(vop1(0x02, 12, 256 + 2));
        w.push(vop1(0x02, 13, 256 + 3));
        w.extend(s_load(0, 10, 12, NULL, 0));
        w.extend(vop3(0x361, 4, 0, 10, 0x80, 0)); // v_writelane_b32 v4, s10, 0 (ignores EXEC!)
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = (rodata - 4) as u32;
        w.extend(RODATA);
        assert_refusal_cfg(&w, 3, wave64, "pc pointer read as data");
    }
}

#[test]
fn uninit_entry_sgpr_in_scalar_pc_rel_phi_and_refusals() {
    const RODATA: [u32; 4] = [0xF200_0000, 0xF200_0001, 0xF200_0002, 0xF200_0003];
    const OP_UNDEF_LOCAL: u32 = 1;
    const OP_PHI_LOCAL: u32 = 245;

    let assert_no_undef_in_phi = |words: &[u32], label: &str| {
        let mut undefs = std::collections::HashSet::new();
        for (op, ops) in instructions(words) {
            if op == OP_UNDEF_LOCAL && ops.len() >= 2 {
                undefs.insert(ops[1]);
            }
            if op == OP_PHI_LOCAL {
                for pair in ops[2..].chunks_exact(2) {
                    assert!(
                        !undefs.contains(&pair[0]),
                        "{label}: OpPhi must not receive OpUndef arm {}",
                        pair[0]
                    );
                }
            }
        }
    };

    // Build shader where scratch s[20:21] is uninitialized on entry, written with
    // PC-relative &RODATA[0] only when s2 != 0, and read at merge block.
    let build_branch_uninit = |init_non_pc: bool| {
        let mut w = Vec::new();
        w.push(0xBF06_8002); // s_cmp_eq_u32 s2, 0
        let br = w.len();
        w.push(0); // s_cbranch_scc1 -> skip/else
        w.push(s_getpc_b64(4)); // pc4 = (word_idx + 1) * 4
        let pc4 = w.len() as u32 * 4;
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 20, 4, 255), 0]); // s20 = &RODATA[0]
        w.push(sop2(0x04, 21, 5, 0x80)); // s21 = hi
        let skip = if init_non_pc {
            let s = w.len();
            w.push(0); // s_branch -> join
            Some(s)
        } else {
            None
        };
        let else_lbl = w.len();
        w[br] = s_cbranch_scc1((else_lbl - br - 1) as i16);
        if let Some(s) = skip {
            w.push(sop1(0x03, 20, 0x80)); // s_mov_b32 s20, 0 (initialized non-PC!)
            w.push(sop1(0x03, 21, 0x80)); // s_mov_b32 s21, 0
            let join = w.len();
            w[s] = s_branch((join - s - 1) as i16);
        }
        w.extend(s_load(0, 10, 20, NULL, 0)); // dynamic rodata load through phi s[20:21]
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = rodata as u32 - pc4;
        w.extend(RODATA);
        w
    };

    let branch_words = build_branch_uninit(false);
    for (label, wave64, init_sgprs) in [
        ("pc_rel_uninit_phi_some_w32", false, Some(16)),
        ("pc_rel_uninit_phi_some_w64", true, Some(16)),
        ("pc_rel_uninit_phi_none_w32", false, None),
        ("pc_rel_uninit_phi_none_w64", true, None),
    ] {
        let prog = crate::ir::build(&code_bytes(&branch_words), wave64, 1).expect("build");
        let mut inputs = Vec::new();
        if let Some(&(_, tid)) = prog.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
            inputs.push((tid, crate::io::Input::ThreadIdInGroup(0)));
        }
        let io = crate::io::Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: init_sgprs,
        };
        let module = emit_compute(&prog, &io, 3, [4, 1, 1]).expect("emit");
        dump_module(label, &module.words);
        assert_eq!(
            private_var_count(&module),
            1,
            "{label}: must use dynamic rodata bounds checking (never static folded)"
        );
        assert_no_undef_in_phi(&module.words, label);

        // PC arm taken (s2 = 1) -> loads RODATA[0].
        let mut mem_pc = BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 1],
            4,
            &mut mem_pc,
        );
        for lane in 0..4u64 {
            assert_eq!(
                mem_pc[&(OUT + 4 * lane)],
                RODATA[0],
                "{label} s2=1 lane {lane}"
            );
        }

        // Uninitialized arm taken (s2 = 0) -> phi arm is 0u32, bounds check yields 0u32.
        let mut mem_zero = BTreeMap::new();
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 0],
            4,
            &mut mem_zero,
        );
        for lane in 0..4u64 {
            assert_eq!(mem_zero[&(OUT + 4 * lane)], 0, "{label} s2=0 lane {lane}");
        }
    }

    // Positive: loop-header block-0 phi with entry_preheader and initialized_sgprs = Some(16).
    {
        let mut w = Vec::new();
        w.push(sop1(0x03, 18, 0)); // stripped entry pre-block
        let header = w.len();
        w.push(0xBF06_8002); // s_cmp_eq_u32 s2, 0
        let skip_getpc = w.len();
        w.push(0); // s_cbranch_scc1 -> load
        w.push(s_getpc_b64(4));
        let pc4 = w.len() as u32 * 4;
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 20, 4, 255), 0]); // s20 = &RODATA[0]
        w.push(sop2(0x04, 21, 5, 0x80)); // s21 = hi
        let load_lbl = w.len();
        w[skip_getpc] = s_cbranch_scc1((load_lbl - skip_getpc - 1) as i16);
        w.extend(s_load(0, 10, 20, NULL, 0));
        w.push(sop2(0x00, 2, 2, 0x81)); // s2 += 1
        w.push(0xBF06_8102); // s_cmp_eq_u32 s2, 1
        let back = w.len();
        w.push(s_cbranch_scc1((header as isize - back as isize - 1) as i16));
        w.push(vop1(0x01, 4, 10));
        w.push(vop2(0x1A, 9, 0x82, 0));
        w.extend(global_store(9, 4, 0));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit] = rodata as u32 - pc4;
        w.extend(RODATA);

        let mut prog = crate::ir::build(&code_bytes(&w), false, 1).expect("build");
        // Promote block 1 (the loop header) to entry block 0, mirroring tests/root.rs.
        prog.blocks.remove(0);
        for block in &mut prog.blocks {
            let mut kept_preds = Vec::with_capacity(block.preds.len());
            let mut kept_pos = Vec::with_capacity(block.preds.len());
            for (pos, &pred) in block.preds.iter().enumerate() {
                if pred != 0 {
                    kept_preds.push(pred - 1);
                    kept_pos.push(pos);
                }
            }
            block.preds = kept_preds;
            for phi in &mut block.phis {
                phi.args = kept_pos.iter().map(|&pos| phi.args[pos]).collect();
            }
            block.exit = match block.exit {
                Exit::Jump(t) => Exit::Jump(t - 1),
                Exit::Branch { taken, not_taken } => Exit::Branch {
                    taken: taken - 1,
                    not_taken: not_taken - 1,
                },
                other => other,
            };
        }
        let plan = crate::cfg::plan(&prog).expect("entry loop plan");
        assert!(plan.entry_preheader, "expected entry_preheader == true");
        let mut inputs = Vec::new();
        if let Some(&(_, tid)) = prog.inputs.iter().find(|(reg, _)| *reg == Reg::V(0)) {
            inputs.push((tid, crate::io::Input::ThreadIdInGroup(0)));
        }
        let io = crate::io::Io {
            inputs,
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: Some(16),
        };
        let module = emit_compute(&prog, &io, 3, [4, 1, 1]).expect("emit");
        dump_module("pc_rel_uninit_phi_entry_preheader", &module.words);
        assert_eq!(private_var_count(&module), 1);
        assert_no_undef_in_phi(&module.words, "pc_rel_uninit_phi_entry_preheader");
    }

    // Negative A: mixing PcLo/PcHi with an initialized/written non-PC SGPR MUST refuse!
    let bad_mixed_words = build_branch_uninit(true);
    for (wave64, init_sgprs) in [(false, Some(16)), (true, Some(16)), (false, None)] {
        let prog = crate::ir::build(&code_bytes(&bad_mixed_words), wave64, 1).expect("build");
        let io = crate::io::Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: init_sgprs,
        };
        match emit_compute(&prog, &io, 3, [4, 1, 1]).unwrap_err() {
            ShaderError::Unsupported { what, .. } => assert_eq!(what, "pc pointer read as data"),
            other => panic!("expected pc pointer read as data, got {other:?}"),
        }
    }

    // Negative B: s_setpc_b64 through scalar PcRel phi joined with uninit entry SGPR MUST refuse!
    {
        let mut w = Vec::new();
        w.push(0xBF06_8002); // s_cmp_eq_u32 s2, 0
        let br = w.len();
        w.push(0);
        w.push(s_getpc_b64(4));
        let pc4 = w.len() as u32 * 4;
        let lit = w.len() + 1;
        w.extend([sop2(0x00, 20, 4, 255), 0]);
        w.push(sop2(0x04, 21, 5, 0x80));
        let join = w.len();
        w[br] = s_cbranch_scc1((join - br - 1) as i16);
        w.push(s_setpc_b64(20));
        let target = w.len();
        w.push(S_ENDPGM);
        w[lit] = (target * 4) as u32 - pc4;
        let prog = crate::ir::build(&code_bytes(&w), false, 1).expect("build");
        let io = crate::io::Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: Some(16),
        };
        match emit_compute(&prog, &io, 3, [4, 1, 1]).unwrap_err() {
            ShaderError::Unsupported { what, .. } => assert_eq!(what, "indirect branch"),
            other => panic!("expected indirect branch, got {other:?}"),
        }
    }

    // Negative C: initialized_sgprs = Some(24) with unbound s20 (20 < 24) MUST refuse "undefined sgpr input"!
    {
        let prog = crate::ir::build(&code_bytes(&branch_words), false, 1).expect("build");
        let io = crate::io::Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: Some(24),
        };
        match emit_compute(&prog, &io, 3, [4, 1, 1]).unwrap_err() {
            ShaderError::Unsupported { what, .. } => assert_eq!(what, "undefined sgpr input"),
            other => panic!("expected undefined sgpr input, got {other:?}"),
        }
    }
}

#[test]
fn pattern1_loop_guarded_rfl_dead_mixed_vgpr_phi_and_controls() {
    const RODATA: [u32; 6] = [
        0xD100_0000,
        0xD100_0001,
        0xD100_0002,
        0xD100_0003,
        0xD100_0004,
        0xD100_0005,
    ];
    const S_CMP_GT_U32: u32 = 0xBF08_0000;
    const S_CMP_LT_U32: u32 = 0xBF0A_0000;

    // Pattern 1 (Wave32 & Wave64):
    // - Loop headed by b13 under narrowed EXEC (push threshold s2, NO execz guard so
    //   v_readfirstlane_b32 requires guarded_rfl_sites).
    // - Scalar if/else (s_cmp_gt_u32 s20, 0 + s_cbranch_scc1):
    //   - THEN (b14): overwrites scratch v44/v45, adds PC base s[42:43] via
    //     v_add_co_u32 / v_add_co_ci_u32, promotes via guarded v_readfirstlane_b32
    //     to s[6:7].
    //   - ELSE (b15): computes s[6:7] purely in SGPRs from s[44:45], leaving v44/v45
    //     untouched from loop-header phi(b13).
    // - MERGE (b16): mixed VGPR phis v44(op_pc, phi(b13)), v45(op_pc, phi(b13));
    //   s_load_dwordx2 s[46:47], s[6:7], null; stores loaded pair to OUT + lane*8;
    //   loops back to b13 for 2 iterations (iter 0 = THEN, iter 1 = ELSE).
    #[derive(Clone, Copy)]
    enum Variant {
        Clean,
        CleanWithExitOverwrite,
        NegReadAfterMerge,
        NegReadAfterExecWiden,
        NegReadOnElsePath,
        NegUnguardedDppOnV44,
        NegReadfirstlaneOnMixedPhiAfterMerge,
    }

    let build = |wave64: bool, variant: Variant| {
        let save_op = if wave64 { 0x24 } else { 0x3C };
        let mov_exec_op = if wave64 { 0x04 } else { 0x03 };
        let mut w = Vec::new();
        // s[42:43] = &RODATA[0]
        w.push(s_getpc_b64(40));
        let pc4 = w.len() as u32 * 4;
        let lit_a = w.len() + 1;
        w.extend([sop2(0x00, 42, 40, 255), 0]); // s42 = s40 + rel
        w.push(sop2(0x04, 43, 41, 0x80)); // s43 = s41 + carry
        // s[44:45] = &RODATA[2]
        let lit_b = w.len() + 1;
        w.extend([sop2(0x00, 44, 40, 255), 0]); // s44 = s40 + rel + 8
        w.push(sop2(0x04, 45, 41, 0x80)); // s45 = s41 + carry
        // Initial scratch VGPRs (non-PC) + loop counter s20 = 0
        w.push(vop1(0x01, 44, 0x80)); // v44 = 0
        w.push(vop1(0x01, 45, 0x80)); // v45 = 0
        w.push(sop1(0x03, 20, 0x80)); // s20 = 0
        // Narrow EXEC without s_cbranch_execz guard
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0 (active lanes: lane >= s2)
        w.push(sop1(save_op, 16, 106)); // s_and_saveexec_b{32,64} s16/s[16:17], vcc

        // b13: loop header
        let hdr = w.len();
        w.push(S_CMP_GT_U32 | (0x80 << 8) | 20); // s_cmp_gt_u32 s20, 0
        let br_else = w.len();
        w.push(0); // s_cbranch_scc1 -> b15 (ELSE)

        // b14: THEN — overwrite v44/v45, add PC base, guarded v_readfirstlane_b32 -> s[6:7]
        w.push(vop2(0x1A, 44, 0x82, 0)); // v44 = tid * 4
        w.push(vop1(0x01, 45, 0x80)); // v45 = 0
        w.extend(vop3(0x30F, 44, 106, 42, 256 + 44, 0)); // v44 = s42 + v44 (PcLo)
        w.push(vop2(0x28, 45, 43, 45)); // v45 = s43 + v45 + carry (PcHi)
        w.push(vop1(0x02, 6, 256 + 44)); // s6 = v_readfirstlane_b32 v44 (guarded)
        w.push(vop1(0x02, 7, 256 + 45)); // s7 = v_readfirstlane_b32 v45 (guarded)
        let br_merge = w.len();
        w.push(0); // s_branch -> b16 (MERGE)

        // b15: ELSE — SGPR-only PC arithmetic, leaves v44/v45 untouched!
        let else_lbl = w.len();
        w[br_else] = s_cbranch_scc1((else_lbl - br_else - 1) as i16);
        if matches!(variant, Variant::NegReadOnElsePath) {
            w.push(vop1(0x01, 9, 256 + 44)); // read v44 on ELSE path without overwrite!
            w.push(vop2(0x1A, 10, 0x82, 0));
            w.extend(global_store(10, 9, 0));
        }
        w.push(sop2(0x00, 6, 44, 0x84)); // s6 = s44 + 4 (&RODATA[3])
        w.push(sop2(0x04, 7, 45, 0x80)); // s7 = s45 + carry

        // b16: MERGE — s[6:7] valid dynamic PC phi; v44/v45 mixed VGPR phis!
        let merge_lbl = w.len();
        w[br_merge] = s_branch((merge_lbl - br_merge - 1) as i16);
        w.extend(s_load(1, 46, 6, NULL, 0)); // s_load_dwordx2 s[46:47], s[6:7], null
        w.push(vop2(0x1A, 10, 0x83, 0)); // v10 = lane * 8
        w.push(vop1(0x01, 8, 46)); // v8 = s46
        w.push(vop1(0x01, 9, 47)); // v9 = s47
        w.extend(global_store(10, 8, 0));
        w.extend([0xDC70_8004, (9 << 8) | 10]); // store s47 at +4
        if matches!(variant, Variant::NegReadAfterMerge) {
            w.push(vop1(0x01, 9, 256 + 44)); // real data read of mixed phi v44 after b16!
            w.extend(global_store(10, 9, 0));
        }
        if matches!(variant, Variant::NegUnguardedDppOnV44) {
            w.push(0x7E00_02FA | (9 << 17)); // v_mov_b32_dpp v9, v44
            w.push(0xFF00_B100 | 44);
            w.extend(global_store(10, 9, 0));
        }
        if matches!(variant, Variant::NegReadfirstlaneOnMixedPhiAfterMerge) {
            w.push(vop1(0x02, 22, 256 + 44)); // unguarded v_readfirstlane_b32 on mixed phi v44
            w.push(vop1(0x01, 9, 22));
            w.extend(global_store(10, 9, 0));
        }
        w.push(sop2(0x00, 20, 20, 0x81)); // s20 += 1
        w.push(S_CMP_LT_U32 | (0x82 << 8) | 20); // s_cmp_lt_u32 s20, 2
        let back = w.len();
        w.push(s_cbranch_scc1((hdr as isize - back as isize - 1) as i16));

        // b17: exit block
        if matches!(variant, Variant::CleanWithExitOverwrite) {
            w.push(vop1(0x01, 44, 0x80)); // second dead-old-dst overwrite under SAME narrowed EXEC
            w.push(vop1(0x01, 45, 0x80));
        }
        if matches!(variant, Variant::NegReadAfterExecWiden) {
            w.push(sop1(mov_exec_op, 126, 16)); // widen EXEC back!
            w.push(vop1(0x01, 9, 256 + 44)); // read v44 after EXEC widens!
            w.push(vop2(0x1A, 10, 0x82, 0));
            w.extend(global_store(10, 9, 0));
        }
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit_a] = rodata as u32 - pc4;
        w[lit_b] = rodata as u32 + 8 - pc4;
        w.extend(RODATA);
        w
    };

    for (label, wave64, variant) in [
        ("pc_rel_g204_pat1_w32", false, Variant::Clean),
        ("pc_rel_g204_pat1_w64", true, Variant::Clean),
        (
            "pc_rel_g204_pat1_exit_ow_w32",
            false,
            Variant::CleanWithExitOverwrite,
        ),
        (
            "pc_rel_g204_pat1_exit_ow_w64",
            true,
            Variant::CleanWithExitOverwrite,
        ),
    ] {
        let words = build(wave64, variant);
        let (module, mem_active) = run_compute_wave_cfg(
            label,
            &words,
            &[OUT as u32, (OUT >> 32) as u32, 2],
            4,
            wave64,
        );
        validate_vulkan_spirv(label, &module.words);
        assert_eq!(private_var_count(&module), 1, "{label}: dynamic rodata");
        // Lanes 0, 1 inactive; lanes 2, 3 active; final iteration (ELSE) loads RODATA[3..5].
        for lane in 0..2u64 {
            assert_eq!(
                mem_active.get(&(OUT + 8 * lane)),
                None,
                "{label} lane {lane} inactive"
            );
        }
        for lane in 2..4u64 {
            assert_eq!(
                mem_active.get(&(OUT + 8 * lane)).copied(),
                Some(RODATA[3]),
                "{label} lane {lane} lo"
            );
            assert_eq!(
                mem_active.get(&(OUT + 8 * lane + 4)).copied(),
                Some(RODATA[4]),
                "{label} lane {lane} hi"
            );
        }
        // EXEC == 0 (s2 = 99): zero-guarded readfirstlane yields 0u32 and no lane writes.
        let mut mem_empty = BTreeMap::new();
        for lane in 0..4u64 {
            mem_empty.insert(OUT + 8 * lane, 0xCAFE_0000);
        }
        eval_spirv_wave(
            &module.words,
            &[OUT as u32, (OUT >> 32) as u32, 99],
            4,
            &mut mem_empty,
        );
        for lane in 0..4u64 {
            assert_eq!(
                mem_empty.get(&(OUT + 8 * lane)).copied(),
                Some(0xCAFE_0000),
                "{label} EXEC==0 lane {lane} untouched"
            );
        }
    }

    for neg in [
        Variant::NegReadAfterMerge,
        Variant::NegReadAfterExecWiden,
        Variant::NegReadOnElsePath,
        Variant::NegUnguardedDppOnV44,
        Variant::NegReadfirstlaneOnMixedPhiAfterMerge,
    ] {
        for wave64 in [false, true] {
            let words = build(wave64, neg);
            assert_refusal_cfg(&words, 3, wave64, "pc pointer read as data");
        }
    }
}

#[test]
fn pattern2_loop_header_uninit_vgpr_and_post_branch_merge() {
    const RODATA: [u32; 6] = [
        0xE200_0000,
        0xE200_0001,
        0xE200_0002,
        0xE200_0003,
        0xE200_0004,
        0xE200_0005,
    ];
    const S_CMP_GT_U32: u32 = 0xBF08_0000;
    const S_CMP_LT_U32: u32 = 0xBF0A_0000;

    // 2a: Wave32 & Wave64 loop header with uninitialized entry VGPRs in(v44)/in(v45),
    // overwritten inside THEN branch with PC addr + guarded v_readfirstlane_b32,
    // untouched on ELSE branch, and overwritten on loop exit under the same narrowed EXEC.
    for (label, wave64, save_op) in [
        ("pc_rel_g204_pat2_loop_uninit_w32", false, 0x3C),
        ("pc_rel_g204_pat2_loop_uninit_w64", true, 0x24),
    ] {
        let mut w = Vec::new();
        w.push(s_getpc_b64(40));
        let pc4 = w.len() as u32 * 4;
        let lit_a = w.len() + 1;
        w.extend([sop2(0x00, 42, 40, 255), 0]); // s42 = &RODATA[0]
        w.push(sop2(0x04, 43, 41, 0x80));
        let lit_b = w.len() + 1;
        w.extend([sop2(0x00, 44, 40, 255), 0]); // s44 = &RODATA[2]
        w.push(sop2(0x04, 45, 41, 0x80));
        // NOTE: v44 and v45 are intentionally NOT initialized before the loop -> in(v44), in(v45)!
        w.push(sop1(0x03, 20, 0x80)); // s20 = 0
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0
        w.push(sop1(save_op, 16, 106)); // narrow EXEC

        let hdr = w.len();
        w.push(S_CMP_GT_U32 | (0x80 << 8) | 20);
        let br_else = w.len();
        w.push(0);

        // THEN: overwrite uninit v44/v45, add PC base, guarded rfl
        w.push(vop2(0x1A, 44, 0x82, 0)); // v44 = tid * 4
        w.push(vop1(0x01, 45, 0x80)); // v45 = 0
        w.extend(vop3(0x30F, 44, 106, 42, 256 + 44, 0));
        w.push(vop2(0x28, 45, 43, 45));
        w.push(vop1(0x02, 6, 256 + 44));
        w.push(vop1(0x02, 7, 256 + 45));
        let br_merge = w.len();
        w.push(0);

        // ELSE: SGPR-only PC addr, v44/v45 untouched
        let else_lbl = w.len();
        w[br_else] = s_cbranch_scc1((else_lbl - br_else - 1) as i16);
        w.push(sop2(0x00, 6, 44, 0x84)); // &RODATA[3]
        w.push(sop2(0x04, 7, 45, 0x80));

        // MERGE
        let merge_lbl = w.len();
        w[br_merge] = s_branch((merge_lbl - br_merge - 1) as i16);
        w.extend(s_load(1, 46, 6, NULL, 0));
        w.push(vop2(0x1A, 10, 0x83, 0));
        w.push(vop1(0x01, 8, 46));
        w.push(vop1(0x01, 9, 47));
        w.extend(global_store(10, 8, 0));
        w.extend([0xDC70_8004, (9 << 8) | 10]);
        w.push(sop2(0x00, 20, 20, 0x81));
        w.push(S_CMP_LT_U32 | (0x82 << 8) | 20);
        let back = w.len();
        w.push(s_cbranch_scc1((hdr as isize - back as isize - 1) as i16));

        // EXIT: overwrite v44/v45 under the same narrowed EXEC
        w.push(vop1(0x01, 44, 0x80));
        w.push(vop1(0x01, 45, 0x80));
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit_a] = rodata as u32 - pc4;
        w[lit_b] = rodata as u32 + 8 - pc4;
        w.extend(RODATA);

        let (module, mem) =
            run_compute_wave_cfg(label, &w, &[OUT as u32, (OUT >> 32) as u32, 2], 4, wave64);
        validate_vulkan_spirv(label, &module.words);
        assert_eq!(private_var_count(&module), 1, "{label}: dynamic rodata");
        for lane in 2..4u64 {
            assert_eq!(mem.get(&(OUT + 8 * lane)).copied(), Some(RODATA[3]));
            assert_eq!(mem.get(&(OUT + 8 * lane + 4)).copied(), Some(RODATA[4]));
        }
    }

    // 2b: Post-narrowed-EXEC merge (b351-style) nested inside an outer narrowed EXEC E0,
    // where v44/v45 hold PC addresses in the inner guarded branch and merge with
    // uninitialized entry VGPRs at b351, then are overwritten on BOTH arms of a
    // following scalar if/else (multi-site dead-old-dst under non-all-active E0!).
    #[derive(Clone, Copy)]
    enum Pat2bVariant {
        Clean,
        NegReadUnderE0AfterMerge,
        NegElseReadsWithoutOverwrite,
        NegElseOverwriteEscapesWiderExec,
    }
    let build_pat2b = |wave64: bool, save_op: u32, mov_exec_op: u32, variant: Pat2bVariant| {
        let _ = wave64;
        let mut w = Vec::new();
        w.push(s_getpc_b64(40));
        let pc4 = w.len() as u32 * 4;
        let lit_a = w.len() + 1;
        w.extend([sop2(0x00, 42, 40, 255), 0]); // s42 = &RODATA[0]
        w.push(sop2(0x04, 43, 41, 0x80));
        // Outer narrowed EXEC E0: lane >= 1
        w.push(0x7D86_0081); // v_cmp_le_u32 vcc, 1, v0
        w.push(sop1(save_op, 16, 106));
        // Inner narrowed EXEC E1: lane >= s2
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0
        w.push(sop1(save_op, 18, 106));
        let br_b351 = w.len();
        w.push(0); // s_cbranch_execz -> b351
        w.push(vop2(0x1A, 44, 0x82, 0));
        w.push(vop1(0x01, 45, 0x80));
        w.extend(vop3(0x30F, 44, 106, 42, 256 + 44, 0));
        w.push(vop2(0x28, 45, 43, 45));
        w.push(vop1(0x02, 6, 256 + 44));
        w.push(vop1(0x02, 7, 256 + 45));
        w.extend(s_load(0, 10, 6, NULL, 0));
        w.push(vop1(0x01, 8, 10));
        w.push(vop2(0x1A, 11, 0x82, 0));
        w.extend(global_store(11, 8, 0));

        // b351: restore outer EXEC E0 (NOT all-active!)
        let b351 = w.len();
        w[br_b351] = 0xBF88_0000 | (((b351 - br_b351 - 1) as u32) & 0xFFFF);
        w.push(sop1(mov_exec_op, 126, 18)); // s_mov_b{32,64} exec, s18/s[18:19]
        if matches!(variant, Pat2bVariant::NegReadUnderE0AfterMerge) {
            w.push(vop1(0x01, 9, 256 + 44)); // real data read of mixed phi v44 under E0!
            w.push(vop2(0x1A, 11, 0x82, 0));
            w.extend(global_store(11, 9, 0));
        }
        // Scalar if/else where BOTH arms overwrite v44/v45 under E0 (multi-site!)
        w.push(S_CMP_GT_U32 | (0x81 << 8) | 2); // s_cmp_gt_u32 s2, 1
        let br_else2 = w.len();
        w.push(0);
        w.push(vop1(0x01, 44, 0x81));
        w.push(vop1(0x01, 45, 0x82));
        let br_end = w.len();
        w.push(0);
        let else2 = w.len();
        w[br_else2] = s_cbranch_scc1((else2 - br_else2 - 1) as i16);
        match variant {
            Pat2bVariant::NegElseReadsWithoutOverwrite => {
                w.push(vop1(0x01, 9, 256 + 44)); // ELSE reads v44 without overwriting!
                w.push(vop2(0x1A, 11, 0x82, 0));
                w.extend(global_store(11, 9, 0));
            }
            Pat2bVariant::NegElseOverwriteEscapesWiderExec => {
                // Narrow to E2 (lane == 1, which does NOT dominate E1 = lane >= s2),
                // overwrite under E2, restore E0 (which overlaps E1), and read v44:
                // neither disjoint_mixed_phis nor dead_sites may accept this, and
                // pruning W_else must cascade to prune W_then.
                w.push(0x7D84_0081); // v_cmp_eq_u32 vcc, 1, v0
                w.push(sop1(save_op, 20, 106)); // E2 = E0 & (lane == 1)
                w.push(vop1(0x01, 44, 0x83)); // ELSE overwrites under E2...
                w.push(vop1(0x01, 45, 0x84));
                w.push(sop1(mov_exec_op, 126, 20)); // ...then widens back to E0 (overlaps E1!)...
                w.push(vop1(0x01, 9, 256 + 44)); // ...and observes v44 under E0!
                w.push(vop2(0x1A, 11, 0x82, 0));
                w.extend(global_store(11, 9, 0));
            }
            Pat2bVariant::Clean | Pat2bVariant::NegReadUnderE0AfterMerge => {
                w.push(vop1(0x01, 44, 0x83));
                w.push(vop1(0x01, 45, 0x84));
            }
        }
        let end_lbl = w.len();
        w[br_end] = s_branch((end_lbl - br_end - 1) as i16);
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit_a] = rodata as u32 - pc4;
        w.extend(RODATA);
        w
    };

    for (label, wave64, save_op, mov_exec_op) in [
        ("pc_rel_g204_pat2_post_merge_w32", false, 0x3C, 0x03),
        ("pc_rel_g204_pat2_post_merge_w64", true, 0x24, 0x04),
    ] {
        let w = build_pat2b(wave64, save_op, mov_exec_op, Pat2bVariant::Clean);
        let (module, mem) =
            run_compute_wave_cfg(label, &w, &[OUT as u32, (OUT >> 32) as u32, 2], 4, wave64);
        validate_vulkan_spirv(label, &module.words);
        assert_eq!(private_var_count(&module), 1, "{label}: dynamic rodata");
        assert_eq!(mem.get(&OUT), None);
        assert_eq!(mem.get(&(OUT + 4)), None);
        assert_eq!(mem.get(&(OUT + 8)).copied(), Some(RODATA[2]));
        assert_eq!(mem.get(&(OUT + 12)).copied(), Some(RODATA[2]));

        for neg in [
            Pat2bVariant::NegReadUnderE0AfterMerge,
            Pat2bVariant::NegElseReadsWithoutOverwrite,
            Pat2bVariant::NegElseOverwriteEscapesWiderExec,
        ] {
            let neg_w = build_pat2b(wave64, save_op, mov_exec_op, neg);
            assert_refusal_cfg(&neg_w, 3, wave64, "pc pointer read as data");
        }
    }
}

#[test]
fn dead_forward_vgpr_phi_closure_and_controls() {
    const RODATA: [u32; 6] = [
        0xF300_0000,
        0xF300_0001,
        0xF300_0002,
        0xF300_0003,
        0xF300_0004,
        0xF300_0005,
    ];
    const S_CMP_EQ_U32: u32 = 0xBF06_0000;
    const S_CMP_LT_U32: u32 = 0xBF0A_0000;

    // Loop + skip edge merging into an exit block that forms a dead mixed VGPR
    // phi `v44_exit = phi(in(v44), v44_pc)` (and `v45_exit` for PosA):
    // - Outer EXEC E0 = (lane >= 1); skip edge jumps directly to exit_merge under E0.
    // - Loop preheader saves E0 and narrows to E1 = E0 & (lane >= s2).
    // - Loop body computes PC addr in v[44:45] and loads .rodata via global_load_dword.
    // - After the loop, EXEC is restored to E0 before falling into exit_merge.
    #[derive(Clone, Copy)]
    enum Variant {
        PosAZeroUse,
        PosAOverwritten,
        PosBInPlaceLoad,
        NegAReadExitPhi,
        NegBNarrowOverwriteEscapes,
        NegCCrossLaneReaderExitPhi,
    }

    let build = |wave64: bool, variant: Variant| {
        let save_op = if wave64 { 0x24 } else { 0x3C };
        let mov_exec_op = if wave64 { 0x04 } else { 0x03 };
        let in_place = matches!(variant, Variant::PosBInPlaceLoad);
        let mut w = Vec::new();
        // s[42:43] = &RODATA[0]
        w.push(s_getpc_b64(40));
        let pc4 = w.len() as u32 * 4;
        let lit_a = w.len() + 1;
        w.extend([sop2(0x00, 42, 40, 255), 0]); // s42 = s40 + rel
        w.push(sop2(0x04, 43, 41, 0x80)); // s43 = s41 + carry
        // Outer narrowed EXEC E0: lane >= 1
        w.push(0x7D86_0081); // v_cmp_le_u32 vcc, 1, v0
        w.push(sop1(save_op, 16, 106)); // s_and_saveexec_b{32,64} s16/s[16:17], vcc
        // Skip edge when s3 == 0: merges in(v44)/in(v45) with loop-exit v44/v45.
        w.push(S_CMP_EQ_U32 | (0x80 << 8) | 3); // s_cmp_eq_u32 s3, 0
        let br_exit = w.len();
        w.push(0); // s_cbranch_scc1 -> exit_merge

        // Loop preheader: save E0 into s18/s[18:19]; PosB keeps the loop at E0
        // and narrows to E2 inside the conditional in-place load so
        // `resolve_pc_lane_origin` cannot satisfy `global_load_dword` and
        // `dead_outside` must call `collect_dead_phi_closure` with `reads_op == true`.
        if !in_place {
            w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0
            w.push(sop1(save_op, 18, 106));
        }
        w.push(sop1(0x03, 20, 0x80)); // s20 = 0

        // Loop header (v44/v45 uninitialized at entry -> mixed phi with PC addr)
        let hdr = w.len();
        w.push(vop2(0x1A, 44, 0x82, 0)); // v44 = lane * 4
        w.push(vop1(0x01, 45, 0x80)); // v45 = 0
        w.extend(vop3(0x30F, 44, 106, 42, 256 + 44, 0)); // v44 = s42 + v44 (PcLo)
        w.push(vop2(0x28, 45, 43, 45)); // v45 = s43 + v45 + carry (PcHi)
        w.push(vop2(0x1A, 10, 0x82, 0)); // v10 = lane * 4
        if in_place {
            w.push(S_CMP_EQ_U32 | (0x80 << 8) | 20); // s_cmp_eq_u32 s20, 0
            let br_skip_load = w.len();
            w.push(0); // s_cbranch_scc1 -> merge (forms mixed phi with v44_pc)
            w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0
            w.push(sop1(save_op, 18, 106)); // E2 = E0 & (lane >= s2)
            // In-place load (reads_op == true for v44) under narrower E2 flowing
            // into mixed merge, loop-hdr, and exit phis.
            w.extend(global_load(0x0C, 44, 44, NULL, 0));
            w.extend(global_store(10, 44, 0));
            w.push(sop1(mov_exec_op, 126, 18)); // restore E0
            let merge_lbl = w.len();
            w[br_skip_load] = s_cbranch_scc1((merge_lbl - br_skip_load - 1) as i16);
        } else {
            w.extend(global_load(0x0C, 8, 44, NULL, 0));
            w.extend(global_store(10, 8, 0));
        }
        w.push(sop2(0x00, 20, 20, 0x81)); // s20 += 1
        w.push(S_CMP_LT_U32 | (0x82 << 8) | 20); // s_cmp_lt_u32 s20, 2
        let back = w.len();
        w.push(s_cbranch_scc1((hdr as isize - back as isize - 1) as i16));

        // Restore outer EXEC E0 before merging with skip edge.
        if !in_place {
            w.push(sop1(mov_exec_op, 126, 18));
        }

        // Exit merge block (reached by skip edge and loop exit, both under E0).
        let exit_lbl = w.len();
        w[br_exit] = s_cbranch_scc1((exit_lbl - br_exit - 1) as i16);
        match variant {
            Variant::PosAZeroUse | Variant::PosBInPlaceLoad => {}
            Variant::PosAOverwritten => {
                // Dead-old-dst overwrite under non-all-active outer EXEC E0.
                w.push(vop1(0x01, 44, 0x80));
                w.push(vop1(0x01, 45, 0x80));
            }
            Variant::NegAReadExitPhi => {
                w.push(vop1(0x01, 9, 256 + 44));
                w.push(vop2(0x1A, 10, 0x82, 0));
                w.extend(global_store(10, 9, 0));
            }
            Variant::NegBNarrowOverwriteEscapes => {
                // Overwrite under narrower E2 = E0 & (lane == 1), widen back to E0, read v44.
                w.push(0x7D84_0081); // v_cmp_eq_u32 vcc, 1, v0
                w.push(sop1(save_op, 22, 106));
                w.push(vop1(0x01, 44, 0x81));
                w.push(vop1(0x01, 45, 0x82));
                w.push(sop1(mov_exec_op, 126, 22));
                w.push(vop1(0x01, 9, 256 + 44));
                w.push(vop2(0x1A, 10, 0x82, 0));
                w.extend(global_store(10, 9, 0));
            }
            Variant::NegCCrossLaneReaderExitPhi => {
                w.push(vop1(0x02, 22, 256 + 44)); // v_readfirstlane_b32 s22, v44
                w.push(vop1(0x01, 9, 22));
                w.push(vop2(0x1A, 10, 0x82, 0));
                w.extend(global_store(10, 9, 0));
            }
        }
        w.push(S_ENDPGM);
        let rodata = w.len() * 4;
        w[lit_a] = rodata as u32 - pc4;
        w.extend(RODATA);
        w
    };

    for (label, wave64, variant) in [
        ("pc_rel_g215_pos_a_zero_w32", false, Variant::PosAZeroUse),
        ("pc_rel_g215_pos_a_zero_w64", true, Variant::PosAZeroUse),
        ("pc_rel_g215_pos_a_ow_w32", false, Variant::PosAOverwritten),
        ("pc_rel_g215_pos_a_ow_w64", true, Variant::PosAOverwritten),
        (
            "pc_rel_g215_pos_b_inplace_w32",
            false,
            Variant::PosBInPlaceLoad,
        ),
        (
            "pc_rel_g215_pos_b_inplace_w64",
            true,
            Variant::PosBInPlaceLoad,
        ),
    ] {
        let words = build(wave64, variant);
        let (module, mem) = run_compute_wave_cfg(
            label,
            &words,
            &[OUT as u32, (OUT >> 32) as u32, 2, 1],
            4,
            wave64,
        );
        validate_vulkan_spirv(label, &module.words);
        assert_eq!(private_var_count(&module), 1, "{label}: dynamic rodata");
        for lane in 0..2u64 {
            assert_eq!(
                mem.get(&(OUT + 4 * lane)),
                None,
                "{label} lane {lane} inactive"
            );
        }
        for lane in 2..4u64 {
            assert_eq!(
                mem.get(&(OUT + 4 * lane)).copied(),
                Some(RODATA[lane as usize]),
                "{label} lane {lane}"
            );
        }
    }

    for neg in [
        Variant::NegAReadExitPhi,
        Variant::NegBNarrowOverwriteEscapes,
        Variant::NegCCrossLaneReaderExitPhi,
    ] {
        for wave64 in [false, true] {
            let words = build(wave64, neg);
            assert_refusal_cfg(&words, 4, wave64, "pc pointer read as data");
        }
    }
}

/// A guarded block holds a PC pointer in `v2` under a narrowed mask and then
/// marks the enclosing saved mask with `v4 = -1`. `v_cmpx_eq_u32 -1, v4`
/// leaves exactly the marked lanes, so the write to `v2` under it overwrites
/// every pointer, which only the sentinel shows.
#[derive(Clone, Copy, Default)]
struct SentinelKill {
    /// The value the guarded block marks with, if not the tested `-1`.
    mark: Option<u32>,
    /// Narrow the mask once more before marking, so lane 1 goes unmarked.
    narrow_mark: bool,
    /// Test with `v_cmpx_ne_u32`.
    test_ne: bool,
    /// Read `v2` under the tested mask before overwriting it.
    read_first: bool,
    /// Leave `v2` alone under the tested mask.
    no_write: bool,
    /// Inserted between the test and the branch over the write.
    after_test: Option<u32>,
    /// Inserted between that branch and the write.
    before_write: Option<u32>,
}

impl SentinelKill {
    /// The program and the `s_getpc_b64` literal its rodata offset counts from.
    fn words(self, rodata: &[u32]) -> (Vec<u32>, u32) {
        let mut w = Vec::new();
        w.extend([0x7E04_02FF, 0xDEAD_AAAA]); // v2 = v_prev
        w.extend([0x7E10_02FF, 0xDEAD_BBBB]); // v8 = load sentinel
        w.push(s_getpc_b64(4));
        let pc = (w.len() * 4) as u32;
        let literal = w.len() + 1;
        w.extend([0x8006_FF04, 0]); // s6 = &rodata[0]
        w.push(0x8207_8005); // s7 = hi
        w.push(vop1(0x01, 4, 0x80)); // v4 = 0 under T (all lanes)
        w.push(0x7D86_0081); // vcc = (1 <= v0), S = {1, 2, 3}
        w.push(0xBE90_246A); // s_and_saveexec_b64 s[16:17], vcc
        let outer = w.len();
        w.push(0xBF88_0000); // s_cbranch_execz .L_test
        w.push(vop2(0x1B, 1, 0x81, 0)); // v1 = v0 & 1
        w.push(0x7D84_0281); // vcc = (v1 == 1), U = {1, 3}
        w.push(0xBE92_246A); // s_and_saveexec_b64 s[18:19], vcc
        let inner = w.len();
        w.push(0xBF88_0000); // s_cbranch_execz .L_mark
        w.push(vop1(0x01, 2, 6)); // v2 = s6 (PC lo)
        w.push(vop1(0x01, 3, 7)); // v3 = s7 (PC hi)
        w.extend(global_load(0x0C, 8, 2, NULL, 0)); // v8 = rodata[0]
        w[inner] |= (w.len() - inner - 1) as u32;
        w.push(0xBEFE_0412); // .L_mark: s_mov_b64 exec, s[18:19] (S)
        if self.narrow_mark {
            w.push(vop2(0x1B, 5, 0x82, 0)); // v5 = v0 & 2
            w.push(0x7D84_0A82); // vcc = (v5 == 2) = {2, 3}
            w.push(0xBE94_246A); // s_and_saveexec_b64 s[20:21], vcc
        }
        w.push(vop1(0x01, 4, self.mark.unwrap_or(0xC1))); // v4 = -1
        w[outer] |= (w.len() - outer - 1) as u32;
        w.push(0xBEFE_0410); // .L_test: s_mov_b64 exec, s[16:17] (T)
        // v_cmpx_{eq,ne}_u32 -1, v4
        w.push(if self.test_ne {
            0x7DAA_08C1
        } else {
            0x7DA4_08C1
        });
        w.extend(self.after_test);
        let test = w.len();
        w.push(0xBF88_0000); // s_cbranch_execz .L_join
        w.extend(self.before_write);
        if self.read_first {
            w.push(vop1(0x01, 9, 256 + 2)); // v9 = v2
        }
        if !self.no_write {
            w.push(vop2(0x25, 2, 0xC0, 0)); // v2 = 64 + v0
        }
        w[test] |= (w.len() - test - 1) as u32;
        w.push(0xBEFE_0410); // .L_join: s_mov_b64 exec, s[16:17]
        w.push(vop2(0x1A, 10, 0x83, 0)); // v10 = tid * 8
        w.extend(global_store(10, 2, 0));
        w.extend([0xDC70_8004, (8 << 8) | 10]);
        w.push(S_ENDPGM);
        w[literal] = (w.len() * 4) as u32 - pc;
        w.extend(rodata);
        (w, pc)
    }
}

#[test]
fn sentinel_tested_overwrite_kills_the_pc_pointer() {
    const RODATA: [u32; 4] = [0xC300_0000, 0xC300_0001, 0xC300_0002, 0xC300_0003];
    for wave64 in [false, true] {
        let (words, pc) = SentinelKill::default().words(&RODATA);
        let name = if wave64 {
            "pc_rel_sentinel_kill_w64"
        } else {
            "pc_rel_sentinel_kill_w32"
        };
        let (module, mem) =
            run_compute_wave_cfg(name, &words, &[OUT as u32, (OUT >> 32) as u32], 4, wave64);
        assert_no_pc_const_in_select_old_dst(&module.words, pc);
        for lane in 0..4u32 {
            let base = OUT + 8 * u64::from(lane);
            let v2 = if lane == 0 { 0xDEAD_AAAA } else { 64 + lane };
            let v8 = if lane % 2 == 1 {
                RODATA[0]
            } else {
                0xDEAD_BBBB
            };
            assert_eq!(mem[&base], v2, "wave64={wave64} lane {lane} v2");
            assert_eq!(mem[&(base + 4)], v8, "wave64={wave64} lane {lane} v8");
        }
    }
}

#[test]
fn sentinel_kill_stays_refused_unless_it_covers_every_pointer_lane() {
    let base = SentinelKill::default();
    for (case, variant) in [
        (
            "another mark",
            SentinelKill {
                mark: Some(0x85),
                ..base
            },
        ),
        (
            "narrow mark",
            SentinelKill {
                narrow_mark: true,
                ..base
            },
        ),
        (
            "not an equality",
            SentinelKill {
                test_ne: true,
                ..base
            },
        ),
        (
            "read before the write",
            SentinelKill {
                read_first: true,
                ..base
            },
        ),
        (
            "no write",
            SentinelKill {
                no_write: true,
                ..base
            },
        ),
    ] {
        let (words, _) = variant.words(&[0; 4]);
        for wave64 in [false, true] {
            eprintln!("{case} wave64={wave64}");
            assert_refusal_cfg(&words, 2, wave64, "pc pointer read as data");
        }
    }
}

/// The mask a sentinel test leaves covers the pointer lanes as a whole: a
/// rewrite of either half before its use keeps the refusal.
#[test]
fn sentinel_kill_stays_refused_after_a_half_of_exec_is_rewritten() {
    // s_mov_b32 exec_lo, 0 and s_mov_b32 exec_hi, 0.
    for (half, code, waves) in [("lo", 126, &[false, true][..]), ("hi", 127, &[true][..])] {
        let write = Some(s_mov_const(code, 128));
        for (place, variant) in [
            (
                "after the test",
                SentinelKill {
                    after_test: write,
                    ..SentinelKill::default()
                },
            ),
            (
                "before the write",
                SentinelKill {
                    before_write: write,
                    ..SentinelKill::default()
                },
            ),
        ] {
            let (words, _) = variant.words(&[0; 4]);
            for &wave64 in waves {
                eprintln!("{half} {place} wave64={wave64}");
                assert_refusal_cfg(&words, 2, wave64, "pc pointer read as data");
            }
        }
    }
}
