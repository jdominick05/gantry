//! Regression tests and size measurements for helper deduplication and bounds outlining.

use super::root::{global_store, root_interp, s_mov_const, v_mov_const, v_mov_sgpr};
use super::*;
use crate::spirv::{HeapBinding, HeapKind};
use std::collections::HashMap;
use std::process::Command;

const fn mimg_word0_op(opcode: u32, dim: u32, dmask: u32, unorm: bool) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8) | if unorm { 1 << 12 } else { 0 }
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8, sampler: u8) -> u32 {
    (vaddr as u32)
        | ((vdata as u32) << 8)
        | (((rsrc as u32) >> 2) << 16)
        | (((sampler as u32) >> 2) << 21)
}

fn mov_lit(w: &mut Vec<u32>, vreg: u32, lit: u32) {
    w.extend([(0b0111_111 << 25) | (vreg << 17) | (1 << 9) | 0xFF, lit]);
}

fn op_count(insts: &[(u32, &[u32])], opcode: u32) -> usize {
    insts.iter().filter(|(op, _)| *op == opcode).count()
}

fn validate_vulkan_spirv(label: &str, words: &[u32]) {
    let Ok(output) = Command::new("spirv-val").arg("--version").output() else {
        return;
    };
    if !output.status.success() {
        return;
    }
    let tmp =
        std::env::temp_dir().join(format!("gantry_dedup_{}_{}.spv", label, std::process::id()));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&tmp, &bytes).expect("write temp spirv");
    let res = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&tmp)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        res.status.success(),
        "{label}: spirv-val failed:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
}

fn sample_2d_16_module() -> SpirvModule {
    // 16 identical-signature 2D `image_sample_l` sites with distinct coords/outputs.
    let mut cw = Vec::new();
    mov_lit(&mut cw, 2, 0.0f32.to_bits()); // lod = 0.0
    for i in 0..16u32 {
        let u = (i as f32 + 0.5) / 16.0;
        mov_lit(&mut cw, 0, u.to_bits());
        mov_lit(&mut cw, 1, u.to_bits());
        cw.extend([
            mimg_word0_op(0x024, 1, 0xF, false), // image_sample_l dim:2D
            mimg_word1(4, 0, 0, 8),
        ]);
    }
    cw.push(0xBF81_0000);
    emit_compute(&build(&cw, false), &no_io(), 12, [1, 1, 1]).expect("emit 16x image_sample_l")
}

fn sample_2d_mixed_module() -> SpirvModule {
    // Mix of identical and distinct signatures:
    // - 2x image_sample_l (2D, unorm=false, dmask=0xF) -> share 1
    // - 1x image_sample_l (2D, unorm=false, dmask=0x5) -> share with above (dmask unused in helper)
    // - 1x image_sample_l (2D, unorm=true)            -> distinct (unorm differs)
    // - 1x image_gather4 (2D, dmask=0x1)              -> distinct (gather_comp=0)
    // - 1x image_gather4 (2D, dmask=0x2)              -> distinct (gather_comp=1)
    // - 1x image_gather4 (2D, dmask=0x1)              -> share with first gather4
    // - 1x image_gather4_o (2D, dmask=0x1, off=(1,1)) -> distinct (const_off=(1,1,0))
    // - 1x image_gather4_o (2D, dmask=0x1, off=(2,0)) -> distinct (const_off=(2,0,0))
    // - 1x image_gather4_o (2D, dmask=0x1, off=(1,1)) -> share with first gather4_o
    let mut cw = Vec::new();
    mov_lit(&mut cw, 0, 0.25f32.to_bits());
    mov_lit(&mut cw, 1, 0.5f32.to_bits());
    mov_lit(&mut cw, 2, 0.0f32.to_bits());
    // 2x plain image_sample_l dmask:0xF + 1x dmask:0x5
    for dmask in [0xFu32, 0xFu32, 0x5u32] {
        cw.extend([
            mimg_word0_op(0x024, 1, dmask, false),
            mimg_word1(4, 0, 0, 8),
        ]);
    }
    // 1x unorm image_sample_l
    cw.extend([mimg_word0_op(0x024, 1, 0xF, true), mimg_word1(4, 0, 0, 8)]);
    // 2x gather4 R (dmask 0x1), 1x gather4 G (dmask 0x2)
    for dmask in [0x1u32, 0x2u32, 0x1u32] {
        cw.extend([
            mimg_word0_op(0x040, 1, dmask, false),
            mimg_word1(4, 0, 0, 8),
        ]);
    }
    // gather4_o (0x050): off=(1,1), off=(2,0), off=(1,1)
    for packed in [0x0101u32, 0x0002u32, 0x0101u32] {
        mov_lit(&mut cw, 10, packed);
        mov_lit(&mut cw, 11, 0.25f32.to_bits());
        mov_lit(&mut cw, 12, 0.5f32.to_bits());
        cw.extend([mimg_word0_op(0x050, 1, 0x1, false), mimg_word1(4, 10, 0, 8)]);
    }
    cw.push(0xBF81_0000);
    emit_compute(&build(&cw, false), &no_io(), 16, [1, 1, 1]).expect("emit mixed samples")
}

fn cube_sample_16_module() -> SpirvModule {
    // 16 identical-signature Cube `image_sample_l` sites.
    let mut cw = Vec::new();
    mov_lit(&mut cw, 0, 0.25f32.to_bits());
    mov_lit(&mut cw, 1, 0.5f32.to_bits());
    mov_lit(&mut cw, 2, 0.0f32.to_bits());
    mov_lit(&mut cw, 3, 0.0f32.to_bits());
    for _ in 0..16 {
        cw.extend([
            mimg_word0_op(0x024, 3, 0xF, false), // image_sample_l dim:Cube
            mimg_word1(4, 0, 0, 8),
        ]);
    }
    cw.push(0xBF81_0000);
    emit_compute(&build(&cw, false), &no_io(), 12, [1, 1, 1]).expect("emit 16x cube sample")
}

fn mubuf_16_module() -> SpirvModule {
    // 16 buffer_load_dword + 16 buffer_store_dword sites (mix of aligned and unaligned imms).
    let mut cw = Vec::new();
    mov_lit(&mut cw, 0, 0);
    for i in 0..16u32 {
        let imm = (i * 4) + if i % 4 == 1 { 2 } else { 0 };
        // buffer_load_dword v1, v0, s[0:3], null offen offset:imm
        cw.extend([0xE030_1000 | imm, 0x7D00_0100]);
        // buffer_store_dword v1, v0, s[0:3], null offen offset:imm
        cw.extend([0xE070_1000 | imm, 0x7D00_0100]);
    }
    cw.push(0xBF81_0000);
    emit_compute(&build(&cw, false), &no_io(), 4, [1, 1, 1]).expect("emit 16x mubuf load/store")
}

fn heap_x16_module() -> SpirvModule {
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("layout");
    let bindings = vec![
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (20, SgprBinding::TableLo { field: 2, range: 0 }),
        (21, SgprBinding::TableHi { field: 2, range: 0 }),
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
    ];
    let mut cw = Vec::new();
    cw.push(s_mov_const(9, 128));
    // s_load_dwordx16 s[32:47], s[8:9], null offset:0
    cw.extend([0xF400_0000 | (4 << 18) | (32 << 6) | (8 >> 1), 0xFA00_0000]);
    cw.push(v_mov_const(0, 128));
    for j in 0..16u32 {
        cw.push(v_mov_sgpr(1, 32 + j));
        cw.extend(global_store(0, 1, 20, 4 * j));
    }
    cw.push(0xBF81_0000);
    emit_compute_root(&build(&cw, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit heap s_load_dwordx16")
}

#[test]
fn measure_dedup_and_outline() {
    let s16 = sample_2d_16_module();
    let s16_insts = instructions(&s16.words);
    validate_vulkan_spirv("sample_2d_16", &s16.words);
    assert_eq!(
        op_count(&s16_insts, OP_FUNCTION),
        2,
        "16 identical 2D sample sites share 1 helper + main"
    );
    let s16_calls = function_calls(&s16_insts);
    assert_eq!(s16_calls.len(), 16, "16 calls to the shared sample helper");
    assert!(
        s16_calls.iter().all(|c| c[2] == s16_calls[0][2]),
        "all 16 calls target the exact same OpFunction"
    );
    eprintln!(
        "sample_2d_16: words={} funcs={}",
        s16.words.len(),
        op_count(&s16_insts, OP_FUNCTION)
    );

    let smix = sample_2d_mixed_module();
    let smix_insts = instructions(&smix.words);
    validate_vulkan_spirv("sample_2d_mixed", &smix.words);
    assert_eq!(
        op_count(&smix_insts, OP_FUNCTION),
        7,
        "6 distinct semantic signatures + main"
    );
    let smix_calls = function_calls(&smix_insts);
    assert_eq!(smix_calls.len(), 10, "10 sample/gather4 calls");
    // Sites 0, 1, 2 (image_sample_l unorm=false, dmask 0xF/0xF/0x5) share 1 helper.
    assert_eq!(smix_calls[0][2], smix_calls[1][2]);
    assert_eq!(smix_calls[0][2], smix_calls[2][2]);
    // Site 3 (unorm=true) is distinct.
    assert_ne!(smix_calls[3][2], smix_calls[0][2]);
    // Sites 4, 6 (gather4 R) share 1 helper; site 5 (gather4 G) is distinct.
    assert_eq!(smix_calls[4][2], smix_calls[6][2]);
    assert_ne!(smix_calls[5][2], smix_calls[4][2]);
    // Sites 7, 9 (gather4_o off=(1,1)) share 1 helper; site 8 (off=(2,0)) is distinct.
    assert_eq!(smix_calls[7][2], smix_calls[9][2]);
    assert_ne!(smix_calls[8][2], smix_calls[7][2]);
    eprintln!(
        "sample_2d_mixed: words={} funcs={}",
        smix.words.len(),
        op_count(&smix_insts, OP_FUNCTION)
    );

    let c16 = cube_sample_16_module();
    let c16_insts = instructions(&c16.words);
    validate_vulkan_spirv("cube_sample_16", &c16.words);
    assert_eq!(
        op_count(&c16_insts, OP_FUNCTION),
        2,
        "16 identical cube sample sites share 1 helper + main"
    );
    let c16_calls = function_calls(&c16_insts);
    assert_eq!(c16_calls.len(), 16, "16 calls to the shared cube helper");
    assert!(
        c16_calls.iter().all(|c| c[2] == c16_calls[0][2]),
        "all 16 cube calls target the exact same OpFunction"
    );
    eprintln!(
        "cube_sample_16: words={} funcs={}",
        c16.words.len(),
        op_count(&c16_insts, OP_FUNCTION)
    );

    let m16 = mubuf_16_module();
    let m16_insts = instructions(&m16.words);
    validate_vulkan_spirv("mubuf_16", &m16.words);
    assert_eq!(
        op_count(&m16_insts, OP_FUNCTION),
        4,
        "mubuf_bounds, guarded_load, guarded_store, and main"
    );
    let bool_ty = bool_type_id(&m16_insts);
    let bounds_calls: Vec<&[u32]> = function_calls(&m16_insts)
        .into_iter()
        .filter(|c| c[0] == bool_ty)
        .collect();
    assert_eq!(bounds_calls.len(), 32, "32 calls to mubuf_bounds");
    assert!(
        bounds_calls.iter().all(|c| c[2] == bounds_calls[0][2]),
        "all 32 MUBUF sites share 1 mubuf_bounds helper"
    );
    eprintln!(
        "mubuf_16: words={} funcs={}",
        m16.words.len(),
        op_count(&m16_insts, OP_FUNCTION)
    );

    let hx16 = heap_x16_module();
    let hx16_insts = instructions(&hx16.words);
    validate_vulkan_spirv("heap_x16", &hx16.words);
    assert_eq!(
        op_count(&hx16_insts, OP_FUNCTION),
        2,
        "smem_heap_load_dword + main"
    );
    let hx16_calls = function_calls(&hx16_insts);
    assert_eq!(hx16_calls.len(), 16, "16 calls for s_load_dwordx16");
    assert!(
        hx16_calls.iter().all(|c| c[2] == hx16_calls[0][2]),
        "all 16 dword loads share 1 heap_load_dword helper"
    );

    // Semantic check: run the outlined s_load_dwordx16 via root_interp with
    // a 40-byte heap (10 dwords valid, 6 dwords OOB zeroed).
    let heap_base: u64 = 0x0000_0001_0000_1000;
    let out_base: u64 = 0x0000_0002_0000_8000;
    let mem: HashMap<u64, u32> = (0..10u64)
        .map(|d| (heap_base + 4 * d, 0x5A00 + d as u32))
        .collect();
    let mut env = root_interp::Env {
        push: vec![
            heap_base as u32,
            (heap_base >> 32) as u32,
            40, // 10 dwords in bounds
            0,
            0,
            0,
            out_base as u32,
            (out_base >> 32) as u32,
        ],
        memory: mem,
        ..Default::default()
    };
    root_interp::run(&hx16.words, &mut env);
    for d in 0..16u64 {
        let expected = if d < 10 { 0x5A00 + d as u32 } else { 0 };
        assert_eq!(
            env.memory.get(&(out_base + 4 * d)).copied(),
            Some(expected),
            "heap_x16 dword {d} mismatch"
        );
    }
    eprintln!(
        "heap_x16: words={} funcs={}",
        hx16.words.len(),
        op_count(&hx16_insts, OP_FUNCTION)
    );
}
