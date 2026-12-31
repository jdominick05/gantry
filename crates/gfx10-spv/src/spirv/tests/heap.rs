//! RFC 0013 G1: heap roots (`RootShape::Heap`, `SgprBinding::Heap`) and the
//! guarded per-dword SMEM read through them.
//!
//! The checks are values, not shapes. Each emitted module is run by the small
//! SPIR-V interpreter in `root.rs` and its stored dwords are compared with an
//! independent CPU model of RFC 0013 section 7.2 (the byte window
//! `[offset, offset + 4 * dwords)` against the field's size, per dword), and
//! every physical address the module loaded is checked to be the heap's own
//! base or a dword that lies inside the field's size: a zero or empty heap
//! field skips the physical load via the wave-uniform outer branch, while a
//! bound heap keeps per-dword bounds/wrap checks branchless via a safe-address
//! select so Lavapipe masked-load lowering never dereferences unmapped memory.
//! Refusals are asserted by their `Unsupported { what }` names.

use super::root::{
    global_store, root_interp, root_refusal, s_load_soffset, s_mov_const, s_mov_sgpr, v_mov_const,
    v_mov_sgpr,
};
use super::*;
use crate::spirv::root::PushSource;
use crate::spirv::{HeapBinding, HeapKind};
use std::collections::HashMap;

/// The heap's address: the high dword is nonzero so a pair built from the
/// field's two halves is what the loads use, not a 32-bit value.
const HEAP_BASE: u64 = 0x0000_0001_0000_1000;
/// Bytes of memory the host guarantees behind the base (eight 32-byte records).
const BACKING: u64 = 256;
const OUT: u64 = 0x0000_0002_0000_8000;
const NULL: u32 = crate::gfx10::NULL as u32;

/// Record `i`, dword `j` is `0xA000 + 16 * i + j`, as RFC 0013 section 15 says.
fn heap_word(dword: u64) -> u32 {
    0xA000 + 16 * (dword / 8) as u32 + (dword % 8) as u32
}

fn heap_memory() -> HashMap<u64, u32> {
    (0..BACKING / 4)
        .map(|d| (HEAP_BASE + 4 * d, heap_word(d)))
        .collect()
}

/// `s_load_dword{,x2,x4,x8,x16} s[sdata:..], s[sbase:sbase+1], soffset offset:imm`.
fn smem(op: u32, sdata: u32, sbase: u32, soffset: u32, imm: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
    ]
}

/// The independent model of section 7.2: dword `i` of a read at `imm + soffset`
/// is the heap's word when its four bytes end inside `size`, zero otherwise,
/// and every dword is zero for a negative immediate.
fn reference(imm: i32, soffset: Option<u32>, dwords: usize, size: u64) -> Vec<u32> {
    (0..dwords as u64)
        .map(|i| {
            if imm < 0 {
                return 0;
            }
            let offset = u64::from((imm as u32) & !3) + u64::from(soffset.unwrap_or(0) & !3);
            let at = offset + 4 * i;
            if at + 4 <= size { heap_word(at / 4) } else { 0 }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// One user-data SGPR (`s8`), the pair's high SGPR set by the program.
    Ptr32,
    /// Two (`s8`, `s9`), the pair used as bound.
    LoHi,
}

struct Run {
    values: Vec<u32>,
    loads: Vec<u64>,
}

fn heap_root() -> RootBlock {
    RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .expect("layout")
}

fn heap_bindings(form: Form) -> Vec<(u8, SgprBinding)> {
    let mut bindings = vec![
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (20, SgprBinding::TableLo { field: 2, range: 0 }),
        (21, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    match form {
        Form::Ptr32 => bindings.push((8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))),
        Form::LoHi => {
            bindings.push((8, SgprBinding::Heap(HeapBinding::Lo { field: 0 })));
            bindings.push((9, SgprBinding::Heap(HeapBinding::Hi { field: 0 })));
        }
    }
    bindings
}

/// `s_load_dword* s[32:..], s[8:9], <soffset s16 | null> offset:imm`, then each
/// loaded dword stored to the output table.
fn load_words(form: Form, op: u32, dwords: usize, imm: i32, use_soffset: bool) -> Vec<u32> {
    let mut words = Vec::new();
    if form == Form::Ptr32 {
        words.push(s_mov_const(9, 128)); // the pair's high dword: constant 0
    }
    words.extend(smem(op, 32, 8, if use_soffset { 16 } else { NULL }, imm));
    words.push(v_mov_const(0, 128));
    for j in 0..dwords as u32 {
        words.push(v_mov_sgpr(1, 32 + j));
        words.extend(global_store(0, 1, 20, 4 * j));
    }
    words.push(0xBF81_0000);
    words
}

fn run_load(form: Form, op: u32, dwords: usize, imm: i32, soffset: Option<u32>, size: u32) -> Run {
    let program = build(&load_words(form, op, dwords, imm, soffset.is_some()), false);
    let module = emit_compute_root(
        &program,
        &no_io(),
        &heap_root(),
        &heap_bindings(form),
        [1, 1, 1],
        0,
    )
    .unwrap_or_else(|e| panic!("emit {form:?} op {op} imm {imm} soffset {soffset:?}: {e:?}"));
    // The module depends on the form, the opcode, `imm` and whether
    // `soffset` is the `s16` register or null; the soffset value and the
    // field size are root values the interpreter reads, not module words.
    dump_module(
        &format!(
            "heap_load_{form:?}_{op}_imm{imm}_{}",
            if soffset.is_some() { "soffset" } else { "null" }
        ),
        &module.words,
    );
    let mut env = root_interp::Env {
        // The field: address low, address high (stride zero), size, zero; the
        // root constant; the output table.
        push: vec![
            HEAP_BASE as u32,
            (HEAP_BASE >> 32) as u32,
            size,
            0,
            soffset.unwrap_or(0),
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ],
        memory: heap_memory(),
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    let values = (0..dwords as u64)
        .map(|j| env.memory[&(OUT + 4 * j)])
        .collect();
    Run {
        values,
        loads: env.loads,
    }
}

/// Every loaded address is the heap's base or a dword that ends inside `size`,
/// and lies in the heap backing memory.
fn assert_loads_in_heap(run: &Run, size: u32, what: &str) {
    for &address in &run.loads {
        assert!(
            address == HEAP_BASE
                || (address >= HEAP_BASE && address + 4 <= HEAP_BASE + u64::from(size)),
            "{what}: loaded {address:#x} outside the heap [{HEAP_BASE:#x}, +{size})"
        );
        assert!(
            (HEAP_BASE..HEAP_BASE + BACKING).contains(&address),
            "{what}: loaded {address:#x} outside the backing memory"
        );
    }
}

/// One descriptor fetched by many instructions is loaded once, in the entry block, with the same
/// values as before; a fetch at another offset, or by few instructions, stays where it is.
#[test]
fn a_descriptor_that_many_instructions_fetch_is_loaded_once() {
    const FETCHES: u32 = 12;
    let mut words = vec![s_mov_const(9, 128), v_mov_const(0, 128)];
    for i in 0..FETCHES {
        words.extend(smem(2, 32, 8, NULL, 32));
        for j in 0..4 {
            words.push(v_mov_sgpr(1, 32 + j));
            words.extend(global_store(0, 1, 20, 16 * i + 4 * j));
        }
    }
    words.extend(smem(2, 32, 8, NULL, 64));
    for j in 0..4 {
        words.push(v_mov_sgpr(1, 32 + j));
        words.extend(global_store(0, 1, 20, 16 * FETCHES + 4 * j));
    }
    words.push(0xBF81_0000);
    let module = emit_compute_root(
        &build(&words, false),
        &no_io(),
        &heap_root(),
        &heap_bindings(Form::Ptr32),
        [1, 1, 1],
        0,
    )
    .expect("emit");
    validate_vulkan_spirv("heap_shared_fetch", &module.words);
    for size in [0u32, 44, 72, 256] {
        let mut env = root_interp::Env {
            push: vec![
                HEAP_BASE as u32,
                (HEAP_BASE >> 32) as u32,
                size,
                0,
                0,
                0,
                OUT as u32,
                (OUT >> 32) as u32,
            ],
            memory: heap_memory(),
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        for i in 0..=FETCHES {
            let got: Vec<u32> = (0..4u64)
                .map(|j| env.memory[&(OUT + 16 * u64::from(i) + 4 * j)])
                .collect();
            let imm = if i == FETCHES { 64 } else { 32 };
            let want = reference(imm, None, 4, u64::from(size));
            assert_eq!(got, want, "fetch {i} with {size} bytes");
        }
        assert!(env.loads.len() <= 8, "{} loads", env.loads.len());
        let run = Run {
            values: Vec::new(),
            loads: env.loads,
        };
        assert_loads_in_heap(&run, size, "shared fetch");
    }
}

const WIDTHS: [(u32, usize); 5] = [(0, 1), (1, 2), (2, 4), (3, 8), (4, 16)];

#[test]
fn heap_read_returns_the_record_and_zero_outside_it() {
    // (op, dwords, immediate, soffset, expected) with a 256-byte field: the
    // RFC's readbacks, written out.
    let record = |index: u32, count: u32| -> Vec<u32> {
        (0..count).map(|j| 0xA000 + 16 * index + j).collect()
    };
    let cases: Vec<(&str, u32, usize, i32, Option<u32>, Vec<u32>)> = vec![
        ("index 3 x4", 2, 4, 0, Some(3 * 32), record(3, 4)),
        (
            "index 7 x8, the last record",
            3,
            8,
            0,
            Some(7 * 32),
            record(7, 8),
        ),
        (
            "index 7 x16 straddles the end",
            4,
            16,
            0,
            Some(7 * 32),
            [record(7, 8), vec![0; 8]].concat(),
        ),
        ("index 8", 2, 4, 0, Some(8 * 32), vec![0; 4]),
        ("index 1000", 2, 4, 0, Some(1000 * 32), vec![0; 4]),
        (
            "index 0x07FF_FFFF, 4 GiB away",
            2,
            4,
            0,
            Some(0x07FF_FFFF * 32),
            vec![0; 4],
        ),
        ("immediate -4, soffset 0", 2, 4, -4, Some(0), vec![0; 4]),
        ("immediate -4, soffset 4", 2, 4, -4, Some(4), vec![0; 4]),
        ("immediate -4, soffset 8", 2, 4, -4, Some(8), vec![0; 4]),
        ("immediate -4, soffset 256", 2, 4, -4, Some(256), vec![0; 4]),
        ("immediate -2^20", 2, 4, -(1 << 20), Some(0), vec![0; 4]),
        ("immediate -4, no soffset", 2, 4, -4, None, vec![0; 4]),
        (
            "soffset 0x42 reads offset 0x40",
            2,
            4,
            0,
            Some(0x42),
            record(2, 4),
        ),
        ("immediate 32 only", 2, 4, 32, None, record(1, 4)),
        ("immediate 28 + soffset 4", 2, 4, 28, Some(4), record(1, 4)),
        (
            "one dword at the last dword",
            0,
            1,
            252,
            None,
            record(7, 8)[7..].to_vec(),
        ),
        (
            "x2 straddles the last dword",
            1,
            2,
            252,
            None,
            vec![record(7, 8)[7], 0],
        ),
    ];
    for form in [Form::Ptr32, Form::LoHi] {
        for (what, op, dwords, imm, soffset, expected) in &cases {
            let run = run_load(form, *op, *dwords, *imm, *soffset, 256);
            assert_eq!(&run.values, expected, "{form:?}: {what}");
            assert_loads_in_heap(&run, 256, what);
            // The same case against the independent model.
            assert_eq!(
                run.values,
                reference(*imm, *soffset, *dwords, 256),
                "{form:?}: {what} vs the model"
            );
        }
    }
}

#[test]
fn heap_field_with_size_zero_reads_zero_without_leaving_the_heap() {
    for form in [Form::Ptr32, Form::LoHi] {
        for (op, dwords) in WIDTHS {
            let run = run_load(form, op, dwords, 0, Some(0), 0);
            assert_eq!(run.values, vec![0; dwords], "{form:?} x{dwords}");
            // With size 0, the branch guard skips the load entirely and returns zero.
            assert!(
                run.loads.is_empty(),
                "{form:?} x{dwords}: expected no physical loads for size 0, got {:x?}",
                run.loads
            );
        }
    }
}

#[test]
fn smem_heap_load_dword_helper_guards_load_in_branch_and_handles_zero_base() {
    // 1. Structural check + spirv-val --target-env vulkan1.3:
    //    `smem_heap_load_dword_helper` must branch ONLY on the wave-uniform
    //    `heap_valid` parameter (`heap != 0 && size >= 4`), and inside `load`
    //    keep the per-dword `allowed` guard strictly branchless via
    //    `OpSelect(allowed, target, heap)` -> `OpConvertUToPtr` -> `OpLoad` ->
    //    `OpSelect(allowed, loaded, zero)`, merged via `OpPhi`.
    let program = build(&load_words(Form::Ptr32, 2, 4, 0, true), false);
    let module = emit_compute_root(
        &program,
        &no_io(),
        &heap_root(),
        &heap_bindings(Form::Ptr32),
        [1, 1, 1],
        0,
    )
    .expect("emit heap load");
    validate_vulkan_spirv("smem_heap_load_dword_guard", &module.words);

    let insts = instructions(&module.words);
    let entry_fn = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, ops)| ops[1])
        .expect("entry point");

    // Extract the parameters and basic blocks of the non-entry
    // `smem_heap_load_dword_helper` function.
    let mut helper_params: Vec<u32> = Vec::new();
    let mut helper_blocks: Vec<(u32, Vec<(u32, &[u32])>)> = Vec::new();
    let mut in_helper = false;
    let mut cur_label: Option<u32> = None;
    let mut cur_insts: Vec<(u32, &[u32])> = Vec::new();
    for &(op, ops) in &insts {
        if op == OP_FUNCTION {
            if ops[1] != entry_fn {
                in_helper = true;
            }
            continue;
        }
        if !in_helper {
            continue;
        }
        if op == OP_FUNCTION_END {
            if let Some(label) = cur_label.take() {
                helper_blocks.push((label, std::mem::take(&mut cur_insts)));
            }
            break;
        }
        if op == OP_FUNCTION_PARAMETER {
            helper_params.push(ops[1]);
            continue;
        }
        if op == OP_LABEL {
            if let Some(label) = cur_label.take() {
                helper_blocks.push((label, std::mem::take(&mut cur_insts)));
            }
            cur_label = Some(ops[0]);
        } else if cur_label.is_some() {
            cur_insts.push((op, ops));
        }
    }

    assert_eq!(
        helper_params.len(),
        6,
        "expected 6 params (heap, offset, available, in_range, step, heap_valid)"
    );
    let heap_param = helper_params[0];
    let heap_valid_param = helper_params[5];

    assert_eq!(
        helper_blocks.len(),
        4,
        "expected entry, load, out, merge blocks in smem_heap_load_dword_helper"
    );
    let (_entry_lbl, entry_insts) = &helper_blocks[0];
    let (load_lbl, load_insts) = &helper_blocks[1];
    let (out_lbl, out_insts) = &helper_blocks[2];
    let (merge_lbl, merge_insts) = &helper_blocks[3];

    // Entry block: no memory ops, branches conditionally ONLY on wave-uniform
    // `heap_valid_param` to (load_lbl, out_lbl) with selection merge at merge_lbl.
    assert!(
        !entry_insts
            .iter()
            .any(|(op, _)| *op == OP_CONVERT_U_TO_PTR || *op == OP_LOAD),
        "entry block must not execute OpConvertUToPtr or OpLoad"
    );
    let sel_merge = entry_insts
        .iter()
        .find(|(op, _)| *op == OP_SELECTION_MERGE)
        .expect("OpSelectionMerge in entry");
    assert_eq!(sel_merge.1[0], *merge_lbl);
    let branch_cond = entry_insts.last().expect("entry terminator");
    assert_eq!(branch_cond.0, OP_BRANCH_CONDITIONAL);
    assert_eq!(
        branch_cond.1[0], heap_valid_param,
        "outer branch must test only the wave-uniform heap_valid parameter"
    );
    assert_eq!(branch_cond.1[1], *load_lbl);
    assert_eq!(branch_cond.1[2], *out_lbl);

    // Load block: branchless per-dword guard `allowed` (distinct from
    // `heap_valid_param`), safe-address OpSelect(allowed, target, heap) ->
    // OpConvertUToPtr -> OpLoad -> result OpSelect(allowed, loaded, zero) ->
    // OpBranch(merge).
    let selects: Vec<&(u32, &[u32])> = load_insts
        .iter()
        .filter(|(op, _)| *op == OP_SELECT)
        .collect();
    assert_eq!(
        selects.len(),
        2,
        "expected address OpSelect and value OpSelect inside load block"
    );
    let addr_select = selects[0];
    let val_select = selects[1];
    let allowed_id = addr_select.1[2];
    assert_ne!(
        allowed_id, heap_valid_param,
        "per-dword allowed predicate must not be the outer branch condition"
    );
    assert_eq!(addr_select.1[4], heap_param);
    assert_eq!(val_select.1[2], allowed_id);
    let convert = load_insts
        .iter()
        .find(|(op, _)| *op == OP_CONVERT_U_TO_PTR)
        .expect("OpConvertUToPtr inside load block");
    assert_eq!(convert.1[2], addr_select.1[1]);
    let load = load_insts
        .iter()
        .find(|(op, _)| *op == OP_LOAD)
        .expect("OpLoad inside load block");
    assert_eq!(load.1[2], convert.1[1]);
    assert_eq!(val_select.1[3], load.1[1]);
    assert_eq!(load_insts.last().unwrap().0, OP_BRANCH);
    assert_eq!(load_insts.last().unwrap().1[0], *merge_lbl);

    // Out block: no memory ops, branches straight to merge.
    assert!(
        !out_insts
            .iter()
            .any(|(op, _)| *op == OP_CONVERT_U_TO_PTR || *op == OP_LOAD),
        "out block must not execute OpConvertUToPtr or OpLoad"
    );
    assert_eq!(out_insts.last().unwrap().0, OP_BRANCH);
    assert_eq!(out_insts.last().unwrap().1[0], *merge_lbl);

    // Merge block: OpPhi(val_select from load, zero from out) -> OpReturnValue.
    assert!(
        !merge_insts
            .iter()
            .any(|(op, _)| *op == OP_SELECT || *op == OP_CONVERT_U_TO_PTR || *op == OP_LOAD),
        "merge block must not contain OpSelect, OpConvertUToPtr, or OpLoad"
    );
    let phi = merge_insts
        .iter()
        .find(|(op, _)| *op == OP_PHI)
        .expect("OpPhi in merge block");
    assert_eq!(phi.1[2], val_select.1[1]);
    assert_eq!(phi.1[3], *load_lbl);
    assert_eq!(phi.1[5], *out_lbl);
    assert_eq!(merge_insts.last().unwrap().0, OP_RETURN_VALUE);
    assert_eq!(merge_insts.last().unwrap().1[0], phi.1[1]);

    // 2. Interpreter check: zeroed push field [0, 0, 0, 0], inconsistent
    //    [0, 0, 256, 0], and sub-dword size [HEAP_BASE, 3, 0] must return 0
    //    across both forms and all widths without ever dereferencing memory.
    for form in [Form::Ptr32, Form::LoHi] {
        for (op, dwords) in WIDTHS {
            let prog = build(&load_words(form, op, dwords, 0, true), false);
            let m = emit_compute_root(
                &prog,
                &no_io(),
                &heap_root(),
                &heap_bindings(form),
                [1, 1, 1],
                0,
            )
            .expect("emit zero-base heap load");
            for (label, field) in [
                ("zeroed [0, 0, 0, 0]", [0u32, 0, 0, 0]),
                ("zero base with nonzero size [0, 0, 256, 0]", [0, 0, 256, 0]),
                (
                    "non-zero base with size 3 (< 4)",
                    [HEAP_BASE as u32, (HEAP_BASE >> 32) as u32, 3, 0],
                ),
            ] {
                let mut env = root_interp::Env {
                    push: vec![
                        field[0],
                        field[1],
                        field[2],
                        field[3],
                        0,
                        0,
                        OUT as u32,
                        (OUT >> 32) as u32,
                    ],
                    // Poison address 0 and HEAP_BASE so an unguarded load
                    // would return non-zero and record a physical load.
                    memory: HashMap::from([(0u64, 0xDEAD_BEEF), (HEAP_BASE, 0xCAFE_BABE)]),
                    ..Default::default()
                };
                root_interp::run(&m.words, &mut env);
                let got: Vec<u32> = (0..dwords as u64)
                    .map(|j| env.memory[&(OUT + 4 * j)])
                    .collect();
                assert_eq!(got, vec![0; dwords], "{form:?} x{dwords} {label}");
                assert!(
                    env.loads.is_empty(),
                    "{form:?} x{dwords} {label}: must not dereference any address, got {:x?}",
                    env.loads
                );
            }
        }
    }

    // 3. Wrap-around guard check: a high-half base 0xFFFF_FFFF_FFFF_FFF0 with
    //    size 256 reads the 4 non-wrapping dwords and returns 0 for the 4
    //    dwords that would wrap past u64::MAX into 0..12, redirecting those
    //    loads safely to `wrap_base` via the inner OpSelect.
    let wrap_base: u64 = 0xFFFF_FFFF_FFFF_FFF0;
    let wrap_prog = build(&load_words(Form::LoHi, 3, 8, 0, false), false);
    let wrap_mod = emit_compute_root(
        &wrap_prog,
        &no_io(),
        &heap_root(),
        &heap_bindings(Form::LoHi),
        [1, 1, 1],
        0,
    )
    .expect("emit wrap-around heap load");
    let mut wrap_mem: HashMap<u64, u32> = (0..4u64)
        .map(|d| (wrap_base + 4 * d, 0xC000 + d as u32))
        .collect();
    for d in 0..4u64 {
        wrap_mem.insert(4 * d, 0xBAD0_0000 + d as u32);
    }
    let mut wrap_env = root_interp::Env {
        push: vec![
            wrap_base as u32,
            ((wrap_base >> 32) as u32) & 0xFFFF,
            256,
            0,
            0,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ],
        memory: wrap_mem,
        ..Default::default()
    };
    root_interp::run(&wrap_mod.words, &mut wrap_env);
    let wrap_got: Vec<u32> = (0..8u64).map(|j| wrap_env.memory[&(OUT + 4 * j)]).collect();
    assert_eq!(wrap_got, [0xC000, 0xC001, 0xC002, 0xC003, 0, 0, 0, 0]);
    assert_eq!(
        wrap_env.loads,
        vec![
            wrap_base,
            wrap_base + 4,
            wrap_base + 8,
            wrap_base + 12,
            wrap_base,
            wrap_base,
            wrap_base,
            wrap_base,
        ]
    );
}

#[test]
fn heap_read_matches_the_model_over_a_boundary_grid() {
    let offsets: [Option<u32>; 16] = [
        None,
        Some(0),
        Some(2),
        Some(4),
        Some(28),
        Some(32),
        Some(0x42),
        Some(96),
        Some(224),
        Some(252),
        Some(256),
        Some(1000 * 32),
        Some(0xFFFF_FFE0),
        Some(0xFFFF_FFFC),
        Some(0xFFFF_FFFF),
        Some(0x8000_0000),
    ];
    let immediates = [0, 4, 32, 252, 256, 0xF_FFFC, 2, -4, -(1 << 20), 0xF_FFFF];
    // Sizes around the edges: a whole heap, empty, not a multiple of 4, one
    // dword, one record, one dword short of the end.
    let sizes: [u32; 6] = [256, 0, 100, 4, 32, 252];
    let mut compared = 0usize;
    for form in [Form::Ptr32, Form::LoHi] {
        for (op, dwords) in WIDTHS {
            for &imm in &immediates {
                for &soffset in &offsets {
                    for &size in &sizes {
                        let run = run_load(form, op, dwords, imm, soffset, size);
                        assert_eq!(
                            run.values,
                            reference(imm, soffset, dwords, u64::from(size)),
                            "{form:?} x{dwords} imm {imm} soffset {soffset:?} size {size}"
                        );
                        assert_loads_in_heap(&run, size, "grid");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert_eq!(compared, 2 * 5 * 10 * 16 * 6);
}

#[test]
fn two_heap_roots_use_their_own_fields() {
    // A resource heap (32-byte records) and a sampler heap (16-byte records,
    // 64 bytes) at different addresses; a read through each stays in its own
    // heap and a past-the-end index in one never reaches the other.
    let sampler_base = HEAP_BASE + 0x1000;
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .unwrap();
    assert_eq!(
        root.fields[..2],
        [
            RootField::Heap {
                at: 0,
                kind: HeapKind::Resource
            },
            RootField::Heap {
                at: 4,
                kind: HeapKind::Sampler
            },
        ]
    );
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
        (16, SgprBinding::Constant { field: 2, dword: 0 }),
        (20, SgprBinding::TableLo { field: 3, range: 0 }),
        (21, SgprBinding::TableHi { field: 3, range: 0 }),
    ];
    // s_load_dwordx4 s[32:35], s[8:9], s16 ; s_load_dwordx4 s[36:39], s[10:11], s16
    let mut words = vec![s_mov_const(9, 128), s_mov_const(11, 128)];
    words.extend(smem(2, 32, 8, 16, 0));
    words.extend(smem(2, 36, 10, 16, 0));
    words.push(v_mov_const(0, 128));
    for j in 0..8u32 {
        words.push(v_mov_sgpr(1, 32 + j));
        words.extend(global_store(0, 1, 20, 4 * j));
    }
    words.push(0xBF81_0000);
    let module = emit_compute_root(
        &build(&words, false),
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("emit");
    dump_module("heap_two_roots", &module.words);
    let sampler_word = |d: u64| 0xB000 + d as u32;
    for (soffset, expected) in [
        (
            16u32,
            [
                0xA004, 0xA005, 0xA006, 0xA007, 0xB004, 0xB005, 0xB006, 0xB007,
            ],
        ),
        // Offset 64 is past the 64-byte sampler heap but inside the resource
        // heap: the sampler half reads zero.
        (64, [0xA020, 0xA021, 0xA022, 0xA023, 0, 0, 0, 0]),
        // Offset 256 is past both.
        (256, [0; 8]),
    ] {
        let mut memory = heap_memory();
        memory.extend((0..16).map(|d| (sampler_base + 4 * d, sampler_word(d))));
        let mut env = root_interp::Env {
            push: vec![
                HEAP_BASE as u32,
                (HEAP_BASE >> 32) as u32,
                256,
                0,
                sampler_base as u32,
                (sampler_base >> 32) as u32,
                64,
                0,
                soffset,
                0,
                OUT as u32,
                (OUT >> 32) as u32,
            ],
            memory,
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        let got: Vec<u32> = (0..8).map(|j| env.memory[&(OUT + 4 * j)]).collect();
        assert_eq!(got, expected, "soffset {soffset}");
        for &address in &env.loads {
            let in_resource = address == HEAP_BASE || address + 4 <= HEAP_BASE + 256;
            let in_sampler = address == sampler_base || address + 4 <= sampler_base + 64;
            assert!(
                (in_resource && address < HEAP_BASE + BACKING)
                    || (in_sampler && address >= sampler_base),
                "soffset {soffset}: loaded {address:#x} outside both heaps"
            );
        }
    }
}

#[test]
fn heap_pointer_survives_copies_and_uniform_phis() {
    // s2 = s0 on both arms of a diamond (a uniform phi of the heap pointer),
    // then a load through s[2:3].
    //   s_cmp_eq_u32 s1, 0 ; s_cbranch_scc0 +2 ; s_mov_b32 s2, s0 ; s_branch +1 ;
    //   s_mov_b32 s2, s0 ; s_mov_b32 s3, 0 ; s_load_dwordx4 s[4:7], s[2:3], null offset:32
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(1),
        ],
        false,
    )
    .unwrap();
    let bindings = [
        (0, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1, SgprBinding::Constant { field: 1, dword: 0 }),
        (10, SgprBinding::TableLo { field: 2, range: 0 }),
        (11, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    let mut words = vec![
        0xBF00_8001,
        0xBF84_0002,
        s_mov_sgpr(2, 0),
        0xBF82_0001,
        s_mov_sgpr(2, 0),
        s_mov_const(3, 128),
    ];
    words.extend(smem(2, 4, 2, NULL, 32));
    words.push(v_mov_const(0, 128));
    for j in 0..4u32 {
        words.push(v_mov_sgpr(1, 4 + j));
        words.extend(global_store(0, 1, 10, 4 * j));
    }
    words.push(0xBF81_0000);
    let module = emit_compute_root(
        &build(&words, false),
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("emit");
    dump_module("heap_phi", &module.words);
    for (flag, size, expected) in [
        (0u32, 256u32, [0xA010, 0xA011, 0xA012, 0xA013]),
        (1, 256, [0xA010, 0xA011, 0xA012, 0xA013]),
        (1, 32, [0; 4]),
    ] {
        let mut env = root_interp::Env {
            push: vec![
                HEAP_BASE as u32,
                (HEAP_BASE >> 32) as u32,
                size,
                0,
                flag,
                0,
                OUT as u32,
                (OUT >> 32) as u32,
            ],
            memory: heap_memory(),
            ..Default::default()
        };
        root_interp::run(&module.words, &mut env);
        let got: Vec<u32> = (0..4).map(|j| env.memory[&(OUT + 4 * j)]).collect();
        assert_eq!(got, expected, "flag {flag} size {size}");
    }

    // A phi that meets a heap pointer and a table pointer is not a pointer of
    // either class, and a pointer on a phi is refused as data.
    let mixed_root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Table(2),
        ],
        false,
    )
    .unwrap();
    let mixed_bindings = [
        (0, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1, SgprBinding::Constant { field: 1, dword: 0 }),
        (4, SgprBinding::TablePtr32 { field: 2, range: 0 }),
        (10, SgprBinding::TableLo { field: 2, range: 1 }),
        (11, SgprBinding::TableHi { field: 2, range: 1 }),
    ];
    let mut mixed = words.clone();
    mixed[4] = s_mov_sgpr(2, 4); // one arm copies the table pointer
    let refused = root_refusal(
        &build(&mixed, false),
        &no_io(),
        &mixed_root,
        &mixed_bindings,
    );
    assert!(
        refused == "heap pointer read as data" || refused == "table pointer read as data",
        "mixed phi: {refused}"
    );
}

#[test]
fn heap_pointer_uses_other_than_an_smem_base_are_refused_by_name() {
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(2),
            RootShape::Table(1),
        ],
        false,
    )
    .unwrap();
    let ptr32 = [
        (0, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (1, SgprBinding::Constant { field: 1, dword: 0 }),
        (2, SgprBinding::Constant { field: 1, dword: 1 }),
    ];
    let lo_hi = [
        (0, SgprBinding::Heap(HeapBinding::Lo { field: 0 })),
        (1, SgprBinding::Heap(HeapBinding::Hi { field: 0 })),
        (2, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    let load = |sdata, sbase| smem(2, sdata, sbase, NULL, 0);
    let cases: Vec<(&str, Vec<u32>, &[(u8, SgprBinding)], &str)> = vec![
        (
            "s_add_u32 on the pointer",
            vec![0x8002_8400, 0xBF81_0000], // s_add_u32 s2, s0, 4
            &ptr32,
            "heap pointer arithmetic",
        ),
        (
            "the s_add_u32 / s_addc_u32 pair that adds an index",
            vec![
                0x800A_0100, // s_add_u32 s10, s0, s1
                0xBF81_0000,
            ],
            &ptr32,
            "heap pointer arithmetic",
        ),
        (
            "compare",
            vec![0xBF00_8000, 0xBF81_0000], // s_cmp_eq_u32 s0, 0
            &ptr32,
            "heap pointer arithmetic",
        ),
        (
            "moved to a VGPR",
            vec![v_mov_sgpr(0, 0), 0xBF81_0000],
            &ptr32,
            "heap pointer read as data",
        ),
        (
            "moved to M0",
            vec![s_mov_sgpr(crate::ir::M0 as u32, 0), 0xBF81_0000],
            &ptr32,
            "heap pointer read as data",
        ),
        (
            "moved to VCC",
            vec![s_mov_sgpr(crate::ir::VCC as u32, 0), 0xBF81_0000],
            &ptr32,
            "heap pointer read as data",
        ),
        (
            "an s_buffer_load descriptor",
            vec![
                s_mov_sgpr(4, 0),
                s_mov_const(5, 128),
                s_mov_const(6, 144),
                s_mov_const(7, 128),
                0xF400_0000 | (0x0A << 18) | (8 << 6) | 2,
                (NULL << 25),
                0xBF81_0000,
            ],
            &ptr32,
            "heap pointer read as data",
        ),
        (
            "a register offset that is a heap pointer",
            vec![
                s_mov_sgpr(10, 1),
                s_mov_const(11, 128),
                s_load_soffset(0x02, 4, 10, 0)[0],
                s_load_soffset(0x02, 4, 10, 0)[1],
                0xBF81_0000,
            ],
            &ptr32,
            "heap pointer arithmetic",
        ),
        (
            "the pair's high dword is a root constant",
            vec![
                s_mov_sgpr(10, 0),
                s_mov_sgpr(11, 1),
                load(4, 10)[0],
                load(4, 10)[1],
                0xBF81_0000,
            ],
            &ptr32,
            "heap pointer high word",
        ),
        (
            "the pair's high dword is computed",
            vec![
                s_mov_sgpr(10, 0),
                0x8003_8180 | (11 << 16), // s_add_u32 s11, 0, 1
                load(4, 10)[0],
                load(4, 10)[1],
                0xBF81_0000,
            ],
            &ptr32,
            "heap pointer high word",
        ),
        (
            "the pair's high dword was never written",
            vec![
                s_mov_sgpr(10, 0),
                load(4, 10)[0],
                load(4, 10)[1],
                0xBF81_0000,
            ],
            &ptr32,
            "address component is not defined",
        ),
        (
            "two-SGPR pair whose high dword is a root constant",
            vec![
                s_mov_sgpr(10, 0),
                s_mov_sgpr(11, 2),
                load(4, 10)[0],
                load(4, 10)[1],
                0xBF81_0000,
            ],
            &lo_hi,
            "heap pointer high word",
        ),
        (
            "two-SGPR pair whose high dword is its own low half",
            vec![
                s_mov_sgpr(10, 0),
                s_mov_sgpr(11, 0),
                load(4, 10)[0],
                load(4, 10)[1],
                0xBF81_0000,
            ],
            &lo_hi,
            "heap pointer read as data",
        ),
        (
            "the high SGPR as an SMEM base",
            vec![
                s_mov_sgpr(10, 1),
                s_mov_const(11, 128),
                load(4, 10)[0],
                load(4, 10)[1],
                0xBF81_0000,
            ],
            &lo_hi,
            "heap pointer read as data",
        ),
    ];
    for (label, words, bindings, expected) in cases {
        assert_eq!(
            root_refusal(&build(&words, false), &no_io(), &root, bindings),
            expected,
            "{label}"
        );
    }
}

#[test]
fn heap_root_width_and_kind_are_checked_per_field() {
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Constants(1),
        ],
        false,
    )
    .unwrap();
    let ptr = |field| SgprBinding::Heap(HeapBinding::Ptr32 { field });
    let lo = |field| SgprBinding::Heap(HeapBinding::Lo { field });
    let hi = |field| SgprBinding::Heap(HeapBinding::Hi { field });
    let refusal = |bindings: &[(u8, SgprBinding)]| match root.resolve_bindings(bindings) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        other => panic!("expected a refusal, got {other:?}"),
    };

    // One SGPR, or two as a low and a high half; anything else is a width the
    // layout does not name.
    assert_eq!(refusal(&[(0, ptr(0)), (1, ptr(0))]), "root heap width");
    assert_eq!(refusal(&[(0, ptr(0)), (1, lo(0))]), "root heap width");
    assert_eq!(refusal(&[(0, lo(0))]), "root heap width");
    assert_eq!(refusal(&[(0, hi(0))]), "root heap width");
    assert_eq!(
        refusal(&[(0, lo(0)), (1, hi(0)), (2, hi(0))]),
        "root heap width"
    );
    assert_eq!(
        refusal(&[(0, lo(0)), (1, hi(0)), (2, ptr(0))]),
        "root heap width"
    );
    // The count is per field: a good field does not excuse a bad one.
    assert_eq!(refusal(&[(0, ptr(0)), (1, lo(1))]), "root heap width");
    // A heap binding names a heap field, and no other binding names one.
    assert_eq!(refusal(&[(0, ptr(2))]), "root field kind");
    assert_eq!(refusal(&[(0, ptr(7))]), "root field");
    assert_eq!(
        refusal(&[(0, SgprBinding::Descriptor { field: 0, dword: 0 })]),
        "root field kind"
    );
    assert_eq!(
        refusal(&[(0, SgprBinding::TablePtr32 { field: 1, range: 0 })]),
        "root field kind"
    );
    assert_eq!(
        refusal(&[(0, SgprBinding::Constant { field: 0, dword: 0 })]),
        "root field kind"
    );

    // The sources: a heap field is one `uvec4` member numbered like a root
    // descriptor's, and both heap fields and the constant after them resolve.
    let resolved = root
        .resolve_bindings(&[
            (0, ptr(0)),
            (4, lo(1)),
            (5, hi(1)),
            (6, SgprBinding::Constant { field: 2, dword: 0 }),
        ])
        .expect("resolve");
    assert_eq!(
        resolved,
        vec![
            (0, PushSource::HeapPtr { member_index: 0 }),
            (4, PushSource::HeapPtr { member_index: 1 }),
            (5, PushSource::HeapHi { member_index: 1 }),
            (6, PushSource::Scalar { member_index: 2 }),
        ]
    );
    // A heap field with no binding is accepted (the program never reads it).
    assert_eq!(root.resolve_bindings(&[]).expect("unbound"), vec![]);
}

#[test]
fn heap_root_layout_places_a_uvec4_and_counts_its_dwords() {
    // RFC 0013 section 14's boundary shapes on a 128-byte (32-dword) block.
    let both = RootBlock::layout(
        &[
            RootShape::Constants(24),
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
        ],
        false,
    )
    .unwrap();
    assert_eq!(
        both.fields,
        vec![
            RootField::Constants { at: 0, count: 24 },
            RootField::Heap {
                at: 24,
                kind: HeapKind::Resource
            },
            RootField::Heap {
                at: 28,
                kind: HeapKind::Sampler
            },
        ]
    );
    assert_eq!(both.dwords, 32);
    let members = both.members();
    assert_eq!(members.len(), 26);
    assert_eq!(
        &members[24..],
        &[(96, RootMember::UVec4), (112, RootMember::UVec4)]
    );

    // Rounding up to a multiple of four: 25 constants, then the field at 28.
    let rounded = RootBlock::layout(
        &[
            RootShape::Constants(25),
            RootShape::Heap(HeapKind::Resource),
        ],
        false,
    )
    .unwrap();
    assert_eq!(
        rounded.fields[1],
        RootField::Heap {
            at: 28,
            kind: HeapKind::Resource
        }
    );
    assert_eq!(rounded.dwords, 32);
    let too_big = RootBlock::layout(
        &[
            RootShape::Constants(25),
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
        ],
        false,
    )
    .unwrap();
    assert_eq!(too_big.dwords, 36);

    // A heap field is a V#-shaped member, so a root descriptor in its place
    // has the same member list.
    let heap = RootBlock::layout(&[RootShape::Heap(HeapKind::Resource)], true).unwrap();
    let descriptor = RootBlock::layout(&[RootShape::Descriptor], true).unwrap();
    assert_eq!(heap.members(), descriptor.members());
    assert_eq!(heap.sampler_table, Some(4));

    // Hand-built blocks are validated.
    let unaligned = RootBlock {
        fields: vec![RootField::Heap {
            at: 2,
            kind: HeapKind::Resource,
        }],
        sampler_table: None,
        dwords: 6,
    };
    assert_eq!(
        emit_compute_root(
            &build(&[0xBF81_0000], false),
            &no_io(),
            &unaligned,
            &[],
            [1, 1, 1],
            0
        )
        .unwrap_err(),
        ShaderError::Malformed("unaligned root heap field")
    );
    let overlapping = RootBlock {
        fields: vec![
            RootField::Constants { at: 0, count: 5 },
            RootField::Heap {
                at: 4,
                kind: HeapKind::Resource,
            },
        ],
        sampler_table: None,
        dwords: 8,
    };
    assert_eq!(
        emit_compute_root(
            &build(&[0xBF81_0000], false),
            &no_io(),
            &overlapping,
            &[],
            [1, 1, 1],
            0
        )
        .unwrap_err(),
        ShaderError::Malformed("overlapping root block fields")
    );
}

/// RFC 0013 VH1, section 15: a non-uniform index into the heap through a
/// hand-encoded waterfall loop, each lane reading its own record's buffer
/// through the loaded V# under the narrowed EXEC.
///
/// ```text
///   s_mov_b32 s9, 0                          ; the pair's high dword
///   v_and_b32 v1, 7, v0                      ; index = lane & 7
///   v_mov_b32 v3, 0
///   v_lshlrev_b32 v4, 2, v0
///   s_mov_b64 s[14:15], exec                 ; saved wave mask
/// loop:
///   v_readfirstlane_b32 s6, v1
///   v_cmp_eq_u32 vcc, s6, v1
///   s_and_saveexec_b64 s[12:13], vcc
///   s_lshl_b32 s7, s6, 5                     ; 32-byte records
///   s_load_dwordx4 s[24:27], s[8:9], s7      ; the record's V#
///   buffer_load_dword v3, v4, s[24:27] offen
///   s_xor_b64 exec, exec, s[12:13]           ; retire the lanes just served
///   s_cbranch_execnz loop
///   s_mov_b64 exec, s[14:15]
///   buffer_store_dword v3, v4, s[20:23] offen ; the root descriptor
///   s_endpgm
/// ```
pub(super) fn waterfall_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_const(9, 128),
        0x3602_0087, // v_and_b32 v1, 7, v0
        v_mov_const(3, 128),
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7E0C_0501, // 5: v_readfirstlane_b32 s6, v1
        0x7D84_0206, // v_cmp_eq_u32 vcc, s6, v1
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x8F07_8506, // s_lshl_b32 s7, s6, 5
    ];
    words.extend(s_load_soffset(2, 24, 8, 7));
    words.extend(mubuf_word(0x0C, 3, 4, 24, 0, true));
    words.extend([
        0x89FE_0C7E, // s_xor_b64 exec, exec, s[12:13]
        0xBF89_FFF6, // s_cbranch_execnz -> 5
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ]);
    words.extend(mubuf_word(0x1C, 3, 4, 20, 0, true));
    words.push(0xBF81_0000);
    words
}

#[test]
fn a_non_uniform_heap_index_reads_each_lanes_own_record() {
    const DATA: u64 = 0x0000_0003_0000_0000;
    const OUT_AT: u64 = 0x0000_0002_0000_8000;
    const RECORDS: u64 = 6;
    let data_word = |i: u64, lane: u64| 0xB000 + 0x100 * i as u32 + lane as u32;
    let root = RootBlock::layout(
        &[RootShape::Heap(HeapKind::Resource), RootShape::Descriptor],
        false,
    )
    .expect("layout");
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (20, SgprBinding::Descriptor { field: 1, dword: 0 }),
        (21, SgprBinding::Descriptor { field: 1, dword: 1 }),
        (22, SgprBinding::Descriptor { field: 1, dword: 2 }),
        (23, SgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let program = build(&waterfall_words(), false);
    let module = emit_compute_root(
        &program,
        &thread_id_io(&program),
        &root,
        &bindings,
        [32, 1, 1],
        0,
    )
    .expect("the waterfall loop translates");
    assert_eq!(module.required_subgroup_size, Some(32));
    dump_module("heap_waterfall", &module.words);

    // Six V# records, 128 data bytes each; records 6 and 7 are past the heap.
    let mut memory = std::collections::BTreeMap::new();
    for i in 0..RECORDS {
        let at = HEAP_BASE + 32 * i;
        let base = DATA + 0x100 * i;
        memory.insert(at, base as u32);
        memory.insert(at + 4, (base >> 32) as u32);
        memory.insert(at + 8, 128);
        memory.insert(at + 12, 0);
        for lane in 0..32 {
            memory.insert(base + 4 * lane, data_word(i, lane));
        }
    }
    // The bytes past the heap's size hold a decoy that must never be read.
    for i in RECORDS..8 {
        let at = HEAP_BASE + 32 * i;
        memory.insert(at, DATA as u32);
        memory.insert(at + 4, (DATA >> 32) as u32);
        memory.insert(at + 8, 128);
        memory.insert(at + 12, 0);
    }
    let push = [
        HEAP_BASE as u32,
        (HEAP_BASE >> 32) as u32,
        (32 * RECORDS) as u32,
        0,
        OUT_AT as u32,
        (OUT_AT >> 32) as u32,
        128,
        0,
    ];
    eval_spirv_wave(&module.words, &push, 32, &mut memory);
    for lane in 0..32u64 {
        let index = lane & 7;
        let want = if index < RECORDS {
            data_word(index, lane)
        } else {
            0
        };
        assert_eq!(
            memory[&(OUT_AT + 4 * lane)],
            want,
            "lane {lane} (heap index {index})"
        );
    }
}

/// RFC 0013 VH1's `resources --vkhost --heap` first program: `out[slot] =
/// *(record[idx] + 4)` through a heap root with a root-constant index and a
/// root-descriptor output.
///
/// ```text
///   s_mov_b32 s9, 0
///   s_lshl_b32 s7, s16, 5              ; 32-byte records
///   s_lshl_b32 s6, s17, 2              ; output slot, bytes
///   s_load_dwordx4 s[24:27], s[8:9], s7
///   v_mov_b32 v2, s6
///   buffer_load_dword v1, v0, s[24:27] offset:4
///   buffer_store_dword v1, v2, s[20:23] offen
///   s_endpgm
/// ```
/// A program that reads no VGPR input (the demo's `io_of` finds no `v0`).
fn no_inputs_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

pub(super) fn indexed_read_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_const(9, 128),
        0x8F07_8510, // s_lshl_b32 s7, s16, 5
        0x8F06_8211, // s_lshl_b32 s6, s17, 2
    ];
    words.extend(s_load_soffset(2, 24, 8, 7));
    words.push(0x7E04_0206); // v_mov_b32 v2, s6
    words.extend(mubuf_word(0x0C, 1, 0, 24, 4, false));
    words.extend(mubuf_word(0x1C, 1, 2, 20, 0, true));
    words.push(0xBF81_0000);
    words
}

#[test]
fn an_indexed_heap_read_loads_through_the_record_and_zero_past_it() {
    const DATA: u64 = 0x0000_0003_0000_0000;
    const OUT_AT: u64 = 0x0000_0002_0000_8000;
    // Ten 32-byte slots (320 bytes): eight written, slot 8 never written (a
    // zero record), and index 10 one past the heap, over a decoy record.
    const SIZE: u32 = 320;
    let data_word = |i: u64| 0xA000 + 0x100 * i as u32 + 1;
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(2),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("layout");
    let bindings = [
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
        (17, SgprBinding::Constant { field: 1, dword: 1 }),
        (20, SgprBinding::Descriptor { field: 2, dword: 0 }),
        (21, SgprBinding::Descriptor { field: 2, dword: 1 }),
        (22, SgprBinding::Descriptor { field: 2, dword: 2 }),
        (23, SgprBinding::Descriptor { field: 2, dword: 3 }),
    ];
    let program = build(&indexed_read_words(), false);
    let module = emit_compute_root(&program, &no_inputs_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("the indexed read translates");
    dump_module("heap_indexed_read", &module.words);
    for (idx, slot, want) in [
        (0u32, 0u32, data_word(0)),
        (3, 1, data_word(3)),
        (7, 2, data_word(7)),
        (8, 3, 0),
        (10, 4, 0),
        (0x07FF_FFFF, 5, 0),
    ] {
        let mut memory = std::collections::BTreeMap::new();
        for i in 0..8u64 {
            let at = HEAP_BASE + 32 * i;
            let base = DATA + 0x100 * i;
            memory.insert(at, base as u32);
            memory.insert(at + 4, (base >> 32) as u32);
            memory.insert(at + 8, 128);
            memory.insert(at + 12, 0);
            memory.insert(base + 4, data_word(i));
        }
        // The decoy records past the heap's size, which must never be read.
        for i in 8..11u64 {
            let at = HEAP_BASE + 32 * i;
            if i != 8 {
                memory.insert(at, DATA as u32);
                memory.insert(at + 4, (DATA >> 32) as u32);
                memory.insert(at + 8, 128);
            }
        }
        // The interpreter fills the block's members in order, with no padding.
        let push = [
            HEAP_BASE as u32,
            (HEAP_BASE >> 32) as u32,
            SIZE,
            0,
            idx,
            slot,
            OUT_AT as u32,
            (OUT_AT >> 32) as u32,
            64,
            0,
        ];
        eval_spirv_wave(&module.words, &push, 1, &mut memory);
        assert_eq!(
            memory.get(&(OUT_AT + 4 * u64::from(slot))).copied(),
            Some(want),
            "index {idx:#x} into slot {slot}"
        );
    }
}

/// The slot 0 program of the same demo: a T# and an S# loaded from unwritten
/// slots of a resource and a sampler heap root feed `image_load` and
/// `image_sample`, and the results are stored through a root descriptor.
pub(super) fn sentinel_words() -> Vec<u32> {
    let mut words = vec![
        s_mov_const(9, 128),
        s_mov_const(11, 128),
        v_mov_const(2, 128),
        v_mov_const(3, 128),
    ];
    // s_load_dwordx8 s[24:31], s[8:9], null offset:288 (the unwritten slot 9)
    words.extend([
        0xF400_0000 | (3 << 18) | (24 << 6) | (8 >> 1),
        0xFA00_0000 | 9 * 32,
    ]);
    // s_load_dwordx4 s[32:35], s[10:11], null offset:16
    words.extend([
        0xF400_0000 | (2 << 18) | (32 << 6) | (10 >> 1),
        0xFA00_0000 | 16,
    ]);
    // image_load v[4:7], v[2:3], s[24:31] dmask:0xf dim:2D
    words.extend([0xF000_0F08, (2) | (4 << 8) | ((24 >> 2) << 16)]);
    // image_sample v[8:11], v[2:3], s[24:31], s[32:35] dmask:0xf dim:2D
    words.extend([
        0xF080_0F08,
        (2) | (8 << 8) | ((24 >> 2) << 16) | ((32 >> 2) << 21),
    ]);
    for (i, v) in (4..12u32).enumerate() {
        words.extend(mubuf_word(0x1C, v, 0, 40, 4 * i as u16, false));
    }
    words.push(0xBF81_0000);
    words
}

#[test]
fn a_zero_record_from_a_heap_feeds_image_load_and_image_sample() {
    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Heap(HeapKind::Sampler),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("layout");
    let mut bindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10, SgprBinding::Heap(HeapBinding::Ptr32 { field: 1 })),
    ];
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })));
    let program = build(&sentinel_words(), false);
    let module = emit_compute_root(&program, &no_inputs_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("a heap-loaded T# and S# translate");
    dump_module("heap_sentinel", &module.words);
    // The structure is the invariant: bindings 0, 1, and 2 of RFC 0005's fixed
    // set are declared (binding 0/2 for the T# image_load dispatch, binding 1
    // for the S#).
    let texture = module.texture.expect("the module declares set 0");
    assert_eq!(texture.set, 0);
    assert!(texture.uses_images && texture.uses_samplers);
    assert!(texture.uses_storage_images);
}

#[test]
fn heap_high_half_canonical_address_reads_and_bounds() {
    const HIGH_HEAP: u64 = 0xFFFF_8000_0001_0000;
    let program = build(&load_words(Form::LoHi, 2, 4, 16, false), false);
    let module = emit_compute_root(
        &program,
        &no_io(),
        &heap_root(),
        &heap_bindings(Form::LoHi),
        [1, 1, 1],
        0,
    )
    .expect("emit high-half heap");

    let memory: HashMap<u64, u32> = (0..16u64)
        .map(|d| (HIGH_HEAP + 4 * d, 0xB000 + d as u32))
        .collect();
    let mut env = root_interp::Env {
        push: vec![
            HIGH_HEAP as u32,
            (HIGH_HEAP >> 32) as u32 & 0xFFFF,
            64,
            0,
            0,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
        ],
        memory,
        ..Default::default()
    };
    root_interp::run(&module.words, &mut env);
    let got: Vec<u32> = (0..4u64).map(|i| env.memory[&(OUT + 4 * i)]).collect();
    assert_eq!(got, [0xB004, 0xB005, 0xB006, 0xB007]);
    assert!(env
        .loads
        .iter()
        .all(|addr| *addr >= HIGH_HEAP && *addr < HIGH_HEAP + 64));
}

#[test]
fn heap_ptr32_and_lohi_spill_via_writelane_wave32_and_wave64() {
    use super::root::{s_mov_lit, v_readlane, v_writelane};
    const DATA: u32 = 0x55AA_1234;
    const SIZE: u32 = 64;

    // 1. Ptr32 form spilled to lane K alongside ordinary data in lane L != K.
    for (wave64, ptr_lane, reload_lane, data_lane) in [
        (false, 4u32, 36u32, 9u32),
        (true, 40u32, 104u32, 8u32),
    ] {
        let width = if wave64 { 64 } else { 32 };
        let mut words = Vec::new();
        words.extend(s_mov_lit(12, ptr_lane));
        words.extend(s_mov_lit(13, reload_lane));
        words.extend(s_mov_lit(14, data_lane));
        words.extend(v_writelane(5, 8, 12)); // spill HeapPtr (s8)
        words.extend(v_writelane(5, 16, 14)); // spill root constant (s16)
        words.extend(v_readlane(10, 5, 13)); // reload HeapPtr via wrapped lane
        words.push(s_mov_const(11, 128)); // high dword 0
        words.extend(smem(2, 32, 10, NULL, 16)); // s_load_dwordx4 from offset 16
        words.extend(v_readlane(15, 5, 14)); // reload sibling data lane
        words.push(v_mov_const(0, 128));
        for j in 0..4u32 {
            words.push(v_mov_sgpr(1, 32 + j));
            words.extend(global_store(0, 1, 20, 4 * j));
        }
        words.push(v_mov_sgpr(1, 15));
        words.extend(global_store(0, 1, 20, 16));
        words.push(0xBF81_0000);

        let prog = build(&words, wave64);
        let module = emit_compute_root(
            &prog,
            &no_io(),
            &heap_root(),
            &heap_bindings(Form::Ptr32),
            [width, 1, 1],
            0,
        )
        .unwrap_or_else(|e| panic!("heap Ptr32 wave64={wave64}: {e:?}"));
        assert_eq!(module.required_subgroup_size, Some(width));
        let mut mem: std::collections::BTreeMap<u64, u32> =
            heap_memory().into_iter().collect();
        let push = [
            HEAP_BASE as u32,
            (HEAP_BASE >> 32) as u32,
            SIZE,
            0,
            DATA,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&module.words, &push, width as usize, &mut mem);
        let want = reference(16, None, 4, u64::from(SIZE));
        let got: Vec<u32> = (0..4u64).map(|j| mem[&(OUT + 4 * j)]).collect();
        assert_eq!(got, want, "heap Ptr32 wave64={wave64} load");
        assert_eq!(mem[&(OUT + 16)], DATA, "heap Ptr32 wave64={wave64} sibling");
    }

    // 2. LoHi form: HeapPtr (s8) and HeapHi (s9) spilled to distinct lanes of v5
    //    alongside ordinary data in a third lane, then reloaded and dereferenced.
    //    Use const SGPRs (s12/s13/s14) so `ir::unspill` leaves real lane ops in IR.
    for wave64 in [false, true] {
        let width = if wave64 { 64 } else { 32 };
        let (lo_lane, hi_lane, data_lane) = if wave64 { (33, 34, 1) } else { (1, 2, 5) };
        let mut words = Vec::new();
        words.extend(s_mov_lit(12, lo_lane));
        words.extend(s_mov_lit(13, hi_lane));
        words.extend(s_mov_lit(14, data_lane));
        words.extend(v_writelane(5, 8, 12));
        words.extend(v_writelane(5, 9, 13));
        words.extend(v_writelane(5, 16, 14));
        words.extend(v_readlane(10, 5, 12));
        words.extend(v_readlane(11, 5, 13));
        words.extend(smem(2, 32, 10, NULL, 16));
        words.extend(v_readlane(15, 5, 14));
        words.push(v_mov_const(0, 128));
        for j in 0..4u32 {
            words.push(v_mov_sgpr(1, 32 + j));
            words.extend(global_store(0, 1, 20, 4 * j));
        }
        words.push(v_mov_sgpr(1, 15));
        words.extend(global_store(0, 1, 20, 16));
        words.push(0xBF81_0000);

        let prog = build(&words, wave64);
        let module = emit_compute_root(
            &prog,
            &no_io(),
            &heap_root(),
            &heap_bindings(Form::LoHi),
            [width, 1, 1],
            0,
        )
        .unwrap_or_else(|e| panic!("heap LoHi wave64={wave64}: {e:?}"));
        assert_eq!(module.required_subgroup_size, Some(width));
        let mut mem: std::collections::BTreeMap<u64, u32> =
            heap_memory().into_iter().collect();
        let push = [
            HEAP_BASE as u32,
            (HEAP_BASE >> 32) as u32,
            SIZE,
            0,
            DATA,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv_wave(&module.words, &push, width as usize, &mut mem);
        let want = reference(16, None, 4, u64::from(SIZE));
        let got: Vec<u32> = (0..4u64).map(|j| mem[&(OUT + 4 * j)]).collect();
        assert_eq!(got, want, "heap LoHi wave64={wave64} load");
        assert_eq!(mem[&(OUT + 16)], DATA, "heap LoHi wave64={wave64} sibling");
    }
}

#[test]
fn heap_ptr_writelane_readlane_refusals() {
    use super::root::{s_mov_lit, v_readlane, v_writelane};
    let root = heap_root();
    let ptr32 = heap_bindings(Form::Ptr32);
    let lohi = heap_bindings(Form::LoHi);
    let l2 = s_mov_lit(12, 2);
    let l3 = s_mov_lit(13, 3);
    let spill_heap = v_writelane(5, 8, 12);
    let spill_hi = v_writelane(5, 9, 13);

    let cases: Vec<(&str, Vec<u32>, &[(u8, SgprBinding)])> = vec![
        (
            "HeapPtr writelane with dynamic lane",
            vec![v_writelane(5, 8, 16)[0], v_writelane(5, 8, 16)[1], 0xBF81_0000],
            &ptr32,
        ),
        (
            "HeapHi writelane with dynamic lane",
            vec![v_writelane(5, 9, 16)[0], v_writelane(5, 9, 16)[1], 0xBF81_0000],
            &lohi,
        ),
        (
            "HeapPtr as lane index",
            vec![v_writelane(5, 16, 8)[0], v_writelane(5, 16, 8)[1], 0xBF81_0000],
            &ptr32,
        ),
        (
            "HeapHi as lane index",
            vec![v_writelane(5, 16, 9)[0], v_writelane(5, 16, 9)[1], 0xBF81_0000],
            &lohi,
        ),
        (
            "readlane dynamic lane on HeapPtr VGPR",
            vec![
                l2[0],
                l2[1],
                spill_heap[0],
                spill_heap[1],
                v_readlane(10, 5, 16)[0],
                v_readlane(10, 5, 16)[1],
                0xBF81_0000,
            ],
            &ptr32,
        ),
        (
            "readlane HeapPtr into VCC",
            vec![
                l2[0],
                l2[1],
                spill_heap[0],
                spill_heap[1],
                v_readlane(crate::ir::VCC as u32, 5, 12)[0],
                v_readlane(crate::ir::VCC as u32, 5, 12)[1],
                0xBF81_0000,
            ],
            &ptr32,
        ),
        (
            "readlane HeapHi into EXEC",
            vec![
                l3[0],
                l3[1],
                spill_hi[0],
                spill_hi[1],
                v_readlane(crate::ir::EXEC as u32, 5, 13)[0],
                v_readlane(crate::ir::EXEC as u32, 5, 13)[1],
                0xBF81_0000,
            ],
            &lohi,
        ),
        (
            "readlane HeapPtr into M0",
            vec![
                l2[0],
                l2[1],
                spill_heap[0],
                spill_heap[1],
                v_readlane(crate::ir::M0 as u32, 5, 12)[0],
                v_readlane(crate::ir::M0 as u32, 5, 12)[1],
                0xBF81_0000,
            ],
            &ptr32,
        ),
        (
            "VALU reading HeapPtr-bearing VGPR",
            vec![
                l2[0],
                l2[1],
                spill_heap[0],
                spill_heap[1],
                0x4A0C_0A10, // v_add_nc_u32 v6, s16, v5
                0xBF81_0000,
            ],
            &ptr32,
        ),
        (
            "v_readfirstlane reading HeapHi-bearing VGPR",
            vec![
                l3[0],
                l3[1],
                spill_hi[0],
                spill_hi[1],
                0x7E14_0505, // v_readfirstlane_b32 s10, v5
                0xBF81_0000,
            ],
            &lohi,
        ),
        (
            "global_store reading HeapPtr-bearing VGPR",
            vec![
                l2[0],
                l2[1],
                spill_heap[0],
                spill_heap[1],
                v_mov_const(0, 128),
                global_store(0, 5, 20, 0)[0],
                global_store(0, 5, 20, 0)[1],
                0xBF81_0000,
            ],
            &ptr32,
        ),
        (
            "mixed HeapPtr/data branch VGPR phi read by readlane",
            vec![
                l2[0],
                l2[1],
                0xBF00_8010, // s_cmp_eq_u32 s16, 0
                0xBF84_0003, // s_cbranch_scc0 +3
                spill_heap[0],
                spill_heap[1],
                0xBF82_0002, // s_branch +2
                v_writelane(5, 16, 12)[0],
                v_writelane(5, 16, 12)[1],
                v_readlane(10, 5, 12)[0],
                v_readlane(10, 5, 12)[1],
                0xBF81_0000,
            ],
            &ptr32,
        ),
    ];

    for (label, words, bindings) in cases {
        assert_eq!(
            root_refusal(&build(&words, false), &no_io(), &root, bindings),
            "heap pointer read as data",
            "{label}"
        );
    }

    // Overwriting lane 2 with ordinary data clears HeapPtr provenance so VALU succeeds.
    let overwrite_words = [
        l2[0],
        l2[1],
        spill_heap[0],
        spill_heap[1],
        v_writelane(5, 16, 12)[0],
        v_writelane(5, 16, 12)[1],
        0x4A0C_0A10, // v_add_nc_u32 v6, s16, v5
        v_mov_const(0, 128),
        global_store(0, 6, 20, 0)[0],
        global_store(0, 6, 20, 0)[1],
        0xBF81_0000,
    ];
    let prog = build(&overwrite_words, false);
    let m = emit_compute_root(&prog, &no_io(), &root, &ptr32, [32, 1, 1], 0)
        .expect("overwrite clears HeapPtr provenance");
    assert_eq!(m.required_subgroup_size, Some(32));
}

#[test]
fn heap_lohi_and_ptr32_scalar_wave64_unspill_via_s_mov_b64() {
    use super::root::{s_mov_lit, v_readlane, v_writelane};
    const DATA: u32 = 0x55AA_9911;
    const SIZE: u32 = 64;

    // 1. (HeapPtr, HeapHi) in s[8:9] spilled to adjacent inline-const lanes 0, 1
    //    so `ir::unspill` folds them into `s_mov_b64`.
    let mut lohi_words = Vec::new();
    lohi_words.extend(v_writelane(5, 8, 128)); // HeapPtr (s8) -> lane 0
    lohi_words.extend(v_writelane(5, 9, 129)); // HeapHi (s9) -> lane 1
    lohi_words.extend(s_mov_lit(8, 0));
    lohi_words.extend(s_mov_lit(9, 0));
    lohi_words.extend(v_readlane(8, 5, 128));
    lohi_words.extend(v_readlane(9, 5, 129));
    lohi_words.extend(smem(2, 32, 8, NULL, 16));
    lohi_words.push(v_mov_const(0, 128));
    for j in 0..4u32 {
        lohi_words.push(v_mov_sgpr(1, 32 + j));
        lohi_words.extend(global_store(0, 1, 20, 4 * j));
    }
    lohi_words.push(0xBF81_0000);

    let lohi_prog = build(&lohi_words, true);
    assert!(
        lohi_prog
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "s_mov_b64"),
        "expected ir::unspill to fold (HeapPtr, HeapHi) into s_mov_b64"
    );
    let lohi_mod = emit_compute_root(
        &lohi_prog,
        &no_io(),
        &heap_root(),
        &heap_bindings(Form::LoHi),
        [64, 1, 1],
        0,
    )
    .expect("wave64 unspilled (HeapPtr, HeapHi) s_mov_b64 must emit cleanly");
    let mut mem: std::collections::BTreeMap<u64, u32> = heap_memory().into_iter().collect();
    let push = [
        HEAP_BASE as u32,
        (HEAP_BASE >> 32) as u32,
        SIZE,
        0,
        DATA,
        OUT as u32,
        (OUT >> 32) as u32,
    ];
    eval_spirv_wave(&lohi_mod.words, &push, 64, &mut mem);
    let want = reference(16, None, 4, u64::from(SIZE));
    let got: Vec<u32> = (0..4u64).map(|j| mem[&(OUT + 4 * j)]).collect();
    assert_eq!(got, want, "wave64 folded (HeapPtr, HeapHi) load");

    // 2. Odd-aligned (HeapPtr, ordinary scalar) pair in s[9:10] spilled to
    //    adjacent inline-const lanes 0, 1 so `ir::unspill` folds them into
    //    an odd `s_mov_b64`.
    let odd_bindings = [
        (9u8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (10u8, SgprBinding::Constant { field: 1, dword: 0 }),
        (20u8, SgprBinding::TableLo { field: 2, range: 0 }),
        (21u8, SgprBinding::TableHi { field: 2, range: 0 }),
    ];
    let mut odd_words = Vec::new();
    odd_words.extend(v_writelane(5, 9, 128)); // HeapPtr (s9) -> lane 0
    odd_words.extend(v_writelane(5, 10, 129)); // scalar (s10) -> lane 1
    odd_words.extend(s_mov_lit(9, 0));
    odd_words.extend(s_mov_lit(10, 0));
    odd_words.extend(v_readlane(9, 5, 128));
    odd_words.extend(v_readlane(10, 5, 129));
    odd_words.push(s_mov_sgpr(12, 9));
    odd_words.push(s_mov_const(13, 128)); // hi = 0
    odd_words.extend(smem(2, 32, 12, NULL, 16));
    odd_words.push(v_mov_const(0, 128));
    for j in 0..4u32 {
        odd_words.push(v_mov_sgpr(1, 32 + j));
        odd_words.extend(global_store(0, 1, 20, 4 * j));
    }
    odd_words.push(v_mov_sgpr(1, 10));
    odd_words.extend(global_store(0, 1, 20, 16));
    odd_words.push(0xBF81_0000);

    let odd_prog = build(&odd_words, true);
    assert!(
        odd_prog
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "s_mov_b64"),
        "expected ir::unspill to fold odd (HeapPtr, scalar) into s_mov_b64"
    );
    let odd_mod = emit_compute_root(
        &odd_prog,
        &no_io(),
        &heap_root(),
        &odd_bindings,
        [64, 1, 1],
        0,
    )
    .expect("wave64 unspilled odd (HeapPtr, scalar) s_mov_b64 must emit cleanly");
    let mut odd_mem: std::collections::BTreeMap<u64, u32> = heap_memory().into_iter().collect();
    eval_spirv_wave(&odd_mod.words, &push, 64, &mut odd_mem);
    let odd_got: Vec<u32> = (0..4u64).map(|j| odd_mem[&(OUT + 4 * j)]).collect();
    assert_eq!(odd_got, want, "wave64 folded odd (HeapPtr, scalar) load");
    assert_eq!(odd_mem[&(OUT + 16)], DATA, "wave64 folded sibling scalar");
}
