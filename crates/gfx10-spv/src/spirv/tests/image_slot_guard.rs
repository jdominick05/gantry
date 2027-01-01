//! EXEC slot gating, descriptor-array upper bounds, GFX10 T# word-3 type
//! checks, uniform-descriptor preservation, and `s_buffer_load` waterfall
//! EXEC gating.

use super::image::interp;
use super::*;
use crate::io::{Barycentric, Input, Io};
use crate::spirv::{HeapBinding, HeapKind, RootBlock, RootShape, SgprBinding, TextureReflection};
use std::collections::{BTreeMap, HashMap};

const S_ENDPGM: u32 = 0xBF81_0000;
const STORAGE_FLAG: u32 = 1 << 29;
const T_WORD3_2D: u32 = 0x9000_0FAC;
const GARBAGE_SLOT: u32 = 0x4363_1140;

const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FN_CALL: u32 = 57;
const OP_SEL: u32 = 169;
const OP_UGE: u32 = 174;
const OP_ULT: u32 = 176;
const OP_BALLOT: u32 = 339;

fn fn_is_image_helper(words: &[u32], fn_id: u32) -> bool {
    let mut in_fn = false;
    for (op, a) in instructions(words) {
        if op == OP_FUNCTION {
            in_fn = a[1] == fn_id;
        } else if op == OP_FUNCTION_END {
            if in_fn {
                return false;
            }
        } else if in_fn && matches!(op, 60 | 87..=90 | 95..=99 | 103..=106) {
            return true;
        }
    }
    false
}

const fn mimg_w0(opcode: u32, dim: u32, dmask: u32, unorm: bool, glc: bool) -> u32 {
    0xF000_0000
        | ((opcode & 0x7F) << 18)
        | (opcode >> 7)
        | ((glc as u32) << 13)
        | ((unorm as u32) << 12)
        | (dmask << 8)
        | (dim << 3)
}

const fn mimg_w1(vdata: u8, vaddr: u8, rsrc: u8, sampler: Option<u8>) -> u32 {
    let smp = match sampler {
        Some(s) => ((s as u32) >> 2) << 21,
        None => 0,
    };
    (vaddr as u32) | ((vdata as u32) << 8) | (((rsrc as u32) >> 2) << 16) | smp
}

fn mov_v_lit(w: &mut Vec<u32>, vdst: u32, lit: u32) {
    w.extend([0x7E00_02FF | (vdst << 17), lit]);
}

fn store_v4_global(w: &mut Vec<u32>, src_base: u32, addr_vgpr: u32, ptr_sgpr: u32) {
    for c in 0..4u32 {
        w.extend([
            0xDC70_8000 | (c * 4),
            (ptr_sgpr << 16) | ((src_base + c) << 8) | addr_vgpr,
        ]);
    }
}

/// Extract the instructions of the entry-point function only.
fn entry_insts(words: &[u32]) -> Vec<(u32, &[u32])> {
    let insts = instructions(words);
    let entry_fn = insts
        .iter()
        .find(|(op, _)| *op == OP_ENTRY_POINT)
        .map(|(_, a)| a[1])
        .expect("OpEntryPoint");
    let mut in_entry = false;
    let mut out = Vec::new();
    for (op, a) in insts {
        if op == OP_FUNCTION && a[1] == entry_fn {
            in_entry = true;
            continue;
        }
        if in_entry {
            if op == OP_FUNCTION_END {
                break;
            }
            out.push((op, a));
        }
    }
    out
}

/// Map every result SSA id in the entry function to its defining `(op, operands)`.
fn entry_defs<'a>(entry: &'a [(u32, &'a [u32])]) -> HashMap<u32, (u32, &'a [u32])> {
    let mut defs = HashMap::new();
    for &(op, a) in entry {
        if a.len() >= 2 && !matches!(op, 245 | 246 | 247 | 248 | 249 | 250 | 253 | 254 | 62) {
            defs.insert(a[1], (op, a));
        }
    }
    defs
}

fn push_constants_root(n: u8) -> (RootBlock, Vec<(u8, SgprBinding)>) {
    let root = RootBlock::layout(&[RootShape::Constants(u32::from(n))], false).expect("root");
    let bindings = (0..n)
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
    (root, bindings)
}

fn fn_is_storage_write_or_atomic_helper(words: &[u32], fn_id: u32) -> bool {
    let mut in_fn = false;
    for (op, a) in instructions(words) {
        if op == OP_FUNCTION {
            in_fn = a[1] == fn_id;
        } else if op == OP_FUNCTION_END {
            if in_fn {
                return false;
            }
        } else if in_fn && matches!(op, 60 | 99) {
            // OpImageTexelPointer (60) or OpImageWrite (99).
            return true;
        }
    }
    false
}

/// Returns `true` if `id` is `true` directly or derived from an `OpLogicalAnd`
/// / `OpLogicalOr` / `OpLogicalNot` / `OpSelect` / `OpLoad` whose cone includes
/// an EXEC-derived boolean (i.e. not strictly a constant or pure slot-bounds
/// check on uniform push constants).
fn expr_depends_on_exec(
    id: u32,
    defs: &HashMap<u32, (u32, &[u32])>,
    exec_like_ops: &[u32],
    seen: &mut std::collections::HashSet<u32>,
) -> bool {
    if !seen.insert(id) {
        return false;
    }
    let Some(&(op, a)) = defs.get(&id) else {
        return false;
    };
    if exec_like_ops.contains(&op) {
        return true;
    }
    // Check source operands (skipping type at a[0] and result id at a[1]).
    a.iter()
        .skip(2)
        .any(|&src| expr_depends_on_exec(src, defs, exec_like_ops, seen))
}

fn assert_no_param_nonuniform_and_access_nonuniform(label: &str, words: &[u32]) {
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_DECORATE: u32 = 71;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_VARIABLE: u32 = 59;
    const DECORATION_NON_UNIFORM: u32 = 5300;
    const STORAGE_UNIFORM_CONSTANT: u32 = 0;

    let insts = instructions(words);
    let params: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|(op, _)| *op == OP_FUNCTION_PARAMETER)
        .map(|(_, a)| a[1])
        .collect();
    let non_uniform: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|(op, a)| *op == OP_DECORATE && a.get(1) == Some(&DECORATION_NON_UNIFORM))
        .map(|(_, a)| a[0])
        .collect();
    for &p in &params {
        assert!(
            !non_uniform.contains(&p),
            "{label}: OpFunctionParameter %{p} must not be decorated NonUniform"
        );
    }
    let desc_vars: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|(op, a)| *op == OP_VARIABLE && a.get(2) == Some(&STORAGE_UNIFORM_CONSTANT))
        .map(|(_, a)| a[1])
        .collect();
    assert!(
        !desc_vars.is_empty(),
        "{label}: expected descriptor array variable"
    );
    for (op, a) in &insts {
        if *op == OP_ACCESS_CHAIN && desc_vars.contains(&a[2]) {
            assert!(
                non_uniform.contains(&a[3]),
                "{label}: descriptor access index %{} must still be NonUniform",
                a[3]
            );
        }
    }
}

/// Partly active wave (lane-local, half lanes OFF): image read instructions
/// select their slot (and sampler slot) via `OpSelect(exec, slot, 0)` before
/// the helper call, while `image_store` and `image_atomic_*` keep their slot
/// wave-uniform and gate execution solely through their `allowed` boolean
/// parameter (#324). Off lanes never touch any descriptor and preserve VGPRs.
#[test]
fn partly_active_wave_selects_slot_before_helper_for_every_image_kind() {
    let (root, bindings) = push_constants_root(16);

    // 1. Compute ops: image_load, image_load_mip, image_sample_lz,
    //    image_gather4_lz, image_get_resinfo, image_atomic_add (glc=1), image_store.
    #[derive(Clone, Copy)]
    struct Case {
        label: &'static str,
        op: u32,
        dmask: u32,
        unorm: bool,
        glc: bool,
        sampler: Option<u8>,
        has_mip: bool,
        is_float_coord: bool,
        is_resinfo: bool,
        is_atomic_or_store: bool,
    }
    let cases = [
        Case {
            label: "image_load",
            op: 0x000,
            dmask: 0xF,
            unorm: true,
            glc: false,
            sampler: None,
            has_mip: false,
            is_float_coord: false,
            is_resinfo: false,
            is_atomic_or_store: false,
        },
        Case {
            label: "image_load_mip",
            op: 0x001,
            dmask: 0xF,
            unorm: true,
            glc: false,
            sampler: None,
            has_mip: true,
            is_float_coord: false,
            is_resinfo: false,
            is_atomic_or_store: false,
        },
        Case {
            label: "image_sample_lz",
            op: 0x027,
            dmask: 0xF,
            unorm: false,
            glc: false,
            sampler: Some(8),
            has_mip: false,
            is_float_coord: true,
            is_resinfo: false,
            is_atomic_or_store: false,
        },
        Case {
            label: "image_gather4_lz",
            op: 0x047,
            dmask: 0x1,
            unorm: false,
            glc: false,
            sampler: Some(8),
            has_mip: false,
            is_float_coord: true,
            is_resinfo: false,
            is_atomic_or_store: false,
        },
        Case {
            label: "image_get_resinfo",
            op: 0x00E,
            dmask: 0xF,
            unorm: false,
            glc: false,
            sampler: None,
            has_mip: false,
            is_float_coord: false,
            is_resinfo: true,
            is_atomic_or_store: false,
        },
        Case {
            label: "image_atomic_add_ret",
            op: 0x011,
            dmask: 0x1,
            unorm: true,
            glc: true,
            sampler: None,
            has_mip: false,
            is_float_coord: false,
            is_resinfo: false,
            is_atomic_or_store: true,
        },
        Case {
            label: "image_store",
            op: 0x008,
            dmask: 0xF,
            unorm: true,
            glc: false,
            sampler: None,
            has_mip: false,
            is_float_coord: false,
            is_resinfo: false,
            is_atomic_or_store: true,
        },
    ];

    for c in cases {
        let mut w = Vec::new();
        if c.is_resinfo {
            mov_v_lit(&mut w, 1, 0); // mip = 0
        } else if c.is_float_coord {
            mov_v_lit(&mut w, 1, 0.25f32.to_bits());
            mov_v_lit(&mut w, 2, 0.25f32.to_bits());
        } else {
            mov_v_lit(&mut w, 1, 0);
            mov_v_lit(&mut w, 2, 0);
            if c.has_mip {
                mov_v_lit(&mut w, 3, 0);
            }
        }
        for k in 4..8u32 {
            mov_v_lit(&mut w, k, if c.is_atomic_or_store { 5 } else { 0xDEAD_0000 | k });
        }
        w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
        w.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0 (lanes 0..3 ON, 4..7 OFF)
        w.extend([
            mimg_w0(c.op, 1, c.dmask, c.unorm, c.glc),
            mimg_w1(4, 1, 0, c.sampler),
        ]);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        w.push(0x3410_0084); // v_lshlrev_b32 v8, 4, v0
        store_v4_global(&mut w, 4, 8, 12);
        w.push(S_ENDPGM);

        let prog = build(&w, false);
        let m = emit_compute_root(&prog, &thread_id_io(&prog), &root, &bindings, [8, 1, 1], 0)
            .unwrap_or_else(|e| panic!("{}: emit failed: {e:?}", c.label));
        dump_module(&format!("slot_guard_partial_{}", c.label), &m.words);

        let entry = entry_insts(&m.words);
        let defs = entry_defs(&entry);
        let calls: Vec<&[u32]> = entry
            .iter()
            .filter(|(op, a)| *op == OP_FN_CALL && fn_is_image_helper(&m.words, a[2]))
            .map(|(_, a)| *a)
            .collect();
        assert!(!calls.is_empty(), "{}: expected image helper call", c.label);
        for call in &calls {
            let slot_arg = call[3];
            if c.is_atomic_or_store {
                assert!(
                    !matches!(defs.get(&slot_arg), Some(&(OP_SEL, _))),
                    "{}: storage write/atomic slot arg %{slot_arg} must remain uniform (no OpSelect)",
                    c.label
                );
                let allowed_arg = *call.last().expect("allowed arg");
                let mut seen = std::collections::HashSet::new();
                // EXEC comparison in compute uses v0 (GlobalInvocationId/ThreadId) or OpLoad of exec.
                // Check OpULessThan / OpUGreaterThan / OpINotEqual / OpIEqual / OpLoad / OpSelect.
                assert!(
                    expr_depends_on_exec(allowed_arg, &defs, &[OP_ULT, OP_UGE, 170, 171, 61], &mut seen),
                    "{}: storage write/atomic allowed arg %{allowed_arg} must be EXEC-gated",
                    c.label
                );
                assert!(
                    defs.get(&allowed_arg).map(|(op, _)| *op) == Some(167), // OpLogicalAnd
                    "{}: storage write/atomic allowed arg %{allowed_arg} must combine EXEC and slot checks via OpLogicalAnd",
                    c.label
                );
            } else {
                assert!(
                    matches!(defs.get(&slot_arg), Some(&(OP_SEL, _))),
                    "{}: slot arg %{slot_arg} must be OpSelect-gated on EXEC",
                    c.label
                );
            }
            if c.sampler.is_some() {
                // Sample helper call: [ret, res, fn, slot, word1, word3, sampler, ...]
                let smp_arg = call[6];
                assert!(
                    matches!(defs.get(&smp_arg), Some(&(OP_SEL, _))),
                    "{}: sampler arg %{smp_arg} must be OpSelect-gated on EXEC",
                    c.label
                );
            }
        }

        // Execute 8-lane wave (0..3 active, 4..7 off): off lanes must never
        // record a fetch/sample/atomic and must preserve old VGPRs.
        let mut push = vec![0u32; 16];
        push[0] = 1;
        push[1] = if c.op == 0x011 {
            0x14 << 20 // FORMAT_R32_UINT
        } else {
            1 << 30 // width = 2
        };
        push[2] = 1 << 14; // height = 2
        push[3] = T_WORD3_2D;
        push[8] = 1;
        push[12] = 0x4000;
        let mut mem = BTreeMap::new();
        let mut imgs = WaveImages::default();
        imgs.sampled_2d
            .insert(1, (2, 2, vec![[11, 22, 33, 44]; 4]));
        imgs.storage_2d.insert(1, (2, 2, vec![100; 4]));
        eval_spirv_wave_images(&m.words, &push, 8, &mut mem, &mut imgs);
        for &(lane, ..) in &imgs.fetches {
            assert!(lane < 4, "{}: off lane {lane} fetched a descriptor!", c.label);
        }
        for &(lane, ..) in &imgs.samples {
            assert!(lane < 4, "{}: off lane {lane} sampled a descriptor!", c.label);
        }
        if c.op == 0x011 {
            // 4 active lanes each added 5 to initial 100 -> 120; off lanes keep VGPR sentinel.
            assert_eq!(imgs.storage_2d[&1].2[0], 120, "{}: only active lanes ran atomic", c.label);
            for lane in 4..8u64 {
                assert_eq!(
                    mem[&(0x4000 + lane * 16)],
                    5,
                    "{}: off lane {lane} must preserve old VGPR",
                    c.label
                );
            }
        }
        if c.op == 0x008 {
            // Verify zero writes happened on off lanes (only texel (0,0) written with 5, others untouched).
            assert_eq!(imgs.storage_2d[&1].2[0], 5, "{}: active lane wrote texel", c.label);
            assert_eq!(imgs.storage_2d[&1].2[1..], [100, 100, 100], "{}: untouched texels", c.label);
        }
    }
}

/// When EXEC is provably all-ones in the block (both straight-line `!uses_exec`
/// and `uses_exec` after restoring EXEC to all-active), ZERO extra `OpSelect`
/// is emitted on the slot argument.
#[test]
fn exec_all_ones_emits_no_extra_slot_select() {
    let (root, bindings) = push_constants_root(16);

    // Case 1: straight-line shader (`!uses_exec`).
    let mut w_straight = Vec::new();
    mov_v_lit(&mut w_straight, 1, 0);
    mov_v_lit(&mut w_straight, 2, 0);
    w_straight.extend([mimg_w0(0x000, 1, 0xF, true, false), mimg_w1(4, 1, 0, None)]);
    mov_v_lit(&mut w_straight, 8, 0);
    store_v4_global(&mut w_straight, 4, 8, 12);
    w_straight.push(S_ENDPGM);
    let m1 = emit_compute_root(
        &build(&w_straight, false),
        &no_io(),
        &root,
        &bindings,
        [1, 1, 1],
        0,
    )
    .expect("straight-line emit");
    let e1 = entry_insts(&m1.words);
    let d1 = entry_defs(&e1);
    let call1 = e1
        .iter()
        .find(|(op, _)| *op == OP_FN_CALL)
        .expect("load call")
        .1;
    assert!(
        !matches!(d1.get(&call1[3]), Some(&(OP_SEL, _))),
        "straight-line load must not wrap slot in OpSelect"
    );

    // Case 2: `uses_exec == true`, EXEC narrowed earlier and then restored to
    // entry's all-ones mask before `image_sample_lz`.
    let mut w_restored = Vec::new();
    mov_v_lit(&mut w_restored, 1, 0.25f32.to_bits());
    mov_v_lit(&mut w_restored, 2, 0.25f32.to_bits());
    w_restored.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec (all-active)
    w_restored.push(0x7DA8_0084); // v_cmpx_gt_u32 exec, 4, v0
    w_restored.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15] (restored all-active!)
    w_restored.extend([
        mimg_w0(0x027, 1, 0xF, false, false),
        mimg_w1(4, 1, 0, Some(8)),
    ]);
    w_restored.push(0x3410_0084);
    store_v4_global(&mut w_restored, 4, 8, 12);
    w_restored.push(S_ENDPGM);
    let prog2 = build(&w_restored, false);
    let m2 = emit_compute_root(
        &prog2,
        &thread_id_io(&prog2),
        &root,
        &bindings,
        [8, 1, 1],
        0,
    )
    .expect("restored all-active emit");
    let e2 = entry_insts(&m2.words);
    let d2 = entry_defs(&e2);
    let call2 = e2
        .iter()
        .find(|(op, _)| *op == OP_FN_CALL)
        .expect("sample call")
        .1;
    assert!(
        !matches!(d2.get(&call2[3]), Some(&(OP_SEL, _))),
        "restored all-ones block must not wrap slot in OpSelect"
    );
    assert!(
        !matches!(d2.get(&call2[6]), Some(&(OP_SEL, _))),
        "restored all-ones block must not wrap sampler slot in OpSelect"
    );
}

/// Upper-bound check `(slot - 1) < (count - 1)` for sampled images (65,536),
/// storage images (32,768), and `sampler < 2,049` (preserving sampler slot 0),
/// plus T# `word3 >= 0x8000_0000` rejection of buffer descriptors.
#[test]
fn slot_upper_bounds_and_tsharp_word3_reject_oob_and_buffer_records() {
    let (root, bindings) = push_constants_root(16);

    // 1. Sampled image_load + image_sample_lz: test boundary slots and word3.
    let mut w = Vec::new();
    mov_v_lit(&mut w, 1, 0);
    mov_v_lit(&mut w, 2, 0);
    w.extend([mimg_w0(0x000, 1, 0xF, true, false), mimg_w1(4, 1, 0, None)]);
    mov_v_lit(&mut w, 1, 0.25f32.to_bits());
    mov_v_lit(&mut w, 2, 0.25f32.to_bits());
    w.extend([
        mimg_w0(0x027, 1, 0xF, false, false),
        mimg_w1(8, 1, 0, Some(8)),
    ]);
    mov_v_lit(&mut w, 12, 0);
    store_v4_global(&mut w, 4, 12, 12);
    mov_v_lit(&mut w, 12, 16);
    store_v4_global(&mut w, 8, 12, 12);
    w.push(S_ENDPGM);

    let m = emit_compute_root(&build(&w, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit bounds test");
    dump_module("slot_guard_bounds_and_word3", &m.words);
    // Verify unsigned bounds compare and word3 >= SIGN_BIT exist in helpers.
    let ops = opcodes(&m.words);
    assert!(ops.contains(&OP_ULT), "upper bound OpULessThan");
    assert!(ops.contains(&OP_UGE), "word3 bit-31 OpUGreaterThanEqual");

    let max_img = TextureReflection::IMAGE_SLOTS - 1;
    let max_smp = TextureReflection::SAMPLER_SLOTS - 1;
    let run_load_sample = |img_slot: u32, word3: u32, smp_slot: u32| -> ([u32; 4], [u32; 4]) {
        let mut push = vec![0u32; 16];
        push[0] = img_slot;
        push[3] = word3;
        push[8] = smp_slot;
        push[12] = 0x5000;
        let mut env = interp::Env {
            push,
            sampled_2d: HashMap::from([
                (1, (1, 1, vec![[11, 22, 33, 44]])),
                (max_img, (1, 1, vec![[55, 66, 77, 88]])),
            ]),
            ..Default::default()
        };
        interp::run(&m.words, &mut env);
        let read4 = |off: u64| {
            [
                env.memory[&off],
                env.memory[&(off + 4)],
                env.memory[&(off + 8)],
                env.memory[&(off + 12)],
            ]
        };
        (read4(0x5000), read4(0x5010))
    };

    // Valid boundaries: slot=1, slot=65_535, sampler=0 (sentinel), sampler=2_048.
    assert_eq!(run_load_sample(1, T_WORD3_2D, 0), ([11, 22, 33, 44], [11, 22, 33, 44]));
    assert_eq!(
        run_load_sample(max_img, 0x8000_0000, max_smp),
        ([55, 66, 77, 88], [55, 66, 77, 88])
    );
    // OOB image slots (0, 65_536, 0x4363_1140) -> zero without indexing!
    for bad_slot in [0, TextureReflection::IMAGE_SLOTS, GARBAGE_SLOT] {
        assert_eq!(
            run_load_sample(bad_slot, T_WORD3_2D, 0),
            ([0; 4], [0; 4]),
            "bad image slot {bad_slot:#x}"
        );
    }
    // OOB sampler slots (2_049, 0x4363_1140) -> load still works, sample returns zero!
    for bad_smp in [TextureReflection::SAMPLER_SLOTS, GARBAGE_SLOT] {
        assert_eq!(
            run_load_sample(1, T_WORD3_2D, bad_smp),
            ([11, 22, 33, 44], [0; 4]),
            "bad sampler slot {bad_smp:#x}"
        );
    }
    // Non-T# word3 (buffer record: bit 31 clear) -> both load and sample return zero!
    for bad_w3 in [0u32, 0x0104_DFAC, 0x7FFF_FFFF] {
        assert_eq!(
            run_load_sample(1, bad_w3, 0),
            ([0; 4], [0; 4]),
            "non-T# word3 {bad_w3:#x}"
        );
    }

    // 2. Storage image_store + image_atomic_add + storage image_load: upper bound 32,768.
    let mut ws = Vec::new();
    mov_v_lit(&mut ws, 1, 0);
    mov_v_lit(&mut ws, 2, 0);
    mov_v_lit(&mut ws, 4, 7);
    mov_v_lit(&mut ws, 5, 8);
    mov_v_lit(&mut ws, 6, 9);
    mov_v_lit(&mut ws, 7, 10);
    ws.extend([mimg_w0(0x008, 1, 0xF, true, false), mimg_w1(4, 1, 0, None)]);
    ws.extend([mimg_w0(0x011, 1, 0x1, true, true), mimg_w1(4, 1, 0, None)]);
    ws.push(S_ENDPGM);
    let ms = emit_compute_root(&build(&ws, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
        .expect("emit storage bounds test");
    let max_st = TextureReflection::STORAGE_IMAGE_SLOTS - 1;
    for (slot, w3, should_hit) in [
        (max_st, T_WORD3_2D, true),
        (TextureReflection::STORAGE_IMAGE_SLOTS, T_WORD3_2D, false),
        (GARBAGE_SLOT, T_WORD3_2D, false),
        (1, 0, false),
    ] {
        let mut push = vec![0u32; 16];
        push[0] = slot;
        push[1] = STORAGE_FLAG;
        push[3] = w3;
        let mut env = interp::Env {
            push,
            storage_atomic: HashMap::from([((max_st, vec![0, 0]), 10)]),
            ..Default::default()
        };
        interp::run(&ms.words, &mut env);
        assert_eq!(
            !env.writes_2d.is_empty(),
            should_hit,
            "storage store slot={slot:#x} w3={w3:#x}"
        );
        assert_eq!(
            env.storage_atomic[&(max_st, vec![0, 0])],
            if should_hit { 17 } else { 10 },
            "storage atomic slot={slot:#x} w3={w3:#x}"
        );
    }
}

/// Uniform T# in a wave-state shader (`v_readfirstlane_b32` + heap load):
/// uses a wave-uniform ballot gate (no per-lane `OpSelect` breaking
/// uniformity), and when the entire wave's EXEC is empty (`EXEC == 0`, so
/// `v_readfirstlane_b32` falls back to lane 0's garbage heap index holding a
/// buffer record with word 0 = `0x4363_1140`), the slot is zeroed and NO
/// descriptor is touched.
#[test]
fn uniform_tsharp_uses_wave_gate_and_empty_wave_touches_no_descriptor() {
    const HEAP: u64 = 0x0000_0001_0000_1000;
    const OUT: u64 = 0x0000_0002_0000_2000;

    // v1 = heap index (lane 0 has index 1 -> garbage buffer record with slot 0x4363_1140!)
    // s16 = active count (0 for empty wave, 16 for half-active wave)
    let mut w = vec![
        0xBE89_0380, // s_mov_b32 s9, 0
        0x7E02_0281, // v_mov_b32 v1, 1 (garbage record index on lane 0)
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
    ];
    for k in 4..8u32 {
        mov_v_lit(&mut w, k, 0xDEAD_0000 | k);
    }
    w.extend([
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0x7DA8_0010, // v_cmpx_gt_u32 exec, s16, v0 (active iff v0 < s16)
        0x7E0C_0501, // v_readfirstlane_b32 s6, v1 (falls back to lane 0 when EXEC == 0!)
        0x8F07_8506, // s_lshl_b32 s7, s6, 5
        0xF40C_0604, // s_load_dwordx8 s[24:31], s[8:9], s7
        7 << 25,
        mimg_w0(0x000, 1, 0xF, true, false),
        mimg_w1(4, 2, 24, None),
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x3410_0084, // v_lshlrev_b32 v8, 4, v0
        0xE078_1000, // buffer_store_dwordx4 v[4:7], v8, s[40:43], null offen
        0x7D0A_0408,
        S_ENDPGM,
    ]);

    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("root");
    let mut bindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })));

    let prog = build(&w, false);
    let m = emit_compute_root(&prog, &thread_id_io(&prog), &root, &bindings, [32, 1, 1], 0)
        .expect("emit uniform wave-gated load");
    dump_module("slot_guard_uniform_empty_wave", &m.words);

    // Verify the slot OpSelect's condition is wave-uniform (derived from
    // OpGroupNonUniformBallot, not raw per-lane EXEC).
    let entry = entry_insts(&m.words);
    let defs = entry_defs(&entry);
    let load_call = entry
        .iter()
        .find(|(op, a)| *op == OP_FN_CALL && a.len() == 7)
        .expect("image_load helper call")
        .1;
    let &(OP_SEL, sel_ops) = defs.get(&load_call[3]).expect("gated slot select") else {
        panic!("uniform wave-state slot must be gated by OpSelect(wave_any, slot, 0)");
    };
    assert!(
        entry.iter().any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ANY),
        "wave-uniform empty-wave gate must use OpGroupNonUniformAny"
    );
    // Condition of OpSelect is `OpGroupNonUniformAny` over the wave mask.
    assert_eq!(
        defs.get(&sel_ops[2]).map(|(op, _)| *op),
        Some(OP_GROUP_NON_UNIFORM_ANY),
        "slot select condition must be wave-uniform subgroup any test"
    );

    // Run with s16 = 0 (empty wave!): record 1 has garbage slot 0x4363_1140 AND
    // even a fake valid word3 = T_WORD3_2D; empty wave must still skip fetch!
    let mut mem = BTreeMap::new();
    let rec1 = [GARBAGE_SLOT, 0, 0, T_WORD3_2D, 0, 0, 0, 0];
    for (i, &word) in rec1.iter().enumerate() {
        mem.insert(HEAP + 32 + 4 * i as u64, word);
    }
    let push = vec![
        HEAP as u32,
        (HEAP >> 32) as u32,
        64,
        0,
        0, // s16 = 0 -> ALL 32 lanes OFF
        OUT as u32,
        (OUT >> 32) as u32,
        1024,
        0,
    ];
    let mut imgs = WaveImages::default();
    eval_spirv_wave_images(&m.words, &push, 32, &mut mem, &mut imgs);
    assert!(
        imgs.fetches.is_empty(),
        "empty wave must never fetch a descriptor"
    );
    for lane in 0..32u64 {
        assert_eq!(mem[&(OUT + 16 * lane)], 0xDEAD_0004, "lane {lane}");
    }
}

/// Fragment implicit-LOD `image_sample` and `image_get_lod` with a lane off
/// (helper lane / narrowed EXEC) and uniform T#: stays uniform (no per-lane
/// slot select) and preserves quad derivatives from the off lane's coordinates.
#[test]
fn fragment_implicit_lod_preserves_quad_derivatives_with_lane_off() {
    let (root, bindings) = push_constants_root(16);
    // Interpolate attr0.xy into v[4:5] under a WQM bracket so helper lanes hold
    // exact coordinates (RFC 0007 §6.5), narrow EXEC to lane 0 only (v4 < 0.1),
    // run `image_sample` (implicit) and `image_get_lod`, restore EXEC, export!
    let mut w = vec![
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xC814_0100, // v_interp_p1_f32 v5, v0, attr0.y
        0xC815_0101, // v_interp_p2_f32 v5, v1, attr0.y
    ];
    for k in 6..12u32 {
        mov_v_lit(&mut w, k, 0xDEAD_0000 | k);
    }
    w.extend([
        0x87FE_0C7E, // s_and_b64 exec, exec, s[12:13]
        0x7C28_08FF, // v_cmpx_gt_f32 exec, 0.1, v4 (lane 0 active, lanes 1..3 off)
        0.1f32.to_bits(),
        mimg_w0(0x020, 1, 0xF, false, false), // image_sample (implicit LOD)
        mimg_w1(6, 4, 0, Some(8)),
        mimg_w0(0x060, 1, 0x3, false, false), // image_get_lod
        mimg_w1(10, 4, 0, Some(8)),
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xF800_080F, // exp mrt0 v6, v10, v11, v7 done
        (7 << 24) | (11 << 16) | (10 << 8) | 6,
        S_ENDPGM,
    ]);
    let prog = build(&w, false);
    let mut inputs = Vec::new();
    for &(reg, val) in &prog.inputs {
        if reg == Reg::V(0) {
            inputs.push((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ));
        } else if reg == Reg::V(1) {
            inputs.push((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ));
        }
    }
    let io = Io {
        inputs,
        ..Io::default()
    };
    let m = emit_fragment_root(&prog, &io, &root, &bindings).expect("emit fragment implicit lod");
    dump_module("slot_guard_frag_implicit_lod", &m.words);

    // Neither `image_sample` nor `image_get_lod` may wrap its uniform slot in
    // a per-lane `OpSelect` (this lane-local fragment module has no ballot).
    let entry = entry_insts(&m.words);
    let defs = entry_defs(&entry);
    let image_calls: Vec<&[u32]> = entry
        .iter()
        .filter(|(op, a)| *op == OP_FN_CALL && fn_is_image_helper(&m.words, a[2]))
        .map(|(_, a)| *a)
        .collect();
    assert_eq!(image_calls.len(), 2, "image_sample and image_get_lod calls");
    for call in image_calls {
        assert!(
            !matches!(defs.get(&call[3]), Some(&(OP_SEL, _))),
            "lane-local fragment implicit-LOD must not diverge quad with per-lane OpSelect"
        );
    }

    // Run 4-lane quad: lane 0 at u=0.0, lanes 1..3 at 0.25/0.5/0.75 on 64x64 ->
    // mip 2! Only lane 0 is active in EXEC, yet its LOD must reflect the
    // inactive/helper lanes' coordinates (mip 2, not mip 0)!
    let mut push = [0u32; 16];
    push[0] = 1;
    push[3] = T_WORD3_2D;
    push[8] = 1;
    let mut imgs = WaveImages::default();
    imgs.sampled_2d_mips.insert(
        1,
        vec![
            (64, 64, vec![[111, 0, 0, 0]; 64 * 64]),
            (32, 32, vec![[222, 0, 0, 0]; 32 * 32]),
            (16, 16, vec![[333, 0, 0, 0]; 16 * 16]),
        ],
    );
    let lane_inputs = vec![
        vec![(30, 0, [0.0f32.to_bits(), 0.0f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.25f32.to_bits(), 0.25f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.75f32.to_bits(), 0.75f32.to_bits(), 0, 0])],
    ];
    let mut mem = BTreeMap::new();
    let out = eval_spirv_stage_wave_images_with(
        &m.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut imgs,
        FragmentSimConfig {
            helper_mask: 0b1110, // lanes 1..3 are helpers
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(
        out[&(30, 0)][0],
        333,
        "quad derivatives from off/helper lanes must select mip 2"
    );
    assert_eq!(
        out[&(30, 0)][1],
        2.0f32.to_bits(),
        "image_get_lod must report clamped mip 2 from off/helper lanes"
    );
}

/// Straight-line `s_buffer_load_dword` through a `v_readfirstlane_b32` V# has
/// no EXEC-dependent gate on its limit: scalar loads run whatever EXEC is, and
/// `v_readfirstlane_b32` reads lane 0 when EXEC is empty.
#[test]
fn s_buffer_load_through_readfirstlane_has_no_exec_gate() {
    const DATA: u64 = 0x0000_0003_0000_3000;
    const OUT: u64 = 0x0000_0004_0000_4000;

    let w = vec![
        0x7E02_0200u32, // v_mov_b32 v1, s0 (base_lo)
        0x7E04_0201,    // v_mov_b32 v2, s1 (base_hi)
        0x7E06_0202,    // v_mov_b32 v3, s2 (num_records)
        0x7E08_0203,    // v_mov_b32 v4, s3 (word3)
        0xBE8E_047E,    // s_mov_b64 s[14:15], exec
        0x7DA8_0004,    // v_cmpx_gt_u32 exec, s4, v0 (active iff v0 < s4)
        0x7E30_0501,    // v_readfirstlane_b32 s24, v1
        0x7E32_0502,    // v_readfirstlane_b32 s25, v2
        0x7E34_0503,    // v_readfirstlane_b32 s26, v3
        0x7E36_0504,    // v_readfirstlane_b32 s27, v4
        0xF420_070C,    // s_buffer_load_dword s28, s[24:27], null offset:0
        0xFA00_0000,
        0xBEFE_040E,    // s_mov_b64 exec, s[14:15]
        0x7E0A_0218,    // v_mov_b32 v5, s24 (readfirstlane result)
        0x7E0C_021C,    // v_mov_b32 v6, s28 (s_buffer_load result)
        0x3410_0083,    // v_lshlrev_b32 v8, 3, v0 (lane * 8)
        0xE074_1000,    // buffer_store_dwordx2 v[5:6], v8, s[8:11], null offen
        0x7D02_0508,
        S_ENDPGM,
    ];

    let (root, bindings) = push_constants_root(12);
    let prog = build(&w, false);
    let m = emit_compute_root(&prog, &thread_id_io(&prog), &root, &bindings, [32, 1, 1], 0)
        .expect("emit s_buffer_load through readfirstlane");
    dump_module("slot_guard_s_buffer_load_readfirstlane", &m.words);

    let insts = instructions(&m.words);
    let u32_ty = type_32(&insts, 21);
    let entry = entry_insts(&m.words);
    let defs = entry_defs(&entry);

    assert_eq!(
        entry.iter().filter(|(op, _)| *op == OP_BALLOT).count(),
        0,
        "entry has no inline ballots; readfirstlane sites call the outlined helper"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_BALLOT).count(),
        1,
        "all four readfirstlane sites share one outlined helper ballot; s_buffer_load adds none"
    );
    assert_eq!(
        entry
            .iter()
            .filter(|(op, a)| *op == OP_FN_CALL && a[0] == u32_ty && a.len() == 5)
            .count(),
        4,
        "four calls to the outlined readfirstlane helper"
    );
    let sbuf_call = entry
        .iter()
        .find(|(op, a)| *op == OP_FN_CALL && a[0] == u32_ty && a.len() == 6)
        .map(|(_, a)| *a)
        .expect("s_buffer_load helper call");
    let &(OP_SEL, end_sel) = defs.get(&sbuf_call[5]).expect("buffer_end select") else {
        panic!("expected smem_buffer_end OpSelect");
    };
    assert!(
        !is_ballot_zero_test(&insts, end_sel[2]),
        "s_buffer_load limit must not be gated by a ballot"
    );

    // Both empty wave (s4 = 0, readfirstlane reads lane 0) and active wave
    // (s4 = 16) read DATA without any EXEC gate on the scalar load.
    for active in [0u32, 16] {
        let mut mem = BTreeMap::from([(DATA, 0xCAFE_BABEu32)]);
        let push = [
            DATA as u32,
            (DATA >> 32) as u32,
            16,
            0,
            active,
            0,
            0,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
            256,
            0,
        ];
        let mut imgs = WaveImages::default();
        eval_spirv_wave_images(&m.words, &push, 32, &mut mem, &mut imgs);
        assert_eq!(mem[&OUT], DATA as u32, "active={active} readfirstlane");
        assert_eq!(mem[&(OUT + 4)], 0xCAFE_BABE, "active={active} s_buffer_load");
    }
}

/// `s_cselect` between a `v_readfirstlane_b32` descriptor and a fallback
/// descriptor has no EXEC-dependent select on `s_buffer_load_dword`'s limit.
#[test]
fn s_cselect_between_readfirstlane_and_fallback_has_no_load_gate() {
    const DATA: u64 = 0x0000_0003_0000_3000;
    const DATA_RFL: u64 = 0x0000_0003_0000_3100;
    const OUT: u64 = 0x0000_0004_0000_4000;

    let mut w = Vec::new();
    mov_v_lit(&mut w, 1, DATA_RFL as u32);
    mov_v_lit(&mut w, 2, (DATA_RFL >> 32) as u32);
    mov_v_lit(&mut w, 3, 16);
    mov_v_lit(&mut w, 4, 0);
    w.extend([
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0x7DA8_0004, // v_cmpx_gt_u32 exec, s4, v0 (active iff v0 < s4)
        0x7E30_0501, // v_readfirstlane_b32 s24, v1
        0x7E32_0502, // v_readfirstlane_b32 s25, v2
        0x7E34_0503, // v_readfirstlane_b32 s26, v3
        0x7E36_0504, // v_readfirstlane_b32 s27, v4
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xBF06_8105, // s_cmp_eq_u32 s5, 1 (SCC = (s5 == 1))
    ]);
    for d in 0..4u32 {
        // s_cselect_b32 s[16+d], s[24+d], s[0+d]
        w.push(0x8500_0000 | ((16 + d) << 16) | (d << 8) | (24 + d));
    }
    w.extend([
        0xF420_0708, // s_buffer_load_dword s28, s[16:19], null offset:0
        0xFA00_0000,
        0x7E0A_021C, // v_mov_b32 v5, s28
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0
        0xE070_1000, // buffer_store_dword v5, v8, s[8:11], null offen
        0x7D02_0508,
        S_ENDPGM,
    ]);

    let (root, bindings) = push_constants_root(12);
    let prog = build(&w, false);
    let m = emit_compute_root(&prog, &thread_id_io(&prog), &root, &bindings, [32, 1, 1], 0)
        .expect("emit cselect fallback");
    dump_module("slot_guard_s_buffer_load_cselect", &m.words);

    let insts = instructions(&m.words);
    let u32_ty = type_32(&insts, 21);
    let entry = entry_insts(&m.words);
    let defs = entry_defs(&entry);
    assert_eq!(
        entry.iter().filter(|(op, _)| *op == OP_BALLOT).count(),
        0,
        "entry has no inline ballots; readfirstlane sites call the outlined helper"
    );
    assert_eq!(
        insts.iter().filter(|(op, _)| *op == OP_BALLOT).count(),
        1,
        "all four readfirstlane sites share one outlined helper ballot; s_buffer_load adds none"
    );
    assert_eq!(
        entry
            .iter()
            .filter(|(op, a)| *op == OP_FN_CALL && a[0] == u32_ty && a.len() == 5)
            .count(),
        4,
        "four calls to the outlined readfirstlane helper"
    );
    let sbuf_call = entry
        .iter()
        .find(|(op, a)| *op == OP_FN_CALL && a[0] == u32_ty && a.len() == 6)
        .map(|(_, a)| *a)
        .expect("s_buffer_load helper call");
    let &(OP_SEL, end_sel) = defs.get(&sbuf_call[5]).expect("buffer_end select") else {
        panic!("expected smem_buffer_end OpSelect");
    };
    assert!(
        !is_ballot_zero_test(&insts, end_sel[2]),
        "cselect fallback load must not carry a ballot gate on its limit"
    );

    let run = |select_rfl: u32| -> u32 {
        let mut mem = BTreeMap::from([(DATA, 0xCAFE_BABEu32), (DATA_RFL, 0x1122_3344)]);
        let push = [
            DATA as u32,
            (DATA >> 32) as u32,
            16,
            0,
            0, // s4 = 0 (empty wave at readfirstlane)
            select_rfl,
            0,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
            256,
            0,
        ];
        let mut imgs = WaveImages::default();
        eval_spirv_wave_images(&m.words, &push, 32, &mut mem, &mut imgs);
        mem[&OUT]
    };
    assert_eq!(
        run(0),
        0xCAFE_BABE,
        "selecting fallback must read DATA even when readfirstlane ran with EXEC == 0"
    );
    assert_eq!(
        run(1),
        0x1122_3344,
        "selecting readfirstlane descriptor reads lane 0's DATA_RFL"
    );
}

/// Lane-varying `image_gather4_lz` in a fragment shader uses per-lane slot
/// selection rather than `quad_any`, so it must not declare
/// `GroupNonUniformQuad`.
#[test]
fn fragment_lane_varying_gather4_declares_no_quad_capability() {
    const OP_QUAD_SWAP: u32 = 366;
    let (root, bindings) = push_constants_root(16);
    let mut w = vec![
        0x7E08_02F0u32, // v_mov_b32 v4, 0.5
        0x7E0A_02F0,    // v_mov_b32 v5, 0.5
    ];
    for k in 6..10u32 {
        mov_v_lit(&mut w, k, 0xDEAD_0000 | k);
    }
    w.extend([
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0x7C22_08FF, // v_cmpx_lt_f32 exec, 0.1, v4
        0.1f32.to_bits(),
        0xBE86_047E,                           // s_mov_b64 s[6:7], exec (T# lane-varying)
        mimg_w0(0x047, 1, 0x1, false, false),  // image_gather4_lz 2D
        mimg_w1(6, 4, 0, Some(8)),
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xF800_080F, // exp mrt0 v6, v7, v8, v9 done
        (9 << 24) | (8 << 16) | (7 << 8) | 6,
        S_ENDPGM,
    ]);
    let p = build(&w, false);
    let m = emit_fragment_root_with_options(
        &p,
        &Io::default(),
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .expect("emit fragment lane-varying gather4_lz");
    dump_module("slot_guard_frag_lane_varying_gather4", &m.words);
    let insts = instructions(&m.words);
    assert!(
        !insts
            .iter()
            .any(|(op, a)| *op == OP_CAPABILITY && a[0] == 68),
        "lane-varying fragment gather4_lz must not declare GroupNonUniformQuad"
    );
    assert!(
        !opcodes(&m.words).contains(&OP_QUAD_SWAP),
        "lane-varying fragment gather4_lz must not emit OpGroupNonUniformQuadSwap"
    );
}

/// Ladder CFG (`B0 -> {B1, B2}`, `B1 -> {B2, B3}`): `B1` narrows EXEC and
/// builds a V# via `v_readfirstlane_b32`, and `B3` runs `s_buffer_load_dword`
/// behind the branch. The emitted limit for the load must not reference any
/// EXEC value from another block.
#[test]
fn s_buffer_load_in_ladder_behind_branch_limit_uses_no_other_block_exec() {
    const DATA: u64 = 0x0000_0003_0000_3000;
    const OUT: u64 = 0x0000_0004_0000_4000;

    let w = vec![
        0x7E02_0200u32, //  0: B0: v_mov_b32 v1, s0
        0x7E04_0201,    //  1:     v_mov_b32 v2, s1
        0x7E06_0202,    //  2:     v_mov_b32 v3, s2
        0x7E08_0203,    //  3:     v_mov_b32 v4, s3
        0xBF06_8004,    //  4:     s_cmp_eq_u32 s4, 0
        0xBF85_0009,    //  5:     s_cbranch_scc1 +9 -> 15 (B2)
        0xBE8E_047E,    //  6: B1: s_mov_b64 s[14:15], exec
        0x7DA8_0005,    //  7:     v_cmpx_gt_u32 exec, s5, v0
        0x7E30_0501,    //  8:     v_readfirstlane_b32 s24, v1
        0x7E32_0502,    //  9:     v_readfirstlane_b32 s25, v2
        0x7E34_0503,    // 10:     v_readfirstlane_b32 s26, v3
        0x7E36_0504,    // 11:     v_readfirstlane_b32 s27, v4
        0xBEFE_040E,    // 12:     s_mov_b64 exec, s[14:15]
        0xBF06_8104,    // 13:     s_cmp_eq_u32 s4, 1
        0xBF85_0006,    // 14:     s_cbranch_scc1 +6 -> 21 (B3)
        0xBE9C_03AA,    // 15: B2: s_mov_b32 s28, 42
        0x7E0A_021C,    // 16:     v_mov_b32 v5, s28
        0x3410_0082,    // 17:     v_lshlrev_b32 v8, 2, v0
        0xE070_1000,    // 18:     buffer_store_dword v5, v8, s[8:11], null offen
        0x7D02_0508,    // 19:
        S_ENDPGM,       // 20:
        0xF420_070C,    // 21: B3: s_buffer_load_dword s28, s[24:27], null offset:0
        0xFA00_0000,    // 22:
        0x7E0A_021C,    // 23:     v_mov_b32 v5, s28
        0x3410_0082,    // 24:     v_lshlrev_b32 v8, 2, v0
        0xE070_1000,    // 25:     buffer_store_dword v5, v8, s[8:11], null offen
        0x7D02_0508,    // 26:
        S_ENDPGM,       // 27:
    ];

    let (root, bindings) = push_constants_root(12);
    let prog = build(&w, false);
    let m = emit_compute_root(&prog, &thread_id_io(&prog), &root, &bindings, [32, 1, 1], 0)
        .expect("emit ladder s_buffer_load");
    dump_module("slot_guard_s_buffer_load_ladder", &m.words);

    let insts = instructions(&m.words);
    let u32_ty = type_32(&insts, 21);
    let bool_ty = bool_type_id(&insts);
    let entry = entry_insts(&m.words);
    let defs = entry_defs(&entry);

    let mut cur_bb = 0u32;
    let mut block_of: HashMap<u32, u32> = HashMap::new();
    let mut bool_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut sbuf_call: Option<(u32, &[u32])> = None;
    for &(op, a) in &entry {
        if op == OP_LABEL {
            cur_bb = a[0];
            continue;
        }
        if a.len() >= 2 && !matches!(op, 246 | 247 | 248 | 249 | 250 | 253 | 254 | 62) {
            block_of.insert(a[1], cur_bb);
            if a[0] == bool_ty {
                bool_ids.insert(a[1]);
            }
        }
        if op == OP_FN_CALL && a[0] == u32_ty && a.len() == 6 {
            sbuf_call = Some((cur_bb, a));
        }
    }
    let (load_bb, call) = sbuf_call.expect("s_buffer_load helper call");
    assert!(
        entry.iter().any(|(op, _)| *op == OP_PHI),
        "ladder must lift values across branch with OpPhi"
    );

    // Walk the load's limit (`call[5]`) through non-phi/non-constant defs:
    // every instruction must live in `load_bb`, with no ballot and no bool
    // (EXEC) value from another block.
    let mut stack = vec![call[5]];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(&(op, ops)) = defs.get(&id) {
            assert_eq!(
                block_of.get(&id).copied(),
                Some(load_bb),
                "s_buffer_load limit def %{id} must stay in load block"
            );
            assert_ne!(op, OP_BALLOT, "s_buffer_load limit must not ballot");
            let inputs = if op == OP_COMPOSITE_EXTRACT {
                &ops[2..3]
            } else {
                &ops[2..]
            };
            for &arg in inputs {
                if bool_ids.contains(&arg) {
                    assert_eq!(
                        block_of.get(&arg).copied(),
                        Some(load_bb),
                        "s_buffer_load limit must not reference bool/EXEC %{arg} from another block"
                    );
                }
                if defs.contains_key(&arg) {
                    stack.push(arg);
                }
            }
        }
    }

    let &(OP_SEL, end_sel) = defs.get(&call[5]).expect("buffer_end select") else {
        panic!("expected smem_buffer_end OpSelect");
    };
    assert!(
        !is_ballot_zero_test(&insts, end_sel[2]),
        "ladder s_buffer_load limit must not be gated by a ballot"
    );

    let run = |branch: u32, active: u32, desc: [u32; 4]| -> u32 {
        let mut mem = BTreeMap::from([(DATA, 0xCAFE_BABEu32)]);
        let push = [
            desc[0],
            desc[1],
            desc[2],
            desc[3],
            branch,
            active,
            0,
            0,
            OUT as u32,
            (OUT >> 32) as u32,
            256,
            0,
        ];
        let mut imgs = WaveImages::default();
        eval_spirv_wave_images(&m.words, &push, 32, &mut mem, &mut imgs);
        mem[&OUT]
    };
    let valid = [DATA as u32, (DATA >> 32) as u32, 16, 0];
    assert_eq!(run(0, 0, valid), 42, "B0 -> B2");
    assert_eq!(run(1, 0, valid), 0xCAFE_BABE, "B0 -> B1 (empty, lane 0) -> B3");
    assert_eq!(run(1, 16, valid), 0xCAFE_BABE, "B0 -> B1 (active) -> B3");
    assert_eq!(run(2, 16, valid), 42, "B0 -> B1 -> B2");
}

/// Every vector V# buffer path (raw & structured `buffer_load*`,
/// `buffer_store*`, `buffer_atomic_*` with `glc=1`/`glc=0`, static
/// `tbuffer_{load,store}_format_*`, and runtime `buffer_{load,store}_format_*`)
/// treats a descriptor whose `word3[31:30] != 0` (e.g. a T# record holding a
/// small image slot like `0x1f34` or `0xdc` in word 0) as unbound: loads and
/// returning atomics give 0, stores and atomics do not touch memory near
/// address 0, and real V# bounds checks are unchanged.
#[test]
fn vsharp_type_guard_rejects_tsharp_across_all_buffer_paths() {
    const TABLE: u64 = 0x0000_0002_0000_0000;
    const OUT: u64 = 0x0000_0003_0000_0000;
    const T_SLOT_A: u32 = 0x1F34;
    const T_SLOT_B: u32 = 0x00DC;
    const POISON: u32 = 0xDEAD_BEEF;

    let out_store = |reg: u32, off: u32| -> [u32; 2] { [0xDC70_8000 | off, (4 << 16) | (reg << 8)] };
    let mubuf = |op: u32, data: u32, addr: u32, offen: bool, idxen: bool, glc: bool| -> [u32; 2] {
        [
            0xE000_0000
                | (op << 18)
                | (u32::from(glc) << 14)
                | (u32::from(idxen) << 13)
                | (u32::from(offen) << 12),
            (u32::from(crate::gfx10::NULL) << 24) | (data << 8) | addr,
        ]
    };
    let mtbuf = |op: u32, data: u32, addr: u32| -> [u32; 2] {
        [
            0xE800_0000 | (20 << 19) | (op << 16) | (1 << 12), // 32_UINT, offen
            (u32::from(crate::gfx10::NULL) << 24) | (data << 8) | addr,
        ]
    };

    // 1. Loads across every vector V# family:
    //    buffer_load_dword (raw/offen & structured/idxen), buffer_load_ubyte,
    //    tbuffer_load_format_x, buffer_load_format_xyzw.
    let mut load_w = vec![
        0x7E00_0280u32, // v0 = 0 (OUT byte offset)
        0x7E02_0280,    // v1 = 0 (addr/index)
    ];
    load_w.extend(mubuf(0x00C, 4, 1, true, false, false)); // buffer_load_dword offen
    load_w.extend(mubuf(0x00C, 5, 1, false, true, false)); // buffer_load_dword idxen
    load_w.extend(mubuf(0x008, 6, 1, true, false, false)); // buffer_load_ubyte
    load_w.extend(mtbuf(0, 7, 1)); // tbuffer_load_format_x
    load_w.extend(mubuf(0x003, 8, 1, true, false, false)); // buffer_load_format_xyzw
    for (slot, vreg) in [4u32, 5, 6, 7, 8, 9, 10, 11].iter().enumerate() {
        load_w.extend(out_store(*vreg, 4 * slot as u32));
    }
    load_w.push(S_ENDPGM);
    let load_mod = emit_compute(&build(&load_w, false), &no_io(), 6, [1, 1, 1]).expect("emit loads");
    dump_module("vsharp_type_guard_loads", &load_mod.words);

    let make_mem = || {
        let mut mem = BTreeMap::new();
        for addr in [u64::from(T_SLOT_A), u64::from(T_SLOT_B)] {
            for i in 0..8u64 {
                mem.insert(addr + 4 * i, POISON);
            }
        }
        for i in 0..8u64 {
            mem.insert(TABLE + 4 * i, 1000 + i as u32);
        }
        mem
    };

    // T# records (TYPE = 2, 3, and 1; including DST_SEL = 1111 = 0x249):
    // every vector load path must return 0 and never touch memory at T_SLOT_A / T_SLOT_B.
    for (slot, word3) in [
        (T_SLOT_A, T_WORD3_2D),                       // TYPE = 2 (2D T#)
        (T_SLOT_B, 0xD000_0FAC),                      // TYPE = 3 (Cube T#)
        (T_SLOT_A, 0x8001_4249),                      // TYPE = 2, FORMAT = 32_UINT, DST_SEL = 1111
        (T_SLOT_B, 0x4001_4FAC),                      // TYPE = 1
    ] {
        let mut mem = make_mem();
        let push = [slot, 0, 0x100, word3, OUT as u32, (OUT >> 32) as u32];
        eval_spirv(&load_mod.words, &push, &mut mem);
        let got: Vec<u32> = (0..8u64).map(|i| mem[&(OUT + 4 * i)]).collect();
        assert_eq!(got, vec![0; 8], "T# slot={slot:#x} word3={word3:#x}");
    }

    // Real V# (TYPE = 0, FORMAT = 32_UINT, DST_SEL = XYZW) still loads in-bounds
    // and zeroes out-of-bounds (size = 0) unchanged.
    {
        let mut mem = make_mem();
        let push = [
            TABLE as u32,
            ((TABLE >> 32) as u32 & 0xFFFF) | (4 << 16),
            4,
            0x0101_4FAC,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv(&load_mod.words, &push, &mut mem);
        let got: Vec<u32> = (0..8u64).map(|i| mem[&(OUT + 4 * i)]).collect();
        assert_eq!(
            got,
            vec![1000, 1000, 1000 & 0xFF, 1000, 1000, 0, 0, 0]
        );

        let mut mem_oob = make_mem();
        let push_oob = [
            TABLE as u32,
            ((TABLE >> 32) as u32 & 0xFFFF) | (4 << 16),
            0,
            0x0101_4FAC,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv(&load_mod.words, &push_oob, &mut mem_oob);
        let got_oob: Vec<u32> = (0..8u64).map(|i| mem_oob[&(OUT + 4 * i)]).collect();
        assert_eq!(got_oob, vec![0; 8], "real V# OOB bounds unchanged");
    }

    // 2. Stores & atomics across every V# family:
    //    buffer_store_dword, buffer_store_byte, tbuffer_store_format_x,
    //    buffer_store_format_xyzw, buffer_atomic_add (glc=1 & glc=0).
    for (label, inst_words, returns_zero) in [
        ("buffer_store_dword", mubuf(0x01C, 8, 1, true, false, false), false),
        ("buffer_store_byte", mubuf(0x018, 8, 1, true, false, false), false),
        ("tbuffer_store_format_x", mtbuf(4, 8, 1), false),
        ("buffer_store_format_xyzw", mubuf(0x007, 8, 1, true, false, false), false),
        ("buffer_atomic_add_ret", mubuf(0x032, 8, 1, true, false, true), true),
        ("buffer_atomic_add_noret", mubuf(0x032, 8, 1, true, false, false), false),
    ] {
        let mut w = vec![
            0x7E00_0280u32, // v0 = 0
            0x7E02_0280,    // v1 = 0
            0x7E10_0287,    // v8 = 7
            0x7E12_0288,    // v9 = 8
            0x7E14_0289,    // v10 = 9
            0x7E16_028A,    // v11 = 10
        ];
        w.extend(inst_words);
        w.extend(out_store(8, 0));
        w.push(S_ENDPGM);
        let m = emit_compute(&build(&w, false), &no_io(), 6, [1, 1, 1])
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        dump_module(&format!("vsharp_type_guard_{label}"), &m.words);

        let mut mem = make_mem();
        let push_tsharp = [
            T_SLOT_A,
            0,
            0x100,
            0x9001_4FAC, // TYPE = 2 (T#), even with valid format/DST_SEL bits!
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv(&m.words, &push_tsharp, &mut mem);
        assert_eq!(
            mem[&u64::from(T_SLOT_A)],
            POISON,
            "{label}: T# in V# slot must not touch memory at T_SLOT_A"
        );
        assert_eq!(
            mem[&OUT],
            if returns_zero { 0 } else { 7 },
            "{label}: returning atomic must return 0 on T# word3"
        );

        // Real V# (TYPE = 0) writes / updates memory normally.
        let mut mem_real = make_mem();
        let push_real = [
            TABLE as u32,
            (TABLE >> 32) as u32,
            64,
            0x0101_4FAC,
            OUT as u32,
            (OUT >> 32) as u32,
        ];
        eval_spirv(&m.words, &push_real, &mut mem_real);
        assert_ne!(mem_real[&TABLE], 1000, "{label}: real V# must write");
        assert_eq!(
            mem_real[&OUT],
            if returns_zero { 1000 } else { 7 },
            "{label}: real V# return value"
        );
    }
}

/// Constant `word3` folds the vector V# type check away at compile time
/// (`buffer_load_dword`, `buffer_load_format_x`, `buffer_store_format_x`), and
/// `s_buffer_load_dword*` never checks word 3 (even with dynamic or missing
/// word 3, matching RDNA2 SMEM hardware).
#[test]
fn vsharp_constant_word3_folds_and_root_without_word3_skips_test() {
    const TABLE: u64 = 0x0000_0002_0000_0000;
    const OUT: u64 = 0x0000_0003_0000_0000;

    // 1. Constant T# word3 = 0x9000_0FAC on buffer_load_dword,
    //    buffer_load_format_x, and buffer_store_format_x: folds away
    //    mubuf_bounds and rt_load_fn completely without touching memory.
    let w_const_bad = [
        0xBE83_03FFu32,
        0x9001_4FAC, // s_mov_b32 s3, 0x9001_4FAC (constant T# TYPE == 2, 32_UINT)
        0x7E00_0280, // v0 = 0
        0x7E10_0287, // v8 = 7
        0xE030_1000, // buffer_load_dword v4, v0, s[0:3], null offen
        0x7D00_0400,
        0xE000_1000, // buffer_load_format_x v5, v0, s[0:3], null offen
        0x7D00_0500,
        0xE010_1000, // buffer_store_format_x v8, v0, s[0:3], null offen
        0x7D00_0800,
        0xDC70_8000,
        0x0004_0400, // OUT[0] = v4
        0xDC70_8004,
        0x0004_0500, // OUT[1] = v5
        S_ENDPGM,
    ];
    let m_bad = emit_compute(&build(&w_const_bad, false), &no_io(), 6, [1, 1, 1]).expect("emit");
    dump_module("vsharp_const_word3_bad", &m_bad.words);
    let entry_bad = entry_insts(&m_bad.words);
    let bool_ty = bool_type_id(&instructions(&m_bad.words));
    assert!(
        !entry_bad
            .iter()
            .any(|(op, a)| *op == OP_FN_CALL && a[0] == bool_ty),
        "constant T# word3 must fold mubuf_bounds away without calling it"
    );
    // Only the 1 guarded_load call for buffer_load_dword (with `false`);
    // buffer_load_format_x and buffer_store_format_x fold away with 0 calls!
    assert_eq!(
        entry_bad
            .iter()
            .filter(|(op, _)| *op == OP_FN_CALL)
            .count(),
        1,
        "constant T# word3 must fold buffer_load_format_x and buffer_store_format_x away"
    );
    let mut mem_bad = BTreeMap::from([(TABLE, 0xCAFE_BABEu32)]);
    eval_spirv(
        &m_bad.words,
        &[TABLE as u32, (TABLE >> 32) as u32, 16, 0, OUT as u32, (OUT >> 32) as u32],
        &mut mem_bad,
    );
    assert_eq!(mem_bad[&TABLE], 0xCAFE_BABE, "folded store must not write");
    assert_eq!(mem_bad[&OUT], 0);
    assert_eq!(mem_bad[&(OUT + 4)], 0);

    // 2. Root-argument V# without word 3 (RootBlock binding only dwords 0..2 of
    //    RootShape::Descriptor): emits no 0x4000_0000 test and loads normally.
    let w_root3 = [
        0xF420_0200u32, // s_buffer_load_dword s8, s[0:3], null (s3 unbound!)
        0xFA00_0000,
        0x7E00_0280,
        0x7E02_0208,
        0xDC70_8000,
        0x0004_0100,
        S_ENDPGM,
    ];
    let root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Constants(2)], false)
        .expect("root");
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (4, SgprBinding::Constant { field: 1, dword: 0 }),
        (5, SgprBinding::Constant { field: 1, dword: 1 }),
    ];
    let m_root3 =
        emit_compute_root(&build(&w_root3, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .expect("root descriptor without word 3 must emit");
    dump_module("vsharp_root_no_word3", &m_root3.words);
    let insts_r3 = instructions(&m_root3.words);
    let u32_r3 = type_32(&insts_r3, 21);
    assert!(
        !insts_r3.iter().any(|(op, a)| *op == OP_CONSTANT
            && a[0] == u32_r3
            && a[2] == 0x4000_0000),
        "s_buffer_load must never emit 0x4000_0000 word-3 type limit"
    );
    let mut mem_r3 = BTreeMap::from([(TABLE, 0x7788_99AAu32)]);
    eval_spirv(
        &m_root3.words,
        &[TABLE as u32, (TABLE >> 32) as u32, 16, T_WORD3_2D, OUT as u32, (OUT >> 32) as u32],
        &mut mem_r3,
    );
    assert_eq!(mem_r3[&OUT], 0x7788_99AA);
}

/// A constant non-buffer word 3 (`>= 0x4000_0000`) folds as unbound before the
/// V#-only `ADD_TID_ENABLE` graphics refusal and non-identity store `DST_SEL`
/// refusal.
#[test]
fn constant_non_buffer_word3_folds_before_vsharp_refusals() {
    const TABLE: u64 = 0x0000_0002_0000_0000;

    // 1. Fragment load with word3 = 0x9080_0FAC (bit 23 set, TYPE = 2): emits
    //    without "buffer add_tid in graphics stage" and exports zeros.
    let w_frag = [
        0xBE83_03FFu32,
        0x9080_0FAC, // s_mov_b32 s3, 0x9080_0FAC
        0x7E00_0280, // v_mov_b32 v0, 0
        0xE00C_1000, // buffer_load_format_xyzw v[4:7], v0, s[0:3], null offen
        0x7D00_0400,
        0xF800_080F, // exp mrt0 v4, v5, v6, v7 done
        (7 << 24) | (6 << 16) | (5 << 8) | 4,
        S_ENDPGM,
    ];
    let (root, bindings) = push_constants_root(4);
    let m_frag = emit_fragment_root(&build(&w_frag, false), &Io::default(), &root, &bindings)
        .expect("fragment constant non-buffer word3 with bit 23 must fold");
    dump_module("vsharp_const_non_buffer_frag_add_tid", &m_frag.words);
    let mut mem_frag = BTreeMap::from([(TABLE, 0xCAFE_BABEu32)]);
    let out_frag = eval_spirv_stage_wave(
        &m_frag.words,
        &[TABLE as u32, (TABLE >> 32) as u32, 16, 0],
        1,
        &mut mem_frag,
        &[],
    );
    assert_eq!(out_frag[&(30, 0)], vec![0, 0, 0, 0]);

    // 2. Compute store with word3 = 0x9001_4000 (format 32_UINT, non-identity
    //    DST_SEL = 0, TYPE = 2): emits without "buffer store dst_sel" and
    //    writes nothing.
    let w_store = [
        0xBE83_03FFu32,
        0x9001_4000, // s_mov_b32 s3, 0x9001_4000
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E10_0287, // v_mov_b32 v8, 7
        0xE010_1000, // buffer_store_format_x v8, v0, s[0:3], null offen
        0x7D00_0800,
        S_ENDPGM,
    ];
    let m_store = emit_compute(&build(&w_store, false), &no_io(), 4, [1, 1, 1])
        .expect("compute constant non-buffer word3 with non-identity dst_sel must fold");
    dump_module("vsharp_const_non_buffer_store_dst_sel", &m_store.words);
    let mut mem_store = BTreeMap::from([(TABLE, 0xCAFE_BABEu32)]);
    eval_spirv(
        &m_store.words,
        &[TABLE as u32, (TABLE >> 32) as u32, 16, 0],
        &mut mem_store,
    );
    assert_eq!(mem_store[&TABLE], 0xCAFE_BABE, "folded store must not write");
}

/// No `OpFunctionParameter` in any image helper (`image_load`, `image_load_mip`,
/// `image_sample_lz` 2D & Cube, `image_gather4_lz`, `image_get_lod`,
/// `image_get_resinfo` 2D & Cube, `image_store`, `image_atomic_add`,
/// `image_atomic_inc` CAS) may be decorated `NonUniform` (lavapipe crashes on
/// `SpvDecorationNonUniform` on function parameters). Instead, the helper's
/// `OpAccessChain` indexes a `NonUniform`-decorated `OpCopyObject` inside the
/// helper body.
#[test]
fn no_function_parameter_is_decorated_non_uniform() {
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_DECORATE: u32 = 71;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_VARIABLE: u32 = 59;
    const DECORATION_NON_UNIFORM: u32 = 5300;
    const STORAGE_UNIFORM_CONSTANT: u32 = 0;

    let assert_no_param_nonuniform = |label: &str, words: &[u32]| {
        let insts = instructions(words);
        let params: std::collections::HashSet<u32> = insts
            .iter()
            .filter(|(op, _)| *op == OP_FUNCTION_PARAMETER)
            .map(|(_, a)| a[1])
            .collect();
        let non_uniform: std::collections::HashSet<u32> = insts
            .iter()
            .filter(|(op, a)| *op == OP_DECORATE && a.get(1) == Some(&DECORATION_NON_UNIFORM))
            .map(|(_, a)| a[0])
            .collect();
        for &p in &params {
            assert!(
                !non_uniform.contains(&p),
                "{label}: OpFunctionParameter %{p} must not be decorated NonUniform"
            );
        }
        let desc_vars: std::collections::HashSet<u32> = insts
            .iter()
            .filter(|(op, a)| *op == OP_VARIABLE && a.get(2) == Some(&STORAGE_UNIFORM_CONSTANT))
            .map(|(_, a)| a[1])
            .collect();
        assert!(!desc_vars.is_empty(), "{label}: expected descriptor array variable");
        for (op, a) in &insts {
            if *op == OP_ACCESS_CHAIN && desc_vars.contains(&a[2]) {
                assert!(
                    non_uniform.contains(&a[3]),
                    "{label}: descriptor access index %{} must still be NonUniform",
                    a[3]
                );
            }
        }
    };

    let (root, bindings) = push_constants_root(16);
    let cases: &[(&str, Vec<u32>)] = &[
        (
            "image_load_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                mimg_w0(0x000, 1, 0xF, true, false),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
        (
            "image_load_mip_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                0x7E06_0280,
                mimg_w0(0x001, 1, 0xF, true, false),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
        (
            "image_sample_lz_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                mimg_w0(0x027, 1, 0xF, false, false),
                mimg_w1(4, 1, 0, Some(8)),
                S_ENDPGM,
            ],
        ),
        (
            "image_sample_lz_cube",
            vec![
                0x7E02_02F2,
                0x7E04_0280,
                0x7E06_0280,
                mimg_w0(0x027, 3, 0xF, false, false),
                mimg_w1(4, 1, 0, Some(8)),
                S_ENDPGM,
            ],
        ),
        (
            "image_gather4_lz_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                mimg_w0(0x047, 1, 0x1, false, false),
                mimg_w1(4, 1, 0, Some(8)),
                S_ENDPGM,
            ],
        ),
        (
            "image_get_resinfo_2d",
            vec![
                0x7E02_0280,
                mimg_w0(0x00E, 1, 0xF, false, false),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
        (
            "image_get_resinfo_cube",
            vec![
                0x7E02_0280,
                mimg_w0(0x00E, 3, 0xF, false, false),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
        (
            "image_store_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                0x7E08_0280,
                0x7E0A_0280,
                0x7E0C_0280,
                0x7E0E_0280,
                mimg_w0(0x008, 1, 0xF, true, false),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
        (
            "image_atomic_add_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                0x7E08_0281,
                mimg_w0(0x011, 1, 0x1, true, true),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
        (
            "image_atomic_inc_cas_2d",
            vec![
                0x7E02_0280,
                0x7E04_0280,
                0x7E08_0285,
                mimg_w0(0x01B, 1, 0x1, true, true),
                mimg_w1(4, 1, 0, None),
                S_ENDPGM,
            ],
        ),
    ];
    for (label, words) in cases {
        let m = emit_compute_root(&build(words, false), &no_io(), &root, &bindings, [1, 1, 1], 0)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert_no_param_nonuniform(label, &m.words);
    }
}

/// Scalar `s_buffer_load_dword*` ignores word 3 (including `0xDEAD_BEEF`,
/// T# word 3, and stale `Ty::Bool` masks in `s[base+3]`) and executes normally
/// when `EXEC == 0`.
#[test]
fn s_buffer_load_ignores_word3_and_exec_zero() {
    const HEAP: u64 = 0x0000_0001_0000_1000;
    const DATA: u64 = 0x0000_0003_0000_3000;
    const OUT: u64 = 0x0000_0004_0000_4000;

    // 1. Stale `Ty::Bool` EXEC mask in s3 + arbitrary `0xDEAD_BEEF` / T# word3:
    //    must compile cleanly (no "raw mask read") and read DATA.
    let w_stale_mask = [
        0xBE82_047Eu32, // s_mov_b64 s[2:3], exec (s3 is now Ty::Bool!)
        0xBE82_0390,    // s_mov_b32 s2, 16 (NUM_RECORDS = 16; s3 stays Ty::Bool!)
        0xF420_0200,    // s_buffer_load_dword s8, s[0:3], null
        0xFA00_0000,
        0x7E00_0280,
        0x7E02_0208,
        0xDC70_8000,
        0x0004_0100,
        S_ENDPGM,
    ];
    let m_stale =
        emit_compute(&build(&w_stale_mask, false), &no_io(), 6, [1, 1, 1]).expect("stale mask");
    let mut mem_stale = BTreeMap::from([(DATA, 0x1357_9BDFu32)]);
    eval_spirv(
        &m_stale.words,
        &[DATA as u32, (DATA >> 32) as u32, 16, 0xDEAD_BEEF, OUT as u32, (OUT >> 32) as u32],
        &mut mem_stale,
    );
    assert_eq!(mem_stale[&OUT], 0x1357_9BDF);

    let root = RootBlock::layout(
        &[
            RootShape::Heap(HeapKind::Resource),
            RootShape::Constants(1),
            RootShape::Descriptor,
        ],
        false,
    )
    .expect("root");
    let mut bindings = vec![
        (8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 })),
        (16, SgprBinding::Constant { field: 1, dword: 0 }),
    ];
    bindings.extend((0..4).map(|d| (40 + d as u8, SgprBinding::Descriptor { field: 2, dword: d })));

    // 2. `v_readlane_b32` ignores EXEC on RDNA2, and `s_buffer_load_dword`
    //    ignores EXEC: narrowing EXEC to 0 before `s_buffer_load_dword` must
    //    NOT zero the scalar load!
    let w_readlane = vec![
        0xBE89_0380, // s_mov_b32 s9, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD760_0006, // v_readlane_b32 s6, v1, 0
        (128 << 9) | 257,
        0x8F07_8506, // s_lshl_b32 s7, s6, 5
        0xF408_0604, // s_load_dwordx4 s[24:27], s[8:9], s7
        7 << 25,
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0x7DA8_0080, // v_cmpx_gt_u32 exec, 0, v0 (EXEC == 0!)
        0xF420_070C, // s_buffer_load_dword s28, s[24:27], null (runs with EXEC == 0!)
        0xFA00_0000,
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x7E08_021C, // v_mov_b32 v4, s28
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0
        0xE070_1000, // buffer_store_dword v4, v8, s[40:43], null offen
        0x7D0A_0408,
        S_ENDPGM,
    ];
    let p_rl = build(&w_readlane, false);
    let m_rl = emit_compute_root(&p_rl, &thread_id_io(&p_rl), &root, &bindings, [32, 1, 1], 0)
        .expect("readlane exec=0");
    let mut mem_rl = BTreeMap::new();
    for (i, &word) in [DATA as u32, (DATA >> 32) as u32, 16, 0xDEAD_BEEF].iter().enumerate() {
        mem_rl.insert(HEAP + 4 * i as u64, word);
    }
    mem_rl.insert(DATA, 0xCAFE_BABE);
    let push = vec![
        HEAP as u32,
        (HEAP >> 32) as u32,
        64,
        0,
        16,
        OUT as u32,
        (OUT >> 32) as u32,
        256,
        0,
    ];
    let mut imgs = WaveImages::default();
    eval_spirv_wave_images(&m_rl.words, &push, 32, &mut mem_rl, &mut imgs);
    assert_eq!(
        mem_rl[&OUT], 0xCAFE_BABE,
        "v_readlane_b32 + s_buffer_load under EXEC==0 must not be zeroed"
    );

    // 3. `v_readfirstlane_b32` runs while EXEC is nonzero (`v0 < 16`), THEN
    //    EXEC is narrowed to 0 before `s_buffer_load_dword`: the load has no
    //    EXEC gate of its own and returns 0xCAFE_BABE.
    let w_rf_then_zero = vec![
        0xBE89_0380, // s_mov_b32 s9, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0x7DA8_0010, // v_cmpx_gt_u32 exec, s16, v0 (half-active: 16 lanes on!)
        0x7E0C_0501, // v_readfirstlane_b32 s6, v1 (EXEC nonzero here!)
        0x8F07_8506, // s_lshl_b32 s7, s6, 5
        0xF408_0604, // s_load_dwordx4 s[24:27], s[8:9], s7
        7 << 25,
        0x7DA8_0080, // v_cmpx_gt_u32 exec, 0, v0 (EXEC == 0 now!)
        0xF420_070C, // s_buffer_load_dword s28, s[24:27], null
        0xFA00_0000,
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x7E08_021C, // v_mov_b32 v4, s28
        0x3410_0082, // v_lshlrev_b32 v8, 2, v0
        0xE070_1000, // buffer_store_dword v4, v8, s[40:43], null offen
        0x7D0A_0408,
        S_ENDPGM,
    ];
    let p_rf = build(&w_rf_then_zero, false);
    let m_rf = emit_compute_root(&p_rf, &thread_id_io(&p_rf), &root, &bindings, [32, 1, 1], 0)
        .expect("rf nonzero then exec=0");
    let mut mem_rf = BTreeMap::new();
    for (i, &word) in [DATA as u32, (DATA >> 32) as u32, 16, 0xDEAD_BEEF].iter().enumerate() {
        mem_rf.insert(HEAP + 4 * i as u64, word);
    }
    mem_rf.insert(DATA, 0xCAFE_BABE);
    eval_spirv_wave_images(&m_rf.words, &push, 32, &mut mem_rf, &mut imgs);
    assert_eq!(
        mem_rf[&OUT], 0xCAFE_BABE,
        "s_buffer_load must execute normally under EXEC == 0 after a nonzero readfirstlane"
    );
}

/// Findings 2, 3, and 6:
/// - Finding 2: Fragment narrowed `EXEC` followed by `s_wqm_b64` must NOT be
///   treated as all-active; an empty wave must not touch a garbage descriptor.
/// - Finding 3: Fragment with `uses_subgroup_ballot` and `ExecClass::Unsafe`
///   must apply `quad_any` before ballot so an active helper lane inside a
///   covered quad keeps its image read when covered lanes are off.
/// - Finding 6: Fragment implicit-LOD `image_sample` with lane-varying T# under
///   `HelperLanePolicy::Approximate` must use `quad_any` (not per-lane EXEC) so
///   helper lanes stay in `valid_bb` and preserve quad derivatives.
#[test]
fn fragment_narrowed_wqm_helper_reads_and_approx_implicit_lod_quad_gate() {
    const OP_QUAD_SWAP: u32 = 366;
    const HEAP: u64 = 0x0000_0001_0000_1000;

    let frag_io = |prog: &Program| {
        let mut inputs = Vec::new();
        for &(reg, val) in &prog.inputs {
            if reg == Reg::V(0) {
                inputs.push((
                    val,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                ));
            } else if reg == Reg::V(1) {
                inputs.push((
                    val,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                ));
            }
        }
        Io {
            inputs,
            ..Io::default()
        }
    };

    // 1. Finding 2: narrow EXEC to 0 (`v_cmpx_gt_f32 -1.0, v4`), then
    //    `s_wqm_b64 exec, exec` (still 0!), then `v_readfirstlane_b32` +
    //    `s_load_dwordx8` + `image_load`: must STILL gate the slot and touch
    //    no descriptor on the empty wave!
    let mut w2 = vec![
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xBE89_0380, // s_mov_b32 s9, 0
        0x7E04_0281, // v_mov_b32 v2, 1 (garbage heap record index)
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E0A_0280, // v_mov_b32 v5, 0
    ];
    for k in 6..10u32 {
        mov_v_lit(&mut w2, k, 0xDEAD_0000 | k);
    }
    w2.extend([
        0x7C28_08FF, // v_cmpx_gt_f32 exec, -1.0, v4 (all lanes have v4 >= 0 -> EXEC == 0!)
        (-1.0f32).to_bits(),
        0xBEFE_0A7E, // s_wqm_b64 exec, exec (still 0, yet in wqm.exact!)
        0x7E0C_0502, // v_readfirstlane_b32 s6, v2 (falls back to lane 0 -> index 1)
        0x8F07_8506, // s_lshl_b32 s7, s6, 5
        0xF40C_0604, // s_load_dwordx8 s[24:31], s[8:9], s7
        7 << 25,
        mimg_w0(0x000, 1, 0xF, true, false),
        mimg_w1(6, 3, 24, None),
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xF800_080F, // exp mrt0 v6, v7, v8, v9 done
        (9 << 24) | (8 << 16) | (7 << 8) | 6,
        S_ENDPGM,
    ]);
    let root2 = RootBlock::layout(&[RootShape::Heap(HeapKind::Resource)], false).expect("root2");
    let b2 = [(8, SgprBinding::Heap(HeapBinding::Ptr32 { field: 0 }))];
    let p2 = build(&w2, false);
    let m2 = emit_fragment_root(&p2, &frag_io(&p2), &root2, &b2).expect("finding 2 emit");
    let e2 = entry_insts(&m2.words);
    let d2 = entry_defs(&e2);
    let c2 = e2
        .iter()
        .find(|(op, a)| *op == OP_FN_CALL && fn_is_image_helper(&m2.words, a[2]))
        .expect("finding 2 image call")
        .1;
    assert!(
        matches!(d2.get(&c2[3]), Some(&(OP_SEL, _))),
        "narrowed s_wqm must still gate image slot"
    );
    let mut mem2 = BTreeMap::new();
    for (i, &word) in [GARBAGE_SLOT, 0, 0, T_WORD3_2D, 0, 0, 0, 0].iter().enumerate() {
        mem2.insert(HEAP + 32 + 4 * i as u64, word);
    }
    let mut imgs2 = WaveImages::default();
    let lane_in = vec![
        vec![(30, 0, [0.0f32.to_bits(), 0.0f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.25f32.to_bits(), 0.25f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0])],
        vec![(30, 0, [0.75f32.to_bits(), 0.75f32.to_bits(), 0, 0])],
    ];
    let out2 = eval_spirv_stage_wave_images_with(
        &m2.words,
        &[HEAP as u32, (HEAP >> 32) as u32, 64, 0],
        &mut mem2,
        &lane_in,
        &mut imgs2,
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert!(imgs2.fetches.is_empty(), "empty narrowed-WQM wave must not fetch");
    assert_eq!(out2[&(30, 0)][0], 0xDEAD_0006);

    // 2. Finding 3: Fragment with `uses_subgroup_ballot == true` (`s_cbranch_execz`
    //    on WqmWide), enters WQM, narrows EXEC (`v_cmpx_lt_f32 0.1, v4` so ONLY
    //    helper lanes 1..3 are active while covered lane 0 is OFF!), runs
    //    uniform `image_load`, restores WQM, and covered lane 0 reads helper
    //    lane 1's texel via quad-local `v_mov_b32_dpp quad_perm:[1,1,1,1]`.
    let (root3, b3) = push_constants_root(16);
    let mut w3 = vec![
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec (WqmWide)
        0xBF88_0001, // s_cbranch_execz +1 (real branch on WqmWide -> enables ballot without quad_any)
        0xBF80_0000, // s_nop 0
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
    ];
    for k in 6..10u32 {
        mov_v_lit(&mut w3, k, 0xDEAD_0000 | k);
    }
    w3.extend([
        0xBE8E_047E, // s_mov_b64 s[14:15], exec (save WQM)
        0x7C22_08FF, // v_cmpx_lt_f32 exec, 0.1, v4 (lane 0 OFF, helpers 1..3 ON -> Unsafe!)
        0.1f32.to_bits(),
        mimg_w0(0x000, 1, 0xF, true, false), // image_load v[6:9], v[2:3], s[0:7]
        mimg_w1(6, 2, 0, None),
        0xBEFE_040E, // s_mov_b64 exec, s[14:15] (restore WQM)
        0x7E14_02FA, // v_mov_b32_dpp v10, v6 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf
        0xFF00_5506,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xF800_080F, // exp mrt0 v10, v6, v7, v8 done
        (8 << 24) | (7 << 16) | (6 << 8) | 10,
        S_ENDPGM,
    ]);
    let p3 = build(&w3, false);
    let m3 = emit_fragment_root(&p3, &frag_io(&p3), &root3, &b3).expect("finding 3 emit");
    assert!(
        opcodes(&m3.words).contains(&OP_QUAD_SWAP),
        "Unsafe fragment image gate must emit quad_any (OpGroupNonUniformQuadSwap)"
    );
    let mut push3 = [0u32; 16];
    push3[0] = 1;
    push3[3] = T_WORD3_2D;
    let mut imgs3 = WaveImages::default();
    imgs3.sampled_2d.insert(1, (1, 1, vec![[0x1234_5678, 0, 0, 0]]));
    let mut mem3 = BTreeMap::new();
    let out3 = eval_spirv_stage_wave_images_with(
        &m3.words,
        &push3,
        &mut mem3,
        &lane_in,
        &mut imgs3,
        FragmentSimConfig {
            helper_mask: 0b1110, // lanes 1..3 are helpers; ONLY helpers are active at image_load!
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(
        out3[&(30, 0)][0],
        0x1234_5678,
        "covered lane 0 must receive helper lane 1's texel via quad_any gate"
    );

    // 3. Finding 6: Fragment implicit-LOD `image_sample` with lane-varying T#
    //    under `HelperLanePolicy::Approximate` at `HelperOff` (helpers have
    //    EXEC=0): must gate with `quad_any`, keeping helper lanes in `valid_bb`
    //    so quad derivatives still select mip 2 (`333`), not mip 0 (`111`).
    let mut w6 = vec![
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xC814_0100, // v_interp_p1_f32 v5, v0, attr0.y
        0xC815_0101, // v_interp_p2_f32 v5, v1, attr0.y
        0x87FE_0C7E, // s_and_b64 exec, exec, s[12:13] (back to HelperOff: helpers EXEC=0)
        0xBE86_047E, // s_mov_b64 s[6:7], exec (marks T# s[0:7] lane-varying!)
    ];
    for k in 6..10u32 {
        mov_v_lit(&mut w6, k, 0xDEAD_0000 | k);
    }
    w6.extend([
        mimg_w0(0x020, 1, 0xF, false, false), // image_sample (implicit LOD)
        mimg_w1(6, 4, 0, Some(8)),
        0xF800_080F, // exp mrt0 v6, v7, v8, v9 done
        (9 << 24) | (8 << 16) | (7 << 8) | 6,
        S_ENDPGM,
    ]);
    let p6 = build(&w6, false);
    let m6 = emit_fragment_root_with_options(
        &p6,
        &frag_io(&p6),
        &root3,
        &b3,
        &ParamWidths::default(),
        EmitOptions::default().with_helper_lane_policy(HelperLanePolicy::Approximate),
    )
    .expect("finding 6 emit");
    assert!(
        opcodes(&m6.words).contains(&OP_QUAD_SWAP),
        "Approximate implicit-LOD with lane-varying T# must use quad_any"
    );
    let mut push6 = [0u32; 16];
    push6[0] = 1;
    push6[3] = T_WORD3_2D;
    push6[8] = 1;
    let mut imgs6 = WaveImages::default();
    imgs6.sampled_2d_mips.insert(
        1,
        vec![
            (64, 64, vec![[111, 0, 0, 0]; 64 * 64]),
            (32, 32, vec![[222, 0, 0, 0]; 32 * 32]),
            (16, 16, vec![[333, 0, 0, 0]; 16 * 16]),
        ],
    );
    let mut mem6 = BTreeMap::new();
    let out6 = eval_spirv_stage_wave_images_with(
        &m6.words,
        &push6,
        &mut mem6,
        &lane_in,
        &mut imgs6,
        FragmentSimConfig {
            helper_mask: 0b1110,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(
        out6[&(30, 0)][0],
        333,
        "quad_any gate keeps helper lanes in valid_bb so implicit LOD selects mip 2"
    );
}

/// Word-level and determinism coverage for image & typed-store paths not in
/// `epoch.rs`'s `GOLDEN_DIGESTS` (`image_sample_lz`, `image_gather4_lz`,
/// `image_get_resinfo`, `image_load_mip`, `image_store`, `image_atomic_add`,
/// `buffer_store_format_x`, and `uses_exec` slot-gated `image_load`).
#[test]
fn image_and_typed_store_word_level_and_determinism_coverage() {
    let (root, bindings) = push_constants_root(16);
    let w = vec![
        0x7E02_0280u32, // v1 = 0
        0x7E04_0280,    // v2 = 0
        0x7E06_0280,    // v3 = 0
        0x7E08_0281,    // v4 = 1
        0x7E0A_0282,    // v5 = 2
        0x7E0C_0283,    // v6 = 3
        0x7E0E_0284,    // v7 = 4
        0xBE90_047E,    // s_mov_b64 s[16:17], exec (keep s[12:15] intact for V#)
        0x7DA8_0084,    // v_cmpx_gt_u32 exec, 4, v0
        mimg_w0(0x001, 1, 0xF, true, false), // image_load_mip
        mimg_w1(8, 1, 0, None),
        mimg_w0(0x027, 1, 0xF, false, false), // image_sample_lz
        mimg_w1(12, 1, 0, Some(8)),
        mimg_w0(0x047, 1, 0x1, false, false), // image_gather4_lz
        mimg_w1(16, 1, 0, Some(8)),
        mimg_w0(0x00E, 1, 0xF, false, false), // image_get_resinfo
        mimg_w1(20, 1, 0, None),
        mimg_w0(0x008, 1, 0xF, true, false), // image_store
        mimg_w1(4, 1, 0, None),
        mimg_w0(0x011, 1, 0x1, true, true), // image_atomic_add
        mimg_w1(4, 1, 0, None),
        0xE010_1000, // buffer_store_format_x v4, v1, s[12:15], null offen
        (u32::from(crate::gfx10::NULL) << 24) | (3 << 16) | (4 << 8) | 1,
        0xBEFE_0410, // s_mov_b64 exec, s[16:17]
        S_ENDPGM,
    ];
    let prog = build(&w, false);
    let io = thread_id_io(&prog);
    let m1 = emit_compute_root(&prog, &io, &root, &bindings, [8, 1, 1], 0).expect("emit 1");
    let m2 = emit_compute_root(&prog, &io, &root, &bindings, [8, 1, 1], 0).expect("emit 2");
    assert_eq!(m1.words, m2.words, "emitted SPIR-V words must be deterministic");
    let ops = opcodes(&m1.words);
    assert!(ops.contains(&OP_ULT), "slot upper-bound OpULessThan present");
    assert!(ops.contains(&OP_UGE), "T# word3 bit-31 OpUGreaterThanEqual present");
    assert!(ops.contains(&OP_SEL), "EXEC OpSelect slot gate present");
    let entry = entry_insts(&m1.words);
    let defs = entry_defs(&entry);
    let image_calls: Vec<&[u32]> = entry
        .iter()
        .filter(|(op, a)| *op == OP_FN_CALL && fn_is_image_helper(&m1.words, a[2]))
        .map(|(_, a)| *a)
        .collect();
    // 1 load_mip + 1 sample_lz + 1 gather4_lz + 1 resinfo + 4 storage store + 1 atomic = 9
    assert_eq!(image_calls.len(), 9, "expected all 9 image helper calls");
    let mut read_count = 0usize;
    let mut write_or_atomic_count = 0usize;
    for call in image_calls {
        if fn_is_storage_write_or_atomic_helper(&m1.words, call[2]) {
            write_or_atomic_count += 1;
            assert!(
                !matches!(defs.get(&call[3]), Some(&(OP_SEL, _))),
                "image store/atomic helper call must keep slot wave-uniform (no OpSelect)"
            );
            let allowed_arg = *call.last().expect("allowed arg");
            assert_eq!(
                defs.get(&allowed_arg).map(|(op, _)| *op),
                Some(167),
                "image store/atomic allowed arg must be OpLogicalAnd-gated by EXEC"
            );
        } else {
            read_count += 1;
            assert!(
                matches!(defs.get(&call[3]), Some(&(OP_SEL, _))),
                "image read helper call must pass EXEC-selected slot"
            );
        }
    }
    assert_eq!(read_count, 4, "4 read helper calls");
    assert_eq!(write_or_atomic_count, 5, "4 store + 1 atomic helper calls");
}

/// Regression for #324: fragment shader with implicit-LOD `image_sample` (WQM)
/// + narrowed `EXEC` + predicated uniform `image_store`, `image_atomic_umax`
/// (direct non-CAS), `image_atomic_cmpswap` (direct compare-exchange), and
/// `image_atomic_inc` (CAS-loop). Every store/atomic helper call keeps its
/// slot argument wave-uniform (no per-lane `OpSelect`), no function parameter
/// is decorated `NonUniform`, `spirv-val` passes when available, and inactive
/// lanes / OOB slots (`0x4363_1140`) / non-T# descriptors (`word3 = 0`)
/// perform zero writes or atomics.
#[test]
fn fragment_wqm_uniform_store_and_atomics_keep_slot_uniform() {
    // s[0:7] = sampled T#, s[8:11] = sampler S#, s[12:19] = storage T# (R32_UINT).
    let (root, bindings) = push_constants_root(20);
    let mut w = vec![
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x (u)
        0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
        0xC814_0100, // v_interp_p1_f32 v5, v0, attr0.y (v)
        0xC815_0101, // v_interp_p2_f32 v5, v1, attr0.y
        // Implicit-LOD sample under WQM (no prior storage writes).
        mimg_w0(0x020, 1, 0xF, false, false),
        mimg_w1(6, 4, 0, Some(8)),
        // Restore exact EXEC and narrow to lanes with v4 < 0.3 (lanes 0..1 of 4-lane quad).
        0x87FE_147E, // s_and_b64 exec, exec, s[20:21]
        0x7C28_08FF, // v_cmpx_gt_f32 exec, 0.3, v4
        0.3f32.to_bits(),
    ];
    // Coords (v10=0, v11=0) for store/atomics; store val v12=77; umax val v13=50;
    // cmpswap src v14=99, cmp v15=10; inc limit v16=2; glc return dst v17..v18.
    mov_v_lit(&mut w, 10, 0);
    mov_v_lit(&mut w, 11, 0);
    mov_v_lit(&mut w, 12, 77);
    mov_v_lit(&mut w, 13, 50);
    mov_v_lit(&mut w, 14, 99);
    mov_v_lit(&mut w, 15, 10);
    mov_v_lit(&mut w, 16, 2);
    mov_v_lit(&mut w, 17, 0xDEAD_0017);
    mov_v_lit(&mut w, 18, 0xDEAD_0018);
    // Use distinct coords per op so we can assert each independently:
    // (0,0): image_store -> 77
    w.extend([
        mimg_w0(0x008, 1, 0x1, true, false), // image_store v12, v[10:11], s[12:19]
        mimg_w1(12, 10, 12, None),
    ]);
    // (1,0): image_atomic_umax (direct non-CAS) -> max(old, 50)
    mov_v_lit(&mut w, 10, 1);
    w.extend([
        mimg_w0(0x017, 1, 0x1, true, true), // image_atomic_umax v17, v13, v[10:11], s[12:19] glc=1
        mimg_w1(13, 10, 12, None),
    ]);
    // (0,1): image_atomic_cmpswap (direct compare-exchange) -> if old==10 {99} else {old}
    mov_v_lit(&mut w, 10, 0);
    mov_v_lit(&mut w, 11, 1);
    w.extend([
        mimg_w0(0x010, 1, 0x3, true, true), // image_atomic_cmpswap v[14:15], v[10:11], s[12:19] glc=1
        mimg_w1(14, 10, 12, None),
    ]);
    // (1,1): image_atomic_inc (CAS loop helper) -> (old >= 2) ? 0 : old + 1
    mov_v_lit(&mut w, 10, 1);
    mov_v_lit(&mut w, 11, 1);
    w.extend([
        mimg_w0(0x01b, 1, 0x1, true, true), // image_atomic_inc v18, v16, v[10:11], s[12:19] glc=1
        mimg_w1(16, 10, 12, None),
    ]);
    // Restore exact EXEC and export (v6=sample.x, v17=umax_old, v14=cmpswap_old, v18=inc_old).
    w.extend([
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0xF800_080F, // exp mrt0 v6, v17, v14, v18 done
        (18 << 24) | (14 << 16) | (17 << 8) | 6,
        S_ENDPGM,
    ]);

    let prog = build(&w, false);
    let mut inputs = Vec::new();
    for &(reg, val) in &prog.inputs {
        if reg == Reg::V(0) {
            inputs.push((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ));
        } else if reg == Reg::V(1) {
            inputs.push((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ));
        }
    }
    let io = Io {
        inputs,
        ..Io::default()
    };
    let m = emit_fragment_root_with_options(
        &prog,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default()
            .with_readonly_resources([ReadOnlyResource::SampledImagesDisjointFromStorageWrites]),
    )
    .expect("emit fragment wqm uniform store/atomics");
    dump_module("slot_guard_frag_wqm_store_atomic", &m.words);
    assert_no_param_nonuniform_and_access_nonuniform("frag_wqm_store_atomic", &m.words);

    let entry = entry_insts(&m.words);
    let defs = entry_defs(&entry);
    let store_atomic_calls: Vec<&[u32]> = entry
        .iter()
        .filter(|(op, a)| *op == OP_FN_CALL && fn_is_storage_write_or_atomic_helper(&m.words, a[2]))
        .map(|(_, a)| *a)
        .collect();
    // 4 image_store format helpers + 1 umax + 1 cmpswap + 1 inc = 7 helper calls.
    assert_eq!(store_atomic_calls.len(), 7, "expected 7 storage write/atomic helper calls");
    for call in &store_atomic_calls {
        let slot_arg = call[3];
        assert!(
            !matches!(defs.get(&slot_arg), Some(&(OP_SEL, _))),
            "fragment WQM storage slot arg %{slot_arg} must NOT be wrapped in OpSelect"
        );
        let allowed_arg = *call.last().expect("allowed arg");
        assert_eq!(
            defs.get(&allowed_arg).map(|(op, _)| *op),
            Some(167),
            "fragment WQM storage allowed arg %{allowed_arg} must be OpLogicalAnd-gated"
        );
    }

    let lane_inputs = vec![
        vec![(30, 0, [0.0f32.to_bits(), 0.0f32.to_bits(), 0, 0])],  // active (0.0 < 0.3)
        vec![(30, 0, [0.25f32.to_bits(), 0.0f32.to_bits(), 0, 0])], // active (0.25 < 0.3)
        vec![(30, 0, [0.5f32.to_bits(), 0.25f32.to_bits(), 0, 0])], // inactive (0.5 >= 0.3)
        vec![(30, 0, [0.75f32.to_bits(), 0.25f32.to_bits(), 0, 0])], // inactive (0.75 >= 0.3)
    ];

    let run_quad = |storage_slot: u32, storage_w3: u32, active_only_exec: bool| -> Vec<u32> {
        let mut push = [0u32; 20];
        push[0] = 1;
        push[3] = T_WORD3_2D;
        push[8] = 1;
        push[12] = storage_slot;
        push[13] = 0x14 << 20; // FORMAT_R32_UINT
        push[15] = storage_w3;
        let mut imgs = WaveImages::default();
        imgs.sampled_2d_mips.insert(
            1,
            vec![
                (64, 64, vec![[111, 0, 0, 0]; 64 * 64]),
                (32, 32, vec![[222, 0, 0, 0]; 32 * 32]),
                (16, 16, vec![[333, 0, 0, 0]; 16 * 16]),
            ],
        );
        imgs.storage_2d.insert(1, (2, 2, vec![5, 10, 10, 0]));
        let mut mem = BTreeMap::new();
        let helper_mask = if active_only_exec { 0b1100 } else { 0b0000 };
        let _ = eval_spirv_stage_wave_images_with(
            &m.words,
            &push,
            &mut mem,
            &lane_inputs,
            &mut imgs,
            FragmentSimConfig {
                helper_mask,
                exclude_helpers_from_ballot_shuffle: true,
            },
        );
        imgs.storage_2d[&1].2.clone()
    };

    // Valid slot + T# word3: lanes 0..1 active (2 iterations on (1,1): 0 -> 1 -> 2),
    // store (0,0) = 77, umax (1,0) = 50, cmpswap (0,1) = 99.
    assert_eq!(run_quad(1, T_WORD3_2D, false), vec![77, 50, 99, 2]);
    // Same with lanes 2..3 marked as hardware helper invocations.
    assert_eq!(run_quad(1, T_WORD3_2D, true), vec![77, 50, 99, 2]);
    // OOB slot (0x4363_1140) performs zero writes/atomics.
    assert_eq!(run_quad(GARBAGE_SLOT, T_WORD3_2D, false), vec![5, 10, 10, 0]);
    // Non-T# descriptor (word3 = 0) performs zero writes/atomics.
    assert_eq!(run_quad(1, 0, false), vec![5, 10, 10, 0]);

    // Case 2: All 4 lanes inactive (`v_cmpx_gt_f32 -1.0, v4`) -> ZERO writes/atomics!
    let mut w_none = w.clone();
    // Replace the 0.3 literal right after v_cmpx_gt_f32 with -1.0.
    let lit_idx = w_none
        .iter()
        .position(|&word| word == 0.3f32.to_bits())
        .expect("0.3 literal");
    w_none[lit_idx] = (-1.0f32).to_bits();
    let p_none = build(&w_none, false);
    let mut inputs_none = Vec::new();
    for &(reg, val) in &p_none.inputs {
        if reg == Reg::V(0) {
            inputs_none.push((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ));
        } else if reg == Reg::V(1) {
            inputs_none.push((
                val,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ));
        }
    }
    let m_none = emit_fragment_root_with_options(
        &p_none,
        &Io {
            inputs: inputs_none,
            ..Io::default()
        },
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default()
            .with_readonly_resources([ReadOnlyResource::SampledImagesDisjointFromStorageWrites]),
    )
    .expect("emit fragment wqm all-inactive");
    let mut push = [0u32; 20];
    push[0] = 1;
    push[3] = T_WORD3_2D;
    push[8] = 1;
    push[12] = 1;
    push[13] = 0x14 << 20;
    push[15] = T_WORD3_2D;
    let mut imgs = WaveImages::default();
    imgs.sampled_2d_mips.insert(
        1,
        vec![
            (64, 64, vec![[111, 0, 0, 0]; 64 * 64]),
            (32, 32, vec![[222, 0, 0, 0]; 32 * 32]),
            (16, 16, vec![[333, 0, 0, 0]; 16 * 16]),
        ],
    );
    imgs.storage_2d.insert(1, (2, 2, vec![5, 10, 10, 0]));
    let mut mem = BTreeMap::new();
    let _ = eval_spirv_stage_wave_images_with(
        &m_none.words,
        &push,
        &mut mem,
        &lane_inputs,
        &mut imgs,
        FragmentSimConfig {
            helper_mask: 0,
            exclude_helpers_from_ballot_shuffle: true,
        },
    );
    assert_eq!(
        imgs.storage_2d[&1].2,
        vec![5, 10, 10, 0],
        "all-inactive quad must perform zero writes/atomics"
    );
}
