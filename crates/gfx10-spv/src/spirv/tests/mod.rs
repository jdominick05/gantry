//! Unit tests for the SPIR-V emitters, split by instruction family. The
//! shared helpers, constants and hand-encoded word arrays live here; each
//! child module holds the tests for one family.

mod alu;
mod b32_bool_masks;
mod barycentric;
mod bvh;
mod cfg;
mod core;
mod cse;
mod cselect_bool;
mod dead_old_lane;
mod dedup_outline;
mod deviations;
mod dot;
mod dot_extra;
mod dpp_partial;
mod edge_forms;
mod efem;
mod epoch;
mod f64_ops;
mod gfx_int_masks;
mod graphics;
mod half;
mod half_export;
mod half_extra;
mod half_interp;
mod half_mixed;
mod half_split;
mod heap;
mod heap_image;
mod heap_waterfall;
mod helper_lane_policy;
mod image;
mod image_addr;
mod image_atomic_extra;
mod image_modifiers;
mod image_sample_grad;
mod image_slot_guard;
mod inline_policy;
mod lds;
mod legacy_form;
mod linear_work;
mod loop_limit;
mod loop_split;
mod mask_dwords;
mod mask_flags;
mod mask_null_entry;
mod mask_pairs;
mod masked_gather_load_mip;
mod maskedsample;
mod media;
mod mem_sweep;
mod memory;
mod mesh;
mod movrel;
mod null_base;
mod null_reg;
mod outline_legacy_mul;
mod outline_typed_load;
mod pc_rel;
mod permlane;
mod pos_outputs;
mod prune;
mod root;
mod root_view_limits;
mod root_view_random;
mod scalar_alu;
mod scc;
mod setreg;
mod ssa_opt;
mod stage;
mod static_sampler;
mod sweep_alone;
mod tbuffer;
mod vcc_scalar;
mod wait;
mod wave;
mod wave_size;
mod wide;
mod wide_extra;
mod wqm_compute;
mod wqm_side;

use super::alu_spec::*;
use super::emit_stage as emit_compute;
use super::emit_stage::{
    RootMode, StageConfig, constant_from, dpp8_source, dpp16_source, emit_stage,
};
use super::memory_helpers::LDS_MAX_BYTES;
use super::*;
use crate::ir::Block;
use std::collections::HashSet;

pub(super) fn empty_block(offset: usize, exit: Exit) -> Block {
    Block {
        offset,
        preds: Vec::new(),
        phis: Vec::new(),
        insts: Vec::new(),
        exit,
    }
}

pub(super) fn program(blocks: Vec<Block>) -> Program {
    Program {
        wave64: false,
        vgprs: 1,
        code: Vec::new(),
        code_intervals: Vec::new(),
        blocks,
        inputs: Vec::new(),
    }
}

pub(super) fn opcodes(words: &[u32]) -> Vec<u32> {
    let mut found = Vec::new();
    let mut index = 5;
    while index < words.len() {
        let word = words[index];
        let count = (word >> 16) as usize;
        found.push(word & 0xffff);
        assert!(count >= 1, "zero-length instruction at word {index}");
        index += count;
    }
    found
}

/// `v_mov_b32 v0, -0.5 ; s_endpgm`: VOP1 with opcode 1 and inline -0.5.
pub(super) fn constant_shader() -> crate::ir::Program {
    let words = [0x7E00_02F1u32, 0xBF81_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::ir::build(&code, false, 1).expect("decode")
}

/// The four `v_fma_mix_f32` forms: f32 x f16-high x f32, a negated f32
/// and absolute f16-high, an f16-low and a subnormal f16-low.
pub(super) const MIX_WORDS: [u32; 19] = [
    0x7E04_02FF,
    0x3E00_1234,
    0xCC20_1009,
    0x13CA_04F4,
    0x7E00_02F4,
    0x7E06_02FF,
    0xC200_0000,
    0xCC20_120A,
    0x3202_0700,
    0x7E08_02FF,
    0x0000_3800,
    0xCC20_000B,
    0x0A01_ED04,
    0x7E0C_0281,
    0x7E0E_02FF,
    0x4B80_0000,
    0xCC20_000C,
    0x0A02_0F06,
    0xBF81_0000,
];

/// The physical loads of a module: `OpLoad`s with memory-access operands.
/// A push-constant load has no access operands.
pub(super) fn physical_loads(insts: &[(u32, &[u32])], u32_type: u32) -> Vec<u32> {
    insts
        .iter()
        .filter(|(op, operands)| *op == OP_LOAD && operands.len() == 5 && operands[0] == u32_type)
        .map(|(_, operands)| operands[1])
        .collect()
}

/// The id of the 64-bit `OpTypeInt`.
pub(super) fn type_64(insts: &[(u32, &[u32])]) -> u32 {
    insts
        .iter()
        .find(|(found, operands)| *found == 21 && operands.get(1) == Some(&64))
        .map(|(_, operands)| operands[0])
        .expect("64-bit type")
}

/// The id of the 64-bit `OpConstant` with these bits.
pub(super) fn u64_constant_id(insts: &[(u32, &[u32])], ty: u32, bits: u64) -> u32 {
    insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_CONSTANT
                && operands[0] == ty
                && operands[2] == bits as u32
                && operands[3] == (bits >> 32) as u32
        })
        .map(|(_, operands)| operands[1])
        .unwrap_or_else(|| panic!("constant {bits:#x}"))
}

/// Follow `OpCopyObject` chains back to a physical load, returning its
/// index in `loads`.
pub(super) fn load_index(insts: &[(u32, &[u32])], loads: &[u32], mut id: u32) -> usize {
    while !loads.contains(&id) {
        id = defined_by(insts, OP_COPY_OBJECT, id).expect("a copy chain")[2];
    }
    loads
        .iter()
        .position(|load| *load == id)
        .expect("a physical load")
}

/// The `OpFunctionCall` operands of a module, in order.
pub(super) fn function_calls<'a>(insts: &'a [(u32, &'a [u32])]) -> Vec<&'a [u32]> {
    insts
        .iter()
        .filter(|(op, _)| *op == OP_FUNCTION_CALL)
        .map(|(_, operands)| *operands)
        .collect()
}

/// The `u32` value of the `OpConstant` an id names.
pub(super) fn u32_constant_value(insts: &[(u32, &[u32])], ty: u32, id: u32) -> u32 {
    let operands = defined_by(insts, OP_CONSTANT, id).expect("a constant");
    assert_eq!(operands[0], ty);
    operands[2]
}

/// The id of the `OpLoad` that reads push-constant member `index`.
pub(super) fn push_constant_slot(insts: &[(u32, &[u32])], u32_type: u32, index: u32) -> u32 {
    let index_id = constant_id(insts, u32_type, index);
    let member = insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_ACCESS_CHAIN && operands.get(3) == Some(&index_id)).then(|| operands[1])
        })
        .expect("a push-constant member");
    insts
        .iter()
        .find_map(|(op, operands)| {
            (*op == OP_LOAD && operands.len() == 3 && operands[2] == member).then(|| operands[1])
        })
        .expect("the member load")
}

/// Hand-encoded raw MUBUF words, so the tests do not depend on an
/// assembler. `offen` adds the VGPR in the address field; `rsrc` is
/// `s[base:base+4]` and `soffset` is in the high byte of the second word.
pub(super) fn mubuf_word(
    opcode: u32,
    data: u32,
    addr: u32,
    base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let word0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let word1 = (u32::from(crate::gfx10::NULL) << 24) | ((base / 4) << 16) | (data << 8) | addr;
    [word0, word1]
}

/// The module's `bool` type id.
pub(super) fn bool_type_id(insts: &[(u32, &[u32])]) -> u32 {
    insts
        .iter()
        .find(|(op, _)| *op == OP_TYPE_BOOL)
        .map(|(_, operands)| operands[0])
        .expect("the bool type")
}

/// Return `(entry_ids, function_controls)` for every `OpFunction` in `words`.
/// Each entry of `function_controls` is `(fn_id, fn_control, optional_op_name)`.
pub(super) fn function_controls(
    label: &str,
    words: &[u32],
) -> (
    std::collections::HashSet<u32>,
    Vec<(u32, u32, Option<String>)>,
) {
    let insts = instructions(words);
    let entries: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|(op, ops)| *op == OP_ENTRY_POINT && ops.len() >= 2)
        .map(|(_, ops)| ops[1])
        .collect();
    assert!(!entries.is_empty(), "{label}: missing OpEntryPoint");
    let mut names: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
    for &(op, ops) in &insts {
        if op == OP_NAME && ops.len() >= 2 {
            let mut bytes = Vec::with_capacity((ops.len() - 1) * 4);
            for &w in &ops[1..] {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(end) = bytes.iter().position(|&b| b == 0) {
                bytes.truncate(end);
            }
            if let Ok(name) = String::from_utf8(bytes) {
                names.insert(ops[0], name);
            }
        }
    }
    let mut fns = Vec::new();
    for &(op, ops) in &insts {
        if op != OP_FUNCTION {
            continue;
        }
        assert_eq!(ops.len(), 4, "{label}: malformed OpFunction");
        let fn_id = ops[1];
        let fn_control = ops[2];
        fns.push((fn_id, fn_control, names.get(&fn_id).cloned()));
    }
    (entries, fns)
}

/// Assert every entry point carries `FunctionControl::None` (`0`) and every
/// outlined helper function carries the control mask required by `policy`:
/// - `DontInlineAll`: every helper is `FN_CONTROL_DONT_INLINE` (`0x2`).
/// - `InlineEligible`: every helper is `0x0` or `0x2`, and any named
///   `gantry_bvh_translate_va` hook is `0x2`.
/// - `InlineAll`: every helper is `FN_CONTROL_NONE` (`0x0`) except the named
///   `gantry_bvh_translate_va` hook, which MUST remain `FN_CONTROL_DONT_INLINE`.
/// Returns `(entry_count, helper_count, dont_inline_helper_count)`.
pub(super) fn assert_function_controls_for_policy(
    label: &str,
    words: &[u32],
    policy: HelperInlinePolicy,
) -> (usize, usize, usize) {
    let (entries, fns) = function_controls(label, words);
    let mut entry_count = 0usize;
    let mut helper_count = 0usize;
    let mut dont_inline_count = 0usize;
    for (fn_id, fn_control, name) in fns {
        if entries.contains(&fn_id) {
            assert_eq!(
                fn_control, FN_CONTROL_NONE,
                "{label}: entry point %{fn_id} must use FunctionControl::None (0), got {fn_control:#x}"
            );
            entry_count += 1;
        } else {
            let is_va_hook = name.as_deref() == Some("gantry_bvh_translate_va");
            match (policy, is_va_hook) {
                (_, true) => assert_eq!(
                    fn_control, FN_CONTROL_DONT_INLINE,
                    "{label}: gantry_bvh_translate_va (%{fn_id}) MUST stay DontInline (0x2) under {policy:?}, got {fn_control:#x}"
                ),
                (HelperInlinePolicy::DontInlineAll, false) => assert_eq!(
                    fn_control, FN_CONTROL_DONT_INLINE,
                    "{label}: helper %{fn_id} must use FunctionControl::DontInline (0x2), got {fn_control:#x}"
                ),
                (HelperInlinePolicy::InlineAll, false) => assert_eq!(
                    fn_control, FN_CONTROL_NONE,
                    "{label}: helper %{fn_id} must use FunctionControl::None (0) under InlineAll, got {fn_control:#x}"
                ),
                (HelperInlinePolicy::InlineEligible, false) => assert!(
                    fn_control == FN_CONTROL_NONE || fn_control == FN_CONTROL_DONT_INLINE,
                    "{label}: helper %{fn_id} must use 0x0 or 0x2 under InlineEligible, got {fn_control:#x}"
                ),
            }
            if fn_control == FN_CONTROL_DONT_INLINE {
                dont_inline_count += 1;
            }
            helper_count += 1;
        }
    }
    assert_eq!(
        entry_count,
        entries.len(),
        "{label}: expected all entry points to be defined"
    );
    (entry_count, helper_count, dont_inline_count)
}

/// Assert every entry point carries `FunctionControl = 0` (`None`) and every
/// outlined helper function carries the control mask required by the default
/// [`HelperInlinePolicy`] (`InlineEligible`).
/// Returns `(entry_count, helper_count)`.
pub(super) fn assert_function_controls(label: &str, words: &[u32]) -> (usize, usize) {
    let (entries, helpers, _) =
        assert_function_controls_for_policy(label, words, EmitOptions::default().helper_inline_policy());
    (entries, helpers)
}

/// Run `spirv-val --target-env vulkan1.3` on `words`. Skips only when
/// `spirv-val` is not installed (`ErrorKind::NotFound`).
pub(super) fn validate_vulkan_spirv(label: &str, words: &[u32]) {
    let tmp = std::env::temp_dir().join(format!(
        "gantry_spv_val_{}_{}.spv",
        label,
        std::process::id()
    ));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&tmp, &bytes).expect("write temp spirv");
    let res = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    match res {
        Ok(output) => assert!(
            output.status.success(),
            "{label}: spirv-val failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => panic!("{label}: failed to execute spirv-val: {err}"),
    }
}

/// Whether `id` is a wave zero test: `OpGroupNonUniformAny` (or the legacy
/// `OpINotEqual` of `OpBitwiseOr` of two `OpCompositeExtract`s of an
/// `OpGroupNonUniformBallot`).
pub(super) fn is_ballot_zero_test(insts: &[(u32, &[u32])], id: u32) -> bool {
    if defined_by(insts, OP_GROUP_NON_UNIFORM_ANY, id).is_some() {
        return true;
    }
    let Some(compare) = defined_by(insts, OP_I_NOT_EQUAL, id) else {
        return false;
    };
    let Some(or) = defined_by(insts, OP_BITWISE_OR, compare[2]) else {
        return false;
    };
    [or[2], or[3]].iter().all(|&extract| {
        defined_by(insts, OP_COMPOSITE_EXTRACT, extract)
            .and_then(|operands| defined_by(insts, OP_GROUP_NON_UNIFORM_BALLOT, operands[2]))
            .is_some()
    })
}

/// Assert a module has the subgroup vote capability and at least one
/// conditional branch whose condition is a wave zero test (`OpGroupNonUniformAny`).
pub(super) fn assert_wave_branch(module: &SpirvModule) {
    let insts = instructions(&module.words);
    assert!(
        insts.iter().any(|(op, operands)| *op == OP_CAPABILITY
            && operands[0] == CAPABILITY_GROUP_NON_UNIFORM_VOTE),
        "no GroupNonUniformVote capability"
    );
    assert!(
        insts.iter().any(|(op, _)| *op == OP_GROUP_NON_UNIFORM_ANY),
        "no OpGroupNonUniformAny"
    );
    assert!(
        insts
            .iter()
            .any(|(op, operands)| *op == OP_BRANCH_CONDITIONAL
                && is_ballot_zero_test(&insts, operands[0])),
        "no branch on the wave zero test"
    );
}

/// Decode hand-encoded words into a program with 256 VGPRs.
pub(super) fn build(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    crate::ir::build(&code, wave64, 256).expect("decode")
}

pub(super) fn no_io() -> Io {
    Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

/// The `what` of the refusal `emit_compute` returns for `program`.
pub(super) fn compute_refusal(program: &Program, push_dwords: u32) -> &'static str {
    match emit_compute(program, &no_io(), push_dwords, [1, 1, 1]) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

/// Keep only the first `keep` decoded sources of instruction `index` in
/// block 0, as a decoder table that disagrees with the emitter would.
pub(super) fn truncate_sources(program: &mut Program, index: usize, keep: usize) {
    let Fields::Valu(valu) = &mut program.blocks[0].insts[index].fields else {
        panic!("not a VALU instruction");
    };
    valu.src.truncate(keep);
}

/// Every instruction after the header, as (opcode, operands).
pub(super) fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
    let mut found = Vec::new();
    let mut index = 5;
    while index < words.len() {
        let count = (words[index] >> 16) as usize;
        assert!(count >= 1, "zero-length instruction at word {index}");
        found.push((words[index] & 0xffff, &words[index + 1..index + count]));
        index += count;
    }
    found
}

/// The operands of the `op` instruction whose result id is `id`.
pub(super) fn defined_by<'a>(insts: &[(u32, &'a [u32])], op: u32, id: u32) -> Option<&'a [u32]> {
    insts
        .iter()
        .find(|(found, operands)| *found == op && operands.get(1) == Some(&id))
        .map(|(_, operands)| *operands)
}

/// The id of the 32-bit `OpTypeInt` (21, unsigned) or `OpTypeFloat`.
pub(super) fn type_32(insts: &[(u32, &[u32])], op: u32) -> u32 {
    insts
        .iter()
        .find(|(found, operands)| *found == op && operands.get(1) == Some(&32))
        .map(|(_, operands)| operands[0])
        .expect("32-bit type")
}

/// The id of the `OpConstant` of type `ty` with these bits.
pub(super) fn constant_id(insts: &[(u32, &[u32])], ty: u32, bits: u32) -> u32 {
    insts
        .iter()
        .find(|(op, operands)| *op == OP_CONSTANT && operands[0] == ty && operands[2] == bits)
        .map(|(_, operands)| operands[1])
        .unwrap_or_else(|| panic!("constant {bits:#x}"))
}

/// The ids the annotation section decorated `NoContraction` (42).
pub(super) fn no_contraction_ids(insts: &[(u32, &[u32])]) -> Vec<u32> {
    insts
        .iter()
        .filter(|(op, operands)| *op == OP_DECORATE && operands[1] == 42)
        .map(|(_, operands)| operands[0])
        .collect()
}

/// `bin/execwave.rs`'s five hand-encoded cases, duplicated here as the unit
/// proof of the emission and the module shape.
pub(super) const EXECWAVE_CASES: [(&str, &[u32]); 5] = [
    (
        "W1 guarded restore",
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0002, // s_cbranch_execz -> 28 (store)
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
    ),
    (
        "W2 terminal arm",
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0004, // s_cbranch_execz -> 36 (terminal arm)
            0x7E02_0287, // 20: v_mov_b32 v1, 7
            0xDC70_8000, // 24: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF82_0005, // 32: s_branch -> 56
            0xBEFE_040C, // 36: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 40: v_mov_b32 v1, 9
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
            0xBF81_0000, // 56: s_endpgm
        ],
    ),
    (
        "W3 continuing arm",
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005, // s_cbranch_execz -> 40 (early out)
            0xBEFE_040C, // 20: s_mov_b64 exec, s[12:13]
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
            0xBF81_0000, // 40: s_endpgm
        ],
    ),
    (
        "W4 nested restore",
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0008, // s_cbranch_execz -> 52
            0x7D88_0084, // 20: v_cmp_gt_u32 vcc, 4, v0 (lane 0)
            0xBE8E_246A, // 24: s_and_saveexec_b64 s[14:15], vcc
            0x7E02_0287, // 28: v_mov_b32 v1, 7
            0xBEFE_040E, // 32: s_mov_b64 exec, s[14:15]
            0x7E02_0289, // 36: v_mov_b32 v1, 9
            0xBEFE_040C, // 40: s_mov_b64 exec, s[12:13]
            0xDC70_8000, // 44: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 52: s_endpgm
        ],
    ),
    (
        "W5 narrowing diamond",
        &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0003, // s_cbranch_execz -> 32 (arm B)
            0x7DA4_0080, // 20: A: v_cmpx_eq_u32 0, v0 (lane 0)
            0x7E02_0289, // 24: v_mov_b32 v1, 9
            0xBF82_0002, // 28: s_branch -> 40 (merge)
            0x7DA4_0084, // 32: B: v_cmpx_eq_u32 4, v0 (lane 1)
            0x7E02_028B, // 36: v_mov_b32 v1, 11
            0xDC70_8000, // 40: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 48: s_endpgm
        ],
    ),
];

/// The value at the end of a chain of `OpCopyObject`s.
pub(super) fn copy_source(insts: &[(u32, &[u32])], mut id: u32) -> u32 {
    for _ in 0..insts.len() {
        let Some(copy) = defined_by(insts, OP_COPY_OBJECT, id) else {
            break;
        };
        id = copy[2];
    }
    id
}

/// The module's `OpDecorate ... BuiltIn 41` variable, when it has one.
pub(super) fn subgroup_lane_variable(insts: &[(u32, &[u32])]) -> Option<u32> {
    const DECORATION_BUILTIN: u32 = 11;
    insts
        .iter()
        .find(|(op, operands)| {
            *op == OP_DECORATE
                && operands.len() == 3
                && operands[1] == DECORATION_BUILTIN
                && operands[2] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
        })
        .map(|(_, operands)| operands[0])
}

/// Emit a hand-encoded program and check the structured control-flow
/// skeleton. Every accepted adversarial shape goes through the local
/// `spirv-val` dump (`GANTRY_SPV_DIR`), never through CI.
pub(super) fn emit_checked(
    name: &str,
    program: &Program,
    loops: usize,
    selections: usize,
) -> SpirvModule {
    let plan = crate::cfg::plan(program).expect("structured");
    assert_eq!(plan.loops.len(), loops, "{name}: loops");
    let module = emit_compute(program, &no_io(), 2, [1, 1, 1]).expect("emit");
    let ops = opcodes(&module.words);
    let count = |op: u32| ops.iter().filter(|&&found| found == op).count();
    assert_eq!(count(OP_LOOP_MERGE), loops, "{name}: OpLoopMerge");
    assert_eq!(
        count(OP_SELECTION_MERGE),
        selections,
        "{name}: OpSelectionMerge"
    );
    // A guarded memory helper is its own function, so its labels are not
    // part of the structured skeleton: count the ones in `main`, which is
    // the last function the emitter writes.
    let insts = instructions(&module.words);
    let main = insts
        .iter()
        .rposition(|(op, _)| *op == OP_FUNCTION)
        .expect("main function");
    assert_eq!(
        insts[main..]
            .iter()
            .filter(|(op, _)| *op == OP_LABEL)
            .count(),
        plan.label_count(),
        "{name}: labels"
    );
    dump_module(name, &module.words);
    module
}

pub(super) fn emitted(name: &str, words: &[u32], loops: usize, selections: usize) -> SpirvModule {
    emit_checked(name, &build(words, false), loops, selections)
}

pub(super) fn dump_module(name: &str, words: &[u32]) {
    // One dump name per emitted module in this process: writing the same
    // name with different words races the parallel test runner (the file
    // spirv-val reads may be another test's module), so fail at once and
    // name the collision. Rewriting the same words under the same name is
    // the same module, already dumped and validated, and is skipped.
    enum Seen {
        Fresh,
        Same,
        Different,
    }
    let seen = {
        static SEEN: std::sync::Mutex<std::collections::BTreeMap<String, Vec<u32>>> =
            std::sync::Mutex::new(std::collections::BTreeMap::new());
        let mut seen = SEEN.lock().expect("dump seen");
        match seen.get(name) {
            Some(previous) if previous.as_slice() == words => Seen::Same,
            Some(_) => Seen::Different,
            None => {
                seen.insert(name.to_string(), words.to_vec());
                Seen::Fresh
            }
        }
    };
    match seen {
        Seen::Same => return,
        Seen::Different => panic!(
            "SPIR-V dump name `{name}.spv` written twice with different modules in one process; \
             make the dump name unique per emitted module"
        ),
        Seen::Fresh => {}
    }
    let Ok(dir) = std::env::var("GANTRY_SPV_DIR") else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("dump directory");
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let path = std::path::Path::new(&dir).join(format!("{name}.spv"));
    std::fs::write(&path, bytes).expect("dump module");
    // Validate every accepted dump when the local Vulkan SDK has the
    // validator. CI does not install the SDK, and a missing `spirv-val` is
    // not a test failure; the dump is still the artifact for a manual run.
    let output = match std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("{name}: cannot run spirv-val: {error}"),
    };
    assert!(
        output.status.success(),
        "{name}: spirv-val --target-env vulkan1.3 rejected the module:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The #37 entry-loop shape rebuilt from decoded words:
/// `do { s4++ } while (s4 != 4)` with a separate latch and the header in
/// block 0. A machine branch to offset 0 is refused by `ir::build` (the
/// console compiler puts an initialiser before the loop), so the decoded
/// program is rearranged by hand. `initial` makes s4 a push-constant
/// input (its value before the loop); without it the register's value at
/// entry is unspecified.
pub(super) fn entry_loop_program(initial: bool) -> Program {
    let mut program = build(
        &[
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBF07_8404, // 4: s_cmp_lg_u32 s4, 4
            0xBF85_0001, // 8: s_cbranch_scc1 -> 16
            0xBF81_0000, // 12: s_endpgm
            0x8004_8104, // 16: s_add_u32 s4, s4, 1
            0xBF82_FFFB, // 20: s_branch -> 4
        ],
        false,
    );
    let init = program.blocks[0].insts[0].writes[0].1;
    let mut header = program.blocks.remove(
        program
            .blocks
            .iter()
            .position(|b| b.offset == 4)
            .expect("header"),
    );
    let mut exit = program.blocks.remove(
        program
            .blocks
            .iter()
            .position(|b| b.offset == 12)
            .expect("exit"),
    );
    let mut latch = program.blocks.remove(
        program
            .blocks
            .iter()
            .position(|b| b.offset == 16)
            .expect("latch"),
    );
    let add = latch
        .insts
        .iter()
        .find(|inst| inst.name() == "s_add_u32")
        .expect("increment")
        .writes[0]
        .1;
    for phi in &mut header.phis {
        assert_eq!(phi.reg, Reg::S(4));
        phi.args = vec![add];
    }
    header.exit = Exit::Branch {
        taken: 2,
        not_taken: 1,
    };
    header.preds = vec![2];
    exit.preds = vec![0];
    latch.exit = Exit::Jump(0);
    latch.preds = vec![0];
    program.blocks = vec![header, exit, latch];
    if initial {
        program.inputs.push((Reg::S(4), init));
    }
    program
}

/// `bin/texload.rs`'s program: the thread id picks a coordinate pair
/// `(x, y) = ((tid & 7) - 2, (tid >> 3) - 1)`, the translated T# is loaded
/// from the descriptor table in memory, one 2D fetch fills four dwords, and
/// four stores write them at `tid * 16`. The negative and past-the-edge
/// coordinates exercise the clamp/select path.
pub(super) const TEXLOAD_WORDS: [u32; 21] = [
    0x3608_0087, // v_and_b32 v4, 7, v0            ; x = (tid & 7) - 2
    0x2C0A_0083, // v_lshrrev_b32 v5, 3, v0        ; y = (tid >> 3) - 1
    0x7E02_02FF, // v_mov_b32 v1, lit(-1)
    0xFFFF_FFFF,
    0x4A08_0304, // v_add_nc_u32 v4, v4, v1
    0x4A08_0304, // v_add_nc_u32 v4, v4, v1
    0x4A0A_0305, // v_add_nc_u32 v5, v5, v1
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
    0xFA00_0000, //   (the translated T# from the descriptor table)
    0xF000_0F08, // image_load v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
    0x0002_0604,
    0x3414_0084, // v_lshlrev_b32 v10, 4, v0      ; out offset = tid * 16
    0xDC70_8000, // global_store_dword v10, v6, s[2:3]
    0x0002_060A,
    0xDC70_8004, // global_store_dword v10, v7, s[2:3] offset:4
    0x0002_070A,
    0xDC70_8008, // global_store_dword v10, v8, s[2:3] offset:8
    0x0002_080A,
    0xDC70_800C, // global_store_dword v10, v9, s[2:3] offset:12
    0x0002_090A,
    0xBF81_0000, // s_endpgm
];

/// The `texload` program's I/O: v0 is the thread id, which picks the texel.
pub(super) fn texload_io(program: &Program) -> Io {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 is a thread id");
    Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

pub(super) fn texload_module(words: &[u32]) -> (Program, SpirvModule) {
    let program = build(words, false);
    let module = emit_compute(&program, &texload_io(&program), 4, [48, 1, 1]).expect("emit");
    (program, module)
}

/// The `what` of the refusal the texload program's modified words produce.
pub(super) fn image_refusal(words: &[u32]) -> &'static str {
    let program = build(words, false);
    match emit_compute(&program, &texload_io(&program), 4, [48, 1, 1]) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

/// An MIMG word 0: opcode 0 (`image_load`), `dim`, `dmask` and the flag bits.
pub(super) fn mimg_word0(dim: u32, dmask: u32, flags: u32) -> u32 {
    0xF000_0000 | (dim << 3) | (dmask << 8) | flags
}

/// `TEXLOAD_WORDS` with word `index` replaced by `value`.
pub(super) fn with_word(index: usize, value: u32) -> Vec<u32> {
    let mut words = TEXLOAD_WORDS.to_vec();
    words[index] = value;
    words
}

/// The refusal of a program whose image instruction cannot be emitted, with
/// the given push-constant dword count.
pub(super) fn image_refusal_for(program: &Program, push_dwords: u32) -> &'static str {
    match emit_compute(program, &no_io(), push_dwords, [1, 1, 1]) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

/// `bin/texsample.rs`'s program: each invocation loads a normalized
/// coordinate pair from a buffer and samples it through five translated S#s
/// (nearest/bilinear clamp-to-edge, repeat, mirror and clamp-to-border), then
/// stores twenty floats at `tid * 128`. The coordinates cover every texel
/// centre and the negative, at-the-edge and one-past classes.
pub(super) const TEXSAMPLE_WORDS: [u32; 69] = [
    0x3408_0083, // v_lshlrev_b32 v4, 3, v0                  ; coordinate offset = tid * 8
    0x340A_0087, // v_lshlrev_b32 v5, 7, v0                  ; output offset = tid * 128
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null     ; the translated T#
    0xFA00_0000,
    0xF408_0400, // s_load_dwordx4 s[16:19], s[0:1], 32      ; nearest clamp S#
    0xFA00_0020,
    0xF408_0500, // s_load_dwordx4 s[20:23], s[0:1], 48      ; bilinear clamp S#
    0xFA00_0030,
    0xF408_0600, // s_load_dwordx4 s[24:27], s[0:1], 64      ; repeat S#
    0xFA00_0040,
    0xF408_0700, // s_load_dwordx4 s[28:31], s[0:1], 80      ; mirror S#
    0xFA00_0050,
    0xF408_0800, // s_load_dwordx4 s[32:35], s[0:1], 96      ; border S#
    0xFA00_0060,
    0xDC30_8000, // global_load_dword v6, v4, s[4:5]         ; u
    0x0604_0004,
    0xDC30_8004, // global_load_dword v7, v4, s[4:5] offset:4 ; v
    0x0704_0004,
    0xF080_0F08, // image_sample v[8:11], v[6:7], s[8:15], s[16:19] dmask:0xf dim:2D
    0x0082_0806,
    0xF080_0F08, // image_sample v[12:15], v[6:7], s[8:15], s[20:23]
    0x00A2_0C06,
    0xF080_0F08, // image_sample v[16:19], v[6:7], s[8:15], s[24:27]
    0x00C2_1006,
    0xF080_0F08, // image_sample v[20:23], v[6:7], s[8:15], s[28:31]
    0x00E2_1406,
    0xF080_0F08, // image_sample v[24:27], v[6:7], s[8:15], s[32:35]
    0x0102_1806,
    0xDC70_8000, // global_store_dword v5, v8, s[2:3]
    0x0002_0805,
    0xDC70_8004, // global_store_dword v5, v9
    0x0002_0905,
    0xDC70_8008,
    0x0002_0A05,
    0xDC70_800C,
    0x0002_0B05,
    0xDC70_8010,
    0x0002_0C05,
    0xDC70_8014,
    0x0002_0D05,
    0xDC70_8018,
    0x0002_0E05,
    0xDC70_801C,
    0x0002_0F05,
    0xDC70_8020,
    0x0002_1005,
    0xDC70_8024,
    0x0002_1105,
    0xDC70_8028,
    0x0002_1205,
    0xDC70_802C,
    0x0002_1305,
    0xDC70_8030,
    0x0002_1405,
    0xDC70_8034,
    0x0002_1505,
    0xDC70_8038,
    0x0002_1605,
    0xDC70_803C,
    0x0002_1705,
    0xDC70_8040,
    0x0002_1805,
    0xDC70_8044,
    0x0002_1905,
    0xDC70_8048,
    0x0002_1A05,
    0xDC70_804C,
    0x0002_1B05,
    0xBF81_0000, // s_endpgm
];

/// The `texsample` program's I/O: v0 is the thread id, which picks the texel.
pub(super) fn texsample_io(program: &Program) -> Io {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 is a thread id");
    Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

pub(super) fn texsample_module(words: &[u32]) -> (Program, SpirvModule) {
    let program = build(words, false);
    let module = emit_compute(&program, &texsample_io(&program), 6, [48, 1, 1]).expect("emit");
    (program, module)
}

/// The `what` of the refusal the texsample program's modified words produce.
pub(super) fn sample_refusal(words: &[u32]) -> &'static str {
    let program = build(words, false);
    match emit_compute(&program, &texsample_io(&program), 6, [48, 1, 1]) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

/// An MIMG word 0 for `image_sample` (opcode 0x20): `dim`, `dmask` and flags.
pub(super) fn sample_word0(dim: u32, dmask: u32, flags: u32) -> u32 {
    0xF080_0000 | (dim << 3) | (dmask << 8) | flags
}

/// S7a's demo program: `v0` is the workgroup thread id. Each lane writes its
/// id to its own 16-byte LDS region with `ds_write_b32`, reads it back, writes
/// `tid` and `tid + 64` with `ds_write2_b32`, reads both back with
/// `ds_read2_b32`, and stores the three values to global memory.
pub(super) fn lds_demo_words() -> Vec<u32> {
    vec![
        0x3404_0084, // v_lshlrev_b32 v2, 4, v0   ; tid * 16
        0xD834_0000, // ds_write_b32 v2, v0
        0x0000_0002,
        0x4A02_00C0, // v_add_nc_u32 v1, v0, 64
        0xD838_0100, // ds_write2_b32 v2, v[0:1] offset0:0 offset1:1
        0x0001_0002,
        0xD8D8_0000, // ds_read_b32 v3, v2
        0x0300_0002,
        0xD8DC_0100, // ds_read2_b32 v[4:5], v2 offset0:0 offset1:1
        0x0400_0002,
        0x4A0C_0100, // v_add_nc_u32 v6, v0, v0
        0x4A0C_0106, // v_add_nc_u32 v6, v6, v0    ; 3 * tid
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6    ; 12 * tid bytes
        0xDC70_8000, // global_store_dword v6, v3, s[0:1]
        0x0000_0306,
        0xDC70_8004, // global_store_dword v6, v4, s[0:1] offset:4
        0x0000_0406,
        0xDC70_8008, // global_store_dword v6, v5, s[0:1] offset:8
        0x0000_0506,
        0xBF81_0000, // s_endpgm
    ]
}

/// The module's Workgroup array: (variable id, array type id, element type id,
/// length id).
pub(super) fn lds_array_decl(insts: &[(u32, &[u32])]) -> (u32, u32, u32, u32) {
    let array = insts
        .iter()
        .find(|(op, _)| *op == OP_TYPE_ARRAY)
        .map(|(_, operands)| operands)
        .expect("the LDS array type");
    let variable = insts
        .iter()
        .find(|(op, operands)| *op == OP_VARIABLE && operands[2] == STORAGE_WORKGROUP)
        .map(|(_, operands)| operands)
        .expect("the Workgroup variable");
    (variable[1], array[0], array[1], array[2])
}

/// Emit `program` with `lds_bytes`, asserting the `what` of its refusal.
pub(super) fn lds_refusal(program: &Program, lds_bytes: u32) -> &'static str {
    match emit_compute_with_lds(program, &no_io(), 0, [1, 1, 1], lds_bytes) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

/// The D1/D2 I/O: `v0` is the workgroup thread id, as in the `lds` demo.
pub(super) fn thread_id_io(program: &Program) -> Io {
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .expect("v0 is the thread id");
    Io {
        inputs: vec![(thread, crate::io::Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

/// S7d's D1 demo: a 4x4 transpose in 64 bytes of LDS. Lane `i` writes row `i`
/// (dwords `4i..4i+3`) with the consecutive values `9 + 4i` through `12 + 4i`,
/// `s_barrier`, then lane `c` reads column `c` (dwords `c`, `4+c`, `8+c`,
/// `12+c`) and sums it. Column `c` sums to `60 + 4c`, the readback
/// `[60, 64, 68, 72]`.
pub(super) fn lds_transpose_words() -> Vec<u32> {
    vec![
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0       ; tid * 16, the row
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0       ; tid * 4
        0x4A04_0489, // v_add_nc_u32 v2, v2, 9        ; 9 + 4 * tid
        0x4A06_0481, // v_add_nc_u32 v3, v2, 1
        0x4A08_0482, // v_add_nc_u32 v4, v2, 2
        0x4A0A_0483, // v_add_nc_u32 v5, v2, 3
        0xD834_0000, // ds_write_b32 v1, v2
        0x0000_0201,
        0xD834_0004, // ds_write_b32 v1, v3 offset:4
        0x0000_0301,
        0xD834_0008, // ds_write_b32 v1, v4 offset:8
        0x0000_0401,
        0xD834_000C, // ds_write_b32 v1, v5 offset:12
        0x0000_0501,
        0xBF8A_0000, // s_barrier
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0       ; tid * 4, the column
        0xD8D8_0000, // ds_read_b32 v7, v6
        0x0700_0006,
        0xD8D8_0010, // ds_read_b32 v8, v6 offset:16
        0x0800_0006,
        0xD8D8_0020, // ds_read_b32 v9, v6 offset:32
        0x0900_0006,
        0xD8D8_0030, // ds_read_b32 v10, v6 offset:48
        0x0A00_0006,
        0x4A0E_1107, // v_add_nc_u32 v7, v7, v8
        0x4A12_1509, // v_add_nc_u32 v9, v9, v10
        0x4A0E_1307, // v_add_nc_u32 v7, v7, v9
        0xDC70_8000, // global_store_dword v6, v7, s[0:1]
        0x0000_0706,
        0xBF81_0000, // s_endpgm
    ]
}

/// S7d's D2 demo: lane 0 zeroes `LDS[0]` under a saved EXEC, `s_barrier`, all
/// sixteen lanes add their lane id, `s_barrier`, and lane 0 reads the cell and
/// stores it. `0 + 1 + ... + 15 = 120`.
pub(super) fn lds_reduction_words() -> Vec<u32> {
    vec![
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000, // ds_write_b32 v1, v1        ; LDS[0] = 0, lane 0 only
        0x0000_0101,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]  ; every lane again
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBF8A_0000, // s_barrier
        0xD800_0000, // ds_add_u32 v1, v0          ; LDS[0] += tid
        0x0000_0001,
        0xBF8A_0000, // s_barrier
        0x7DA4_0080, // v_cmpx_eq_u32 0, v0        ; lane 0
        0xD8D8_0000, // ds_read_b32 v2, v1
        0x0200_0001,
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xDC70_8000, // global_store_dword v3, v2, s[0:1]
        0x0000_0203,
        0xBF81_0000, // s_endpgm
    ]
}

// ---------------------------------------------------------------------------
// S7c: DPP cross-lane moves and masks (RFC 0007 sections 3.2 and 6).
// ---------------------------------------------------------------------------
/// The ext word of a DPP16 encoding: `ctrl`, the two destination masks and
/// the two control bits, with VGPR `src` in the low byte.
pub(super) fn dpp16_ext(
    ctrl: u16,
    row_mask: u8,
    bank_mask: u8,
    bound_ctrl: bool,
    fi: bool,
    src: u8,
) -> u32 {
    (u32::from(row_mask) << 28)
        | (u32::from(bank_mask) << 24)
        | (u32::from(bound_ctrl) << 19)
        | (u32::from(fi) << 18)
        | (u32::from(ctrl) << 8)
        | u32::from(src)
}

pub(super) fn dpp_emit(words: &[u32], wave64: bool, local_size: [u32; 3]) -> SpirvModule {
    let program = build(words, wave64);
    emit_compute(&program, &no_io(), 4, local_size).expect("emit")
}

pub(super) fn dpp_refusal(words: &[u32], wave64: bool, local_size: [u32; 3]) -> &'static str {
    let program = build(words, wave64);
    match emit_compute(&program, &no_io(), 4, local_size) {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(_) => panic!("expected a refusal, got a module"),
    }
}

pub(super) fn select_count(insts: &[(u32, &[u32])]) -> usize {
    insts.iter().filter(|(op, _)| *op == OP_SELECT).count()
}

pub(super) fn constant_values(insts: &[(u32, &[u32])], ty: u32) -> HashSet<u32> {
    insts
        .iter()
        .filter(|(op, operands)| *op == OP_CONSTANT && operands[0] == ty)
        .map(|(_, operands)| operands[2])
        .collect()
}

/// The constant bases of every logical right shift. The DPP masks and the
/// control word are shifted by a runtime amount, so they appear here; the
/// lane and in-row shifts use a register base.
pub(super) fn shifted_constants(insts: &[(u32, &[u32])], u32_type: u32) -> HashSet<u32> {
    insts
        .iter()
        .filter(|(op, _)| *op == OP_SHIFT_RIGHT_LOGICAL)
        .filter_map(|(_, operands)| {
            defined_by(insts, OP_CONSTANT, operands[2])
                .filter(|constant| constant[0] == u32_type)
                .map(|constant| constant[2])
        })
        .collect()
}

/// The `BuiltIn` decoration (SPIR-V 11); the emitter spells it locally.
pub(super) const DECORATION_BUILTIN: u32 = 11;

/// The headless `dpp` demo's cases (the same words as
/// `crates/gantry-host/src/bin/dpp.rs`).
pub(super) fn dpp_demo_cases() -> Vec<(&'static str, Vec<u32>)> {
    const LSHL: u32 = 0x3408_0082; // v_lshlrev_b32 v4, 2, v0
    const FILL: u32 = 0x7E04_02C1; // v_mov_b32 v2, -1
    const MOV_DPP: u32 = 0x7E04_02FA; // v_mov_b32_dpp v2, v0
    const ADD_DPP: u32 = 0x4A04_06FA; // v_add_nc_u32_dpp v2, v0, v3
    const ONE: u32 = 0x7E06_0281; // v_mov_b32 v3, 1
    let store = [0xDC70_8000u32, 0x0000_0204];
    let mut cases: Vec<(&'static str, Vec<u32>)> = Vec::new();
    cases.push((
        "P0",
        vec![
            LSHL,
            FILL,
            MOV_DPP,
            dpp16_ext(0x0E4, 0xF, 0xF, false, false, 0),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    for (name, ext_word) in [
        ("P1", dpp16_ext(0x111, 0xF, 0xF, true, false, 0)),
        ("P2", dpp16_ext(0x121, 0xF, 0xF, false, false, 0)),
        ("P3", dpp16_ext(0x153, 0xF, 0xF, false, false, 0)),
        ("P4", dpp16_ext(0x111, 0xD, 0xF, true, false, 0)),
        ("P5", dpp16_ext(0x111, 0xF, 0xD, true, false, 0)),
    ] {
        cases.push((
            name,
            vec![
                LSHL,
                FILL,
                MOV_DPP,
                ext_word,
                store[0],
                store[1],
                0xBF81_0000,
            ],
        ));
    }
    for (name, bound) in [("P6 bound:0", false), ("P6 bound:1", true)] {
        cases.push((
            name,
            vec![
                LSHL,
                FILL,
                ONE,
                ADD_DPP,
                dpp16_ext(0x111, 0xF, 0xF, bound, false, 0),
                store[0],
                store[1],
                0xBF81_0000,
            ],
        ));
    }
    for (name, fi) in [("P7 fi:0", false), ("P7 fi:1", true)] {
        cases.push((
            name,
            vec![
                LSHL,
                FILL,
                0xBE8C_047E, // s_mov_b64 s[12:13], exec
                0x7DA4_0080, // v_cmpx_eq_u32 v0, 0
                MOV_DPP,
                dpp16_ext(0x055, 0xF, 0xF, false, fi, 0),
                0xBEFE_040C, // s_mov_b64 exec, s[12:13]
                store[0],
                store[1],
                0xBF81_0000,
            ],
        ));
    }
    let ext_mod = |ctrl: u16,
                   row_mask: u8,
                   bank_mask: u8,
                   bound_ctrl: bool,
                   fi: bool,
                   s0_neg: bool,
                   s0_abs: bool,
                   s1_neg: bool,
                   s1_abs: bool,
                   src: u8|
     -> u32 {
        dpp16_ext(ctrl, row_mask, bank_mask, bound_ctrl, fi, src)
            | (u32::from(s0_neg) << 20)
            | (u32::from(s0_abs) << 21)
            | (u32::from(s1_neg) << 22)
            | (u32::from(s1_abs) << 23)
    };
    cases.push((
        "P8",
        vec![
            LSHL,
            0x7E02_0D00, // v_cvt_f32_u32 v1, v0
            0x7E06_02FF,
            (-3.5f32).to_bits(),
            0x0602_0701, // v_add_f32 v1, v1, v3
            FILL,
            0x7E04_02FA, // v_mov_b32_dpp v2, v1
            ext_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P9",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E06_02F4, // v_mov_b32 v3, 2.0
            FILL,
            0x0604_06FA, // v_add_f32_dpp v2, v1, v3
            ext_mod(0x111, 0xD, 0xD, false, false, false, true, true, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P10",
        vec![
            LSHL,
            0x4A02_0081, // v_add_nc_u32 v1, 1, v0
            0x7E02_0D01, // v_cvt_f32_u32 v1, v1
            0x7E06_02F4, // v_mov_b32 v3, 2.0
            0x7E04_02FF,
            3.0f32.to_bits(),
            0xBE8C_047E,
            0x7DA8_0084, // v_cmpx_gt_u32 exec, 4, v0
            0x5604_06FA, // v_fmac_f32_dpp v2, v1, v3
            ext_mod(0x111, 0xF, 0xF, false, false, true, false, false, false, 1),
            0xBEFE_040C,
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P11",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E06_02F4,
            FILL,
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
            0x0204_06FA, // v_cndmask_b32_dpp v2, v1, v3
            ext_mod(0x01B, 0xF, 0xF, true, false, true, true, true, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P21",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E02_1501,
            0x7E06_02FF,
            0x0000_8000,
            0x7E04_02FF,
            0xCAFE_BEEF,
            0x6404_06FA,
            ext_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P22",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E02_1501,
            0x7E06_02FF,
            0x0000_4000,
            0x7E04_02FF,
            0x5555_3C00,
            0xBE8C_047E,
            0x7DA8_0084,
            0x6C04_06FA,
            dpp16_ext(0x111, 0xF, 0xF, false, false, 1),
            0xBEFE_040C,
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P23",
        vec![
            LSHL,
            0x7E02_02FF,
            0x4000_3C00,
            0x7E06_02FF,
            0x4200_4000,
            0x7E04_02FF,
            0x3C00_3800,
            0xBE8C_047E,
            0x7DA8_0084,
            0x7804_06FA,
            dpp16_ext(0x111, 0xF, 0xF, false, false, 1),
            0xBEFE_040C,
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P24",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E06_02F4,
            FILL,
            0x0A04_06FA,
            ext_mod(0x111, 0xD, 0xD, false, false, false, true, true, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P25",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E04_02FF,
            0xABCD_0000,
            0x7E04_14FA,
            ext_mod(0x111, 0xF, 0xF, true, false, true, true, false, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P26",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E02_1501,
            FILL,
            0x7E04_16FA,
            ext_mod(0x01B, 0xF, 0xF, false, false, true, true, false, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P27",
        vec![
            LSHL,
            0x7E02_0D00,
            0x7E06_02FF,
            (-2.0f32).to_bits(),
            FILL,
            0x5E04_06FA,
            ext_mod(0x01B, 0xF, 0xF, false, false, true, false, false, true, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases.push((
        "P28",
        vec![
            LSHL,
            0x3602_0083,
            0x4A02_0281,
            0x7E06_0283,
            FILL,
            0x3404_06FA,
            dpp16_ext(0x0B1, 0xF, 0xF, false, false, 1),
            store[0],
            store[1],
            0xBF81_0000,
        ],
    ));
    cases
}

/// Minimal SPIR-V compute interpreter for value-based unit tests: executes
/// single-invocation compute modules with push constants, physical storage
/// memory, `OpFunctionCall`, `OpPhi`, `OpSelect`, bitwise/integer/float bits,
/// and GLSL.std.450 `Fma`.
pub(super) fn eval_spirv(
    words: &[u32],
    push: &[u32],
    memory: &mut std::collections::BTreeMap<u64, u32>,
) {
    eval_spirv_inner(
        words,
        push,
        1,
        memory,
        &[],
        None,
        None,
        None,
        None,
        FragmentSimConfig::default(),
    );
}

pub(super) fn eval_spirv_wave(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    memory: &mut std::collections::BTreeMap<u64, u32>,
) {
    eval_spirv_inner(
        words,
        push,
        lane_count,
        memory,
        &[],
        None,
        None,
        None,
        None,
        FragmentSimConfig::default(),
    );
}

/// The 2D images a wave interpreter run sees, and what it did to them
/// (`eval_spirv_wave_images`). Image slots index the sampled array (binding
/// 0); sampler slots are all point/clamp.
#[derive(Default)]
pub(super) struct WaveImages {
    /// `slot -> (width, height, texels)`, a texel being four float bit patterns.
    pub sampled_2d: HashMap<u32, (u32, u32, Vec<[u32; 4]>)>,
    /// `slot -> mip chain`, each level `(width, height, texels)` like
    /// `sampled_2d`. An implicit-LOD sample reads the level its quad
    /// derivatives select; an explicit one still reads `sampled_2d`.
    pub sampled_2d_mips: HashMap<u32, Vec<(u32, u32, Vec<[u32; 4]>)>>,
    /// `slot -> (width, height, words)` for 2D `R32Uint` storage image atomics.
    pub storage_2d: HashMap<u32, (u32, u32, Vec<u32>)>,
    /// `(dim, arrayed, slot) -> (width, height, depth_or_layers, texels)` for
    /// binding-2 `OpImageRead` (98) and `OpImageQuerySize` (104).
    /// Texels are stored as 4 raw 32-bit words (linear x, then y, then z/layer).
    pub storage_images: HashMap<(u32, u32, u32), (u32, u32, u32, Vec<[u32; 4]>)>,
    /// `(lane, binding, slot, dim, arrayed, img_format, coords)` of every
    /// `OpImageRead`, in execution order.
    pub storage_reads: Vec<(usize, u32, u32, u32, u32, u32, Vec<u32>)>,
    /// `(lane, binding, slot, dim, arrayed, img_format)` of every
    /// `OpImageQuerySize`, in execution order.
    pub storage_queries: Vec<(usize, u32, u32, u32, u32, u32)>,
    /// `slot -> (width, height, layers)` for `OpImageQuerySizeLod` on `2DArray`.
    pub sampled_2d_array: HashMap<u32, (u32, u32, u32)>,
    /// `slot -> (width, height, depth)` for `OpImageQuerySizeLod` on `3D`.
    pub sampled_3d: HashMap<u32, (u32, u32, u32)>,
    /// `slot -> (size, mips)` for `OpImageQuerySizeLod`/`Levels` on `Cube`.
    pub sampled_cube: HashMap<u32, (u32, u32)>,
    /// `slot -> (size, cubes, mips)` for `OpImageQuerySizeLod`/`Levels` on `CubeArray`.
    pub sampled_cube_array: HashMap<u32, (u32, u32, u32)>,
    /// Optional explicit mip count per slot (defaults to `sampled_2d_mips` / `1`).
    pub mip_levels: HashMap<u32, u32>,
    /// `(lane, image slot, x, y)` of every `OpImageFetch`, in execution order.
    pub fetches: Vec<(usize, u32, u32, u32)>,
    /// `(lane, image slot, sampler slot, x, y)` of every explicit-LOD sample.
    pub samples: Vec<(usize, u32, u32, u32, u32)>,
}

/// `eval_spirv_wave` plus the sampled-image array: `OpImageFetch` and
/// `OpImageSampleExplicitLod` read `images` (mip 0 only, point filtering), and
/// each executed one is recorded per lane.
pub(super) fn eval_spirv_wave_images(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    memory: &mut std::collections::BTreeMap<u64, u32>,
    images: &mut WaveImages,
) {
    eval_spirv_inner(
        words,
        push,
        lane_count,
        memory,
        &[],
        Some(images),
        None,
        None,
        None,
        FragmentSimConfig::default(),
    );
}

/// Fragment helper-lane simulation options for `eval_spirv_stage_wave*`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FragmentSimConfig {
    /// Bitmask of initial helper lanes (`lane < 64 && ((helper_mask >> lane) & 1) != 0`).
    pub helper_mask: u64,
    /// When `true`, exclude initial helper lanes from `OpGroupNonUniformBallot`
    /// and `OpGroupNonUniformShuffle*`/`Broadcast`, while keeping all 4 quad
    /// lanes participating in `OpGroupNonUniformQuad*`.
    pub exclude_helpers_from_ballot_shuffle: bool,
}

/// `eval_spirv_stage_wave` with the sampled-image array and per-invocation
/// inputs: `lane_inputs[lane]` is that invocation's `(decoration, builtin,
/// data)` entries, in place of the uniform `io_inputs`. A fragment quad's
/// lanes then hold different interpolants, as the rasterizer gives them.
pub(super) fn eval_spirv_stage_wave_images(
    words: &[u32],
    push: &[u32],
    memory: &mut std::collections::BTreeMap<u64, u32>,
    lane_inputs: &[Vec<(u32, u32, [u32; 4])>],
    images: &mut WaveImages,
) -> HashMap<(u32, u32), Vec<u32>> {
    eval_spirv_stage_wave_images_with(
        words,
        push,
        memory,
        lane_inputs,
        images,
        FragmentSimConfig::default(),
    )
}

/// `eval_spirv_stage_wave_images` with explicit [`FragmentSimConfig`].
pub(super) fn eval_spirv_stage_wave_images_with(
    words: &[u32],
    push: &[u32],
    memory: &mut std::collections::BTreeMap<u64, u32>,
    lane_inputs: &[Vec<(u32, u32, [u32; 4])>],
    images: &mut WaveImages,
    sim: FragmentSimConfig,
) -> HashMap<(u32, u32), Vec<u32>> {
    eval_spirv_inner(
        words,
        push,
        lane_inputs.len(),
        memory,
        &[],
        Some(images),
        None,
        None,
        Some(lane_inputs.to_vec()),
        sim,
    )
}

/// The key of `OpSetMeshOutputsEXT`'s `[vertices, primitives]` in the outputs
/// `eval_spirv_stage` returns.
pub(super) const MESH_COUNTS_KEY: (u32, u32) = (u32::MAX, 0);

pub(super) fn eval_spirv_stage(
    words: &[u32],
    push: &[u32],
    memory: &mut std::collections::BTreeMap<u64, u32>,
    io_inputs: &[(u32, u32, [u32; 4])],
) -> HashMap<(u32, u32), Vec<u32>> {
    eval_spirv_inner(
        words,
        push,
        1,
        memory,
        io_inputs,
        None,
        None,
        None,
        None,
        FragmentSimConfig::default(),
    )
}

/// `eval_spirv_stage` over `lane_count` invocations that run in lockstep (a
/// mesh workgroup of one wave: `LocalInvocationIndex` is the lane).
pub(super) fn eval_spirv_stage_wave(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    memory: &mut std::collections::BTreeMap<u64, u32>,
    io_inputs: &[(u32, u32, [u32; 4])],
) -> HashMap<(u32, u32), Vec<u32>> {
    eval_spirv_stage_wave_with(
        words,
        push,
        lane_count,
        memory,
        io_inputs,
        FragmentSimConfig::default(),
    )
}

/// `eval_spirv_stage_wave` with explicit [`FragmentSimConfig`].
pub(super) fn eval_spirv_stage_wave_with(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    memory: &mut std::collections::BTreeMap<u64, u32>,
    io_inputs: &[(u32, u32, [u32; 4])],
    sim: FragmentSimConfig,
) -> HashMap<(u32, u32), Vec<u32>> {
    eval_spirv_inner(
        words, push, lane_count, memory, io_inputs, None, None, None, None, sim,
    )
}

/// `eval_spirv_stage_wave` for a mesh workgroup of any size (up to 256
/// invocations, each its own thread: a branch may diverge and
/// `OpControlBarrier` is a rendezvous), with every `Output` word starting as
/// `poison` instead of zero, so a slot no invocation writes is distinguishable
/// from one written with zero.
pub(super) fn eval_mesh_group(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    io_inputs: &[(u32, u32, [u32; 4])],
    poison: u32,
) -> HashMap<(u32, u32), Vec<u32>> {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_inner(
        words,
        push,
        lane_count,
        &mut memory,
        io_inputs,
        None,
        Some(poison),
        None,
        None,
        FragmentSimConfig::default(),
    )
}

/// How a mesh workgroup's invocations sit in subgroups (RFC 0014 S8c): the
/// invocation with `LocalInvocationIndex` `i` is lane `i % width` of the
/// subgroup `i / width`, or, `reversed`, of the subgroup `count - 1 - i /
/// width`, so `SubgroupId * width + lane` differs from `LocalInvocationIndex`
/// and a module that mixed the two would fail.
#[derive(Clone, Copy)]
pub(super) struct SubgroupLayout {
    pub width: usize,
    pub reversed: bool,
}

impl SubgroupLayout {
    /// `(SubgroupId, SubgroupLocalInvocationId)` of invocation `index` in a
    /// group of `count`.
    fn place(self, index: usize, count: usize) -> (usize, usize) {
        let subgroup = index / self.width;
        let subgroup = if self.reversed {
            count.div_ceil(self.width) - 1 - subgroup
        } else {
            subgroup
        };
        (subgroup, index % self.width)
    }
}

/// `eval_mesh_group` where the invocations are real subgroups: `layout` gives
/// `SubgroupId` and `SubgroupLocalInvocationId`, and a ballot or shuffle is a
/// rendezvous of the active invocations of one subgroup.
pub(super) fn eval_mesh_group_subgroups(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    io_inputs: &[(u32, u32, [u32; 4])],
    poison: u32,
    layout: SubgroupLayout,
) -> HashMap<(u32, u32), Vec<u32>> {
    let mut memory = std::collections::BTreeMap::new();
    eval_spirv_inner(
        words,
        push,
        lane_count,
        &mut memory,
        io_inputs,
        None,
        Some(poison),
        Some(layout),
        None,
        FragmentSimConfig::default(),
    )
}

thread_local! {
    /// Whether the evaluator flushes a denormal operand of `Log2`, `Sqrt` and
    /// `InverseSqrt`, as a device may: both answers have to hold.
    pub(super) static FLUSH_DENORMAL_OPERANDS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// `x` as the device sees an operand: a denormal is its zero when flushing.
fn operand_f32(bits: u64) -> f32 {
    let x = f32::from_bits(bits as u32);
    if x.is_subnormal() && FLUSH_DENORMAL_OPERANDS.get() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

/// [`operand_f32`] for `f64`.
fn operand_f64(bits: u64) -> f64 {
    let x = f64::from_bits(bits);
    if x.is_subnormal() && FLUSH_DENORMAL_OPERANDS.get() {
        0.0f64.copysign(x)
    } else {
        x
    }
}

fn eval_spirv_inner(
    words: &[u32],
    push: &[u32],
    lane_count: usize,
    memory: &mut std::collections::BTreeMap<u64, u32>,
    io_inputs: &[(u32, u32, [u32; 4])],
    images: Option<&mut WaveImages>,
    poison: Option<u32>,
    subgroups: Option<SubgroupLayout>,
    lane_inputs: Option<Vec<Vec<(u32, u32, [u32; 4])>>>,
    sim: FragmentSimConfig,
) -> HashMap<(u32, u32), Vec<u32>> {
    assert!((1..=256).contains(&lane_count), "invalid lane_count");
    #[derive(Clone, Debug)]
    enum Val {
        Int(u64, u32),
        Bool(bool),
        Comp(Vec<Val>),
        Var(u32, Vec<u32>),
        LocalVar(usize, u32, Vec<u32>),
        Phys(u64),
        /// An element of the sampled-image (binding 0), sampler (binding 1),
        /// or storage-image (binding 2) array: `(binding, slot, dim, arrayed, format)`.
        ImageElem(u32, u32, u32, u32, u32),
        /// `OpSampledImage`: image slot and sampler slot.
        SampledImage(u32, u32),
        /// `OpImageTexelPointer`: `(slot, x, y)` in a 2D `R32Uint` storage image.
        ImageTexel(u32, u32, u32),
    }

    #[derive(Clone)]
    enum Type {
        Void,
        Bool,
        Int(u32),
        Vector(u32, u32),
        Array(u32, u32),
        RuntimeArray(u32),
        Struct(Vec<u32>),
        Pointer(u32),
        Image(u32, u32, u32),
        Other,
    }

    fn mask(bits: u64, width: u32) -> u64 {
        if width >= 64 {
            bits
        } else {
            bits & ((1u64 << width) - 1)
        }
    }

    fn signed(bits: u64, width: u32) -> i64 {
        let shift = 64 - width;
        ((bits << shift) as i64) >> shift
    }

    fn default_val(types: &HashMap<u32, Type>, ty: u32) -> Val {
        match &types[&ty] {
            Type::Bool => Val::Bool(false),
            Type::Int(width) => Val::Int(0, *width),
            Type::Vector(elem, count) | Type::Array(elem, count) => {
                Val::Comp((0..*count).map(|_| default_val(types, *elem)).collect())
            }
            Type::Struct(members) => Val::Comp(
                members
                    .iter()
                    .map(|member| default_val(types, *member))
                    .collect(),
            ),
            Type::Pointer(_) => Val::Phys(0),
            Type::Void | Type::Image(_, _, _) | Type::RuntimeArray(_) | Type::Other => {
                Val::Comp(Vec::new())
            }
        }
    }

    fn group_reduce_identity(op: u32) -> u32 {
        match op {
            353 => i32::MAX as u32,
            354 | 359 => u32::MAX,
            356 => i32::MIN as u32,
            357 | 360 => 0,
            _ => unreachable!(),
        }
    }

    fn eval_group_reduce_op(op: u32, acc: u32, v: u32) -> u32 {
        match op {
            353 => (acc as i32).min(v as i32) as u32,
            354 => acc.min(v),
            356 => (acc as i32).max(v as i32) as u32,
            357 => acc.max(v),
            359 => acc & v,
            360 => acc | v,
            _ => unreachable!(),
        }
    }

    /// `default_val` with every integer word `word` (an `Output` array a mesh
    /// test wants to see written, not merely zero).
    fn poisoned_val(types: &HashMap<u32, Type>, ty: u32, word: u32) -> Val {
        match &types[&ty] {
            Type::Int(width) => {
                let val = if *width > 32 {
                    u64::from(word) | (u64::from(word) << 32)
                } else {
                    u64::from(word)
                };
                Val::Int(mask(val, *width), *width)
            }
            Type::Vector(elem, count) | Type::Array(elem, count) => Val::Comp(
                (0..*count)
                    .map(|_| poisoned_val(types, *elem, word))
                    .collect(),
            ),
            Type::Struct(members) => Val::Comp(
                members
                    .iter()
                    .map(|member| poisoned_val(types, *member, word))
                    .collect(),
            ),
            _ => default_val(types, ty),
        }
    }

    fn fill_push(types: &HashMap<u32, Type>, ty: u32, push: &[u32], next: &mut usize) -> Val {
        match &types[&ty] {
            Type::Int(32) => {
                let value = push.get(*next).copied().unwrap_or(0);
                *next += 1;
                Val::Int(u64::from(value), 32)
            }
            Type::Vector(elem, count) | Type::Array(elem, count) => Val::Comp(
                (0..*count)
                    .map(|_| fill_push(types, *elem, push, next))
                    .collect(),
            ),
            Type::Struct(members) => Val::Comp(
                members
                    .iter()
                    .map(|member| fill_push(types, *member, push, next))
                    .collect(),
            ),
            _ => panic!("unsupported push-constant type"),
        }
    }

    /// One invocation of a mesh workgroup, run as its own thread.
    struct Lane {
        locals: HashMap<u32, Val>,
        block: u32,
        previous: u32,
        at: usize,
        done: bool,
        waiting: bool,
        /// `waiting` at a subgroup operation, not a barrier.
        collective: bool,
        counts: Option<(u32, u32)>,
    }

    struct Vm<'a> {
        insts: Vec<(u32, Vec<u32>)>,
        types: HashMap<u32, Type>,
        globals: HashMap<u32, Val>,
        vars: HashMap<u32, Val>,
        lane_vars: Vec<HashMap<u32, Val>>,
        local_invocation_var: Option<u32>,
        subgroup_lane_var: Option<u32>,
        /// `SubgroupId`'s variable, and the layout the subgroup variables read.
        subgroup_id_var: Option<u32>,
        /// `subgroup_lane_var` is `SubgroupLocalInvocationId`, not a mesh
        /// module's `LocalInvocationIndex`.
        subgroup_lane_is_hardware: bool,
        /// `HelperInvocation` (`BuiltIn 23`) variable, reading `true` if the
        /// lane is an initial helper or was demoted (#391 / #446).
        helper_invocation_var: Option<u32>,
        subgroups: Option<SubgroupLayout>,
        lane_count: usize,
        functions: HashMap<u32, usize>,
        memory: &'a mut std::collections::BTreeMap<u64, u32>,
        steps: usize,
        /// Descriptor-array variables by id, with `(binding, dim, arrayed)`.
        image_vars: HashMap<u32, (u32, u32, u32, u32)>,
        images: Option<&'a mut WaveImages>,
        /// Per-lane sample coordinates of the `OpFunctionCall` currently
        /// executing in `call_wave`, for an `OpImageSampleImplicitLod` in
        /// the callee: the derivatives are over the quad's lanes, whose
        /// coordinates only the call site holds together.
        implicit_quad_coords: Option<Vec<[f32; 2]>>,
        /// `OpSetMeshOutputsEXT`'s operands, which every invocation must agree on.
        mesh_counts: Option<(u32, u32)>,
        /// Per-lane `OpDemoteToHelperInvocation` state (#391): a demoted
        /// invocation writes no fragment output.
        demoted: Vec<bool>,
        /// Per-lane initial `HelperInvocation` state from `FragmentSimConfig`
        /// or per-lane `BuiltIn 23` inputs.
        initial_helpers: Vec<bool>,
        /// When `true`, exclude initial helper lanes from `OpGroupNonUniformBallot`
        /// and `OpGroupNonUniformShuffle*`/`Broadcast`.
        exclude_helpers_from_ballot_shuffle: bool,
        /// Module-level `OpUndef` integer ids mapped to `0xDEAD_BEEF` poison on
        /// helper lanes.
        undef_poison_ids: HashMap<u32, Val>,
        /// The `Output` variable ids, whose stores a helper invocation skips.
        output_var_ids: HashSet<u32>,
        /// `Uniform` / `StorageBuffer` variable ids, whose stores/atomics a
        /// helper invocation skips.
        storage_var_ids: HashSet<u32>,
    }

    impl Vm<'_> {
        fn get(&self, locals: &HashMap<u32, Val>, id: u32) -> Val {
            locals
                .get(&id)
                .or_else(|| self.globals.get(&id))
                .unwrap_or_else(|| panic!("id {id} undefined"))
                .clone()
        }

        fn get_lane(&self, locals: &HashMap<u32, Val>, id: u32, lane: usize) -> Val {
            if let Some(val) = locals.get(&id) {
                return val.clone();
            }
            if self.initial_helpers[lane]
                && let Some(poisoned) = self.undef_poison_ids.get(&id)
            {
                return poisoned.clone();
            }
            self.globals
                .get(&id)
                .unwrap_or_else(|| panic!("id {id} undefined"))
                .clone()
        }

        fn int(&self, locals: &HashMap<u32, Val>, id: u32) -> (u64, u32) {
            match self.get(locals, id) {
                Val::Int(bits, width) => (bits, width),
                other => panic!("expected integer, got {other:?}"),
            }
        }

        fn int_lane(&self, locals: &HashMap<u32, Val>, id: u32, lane: usize) -> (u64, u32) {
            match self.get_lane(locals, id, lane) {
                Val::Int(bits, width) => (bits, width),
                other => panic!("expected integer, got {other:?}"),
            }
        }

        fn boolean(&self, locals: &HashMap<u32, Val>, id: u32) -> bool {
            match self.get(locals, id) {
                Val::Bool(value) => value,
                other => panic!("expected bool, got {other:?}"),
            }
        }

        fn boolean_lane(&self, locals: &HashMap<u32, Val>, id: u32, lane: usize) -> bool {
            match self.get_lane(locals, id, lane) {
                Val::Bool(value) => value,
                other => panic!("expected bool, got {other:?}"),
            }
        }

        fn width(&self, ty: u32) -> u32 {
            match self.types[&ty] {
                Type::Int(width) => width,
                _ => panic!("expected int/float type"),
            }
        }

        fn call(&mut self, function: u32, args: Vec<Val>, lane: usize) -> Option<Val> {
            let start = self.functions[&function];
            let mut locals = HashMap::new();
            let mut labels = HashMap::new();
            let mut first = None;
            let mut params = args.into_iter();
            let mut i = start + 1;
            while self.insts[i].0 != 56 {
                let (op, a) = &self.insts[i];
                match op {
                    55 => _ = locals.insert(a[1], params.next().expect("arg")),
                    248 => {
                        labels.insert(a[0], i);
                        first.get_or_insert(a[0]);
                    }
                    _ => {}
                }
                i += 1;
            }
            let mut block = first.expect("body");
            let mut previous = 0;
            loop {
                let mut i = labels[&block] + 1;
                let mut incoming = Vec::new();
                while self.insts[i].0 == 245 {
                    let a = &self.insts[i].1;
                    let pair = a[2..]
                        .chunks(2)
                        .find(|pair| pair[1] == previous)
                        .expect("phi parent");
                    incoming.push((a[1], self.get_lane(&locals, pair[0], lane)));
                    i += 1;
                }
                locals.extend(incoming);
                loop {
                    self.steps += 1;
                    assert!(self.steps < 1_000_000, "interpreter step limit");
                    let (op, a) = self.insts[i].clone();
                    match op {
                        249 => {
                            previous = block;
                            block = a[0];
                            break;
                        }
                        250 => {
                            let cond = self.boolean_lane(&locals, a[0], lane);
                            previous = block;
                            block = if cond { a[1] } else { a[2] };
                            break;
                        }
                        251 => {
                            let sel = self.int_lane(&locals, a[0], lane).0 as u32;
                            let mut target = a[1];
                            for pair in a[2..].chunks(2) {
                                if pair[0] == sel {
                                    target = pair[1];
                                    break;
                                }
                            }
                            previous = block;
                            block = target;
                            break;
                        }
                        253 => return None,
                        254 => return Some(self.get_lane(&locals, a[0], lane)),
                        5380 => self.demoted[lane] = true,
                        224 | 246 | 247 | 8 | 317 => {}
                        62 => self.eval_store(&a, &locals, lane),
                        99 => self.eval_image_write(&a, &locals, lane),
                        _ => {
                            let (ty, id) = (a[0], a[1]);
                            let value = self.eval_op(op, ty, &a, &mut locals, lane);
                            locals.insert(id, value);
                        }
                    }
                    i += 1;
                }
            }
        }

        /// Enter `lane.block`: take its phis from the block the lane came from.
        fn enter(&self, lane: &mut Lane, labels: &HashMap<u32, usize>) {
            let mut i = labels[&lane.block] + 1;
            let mut incoming = Vec::new();
            while self.insts[i].0 == 245 {
                let a = &self.insts[i].1;
                let pair = a[2..]
                    .chunks(2)
                    .find(|pair| pair[1] == lane.previous)
                    .expect("phi parent");
                incoming.push((a[1], self.get(&lane.locals, pair[0])));
                i += 1;
            }
            lane.locals.extend(incoming);
            lane.at = i;
        }

        /// A mesh workgroup: every invocation is its own thread through the
        /// entry function, so a branch may diverge between them. An
        /// `OpControlBarrier` is a rendezvous (every invocation must reach the
        /// same one) and `OpSetMeshOutputsEXT` must run once in every invocation
        /// with the same operands.
        fn call_group(&mut self, function: u32, lane_count: usize) {
            let start = self.functions[&function];
            let mut labels = HashMap::new();
            let mut first = None;
            let mut i = start + 1;
            while self.insts[i].0 != 56 {
                let (op, a) = &self.insts[i];
                if *op == 248 {
                    labels.insert(a[0], i);
                    first.get_or_insert(a[0]);
                }
                i += 1;
            }
            let first = first.expect("body");
            let mut lanes: Vec<Lane> = (0..lane_count)
                .map(|_| Lane {
                    locals: HashMap::new(),
                    block: first,
                    previous: 0,
                    at: 0,
                    done: false,
                    waiting: false,
                    collective: false,
                    counts: None,
                })
                .collect();
            for lane in &mut lanes {
                self.enter(lane, &labels);
            }
            loop {
                for (index, lane) in lanes.iter_mut().enumerate() {
                    while !lane.done && !lane.waiting {
                        self.steps += 1;
                        assert!(self.steps < 4_000_000, "interpreter step limit");
                        let (op, a) = self.insts[lane.at].clone();
                        match op {
                            249 | 250 | 251 => {
                                let target = if op == 249 {
                                    a[0]
                                } else if op == 250 {
                                    if self.boolean(&lane.locals, a[0]) {
                                        a[1]
                                    } else {
                                        a[2]
                                    }
                                } else {
                                    let sel = self.int(&lane.locals, a[0]).0 as u32;
                                    let mut target = a[1];
                                    for pair in a[2..].chunks(2) {
                                        if pair[0] == sel {
                                            target = pair[1];
                                            break;
                                        }
                                    }
                                    target
                                };
                                lane.previous = lane.block;
                                lane.block = target;
                                self.enter(lane, &labels);
                            }
                            253 => lane.done = true,
                            5380 => {
                                self.demoted[index] = true;
                                lane.at += 1;
                            }
                            224 => {
                                let scope = self.int(&lane.locals, a[0]).0;
                                assert!(
                                    matches!(scope, 2 | 3),
                                    "barrier scope {scope}, expected Workgroup (2) or Subgroup (3)"
                                );
                                lane.waiting = true;
                            }
                            246 | 247 | 8 | 317 => lane.at += 1,
                            5295 => {
                                assert!(lane.counts.is_none(), "counts set twice");
                                lane.counts = Some((
                                    self.int(&lane.locals, a[0]).0 as u32,
                                    self.int(&lane.locals, a[1]).0 as u32,
                                ));
                                lane.at += 1;
                            }
                            62 => {
                                self.eval_store(&a, &lane.locals, index);
                                lane.at += 1;
                            }
                            57 if self.function_contains_subgroup_op(a[2]) => {
                                assert!(
                                    self.subgroups.is_some(),
                                    "a wave operation in a mesh group"
                                );
                                lane.waiting = true;
                                lane.collective = true;
                            }
                            335 | 337 | 339 | 345 | 353 | 354 | 356 | 357 | 359 | 360 | 366 => {
                                assert!(
                                    self.subgroups.is_some(),
                                    "a wave operation in a mesh group"
                                );
                                lane.waiting = true;
                                lane.collective = true;
                            }
                            341 => {
                                let value = self.ballot_bit_extract(&lane.locals, &a);
                                lane.locals.insert(a[1], value);
                                lane.at += 1;
                            }
                            343 => {
                                let value = self.ballot_find_lsb(&lane.locals, &a);
                                lane.locals.insert(a[1], value);
                                lane.at += 1;
                            }
                            _ => {
                                let (ty, id) = (a[0], a[1]);
                                let value = self.eval_op(op, ty, &a, &mut lane.locals, index);
                                lane.locals.insert(id, value);
                                lane.at += 1;
                            }
                        }
                    }
                }
                let live = lanes.iter().filter(|lane| !lane.done).count();
                if live == 0 {
                    break;
                }
                if lanes.iter().any(|lane| lane.collective) {
                    assert!(
                        self.release_collectives(&mut lanes),
                        "a subgroup operation that not every active invocation reaches"
                    );
                    continue;
                }
                assert_eq!(
                    live, lane_count,
                    "a barrier that not every invocation reaches"
                );
                let at = lanes[0].at;
                assert!(
                    lanes.iter().all(|lane| lane.at == at),
                    "a barrier whose invocations wait at different instructions"
                );
                for lane in &mut lanes {
                    lane.waiting = false;
                    lane.at += 1;
                }
            }
            let counts = lanes[0].counts;
            for lane in &lanes {
                assert_eq!(lane.counts, counts, "non-uniform counts");
            }
            self.mesh_counts = counts;
        }

        /// `OpGroupNonUniformBallotBitExtract` of one invocation.
        fn ballot_bit_extract(&self, locals: &HashMap<u32, Val>, a: &[u32]) -> Val {
            let index = self.int(locals, a[4]).0 as u32;
            let Val::Comp(words) = self.get(locals, a[3]) else {
                panic!("ballot bit extract expects uvec4");
            };
            let word = match words.get((index / 32) as usize) {
                Some(Val::Int(bits, _)) => *bits as u32,
                _ => 0,
            };
            Val::Bool((word >> (index % 32)) & 1 != 0)
        }

        /// `OpGroupNonUniformBallotFindLSB` of one invocation: the lowest set
        /// bit of the ballot's low two components.
        fn ballot_find_lsb(&self, locals: &HashMap<u32, Val>, a: &[u32]) -> Val {
            let Val::Comp(words) = self.get(locals, a[3]) else {
                panic!("FindLSB expects a ballot uvec4");
            };
            let bits = [0, 1].iter().fold(0u64, |acc, &k| match words.get(k) {
                Some(Val::Int(word, _)) => acc | ((*word & 0xFFFF_FFFF) << (32 * k)),
                _ => acc,
            });
            let lsb = if bits == 0 {
                u64::MAX & 0xFFFF_FFFF
            } else {
                u64::from(bits.trailing_zeros())
            };
            Val::Int(lsb, 32)
        }

        /// Run every subgroup whose active invocations all wait at the same
        /// ballot, broadcast or shuffle; true if any ran. An invocation that
        /// has finished is inactive.
        fn release_collectives(&mut self, lanes: &mut [Lane]) -> bool {
            let layout = self.subgroups.expect("a subgroup layout");
            let count = lanes.len();
            let mut released = false;
            let subgroups = count.div_ceil(layout.width);
            for subgroup in 0..subgroups {
                let members: Vec<usize> = (0..count)
                    .filter(|&i| layout.place(i, count).0 == subgroup && !lanes[i].done)
                    .collect();
                let Some(&first) = members.first() else {
                    continue;
                };
                let at = lanes[first].at;
                if !members
                    .iter()
                    .all(|&i| lanes[i].collective && lanes[i].at == at)
                {
                    continue;
                }
                let a = self.insts[at].1.clone();
                let lane_of = |i: usize| layout.place(i, count).1;
                let mut results = Vec::new();
                match self.insts[at].0 {
                    57 => {
                        let args: Vec<Vec<Val>> = members
                            .iter()
                            .map(|&i| {
                                a[3..]
                                    .iter()
                                    .map(|&arg| self.get(&lanes[i].locals, arg))
                                    .collect()
                            })
                            .collect();
                        let lane_ids: Vec<usize> = members.iter().map(|&i| lane_of(i)).collect();
                        let ret = self.call_group_subgroup_fn(a[2], &lane_ids, &args);
                        results.extend(
                            members
                                .into_iter()
                                .zip(ret)
                                .filter_map(|(i, v)| v.map(|val| (i, val))),
                        );
                    }
                    335 => {
                        let any = members
                            .iter()
                            .any(|&i| self.boolean(&lanes[i].locals, a[3]));
                        results.extend(members.iter().map(|&i| (i, Val::Bool(any))));
                    }
                    339 => {
                        let mut bits = 0u64;
                        for &i in &members {
                            if self.boolean(&lanes[i].locals, a[3]) {
                                bits |= 1u64 << lane_of(i);
                            }
                        }
                        let ballot = Val::Comp(vec![
                            Val::Int(bits & 0xFFFF_FFFF, 32),
                            Val::Int(bits >> 32, 32),
                            Val::Int(0, 32),
                            Val::Int(0, 32),
                        ]);
                        results.extend(members.iter().map(|&i| (i, ballot.clone())));
                    }
                    366 => {
                        for &i in &members {
                            let axis = self.int(&lanes[i].locals, a[4]).0 as usize;
                            let src_lane = lane_of(i) ^ (1 << axis);
                            let source = members.iter().find(|&&m| lane_of(m) == src_lane);
                            let value = source.map_or_else(
                                || default_val(&self.types, a[0]),
                                |&m| self.get(&lanes[m].locals, a[3]),
                            );
                            results.push((i, value));
                        }
                    }
                    353 | 354 | 356 | 357 | 359 | 360 => {
                        assert_eq!(a[3], 0, "only GroupOperation::Reduce supported");
                        let op_code = self.insts[at].0;
                        let mut acc = group_reduce_identity(op_code);
                        for &m in &members {
                            let v = self.int(&lanes[m].locals, a[4]).0 as u32;
                            acc = eval_group_reduce_op(op_code, acc, v);
                        }
                        let val = Val::Int(u64::from(acc), 32);
                        results.extend(members.iter().map(|&i| (i, val.clone())));
                    }
                    _ => {
                        for &i in &members {
                            let src_lane = self.int(&lanes[i].locals, a[4]).0 as usize;
                            let source = members.iter().find(|&&m| lane_of(m) == src_lane);
                            let value = source.map_or_else(
                                || default_val(&self.types, a[0]),
                                |&m| self.get(&lanes[m].locals, a[3]),
                            );
                            results.push((i, value));
                        }
                    }
                }
                for (i, value) in results {
                    lanes[i].locals.insert(a[1], value);
                    lanes[i].waiting = false;
                    lanes[i].collective = false;
                    lanes[i].at += 1;
                }
                released = true;
            }
            released
        }

        /// The implicit LOD `log2(max(rho_x, rho_y))` over lane `lane`'s
        /// quad (four consecutive lanes), `rho` scaled by the base level's
        /// texel counts. A zero derivative gives `-inf`, as `log2(0)` does.
        fn quad_lod(quad: &[[f32; 2]], lane: usize, w: f32, h: f32) -> f32 {
            let base = lane & !3;
            let own = quad[lane];
            let q: Vec<[f32; 2]> = (0..4)
                .map(|i| quad.get(base + i).copied().unwrap_or(own))
                .collect();
            let ddx = [
                ((q[1][0] - q[0][0]) + (q[3][0] - q[2][0])) / 2.0,
                ((q[1][1] - q[0][1]) + (q[3][1] - q[2][1])) / 2.0,
            ];
            let ddy = [
                ((q[2][0] - q[0][0]) + (q[3][0] - q[1][0])) / 2.0,
                ((q[2][1] - q[0][1]) + (q[3][1] - q[1][1])) / 2.0,
            ];
            let rho = (ddx[0] * w)
                .hypot(ddx[1] * h)
                .max((ddy[0] * w).hypot(ddy[1] * h));
            rho.log2()
        }

        fn function_contains(&self, function: u32, wanted: u32) -> bool {
            let mut i = self.functions[&function] + 1;
            while self.insts[i].0 != 56 {
                if self.insts[i].0 == wanted {
                    return true;
                }
                i += 1;
            }
            false
        }

        fn call_group_subgroup_fn(
            &mut self,
            function: u32,
            lane_ids: &[usize],
            lane_args: &[Vec<Val>],
        ) -> Vec<Option<Val>> {
            let start = self.functions[&function];
            let mut locals_per: Vec<HashMap<u32, Val>> =
                (0..lane_ids.len()).map(|_| HashMap::new()).collect();
            let mut i = start + 1;
            let mut param_index = 0usize;
            while self.insts[i].0 == 55 {
                let a = &self.insts[i].1;
                for (m, locals) in locals_per.iter_mut().enumerate() {
                    locals.insert(a[1], lane_args[m][param_index].clone());
                }
                param_index += 1;
                i += 1;
            }
            assert_eq!(self.insts[i].0, 248, "straight-line subgroup helper");
            i += 1;
            loop {
                let (op, a) = self.insts[i].clone();
                match op {
                    253 => return vec![None; lane_ids.len()],
                    254 => {
                        return locals_per
                            .iter()
                            .enumerate()
                            .map(|(_m, locals)| Some(self.get(locals, a[0])))
                            .collect();
                    }
                    335 => {
                        let any = locals_per.iter().any(|l| self.boolean(l, a[3]));
                        for locals in &mut locals_per {
                            locals.insert(a[1], Val::Bool(any));
                        }
                    }
                    339 => {
                        let mut bits = 0u64;
                        for (m, locals) in locals_per.iter().enumerate() {
                            if self.boolean(locals, a[3]) {
                                bits |= 1u64 << lane_ids[m];
                            }
                        }
                        let ballot = Val::Comp(vec![
                            Val::Int(bits & 0xFFFF_FFFF, 32),
                            Val::Int(bits >> 32, 32),
                            Val::Int(0, 32),
                            Val::Int(0, 32),
                        ]);
                        for locals in &mut locals_per {
                            locals.insert(a[1], ballot.clone());
                        }
                    }
                    343 => {
                        for locals in &mut locals_per {
                            let val = self.ballot_find_lsb(locals, &a);
                            locals.insert(a[1], val);
                        }
                    }
                    337 | 345 => {
                        let mut out = Vec::with_capacity(lane_ids.len());
                        for (m, locals) in locals_per.iter().enumerate() {
                            let src_lane = self.int(locals, a[4]).0 as usize;
                            let val = lane_ids.iter().position(|&id| id == src_lane).map_or_else(
                                || default_val(&self.types, a[0]),
                                |src_m| self.get(&locals_per[src_m], a[3]),
                            );
                            out.push(val);
                            let _ = m;
                        }
                        for (locals, val) in locals_per.iter_mut().zip(out) {
                            locals.insert(a[1], val);
                        }
                    }
                    _ => {
                        for (m, locals) in locals_per.iter_mut().enumerate() {
                            let val = self.eval_op(op, a[0], &a, locals, m);
                            locals.insert(a[1], val);
                        }
                    }
                }
                i += 1;
            }
        }

        fn function_contains_subgroup_op(&self, function: u32) -> bool {
            let mut i = self.functions[&function] + 1;
            while self.insts[i].0 != 56 {
                if matches!(
                    self.insts[i].0,
                    335 | 337 | 339 | 341 | 343 | 345 | 365 | 366
                ) {
                    return true;
                }
                i += 1;
            }
            false
        }

        fn call_wave(&mut self, function: u32, lane_count: usize) {
            let _ = self.call_wave_args(function, lane_count, &vec![Vec::new(); lane_count]);
        }

        fn call_wave_args(
            &mut self,
            function: u32,
            lane_count: usize,
            lane_args: &[Vec<Val>],
        ) -> Vec<Option<Val>> {
            let start = self.functions[&function];
            let mut lanes: Vec<HashMap<u32, Val>> =
                (0..lane_count).map(|_| HashMap::new()).collect();
            let mut labels = HashMap::new();
            let mut first = None;
            let mut i = start + 1;
            let mut param_index = 0usize;
            while self.insts[i].0 != 56 {
                let (op, a) = &self.insts[i];
                if *op == 55 {
                    for (lane_idx, locals) in lanes.iter_mut().enumerate() {
                        locals.insert(a[1], lane_args[lane_idx][param_index].clone());
                    }
                    param_index += 1;
                } else if *op == 248 {
                    labels.insert(a[0], i);
                    first.get_or_insert(a[0]);
                }
                i += 1;
            }
            let mut block = first.expect("body");
            let mut previous = 0;
            loop {
                let mut i = labels[&block] + 1;
                while self.insts[i].0 == 245 {
                    let a = self.insts[i].1.clone();
                    let pair = a[2..]
                        .chunks(2)
                        .find(|pair| pair[1] == previous)
                        .expect("phi parent");
                    let src_id = pair[0];
                    for (lane_idx, locals) in lanes.iter_mut().enumerate() {
                        let val = self.get_lane(locals, src_id, lane_idx);
                        locals.insert(a[1], val);
                    }
                    i += 1;
                }
                loop {
                    self.steps += 1;
                    assert!(self.steps < 1_000_000, "interpreter step limit");
                    let (op, a) = self.insts[i].clone();
                    match op {
                        249 => {
                            previous = block;
                            block = a[0];
                            break;
                        }
                        250 => {
                            let cond = self.boolean_lane(&lanes[0], a[0], 0);
                            for (lane_idx, locals) in lanes.iter().enumerate().skip(1) {
                                assert_eq!(
                                    self.boolean_lane(locals, a[0], lane_idx),
                                    cond,
                                    "divergent branch in entry function"
                                );
                            }
                            previous = block;
                            block = if cond { a[1] } else { a[2] };
                            break;
                        }
                        251 => {
                            let sel = self.int_lane(&lanes[0], a[0], 0).0 as u32;
                            for (lane_idx, locals) in lanes.iter().enumerate().skip(1) {
                                assert_eq!(
                                    self.int_lane(locals, a[0], lane_idx).0 as u32,
                                    sel,
                                    "divergent branch in entry function"
                                );
                            }
                            let mut target = a[1];
                            for pair in a[2..].chunks(2) {
                                if pair[0] == sel {
                                    target = pair[1];
                                    break;
                                }
                            }
                            previous = block;
                            block = target;
                            break;
                        }
                        253 => return vec![None; lane_count],
                        254 => {
                            return lanes
                                .iter()
                                .enumerate()
                                .map(|(lane_idx, locals)| {
                                    Some(self.get_lane(locals, a[0], lane_idx))
                                })
                                .collect();
                        }
                        5380 => {
                            for demoted in &mut self.demoted {
                                *demoted = true;
                            }
                        }
                        224 | 246 | 247 | 8 | 317 => {}
                        5295 => {
                            let counts = |vm: &Vm<'_>, locals: &HashMap<u32, Val>| {
                                (vm.int(locals, a[0]).0 as u32, vm.int(locals, a[1]).0 as u32)
                            };
                            let first = counts(self, &lanes[0]);
                            for locals in &lanes {
                                assert_eq!(counts(self, locals), first, "non-uniform counts");
                            }
                            assert!(self.mesh_counts.is_none(), "counts set twice");
                            self.mesh_counts = Some(first);
                        }
                        62 => {
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                self.eval_store(&a, locals, lane_idx);
                            }
                        }
                        99 => {
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                self.eval_image_write(&a, locals, lane_idx);
                            }
                        }
                        335 => {
                            let mut any = false;
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                if !(self.exclude_helpers_from_ballot_shuffle
                                    && (self.initial_helpers[lane_idx] || self.demoted[lane_idx]))
                                    && self.boolean_lane(locals, a[3], lane_idx)
                                {
                                    any = true;
                                    break;
                                }
                            }
                            for locals in &mut lanes {
                                locals.insert(a[1], Val::Bool(any));
                            }
                        }
                        339 => {
                            let mut bits = 0u64;
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                if !(self.exclude_helpers_from_ballot_shuffle
                                    && (self.initial_helpers[lane_idx] || self.demoted[lane_idx]))
                                    && self.boolean_lane(locals, a[3], lane_idx)
                                {
                                    bits |= 1u64 << lane_idx;
                                }
                            }
                            let ballot = Val::Comp(vec![
                                Val::Int(bits & 0xFFFF_FFFF, 32),
                                Val::Int(bits >> 32, 32),
                                Val::Int(0, 32),
                                Val::Int(0, 32),
                            ]);
                            for locals in &mut lanes {
                                locals.insert(a[1], ballot.clone());
                            }
                        }
                        341 => {
                            for locals in &mut lanes {
                                let value = self.ballot_bit_extract(locals, &a);
                                locals.insert(a[1], value);
                            }
                        }
                        343 => {
                            for locals in &mut lanes {
                                let value = self.ballot_find_lsb(locals, &a);
                                locals.insert(a[1], value);
                            }
                        }
                        // `OpGroupNonUniformQuadBroadcast` with a constant
                        // index: the lane at that place in the invocation's
                        // own quad (a quad is four consecutive lanes). All 4
                        // quad lanes participate even when helpers are excluded
                        // from Ballot/Shuffle.
                        365 => {
                            let index = self.int_lane(&lanes[0], a[4], 0).0 as usize;
                            let mut read = Vec::with_capacity(lanes.len());
                            for lane in 0..lanes.len() {
                                let source = (lane & !3) | index;
                                read.push(
                                    lanes
                                        .get(source)
                                        .map(|src| self.get_lane(src, a[3], source))
                                        .unwrap_or_else(|| default_val(&self.types, a[0])),
                                );
                            }
                            for (locals, val) in lanes.iter_mut().zip(read) {
                                locals.insert(a[1], val);
                            }
                        }
                        // `OpGroupNonUniformQuadSwap`: the lane mirrored
                        // across the quad axis (`a[4]` is 0 for x, 1 for y).
                        // All 4 quad lanes participate.
                        366 => {
                            let mut swapped = Vec::with_capacity(lanes.len());
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                let axis = self.int_lane(locals, a[4], lane_idx).0 as usize;
                                let source = lane_idx ^ (1 << axis);
                                let val = lanes
                                    .get(source)
                                    .map(|src| self.get_lane(src, a[3], source))
                                    .unwrap_or_else(|| default_val(&self.types, a[0]));
                                swapped.push(val);
                            }
                            for (locals, val) in lanes.iter_mut().zip(swapped) {
                                locals.insert(a[1], val);
                            }
                        }
                        353 | 354 | 356 | 357 | 359 | 360 => {
                            assert_eq!(a[3], 0, "only GroupOperation::Reduce supported");
                            let mut acc = group_reduce_identity(op);
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                if !(self.exclude_helpers_from_ballot_shuffle
                                    && (self.initial_helpers[lane_idx] || self.demoted[lane_idx]))
                                {
                                    let v = self.int_lane(locals, a[4], lane_idx).0 as u32;
                                    acc = eval_group_reduce_op(op, acc, v);
                                }
                            }
                            for (lane_idx, locals) in lanes.iter_mut().enumerate() {
                                let val = if self.exclude_helpers_from_ballot_shuffle
                                    && (self.initial_helpers[lane_idx] || self.demoted[lane_idx])
                                {
                                    poisoned_val(&self.types, a[0], 0xDEAD_BEEF)
                                } else {
                                    Val::Int(u64::from(acc), 32)
                                };
                                locals.insert(a[1], val);
                            }
                        }
                        337 | 345 => {
                            let mut shuffled = Vec::with_capacity(lanes.len());
                            for (lane_idx, locals) in lanes.iter().enumerate() {
                                let src_lane = self.int_lane(locals, a[4], lane_idx).0 as usize;
                                let val = lanes
                                    .get(src_lane)
                                    .filter(|_| {
                                        !(self.exclude_helpers_from_ballot_shuffle
                                            && self.initial_helpers[src_lane])
                                    })
                                    .map(|src| self.get_lane(src, a[3], src_lane))
                                    .unwrap_or_else(|| default_val(&self.types, a[0]));
                                shuffled.push(val);
                            }
                            for (locals, val) in lanes.iter_mut().zip(shuffled) {
                                locals.insert(a[1], val);
                            }
                        }
                        // A call to a helper holding subgroup ops must execute
                        // across all lanes in lockstep.
                        57 if self.function_contains_subgroup_op(a[2]) => {
                            let call_args: Vec<Vec<Val>> = lanes
                                .iter()
                                .enumerate()
                                .map(|(lane_idx, locals)| {
                                    a[3..]
                                        .iter()
                                        .map(|&arg| self.get_lane(locals, arg, lane_idx))
                                        .collect()
                                })
                                .collect();
                            let ret = self.call_wave_args(a[2], lanes.len(), &call_args);
                            for (locals, val) in lanes.iter_mut().zip(ret) {
                                if let Some(val) = val {
                                    locals.insert(a[1], val);
                                }
                            }
                        }
                        // A call to a helper holding an implicit-LOD sample:
                        // capture every lane's coordinate argument first, so
                        // the callee can differentiate over the quad.
                        57 if self.function_contains(a[2], 87)
                            || self.function_contains(a[2], 105) =>
                        {
                            let coords: Vec<[f32; 2]> = lanes
                                .iter()
                                .enumerate()
                                .map(|(lane_idx, locals)| {
                                    let f = |c: &Val| {
                                        let Val::Int(bits, 32) = c else {
                                            panic!("sample coordinate component");
                                        };
                                        f32::from_bits(*bits as u32)
                                    };
                                    match self.get_lane(locals, a[8], lane_idx) {
                                        Val::Comp(comps) => [f(&comps[0]), f(&comps[1])],
                                        val @ Val::Int(_, 32) => [f(&val), 0.0],
                                        _ => panic!("sample helper coordinate argument"),
                                    }
                                })
                                .collect();
                            self.implicit_quad_coords = Some(coords);
                            for (lane_idx, locals) in lanes.iter_mut().enumerate() {
                                let value = self.eval_op(op, a[0], &a, locals, lane_idx);
                                locals.insert(a[1], value);
                            }
                            self.implicit_quad_coords = None;
                        }
                        _ => {
                            let (ty, id) = (a[0], a[1]);
                            for (lane_idx, locals) in lanes.iter_mut().enumerate() {
                                let value = self.eval_op(op, ty, &a, locals, lane_idx);
                                locals.insert(id, value);
                            }
                        }
                    }
                    i += 1;
                }
            }
        }

        fn eval_store(&mut self, a: &[u32], locals: &HashMap<u32, Val>, lane: usize) {
            let suppressed_helper = self.initial_helpers[lane] || self.demoted[lane];
            let value = self.get_lane(locals, a[1], lane);
            match self.get_lane(locals, a[0], lane) {
                Val::Var(var, path) => {
                    if suppressed_helper
                        && (self.output_var_ids.contains(&var)
                            || self.storage_var_ids.contains(&var))
                    {
                        return;
                    }
                    let mut slot = self.vars.get_mut(&var).expect("var");
                    for index in path {
                        let Val::Comp(parts) = slot else { panic!() };
                        slot = &mut parts[index as usize];
                    }
                    *slot = value;
                }
                Val::LocalVar(l, var, path) => {
                    let mut slot = self.lane_vars[l].get_mut(&var).expect("local var");
                    for index in path {
                        let Val::Comp(parts) = slot else { panic!() };
                        slot = &mut parts[index as usize];
                    }
                    *slot = value;
                }
                Val::Phys(address) => {
                    if suppressed_helper {
                        return;
                    }
                    assert_eq!(address % 4, 0, "unaligned physical store");
                    let Val::Int(bits, width) = value else {
                        panic!()
                    };
                    self.memory.insert(address, bits as u32);
                    if width == 64 {
                        self.memory.insert(address + 4, (bits >> 32) as u32);
                    }
                }
                _ => panic!("store target"),
            }
        }

        fn eval_image_write(&mut self, a: &[u32], locals: &HashMap<u32, Val>, lane: usize) {
            if self.initial_helpers[lane] || self.demoted[lane] {
                return;
            }
            let Val::ImageElem(_, slot, _, _, _) = self.get_lane(locals, a[0], lane) else {
                panic!("image_write image");
            };
            let Val::Comp(coords) = self.get_lane(locals, a[1], lane) else {
                panic!("image_write coords");
            };
            let (Val::Int(x, _), Val::Int(y, _)) = (&coords[0], &coords[1]) else {
                panic!("image_write coord int");
            };
            let word = match self.get_lane(locals, a[2], lane) {
                Val::Int(v, _) => v as u32,
                Val::Comp(parts) => match parts[0] {
                    Val::Int(v, _) => v as u32,
                    _ => panic!("image_write texel component"),
                },
                _ => panic!("image_write texel"),
            };
            let imgs = self.images.as_mut().expect("images");
            let (w, _, words) = imgs.storage_2d.get_mut(&slot).expect("storage_2d");
            words[((*y as u32) * *w + (*x as u32)) as usize] = word;
        }

        fn eval_atomic(
            &mut self,
            op: u32,
            a: &[u32],
            locals: &HashMap<u32, Val>,
            lane: usize,
        ) -> Val {
            let suppressed_helper = self.initial_helpers[lane] || self.demoted[lane];
            let target = self.get_lane(locals, a[2], lane);
            let target_suppressed = match &target {
                Val::Phys(_) | Val::ImageTexel(_, _, _) => true,
                Val::Var(var, _) => {
                    self.output_var_ids.contains(var) || self.storage_var_ids.contains(var)
                }
                _ => false,
            };
            if suppressed_helper && target_suppressed {
                return Val::Int(0, 32);
            }
            let read_word = |vm: &Vm<'_>, target: &Val| -> u32 {
                match target {
                    Val::Var(var, path) => {
                        let mut value = &vm.vars[var];
                        for &index in path {
                            let Val::Comp(parts) = value else { panic!() };
                            value = &parts[index as usize];
                        }
                        let Val::Int(bits, 32) = *value else {
                            panic!("atomic expected u32 var")
                        };
                        bits as u32
                    }
                    Val::Phys(address) => {
                        assert_eq!(address % 4, 0, "unaligned physical atomic");
                        root_view_limits::PHYS_READS
                            .with(|reads| reads.borrow_mut().push(*address));
                        vm.memory.get(address).copied().unwrap_or(0)
                    }
                    Val::ImageTexel(slot, x, y) => {
                        let imgs = vm.images.as_ref().expect("images");
                        let (w, _, words) = &imgs.storage_2d[slot];
                        words[(y * w + x) as usize]
                    }
                    other => panic!("atomic target {other:?}"),
                }
            };
            let write_word = |vm: &mut Vm<'_>, target: &Val, word: u32| match target {
                Val::Var(var, path) => {
                    let mut slot = vm.vars.get_mut(var).expect("var");
                    for &index in path {
                        let Val::Comp(parts) = slot else { panic!() };
                        slot = &mut parts[index as usize];
                    }
                    *slot = Val::Int(u64::from(word), 32);
                }
                Val::Phys(address) => {
                    vm.memory.insert(*address, word);
                }
                Val::ImageTexel(slot, x, y) => {
                    let imgs = vm.images.as_mut().expect("images");
                    let (w, _, words) = imgs.storage_2d.get_mut(slot).expect("storage_2d");
                    words[(*y * *w + *x) as usize] = word;
                }
                other => panic!("atomic target {other:?}"),
            };
            if op == 227 {
                if let Val::Phys(address) = target {
                    wait::on_phys_atomic_load(address, self.memory);
                }
                let old = read_word(self, &target);
                return Val::Int(u64::from(old), 32);
            }
            let old = read_word(self, &target);
            let next = match op {
                229 => self.int_lane(locals, a[5], lane).0 as u32,
                230 => {
                    let value = self.int_lane(locals, a[6], lane).0 as u32;
                    let comparator = self.int_lane(locals, a[7], lane).0 as u32;
                    if old == comparator { value } else { old }
                }
                234 => old.wrapping_add(self.int_lane(locals, a[5], lane).0 as u32),
                235 => old.wrapping_sub(self.int_lane(locals, a[5], lane).0 as u32),
                236 => ((old as i32).min(self.int_lane(locals, a[5], lane).0 as i32)) as u32,
                237 => old.min(self.int_lane(locals, a[5], lane).0 as u32),
                238 => ((old as i32).max(self.int_lane(locals, a[5], lane).0 as i32)) as u32,
                239 => old.max(self.int_lane(locals, a[5], lane).0 as u32),
                240 => old & (self.int_lane(locals, a[5], lane).0 as u32),
                241 => old | (self.int_lane(locals, a[5], lane).0 as u32),
                242 => old ^ (self.int_lane(locals, a[5], lane).0 as u32),
                _ => panic!("unsupported atomic opcode {op}"),
            };
            if op != 230 || old == (self.int_lane(locals, a[7], lane).0 as u32) {
                write_word(self, &target, next);
            }
            Val::Int(u64::from(old), 32)
        }

        fn eval_op(
            &mut self,
            op: u32,
            ty: u32,
            a: &[u32],
            locals: &mut HashMap<u32, Val>,
            lane: usize,
        ) -> Val {
            match op {
                1 => {
                    if self.initial_helpers[lane]
                        && matches!(self.types.get(&ty), Some(Type::Int(_)))
                    {
                        poisoned_val(&self.types, ty, 0xDEAD_BEEF)
                    } else {
                        default_val(&self.types, ty)
                    }
                }
                83 => self.get_lane(locals, a[2], lane),
                59 => {
                    let Type::Pointer(pointee) = self.types[&ty] else {
                        panic!()
                    };
                    let init = a
                        .get(3)
                        .map(|&id| self.get_lane(locals, id, lane))
                        .unwrap_or_else(|| default_val(&self.types, pointee));
                    self.lane_vars[lane].insert(a[1], init);
                    Val::LocalVar(lane, a[1], Vec::new())
                }
                61 => match self.get_lane(locals, a[2], lane) {
                    Val::Var(var, path) if self.image_vars.contains_key(&var) => {
                        let (binding, dim, arrayed, format) = self.image_vars[&var];
                        Val::ImageElem(binding, path[0], dim, arrayed, format)
                    }
                    Val::Var(var, _) if Some(var) == self.helper_invocation_var => {
                        let init = self.lane_vars[lane]
                            .get(&var)
                            .or_else(|| self.vars.get(&var))
                            .is_some_and(|v| matches!(v, Val::Bool(true)));
                        Val::Bool(self.demoted[lane] || self.initial_helpers[lane] || init)
                    }
                    Val::Var(var, ref path) if self.lane_vars[lane].contains_key(&var) => {
                        // A per-lane input entry replaces the uniform value.
                        let mut value = self.lane_vars[lane][&var].clone();
                        for &index in path {
                            let Val::Comp(parts) = value else { panic!() };
                            value = parts[index as usize].clone();
                        }
                        value
                    }
                    Val::Var(var, path) if Some(var) == self.local_invocation_var => {
                        if path.is_empty() {
                            Val::Comp(vec![
                                Val::Int(lane as u64, 32),
                                Val::Int(0, 32),
                                Val::Int(0, 32),
                            ])
                        } else if path == [0] {
                            Val::Int(lane as u64, 32)
                        } else {
                            Val::Int(0, 32)
                        }
                    }
                    Val::Var(var, _) if Some(var) == self.subgroup_id_var => {
                        let layout = self.subgroups.expect("a subgroup layout");
                        Val::Int(layout.place(lane, self.lane_count).0 as u64, 32)
                    }
                    Val::Var(var, _) if Some(var) == self.subgroup_lane_var => {
                        match (self.subgroups, self.subgroup_lane_is_hardware) {
                            (Some(layout), true) => {
                                Val::Int(layout.place(lane, self.lane_count).1 as u64, 32)
                            }
                            _ => Val::Int(lane as u64, 32),
                        }
                    }
                    Val::Var(var, path) => {
                        let mut value = &self.vars[&var];
                        for index in path {
                            let Val::Comp(parts) = value else { panic!() };
                            value = &parts[index as usize];
                        }
                        value.clone()
                    }
                    Val::LocalVar(l, var, path) => {
                        let mut value = &self.lane_vars[l][&var];
                        for index in path {
                            let Val::Comp(parts) = value else { panic!() };
                            value = &parts[index as usize];
                        }
                        value.clone()
                    }
                    Val::Phys(address) => {
                        assert_eq!(address % 4, 0, "unaligned physical load");
                        root_view_limits::PHYS_READS.with(|reads| reads.borrow_mut().push(address));
                        if let Type::Vector(elem, count) = self.types[&ty] {
                            let width = self.width(elem);
                            assert_eq!(width, 32, "vector physical load must be 32-bit elements");
                            let parts = (0..count)
                                .map(|i| {
                                    let addr = address + 4 * u64::from(i);
                                    root_view_limits::PHYS_READS.with(|reads| {
                                        if i > 0 {
                                            reads.borrow_mut().push(addr);
                                        }
                                    });
                                    Val::Int(
                                        u64::from(self.memory.get(&addr).copied().unwrap_or(0)),
                                        32,
                                    )
                                })
                                .collect();
                            Val::Comp(parts)
                        } else {
                            let width = self.width(ty);
                            let low = u64::from(self.memory.get(&address).copied().unwrap_or(0));
                            if width == 64 {
                                let high = u64::from(
                                    self.memory.get(&(address + 4)).copied().unwrap_or(0),
                                );
                                Val::Int(low | (high << 32), 64)
                            } else {
                                Val::Int(low, width)
                            }
                        }
                    }
                    _ => panic!("load pointer"),
                },
                65 | 66 => match self.get(locals, a[2]) {
                    Val::Var(var, mut path) => {
                        for &index in &a[3..] {
                            path.push(self.int(locals, index).0 as u32);
                        }
                        Val::Var(var, path)
                    }
                    Val::LocalVar(l, var, mut path) => {
                        for &index in &a[3..] {
                            path.push(self.int(locals, index).0 as u32);
                        }
                        Val::LocalVar(l, var, path)
                    }
                    other => panic!("access chain target {other:?}"),
                },
                57 => {
                    let args = a[3..]
                        .iter()
                        .map(|&arg| self.get_lane(locals, arg, lane))
                        .collect();
                    self.call(a[2], args, lane)
                        .unwrap_or_else(|| Val::Comp(Vec::new()))
                }
                86 => {
                    let (Val::ImageElem(_, image, _, _, _), Val::ImageElem(_, sampler, _, _, _)) =
                        (self.get(locals, a[2]), self.get(locals, a[3]))
                    else {
                        panic!("OpSampledImage operands");
                    };
                    Val::SampledImage(image, sampler)
                }
                87 => {
                    // OpImageSampleImplicitLod: the LOD comes from the quad
                    // derivatives over the sibling lanes' coordinates at
                    // this call site (`call_wave` captured them there), with
                    // the usual point/nearest-mip reading. Bias and MinLod
                    // operands, when present, apply as the spec says.
                    let Val::SampledImage(image, sampler) = self.get(locals, a[2]) else {
                        panic!("OpImageSampleImplicitLod operand");
                    };
                    let quad = self
                        .implicit_quad_coords
                        .clone()
                        .expect("implicit sample outside a captured call site");
                    let f32_of = |locals: &HashMap<u32, Val>, id: u32| -> f32 {
                        let Val::Int(bits, 32) = self.get(locals, id) else {
                            panic!("sample operand");
                        };
                        f32::from_bits(bits as u32)
                    };
                    let mut bias = 0.0f32;
                    let mut min_lod = 0.0f32;
                    if a.len() > 4 {
                        let mask = a[4];
                        assert!(
                            mask & !0x81 == 0,
                            "implicit sample operand mask {mask:#x} unsupported"
                        );
                        let mut at = 5;
                        if mask & 0x1 != 0 {
                            bias = f32_of(locals, a[at]);
                            at += 1;
                        }
                        if mask & 0x80 != 0 {
                            min_lod = f32_of(locals, a[at]);
                        }
                    }
                    let images = self.images.as_mut().expect("images");
                    let levels: &Vec<(u32, u32, Vec<[u32; 4]>)> =
                        images.sampled_2d_mips.get(&image).unwrap_or_else(|| {
                            panic!("OpImageSampleImplicitLod slot {image} has no mip chain")
                        });
                    let own = quad[lane];
                    let (w0, h0) = (levels[0].0 as f32, levels[0].1 as f32);
                    let raw_lod = Self::quad_lod(&quad, lane, w0, h0);
                    let lod = if raw_lod.is_finite() {
                        (raw_lod + bias).max(min_lod)
                    } else {
                        bias.max(min_lod)
                    };
                    let level =
                        ((lod + 0.5).floor() as i64).clamp(0, levels.len() as i64 - 1) as usize;
                    let (w, h, texels) = &levels[level];
                    let x =
                        ((own[0] * *w as f32).floor() as i64).clamp(0, i64::from(*w) - 1) as u32;
                    let y =
                        ((own[1] * *h as f32).floor() as i64).clamp(0, i64::from(*h) - 1) as u32;
                    let texel = texels[(y * *w + x) as usize];
                    images.samples.push((lane, image, sampler, x, y));
                    Val::Comp(texel.iter().map(|&b| Val::Int(u64::from(b), 32)).collect())
                }
                60 => {
                    let Val::Var(var, path) = self.get_lane(locals, a[2], lane) else {
                        panic!("OpImageTexelPointer image");
                    };
                    assert!(self.image_vars.contains_key(&var));
                    let Val::Comp(coords) = self.get_lane(locals, a[3], lane) else {
                        panic!("OpImageTexelPointer coords");
                    };
                    let (Val::Int(x, _), Val::Int(y, _)) = (&coords[0], &coords[1]) else {
                        panic!("OpImageTexelPointer coord int");
                    };
                    Val::ImageTexel(path[0], *x as u32, *y as u32)
                }
                105 => {
                    // OpImageQueryLod: (clamped LOD, raw LOD) from the same
                    // quad derivatives an implicit sample would use.
                    let Val::SampledImage(image, _) = self.get(locals, a[2]) else {
                        panic!("OpImageQueryLod operand");
                    };
                    let quad = self
                        .implicit_quad_coords
                        .clone()
                        .expect("image query lod outside a captured call site");
                    let images = self.images.as_mut().expect("images");
                    let levels = images
                        .sampled_2d_mips
                        .get(&image)
                        .unwrap_or_else(|| panic!("OpImageQueryLod slot {image} has no mip chain"));
                    let (w0, h0, top) = (
                        levels[0].0 as f32,
                        levels[0].1 as f32,
                        (levels.len() - 1) as f32,
                    );
                    let lod = Self::quad_lod(&quad, lane, w0, h0);
                    Val::Comp(vec![
                        Val::Int(u64::from(lod.clamp(0.0, top).to_bits()), 32),
                        Val::Int(u64::from(lod.to_bits()), 32),
                    ])
                }
                88 | 90 => {
                    let Val::SampledImage(image, sampler) = self.get(locals, a[2]) else {
                        panic!("OpImageSample*ExplicitLod operand");
                    };
                    let Val::Comp(coords) = self.get(locals, a[3]) else {
                        panic!("OpImageSample*ExplicitLod coordinate");
                    };
                    let is_dref = op == 90;
                    let dref = is_dref.then(|| {
                        let Val::Int(bits, 32) = self.get(locals, a[4]) else {
                            panic!("dref")
                        };
                        f32::from_bits(bits as u32)
                    });
                    let mask_idx = if is_dref { 5 } else { 4 };
                    let (mut ox, mut oy) = (0i32, 0i32);
                    if let Some(&mask) = a.get(mask_idx) {
                        let mut at = mask_idx + 1;
                        if mask & 0x2 != 0 {
                            at += 1; // Lod
                        }
                        if mask & 0x4 != 0 {
                            at += 2; // Grad
                        }
                        if mask & 0x8 != 0 {
                            let Val::Comp(off) = self.get(locals, a[at]) else {
                                panic!("OpImageSample*ExplicitLod offset");
                            };
                            let (Val::Int(x, _), Val::Int(y, _)) = (&off[0], &off[1]) else {
                                panic!("OpImageSample*ExplicitLod offset type");
                            };
                            ox = (*x as u32) as i32;
                            oy = (*y as u32) as i32;
                        }
                    }
                    let images = self.images.as_mut().expect("images");
                    let (w, h, texels) = &images.sampled_2d[&image];
                    let texel_at = |c: &Val| -> f32 {
                        let Val::Int(bits, 32) = c else {
                            panic!("coordinate")
                        };
                        f32::from_bits(*bits as u32)
                    };
                    let x = ((texel_at(&coords[0]) * *w as f32).floor() as i32 + ox)
                        .clamp(0, *w as i32 - 1) as u32;
                    let y = ((texel_at(&coords[1]) * *h as f32).floor() as i32 + oy)
                        .clamp(0, *h as i32 - 1) as u32;
                    let texel = texels[(y * *w + x) as usize];
                    images.samples.push((lane, image, sampler, x, y));
                    if let Some(dref_val) = dref {
                        let r = f32::from_bits(texel[0]);
                        let out = if dref_val < r { 1.0f32 } else { 0.0f32 };
                        Val::Int(u64::from(out.to_bits()), 32)
                    } else {
                        Val::Comp(texel.iter().map(|&b| Val::Int(u64::from(b), 32)).collect())
                    }
                }
                95 => {
                    let Val::ImageElem(0, image, _, _, _) = self.get(locals, a[2]) else {
                        panic!("OpImageFetch operand");
                    };
                    let (x, y) = match self.get(locals, a[3]) {
                        Val::Int(x, _) => (x as u32, 0),
                        Val::Comp(coords) => {
                            let Val::Int(x, _) = &coords[0] else {
                                panic!("OpImageFetch coordinate type");
                            };
                            let y = match coords.get(1) {
                                Some(Val::Int(y, _)) => *y as u32,
                                None => 0,
                                _ => panic!("OpImageFetch coordinate type"),
                            };
                            (*x as u32, y)
                        }
                        _ => panic!("OpImageFetch coordinate"),
                    };
                    let mip = if a.get(4) == Some(&2) {
                        self.int(locals, a[5]).0 as usize
                    } else {
                        0
                    };
                    let images = self.images.as_mut().expect("images");
                    let texel = if let Some(chain) = images.sampled_2d_mips.get(&image) {
                        let (w, h, texels) = &chain[mip];
                        assert!(x < *w && y < *h, "fetch ({x}, {y}) outside {w}x{h}");
                        texels[(y * *w + x) as usize]
                    } else if let Some((w, h, texels)) = images.sampled_2d.get(&image) {
                        assert_eq!(mip, 0, "OpImageFetch mip {mip} has no mip chain");
                        assert!(x < *w && y < *h, "fetch ({x}, {y}) outside {w}x{h}");
                        texels[(y * *w + x) as usize]
                    } else if image == 0 {
                        [0; 4]
                    } else {
                        panic!("missing sampled image {image} for OpImageFetch");
                    };
                    images.fetches.push((lane, image, x, y));
                    Val::Comp(texel.iter().map(|&b| Val::Int(u64::from(b), 32)).collect())
                }
                96 | 97 => {
                    let Val::SampledImage(image, sampler) = self.get(locals, a[2]) else {
                        panic!("OpImageGather operand");
                    };
                    let Val::Comp(coords) = self.get(locals, a[3]) else {
                        panic!("OpImageGather coordinate");
                    };
                    let (ox, oy) = if a.get(5) == Some(&8) {
                        let Val::Comp(off) = self.get(locals, a[6]) else {
                            panic!("OpImageGather offset");
                        };
                        let (Val::Int(x, _), Val::Int(y, _)) = (&off[0], &off[1]) else {
                            panic!("OpImageGather offset type");
                        };
                        ((*x as u32) as i32, (*y as u32) as i32)
                    } else {
                        (0, 0)
                    };
                    let f32_of = |v: &Val| -> f32 {
                        let Val::Int(bits, 32) = v else {
                            panic!("gather coordinate");
                        };
                        f32::from_bits(*bits as u32)
                    };
                    let (u, v) = (f32_of(&coords[0]), f32_of(&coords[1]));
                    let images = self.images.as_mut().expect("images");
                    let (w, h, texels) = &images.sampled_2d[&image];
                    let i = (u * *w as f32 - 0.5).floor() as i32 + ox;
                    let j = (v * *h as f32 - 0.5).floor() as i32 + oy;
                    let at = |x: i32, y: i32| -> [u32; 4] {
                        let cx = x.clamp(0, *w as i32 - 1) as u32;
                        let cy = y.clamp(0, *h as i32 - 1) as u32;
                        texels[(cy * *w + cx) as usize]
                    };
                    let quad = [at(i, j + 1), at(i + 1, j + 1), at(i + 1, j), at(i, j)];
                    let cx = i.clamp(0, *w as i32 - 1) as u32;
                    let cy = j.clamp(0, *h as i32 - 1) as u32;
                    images.samples.push((lane, image, sampler, cx, cy));
                    let gathered = if op == 96 {
                        let comp = self.int(locals, a[4]).0 as usize;
                        quad.map(|tx| Val::Int(u64::from(tx[comp]), 32))
                    } else {
                        let dref = f32::from_bits(self.int(locals, a[4]).0 as u32);
                        quad.map(|tx| {
                            let r = f32::from_bits(tx[0]);
                            let out = if dref < r { 1.0f32 } else { 0.0f32 };
                            Val::Int(u64::from(out.to_bits()), 32)
                        })
                    };
                    Val::Comp(gathered.to_vec())
                }
                98 => {
                    let Val::ImageElem(binding, image, dim, arrayed, format) =
                        self.get_lane(locals, a[2], lane)
                    else {
                        panic!("OpImageRead operand");
                    };
                    assert_eq!(binding, 2, "OpImageRead must target binding 2");
                    let coords: Vec<u32> = match self.get_lane(locals, a[3], lane) {
                        Val::Int(x, _) => vec![x as u32],
                        Val::Comp(cs) => cs
                            .iter()
                            .map(|v| match v {
                                Val::Int(c, _) => *c as u32,
                                _ => panic!("OpImageRead coordinate type"),
                            })
                            .collect(),
                        _ => panic!("OpImageRead coordinate"),
                    };
                    let images = self.images.as_mut().expect("images");
                    let texel = if let Some((w, h, d, texels)) =
                        images.storage_images.get(&(dim, arrayed, image))
                    {
                        let x = coords[0];
                        let y = coords.get(1).copied().unwrap_or(0);
                        let z = coords.get(2).copied().unwrap_or(0);
                        match (dim, arrayed) {
                            (0, 0) => assert!(x < *w, "storage read 1D ({x}) outside {w}"),
                            (0, 1) => assert!(
                                x < *w && y < *d,
                                "storage read 1DArray ({x}, {y}) outside {w}x{d}"
                            ),
                            (1, 0) => assert!(
                                x < *w && y < *h,
                                "storage read 2D ({x}, {y}) outside {w}x{h}"
                            ),
                            (1, 1) | (2, 0) => assert!(
                                x < *w && y < *h && z < *d,
                                "storage read 3D/2DArray ({x}, {y}, {z}) outside {w}x{h}x{d}"
                            ),
                            other => panic!("OpImageRead dim/arrayed {other:?}"),
                        }
                        let idx = match (dim, arrayed) {
                            (0, 0) => x,
                            (0, 1) => y * *w + x,
                            (1, 0) => y * *w + x,
                            (1, 1) | (2, 0) => (z * *h + y) * *w + x,
                            _ => unreachable!(),
                        } as usize;
                        texels[idx]
                    } else if (dim, arrayed) == (1, 0)
                        && let Some((w, h, words)) = images.storage_2d.get(&image)
                    {
                        let (x, y) = (coords[0], coords[1]);
                        assert!(x < *w && y < *h, "storage read ({x}, {y}) outside {w}x{h}");
                        [words[(y * *w + x) as usize], 0, 0, 1]
                    } else {
                        panic!("missing storage image ({dim}, {arrayed}, {image}) for OpImageRead");
                    };
                    images
                        .storage_reads
                        .push((lane, binding, image, dim, arrayed, format, coords));
                    Val::Comp(texel.iter().map(|&b| Val::Int(u64::from(b), 32)).collect())
                }
                104 => {
                    let Val::ImageElem(binding, image, dim, arrayed, format) =
                        self.get_lane(locals, a[2], lane)
                    else {
                        panic!("OpImageQuerySize operand");
                    };
                    assert_eq!(binding, 2, "OpImageQuerySize must target binding 2");
                    let images = self.images.as_mut().expect("images");
                    let dims: Vec<u32> = if let Some((w, h, d, _)) =
                        images.storage_images.get(&(dim, arrayed, image))
                    {
                        match (dim, arrayed) {
                            (0, 0) => vec![*w],
                            (0, 1) => vec![*w, *d],
                            (1, 0) => vec![*w, *h],
                            (1, 1) | (2, 0) => vec![*w, *h, *d],
                            other => panic!("OpImageQuerySize dim/arrayed {other:?}"),
                        }
                    } else if (dim, arrayed) == (1, 0)
                        && let Some((w, h, _)) = images.storage_2d.get(&image)
                    {
                        vec![*w, *h]
                    } else {
                        panic!(
                            "missing storage image ({dim}, {arrayed}, {image}) for OpImageQuerySize"
                        );
                    };
                    images
                        .storage_queries
                        .push((lane, binding, image, dim, arrayed, format));
                    match self.types[&ty] {
                        Type::Int(_) => Val::Int(u64::from(dims[0]), 32),
                        Type::Vector(_, n) => Val::Comp(
                            dims.into_iter()
                                .take(n as usize)
                                .map(|d| Val::Int(u64::from(d), 32))
                                .collect(),
                        ),
                        _ => panic!("OpImageQuerySize type"),
                    }
                }
                103 => {
                    let Val::ImageElem(0, image, dim, arrayed, _) = self.get(locals, a[2]) else {
                        panic!("OpImageQuerySizeLod operand");
                    };
                    let mip = self.int(locals, a[3]).0 as usize;
                    let images = self.images.as_ref().expect("images");
                    let dims: Vec<u32> = match (dim, arrayed) {
                        (1, 0) => {
                            let (w, h) = if let Some(chain) = images.sampled_2d_mips.get(&image) {
                                (chain[mip].0, chain[mip].1)
                            } else {
                                let (w, h, _) = images.sampled_2d[&image];
                                ((w >> mip).max(1), (h >> mip).max(1))
                            };
                            vec![w, h]
                        }
                        (1, 1) => {
                            let (w, h, layers) = images.sampled_2d_array[&image];
                            vec![(w >> mip).max(1), (h >> mip).max(1), layers]
                        }
                        (2, 0) => {
                            let (w, h, d) = images.sampled_3d[&image];
                            vec![(w >> mip).max(1), (h >> mip).max(1), (d >> mip).max(1)]
                        }
                        (3, 0) => {
                            let (sz, _) = images.sampled_cube[&image];
                            let m = (sz >> mip).max(1);
                            vec![m, m]
                        }
                        (3, 1) => {
                            let (sz, cubes, _) = images.sampled_cube_array[&image];
                            let m = (sz >> mip).max(1);
                            vec![m, m, cubes]
                        }
                        other => panic!("OpImageQuerySizeLod dim/arrayed {other:?}"),
                    };
                    match self.types[&ty] {
                        Type::Int(_) => Val::Int(u64::from(dims[0]), 32),
                        Type::Vector(_, n) => Val::Comp(
                            dims.into_iter()
                                .take(n as usize)
                                .map(|d| Val::Int(u64::from(d), 32))
                                .collect(),
                        ),
                        _ => panic!("OpImageQuerySizeLod type"),
                    }
                }
                106 => {
                    let Val::ImageElem(0, image, dim, arrayed, _) = self.get(locals, a[2]) else {
                        panic!("OpImageQueryLevels operand");
                    };
                    let images = self.images.as_ref().expect("images");
                    let levels = if let Some(&l) = images.mip_levels.get(&image) {
                        l
                    } else if let Some(chain) = images.sampled_2d_mips.get(&image) {
                        chain.len() as u32
                    } else if (dim, arrayed) == (3, 0) {
                        images.sampled_cube.get(&image).map_or(1, |x| x.1)
                    } else if (dim, arrayed) == (3, 1) {
                        images.sampled_cube_array.get(&image).map_or(1, |x| x.2)
                    } else {
                        1
                    };
                    Val::Int(u64::from(levels), 32)
                }
                80 => Val::Comp(
                    a[2..]
                        .iter()
                        .map(|&p| self.get_lane(locals, p, lane))
                        .collect(),
                ),
                81 => {
                    let mut value = self.get_lane(locals, a[2], lane);
                    for &index in &a[3..] {
                        let Val::Comp(parts) = value else { panic!() };
                        value = parts[index as usize].clone();
                    }
                    value
                }
                120 => Val::Phys(self.int_lane(locals, a[2], lane).0),
                124 => match self.types[&ty] {
                    Type::Pointer(_) => Val::Phys(self.int_lane(locals, a[2], lane).0),
                    Type::Vector(_, count) => match self.get_lane(locals, a[2], lane) {
                        Val::Comp(parts) => Val::Comp(parts),
                        Val::Int(bits, 64) if count == 2 => Val::Comp(vec![
                            Val::Int(bits & 0xFFFF_FFFF, 32),
                            Val::Int(bits >> 32, 32),
                        ]),
                        other => panic!("vector bitcast of {other:?}"),
                    },
                    _ => {
                        let width = self.width(ty);
                        match self.get_lane(locals, a[2], lane) {
                            Val::Int(bits, _) => Val::Int(mask(bits, width), width),
                            Val::Phys(address) => Val::Int(mask(address, width), width),
                            Val::Comp(parts) if width == 64 && parts.len() == 2 => {
                                let (Val::Int(lo, 32), Val::Int(hi, 32)) = (&parts[0], &parts[1])
                                else {
                                    panic!("bitcast vec2 of {parts:?}");
                                };
                                Val::Int((lo & 0xFFFF_FFFF) | ((hi & 0xFFFF_FFFF) << 32), 64)
                            }
                            other => panic!("bitcast of {other:?}"),
                        }
                    }
                },
                109 => {
                    let (bits, from) = self.int_lane(locals, a[2], lane);
                    let u = if from == 64 {
                        f64::from_bits(bits) as u32
                    } else {
                        f32::from_bits(bits as u32) as u32
                    };
                    Val::Int(u64::from(u), 32)
                }
                110 => {
                    let (bits, from) = self.int_lane(locals, a[2], lane);
                    let i = if from == 64 {
                        f64::from_bits(bits) as i32
                    } else {
                        f32::from_bits(bits as u32) as i32
                    };
                    Val::Int(u64::from(i as u32), 32)
                }
                111 => {
                    let s = signed(self.int_lane(locals, a[2], lane).0, 32) as i32;
                    let width = self.width(ty);
                    if width == 64 {
                        Val::Int((s as f64).to_bits(), 64)
                    } else {
                        Val::Int(u64::from((s as f32).to_bits()), 32)
                    }
                }
                112 => {
                    let u = self.int_lane(locals, a[2], lane).0;
                    let width = self.width(ty);
                    if width == 64 {
                        Val::Int((u as f64).to_bits(), 64)
                    } else {
                        Val::Int(u64::from((u as f32).to_bits()), 32)
                    }
                }
                115 => {
                    let width = self.width(ty);
                    let (bits, from) = self.int_lane(locals, a[2], lane);
                    match (from, width) {
                        (32, 64) => Val::Int((f32::from_bits(bits as u32) as f64).to_bits(), 64),
                        (64, 32) => {
                            Val::Int(u64::from((f64::from_bits(bits) as f32).to_bits()), 32)
                        }
                        _ => Val::Int(mask(bits, width), width),
                    }
                }
                113 => {
                    let width = self.width(ty);
                    Val::Int(mask(self.int_lane(locals, a[2], lane).0, width), width)
                }
                114 => {
                    let width = self.width(ty);
                    let (bits, from) = self.int_lane(locals, a[2], lane);
                    Val::Int(mask(signed(bits, from) as u64, width), width)
                }
                126 => {
                    let (bits, width) = self.int_lane(locals, a[2], lane);
                    Val::Int(mask(bits.wrapping_neg(), width), width)
                }
                127 => {
                    let (bits, width) = self.int_lane(locals, a[2], lane);
                    if width == 64 {
                        Val::Int(bits ^ (1u64 << 63), 64)
                    } else {
                        Val::Int(u64::from((bits as u32) ^ 0x8000_0000), 32)
                    }
                }
                129 | 131 | 133 | 136 => {
                    if self.width(ty) == 64 {
                        let x = f64::from_bits(self.int_lane(locals, a[2], lane).0);
                        let y = f64::from_bits(self.int_lane(locals, a[3], lane).0);
                        let res = match op {
                            129 => x + y,
                            131 => x - y,
                            133 => x * y,
                            _ => x / y,
                        };
                        Val::Int(res.to_bits(), 64)
                    } else {
                        let x = f32::from_bits(self.int_lane(locals, a[2], lane).0 as u32);
                        let y = f32::from_bits(self.int_lane(locals, a[3], lane).0 as u32);
                        let res = match op {
                            129 => x + y,
                            131 => x - y,
                            133 => x * y,
                            _ => x / y,
                        };
                        Val::Int(u64::from(res.to_bits()), 32)
                    }
                }
                156 => {
                    let (bits, from) = self.int_lane(locals, a[2], lane);
                    if from == 64 {
                        Val::Bool(f64::from_bits(bits).is_nan())
                    } else {
                        Val::Bool(f32::from_bits(bits as u32).is_nan())
                    }
                }
                162 | 163 => {
                    let (a_bits, from) = self.int_lane(locals, a[2], lane);
                    let (b_bits, _) = self.int_lane(locals, a[3], lane);
                    let unord = if from == 64 {
                        f64::from_bits(a_bits).is_nan() || f64::from_bits(b_bits).is_nan()
                    } else {
                        f32::from_bits(a_bits as u32).is_nan()
                            || f32::from_bits(b_bits as u32).is_nan()
                    };
                    Val::Bool(if op == 162 { !unord } else { unord })
                }
                200 => {
                    let (bits, width) = self.int_lane(locals, a[2], lane);
                    Val::Int(mask(!bits, width), width)
                }
                204 => {
                    let (bits, width) = self.int_lane(locals, a[2], lane);
                    let rev = bits.reverse_bits() >> (64 - width);
                    Val::Int(mask(rev, width), width)
                }
                // `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract`.
                201 => {
                    let (base, width) = self.int_lane(locals, a[2], lane);
                    let (insert, _) = self.int_lane(locals, a[3], lane);
                    let (at, _) = self.int_lane(locals, a[4], lane);
                    let (count, _) = self.int_lane(locals, a[5], lane);
                    assert!(at + count <= u64::from(width), "bit field past the word");
                    if count == 0 {
                        Val::Int(base, width)
                    } else {
                        let m = if count >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << count) - 1
                        };
                        let field = m << at;
                        Val::Int(
                            mask((base & !field) | ((insert << at) & field), width),
                            width,
                        )
                    }
                }
                202 => {
                    let (base, width) = self.int_lane(locals, a[2], lane);
                    let (at, _) = self.int_lane(locals, a[3], lane);
                    let (count, _) = self.int_lane(locals, a[4], lane);
                    assert!(at + count <= u64::from(width), "bit field past the word");
                    if count == 0 {
                        Val::Int(0, width)
                    } else {
                        let extracted = if count >= 64 {
                            base >> at
                        } else {
                            (base >> at) & ((1u64 << count) - 1)
                        };
                        let sign_bit = 1u64 << (count - 1);
                        let sext = if extracted & sign_bit != 0 && count < 64 {
                            extracted | !((1u64 << count) - 1)
                        } else {
                            extracted
                        };
                        Val::Int(mask(sext, width), width)
                    }
                }
                203 => {
                    let (base, width) = self.int_lane(locals, a[2], lane);
                    let (at, _) = self.int_lane(locals, a[3], lane);
                    let (count, _) = self.int_lane(locals, a[4], lane);
                    assert!(at + count <= u64::from(width), "bit field past the word");
                    let extracted = if count == 0 {
                        0
                    } else if count >= 64 {
                        base >> at
                    } else {
                        (base >> at) & ((1u64 << count) - 1)
                    };
                    Val::Int(mask(extracted, width), width)
                }
                // `OpSDot`, `OpUDot`, `OpSDotAccSat`, and `OpUDotAccSat` of two packed 4x8 words.
                4450 | 4451 | 4453 | 4454 => {
                    let (x, width) = self.int_lane(locals, a[2], lane);
                    let (y, _) = self.int_lane(locals, a[3], lane);
                    assert_eq!((width, a.last()), (32, Some(&0)), "packed 4x8 only");
                    let unsigned = matches!(op, 4451 | 4454);
                    let sum: u32 = if unsigned {
                        let dot: u32 = (0..4)
                            .map(|k| {
                                u32::from((x >> (8 * k)) as u8) * u32::from((y >> (8 * k)) as u8)
                            })
                            .sum();
                        if op == 4454 {
                            let (old, _) = self.int_lane(locals, a[4], lane);
                            dot.saturating_add(old as u32)
                        } else {
                            dot
                        }
                    } else {
                        let dot: i64 = (0..4)
                            .map(|k| {
                                i64::from((x >> (8 * k)) as u8 as i8)
                                    * i64::from((y >> (8 * k)) as u8 as i8)
                            })
                            .sum();
                        let s = if op == 4453 {
                            let (old, _) = self.int_lane(locals, a[4], lane);
                            (dot as i32).saturating_add(old as u32 as i32)
                        } else {
                            dot as i32
                        };
                        s as u32
                    };
                    Val::Int(u64::from(sum), width)
                }
                205 => {
                    let width = self.width(ty);
                    let (bits, src_w) = self.int_lane(locals, a[2], lane);
                    Val::Int(u64::from(mask(bits, src_w).count_ones()), width)
                }
                128 | 130 | 132 | 134 | 137 | 194 | 195 | 196 | 197 | 198 | 199 => {
                    let ((x, width), (y, _)) = (
                        self.int_lane(locals, a[2], lane),
                        self.int_lane(locals, a[3], lane),
                    );
                    let bits = match op {
                        128 => x.wrapping_add(y),
                        130 => x.wrapping_sub(y),
                        132 => x.wrapping_mul(y),
                        134 => {
                            assert_ne!(y, 0, "OpUDiv by zero");
                            x / y
                        }
                        137 => {
                            assert_ne!(y, 0, "OpUMod by zero");
                            x % y
                        }
                        194 => {
                            assert!(y < u64::from(width), "shift by {y}");
                            x >> y
                        }
                        195 => {
                            assert!(y < u64::from(width), "shift by {y}");
                            (signed(x, width) >> y) as u64
                        }
                        196 => {
                            assert!(y < u64::from(width), "shift by {y}");
                            x << y
                        }
                        197 => x | y,
                        198 => x ^ y,
                        _ => x & y,
                    };
                    Val::Int(mask(bits, width), width)
                }
                170..=179 => {
                    let ((x, width), (y, _)) = (
                        self.int_lane(locals, a[2], lane),
                        self.int_lane(locals, a[3], lane),
                    );
                    let (sx, sy) = (signed(x, width), signed(y, width));
                    Val::Bool(match op {
                        170 => x == y,
                        171 => x != y,
                        172 => x > y,
                        173 => sx > sy,
                        174 => x >= y,
                        175 => sx >= sy,
                        176 => x < y,
                        177 => sx < sy,
                        178 => x <= y,
                        _ => sx <= sy,
                    })
                }
                180..=191 => {
                    let (a_bits, from) = self.int_lane(locals, a[2], lane);
                    let (b_bits, _) = self.int_lane(locals, a[3], lane);
                    if from == 64 {
                        let x = f64::from_bits(a_bits);
                        let y = f64::from_bits(b_bits);
                        let unord = x.is_nan() || y.is_nan();
                        Val::Bool(match op {
                            180 => x == y,
                            181 => x == y || unord,
                            182 => !unord && x != y,
                            183 => x != y,
                            184 => x < y,
                            185 => x < y || unord,
                            186 => x > y,
                            187 => x > y || unord,
                            188 => x <= y,
                            189 => x <= y || unord,
                            190 => x >= y,
                            _ => x >= y || unord,
                        })
                    } else {
                        let x = f32::from_bits(a_bits as u32);
                        let y = f32::from_bits(b_bits as u32);
                        let unord = x.is_nan() || y.is_nan();
                        Val::Bool(match op {
                            180 => x == y,
                            181 => x == y || unord,
                            182 => !unord && x != y,
                            183 => x != y,
                            184 => x < y,
                            185 => x < y || unord,
                            186 => x > y,
                            187 => x > y || unord,
                            188 => x <= y,
                            189 => x <= y || unord,
                            190 => x >= y,
                            _ => x >= y || unord,
                        })
                    }
                }
                164..=167 => {
                    let (x, y) = (
                        self.boolean_lane(locals, a[2], lane),
                        self.boolean_lane(locals, a[3], lane),
                    );
                    Val::Bool(match op {
                        164 => x == y,
                        165 => x != y,
                        166 => x || y,
                        _ => x && y,
                    })
                }
                168 => Val::Bool(!self.boolean_lane(locals, a[2], lane)),
                169 => {
                    if self.boolean_lane(locals, a[2], lane) {
                        self.get_lane(locals, a[3], lane)
                    } else {
                        self.get_lane(locals, a[4], lane)
                    }
                }
                12 => match a[3] {
                    4 => {
                        let (bits, width) = self.int_lane(locals, a[4], lane);
                        if width == 64 {
                            Val::Int(bits & 0x7FFF_FFFF_FFFF_FFFF, 64)
                        } else {
                            Val::Int(u64::from((bits as u32) & 0x7FFF_FFFF), 32)
                        }
                    }
                    5 => {
                        let bits = self.int_lane(locals, a[4], lane).0 as u32;
                        Val::Int(u64::from((bits as i32).wrapping_abs() as u32), 32)
                    }
                    2 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            Val::Int(x.round_ties_even().to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            Val::Int(u64::from(x.round_ties_even().to_bits()), 32)
                        }
                    }
                    3 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            Val::Int(x.trunc().to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            Val::Int(u64::from(x.trunc().to_bits()), 32)
                        }
                    }
                    8 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            Val::Int(x.floor().to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            Val::Int(u64::from(x.floor().to_bits()), 32)
                        }
                    }
                    9 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            Val::Int(x.ceil().to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            Val::Int(u64::from(x.ceil().to_bits()), 32)
                        }
                    }
                    38 | 39 | 41 | 42 => {
                        let x = self.int_lane(locals, a[4], lane).0 as u32;
                        let y = self.int_lane(locals, a[5], lane).0 as u32;
                        let res = match a[3] {
                            38 => x.min(y),
                            39 => (x as i32).min(y as i32) as u32,
                            41 => x.max(y),
                            _ => (x as i32).max(y as i32) as u32,
                        };
                        Val::Int(u64::from(res), 32)
                    }
                    73 => {
                        let x = self.int_lane(locals, a[4], lane).0 as u32;
                        let res = if x == 0 { u32::MAX } else { x.trailing_zeros() };
                        Val::Int(u64::from(res), 32)
                    }
                    74 => {
                        let x = self.int_lane(locals, a[4], lane).0 as u32;
                        let res = if x == 0 || x == u32::MAX {
                            u32::MAX
                        } else {
                            let top = if (x as i32) < 0 { !x } else { x };
                            31 - top.leading_zeros()
                        };
                        Val::Int(u64::from(res), 32)
                    }
                    75 => {
                        let x = self.int_lane(locals, a[4], lane).0 as u32;
                        let res = if x == 0 {
                            u32::MAX
                        } else {
                            31 - x.leading_zeros()
                        };
                        Val::Int(u64::from(res), 32)
                    }
                    10 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            Val::Int((x - x.floor()).to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            Val::Int(u64::from((x - x.floor()).to_bits()), 32)
                        }
                    }
                    13 => {
                        let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                        Val::Int(u64::from(x.sin().to_bits()), 32)
                    }
                    14 => {
                        let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                        Val::Int(u64::from(x.cos().to_bits()), 32)
                    }
                    29 => {
                        let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                        Val::Int(u64::from(x.exp2().to_bits()), 32)
                    }
                    30 => {
                        let x = operand_f32(self.int_lane(locals, a[4], lane).0);
                        Val::Int(u64::from(x.log2().to_bits()), 32)
                    }
                    31 => {
                        if self.width(ty) == 64 {
                            let x = operand_f64(self.int_lane(locals, a[4], lane).0);
                            Val::Int(x.sqrt().to_bits(), 64)
                        } else {
                            let x = operand_f32(self.int_lane(locals, a[4], lane).0);
                            Val::Int(u64::from(x.sqrt().to_bits()), 32)
                        }
                    }
                    32 => {
                        if self.width(ty) == 64 {
                            let x = operand_f64(self.int_lane(locals, a[4], lane).0);
                            Val::Int((1.0f64 / x.sqrt()).to_bits(), 64)
                        } else {
                            let x = operand_f32(self.int_lane(locals, a[4], lane).0);
                            Val::Int(u64::from((1.0f32 / x.sqrt()).to_bits()), 32)
                        }
                    }
                    37 | 79 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            let y = f64::from_bits(self.int_lane(locals, a[5], lane).0);
                            let res = if x.is_nan() {
                                y
                            } else if y.is_nan() {
                                x
                            } else {
                                x.min(y)
                            };
                            Val::Int(res.to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            let y = f32::from_bits(self.int_lane(locals, a[5], lane).0 as u32);
                            let res = if x.is_nan() {
                                y
                            } else if y.is_nan() {
                                x
                            } else {
                                x.min(y)
                            };
                            Val::Int(u64::from(res.to_bits()), 32)
                        }
                    }
                    40 | 80 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            let y = f64::from_bits(self.int_lane(locals, a[5], lane).0);
                            let res = if x.is_nan() {
                                y
                            } else if y.is_nan() {
                                x
                            } else {
                                x.max(y)
                            };
                            Val::Int(res.to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            let y = f32::from_bits(self.int_lane(locals, a[5], lane).0 as u32);
                            let res = if x.is_nan() {
                                y
                            } else if y.is_nan() {
                                x
                            } else {
                                x.max(y)
                            };
                            Val::Int(u64::from(res.to_bits()), 32)
                        }
                    }
                    43 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            let min = f64::from_bits(self.int_lane(locals, a[5], lane).0);
                            let max = f64::from_bits(self.int_lane(locals, a[6], lane).0);
                            Val::Int(x.clamp(min, max).to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            let min = f32::from_bits(self.int_lane(locals, a[5], lane).0 as u32);
                            let max = f32::from_bits(self.int_lane(locals, a[6], lane).0 as u32);
                            Val::Int(u64::from(x.clamp(min, max).to_bits()), 32)
                        }
                    }
                    50 => {
                        if self.width(ty) == 64 {
                            let x = f64::from_bits(self.int_lane(locals, a[4], lane).0);
                            let y = f64::from_bits(self.int_lane(locals, a[5], lane).0);
                            let z = f64::from_bits(self.int_lane(locals, a[6], lane).0);
                            Val::Int(x.mul_add(y, z).to_bits(), 64)
                        } else {
                            let x = f32::from_bits(self.int_lane(locals, a[4], lane).0 as u32);
                            let y = f32::from_bits(self.int_lane(locals, a[5], lane).0 as u32);
                            let z = f32::from_bits(self.int_lane(locals, a[6], lane).0 as u32);
                            Val::Int(u64::from(x.mul_add(y, z).to_bits()), 32)
                        }
                    }
                    62 => {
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
                        let bits = self.int_lane(locals, a[4], lane).0 as u32;
                        Val::Comp(vec![
                            Val::Int(u64::from(f16_bits(bits & 0xFFFF)), 32),
                            Val::Int(u64::from(f16_bits(bits >> 16)), 32),
                        ])
                    }
                    other => panic!("eval_spirv: unsupported GLSL.std.450 op {other}"),
                },
                227 | 229 | 230 | 234..=242 => self.eval_atomic(op, a, locals, lane),
                other => panic!("eval_spirv: unsupported opcode {other}"),
            }
        }
    }

    fn fill_io_input(
        types: &HashMap<u32, Type>,
        ty: u32,
        key: (u32, u32),
        entries: &[(u32, u32, [u32; 4])],
    ) -> Option<Val> {
        let matches: Vec<[u32; 4]> = entries
            .iter()
            .filter(|&&(d, k, _)| (d, k) == key)
            .map(|&(_, _, data)| data)
            .collect();
        let &first = matches.first()?;
        Some(match &types[&ty] {
            Type::Bool => Val::Bool(first[0] != 0),
            Type::Int(32) => Val::Int(u64::from(first[0]), 32),
            Type::Vector(_, count) => Val::Comp(
                (0..*count as usize)
                    .map(|c| Val::Int(u64::from(first[c]), 32))
                    .collect(),
            ),
            Type::Array(elem, count) => {
                if let Type::Vector(_, vcount) = types[elem] {
                    Val::Comp(
                        (0..*count as usize)
                            .map(|v| {
                                let row = matches.get(v).copied().unwrap_or([0; 4]);
                                Val::Comp(
                                    (0..vcount as usize)
                                        .map(|c| Val::Int(u64::from(row[c]), 32))
                                        .collect(),
                                )
                            })
                            .collect(),
                    )
                } else {
                    default_val(types, ty)
                }
            }
            _ => default_val(types, ty),
        })
    }

    assert_eq!(words[0], 0x0723_0203);
    let mut insts = Vec::new();
    let mut index = 5;
    while index < words.len() {
        let count = (words[index] >> 16) as usize;
        assert!(count >= 1);
        insts.push((
            words[index] & 0xFFFF,
            words[index + 1..index + count].to_vec(),
        ));
        index += count;
    }
    let mut types = HashMap::new();
    let mut globals = HashMap::new();
    let mut vars = HashMap::new();
    let mut functions = HashMap::new();
    let mut entry = 0;
    let mut is_mesh = false;
    let mut local_invocation_var = None;
    let mut subgroup_lane_var = None;
    let mut subgroup_id_var = None;
    let mut subgroup_lane_is_hardware = false;
    let mut helper_invocation_var = None;
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut image_vars: HashMap<u32, (u32, u32, u32, u32)> = HashMap::new();
    let mut io_decs: HashMap<u32, (u32, u32)> = HashMap::new();
    // Input variables `(var, decoration key, pointee type)` a per-lane
    // input entry can replace.
    let mut input_vars: Vec<(u32, (u32, u32), u32)> = Vec::new();
    let mut output_vars: Vec<(u32, (u32, u32))> = Vec::new();
    let mut storage_var_ids: HashSet<u32> = HashSet::new();
    let mut undef_poison_ids: HashMap<u32, Val> = HashMap::new();
    let mut i = 0;
    while i < insts.len() {
        let (op, a) = &insts[i];
        match op {
            15 => {
                entry = a[1];
                is_mesh = a[0] == 5365;
            }
            71 if a.len() >= 3 && a[1] == 11 && a[2] == 27 => {
                local_invocation_var = Some(a[0]);
            }
            // `SubgroupLocalInvocationId`, or a mesh module's `LocalInvocationIndex`
            // (one wave: the lane is the thread index).
            71 if a.len() >= 3 && a[1] == 11 && (a[2] == 41 || a[2] == 29) => {
                subgroup_lane_var = Some(a[0]);
                subgroup_lane_is_hardware = a[2] == 41;
            }
            71 if a.len() >= 3 && a[1] == 11 && a[2] == 40 => subgroup_id_var = Some(a[0]),
            71 if a.len() >= 3 && a[1] == 11 && a[2] == 23 => {
                helper_invocation_var = Some(a[0]);
                io_decs.insert(a[0], (a[1], a[2]));
            }
            71 if a.len() >= 3 && (a[1] == 11 || a[1] == 30) => {
                io_decs.insert(a[0], (a[1], a[2]));
            }
            71 if a.len() >= 3 && a[1] == 33 => _ = bindings.insert(a[0], a[2]),
            19 => _ = types.insert(a[0], Type::Void),
            20 => _ = types.insert(a[0], Type::Bool),
            21 | 22 => _ = types.insert(a[0], Type::Int(a[1])),
            23 => _ = types.insert(a[0], Type::Vector(a[1], a[2])),
            28 => {
                let Val::Int(length, _) = globals[&a[2]] else {
                    panic!()
                };
                types.insert(a[0], Type::Array(a[1], length as u32));
            }
            30 => _ = types.insert(a[0], Type::Struct(a[1..].to_vec())),
            32 => _ = types.insert(a[0], Type::Pointer(a[2])),
            25 => _ = types.insert(a[0], Type::Image(a[2], a[4], a[7])),
            29 => _ = types.insert(a[0], Type::RuntimeArray(a[1])),
            24 | 26..=27 | 33 | 39 => _ = types.insert(a[0], Type::Other),
            41 => _ = globals.insert(a[1], Val::Bool(true)),
            42 => _ = globals.insert(a[1], Val::Bool(false)),
            43 => {
                let Type::Int(width) = types[&a[0]] else {
                    panic!()
                };
                let mut bits = u64::from(a[2]);
                if width == 64 {
                    bits |= u64::from(a[3]) << 32;
                }
                globals.insert(a[1], Val::Int(bits, width));
            }
            44 => {
                let parts = a[2..].iter().map(|id| globals[id].clone()).collect();
                globals.insert(a[1], Val::Comp(parts));
            }
            1 => {
                let value = default_val(&types, a[0]);
                globals.insert(a[1], value);
                if matches!(types.get(&a[0]), Some(Type::Int(_))) {
                    undef_poison_ids.insert(a[1], poisoned_val(&types, a[0], 0xDEAD_BEEF));
                }
            }
            46 => {
                let value = default_val(&types, a[0]);
                globals.insert(a[1], value);
            }
            59 => {
                let Type::Pointer(pointee) = types[&a[0]] else {
                    panic!()
                };
                if a[2] == 0 {
                    // UniformConstant: a descriptor array.
                    let (dim, arrayed, format) = match types.get(&pointee) {
                        Some(Type::Array(elem, _) | Type::RuntimeArray(elem)) => {
                            match types.get(elem) {
                                Some(&Type::Image(dim, arrayed, format)) => (dim, arrayed, format),
                                _ => (0, 0, 0),
                            }
                        }
                        _ => (0, 0, 0),
                    };
                    image_vars.insert(a[1], (bindings[&a[1]], dim, arrayed, format));
                }
                if matches!(a[2], 2 | 12) {
                    storage_var_ids.insert(a[1]);
                }
                if a[2] == 1
                    && let Some(key) = io_decs.get(&a[1]).copied()
                {
                    input_vars.push((a[1], key, pointee));
                }
                let value = if a[2] == 9 {
                    let mut next = 0;
                    fill_push(&types, pointee, push, &mut next)
                } else if a[2] == 1
                    && let Some(key) = io_decs.get(&a[1])
                    && let Some(val) = fill_io_input(&types, pointee, *key, io_inputs)
                {
                    val
                } else if let Some(&init) = a.get(3) {
                    globals[&init].clone()
                } else {
                    if a[2] == 3 {
                        // An undecorated output is a mesh module's `Position`
                        // block array: `BuiltIn Position` sits on its member.
                        let key = io_decs.get(&a[1]).copied().unwrap_or((11, 0));
                        output_vars.push((a[1], key));
                    }
                    match (a[2], poison) {
                        (3, Some(word)) => poisoned_val(&types, pointee, word),
                        _ => default_val(&types, pointee),
                    }
                };
                vars.insert(a[1], value);
                globals.insert(a[1], Val::Var(a[1], Vec::new()));
            }
            54 => {
                functions.insert(a[1], i);
                while insts[i].0 != 56 {
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let mut initial_helpers: Vec<bool> = (0..lane_count)
        .map(|lane| lane < 64 && ((sim.helper_mask >> lane) & 1 != 0))
        .collect();
    if io_inputs
        .iter()
        .any(|&(dec, key, data)| dec == 11 && key == 23 && data[0] != 0)
    {
        initial_helpers.fill(true);
    }
    if let Some(lane_inputs) = &lane_inputs {
        for (lane, entries) in lane_inputs.iter().enumerate() {
            if entries
                .iter()
                .any(|&(dec, key, data)| dec == 11 && key == 23 && data[0] != 0)
            {
                initial_helpers[lane] = true;
            }
        }
    }
    let mut vm = Vm {
        insts,
        types,
        globals,
        vars,
        lane_vars: (0..lane_count).map(|_| HashMap::new()).collect(),
        local_invocation_var,
        subgroup_lane_var,
        subgroup_id_var,
        subgroup_lane_is_hardware,
        helper_invocation_var,
        subgroups,
        lane_count,
        functions,
        memory,
        steps: 0,
        image_vars,
        images,
        implicit_quad_coords: None,
        mesh_counts: None,
        demoted: vec![false; lane_count],
        initial_helpers,
        exclude_helpers_from_ballot_shuffle: sim.exclude_helpers_from_ballot_shuffle,
        undef_poison_ids,
        output_var_ids: output_vars.iter().map(|(var, _)| *var).collect(),
        storage_var_ids,
    };
    if let Some(lane_inputs) = &lane_inputs {
        for (lane, entries) in lane_inputs.iter().enumerate() {
            for &(var, key, pointee) in &input_vars {
                let Some(value) = fill_io_input(&vm.types, pointee, key, entries) else {
                    continue;
                };
                vm.lane_vars[lane].insert(var, value);
            }
        }
    }
    if is_mesh {
        vm.call_group(entry, lane_count);
    } else {
        assert!(lane_count <= 64, "invalid lane_count");
        vm.call_wave(entry, lane_count);
    }
    fn flatten(value: &Val, out: &mut Vec<u32>) {
        match value {
            Val::Bool(b) => out.push(u32::from(*b)),
            Val::Int(bits, _) => out.push(*bits as u32),
            Val::Comp(parts) => parts.iter().for_each(|p| flatten(p, out)),
            other => panic!("unexpected output element {other:?}"),
        }
    }
    let mut outputs = HashMap::new();
    for (var, key) in output_vars {
        let mut words = Vec::new();
        flatten(&vm.vars[&var], &mut words);
        outputs.insert(key, words);
    }
    // A demoted single invocation (the fragment stage runs one per pixel
    // in these tests) writes no output, per SPV_EXT_demote_to_helper_invocation.
    if lane_count == 1 && vm.demoted.first() == Some(&true) {
        outputs.clear();
    }
    // A mesh module's counts, under a key no decoration uses.
    if let Some((vertices, primitives)) = vm.mesh_counts {
        outputs.insert(MESH_COUNTS_KEY, vec![vertices, primitives]);
    }
    outputs
}
