//! Dominator-tree common subexpression elimination, undecorated `OpCopyObject`
//! elision, round-trip `OpBitcast` cancellation, and dominance-safe hoisting of
//! repeated `OpBitcast(phi)` and `OpBitReverse(const)` instructions.
//!
//! This pass runs per function after emission and before dead-phi pruning:
//! - Builds each function's CFG and its dominator tree over reachable blocks.
//! - Elides undecorated same-type `OpCopyObject` instructions (rewriting uses
//!   to the source operand while leaving decorated/named ids intact).
//! - Hoists repeated undecorated `OpBitcast(phi)` to right after the defining
//!   block's `OpPhi`s (only when the defining block dominates every site), and
//!   hoists repeated undecorated `OpBitReverse(const)` to the entry block right
//!   after any `OpVariable`s.
//! - Walks the dominator tree in preorder with scoped value-numbering and
//!   bitcast-origin tables to eliminate duplicate pure, undecorated integer/
//!   bitwise/shift/convert/compare/logical/select/composite/pointer-arithmetic
//!   instructions and pure integer `GLSL.std.450` extended instructions whose
//!   defining ancestor dominates the duplicate.
//! - Cancels round-trip `OpBitcast` chains (`bitcast<T>(bitcast<U>(x: T)) -> x`)
//!   and identity-type bitcasts when undecorated.
//!
//! Purity and exactness constraints:
//! - Never eliminates, hoists, or caches any decorated or named result id
//!   (preserving `NoContraction`, `NonUniform`, and all `OpName`/`OpDecorate*`
//!   targets).
//! - Never touches floating-point arithmetic, memory loads/stores/atomics,
//!   barriers, subgroup/wave operations, `OpFunctionCall`, or `OpPhi`.

use std::collections::HashMap;

use super::dominators::Dominators;

const HEADER: usize = 5;

const OP_UNDEF: u32 = 1;
const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_CONSTANT_NULL: u32 = 46;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_SPEC_CONSTANT_FALSE: u32 = 49;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const OP_SPEC_CONSTANT_OP: u32 = 52;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_COPY_MEMORY_SIZED: u32 = 64;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_COPY_OBJECT: u32 = 83;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 90;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_GATHER: u32 = 96;
const OP_IMAGE_DREF_GATHER: u32 = 97;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE_WRITE: u32 = 99;
const OP_U_CONVERT: u32 = 113;
const OP_S_CONVERT: u32 = 114;
const OP_CONVERT_PTR_TO_U: u32 = 117;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_S_NEGATE: u32 = 126;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_I_MUL: u32 = 132;
const OP_U_DIV: u32 = 134;
const OP_S_DIV: u32 = 135;
const OP_U_MOD: u32 = 137;
const OP_S_REM: u32 = 138;
const OP_S_MOD: u32 = 139;
const OP_LOGICAL_EQUAL: u32 = 164;
const OP_LOGICAL_NOT_EQUAL: u32 = 165;
const OP_LOGICAL_OR: u32 = 166;
const OP_LOGICAL_AND: u32 = 167;
const OP_LOGICAL_NOT: u32 = 168;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_U_GREATER_THAN: u32 = 172;
const OP_S_GREATER_THAN: u32 = 173;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_S_GREATER_THAN_EQUAL: u32 = 175;
const OP_U_LESS_THAN: u32 = 176;
const OP_S_LESS_THAN: u32 = 177;
const OP_U_LESS_THAN_EQUAL: u32 = 178;
const OP_S_LESS_THAN_EQUAL: u32 = 179;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_NOT: u32 = 200;
const OP_BIT_FIELD_INSERT: u32 = 201;
const OP_BIT_FIELD_S_EXTRACT: u32 = 202;
const OP_BIT_FIELD_U_EXTRACT: u32 = 203;
const OP_BIT_REVERSE: u32 = 204;
const OP_BIT_COUNT: u32 = 205;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_ATOMIC_STORE: u32 = 228;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_KILL: u32 = 252;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const OP_UNREACHABLE: u32 = 255;
const OP_NO_LINE: u32 = 317;
const OP_DECORATE_ID: u32 = 332;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u32 = 342;
const OP_SDOT: u32 = 4450;
const OP_UDOT: u32 = 4451;
const OP_SDOT_ACC_SAT: u32 = 4453;
const OP_UDOT_ACC_SAT: u32 = 4454;
const OP_EMIT_MESH_TASKS_EXT: u32 = 5294;
const OP_SET_MESH_OUTPUTS_EXT: u32 = 5295;
const OP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5380;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;

const GLSL_S_ABS: u32 = 5;
const GLSL_U_MIN: u32 = 38;
const GLSL_S_MIN: u32 = 39;
const GLSL_U_MAX: u32 = 41;
const GLSL_S_MAX: u32 = 42;
const GLSL_S_CLAMP: u32 = 44;
const GLSL_U_CLAMP: u32 = 45;
const GLSL_FIND_I_LSB: u32 = 73;
const GLSL_FIND_S_MSB: u32 = 74;
const GLSL_FIND_U_MSB: u32 = 75;

/// True for pure, non-trapping integer `GLSL.std.450` extended instructions
/// with the expected SPIR-V word length.
pub(super) fn is_pure_glsl_int_op(ext_op: u32, inst_len: usize) -> bool {
    match ext_op {
        GLSL_S_ABS | GLSL_FIND_I_LSB | GLSL_FIND_S_MSB | GLSL_FIND_U_MSB => inst_len == 6,
        GLSL_U_MIN | GLSL_S_MIN | GLSL_U_MAX | GLSL_S_MAX => inst_len == 7,
        GLSL_S_CLAMP | GLSL_U_CLAMP => inst_len == 8,
        _ => false,
    }
}

#[cfg(test)]
thread_local! {
    /// Lets a test emit a module as it was before dominator-tree CSE runs.
    pub(super) static DISABLE_CSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey {
    opcode: u32,
    result_type: u32,
    operands: Vec<u32>,
}

struct Block<'a> {
    insts: Vec<(usize, &'a [u32])>,
    succs: Vec<usize>,
}

enum WalkFrame {
    Enter(usize),
    Exit {
        expr_trail_len: usize,
        bc_trail_len: usize,
    },
}

pub(super) fn decode_spirv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(end) = bytes.iter().position(|&b| b == 0) {
        bytes.truncate(end);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn parse_instructions(words: &[u32]) -> Option<Vec<&[u32]>> {
    if words.len() < HEADER {
        return None;
    }
    let mut insts = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return None;
        }
        insts.push(&words[at..at + len]);
        at += len;
    }
    Some(insts)
}

fn has_body_result(opcode: u32) -> bool {
    !matches!(
        opcode,
        0 | 8
            | OP_FUNCTION
            | OP_FUNCTION_END
            | OP_STORE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
            | OP_IMAGE_WRITE
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_ATOMIC_STORE
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_LABEL
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_NO_LINE
            | OP_EMIT_MESH_TASKS_EXT
            | OP_SET_MESH_OUTPUTS_EXT
            | OP_DEMOTE_TO_HELPER_INVOCATION
    )
}

fn resolve(replace: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = replace.get(&id) {
        id = next;
    }
    id
}

fn rewrite_range(inst: &mut [u32], start: usize, end: usize, replace: &HashMap<u32, u32>) {
    let limit = end.min(inst.len());
    for word in &mut inst[start.min(limit)..limit] {
        *word = resolve(replace, *word);
    }
}

/// Rewrite only value `<id>` operand slots of a body instruction, leaving
/// result types, result ids, labels, and literal operands untouched.
fn rewrite_operands(inst: &mut [u32], replace: &HashMap<u32, u32>, include_phi: bool) {
    if replace.is_empty() || inst.len() <= 1 {
        return;
    }
    let op = inst[0] & 0xFFFF;
    match op {
        0
        | 8
        | OP_UNDEF
        | OP_FUNCTION
        | OP_FUNCTION_PARAMETER
        | OP_FUNCTION_END
        | OP_LOOP_MERGE
        | OP_SELECTION_MERGE
        | OP_LABEL
        | OP_BRANCH
        | OP_KILL
        | OP_RETURN
        | OP_UNREACHABLE
        | OP_NO_LINE
        | OP_DEMOTE_TO_HELPER_INVOCATION => {}
        OP_PHI => {
            if include_phi {
                let mut i = 3;
                while i < inst.len() {
                    inst[i] = resolve(replace, inst[i]);
                    i += 2;
                }
            }
        }
        OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN_VALUE => {
            rewrite_range(inst, 1, 2, replace);
        }
        OP_STORE => {
            rewrite_range(inst, 1, 3, replace);
        }
        OP_IMAGE_WRITE => {
            rewrite_range(inst, 1, 4, replace);
            if inst.len() > 5 {
                rewrite_range(inst, 5, inst.len(), replace);
            }
        }
        OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER
        | OP_ATOMIC_STORE
        | OP_EMIT_MESH_TASKS_EXT
        | OP_SET_MESH_OUTPUTS_EXT => {
            rewrite_range(inst, 1, inst.len(), replace);
        }
        OP_COPY_MEMORY => {
            rewrite_range(inst, 1, 3, replace);
        }
        OP_COPY_MEMORY_SIZED => {
            rewrite_range(inst, 1, 4, replace);
        }
        OP_EXT_INST => {
            // [op, ty, res, ext_set, literal_ext_op, args...]
            rewrite_range(inst, 5, inst.len(), replace);
        }
        OP_FUNCTION_CALL => {
            // [op, ret_ty, res, fn_id, args...]
            rewrite_range(inst, 4, inst.len(), replace);
        }
        OP_VARIABLE => {
            // [op, ty, res, literal_storage_class, optional_init]
            rewrite_range(inst, 4, inst.len(), replace);
        }
        OP_LOAD | OP_COMPOSITE_EXTRACT => {
            // [op, ty, res, ptr_or_composite, literals...]
            rewrite_range(inst, 3, 4, replace);
        }
        OP_VECTOR_SHUFFLE | OP_COMPOSITE_INSERT => {
            // [op, ty, res, id0, id1, literals...]
            rewrite_range(inst, 3, 5, replace);
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ => {
            // [op, ty, res, img, coord, (optional literal mask, id operands...)]
            rewrite_range(inst, 3, 5, replace);
            if inst.len() > 6 {
                rewrite_range(inst, 6, inst.len(), replace);
            }
        }
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER => {
            // [op, ty, res, img, coord, dref_or_comp, (optional literal mask, id operands...)]
            rewrite_range(inst, 3, 6, replace);
            if inst.len() > 7 {
                rewrite_range(inst, 7, inst.len(), replace);
            }
        }
        // GroupNonUniform reductions carry a literal GroupOperation at word 4.
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT | 349..=364 => {
            rewrite_range(inst, 3, 4, replace);
            if inst.len() > 5 {
                rewrite_range(inst, 5, inst.len(), replace);
            }
        }
        // Packed integer dot products carry an optional literal PackedVectorFormat.
        OP_SDOT | OP_UDOT => {
            rewrite_range(inst, 3, 5, replace);
        }
        OP_SDOT_ACC_SAT | OP_UDOT_ACC_SAT => {
            rewrite_range(inst, 3, 6, replace);
        }
        _ => {
            // Standard result-producing instructions: [op, ty, res, id_operands...]
            rewrite_range(inst, 3, inst.len(), replace);
        }
    }
}

fn cse_key(inst: &[u32], glsl_ext_ids: &[u32]) -> Option<ExprKey> {
    if inst.len() < 4 {
        return None;
    }
    let op = inst[0] & 0xFFFF;
    let ty = inst[1];
    match op {
        // Commutative binary pure ops.
        OP_I_ADD | OP_I_MUL | OP_LOGICAL_EQUAL | OP_LOGICAL_NOT_EQUAL | OP_LOGICAL_OR
        | OP_LOGICAL_AND | OP_I_EQUAL | OP_I_NOT_EQUAL | OP_BITWISE_OR | OP_BITWISE_XOR
        | OP_BITWISE_AND
            if inst.len() == 5 =>
        {
            let (a, b) = (inst[3], inst[4]);
            let ops = if a <= b { vec![a, b] } else { vec![b, a] };
            Some(ExprKey {
                opcode: op,
                result_type: ty,
                operands: ops,
            })
        }
        // Pure non-commutative integer, bitwise, shift, convert, compare,
        // select, composite, and pointer-arithmetic ops.
        OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_VECTOR_SHUFFLE
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_INSERT
        | OP_U_CONVERT
        | OP_S_CONVERT
        | OP_CONVERT_PTR_TO_U
        | OP_CONVERT_U_TO_PTR
        | OP_BITCAST
        | OP_S_NEGATE
        | OP_I_SUB
        | OP_U_DIV
        | OP_S_DIV
        | OP_U_MOD
        | OP_S_REM
        | OP_S_MOD
        | OP_LOGICAL_NOT
        | OP_SELECT
        | OP_U_GREATER_THAN
        | OP_S_GREATER_THAN
        | OP_U_GREATER_THAN_EQUAL
        | OP_S_GREATER_THAN_EQUAL
        | OP_U_LESS_THAN
        | OP_S_LESS_THAN
        | OP_U_LESS_THAN_EQUAL
        | OP_S_LESS_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_SHIFT_LEFT_LOGICAL
        | OP_NOT
        | OP_BIT_FIELD_INSERT
        | OP_BIT_FIELD_S_EXTRACT
        | OP_BIT_FIELD_U_EXTRACT
        | OP_BIT_REVERSE
        | OP_BIT_COUNT => Some(ExprKey {
            opcode: op,
            result_type: ty,
            operands: inst[3..].to_vec(),
        }),
        // Pure integer GLSL.std.450 extended instructions.
        OP_EXT_INST if inst.len() >= 6 && glsl_ext_ids.contains(&inst[3]) => {
            let ext_op = inst[4];
            match ext_op {
                GLSL_U_MIN | GLSL_S_MIN | GLSL_U_MAX | GLSL_S_MAX if inst.len() == 7 => {
                    let (a, b) = (inst[5], inst[6]);
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    Some(ExprKey {
                        opcode: op,
                        result_type: ty,
                        operands: vec![inst[3], ext_op, lo, hi],
                    })
                }
                GLSL_S_ABS | GLSL_S_CLAMP | GLSL_U_CLAMP | GLSL_FIND_I_LSB | GLSL_FIND_S_MSB
                | GLSL_FIND_U_MSB => Some(ExprKey {
                    opcode: op,
                    result_type: ty,
                    operands: inst[3..].to_vec(),
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Run dominator-tree CSE, undecorated `OpCopyObject` elision, round-trip
/// `OpBitcast` cancellation, and dominance-safe hoisting across every function
/// in `words`.
pub(super) fn eliminate_common_subexprs(words: Vec<u32>) -> Vec<u32> {
    #[cfg(test)]
    if DISABLE_CSE.get() {
        return words;
    }
    let bound = words.get(3).copied().unwrap_or(0) as usize;
    if bound == 0 {
        return words;
    }
    let Some(insts) = parse_instructions(&words) else {
        return words;
    };

    let mut decorated = vec![false; bound];
    let mut glsl_ext_ids: Vec<u32> = Vec::new();
    let mut int_widths: HashMap<u32, u32> = HashMap::new();
    let mut global_types = vec![0u32; bound];
    let mut is_const = vec![false; bound];

    for &inst in &insts {
        let op = inst[0] & 0xFFFF;
        match op {
            OP_NAME
            | OP_MEMBER_NAME
            | OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING => {
                if let Some(&target) = inst.get(1)
                    && let Some(slot) = decorated.get_mut(target as usize)
                {
                    *slot = true;
                }
            }
            OP_EXT_INST_IMPORT if inst.len() >= 3 => {
                if decode_spirv_string(&inst[2..]) == "GLSL.std.450" {
                    glsl_ext_ids.push(inst[1]);
                }
            }
            OP_TYPE_INT if inst.len() >= 4 => {
                int_widths.insert(inst[1], inst[2]);
            }
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
                if inst.len() >= 3 =>
            {
                if let Some(slot) = global_types.get_mut(inst[2] as usize) {
                    *slot = inst[1];
                }
                if let Some(flag) = is_const.get_mut(inst[2] as usize) {
                    *flag = true;
                }
            }
            OP_UNDEF
            | OP_SPEC_CONSTANT_TRUE
            | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT
            | OP_SPEC_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT_OP
            | OP_VARIABLE
                if inst.len() >= 3 =>
            {
                if let Some(slot) = global_types.get_mut(inst[2] as usize) {
                    *slot = inst[1];
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..HEADER]);
    let mut any_eliminated = false;

    let mut idx = 0;
    while idx < insts.len() {
        let op = insts[idx][0] & 0xFFFF;
        if op != OP_FUNCTION {
            out.extend_from_slice(insts[idx]);
            idx += 1;
            continue;
        }
        let fn_start = idx;
        idx += 1;
        while idx < insts.len() && (insts[idx][0] & 0xFFFF) != OP_FUNCTION_END {
            idx += 1;
        }
        if idx >= insts.len() {
            for &inst in &insts[fn_start..] {
                out.extend_from_slice(inst);
            }
            break;
        }
        let fn_end = idx;
        idx += 1;

        let fn_slice = &insts[fn_start..=fn_end];
        if optimize_function(
            fn_slice,
            &decorated,
            &glsl_ext_ids,
            &int_widths,
            &global_types,
            &is_const,
            &mut out,
        ) {
            any_eliminated = true;
        }
    }

    if !any_eliminated {
        return words;
    }
    out
}

fn optimize_function(
    fn_insts: &[&[u32]],
    decorated: &[bool],
    glsl_ext_ids: &[u32],
    int_widths: &HashMap<u32, u32>,
    global_types: &[u32],
    is_const: &[bool],
    out: &mut Vec<u32>,
) -> bool {
    let first_label = fn_insts
        .iter()
        .position(|inst| (inst[0] & 0xFFFF) == OP_LABEL);
    let Some(first_label) = first_label else {
        for &inst in fn_insts {
            out.extend_from_slice(inst);
        }
        return false;
    };

    let mut value_type = global_types.to_vec();
    for &inst in &fn_insts[..first_label] {
        if (inst[0] & 0xFFFF) == OP_FUNCTION_PARAMETER
            && inst.len() >= 3
            && let Some(slot) = value_type.get_mut(inst[2] as usize)
        {
            *slot = inst[1];
        }
    }

    // Partition instructions between first `OpLabel` and `OpFunctionEnd` into basic blocks.
    let body_end = fn_insts.len() - 1;
    let mut blocks: Vec<Block<'_>> = Vec::new();
    let mut label_to_block: HashMap<u32, usize> = HashMap::new();
    let mut phi_def_block: HashMap<u32, usize> = HashMap::new();
    for (local_i, &inst) in fn_insts[first_label..body_end].iter().enumerate() {
        let abs_i = first_label + local_i;
        let op = inst[0] & 0xFFFF;
        if op == OP_LABEL {
            if inst.len() < 2 {
                for &raw in fn_insts {
                    out.extend_from_slice(raw);
                }
                return false;
            }
            let bi = blocks.len();
            label_to_block.insert(inst[1], bi);
            blocks.push(Block {
                insts: vec![(abs_i, inst)],
                succs: Vec::new(),
            });
        } else {
            if blocks.is_empty() {
                for &raw in fn_insts {
                    out.extend_from_slice(raw);
                }
                return false;
            }
            let bi = blocks.len() - 1;
            let cur = &mut blocks[bi];
            if has_body_result(op)
                && inst.len() >= 3
                && let Some(slot) = value_type.get_mut(inst[2] as usize)
            {
                *slot = inst[1];
                if op == OP_PHI {
                    phi_def_block.insert(inst[2], bi);
                }
            }
            cur.insts.push((abs_i, inst));
        }
    }

    if blocks.is_empty() {
        for &raw in fn_insts {
            out.extend_from_slice(raw);
        }
        return false;
    }

    // Populate CFG successor lists from each block's terminator.
    for blk in &mut blocks {
        let Some(&(_, term)) = blk.insts.last() else {
            for &raw in fn_insts {
                out.extend_from_slice(raw);
            }
            return false;
        };
        let mut add_succ = |label: u32| -> bool {
            let Some(&target) = label_to_block.get(&label) else {
                return false;
            };
            if !blk.succs.contains(&target) {
                blk.succs.push(target);
            }
            true
        };
        match term[0] & 0xFFFF {
            OP_BRANCH if term.len() >= 2 => {
                if !add_succ(term[1]) {
                    for &raw in fn_insts {
                        out.extend_from_slice(raw);
                    }
                    return false;
                }
            }
            OP_BRANCH_CONDITIONAL if term.len() >= 4 => {
                if !add_succ(term[2]) || !add_succ(term[3]) {
                    for &raw in fn_insts {
                        out.extend_from_slice(raw);
                    }
                    return false;
                }
            }
            OP_SWITCH if term.len() >= 3 => {
                if !add_succ(term[2]) {
                    for &raw in fn_insts {
                        out.extend_from_slice(raw);
                    }
                    return false;
                }
                let sel_ty = value_type.get(term[1] as usize).copied().unwrap_or(0);
                let lit_words = int_widths
                    .get(&sel_ty)
                    .map(|&bits| (bits as usize).div_ceil(32).max(1))
                    .unwrap_or(1);
                let stride = lit_words + 1;
                let mut p = 3;
                while p + lit_words < term.len() {
                    if !add_succ(term[p + lit_words]) {
                        for &raw in fn_insts {
                            out.extend_from_slice(raw);
                        }
                        return false;
                    }
                    p += stride;
                }
            }
            OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE | OP_KILL => {}
            _ => {
                for &raw in fn_insts {
                    out.extend_from_slice(raw);
                }
                return false;
            }
        }
    }

    let successors: Vec<Vec<usize>> = blocks.iter().map(|b| b.succs.clone()).collect();
    let dominators = Dominators::new_uncounted(&successors);

    let mut deleted = vec![false; fn_insts.len()];
    let mut replace: HashMap<u32, u32> = HashMap::new();
    let mut hoisted_after_phis: Vec<Vec<Vec<u32>>> = vec![Vec::new(); blocks.len()];

    let is_decorated = |id: u32| -> bool { decorated.get(id as usize).copied().unwrap_or(false) };
    let val_is_const = |id: u32| -> bool { is_const.get(id as usize).copied().unwrap_or(false) };

    // Step 1: Elide undecorated same-type `OpCopyObject` in dominator-tree
    // preorder (so `src` is always resolved before uses).
    let mut copy_walk = vec![0usize];
    while let Some(bi) = copy_walk.pop() {
        for &(abs_i, raw) in &blocks[bi].insts {
            if (raw[0] & 0xFFFF) == OP_COPY_OBJECT && raw.len() == 4 {
                let ty = raw[1];
                let res = raw[2];
                let src = resolve(&replace, raw[3]);
                let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                if !is_decorated(res) && ty != 0 && src_ty == ty && src != res {
                    deleted[abs_i] = true;
                    replace.insert(res, src);
                }
            }
        }
        for &child in dominators.children(bi).iter().rev() {
            copy_walk.push(child);
        }
    }

    // Step 2: Count repeated undecorated `OpBitcast(phi)` and
    // `OpBitReverse(const)` across reachable blocks, then hoist them to their
    // strictly dominating anchor blocks (`phi_def_block` or block 0).
    let mut phi_bc_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let mut const_brev_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let mut reachable_blocks = Vec::new();
    let mut reach_walk = vec![0usize];
    while let Some(bi) = reach_walk.pop() {
        reachable_blocks.push(bi);
        for &(_, raw) in &blocks[bi].insts {
            let op = raw[0] & 0xFFFF;
            if op == OP_BITCAST && raw.len() == 4 {
                let ty = raw[1];
                let res = raw[2];
                let src = resolve(&replace, raw[3]);
                let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                if !is_decorated(res)
                    && ty != 0
                    && src_ty != 0
                    && src_ty != ty
                    && let Some(&def_b) = phi_def_block.get(&src)
                    && dominators.dominates(def_b, bi)
                {
                    *phi_bc_counts.entry((ty, src)).or_insert(0) += 1;
                }
            } else if op == OP_BIT_REVERSE && raw.len() == 4 {
                let ty = raw[1];
                let res = raw[2];
                let src = resolve(&replace, raw[3]);
                let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                if !is_decorated(res) && ty != 0 && src_ty == ty && val_is_const(src) {
                    *const_brev_counts.entry((ty, src)).or_insert(0) += 1;
                }
            }
        }
        for &child in dominators.children(bi).iter().rev() {
            reach_walk.push(child);
        }
    }

    reachable_blocks.sort_unstable();
    let mut hoisted_bitcast: HashMap<(u32, u32), u32> = HashMap::new();
    let mut hoisted_bitrev: HashMap<(u32, u32), u32> = HashMap::new();
    for &bi in &reachable_blocks {
        for &(abs_i, raw) in &blocks[bi].insts {
            if deleted[abs_i] {
                continue;
            }
            let op = raw[0] & 0xFFFF;
            if op == OP_BITCAST && raw.len() == 4 {
                let ty = raw[1];
                let res = raw[2];
                let src = resolve(&replace, raw[3]);
                let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                if !is_decorated(res)
                    && ty != 0
                    && src_ty != 0
                    && src_ty != ty
                    && phi_bc_counts.get(&(ty, src)).copied().unwrap_or(0) >= 2
                    && let Some(&def_b) = phi_def_block.get(&src)
                    && dominators.dominates(def_b, bi)
                {
                    deleted[abs_i] = true;
                    if let Some(&prev) = hoisted_bitcast.get(&(ty, src)) {
                        replace.insert(res, prev);
                    } else {
                        hoisted_bitcast.insert((ty, src), res);
                        hoisted_after_phis[def_b].push(vec![raw[0], ty, res, src]);
                    }
                }
            } else if op == OP_BIT_REVERSE && raw.len() == 4 {
                let ty = raw[1];
                let res = raw[2];
                let src = resolve(&replace, raw[3]);
                let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                if !is_decorated(res)
                    && ty != 0
                    && src_ty == ty
                    && val_is_const(src)
                    && const_brev_counts.get(&(ty, src)).copied().unwrap_or(0) >= 2
                {
                    deleted[abs_i] = true;
                    if let Some(&prev) = hoisted_bitrev.get(&(ty, src)) {
                        replace.insert(res, prev);
                    } else {
                        hoisted_bitrev.insert((ty, src), res);
                        hoisted_after_phis[0].push(vec![raw[0], ty, res, src]);
                    }
                }
            }
        }
    }

    // Step 3: Scoped dominator-tree preorder walk for pure CSE and round-trip
    // `OpBitcast` cancellation.
    let mut expr_table: HashMap<ExprKey, u32> = HashMap::new();
    let mut expr_trail: Vec<(ExprKey, Option<u32>)> = Vec::new();
    let mut bitcast_src: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut bc_trail: Vec<(u32, Option<(u32, u32)>)> = Vec::new();

    let mut walk: Vec<WalkFrame> = vec![WalkFrame::Enter(0)];
    let mut scratch: Vec<u32> = Vec::new();
    while let Some(frame) = walk.pop() {
        match frame {
            WalkFrame::Exit {
                expr_trail_len,
                bc_trail_len,
            } => {
                while expr_trail.len() > expr_trail_len {
                    let (key, prev) = expr_trail.pop().expect("expr trail entry");
                    if let Some(old_id) = prev {
                        expr_table.insert(key, old_id);
                    } else {
                        expr_table.remove(&key);
                    }
                }
                while bc_trail.len() > bc_trail_len {
                    let (id, prev) = bc_trail.pop().expect("bitcast trail entry");
                    if let Some(old_src) = prev {
                        bitcast_src.insert(id, old_src);
                    } else {
                        bitcast_src.remove(&id);
                    }
                }
            }
            WalkFrame::Enter(bi) => {
                walk.push(WalkFrame::Exit {
                    expr_trail_len: expr_trail.len(),
                    bc_trail_len: bc_trail.len(),
                });

                // Seed the scoped tables with instructions hoisted into `bi`.
                for h_inst in &hoisted_after_phis[bi] {
                    let op = h_inst[0] & 0xFFFF;
                    if op == OP_BITCAST && h_inst.len() == 4 {
                        let ty = h_inst[1];
                        let res = h_inst[2];
                        let src = h_inst[3];
                        let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                        let key = ExprKey {
                            opcode: OP_BITCAST,
                            result_type: ty,
                            operands: vec![src],
                        };
                        let prev_expr = expr_table.insert(key.clone(), res);
                        expr_trail.push((key, prev_expr));
                        if src_ty != 0 {
                            let prev_bc = bitcast_src.insert(res, (src, src_ty));
                            bc_trail.push((res, prev_bc));
                        }
                    } else if let Some(key) = cse_key(h_inst, glsl_ext_ids) {
                        let res = h_inst[2];
                        let prev = expr_table.insert(key.clone(), res);
                        expr_trail.push((key, prev));
                    }
                }

                for &(abs_i, raw) in &blocks[bi].insts {
                    if deleted[abs_i] {
                        continue;
                    }
                    let op = raw[0] & 0xFFFF;
                    if op == OP_LABEL || op == OP_PHI {
                        continue;
                    }
                    scratch.clear();
                    scratch.extend_from_slice(raw);
                    rewrite_operands(&mut scratch, &replace, false);

                    if op == OP_BITCAST && scratch.len() == 4 {
                        let ty = scratch[1];
                        let res = scratch[2];
                        let src = scratch[3];
                        if !is_decorated(res) {
                            let src_ty = value_type.get(src as usize).copied().unwrap_or(0);
                            if ty != 0 && src_ty == ty {
                                deleted[abs_i] = true;
                                replace.insert(res, src);
                                continue;
                            }
                            if let Some(&(orig, orig_ty)) = bitcast_src.get(&src)
                                && ty != 0
                                && orig_ty == ty
                            {
                                deleted[abs_i] = true;
                                replace.insert(res, orig);
                                continue;
                            }
                            let key = ExprKey {
                                opcode: OP_BITCAST,
                                result_type: ty,
                                operands: vec![src],
                            };
                            if let Some(&existing) = expr_table.get(&key) {
                                deleted[abs_i] = true;
                                replace.insert(res, existing);
                                continue;
                            }
                            let prev_expr = expr_table.insert(key.clone(), res);
                            expr_trail.push((key, prev_expr));
                            if src_ty != 0 {
                                let prev_bc = bitcast_src.insert(res, (src, src_ty));
                                bc_trail.push((res, prev_bc));
                            }
                        }
                        continue;
                    }

                    if let Some(key) = cse_key(&scratch, glsl_ext_ids) {
                        let res = scratch[2];
                        if !is_decorated(res) {
                            if let Some(&existing) = expr_table.get(&key) {
                                deleted[abs_i] = true;
                                replace.insert(res, existing);
                                continue;
                            }
                            let prev = expr_table.insert(key.clone(), res);
                            expr_trail.push((key, prev));
                        }
                    }
                }

                for &child in dominators.children(bi).iter().rev() {
                    walk.push(WalkFrame::Enter(child));
                }
            }
        }
    }

    let any_hoisted = hoisted_after_phis.iter().any(|h| !h.is_empty());
    if replace.is_empty() && !any_hoisted {
        for &raw in fn_insts {
            out.extend_from_slice(raw);
        }
        return false;
    }

    // Emit function prefix verbatim, then each block with hoisted instructions
    // placed immediately after `OpLabel`, `OpPhi`s, and `OpVariable`s.
    for &raw in &fn_insts[..first_label] {
        out.extend_from_slice(raw);
    }
    let mut cur_bi: usize = 0;
    let mut in_header = false;
    for (abs_i, &raw) in fn_insts[first_label..body_end].iter().enumerate() {
        let abs_i = first_label + abs_i;
        let op = raw[0] & 0xFFFF;
        if op == OP_LABEL {
            cur_bi = label_to_block[&raw[1]];
            in_header = true;
            out.extend_from_slice(raw);
            continue;
        }
        if in_header && op != OP_PHI && op != OP_VARIABLE {
            in_header = false;
            for h_inst in &hoisted_after_phis[cur_bi] {
                out.extend_from_slice(h_inst);
            }
        }
        if deleted[abs_i] {
            continue;
        }
        scratch.clear();
        scratch.extend_from_slice(raw);
        rewrite_operands(&mut scratch, &replace, true);
        out.extend_from_slice(&scratch);
    }
    out.extend_from_slice(fn_insts[body_end]);
    true
}
