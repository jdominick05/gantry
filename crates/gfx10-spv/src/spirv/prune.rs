//! Mark-from-roots dead-code elimination over dead `OpPhi`s, dead pure
//! undecorated/unnamed SSA instructions inside function bodies, and
//! unreferenced pure `Function` `OpVariable`s (along with their plain
//! `OpLoad`s and `OpStore`s).
//!
//! The structurizer and CFG lowerings can leave behind dead `OpPhi` cycles,
//! dead scalar/carry chains (for example `s_getpc_b64 + s_add_u32 + s_addc_u32`
//! after branch folding), unused `OpCompositeExtract` results, and dead
//! `OpBitcast`/`OpCopyObject` chains. Because reachability starts from
//! non-deletable root instructions and all debug/decoration targets, this pass
//! runs in O(N), stays deterministic, preserves original instruction order, and
//! eliminates mutually-recursive dead `OpPhi` + pure ALU cycles.

use super::cse::{decode_spirv_string, is_pure_glsl_int_op};

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATION_GROUP: u32 = 73;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_COPY_OBJECT: u32 = 83;
const OP_U_CONVERT: u32 = 113;
const OP_S_CONVERT: u32 = 114;
const OP_BITCAST: u32 = 124;
const OP_S_NEGATE: u32 = 126;
const OP_I_ADD: u32 = 128;
const OP_I_SUB: u32 = 130;
const OP_I_MUL: u32 = 132;
const OP_I_ADD_CARRY: u32 = 149;
const OP_I_SUB_BORROW: u32 = 150;
const OP_U_MUL_EXTENDED: u32 = 151;
const OP_S_MUL_EXTENDED: u32 = 152;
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
const OP_PHI: u32 = 245;
const OP_DECORATE_ID: u32 = 332;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;
const STORAGE_FUNCTION: u32 = 7;
const HEADER: usize = 5;

/// The instructions of a module after its header.
fn instructions(words: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut at = HEADER;
    std::iter::from_fn(move || {
        let length = (*words.get(at)? >> 16) as usize;
        let inst = words.get(at..at + length.max(1))?;
        at += inst.len();
        Some(inst)
    })
}

fn is_debug_or_decoration(op: u32) -> bool {
    matches!(
        op,
        OP_NAME
            | OP_MEMBER_NAME
            | OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATION_GROUP
            | OP_GROUP_DECORATE
            | OP_GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING
    )
}

/// Visits every `<id>` referenced by a debug or decoration instruction.
fn visit_protected_ids(inst: &[u32], mut f: impl FnMut(u32)) {
    let op = inst[0] & 0xFFFF;
    match op {
        OP_NAME
        | OP_MEMBER_NAME
        | OP_DECORATE
        | OP_MEMBER_DECORATE
        | OP_DECORATION_GROUP
        | OP_DECORATE_STRING
        | OP_MEMBER_DECORATE_STRING => {
            if let Some(&id) = inst.get(1) {
                f(id);
            }
        }
        OP_GROUP_DECORATE => {
            for &id in inst.get(1..).unwrap_or(&[]) {
                f(id);
            }
        }
        OP_GROUP_MEMBER_DECORATE => {
            if let Some(&group) = inst.get(1) {
                f(group);
            }
            let mut i = 2;
            while i < inst.len() {
                f(inst[i]);
                i += 2;
            }
        }
        OP_DECORATE_ID => {
            if let Some(&target) = inst.get(1) {
                f(target);
            }
            for &id in inst.get(3..).unwrap_or(&[]) {
                f(id);
            }
        }
        _ => {}
    }
}

/// Strict whitelist of pure, side-effect-free, non-trapping body instructions.
/// Excludes divisions/remainders, floating-point ops, memory/image/atomic ops,
/// pointer arithmetic, calls, barriers, subgroup/wave ops, and terminators.
fn is_pure_instruction(inst: &[u32], glsl_ext_ids: &[u32]) -> bool {
    if inst.len() < 3 {
        return false;
    }
    let op = inst[0] & 0xFFFF;
    match op {
        OP_PHI => true,
        OP_COPY_OBJECT
        | OP_BITCAST
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_INSERT
        | OP_VECTOR_SHUFFLE
        | OP_U_CONVERT
        | OP_S_CONVERT
        | OP_S_NEGATE
        | OP_I_ADD
        | OP_I_SUB
        | OP_I_MUL
        | OP_I_ADD_CARRY
        | OP_I_SUB_BORROW
        | OP_U_MUL_EXTENDED
        | OP_S_MUL_EXTENDED
        | OP_LOGICAL_EQUAL
        | OP_LOGICAL_NOT_EQUAL
        | OP_LOGICAL_OR
        | OP_LOGICAL_AND
        | OP_LOGICAL_NOT
        | OP_SELECT
        | OP_I_EQUAL
        | OP_I_NOT_EQUAL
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
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND
        | OP_NOT
        | OP_BIT_FIELD_INSERT
        | OP_BIT_FIELD_S_EXTRACT
        | OP_BIT_FIELD_U_EXTRACT
        | OP_BIT_REVERSE
        | OP_BIT_COUNT => inst.len() >= 4,
        OP_EXT_INST => {
            inst.len() >= 6
                && glsl_ext_ids.contains(&inst[3])
                && is_pure_glsl_int_op(inst[4], inst.len())
        }
        _ => false,
    }
}

/// Visits only the true SSA value `<id>` operands of a whitelisted pure
/// instruction, skipping literal indices, component selectors, `OpPhi` parent
/// labels, and `OpExtInst` set/opcode words.
fn visit_pure_operands(inst: &[u32], mut f: impl FnMut(u32)) {
    let op = inst[0] & 0xFFFF;
    match op {
        OP_PHI => {
            // [op, ty, res, val0, blk0, val1, blk1, ...]
            let mut i = 3;
            while i < inst.len() {
                f(inst[i]);
                i += 2;
            }
        }
        OP_COMPOSITE_EXTRACT => {
            // [op, ty, res, composite, literal_indices...]
            if let Some(&composite) = inst.get(3) {
                f(composite);
            }
        }
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => {
            // [op, ty, res, id0, id1, literals...]
            for &id in inst.get(3..5.min(inst.len())).unwrap_or(&[]) {
                f(id);
            }
        }
        OP_EXT_INST => {
            // [op, ty, res, ext_set, literal_ext_op, args...]
            for &id in inst.get(5..).unwrap_or(&[]) {
                f(id);
            }
        }
        _ => {
            // All other whitelisted pure ops carry only SSA `<id>` operands in `inst[3..]`.
            for &id in inst.get(3..).unwrap_or(&[]) {
                f(id);
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Lets a test emit a module as it was before the pass.
    pub(super) static KEEP_DEAD_PHIS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `words` without dead `OpPhi`s, dead undecorated/unnamed pure SSA
/// instructions inside function bodies, and unreferenced pure `Function`
/// `OpVariable`s (along with their plain `OpLoad`s and `OpStore`s).
pub(super) fn dead_phis(words: Vec<u32>) -> Vec<u32> {
    #[cfg(test)]
    if KEEP_DEAD_PHIS.get() {
        return words;
    }
    let bound = words.get(3).copied().unwrap_or(0) as usize;
    let mut glsl_ext_ids: Vec<u32> = Vec::new();
    let mut protected = vec![false; bound];
    let mut pure_defs: Vec<Option<&[u32]>> = vec![None; bound];
    let mut is_fn_var = vec![false; bound];
    let mut escaped = vec![false; bound];

    // Pass 1: collect `GLSL.std.450` imports, protected debug/decoration ids,
    // pure definitions inside function bodies, and uninitialized `Function`
    // `OpVariable`s inside function bodies.
    let mut in_fn = false;
    for inst in instructions(&words) {
        let op = inst[0] & 0xFFFF;
        if op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if op == OP_FUNCTION_END {
            in_fn = false;
            continue;
        }
        if op == OP_EXT_INST_IMPORT && inst.len() >= 3 {
            if decode_spirv_string(&inst[2..]) == "GLSL.std.450" {
                glsl_ext_ids.push(inst[1]);
            }
            continue;
        }
        if is_debug_or_decoration(op) {
            visit_protected_ids(inst, |id| {
                if let Some(slot) = protected.get_mut(id as usize) {
                    *slot = true;
                }
            });
            continue;
        }
        if !in_fn {
            continue;
        }
        if is_pure_instruction(inst, &glsl_ext_ids)
            && let Some(slot) = pure_defs.get_mut(inst[2] as usize)
        {
            *slot = Some(inst);
        } else if op == OP_VARIABLE
            && inst.len() == 4
            && inst[3] == STORAGE_FUNCTION
            && let Some(slot) = is_fn_var.get_mut(inst[2] as usize)
        {
            *slot = true;
        }
    }

    // Pass 2: mark any `Function` variable that is protected or used in any way
    // other than the pointer operand of a plain 3-word `OpStore` or 4-word
    // `OpLoad`.
    let has_fn_vars = is_fn_var.iter().any(|&v| v);
    if has_fn_vars {
        for (id, &is_prot) in protected.iter().enumerate() {
            if is_prot && is_fn_var[id] {
                escaped[id] = true;
            }
        }
        in_fn = false;
        for inst in instructions(&words) {
            let op = inst[0] & 0xFFFF;
            if op == OP_FUNCTION {
                in_fn = true;
                continue;
            }
            if op == OP_FUNCTION_END {
                in_fn = false;
                continue;
            }
            if is_debug_or_decoration(op) || op == OP_VARIABLE {
                continue;
            }
            match op {
                OP_STORE if in_fn && inst.len() == 3 => {
                    // `inst[1]` is the destination pointer (allowed); `inst[2]` is the value.
                    if let Some(slot) = escaped.get_mut(inst[2] as usize) {
                        *slot = true;
                    }
                }
                OP_LOAD if in_fn && inst.len() == 4 => {
                    // `inst[3]` is the source pointer (allowed); check type/result slots.
                    for &word in &inst[1..3] {
                        if let Some(slot) = escaped.get_mut(word as usize) {
                            *slot = true;
                        }
                    }
                }
                OP_CONSTANT => {
                    for &word in &inst[1..3.min(inst.len())] {
                        if let Some(slot) = escaped.get_mut(word as usize) {
                            *slot = true;
                        }
                    }
                }
                _ => {
                    for &word in &inst[1..] {
                        if let Some(slot) = escaped.get_mut(word as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
    }

    let is_pure_var = |id: usize| -> bool { id < bound && is_fn_var[id] && !escaped[id] };

    // Pass 3: index pure `OpLoad`s and pure `OpStore`s inside function bodies.
    let mut load_var: Vec<u32> = if has_fn_vars {
        vec![0; bound]
    } else {
        Vec::new()
    };
    let mut var_stores: Vec<Vec<u32>> = if has_fn_vars {
        vec![Vec::new(); bound]
    } else {
        Vec::new()
    };
    if has_fn_vars {
        in_fn = false;
        for inst in instructions(&words) {
            let op = inst[0] & 0xFFFF;
            if op == OP_FUNCTION {
                in_fn = true;
                continue;
            }
            if op == OP_FUNCTION_END {
                in_fn = false;
                continue;
            }
            if !in_fn {
                continue;
            }
            if op == OP_LOAD && inst.len() == 4 {
                let ptr = inst[3] as usize;
                let res = inst[2] as usize;
                if is_pure_var(ptr) && res < bound {
                    load_var[res] = inst[3];
                }
            } else if op == OP_STORE && inst.len() == 3 {
                let ptr = inst[1] as usize;
                if is_pure_var(ptr) {
                    var_stores[ptr].push(inst[2]);
                }
            }
        }
    }

    // Pass 4: mark live pure defs, pure `OpLoad`s, and pure `Function`
    // variables via reachability from roots and protected ids.
    let mut live_pure = vec![false; bound];
    let mut live_load = vec![false; if has_fn_vars { bound } else { 0 }];
    let mut live_var = vec![false; if has_fn_vars { bound } else { 0 }];
    enum Item {
        Pure(usize),
        Load(usize),
        Var(usize),
    }
    let mut work: Vec<Item> = Vec::new();
    let mark = |id: u32,
                work: &mut Vec<Item>,
                pure_defs: &[Option<&[u32]>],
                load_var: &[u32],
                live_pure: &mut [bool],
                live_load: &mut [bool]| {
        let id = id as usize;
        if id >= bound {
            return;
        }
        if pure_defs[id].is_some() && !live_pure[id] {
            live_pure[id] = true;
            work.push(Item::Pure(id));
        } else if has_fn_vars && load_var[id] != 0 && !live_load[id] {
            live_load[id] = true;
            work.push(Item::Load(id));
        }
    };

    // Seed all ids targeted by any debug or decoration instruction.
    for (id, &is_prot) in protected.iter().enumerate() {
        if is_prot {
            mark(
                id as u32,
                &mut work,
                &pure_defs,
                &load_var,
                &mut live_pure,
                &mut live_load,
            );
        }
    }

    // For non-deletable root instructions, conservatively treat operand words
    // as potential uses (only ever keeping an id alive, never wrongly dropping).
    in_fn = false;
    for inst in instructions(&words) {
        let op = inst[0] & 0xFFFF;
        if op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if op == OP_FUNCTION_END {
            in_fn = false;
            continue;
        }
        if is_debug_or_decoration(op) {
            continue;
        }
        if in_fn {
            if is_pure_instruction(inst, &glsl_ext_ids) {
                continue;
            }
            if has_fn_vars && op == OP_LOAD && inst.len() == 4 && is_pure_var(inst[3] as usize) {
                continue;
            }
            if has_fn_vars && op == OP_STORE && inst.len() == 3 && is_pure_var(inst[1] as usize) {
                continue;
            }
        }
        match op {
            OP_CONSTANT => {
                for &word in &inst[1..3.min(inst.len())] {
                    mark(
                        word,
                        &mut work,
                        &pure_defs,
                        &load_var,
                        &mut live_pure,
                        &mut live_load,
                    );
                }
            }
            _ => {
                for &word in &inst[1..] {
                    mark(
                        word,
                        &mut work,
                        &pure_defs,
                        &load_var,
                        &mut live_pure,
                        &mut live_load,
                    );
                }
            }
        }
    }

    while let Some(item) = work.pop() {
        match item {
            Item::Pure(id) => {
                let inst = pure_defs[id].expect("a marked pure definition");
                visit_pure_operands(inst, |operand| {
                    mark(
                        operand,
                        &mut work,
                        &pure_defs,
                        &load_var,
                        &mut live_pure,
                        &mut live_load,
                    );
                });
            }
            Item::Load(id) => {
                let v = load_var[id] as usize;
                if v != 0 && !live_var[v] {
                    live_var[v] = true;
                    work.push(Item::Var(v));
                }
            }
            Item::Var(v) => {
                for &val in &var_stores[v] {
                    mark(
                        val,
                        &mut work,
                        &pure_defs,
                        &load_var,
                        &mut live_pure,
                        &mut live_load,
                    );
                }
            }
        }
    }

    let mut dead_id = vec![false; bound];
    let mut any_dead = false;
    for id in 0..bound {
        if protected[id] {
            continue;
        }
        if (pure_defs[id].is_some() && !live_pure[id])
            || (has_fn_vars && load_var[id] != 0 && !live_load[id])
            || (has_fn_vars && is_pure_var(id) && !live_var[id])
        {
            dead_id[id] = true;
            any_dead = true;
        }
    }
    if !any_dead {
        return words;
    }

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..HEADER]);
    in_fn = false;
    for inst in instructions(&words) {
        let op = inst[0] & 0xFFFF;
        if op == OP_FUNCTION {
            in_fn = true;
            out.extend_from_slice(inst);
            continue;
        }
        if op == OP_FUNCTION_END {
            in_fn = false;
            out.extend_from_slice(inst);
            continue;
        }
        let drop = if !in_fn {
            false
        } else if is_pure_instruction(inst, &glsl_ext_ids) {
            dead_id.get(inst[2] as usize) == Some(&true)
        } else {
            match op {
                OP_VARIABLE if has_fn_vars && inst.len() == 4 && inst[3] == STORAGE_FUNCTION => {
                    dead_id.get(inst[2] as usize) == Some(&true)
                }
                OP_LOAD if has_fn_vars && inst.len() == 4 && is_pure_var(inst[3] as usize) => {
                    dead_id.get(inst[2] as usize) == Some(&true)
                }
                OP_STORE if has_fn_vars && inst.len() == 3 && is_pure_var(inst[1] as usize) => {
                    dead_id.get(inst[1] as usize) == Some(&true)
                }
                _ => false,
            }
        };
        if !drop {
            out.extend_from_slice(inst);
        }
    }
    out
}
