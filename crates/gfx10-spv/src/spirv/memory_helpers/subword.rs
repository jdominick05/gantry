use super::super::*;
use super::ops::SubwordKind;

/// Constants needed by the sub-dword load/store helpers.
#[derive(Clone, Copy)]
pub(in crate::spirv) struct SubwordConsts {
    pub(in crate::spirv) zero: u32,
    pub(in crate::spirv) one: u32,
    pub(in crate::spirv) three: u32,
    pub(in crate::spirv) four_u64: u32,
    pub(in crate::spirv) eight: u32,
    pub(in crate::spirv) sixteen: u32,
    pub(in crate::spirv) twenty_four: u32,
    pub(in crate::spirv) mask_ff: u32,
    pub(in crate::spirv) mask_ffff: u32,
    pub(in crate::spirv) mask_keep_byte3: u32,
    pub(in crate::spirv) mask_keep_byte0: u32,
}

/// Address-space specialization for shared sub-dword and scratch helpers.
#[derive(Clone, Copy)]
pub(in crate::spirv) enum SubwordTarget {
    /// `PhysicalStorageBuffer` addressed by aligned 64-bit byte address.
    Phys {
        u64_type: u32,
        value_pointer: u32,
        scope: u32,
        semantics: u32,
        cas_equal_semantics: u32,
    },
    /// Module-global `Workgroup` `[u32; N]` addressed by dword index.
    Workgroup {
        element_pointer: u32,
        array: u32,
        scope: u32,
        semantics: u32,
    },
    /// Per-invocation `Function` `[u32; N]` passed as first parameter.
    Function {
        array_pointer: u32,
        element_pointer: u32,
    },
}

#[allow(clippy::too_many_arguments)]
fn emit_ptr_for_word(
    writer: &mut Writer,
    target: SubwordTarget,
    array_id: u32,
    base_coord: u32,
    second_word: bool,
    u64_type: u32,
    u32_type: u32,
    c: SubwordConsts,
) -> u32 {
    let ptr = writer.id();
    match target {
        SubwordTarget::Phys { value_pointer, .. } => {
            let addr = if second_word {
                let next = writer.id();
                writer.op(OP_IADD, &[u64_type, next, base_coord, c.four_u64]);
                next
            } else {
                base_coord
            };
            writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, ptr, addr]);
        }
        SubwordTarget::Workgroup {
            element_pointer, ..
        }
        | SubwordTarget::Function {
            element_pointer, ..
        } => {
            let idx = if second_word {
                let next = writer.id();
                writer.op(OP_IADD, &[u32_type, next, base_coord, c.one]);
                next
            } else {
                base_coord
            };
            writer.op(OP_ACCESS_CHAIN, &[element_pointer, ptr, array_id, idx]);
        }
    }
    ptr
}

#[allow(clippy::too_many_arguments)]
fn emit_cas_rmw(
    writer: &mut Writer,
    u32_type: u32,
    bool_type: u32,
    pointer: u32,
    entry_block: u32,
    mask_keep: u32,
    insert_bits: u32,
    scope: u32,
    load_semantics: u32,
    cas_equal_semantics: u32,
    cas_unequal_semantics: u32,
) {
    let init = writer.id();
    writer.op(
        OP_ATOMIC_LOAD,
        &[u32_type, init, pointer, scope, load_semantics],
    );
    let hdr = writer.id();
    let cont = writer.id();
    let loop_merge = writer.id();
    writer.op(OP_BRANCH, &[hdr]);

    writer.op(OP_LABEL, &[hdr]);
    let expected = writer.id();
    let actual = writer.id();
    writer.op(
        OP_PHI,
        &[u32_type, expected, init, entry_block, actual, cont],
    );
    let cleared = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, cleared, expected, mask_keep]);
    let next = writer.id();
    writer.op(OP_BITWISE_OR, &[u32_type, next, cleared, insert_bits]);
    writer.op(
        OP_ATOMIC_COMPARE_EXCHANGE,
        &[
            u32_type,
            actual,
            pointer,
            scope,
            cas_equal_semantics,
            cas_unequal_semantics,
            next,
            expected,
        ],
    );
    let done = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, done, actual, expected]);
    writer.op(OP_LOOP_MERGE, &[loop_merge, cont, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[done, loop_merge, cont]);

    writer.op(OP_LABEL, &[cont]);
    writer.op(OP_BRANCH, &[hdr]);

    writer.op(OP_LABEL, &[loop_merge]);
}

fn emit_plain_rmw(
    writer: &mut Writer,
    u32_type: u32,
    pointer: u32,
    mask_keep: u32,
    insert_bits: u32,
) {
    let init = writer.id();
    writer.op(
        OP_LOAD,
        &[u32_type, init, pointer, MEMORY_ACCESS_ALIGNED, 4],
    );
    let cleared = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, cleared, init, mask_keep]);
    let next = writer.id();
    writer.op(OP_BITWISE_OR, &[u32_type, next, cleared, insert_bits]);
    writer.op(OP_STORE, &[pointer, next, MEMORY_ACCESS_ALIGNED, 4]);
}

/// Shared sub-dword load helper across `PhysicalStorageBuffer`, `Workgroup`,
/// and `Function` storage classes. Handles `(byte_addr & 3) == 3` on 16-bit
/// loads by conditionally reading the second word only when crossing a dword
/// boundary.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn subword_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    kind: SubwordKind,
    target: SubwordTarget,
    c: SubwordConsts,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let array_id = match target {
        SubwordTarget::Function { array_pointer, .. } => {
            let p = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[array_pointer, p]);
            p
        }
        SubwordTarget::Workgroup { array, .. } => array,
        SubwordTarget::Phys { .. } => 0,
    };
    let coord_ty = match target {
        SubwordTarget::Phys { u64_type, .. } => u64_type,
        SubwordTarget::Workgroup { .. } | SubwordTarget::Function { .. } => u32_type,
    };
    let base_coord = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, base_coord]);
    let byte_in_word = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, byte_in_word]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load_blk = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load_blk, merge]);

    writer.op(OP_LABEL, &[load_blk]);
    let ptr0 = emit_ptr_for_word(
        writer, target, array_id, base_coord, false, u64_type, u32_type, c,
    );
    let emit_word_load = |writer: &mut Writer, pointer: u32| -> u32 {
        let id = writer.id();
        match target {
            SubwordTarget::Phys {
                scope, semantics, ..
            }
            | SubwordTarget::Workgroup {
                scope, semantics, ..
            } => {
                writer.op(OP_ATOMIC_LOAD, &[u32_type, id, pointer, scope, semantics]);
            }
            SubwordTarget::Function { .. } => {
                writer.op(OP_LOAD, &[u32_type, id, pointer, MEMORY_ACCESS_ALIGNED, 4]);
            }
        }
        id
    };
    let word0 = emit_word_load(writer, ptr0);
    let shift = writer.id();
    writer.op(
        OP_SHIFT_LEFT_LOGICAL,
        &[u32_type, shift, byte_in_word, c.three],
    );
    let (extracted, load_exit) = if kind.is_16bit() {
        let cross = writer.id();
        writer.op(OP_I_EQUAL, &[bool_type, cross, byte_in_word, c.three]);
        let cross_blk = writer.id();
        let cross_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[cross_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[cross, cross_blk, cross_merge]);

        writer.op(OP_LABEL, &[cross_blk]);
        let ptr1 = emit_ptr_for_word(
            writer, target, array_id, base_coord, true, u64_type, u32_type, c,
        );
        let word1_loaded = emit_word_load(writer, ptr1);
        writer.op(OP_BRANCH, &[cross_merge]);

        writer.op(OP_LABEL, &[cross_merge]);
        let word1 = writer.id();
        writer.op(
            OP_PHI,
            &[u32_type, word1, word1_loaded, cross_blk, c.zero, load_blk],
        );
        let aligned = writer.id();
        writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u32_type, aligned, word0, shift]);
        let low = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[u32_type, low, word0, c.twenty_four],
        );
        let high = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, high, word1, c.eight]);
        let cross_val = writer.id();
        writer.op(OP_BITWISE_OR, &[u32_type, cross_val, low, high]);
        let raw = writer.id();
        writer.op(OP_SELECT, &[u32_type, raw, cross, cross_val, aligned]);
        let val = if kind.is_signed() {
            let top = writer.id();
            writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, top, raw, c.sixteen]);
            let ext = writer.id();
            writer.op(OP_SHIFT_RIGHT_ARITHMETIC, &[u32_type, ext, top, c.sixteen]);
            ext
        } else {
            let ext = writer.id();
            writer.op(OP_BITWISE_AND, &[u32_type, ext, raw, c.mask_ffff]);
            ext
        };
        (val, cross_merge)
    } else {
        let val = if kind.is_signed() {
            let shl_amt = writer.id();
            writer.op(OP_I_SUB, &[u32_type, shl_amt, c.twenty_four, shift]);
            let top = writer.id();
            writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, top, word0, shl_amt]);
            let ext = writer.id();
            writer.op(
                OP_SHIFT_RIGHT_ARITHMETIC,
                &[u32_type, ext, top, c.twenty_four],
            );
            ext
        } else {
            let shifted = writer.id();
            writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u32_type, shifted, word0, shift]);
            let ext = writer.id();
            writer.op(OP_BITWISE_AND, &[u32_type, ext, shifted, c.mask_ff]);
            ext
        };
        (val, load_blk)
    };
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(
        OP_PHI,
        &[u32_type, result, extracted, load_exit, c.zero, entry],
    );
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Shared sub-dword store helper across `PhysicalStorageBuffer`, `Workgroup`,
/// and `Function` storage classes. Uses atomic CAS loops for shared memory
/// (`PhysicalStorageBuffer` and `Workgroup`) so concurrent sub-dword writes into
/// the same word never tear, and plain read-modify-write for private
/// `Function` storage. Handles cross-dword 16-bit writes (`byte_in_word == 3`).
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn subword_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    void_type: u32,
    is_16bit: bool,
    target: SubwordTarget,
    c: SubwordConsts,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, fn_control, function_type],
    );
    let array_id = match target {
        SubwordTarget::Function { array_pointer, .. } => {
            let p = writer.id();
            writer.op(OP_FUNCTION_PARAMETER, &[array_pointer, p]);
            p
        }
        SubwordTarget::Workgroup { array, .. } => array,
        SubwordTarget::Phys { .. } => 0,
    };
    let coord_ty = match target {
        SubwordTarget::Phys { u64_type, .. } => u64_type,
        SubwordTarget::Workgroup { .. } | SubwordTarget::Function { .. } => u32_type,
    };
    let base_coord = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[coord_ty, base_coord]);
    let byte_in_word = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, byte_in_word]);
    let value = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, value]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let store_blk = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, store_blk, merge]);

    writer.op(OP_LABEL, &[store_blk]);
    let emit_rmw = |writer: &mut Writer,
                    pointer: u32,
                    from_blk: u32,
                    mask_keep: u32,
                    insert: u32| match target {
        SubwordTarget::Phys {
            scope,
            semantics,
            cas_equal_semantics,
            ..
        } => {
            emit_cas_rmw(
                writer,
                u32_type,
                bool_type,
                pointer,
                from_blk,
                mask_keep,
                insert,
                scope,
                semantics,
                cas_equal_semantics,
                semantics,
            );
        }
        SubwordTarget::Workgroup {
            scope, semantics, ..
        } => {
            emit_cas_rmw(
                writer, u32_type, bool_type, pointer, from_blk, mask_keep, insert, scope,
                semantics, semantics, semantics,
            );
        }
        SubwordTarget::Function { .. } => {
            emit_plain_rmw(writer, u32_type, pointer, mask_keep, insert);
        }
    };

    let shift = writer.id();
    writer.op(
        OP_SHIFT_LEFT_LOGICAL,
        &[u32_type, shift, byte_in_word, c.three],
    );
    if is_16bit {
        let cross = writer.id();
        writer.op(OP_I_EQUAL, &[bool_type, cross, byte_in_word, c.three]);
        let same_blk = writer.id();
        let cross_blk = writer.id();
        let inner_merge = writer.id();
        writer.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
        writer.op(OP_BRANCH_CONDITIONAL, &[cross, cross_blk, same_blk]);

        writer.op(OP_LABEL, &[same_blk]);
        let ptr_same = emit_ptr_for_word(
            writer, target, array_id, base_coord, false, u64_type, u32_type, c,
        );
        let sh_mask = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[u32_type, sh_mask, c.mask_ffff, shift],
        );
        let mask_keep_same = writer.id();
        writer.op(OP_NOT, &[u32_type, mask_keep_same, sh_mask]);
        let val16 = writer.id();
        writer.op(OP_BITWISE_AND, &[u32_type, val16, value, c.mask_ffff]);
        let insert_same = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[u32_type, insert_same, val16, shift],
        );
        emit_rmw(writer, ptr_same, same_blk, mask_keep_same, insert_same);
        writer.op(OP_BRANCH, &[inner_merge]);

        writer.op(OP_LABEL, &[cross_blk]);
        let ptr0 = emit_ptr_for_word(
            writer, target, array_id, base_coord, false, u64_type, u32_type, c,
        );
        let low_byte = writer.id();
        writer.op(OP_BITWISE_AND, &[u32_type, low_byte, value, c.mask_ff]);
        let insert0 = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[u32_type, insert0, low_byte, c.twenty_four],
        );
        emit_rmw(writer, ptr0, cross_blk, c.mask_keep_byte3, insert0);
        // `emit_rmw` ends inside its merge block (or `cross_blk` for plain RMW).
        // Capture current block via a dummy branch to `second_blk` so `emit_cas_rmw`'s
        // phi predecessor is named accurately.
        let second_blk = writer.id();
        writer.op(OP_BRANCH, &[second_blk]);
        writer.op(OP_LABEL, &[second_blk]);
        let ptr1 = emit_ptr_for_word(
            writer, target, array_id, base_coord, true, u64_type, u32_type, c,
        );
        let shifted_hi = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[u32_type, shifted_hi, value, c.eight],
        );
        let high_byte = writer.id();
        writer.op(
            OP_BITWISE_AND,
            &[u32_type, high_byte, shifted_hi, c.mask_ff],
        );
        emit_rmw(writer, ptr1, second_blk, c.mask_keep_byte0, high_byte);
        writer.op(OP_BRANCH, &[inner_merge]);

        writer.op(OP_LABEL, &[inner_merge]);
    } else {
        let ptr0 = emit_ptr_for_word(
            writer, target, array_id, base_coord, false, u64_type, u32_type, c,
        );
        let sh_mask = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[u32_type, sh_mask, c.mask_ff, shift],
        );
        let mask_keep = writer.id();
        writer.op(OP_NOT, &[u32_type, mask_keep, sh_mask]);
        let val8 = writer.id();
        writer.op(OP_BITWISE_AND, &[u32_type, val8, value, c.mask_ff]);
        let insert = writer.id();
        writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, insert, val8, shift]);
        emit_rmw(writer, ptr0, store_blk, mask_keep, insert);
    }
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);
}
