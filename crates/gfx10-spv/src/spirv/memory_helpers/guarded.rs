use super::super::*;
#[cfg(doc)]
use super::buffer_load_helper;
use super::ops::PhysAtomicSpec;

/// `u32 load(u64 address, bool allowed)`: one dword of a raw MUBUF or
/// predicated global access, or 0 when the caller's guard is false.
///
/// For MUBUF the caller computes the whole-access check once per instruction
/// (`vaddr + immediate` and the access width against the descriptor's byte
/// size, with a zero stride), so all dwords of an `x2`/`x4` share one answer,
/// as the ISA checks the access as a unit. S4c folds EXEC into the same
/// boolean, so a lane outside a narrowed mask performs no load. The load sits
/// inside the guarded block rather than after an unconditional read, so a
/// null descriptor's base or a masked-off lane's address is never
/// dereferenced.
///
/// Like [`buffer_load_helper`], this is a function so its selection does not
/// split the IR block whose successor phis name.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load, out]);

    writer.op(OP_LABEL, &[load]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let value = writer.id();
    writer.op(
        OP_LOAD,
        &[u32_type, value, pointer, MEMORY_ACCESS_ALIGNED, 4],
    );
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, value, load, zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `uvec{2,3,4} load_x{2,3,4}(u64 address, bool allowed)`: multi-dword guarded
/// `PhysicalStorageBuffer` load returning `uvec{2,3,4}` (or zero vector when
/// `allowed` is false).
///
/// Inside the single `if (allowed)` block, each dword is emitted as a
/// consecutive aligned-4 `u32` `OpConvertUToPtr` + `OpLoad` at `address`,
/// `address + 4`, ..., preserving compatibility with downstream `u32`
/// physical-pointer rewriters while eliminating per-dword branches and phis.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_load_vec_helper(
    writer: &mut Writer,
    width: u32,
    function: u32,
    function_type: u32,
    fn_control: u32,
    ret_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    four64: u32,
    vec_zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[ret_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load, out]);

    writer.op(OP_LABEL, &[load]);
    let mut addr = address;
    let mut values = Vec::with_capacity(width as usize);
    for i in 0..width {
        let pointer = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, addr]);
        let value = writer.id();
        writer.op(
            OP_LOAD,
            &[u32_type, value, pointer, MEMORY_ACCESS_ALIGNED, 4],
        );
        values.push(value);
        if i + 1 < width {
            let next = writer.id();
            writer.op(OP_IADD, &[u64_type, next, addr, four64]);
            addr = next;
        }
    }
    let vec = writer.id();
    let mut ops = Vec::with_capacity(2 + values.len());
    ops.push(ret_type);
    ops.push(vec);
    ops.extend_from_slice(&values);
    writer.op(OP_COMPOSITE_CONSTRUCT, &ops);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[ret_type, result, vec, load, vec_zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `uvec{2,3,4} atomic_load_x{2,3,4}(u64 address, bool allowed)`: multi-dword
/// guarded Device-scope acquire `OpAtomicLoad` returning `uvec{2,3,4}` (or
/// zero vector when `allowed` is false).
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_atomic_load_vec_helper(
    writer: &mut Writer,
    width: u32,
    function: u32,
    function_type: u32,
    fn_control: u32,
    ret_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    four64: u32,
    vec_zero: u32,
    scope: u32,
    semantics: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[ret_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load, out]);

    writer.op(OP_LABEL, &[load]);
    let mut addr = address;
    let mut values = Vec::with_capacity(width as usize);
    for i in 0..width {
        let pointer = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, addr]);
        let value = writer.id();
        writer.op(
            OP_ATOMIC_LOAD,
            &[u32_type, value, pointer, scope, semantics],
        );
        values.push(value);
        if i + 1 < width {
            let next = writer.id();
            writer.op(OP_IADD, &[u64_type, next, addr, four64]);
            addr = next;
        }
    }
    let vec = writer.id();
    let mut ops = Vec::with_capacity(2 + values.len());
    ops.push(ret_type);
    ops.push(vec);
    ops.extend_from_slice(&values);
    writer.op(OP_COMPOSITE_CONSTRUCT, &ops);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[ret_type, result, vec, load, vec_zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `void store_x{2,3,4}(u64 address, u32 v0, ..., bool allowed)`: multi-dword
/// guarded `PhysicalStorageBuffer` store, dropped when `allowed` is false.
///
/// Inside the single `if (allowed)` block, each dword is emitted as a
/// consecutive aligned-4 `u32` `OpConvertUToPtr` + `OpStore` at `address`,
/// `address + 4`, ...
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_store_vec_helper(
    writer: &mut Writer,
    width: u32,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    void_type: u32,
    value_pointer: u32,
    four64: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let mut values = Vec::with_capacity(width as usize);
    for _ in 0..width {
        let v = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[u32_type, v]);
        values.push(v);
    }
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let store = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, store, merge]);

    writer.op(OP_LABEL, &[store]);
    let mut addr = address;
    for (i, &value) in values.iter().enumerate() {
        let pointer = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, addr]);
        writer.op(OP_STORE, &[pointer, value, MEMORY_ACCESS_ALIGNED, 4]);
        if i + 1 < values.len() {
            let next = writer.id();
            writer.op(OP_IADD, &[u64_type, next, addr, four64]);
            addr = next;
        }
    }
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `uvec{2,3,4} global_atomic_load_x{2,3,4}(u64 address, bool allowed)`:
/// alignment-safe multi-dword guarded Device-scope acquire `OpAtomicLoad` for
/// `global_load_dwordx{2,3,4}` deciding a wait loop.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn global_atomic_load_vec_helper(
    writer: &mut Writer,
    width: u32,
    function: u32,
    function_type: u32,
    fn_control: u32,
    ret_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    three: u32,
    thirty_two: u32,
    four64: u32,
    align_mask64: u32,
    vec_zero: u32,
    scope: u32,
    semantics: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[ret_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load_blk = writer.id();
    let out_blk = writer.id();
    let outer_merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load_blk, out_blk]);

    writer.op(OP_LABEL, &[load_blk]);
    let addr32 = writer.id();
    writer.op(OP_U_CONVERT, &[u32_type, addr32, address]);
    let rem = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, rem, addr32, three]);
    let is_aligned = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, is_aligned, rem, zero]);
    let aligned_blk = writer.id();
    let unaligned_blk = writer.id();
    let inner_merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
    writer.op(
        OP_BRANCH_CONDITIONAL,
        &[is_aligned, aligned_blk, unaligned_blk],
    );

    writer.op(OP_LABEL, &[aligned_blk]);
    let mut addr = address;
    let mut aligned_vals = Vec::with_capacity(width as usize);
    for i in 0..width {
        let ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, ptr, addr]);
        let val = writer.id();
        writer.op(OP_ATOMIC_LOAD, &[u32_type, val, ptr, scope, semantics]);
        aligned_vals.push(val);
        if i + 1 < width {
            let next = writer.id();
            writer.op(OP_IADD, &[u64_type, next, addr, four64]);
            addr = next;
        }
    }
    let vec_aligned = writer.id();
    let mut ops = Vec::with_capacity(2 + aligned_vals.len());
    ops.push(ret_type);
    ops.push(vec_aligned);
    ops.extend_from_slice(&aligned_vals);
    writer.op(OP_COMPOSITE_CONSTRUCT, &ops);
    writer.op(OP_BRANCH, &[inner_merge]);

    writer.op(OP_LABEL, &[unaligned_blk]);
    let mut a_addr = writer.id();
    writer.op(OP_BITWISE_AND, &[u64_type, a_addr, address, align_mask64]);
    let mut words = Vec::with_capacity((width + 1) as usize);
    for i in 0..=width {
        let ptr = writer.id();
        writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, ptr, a_addr]);
        let w = writer.id();
        writer.op(OP_ATOMIC_LOAD, &[u32_type, w, ptr, scope, semantics]);
        words.push(w);
        if i < width {
            let next = writer.id();
            writer.op(OP_IADD, &[u64_type, next, a_addr, four64]);
            a_addr = next;
        }
    }
    let lo_shift = writer.id();
    writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, lo_shift, rem, three]);
    let hi_shift = writer.id();
    writer.op(OP_I_SUB, &[u32_type, hi_shift, thirty_two, lo_shift]);
    let mut unaligned_vals = Vec::with_capacity(width as usize);
    for i in 0..width as usize {
        let lo_part = writer.id();
        writer.op(
            OP_SHIFT_RIGHT_LOGICAL,
            &[u32_type, lo_part, words[i], lo_shift],
        );
        let hi_part = writer.id();
        writer.op(
            OP_SHIFT_LEFT_LOGICAL,
            &[u32_type, hi_part, words[i + 1], hi_shift],
        );
        let val = writer.id();
        writer.op(OP_BITWISE_OR, &[u32_type, val, lo_part, hi_part]);
        unaligned_vals.push(val);
    }
    let vec_unaligned = writer.id();
    let mut u_ops = Vec::with_capacity(2 + unaligned_vals.len());
    u_ops.push(ret_type);
    u_ops.push(vec_unaligned);
    u_ops.extend_from_slice(&unaligned_vals);
    writer.op(OP_COMPOSITE_CONSTRUCT, &u_ops);
    writer.op(OP_BRANCH, &[inner_merge]);

    writer.op(OP_LABEL, &[inner_merge]);
    let value = writer.id();
    writer.op(
        OP_PHI,
        &[
            ret_type,
            value,
            vec_aligned,
            aligned_blk,
            vec_unaligned,
            unaligned_blk,
        ],
    );
    writer.op(OP_BRANCH, &[outer_merge]);

    writer.op(OP_LABEL, &[out_blk]);
    writer.op(OP_BRANCH, &[outer_merge]);

    writer.op(OP_LABEL, &[outer_merge]);
    let result = writer.id();
    writer.op(
        OP_PHI,
        &[ret_type, result, value, inner_merge, vec_zero, out_blk],
    );
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `u32 atomic_load(u64 address, bool allowed)`: one guarded Device-scope
/// acquire dword load (`OpAtomicLoad`), or 0 when the caller's guard is false.
///
/// Mirrors [`guarded_load_helper`] with identical bounds/EXEC guards and
/// out-of-range zero result, used for coherent buffer/global loads that decide
/// a wait loop.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_atomic_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    scope: u32,
    semantics: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load, out]);

    writer.op(OP_LABEL, &[load]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let value = writer.id();
    writer.op(
        OP_ATOMIC_LOAD,
        &[u32_type, value, pointer, scope, semantics],
    );
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, value, load, zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `void store(u64 address, u32 value, bool allowed)`: one dword of a raw
/// MUBUF or predicated global store, dropped when the caller's guard is false.
///
/// The write is inside the guarded block, so a lane outside a narrowed EXEC
/// mask (S4c) or an out-of-bounds MUBUF access never touches memory, and the
/// selection does not split the caller's block.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    void_type: u32,
    value_pointer: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let value = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, value]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let store = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, store, merge]);

    writer.op(OP_LABEL, &[store]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    writer.op(OP_STORE, &[pointer, value, MEMORY_ACCESS_ALIGNED, 4]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `u32 global_atomic_load(u64 address, bool allowed)`: one guarded
/// Device-scope acquire dword load (`OpAtomicLoad`) for `global_load_dword*`
/// deciding a wait loop.
///
/// Keeps a single aligned `OpAtomicLoad` fast path when `(address & 3) == 0`;
/// when `address` is unaligned, reads the two 4-byte-aligned dwords straddling
/// `address` via `OpAtomicLoad` and assembles the little-endian bytes so no
/// unaligned 32-bit atomic is ever issued.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn global_atomic_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    three: u32,
    thirty_two: u32,
    four64: u32,
    align_mask64: u32,
    scope: u32,
    semantics: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load_blk = writer.id();
    let out_blk = writer.id();
    let outer_merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[outer_merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load_blk, out_blk]);

    writer.op(OP_LABEL, &[load_blk]);
    let addr32 = writer.id();
    writer.op(OP_U_CONVERT, &[u32_type, addr32, address]);
    let rem = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, rem, addr32, three]);
    let is_aligned = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, is_aligned, rem, zero]);
    let aligned_blk = writer.id();
    let unaligned_blk = writer.id();
    let inner_merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[inner_merge, 0]);
    writer.op(
        OP_BRANCH_CONDITIONAL,
        &[is_aligned, aligned_blk, unaligned_blk],
    );

    writer.op(OP_LABEL, &[aligned_blk]);
    let ptr_aligned = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, ptr_aligned, address]);
    let val_aligned = writer.id();
    writer.op(
        OP_ATOMIC_LOAD,
        &[u32_type, val_aligned, ptr_aligned, scope, semantics],
    );
    writer.op(OP_BRANCH, &[inner_merge]);

    writer.op(OP_LABEL, &[unaligned_blk]);
    let addr0 = writer.id();
    writer.op(OP_BITWISE_AND, &[u64_type, addr0, address, align_mask64]);
    let ptr0 = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, ptr0, addr0]);
    let w0 = writer.id();
    writer.op(OP_ATOMIC_LOAD, &[u32_type, w0, ptr0, scope, semantics]);
    let addr1 = writer.id();
    writer.op(OP_IADD, &[u64_type, addr1, addr0, four64]);
    let ptr1 = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, ptr1, addr1]);
    let w1 = writer.id();
    writer.op(OP_ATOMIC_LOAD, &[u32_type, w1, ptr1, scope, semantics]);
    let lo_shift = writer.id();
    writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, lo_shift, rem, three]);
    let hi_shift = writer.id();
    writer.op(OP_I_SUB, &[u32_type, hi_shift, thirty_two, lo_shift]);
    let lo_part = writer.id();
    writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u32_type, lo_part, w0, lo_shift]);
    let hi_part = writer.id();
    writer.op(OP_SHIFT_LEFT_LOGICAL, &[u32_type, hi_part, w1, hi_shift]);
    let val_unaligned = writer.id();
    writer.op(OP_BITWISE_OR, &[u32_type, val_unaligned, lo_part, hi_part]);
    writer.op(OP_BRANCH, &[inner_merge]);

    writer.op(OP_LABEL, &[inner_merge]);
    let value = writer.id();
    writer.op(
        OP_PHI,
        &[
            u32_type,
            value,
            val_aligned,
            aligned_blk,
            val_unaligned,
            unaligned_blk,
        ],
    );
    writer.op(OP_BRANCH, &[outer_merge]);

    writer.op(OP_LABEL, &[out_blk]);
    writer.op(OP_BRANCH, &[outer_merge]);

    writer.op(OP_LABEL, &[outer_merge]);
    let result = writer.id();
    writer.op(
        OP_PHI,
        &[u32_type, result, value, inner_merge, zero, out_blk],
    );
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `void image_store(u32 slot, uvec2/uvec3 coord, vec4 texel, bool allowed)`:
/// write one texel to RFC 0005 binding 2 inside a guard so inactive lanes
/// (`EXEC == false`) and null/sentinel slot 0 (`slot == 0`) never execute
/// `OpAccessChain`, `OpLoad` or `OpImageWrite`, and the selection never splits
/// the caller's block.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn image_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    coord_type: u32,
    texel_type: u32,
    bool_type: u32,
    void_type: u32,
    image_type: u32,
    element_ptr: u32,
    variable: u32,
    slot_param: u32,
    loaded_image: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, fn_control, function_type],
    );
    let raw_slot = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, raw_slot]);
    let coord = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[coord_type, coord]);
    let texel = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[texel_type, texel]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let store = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, store, merge]);

    writer.op(OP_LABEL, &[store]);
    writer.op(OP_COPY_OBJECT, &[u32_type, slot_param, raw_slot]);
    let element = writer.id();
    writer.op(
        OP_ACCESS_CHAIN,
        &[element_ptr, element, variable, slot_param],
    );
    writer.op(OP_LOAD, &[image_type, loaded_image, element]);
    writer.op(OP_IMAGE_WRITE, &[loaded_image, coord, texel]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `val_type image_atomic(u32 slot, coord, val_type value, [val_type cmp], bool allowed)`:
/// one `R32ui` or `R64ui` storage-image atomic inside an `allowed` guard (`EXEC && slot != 0`),
/// returning the old texel value (or `zero_val` when inactive).
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn image_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    val_type: u32,
    coord_type: u32,
    bool_type: u32,
    element_ptr: u32,
    texel_ptr_type: u32,
    variable: u32,
    slot_param: u32,
    element_id: u32,
    zero_sample: u32,
    zero_val: u32,
    scope: u32,
    semantics: u32,
    spirv_op: u32,
    compare_exchange: bool,
) {
    writer.op(
        OP_FUNCTION,
        &[val_type, function, fn_control, function_type],
    );
    let raw_slot = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, raw_slot]);
    let coord = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[coord_type, coord]);
    let value = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[val_type, value]);
    let compare = compare_exchange.then(|| {
        let id = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[val_type, id]);
        id
    });
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let operate = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, operate, merge]);

    writer.op(OP_LABEL, &[operate]);
    writer.op(OP_COPY_OBJECT, &[u32_type, slot_param, raw_slot]);
    writer.op(
        OP_ACCESS_CHAIN,
        &[element_ptr, element_id, variable, slot_param],
    );
    let texel_ptr = writer.id();
    writer.op(
        OP_IMAGE_TEXEL_POINTER,
        &[texel_ptr_type, texel_ptr, element_id, coord, zero_sample],
    );
    let old = writer.id();
    if let Some(compare) = compare {
        // MIMG image_atomic_cmpswap: vdata[0] is src (value), vdata[1] is cmp.
        writer.op(
            spirv_op,
            &[
                val_type, old, texel_ptr, scope, semantics, semantics, value, compare,
            ],
        );
    } else {
        writer.op(
            spirv_op,
            &[val_type, old, texel_ptr, scope, semantics, value],
        );
    }
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[val_type, result, old, operate, zero_val, entry]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `u32 phys_atomic(u64 address, u32 value[, u32 comparator], bool allowed)`:
/// one 32-bit `PhysicalStorageBuffer` integer atomic inside an `allowed`
/// guard (`EXEC && bounds`), returning the old value (or `0` when inactive).
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn guarded_phys_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    scope: u32,
    semantics: u32,
    atomic: PhysAtomicSpec,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let value = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, value]);
    let compare = atomic.compare_exchange.then(|| {
        let id = writer.id();
        writer.op(OP_FUNCTION_PARAMETER, &[u32_type, id]);
        id
    });
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let operate = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, operate, merge]);

    writer.op(OP_LABEL, &[operate]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let old = writer.id();
    if let Some(compare) = compare {
        // GFX10 MUBUF/GLOBAL *_cmpswap: vdata[0] is src (value), vdata[1] is cmp.
        writer.op(
            atomic.spirv_op,
            &[
                u32_type, old, pointer, scope, semantics, semantics, value, compare,
            ],
        );
    } else {
        writer.op(
            atomic.spirv_op,
            &[u32_type, old, pointer, scope, semantics, value],
        );
    }
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, old, operate, zero, entry]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}
