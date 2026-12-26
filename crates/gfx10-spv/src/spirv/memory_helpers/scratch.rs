use super::super::*;

/// `u32 scratch_load(ptr_func array, u32 index, bool allowed)`: one dword of
/// per-invocation `Function` storage, or `0` when inactive/OOB.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn scratch_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    bool_type: u32,
    array_pointer: u32,
    element_pointer: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let array = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[array_pointer, array]);
    let index = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, index]);
    let allowed = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, allowed]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let load = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[allowed, load, merge]);

    writer.op(OP_LABEL, &[load]);
    let pointer = writer.id();
    writer.op(OP_ACCESS_CHAIN, &[element_pointer, pointer, array, index]);
    let value = writer.id();
    writer.op(
        OP_LOAD,
        &[u32_type, value, pointer, MEMORY_ACCESS_ALIGNED, 4],
    );
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, value, load, zero, entry]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `void scratch_store(ptr_func array, u32 index, u32 value, bool allowed)`:
/// one dword write into per-invocation `Function` storage, dropped when inactive/OOB.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn scratch_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    bool_type: u32,
    void_type: u32,
    array_pointer: u32,
    element_pointer: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, fn_control, function_type],
    );
    let array = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[array_pointer, array]);
    let index = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, index]);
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
    writer.op(OP_ACCESS_CHAIN, &[element_pointer, pointer, array, index]);
    writer.op(OP_STORE, &[pointer, value, MEMORY_ACCESS_ALIGNED, 4]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    writer.op(OP_RETURN, &[]);
    writer.op(OP_FUNCTION_END, &[]);
}
