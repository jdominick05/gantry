use super::super::*;

/// A canonical 48-bit V# address lies in either the low half
/// (`0x0000_0000_0000_0000..=0x0000_7FFF_FFFF_FFFF`) or the sign-extended high
/// half (`0xFFFF_8000_0000_0000..=0xFFFF_FFFF_FFFF_FFFF`). Each half spans
/// `2^47` bytes; `(base ^ address) < VSHARP_HALF_LIMIT` holds iff `address`
/// stayed in `base`'s canonical half without entering the VA hole.
pub(in crate::spirv) const VSHARP_HALF_LIMIT: u64 = 1 << 47;

/// The number of consecutive dwords a `s_buffer_load_dword*` writes, or 0 for
/// any other opcode.
pub(in crate::spirv) fn buffer_load_dwords(name: &str) -> u32 {
    match name {
        "s_buffer_load_dword" => 1,
        "s_buffer_load_dwordx2" => 2,
        "s_buffer_load_dwordx4" => 4,
        "s_buffer_load_dwordx8" => 8,
        "s_buffer_load_dwordx16" => 16,
        _ => 0,
    }
}

/// Raw byte offset checked by `buffer_load_helper` for dword `i` of an
/// `s_buffer_load_dword*`.
///
/// A negative immediate is always out of bounds for every dword: dword 0 keeps
/// the sign-extended `i64` bit pattern (`0xFFFF_FFFF_FFE0_0000..`, always
/// above any `u32 * 0x3FFF` structured limit), while dwords `i >= 1` clamp to
/// `u64::MAX` instead of wrapping past zero into in-bounds offsets.
pub(in crate::spirv) fn s_buffer_dword_offset(immediate: i32, i: u32) -> u64 {
    if immediate < 0 {
        if i == 0 {
            i64::from(immediate) as u64
        } else {
            u64::MAX
        }
    } else {
        u64::from(immediate as u32) + 4 * u64::from(i)
    }
}

/// `u32 load(u64 address, u64 offset, u64 end)`: one dword of a buffer
/// descriptor, or 0 when `offset >= end`.
///
/// `end` is the first byte offset the instruction may not read. The caller
/// works it out once for all its dwords (`StageEmit::smem_buffer_end`): 0 for
/// a base of 0, else the descriptor's byte size, cut at the end of the base's
/// canonical 48-bit half.
///
/// The ISA (GCN3 §7.4, scalar memory) performs the bounds check per dword and
/// does not perform the access for any dword that is out of range, so the load
/// is inside the guarded block rather than selected after an unconditional
/// one: a null descriptor's base is never dereferenced. `offset` is the raw
/// sign-extended 21-bit immediate (plus 4 per dword) in `u64`, so a negative
/// immediate reads as a huge unsigned offset and is out of bounds, and a size
/// that is not a multiple of 4 can put an unaligned offset out of bounds even
/// though its aligned address is below the size.
///
/// This lives in its own function because an inline selection would split the
/// caller's SPIR-V block, and the plan's successor phis name that block.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn buffer_load_helper(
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
    let offset = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, offset]);
    let end = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, end]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let allowed = writer.id();
    writer.op(OP_U_LESS_THAN, &[bool_type, allowed, offset, end]);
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

/// `u32 atomic_load(u64 address, u64 offset, u64 end)`: one Device-scope
/// acquire dword load (`OpAtomicLoad`) of a scalar buffer descriptor, or 0
/// when `offset >= end`.
///
/// Mirrors [`buffer_load_helper`] for coherent `s_buffer_load_dword*` that
/// decide a wait loop.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn buffer_atomic_load_helper(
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
    let offset = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, offset]);
    let end = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, end]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let allowed = writer.id();
    writer.op(OP_U_LESS_THAN, &[bool_type, allowed, offset, end]);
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

/// Shared module-level helper computing the MUBUF byte offset (linear or
/// swizzled) for `runtime_buffer_address`:
/// `u64 mubuf_byte_off(u32 word3, u64 stride64, u64 vindex64, u64 in_elem, bool swizzle_en)`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn mubuf_byte_off_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    c3_u32: u32,
    c21_u32: u32,
    c1_u64: u32,
    c2_u64: u32,
    c3_u64: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u64_type, function, fn_control, function_type],
    );
    let word3 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, word3]);
    let stride64 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, stride64]);
    let vindex64 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, vindex64]);
    let in_elem = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, in_elem]);
    let swizzle_en = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, swizzle_en]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);

    let idx_stride_raw = writer.id();
    writer.op(
        OP_SHIFT_RIGHT_LOGICAL,
        &[u32_type, idx_stride_raw, word3, c21_u32],
    );
    let idx_stride_code = writer.id();
    writer.op(
        OP_BITWISE_AND,
        &[u32_type, idx_stride_code, idx_stride_raw, c3_u32],
    );
    let idx_stride_shift32 = writer.id();
    writer.op(
        OP_IADD,
        &[u32_type, idx_stride_shift32, idx_stride_code, c3_u32],
    );
    let idx_stride_shift64 = writer.id();
    writer.op(
        OP_U_CONVERT,
        &[u64_type, idx_stride_shift64, idx_stride_shift32],
    );
    let idx_stride64 = writer.id();
    writer.op(
        OP_SHIFT_LEFT_LOGICAL,
        &[u64_type, idx_stride64, c1_u64, idx_stride_shift64],
    );
    let idx_stride_mask64 = writer.id();
    writer.op(
        OP_I_SUB,
        &[u64_type, idx_stride_mask64, idx_stride64, c1_u64],
    );
    let index_msb = writer.id();
    writer.op(
        OP_SHIFT_RIGHT_LOGICAL,
        &[u64_type, index_msb, vindex64, idx_stride_shift64],
    );
    let index_lsb = writer.id();
    writer.op(
        OP_BITWISE_AND,
        &[u64_type, index_lsb, vindex64, idx_stride_mask64],
    );
    let index_lsb_bytes = writer.id();
    writer.op(
        OP_SHIFT_LEFT_LOGICAL,
        &[u64_type, index_lsb_bytes, index_lsb, c2_u64],
    );
    let index_msb_stride = writer.id();
    writer.op(OP_IMUL, &[u64_type, index_msb_stride, index_msb, stride64]);
    let elem_off = writer.id();
    writer.op(OP_IMUL, &[u64_type, elem_off, vindex64, stride64]);
    let linear = writer.id();
    writer.op(OP_IADD, &[u64_type, linear, elem_off, in_elem]);

    let off_msb = writer.id();
    writer.op(
        OP_SHIFT_RIGHT_LOGICAL,
        &[u64_type, off_msb, in_elem, c2_u64],
    );
    let off_msb_bytes = writer.id();
    writer.op(
        OP_SHIFT_LEFT_LOGICAL,
        &[u64_type, off_msb_bytes, off_msb, c2_u64],
    );
    let off_lsb = writer.id();
    writer.op(OP_BITWISE_AND, &[u64_type, off_lsb, in_elem, c3_u64]);
    let tile_row = writer.id();
    writer.op(
        OP_IADD,
        &[u64_type, tile_row, index_msb_stride, off_msb_bytes],
    );
    let outer = writer.id();
    writer.op(
        OP_SHIFT_LEFT_LOGICAL,
        &[u64_type, outer, tile_row, idx_stride_shift64],
    );
    let inner = writer.id();
    writer.op(OP_IADD, &[u64_type, inner, index_lsb_bytes, off_lsb]);
    let swizzled = writer.id();
    writer.op(OP_IADD, &[u64_type, swizzled, outer, inner]);
    let result = writer.id();
    writer.op(OP_SELECT, &[u64_type, result, swizzle_en, swizzled, linear]);

    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Shared module-level helper computing the full MUBUF/typed-buffer bounds and
/// canonical-address check:
/// `bool mubuf_bounds(u32 size, u32 word3, u32 stride, u64 vindex64,
///                    u64 in_elem_off64, u64 byte_off64, u64 address,
///                    u64 base_address, u64 access, u64 soffset64)`.
///
/// Passing `soffset64 = 0` is algebraically identical to omitting `soffset`
/// (`raw_end + 0 == raw_end`) across all raw and structured `OOB_SELECT` modes.
///
/// A `base_address` of 0 is out of bounds in every mode, so a load through it
/// returns 0 and a store or atomic does nothing: D3D12 defines a null root view
/// that way, and the record count alone does not show that nothing is bound.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn mubuf_bounds_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    zero: u32,
    one: u32,
    two: u32,
    three: u32,
    c28: u32,
    one64: u32,
    half_limit64: u32,
    zero64: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[bool_type, function, fn_control, function_type],
    );
    let size = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, size]);
    let word3 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, word3]);
    let stride = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, stride]);
    let vindex64 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, vindex64]);
    let in_elem_off64 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, in_elem_off64]);
    let byte_off64 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, byte_off64]);
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let base_address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, base_address]);
    let access = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, access]);
    let soffset64 = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, soffset64]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);

    let oob_shifted = writer.id();
    writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u32_type, oob_shifted, word3, c28]);
    let oob_select = writer.id();
    writer.op(OP_BITWISE_AND, &[u32_type, oob_select, oob_shifted, three]);
    let num_records64 = writer.id();
    writer.op(OP_U_CONVERT, &[u64_type, num_records64, size]);
    let stride64 = writer.id();
    writer.op(OP_U_CONVERT, &[u64_type, stride64, stride]);
    let raw_end = writer.id();
    writer.op(OP_IADD, &[u64_type, raw_end, byte_off64, access]);
    let nonzero_records = writer.id();
    writer.op(OP_I_NOT_EQUAL, &[bool_type, nonzero_records, size, zero]);
    let index_ok = writer.id();
    writer.op(
        OP_U_LESS_THAN,
        &[bool_type, index_ok, vindex64, num_records64],
    );
    let in_elem_end = writer.id();
    writer.op(OP_IADD, &[u64_type, in_elem_end, in_elem_off64, access]);
    let in_elem_ok = writer.id();
    writer.op(
        OP_U_LESS_THAN_EQUAL,
        &[bool_type, in_elem_ok, in_elem_end, stride64],
    );
    let struct0_ok = writer.id();
    writer.op(
        OP_LOGICAL_AND,
        &[bool_type, struct0_ok, index_ok, in_elem_ok],
    );
    let is_oob_0 = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, is_oob_0, oob_select, zero]);
    let is_oob_1 = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, is_oob_1, oob_select, one]);
    let is_oob_2 = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, is_oob_2, oob_select, two]);

    let raw_ok = writer.id();
    writer.op(
        OP_U_LESS_THAN_EQUAL,
        &[bool_type, raw_ok, raw_end, num_records64],
    );
    let struct_2_or_3 = writer.id();
    writer.op(
        OP_SELECT,
        &[bool_type, struct_2_or_3, is_oob_2, nonzero_records, raw_ok],
    );
    let struct_1_to_3 = writer.id();
    writer.op(
        OP_SELECT,
        &[bool_type, struct_1_to_3, is_oob_1, index_ok, struct_2_or_3],
    );
    let struct_bounds = writer.id();
    writer.op(
        OP_SELECT,
        &[
            bool_type,
            struct_bounds,
            is_oob_0,
            struct0_ok,
            struct_1_to_3,
        ],
    );
    let raw = writer.id();
    writer.op(OP_I_EQUAL, &[bool_type, raw, stride, zero]);

    // Raw modes 0/1/3 include soffset64; raw mode 2 and structured modes do not.
    let soff_end = writer.id();
    writer.op(OP_IADD, &[u64_type, soff_end, raw_end, soffset64]);
    let raw_ok_soff = writer.id();
    writer.op(
        OP_U_LESS_THAN_EQUAL,
        &[bool_type, raw_ok_soff, soff_end, num_records64],
    );
    let raw_with_soff = writer.id();
    writer.op(
        OP_SELECT,
        &[
            bool_type,
            raw_with_soff,
            is_oob_2,
            nonzero_records,
            raw_ok_soff,
        ],
    );
    let bounds_ok = writer.id();
    writer.op(
        OP_SELECT,
        &[bool_type, bounds_ok, raw, raw_with_soff, struct_bounds],
    );

    let no_wrap = writer.id();
    writer.op(
        OP_U_GREATER_THAN_EQUAL,
        &[bool_type, no_wrap, address, base_address],
    );
    let access_last = writer.id();
    writer.op(OP_I_SUB, &[u64_type, access_last, access, one64]);
    let last_byte = writer.id();
    writer.op(OP_IADD, &[u64_type, last_byte, address, access_last]);
    let end_no_wrap = writer.id();
    writer.op(
        OP_U_GREATER_THAN_EQUAL,
        &[bool_type, end_no_wrap, last_byte, address],
    );
    let end_xor = writer.id();
    writer.op(
        OP_BITWISE_XOR,
        &[u64_type, end_xor, base_address, last_byte],
    );
    let end_in_width = writer.id();
    writer.op(
        OP_U_LESS_THAN,
        &[bool_type, end_in_width, end_xor, half_limit64],
    );
    let in_width = writer.id();
    writer.op(
        OP_LOGICAL_AND,
        &[bool_type, in_width, end_no_wrap, end_in_width],
    );
    let space_ok = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, space_ok, no_wrap, in_width]);
    let type_ok = writer.id();
    writer.op(
        OP_U_LESS_THAN_EQUAL,
        &[bool_type, type_ok, oob_shifted, three],
    );
    let bound = writer.id();
    writer.op(OP_I_NOT_EQUAL, &[bool_type, bound, base_address, zero64]);
    let valid_desc = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, valid_desc, bound, type_ok]);
    let based = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, based, space_ok, valid_desc]);
    let in_bounds = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, in_bounds, bounds_ok, based]);

    writer.op(OP_RETURN_VALUE, &[in_bounds]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Shared module-level helper for one bounds-guarded dword read from a
/// descriptor heap root (RFC 0013 §7.2):
/// `u32 heap_load_dword(u64 heap, u64 offset, u64 available, bool in_range, u64 step, bool heap_valid)`.
///
/// The outer `OpSelectionMerge` + `OpBranchConditional(heap_valid, load, out)`
/// branches only on the wave-uniform push-constant predicate
/// `heap_valid = (heap != 0) && (size >= 4)`, skipping the physical load
/// completely for zeroed or empty heap fields so address 0 is never
/// dereferenced.
///
/// Inside `load`, the per-dword bounds and wrap check
/// (`allowed = in_range && available >= step + 4 && target >= heap`) is kept
/// branchless via `address = OpSelect(allowed, target, heap)` feeding
/// `OpConvertUToPtr` + `OpLoad` and `val = OpSelect(allowed, loaded, zero)`.
/// Keeping `allowed` out of any branch condition prevents NIR/LLVM from
/// simplifying `OpSelect(allowed, target, heap)` into bare `target` and
/// lowering a divergent branch into a Lavapipe 25.2.8 / LLVM 20.1.2 masked
/// vector load that faults on unmapped out-of-range lanes (`index = 0x07FF_FFFF`).
/// Zero-base safety under Lavapipe relies on `heap_valid` being wave-uniform so
/// the outer branch skips `load` for the whole wave when `heap == 0`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn smem_heap_load_dword_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    four64: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let heap = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, heap]);
    let offset = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, offset]);
    let available = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, available]);
    let in_range = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, in_range]);
    let step = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, step]);
    let heap_valid = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, heap_valid]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);

    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[heap_valid, load, out]);

    writer.op(OP_LABEL, &[load]);
    let end = writer.id();
    writer.op(OP_IADD, &[u64_type, end, step, four64]);
    let fits = writer.id();
    writer.op(OP_U_GREATER_THAN_EQUAL, &[bool_type, fits, available, end]);
    let ok = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, ok, in_range, fits]);
    let displaced = writer.id();
    writer.op(OP_IADD, &[u64_type, displaced, offset, step]);
    let target = writer.id();
    writer.op(OP_IADD, &[u64_type, target, heap, displaced]);
    let no_wrap = writer.id();
    writer.op(OP_U_GREATER_THAN_EQUAL, &[bool_type, no_wrap, target, heap]);
    let allowed = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, allowed, ok, no_wrap]);
    let address = writer.id();
    writer.op(OP_SELECT, &[u64_type, address, allowed, target, heap]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let loaded = writer.id();
    writer.op(
        OP_LOAD,
        &[u32_type, loaded, pointer, MEMORY_ACCESS_ALIGNED, 4],
    );
    let val = writer.id();
    writer.op(OP_SELECT, &[u32_type, val, allowed, loaded, zero]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, val, load, zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Device-scope acquire `OpAtomicLoad` variant of
/// [`smem_heap_load_dword_helper`] for coherent descriptor-heap `s_load_dword*`
/// that decide a wait loop.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn smem_heap_atomic_load_dword_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    four64: u32,
    scope: u32,
    semantics: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let heap = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, heap]);
    let offset = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, offset]);
    let available = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, available]);
    let in_range = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, in_range]);
    let step = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, step]);
    let heap_valid = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[bool_type, heap_valid]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);

    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[heap_valid, load, out]);

    writer.op(OP_LABEL, &[load]);
    let end = writer.id();
    writer.op(OP_IADD, &[u64_type, end, step, four64]);
    let fits = writer.id();
    writer.op(OP_U_GREATER_THAN_EQUAL, &[bool_type, fits, available, end]);
    let ok = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, ok, in_range, fits]);
    let displaced = writer.id();
    writer.op(OP_IADD, &[u64_type, displaced, offset, step]);
    let target = writer.id();
    writer.op(OP_IADD, &[u64_type, target, heap, displaced]);
    let no_wrap = writer.id();
    writer.op(OP_U_GREATER_THAN_EQUAL, &[bool_type, no_wrap, target, heap]);
    let allowed = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, allowed, ok, no_wrap]);
    let address = writer.id();
    writer.op(OP_SELECT, &[u64_type, address, allowed, target, heap]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let loaded = writer.id();
    writer.op(
        OP_ATOMIC_LOAD,
        &[u32_type, loaded, pointer, scope, semantics],
    );
    let val = writer.id();
    writer.op(OP_SELECT, &[u32_type, val, allowed, loaded, zero]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, val, load, zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// `uvec4 smem_load_x4(u64 address)`: one 4-dword raw scalar memory load
/// (`OpLoad v4uint Aligned 4`), or `uvec4(0)` when `address == 0`.
///
/// Only non-wait-guarded raw `s_load_dwordx4` calls this helper; coherent loads
/// that decide a wait loop stay on per-dword `OpAtomicLoad`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn smem_load_x4_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    uvec4_type: u32,
    u64_type: u32,
    bool_type: u32,
    uvec4_pointer: u32,
    zero64: u32,
    uvec4_zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[uvec4_type, function, fn_control, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let nonzero = writer.id();
    writer.op(OP_I_NOT_EQUAL, &[bool_type, nonzero, address, zero64]);
    let load = writer.id();
    let out = writer.id();
    let merge = writer.id();
    writer.op(OP_SELECTION_MERGE, &[merge, 0]);
    writer.op(OP_BRANCH_CONDITIONAL, &[nonzero, load, out]);

    writer.op(OP_LABEL, &[load]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[uvec4_pointer, pointer, address]);
    let loaded = writer.id();
    writer.op(
        OP_LOAD,
        &[uvec4_type, loaded, pointer, MEMORY_ACCESS_ALIGNED, 4],
    );
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[out]);
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[uvec4_type, result, loaded, load, uvec4_zero, out]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}
