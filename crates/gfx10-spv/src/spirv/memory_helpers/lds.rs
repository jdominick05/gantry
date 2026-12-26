use super::super::*;
#[cfg(doc)]
use super::guarded_load_helper;
use super::ops::SubwordKind;

/// How an LDS atomic lowers: a single SPIR-V `OpAtomic*` or a Workgroup CAS
/// loop for `ds_rsub[_rtn]_u32`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::spirv) enum LdsAtomicKind {
    Spirv(u32),
    ReverseSub,
}

/// One dword LDS atomic and its lowering kind.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::spirv) struct LdsAtomic {
    /// `OpAtomic*` or Workgroup CAS loop (RFC 0007 section 5.5).
    pub(in crate::spirv) kind: LdsAtomicKind,
    /// `ds_cmpst_*`: the two data operands are `(comparator, value)`, the
    /// GFX10 order, and the SPIR-V opcode takes both.
    pub(in crate::spirv) compare_exchange: bool,
}

/// Data width / operation kind of an LDS instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::spirv) enum LdsKind {
    Dwords(u32),
    Subword(SubwordKind),
    Atomic(LdsAtomic),
}

/// The shape of one S7a/S7b/sweep LDS access.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::spirv) struct LdsAccess {
    /// `ds_write*` rather than `ds_read*`.
    pub(in crate::spirv) store: bool,
    /// `ds_*2*`: two independent addresses from one `vaddr`.
    pub(in crate::spirv) pair: bool,
    /// The pair offset unit in dwords: 1 for `b32`, 2 for `b64`, 64 for
    /// `st64_b32`, 128 for `st64_b64`.
    pub(in crate::spirv) stride: u32,
    pub(in crate::spirv) kind: LdsKind,
    /// `Some(high)` for `ds_{read,write}_*_d16[_hi]`: merges loaded subwords
    /// into half `high` of `vdst` (`false` = low, `true` = high) or shifts
    /// stored data down from the high half of `vdata`.
    pub(in crate::spirv) d16_high: Option<bool>,
}

impl LdsAccess {
    pub(in crate::spirv) const fn atomic(self) -> Option<LdsAtomic> {
        match self.kind {
            LdsKind::Atomic(a) => Some(a),
            LdsKind::Dwords(_) | LdsKind::Subword(_) => None,
        }
    }
}

/// The LDS access form `name` names, or `None` for every other `ds_*` opcode.
///
/// The pair offsets are element-sized units (4/8 bytes, or 256/512 bytes for
/// `st64`), converted here to dword units (1/2/64/128); the single-address
/// immediate is a byte offset (RFC 0007 section 5.3).
pub(in crate::spirv) fn lds_access(name: &str) -> Option<LdsAccess> {
    let plain = |store: bool, dwords: u32| LdsAccess {
        store,
        pair: false,
        stride: 1,
        kind: LdsKind::Dwords(dwords),
        d16_high: None,
    };
    let pair = |store: bool, dwords: u32, stride: u32| LdsAccess {
        store,
        pair: true,
        stride,
        kind: LdsKind::Dwords(dwords),
        d16_high: None,
    };
    let subword = |store: bool, sub: SubwordKind| LdsAccess {
        store,
        pair: false,
        stride: 1,
        kind: LdsKind::Subword(sub),
        d16_high: None,
    };
    let subword_d16 = |store: bool, sub: SubwordKind, high: bool| LdsAccess {
        store,
        pair: false,
        stride: 1,
        kind: LdsKind::Subword(sub),
        d16_high: Some(high),
    };
    let atomic = |op: u32| LdsAccess {
        store: false,
        pair: false,
        stride: 1,
        kind: LdsKind::Atomic(LdsAtomic {
            kind: LdsAtomicKind::Spirv(op),
            compare_exchange: false,
        }),
        d16_high: None,
    };
    match name {
        "ds_read_b32" => Some(plain(false, 1)),
        "ds_write_b32" => Some(plain(true, 1)),
        "ds_read_b64" => Some(plain(false, 2)),
        "ds_write_b64" => Some(plain(true, 2)),
        "ds_read_b96" => Some(plain(false, 3)),
        "ds_write_b96" => Some(plain(true, 3)),
        "ds_read_b128" => Some(plain(false, 4)),
        "ds_write_b128" => Some(plain(true, 4)),
        "ds_read2_b32" => Some(pair(false, 1, 1)),
        "ds_write2_b32" => Some(pair(true, 1, 1)),
        "ds_read2st64_b32" => Some(pair(false, 1, 64)),
        "ds_write2st64_b32" => Some(pair(true, 1, 64)),
        "ds_read2_b64" => Some(pair(false, 2, 2)),
        "ds_write2_b64" => Some(pair(true, 2, 2)),
        "ds_read2st64_b64" => Some(pair(false, 2, 128)),
        "ds_write2st64_b64" => Some(pair(true, 2, 128)),
        "ds_read_u8" => Some(subword(false, SubwordKind::U8)),
        "ds_read_i8" => Some(subword(false, SubwordKind::I8)),
        "ds_read_u16" => Some(subword(false, SubwordKind::U16)),
        "ds_read_i16" => Some(subword(false, SubwordKind::I16)),
        "ds_write_b8" => Some(subword(true, SubwordKind::U8)),
        "ds_write_b16" => Some(subword(true, SubwordKind::U16)),
        "ds_read_u8_d16" => Some(subword_d16(false, SubwordKind::U8, false)),
        "ds_read_u8_d16_hi" => Some(subword_d16(false, SubwordKind::U8, true)),
        "ds_read_i8_d16" => Some(subword_d16(false, SubwordKind::I8, false)),
        "ds_read_i8_d16_hi" => Some(subword_d16(false, SubwordKind::I8, true)),
        "ds_read_u16_d16" => Some(subword_d16(false, SubwordKind::U16, false)),
        "ds_read_u16_d16_hi" => Some(subword_d16(false, SubwordKind::U16, true)),
        "ds_write_b8_d16_hi" => Some(subword_d16(true, SubwordKind::U8, true)),
        "ds_write_b16_d16_hi" => Some(subword_d16(true, SubwordKind::U16, true)),
        // RFC 0007 section 5.5: the 32-bit integer family. Increment and
        // decrement are deliberately absent (the DATA operand is a wrap limit,
        // not a step); the body refuses them by name before this table.
        "ds_add_u32" | "ds_add_rtn_u32" => Some(atomic(OP_ATOMIC_I_ADD)),
        "ds_sub_u32" | "ds_sub_rtn_u32" => Some(atomic(OP_ATOMIC_I_SUB)),
        "ds_rsub_u32" | "ds_rsub_rtn_u32" => Some(LdsAccess {
            store: false,
            pair: false,
            stride: 1,
            kind: LdsKind::Atomic(LdsAtomic {
                kind: LdsAtomicKind::ReverseSub,
                compare_exchange: false,
            }),
            d16_high: None,
        }),
        "ds_wrxchg_rtn_b32" => Some(atomic(OP_ATOMIC_EXCHANGE)),
        "ds_min_i32" | "ds_min_rtn_i32" => Some(atomic(OP_ATOMIC_S_MIN)),
        "ds_max_i32" | "ds_max_rtn_i32" => Some(atomic(OP_ATOMIC_S_MAX)),
        "ds_min_u32" | "ds_min_rtn_u32" => Some(atomic(OP_ATOMIC_U_MIN)),
        "ds_max_u32" | "ds_max_rtn_u32" => Some(atomic(OP_ATOMIC_U_MAX)),
        "ds_and_b32" | "ds_and_rtn_b32" => Some(atomic(OP_ATOMIC_AND)),
        "ds_or_b32" | "ds_or_rtn_b32" => Some(atomic(OP_ATOMIC_OR)),
        "ds_xor_b32" | "ds_xor_rtn_b32" => Some(atomic(OP_ATOMIC_XOR)),
        "ds_cmpst_b32" | "ds_cmpst_rtn_b32" => Some(LdsAccess {
            store: false,
            pair: false,
            stride: 1,
            kind: LdsKind::Atomic(LdsAtomic {
                kind: LdsAtomicKind::Spirv(OP_ATOMIC_COMPARE_EXCHANGE),
                compare_exchange: true,
            }),
            d16_high: None,
        }),
        _ => None,
    }
}

/// Whether `name` is one of the 6 LDS `d16` subword reads, which preserve the
/// untouched 16-bit half of `vdst`.
pub(in crate::spirv) fn lds_d16_read(name: &str) -> bool {
    lds_access(name).is_some_and(|access| !access.store && access.d16_high.is_some())
}

/// Whether `program` contains any LDS `d16` subword read.
pub(in crate::spirv) fn program_uses_lds_d16_read(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .any(|block| block.insts.iter().any(|inst| lds_d16_read(inst.name())))
}

/// Whether `name` is one of the DS wave-shuffle instructions (`ds_swizzle_b32`,
/// `ds_bpermute_b32`), which operate purely on subgroup registers and require
/// no LDS allocation (and are valid in both compute and graphics stages).
pub(in crate::spirv) fn is_ds_wave_shuffle(name: &str) -> bool {
    matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32")
}

/// Whether `name` is one of S7b's M0-indexed forms: `true` for a write, false
/// for a read. The encoding has no `vaddr`; the byte address is
/// `M0 + 4 * lane + immediate` (RFC 0007 section 5.3).
///
/// There is no pair add-tid form in GFX10: the x2 encodings take one `vaddr`
/// and two element offsets and have no M0 field, so they stay plain S7a
/// accesses.
pub(in crate::spirv) fn lds_addtid(name: &str) -> Option<bool> {
    match name {
        "ds_read_addtid_b32" => Some(false),
        "ds_write_addtid_b32" => Some(true),
        _ => None,
    }
}

/// Whether `name` touches the Workgroup array: an S7a load/store, an S7b
/// atomic or an add-tid access. `ds_nop` and the refused families are not.
pub(in crate::spirv) fn is_lds(name: &str) -> bool {
    lds_access(name).is_some() || lds_addtid(name).is_some()
}

/// `u32 load(u32 index, bool allowed)`: one `Workgroup` dword, or 0 when the
/// caller's guard is false.
///
/// The access chain and the load sit inside the guarded block, so a lane
/// outside EXEC or an index at or past the array's length reads nothing
/// (RFC 0007 section 5.3). The caller already selected a safe index, so the
/// chain itself is always in bounds; the load is never issued out of range.
///
/// Like [`guarded_load_helper`], this is a function so its selection does not
/// split the IR block whose successor phis name. `array` is the module-scope
/// array variable (a pointer to the array) and `element_pointer` is
/// `OpTypePointer Workgroup %uint`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn lds_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    bool_type: u32,
    element_pointer: u32,
    array: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let index = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, index]);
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
    writer.op(OP_ACCESS_CHAIN, &[element_pointer, pointer, array, index]);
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

/// `void store(u32 index, u32 value, bool allowed)`: one `Workgroup` dword,
/// dropped when the caller's guard is false.
///
/// The write is inside the guarded block, so a lane outside a narrowed EXEC
/// mask or an index at or past the array's length records nothing.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn lds_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    bool_type: u32,
    void_type: u32,
    element_pointer: u32,
    array: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, fn_control, function_type],
    );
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

/// `u32 atomic(u32 index, u32 value[, u32 comparator], bool allowed)`: one
/// `Workgroup` dword atomic, or 0 when the caller's guard is false.
///
/// The atomic sits inside the guarded block, so a lane outside EXEC or an
/// index at or past the array's length performs no atomic at all (RFC 0007
/// section 5.5). The operator is the SPIR-V opcode the table names; the
/// compare-exchange form takes the GFX10 `(comparator, value)` order, with
/// `value` first in the call's parameter list because the console's DATA1 is
/// the new value. Both memory-semantics operands are Relaxed|WorkgroupMemory:
/// the `s_barrier` is the one ordering point.
///
/// A no-return console form still calls this helper and discards the result;
/// the helper always returns the old value so the return form can write it
/// through `finish_vector`.
#[allow(clippy::too_many_arguments)]
pub(in crate::spirv) fn lds_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    fn_control: u32,
    u32_type: u32,
    bool_type: u32,
    element_pointer: u32,
    array: u32,
    zero: u32,
    scope: u32,
    semantics: u32,
    atomic: LdsAtomic,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, fn_control, function_type],
    );
    let index = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, index]);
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
    writer.op(OP_ACCESS_CHAIN, &[element_pointer, pointer, array, index]);
    let (old, exit_block) = match atomic.kind {
        LdsAtomicKind::ReverseSub => {
            let init = writer.id();
            writer.op(OP_ATOMIC_LOAD, &[u32_type, init, pointer, scope, semantics]);
            let hdr = writer.id();
            let cont = writer.id();
            let loop_merge = writer.id();
            writer.op(OP_BRANCH, &[hdr]);

            writer.op(OP_LABEL, &[hdr]);
            let expected = writer.id();
            let actual = writer.id();
            writer.op(OP_PHI, &[u32_type, expected, init, operate, actual, cont]);
            let next = writer.id();
            writer.op(OP_I_SUB, &[u32_type, next, value, expected]);
            writer.op(
                OP_ATOMIC_COMPARE_EXCHANGE,
                &[
                    u32_type, actual, pointer, scope, semantics, semantics, next, expected,
                ],
            );
            let done = writer.id();
            writer.op(OP_I_EQUAL, &[bool_type, done, actual, expected]);
            writer.op(OP_LOOP_MERGE, &[loop_merge, cont, 0]);
            writer.op(OP_BRANCH_CONDITIONAL, &[done, loop_merge, cont]);

            writer.op(OP_LABEL, &[cont]);
            writer.op(OP_BRANCH, &[hdr]);

            writer.op(OP_LABEL, &[loop_merge]);
            (actual, loop_merge)
        }
        LdsAtomicKind::Spirv(op) => {
            let old = writer.id();
            if let Some(compare) = compare {
                // OpAtomicCompareExchange: result type, result, pointer, scope,
                // equal semantics, unequal semantics, value, comparator (SPIR-V
                // section 3.32.7). GFX10's DATA1 is the swap value, DATA0 the
                // comparator.
                writer.op(
                    op,
                    &[
                        u32_type, old, pointer, scope, semantics, semantics, value, compare,
                    ],
                );
            } else {
                writer.op(op, &[u32_type, old, pointer, scope, semantics, value]);
            }
            (old, operate)
        }
    };
    writer.op(OP_BRANCH, &[merge]);

    writer.op(OP_LABEL, &[merge]);
    let result = writer.id();
    writer.op(OP_PHI, &[u32_type, result, old, exit_block, zero, entry]);
    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}
