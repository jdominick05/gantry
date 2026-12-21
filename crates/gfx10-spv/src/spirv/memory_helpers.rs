use super::*;

/// The console's per-workgroup LDS cap (RFC 0007 section 3.1): 64 KiB. The
/// Workgroup array is sized from the program's allocation, not guessed.
pub(super) const LDS_MAX_BYTES: u32 = 64 * 1024;

/// Maximum private per-invocation scratch allocation: 64 KiB.
pub(super) const SCRATCH_MAX_BYTES: u32 = 64 * 1024;

/// Sub-dword access width and signedness.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubwordKind {
    U8,
    I8,
    U16,
    I16,
}

impl SubwordKind {
    pub(super) const fn is_16bit(self) -> bool {
        matches!(self, Self::U16 | Self::I16)
    }

    pub(super) const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16)
    }

    pub(super) const fn bytes(self) -> u32 {
        if self.is_16bit() { 2 } else { 1 }
    }

    pub(super) const fn index(self) -> usize {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::U16 => 2,
            Self::I16 => 3,
        }
    }
}

/// 32-bit integer atomic operation on physical storage (`buffer_atomic_*` /
/// `global_atomic_*`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PhysAtomicSpec {
    pub(super) spirv_op: u32,
    pub(super) compare_exchange: bool,
}

pub(super) fn parse_phys_atomic(suffix: &str) -> Option<PhysAtomicSpec> {
    let op = match suffix {
        "swap" => OP_ATOMIC_EXCHANGE,
        "cmpswap" => {
            return Some(PhysAtomicSpec {
                spirv_op: OP_ATOMIC_COMPARE_EXCHANGE,
                compare_exchange: true,
            });
        }
        "add" => OP_ATOMIC_I_ADD,
        "sub" => OP_ATOMIC_I_SUB,
        "smin" => OP_ATOMIC_S_MIN,
        "umin" => OP_ATOMIC_U_MIN,
        "smax" => OP_ATOMIC_S_MAX,
        "umax" => OP_ATOMIC_U_MAX,
        "and" => OP_ATOMIC_AND,
        "or" => OP_ATOMIC_OR,
        "xor" => OP_ATOMIC_XOR,
        _ => return None,
    };
    Some(PhysAtomicSpec {
        spirv_op: op,
        compare_exchange: false,
    })
}

/// Classified MUBUF memory operation (`buffer_load_*`, `buffer_store_*`,
/// `buffer_atomic_*`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MubufOp {
    LoadDwords(u32),
    StoreDwords(u32),
    LoadSubword(SubwordKind),
    StoreSubword { is_16bit: bool },
    LoadSubwordD16 { kind: SubwordKind, high: bool },
    StoreSubwordD16 { is_16bit: bool },
    Atomic(PhysAtomicSpec),
}

impl MubufOp {
    pub(super) const fn access_bytes(self) -> u32 {
        match self {
            Self::LoadDwords(d) | Self::StoreDwords(d) => 4 * d,
            Self::LoadSubword(k) | Self::LoadSubwordD16 { kind: k, .. } => k.bytes(),
            Self::StoreSubword { is_16bit } | Self::StoreSubwordD16 { is_16bit } => {
                if is_16bit {
                    2
                } else {
                    1
                }
            }
            Self::Atomic(_) => 4,
        }
    }

    pub(super) const fn is_byte_addressed(self) -> bool {
        matches!(
            self,
            Self::LoadSubword(_)
                | Self::StoreSubword { .. }
                | Self::LoadSubwordD16 { .. }
                | Self::StoreSubwordD16 { .. }
        )
    }
}

pub(super) fn parse_mubuf(name: &str) -> Option<MubufOp> {
    match name {
        "buffer_load_dword" => Some(MubufOp::LoadDwords(1)),
        "buffer_load_dwordx2" => Some(MubufOp::LoadDwords(2)),
        "buffer_load_dwordx3" => Some(MubufOp::LoadDwords(3)),
        "buffer_load_dwordx4" => Some(MubufOp::LoadDwords(4)),
        "buffer_store_dword" => Some(MubufOp::StoreDwords(1)),
        "buffer_store_dwordx2" => Some(MubufOp::StoreDwords(2)),
        "buffer_store_dwordx3" => Some(MubufOp::StoreDwords(3)),
        "buffer_store_dwordx4" => Some(MubufOp::StoreDwords(4)),
        "buffer_load_ubyte" => Some(MubufOp::LoadSubword(SubwordKind::U8)),
        "buffer_load_sbyte" => Some(MubufOp::LoadSubword(SubwordKind::I8)),
        "buffer_load_ushort" => Some(MubufOp::LoadSubword(SubwordKind::U16)),
        "buffer_load_sshort" => Some(MubufOp::LoadSubword(SubwordKind::I16)),
        "buffer_load_ubyte_d16" => Some(MubufOp::LoadSubwordD16 {
            kind: SubwordKind::U8,
            high: false,
        }),
        "buffer_load_ubyte_d16_hi" => Some(MubufOp::LoadSubwordD16 {
            kind: SubwordKind::U8,
            high: true,
        }),
        "buffer_load_sbyte_d16" => Some(MubufOp::LoadSubwordD16 {
            kind: SubwordKind::I8,
            high: false,
        }),
        "buffer_load_sbyte_d16_hi" => Some(MubufOp::LoadSubwordD16 {
            kind: SubwordKind::I8,
            high: true,
        }),
        "buffer_load_short_d16" => Some(MubufOp::LoadSubwordD16 {
            kind: SubwordKind::U16,
            high: false,
        }),
        "buffer_load_short_d16_hi" => Some(MubufOp::LoadSubwordD16 {
            kind: SubwordKind::U16,
            high: true,
        }),
        "buffer_store_byte" => Some(MubufOp::StoreSubword { is_16bit: false }),
        "buffer_store_short" => Some(MubufOp::StoreSubword { is_16bit: true }),
        "buffer_store_byte_d16_hi" => Some(MubufOp::StoreSubwordD16 { is_16bit: false }),
        "buffer_store_short_d16_hi" => Some(MubufOp::StoreSubwordD16 { is_16bit: true }),
        _ => name
            .strip_prefix("buffer_atomic_")
            .and_then(parse_phys_atomic)
            .map(MubufOp::Atomic),
    }
}

/// Classified GLOBAL memory operation (`global_load_*`, `global_store_*`,
/// `global_atomic_*`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GlobalOp {
    LoadDwords(u32),
    StoreDwords(u32),
    LoadSubword(SubwordKind),
    StoreSubword { is_16bit: bool },
    Atomic(PhysAtomicSpec),
}

pub(super) fn parse_global(name: &str) -> Option<GlobalOp> {
    match name {
        "global_load_dword" => Some(GlobalOp::LoadDwords(1)),
        "global_load_dwordx2" => Some(GlobalOp::LoadDwords(2)),
        "global_load_dwordx3" => Some(GlobalOp::LoadDwords(3)),
        "global_load_dwordx4" => Some(GlobalOp::LoadDwords(4)),
        "global_store_dword" => Some(GlobalOp::StoreDwords(1)),
        "global_store_dwordx2" => Some(GlobalOp::StoreDwords(2)),
        "global_store_dwordx3" => Some(GlobalOp::StoreDwords(3)),
        "global_store_dwordx4" => Some(GlobalOp::StoreDwords(4)),
        "global_load_ubyte" => Some(GlobalOp::LoadSubword(SubwordKind::U8)),
        "global_load_sbyte" => Some(GlobalOp::LoadSubword(SubwordKind::I8)),
        "global_load_ushort" => Some(GlobalOp::LoadSubword(SubwordKind::U16)),
        "global_load_sshort" => Some(GlobalOp::LoadSubword(SubwordKind::I16)),
        "global_store_byte" => Some(GlobalOp::StoreSubword { is_16bit: false }),
        "global_store_short" => Some(GlobalOp::StoreSubword { is_16bit: true }),
        _ => name
            .strip_prefix("global_atomic_")
            .and_then(parse_phys_atomic)
            .map(GlobalOp::Atomic),
    }
}

/// Classified SCRATCH memory operation (`scratch_load_*`, `scratch_store_*`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScratchOp {
    LoadDwords(u32),
    StoreDwords(u32),
    LoadSubword(SubwordKind),
    StoreSubword { is_16bit: bool },
}

impl ScratchOp {
    pub(super) const fn access_bytes(self) -> u32 {
        match self {
            Self::LoadDwords(d) | Self::StoreDwords(d) => 4 * d,
            Self::LoadSubword(k) => k.bytes(),
            Self::StoreSubword { is_16bit } => {
                if is_16bit {
                    2
                } else {
                    1
                }
            }
        }
    }
}

pub(super) fn parse_scratch(name: &str) -> Option<ScratchOp> {
    match name {
        "scratch_load_dword" => Some(ScratchOp::LoadDwords(1)),
        "scratch_load_dwordx2" => Some(ScratchOp::LoadDwords(2)),
        "scratch_load_dwordx3" => Some(ScratchOp::LoadDwords(3)),
        "scratch_load_dwordx4" => Some(ScratchOp::LoadDwords(4)),
        "scratch_store_dword" => Some(ScratchOp::StoreDwords(1)),
        "scratch_store_dwordx2" => Some(ScratchOp::StoreDwords(2)),
        "scratch_store_dwordx3" => Some(ScratchOp::StoreDwords(3)),
        "scratch_store_dwordx4" => Some(ScratchOp::StoreDwords(4)),
        "scratch_load_ubyte" => Some(ScratchOp::LoadSubword(SubwordKind::U8)),
        "scratch_load_sbyte" => Some(ScratchOp::LoadSubword(SubwordKind::I8)),
        "scratch_load_ushort" => Some(ScratchOp::LoadSubword(SubwordKind::U16)),
        "scratch_load_sshort" => Some(ScratchOp::LoadSubword(SubwordKind::I16)),
        "scratch_store_byte" => Some(ScratchOp::StoreSubword { is_16bit: false }),
        "scratch_store_short" => Some(ScratchOp::StoreSubword { is_16bit: true }),
        _ => None,
    }
}

/// How an LDS atomic lowers: a single SPIR-V `OpAtomic*` or a Workgroup CAS
/// loop for `ds_rsub[_rtn]_u32`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum LdsAtomicKind {
    Spirv(u32),
    ReverseSub,
}

/// One dword LDS atomic and its lowering kind.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LdsAtomic {
    /// `OpAtomic*` or Workgroup CAS loop (RFC 0007 section 5.5).
    pub(super) kind: LdsAtomicKind,
    /// `ds_cmpst_*`: the two data operands are `(comparator, value)`, the
    /// GFX10 order, and the SPIR-V opcode takes both.
    pub(super) compare_exchange: bool,
}

/// Data width / operation kind of an LDS instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LdsKind {
    Dwords(u32),
    Subword(SubwordKind),
    Atomic(LdsAtomic),
}

/// The shape of one S7a/S7b/sweep LDS access.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct LdsAccess {
    /// `ds_write*` rather than `ds_read*`.
    pub(super) store: bool,
    /// `ds_*2*`: two independent addresses from one `vaddr`.
    pub(super) pair: bool,
    /// The pair offset unit in dwords: 1 for `b32`, 2 for `b64`, 64 for
    /// `st64_b32`, 128 for `st64_b64`.
    pub(super) stride: u32,
    pub(super) kind: LdsKind,
    /// `Some(high)` for `ds_{read,write}_*_d16[_hi]`: merges loaded subwords
    /// into half `high` of `vdst` (`false` = low, `true` = high) or shifts
    /// stored data down from the high half of `vdata`.
    pub(super) d16_high: Option<bool>,
}

impl LdsAccess {
    pub(super) const fn atomic(self) -> Option<LdsAtomic> {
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
pub(super) fn lds_access(name: &str) -> Option<LdsAccess> {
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
pub(super) fn lds_d16_read(name: &str) -> bool {
    lds_access(name).is_some_and(|access| !access.store && access.d16_high.is_some())
}

/// Whether `program` contains any LDS `d16` subword read.
pub(super) fn program_uses_lds_d16_read(program: &Program) -> bool {
    program
        .blocks
        .iter()
        .any(|block| block.insts.iter().any(|inst| lds_d16_read(inst.name())))
}

/// Whether `name` is one of the DS wave-shuffle instructions (`ds_swizzle_b32`,
/// `ds_bpermute_b32`), which operate purely on subgroup registers and require
/// no LDS allocation (and are valid in both compute and graphics stages).
pub(super) fn is_ds_wave_shuffle(name: &str) -> bool {
    matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32")
}

/// Whether `name` is one of S7b's M0-indexed forms: `true` for a write, false
/// for a read. The encoding has no `vaddr`; the byte address is
/// `M0 + 4 * lane + immediate` (RFC 0007 section 5.3).
///
/// There is no pair add-tid form in GFX10: the x2 encodings take one `vaddr`
/// and two element offsets and have no M0 field, so they stay plain S7a
/// accesses.
pub(super) fn lds_addtid(name: &str) -> Option<bool> {
    match name {
        "ds_read_addtid_b32" => Some(false),
        "ds_write_addtid_b32" => Some(true),
        _ => None,
    }
}

/// Whether `name` touches the Workgroup array: an S7a load/store, an S7b
/// atomic or an add-tid access. `ds_nop` and the refused families are not.
pub(super) fn is_lds(name: &str) -> bool {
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
pub(super) fn lds_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    bool_type: u32,
    element_pointer: u32,
    array: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
pub(super) fn lds_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    bool_type: u32,
    void_type: u32,
    element_pointer: u32,
    array: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
pub(super) fn lds_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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

/// A canonical 48-bit V# address lies in either the low half
/// (`0x0000_0000_0000_0000..=0x0000_7FFF_FFFF_FFFF`) or the sign-extended high
/// half (`0xFFFF_8000_0000_0000..=0xFFFF_FFFF_FFFF_FFFF`). Each half spans
/// `2^47` bytes; `(base ^ address) < VSHARP_HALF_LIMIT` holds iff `address`
/// stayed in `base`'s canonical half without entering the VA hole.
pub(super) const VSHARP_HALF_LIMIT: u64 = 1 << 47;

/// The number of consecutive dwords a `s_buffer_load_dword*` writes, or 0 for
/// any other opcode.
pub(super) fn buffer_load_dwords(name: &str) -> u32 {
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
pub(super) fn s_buffer_dword_offset(immediate: i32, i: u32) -> u64 {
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

/// `u32 load(u64 address, u64 offset, u64 limit, u64 base, u64 half_limit)`:
/// one dword of a buffer descriptor, or 0 when `offset >= limit`, `address`
/// wrapped past `base`, or `address` crossed out of `base`'s canonical 48-bit
/// half.
///
/// The ISA (GCN3 §7.4, scalar memory) performs the bounds check per dword and
/// does not perform the access for any dword that is out of range, so the load
/// is inside the guarded block rather than selected after an unconditional
/// one: a null descriptor's base is never dereferenced. `offset` is the raw
/// sign-extended 21-bit immediate (plus 4 per dword) in `u64`, so a negative
/// immediate reads as a huge unsigned offset and is out of bounds, and a size
/// that is not a multiple of 4 can put an unaligned offset out of bounds even
/// though its aligned address is below the size. `base` is the sign-extended
/// 64-bit canonical descriptor address with its low two bits cleared;
/// `address >= base` rejects a 64-bit `base + offset` wrap and
/// `(base ^ address) < half_limit` (where `half_limit = 2^47`) rejects crossing
/// out of `base`'s canonical half into the VA hole, either of which would
/// otherwise dereference an unrelated or non-canonical address. The caller
/// passes `u64(num_records)` for `stride == 0` and `u64(num_records) *
/// u64(stride)` for a structured buffer.
///
/// This lives in its own function because an inline selection would split the
/// caller's SPIR-V block, and the plan's successor phis name that block.
#[allow(clippy::too_many_arguments)]
pub(super) fn buffer_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
    );
    let address = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, address]);
    let offset = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, offset]);
    let limit = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, limit]);
    let base = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, base]);
    let half_limit = writer.id();
    writer.op(OP_FUNCTION_PARAMETER, &[u64_type, half_limit]);

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);
    let in_bounds = writer.id();
    writer.op(OP_U_LESS_THAN, &[bool_type, in_bounds, offset, limit]);
    let no_wrap = writer.id();
    writer.op(
        OP_U_GREATER_THAN_EQUAL,
        &[bool_type, no_wrap, address, base],
    );
    let xor = writer.id();
    writer.op(OP_BITWISE_XOR, &[u64_type, xor, base, address]);
    let in_width = writer.id();
    writer.op(
        OP_U_LESS_THAN,
        &[bool_type, in_width, xor, half_limit],
    );
    let ok = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, ok, in_bounds, no_wrap]);
    let allowed = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, allowed, ok, in_width]);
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

/// Shared module-level helper computing the MUBUF byte offset (linear or
/// swizzled) for `runtime_buffer_address`:
/// `u64 mubuf_byte_off(u32 word3, u64 stride64, u64 vindex64, u64 in_elem, bool swizzle_en)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mubuf_byte_off_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
        &[u64_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
    writer.op(OP_I_SUB, &[u64_type, idx_stride_mask64, idx_stride64, c1_u64]);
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
    writer.op(OP_SHIFT_RIGHT_LOGICAL, &[u64_type, off_msb, in_elem, c2_u64]);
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
#[allow(clippy::too_many_arguments)]
pub(super) fn mubuf_bounds_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
) {
    writer.op(
        OP_FUNCTION,
        &[bool_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
    writer.op(OP_U_LESS_THAN, &[bool_type, index_ok, vindex64, num_records64]);
    let in_elem_end = writer.id();
    writer.op(OP_IADD, &[u64_type, in_elem_end, in_elem_off64, access]);
    let in_elem_ok = writer.id();
    writer.op(
        OP_U_LESS_THAN_EQUAL,
        &[bool_type, in_elem_ok, in_elem_end, stride64],
    );
    let struct0_ok = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, struct0_ok, index_ok, in_elem_ok]);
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
        &[bool_type, struct_bounds, is_oob_0, struct0_ok, struct_1_to_3],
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
    writer.op(OP_BITWISE_XOR, &[u64_type, end_xor, base_address, last_byte]);
    let end_in_width = writer.id();
    writer.op(
        OP_U_LESS_THAN,
        &[bool_type, end_in_width, end_xor, half_limit64],
    );
    let in_width = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, in_width, end_no_wrap, end_in_width]);
    let space_ok = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, space_ok, no_wrap, in_width]);
    let in_bounds = writer.id();
    writer.op(OP_LOGICAL_AND, &[bool_type, in_bounds, bounds_ok, space_ok]);

    writer.op(OP_RETURN_VALUE, &[in_bounds]);
    writer.op(OP_FUNCTION_END, &[]);
}

/// Shared module-level helper for one bounds-guarded dword read from a
/// descriptor heap root (RFC 0013 §7.2):
/// `u32 heap_load_dword(u64 heap, u64 offset, u64 available, bool in_range, u64 step)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn smem_heap_load_dword_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
    four64: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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

    let entry = writer.id();
    writer.op(OP_LABEL, &[entry]);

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
    let address = writer.id();
    writer.op(OP_SELECT, &[u64_type, address, ok, target, heap]);
    let pointer = writer.id();
    writer.op(OP_CONVERT_U_TO_PTR, &[value_pointer, pointer, address]);
    let loaded = writer.id();
    writer.op(
        OP_LOAD,
        &[u32_type, loaded, pointer, MEMORY_ACCESS_ALIGNED, 4],
    );
    let result = writer.id();
    writer.op(OP_SELECT, &[u32_type, result, ok, loaded, zero]);

    writer.op(OP_RETURN_VALUE, &[result]);
    writer.op(OP_FUNCTION_END, &[]);
}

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
pub(super) fn guarded_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    value_pointer: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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

/// `void store(u64 address, u32 value, bool allowed)`: one dword of a raw
/// MUBUF or predicated global store, dropped when the caller's guard is false.
///
/// The write is inside the guarded block, so a lane outside a narrowed EXEC
/// mask (S4c) or an out-of-bounds MUBUF access never touches memory, and the
/// selection does not split the caller's block.
#[allow(clippy::too_many_arguments)]
pub(super) fn guarded_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    void_type: u32,
    value_pointer: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, FN_CONTROL_DONT_INLINE, function_type],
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

/// `void image_store(u32 slot, uvec2/uvec3 coord, vec4 texel, bool allowed)`:
/// write one texel to RFC 0005 binding 2 inside a guard so inactive lanes
/// (`EXEC == false`) and null/sentinel slot 0 (`slot == 0`) never execute
/// `OpAccessChain`, `OpLoad` or `OpImageWrite`, and the selection never splits
/// the caller's block.
#[allow(clippy::too_many_arguments)]
pub(super) fn image_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
        &[void_type, function, FN_CONTROL_DONT_INLINE, function_type],
    );
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, slot_param]);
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
pub(super) fn image_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
        &[val_type, function, FN_CONTROL_DONT_INLINE, function_type],
    );
    writer.op(OP_FUNCTION_PARAMETER, &[u32_type, slot_param]);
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

/// Constants needed by the sub-dword load/store helpers.
#[derive(Clone, Copy)]
pub(super) struct SubwordConsts {
    pub(super) zero: u32,
    pub(super) one: u32,
    pub(super) three: u32,
    pub(super) four_u64: u32,
    pub(super) eight: u32,
    pub(super) sixteen: u32,
    pub(super) twenty_four: u32,
    pub(super) mask_ff: u32,
    pub(super) mask_ffff: u32,
    pub(super) mask_keep_byte3: u32,
    pub(super) mask_keep_byte0: u32,
}

/// Address-space specialization for shared sub-dword and scratch helpers.
#[derive(Clone, Copy)]
pub(super) enum SubwordTarget {
    /// `PhysicalStorageBuffer` addressed by aligned 64-bit byte address.
    Phys {
        u64_type: u32,
        value_pointer: u32,
        scope: u32,
        semantics: u32,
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
    semantics: u32,
) {
    let init = writer.id();
    writer.op(OP_ATOMIC_LOAD, &[u32_type, init, pointer, scope, semantics]);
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

/// `u32 phys_atomic(u64 address, u32 value[, u32 comparator], bool allowed)`:
/// one 32-bit `PhysicalStorageBuffer` integer atomic inside an `allowed`
/// guard (`EXEC && bounds`), returning the old value (or `0` when inactive).
#[allow(clippy::too_many_arguments)]
pub(super) fn guarded_phys_atomic_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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

/// Shared sub-dword load helper across `PhysicalStorageBuffer`, `Workgroup`,
/// and `Function` storage classes. Handles `(byte_addr & 3) == 3` on 16-bit
/// loads by conditionally reading the second word only when crossing a dword
/// boundary.
#[allow(clippy::too_many_arguments)]
pub(super) fn subword_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    u64_type: u32,
    bool_type: u32,
    kind: SubwordKind,
    target: SubwordTarget,
    c: SubwordConsts,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
pub(super) fn subword_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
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
        &[void_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
            scope, semantics, ..
        }
        | SubwordTarget::Workgroup {
            scope, semantics, ..
        } => {
            emit_cas_rmw(
                writer, u32_type, bool_type, pointer, from_blk, mask_keep, insert, scope, semantics,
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

/// `u32 scratch_load(ptr_func array, u32 index, bool allowed)`: one dword of
/// per-invocation `Function` storage, or `0` when inactive/OOB.
#[allow(clippy::too_many_arguments)]
pub(super) fn scratch_load_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    bool_type: u32,
    array_pointer: u32,
    element_pointer: u32,
    zero: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[u32_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
pub(super) fn scratch_store_helper(
    writer: &mut Writer,
    function: u32,
    function_type: u32,
    u32_type: u32,
    bool_type: u32,
    void_type: u32,
    array_pointer: u32,
    element_pointer: u32,
) {
    writer.op(
        OP_FUNCTION,
        &[void_type, function, FN_CONTROL_DONT_INLINE, function_type],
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
