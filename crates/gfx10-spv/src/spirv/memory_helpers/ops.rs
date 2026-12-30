use super::super::*;

/// The console's per-workgroup LDS cap (RFC 0007 section 3.1): 64 KiB. The
/// Workgroup array is sized from the program's allocation, not guessed.
pub(in crate::spirv) const LDS_MAX_BYTES: u32 = 64 * 1024;

/// Maximum private per-invocation scratch allocation: 64 KiB.
pub(in crate::spirv) const SCRATCH_MAX_BYTES: u32 = 64 * 1024;

/// Sub-dword access width and signedness.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::spirv) enum SubwordKind {
    U8,
    I8,
    U16,
    I16,
}

impl SubwordKind {
    pub(in crate::spirv) const fn is_16bit(self) -> bool {
        matches!(self, Self::U16 | Self::I16)
    }

    pub(in crate::spirv) const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16)
    }

    pub(in crate::spirv) const fn bytes(self) -> u32 {
        if self.is_16bit() { 2 } else { 1 }
    }

    pub(in crate::spirv) const fn index(self) -> usize {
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
pub(in crate::spirv) struct PhysAtomicSpec {
    pub(in crate::spirv) spirv_op: u32,
    pub(in crate::spirv) compare_exchange: bool,
}

pub(in crate::spirv) fn parse_phys_atomic(suffix: &str) -> Option<PhysAtomicSpec> {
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
pub(in crate::spirv) enum MubufOp {
    LoadDwords(u32),
    StoreDwords(u32),
    LoadSubword(SubwordKind),
    StoreSubword { is_16bit: bool },
    LoadSubwordD16 { kind: SubwordKind, high: bool },
    StoreSubwordD16 { is_16bit: bool },
    Atomic(PhysAtomicSpec),
}

impl MubufOp {
    pub(in crate::spirv) const fn access_bytes(self) -> u32 {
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

    pub(in crate::spirv) const fn is_byte_addressed(self) -> bool {
        matches!(
            self,
            Self::LoadSubword(_)
                | Self::StoreSubword { .. }
                | Self::LoadSubwordD16 { .. }
                | Self::StoreSubwordD16 { .. }
        )
    }
}

pub(in crate::spirv) fn parse_mubuf(name: &str) -> Option<MubufOp> {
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
pub(in crate::spirv) enum GlobalOp {
    LoadDwords(u32),
    StoreDwords(u32),
    LoadSubword(SubwordKind),
    StoreSubword { is_16bit: bool },
    Atomic(PhysAtomicSpec),
}

pub(in crate::spirv) fn parse_global(name: &str) -> Option<GlobalOp> {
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
pub(in crate::spirv) enum ScratchOp {
    LoadDwords(u32),
    StoreDwords(u32),
    LoadSubword(SubwordKind),
    StoreSubword { is_16bit: bool },
}

impl ScratchOp {
    pub(in crate::spirv) const fn access_bytes(self) -> u32 {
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

pub(in crate::spirv) fn parse_scratch(name: &str) -> Option<ScratchOp> {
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

/// Whether `inst` is a coherent (`glc` or `dlc`) physical buffer/global store
/// that must be emitted with Device-scope `Release | UniformMemory` atomics so
/// another invocation's acquire `OpAtomicLoad` observes it and no earlier data
/// store is observed after it.
pub(in crate::spirv) fn is_coherent_store(inst: &Inst) -> bool {
    let cache = match &inst.fields {
        Fields::Buffer { cache, .. } | Fields::Flat { cache, .. } => cache,
        _ => return false,
    };
    let name = inst.name();
    (cache.glc || cache.dlc) && !name.starts_with("scratch_") && name.contains("_store")
}
