//! RFC 0010: global barriers, memory commands and value waits.
//!
//! These are the argument types of the four default methods
//! [`HostGpu::global_barriers`](crate::HostGpu::global_barriers),
//! [`copy_memory`](crate::HostGpu::copy_memory),
//! [`write_value`](crate::HostGpu::write_value) and
//! [`wait_value`](crate::HostGpu::wait_value). A host that does not implement
//! a capability answers its named `Unsupported` (`"global barriers"`,
//! `"memory commands"` or `"value waits"`) and reports the matching
//! [`Features`](crate::device::Features) flag `false`.
//!
//! The types follow the crate's growth rules (RFC 0009):
//!
//! - [`SyncStages`] and [`MemoryAccess`] are bit sets over a private `u32`. A
//!   later bit is a new associated constant, not a field, so adding one is not
//!   a signature change. A host checks every bit against the set it maps and
//!   refuses one it does not map, so a bit added after a host was written is
//!   refused, never dropped.
//! - [`GlobalBarrier`], [`MemoryCopy`], [`ValueWrite`] and [`ValueWait`] are
//!   structs with public fields and `const` constructors. A field added to one
//!   later is a signature change, so a later need is a new type and a new
//!   method.
//! - [`MemoryValue`] (two widths) and [`WaitCompare`] (the six unsigned
//!   comparisons) are closed sets and exhaustive enums.
//!
//! Memory operands are [`GpuAddress`]es, as for indirect arguments: a
//! translated command stream holds addresses, and a host maps an address to
//! the buffer that contains it plus an offset.

use crate::command::CommandListKind;
use crate::error::{GpuError, GpuResult};
use crate::resource::GpuAddress;

/// A set of pipeline stages a barrier waits for or releases.
///
/// The set is a bit set over a private `u32`; combine constants with
/// [`union`](SyncStages::union) or `|`. [`ALL`](SyncStages::ALL) is its own
/// bit and means every command, including work no other bit names: it is not
/// the union of the other bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SyncStages(u32);

impl SyncStages {
    /// No stage: a barrier side with this set orders nothing.
    pub const NONE: Self = Self(0);
    /// Indirect argument reads.
    pub const INDIRECT: Self = Self(1 << 0);
    /// Index buffer reads.
    pub const INDEX_INPUT: Self = Self(1 << 1);
    /// Vertex input and every pre-rasterisation shader stage.
    pub const VERTEX_SHADING: Self = Self(1 << 2);
    /// Pixel (fragment) shading.
    pub const PIXEL_SHADING: Self = Self(1 << 3);
    /// Depth and stencil tests and writes.
    pub const DEPTH_STENCIL: Self = Self(1 << 4);
    /// Render target output.
    pub const RENDER_TARGET: Self = Self(1 << 5);
    /// Compute shading.
    pub const COMPUTE_SHADING: Self = Self(1 << 6);
    /// Copies, including resolves and buffer updates.
    pub const COPY: Self = Self(1 << 7);
    /// Every command, including work no other bit names. Its own bit, not the
    /// union of the others.
    pub const ALL: Self = Self(1 << 8);

    /// Every defined bit: what "any stage" means for an access that every
    /// stage may perform.
    const EVERY: Self = Self((1 << 9) - 1);

    /// The raw bits. Only meaningful to compare or to hash; a bit's value is
    /// not part of the contract.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The stages in either set.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every stage in `other` is in this set. Every set contains
    /// [`NONE`](SyncStages::NONE).
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether the set holds no stage.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether the two sets share a stage.
    const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl std::ops::BitOr for SyncStages {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

/// A set of memory accesses a barrier makes available or visible.
///
/// The set is a bit set over a private `u32`; combine constants with
/// [`union`](MemoryAccess::union) or `|`. [`ANY_READ`](MemoryAccess::ANY_READ)
/// and [`ANY_WRITE`](MemoryAccess::ANY_WRITE) are their own bits: every read
/// and every write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryAccess(u32);

impl MemoryAccess {
    /// No access.
    pub const NONE: Self = Self(0);
    /// Indirect argument reads.
    pub const INDIRECT_READ: Self = Self(1 << 0);
    /// Index buffer reads.
    pub const INDEX_READ: Self = Self(1 << 1);
    /// Vertex buffer reads.
    pub const VERTEX_READ: Self = Self(1 << 2);
    /// Constant buffer reads.
    pub const CONSTANT_READ: Self = Self(1 << 3);
    /// Shader reads of buffers and textures.
    pub const SHADER_READ: Self = Self(1 << 4);
    /// Shader writes (unordered access).
    pub const SHADER_WRITE: Self = Self(1 << 5);
    /// Render target reads (blending).
    pub const RENDER_TARGET_READ: Self = Self(1 << 6);
    /// Render target writes.
    pub const RENDER_TARGET_WRITE: Self = Self(1 << 7);
    /// Depth and stencil reads.
    pub const DEPTH_STENCIL_READ: Self = Self(1 << 8);
    /// Depth and stencil writes.
    pub const DEPTH_STENCIL_WRITE: Self = Self(1 << 9);
    /// Copy source reads.
    pub const COPY_READ: Self = Self(1 << 10);
    /// Copy destination writes.
    pub const COPY_WRITE: Self = Self(1 << 11);
    /// Every read. Its own bit, not the union of the other reads.
    pub const ANY_READ: Self = Self(1 << 12);
    /// Every write. Its own bit, not the union of the other writes.
    pub const ANY_WRITE: Self = Self(1 << 13);

    /// The raw bits. Only meaningful to compare or to hash; a bit's value is
    /// not part of the contract.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The accesses in either set.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every access in `other` is in this set. Every set contains
    /// [`NONE`](MemoryAccess::NONE).
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether the set holds no access.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for MemoryAccess {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

/// Every access bit with the stages that can perform it, RFC 0010 section 4.5.
/// An access is allowed on a barrier side when that side's stages include one
/// of its stages: Vulkan's rule that every access bit must be supported by a
/// stage in the same mask, stated on the neutral bits.
const ACCESS_STAGES: [(MemoryAccess, SyncStages); 14] = {
    const SHADING: SyncStages = SyncStages::VERTEX_SHADING
        .union(SyncStages::PIXEL_SHADING)
        .union(SyncStages::COMPUTE_SHADING)
        .union(SyncStages::ALL);
    [
        (
            MemoryAccess::INDIRECT_READ,
            SyncStages::INDIRECT.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::INDEX_READ,
            SyncStages::INDEX_INPUT.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::VERTEX_READ,
            SyncStages::VERTEX_SHADING.union(SyncStages::ALL),
        ),
        (MemoryAccess::CONSTANT_READ, SHADING),
        (MemoryAccess::SHADER_READ, SHADING),
        (MemoryAccess::SHADER_WRITE, SHADING),
        (
            MemoryAccess::RENDER_TARGET_READ,
            SyncStages::RENDER_TARGET.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::RENDER_TARGET_WRITE,
            SyncStages::RENDER_TARGET.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::DEPTH_STENCIL_READ,
            SyncStages::DEPTH_STENCIL.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::DEPTH_STENCIL_WRITE,
            SyncStages::DEPTH_STENCIL.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::COPY_READ,
            SyncStages::COPY.union(SyncStages::ALL),
        ),
        (
            MemoryAccess::COPY_WRITE,
            SyncStages::COPY.union(SyncStages::ALL),
        ),
        (MemoryAccess::ANY_READ, SyncStages::EVERY),
        (MemoryAccess::ANY_WRITE, SyncStages::EVERY),
    ]
};

/// A device-wide ordering dependency, recorded by
/// [`HostGpu::global_barriers`](crate::HostGpu::global_barriers).
///
/// Every command recorded before the barrier finishes its `before` stages
/// before any later command starts an `after` stage; the `before_access`
/// writes are made available, then visible to the `after_access`. No resource
/// changes state: a global barrier is never a layout transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalBarrier {
    /// The stages of earlier commands that must finish.
    pub before: SyncStages,
    /// The earlier writes that become available.
    pub before_access: MemoryAccess,
    /// The stages of later commands that must wait.
    pub after: SyncStages,
    /// The later accesses the earlier writes become visible to.
    pub after_access: MemoryAccess,
}

impl GlobalBarrier {
    /// Every earlier command, every write -> every later command, every
    /// access. This is what a pipeline sync maps to (RFC 0010 section 4.3).
    pub const FULL: Self = Self {
        before: SyncStages::ALL,
        before_access: MemoryAccess::ANY_WRITE,
        after: SyncStages::ALL,
        after_access: MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE),
    };

    /// A barrier from its four scopes.
    pub const fn new(
        before: SyncStages,
        before_access: MemoryAccess,
        after: SyncStages,
        after_access: MemoryAccess,
    ) -> Self {
        Self {
            before,
            before_access,
            after,
            after_access,
        }
    }

    /// Whether `before` or `after` is [`SyncStages::NONE`]: the barrier orders
    /// nothing, and a host records nothing for it once
    /// [`check`](GlobalBarrier::check) accepts it.
    pub const fn is_noop(&self) -> bool {
        self.before.is_empty() || self.after.is_empty()
    }

    /// The refusals every host that implements global barriers shares
    /// (RFC 0010 section 4.5 rows 5 and 6), in this order:
    ///
    /// 1. a stage the list's kind cannot run, `before` then `after`:
    ///    `InvalidArgument("command list kind does not allow this")`. A
    ///    `Compute` list allows `INDIRECT`, `COMPUTE_SHADING`, `COPY` and
    ///    `ALL`; a `Copy` list allows `COPY` and `ALL`; a `Graphics` list
    ///    allows every stage;
    /// 2. an access its side's stages cannot perform, `before` then `after`:
    ///    `InvalidArgument("global barrier access outside its stages")`. Any
    ///    access with [`SyncStages::NONE`] on its side is refused.
    pub fn check(&self, kind: CommandListKind) -> GpuResult<()> {
        for stages in [self.before, self.after] {
            if !kind_allows(kind, stages) {
                return Err(GpuError::InvalidArgument(
                    "command list kind does not allow this",
                ));
            }
        }
        for (stages, access) in [
            (self.before, self.before_access),
            (self.after, self.after_access),
        ] {
            if !stages_perform(stages, access) {
                return Err(GpuError::InvalidArgument(
                    "global barrier access outside its stages",
                ));
            }
        }
        Ok(())
    }
}

/// Whether a list of `kind` can run every stage in `stages`.
fn kind_allows(kind: CommandListKind, stages: SyncStages) -> bool {
    let allowed = match kind {
        CommandListKind::Graphics | CommandListKind::Direct => SyncStages::EVERY,
        CommandListKind::Compute => SyncStages::INDIRECT
            .union(SyncStages::COMPUTE_SHADING)
            .union(SyncStages::COPY)
            .union(SyncStages::ALL),
        CommandListKind::Copy => SyncStages::COPY.union(SyncStages::ALL),
    };
    allowed.contains(stages)
}

/// Whether `stages` include a stage that performs each access in `access`.
fn stages_perform(stages: SyncStages, access: MemoryAccess) -> bool {
    ACCESS_STAGES
        .iter()
        .all(|(bit, performers)| !access.contains(*bit) || stages.intersects(*performers))
}

/// The width and value of a memory write, or the width and reference of a
/// memory wait. Stored little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryValue {
    /// A 32-bit value.
    U32(u32),
    /// A 64-bit value. Not promised to be single-copy atomic when written.
    U64(u64),
}

impl MemoryValue {
    /// The width in bytes: 4 or 8.
    pub const fn bytes(self) -> u64 {
        match self {
            Self::U32(_) => 4,
            Self::U64(_) => 8,
        }
    }

    /// The value zero-extended to 64 bits.
    const fn raw(self) -> u64 {
        match self {
            Self::U32(value) => value as u64,
            Self::U64(value) => value,
        }
    }

    /// Every bit of the value's width.
    const fn width_mask(self) -> u64 {
        match self {
            Self::U32(_) => u32::MAX as u64,
            Self::U64(_) => u64::MAX,
        }
    }
}

/// Copy `size` bytes between two GPU addresses, recorded by
/// [`HostGpu::copy_memory`](crate::HostGpu::copy_memory).
///
/// The ranges must not overlap: a move inside one buffer that needs memmove
/// semantics is two copies through a scratch buffer, which the caller
/// records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryCopy {
    /// The first byte read.
    pub src: GpuAddress,
    /// The first byte written.
    pub dst: GpuAddress,
    /// The byte count.
    pub size: u64,
}

impl MemoryCopy {
    /// A copy of `size` bytes from `src` to `dst`.
    pub const fn new(src: GpuAddress, dst: GpuAddress, size: u64) -> Self {
        Self { src, dst, size }
    }

    /// Whether the source and destination ranges intersect. Each range ends
    /// at its start plus `size`, saturating at the top of the address space; a
    /// zero-size copy overlaps nothing.
    pub const fn overlaps(&self) -> bool {
        let src_end = self.src.saturating_add(self.size);
        let dst_end = self.dst.saturating_add(self.size);
        self.src < dst_end && self.dst < src_end
    }
}

/// Write a 32- or 64-bit value to a GPU address, recorded by
/// [`HostGpu::write_value`](crate::HostGpu::write_value).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueWrite {
    /// The first byte written; a multiple of the value's width.
    pub address: GpuAddress,
    /// The width and the value.
    pub value: MemoryValue,
}

impl ValueWrite {
    /// A write of `value` at `address`.
    pub const fn new(address: GpuAddress, value: MemoryValue) -> Self {
        Self { address, value }
    }
}

/// How a masked memory value is compared with the reference. Every
/// comparison is unsigned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaitCompare {
    /// `memory == value`.
    Equal,
    /// `memory != value`.
    NotEqual,
    /// `memory < value`.
    Less,
    /// `memory <= value`.
    LessOrEqual,
    /// `memory > value`.
    Greater,
    /// `memory >= value`.
    GreaterOrEqual,
}

/// Hold every later command until a memory value compares true, recorded by
/// [`HostGpu::wait_value`](crate::HostGpu::wait_value).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueWait {
    /// The first byte read; a multiple of the value's width.
    pub address: GpuAddress,
    /// The width and the reference value.
    pub value: MemoryValue,
    /// How the masked memory value compares with `value`.
    pub compare: WaitCompare,
    /// Applied to the memory value, not to the reference. A `U32` wait's mask
    /// must fit in 32 bits.
    pub mask: u64,
}

impl ValueWait {
    /// A wait whose mask is every bit of the value's width.
    pub const fn new(address: GpuAddress, value: MemoryValue, compare: WaitCompare) -> Self {
        Self {
            address,
            value,
            compare,
            mask: value.width_mask(),
        }
    }

    /// The same wait with `mask` applied to the memory value.
    pub const fn with_mask(self, mask: u64) -> Self {
        Self { mask, ..self }
    }

    /// `(memory & mask) <compare> value`, unsigned, at the value's width.
    ///
    /// `memory` is the value read at the wait's width, zero-extended. This is
    /// the one definition of the comparison that every host evaluates.
    pub const fn holds(&self, memory: u64) -> bool {
        let masked = memory & self.mask & self.value.width_mask();
        let reference = self.value.raw();
        match self.compare {
            WaitCompare::Equal => masked == reference,
            WaitCompare::NotEqual => masked != reference,
            WaitCompare::Less => masked < reference,
            WaitCompare::LessOrEqual => masked <= reference,
            WaitCompare::Greater => masked > reference,
            WaitCompare::GreaterOrEqual => masked >= reference,
        }
    }
}

#[cfg(test)]
mod tests;
