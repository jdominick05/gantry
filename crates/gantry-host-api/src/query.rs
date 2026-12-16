//! V6 (API only, RFC 0009): occlusion and timestamp queries.
//!
//! These types carry the query entry points [`HostGpu`](crate::HostGpu) grows
//! by. Every method that takes them is a default method: a host that does not
//! override it answers [`GpuError::Unsupported`](crate::GpuError::Unsupported)
//! with `"queries"` (or `"timestamps"` for the timestamp half), and reports
//! [`Features::queries`](crate::device::Features::queries) and
//! [`Features::timestamps`](crate::device::Features::timestamps) as `false`.
//! No host in this repository implements them yet.
//!
//! A query heap is a fixed array of query slots. A command list resets a run
//! of slots, records into them (`begin_query`/`end_query` around draws, or
//! `write_timestamp`), and resolves the run into GPU memory, where each result
//! is one little-endian `u64`.

use crate::handle::QueryHeapId;

/// What a query heap's slots record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QueryKind {
    /// The number of samples that passed the depth and stencil tests between
    /// [`HostGpu::begin_query`](crate::HostGpu::begin_query) and
    /// [`HostGpu::end_query`](crate::HostGpu::end_query).
    Occlusion,
    /// A GPU clock value written by
    /// [`HostGpu::write_timestamp`](crate::HostGpu::write_timestamp), in ticks
    /// of [`Features::timestamp_frequency`](crate::device::Features::timestamp_frequency).
    Timestamp,
}

impl QueryKind {
    /// The capability a host names when it cannot create a heap of this
    /// kind: `"timestamps"` for [`QueryKind::Timestamp`], `"queries"` for
    /// every other kind.
    pub const fn capability(self) -> &'static str {
        match self {
            QueryKind::Occlusion => "queries",
            QueryKind::Timestamp => "timestamps",
        }
    }
}

/// A query heap to create.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueryHeapDesc {
    /// What every slot records.
    pub kind: QueryKind,
    /// The number of slots; must be non-zero.
    pub count: u32,
}

impl QueryHeapDesc {
    /// A heap of `count` slots of `kind`.
    pub const fn new(kind: QueryKind, count: u32) -> Self {
        Self { kind, count }
    }
}

/// A run of consecutive slots in one query heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueryRange {
    /// The heap.
    pub heap: QueryHeapId,
    /// The first slot.
    pub first: u32,
    /// The number of slots.
    pub count: u32,
}

impl QueryRange {
    /// The bytes one resolved result occupies: a little-endian `u64`.
    pub const RESULT_BYTES: u64 = 8;

    /// `count` slots of `heap` starting at `first`.
    pub const fn new(heap: QueryHeapId, first: u32, count: u32) -> Self {
        Self { heap, first, count }
    }

    /// The exclusive end slot, saturating instead of wrapping.
    pub const fn end(&self) -> u32 {
        self.first.saturating_add(self.count)
    }

    /// The bytes [`HostGpu::resolve_queries`](crate::HostGpu::resolve_queries)
    /// writes for this run: one packed result per slot.
    pub const fn resolved_bytes(&self) -> u64 {
        self.count as u64 * Self::RESULT_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timestamp_heap_names_its_own_capability() {
        assert_eq!(QueryKind::Occlusion.capability(), "queries");
        assert_eq!(QueryKind::Timestamp.capability(), "timestamps");
        let desc = QueryHeapDesc::new(QueryKind::Timestamp, 64);
        assert_eq!((desc.kind, desc.count), (QueryKind::Timestamp, 64));
    }

    #[test]
    fn query_ranges_resolve_one_packed_u64_per_slot() {
        let range = QueryRange::new(QueryHeapId::new(0, 0), 4, 3);
        assert_eq!(range.end(), 7);
        assert_eq!(range.resolved_bytes(), 24);
        assert_eq!(
            QueryRange::new(QueryHeapId::new(0, 0), u32::MAX, 2).end(),
            u32::MAX
        );
        // A full-width run does not overflow the byte count.
        assert_eq!(
            QueryRange::new(QueryHeapId::new(0, 0), 0, u32::MAX).resolved_bytes(),
            u32::MAX as u64 * 8
        );
    }
}
