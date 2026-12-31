//! What a host knows about the device it lost, for a caller that keeps its own account of
//! what it gave the host.

use crate::resource::Format;
use crate::{FenceId, TextureId};

/// Maximum number of recently destroyed images retained for post-loss address
/// diagnostics.
pub const MAX_DESTROYED_IMAGE_ADDRESSES: usize = 4096;

/// Device address range of one live GPU buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferAddressRange {
    /// First GPU address of the buffer.
    pub base: u64,
    /// Byte size asked for when the buffer was created.
    pub size: u64,
}

/// Live GPU buffer address ranges at a single generation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferAddressRanges {
    /// Counter matching
    /// [`HostGpu::buffer_address_generation`](crate::HostGpu::buffer_address_generation)
    /// when this snapshot was read (`0` when untracked or before any change).
    pub generation: u64,
    /// Live buffer address ranges, including host-internal buffers that have a
    /// device address.
    pub ranges: Vec<BufferAddressRange>,
}

/// A device loss as the host saw it. Every field may be empty: a driver need not give fault
/// addresses, and a host need not mark its submissions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LostDeviceReport {
    /// Device addresses the driver reported as faulting. A zero is left out.
    pub fault_addresses: Vec<u64>,
    /// Submissions that started and were not seen to end, oldest first. Only marked ones, so
    /// the list may be incomplete: a host marks a limited number at once.
    pub open: Vec<OpenSubmission>,
}

/// One submission in flight at a device loss, named by what it was submitted with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenSubmission {
    /// What the submission waited for.
    pub wait: Option<(FenceId, u64)>,
    /// What it signals when it ends.
    pub signal: Option<(FenceId, u64)>,
    /// Command lists in the submission.
    pub lists: usize,
    /// How many of them, from the first, were seen to end. `None` where the host marks
    /// whole submissions only. A host marks a limited number of lists, so this can stay
    /// below what did end.
    pub lists_ended: Option<usize>,
    /// Per-call marker state for each command list of this submission that was not seen to
    /// end, in submission order. Empty when per-call markers are off.
    pub open_lists: Vec<OpenListCalls>,
}

/// The kind of shader-invoking command recorded in a command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallKind {
    /// Non-indexed draw (`draw`).
    Draw,
    /// Indexed draw (`draw_indexed`).
    DrawIndexed,
    /// Indirect draw (`draw_indirect` without a count buffer).
    DrawIndirect,
    /// Counted indirect draw (`draw_indirect` with a count buffer).
    DrawIndirectCount,
    /// Indexed indirect draw (`draw_indexed_indirect` without a count buffer).
    DrawIndexedIndirect,
    /// Counted indexed indirect draw (`draw_indexed_indirect` with a count buffer).
    DrawIndexedIndirectCount,
    /// Mesh-task draw (`draw_mesh_tasks`).
    DrawMeshTasks,
    /// Indirect mesh-task draw (`draw_mesh_tasks_indirect` without a count buffer).
    DrawMeshTasksIndirect,
    /// Counted indirect mesh-task draw (`draw_mesh_tasks_indirect` with a count buffer).
    DrawMeshTasksIndirectCount,
    /// Direct compute dispatch (`dispatch`).
    Dispatch,
    /// Indirect compute dispatch (`dispatch_indirect` or `dispatch_indirect_ex`).
    DispatchIndirect,
    /// Host-internal compute dispatch (such as the indirect-dispatch clamp pass).
    InternalDispatch,
}

impl CallKind {
    /// Short label for diagnostic output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Draw => "draw",
            Self::DrawIndexed => "draw_indexed",
            Self::DrawIndirect => "draw_indirect",
            Self::DrawIndirectCount => "draw_indirect_count",
            Self::DrawIndexedIndirect => "draw_indexed_indirect",
            Self::DrawIndexedIndirectCount => "draw_indexed_indirect_count",
            Self::DrawMeshTasks => "draw_mesh_tasks",
            Self::DrawMeshTasksIndirect => "draw_mesh_tasks_indirect",
            Self::DrawMeshTasksIndirectCount => "draw_mesh_tasks_indirect_count",
            Self::Dispatch => "dispatch",
            Self::DispatchIndirect => "dispatch_indirect",
            Self::InternalDispatch => "internal_dispatch",
        }
    }
}

/// One shader-invoking call recorded in a command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallEntry {
    /// 1-based recording order within the command list.
    pub call: u32,
    /// What kind of draw or dispatch was recorded.
    pub kind: CallKind,
    /// Packed pipeline id (`(u64::from(generation) << 32) | u64::from(index)`, matching
    /// [`Id::to_u64`](crate::Id::to_u64)) for caller pipelines, or `0` for
    /// [`CallKind::InternalDispatch`].
    pub pipeline: u64,
}

/// State of per-call markers for one open command list at device loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallMarkStatus {
    /// Per-call marks were recorded and read from host-visible memory.
    ///
    /// `reached` is what the queue front end got to (`TOP_OF_PIPE`), so the stuck call is
    /// among `(finished + 1)..=reached`; `finished` (`BOTTOM_OF_PIPE`) may lag behind by
    /// writes that had not left the GPU's caches when the device stopped.
    Marked {
        /// Highest 1-based call number written at `TOP_OF_PIPE` (`0` if nothing reached).
        reached: u32,
        /// Highest 1-based call number written at `BOTTOM_OF_PIPE` (`0` if nothing finished).
        finished: u32,
    },
    /// The same recorded command list was submitted more than once while in flight, so its
    /// marker words cannot be attributed to one execution.
    Ambiguous,
    /// The command list had no call marks because the bounded call-marker ring was full
    /// when it began recording.
    RingFull,
    /// The command list had no call marks because the buffer-marker extension was missing
    /// or its memory could not be allocated.
    Unavailable,
}

/// Per-call marker reading for one open command list in an [`OpenSubmission`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenListCalls {
    /// 0-based position of this command list within the submission.
    pub list_index: usize,
    /// Total shader-invoking calls recorded in this list (may exceed the stored-entry cap).
    pub calls_recorded: u32,
    /// Marker status and (when marked) the `reached` / `finished` counts.
    pub status: CallMarkStatus,
    /// Recorded calls in `(finished + 1)..=reached`, capped at 32 entries. Empty when
    /// `reached == 0`, when all reached calls finished, when ambiguous or unmarked, or when
    /// the range lies past the 65,536 stored-entry cap.
    pub in_flight_calls: Vec<CallEntry>,
    /// Number of calls in `(finished + 1)..=reached` omitted from `in_flight_calls` due to
    /// the 32-entry report cap or the 65,536 stored-entry cap.
    pub omitted_calls: u32,
}

/// Reason an image's decoded start address may not match byte 0 of its backing
/// allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageStartCaveat {
    /// The decoded view starts at a mip level greater than 0.
    NonZeroBaseMip,
    /// The decoded view starts at an array layer greater than 0.
    NonZeroBaseLayer,
    /// The decoded view addresses the stencil plane of a combined depth/stencil
    /// image, which drivers may place at a non-zero offset after depth.
    StencilPlaneOffset,
    /// The hardware descriptor enables compression or carries a non-zero
    /// compression metadata address.
    CompressedOrMetadata,
    /// The hardware descriptor carries a non-zero base level or base array
    /// field that shifts the decoded base.
    DescriptorBaseOffset,
    /// The hardware descriptor uses an XOR-tiled swizzle mode whose low
    /// pipe/bank XOR bits were masked down to the tile block boundary.
    TileBlockAlignedDown,
}

impl ImageStartCaveat {
    /// Short label for diagnostic output.
    pub const fn label(self) -> &'static str {
        match self {
            Self::NonZeroBaseMip => "mip>0",
            Self::NonZeroBaseLayer => "layer>0",
            Self::StencilPlaneOffset => "stencil-plane",
            Self::CompressedOrMetadata => "compressed",
            Self::DescriptorBaseOffset => "base-offset",
            Self::TileBlockAlignedDown => "tile-aligned",
        }
    }
}

/// Sparse residency flags and tile counts for a live image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ImageSparseInfo {
    /// Image was created with sparse binding.
    pub sparse_binding: bool,
    /// Image was created with sparse residency.
    pub sparse_residency: bool,
    /// Number of tiles currently bound to pool memory, when known by the host.
    pub bound_tiles: Option<u64>,
    /// Number of tiles currently unbound, when known by the host.
    pub unbound_tiles: Option<u64>,
}

impl ImageSparseInfo {
    /// Whether either sparse flag is set on this image.
    pub const fn is_sparse(&self) -> bool {
        self.sparse_binding || self.sparse_residency
    }
}

/// Decoded GPU virtual address of one live image, or why it is unavailable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageAddress {
    /// Decoded start address in GPU virtual memory.
    Known {
        /// Start address in bytes.
        address: u64,
        /// `true` when the view starts at mip 0, layer 0, and the descriptor
        /// carries no compression or base-moving flags.
        exact_start: bool,
        /// Reasons `exact_start` is `false`; empty when `exact_start` is `true`.
        caveats: Vec<ImageStartCaveat>,
    },
    /// Address could not be obtained for this image.
    Unavailable {
        /// Short explanation of why this image's address is unavailable.
        reason: String,
    },
}

/// Address range and metadata for one live image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveImageAddress {
    /// Host texture identifier.
    pub id: TextureId,
    /// Texture format.
    pub format: Format,
    /// Texture dimensions `[width, height, depth]`.
    pub extent: [u32; 3],
    /// Number of mip levels.
    pub mip_levels: u32,
    /// Number of array layers.
    pub array_layers: u32,
    /// Required memory size in bytes.
    pub size: u64,
    /// Sparse residency flags and tile counts.
    pub sparse: ImageSparseInfo,
    /// Decoded start address or unavailability reason.
    pub address: ImageAddress,
}

/// Compact record for one recently destroyed image (bounded to
/// [`MAX_DESTROYED_IMAGE_ADDRESSES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestroyedImageAddress {
    /// Host texture identifier at the time of destruction.
    pub id: TextureId,
    /// Required memory size in bytes.
    pub size: u64,
    /// Decoded start address in GPU virtual memory.
    pub address: u64,
    /// Whether the decoded start address was exact.
    pub exact_start: bool,
    /// Host submission timeline value when the image was destroyed.
    pub destroyed_after_submission: u64,
    /// Milliseconds elapsed between destruction and the query.
    pub destroyed_ago_ms: u64,
}

/// Cross-check of decoded live image addresses against live memory bindings
/// reported by the driver's address binding report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageAddressVerification {
    /// Decoded live images bound to a memory object whose live binding range
    /// the driver reported.
    pub checked: u64,
    /// Subset of `checked` whose decoded address fell inside such a live
    /// binding.
    pub inside: u64,
    /// Subset of `checked` whose decoded address fell outside every live
    /// binding of that memory object.
    pub outside: u64,
    /// `true` when `checked > 0` and fewer than 95 % (`inside * 100 < checked * 95`)
    /// fell inside their live memory binding.
    pub unreliable: bool,
}

impl ImageAddressVerification {
    /// Compute verification counts and the 95 % reliability rule.
    pub const fn from_counts(inside: u64, outside: u64) -> Self {
        let checked = inside.saturating_add(outside);
        let unreliable = checked > 0
            && (inside as u128).saturating_mul(100) < (checked as u128).saturating_mul(95);
        Self {
            checked,
            inside,
            outside,
            unreliable,
        }
    }
}

/// Result of [`HostGpu::image_address_ranges`](crate::HostGpu::image_address_ranges).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageAddressRanges {
    /// Image address decoding is unavailable on this host or device.
    Unavailable {
        /// Why image address decoding is unavailable.
        reason: String,
    },
    /// Collected live and recently destroyed image address ranges.
    Available {
        /// Live images inspected within the query time budget.
        live: Vec<LiveImageAddress>,
        /// Recently destroyed images (at most [`MAX_DESTROYED_IMAGE_ADDRESSES`]),
        /// oldest to newest.
        destroyed: Vec<DestroyedImageAddress>,
        /// Whether older destroyed images were evicted from the bounded ring.
        destroyed_wrapped: bool,
        /// Cross-check against live memory bindings from the binding report.
        verification: ImageAddressVerification,
        /// Locks or portions skipped (for example because a lock was contended
        /// on the lost path or the 200 ms time budget expired).
        skipped: Vec<String>,
    },
}

/// One live or recently destroyed image referenced by
/// [`ImageAddressRanges::lookup`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageLookupEntry<'a> {
    /// A live image with its full metadata and sparse tile counts.
    Live {
        /// The live image record.
        image: &'a LiveImageAddress,
        /// Decoded start address of this image.
        address: u64,
        /// Whether `address` is exact.
        exact_start: bool,
    },
    /// A recently destroyed image.
    Destroyed(&'a DestroyedImageAddress),
}

impl<'a> ImageLookupEntry<'a> {
    /// The texture identifier of this entry.
    pub const fn id(&self) -> TextureId {
        match self {
            Self::Live { image, .. } => image.id,
            Self::Destroyed(d) => d.id,
        }
    }

    /// The decoded start address of this entry.
    pub const fn address(&self) -> u64 {
        match self {
            Self::Live { address, .. } => *address,
            Self::Destroyed(d) => d.address,
        }
    }

    /// The size in bytes of this entry.
    pub const fn size(&self) -> u64 {
        match self {
            Self::Live { image, .. } => image.size,
            Self::Destroyed(d) => d.size,
        }
    }

    /// Whether the decoded start address of this entry is exact.
    pub const fn exact_start(&self) -> bool {
        match self {
            Self::Live { exact_start, .. } => *exact_start,
            Self::Destroyed(d) => d.exact_start,
        }
    }

    /// Whether this entry represents a live image.
    pub const fn is_live(&self) -> bool {
        matches!(self, Self::Live { .. })
    }
}

/// One image whose range holds the queried fault address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageLookupHit<'a> {
    /// The matching live or destroyed image.
    pub entry: ImageLookupEntry<'a>,
    /// Byte offset of the fault address from the image's start address.
    pub offset: u64,
}

/// Nearest image below or above a fault address that lies outside all image
/// ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageLookupNeighbour<'a> {
    /// The neighbouring live or destroyed image.
    pub entry: ImageLookupEntry<'a>,
    /// Byte distance from the fault address to the nearest edge of this image
    /// (`fault - (start + size)` for `below`, `start - fault` for `above`).
    pub distance: u64,
}

/// Result of looking up a faulting GPU address in [`ImageAddressRanges`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageAddressLookup<'a> {
    /// Image address decoding was unavailable on this host.
    Unavailable {
        /// Why image address decoding was unavailable.
        reason: &'a str,
    },
    /// One or more live or recently destroyed images contain the address.
    Inside {
        /// Matching images whose range `[address, address + size)` contains
        /// the fault address (live images first, then newest destroyed images).
        hits: Vec<ImageLookupHit<'a>>,
        /// Cross-check reliability summary from the parent query.
        verification: ImageAddressVerification,
    },
    /// No image range contains the address; nearest neighbours below and above
    /// are returned when present.
    Outside {
        /// Nearest image whose range ends at or below the fault address.
        below: Option<ImageLookupNeighbour<'a>>,
        /// Nearest image whose range starts above the fault address.
        above: Option<ImageLookupNeighbour<'a>>,
        /// Cross-check reliability summary from the parent query.
        verification: ImageAddressVerification,
    },
}

impl ImageAddressRanges {
    /// Look up `address` against all decoded live and recently destroyed image
    /// ranges.
    ///
    /// Returns [`ImageAddressLookup::Inside`] with every matching live image
    /// (smallest offset first) followed by matching destroyed images (newest
    /// first). When no image range holds `address`, returns
    /// [`ImageAddressLookup::Outside`] with the nearest image ending at or
    /// below `address` and the nearest image starting above `address`.
    pub fn lookup<'a>(&'a self, address: u64) -> ImageAddressLookup<'a> {
        let Self::Available {
            live,
            destroyed,
            verification,
            ..
        } = self
        else {
            let Self::Unavailable { reason } = self else {
                unreachable!()
            };
            return ImageAddressLookup::Unavailable { reason };
        };
        if address == 0 {
            return ImageAddressLookup::Outside {
                below: None,
                above: None,
                verification: *verification,
            };
        }

        let mut live_hits: Vec<ImageLookupHit<'a>> = Vec::new();
        let mut destroyed_hits: Vec<ImageLookupHit<'a>> = Vec::new();
        // (distance, tier: 0=live 1=destroyed, rank)
        let mut best_below: Option<((u64, u8, usize), ImageLookupNeighbour<'a>)> = None;
        let mut best_above: Option<((u64, u8, usize), ImageLookupNeighbour<'a>)> = None;

        let mut consider_outside = |entry: ImageLookupEntry<'a>, tier: u8, rank: usize| {
            let start = entry.address();
            let size = entry.size();
            if start <= address {
                // Not inside, so `address - start >= size` and `start + size <= address`.
                let end = start.saturating_add(size);
                let distance = address.saturating_sub(end);
                let key = (distance, tier, rank);
                if best_below.as_ref().is_none_or(|(best, _)| key < *best) {
                    best_below = Some((key, ImageLookupNeighbour { entry, distance }));
                }
            } else {
                let distance = start - address;
                let key = (distance, tier, rank);
                if best_above.as_ref().is_none_or(|(best, _)| key < *best) {
                    best_above = Some((key, ImageLookupNeighbour { entry, distance }));
                }
            }
        };

        for (rank, image) in live.iter().enumerate() {
            let ImageAddress::Known {
                address: start,
                exact_start,
                ..
            } = image.address
            else {
                continue;
            };
            if start == 0 || image.size == 0 {
                continue;
            }
            let entry = ImageLookupEntry::Live {
                image,
                address: start,
                exact_start,
            };
            if address >= start && address - start < image.size {
                live_hits.push(ImageLookupHit {
                    entry,
                    offset: address - start,
                });
            } else if live_hits.is_empty() && destroyed_hits.is_empty() {
                consider_outside(entry, 0, rank);
            }
        }

        for (rank, record) in destroyed.iter().rev().enumerate() {
            if record.address == 0 || record.size == 0 {
                continue;
            }
            let entry = ImageLookupEntry::Destroyed(record);
            if address >= record.address && address - record.address < record.size {
                destroyed_hits.push(ImageLookupHit {
                    entry,
                    offset: address - record.address,
                });
            } else if live_hits.is_empty() && destroyed_hits.is_empty() {
                consider_outside(entry, 1, rank);
            }
        }

        if !live_hits.is_empty() || !destroyed_hits.is_empty() {
            live_hits.sort_unstable_by_key(|hit| (hit.offset, hit.entry.id()));
            live_hits.extend(destroyed_hits);
            return ImageAddressLookup::Inside {
                hits: live_hits,
                verification: *verification,
            };
        }

        ImageAddressLookup::Outside {
            below: best_below.map(|(_, neighbour)| neighbour),
            above: best_above.map(|(_, neighbour)| neighbour),
            verification: *verification,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live_img(id: u32, address: u64, size: u64, sparse: bool) -> LiveImageAddress {
        LiveImageAddress {
            id: TextureId::new(id, 0),
            format: Format::R8G8B8A8Unorm,
            extent: [256, 256, 1],
            mip_levels: 4,
            array_layers: 1,
            size,
            sparse: if sparse {
                ImageSparseInfo {
                    sparse_binding: true,
                    sparse_residency: true,
                    bound_tiles: Some(3),
                    unbound_tiles: Some(5),
                }
            } else {
                ImageSparseInfo::default()
            },
            address: ImageAddress::Known {
                address,
                exact_start: true,
                caveats: Vec::new(),
            },
        }
    }

    fn destroyed_img(id: u32, address: u64, size: u64, sub: u64) -> DestroyedImageAddress {
        DestroyedImageAddress {
            id: TextureId::new(id, 1),
            size,
            address,
            exact_start: true,
            destroyed_after_submission: sub,
            destroyed_ago_ms: 12,
        }
    }

    #[test]
    fn verification_marks_below_95_percent_unreliable() {
        let none = ImageAddressVerification::from_counts(0, 0);
        assert_eq!(none.checked, 0);
        assert!(!none.unreliable);

        let exact_95 = ImageAddressVerification::from_counts(19, 1);
        assert_eq!(
            (exact_95.checked, exact_95.inside, exact_95.outside),
            (20, 19, 1)
        );
        assert!(!exact_95.unreliable);

        let below_95 = ImageAddressVerification::from_counts(18, 2);
        assert_eq!(
            (below_95.checked, below_95.inside, below_95.outside),
            (20, 18, 2)
        );
        assert!(below_95.unreliable);

        assert!(!ImageAddressVerification::from_counts(95, 5).unreliable);
        assert!(ImageAddressVerification::from_counts(94, 6).unreliable);
        assert!(ImageAddressVerification::from_counts(0, 1).unreliable);
        assert!(!ImageAddressVerification::from_counts(1, 0).unreliable);
    }

    #[test]
    fn lookup_finds_inside_between_below_above_and_destroyed() {
        let ranges = ImageAddressRanges::Available {
            live: vec![
                live_img(1, 0x2000_0000, 0x10_0000, true),
                live_img(2, 0x4000_0000, 0x20_0000, false),
            ],
            destroyed: vec![
                destroyed_img(3, 0x3000_0000, 0x10_0000, 5),
                destroyed_img(4, 0x3000_0000, 0x10_0000, 9),
            ],
            destroyed_wrapped: false,
            verification: ImageAddressVerification::from_counts(10, 0),
            skipped: Vec::new(),
        };

        // Inside live sparse image.
        match ranges.lookup(0x2005_4000) {
            ImageAddressLookup::Inside { hits, verification } => {
                assert!(!verification.unreliable);
                assert_eq!(hits.len(), 1);
                assert_eq!(hits[0].offset, 0x5_4000);
                assert_eq!(hits[0].entry.id(), TextureId::new(1, 0));
                if let ImageLookupEntry::Live { image, .. } = hits[0].entry {
                    assert!(image.sparse.is_sparse());
                    assert_eq!(image.sparse.bound_tiles, Some(3));
                    assert_eq!(image.sparse.unbound_tiles, Some(5));
                } else {
                    panic!("expected live image hit");
                }
            }
            other => panic!("expected Inside, got {other:?}"),
        }

        // Inside destroyed image: newest destroyed first.
        match ranges.lookup(0x3000_1234) {
            ImageAddressLookup::Inside { hits, .. } => {
                assert_eq!(hits.len(), 2);
                assert_eq!(hits[0].entry.id(), TextureId::new(4, 1));
                assert_eq!(hits[1].entry.id(), TextureId::new(3, 1));
                assert_eq!(hits[0].offset, 0x1234);
            }
            other => panic!("expected Inside, got {other:?}"),
        }

        // Between live 1 (ends 0x2010_0000) and destroyed 3/4 (starts 0x3000_0000).
        match ranges.lookup(0x2500_0000) {
            ImageAddressLookup::Outside {
                below: Some(below),
                above: Some(above),
                ..
            } => {
                assert_eq!(below.entry.id(), TextureId::new(1, 0));
                assert_eq!(below.distance, 0x2500_0000 - 0x2010_0000);
                assert_eq!(above.entry.id(), TextureId::new(4, 1));
                assert_eq!(above.distance, 0x3000_0000 - 0x2500_0000);
            }
            other => panic!("expected Outside with below and above, got {other:?}"),
        }

        // Below all images.
        match ranges.lookup(0x1000_0000) {
            ImageAddressLookup::Outside {
                below: None,
                above: Some(above),
                ..
            } => {
                assert_eq!(above.entry.id(), TextureId::new(1, 0));
                assert_eq!(above.distance, 0x1000_0000);
            }
            other => panic!("expected Outside below all, got {other:?}"),
        }

        // Above all images.
        match ranges.lookup(0x5000_0000) {
            ImageAddressLookup::Outside {
                below: Some(below),
                above: None,
                ..
            } => {
                assert_eq!(below.entry.id(), TextureId::new(2, 0));
                assert_eq!(below.distance, 0x5000_0000 - 0x4020_0000);
            }
            other => panic!("expected Outside above all, got {other:?}"),
        }

        // Address 0 returns Outside with no neighbours.
        assert!(matches!(
            ranges.lookup(0),
            ImageAddressLookup::Outside {
                below: None,
                above: None,
                ..
            }
        ));
    }
}
