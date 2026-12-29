//! V6 (RFC 0009): reserved (sparse, tiled) resources.
//!
//! A reserved buffer or texture has an address range but no memory. Its
//! storage is divided into tiles of [`TILE_BYTES`], and
//! [`HostGpu::update_tile_mappings`](crate::HostGpu::update_tile_mappings)
//! points each tile at a tile of a [`TilePoolId`] or at nothing. A reserved
//! resource is an ordinary [`BufferId`] or [`TextureId`] afterwards: it is
//! bound, copied and destroyed through the required methods.
//!
//! Every method that takes these types is a default method that answers
//! [`GpuError::Unsupported`]. Two flags report
//! what a host overrides:
//!
//! - [`Features::sparse_textures`](crate::device::Features::sparse_textures):
//!   reserved 2D textures, tile pools, the tiling query and texture mappings.
//! - [`Features::sparse_resources`](crate::device::Features::sparse_resources):
//!   reserved buffers. No host in this repository implements them yet.
//!
//! # Reserved textures
//!
//! A reserved texture is 2D (layers and mips are allowed), single-sampled, in
//! a colour format, in [`MemoryClass::Device`]. Its levels below
//! [`TextureTiling::first_tail_mip`] are divided into tiles of
//! [`TextureTiling::tile_width`] by [`TextureTiling::tile_height`] texels; the
//! levels from there on form the mip tail, which is mapped as a run of
//! [`TextureTiling::tail_tiles`] tiles.
//!
//! - Reading an unmapped tile gives zero. Writes and copies to it are
//!   dropped.
//! - A newly mapped tile holds undefined data until it is written. Mapping
//!   tiles that are mapped already makes them new again, unless exactly the
//!   mapping in place is repeated.
//! - One [`TileMapping`] takes its pool tiles as a whole. Which texture tile
//!   of its rectangle holds which of them is the device's choice, so they can
//!   be mapped again only when none of its tiles is still mapped by it: after
//!   all of them are unmapped or mapped elsewhere, or the texture destroyed.
//!   Map per level what comes and goes per level, and per tile what comes and
//!   goes per tile.
//! - Mappings of one call that follow each other, stack into a rectangle and
//!   take consecutive pool tiles count as one. A host binds such a rectangle
//!   in one piece ([`plan_binds`]), and what a bind costs a driver tends to
//!   follow the number of pieces, not of tiles.
//! - Destroying a reserved texture frees its pool tiles for new mappings at
//!   once, because a later mapping is ordered after the earlier work.
//! - Destroying a tile pool is allowed while tiles still map into it: the
//!   host keeps the memory until the last such mapping is gone and the work
//!   submitted before has finished. No new mapping may name the pool.

mod table;

pub use table::{TileBind, TileChange, TileRun, TileTable, plan_binds};

use crate::command::{Extent3, Offset3};
use crate::error::{GpuError, GpuResult};
use crate::handle::{BufferId, TextureId, TilePoolId};
use crate::resource::{Format, MemoryClass, TextureDesc, TextureDimension};

/// The bytes in one tile: 64 KiB, the tile size of D3D12-family tiled
/// resources and the standard sparse block size on Vulkan.
pub const TILE_BYTES: u64 = 64 * 1024;

/// A pool of tile memory to create.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TilePoolDesc {
    /// The number of [`TILE_BYTES`] tiles; must be non-zero.
    pub tile_count: u32,
}

impl TilePoolDesc {
    /// A pool of `tile_count` tiles.
    pub const fn new(tile_count: u32) -> Self {
        Self { tile_count }
    }

    /// The pool's size in bytes.
    pub const fn bytes(&self) -> u64 {
        self.tile_count as u64 * TILE_BYTES
    }
}

/// The reserved resource a tile region belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TiledResource {
    /// A reserved buffer. Its tiles are numbered from byte 0 in
    /// [`TILE_BYTES`] steps.
    Buffer(BufferId),
    /// One mip of one array layer of a reserved texture, in tiles of the
    /// texture's 64 KiB tile shape.
    ///
    /// The mip tail is addressed as `mip` =
    /// [`TextureTiling::first_tail_mip`] and `layer` = the tail's index (0
    /// when [`TextureTiling::tail_count`] is 1). Its region is a run of tail
    /// tiles: `origin.x` is the first one and `extent.width` how many, with
    /// `y`/`z` 0 and `height`/`depth` 1.
    Texture {
        /// The texture.
        texture: TextureId,
        /// The mip level.
        mip: u32,
        /// The array layer.
        layer: u32,
    },
}

/// A box of tiles in one reserved resource.
///
/// `origin` and `extent` count tiles, not bytes or texels. A buffer region
/// uses `x` and `width` only, with `y`/`z` 0 and `height`/`depth` 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileRegion {
    /// The resource and, for a texture, the subresource.
    pub resource: TiledResource,
    /// The first tile.
    pub origin: Offset3,
    /// The tiles on each axis.
    pub extent: Extent3,
}

impl TileRegion {
    /// `tile_count` tiles of `buffer` starting at tile `first_tile`.
    pub const fn buffer(buffer: BufferId, first_tile: u32, tile_count: u32) -> Self {
        Self {
            resource: TiledResource::Buffer(buffer),
            origin: Offset3::new(first_tile, 0, 0),
            extent: Extent3::new(tile_count, 1, 1),
        }
    }

    /// A box of tiles in `mip` of `layer` of `texture`.
    pub const fn texture(
        texture: TextureId,
        mip: u32,
        layer: u32,
        origin: Offset3,
        extent: Extent3,
    ) -> Self {
        Self {
            resource: TiledResource::Texture {
                texture,
                mip,
                layer,
            },
            origin,
            extent,
        }
    }

    /// The number of tiles the region covers.
    pub const fn tile_count(&self) -> u64 {
        self.extent.width as u64 * self.extent.height as u64 * self.extent.depth as u64
    }
}

/// Where a region's tiles get their memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileBacking {
    /// The pool.
    pub pool: TilePoolId,
    /// The pool tile the region's first tile maps to; the rest follow in
    /// order, `x` fastest, then `y`, then `z`.
    pub first_tile: u32,
}

/// One change to a reserved resource's tile mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileMapping {
    /// The tiles that change.
    pub region: TileRegion,
    /// The memory they map to, or `None` to unmap them.
    pub backing: Option<TileBacking>,
}

impl TileMapping {
    /// Map `region` onto consecutive tiles of `pool` from `first_tile`.
    pub const fn map(region: TileRegion, pool: TilePoolId, first_tile: u32) -> Self {
        Self {
            region,
            backing: Some(TileBacking { pool, first_tile }),
        }
    }

    /// Leave `region` without memory.
    pub const fn unmap(region: TileRegion) -> Self {
        Self {
            region,
            backing: None,
        }
    }
}

/// The reason a reserved texture is refused.
const SPARSE_TEXTURES: &str = "sparse textures";

/// The 64 KiB tile shape in texels of the Vulkan and D3D12 standard 2D tile
/// shapes, or `None` for a format that has none.
pub fn standard_tile_shape(format: Format) -> Option<(u32, u32)> {
    let (width, height) = match format.block_bytes()? {
        1 => (256, 256),
        2 => (256, 128),
        4 => (128, 128),
        8 => (128, 64),
        16 => (64, 64),
        _ => return None,
    };
    let (block_width, block_height) = format.block_extent();
    Some((width * block_width, height * block_height))
}

/// Refuse the descriptions no host makes a reserved texture of.
///
/// Only a 2D, single-sampled colour texture in [`MemoryClass::Device`] can be
/// reserved. The rules every texture has (non-zero extents, mip and layer
/// counts) are the host's to check first.
pub fn check_reserved_texture(desc: &TextureDesc) -> GpuResult<()> {
    if desc.dimension != TextureDimension::D2
        || desc.sample_count != 1
        || desc.depth != 1
        || desc.format.is_depth_stencil()
        || desc.memory != MemoryClass::Device
    {
        return Err(GpuError::Unsupported(SPARSE_TEXTURES));
    }
    Ok(())
}

/// How a reserved texture is divided into tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureTiling {
    /// Texels across one tile.
    pub tile_width: u32,
    /// Texels down one tile.
    pub tile_height: u32,
    /// The first level of the mip tail; the texture's `mip_levels` when it
    /// has no tail.
    pub first_tail_mip: u32,
    /// Tiles in one mip tail; 0 without a tail.
    pub tail_tiles: u32,
    /// Mip tails: the texture's `array_layers`, 1 when all layers share one,
    /// 0 without a tail.
    pub tail_count: u32,
}

impl TextureTiling {
    /// The tiles across and down level `mip` of a texture of `width` by
    /// `height` texels, for a level below the tail.
    pub const fn level_tiles(&self, width: u32, height: u32, mip: u32) -> (u32, u32) {
        let mip_width = if mip < 32 { width >> mip } else { 0 };
        let mip_height = if mip < 32 { height >> mip } else { 0 };
        let mip_width = if mip_width == 0 { 1 } else { mip_width };
        let mip_height = if mip_height == 0 { 1 } else { mip_height };
        (
            mip_width.div_ceil(self.tile_width),
            mip_height.div_ceil(self.tile_height),
        )
    }
}

/// Where one tile of a reserved texture is: a level and a layer with the
/// tile's column and row, or a mip tail (`mip` = first tail level, `layer` =
/// tail index) with the tile's position in the tail as `x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureTile {
    /// The mip level.
    pub mip: u32,
    /// The array layer, or the tail's index.
    pub layer: u32,
    /// The tile's row; 0 in a tail.
    pub y: u32,
    /// The tile's column, or its position in the tail.
    pub x: u32,
}

/// Bytes of a host's reserved textures and tile pools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SparseMemoryStats {
    /// Address space of the live reserved textures.
    pub reserved_bytes: u64,
    /// Bytes of texture tiles that are mapped to pool tiles now.
    pub bound_bytes: u64,
    /// Memory the host bound to reserved textures on its own account, outside
    /// the pools: what a device asks for besides their tiles.
    pub host_bytes: u64,
    /// Device memory held by tile pools, mapped or not, destroyed pools
    /// that still wait included.
    pub pool_bytes: u64,
    /// Binds the host's driver has refused. What one of them held stays
    /// recorded and is tried again, so this counts attempts.
    pub failed_binds: u64,
    /// The entries of the binds made so far: a rectangle of tiles bound in
    /// one piece is one. A driver's cost tends to follow this count.
    pub binds: u64,
}

/// Where the time of a host's fenced mappings and binds went, since the host was made. All
/// times are in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SparseTimingStats {
    /// Binds handed to the driver, the refused ones included.
    pub bind_calls: u64,
    /// Tiles in the binds the driver took, mapped and unmapped.
    pub bind_tiles: u64,
    /// Images those binds named, summed over the calls.
    pub bind_images: u64,
    /// Time from the moment the last thing a bind waited for was done until the bind was, summed
    /// over the binds, which run one after another. Work that waits for a bind stands still for
    /// no longer than this.
    pub bind_gap_micros: u64,
    /// The longest of them.
    pub bind_gap_micros_max: u64,
    /// Time in those calls.
    pub bind_call_micros: u64,
    /// The longest of them.
    pub bind_call_micros_max: u64,
    /// Time the host's bind thread waited for its queue before a call.
    pub bind_queue_lock_micros: u64,
    /// Time fenced mapping calls waited for the host's submission lock.
    pub map_lock_micros: u64,
    /// Time they held it, which every submission and present may stand behind.
    pub map_held_micros: u64,
    /// Submissions, and fenced mappings, held back until the driver had a bind they have to
    /// follow. The calling thread waits without holding a lock that another submission needs.
    pub held: u64,
    /// Time they were held back.
    pub held_micros: u64,
    /// The longest one of them was.
    pub held_micros_max: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_are_64_kib_and_regions_count_tiles() {
        assert_eq!(TILE_BYTES, 65_536);
        assert_eq!(TilePoolDesc::new(3).bytes(), 3 * 65_536);
        // A full-width pool does not overflow its byte count.
        assert_eq!(
            TilePoolDesc::new(u32::MAX).bytes(),
            u32::MAX as u64 * TILE_BYTES
        );

        let buffer = TileRegion::buffer(BufferId::new(1, 0), 2, 5);
        assert_eq!(buffer.origin, Offset3::new(2, 0, 0));
        assert_eq!(buffer.tile_count(), 5);

        let texture = TileRegion::texture(
            TextureId::new(0, 0),
            1,
            0,
            Offset3::new(0, 1, 0),
            Extent3::new(2, 3, 1),
        );
        assert_eq!(texture.tile_count(), 6);
        assert!(matches!(
            texture.resource,
            TiledResource::Texture {
                mip: 1,
                layer: 0,
                ..
            }
        ));
    }

    #[test]
    fn a_mapping_either_names_pool_tiles_or_unmaps() {
        let region = TileRegion::buffer(BufferId::new(0, 0), 0, 4);
        let pool = TilePoolId::new(2, 1);
        let mapped = TileMapping::map(region, pool, 8);
        assert_eq!(
            mapped.backing,
            Some(TileBacking {
                pool,
                first_tile: 8
            })
        );
        assert_eq!(TileMapping::unmap(region).backing, None);
    }
}
