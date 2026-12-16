//! V6 (API only, RFC 0009): reserved (sparse, tiled) resources.
//!
//! A reserved buffer or texture has an address range but no memory. Its
//! storage is divided into tiles of [`TILE_BYTES`], and
//! [`HostGpu::update_tile_mappings`](crate::HostGpu::update_tile_mappings)
//! points each tile at a tile of a [`TilePoolId`] or at nothing. A reserved
//! resource is an ordinary [`BufferId`] or [`TextureId`] afterwards: it is
//! bound, copied and destroyed through the required methods.
//!
//! Every method that takes these types is a default method: a host that does
//! not override it answers
//! [`GpuError::Unsupported`](crate::GpuError::Unsupported)`("sparse resources")`
//! and reports [`Features::sparse_resources`](crate::device::Features::sparse_resources)
//! as `false`. No host in this repository implements them yet.

use crate::command::{Extent3, Offset3};
use crate::handle::{BufferId, TextureId, TilePoolId};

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
