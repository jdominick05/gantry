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
//! - A newly mapped tile holds undefined data until it is written.
//! - One pool tile backs at most one texture tile at a time. Mapping it a
//!   second time is refused until it is unmapped or its texture destroyed.
//! - Destroying a reserved texture frees its pool tiles for new mappings at
//!   once, because a later mapping is ordered after the earlier work.
//! - Destroying a tile pool is allowed while tiles still map into it: the
//!   host keeps the memory until the last such mapping is gone and the work
//!   submitted before has finished. No new mapping may name the pool.

use std::collections::BTreeMap;
use std::collections::HashMap;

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

/// One tile whose backing a call to [`TileTable::apply`] changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileChange {
    /// The texture.
    pub texture: TextureId,
    /// The tile in it.
    pub tile: TextureTile,
    /// The pool and pool tile it maps to now, or `None`.
    pub backing: Option<(TilePoolId, u32)>,
}

#[derive(Debug)]
struct TiledTexture {
    tiling: TextureTiling,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    mapped: BTreeMap<TextureTile, (TilePoolId, u32)>,
}

#[derive(Debug)]
struct PoolTiles {
    owners: HashMap<u32, (TextureId, TextureTile)>,
    tile_count: u32,
    destroyed: bool,
}

/// Which pool tile backs each tile of a host's reserved textures.
///
/// This is the bookkeeping every host shares, so that they refuse the same
/// calls: a host registers its textures and pools here, and
/// [`apply`](Self::apply) checks a whole batch of mappings before anything
/// reaches a device.
#[derive(Debug, Default)]
pub struct TileTable {
    textures: HashMap<TextureId, TiledTexture>,
    pools: HashMap<TilePoolId, PoolTiles>,
    mapped_tiles: u64,
}

impl TileTable {
    /// Track a reserved texture created from `desc`.
    pub fn insert_texture(&mut self, id: TextureId, desc: &TextureDesc, tiling: TextureTiling) {
        self.textures.insert(
            id,
            TiledTexture {
                tiling,
                width: desc.width,
                height: desc.height,
                mip_levels: desc.mip_levels,
                array_layers: desc.array_layers,
                mapped: BTreeMap::new(),
            },
        );
    }

    /// Track a tile pool of `tile_count` tiles.
    pub fn insert_pool(&mut self, id: TilePoolId, tile_count: u32) {
        self.pools.insert(
            id,
            PoolTiles {
                owners: HashMap::new(),
                tile_count,
                destroyed: false,
            },
        );
    }

    /// The tiling of a tracked texture.
    pub fn tiling(&self, texture: TextureId) -> Option<TextureTiling> {
        self.textures.get(&texture).map(|t| t.tiling)
    }

    /// The mapped tiles of `texture` in level, layer, row and column order.
    pub fn mapped(
        &self,
        texture: TextureId,
    ) -> impl Iterator<Item = (TextureTile, TilePoolId, u32)> + '_ {
        self.textures
            .get(&texture)
            .into_iter()
            .flat_map(|t| t.mapped.iter())
            .map(|(&tile, &(pool, index))| (tile, pool, index))
    }

    /// How many texture tiles are mapped, over all textures.
    pub const fn mapped_tiles(&self) -> u64 {
        self.mapped_tiles
    }

    /// Stop tracking `texture`, freeing its pool tiles.
    ///
    /// Returns the destroyed pools that no texture maps into any more; the
    /// table forgets them.
    pub fn remove_texture(&mut self, texture: TextureId) -> Vec<TilePoolId> {
        let Some(removed) = self.textures.remove(&texture) else {
            return Vec::new();
        };
        for &(pool, index) in removed.mapped.values() {
            if let Some(pool) = self.pools.get_mut(&pool) {
                pool.owners.remove(&index);
            }
        }
        self.mapped_tiles -= removed.mapped.len() as u64;
        self.take_unused_pools()
    }

    /// Mark `pool` destroyed: no new mapping may name it.
    ///
    /// Returns `true` when no texture maps into it, in which case the table
    /// forgets it and the host may release its memory after the work already
    /// submitted.
    pub fn destroy_pool(&mut self, pool: TilePoolId) -> bool {
        let Some(tiles) = self.pools.get_mut(&pool) else {
            return false;
        };
        if tiles.destroyed {
            return false;
        }
        tiles.destroyed = true;
        let unused = tiles.owners.is_empty();
        if unused {
            self.pools.remove(&pool);
        }
        unused
    }

    fn take_unused_pools(&mut self) -> Vec<TilePoolId> {
        let unused: Vec<TilePoolId> = self
            .pools
            .iter()
            .filter(|(_, pool)| pool.destroyed && pool.owners.is_empty())
            .map(|(&id, _)| id)
            .collect();
        for id in &unused {
            self.pools.remove(id);
        }
        unused
    }

    /// Apply `mappings` in order, all of them or none.
    ///
    /// Returns the tiles whose backing differs from before the call, one
    /// entry each, and the destroyed pools that no texture maps into any more.
    ///
    /// # Errors
    ///
    /// - [`GpuError::Unsupported`] for a buffer region.
    /// - [`GpuError::InvalidHandle`] for a texture that is not reserved, or a
    ///   pool that does not exist or was destroyed.
    /// - [`GpuError::OutOfRange`] for tiles outside the level, the tail or
    ///   the pool.
    /// - [`GpuError::InvalidArgument`] for an empty region, or a pool tile
    ///   that already backs another texture tile.
    pub fn apply(
        &mut self,
        mappings: &[TileMapping],
    ) -> GpuResult<(Vec<TileChange>, Vec<TilePoolId>)> {
        // What each touched tile had before this call.
        let mut before: BTreeMap<(u32, u32, TextureTile), (TextureId, Option<(TilePoolId, u32)>)> =
            BTreeMap::new();
        let result = mappings
            .iter()
            .try_for_each(|mapping| self.apply_one(mapping, &mut before));
        if let Err(error) = result {
            // Free every touched tile first, so that restoring cannot collide.
            for (&(_, _, tile), &(texture, _)) in &before {
                self.set(texture, tile, None);
            }
            for (&(_, _, tile), &(texture, old)) in &before {
                self.set(texture, tile, old);
            }
            return Err(error);
        }
        let changes = before
            .into_iter()
            .filter_map(|((_, _, tile), (texture, old))| {
                let backing = self.textures.get(&texture)?.mapped.get(&tile).copied();
                (backing != old).then_some(TileChange {
                    texture,
                    tile,
                    backing,
                })
            })
            .collect();
        Ok((changes, self.take_unused_pools()))
    }

    fn apply_one(
        &mut self,
        mapping: &TileMapping,
        before: &mut BTreeMap<(u32, u32, TextureTile), (TextureId, Option<(TilePoolId, u32)>)>,
    ) -> GpuResult<()> {
        let region = mapping.region;
        let TiledResource::Texture {
            texture,
            mip,
            layer,
        } = region.resource
        else {
            return Err(GpuError::Unsupported("sparse resources"));
        };
        let tiled = self.textures.get(&texture).ok_or(GpuError::InvalidHandle)?;
        let count = region.tile_count();
        if count == 0 {
            return Err(GpuError::InvalidArgument("empty tile region"));
        }
        let tiling = tiled.tiling;
        let (columns, rows) = if mip < tiling.first_tail_mip {
            if layer >= tiled.array_layers || mip >= tiled.mip_levels {
                return Err(GpuError::OutOfRange);
            }
            tiling.level_tiles(tiled.width, tiled.height, mip)
        } else {
            if mip != tiling.first_tail_mip || layer >= tiling.tail_count {
                return Err(GpuError::OutOfRange);
            }
            (tiling.tail_tiles, 1)
        };
        let (origin, extent) = (region.origin, region.extent);
        let outside =
            |at: u32, size: u32, limit: u32| at.checked_add(size).is_none_or(|end| end > limit);
        if origin.z != 0
            || extent.depth != 1
            || outside(origin.x, extent.width, columns)
            || outside(origin.y, extent.height, rows)
        {
            return Err(GpuError::OutOfRange);
        }
        if let Some(backing) = mapping.backing {
            let pool = self
                .pools
                .get(&backing.pool)
                .filter(|pool| !pool.destroyed)
                .ok_or(GpuError::InvalidHandle)?;
            if u64::from(backing.first_tile) + count > u64::from(pool.tile_count) {
                return Err(GpuError::OutOfRange);
            }
        }
        let tiles = (origin.y..origin.y + extent.height).flat_map(|y| {
            (origin.x..origin.x + extent.width).map(move |x| TextureTile { mip, layer, y, x })
        });
        // The region is replaced as a whole, so its own old pool tiles never
        // count against its new ones.
        for tile in tiles.clone() {
            let old = self.textures[&texture].mapped.get(&tile).copied();
            before
                .entry((texture.index(), texture.generation(), tile))
                .or_insert((texture, old));
            self.set(texture, tile, None);
        }
        if let Some(backing) = mapping.backing {
            for (offset, tile) in (0..).zip(tiles) {
                let index = backing.first_tile + offset;
                if self.pools[&backing.pool].owners.contains_key(&index) {
                    return Err(GpuError::InvalidArgument(
                        "pool tile already backs another texture tile",
                    ));
                }
                self.set(texture, tile, Some((backing.pool, index)));
            }
        }
        Ok(())
    }

    fn set(&mut self, texture: TextureId, tile: TextureTile, new: Option<(TilePoolId, u32)>) {
        let Some(tiled) = self.textures.get_mut(&texture) else {
            return;
        };
        let old = match new {
            Some(new) => tiled.mapped.insert(tile, new),
            None => tiled.mapped.remove(&tile),
        };
        if let Some((pool, index)) = old {
            self.mapped_tiles -= 1;
            if let Some(pool) = self.pools.get_mut(&pool) {
                pool.owners.remove(&index);
            }
        }
        if let Some((pool, index)) = new {
            self.mapped_tiles += 1;
            if let Some(pool) = self.pools.get_mut(&pool) {
                pool.owners.insert(index, (texture, tile));
            }
        }
    }
}

/// Bytes of a host's reserved textures and tile pools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SparseMemoryStats {
    /// Address space of the live reserved textures.
    pub reserved_bytes: u64,
    /// Bytes of texture tiles that are mapped to pool tiles now.
    pub bound_bytes: u64,
    /// Device memory held by tile pools, mapped or not, destroyed pools
    /// that still wait included.
    pub pool_bytes: u64,
    /// Binds the host's driver has refused. What one of them held stays
    /// recorded and is tried again, so this counts attempts.
    pub failed_binds: u64,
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
