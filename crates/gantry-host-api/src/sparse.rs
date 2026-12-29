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
    /// The mapping that gave the tile its backing, or `None` when unmapped.
    pub run: Option<TileRun>,
}

/// The pool tiles one mapping took. They back the mapping's rectangle of tiles
/// as a whole, so a host may bind the rectangle in one piece; which tile gets
/// which of them is then the device's choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileRun {
    /// Tells the runs of one table apart.
    pub id: u64,
    /// The first pool tile.
    pub first_tile: u32,
    /// How many tiles the mapping covered.
    pub tiles: u32,
}

#[derive(Debug)]
struct TiledTexture {
    tiling: TextureTiling,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    mapped: BTreeMap<TextureTile, Mapped>,
}

/// One mapped tile: its pool tile and the run it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mapped {
    pool: TilePoolId,
    index: u32,
    run: u64,
}

/// The rectangle a mapping covered and where its pool tiles are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    pool: TilePoolId,
    first: u32,
    count: u32,
    x: u32,
    y: u32,
    width: u32,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    shape: Shape,
    /// The tiles still mapped by it. Its pool tiles are taken while any is.
    live: u32,
}

#[derive(Debug)]
struct PoolTiles {
    /// The run that holds each taken pool tile.
    owners: HashMap<u32, u64>,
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
    runs: HashMap<u64, Run>,
    /// The id of the newest run; ids start at 1 and are not reused.
    last_run: u64,
    mapped_tiles: u64,
}

/// What [`TileTable::apply`] touched, to undo it or to tell what changed.
#[derive(Default)]
struct Touched {
    /// What each touched tile had before the call.
    tiles: BTreeMap<(u32, u32, TextureTile), (TextureId, Option<Mapped>)>,
    /// The runs that existed before and lost a tile.
    runs: HashMap<u64, Run>,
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
            .map(|(&tile, mapped)| (tile, mapped.pool, mapped.index))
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
        for mapped in removed.mapped.values() {
            self.release(mapped.run);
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
    /// The pool tiles of one mapping become free for another one only when
    /// none of the tiles it mapped is still mapped by it. Mappings that
    /// follow each other in `mappings`, stack into a rectangle and take
    /// consecutive pool tiles count as one mapping, so that a host can bind
    /// the rectangle in one piece.
    ///
    /// # Errors
    ///
    /// - [`GpuError::Unsupported`] for a buffer region.
    /// - [`GpuError::InvalidHandle`] for a texture that is not reserved, or a
    ///   pool that does not exist or was destroyed.
    /// - [`GpuError::OutOfRange`] for tiles outside the level, the tail or
    ///   the pool.
    /// - [`GpuError::InvalidArgument`] for an empty region, or pool tiles
    ///   that another mapping still holds.
    pub fn apply(
        &mut self,
        mappings: &[TileMapping],
    ) -> GpuResult<(Vec<TileChange>, Vec<TilePoolId>)> {
        let mappings = fused(mappings);
        let mut touched = Touched::default();
        let first_new = self.last_run + 1;
        let result = mappings
            .iter()
            .try_for_each(|mapping| self.apply_one(mapping, first_new, &mut touched));
        if let Err(error) = result {
            // Free every touched tile first, so that restoring cannot collide.
            for (&(_, _, tile), &(texture, _)) in &touched.tiles {
                self.set(texture, tile, None);
            }
            for (&id, &run) in &touched.runs {
                if !self.runs.contains_key(&id) {
                    self.hold(id, Run { live: 0, ..run });
                }
            }
            for (&(_, _, tile), &(texture, old)) in &touched.tiles {
                self.set(texture, tile, old);
            }
            return Err(error);
        }
        let shape = |id: u64| {
            let run = touched.runs.get(&id).or_else(|| self.runs.get(&id));
            run.map(|run| run.shape)
        };
        let changes = touched
            .tiles
            .iter()
            .filter_map(|(&(_, _, tile), &(texture, old))| {
                let new = self.textures.get(&texture)?.mapped.get(&tile).copied();
                // Mapping a whole rectangle again onto the same pool tiles
                // changes nothing. Any other new run binds all of itself:
                // which tile of a rectangle holds which pool tile is the
                // device's choice, so a part of it cannot be bound alone.
                let old_shape = old.and_then(|old| shape(old.run));
                let new_shape = new.and_then(|new| shape(new.run));
                let whole = old.is_none_or(|old| {
                    let run = touched.runs.get(&old.run);
                    run.is_some_and(|run| run.live == run.shape.count)
                });
                if old_shape == new_shape && whole {
                    return None;
                }
                Some(TileChange {
                    texture,
                    tile,
                    backing: new.map(|new| (new.pool, new.index)),
                    run: new.zip(new_shape).map(|(new, shape)| TileRun {
                        id: new.run,
                        first_tile: shape.first,
                        tiles: shape.count,
                    }),
                })
            })
            .collect();
        Ok((changes, self.take_unused_pools()))
    }

    /// Record a run and take its pool tiles.
    fn hold(&mut self, id: u64, run: Run) {
        if let Some(pool) = self.pools.get_mut(&run.shape.pool) {
            for index in run.shape.first..run.shape.first + run.shape.count {
                pool.owners.insert(index, id);
            }
        }
        self.runs.insert(id, run);
    }

    /// One tile of a run is no longer mapped by it.
    fn release(&mut self, id: u64) {
        let Some(run) = self.runs.get_mut(&id) else {
            return;
        };
        run.live = run.live.saturating_sub(1);
        if run.live > 0 {
            return;
        }
        let shape = run.shape;
        self.runs.remove(&id);
        if let Some(pool) = self.pools.get_mut(&shape.pool) {
            for index in shape.first..shape.first + shape.count {
                pool.owners.remove(&index);
            }
        }
    }

    fn apply_one(
        &mut self,
        mapping: &TileMapping,
        first_new: u64,
        touched: &mut Touched,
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
            touched
                .tiles
                .entry((texture.index(), texture.generation(), tile))
                .or_insert((texture, old));
            if let Some(run) = old.map(|old| old.run).filter(|&id| id < first_new) {
                if let Some(&state) = self.runs.get(&run) {
                    touched.runs.entry(run).or_insert(state);
                }
            }
            self.set(texture, tile, None);
        }
        if let Some(backing) = mapping.backing {
            let taken = backing.first_tile..backing.first_tile + count as u32;
            let owners = &self.pools[&backing.pool].owners;
            if taken.clone().any(|index| owners.contains_key(&index)) {
                return Err(GpuError::InvalidArgument(
                    "pool tiles still back another mapping",
                ));
            }
            self.last_run += 1;
            let id = self.last_run;
            self.hold(
                id,
                Run {
                    shape: Shape {
                        pool: backing.pool,
                        first: backing.first_tile,
                        count: count as u32,
                        x: origin.x,
                        y: origin.y,
                        width: extent.width,
                    },
                    live: 0,
                },
            );
            for (index, tile) in taken.zip(tiles) {
                let mapped = Mapped {
                    pool: backing.pool,
                    index,
                    run: id,
                };
                self.set(texture, tile, Some(mapped));
            }
        }
        Ok(())
    }

    fn set(&mut self, texture: TextureId, tile: TextureTile, new: Option<Mapped>) {
        let Some(tiled) = self.textures.get_mut(&texture) else {
            return;
        };
        let old = match new {
            Some(new) => tiled.mapped.insert(tile, new),
            None => tiled.mapped.remove(&tile),
        };
        if let Some(old) = old {
            self.mapped_tiles -= 1;
            self.release(old.run);
        }
        if let Some(new) = new {
            self.mapped_tiles += 1;
            if let Some(run) = self.runs.get_mut(&new.run) {
                run.live += 1;
            }
        }
    }
}

/// `mappings` with each stretch that forms one rectangle joined into one
/// mapping: first tiles of a row, then whole rows.
fn fused(mappings: &[TileMapping]) -> Vec<TileMapping> {
    let rows = join(mappings.iter().copied(), |a, b| {
        let row = a.extent.height == 1 && b.extent.height == 1 && a.origin.y == b.origin.y;
        let next = a.origin.x.checked_add(a.extent.width) == Some(b.origin.x);
        let width = a.extent.width.checked_add(b.extent.width)?;
        (row && next).then_some(Extent3 { width, ..a.extent })
    });
    join(rows.into_iter(), |a, b| {
        let column = a.origin.x == b.origin.x && a.extent.width == b.extent.width;
        let next = a.origin.y.checked_add(a.extent.height) == Some(b.origin.y);
        let height = a.extent.height.checked_add(b.extent.height)?;
        (column && next).then_some(Extent3 { height, ..a.extent })
    })
}

/// Join each mapping to the one before it where `extent` names the extent of
/// both together and their pool tiles are consecutive.
fn join(
    mappings: impl Iterator<Item = TileMapping>,
    extent: impl Fn(&TileRegion, &TileRegion) -> Option<Extent3>,
) -> Vec<TileMapping> {
    let mut joined: Vec<TileMapping> = Vec::new();
    for mapping in mappings {
        if let Some(last) = joined.last_mut() {
            let (a, b) = (last.region, mapping.region);
            let consecutive = last.backing.zip(mapping.backing).is_some_and(|(x, y)| {
                let end = u64::from(x.first_tile) + a.tile_count();
                x.pool == y.pool && end == u64::from(y.first_tile)
            });
            let flat = |region: &TileRegion| {
                region.tile_count() > 0 && region.origin.z == 0 && region.extent.depth == 1
            };
            if consecutive && a.resource == b.resource && flat(&a) && flat(&b) {
                if let Some(extent) = extent(&a, &b) {
                    last.region.extent = extent;
                    continue;
                }
            }
        }
        joined.push(mapping);
    }
    joined
}

/// One bind a host makes: a rectangle of tiles of one level and layer, or of
/// one mip tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileBind {
    /// The texture.
    pub texture: TextureId,
    /// The mip level, the first tail level for a tail.
    pub mip: u32,
    /// The array layer, or the tail's index.
    pub layer: u32,
    /// The first column, in tiles.
    pub x: u32,
    /// The first row, in tiles.
    pub y: u32,
    /// Columns.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The pool and the first of the `width * height` consecutive pool tiles
    /// behind the rectangle, or `None` to unbind it.
    pub backing: Option<(TilePoolId, u32)>,
}

/// The binds that make `changes`, in as few pieces as the memory allows.
/// `changes` holds at most one entry for a tile.
///
/// A run whose tiles are all there is bound in one piece. Of any other run
/// each tile is bound alone, at its own pool tile: none of them was bound as
/// part of the rectangle. Unmapped tiles need no memory and join into
/// rectangles.
pub fn plan_binds(changes: impl IntoIterator<Item = TileChange>) -> Vec<TileBind> {
    let one = |change: &TileChange, backing| TileBind {
        texture: change.texture,
        mip: change.tile.mip,
        layer: change.tile.layer,
        x: change.tile.x,
        y: change.tile.y,
        width: 1,
        height: 1,
        backing,
    };
    let level = |bind: &TileBind| {
        let texture = (bind.texture.index(), bind.texture.generation());
        (texture, bind.mip, bind.layer)
    };
    let mut runs: BTreeMap<u64, Vec<TileChange>> = BTreeMap::new();
    let mut unbound = Vec::new();
    for change in changes {
        match change.run {
            Some(run) => runs.entry(run.id).or_default().push(change),
            None => unbound.push(one(&change, None)),
        }
    }
    let mut binds = Vec::new();
    for tiles in runs.into_values() {
        let whole = tiles
            .first()
            .and_then(|change| change.run.zip(change.backing))
            .filter(|(run, _)| u64::from(run.tiles) == tiles.len() as u64);
        match whole {
            Some((run, (pool, _))) => {
                let mut bind = one(&tiles[0], Some((pool, run.first_tile)));
                let (mut right, mut bottom) = (bind.x, bind.y);
                for change in &tiles {
                    bind.x = bind.x.min(change.tile.x);
                    bind.y = bind.y.min(change.tile.y);
                    right = right.max(change.tile.x);
                    bottom = bottom.max(change.tile.y);
                }
                bind.width = right - bind.x + 1;
                bind.height = bottom - bind.y + 1;
                binds.push(bind);
            }
            None => binds.extend(tiles.iter().map(|change| one(change, change.backing))),
        }
    }
    // Unmapped tiles: runs along the rows first, then rows of one width.
    unbound.sort_by_key(|bind| (level(bind), bind.y, bind.x));
    let mut rows: Vec<TileBind> = Vec::new();
    for bind in unbound {
        match rows.last_mut() {
            Some(row)
                if level(row) == level(&bind) && row.y == bind.y && row.x + row.width == bind.x =>
            {
                row.width += 1;
            }
            _ => rows.push(bind),
        }
    }
    rows.sort_by_key(|row| (level(row), row.x, row.width, row.y));
    let mut unbound: Vec<TileBind> = Vec::new();
    for row in rows {
        match unbound.last_mut() {
            Some(above)
                if level(above) == level(&row)
                    && (above.x, above.width) == (row.x, row.width)
                    && above.y + above.height == row.y =>
            {
                above.height += 1;
            }
            _ => unbound.push(row),
        }
    }
    binds.extend(unbound);
    binds.sort_by_key(|bind| (level(bind), bind.y, bind.x));
    binds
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
    /// The entries of the binds made so far: a rectangle of tiles bound in
    /// one piece is one. A driver's cost tends to follow this count.
    pub binds: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::TextureUsage;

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

    /// A table with a pool of 64 tiles and textures of 4 by 4 tiles.
    fn table(textures: u32) -> (TileTable, Vec<TextureId>, TilePoolId) {
        let mut table = TileTable::default();
        let desc = TextureDesc::texture_2d(512, 512, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        let tiling = TextureTiling {
            tile_width: 128,
            tile_height: 128,
            first_tail_mip: 1,
            tail_tiles: 0,
            tail_count: 0,
        };
        let ids: Vec<TextureId> = (0..textures).map(|i| TextureId::new(i, 0)).collect();
        for &id in &ids {
            table.insert_texture(id, &desc, tiling);
        }
        let pool = TilePoolId::new(0, 0);
        table.insert_pool(pool, 64);
        (table, ids, pool)
    }

    fn rect(texture: TextureId, x: u32, y: u32, width: u32, height: u32) -> TileRegion {
        let (origin, extent) = (Offset3::new(x, y, 0), Extent3::new(width, height, 1));
        TileRegion::texture(texture, 0, 0, origin, extent)
    }

    fn binds(table: &mut TileTable, mappings: &[TileMapping]) -> Vec<(u32, u32, u32, u32)> {
        let (changes, _) = table.apply(mappings).expect("apply");
        plan_binds(changes)
            .into_iter()
            .map(|bind| (bind.x, bind.y, bind.width, bind.height))
            .collect()
    }

    #[test]
    fn adjacent_mappings_of_one_call_are_one_bind() {
        let (mut table, ids, pool) = table(3);
        let map = TileMapping::map;
        // A level as one mapping, row by row and tile by tile.
        let level = [map(rect(ids[0], 0, 0, 4, 4), pool, 0)];
        assert_eq!(binds(&mut table, &level), [(0, 0, 4, 4)]);
        let rows: Vec<TileMapping> = (0..4)
            .map(|y| map(rect(ids[1], 0, y, 4, 1), pool, 16 + y * 4))
            .collect();
        assert_eq!(binds(&mut table, &rows), [(0, 0, 4, 4)]);
        let tiles: Vec<TileMapping> = (0..16)
            .map(|i| map(rect(ids[2], i % 4, i / 4, 1, 1), pool, 32 + i))
            .collect();
        assert_eq!(binds(&mut table, &tiles), [(0, 0, 4, 4)]);
        // Pool tiles that jump split the bind: the memory forces it.
        let split = [
            map(rect(ids[2], 0, 0, 4, 2), pool, 56),
            map(rect(ids[2], 0, 2, 4, 2), pool, 48),
        ];
        assert_eq!(binds(&mut table, &split), [(0, 0, 4, 2), (0, 2, 4, 2)]);
        // Unmapping needs no memory, so any rectangle is one bind.
        let halves = [
            TileMapping::unmap(rect(ids[2], 0, 0, 4, 2)),
            TileMapping::unmap(rect(ids[2], 0, 2, 4, 2)),
        ];
        assert_eq!(binds(&mut table, &halves), [(0, 0, 4, 4)]);
    }

    #[test]
    fn the_pool_tiles_of_a_rectangle_are_free_together() {
        let (mut table, ids, pool) = table(2);
        let whole = TileMapping::map(rect(ids[0], 0, 0, 2, 2), pool, 0);
        assert_eq!(binds(&mut table, &[whole]), [(0, 0, 2, 2)]);
        // The same mapping again changes nothing.
        assert!(binds(&mut table, &[whole]).is_empty());
        let hole = TileMapping::unmap(rect(ids[0], 1, 1, 1, 1));
        assert_eq!(binds(&mut table, &[hole]), [(1, 1, 1, 1)]);
        // Where the freed tile's memory is, only the device knows.
        let reuse = TileMapping::map(rect(ids[1], 0, 0, 1, 1), pool, 3);
        assert!(table.apply(&[reuse]).is_err());
        // Mapping the rectangle again binds all of it, not the hole alone.
        assert_eq!(binds(&mut table, &[whole]), [(0, 0, 2, 2)]);
        // A refused call leaves the rectangle holding its pool tiles.
        let refused = [
            TileMapping::unmap(rect(ids[0], 0, 0, 2, 2)),
            TileMapping::map(rect(ids[1], 4, 4, 1, 1), pool, 8),
        ];
        assert!(table.apply(&refused).is_err());
        assert!(table.apply(&[reuse]).is_err());
        assert_eq!(table.mapped_tiles(), 4);
        table
            .apply(&[TileMapping::unmap(rect(ids[0], 0, 0, 2, 2))])
            .expect("unmap");
        table.apply(&[reuse]).expect("reuse");
    }

    #[test]
    fn a_rectangle_that_lost_a_tile_before_its_bind_goes_tile_by_tile() {
        let (mut table, ids, pool) = table(1);
        let (mut changes, _) = table
            .apply(&[TileMapping::map(rect(ids[0], 0, 0, 2, 2), pool, 10)])
            .expect("map");
        changes.retain(|change| (change.tile.x, change.tile.y) != (0, 0));
        let pieces: Vec<_> = plan_binds(changes)
            .into_iter()
            .map(|bind| (bind.x, bind.y, bind.width, bind.backing.map(|b| b.1)))
            .collect();
        assert_eq!(
            pieces,
            [
                (1, 0, 1, Some(11)),
                (0, 1, 1, Some(12)),
                (1, 1, 1, Some(13))
            ]
        );
    }
}
