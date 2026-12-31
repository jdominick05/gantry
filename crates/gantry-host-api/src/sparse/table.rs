//! The bookkeeping of reserved textures that every host shares: which pool
//! tile backs which texture tile, and the binds that make a change.

use std::collections::{BTreeMap, HashMap};

use super::*;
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

    /// Number of bound and unbound tiles for a tracked reserved texture, or
    /// `None` if `texture` is not tracked.
    pub fn texture_tile_counts(&self, texture: TextureId) -> Option<(u64, u64)> {
        let tiled = self.textures.get(&texture)?;
        let bound = tiled.mapped.len() as u64;
        let mut total = 0u64;
        let non_tail_mips = tiled.tiling.first_tail_mip.min(tiled.mip_levels);
        for mip in 0..non_tail_mips {
            let (cols, rows) = tiled.tiling.level_tiles(tiled.width, tiled.height, mip);
            let level = u64::from(cols)
                .saturating_mul(u64::from(rows))
                .saturating_mul(u64::from(tiled.array_layers));
            total = total.saturating_add(level);
        }
        let tail =
            u64::from(tiled.tiling.tail_tiles).saturating_mul(u64::from(tiled.tiling.tail_count));
        total = total.saturating_add(tail);
        Some((bound, total.saturating_sub(bound)))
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

#[cfg(test)]
mod tests;
