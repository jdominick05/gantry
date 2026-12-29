//! Reserved textures and tile pools of [`MockHost`].

use std::collections::HashMap;

use super::*;
use crate::handle::{FenceId, TilePoolTag};
use crate::sparse::{
    TILE_BYTES, TextureTile, TileChange, TileTable, check_reserved_texture, plan_binds,
    standard_tile_shape,
};

#[derive(Default)]
pub(super) struct Sparse {
    pools: Vec<Slot<MockPool>>,
    tiles: TileTable,
    /// Address space of each live reserved texture.
    reserved_bytes: HashMap<TextureId, u64>,
    /// Memory of each tile pool that is live or still mapped.
    pool_bytes: HashMap<TilePoolId, u64>,
    /// Entries of the binds a device would have made.
    binds: u64,
    /// Fenced mappings signal only when something waits for them.
    hold_binds: bool,
    /// The value each fence with a held bind is yet to reach.
    held: HashMap<FenceId, u64>,
}

impl Sparse {
    /// Forget a destroyed texture, reserved or not.
    pub(super) fn release_texture(&mut self, texture: TextureId) {
        self.reserved_bytes.remove(&texture);
        // A device takes the texture off its memory.
        let unmapped: Vec<_> = self
            .tiles
            .mapped(texture)
            .map(|(tile, _, _)| TileChange {
                texture,
                tile,
                backing: None,
                run: None,
            })
            .collect();
        self.binds += plan_binds(unmapped).len() as u64;
        for pool in self.tiles.remove_texture(texture) {
            self.pool_bytes.remove(&pool);
        }
    }
}

/// The bind a fence waits for is made.
pub(super) fn finish_bind(state: &mut State, fence: FenceId) {
    let held = state.sparse.held.remove(&fence).unwrap_or(0);
    if let Ok(slot) = get(&mut state.fences, fence) {
        slot.value = slot.value.max(held);
    }
}

/// A wait that may block gets the bind it waits for made. A poll (a timeout of
/// 0) makes none, as on a device.
pub(super) fn finish_bind_for_wait(state: &mut State, fence: FenceId, timeout_ns: Option<u64>) {
    if timeout_ns != Some(0) {
        finish_bind(state, fence);
    }
}

fn finish_binds(state: &mut State) {
    let held: Vec<FenceId> = state.sparse.held.keys().copied().collect();
    for fence in held {
        finish_bind(state, fence);
    }
}

pub(super) struct MockPool;

impl SlotKind for TilePoolTag {
    type Value = MockPool;
}

/// The mock's tiling of a reserved texture and the address space it takes.
fn mock_tiling(desc: &TextureDesc) -> GpuResult<(TextureTiling, u64)> {
    let unsupported = GpuError::Unsupported("sparse textures");
    let (tile_width, tile_height) = standard_tile_shape(desc.format).ok_or(unsupported)?;
    let block_bytes = u64::from(desc.format.block_bytes().ok_or(unsupported)?);
    let (block_width, block_height) = desc.format.block_extent();
    let extent = |mip: u32| ((desc.width >> mip).max(1), (desc.height >> mip).max(1));
    let first_tail_mip = (0..desc.mip_levels)
        .find(|&mip| {
            let (width, height) = extent(mip);
            width < tile_width || height < tile_height
        })
        .unwrap_or(desc.mip_levels);
    let tail_bytes: u64 = (first_tail_mip..desc.mip_levels)
        .map(|mip| {
            let (width, height) = extent(mip);
            u64::from(width.div_ceil(block_width))
                * u64::from(height.div_ceil(block_height))
                * block_bytes
        })
        .sum();
    let tail_tiles = tail_bytes.div_ceil(TILE_BYTES) as u32;
    let tiling = TextureTiling {
        tile_width,
        tile_height,
        first_tail_mip,
        tail_tiles,
        tail_count: if tail_tiles == 0 {
            0
        } else {
            desc.array_layers
        },
    };
    let level_tiles: u64 = (0..first_tail_mip)
        .map(|mip| {
            let (columns, rows) = tiling.level_tiles(desc.width, desc.height, mip);
            u64::from(columns) * u64::from(rows)
        })
        .sum();
    let bytes = (level_tiles + u64::from(tail_tiles)) * u64::from(desc.array_layers) * TILE_BYTES;
    Ok((tiling, bytes))
}

impl MockHost {
    /// Turn reserved textures on: [`Features::sparse_textures`] and the
    /// methods behind it, with the standard tile shapes and one mip tail per
    /// layer. Off by default.
    pub fn with_sparse_textures(mut self) -> Self {
        self.features.sparse_textures = true;
        self
    }

    /// From now on, act as a device that has yet to make the binds of fenced
    /// mappings: their signal value is not reached until something waits for
    /// the fence (`wait_fence` with a timeout above 0, a submission that names
    /// it, `wait_idle`) or [`MockHost::finish_tile_binds`] is called.
    ///
    /// Code that reads the new tiles before the value is reached happens to
    /// work on a device that binds on the queue it submits to, and on a plain
    /// mock. This shows it in a test.
    pub fn hold_tile_binds(&self) {
        self.lock().sparse.hold_binds = true;
    }

    /// Make the binds held since [`MockHost::hold_tile_binds`].
    pub fn finish_tile_binds(&self) {
        let mut state = self.lock();
        finish_binds(&mut state);
        drop(state);
        self.progress.notify_all();
    }

    /// The mapped tiles of a reserved texture, in level, layer, row and
    /// column order, each with its pool and pool tile.
    pub fn mapped_tiles(&self, texture: TextureId) -> Vec<(TextureTile, TilePoolId, u32)> {
        self.lock().sparse.tiles.mapped(texture).collect()
    }

    pub(super) fn reserved_create(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        if !self.features.sparse_textures {
            return Err(GpuError::Unsupported("sparse resources"));
        }
        validate_texture(&self.features, desc)?;
        check_reserved_texture(desc)?;
        let (tiling, bytes) = mock_tiling(desc)?;
        let mut state = self.lock();
        let id = Self::make_texture(&mut state, *desc);
        state.sparse.tiles.insert_texture(id, desc, tiling);
        state.sparse.reserved_bytes.insert(id, bytes);
        Ok(id)
    }

    pub(super) fn reserved_tiling(&self, texture: TextureId) -> GpuResult<TextureTiling> {
        if !self.features.sparse_textures {
            return Err(GpuError::Unsupported("sparse textures"));
        }
        let mut state = self.lock();
        get(&mut state.textures, texture)?;
        state
            .sparse
            .tiles
            .tiling(texture)
            .ok_or(GpuError::InvalidHandle)
    }

    pub(super) fn pool_create(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        if !self.features.sparse_textures {
            return Err(GpuError::Unsupported("sparse resources"));
        }
        if desc.tile_count == 0 {
            return Err(GpuError::InvalidArgument("empty tile pool"));
        }
        let mut state = self.lock();
        let id = mint::<TilePoolTag>(&mut state.sparse.pools, MockPool);
        state.sparse.tiles.insert_pool(id, desc.tile_count);
        state.sparse.pool_bytes.insert(id, desc.bytes());
        Ok(id)
    }

    pub(super) fn pool_destroy(&self, pool: TilePoolId) {
        let mut state = self.lock();
        release(&mut state.sparse.pools, pool);
        if state.sparse.tiles.destroy_pool(pool) {
            state.sparse.pool_bytes.remove(&pool);
        }
    }

    pub(super) fn map_tiles(&self, mappings: &[TileMapping]) -> GpuResult<()> {
        if !self.features.sparse_textures {
            return Err(GpuError::Unsupported("sparse resources"));
        }
        self.map_tiles_fenced(mappings, None, None)
    }

    pub(super) fn map_tiles_fenced(
        &self,
        mappings: &[TileMapping],
        wait: Option<FenceWait>,
        signal: Option<FenceSignal>,
    ) -> GpuResult<()> {
        if !self.features.sparse_textures {
            return Err(GpuError::Unsupported("sparse textures"));
        }
        let mut state = self.lock();
        if let Some(wait) = wait {
            let fence = get(&mut state.fences, wait.fence)?;
            if wait.value > fence.value {
                return Err(GpuError::InvalidArgument(
                    "submission waits on a value that was never signalled",
                ));
            }
        }
        if let Some(signal) = signal {
            get(&mut state.fences, signal.fence)?;
        }
        let (changes, freed) = state.sparse.tiles.apply(mappings)?;
        state.sparse.binds += plan_binds(changes).len() as u64;
        for pool in freed {
            state.sparse.pool_bytes.remove(&pool);
        }
        if let Some(signal) = signal {
            let hold = state.sparse.hold_binds;
            let fence = get(&mut state.fences, signal.fence)?;
            if hold {
                let held = state.sparse.held.entry(signal.fence).or_insert(0);
                *held = (*held).max(signal.value);
            } else {
                fence.value = fence.value.max(signal.value);
            }
        }
        drop(state);
        self.progress.notify_all();
        Ok(())
    }

    pub(super) fn sparse_stats(&self) -> GpuResult<SparseMemoryStats> {
        if !self.features.sparse_textures {
            return Err(GpuError::Unsupported("sparse textures"));
        }
        let state = self.lock();
        Ok(SparseMemoryStats {
            reserved_bytes: state.sparse.reserved_bytes.values().sum(),
            bound_bytes: state.sparse.tiles.mapped_tiles() * TILE_BYTES,
            host_bytes: 0,
            pool_bytes: state.sparse.pool_bytes.values().sum(),
            failed_binds: 0,
            binds: state.sparse.binds,
        })
    }
}

#[cfg(test)]
mod tests;
