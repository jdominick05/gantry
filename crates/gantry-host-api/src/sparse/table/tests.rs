use super::*;
use crate::command::{Extent3, Offset3};
use crate::handle::{TextureId, TilePoolId};
use crate::resource::{Format, TextureDesc, TextureUsage};
use crate::sparse::{TextureTiling, TileRegion};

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
