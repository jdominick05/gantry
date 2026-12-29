use super::*;
use crate::command::Offset3;
use crate::resource::{BufferDesc, BufferUsage, Format, TextureUsage};
use crate::sparse::TileRegion;

fn reserved(host: &MockHost, desc: &TextureDesc) -> (TextureId, TextureTiling) {
    let texture = host
        .create_reserved_texture(desc)
        .expect("reserved texture");
    let tiling = host.texture_tiling(texture).expect("tiling");
    (texture, tiling)
}

fn rgba8(edge: u32, mips: u32) -> TextureDesc {
    TextureDesc {
        mip_levels: mips,
        ..TextureDesc::texture_2d(edge, edge, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
    }
}

fn block(texture: TextureId, mip: u32, x: u32, y: u32) -> TileRegion {
    TileRegion::texture(
        texture,
        mip,
        0,
        Offset3::new(x, y, 0),
        Extent3::new(1, 1, 1),
    )
}

#[test]
fn reserved_textures_are_tiled_and_refuse_what_cannot_be_tiled() {
    let host = MockHost::new().with_sparse_textures();
    assert!(host.features().sparse_textures);
    assert!(!host.features().sparse_resources);
    let (_, tiling) = reserved(&host, &rgba8(512, 10));
    assert_eq!(
        tiling,
        TextureTiling {
            tile_width: 128,
            tile_height: 128,
            first_tail_mip: 3,
            tail_tiles: 1,
            tail_count: 1,
        }
    );
    // 16 + 4 + 1 level tiles and the tail.
    let stats = host.sparse_memory_stats().expect("stats");
    assert_eq!(stats.reserved_bytes, 22 * TILE_BYTES);
    assert_eq!((stats.bound_bytes, stats.pool_bytes), (0, 0));

    let refused = Err(GpuError::Unsupported("sparse textures"));
    let depth = TextureDesc::texture_2d(
        512,
        512,
        Format::D32Float,
        TextureUsage {
            depth_stencil: true,
            ..TextureUsage::NONE
        },
    );
    assert_eq!(host.create_reserved_texture(&depth), refused);
    let volume = TextureDesc {
        dimension: TextureDimension::D3,
        depth: 4,
        ..rgba8(512, 1)
    };
    assert_eq!(host.create_reserved_texture(&volume), refused);
    assert_eq!(
        host.create_reserved_buffer(&BufferDesc::new(1 << 20, BufferUsage::VERTEX)),
        Err(GpuError::Unsupported("sparse resources"))
    );
}

#[test]
fn mappings_apply_as_a_whole_and_a_pool_tile_backs_one_texture_tile() {
    let host = MockHost::new().with_sparse_textures();
    let (a, tiling) = reserved(&host, &rgba8(512, 10));
    let (b, _) = reserved(&host, &rgba8(512, 10));
    let pool = host.create_tile_pool(&TilePoolDesc::new(8)).expect("pool");
    let tail = TileRegion::texture(
        a,
        tiling.first_tail_mip,
        0,
        Offset3::new(0, 0, 0),
        Extent3::new(1, 1, 1),
    );
    host.update_tile_mappings(&[
        TileMapping::map(tail, pool, 0),
        TileMapping::map(block(a, 0, 3, 3), pool, 1),
    ])
    .expect("map");
    assert_eq!(host.mapped_tiles(a).len(), 2);

    // Pool tile 1 is taken, so the whole batch is refused.
    assert_eq!(
        host.update_tile_mappings(&[
            TileMapping::map(block(b, 0, 0, 0), pool, 2),
            TileMapping::map(block(b, 0, 1, 0), pool, 1),
        ]),
        Err(GpuError::InvalidArgument(
            "pool tiles still back another mapping"
        ))
    );
    assert!(host.mapped_tiles(b).is_empty());

    // Outside the level, the tail or the pool.
    for bad in [
        TileMapping::map(block(b, 1, 2, 0), pool, 2),
        TileMapping::map(block(b, 4, 0, 0), pool, 2),
        TileMapping::map(block(b, 0, 0, 0), pool, 8),
    ] {
        assert_eq!(host.update_tile_mappings(&[bad]), Err(GpuError::OutOfRange));
    }

    // Unmap and reuse in one call.
    host.update_tile_mappings(&[
        TileMapping::unmap(block(a, 0, 3, 3)),
        TileMapping::map(block(b, 0, 0, 0), pool, 1),
    ])
    .expect("reuse");
    assert_eq!(host.mapped_tiles(a).len(), 1);
    assert_eq!(
        host.sparse_memory_stats().expect("stats").bound_bytes,
        2 * TILE_BYTES
    );

    // A destroyed texture's pool tiles can be mapped again at once.
    host.destroy_texture(a);
    host.update_tile_mappings(&[TileMapping::map(block(b, 0, 1, 0), pool, 0)])
        .expect("reuse after destroy");
}

#[test]
fn a_destroyed_pool_keeps_its_memory_until_nothing_maps_into_it() {
    let host = MockHost::new().with_sparse_textures();
    let (texture, _) = reserved(&host, &rgba8(512, 1));
    let pool = host.create_tile_pool(&TilePoolDesc::new(4)).expect("pool");
    host.update_tile_mappings(&[TileMapping::map(block(texture, 0, 0, 0), pool, 0)])
        .expect("map");
    host.destroy_tile_pool(pool);
    assert_eq!(
        host.sparse_memory_stats().expect("stats").pool_bytes,
        4 * TILE_BYTES
    );
    assert_eq!(
        host.update_tile_mappings(&[TileMapping::map(block(texture, 0, 1, 0), pool, 1)]),
        Err(GpuError::InvalidHandle)
    );
    host.update_tile_mappings(&[TileMapping::unmap(block(texture, 0, 0, 0))])
        .expect("unmap");
    assert_eq!(host.sparse_memory_stats().expect("stats").pool_bytes, 0);
}

#[test]
fn a_fenced_mapping_waits_like_a_submission_and_signals() {
    let host = MockHost::new().with_sparse_textures();
    let fence = host.create_fence(0).expect("fence");
    assert!(
        host.update_tile_mappings_fenced(&[], Some(FenceWait { fence, value: 1 }), None)
            .is_err()
    );
    host.update_tile_mappings_fenced(&[], None, Some(FenceSignal { fence, value: 3 }))
        .expect("signal");
    assert_eq!(host.fence_value(fence), Ok(3));

    host.hold_tile_binds();
    for value in [4, 5] {
        host.update_tile_mappings_fenced(&[], None, Some(FenceSignal { fence, value }))
            .expect("signal");
    }
    assert_eq!(host.fence_value(fence), Ok(3));
    host.finish_tile_binds();
    assert_eq!(host.fence_value(fence), Ok(5));
    host.update_tile_mappings_fenced(&[], None, Some(FenceSignal { fence, value: 6 }))
        .expect("signal");
    assert!(host.wait_fence(fence, 6, Some(0)).is_err(), "a poll");
    assert_eq!(host.fence_value(fence), Ok(5));
    host.wait_fence(fence, 6, None).expect("waiting finishes");
}
