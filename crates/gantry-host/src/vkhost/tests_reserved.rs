//! Reserved textures on a device: written levels read back, late binds, the
//! mip tail, unmap and reuse, lifetime and statistics.
//!
//! `Features::sparse_textures` needs `residencyNonResidentStrict`, which some
//! software devices lack. These tests switch the feature on without it, so the
//! bind paths still run there, and then skip only the checks that unbound
//! texels read zero. Each test says on stderr whether it made those checks.
//!
//! `GANTRY_VKHOST_BIND_QUEUE` picks the queue that binds: unset for a queue of
//! its own where the device has one, `family` for one of another family,
//! `shared` for the submission queue, as a device with one queue has it.
//!
//! `GANTRY_VKHOST_BIND_LAG_MS` ends every bind that much later than its queue
//! is idle, as a second queue may, which a device with one queue cannot show
//! by itself. One test does that on its own; set it to run all of them so.
//!
//! ```text
//! GANTRY_VKHOST_CONFORMANCE=1 GANTRY_VKHOST_DEVICE=0 \
//!     cargo test --release -p gantry-host --lib -- tests_reserved --nocapture --test-threads=1
//! ```

use std::io::Write;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, FenceSignal, FenceWait, Offset3,
    SubmitDesc, TextureSubresource,
};
use gantry_host_api::conformance::{conformance_case_with_fixtures, Fixtures};
use gantry_host_api::handle::{BufferId, TextureId, TilePoolId};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage,
};
use gantry_host_api::sparse::{TextureTiling, TileMapping, TilePoolDesc, TileRegion, TILE_BYTES};
use gantry_host_api::{GpuError, HostGpu};

use super::VkHost;
use crate::context::{validation_errors, Context, SparseQueue};

/// One test on the device at a time.
static DEVICE_LOCK: Mutex<()> = Mutex::new(());

const TIMEOUT: Option<u64> = Some(10_000_000_000);

struct Rig {
    host: VkHost,
    /// Unbound texels must read zero on this device.
    strict: bool,
    errors_before: usize,
    _device: MutexGuard<'static, ()>,
}

/// Write to stderr itself, which the test harness does not capture.
fn say(line: &str) {
    let _ = writeln!(std::io::stderr(), "reserved textures: {line}");
}

fn rig() -> Option<Rig> {
    if std::env::var("GANTRY_VKHOST_CONFORMANCE").as_deref() != Ok("1") {
        say("SKIPPED: GANTRY_VKHOST_CONFORMANCE is not 1");
        return None;
    }
    let guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let errors_before = validation_errors();
    let (host, strict) = open()?;
    Some(Rig {
        host,
        strict,
        errors_before,
        _device: guard,
    })
}

/// A host with the sparse paths on, and whether unbound texels must read zero
/// on it; `None` where the device has no sparse 2D images. The caller holds
/// the device lock.
fn open() -> Option<(VkHost, bool)> {
    let index = std::env::var("GANTRY_VKHOST_DEVICE")
        .ok()
        .map(|index| index.parse().expect("GANTRY_VKHOST_DEVICE is an index"))
        .or(Some(0));
    let queue = match std::env::var("GANTRY_VKHOST_BIND_QUEUE").as_deref() {
        Ok("shared") => SparseQueue::Shared,
        Ok("family") => SparseQueue::OtherFamily,
        _ => SparseQueue::Own,
    };
    let context =
        Context::with_sparse_queue(true, index, None, queue).expect("a headless Vulkan device");
    let strict = context.features.residency_non_resident_strict;
    let mut host = VkHost::new(context).expect("a VkHost");
    if let (Some(binder), Ok(late)) = (&host.binder, std::env::var("GANTRY_VKHOST_BIND_LAG_MS")) {
        let late = late.parse().expect("GANTRY_VKHOST_BIND_LAG_MS is a number");
        binder.set_lag(Duration::from_millis(late));
    }
    if host.binder.is_some() {
        say(if !host.binds_beside_work() {
            "binds on the submission queue"
        } else if host.context.bind_family == host.context.family {
            "binds on a second queue of the submission queue's family"
        } else {
            "binds on a queue of another family"
        });
    }
    if host.sparse_memory_type.is_none() {
        say("SKIPPED: the device has no sparse 2D images");
        return None;
    }
    if strict {
        assert!(host.features.sparse_textures);
        say("unbound reads zero IS checked on this device");
    } else {
        assert!(!host.features.sparse_textures);
        host.features.sparse_textures = true;
        say("NOT CHECKED: unbound reads zero (residencyNonResidentStrict is false on this device)");
    }
    Some((host, strict))
}

/// The portable suite's case for the flag, on the device with the flag on and
/// with it off.
#[test]
fn the_sparse_texture_case_holds_on_the_device() {
    let Some(rig) = rig() else {
        return;
    };
    for on in [true, false] {
        conformance_case_with_fixtures(
            || {
                let (mut host, _) = open().expect("the device of the rig");
                host.features.sparse_textures = on;
                Box::new(host) as Box<dyn HostGpu>
            },
            &Fixtures::placeholders(),
            "sparse_textures_follow_its_flag",
        );
    }
    rig.finish();
}

impl Rig {
    /// Drop the host and fail on any validation error since it was made.
    fn finish(self) {
        let before = self.errors_before;
        drop(self.host);
        assert_eq!(validation_errors() - before, 0);
    }

    fn texture(&self, size: u32, mips: u32, layers: u32) -> (TextureId, TextureTiling) {
        let mut desc = TextureDesc::texture_2d(
            size,
            size,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        );
        desc.mip_levels = mips;
        desc.array_layers = layers;
        let texture = self.host.create_reserved_texture(&desc).unwrap();
        (texture, self.host.texture_tiling(texture).unwrap())
    }

    fn pool(&self, tiles: u32) -> TilePoolId {
        self.host
            .create_tile_pool(&TilePoolDesc::new(tiles))
            .unwrap()
    }

    /// Copy between a whole level and a fresh host-visible buffer, and wait.
    fn copy(
        &self,
        texture: TextureId,
        size: u32,
        mip: u32,
        layer: u32,
        buffer: BufferId,
        write: bool,
    ) {
        let host = &self.host;
        let level = (size >> mip).max(1);
        let range = SubresourceRange {
            aspect: TextureAspect::Color,
            base_mip: mip,
            mip_count: 1,
            base_layer: layer,
            layer_count: 1,
        };
        let (texture_state, buffer_state) = if write {
            (ResourceState::CopyDest, ResourceState::CopySource)
        } else {
            (ResourceState::CopySource, ResourceState::CopyDest)
        };
        let copy = BufferTextureCopy {
            buffer,
            buffer_offset: 0,
            row_pitch: row_pitch(level),
            slice_pitch: 0,
            texture: TextureSubresource {
                texture,
                subresource: range,
                offset: Offset3::ZERO,
            },
            extent: Extent3::new(level, level, 1),
        };
        let list = host.create_command_list(CommandListKind::Graphics).unwrap();
        host.begin_command_list(list).unwrap();
        host.barriers(
            list,
            &[
                Barrier::texture(texture, range, ResourceState::Common, texture_state),
                Barrier::buffer(buffer, ResourceState::Common, buffer_state),
            ],
        )
        .unwrap();
        if write {
            host.copy_buffer_to_texture(list, &copy).unwrap();
        } else {
            host.copy_texture_to_buffer(list, &copy).unwrap();
        }
        host.barriers(
            list,
            &[
                Barrier::texture(texture, range, texture_state, ResourceState::Common),
                Barrier::buffer(buffer, buffer_state, ResourceState::Common),
            ],
        )
        .unwrap();
        host.end_command_list(list).unwrap();
        let fence = host.create_fence(0).unwrap();
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
            .unwrap();
        host.wait_fence(fence, 1, TIMEOUT).unwrap();
        host.destroy_fence(fence);
        host.destroy_command_list(list);
    }

    fn write(&self, texture: TextureId, size: u32, mip: u32, layer: u32, seed: u8) {
        let level = (size >> mip).max(1);
        let bytes = pattern(level, seed);
        let buffer = self
            .host
            .create_buffer(
                &BufferDesc::new(bytes.len() as u64, BufferUsage::STAGING)
                    .in_memory(MemoryClass::Upload),
            )
            .unwrap();
        let mut mapped = self.host.map_buffer(buffer, 0, bytes.len() as u64).unwrap();
        mapped.write(0, &bytes).unwrap();
        self.host.unmap_buffer(mapped);
        self.copy(texture, size, mip, layer, buffer, true);
        self.host.destroy_buffer(buffer);
    }

    fn read(&self, texture: TextureId, size: u32, mip: u32, layer: u32) -> Vec<u8> {
        let level = (size >> mip).max(1);
        let length = u64::from(row_pitch(level)) * u64::from(level);
        let buffer = self
            .host
            .create_buffer(
                &BufferDesc::new(length, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
            )
            .unwrap();
        self.copy(texture, size, mip, layer, buffer, false);
        let mut bytes = vec![0; length as usize];
        let mut mapped = self.host.map_buffer(buffer, 0, length).unwrap();
        mapped.read(0, &mut bytes).unwrap();
        self.host.unmap_buffer(mapped);
        self.host.destroy_buffer(buffer);
        bytes
    }

    fn expect(&self, texture: TextureId, size: u32, mip: u32, layer: u32, seed: u8) {
        let level = (size >> mip).max(1);
        let got = self.read(texture, size, mip, layer);
        let want = pattern(level, seed);
        let row = level as usize * 4;
        for y in 0..level as usize {
            let at = y * row_pitch(level) as usize;
            assert_eq!(
                got[at..at + row],
                want[at..at + row],
                "mip {mip} layer {layer} row {y}"
            );
        }
    }

    /// An unbound level reads zero, where the device promises it.
    fn expect_unbound(&self, texture: TextureId, size: u32, mip: u32, layer: u32) {
        // The read itself runs everywhere; only its value needs the promise.
        let got = self.read(texture, size, mip, layer);
        if !self.strict {
            return;
        }
        let level = (size >> mip).max(1);
        let row = level as usize * 4;
        for y in 0..level as usize {
            let at = y * row_pitch(level) as usize;
            assert!(
                got[at..at + row].iter().all(|&byte| byte == 0),
                "unbound mip {mip} layer {layer} row {y} is not zero"
            );
        }
    }
}

fn row_pitch(width: u32) -> u32 {
    (width * 4).next_multiple_of(256)
}

/// A square level whose every texel names its place and `seed` (not zero).
fn pattern(width: u32, seed: u8) -> Vec<u8> {
    let pitch = row_pitch(width) as usize;
    let mut bytes = vec![0; pitch * width as usize];
    for y in 0..width {
        for x in 0..width {
            let at = y as usize * pitch + x as usize * 4;
            bytes[at..at + 4].copy_from_slice(&[
                x as u8,
                y as u8,
                ((x >> 8) | (y >> 8) << 4) as u8 ^ seed,
                seed,
            ]);
        }
    }
    bytes
}

/// How many tiles one level takes.
fn level_tiles(tiling: &TextureTiling, size: u32, mip: u32) -> (u32, u32) {
    let level = (size >> mip).max(1);
    (
        level.div_ceil(tiling.tile_width),
        level.div_ceil(tiling.tile_height),
    )
}

fn level(tiling: &TextureTiling, texture: TextureId, size: u32, mip: u32) -> TileRegion {
    let (width, height) = level_tiles(tiling, size, mip);
    TileRegion::texture(
        texture,
        mip,
        0,
        Offset3::ZERO,
        Extent3::new(width, height, 1),
    )
}

fn tail(tiling: &TextureTiling, texture: TextureId, layer: u32) -> TileRegion {
    TileRegion::texture(
        texture,
        tiling.first_tail_mip,
        layer,
        Offset3::ZERO,
        Extent3::new(tiling.tail_tiles, 1, 1),
    )
}

#[test]
fn levels_read_back_and_a_level_binds_later() {
    let Some(rig) = rig() else {
        return;
    };
    // An odd size, so the last row and column of tiles are partial. A device
    // may start the mip tail at the first level that is not whole tiles; then
    // the size is a multiple of them.
    let mut size = 600;
    let (mut texture, mut tiling) = rig.texture(size, 3, 1);
    if tiling.first_tail_mip < 2 {
        say("NOT CHECKED: partial edge tiles (the device puts such levels in the mip tail)");
        rig.host.destroy_texture(texture);
        size = 512;
        (texture, tiling) = rig.texture(size, 3, 1);
    }
    assert!(tiling.first_tail_mip >= 2, "{tiling:?}");
    let count = |mip| {
        let (width, height) = level_tiles(&tiling, size, mip);
        width * height
    };
    let pool = rig.pool(count(0) + count(1));
    rig.host
        .update_tile_mappings(&[TileMapping::map(level(&tiling, texture, size, 1), pool, 0)])
        .unwrap();
    rig.write(texture, size, 1, 0, 0x21);
    rig.expect(texture, size, 1, 0, 0x21);
    rig.expect_unbound(texture, size, 0, 0);

    rig.host
        .update_tile_mappings(&[TileMapping::map(
            level(&tiling, texture, size, 0),
            pool,
            count(1),
        )])
        .unwrap();
    rig.write(texture, size, 0, 0, 0x42);
    rig.expect(texture, size, 0, 0, 0x42);
    // The level bound first is untouched by the second bind.
    rig.expect(texture, size, 1, 0, 0x21);
    let stats = rig.host.sparse_memory_stats().unwrap();
    assert!(
        stats.bound_bytes >= u64::from(count(0) + count(1)) * TILE_BYTES,
        "{stats:?}"
    );
    assert_eq!(
        stats.pool_bytes,
        u64::from(count(0) + count(1)) * TILE_BYTES
    );
    assert!(stats.reserved_bytes >= u64::from(size) * u64::from(size) * 4);
    rig.host.destroy_texture(texture);
    rig.host.destroy_tile_pool(pool);
    rig.host.wait_idle().unwrap();
    let stats = rig.host.sparse_memory_stats().unwrap();
    assert_eq!(
        (stats.reserved_bytes, stats.bound_bytes, stats.pool_bytes),
        (0, 0, 0)
    );
    rig.finish();
}

/// The levels smaller than a tile: the mip tail where the device has one, else
/// a tile each.
#[test]
fn the_small_levels_of_each_layer_bind_and_read_back() {
    let Some(rig) = rig() else {
        return;
    };
    let (size, mips, layers) = (512, 10, 2);
    let (texture, tiling) = rig.texture(size, mips, layers);
    let has_tail = tiling.first_tail_mip < mips;
    let first_small = if has_tail {
        tiling.first_tail_mip
    } else {
        say("NOT CHECKED: the mip tail (this device has none); its levels are bound a tile each");
        (0..mips)
            .find(|&mip| (size >> mip) < tiling.tile_width)
            .unwrap()
    };
    let (pool, mappings) = if has_tail {
        assert!(tiling.tail_tiles > 0 && tiling.tail_count > 0, "{tiling:?}");
        let pool = rig.pool(tiling.tail_tiles * tiling.tail_count);
        let mappings: Vec<_> = (0..tiling.tail_count)
            .map(|layer| {
                TileMapping::map(
                    tail(&tiling, texture, layer),
                    pool,
                    layer * tiling.tail_tiles,
                )
            })
            .collect();
        (pool, mappings)
    } else {
        let levels = mips - first_small;
        let pool = rig.pool(levels * layers);
        let mappings: Vec<_> = (0..layers)
            .flat_map(|layer| (first_small..mips).map(move |mip| (layer, mip)))
            .map(|(layer, mip)| {
                let region =
                    TileRegion::texture(texture, mip, layer, Offset3::ZERO, Extent3::new(1, 1, 1));
                TileMapping::map(region, pool, layer * levels + mip - first_small)
            })
            .collect();
        (pool, mappings)
    };
    rig.host.update_tile_mappings(&mappings).unwrap();
    let seed = |mip: u32, layer: u32| (1 + mip * 4 + layer) as u8;
    for layer in 0..layers {
        for mip in first_small..mips {
            rig.write(texture, size, mip, layer, seed(mip, layer));
        }
    }
    for layer in 0..layers {
        for mip in first_small..mips {
            rig.expect(texture, size, mip, layer, seed(mip, layer));
        }
        rig.expect_unbound(texture, size, 0, layer);
    }
    rig.host.destroy_texture(texture);
    rig.host.destroy_tile_pool(pool);
    rig.finish();
}

#[test]
fn an_unmapped_tile_is_reused_by_another_level() {
    let Some(rig) = rig() else {
        return;
    };
    let size = 512;
    let (texture, tiling) = rig.texture(size, 2, 1);
    let (other, _) = rig.texture(size, 2, 1);
    let (width, height) = level_tiles(&tiling, size, 1);
    let pool = rig.pool(width * height);
    let first = level(&tiling, texture, size, 1);
    rig.host
        .update_tile_mappings(&[TileMapping::map(first, pool, 0)])
        .unwrap();
    rig.write(texture, size, 1, 0, 0x11);
    // One pool tile backs one texture tile.
    assert!(matches!(
        rig.host
            .update_tile_mappings(&[TileMapping::map(level(&tiling, other, size, 1), pool, 0)]),
        Err(GpuError::InvalidArgument(_))
    ));
    rig.host
        .update_tile_mappings(&[
            TileMapping::unmap(first),
            TileMapping::map(level(&tiling, other, size, 1), pool, 0),
        ])
        .unwrap();
    rig.expect_unbound(texture, size, 1, 0);
    rig.write(other, size, 1, 0, 0x22);
    rig.expect(other, size, 1, 0, 0x22);

    // Several changes of one tile between two submissions: the last one wins.
    for index in [0, 1, 0] {
        rig.host
            .update_tile_mappings(&[TileMapping::unmap(level(&tiling, other, size, 1))])
            .unwrap();
        rig.host
            .update_tile_mappings(&[TileMapping::map(level(&tiling, other, size, 1), pool, 0)])
            .unwrap();
        rig.write(other, size, 1, 0, 0x60 + index);
        rig.expect(other, size, 1, 0, 0x60 + index);
    }

    // A texture destroyed with a change still recorded.
    rig.host
        .update_tile_mappings(&[TileMapping::unmap(level(&tiling, other, size, 1))])
        .unwrap();
    // Destroying a texture frees its tiles for the next one at once.
    rig.host.destroy_texture(other);
    rig.host
        .update_tile_mappings(&[TileMapping::map(first, pool, 0)])
        .unwrap();
    rig.write(texture, size, 1, 0, 0x33);
    rig.expect(texture, size, 1, 0, 0x33);
    // Its tiles are taken off their memory before another texture gets them.
    let binds = || rig.host.sparse_memory_stats().unwrap().binds;
    let before = binds();
    rig.host.destroy_texture(texture);
    rig.host.wait_idle().unwrap();
    assert_eq!(binds(), before + 1);
    rig.host.destroy_tile_pool(pool);
    rig.finish();
}

#[test]
fn fenced_mappings_and_a_destroyed_pool_keep_their_order() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 1, 1);
    let (width, height) = level_tiles(&tiling, size, 0);
    let pool = rig.pool(width * height);
    let region = level(&tiling, texture, size, 0);
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
        .unwrap();
    host.update_tile_mappings_fenced(
        &[TileMapping::map(region, pool, 0)],
        Some(FenceWait { fence, value: 1 }),
        Some(FenceSignal { fence, value: 2 }),
    )
    .unwrap();
    host.wait_fence(fence, 2, TIMEOUT).unwrap();
    // The pool is destroyed while mapped: its memory stays until the texture
    // maps nothing into it.
    host.destroy_tile_pool(pool);
    rig.write(texture, size, 0, 0, 0x55);
    rig.expect(texture, size, 0, 0, 0x55);
    host.wait_idle().unwrap();
    assert!(host.sparse_memory_stats().unwrap().pool_bytes > 0);
    host.update_tile_mappings(&[TileMapping::unmap(region)])
        .unwrap();
    host.wait_idle().unwrap();
    assert_eq!(host.sparse_memory_stats().unwrap().pool_bytes, 0);
    rig.expect_unbound(texture, size, 0, 0);

    // Objects left alive, one with a mapping, are released with the host.
    let kept = rig.pool(width * height);
    host.update_tile_mappings(&[TileMapping::map(region, kept, 0)])
        .unwrap();
    host.destroy_fence(fence);
    rig.finish();
}

#[test]
fn what_a_late_bind_names_is_released_only_after_it() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let binder = host.binder.as_ref().expect("a binder");
    let pool_bytes = || host.sparse_memory_stats().unwrap().pool_bytes;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 1, 1);
    let (other, _) = rig.texture(size, 1, 1);
    let (width, height) = level_tiles(&tiling, size, 0);
    let region = level(&tiling, texture, size, 0);

    // For the log: is this device's idle wait enough for a bind?
    // The mapping is fenced, so it is issued at once and no submission waits.
    let probe = rig.pool(width * height);
    let issued = host.create_fence(0).unwrap();
    let missing = (1..=50)
        .filter(|&turn| {
            let mapping = if turn % 2 == 1 {
                TileMapping::map(region, probe, 0)
            } else {
                TileMapping::unmap(region)
            };
            let before = binder.queued();
            let signal = Some(FenceSignal {
                fence: issued,
                value: turn,
            });
            host.update_tile_mappings_fenced(&[mapping], None, signal)
                .unwrap();
            let queued = binder.queued();
            assert!(queued > before, "the bind is queued by the call");
            binder.wait_submitted(queued, binder.failures()).unwrap();
            host.device_idle().unwrap();
            let missing = binder.completed() < queued;
            host.wait_fence(issued, turn, TIMEOUT).unwrap();
            missing
        })
        .count();
    println!("after vkDeviceWaitIdle a bind's timeline value was missing {missing} of 50 times");
    host.destroy_fence(issued);
    host.destroy_tile_pool(probe);
    binder.set_lag(Duration::from_millis(50));

    // Idle means bound: a destroyed pool that nothing maps into is gone.
    let pool = rig.pool(width * height);
    host.update_tile_mappings(&[TileMapping::map(region, pool, 0)])
        .unwrap();
    rig.write(texture, size, 0, 0, 0x21);
    rig.expect(texture, size, 0, 0, 0x21);
    host.destroy_tile_pool(pool);
    host.update_tile_mappings(&[TileMapping::unmap(region)])
        .unwrap();
    host.wait_idle().unwrap();
    assert_eq!(pool_bytes(), 0);

    // So is a destroyed texture's image.
    let pool = rig.pool(width * height);
    host.update_tile_mappings(&[TileMapping::map(level(&tiling, other, size, 0), pool, 0)])
        .unwrap();
    host.destroy_texture(other);
    host.wait_idle().unwrap();
    assert_eq!(host.retired_reserved_images(), 0);

    // A fence value comes when the bind has ended, not when the call returns.
    let fence = host.create_fence(0).unwrap();
    let signal = |value| Some(FenceSignal { fence, value });
    host.update_tile_mappings_fenced(&[TileMapping::map(region, pool, 0)], None, signal(1))
        .unwrap();
    assert_eq!(host.fence_value(fence).unwrap(), 0);
    host.wait_fence(fence, 1, TIMEOUT).unwrap();
    rig.write(texture, size, 0, 0, 0x22);
    rig.expect(texture, size, 0, 0, 0x22);

    // A host dropped while a bind is still late waits for it.
    host.update_tile_mappings_fenced(&[TileMapping::unmap(region)], None, signal(2))
        .unwrap();
    rig.finish();
}

#[test]
fn a_fenced_mapping_is_in_effect_at_its_value_and_a_budget_spreads_it() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let binds = || host.sparse_memory_stats().unwrap().binds;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 2, 1);
    let counts: Vec<u32> = (0..2)
        .map(|mip| {
            let (width, height) = level_tiles(&tiling, size, mip);
            width * height
        })
        .collect();
    let pool = rig.pool(counts[0] + counts[1]);
    host.wait_idle().unwrap();
    let mapped = host.create_fence(0).unwrap();
    let other = host.create_fence(0).unwrap();
    host.set_tile_bind_budget(Some(1));
    let before = binds();
    host.update_tile_mappings_fenced(
        &[
            TileMapping::map(level(&tiling, texture, size, 0), pool, 0),
            TileMapping::map(level(&tiling, texture, size, 1), pool, counts[0]),
        ],
        None,
        Some(FenceSignal {
            fence: mapped,
            value: 1,
        }),
    )
    .unwrap();
    if !host.binds_beside_work() {
        // Each level is one bind, and each submission lets one through.
        assert_eq!(binds(), before);
        host.submit(&SubmitDesc::new(&[]).signalling(other, 1))
            .unwrap();
        host.wait_fence(other, 1, TIMEOUT).unwrap();
        let start = Instant::now();
        while binds() == before && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(binds(), before + 1);
        assert_eq!(host.fence_value(mapped).unwrap(), 0);
    }
    // A submission that waits for the value lets the rest go.
    host.submit(
        &SubmitDesc::new(&[])
            .waiting_on(mapped, 1)
            .signalling(other, 2),
    )
    .unwrap();
    host.wait_fence(other, 2, TIMEOUT).unwrap();
    assert_eq!(host.fence_value(mapped).unwrap(), 1);
    assert_eq!(binds(), before + 2);
    host.set_tile_bind_budget(None);
    for mip in 0..2 {
        rig.write(texture, size, mip, 0, 0x40 + mip as u8);
        rig.expect(texture, size, mip, 0, 0x40 + mip as u8);
    }
    host.destroy_fence(mapped);
    host.destroy_fence(other);
    rig.finish();
}

#[test]
fn a_failed_bind_is_tried_again_whole_and_in_order() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let binder = || host.binder.as_ref().expect("a binder");
    let failed = || host.sparse_memory_stats().unwrap().failed_binds;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 2, 1);
    let (other, _) = rig.texture(size, 2, 1);
    let (width, height) = level_tiles(&tiling, size, 1);
    let count = width * height;
    let pool = rig.pool(2 * count);
    let level_one = level(&tiling, texture, size, 1);
    let backing = |first: u32| -> Vec<u32> { (first..first + count).collect() };
    // The pool tiles of the last bind, which takes the level in one piece.
    let issued = || -> Vec<u32> {
        let issued = binder().issued();
        let [bind] = issued[..] else {
            panic!("one bind for a level, not {issued:?}");
        };
        assert_eq!((bind.mip, bind.x, bind.y), (1, 0, 0));
        bind.backing.map_or_else(Vec::new, |(_, first)| {
            (first..first + bind.width * bind.height).collect()
        })
    };
    // The queued initial transitions are not part of what follows.
    host.wait_idle().unwrap();
    let fence = host.create_fence(0).unwrap();
    let submit = |value| host.submit(&SubmitDesc::new(&[]).signalling(fence, value));

    host.update_tile_mappings(&[TileMapping::map(level_one, pool, 0)])
        .unwrap();
    binder().fail_next(2);
    assert_eq!(submit(1), Err(GpuError::OutOfMemory));
    assert_eq!(host.fence_value(fence).unwrap(), 0);
    assert_eq!(failed(), 1);
    // A later change of the same tiles goes behind the one that failed, which
    // is tried first.
    host.update_tile_mappings(&[TileMapping::map(level_one, pool, count)])
        .unwrap();
    assert_eq!(submit(1), Err(GpuError::OutOfMemory));
    assert_eq!(failed(), 2);
    assert!(binder().issued().is_empty());
    submit(1).unwrap();
    host.wait_fence(fence, 1, TIMEOUT).unwrap();
    assert_eq!(issued(), backing(count));

    // The level is on the second half of the pool: what another texture
    // writes through the first half does not reach it.
    rig.write(texture, size, 1, 0, 0x71);
    host.update_tile_mappings(&[TileMapping::map(level(&tiling, other, size, 1), pool, 0)])
        .unwrap();
    rig.write(other, size, 1, 0, 0x72);
    rig.expect(texture, size, 1, 0, 0x71);
    rig.expect(other, size, 1, 0, 0x72);

    // A fenced mapping whose bind fails signals nothing and is not lost.
    host.update_tile_mappings(&[TileMapping::unmap(level(&tiling, other, size, 1))])
        .unwrap();
    host.wait_idle().unwrap();
    binder().fail_next(u32::MAX);
    host.update_tile_mappings_fenced(
        &[TileMapping::map(level_one, pool, 0)],
        Some(FenceWait { fence, value: 1 }),
        Some(FenceSignal { fence, value: 2 }),
    )
    .unwrap();
    assert_eq!(
        host.wait_fence(fence, 2, TIMEOUT),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(host.fence_value(fence).unwrap(), 1);
    assert_eq!(
        host.submit(&SubmitDesc::new(&[]).waiting_on(fence, 2)),
        Err(GpuError::OutOfMemory)
    );
    binder().fail_next(0);
    host.wait_fence(fence, 2, TIMEOUT).unwrap();
    assert_eq!(issued(), backing(0));
    rig.write(texture, size, 1, 0, 0x73);
    rig.expect(texture, size, 1, 0, 0x73);

    // A texture destroyed while its binds fail stays until they are made.
    host.update_tile_mappings(&[TileMapping::map(
        level(&tiling, other, size, 1),
        pool,
        count,
    )])
    .unwrap();
    let failures = binder().failures();
    binder().fail_next(u32::MAX);
    // Destroying does not wait for the bind thread, which is made late here: the
    // refusal is waited for, not expected to have happened when the call returns.
    binder().delay_each(Duration::from_millis(50));
    host.destroy_texture(other);
    assert_eq!(
        binder().wait_submitted(binder().queued(), failures),
        Err(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
    );
    binder().delay_each(Duration::ZERO);
    assert_eq!(host.wait_idle(), Err(GpuError::OutOfMemory));
    binder().fail_next(0);
    host.wait_idle().unwrap();
    assert_eq!(host.retired_reserved_images(), 0);
    host.destroy_fence(fence);
    rig.finish();
}

/// `submit` skips most of its housekeeping when nothing is due. Recorded
/// mappings still go ahead of it, and what only waited for a bind is released.
#[test]
fn a_plain_submission_issues_mappings_and_releases_after_their_binds() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let binder = host.binder.as_ref().expect("a binder");
    let pool_bytes = || host.sparse_memory_stats().unwrap().pool_bytes;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 1, 1);
    let (width, height) = level_tiles(&tiling, size, 0);
    let region = level(&tiling, texture, size, 0);
    let pool = rig.pool(width * height);
    // The new image's transition goes now, so that no submission below has one.
    host.wait_idle().unwrap();
    let fence = host.create_fence(0).unwrap();
    let submit = |value| {
        host.submit(&SubmitDesc::new(&[]).signalling(fence, value))
            .unwrap();
        host.wait_fence(fence, value, TIMEOUT).unwrap();
    };

    host.update_tile_mappings(&[TileMapping::map(region, pool, 0)])
        .unwrap();
    let before = binder.queued();
    submit(1);
    assert!(
        binder.queued() > before,
        "the mapping goes ahead of the work"
    );

    binder.set_lag(Duration::from_millis(300));
    host.update_tile_mappings(&[TileMapping::unmap(region)])
        .unwrap();
    host.destroy_tile_pool(pool);
    assert!(pool_bytes() > 0, "the unmapping is still under way");
    binder.wait_ran(binder.queued()).unwrap();
    submit(2);
    assert_eq!(pool_bytes(), 0);
    host.destroy_fence(fence);
    rig.finish();
}

#[test]
fn destroyed_reserved_texture_retires_views_and_slots_at_one_gate_and_scrubs_before_views() {
    use ash::vk;
    use gantry_host_api::descriptor::{Descriptor, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::resource::TextureViewDesc;

    use super::tables::write_set;

    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let Some(set_mutex) = host.texture_set.as_ref() else {
        rig.finish();
        return;
    };
    let binder = host.binder.as_ref().expect("a binder");
    let baseline = write_set(set_mutex).used_slots();

    let size = 512;
    let (texture, tiling) = rig.texture(size, 1, 1);
    let (idle_tex, _) = rig.texture(size, 1, 1);
    let (width, height) = level_tiles(&tiling, size, 0);
    let pool = rig.pool(width * height);
    let region = level(&tiling, texture, size, 0);
    host.update_tile_mappings(&[TileMapping::map(region, pool, 0)])
        .unwrap();
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        .unwrap();
    let idle_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            idle_tex,
            Format::R8G8B8A8Unorm,
        ))
        .unwrap();
    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    host.write_descriptors(
        heap,
        0,
        &[Descriptor::Texture(view), Descriptor::Texture(idle_view)],
    )
    .unwrap();
    host.wait_idle().unwrap();

    let read_record = |slot: usize| -> [u8; 32] {
        let heaps = host.heaps_read();
        let base = heaps
            .get(heap)
            .unwrap()
            .memory
            .as_ref()
            .unwrap()
            .mapped()
            .unwrap();
        let mut out = [0u8; 32];
        // SAFETY: `heap` is live and persistently mapped for 4 * 32 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(slot * 32), out.as_mut_ptr(), 32);
        }
        out
    };
    assert_ne!(read_record(0), [0u8; 32]);
    assert_ne!(read_record(1), [0u8; 32]);

    // 1. Immediate destroy of an idle reserved texture: slot scrubs BEFORE view
    //    and image go.
    host.destroy_texture(idle_tex);
    assert_eq!(
        read_record(1),
        [0u8; 32],
        "idle reserved texture T# must scrub on destroy"
    );
    assert_eq!(write_set(set_mutex).record_slot(heap, 1), None);

    // 2. Destroy while submission `gate_value` is in flight and binds lag:
    //    image, view, and slot share `gate_value`, and the slot scrubs at
    //    `gate_value` (not slipping to a newer submission `gate_value + 1`).
    binder.set_lag(Duration::from_millis(60));
    let gate1 = host.create_fence(0).unwrap();
    let done1 = host.create_fence(0).unwrap();
    let gate1_sem = host.fences_read().fence(gate1).unwrap();
    host.fences_write().schedule_for_test(gate1, 1);
    host.submit(
        &SubmitDesc::new(&[])
            .waiting_on(gate1, 1)
            .signalling(done1, 1),
    )
    .unwrap();
    let gate_value = host.submission_count();

    host.destroy_texture(texture);
    assert!(host.textures_read().has_retired());
    assert_eq!(host.submission().views_retired.len(), 1);
    assert!(write_set(set_mutex).has_retired());
    assert_ne!(
        read_record(0),
        [0u8; 32],
        "reserved texture T# must stay live until gate_value completes"
    );

    let gate2 = host.create_fence(0).unwrap();
    let done2 = host.create_fence(0).unwrap();
    let gate2_sem = host.fences_read().fence(gate2).unwrap();
    host.fences_write().schedule_for_test(gate2, 1);
    host.submit(
        &SubmitDesc::new(&[])
            .waiting_on(gate2, 1)
            .signalling(done2, 1),
    )
    .unwrap();

    let signal1 = vk::SemaphoreSignalInfo::default()
        .semaphore(gate1_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal1) }.unwrap();
    drop(gate1_sem);
    host.wait_fence(done1, 1, TIMEOUT).unwrap();

    let completed = host.poll_timeline_completed();
    assert!(completed >= gate_value);
    host.release_due(host.submission(), completed);
    assert_eq!(
        read_record(0),
        [0u8; 32],
        "reserved texture T# must scrub at gate_value"
    );
    assert!(host.submission().views_retired.is_empty());
    assert!(!host.textures_read().has_retired());
    assert_eq!(write_set(set_mutex).used_slots(), baseline);

    let signal2 = vk::SemaphoreSignalInfo::default()
        .semaphore(gate2_sem.raw())
        .value(1);
    unsafe { host.context.device.signal_semaphore(&signal2) }.unwrap();
    drop(gate2_sem);
    host.wait_fence(done2, 1, TIMEOUT).unwrap();
    host.wait_idle().unwrap();
    assert_eq!(host.retired_reserved_images(), 0);

    host.destroy_tile_pool(pool);
    host.destroy_descriptor_heap(heap);
    host.destroy_fence(done2);
    host.destroy_fence(gate2);
    host.destroy_fence(done1);
    host.destroy_fence(gate1);
    rig.finish();
}

/// A bind the driver is slow to take holds back the submission that waits for it, and no other:
/// the wait for the bind thread is made without the host's lock.
#[test]
fn a_slow_bind_holds_back_only_the_submission_that_needs_it() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 1, 1);
    let (width, height) = level_tiles(&tiling, size, 0);
    let pool = rig.pool(width * height);
    // Nothing that every submission waits for is left.
    host.wait_idle().unwrap();
    let mapped = host.create_fence(0).unwrap();
    let other = host.create_fence(0).unwrap();
    let binder = host.binder.as_ref().expect("a binder");
    let open = binder.hold_next();
    let held_before = host.sparse_timing_stats().unwrap().held;
    host.update_tile_mappings_fenced(
        &[TileMapping::map(level(&tiling, texture, size, 0), pool, 0)],
        None,
        Some(FenceSignal {
            fence: mapped,
            value: 1,
        }),
    )
    .unwrap();
    std::thread::scope(|scope| {
        let held = scope.spawn(|| {
            host.submit(&SubmitDesc::new(&[]).waiting_on(mapped, 1))
                .unwrap();
        });
        let start = Instant::now();
        while binder.waiting() == 0 {
            assert!(start.elapsed() < Duration::from_secs(10), "nothing waits");
            std::thread::sleep(Duration::from_millis(1));
        }
        // On a queue shared with the binds, work goes to it only between them.
        if host.binds_beside_work() {
            // Were the lock held by the waiting one, this would last until the
            // bind goes by itself, and the waiting one would be done.
            host.submit(&SubmitDesc::new(&[]).signalling(other, 1))
                .unwrap();
            assert!(!held.is_finished(), "another submission stood behind it");
        }
        open.send(()).unwrap();
    });
    host.wait_fence(mapped, 1, TIMEOUT).unwrap();
    let stats = host.sparse_timing_stats().unwrap();
    assert_eq!(stats.held, held_before + 1);
    assert!(stats.bind_calls > 0, "{stats:?}");
    host.destroy_fence(mapped);
    host.destroy_fence(other);
    rig.finish();
}

/// A submission follows what was mapped before it, not what another thread maps while it waits:
/// else that thread could hold it back for as long as it goes on.
#[test]
fn a_thread_that_keeps_mapping_does_not_hold_a_submission_back() {
    let Some(rig) = rig() else {
        return;
    };
    let host = &rig.host;
    let size = 512;
    let (texture, tiling) = rig.texture(size, 1, 1);
    let (width, height) = level_tiles(&tiling, size, 0);
    let pool = rig.pool(width * height);
    let region = level(&tiling, texture, size, 0);
    host.wait_idle().unwrap();
    let binder = host.binder.as_ref().expect("a binder");
    binder.delay_each(Duration::from_millis(30));
    host.update_tile_mappings(&[TileMapping::map(region, pool, 0)])
        .unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let start = Instant::now();
            let mut mapped = true;
            while !stop.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(8) {
                mapped = !mapped;
                let mapping = if mapped {
                    TileMapping::map(region, pool, 0)
                } else {
                    TileMapping::unmap(region)
                };
                host.update_tile_mappings(&[mapping]).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let at = Instant::now();
        let fence = host.create_fence(0).unwrap();
        host.submit(&SubmitDesc::new(&[]).signalling(fence, 1))
            .unwrap();
        let took = at.elapsed();
        stop.store(true, Ordering::Relaxed);
        host.wait_fence(fence, 1, TIMEOUT).unwrap();
        host.destroy_fence(fence);
        assert!(took < Duration::from_secs(4), "held back for {took:?}");
    });
    binder.delay_each(Duration::ZERO);
    rig.finish();
}
