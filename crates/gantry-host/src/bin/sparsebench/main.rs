//! What a bind of reserved-texture tiles costs (RFC 0009): the call, the time
//! until it signals, one call against many, what it adds to work on the
//! graphics queue, and a burst of many textures at once.
//!
//! `cargo run --release -p gantry-host --bin sparsebench -- [--device N] [--validation] [--runs N] [--cost]`
//!
//! `--cost` measures the driver's bind alone instead (see `cost.rs`).

mod cost;

use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Context as _, Result};
use ash::vk;
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, Extent3, FenceSignal, Offset3, SubmitDesc,
};
use gantry_host_api::handle::{BufferId, CommandListId, FenceId, TextureId, TilePoolId};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, ResourceState, TextureDesc, TextureUsage,
};
use gantry_host_api::sparse::{TileMapping, TilePoolDesc, TileRegion, TILE_BYTES};
use gantry_host_api::{GpuError, HostGpu};

const TIMEOUT: Option<u64> = Some(30_000_000_000);
/// The texture's side; at 4 bytes a texel it has 4096 tiles of 128 by 128.
const SIZE: u32 = 8192;
const POOL_TILES: u32 = 1024;
const BATCHES: [u32; 3] = [1, 64, 1000];
/// Each copy of the load the graphics queue carries in the stall test.
const LOAD_BYTES: u64 = 64 << 20;
const LOAD_COPIES: u32 = 32;
/// The burst: this many textures, each of one of these sizes (about 5, 8 and
/// 11 MiB reserved with all their mips).
const BURST_IMAGES: usize = 1500;
const BURST_SIZES: [(u32, u32); 3] = [(1024, 1024), (1024, 1536), (2048, 1024)];

struct Bench {
    host: VkHost,
    texture: TextureId,
    pool: TilePoolId,
    tiles_wide: u32,
    fence: FenceId,
    value: u64,
    runs: usize,
}

/// Median and largest of a set of durations, in milliseconds.
#[derive(Clone, Copy)]
struct Spread {
    median: f64,
    max: f64,
}

fn spread(mut samples: Vec<Duration>) -> Spread {
    samples.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    Spread {
        median: ms(samples[samples.len() / 2]),
        max: ms(samples[samples.len() - 1]),
    }
}

impl std::fmt::Display for Spread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:8.3} (max {:8.3})", self.median, self.max)
    }
}

impl Bench {
    /// The first `count` tiles of level 0, row by row, as whole rows and a
    /// shorter last one, bound to `pool` from its first tile (or unbound).
    fn mappings(&self, count: u32, map: bool) -> Vec<TileMapping> {
        let mut mappings = Vec::new();
        let mut done = 0;
        while done < count {
            let width = self.tiles_wide.min(count - done);
            let region = TileRegion::texture(
                self.texture,
                0,
                0,
                Offset3::new(0, done / self.tiles_wide, 0),
                Extent3::new(width, 1, 1),
            );
            mappings.push(if map {
                TileMapping::map(region, self.pool, done)
            } else {
                TileMapping::unmap(region)
            });
            done += width;
        }
        mappings
    }

    /// One mapping per tile, each for its own call.
    fn single(&self, index: u32, map: bool) -> TileMapping {
        let region = TileRegion::texture(
            self.texture,
            0,
            0,
            Offset3::new(index % self.tiles_wide, index / self.tiles_wide, 0),
            Extent3::new(1, 1, 1),
        );
        if map {
            TileMapping::map(region, self.pool, index)
        } else {
            TileMapping::unmap(region)
        }
    }

    fn signal(&mut self) -> FenceSignal {
        self.value += 1;
        FenceSignal {
            fence: self.fence,
            value: self.value,
        }
    }

    fn wait(&self) -> Result<()> {
        self.host
            .wait_fence(self.fence, self.value, TIMEOUT)
            .context("waiting for the fence")
    }

    /// Time of the call, and time from the call until the bind has signalled.
    fn bind(&mut self, mappings: &[TileMapping]) -> Result<(Duration, Duration)> {
        let signal = self.signal();
        let start = Instant::now();
        self.host
            .update_tile_mappings_fenced(mappings, None, Some(signal))?;
        let call = start.elapsed();
        self.wait()?;
        Ok((call, start.elapsed()))
    }

    fn one_call(&mut self, count: u32) -> Result<()> {
        let (map, unmap) = (self.mappings(count, true), self.mappings(count, false));
        let mut samples: [Vec<Duration>; 4] = Default::default();
        for _ in 0..self.runs {
            let (call, done) = self.bind(&map)?;
            samples[0].push(call);
            samples[1].push(done);
            let (call, done) = self.bind(&unmap)?;
            samples[2].push(call);
            samples[3].push(done);
        }
        let [map_call, map_done, unmap_call, unmap_done] = samples.map(spread);
        println!("{count:>5} blocks, one call:");
        println!("        map    call {map_call} ms   signalled {map_done} ms");
        println!("        unmap  call {unmap_call} ms   signalled {unmap_done} ms");
        Ok(())
    }

    /// `count` mappings of one block each, then one wait. Fenced calls bind
    /// one at a time; unfenced ones are recorded and bound together by the
    /// submission that follows.
    fn many_calls(&mut self, count: u32, together: bool, small: &Copies) -> Result<()> {
        let mut samples: [Vec<Duration>; 2] = Default::default();
        // Thousands of binds a run: a few runs are enough, and keep the limit.
        for _ in 0..self.runs.min(5) {
            small.record(&self.host)?;
            let start = Instant::now();
            for index in 0..count {
                let mapping = [self.single(index, true)];
                if together {
                    self.host.update_tile_mappings(&mapping)?;
                } else {
                    let signal = self.signal();
                    self.host
                        .update_tile_mappings_fenced(&mapping, None, Some(signal))?;
                }
            }
            samples[0].push(start.elapsed());
            let signal = self.signal();
            self.host
                .submit(&SubmitDesc::new(&[small.list]).signalling(signal.fence, signal.value))?;
            self.wait()?;
            samples[1].push(start.elapsed());
            self.host.wait_idle()?;
            let unmap = self.mappings(count, false);
            self.bind(&unmap)?;
        }
        let [calls, done] = samples.map(spread);
        let how = if together {
            "one bind at the submit"
        } else {
            "a bind per call"
        };
        println!("{count:>5} blocks, {count} calls, {how}:");
        println!("        calls {calls} ms   submission signalled {done} ms");
        Ok(())
    }

    /// Submit `load` (if any), then bind `blocks` tiles (if any), then a
    /// small submission, and time each step.
    fn queue_latency(
        &mut self,
        load: Option<&Copies>,
        blocks: u32,
        small: &Copies,
    ) -> Result<Latency> {
        let (mut total, mut call, mut after) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.runs {
            // A submitted list is recorded again before its next use.
            if let Some(load) = load {
                load.record(&self.host)?;
            }
            small.record(&self.host)?;
            let map = self.mappings(blocks, true);
            let start = Instant::now();
            let mut load_done = None;
            if let Some(load) = load {
                let signal = self.signal();
                self.host.submit(
                    &SubmitDesc::new(&[load.list]).signalling(signal.fence, signal.value),
                )?;
                load_done = Some(signal.value);
            }
            if blocks > 0 {
                let signal = self.signal();
                let before = Instant::now();
                self.host
                    .update_tile_mappings_fenced(&map, None, Some(signal))?;
                call.push(before.elapsed());
            }
            let signal = self.signal();
            self.host
                .submit(&SubmitDesc::new(&[small.list]).signalling(signal.fence, signal.value))?;
            if let Some(value) = load_done {
                self.host.wait_fence(self.fence, value, TIMEOUT)?;
                let done = Instant::now();
                self.wait()?;
                after.push(done.elapsed());
            } else {
                self.wait()?;
            }
            total.push(start.elapsed());
            self.host.wait_idle()?;
            if blocks > 0 {
                let unmap = self.mappings(blocks, false);
                self.bind(&unmap)?;
            }
        }
        Ok(Latency {
            total: spread(total),
            call: (!call.is_empty()).then(|| spread(call)),
            after_load: (!after.is_empty()).then(|| spread(after)),
        })
    }
}

/// What `queue_latency` measured.
struct Latency {
    /// From the first submission until the small one has signalled.
    total: Spread,
    /// The bind call itself.
    call: Option<Spread>,
    /// From the load's signal until the small submission's.
    after_load: Option<Spread>,
}

/// The textures of the burst and what each round maps.
struct Burst {
    textures: Vec<TextureId>,
    pools: Vec<TilePoolId>,
    /// Tiles taken from the newest pool.
    used: u32,
    /// The tail and one level of each texture.
    first: Vec<TileMapping>,
    /// One more level of each texture.
    second: Vec<TileMapping>,
}

impl Burst {
    /// Map `region` to the next free tiles of the pools.
    fn map(&mut self, host: &VkHost, region: TileRegion) -> Result<TileMapping> {
        let count = region.tile_count() as u32;
        if self.pools.is_empty() || self.used + count > POOL_TILES {
            self.pools
                .push(host.create_tile_pool(&TilePoolDesc::new(POOL_TILES))?);
            self.used = 0;
        }
        let pool = *self.pools.last().context("a pool")?;
        let mapping = TileMapping::map(region, pool, self.used);
        self.used += count;
        Ok(mapping)
    }

    fn new(host: &VkHost) -> Result<Self> {
        let mut burst = Self {
            textures: Vec::new(),
            pools: Vec::new(),
            used: 0,
            first: Vec::new(),
            second: Vec::new(),
        };
        for index in 0..BURST_IMAGES {
            let (width, height) = BURST_SIZES[index % BURST_SIZES.len()];
            let mut desc = TextureDesc::texture_2d(
                width,
                height,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            );
            desc.mip_levels = 32 - width.max(height).leading_zeros();
            // A device may cap the address space of sparse resources below
            // what the whole burst reserves.
            let texture = match host.create_reserved_texture(&desc) {
                Ok(texture) => texture,
                Err(GpuError::OutOfMemory) if index > 0 => break,
                Err(error) => return Err(error.into()),
            };
            let tiling = host.texture_tiling(texture)?;
            burst.textures.push(texture);
            let level = |mip: u32| {
                let tiles_wide = (width >> mip).max(1).div_ceil(tiling.tile_width);
                let tiles_high = (height >> mip).max(1).div_ceil(tiling.tile_height);
                TileRegion::texture(
                    texture,
                    mip,
                    0,
                    Offset3::ZERO,
                    Extent3::new(tiles_wide, tiles_high, 1),
                )
            };
            // A small level first, then the one above it.
            ensure!(
                tiling.first_tail_mip >= 2,
                "the mip tail leaves no two levels: {tiling:?}"
            );
            let small = 3.min(tiling.first_tail_mip - 1);
            if tiling.tail_count > 0 {
                let tail = TileRegion::texture(
                    texture,
                    tiling.first_tail_mip,
                    0,
                    Offset3::ZERO,
                    Extent3::new(tiling.tail_tiles, 1, 1),
                );
                let mapping = burst.map(host, tail)?;
                burst.first.push(mapping);
            }
            let mapping = burst.map(host, level(small))?;
            burst.first.push(mapping);
            let mapping = burst.map(host, level(small - 1))?;
            burst.second.push(mapping);
        }
        Ok(burst)
    }
}

impl Bench {
    /// Many textures bound in one `vkQueueBindSparse`, then each given one
    /// more level: the call's CPU time, and the time from the call until a
    /// small submission made after it has signalled.
    fn burst(&mut self, small: &Copies) -> Result<()> {
        let start = Instant::now();
        let burst = Burst::new(&self.host)?;
        let created = start.elapsed();
        // The initial transitions are not part of a bind.
        self.host.wait_idle()?;
        let tiles = |mappings: &[TileMapping]| -> u64 {
            mappings.iter().map(|m| m.region.tile_count()).sum()
        };
        let count = burst.textures.len();
        if count < BURST_IMAGES {
            println!("burst: the device's address space holds {count} of {BURST_IMAGES} textures");
        }
        println!(
            "burst: {count} textures created in {:.0} ms, reserved {} MiB, pools {} MiB",
            created.as_secs_f64() * 1000.0,
            self.host.sparse_memory_stats()?.reserved_bytes >> 20,
            self.host.sparse_memory_stats()?.pool_bytes >> 20
        );
        let rounds = [
            ("tail and one level", &burst.first),
            ("one more level", &burst.second),
        ];
        let mut samples: [[Vec<Duration>; 2]; 2] = Default::default();
        for _ in 0..self.runs.min(3) {
            for ((_, mappings), samples) in rounds.iter().zip(&mut samples) {
                small.record(&self.host)?;
                let signal = self.signal();
                let start = Instant::now();
                self.host
                    .update_tile_mappings_fenced(mappings, None, Some(signal))?;
                samples[0].push(start.elapsed());
                let signal = self.signal();
                self.host.submit(
                    &SubmitDesc::new(&[small.list]).signalling(signal.fence, signal.value),
                )?;
                self.wait()?;
                samples[1].push(start.elapsed());
                self.host.wait_idle()?;
            }
            let unmap: Vec<_> = burst
                .first
                .iter()
                .chain(&burst.second)
                .map(|m| TileMapping::unmap(m.region))
                .collect();
            self.bind(&unmap)?;
        }
        for ((name, mappings), samples) in rounds.iter().zip(samples) {
            let [call, done] = samples.map(spread);
            println!(
                "  {name}: {} regions, {} MiB in one vkQueueBindSparse",
                mappings.len(),
                tiles(mappings) * TILE_BYTES >> 20
            );
            println!("        bind call {call} ms   small submission signalled {done} ms");
        }
        for texture in burst.textures {
            self.host.destroy_texture(texture);
        }
        for pool in burst.pools {
            self.host.destroy_tile_pool(pool);
        }
        self.host.wait_idle()?;
        Ok(())
    }
}

/// A command list that copies one buffer to another, a number of times.
struct Copies {
    source: BufferId,
    target: BufferId,
    list: CommandListId,
    bytes: u64,
    count: u32,
}

impl Copies {
    fn new(host: &VkHost, bytes: u64, count: u32) -> Result<Self> {
        let desc = BufferDesc::new(bytes, BufferUsage::STAGING);
        Ok(Self {
            source: host.create_buffer(&desc)?,
            target: host.create_buffer(&desc)?,
            list: host.create_command_list(CommandListKind::Graphics)?,
            bytes,
            count,
        })
    }

    fn record(&self, host: &VkHost) -> Result<()> {
        host.begin_command_list(self.list)?;
        // Every copy writes the same bytes, so each waits for the one before:
        // into a read state and back orders write after write.
        let (write, read) = (ResourceState::CopyDest, ResourceState::CopySource);
        for _ in 0..self.count {
            host.barriers(self.list, &[Barrier::buffer(self.target, write, read)])?;
            host.barriers(self.list, &[Barrier::buffer(self.target, read, write)])?;
            host.copy_buffer(
                self.list,
                &BufferCopy::new(BufferRange::new(self.source, 0, self.bytes), self.target, 0),
            )?;
        }
        host.end_command_list(self.list)?;
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut device, mut validation, mut runs, mut costs) = (None, false, None, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                device = Some(args.next().context("--device needs an index")?.parse()?);
            }
            "--validation" => validation = true,
            "--runs" => runs = Some(args.next().context("--runs needs a count")?.parse()?),
            "--cost" => costs = true,
            other => return Err(anyhow!("unknown argument {other}")),
        }
    }
    let runs: usize = runs.unwrap_or(if costs { 5 } else { 30 });
    ensure!(runs > 0, "--runs must be at least 1");

    let context = Context::new(validation, device, None)?;
    if costs {
        println!("device: {}", context.name);
        if !context.features.sparse_textures {
            println!("SKIPPED: the device has no sparse 2D images");
            return Ok(());
        }
        cost::run(&context, runs)?;
        ensure!(validation_errors() == 0, "validation errors");
        return Ok(());
    }
    let name = context.name.clone();
    let strict = context.features.residency_non_resident_strict;
    let graphics = unsafe {
        context
            .instance
            .get_physical_device_queue_family_properties(context.pd)
    }[context.family as usize]
        .queue_flags
        .contains(vk::QueueFlags::GRAPHICS);
    let address_space = context.limits.sparse_address_space_size;
    let host = VkHost::new(context)?;
    println!("device: {name}");
    println!("sparseAddressSpaceSize: {} MiB", address_space >> 20);
    println!("residencyNonResidentStrict: {strict}; queue has graphics: {graphics}");
    if !host.features().sparse_textures {
        println!("SKIPPED: the device has no reserved textures");
        return Ok(());
    }

    let texture = host.create_reserved_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    ))?;
    let tiling = host.texture_tiling(texture)?;
    let tiles_wide = SIZE / tiling.tile_width;
    let pool = host.create_tile_pool(&TilePoolDesc::new(POOL_TILES))?;
    let fence = host.create_fence(0)?;
    let mut bench = Bench {
        host,
        texture,
        pool,
        tiles_wide,
        fence,
        value: 0,
        runs,
    };
    // The initial transition and first-use costs are not part of a bind.
    bench.host.wait_idle()?;
    let warm = bench.mappings(POOL_TILES, true);
    bench.bind(&warm)?;
    let warm = bench.mappings(POOL_TILES, false);
    bench.bind(&warm)?;

    println!(
        "tile {}x{}, {runs} runs, median (max)",
        tiling.tile_width, tiling.tile_height
    );
    for count in BATCHES {
        bench.one_call(count)?;
    }
    let small = Copies::new(&bench.host, 256, 1)?;
    for count in &BATCHES[1..] {
        bench.many_calls(*count, false, &small)?;
        bench.many_calls(*count, true, &small)?;
    }

    let load = Copies::new(&bench.host, LOAD_BYTES, LOAD_COPIES)?;
    println!("graphics queue: until a small submission has signalled");
    for (label, load) in [("idle queue", None), ("behind a load", Some(&load))] {
        let alone = bench.queue_latency(load, 0, &small)?;
        for count in [0].into_iter().chain(BATCHES) {
            let measured = if count == 0 {
                None
            } else {
                Some(bench.queue_latency(load, count, &small)?)
            };
            let shown = measured.as_ref().unwrap_or(&alone);
            println!(
                "  {label}, {count:>4} blocks: {} ms, added {:8.3} ms",
                shown.total,
                shown.total.median - alone.total.median
            );
            if let Some(call) = shown.call {
                println!("      the bind call itself:        {call} ms");
            }
            if let Some(after) = shown.after_load {
                println!("      small after the load signal: {after} ms");
            }
        }
    }

    bench.burst(&small)?;

    let stats = bench.host.sparse_memory_stats()?;
    println!(
        "reserved {} MiB, pools {} MiB",
        stats.reserved_bytes >> 20,
        stats.pool_bytes >> 20
    );
    bench.host.destroy_texture(bench.texture);
    bench.host.destroy_tile_pool(bench.pool);
    bench.host.wait_idle()?;
    drop(bench);
    ensure!(validation_errors() == 0, "validation errors");
    Ok(())
}
