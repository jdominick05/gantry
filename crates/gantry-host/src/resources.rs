//! V2b: device memory, buffers, images and deferred destruction.
//!
//! D3D12 lets the host put every resource in a heap it owns; Vulkan makes the
//! host allocate `VkDeviceMemory` itself. [`Allocator`] suballocates blocks per
//! memory type, so creating thousands of small resources does not run into
//! `maxMemoryAllocationCount`.
//!
//! Lifetime is the caller's: a [`Buffer`] or [`Image`] holds an [`Allocation`]
//! (a block index, an offset and a size), and the owner must return it through
//! [`Allocator::free`] *after* the GPU is done. [`Retired`] is the timeline-keyed
//! queue for that: handles are pushed with the timeline value that last used
//! them and released once the value completes.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use ash::vk::{self, Handle as _};
use gantry_host_api::device::{HostMemoryStats, MemoryKindStats};

/// A sorted, coalescing list of free byte ranges inside one block.
///
/// Pure arithmetic, so it is unit-tested without a device.
#[derive(Debug, Clone)]
pub struct Ranges {
    free: Vec<(u64, u64)>,
}

impl Ranges {
    pub fn new(size: u64) -> Self {
        Self {
            free: if size == 0 {
                Vec::new()
            } else {
                vec![(0, size)]
            },
        }
    }

    /// First-fit allocation of `size` bytes aligned to `align`.
    ///
    /// Returns the offset, or `None` when no free range can hold it.
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 {
            return None;
        }
        let align = align.max(1);
        for index in 0..self.free.len() {
            let (start, len) = self.free[index];
            let Some(end_limit) = start.checked_add(len) else {
                continue;
            };
            let Some(offset) = align_up(start, align) else {
                continue;
            };
            let Some(end) = offset.checked_add(size) else {
                continue;
            };
            if end > end_limit {
                continue;
            }
            let pad = offset - start;
            let tail = end_limit - end;
            match (pad > 0, tail > 0) {
                (false, false) => {
                    self.free.remove(index);
                }
                (true, false) => {
                    self.free[index] = (start, pad);
                }
                (false, true) => {
                    self.free[index] = (end, tail);
                }
                (true, true) => {
                    self.free[index] = (start, pad);
                    self.free.insert(index + 1, (end, tail));
                }
            }
            return Some(offset);
        }
        None
    }

    /// Return `[offset, offset + size)` and merge it with touching neighbours.
    ///
    /// Returns false when the range overlaps free space, which means a double
    /// or stale free; the list is left untouched in that case.
    pub fn free(&mut self, offset: u64, size: u64) -> bool {
        if size == 0 {
            return true;
        }
        let Some(end) = offset.checked_add(size) else {
            return false;
        };
        let index = self.free.partition_point(|&(start, _)| start < offset);
        if index > 0 {
            let (start, len) = self.free[index - 1];
            if start.saturating_add(len) > offset {
                return false;
            }
        }
        if let Some(&(start, _)) = self.free.get(index) {
            if end > start {
                return false;
            }
        }
        self.free.insert(index, (offset, size));
        // Merge forward, then backward; both are single steps because the list
        // is kept coalesced.
        if let Some((start, len)) = self.free.get(index).copied() {
            if let Some(&(next, next_len)) = self.free.get(index + 1) {
                if start.saturating_add(len) == next {
                    self.free[index] = (start, len + next_len);
                    self.free.remove(index + 1);
                }
            }
        }
        if index > 0 {
            if let Some(&(prev, prev_len)) = self.free.get(index - 1) {
                let (start, len) = self.free[index];
                if prev.saturating_add(prev_len) == start {
                    self.free[index - 1] = (prev, prev_len + len);
                    self.free.remove(index);
                }
            }
        }
        true
    }

    /// Largest free range, for block-selection heuristics.
    pub fn largest(&self) -> u64 {
        self.free.iter().map(|&(_, len)| len).max().unwrap_or(0)
    }

    /// Total free bytes across every range, not just the largest.
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|&(_, len)| len).sum()
    }

    pub fn free_ranges(&self) -> usize {
        self.free.len()
    }
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    // Drivers report power-of-two alignments; divide rather than mask so a
    // bogus alignment still terminates.
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// Where a resource should live.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryKind {
    /// Device-local, not host-visible: the normal target for GPU reads.
    Device,
    /// Host-visible and coherent: staging uploads and small write-once buffers.
    Upload,
    /// Host-visible and cached: copies the CPU reads back.
    Readback,
    /// Device-local, host-visible, and coherent (ReBAR VRAM or unified APU
    /// memory). Never falls back to non-device-local memory.
    DeviceHostCoherent,
}

impl MemoryKind {
    fn required(self) -> vk::MemoryPropertyFlags {
        match self {
            // Prefer device-local; fall back to any device-visible type.
            MemoryKind::Device => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            MemoryKind::Upload => {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            }
            MemoryKind::Readback => {
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED
            }
            MemoryKind::DeviceHostCoherent => {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
            }
        }
    }

    /// Property flags to avoid when another type also qualifies.
    fn avoid(self) -> vk::MemoryPropertyFlags {
        match self {
            MemoryKind::Device | MemoryKind::DeviceHostCoherent => vk::MemoryPropertyFlags::empty(),
            // Keep staging out of the small BAR window when a system-visible
            // heap is available.
            MemoryKind::Upload => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            MemoryKind::Readback => vk::MemoryPropertyFlags::empty(),
        }
    }

    fn block_size(self) -> u64 {
        match self {
            MemoryKind::Device | MemoryKind::Upload | MemoryKind::DeviceHostCoherent => 64 << 20,
            MemoryKind::Readback => 8 << 20,
        }
    }
}

/// Select the best `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type
/// matching `type_bits`, returning `(type_index, heap_size_bytes)`.
///
/// Ranking:
/// 1. Largest `DEVICE_LOCAL` heap backing the memory type (so a full ReBAR
///    heap beats a small 256 MiB BAR window).
/// 2. Prefer `HOST_CACHED` on equal heap sizes (fast CPU reads on unified APU
///    memory).
/// 3. Lowest memory type index as deterministic tie-breaker.
pub(crate) fn select_device_host_coherent_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<(u32, u64)> {
    let required = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let type_count = (mem.memory_type_count as usize)
        .min(mem.memory_types.len())
        .min(32);
    let heap_count = (mem.memory_heap_count as usize).min(mem.memory_heaps.len());
    let mut best: Option<(u32, u64, bool)> = None;
    for index in 0..type_count {
        if type_bits & (1u32 << index) == 0 {
            continue;
        }
        let mt = &mem.memory_types[index];
        if !mt.property_flags.contains(required) {
            continue;
        }
        let heap_index = mt.heap_index as usize;
        if heap_index >= heap_count {
            continue;
        }
        let heap = &mem.memory_heaps[heap_index];
        if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            continue;
        }
        let cached = mt
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_CACHED);
        let better = match best {
            None => true,
            Some((_, best_size, best_cached)) => {
                heap.size > best_size || (heap.size == best_size && cached && !best_cached)
            }
        };
        if better {
            best = Some((index as u32, heap.size, cached));
        }
    }
    best.map(|(index, heap_size, _)| (index, heap_size))
}

/// Compute the fresh block size for a `size`-byte allocation on a backing heap
/// of `heap_size` bytes.
///
/// Grows blocks with demand (`size * 8`, at least 1 MiB, at most `max_block`),
/// and caps growth against `heap_size` (when non-zero) so a small BAR heap
/// does not fail `vkAllocateMemory` on a request that actually fits. The
/// returned size is always at least `size` (aligned up to 64 KiB when that
/// fits within `heap_size`).
pub(crate) fn compute_block_size(size: u64, max_block: u64, heap_size: u64) -> u64 {
    let cap = if heap_size > 0 {
        max_block.min(heap_size)
    } else {
        max_block
    };
    let target = size.saturating_mul(8).max(1 << 20).min(cap);
    let raw = size.max(target);
    match align_up(raw, 64 << 10) {
        Some(aligned) if heap_size == 0 || aligned <= heap_size => aligned,
        _ => raw,
    }
}

/// Maximum number of empty `VkDeviceMemory` blocks retained per
/// `(MemoryKind, Placement, memory_type_index)` to avoid repeated WDDM
/// allocate/free spikes across bursts.
const MAX_CACHED_EMPTY_BLOCKS: usize = 2;

/// Decide which empty block to free when `freed_index` (of size `freed_size`)
/// becomes empty.
///
/// `other_empty` yields `(index, size)` for every *other* empty block sharing
/// the same `(MemoryKind, Placement, memory_type_index)`. Up to
/// [`MAX_CACHED_EMPTY_BLOCKS`] empty blocks are retained; above that cap, the
/// smallest block is evicted (breaking ties in favor of evicting `freed_index`
/// so already-cached blocks stay hot).
fn select_empty_block_eviction(
    other_empty: impl IntoIterator<Item = (usize, u64)>,
    freed_index: usize,
    freed_size: u64,
) -> Option<usize> {
    let mut count = 0usize;
    let mut smallest: Option<(usize, u64)> = None;
    for (index, size) in other_empty {
        count += 1;
        let is_smaller = match smallest {
            None => true,
            Some((_, best_size)) => size < best_size,
        };
        if is_smaller {
            smallest = Some((index, size));
        }
    }
    if count < MAX_CACHED_EMPTY_BLOCKS {
        return None;
    }
    match smallest {
        Some((index, size)) if size < freed_size => Some(index),
        _ => Some(freed_index),
    }
}

/// Allocate a block of `planned` bytes, trimming cached empty blocks on OOM
/// before retrying `planned` and finally falling back to `size`.
fn allocate_with_trim<T>(
    planned: u64,
    size: u64,
    mut allocate: impl FnMut(u64) -> Result<T, vk::Result>,
    mut trim_type: impl FnMut() -> bool,
    mut trim_all: impl FnMut() -> bool,
) -> Result<(T, u64), vk::Result> {
    let is_oom = |error: vk::Result| {
        matches!(
            error,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY
        )
    };
    let mut last_err = match allocate(planned) {
        Ok(memory) => return Ok((memory, planned)),
        Err(error) if !is_oom(error) => return Err(error),
        Err(error) => error,
    };
    if trim_type() {
        match allocate(planned) {
            Ok(memory) => return Ok((memory, planned)),
            Err(error) if !is_oom(error) => return Err(error),
            Err(error) => last_err = error,
        }
    }
    if trim_all() {
        match allocate(planned) {
            Ok(memory) => return Ok((memory, planned)),
            Err(error) if !is_oom(error) => return Err(error),
            Err(error) => last_err = error,
        }
    }
    if planned > size {
        return allocate(size).map(|memory| (memory, size));
    }
    Err(last_err)
}

/// Allocate a block of `planned` bytes, or of exactly `size` bytes when the
/// device has no room for the larger one. Returns the memory and its size.
///
/// The planned size only saves later calls, so it must not make a request fail
/// that would fit by itself: a device close to its limit is where this matters.
#[cfg(test)]
fn allocate_or_exact<T>(
    planned: u64,
    size: u64,
    allocate: impl FnMut(u64) -> Result<T, vk::Result>,
) -> Result<(T, u64), vk::Result> {
    allocate_with_trim(planned, size, allocate, || false, || false)
}

/// Discover whether the device exposes any
/// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type and the byte size
/// of its largest backing `DEVICE_LOCAL` heap.
pub fn device_host_coherent_info(mem: &vk::PhysicalDeviceMemoryProperties) -> Option<(u32, u64)> {
    select_device_host_coherent_type(mem, u32::MAX)
}

/// How a resource is laid out in memory, which decides whether it may share a
/// block.
///
/// Vulkan forbids a linear (buffer) allocation and an optimal-tiling image from
/// sharing a `bufferImageGranularity` page. Blocks are kept per placement, and
/// every optimal allocation is padded to whole granularity pages, so no page
/// ever holds two incompatible allocations regardless of image format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Placement {
    Linear,
    Optimal,
}

/// A slice of a block, bound into a buffer or image.
///
/// Not `Copy`: exactly one owner may return it to the allocator.
#[derive(Debug)]
pub struct Allocation {
    pub block: u32,
    pub offset: u64,
    pub size: u64,
    pub memory: vk::DeviceMemory,
    /// Host address for this allocation, when the block is mapped. Stored as
    /// an integer so the whole type stays `Send`.
    pub mapped: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
struct SuballocMeta {
    requested_bytes: u64,
    is_staging_or_upload: bool,
}

#[derive(Default)]
struct MemoryLedgerState {
    stats: HostMemoryStats,
    imported_memories: HashMap<u64, u64>,
}

impl MemoryLedgerState {
    fn kind_mut(&mut self, kind: MemoryKind) -> &mut MemoryKindStats {
        match kind {
            MemoryKind::Device => &mut self.stats.device,
            MemoryKind::Upload => &mut self.stats.upload,
            MemoryKind::Readback => &mut self.stats.readback,
            MemoryKind::DeviceHostCoherent => &mut self.stats.device_host_coherent,
        }
    }
}

/// Thread-safe leaf ledger maintaining O(1)-readable [`HostMemoryStats`]
/// counters for [`Allocator`] and [`VkHost`](crate::vkhost::VkHost).
///
/// Never held across Vulkan driver calls so periodic snapshots remain cheap
/// and cannot participate in lock-order cycles.
#[derive(Default)]
pub(crate) struct MemoryLedger {
    inner: Mutex<MemoryLedgerState>,
}

impl MemoryLedger {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn snapshot(&self) -> HostMemoryStats {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .stats
    }

    pub(crate) fn record_suballoc(
        &self,
        kind: MemoryKind,
        requested_bytes: u64,
        used_bytes: u64,
        new_block_bytes: Option<u64>,
    ) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let entry = state.kind_mut(kind);
        entry.live_allocations = entry.live_allocations.saturating_add(1);
        entry.bytes_requested = entry.bytes_requested.saturating_add(requested_bytes);
        entry.used_bytes = entry.used_bytes.saturating_add(used_bytes);
        if let Some(block_bytes) = new_block_bytes {
            entry.block_count = entry.block_count.saturating_add(1);
            entry.block_bytes = entry.block_bytes.saturating_add(block_bytes);
        }
    }

    pub(crate) fn record_subfree(
        &self,
        kind: MemoryKind,
        requested_bytes: u64,
        used_bytes: u64,
        freed_block_bytes: Option<u64>,
    ) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let entry = state.kind_mut(kind);
        entry.live_allocations = entry.live_allocations.saturating_sub(1);
        entry.bytes_requested = entry.bytes_requested.saturating_sub(requested_bytes);
        entry.used_bytes = entry.used_bytes.saturating_sub(used_bytes);
        if let Some(block_bytes) = freed_block_bytes {
            entry.block_count = entry.block_count.saturating_sub(1);
            entry.block_bytes = entry.block_bytes.saturating_sub(block_bytes);
        }
    }

    pub(crate) fn record_block_freed(&self, kind: MemoryKind, block_bytes: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let entry = state.kind_mut(kind);
        entry.block_count = entry.block_count.saturating_sub(1);
        entry.block_bytes = entry.block_bytes.saturating_sub(block_bytes);
    }

    pub(crate) fn record_imported_host_created(&self, raw_memory: u64, bytes: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(prev) = state.imported_memories.insert(raw_memory, bytes) {
            state.stats.imported_host_bytes = state
                .stats
                .imported_host_bytes
                .saturating_sub(prev)
                .saturating_add(bytes);
        } else {
            state.stats.imported_host_count = state.stats.imported_host_count.saturating_add(1);
            state.stats.imported_host_bytes = state.stats.imported_host_bytes.saturating_add(bytes);
        }
    }

    pub(crate) fn record_imported_host_destroyed(&self, raw_memory: u64) -> bool {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(bytes) = state.imported_memories.remove(&raw_memory) {
            state.stats.imported_host_count = state.stats.imported_host_count.saturating_sub(1);
            state.stats.imported_host_bytes = state.stats.imported_host_bytes.saturating_sub(bytes);
            true
        } else {
            false
        }
    }

    pub(crate) fn record_placed_heap_created(&self, bytes: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.dedicated_or_placed_heap_count =
            state.stats.dedicated_or_placed_heap_count.saturating_add(1);
        state.stats.dedicated_or_placed_heap_bytes = state
            .stats
            .dedicated_or_placed_heap_bytes
            .saturating_add(bytes);
    }

    pub(crate) fn record_placed_heap_destroyed(&self, bytes: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.dedicated_or_placed_heap_count =
            state.stats.dedicated_or_placed_heap_count.saturating_sub(1);
        state.stats.dedicated_or_placed_heap_bytes = state
            .stats
            .dedicated_or_placed_heap_bytes
            .saturating_sub(bytes);
    }

    pub(crate) fn record_buffer_created(&self, req_bytes: u64, is_staging_or_upload: bool) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_buffer_count = state.stats.live_buffer_count.saturating_add(1);
        state.stats.live_buffer_requirements_bytes = state
            .stats
            .live_buffer_requirements_bytes
            .saturating_add(req_bytes);
        if is_staging_or_upload {
            state.stats.staging_and_upload_buffer_bytes = state
                .stats
                .staging_and_upload_buffer_bytes
                .saturating_add(req_bytes);
        }
    }

    pub(crate) fn record_buffer_destroyed(&self, req_bytes: u64, is_staging_or_upload: bool) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_buffer_count = state.stats.live_buffer_count.saturating_sub(1);
        state.stats.live_buffer_requirements_bytes = state
            .stats
            .live_buffer_requirements_bytes
            .saturating_sub(req_bytes);
        if is_staging_or_upload {
            state.stats.staging_and_upload_buffer_bytes = state
                .stats
                .staging_and_upload_buffer_bytes
                .saturating_sub(req_bytes);
        }
    }

    pub(crate) fn record_image_created(&self, req_bytes: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_image_count = state.stats.live_image_count.saturating_add(1);
        state.stats.live_image_requirements_bytes = state
            .stats
            .live_image_requirements_bytes
            .saturating_add(req_bytes);
    }

    pub(crate) fn record_image_destroyed(&self, req_bytes: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_image_count = state.stats.live_image_count.saturating_sub(1);
        state.stats.live_image_requirements_bytes = state
            .stats
            .live_image_requirements_bytes
            .saturating_sub(req_bytes);
    }

    pub(crate) fn record_graphics_pipelines_created(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_graphics_pipelines =
            state.stats.live_graphics_pipelines.saturating_add(count);
    }

    pub(crate) fn record_graphics_pipelines_destroyed(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_graphics_pipelines =
            state.stats.live_graphics_pipelines.saturating_sub(count);
    }

    pub(crate) fn record_compute_pipelines_created(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_compute_pipelines =
            state.stats.live_compute_pipelines.saturating_add(count);
    }

    pub(crate) fn record_compute_pipelines_destroyed(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_compute_pipelines =
            state.stats.live_compute_pipelines.saturating_sub(count);
    }

    pub(crate) fn record_image_views_created(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_image_views = state.stats.live_image_views.saturating_add(count);
    }

    pub(crate) fn record_image_views_destroyed(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_image_views = state.stats.live_image_views.saturating_sub(count);
    }

    pub(crate) fn record_samplers_created(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_samplers = state.stats.live_samplers.saturating_add(count);
    }

    pub(crate) fn record_samplers_destroyed(&self, count: u64) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.stats.live_samplers = state.stats.live_samplers.saturating_sub(count);
    }
}

struct Block {
    memory: vk::DeviceMemory,
    ranges: Ranges,
    alloc_meta: HashMap<u64, SuballocMeta>,
    size: u64,
    type_index: u32,
    kind: MemoryKind,
    placement: Placement,
    mapped: Option<u64>,
}

impl Block {
    fn is_empty(&self) -> bool {
        self.ranges.free_ranges() == 1 && self.ranges.largest() == self.size
    }
}

/// Suballocating device-memory pool.
///
/// Up to `MAX_CACHED_EMPTY_BLOCKS` empty blocks are retained per
/// `(MemoryKind, Placement, memory_type_index)` to avoid repeated driver
/// allocate/free spikes. Cached empty blocks are trimmed automatically on OOM,
/// and `Drop` frees only empty blocks (non-empty blocks are left untouched so
/// live handles are never freed out from under them). It owns its device
/// handle, so it can outlive any borrow of [`Context`](crate::context::Context)
/// and be shared between threads. Callers using `Allocator` standalone must
/// ensure the device is idle and `Allocator` drops before `Context`.
pub struct Allocator {
    device: Arc<ash::Device>,
    mem: vk::PhysicalDeviceMemoryProperties,
    /// `bufferImageGranularity`: optimal allocations are padded to whole pages.
    granularity: u64,
    blocks: Mutex<Vec<Option<Block>>>,
    ledger: Arc<MemoryLedger>,
    /// The memory type of the last host pointer import, plus one; 0 before
    /// the first.
    imported_type: std::sync::atomic::AtomicU32,
    /// Buffers released lately, for the report on a lost device.
    retired: Arc<crate::retired::RetiredRanges>,
    /// Live buffers with a GPU device address, including host-internal ones.
    buffer_addresses: crate::buffer_addresses::BufferAddressRegistry,
}

impl Allocator {
    pub fn new(
        device: Arc<ash::Device>,
        mem: vk::PhysicalDeviceMemoryProperties,
        buffer_image_granularity: u64,
    ) -> Self {
        Self {
            device,
            mem,
            granularity: buffer_image_granularity.max(1),
            blocks: Mutex::new(Vec::new()),
            ledger: Arc::new(MemoryLedger::new()),
            imported_type: std::sync::atomic::AtomicU32::new(0),
            retired: Default::default(),
            buffer_addresses: Default::default(),
        }
    }

    /// The memory type host pointer imports take: the one the last import
    /// took, or before the first the one an upload would.
    pub(crate) fn host_import_type(&self) -> Option<u32> {
        match self
            .imported_type
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            0 => self.type_index(u32::MAX, MemoryKind::Upload),
            taken => Some(taken - 1),
        }
    }

    pub(crate) fn retired(&self) -> &Arc<crate::retired::RetiredRanges> {
        &self.retired
    }

    pub(crate) fn buffer_addresses(&self) -> &crate::buffer_addresses::BufferAddressRegistry {
        &self.buffer_addresses
    }

    pub(crate) fn ledger(&self) -> &Arc<MemoryLedger> {
        &self.ledger
    }

    /// Snapshot live memory statistics tracked by this allocator and its
    /// associated host ledger.
    pub fn memory_stats(&self) -> HostMemoryStats {
        self.ledger.snapshot()
    }

    pub(crate) fn type_index(&self, bits: u32, kind: MemoryKind) -> Option<u32> {
        if kind == MemoryKind::DeviceHostCoherent {
            // Fail closed: never fall back to non-device-local memory.
            return select_device_host_coherent_type(&self.mem, bits).map(|(index, _)| index);
        }
        let required = kind.required();
        let avoid = kind.avoid();
        let mut fallback = None;
        for index in 0..self.mem.memory_type_count {
            if bits & (1 << index) == 0 {
                continue;
            }
            let flags = self.mem.memory_types[index as usize].property_flags;
            if !flags.contains(required) {
                continue;
            }
            if avoid.is_empty() || !flags.contains(avoid) {
                return Some(index);
            }
            fallback.get_or_insert(index);
        }
        fallback
    }

    /// Reserve `requirements.size` bytes of `kind` memory for a `placement`.
    pub fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        kind: MemoryKind,
        placement: Placement,
    ) -> Result<Allocation> {
        self.allocate_with_role(requirements, kind, placement, false)
    }

    fn allocate_with_role(
        &self,
        requirements: vk::MemoryRequirements,
        kind: MemoryKind,
        placement: Placement,
        is_staging_or_upload: bool,
    ) -> Result<Allocation> {
        let requested_bytes = requirements.size;
        let mut size = requirements.size.max(1);
        let mut align = requirements.alignment.max(1);
        if placement == Placement::Optimal {
            // Whole granularity pages: two optimal allocations never share a
            // page, whatever their image formats are.
            size = align_up(size, self.granularity).unwrap_or(size);
            align = align.max(self.granularity);
        }

        // Reuse a block that can hold the request (scan newest blocks first so
        // steady-state allocations hit the active partially-filled block in O(1)).
        {
            let mut blocks = self.blocks.lock().expect("allocator poisoned");
            for (index, slot) in blocks.iter_mut().enumerate().rev() {
                let Some(block) = slot.as_mut() else {
                    continue;
                };
                if block.kind != kind || block.placement != placement {
                    continue;
                }
                if block.type_index >= 32 {
                    continue;
                }
                // `type_index` is a bit position; requirements are a bitmask.
                if (requirements.memory_type_bits >> block.type_index) & 1 == 0 {
                    continue;
                }
                if block.ranges.largest() < size {
                    continue;
                }
                if let Some(offset) = block.ranges.alloc(size, align) {
                    block.alloc_meta.insert(
                        offset,
                        SuballocMeta {
                            requested_bytes,
                            is_staging_or_upload,
                        },
                    );
                    self.ledger
                        .record_suballoc(kind, requested_bytes, size, None);
                    return Ok(Allocation {
                        block: index as u32,
                        offset,
                        size,
                        memory: block.memory,
                        mapped: block.mapped.map(|base| base + offset),
                    });
                }
            }
        }

        let type_index = self
            .type_index(requirements.memory_type_bits, kind)
            .ok_or_else(|| anyhow!("no memory type {kind:?} for {size} bytes"))?;
        let heap_size = {
            let mt = &self.mem.memory_types[type_index as usize];
            let heap_index = mt.heap_index as usize;
            if heap_index < (self.mem.memory_heap_count as usize).min(self.mem.memory_heaps.len()) {
                self.mem.memory_heaps[heap_index].size
            } else {
                0
            }
        };
        // Grow blocks with demand: a 64 KiB request should not reserve 64 MiB,
        // and growth must not exceed the backing heap (e.g. a small BAR window).
        let planned = compute_block_size(size, kind.block_size(), heap_size);
        let (memory, block_size) = allocate_with_trim(
            planned,
            size,
            |block_size| {
                // Every block is device-addressable: buffers are created with
                // SHADER_DEVICE_ADDRESS, so their memory must carry the same bit.
                // `Context` enables `bufferDeviceAddress` for this reason.
                let mut address_flags = vk::MemoryAllocateFlagsInfo::default()
                    .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                unsafe {
                    self.device.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(block_size)
                            .memory_type_index(type_index)
                            .push_next(&mut address_flags),
                        None,
                    )
                }
            },
            || self.trim_empty_blocks(Some(type_index)) > 0,
            || self.trim_empty_blocks(None) > 0,
        )?;
        let mapped = if self.mem.memory_types[type_index as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            match unsafe {
                self.device
                    .map_memory(memory, 0, block_size, vk::MemoryMapFlags::empty())
            } {
                Ok(pointer) => Some(pointer as u64),
                Err(error) => {
                    unsafe { self.device.free_memory(memory, None) };
                    return Err(error.into());
                }
            }
        } else {
            None
        };

        let mut ranges = Ranges::new(block_size);
        let offset = ranges
            .alloc(size, align)
            .ok_or_else(|| anyhow!("fresh {block_size}-byte block cannot hold {size} bytes"))?;
        let mut alloc_meta = HashMap::new();
        alloc_meta.insert(
            offset,
            SuballocMeta {
                requested_bytes,
                is_staging_or_upload,
            },
        );
        let block = Block {
            memory,
            ranges,
            alloc_meta,
            size: block_size,
            type_index,
            kind,
            placement,
            mapped,
        };
        let index = {
            let mut blocks = self.blocks.lock().expect("allocator poisoned");
            let idx = if let Some(pos) = blocks.iter().rposition(Option::is_none) {
                blocks[pos] = Some(block);
                pos as u32
            } else {
                blocks.push(Some(block));
                (blocks.len() - 1) as u32
            };
            self.ledger
                .record_suballoc(kind, requested_bytes, size, Some(block_size));
            idx
        };
        Ok(Allocation {
            block: index,
            offset,
            size,
            memory,
            mapped: mapped.map(|base| base + offset),
        })
    }

    /// Return an allocation; up to `MAX_CACHED_EMPTY_BLOCKS` empty blocks per
    /// `(MemoryKind, Placement, memory_type_index)` are retained for reuse.
    ///
    /// Blocks keep their index while any allocation is live, so the list never
    /// shifts underneath a [`Buffer`] or [`Image`]; an evicted empty block is
    /// destroyed outside the allocator lock.
    pub fn free(&self, allocation: Allocation) {
        let _ = self.free_and_return_meta(allocation);
    }

    fn free_and_return_meta(&self, allocation: Allocation) -> Option<SuballocMeta> {
        if allocation.block == u32::MAX {
            self.ledger
                .record_imported_host_destroyed(allocation.memory.as_raw());
            unsafe { self.device.free_memory(allocation.memory, None) };
            return None;
        }
        let mut blocks = self.blocks.lock().expect("allocator poisoned");
        let block_index = allocation.block as usize;
        let slot = blocks.get_mut(block_index)?;
        let block = slot.as_mut()?;
        if block.memory != allocation.memory {
            return None;
        }
        let freed = block.ranges.free(allocation.offset, allocation.size);
        // A double or stale free would hand the same bytes to two allocations;
        // refuse it instead of corrupting the list.
        debug_assert!(
            freed,
            "double free at {}+{}",
            allocation.offset, allocation.size
        );
        if !freed {
            return None;
        }
        let meta = block
            .alloc_meta
            .remove(&allocation.offset)
            .unwrap_or(SuballocMeta {
                requested_bytes: allocation.size,
                is_staging_or_upload: false,
            });
        let kind = block.kind;
        let placement = block.placement;
        let type_index = block.type_index;
        let block_size = block.size;
        let empty = block.is_empty();
        let evicted = if empty {
            let victim = select_empty_block_eviction(
                blocks.iter().enumerate().filter_map(|(idx, slot)| {
                    if idx == block_index {
                        return None;
                    }
                    let other = slot.as_ref()?;
                    if other.kind == kind
                        && other.placement == placement
                        && other.type_index == type_index
                        && other.is_empty()
                    {
                        Some((idx, other.size))
                    } else {
                        None
                    }
                }),
                block_index,
                block_size,
            );
            victim.and_then(|idx| blocks[idx].take())
        } else {
            None
        };
        if let Some(evicted) = &evicted {
            self.retired.free_block(evicted.memory.as_raw());
        }
        let freed_block_bytes = evicted.as_ref().map(|evicted| evicted.size);
        let evicted_kind = evicted.as_ref().map(|evicted| evicted.kind);
        debug_assert!(evicted_kind.is_none() || evicted_kind == Some(kind));
        self.ledger.record_subfree(
            kind,
            meta.requested_bytes,
            allocation.size,
            freed_block_bytes,
        );
        // No list names the evicted block any more, so the driver can take its
        // time without every other thread waiting for the lock.
        drop(blocks);
        if let Some(block) = evicted {
            self.release_block(block);
        }
        Some(meta)
    }

    #[cfg(test)]
    pub(crate) fn free_empty_blocks(&self) -> usize {
        self.trim_empty_blocks(None)
    }

    fn trim_empty_blocks(&self, only_type: Option<u32>) -> usize {
        let drained = {
            let mut blocks = self.blocks.lock().expect("allocator poisoned");
            let mut drained = Vec::new();
            for slot in blocks.iter_mut() {
                let matches = slot.as_ref().is_some_and(|block| {
                    block.is_empty()
                        && only_type.is_none_or(|type_index| block.type_index == type_index)
                });
                if matches {
                    if let Some(block) = slot.take() {
                        self.retired.free_block(block.memory.as_raw());
                        self.ledger.record_block_freed(block.kind, block.size);
                        drained.push(block);
                    }
                }
            }
            drained
        };
        let count = drained.len();
        for block in drained {
            self.release_block(block);
        }
        count
    }

    fn release_block(&self, block: Block) {
        unsafe {
            if block.mapped.is_some() {
                self.device.unmap_memory(block.memory);
            }
            self.device.free_memory(block.memory, None);
        }
    }

    /// Bytes reserved from the driver, and bytes handed out.
    pub fn stats(&self) -> (u64, u64) {
        let blocks = self.blocks.lock().expect("allocator poisoned");
        let mut reserved = 0;
        let mut free = 0;
        for block in blocks.iter().flatten() {
            reserved += block.size;
            free += block.ranges.free_bytes();
        }
        (reserved, reserved.saturating_sub(free))
    }

    /// Per-kind `(block_count, reserved_bytes, used_bytes)` for
    /// `[Device, Upload, Readback]`.
    pub fn stats_by_kind(&self) -> [(u32, u64, u64); 3] {
        let blocks = self.blocks.lock().expect("allocator poisoned");
        let mut out = [(0u32, 0u64, 0u64); 3];
        for block in blocks.iter().flatten() {
            let idx = match block.kind {
                MemoryKind::Device | MemoryKind::DeviceHostCoherent => 0,
                MemoryKind::Upload => 1,
                MemoryKind::Readback => 2,
            };
            out[idx].0 += 1;
            out[idx].1 += block.size;
            out[idx].2 += block.size.saturating_sub(block.ranges.free_bytes());
        }
        out
    }

    pub fn block_count(&self) -> usize {
        self.blocks
            .lock()
            .expect("allocator poisoned")
            .iter()
            .flatten()
            .count()
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        let blocks = std::mem::take(
            self.blocks
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner()),
        );
        for block in blocks.into_iter().flatten() {
            // Only release empty cached blocks; non-empty blocks may still be
            // bound to live buffers/images on early error exits.
            if block.is_empty() {
                self.retired.free_block(block.memory.as_raw());
                self.ledger.record_block_freed(block.kind, block.size);
                self.release_block(block);
            }
        }
    }
}

/// A buffer plus the memory it lives in.
#[derive(Debug)]
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
    pub size: u64,
    /// Device address, always enabled: descriptors, DGC and `WriteBuffer-
    /// Immediate` all want one.
    pub address: u64,
}

impl Buffer {
    /// Host pointer for the mapped range, when the memory is host-visible.
    pub fn mapped(&self) -> Option<*mut u8> {
        self.allocation.mapped.map(|pointer| pointer as *mut u8)
    }
}

/// An image, its view, and the layout the next barrier must expect.
#[derive(Debug)]
pub struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub allocation: Allocation,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    /// Layout the device is in. A barrier batch updates it when recorded,
    /// not when queued, so an abandoned batch leaves it untouched.
    pub layout: Arc<Mutex<vk::ImageLayout>>,
}

impl Allocator {
    /// Create a device-addressable buffer. `usage` is OR-ed with
    /// `SHADER_DEVICE_ADDRESS`.
    pub fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        kind: MemoryKind,
    ) -> Result<Buffer> {
        self.create_buffer_with_role(size, usage, kind, kind == MemoryKind::Upload)
    }

    /// Create an internal transient staging/scratch buffer whose requirements
    /// are also counted in `staging_and_upload_buffer_bytes` regardless of
    /// `MemoryKind`.
    pub(crate) fn create_staging_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        kind: MemoryKind,
    ) -> Result<Buffer> {
        self.create_buffer_with_role(size, usage, kind, true)
    }

    fn create_buffer_with_role(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        kind: MemoryKind,
        is_staging_or_upload: bool,
    ) -> Result<Buffer> {
        let size = size.max(1);
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let allocation = match self.allocate_with_role(
            requirements,
            kind,
            Placement::Linear,
            is_staging_or_upload,
        ) {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };

        if let Err(error) = unsafe {
            self.device
                .bind_buffer_memory(buffer, allocation.memory, allocation.offset)
        } {
            unsafe { self.device.destroy_buffer(buffer, None) };
            self.free(allocation);
            return Err(error.into());
        }
        let address = unsafe {
            self.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        self.buffer_addresses.register(address, size);
        self.ledger
            .record_buffer_created(requirements.size, is_staging_or_upload);
        if allocation.block != u32::MAX {
            self.retired.note_block(
                allocation.memory.as_raw(),
                address.saturating_sub(allocation.offset),
                false,
                || {
                    let blocks = self.blocks.lock().expect("allocator poisoned");
                    Some(blocks.get(allocation.block as usize)?.as_ref()?.size)
                },
            );
        }
        Ok(Buffer {
            buffer,
            allocation,
            size,
            address,
        })
    }

    /// Import an already-committed host virtual memory range as a zero-copy
    /// device-addressable `Buffer` via `VK_EXT_external_memory_host`.
    ///
    /// # Safety
    /// - `[host_ptr, host_ptr + size)` must stay valid and committed until after
    ///   `destroy_buffer` returns and all GPU work referencing it has completed.
    /// - The range must not overlap any other live host-imported buffer on the
    ///   same device.
    /// - The caller is responsible for host/device synchronization (flushing CPU
    ///   writes before GPU reads, waiting for GPU completion before reading GPU
    ///   writes).
    pub unsafe fn import_host_buffer(
        &self,
        ext: &ash::ext::external_memory_host::Device,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_ptr: usize,
    ) -> Result<Buffer> {
        let size = size.max(1);
        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let ptr = host_ptr as *mut std::ffi::c_void;
        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        (ext.fp().get_memory_host_pointer_properties_ext)(
            self.device.handle(),
            handle_type,
            ptr,
            &mut host_props,
        )
        .result()?;
        let mut ext_buf_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let buffer = self.device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .push_next(&mut ext_buf_info),
            None,
        )?;
        let requirements = self.device.get_buffer_memory_requirements(buffer);
        if requirements.size > size {
            self.device.destroy_buffer(buffer, None);
            return Err(anyhow!(
                "imported host buffer requirements ({}) exceed contracted size ({})",
                requirements.size,
                size
            ));
        }
        let compatible = requirements.memory_type_bits & host_props.memory_type_bits;
        let type_index = self
            .type_index(compatible, MemoryKind::Upload)
            .ok_or_else(|| {
                self.device.destroy_buffer(buffer, None);
                anyhow!("no compatible host-visible memory type for host pointer import")
            })?;
        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(ptr);
        let mut address_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_size = size;
        let memory = match self.device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(type_index)
                .push_next(&mut import_info)
                .push_next(&mut address_flags),
            None,
        ) {
            Ok(memory) => memory,
            Err(error) => {
                self.device.destroy_buffer(buffer, None);
                return Err(error.into());
            }
        };
        if let Err(error) = self.device.bind_buffer_memory(buffer, memory, 0) {
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
            return Err(error.into());
        }
        let address = self
            .device
            .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        self.buffer_addresses.register(address, size);
        self.ledger
            .record_imported_host_created(memory.as_raw(), alloc_size);
        self.imported_type
            .store(type_index + 1, std::sync::atomic::Ordering::Relaxed);
        Ok(Buffer {
            buffer,
            allocation: Allocation {
                block: u32::MAX,
                offset: 0,
                size: alloc_size,
                memory,
                mapped: Some(host_ptr as u64),
            },
            size,
            address,
        })
    }

    pub fn destroy_buffer(&self, buffer: Buffer) {
        use crate::retired::RetiredKind;
        let kind = match &buffer.allocation {
            allocation if allocation.block == u32::MAX => RetiredKind::Imported,
            allocation if allocation.mapped.is_some() => RetiredKind::Mapped,
            _ => RetiredKind::Device,
        };
        self.retired.note(buffer.address, buffer.size, kind);
        unsafe { self.device.destroy_buffer(buffer.buffer, None) };
        self.buffer_addresses
            .unregister(buffer.address, buffer.size);
        if let Some(meta) = self.free_and_return_meta(buffer.allocation) {
            self.ledger
                .record_buffer_destroyed(meta.requested_bytes, meta.is_staging_or_upload);
        }
    }

    /// Create a 2D image with one mip and one layer, `UNDEFINED` initial
    /// layout, and a matching view.
    pub fn create_image(
        &self,
        extent: vk::Extent3D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        kind: MemoryKind,
    ) -> Result<Image> {
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent)
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage | vk::ImageUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        let allocation = match self.allocate(requirements, kind, Placement::Optimal) {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(error);
            }
        };
        if let Err(error) = unsafe {
            self.device
                .bind_image_memory(image, allocation.memory, allocation.offset)
        } {
            unsafe { self.device.destroy_image(image, None) };
            self.free(allocation);
            return Err(error.into());
        }
        let aspect = match format {
            vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
                vk::ImageAspectFlags::DEPTH
            }
            vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT => {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            }
            _ => vk::ImageAspectFlags::COLOR,
        };
        let view = match unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(aspect)
                            .base_mip_level(0)
                            .level_count(1)
                            .base_array_layer(0)
                            .layer_count(1),
                    ),
                None,
            )
        } {
            Ok(view) => view,
            Err(error) => {
                unsafe { self.device.destroy_image(image, None) };
                self.free(allocation);
                return Err(error.into());
            }
        };
        self.ledger.record_image_created(requirements.size);
        self.ledger.record_image_views_created(1);
        Ok(Image {
            image,
            view,
            allocation,
            format,
            aspect,
            extent,
            layout: Arc::new(Mutex::new(vk::ImageLayout::UNDEFINED)),
        })
    }

    pub fn destroy_image(&self, image: Image) {
        unsafe {
            self.device.destroy_image_view(image.view, None);
            self.device.destroy_image(image.image, None);
        }
        self.ledger.record_image_views_destroyed(1);
        if let Some(meta) = self.free_and_return_meta(image.allocation) {
            self.ledger.record_image_destroyed(meta.requested_bytes);
        }
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }
}

/// One GPU-owned object waiting for a timeline value. The item owns the
/// resource, so there is exactly one path that destroys it.
#[derive(Debug)]
pub enum RetiredItem {
    Buffer(Buffer),
    Image(Image),
    /// Memory handed to the driver by some path the allocator does not track.
    Memory(vk::DeviceMemory),
}

/// Destruction queue keyed on timeline values.
///
/// The runtime retires a resource with the value of the submission that last
/// used it; the frame loop drains everything at or below the completed value.
#[derive(Default)]
pub struct Retired {
    pending: Vec<(u64, RetiredItem)>,
}

impl Retired {
    pub fn push(&mut self, value: u64, item: RetiredItem) {
        self.pending.push((value, item));
    }

    /// Remove and return everything whose value is `<= completed`, in push
    /// order. Each item carries its own allocation, so a handle is destroyed
    /// together with the memory it was bound to.
    pub fn due(&mut self, completed: u64) -> Vec<RetiredItem> {
        let (due, keep): (Vec<_>, Vec<_>) = self
            .pending
            .drain(..)
            .partition(|&(value, _)| value <= completed);
        self.pending = keep;
        due.into_iter().map(|(_, item)| item).collect()
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Highest value still pending, for the frame loop's safety margin.
    pub fn high_water(&self) -> Option<u64> {
        self.pending.iter().map(|&(value, _)| value).max()
    }
}

impl Allocation {
    /// Copy host bytes into a mapped allocation.
    ///
    /// # Safety
    /// The allocation must be host-visible, and no in-flight GPU work may be
    /// reading the range.
    pub unsafe fn write(&self, bytes: &[u8]) -> Option<()> {
        let base = self.mapped? as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), base, bytes.len().min(self.size as usize));
        Some(())
    }

    /// Borrow a mapped allocation as bytes.
    ///
    /// # Safety
    /// The allocation must be host-visible and readable, and the GPU must not
    /// be writing the range.
    pub unsafe fn read(&self, len: usize) -> Option<&[u8]> {
        let base = self.mapped? as *const u8;
        Some(std::slice::from_raw_parts(
            base,
            len.min(self.size as usize),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_aligned_and_exact() {
        let mut ranges = Ranges::new(1024);
        assert_eq!(ranges.alloc(256, 1), Some(0));
        assert_eq!(ranges.alloc(64, 256), Some(256));
        assert_eq!(ranges.alloc(64, 64), Some(320));
        assert_eq!(ranges.largest(), 640);
    }

    #[test]
    fn alloc_skips_misaligned_gap() {
        // 100 bytes, then a 64-aligned block: the 28-byte pad before offset 128
        // stays free, so the list holds the pad and the tail.
        let mut ranges = Ranges::new(1000);
        assert_eq!(ranges.alloc(100, 1), Some(0));
        assert_eq!(ranges.alloc(8, 64), Some(128));
        assert_eq!(ranges.free_ranges(), 2);
        assert_eq!(ranges.largest(), 864);
        assert_eq!(ranges.free_bytes(), 892);
    }

    #[test]
    fn free_coalesces_both_directions() {
        let mut ranges = Ranges::new(4096);
        let a = ranges.alloc(1024, 1).unwrap();
        let b = ranges.alloc(1024, 1).unwrap();
        let c = ranges.alloc(1024, 1).unwrap();
        assert_eq!((a, b, c), (0, 1024, 2048));
        ranges.free(b, 1024);
        assert_eq!(ranges.free_ranges(), 2);
        ranges.free(a, 1024);
        ranges.free(c, 1024);
        assert_eq!(ranges.free_ranges(), 1);
        assert_eq!(ranges.largest(), 4096);
    }

    #[test]
    fn alloc_fails_when_exhausted() {
        let mut ranges = Ranges::new(100);
        assert_eq!(ranges.alloc(100, 1), Some(0));
        assert_eq!(ranges.alloc(1, 1), None);
        assert_eq!(ranges.alloc(0, 1), None);
    }

    #[test]
    fn alignment_larger_than_range_is_skipped() {
        let mut ranges = Ranges::new(64);
        ranges.alloc(62, 1).unwrap();
        // Two bytes left at 62..64; a 2-byte 64-aligned request needs a 128 gap.
        assert_eq!(ranges.alloc(2, 64), None);
    }

    #[test]
    fn random_alloc_free_never_overlaps() {
        let mut ranges = Ranges::new(1 << 16);
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for step in 0..2000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let size = 1 + (state >> 33) % 512;
            let align = 1u64 << ((state >> 20) % 7);
            if step % 3 == 2 && !live.is_empty() {
                let index = (state >> 8) as usize % live.len();
                let (offset, size) = live.swap_remove(index);
                ranges.free(offset, size);
                continue;
            }
            if let Some(offset) = ranges.alloc(size, align) {
                assert_eq!(offset % align, 0);
                for &(other, other_size) in &live {
                    let disjoint = offset + size <= other || other + other_size <= offset;
                    assert!(
                        disjoint,
                        "overlap at {offset}..{} vs {other}..{}",
                        offset + size,
                        other + other_size
                    );
                }
                live.push((offset, size));
            }
        }
    }

    #[test]
    fn retired_partitions_and_orders() {
        let allocation = || Allocation {
            block: 0,
            offset: 0,
            size: 1,
            memory: vk::DeviceMemory::null(),
            mapped: None,
        };
        let mut retired = Retired::default();
        retired.push(
            5,
            RetiredItem::Buffer(Buffer {
                buffer: vk::Buffer::null(),
                allocation: allocation(),
                size: 1,
                address: 0,
            }),
        );
        retired.push(2, RetiredItem::Memory(vk::DeviceMemory::null()));
        retired.push(
            9,
            RetiredItem::Image(Image {
                image: vk::Image::null(),
                view: vk::ImageView::null(),
                allocation: allocation(),
                format: vk::Format::R8G8B8A8_UNORM,
                aspect: vk::ImageAspectFlags::COLOR,
                extent: vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                layout: Arc::new(Mutex::new(vk::ImageLayout::UNDEFINED)),
            }),
        );
        assert_eq!(retired.len(), 3);
        let due = retired.due(5);
        assert_eq!(due.len(), 2);
        // Push order, everything at or below the completed value.
        assert!(matches!(due[0], RetiredItem::Buffer(..)));
        assert!(matches!(due[1], RetiredItem::Memory(_)));
        assert_eq!(retired.high_water(), Some(9));
        assert!(retired
            .due(9)
            .iter()
            .any(|item| matches!(item, RetiredItem::Image(..))));
        assert!(retired.is_empty());
    }

    #[test]
    fn double_free_is_refused() {
        let mut ranges = Ranges::new(4096);
        let offset = ranges.alloc(1024, 1).unwrap();
        assert!(ranges.free(offset, 1024));
        let before = ranges.largest();
        // A second free must not insert a duplicate range.
        assert!(!ranges.free(offset, 1024));
        assert_eq!(ranges.largest(), before);
        // The bytes are still available exactly once.
        assert_eq!(ranges.alloc(1024, 1), Some(offset));
        assert_eq!(ranges.alloc(1024, 1), Some(offset + 1024));
    }

    #[test]
    fn device_host_coherent_selection_matrix() {
        let make_props = |heaps: &[(u64, vk::MemoryHeapFlags)],
                          types: &[(u32, vk::MemoryPropertyFlags)]| {
            let mut props = vk::PhysicalDeviceMemoryProperties::default();
            props.memory_heap_count = heaps.len() as u32;
            for (i, &(size, flags)) in heaps.iter().enumerate() {
                props.memory_heaps[i] = vk::MemoryHeap { size, flags };
            }
            props.memory_type_count = types.len() as u32;
            for (i, &(heap_index, property_flags)) in types.iter().enumerate() {
                props.memory_types[i] = vk::MemoryType {
                    heap_index,
                    property_flags,
                };
            }
            props
        };

        let d = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let hc = vk::MemoryPropertyFlags::HOST_COHERENT;
        let cached = vk::MemoryPropertyFlags::HOST_CACHED;
        let hd = vk::MemoryHeapFlags::DEVICE_LOCAL;

        // 1. Discrete ReBAR GPU: 24 GiB VRAM exposed as DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT.
        let rebar = make_props(
            &[(24 << 30, hd), (32 << 30, vk::MemoryHeapFlags::empty())],
            &[
                (0, d),
                (1, hv | hc),
                (0, d | hv | hc),
                (1, hv | hc | cached),
            ],
        );
        assert_eq!(device_host_coherent_info(&rebar), Some((2, 24 << 30)));
        assert_eq!(
            select_device_host_coherent_type(&rebar, 0b0101),
            Some((2, 24 << 30))
        );
        // When buffer memory_type_bits excludes the ReBAR type, refuse cleanly.
        assert_eq!(select_device_host_coherent_type(&rebar, 0b1011), None);

        // 2. Unified APU: both WC and HOST_CACHED share the same DEVICE_LOCAL heap -> pick cached.
        let apu = make_props(
            &[(16 << 30, hd)],
            &[(0, d), (0, d | hv | hc), (0, d | hv | hc | cached)],
        );
        assert_eq!(device_host_coherent_info(&apu), Some((2, 16 << 30)));

        // 3. Small 256 MiB BAR + large 24 GiB ReBAR heap -> pick the 24 GiB heap.
        let dual_bar = make_props(
            &[(256 << 20, hd), (24 << 30, hd)],
            &[(0, d | hv | hc | cached), (1, d | hv | hc)],
        );
        assert_eq!(device_host_coherent_info(&dual_bar), Some((1, 24 << 30)));

        // 4. No ReBAR: only plain DEVICE_LOCAL and system-RAM HOST_VISIBLE -> None.
        let no_rebar = make_props(
            &[(8 << 30, hd), (32 << 30, vk::MemoryHeapFlags::empty())],
            &[(0, d), (1, hv | hc), (1, hv | hc | cached)],
        );
        assert_eq!(device_host_coherent_info(&no_rebar), None);

        // 5. Missing HOST_COHERENT bit -> must not match.
        let non_coherent = make_props(&[(8 << 30, hd)], &[(0, d | hv)]);
        assert_eq!(device_host_coherent_info(&non_coherent), None);
    }

    #[test]
    fn alloc_in_place_covers_all_four_split_cases() {
        // 1. Exact consumption (no pad, no tail): removes range.
        let mut ranges = Ranges::new(64);
        assert_eq!(ranges.alloc(64, 1), Some(0));
        assert_eq!(ranges.free_ranges(), 0);
        assert_eq!(ranges.free_bytes(), 0);

        // 2. Tail only (no pad, tail > 0): replaces range in place.
        let mut ranges = Ranges::new(100);
        assert_eq!(ranges.alloc(24, 1), Some(0));
        assert_eq!(ranges.free_ranges(), 1);
        assert_eq!(ranges.free, vec![(24, 76)]);

        // 3. Pad only (pad > 0, no tail): shrinks range in place.
        let mut ranges = Ranges::new(128);
        assert_eq!(ranges.alloc(64, 64), Some(0));
        assert_eq!(ranges.alloc(30, 1), Some(64));
        // Free 64..94 -> gap is 64..128 (64 bytes). Requesting 32 bytes aligned to 96 leaves 64..96 pad and no tail.
        assert_eq!(ranges.alloc(32, 32), Some(96));
        assert_eq!(ranges.free_ranges(), 1);
        assert_eq!(ranges.free, vec![(94, 2)]);

        // 4. Both pad and tail (pad > 0, tail > 0): shrinks and inserts tail after it.
        let mut ranges = Ranges::new(256);
        assert_eq!(ranges.alloc(10, 1), Some(0));
        assert_eq!(ranges.alloc(32, 64), Some(64));
        assert_eq!(ranges.free_ranges(), 2);
        assert_eq!(ranges.free, vec![(10, 54), (96, 160)]);
        assert_eq!(ranges.free_bytes(), 214);
    }

    #[test]
    fn empty_block_eviction_retains_cap_and_prefers_larger_blocks() {
        let mib = 1u64 << 20;
        // Fewer than MAX_CACHED_EMPTY_BLOCKS other empty blocks: retain.
        assert_eq!(select_empty_block_eviction([], 0, mib), None);
        assert_eq!(select_empty_block_eviction([(0, mib)], 1, mib), None);

        // At cap with equal-sized cached blocks: evict the newly emptied block.
        assert_eq!(
            select_empty_block_eviction([(0, 64 * mib), (1, 64 * mib)], 2, 64 * mib),
            Some(2)
        );

        // At cap with smaller cached blocks: evict the smallest cached block so
        // the larger newly emptied block stays cached.
        assert_eq!(
            select_empty_block_eviction([(0, 4 * mib), (1, mib)], 2, 64 * mib),
            Some(1)
        );

        // At cap with larger cached blocks: evict the smaller newly emptied block.
        assert_eq!(
            select_empty_block_eviction([(0, 64 * mib), (1, 16 * mib)], 2, mib),
            Some(2)
        );
    }

    #[test]
    fn allocate_with_trim_reclaims_cached_blocks_on_oom() {
        use std::cell::Cell;

        let kib = 1u64 << 10;
        let freed_type = Cell::new(false);
        let freed_all = Cell::new(false);
        let mut tried = Vec::new();
        // OOM until same-type cache is trimmed: retries `planned` and succeeds
        // without touching other types or shrinking to `size`.
        let got = allocate_with_trim(
            1024 * kib,
            128 * kib,
            |bytes| {
                tried.push(bytes);
                if freed_type.get() {
                    Ok(bytes)
                } else {
                    Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                }
            },
            || {
                freed_type.set(true);
                true
            },
            || {
                freed_all.set(true);
                true
            },
        );
        assert_eq!(got, Ok((1024 * kib, 1024 * kib)));
        assert_eq!(tried, [1024 * kib, 1024 * kib]);
        assert!(freed_type.get());
        assert!(!freed_all.get());

        // Same-type trim is not enough (shared heap pressure): trims all types
        // and retries `planned`.
        let freed_type = Cell::new(false);
        let freed_all = Cell::new(false);
        let mut tried = Vec::new();
        let got = allocate_with_trim(
            1024 * kib,
            128 * kib,
            |bytes| {
                tried.push(bytes);
                if freed_all.get() {
                    Ok(bytes)
                } else {
                    Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                }
            },
            || {
                freed_type.set(true);
                false
            },
            || {
                freed_all.set(true);
                true
            },
        );
        assert_eq!(got, Ok((1024 * kib, 1024 * kib)));
        assert_eq!(tried, [1024 * kib, 1024 * kib]);
        assert!(freed_type.get());
        assert!(freed_all.get());

        // Non-OOM errors never trigger trimming.
        let trimmed = Cell::new(false);
        let got = allocate_with_trim(
            1024 * kib,
            128 * kib,
            |_| Err::<u64, _>(vk::Result::ERROR_DEVICE_LOST),
            || {
                trimmed.set(true);
                true
            },
            || {
                trimmed.set(true);
                true
            },
        );
        assert_eq!(got, Err(vk::Result::ERROR_DEVICE_LOST));
        assert!(!trimmed.get());

        // Even after trimming everything, falls back to exact `size` once.
        let mut tried = Vec::new();
        let got = allocate_with_trim(
            1024 * kib,
            128 * kib,
            |bytes| {
                tried.push(bytes);
                if bytes == 128 * kib {
                    Ok(bytes)
                } else {
                    Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                }
            },
            || true,
            || true,
        );
        assert_eq!(got, Ok((128 * kib, 128 * kib)));
        assert_eq!(tried, [1024 * kib, 1024 * kib, 1024 * kib, 128 * kib]);
    }

    #[test]
    fn memory_ledger_tracks_retained_empty_block_and_explicit_free() {
        let ledger = MemoryLedger::new();
        ledger.record_suballoc(MemoryKind::Upload, 4_096, 4_096, Some(65_536));
        // Free suballocation while retaining the empty block: live/used return
        // to zero while block_count/block_bytes remain reserved.
        ledger.record_subfree(MemoryKind::Upload, 4_096, 4_096, None);
        let retained = ledger.snapshot();
        assert_eq!(retained.upload.live_allocations, 0);
        assert_eq!(retained.upload.bytes_requested, 0);
        assert_eq!(retained.upload.used_bytes, 0);
        assert_eq!(retained.upload.block_count, 1);
        assert_eq!(retained.upload.block_bytes, 65_536);

        // Reusing the retained block increments live/used without adding a block.
        ledger.record_suballoc(MemoryKind::Upload, 1_024, 1_024, None);
        let reused = ledger.snapshot();
        assert_eq!(reused.upload.live_allocations, 1);
        assert_eq!(reused.upload.block_count, 1);
        assert_eq!(reused.upload.block_bytes, 65_536);

        // Free suballocation and explicitly release the empty block (trim/Drop).
        ledger.record_subfree(MemoryKind::Upload, 1_024, 1_024, None);
        ledger.record_block_freed(MemoryKind::Upload, 65_536);
        assert_eq!(ledger.snapshot(), HostMemoryStats::default());
    }

    #[test]
    fn a_block_that_does_not_fit_falls_back_to_the_request() {
        let kib = 1u64 << 10;
        let room = |limit: u64, tried: &mut Vec<u64>, bytes: u64| {
            tried.push(bytes);
            if bytes <= limit {
                Ok(bytes)
            } else {
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            }
        };
        let mut tried = Vec::new();
        let got = allocate_or_exact(1024 * kib, 128 * kib, |b| room(2048 * kib, &mut tried, b));
        assert_eq!(got, Ok((1024 * kib, 1024 * kib)));
        assert_eq!(tried, [1024 * kib]);

        tried.clear();
        let got = allocate_or_exact(1024 * kib, 128 * kib, |b| room(512 * kib, &mut tried, b));
        assert_eq!(got, Ok((128 * kib, 128 * kib)));
        assert_eq!(tried, [1024 * kib, 128 * kib]);

        // No room for the request either: its error comes back, once.
        tried.clear();
        let got = allocate_or_exact(1024 * kib, 128 * kib, |b| room(64 * kib, &mut tried, b));
        assert_eq!(got, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(tried, [1024 * kib, 128 * kib]);

        // The same size is not tried twice, and another error is not retried.
        tried.clear();
        assert!(allocate_or_exact(128 * kib, 128 * kib, |b| room(0, &mut tried, b)).is_err());
        assert_eq!(tried.len(), 1);
        let mut calls = 0;
        let got = allocate_or_exact(1024 * kib, 128 * kib, |_| {
            calls += 1;
            Err::<u64, _>(vk::Result::ERROR_DEVICE_LOST)
        });
        assert_eq!((got, calls), (Err(vk::Result::ERROR_DEVICE_LOST), 1));
    }

    #[test]
    fn block_size_respects_small_backing_heap() {
        let mib = 1u64 << 20;
        let kib = 1u64 << 10;
        // Normal large heap: standard demand-driven growth.
        assert_eq!(compute_block_size(64 * kib, 64 * mib, 16 << 30), mib);
        assert_eq!(compute_block_size(16 * mib, 64 * mib, 16 << 30), 64 * mib);
        // Small BAR heap smaller than 64 MiB caps block growth so the request fits.
        assert_eq!(compute_block_size(10 * mib, 64 * mib, 16 * mib), 16 * mib);
        // Heap smaller than the 1 MiB minimum still caps to heap size.
        assert_eq!(
            compute_block_size(256 * kib, 64 * mib, 512 * kib),
            512 * kib
        );
        // Unaligned heap: do not round past heap_size.
        assert_eq!(
            compute_block_size(500 * kib, 64 * mib, 500 * kib),
            500 * kib
        );
        // Request larger than max_block (and/or heap_size) passes through >= size.
        assert_eq!(
            compute_block_size(100 * mib, 64 * mib, 256 * mib),
            100 * mib
        );
        assert_eq!(compute_block_size(100 * mib, 64 * mib, 64 * mib), 100 * mib);
        // Unknown heap size (0) preserves standard growth behavior.
        assert_eq!(compute_block_size(64 * kib, 64 * mib, 0), mib);
        assert_eq!(compute_block_size(16 * mib, 64 * mib, 0), 64 * mib);
    }

    #[test]
    fn memory_ledger_tracks_all_kinds_subsets_and_returns_to_zero() {
        let ledger = MemoryLedger::new();
        assert_eq!(ledger.snapshot(), HostMemoryStats::default());

        // 1. Suballocations across all 4 memory kinds, including Optimal
        //    bufferImageGranularity padding (bytes_requested < used_bytes <= block_bytes).
        ledger.record_suballoc(MemoryKind::Device, 3_000, 4_096, Some(65_536));
        ledger.record_image_created(3_000);
        ledger.record_image_views_created(1);

        ledger.record_suballoc(MemoryKind::Device, 1_024, 1_024, None);
        ledger.record_buffer_created(1_024, false);

        // Internal transient staging buffer allocated in Device memory:
        // counts toward Device suballocator, live_buffer_requirements_bytes,
        // and staging_and_upload_buffer_bytes (subset of live_buffer_requirements_bytes).
        ledger.record_suballoc(MemoryKind::Device, 512, 512, None);
        ledger.record_buffer_created(512, true);

        ledger.record_suballoc(MemoryKind::Upload, 2_048, 2_048, Some(16_384));
        ledger.record_buffer_created(2_048, true);

        ledger.record_suballoc(MemoryKind::Readback, 4_096, 4_096, Some(8_192));
        ledger.record_buffer_created(4_096, false);

        ledger.record_suballoc(MemoryKind::DeviceHostCoherent, 8_192, 8_192, Some(65_536));
        ledger.record_buffer_created(8_192, false);

        // 2. Explicit placed heap + aliased placed resources outside suballocator.
        ledger.record_placed_heap_created(32_768);
        ledger.record_image_created(24_576);
        ledger.record_buffer_created(16_384, true); // placed Upload buffer aliasing same heap

        // 3. Imported host memory: strictly excluded from every GPU total.
        ledger.record_imported_host_created(0x1001, 1_048_576);
        ledger.record_imported_host_created(0x1002, 262_144);

        // 4. CPU-side object counters.
        ledger.record_graphics_pipelines_created(3);
        ledger.record_compute_pipelines_created(2);
        ledger.record_image_views_created(4);
        ledger.record_samplers_created(5);

        let s = ledger.snapshot();
        assert_eq!(s.device.live_allocations, 3);
        assert_eq!(s.device.bytes_requested, 3_000 + 1_024 + 512);
        assert_eq!(s.device.used_bytes, 4_096 + 1_024 + 512);
        assert_eq!(s.device.block_count, 1);
        assert_eq!(s.device.block_bytes, 65_536);
        assert!(s.device.bytes_requested <= s.device.used_bytes);
        assert!(s.device.used_bytes <= s.device.block_bytes);

        assert_eq!(s.upload.live_allocations, 1);
        assert_eq!(s.upload.bytes_requested, 2_048);
        assert_eq!(s.upload.used_bytes, 2_048);
        assert_eq!(s.upload.block_count, 1);
        assert_eq!(s.upload.block_bytes, 16_384);

        assert_eq!(s.readback.live_allocations, 1);
        assert_eq!(s.readback.bytes_requested, 4_096);
        assert_eq!(s.readback.used_bytes, 4_096);
        assert_eq!(s.readback.block_count, 1);
        assert_eq!(s.readback.block_bytes, 8_192);

        assert_eq!(s.device_host_coherent.live_allocations, 1);
        assert_eq!(s.device_host_coherent.bytes_requested, 8_192);
        assert_eq!(s.device_host_coherent.used_bytes, 8_192);
        assert_eq!(s.device_host_coherent.block_count, 1);
        assert_eq!(s.device_host_coherent.block_bytes, 65_536);

        assert_eq!(s.live_image_count, 2);
        assert_eq!(s.live_image_requirements_bytes, 3_000 + 24_576);
        assert_eq!(s.live_buffer_count, 6);
        assert_eq!(
            s.live_buffer_requirements_bytes,
            1_024 + 512 + 2_048 + 4_096 + 8_192 + 16_384
        );
        assert_eq!(s.staging_and_upload_buffer_bytes, 512 + 2_048 + 16_384);
        assert!(s.staging_and_upload_buffer_bytes <= s.live_buffer_requirements_bytes);

        assert_eq!(s.dedicated_or_placed_heap_count, 1);
        assert_eq!(s.dedicated_or_placed_heap_bytes, 32_768);

        // Imported host memory is tracked separately and NEVER added to GPU totals.
        assert_eq!(s.imported_host_count, 2);
        assert_eq!(s.imported_host_bytes, 1_048_576 + 262_144);
        assert_eq!(
            s.total_gpu_allocated_bytes(),
            (65_536 + 16_384 + 8_192 + 65_536) + 32_768
        );

        assert_eq!(s.live_graphics_pipelines, 3);
        assert_eq!(s.live_compute_pipelines, 2);
        assert_eq!(s.live_image_views, 5);
        assert_eq!(s.live_samplers, 5);

        // Destroy everything in reverse/mixed order; verify double-free on
        // imported memory is ignored and every field returns to exact zero.
        assert!(ledger.record_imported_host_destroyed(0x1001));
        assert!(!ledger.record_imported_host_destroyed(0x1001));
        assert!(ledger.record_imported_host_destroyed(0x1002));
        assert!(!ledger.record_imported_host_destroyed(0x9999));

        ledger.record_buffer_destroyed(16_384, true);
        ledger.record_image_destroyed(24_576);
        // Placed heap remains counted until its last backing reference drops.
        assert_eq!(ledger.snapshot().dedicated_or_placed_heap_bytes, 32_768);
        ledger.record_placed_heap_destroyed(32_768);

        ledger.record_buffer_destroyed(8_192, false);
        ledger.record_subfree(MemoryKind::DeviceHostCoherent, 8_192, 8_192, Some(65_536));
        ledger.record_buffer_destroyed(4_096, false);
        ledger.record_subfree(MemoryKind::Readback, 4_096, 4_096, Some(8_192));
        ledger.record_buffer_destroyed(2_048, true);
        ledger.record_subfree(MemoryKind::Upload, 2_048, 2_048, Some(16_384));
        ledger.record_buffer_destroyed(512, true);
        ledger.record_subfree(MemoryKind::Device, 512, 512, None);
        ledger.record_buffer_destroyed(1_024, false);
        ledger.record_subfree(MemoryKind::Device, 1_024, 1_024, None);
        ledger.record_image_destroyed(3_000);
        ledger.record_image_views_destroyed(1);
        ledger.record_subfree(MemoryKind::Device, 3_000, 4_096, Some(65_536));

        ledger.record_graphics_pipelines_destroyed(3);
        ledger.record_compute_pipelines_destroyed(2);
        ledger.record_image_views_destroyed(4);
        ledger.record_samplers_destroyed(5);

        assert_eq!(ledger.snapshot(), HostMemoryStats::default());
    }

    #[test]
    fn memory_ledger_failed_creation_rollbacks_return_to_zero() {
        let ledger = MemoryLedger::new();

        // Simulate bind_buffer_memory failure after suballocating a fresh block:
        // free rolls back the suballocation and empty block; buffer counter was
        // never incremented.
        ledger.record_suballoc(MemoryKind::Device, 4_096, 4_096, Some(65_536));
        ledger.record_subfree(MemoryKind::Device, 4_096, 4_096, Some(65_536));
        assert_eq!(ledger.snapshot(), HostMemoryStats::default());

        // Simulate check_placement failure after create_buffer committed:
        // destroy_buffer rolls back both the buffer counter and suballocation.
        ledger.record_suballoc(MemoryKind::Upload, 256, 256, Some(16_384));
        ledger.record_buffer_created(256, true);
        ledger.record_buffer_destroyed(256, true);
        ledger.record_subfree(MemoryKind::Upload, 256, 256, Some(16_384));
        assert_eq!(ledger.snapshot(), HostMemoryStats::default());

        // Simulate check_placement failure after import_host_buffer succeeded:
        // destroy_buffer frees imported memory without touching GPU totals.
        ledger.record_imported_host_created(0x2001, 4_096);
        assert_eq!(ledger.snapshot().total_gpu_allocated_bytes(), 0);
        assert_eq!(ledger.snapshot().live_buffer_count, 0);
        assert!(ledger.record_imported_host_destroyed(0x2001));
        assert_eq!(ledger.snapshot(), HostMemoryStats::default());

        // Repeated polling snapshots are cheap and side-effect free.
        for _ in 0..10_000 {
            assert_eq!(ledger.snapshot(), HostMemoryStats::default());
        }
    }
}
