//! Reserved 2D textures (RFC 0009): sparse residency images, tile pools and
//! `vkQueueBindSparse`.
//!
//! Order: a bind waits for the host timeline's last value and signals the next
//! one, so it starts after every earlier submission. The queue does not order
//! later submissions behind a sparse bind by itself, so `queue_submit` makes
//! each of them wait for that value (`VkHost::bind_value`).
//!
//! An unfenced mapping only records what changed. [`VkHost::flush_binds`]
//! issues everything recorded as one `vkQueueBindSparse`, one bind for each
//! rectangle of tiles that [`plan_binds`] finds, before whatever
//! could tell the difference: a submission with work, a fenced mapping,
//! `wait_idle` and the destruction of a texture or pool. The last change of a
//! tile wins, so one call never names a tile twice.
//!
//! Nothing recorded is forgotten before its bind has succeeded. A bind that
//! fails leaves it all recorded, the call that needed it returns the error,
//! and the next such call tries again; so no work is submitted over mappings
//! that are missing. A fenced mapping's `wait` stays with its changes.
//!
//! What may be mapped where is [`TileTable`]'s answer, shared with the mock
//! host. This module turns its changes into binds.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};

use ash::vk;
use gantry_host_api::command::{FenceSignal, FenceWait, SubmitDesc};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{TextureId, TilePoolId};
use gantry_host_api::resource::TextureDesc;
use gantry_host_api::sparse::{
    check_reserved_texture, plan_binds, SparseMemoryStats, TextureTile, TextureTiling, TileBind,
    TileChange, TileMapping, TilePoolDesc, TileTable, TILE_BYTES,
};

use super::device::{allocation_error, vk_error};
use super::textures::{image_format_list, texture_state};
use super::{OwnedSemaphore, Submission, VkHost, VkTexture};
use crate::context::Context;
use crate::resources::{Allocation, Allocator, MemoryKind, Placement};

/// The reason a reserved texture or pool is refused.
pub(super) const SPARSE_TEXTURES: &str = "sparse textures";

/// What the host keeps per reserved texture to place its binds.
#[derive(Debug)]
struct ReservedImage {
    image: vk::Image,
    tiling: TextureTiling,
    width: u32,
    height: u32,
    /// Where the mip tail starts in the image's opaque binding space, and the
    /// distance between the tails of two layers (0 with a single tail).
    tail_offset: u64,
    tail_stride: u64,
    /// The address space the image takes.
    bytes: u64,
    /// Memory the host itself bound (the metadata aspect).
    metadata_bytes: u64,
}

/// Memory for one piece of an image's metadata aspect, and where it binds.
struct MetadataBind {
    allocation: Allocation,
    resource_offset: u64,
    size: u64,
}

#[derive(Debug)]
struct Pool {
    allocation: Allocation,
    bytes: u64,
}

/// The reserved textures, tile pools and mappings of a host. Lock order: after
/// `submission`, before `queue_lock`.
#[derive(Default)]
pub(super) struct SparseState {
    table: TileTable,
    textures: HashMap<TextureId, ReservedImage>,
    /// The address space of those, kept so that no call sums them all.
    reserved_bytes: u64,
    /// Every pool that holds memory: live ones, and destroyed ones that a
    /// texture still maps into.
    pools: HashMap<TilePoolId, Pool>,
    /// The index of the next pool id; ids are not reused.
    next_pool: u32,
    /// Ids the caller has not destroyed.
    live_pools: std::collections::HashSet<TilePoolId>,
    /// Pool memory waiting for the host-timeline value that frees it.
    retired: Vec<(u64, Pool)>,
    /// Tiles whose mapping changed since the last bind, with the newest one.
    pending: HashMap<(TextureId, TextureTile), TileChange>,
    /// Metadata binds of textures created since the last bind.
    pending_metadata: Vec<(vk::Image, vk::SparseMemoryBind)>,
    /// Pools whose last mapping a pending change removes.
    pending_freed: Vec<TilePoolId>,
    /// Waits of fenced mappings whose bind failed.
    pending_waits: Vec<(Arc<OwnedSemaphore>, u64)>,
    /// Binds that the driver refused.
    failed_binds: u64,
    /// Entries of the binds it took.
    binds: u64,
    /// How many of the next binds a test makes fail.
    #[cfg(test)]
    pub(super) fail_binds: u32,
    /// The binds of the last `vkQueueBindSparse` that succeeded, for tests.
    #[cfg(test)]
    pub(super) issued: Vec<TileBind>,
}

impl SparseState {
    fn record(&mut self, changes: Vec<TileChange>, freed: Vec<TilePoolId>) {
        self.pending.extend(
            changes
                .into_iter()
                .map(|change| ((change.texture, change.tile), change)),
        );
        self.pending_freed.extend(freed);
    }

    fn has_pending(&self) -> bool {
        !(self.pending.is_empty()
            && self.pending_metadata.is_empty()
            && self.pending_freed.is_empty()
            && self.pending_waits.is_empty())
    }

    /// The recorded changes as rectangles.
    fn pending_rectangles(&self) -> Vec<TileBind> {
        plan_binds(self.pending.values().copied())
    }

    /// The recorded changes as Vulkan binds. They stay recorded.
    fn pending_binds(&self, rectangles: &[TileBind]) -> BTreeMap<vk::Image, ImageBinds> {
        let mut images = image_binds(self, rectangles);
        for &(image, bind) in &self.pending_metadata {
            images.entry(image).or_default().opaque.push(bind);
        }
        images
    }

    /// Forget what was recorded: the bind that `value` signals made it so.
    fn bound(&mut self, value: u64, rectangles: Vec<TileBind>) {
        self.binds += rectangles.len() as u64;
        #[cfg(test)]
        {
            self.issued = rectangles;
        }
        self.pending.clear();
        self.pending_metadata.clear();
        self.pending_waits.clear();
        let freed = std::mem::take(&mut self.pending_freed);
        self.retire_pools(freed, value);
    }

    /// Whether a test asks this bind to fail.
    fn injected_failure(&mut self) -> bool {
        #[cfg(test)]
        if self.fail_binds > 0 {
            self.fail_binds -= 1;
            return true;
        }
        false
    }

    fn retire_pools(&mut self, freed: Vec<TilePoolId>, gate: u64) {
        for id in freed {
            if let Some(pool) = self.pools.remove(&id) {
                self.retired.push((gate, pool));
            }
        }
    }
}

/// The binds of one image.
#[derive(Default)]
struct ImageBinds {
    levels: Vec<vk::SparseImageMemoryBind>,
    opaque: Vec<vk::SparseMemoryBind>,
}

impl VkHost {
    pub(super) fn sparse_state(&self) -> MutexGuard<'_, SparseState> {
        self.sparse
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// The three methods reserved buffers share name that capability on a
    /// host without any reserved resource, as their defaults do.
    pub(super) fn require_reserved(&self) -> GpuResult<()> {
        if self.features.sparse_textures {
            Ok(())
        } else {
            Err(GpuError::Unsupported("sparse resources"))
        }
    }

    fn require_sparse_textures(&self) -> GpuResult<()> {
        if self.features.sparse_textures {
            Ok(())
        } else {
            Err(GpuError::Unsupported(SPARSE_TEXTURES))
        }
    }

    pub(super) fn create_reserved_texture_now(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.require_sparse_textures()?;
        check_reserved_texture(desc)?;
        let flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
        let spec = self.prepare_image_spec(desc, flags)?;
        let samples = vk::SampleCountFlags::TYPE_1;
        let offered = unsafe {
            self.context
                .instance
                .get_physical_device_sparse_image_format_properties(
                    self.context.pd,
                    spec.format,
                    spec.ty,
                    samples,
                    spec.usage,
                    vk::ImageTiling::OPTIMAL,
                )
        };
        if offered.is_empty() {
            return Err(GpuError::Unsupported(SPARSE_TEXTURES));
        }
        let mut create_list = image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: 1,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let device = &self.context.device;
        let image = unsafe { device.create_image(&info, None) }.map_err(vk_error)?;
        let (reserved, metadata) = match self.reserved_layout(image, desc) {
            Ok(layout) => layout,
            Err(error) => {
                unsafe { device.destroy_image(image, None) };
                return Err(error);
            }
        };
        let tiling = reserved.tiling;
        let binds: Vec<vk::SparseMemoryBind> = metadata
            .iter()
            .map(|bind| {
                vk::SparseMemoryBind::default()
                    .resource_offset(bind.resource_offset)
                    .size(bind.size)
                    .memory(bind.allocation.memory)
                    .memory_offset(bind.allocation.offset)
                    .flags(vk::SparseMemoryBindFlags::METADATA)
            })
            .collect();
        let texture = VkTexture {
            image,
            allocation: None,
            placed_heap: None,
            req_size: None,
            sparse: Some(metadata.into_iter().map(|bind| bind.allocation).collect()),
        };
        // The specification caps the address space of all sparse resources.
        let limit = unsafe {
            self.context
                .instance
                .get_physical_device_properties(self.context.pd)
        }
        .limits
        .sparse_address_space_size;
        let taken = self.sparse_state().reserved_bytes;
        if taken.saturating_add(reserved.bytes) > limit {
            self.release_texture(texture);
            return Err(GpuError::OutOfMemory);
        }
        let state = match texture_state(desc.initial_state, desc) {
            Ok(state) => state,
            Err(error) => {
                self.release_texture(texture);
                return Err(error);
            }
        };
        // The metadata aspect must be bound before anything uses the image.
        // It is queued before the initial transition is, so that the flush
        // ahead of that transition binds it.
        self.sparse_state()
            .pending_metadata
            .extend(binds.into_iter().map(|bind| (image, bind)));
        let id = self.insert_texture(desc, texture, state);
        let mut sparse = self.sparse_state();
        sparse.table.insert_texture(id, desc, tiling);
        sparse.reserved_bytes += reserved.bytes;
        sparse.textures.insert(id, reserved);
        Ok(id)
    }

    /// The image's tiling, and the memory for its metadata aspect with where
    /// each piece binds.
    fn reserved_layout(
        &self,
        image: vk::Image,
        desc: &TextureDesc,
    ) -> GpuResult<(ReservedImage, Vec<MetadataBind>)> {
        let device = &self.context.device;
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let type_bit = self
            .sparse_memory_type
            .map(|index| 1u32 << index)
            .ok_or(GpuError::Unsupported(SPARSE_TEXTURES))?;
        // A tile is 64 KiB, and a pool's memory must be usable by the image.
        if requirements.alignment != TILE_BYTES || requirements.memory_type_bits & type_bit == 0 {
            return Err(GpuError::Unsupported(SPARSE_TEXTURES));
        }
        let aspects = unsafe { device.get_image_sparse_memory_requirements(image) };
        let color = aspects
            .iter()
            .find(|a| {
                a.format_properties
                    .aspect_mask
                    .contains(vk::ImageAspectFlags::COLOR)
            })
            .ok_or(GpuError::Unsupported(SPARSE_TEXTURES))?;
        let granularity = color.format_properties.image_granularity;
        let single = color
            .format_properties
            .flags
            .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let first_tail_mip = if color.image_mip_tail_size > 0 {
            color.image_mip_tail_first_lod.min(desc.mip_levels)
        } else {
            desc.mip_levels
        };
        let has_tail = first_tail_mip < desc.mip_levels;
        let tail_tiles = if has_tail {
            color.image_mip_tail_size.div_ceil(TILE_BYTES) as u32
        } else {
            0
        };
        let tiling = TextureTiling {
            tile_width: granularity.width,
            tile_height: granularity.height,
            first_tail_mip,
            tail_tiles,
            tail_count: match (has_tail, single) {
                (false, _) => 0,
                (true, true) => 1,
                (true, false) => desc.array_layers,
            },
        };
        let mut metadata: Vec<MetadataBind> = Vec::new();
        for aspect in aspects.iter().filter(|a| {
            a.format_properties
                .aspect_mask
                .contains(vk::ImageAspectFlags::METADATA)
                && a.image_mip_tail_size > 0
        }) {
            let tails = if aspect
                .format_properties
                .flags
                .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL)
            {
                1
            } else {
                desc.array_layers
            };
            for layer in 0..tails {
                let wanted = vk::MemoryRequirements {
                    size: aspect.image_mip_tail_size,
                    alignment: TILE_BYTES,
                    memory_type_bits: type_bit,
                };
                match self
                    .allocator
                    .allocate(wanted, MemoryKind::Device, Placement::Optimal)
                {
                    Ok(allocation) => metadata.push(MetadataBind {
                        allocation,
                        resource_offset: aspect.image_mip_tail_offset
                            + u64::from(layer) * aspect.image_mip_tail_stride,
                        size: aspect.image_mip_tail_size,
                    }),
                    Err(error) => {
                        for bind in metadata {
                            self.allocator.free(bind.allocation);
                        }
                        return Err(allocation_error(&error));
                    }
                }
            }
        }
        let metadata_bytes = metadata.iter().map(|bind| bind.size).sum();
        let reserved = ReservedImage {
            image,
            tiling,
            width: desc.width,
            height: desc.height,
            tail_offset: color.image_mip_tail_offset,
            tail_stride: if single {
                0
            } else {
                color.image_mip_tail_stride
            },
            bytes: requirements.size,
            metadata_bytes,
        };
        Ok((reserved, metadata))
    }

    pub(super) fn texture_tiling_now(&self, texture: TextureId) -> GpuResult<TextureTiling> {
        self.require_sparse_textures()?;
        self.sparse_state()
            .table
            .tiling(texture)
            .ok_or(GpuError::InvalidHandle)
    }

    pub(super) fn create_tile_pool_now(&self, desc: &TilePoolDesc) -> GpuResult<TilePoolId> {
        self.require_sparse_textures()?;
        if desc.tile_count == 0 {
            return Err(GpuError::InvalidArgument("empty tile pool"));
        }
        let type_index = self
            .sparse_memory_type
            .ok_or(GpuError::Unsupported(SPARSE_TEXTURES))?;
        let wanted = vk::MemoryRequirements {
            size: desc.bytes(),
            alignment: TILE_BYTES,
            memory_type_bits: 1 << type_index,
        };
        let allocation = self
            .allocator
            .allocate(wanted, MemoryKind::Device, Placement::Optimal)
            .map_err(|error| allocation_error(&error))?;
        let mut sparse = self.sparse_state();
        let id = TilePoolId::new(sparse.next_pool, 0);
        sparse.next_pool += 1;
        sparse.table.insert_pool(id, desc.tile_count);
        sparse.live_pools.insert(id);
        sparse.pools.insert(
            id,
            Pool {
                allocation,
                bytes: desc.bytes(),
            },
        );
        Ok(id)
    }

    pub(super) fn destroy_tile_pool_now(&self, pool: TilePoolId) {
        let mut submission = self.submission();
        // A pending change may be what unmaps the pool's tiles. A failed bind
        // is a lost device, and the memory is returned either way.
        let _ = self.flush_binds(&mut submission);
        let last = submission.timeline.value();
        {
            let mut sparse = self.sparse_state();
            if !sparse.live_pools.remove(&pool) {
                return;
            }
            if sparse.table.destroy_pool(pool) {
                sparse.retire_pools(vec![pool], last);
            }
        }
        let completed = self.completed(&submission);
        self.release_due(submission, completed);
    }

    /// Forget a reserved texture that is being destroyed; `last` is the
    /// host-timeline value of the newest work. A no-op for other textures.
    pub(super) fn forget_reserved_texture(&self, texture: TextureId, last: u64) {
        let mut sparse = self.sparse_state();
        let Some(reserved) = sparse.textures.remove(&texture) else {
            return;
        };
        sparse.reserved_bytes -= reserved.bytes;
        // Nothing may bind to the image once it is gone.
        sparse.pending.retain(|&(owner, _), _| owner != texture);
        sparse
            .pending_metadata
            .retain(|&(image, _)| image != reserved.image);
        let freed = sparse.table.remove_texture(texture);
        sparse.retire_pools(freed, last);
    }

    /// Free the pool memory whose last user has completed.
    pub(super) fn release_sparse_due(&self, completed: u64) {
        let due: Vec<Pool> = {
            let mut sparse = self.sparse_state();
            if sparse.retired.is_empty() {
                return;
            }
            let (due, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut sparse.retired)
                .into_iter()
                .partition(|&(gate, _)| gate <= completed);
            sparse.retired = waiting;
            due.into_iter().map(|(_, pool)| pool).collect()
        };
        for pool in due {
            self.allocator.free(pool.allocation);
        }
    }

    /// Return every pool's memory; the device is idle and going away.
    pub(super) fn drop_sparse(&mut self) {
        let state = std::mem::take(
            self.sparse
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner()),
        );
        for pool in state
            .pools
            .into_values()
            .chain(state.retired.into_iter().map(|(_, pool)| pool))
        {
            self.allocator.free(pool.allocation);
        }
    }

    pub(super) fn update_tile_mappings_now(
        &self,
        mappings: &[TileMapping],
        wait: Option<FenceWait>,
        signal: Option<FenceSignal>,
    ) -> GpuResult<()> {
        self.require_sparse_textures()?;
        if wait.is_none() && signal.is_none() {
            let mut sparse = self.sparse_state();
            let (changes, freed) = sparse.table.apply(mappings)?;
            sparse.record(changes, freed);
            return Ok(());
        }
        let mut submission = self.submission();
        // What was recorded earlier keeps its order, ahead of the wait; the
        // lock is held on so that nothing recorded meanwhile waits with it.
        let mut sparse = self.sparse_state();
        self.flush_locked(&mut submission, &mut sparse)?;
        let fenced = SubmitDesc {
            command_lists: &[],
            wait,
            signal,
        };
        // The fences are checked as a submission's, before anything changes.
        let device = &self.context.device;
        let (wait, signal) = self.fences_read().plan_fences(
            &fenced,
            |semaphore| {
                unsafe { device.get_semaphore_counter_value(semaphore.raw()) }.map_err(vk_error)
            },
            self.max_fence_step,
        )?;
        let (changes, freed) = sparse.table.apply(mappings)?;
        sparse.record(changes, freed);
        if let Some((semaphore, value)) = wait {
            sparse.pending_waits.push((semaphore, value));
        }
        let signal = signal
            .as_ref()
            .map(|(semaphore, value)| (semaphore.raw(), *value));
        let value = self.bind_pending(&mut submission, &mut sparse, signal)?;
        self.fences_write().submitted_fences(&fenced, value);
        drop(sparse);
        let completed = self.completed(&submission);
        self.release_due(submission, completed);
        Ok(())
    }

    /// Issue every recorded change as one bind. The caller holds `submission`.
    pub(super) fn flush_binds(&self, submission: &mut Submission) -> GpuResult<()> {
        let mut sparse = self.sparse_state();
        self.flush_locked(submission, &mut sparse)
    }

    fn flush_locked(&self, submission: &mut Submission, sparse: &mut SparseState) -> GpuResult<()> {
        if sparse.has_pending() {
            self.bind_pending(submission, sparse, None)?;
        }
        Ok(())
    }

    /// One attempt to bind everything recorded, after the waits it carries.
    /// Returns the host-timeline value the bind signals (the last one, when
    /// there is nothing to bind). On failure everything stays recorded.
    fn bind_pending(
        &self,
        submission: &mut Submission,
        sparse: &mut SparseState,
        signal: Option<(vk::Semaphore, u64)>,
    ) -> GpuResult<u64> {
        let rectangles = sparse.pending_rectangles();
        let images = sparse.pending_binds(&rectangles);
        let waits: Vec<(vk::Semaphore, u64)> = sparse
            .pending_waits
            .iter()
            .map(|(semaphore, value)| (semaphore.raw(), *value))
            .collect();
        let needed = !images.is_empty() || !waits.is_empty() || signal.is_some();
        let bound = if !needed {
            Ok(submission.timeline.value())
        } else if sparse.injected_failure() {
            Err(GpuError::OutOfMemory)
        } else {
            self.bind_sparse(submission, &images, &waits, signal)
        };
        match bound {
            Ok(value) => {
                sparse.bound(value, rectangles);
                Ok(value)
            }
            Err(error) => {
                sparse.failed_binds += 1;
                eprintln!(
                    "[sparse] bind failed ({error:?}), {} so far; the changes stay recorded",
                    sparse.failed_binds
                );
                Err(error)
            }
        }
    }

    /// One `vkQueueBindSparse` after all submitted work. Returns the
    /// host-timeline value it signals.
    fn bind_sparse(
        &self,
        submission: &mut Submission,
        images: &BTreeMap<vk::Image, ImageBinds>,
        wait: &[(vk::Semaphore, u64)],
        signal: Option<(vk::Semaphore, u64)>,
    ) -> GpuResult<u64> {
        let level_binds: Vec<vk::SparseImageMemoryBindInfo<'_>> = images
            .iter()
            .filter(|(_, binds)| !binds.levels.is_empty())
            .map(|(&image, binds)| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(image)
                    .binds(&binds.levels)
            })
            .collect();
        let opaque_binds: Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>> = images
            .iter()
            .filter(|(_, binds)| !binds.opaque.is_empty())
            .map(|(&image, binds)| {
                vk::SparseImageOpaqueMemoryBindInfo::default()
                    .image(image)
                    .binds(&binds.opaque)
            })
            .collect();
        let value = submission.timeline.next();
        let last = submission.timeline.value();
        let host = submission.timeline.semaphore();
        let (mut waits, mut wait_values) = (Vec::new(), Vec::new());
        if last > 0 {
            waits.push(host);
            wait_values.push(last);
        }
        for &(semaphore, value) in wait {
            waits.push(semaphore);
            wait_values.push(value);
        }
        let (mut signals, mut signal_values) = (vec![host], vec![value]);
        if let Some((semaphore, value)) = signal {
            signals.push(semaphore);
            signal_values.push(value);
        }
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&waits)
            .signal_semaphores(&signals)
            .image_binds(&level_binds)
            .image_opaque_binds(&opaque_binds)
            .push_next(&mut timeline);
        let bound = {
            let _queue = self
                .queue_lock
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            unsafe {
                self.context.device.queue_bind_sparse(
                    self.context.queue,
                    &[info],
                    vk::Fence::null(),
                )
            }
        };
        bound.map_err(|error| self.map_vk_error("bind_sparse", error))?;
        submission.timeline.commit(value);
        self.bind_value.store(value, Ordering::Release);
        Ok(value)
    }

    pub(super) fn sparse_memory_stats_now(&self) -> GpuResult<SparseMemoryStats> {
        self.require_sparse_textures()?;
        let sparse = self.sparse_state();
        let metadata: u64 = sparse.textures.values().map(|t| t.metadata_bytes).sum();
        Ok(SparseMemoryStats {
            reserved_bytes: sparse.reserved_bytes,
            bound_bytes: sparse.table.mapped_tiles() * TILE_BYTES + metadata,
            failed_binds: sparse.failed_binds,
            binds: sparse.binds,
            pool_bytes: sparse
                .pools
                .values()
                .chain(sparse.retired.iter().map(|(_, pool)| pool))
                .map(|pool| pool.bytes)
                .sum(),
        })
    }
}

/// The memory type of tile pools: the one a sparse colour image allocates
/// from, or `None` where the context enabled no sparse textures.
pub(super) fn memory_type(context: &Context, allocator: &Allocator) -> Option<u32> {
    if !context.features.sparse_textures {
        return None;
    }
    let info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: 256,
            height: 256,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: a valid create info on a device with the features enabled; the
    // image is destroyed before this returns.
    let requirements = unsafe {
        let image = context.device.create_image(&info, None).ok()?;
        let requirements = context.device.get_image_memory_requirements(image);
        context.device.destroy_image(image, None);
        requirements
    };
    (requirements.alignment == TILE_BYTES)
        .then(|| allocator.type_index(requirements.memory_type_bits, MemoryKind::Device))
        .flatten()
}

/// The Vulkan binds for the rectangles of tiles that changed.
fn image_binds(sparse: &SparseState, binds: &[TileBind]) -> BTreeMap<vk::Image, ImageBinds> {
    let mut images: BTreeMap<vk::Image, ImageBinds> = BTreeMap::new();
    for bind in binds {
        let Some(texture) = sparse.textures.get(&bind.texture) else {
            continue;
        };
        let (memory, memory_offset) = bind
            .backing
            .and_then(|(pool, index)| {
                let pool = sparse.pools.get(&pool)?;
                Some((
                    pool.allocation.memory,
                    pool.allocation.offset + u64::from(index) * TILE_BYTES,
                ))
            })
            .unwrap_or((vk::DeviceMemory::null(), 0));
        let entries = images.entry(texture.image).or_default();
        let tiling = texture.tiling;
        if bind.mip >= tiling.first_tail_mip {
            // A tail is one row of tiles, so its binding space is one piece.
            let resource_offset = texture.tail_offset
                + u64::from(bind.layer) * texture.tail_stride
                + u64::from(bind.x) * TILE_BYTES;
            entries.opaque.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(resource_offset)
                    .size(u64::from(bind.width) * TILE_BYTES)
                    .memory(memory)
                    .memory_offset(memory_offset),
            );
        } else {
            let width = (texture.width >> bind.mip).max(1);
            let height = (texture.height >> bind.mip).max(1);
            let (x, y) = (bind.x * tiling.tile_width, bind.y * tiling.tile_height);
            entries.levels.push(
                vk::SparseImageMemoryBind::default()
                    .subresource(
                        vk::ImageSubresource::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(bind.mip)
                            .array_layer(bind.layer),
                    )
                    .offset(vk::Offset3D {
                        x: x as i32,
                        y: y as i32,
                        z: 0,
                    })
                    .extent(vk::Extent3D {
                        width: (bind.width * tiling.tile_width).min(width - x),
                        height: (bind.height * tiling.tile_height).min(height - y),
                        depth: 1,
                    })
                    .memory(memory)
                    .memory_offset(memory_offset),
            );
        }
    }
    images
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;
    use gantry_host_api::command::{Extent3, Offset3};
    use gantry_host_api::resource::{Format, TextureUsage};
    use gantry_host_api::sparse::TileRegion;

    use super::*;

    /// The tail's opaque binds and the clipped extent of an edge tile. Needs
    /// no device: a software one may have no mip tail at all.
    #[test]
    fn binds_address_the_tail_of_each_layer_and_clip_edge_tiles() {
        let mut desc =
            TextureDesc::texture_2d(600, 600, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
        desc.mip_levels = 10;
        desc.array_layers = 2;
        let tiling = TextureTiling {
            tile_width: 128,
            tile_height: 128,
            first_tail_mip: 3,
            tail_tiles: 2,
            tail_count: 2,
        };
        let (texture, pool) = (TextureId::new(0, 0), TilePoolId::new(0, 0));
        let image = vk::Image::from_raw(1);
        let mut state = SparseState::default();
        state.table.insert_texture(texture, &desc, tiling);
        state.table.insert_pool(pool, 8);
        state.textures.insert(
            texture,
            ReservedImage {
                image,
                tiling,
                width: 600,
                height: 600,
                tail_offset: 1 << 30,
                tail_stride: 1 << 20,
                bytes: 0,
                metadata_bytes: 0,
            },
        );
        state.pools.insert(
            pool,
            Pool {
                allocation: Allocation {
                    block: 0,
                    offset: 5 * TILE_BYTES,
                    size: 8 * TILE_BYTES,
                    memory: vk::DeviceMemory::from_raw(2),
                    mapped: None,
                },
                bytes: 8 * TILE_BYTES,
            },
        );
        let one = Extent3::new(1, 1, 1);
        let edge = TileRegion::texture(texture, 0, 1, Offset3::new(4, 4, 0), one);
        let tail = TileRegion::texture(texture, 3, 1, Offset3::new(1, 0, 0), one);
        let (changes, _) = state
            .table
            .apply(&[
                TileMapping::map(edge, pool, 0),
                TileMapping::map(tail, pool, 1),
            ])
            .unwrap();

        let images = image_binds(&state, &plan_binds(changes));
        let binds = &images[&image];
        assert_eq!((binds.levels.len(), binds.opaque.len()), (1, 1));
        let level = binds.levels[0];
        assert_eq!((level.offset.x, level.offset.y), (512, 512));
        assert_eq!((level.extent.width, level.extent.height), (88, 88));
        assert_eq!(level.subresource.array_layer, 1);
        assert_eq!(level.memory_offset, 5 * TILE_BYTES);
        let opaque = binds.opaque[0];
        assert_eq!(opaque.resource_offset, (1 << 30) + (1 << 20) + TILE_BYTES);
        assert_eq!(
            (opaque.size, opaque.memory_offset),
            (TILE_BYTES, 6 * TILE_BYTES)
        );
    }
}
