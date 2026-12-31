//! Reserved 2D textures (RFC 0009): sparse residency images, tile pools and
//! `vkQueueBindSparse`.
//!
//! [`Binder`]'s thread makes the binds, on a queue of its own where the device
//! has one. There are two kinds of mapping:
//!
//! - An unfenced one is in order: every later submission waits for its bind.
//!   It only records what changed, and whatever could tell the difference
//!   issues everything recorded as one job first: a submission with work, a
//!   fenced mapping, `wait_idle` and the destruction of a texture or pool.
//!   The last change of a tile wins, so one bind never names a tile twice.
//! - A fenced one with a signal is not: its job runs beside later submissions,
//!   which wait only when they name the fence. The fence value says when the
//!   mapping is in effect.
//!
//! Either way a job runs after the work submitted before it was made, so no
//! tile loses its memory under that work. A tile is bound with one entry for
//! each rectangle that [`plan_binds`] finds.
//!
//! A job that the driver refuses is tried again, and nothing behind it runs
//! first. A submission that needs it in order returns the error instead.
//!
//! What may be mapped where is [`TileTable`]'s answer, shared with the mock
//! host. This module turns its changes into binds.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, MutexGuard};
use std::time::Instant;

use ash::vk;
use gantry_host_api::command::{FenceSignal, FenceWait, SubmitDesc};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{FenceId, TextureId, TilePoolId};
use gantry_host_api::resource::TextureDesc;
use gantry_host_api::sparse::{
    check_reserved_texture, plan_binds, SparseMemoryStats, SparseTimingStats, TextureTile,
    TextureTiling, TileBind, TileChange, TileMapping, TilePoolDesc, TileTable, TILE_BYTES,
};

use super::binder::{BindJob, Binder, ImageBinds};
use super::device::vk_error;
use super::textures::{image_format_list, texture_state};
use super::{OwnedSemaphore, SparseTexture, Submission, VkHost, VkTexture};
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

/// What has to complete before memory of a pool is free: the work submitted
/// while it was mapped, and the binds made until it was retired.
#[derive(Clone, Copy, Debug)]
struct Gate {
    host: u64,
    bind: u64,
}

/// The reserved textures, tile pools and mappings of a host. Lock order: after
/// `submission`, before the binder's locks and `queue_lock`.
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
    /// Pool memory waiting for what frees it.
    retired: Vec<(Gate, Pool)>,
    /// Destroyed images, each waiting for the bind-timeline value up to which
    /// a bind may name it.
    retired_images: Vec<(u64, VkTexture)>,
    /// Tiles whose mapping changed since the last job, with the newest one.
    pending: HashMap<(TextureId, TextureTile), TileChange>,
    /// Metadata binds of textures created since the last job.
    pending_metadata: Vec<(vk::Image, vk::SparseMemoryBind)>,
    /// Pools whose last mapping a pending change removes.
    pending_freed: Vec<TilePoolId>,
    /// Waits of fenced mappings without a signal.
    pending_waits: Vec<(Arc<OwnedSemaphore>, u64)>,
    /// For each fence that a job signals, that job's bind-timeline value.
    bind_signals: HashMap<FenceId, u64>,
    /// The newest job with the binds that new images need before their first
    /// use.
    metadata_job: u64,
    /// Time fenced mapping calls waited for `submission`, and held it.
    map_lock_micros: u64,
    map_held_micros: u64,
    /// Bind entries a submission lets through on a shared queue.
    budget: Option<u32>,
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

    /// Hand everything recorded to the binder as one ordered job, which runs
    /// after the host-timeline value `last`.
    fn flush(&mut self, binder: &Binder, last: u64) {
        if !self.has_pending() {
            return;
        }
        let rectangles = plan_binds(self.pending.drain().map(|(_, change)| change));
        let mut images = image_binds(self, &rectangles);
        let metadata = !self.pending_metadata.is_empty();
        for (image, bind) in self.pending_metadata.drain(..) {
            images.entry(image).or_default().opaque.push(bind);
        }
        let waits = std::mem::take(&mut self.pending_waits);
        let bind = if images.is_empty() && waits.is_empty() {
            binder.queued()
        } else {
            binder.push(BindJob {
                images,
                entries: rectangles.len() as u64,
                #[cfg(test)]
                rectangles,
                host_wait: last,
                waits,
                signal: None,
                ordered: true,
                held: false,
            })
        };
        if metadata {
            self.metadata_job = bind;
        }
        let freed = std::mem::take(&mut self.pending_freed);
        self.retire_pools(freed, Gate { host: last, bind });
    }

    /// Hand a fenced mapping's changes to the binder, in pieces of at most
    /// `budget` entries that submissions let through one at a time. Returns
    /// the value of the last piece, which signals.
    fn push_fenced(
        &mut self,
        binder: &Binder,
        changes: Vec<TileChange>,
        budget: Option<u32>,
        mut waits: Vec<(Arc<OwnedSemaphore>, u64)>,
        signal: (Arc<OwnedSemaphore>, u64),
        last: u64,
    ) -> u64 {
        let rectangles = plan_binds(changes);
        let piece = budget.map_or(usize::MAX, |entries| entries.max(1) as usize);
        let mut pieces: Vec<&[TileBind]> = rectangles.chunks(piece).collect();
        if pieces.is_empty() {
            // Nothing changes, and the fence is still signalled in turn.
            pieces.push(&[]);
        }
        let count = pieces.len();
        let mut signal = Some(signal);
        let mut value = 0;
        for (index, rectangles) in pieces.into_iter().enumerate() {
            value = binder.push(BindJob {
                images: image_binds(self, rectangles),
                entries: rectangles.len() as u64,
                #[cfg(test)]
                rectangles: rectangles.to_vec(),
                host_wait: last,
                // Each piece runs after the one before it.
                waits: std::mem::take(&mut waits),
                signal: if index + 1 == count {
                    signal.take()
                } else {
                    None
                },
                ordered: false,
                held: budget.is_some(),
            });
        }
        value
    }

    /// Take every mapped tile of `texture` off its memory, in a job that runs
    /// after the host-timeline value `last` and that only later jobs wait for.
    ///
    /// Destroying a texture frees its pool tiles for others at once, and its
    /// image can outlive the call. Without `sparseResidencyAliased`, which the
    /// host does not enable, a range bound to one resource "must not overlap"
    /// what is bound next (VUID-VkSparseImageMemoryBind-memory-01104).
    fn unbind_all(&self, binder: &Binder, texture: TextureId, last: u64) {
        let mapped = self.table.mapped(texture);
        let rectangles = plan_binds(mapped.map(|(tile, _, _)| TileChange {
            texture,
            tile,
            backing: None,
            run: None,
        }));
        if rectangles.is_empty() {
            return;
        }
        binder.push(BindJob {
            images: image_binds(self, &rectangles),
            entries: rectangles.len() as u64,
            #[cfg(test)]
            rectangles,
            host_wait: last,
            waits: Vec::new(),
            signal: None,
            ordered: false,
            held: false,
        });
    }

    fn retire_pools(&mut self, freed: Vec<TilePoolId>, gate: Gate) {
        for id in freed {
            if let Some(pool) = self.pools.remove(&id) {
                self.retired.push((gate, pool));
            }
        }
    }

    /// Number of bound and unbound tiles for a live reserved texture.
    pub(super) fn tile_counts(&self, texture: TextureId) -> Option<(u64, u64)> {
        self.table.texture_tile_counts(texture)
    }
}

impl VkHost {
    #[cfg(test)]
    pub(super) fn retired_reserved_images(&self) -> usize {
        self.sparse_state().retired_images.len()
    }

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

    fn binder(&self) -> GpuResult<&Binder> {
        self.binder
            .as_ref()
            .ok_or(GpuError::Unsupported(SPARSE_TEXTURES))
    }

    /// Spread the binds of fenced mappings out on a device without a queue for
    /// them: each submission lets at most `entries` of them through. `None`,
    /// the default, binds each mapping at once.
    ///
    /// The binds then advance with the submissions, or all at once when
    /// something waits for one of them. A budget changes nothing on a device
    /// that binds on a queue of its own.
    pub fn set_tile_bind_budget(&self, entries: Option<u32>) {
        self.sparse_state().budget = entries;
    }

    /// Whether binds run on a queue of their own, beside the host's work.
    #[must_use]
    pub fn binds_beside_work(&self) -> bool {
        self.binder
            .as_ref()
            .is_some_and(|binder| !Arc::ptr_eq(binder.queue_lock(), &self.queue_lock))
    }

    /// The job that signals `fence`, once the queue has taken it: a wait for
    /// it can then be submitted anywhere.
    pub(super) fn bind_behind_fence(&self, fence: FenceId) -> GpuResult<Option<u64>> {
        let value = self.sparse_state().bind_signals.get(&fence).copied();
        if let (Some(value), Some(binder)) = (value, &self.binder) {
            binder
                .wait_submitted(value, binder.failures())
                .map_err(|error| self.map_vk_error("bind_sparse", error))?;
        }
        Ok(value)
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
        // Binding touches no texel, but a queue of another family is named so
        // that no ownership of the image has to move for it.
        let families = [self.context.family, self.context.bind_family];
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
        let info = if families[0] == families[1] {
            info
        } else {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families)
        };
        let info = if spec.view_formats.is_some() {
            info.push_next(&mut create_list)
        } else {
            info
        };
        let device = &self.context.device;
        let image = unsafe { device.create_image(&info, None) }
            .map_err(|err| self.map_vk_error("create_reserved_texture", err))?;
        self.name_image(image, desc);
        let (reserved, metadata) = match self.reserved_layout(image, desc) {
            Ok(layout) => layout,
            Err(error) => {
                unsafe { self.destroy_named_image(image) };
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
            sparse: Some(SparseTexture {
                metadata: metadata.into_iter().map(|bind| bind.allocation).collect(),
                bind_gate: 0,
                size: reserved.bytes,
            }),
            cached_address: None,
        };
        // The specification caps the address space of all sparse resources.
        let limit = unsafe {
            self.context
                .instance
                .get_physical_device_properties(self.context.pd)
        }
        .limits
        .sparse_address_space_size;
        let empty_range = self.empty_range.as_ref().map_or(0, |range| range.bytes());
        let taken = self
            .sparse_state()
            .reserved_bytes
            .saturating_add(empty_range);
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
                        let err = self.map_allocation_error("create_reserved_texture", &error);
                        for bind in metadata {
                            self.allocator.free(bind.allocation);
                        }
                        return Err(err);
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
            .map_err(|error| self.map_allocation_error("create_tile_pool", &error))?;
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
        let submission = self.submission();
        // A pending change may be what unmaps the pool's tiles. The memory
        // waits for the bind timeline to pass it.
        self.push_binds(&submission);
        let gate = Gate {
            host: submission.timeline.value(),
            bind: self.binder.as_ref().map_or(0, |binder| binder.queued()),
        };
        {
            let mut sparse = self.sparse_state();
            if !sparse.live_pools.remove(&pool) {
                return;
            }
            if sparse.table.destroy_pool(pool) {
                sparse.retire_pools(vec![pool], gate);
            }
        }
        let completed = self.completed(&submission);
        self.release_due(submission, completed);
    }

    /// Forget a reserved texture that is being destroyed; `last` is the
    /// host-timeline value of the newest work. Returns `Some(bind)` with the
    /// bind-timeline value up to which a bind may still name the image, or
    /// `None` for non-reserved textures.
    pub(super) fn forget_reserved_texture(&self, texture: TextureId, last: u64) -> Option<u64> {
        let mut sparse = self.sparse_state();
        if let Some(binder) = &self.binder {
            sparse.unbind_all(binder, texture, last);
        }
        let reserved = sparse.textures.remove(&texture)?;
        sparse.reserved_bytes -= reserved.bytes;
        // Nothing may bind to the image once it is gone.
        sparse.pending.retain(|&(owner, _), _| owner != texture);
        sparse
            .pending_metadata
            .retain(|&(image, _)| image != reserved.image);
        let freed = sparse.table.remove_texture(texture);
        let bind = self.binder.as_ref().map_or(0, |binder| binder.queued());
        sparse.retire_pools(freed, Gate { host: last, bind });
        Some(bind)
    }

    /// Partition host-timeline-due `textures` against the bind timeline and
    /// collect any previously parked reserved images and tile pools that are
    /// now due. Any reserved texture whose `bind_gate` has not completed yet is
    /// parked in `sparse.retired_images` before returning so a subsequent
    /// `wait_idle` always observes it. Also returns whether any reserved image
    /// or tile pool remains pending on the bind timeline.
    pub(super) fn collect_sparse_due(
        &self,
        completed: u64,
        textures: Vec<VkTexture>,
    ) -> (Vec<VkTexture>, Vec<Allocation>, bool) {
        let Some(binder) = &self.binder else {
            return (textures, Vec::new(), false);
        };
        let (reserved, mut ready_images): (Vec<_>, Vec<_>) =
            textures.into_iter().partition(|tex| tex.sparse.is_some());
        let needs_poll = !reserved.is_empty() || {
            let sparse = self.sparse_state();
            !(sparse.retired.is_empty()
                && sparse.retired_images.is_empty()
                && sparse.bind_signals.is_empty())
        };
        if !needs_poll {
            return (ready_images, Vec::new(), false);
        }
        let bound = self.poll_bind_completed(binder);
        let mut sparse = self.sparse_state();
        for tex in reserved {
            let bind = tex.sparse.as_ref().map_or(0, |s| s.bind_gate);
            if bind > bound {
                sparse.retired_images.push((bind, tex));
            } else {
                ready_images.push(tex);
            }
        }
        sparse.bind_signals.retain(|_, &mut value| value > bound);
        let (due_images, waiting_images): (Vec<_>, Vec<_>) =
            std::mem::take(&mut sparse.retired_images)
                .into_iter()
                .partition(|&(bind, _)| bind <= bound);
        sparse.retired_images = waiting_images;
        ready_images.extend(due_images.into_iter().map(|(_, image)| image));
        let (due_pools, waiting_pools): (Vec<_>, Vec<_>) = std::mem::take(&mut sparse.retired)
            .into_iter()
            .partition(|(gate, _)| gate.host <= completed && gate.bind <= bound);
        sparse.retired = waiting_pools;
        let still_pending = !sparse.retired_images.is_empty() || !sparse.retired.is_empty();
        let ready_pools = due_pools
            .into_iter()
            .map(|(_, pool)| pool.allocation)
            .collect();
        (ready_images, ready_pools, still_pending)
    }

    /// Release the images and pool memory whose last user has completed.
    pub(super) fn release_sparse_due(&self, completed: u64) {
        let (images, pools, _) = self.collect_sparse_due(completed, Vec::new());
        // The images first, which may still be bound to the pools' memory.
        for image in images {
            self.release_texture(image);
        }
        for allocation in pools {
            self.allocator.free(allocation);
        }
    }

    /// Return every retired image and every pool's memory; the device is idle
    /// and going away.
    pub(super) fn drop_sparse(&mut self) {
        let state = std::mem::take(
            self.sparse
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner()),
        );
        for (_, image) in state.retired_images {
            self.release_texture(image);
        }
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
        let binder = self.binder()?;
        let asked = Instant::now();
        let mut submission = self.submission();
        let lock_wait = asked.elapsed();
        let mut locked = Instant::now();
        if signal.is_some() && !submission.pending_transitions.is_empty() {
            // The bind runs beside later work, so the transitions that new
            // images still wait for go ahead of it.
            drop(submission);
            submission = self.submission_after_binds(None, None)?.0;
            // What was waited for is not time the lock was held.
            locked = Instant::now();
            self.flush_transitions(&mut submission)?;
        }
        let last = submission.timeline.value();
        // What was recorded earlier keeps its order, ahead of the wait; the
        // lock is held on so that nothing recorded meanwhile waits with it.
        let mut sparse = self.sparse_state();
        sparse.map_lock_micros += u64::try_from(lock_wait.as_micros()).unwrap_or(u64::MAX);
        sparse.flush(binder, last);
        let fenced = SubmitDesc {
            command_lists: &[],
            wait,
            signal,
        };
        // The fences are checked as a submission's, before anything changes.
        let device = &self.context.device;
        let device_lost = std::cell::Cell::new(false);
        let (wait, signalled) = match self.fences_read().plan_fences(
            &fenced,
            |semaphore| {
                unsafe { device.get_semaphore_counter_value(semaphore.raw()) }.map_err(|e| {
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        device_lost.set(true);
                    }
                    vk_error(e)
                })
            },
            self.max_fence_step,
        ) {
            Ok(planned) => planned,
            Err(err) => {
                drop(sparse);
                drop(submission);
                if device_lost.get() {
                    self.report_device_lost("update_tile_mappings");
                }
                return Err(err);
            }
        };
        let (changes, freed) = sparse.table.apply(mappings)?;
        let waits: Vec<_> = wait.into_iter().collect();
        match signal.zip(signalled) {
            Some((signal, semaphore)) => {
                let shared = !self.binds_beside_work();
                let budget = sparse.budget.filter(|_| shared);
                let bind = sparse.push_fenced(binder, changes, budget, waits, semaphore, last);
                sparse.bind_signals.insert(signal.fence, bind);
                sparse.retire_pools(freed, Gate { host: last, bind });
            }
            None => {
                sparse.record(changes, freed);
                sparse.pending_waits.extend(waits);
                sparse.flush(binder, last);
            }
        }
        self.fences_write().submitted_fences(&fenced, last);
        sparse.map_held_micros += u64::try_from(locked.elapsed().as_micros()).unwrap_or(u64::MAX);
        Ok(())
    }

    /// Hand every recorded change to the bind thread. The caller holds
    /// `submission`.
    pub(super) fn push_binds(&self, submission: &Submission) {
        if let Some(binder) = &self.binder {
            self.sparse_state()
                .flush(binder, submission.timeline.value());
        }
    }

    /// `submission`, taken once the bind queue has every job that a submission
    /// made now has to follow: the recorded changes that submissions wait for,
    /// and the jobs that signal `wait` and `signal`. No submission then waits
    /// for a value that nothing will signal.
    ///
    /// The wait for the bind thread is made without the lock, so that no other
    /// submission or present stands behind a driver that is slow to take a
    /// bind. One that another thread makes meanwhile goes first, which no
    /// order forbids: the two calls overlap. Also returns the job that signals
    /// `signal`, which the submission's own signal has to wait for.
    pub(super) fn submission_after_binds(
        &self,
        wait: Option<FenceId>,
        signal: Option<FenceId>,
    ) -> GpuResult<(MutexGuard<'_, Submission>, Option<u64>)> {
        let Some(binder) = &self.binder else {
            return Ok((self.submission(), None));
        };
        // One attempt at whatever failed before this call, not more.
        let failures = binder.failures();
        let mut held_since = None;
        // Taken on the first round: what is mapped while this call waits is
        // concurrent with it, and a thread that keeps mapping would hold the
        // call back for ever if each round asked for that too.
        let mut target = None;
        loop {
            let submission = self.submission();
            let (wait_job, signal_job, metadata_job) = {
                let mut sparse = self.sparse_state();
                sparse.flush(binder, submission.timeline.value());
                let job = |fence: Option<FenceId>| {
                    fence.and_then(|fence| sparse.bind_signals.get(&fence).copied())
                };
                (job(wait), job(signal), sparse.metadata_job)
            };
            let target =
                *target.get_or_insert_with(|| binder.ordered_queued().max(wait_job.unwrap_or(0)));
            // Two are asked for anew: the job the submission's own signal
            // waits for on the queue, and the one that readies a new image,
            // whose first transition may go with this submission.
            let needed = target.max(signal_job.unwrap_or(0)).max(metadata_job);
            if binder.submitted() >= needed {
                if let Some(since) = held_since {
                    binder.held_back(Instant::elapsed(&since));
                }
                return Ok((submission, signal_job));
            }
            drop(submission);
            held_since.get_or_insert_with(Instant::now);
            binder
                .wait_submitted(needed, failures)
                .map_err(|error| self.map_vk_error("bind_sparse", error))?;
        }
    }

    pub(super) fn sparse_timing_stats_now(&self) -> GpuResult<SparseTimingStats> {
        self.require_sparse_textures()?;
        let times = self
            .binder
            .as_ref()
            .map(|binder| binder.times())
            .unwrap_or_default();
        let mut stats = SparseTimingStats::default();
        stats.bind_calls = times.calls;
        stats.bind_call_micros = times.call_micros;
        stats.bind_call_micros_max = times.call_micros_max;
        stats.bind_queue_lock_micros = times.queue_lock_micros;
        let sparse = self.sparse_state();
        stats.map_lock_micros = sparse.map_lock_micros;
        stats.map_held_micros = sparse.map_held_micros;
        stats.held = times.held;
        stats.held_micros = times.held_micros;
        stats.held_micros_max = times.held_micros_max;
        Ok(stats)
    }

    pub(super) fn sparse_memory_stats_now(&self) -> GpuResult<SparseMemoryStats> {
        self.require_sparse_textures()?;
        let sparse = self.sparse_state();
        let metadata: u64 = sparse.textures.values().map(|t| t.metadata_bytes).sum();
        let (binds, failed_binds) = self
            .binder
            .as_ref()
            .map_or((0, 0), |binder| binder.counts());
        Ok(SparseMemoryStats {
            reserved_bytes: sparse.reserved_bytes,
            bound_bytes: sparse.table.mapped_tiles() * TILE_BYTES,
            host_bytes: metadata,
            failed_binds,
            binds,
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
