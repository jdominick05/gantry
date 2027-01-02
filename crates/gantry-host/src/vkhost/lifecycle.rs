//! Resource creation, mapping, initial layout transition flushing, and
//! deferred release/retirement for [`VkHost`].

use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};

use ash::vk;
use gantry_host_api::device::A8Path;
use gantry_host_api::handle::{BufferId, TextureId, TextureViewId};
use gantry_host_api::resource::{
    BufferDesc, ComponentMapping, Format, MappedRange, MemoryClass, TextureDesc, TextureDimension,
    TextureViewDesc,
};
use gantry_host_api::{GpuError, GpuResult};

#[cfg(test)]
use super::commands::Commands;
use super::commands::{List, ListState, Retired};
use super::device::{buffer_usage, check_buffer_desc, check_placement, memory_kind};
use super::pipelines::{drain_pipeline_layouts, StaticSamplers, VkPipeline};
use super::placed::{self, VkBuffer};
use super::pool_cache::{PoolDevice, PoolKey, CMD_BARRIER_BYTES};
use super::rect_list::drain_rect_list_gs_cache;
use super::roots::{RetiredRoot, SetSlot};
use super::staging_pool::StagingDevice;
use super::swapchain::check_swapchain_view;
#[cfg(test)]
use super::textures::TextureTable;
use super::textures::{
    a8_path, check_format_usage_via_partner, check_image_limits,
    check_texture_desc_with_portability, check_view, full_aspect, image_flags, image_format_list,
    image_query_error, image_usage, image_view_formats, mapped_view_usage, rgb9e5_partner_plan,
    rgb9e5_view_partner_refusal, rgb9e5_view_partner_supported, srgb_partner, texture_state,
    view_usage_for, view_vk_format, vk_component_mapping, vk_format,
};
use super::{
    lock_list, write_set, ImageSpec, OwnedSemaphore, PendingTransition, SignaturePayload,
    Submission, VkHost, VkList, VkTexture, VkView, TRANSITION_PENDING,
};
use crate::barriers::{Barriers, ImageWindow, ResourceState as VkState};
use crate::resources::{Allocator, Buffer, MemoryKind, Placement};
use crate::sync::barrier as memory_barrier;

/// Every retired list, fence and texture whose submission is at or below
/// `completed`, a host-timeline value the caller observed. The caller holds
/// the submission lock, so neither queue can grow while this runs.
#[cfg(test)]
pub(super) fn collect_due<P: Copy, S: Clone, I, V>(
    commands: &mut Commands<P, S>,
    textures: &mut TextureTable<I, V>,
    completed: u64,
) -> (Vec<Retired<P, S>>, Vec<I>) {
    (commands.due(completed), textures.due(completed))
}

/// Make every write recorded so far available, and visible to the host and to
/// later submissions. Runs once at the tail of each non-empty submission via
/// the pre-recorded `visible_ring` (or `record_visible_fallback` if all ring
/// slots are in flight), and at the end of `record_transitions`.
pub(super) fn record_visible(device: &ash::Device, cmd: vk::CommandBuffer) {
    let barriers = [memory_barrier(
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_WRITE,
        vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::MEMORY_READ
            | vk::AccessFlags2::MEMORY_WRITE
            | vk::AccessFlags2::HOST_READ,
    )];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barriers),
        )
    };
}

/// Number of pre-recorded non-simultaneous primary command buffers in the
/// submission-tail visibility ring. Sized comfortably above typical per-frame
/// submission counts so consecutive submissions do not reuse a pending slot or
/// trigger a `SIMULTANEOUS_USE` slowpath in `vkQueueSubmit2`.
pub(super) const VISIBLE_CMD_RING_LEN: usize = 64;

/// Completion-tracking state for a bounded ring of non-simultaneous
/// submission-tail command buffers. Separated from Vulkan handles so slot
/// selection, wraparound, refresh, exhaustion, and failed-submit handling are
/// unit-testable without a device.
#[derive(Debug)]
pub(super) struct VisibleRingState<const N: usize = VISIBLE_CMD_RING_LEN> {
    last_submit_value: [u64; N],
    cursor: usize,
}

impl<const N: usize> VisibleRingState<N> {
    pub(super) const fn new() -> Self {
        Self {
            last_submit_value: [0; N],
            cursor: 0,
        }
    }

    /// Find the next slot starting at `cursor` whose previous submission has
    /// completed (`last_submit_value <= completed`). Returns `None` if every
    /// slot is still in flight at `completed`. Does not advance `cursor` or
    /// mutate `last_submit_value`; call [`Self::mark_submitted`] only after
    /// `vkQueueSubmit2` succeeds.
    pub(super) fn acquire(&self, completed: u64) -> Option<usize> {
        for offset in 0..N {
            let slot = (self.cursor + offset) % N;
            if self.last_submit_value[slot] <= completed {
                return Some(slot);
            }
        }
        None
    }

    /// Select a free slot at `completed_hint`, calling `refresh` at most once
    /// if no slot appears free at the cached hint. Returns `None` only when
    /// every slot is still in flight after the refresh.
    pub(super) fn acquire_with_refresh(
        &self,
        completed_hint: u64,
        refresh: impl FnOnce() -> u64,
    ) -> Option<usize> {
        if let Some(slot) = self.acquire(completed_hint) {
            return Some(slot);
        }
        let fresh = refresh();
        if fresh > completed_hint {
            self.acquire(fresh)
        } else {
            None
        }
    }

    /// Record that `slot` was submitted at host-timeline `value` and advance
    /// the search cursor to the slot immediately after it.
    pub(super) fn mark_submitted(&mut self, slot: usize, value: u64) {
        debug_assert!(slot < N);
        self.last_submit_value[slot] = value;
        self.cursor = (slot + 1) % N;
    }

    #[cfg(test)]
    pub(super) fn slot_value(&self, slot: usize) -> u64 {
        self.last_submit_value[slot]
    }

    #[cfg(test)]
    pub(super) fn cursor(&self) -> usize {
        self.cursor
    }
}

/// Bounded ring of pre-recorded `vk::CommandBufferUsageFlags::empty()` primary
/// command buffers executing [`record_visible`]. Protected by `Submission`
/// (which `submit_now` already holds across `vkQueueSubmit2`), adding zero new
/// locks.
pub(super) struct VisibleCmdRing {
    cmds: [vk::CommandBuffer; VISIBLE_CMD_RING_LEN],
    state: VisibleRingState<VISIBLE_CMD_RING_LEN>,
}

impl VisibleCmdRing {
    pub(super) fn new(cmds: [vk::CommandBuffer; VISIBLE_CMD_RING_LEN]) -> Self {
        Self {
            cmds,
            state: VisibleRingState::new(),
        }
    }

    /// Select a free ring slot at `completed_hint`, refreshing via `refresh`
    /// at most once if no slot appears free at the cached hint.
    pub(super) fn select_with_refresh(
        &self,
        completed_hint: u64,
        refresh: impl FnOnce() -> u64,
    ) -> Option<(usize, vk::CommandBuffer)> {
        let slot = self.state.acquire_with_refresh(completed_hint, refresh)?;
        Some((slot, self.cmds[slot]))
    }

    /// Commit `slot` as submitted at host-timeline `value`.
    pub(super) fn mark_submitted(&mut self, slot: usize, value: u64) {
        self.state.mark_submitted(slot, value);
    }
}

/// Pre-record a bounded ring of immutable non-simultaneous primary command
/// buffers that each execute [`record_visible`] once, appended at the tail of
/// each non-empty submission instead of at the end of every command list.
///
/// Recording with `CommandBufferUsageFlags::empty()` avoids driver slowpaths
/// triggered by `SIMULTANEOUS_USE` in `vkQueueSubmit2`; per-slot timeline
/// tracking in [`VisibleCmdRing`] ensures a buffer is never resubmitted while
/// still pending execution.
pub(super) fn create_visible_ring(
    device: &ash::Device,
    family: u32,
) -> Result<(vk::CommandPool, VisibleCmdRing), vk::Result> {
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    let pool = unsafe { device.create_command_pool(&pool_info, None) }?;
    let record = || -> Result<[vk::CommandBuffer; VISIBLE_CMD_RING_LEN], vk::Result> {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(VISIBLE_CMD_RING_LEN as u32);
        let buffers = unsafe { device.allocate_command_buffers(&alloc) }?;
        let begin =
            vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::empty());
        for &cmd in &buffers {
            unsafe {
                device.begin_command_buffer(cmd, &begin)?;
                record_visible(device, cmd);
                device.end_command_buffer(cmd)?;
            }
        }
        Ok(buffers
            .try_into()
            .expect("allocated VISIBLE_CMD_RING_LEN command buffers"))
    };
    match record() {
        Ok(cmds) => Ok((pool, VisibleCmdRing::new(cmds))),
        Err(err) => {
            unsafe { device.destroy_command_pool(pool, None) };
            Err(err)
        }
    }
}

/// Start a one-time-submit recording in a command buffer in the initial
/// state, returning the raw Vulkan result so callers can map `ERROR_DEVICE_LOST`
/// after releasing per-list locks.
pub(super) fn begin_recording_raw(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
) -> Result<(), vk::Result> {
    let info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { device.begin_command_buffer(cmd, &info) }
}

impl PoolDevice for ash::Device {
    type Pool = vk::CommandPool;
    type Buffer = vk::CommandBuffer;
    type Error = (&'static str, vk::Result);

    fn create_pool(&self, family: u32) -> Result<Self::Pool, Self::Error> {
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        unsafe { self.create_command_pool(&info, None) }.map_err(|err| ("create_command_pool", err))
    }

    fn allocate(&self, pool: Self::Pool) -> Result<Self::Buffer, Self::Error> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        unsafe { self.allocate_command_buffers(&info) }
            .map(|buffers| buffers[0])
            .map_err(|err| ("allocate_command_buffers", err))
    }

    fn reset(&self, pool: Self::Pool, release: bool) -> Result<(), Self::Error> {
        let flags = if release {
            vk::CommandPoolResetFlags::RELEASE_RESOURCES
        } else {
            vk::CommandPoolResetFlags::empty()
        };
        unsafe { self.reset_command_pool(pool, flags) }.map_err(|err| ("reset_command_pool", err))
    }

    fn destroy_pool(&self, pool: Self::Pool) {
        unsafe { self.destroy_command_pool(pool, None) };
    }
}

impl StagingDevice for Allocator {
    type Buffer = Buffer;
    type Error = anyhow::Error;

    fn create_staging(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> anyhow::Result<Self::Buffer> {
        self.create_staging_buffer(size, usage, MemoryKind::Device)
    }

    fn buffer_size(&self, buffer: &Self::Buffer) -> u64 {
        buffer.size
    }

    fn destroy_staging(&self, buffer: Self::Buffer) {
        self.destroy_buffer(buffer);
    }
}

impl VkHost {
    /// A shared pool for `key`, the caller's until [`Self::close_vk_list`],
    /// and a primary buffer of it (reused or newly allocated), the caller's
    /// until [`Self::finish_vk_list`].
    pub(super) fn acquire_vk_list(&self, key: PoolKey) -> GpuResult<VkList> {
        // Prefer a ready spare under the cached completion value before
        // querying the driver timeline semaphore.
        let cached = self.last_completed.load(Ordering::Acquire);
        let queried = std::cell::Cell::new(None);
        let lease = self
            .command_pools
            .acquire_with(&*self.context.device, key, cached, || {
                let fresh = self.completed_now();
                queried.set(Some(fresh));
                fresh
            })
            .map_err(|(operation, err)| {
                let error = self.map_vk_error(operation, err);
                // The pool that could not allocate is handed out no more. The
                // host takes its own under `submission`, where nothing is
                // destroyed, so that one goes with the next submit.
                if !matches!(key, PoolKey::Internal { .. }) {
                    let completed = queried.get().unwrap_or_else(|| self.completed_now());
                    self.reclaim_due_command_pools(completed);
                }
                error
            })?;
        Ok(VkList {
            id: lease.id,
            pool: lease.pool,
            cmd: lease.buffer,
        })
    }

    /// `list` records no more, so its pool can be the next list's. `recorded`
    /// estimates the bytes it recorded.
    pub(super) fn close_vk_list(&self, list: VkList, recorded: u64) {
        self.command_pools.give_back(list.id, recorded);
    }

    /// Nobody records or submits `list`'s buffer again; it goes back to its
    /// pool for reset and reuse once the GPU has reached `value`, 0 for one
    /// never submitted.
    pub(super) fn finish_vk_list(&self, list: VkList, value: u64) {
        self.command_pools.finish(list.id, list.cmd, value);
    }

    /// Let go of the buffer of a list that is reset or destroyed. A submitted
    /// list is closed and has none.
    pub(super) fn drop_vk_list(&self, list: &mut List<VkList>) {
        let vk_list = std::mem::take(&mut list.payload);
        match list.state {
            ListState::Closed => return,
            ListState::Recording => self.close_vk_list(vk_list, list.recorded_bytes),
            ListState::Ready => {}
        }
        self.finish_vk_list(vk_list, 0);
    }

    /// Acquire a recycled `DEVICE_LOCAL` transient staging/scratch buffer of at
    /// least `min_bytes`.
    pub(super) fn acquire_staging(&self, min_bytes: u64) -> anyhow::Result<Buffer> {
        let cached = self.last_completed.load(Ordering::Acquire);
        self.staging_pool
            .acquire_with(&self.allocator, min_bytes, cached, || self.completed_now())
    }

    /// The host-timeline value the GPU has finished. A caller's fence wait
    /// does not move the cached value, so the device is asked while something
    /// is outstanding.
    fn completed_now(&self) -> u64 {
        let completed = self.last_completed.load(Ordering::Acquire);
        if completed < self.last_submitted.load(Ordering::Acquire) {
            return self.poll_timeline_completed();
        }
        completed
    }

    /// [`Self::reclaim_due_command_pools`] where no submission has just said
    /// what is finished. Nothing is asked while no retired pool waits or
    /// when no submitted value can satisfy any waiting pool yet.
    pub(super) fn reclaim_waiting_command_pools(&self) {
        if !self.command_pools.has_retired() {
            return;
        }
        let min_value = self.command_pools.min_waiting_value();
        if self.last_submitted.load(Ordering::Acquire) < min_value {
            return;
        }
        self.reclaim_due_command_pools(self.completed_now());
    }

    /// Destroy the pools that are handed out no more and whose last buffer has
    /// completed by `completed`, and hand the drained ones out again.
    pub(super) fn reclaim_due_command_pools(&self, completed: u64) {
        self.command_pools.reclaim(&*self.context.device, completed);
    }

    /// Called on device loss: no pool is handed out again.
    pub(super) fn drain_command_pools(&self) {
        let completed = self.last_completed.load(Ordering::Acquire);
        self.command_pools.lose(&*self.context.device, completed);
    }

    pub(super) fn release(&self, item: Retired<VkList, Arc<OwnedSemaphore>>) {
        match item {
            // Its buffer goes with its pool, and the pools go as one set.
            Retired::List(_) => {}
            // Dropping the `Arc` destroys the semaphore once both the GPU
            // retirement gate and any in-flight `fence_value`/`wait_fence`
            // caller have released their handle.
            Retired::Fence(semaphore) => drop(semaphore),
        }
    }

    pub(super) fn prepare_image_spec(
        &self,
        desc: &TextureDesc,
        extra_flags: vk::ImageCreateFlags,
    ) -> GpuResult<ImageSpec> {
        let format = check_texture_desc_with_portability(
            desc,
            &self.features,
            &self.context.features.portability_subset,
        )?;
        let (instance, pd) = (&self.context.instance, self.context.pd);
        // RFC 0011 section 6.3: the format's own features answer for each
        // requested usage first, so a refusal names the format and the usage.
        // An sRGB/linear pair also lets the partner carry a usage a view
        // exercises (storage, typically, is linear only): the image is then
        // created extended-usage, with both formats listed.
        let offered = self.format_features(format);
        let reinterpret = self
            .context
            .features
            .portability_subset
            .allows_image_view_format_reinterpretation();
        let partner = if reinterpret {
            srgb_partner(desc.format)
                .and_then(vk_format)
                .map(|partner| self.format_features(partner))
        } else {
            None
        };
        let srgb_extended =
            check_format_usage_via_partner(desc.format, desc.usage, offered, partner)?;
        let r64_atomic = desc.format == Format::R32G32Uint
            && desc.usage.unordered_access
            && self.r64_storage_atomic_supported()
            && reinterpret;
        let rgb9e5_features =
            if reinterpret && desc.sample_count == 1 && desc.format == Format::R32Uint {
                self.format_features(vk::Format::E5B9G9R9_UFLOAT_PACK32)
            } else {
                vk::FormatFeatureFlags::empty()
            };
        let (allow_partner, rgb9e5_extended) =
            rgb9e5_partner_plan(desc, reinterpret, rgb9e5_features);
        let extended = srgb_extended || rgb9e5_extended;
        let (usage, mut flags) = (
            image_usage(desc.usage),
            image_flags(desc, extended) | extra_flags,
        );
        if !reinterpret || !allow_partner {
            flags &= !(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
        }
        if r64_atomic {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        let ty = match desc.dimension {
            TextureDimension::D1 => vk::ImageType::TYPE_1D,
            TextureDimension::D2 => vk::ImageType::TYPE_2D,
            TextureDimension::D3 => vk::ImageType::TYPE_3D,
        };
        let tiling = vk::ImageTiling::OPTIMAL;
        let view_formats = if r64_atomic {
            Some([vk::Format::R32G32_UINT, vk::Format::R64_UINT])
        } else if reinterpret && allow_partner {
            image_view_formats(desc)
        } else {
            None
        };
        // The query carries the creation's flags and format list, so the
        // limits are those of the image about to be made.
        let mut query_list = image_format_list(view_formats.as_ref());
        let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(ty)
            .tiling(tiling)
            .usage(usage)
            .flags(flags);
        if view_formats.is_some() {
            query = query.push_next(&mut query_list);
        }
        let mut properties = vk::ImageFormatProperties2::default();
        unsafe {
            instance.get_physical_device_image_format_properties2(pd, &query, &mut properties)
        }
        .map_err(|result| {
            self.note_gpu_error(
                "image_format_properties",
                image_query_error(result, srgb_extended, desc, offered),
            )
        })?;
        let limits = properties.image_format_properties;
        check_image_limits(desc, &limits)?;
        Ok(ImageSpec {
            format,
            ty,
            usage,
            flags,
            view_formats,
        })
    }

    pub(super) fn release_buffer(&self, buffer: VkBuffer) {
        if buffer.placed_heap.is_some() {
            if let Some((req_size, is_upload)) = buffer.placed_req_size {
                self.allocator
                    .ledger()
                    .record_buffer_destroyed(req_size, is_upload);
            }
            self.allocator.retired().note(
                buffer.inner.address,
                buffer.inner.size,
                crate::retired::RetiredKind::Placed,
            );
            unsafe {
                self.context
                    .device
                    .destroy_buffer(buffer.inner.buffer, None)
            };
            self.allocator
                .buffer_addresses()
                .unregister(buffer.inner.address, buffer.inner.size);
            // `buffer.placed_heap` drops here, freeing the heap memory once
            // every bound resource and the HeapId itself are gone.
        } else {
            self.allocator.destroy_buffer(buffer.inner);
        }
    }

    pub(super) fn release_texture(&self, texture: VkTexture) {
        if let Some(req_size) = texture.req_size {
            self.allocator.ledger().record_image_destroyed(req_size);
        }
        // A swapchain image is its swapchain's to destroy.
        if let Some(allocation) = texture.allocation {
            unsafe { self.destroy_named_image(texture.image) };
            self.allocator.free(allocation);
        } else if let Some(sparse) = texture.sparse {
            unsafe { self.destroy_named_image(texture.image) };
            for allocation in sparse.metadata {
                self.allocator.free(allocation);
            }
        } else if texture.placed_heap.is_some() {
            unsafe { self.destroy_named_image(texture.image) };
        }
    }

    /// Release every retired list, fence and texture whose submission is at
    /// or below `completed`. Both queues are collected before the submission
    /// lock is dropped: every submission and every retirement takes it, so
    /// nothing submitted after the caller observed `completed` joins a queue
    /// in between. The objects are released outside the locks.
    pub(super) fn release_due(&self, mut submission: MutexGuard<'_, Submission>, completed: u64) {
        // Clear the non-pool retired hint before draining under `submission`
        // (SeqCst) so any concurrent `retire_slots` that inserts into
        // `texture_set` and calls `note_other_retired` either is observed by
        // `texture_set.due` below or leaves its lower bound visible afterward.
        self.other_retired_min.store(u64::MAX, Ordering::SeqCst);
        // Check under shared read locks first so common submits with empty retired
        // queues never take exclusive write locks on `roots`/`heaps`/`queries`/`textures`.
        let (roots, roots_pending) = if self.roots_read().has_retired() {
            let mut guard = self.roots_write();
            let due = guard.due(completed);
            let pending = guard.has_retired();
            (due, pending)
        } else {
            (Vec::new(), false)
        };
        let (heaps, heaps_pending) = if self.heaps_read().has_retired() {
            let mut guard = self.heaps_write();
            let due = guard.due(completed);
            let pending = guard.has_retired();
            (due, pending)
        } else {
            (Vec::new(), false)
        };
        let (query_pools, queries_pending) = if self.queries_read().has_retired() {
            let mut guard = self.queries_write();
            let due = guard.due(completed);
            let pending = guard.has_retired();
            (due, pending)
        } else {
            (Vec::new(), false)
        };
        let due = submission.commands.due(completed);
        let commands_pending = submission.commands.has_retired();
        let (textures, textures_pending) = if self.textures_read().has_retired() {
            let mut guard = self.textures_write();
            let due = guard.due(completed);
            let pending = guard.has_retired();
            (due, pending)
        } else {
            (Vec::new(), false)
        };
        let (views, keep_views) = std::mem::take(&mut submission.views_retired)
            .into_iter()
            .partition(|(value, _)| *value <= completed);
        submission.views_retired = keep_views;
        let views_pending = !submission.views_retired.is_empty();
        // (#168, RFC 0013 VH2) Free due fixed-set slots and scrub every heap
        // record naming them WHILE still holding `submission`, strictly before
        // any later submission can read those records and strictly before due
        // `VkImageView`s and `VkImage`s are destroyed below.
        let (due_samplers, set_pending) = if let Some(set) = &self.texture_set {
            let mut set = write_set(set);
            if set.has_retired() {
                let samplers = set.collect_due_and_scrub(&self.context.device, completed);
                (samplers, set.has_retired())
            } else {
                (Vec::new(), false)
            }
        } else {
            (Vec::new(), false)
        };
        // Park any due reserved texture whose unbind has not completed yet on
        // the bind timeline, and collect reserved images/tile pools whose binds
        // have finished, while still holding `submission` (Lock Level 3 -> 3a).
        let (ready_textures, ready_pools, sparse_pending) =
            self.collect_sparse_due(completed, textures);
        let still_pending = roots_pending
            || heaps_pending
            || queries_pending
            || commands_pending
            || textures_pending
            || views_pending
            || set_pending
            || sparse_pending;
        if still_pending {
            self.note_other_retired(completed.saturating_add(1));
        }
        drop(submission);
        if !due_samplers.is_empty() {
            let count = due_samplers.len() as u64;
            for &sampler in &due_samplers {
                unsafe { self.context.device.destroy_sampler(sampler, None) };
            }
            self.allocator.ledger().record_samplers_destroyed(count);
            if let Some(set) = &self.texture_set {
                write_set(set).finish_destroyed_samplers(due_samplers);
            }
        }
        for item in due {
            self.release(item);
        }
        // Views go AFTER slot scrubbing and BEFORE the images they view.
        let mut destroyed_views = 0u64;
        for (_, view) in views {
            for owned in view.views() {
                unsafe { self.context.device.destroy_image_view(owned, None) };
                destroyed_views += 1;
            }
        }
        if destroyed_views > 0 {
            self.allocator
                .ledger()
                .record_image_views_destroyed(destroyed_views);
        }
        for texture in ready_textures {
            self.release_texture(texture);
        }
        // Tile pool memory, after the images that were bound to it.
        for allocation in ready_pools {
            self.allocator.free(allocation);
        }
        for item in roots {
            self.release_root(item);
        }
        // (#177) The memory of heaps destroyed while a submission could read
        // them.
        for buffer in heaps {
            self.allocator.destroy_buffer(buffer);
        }
        for pool in query_pools {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
        self.reclaim_due_command_pools(completed);
        self.staging_pool.reclaim(&self.allocator, completed);
    }

    pub(super) fn release_root(&self, item: RetiredRoot<SignaturePayload, VkPipeline>) {
        let device = &self.context.device;
        match item {
            RetiredRoot::Pipeline(pipeline) => {
                let count = pipeline.pipelines().count() as u64;
                if pipeline.outputs.is_some() {
                    self.allocator
                        .ledger()
                        .record_graphics_pipelines_destroyed(count);
                } else {
                    self.allocator
                        .ledger()
                        .record_compute_pipelines_destroyed(count);
                }
                unsafe {
                    // Every variant of a graphics pipeline (RFC 0011 section 6.5).
                    // Its layout is shared through `pipeline_layouts` and
                    // destroyed with the host.
                    for variant in pipeline.pipelines() {
                        device.destroy_pipeline(variant, None);
                    }
                }
            }
            RetiredRoot::Signature(Some(samplers)) => self.release_samplers(samplers),
            RetiredRoot::Signature(None) => {}
        }
    }

    /// Let a signature's sampler slots go and destroy its S# table.
    pub(super) fn release_samplers(&self, samplers: StaticSamplers) {
        if let Some(set) = &self.texture_set {
            let mut set = write_set(set);
            for slot in samplers.slots {
                set.release_sampler(&self.context.device, slot);
            }
        }
        self.allocator.destroy_buffer(samplers.table);
    }

    /// Insert `texture` into the table. When it must leave `UNDEFINED` for
    /// `state` (`None`: it stays there), its barrier is queued instead of
    /// submitted: the texture carries the never-complete [`TRANSITION_PENDING`]
    /// `ready` until [`VkHost::flush_transitions`] submits every queued
    /// barrier at once, so the first barrier's `before` is true by the time
    /// any later submission runs.
    pub(super) fn insert_texture(
        &self,
        desc: &TextureDesc,
        texture: VkTexture,
        state: Option<VkState>,
    ) -> TextureId {
        let Some(state) = state else {
            return self.textures_write().insert(*desc, texture, 0);
        };
        let image = texture.image;
        // The table entry and the queue entry appear together, under the lock
        // every flush and every destroy takes.
        let mut submission = self.submission();
        let id = self
            .textures_write()
            .insert(*desc, texture, TRANSITION_PENDING);
        submission.pending_transitions.push(PendingTransition {
            texture: id,
            image,
            aspect: full_aspect(desc.format),
            window: ImageWindow {
                mip_count: desc.mip_levels,
                layer_count: desc.array_layers,
                ..ImageWindow::FIRST
            },
            state,
        });
        id
    }

    /// Record every queued initial transition into a single internal command
    /// buffer, ready to prepend to a caller's `vkQueueSubmit2` or submit
    /// standalone.
    ///
    /// On `Ok(Some(list))`, the caller must either call
    /// [`Self::commit_transitions`] after the submission succeeds or call
    /// `self.finish_vk_list(list, 0)` if it fails. Pending transitions remain
    /// queued until committed so a failed record or submit is retried later.
    pub(super) fn record_transitions(&self, submission: &Submission) -> GpuResult<Option<VkList>> {
        if submission.pending_transitions.is_empty() {
            return Ok(None);
        }
        let device = &self.context.device;
        let list = self.acquire_vk_list(PoolKey::Internal {
            family: self.context.family,
        })?;
        let pending_bytes = (submission.pending_transitions.len() as u64)
            .saturating_mul(CMD_BARRIER_BYTES)
            .saturating_add(CMD_BARRIER_BYTES);
        let mut batch = Barriers::new();
        for pending in &submission.pending_transitions {
            batch.transition_window(
                pending.image,
                pending.aspect,
                pending.window,
                None,
                pending.state,
            );
        }
        let recorded = begin_recording_raw(device, list.cmd)
            .and_then(|()| {
                batch.record(device, list.cmd);
                record_visible(device, list.cmd);
                unsafe { device.end_command_buffer(list.cmd) }
            })
            .map_err(|err| self.map_vk_error("initial_transition", err));
        self.close_vk_list(list, pending_bytes);
        if let Err(error) = recorded {
            self.finish_vk_list(list, 0);
            return Err(error);
        }
        Ok(Some(list))
    }

    /// Record a transient one-time-submit internal command buffer containing
    /// [`record_visible`], used only when every slot in
    /// `Submission::visible_ring` is simultaneously in flight on the GPU.
    ///
    /// On `Ok(list)`, the caller must call `self.finish_vk_list(list, value)`
    /// after the submission succeeds or `self.finish_vk_list(list, 0)` if it
    /// fails.
    pub(super) fn record_visible_fallback(&self) -> GpuResult<VkList> {
        let device = &self.context.device;
        let list = self.acquire_vk_list(PoolKey::Internal {
            family: self.context.family,
        })?;
        let recorded = begin_recording_raw(device, list.cmd)
            .and_then(|()| {
                record_visible(device, list.cmd);
                unsafe { device.end_command_buffer(list.cmd) }
            })
            .map_err(|err| self.map_vk_error("visible_tail", err));
        self.close_vk_list(list, CMD_BARRIER_BYTES);
        if let Err(error) = recorded {
            self.finish_vk_list(list, 0);
            return Err(error);
        }
        Ok(list)
    }

    /// Commit a previously recorded transition command buffer after its
    /// submission reached the queue at host-timeline `value`.
    pub(super) fn commit_transitions(&self, submission: &mut Submission, list: VkList, value: u64) {
        self.finish_vk_list(list, value);
        let pending = std::mem::take(&mut submission.pending_transitions);
        let mut textures = self.textures_write();
        for pending in pending {
            textures.set_ready(pending.texture, value);
        }
    }

    /// Submit every queued initial transition as one standalone submission
    /// that signals the host timeline, without waiting. Each texture's
    /// `ready` becomes that value, and the one command list is retired
    /// against it. Nothing is cleared after a failure, so a later flush
    /// retries the same transitions. Callers without their own submit batch
    /// (`wait_idle`, `destroy_texture`, and fenced sparse binds) call this.
    pub(super) fn flush_transitions(&self, submission: &mut Submission) -> GpuResult<()> {
        let Some(list) = self.record_transitions(submission)? else {
            return Ok(());
        };
        // The host timeline's value is committed only after the submit
        // succeeds; otherwise a later wait for it would never return.
        let value = submission.timeline.next();
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(submission.timeline.semaphore())
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let lists = [vk::CommandBufferSubmitInfo::default().command_buffer(list.cmd)];
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(&lists)
            .signal_semaphore_infos(&signals);
        if let Err(error) = self.queue_submit(info) {
            // Never submitted.
            self.finish_vk_list(list, 0);
            return Err(self.map_vk_error("initial_transition", error));
        }
        self.commit_timeline(submission, value);
        self.commit_transitions(submission, list, value);
        Ok(())
    }

    pub(super) fn create_buffer_now(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        if desc.memory == MemoryClass::DeviceHostCoherent
            && !self.features.device_host_coherent_buffers
        {
            return Err(GpuError::Unsupported(
                "device-local host-coherent memory unavailable",
            ));
        }
        let buffer = self
            .allocator
            .create_buffer(
                desc.size,
                buffer_usage(desc.usage),
                memory_kind(desc.memory),
            )
            .map_err(|error| self.map_allocation_error("create_buffer", &error))?;
        let host_base = buffer.allocation.mapped;
        if let Err(error) = check_placement(desc, buffer.address, host_base) {
            self.allocator.destroy_buffer(buffer);
            return Err(error);
        }
        Ok(self.buffers_write().insert_with_address(
            *desc,
            host_base,
            buffer.address,
            VkBuffer {
                inner: buffer,
                placed_heap: None,
                placed_req_size: None,
            },
        ))
    }

    pub(super) unsafe fn import_host_buffer_now(
        &self,
        desc: &BufferDesc,
        host_ptr: usize,
    ) -> GpuResult<BufferId> {
        let Some(align) = self.context.features.external_memory_host_alignment else {
            return Err(GpuError::Unsupported("host memory import"));
        };
        let Some(ext) = self.context.external_memory_host.as_ref() else {
            return Err(GpuError::Unsupported("host memory import"));
        };
        check_buffer_desc(desc, self.features.max_buffer_bytes)?;
        if host_ptr == 0
            || !(host_ptr as u64).is_multiple_of(align)
            || !desc.size.is_multiple_of(align)
        {
            return Err(GpuError::InvalidArgument(
                "host buffer pointer or size is not aligned to minImportedHostPointerAlignment",
            ));
        }
        let buffer = unsafe {
            self.allocator
                .import_host_buffer(ext, desc.size, buffer_usage(desc.usage), host_ptr)
        }
        .map_err(|error| self.map_allocation_error("import_host_buffer", &error))?;
        let host_base = buffer.allocation.mapped;
        if let Err(error) = check_placement(desc, buffer.address, host_base) {
            self.allocator.destroy_buffer(buffer);
            return Err(error);
        }
        Ok(self.buffers_write().insert_with_address(
            *desc,
            host_base,
            buffer.address,
            VkBuffer {
                inner: buffer,
                placed_heap: None,
                placed_req_size: None,
            },
        ))
    }

    pub(super) fn destroy_buffer_now(&self, buffer: BufferId) {
        let released = {
            let mut buffers = self.buffers_write();
            let released = buffers.destroy(buffer);
            self.bump_buf_destroy_epoch();
            released
        };
        if let Some(buffer) = released {
            // Close the TOCTOU window between `verify_lists_still_live` and
            // `vkQueueSubmit2` without holding `buffers` across submissions.
            self.buf_submit_gate.wait_if_active();
            self.release_buffer(buffer);
        }
    }

    pub(super) fn map_buffer_now(
        &self,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<MappedRange<'_>> {
        let mut table = self.buffers_write();
        let address = table.map(buffer, offset, size)?;
        if let Ok(vk_buf) = table.payload(buffer) {
            if let Some(heap) = vk_buf.placed_heap.as_ref() {
                if !heap.host_coherent {
                    let range = placed::mapped_memory_range(
                        heap.memory,
                        vk_buf.inner.allocation.offset + offset,
                        size,
                        heap.size,
                        self.context.limits.non_coherent_atom_size,
                    );
                    if let Err(err) = unsafe {
                        self.context
                            .device
                            .invalidate_mapped_memory_ranges(&[range])
                    } {
                        if err == vk::Result::ERROR_DEVICE_LOST {
                            table.cancel_map(buffer);
                            drop(table);
                            return Err(self.map_vk_error("map_buffer", err));
                        }
                    }
                }
            }
        }
        let token = table.token();
        // SAFETY: `address` is `offset` bytes into the persistent mapping of
        // the buffer's allocation, which holds at least `desc.size` bytes, and
        // `map` checked `offset + size <= desc.size`. The memory is device
        // memory, not a Rust value. It stays mapped until the matching unmap:
        // a destroy while mapped is deferred to it, and the range borrows the
        // host, which releases buffers only in `Drop`. `map` refuses a second
        // window, so the range is the only one, and it carries this host's
        // token, which `BufferTable::unmap` checks.
        Ok(unsafe { MappedRange::new(buffer, offset, size, address as usize, token) })
    }

    pub(super) fn unmap_buffer_now(&self, range: MappedRange<'_>) {
        // Coherent memory: the writes are already visible to the device and
        // device writes to the host, so the unmap is bookkeeping.
        let mut flush_lost = false;
        let released = {
            let mut buffers = self.buffers_write();
            if let Ok(vk_buf) = buffers.payload(range.buffer()) {
                if let Some(heap) = vk_buf.placed_heap.as_ref() {
                    if !heap.host_coherent {
                        let flush_range = placed::mapped_memory_range(
                            heap.memory,
                            vk_buf.inner.allocation.offset + range.offset(),
                            range.len(),
                            heap.size,
                            self.context.limits.non_coherent_atom_size,
                        );
                        if let Err(vk::Result::ERROR_DEVICE_LOST) = unsafe {
                            self.context
                                .device
                                .flush_mapped_memory_ranges(&[flush_range])
                        } {
                            flush_lost = true;
                        }
                    }
                }
            }
            let released = buffers.unmap(&range);
            if released.is_some() {
                self.bump_buf_destroy_epoch();
            }
            released
        };
        if flush_lost {
            self.report_device_lost("unmap_buffer");
        }
        if let Some(buffer) = released {
            self.buf_submit_gate.wait_if_active();
            self.release_buffer(buffer);
        }
    }

    pub(super) fn create_texture_now(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let spec = self.prepare_image_spec(desc, vk::ImageCreateFlags::empty())?;
        let mut create_list = image_format_list(spec.view_formats.as_ref());
        let info = vk::ImageCreateInfo::default()
            .flags(spec.flags)
            .image_type(spec.ty)
            .format(spec.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            })
            .mip_levels(desc.mip_levels)
            .array_layers(desc.array_layers)
            .samples(vk::SampleCountFlags::from_raw(desc.sample_count))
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
        let image = unsafe { device.create_image(&info, None) }
            .map_err(|err| self.map_vk_error("create_texture", err))?;
        self.name_image(image, desc);
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let kind = memory_kind(desc.memory);
        let allocation = match self
            .allocator
            .allocate(requirements, kind, Placement::Optimal)
        {
            Ok(allocation) => allocation,
            Err(error) => {
                let err = self.map_allocation_error("create_texture", &error);
                unsafe { self.destroy_named_image(image) };
                return Err(err);
            }
        };
        let bound =
            unsafe { device.bind_image_memory(image, allocation.memory, allocation.offset) };
        let mut texture = VkTexture {
            image,
            allocation: Some(allocation),
            placed_heap: None,
            req_size: None,
            sparse: None,
            cached_address: None,
        };
        let state = bound
            .map_err(|err| self.map_vk_error("create_texture", err))
            .and_then(|()| texture_state(desc.initial_state, desc));
        match state {
            Ok(state) => {
                self.allocator
                    .ledger()
                    .record_image_created(requirements.size);
                texture.req_size = Some(requirements.size);
                Ok(self.insert_texture(desc, texture, state))
            }
            Err(error) => {
                self.release_texture(texture);
                Err(error)
            }
        }
    }

    pub(super) fn destroy_texture_now(&self, texture: TextureId) {
        let mut submission = self.submission();
        // (#62) A queued transition of this image must reach the queue before
        // the image goes, or never reach it. When the flush fails, the
        // transition is dropped here instead: the image then retires against
        // its pending `ready` (a leak until the host drops, never a use after
        // free), and no later flush records a barrier on it.
        let queued = submission
            .pending_transitions
            .iter()
            .any(|pending| pending.texture == texture);
        if queued {
            // It has to follow the binds of new images, which are waited for
            // without the lock.
            drop(submission);
            submission = match self.submission_after_binds(None, None) {
                Ok((mut submission, _)) => {
                    let _ = self.flush_transitions(&mut submission);
                    submission
                }
                Err(_) => self.submission(),
            };
        } else {
            self.push_binds(&submission);
        }
        submission
            .pending_transitions
            .retain(|pending| pending.texture != texture);
        let last = submission.timeline.value();
        let bind_gate = self.forget_reserved_texture(texture, last);
        let completed = self.completed(&submission);
        let mut destroyed_record = None;
        let retired = {
            let mut textures = self.textures_write();
            let track = self.track_destroyed_images;
            let out = textures.retire_at(texture, last, |image| {
                if let (Some(sparse), Some(bind)) = (image.sparse.as_mut(), bind_gate) {
                    sparse.bind_gate = bind;
                }
                if track {
                    if let Some(cached) = image.cached_address {
                        let size = image
                            .req_size
                            .or_else(|| image.sparse.as_ref().map(|s| s.size))
                            .unwrap_or(0);
                        if size > 0 {
                            destroyed_record = Some((size, cached));
                        }
                    }
                }
            });
            self.bump_destroy_epoch();
            out
        };
        if let Some((size, cached)) = destroyed_record {
            self.destroyed_images
                .record(texture, size, cached.address, cached.exact_start, last);
        }
        if let Some((gate, views)) = retired {
            let slots: Vec<SetSlot> = views.iter().flat_map(VkView::slots).collect();
            // Retire the image (in `textures.retired`), its views, and their
            // fixed-set descriptor slots at the exact same timeline value
            // `gate` under `submission` (`VUID-vkDestroyImageView-imageView-01026`,
            // `VUID-vkDestroyImage-image-01000`). `release_due` scrubs due
            // slots before destroying due views and images (and gates reserved
            // images on `bind_gate`).
            submission
                .views_retired
                .extend(views.into_iter().map(|view| (gate, view)));
            if !slots.is_empty() {
                if let Some(set) = &self.texture_set {
                    write_set(set).defer_retire(slots, gate);
                }
            }
        }
        self.release_due(submission, completed);
    }

    pub(super) fn create_texture_view_now(
        &self,
        desc: &TextureViewDesc,
        mapping: ComponentMapping,
    ) -> GpuResult<TextureViewId> {
        let mapped = !mapping.is_identity();
        if mapped && !self.features.view_component_mapping {
            return Err(GpuError::Unsupported("view component mapping"));
        }
        let (view, usage) = {
            let textures = self.textures_read();
            let (view_type, aspect) = check_view(desc, |id| textures.desc(id), self.cube_arrays)?;
            let texture = textures.get(desc.texture)?;
            if texture.swapchain {
                check_swapchain_view(texture.desc.format, desc.format)?;
            }
            // An `A8Unorm` view has the format its texture's path stores, so no
            // image has views of both paths (RFC 0011 section 6.2).
            let format = view_vk_format(&texture.desc, desc.format, &self.features.a8)?;
            // A format different from the image's storage format is format
            // reinterpretation; portability subset drivers may forbid it.
            let storage_format = check_texture_desc_with_portability(
                &texture.desc,
                &self.features,
                &self.context.features.portability_subset,
            )?;
            if format != storage_format
                && !self
                    .context
                    .features
                    .portability_subset
                    .allows_image_view_format_reinterpretation()
            {
                return Err(GpuError::Unsupported("image view format reinterpretation"));
            }
            if texture.desc.format == Format::R32Uint && desc.format == Format::R9G9B9E5Ufloat {
                let rgb9e5_features = self.format_features(vk::Format::E5B9G9R9_UFLOAT_PACK32);
                if !rgb9e5_view_partner_supported(rgb9e5_features) {
                    return Err(rgb9e5_view_partner_refusal(rgb9e5_features));
                }
            }
            // A view of the sRGB/linear partner keeps only the usages its format
            // supports (storage, typically, is linear only); a reinterpreted
            // `R9G9B9E5Ufloat` view over `R32Uint` also strips `STORAGE` and
            // `COLOR_ATTACHMENT` across all drivers.
            let features = self.format_features(format);
            let usage = view_usage_for(
                texture.desc.format,
                desc.format,
                image_usage(texture.desc.usage),
                features,
            );
            if usage.is_empty() {
                return Err(GpuError::Unsupported("view format"));
            }
            // Vulkan allows a swizzle on a sampled view only.
            if mapped && !usage.contains(vk::ImageUsageFlags::SAMPLED) {
                return Err(GpuError::InvalidArgument(
                    "a mapped view needs a sampled texture",
                ));
            }
            let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(if mapped {
                vk::ImageUsageFlags::SAMPLED
            } else {
                usage
            });
            let range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: desc.base_mip,
                level_count: desc.mip_count,
                base_array_layer: desc.base_layer,
                layer_count: desc.layer_count,
            };
            let mut info = vk::ImageViewCreateInfo::default()
                .image(texture.payload.image)
                .view_type(view_type)
                .format(format)
                .subresource_range(range)
                .push_next(&mut usage_info);
            if mapped {
                let a8_fallback = desc.format == Format::A8Unorm
                    && a8_path(&texture.desc, &self.features.a8) == Some(A8Path::Fallback);
                info = info.components(vk_component_mapping(mapping, a8_fallback));
            }
            // Hold only the shared read lock across `vkCreateImageView` so concurrent
            // readers are never blocked while the image remains guaranteed live.
            let view = match unsafe { self.context.device.create_image_view(&info, None) } {
                Ok(view) => view,
                Err(err) => {
                    drop(textures);
                    return Err(self.map_vk_error("create_texture_view", err));
                }
            };
            // The record keeps the depth-stencil bit, which picks the layout a
            // shader reads in, and loses what a mapped view cannot be used as.
            let usage = if mapped {
                mapped_view_usage(usage)
            } else {
                usage
            };
            (view, usage)
        };
        let payload = VkView {
            mapped,
            view,
            usage,
            slot: None,
            storage_slot: None,
            slot_view: None,
            r64_view: None,
            storage_slot_r64: None,
            srv_words: None,
            uav_words: None,
        };
        let mut textures = self.textures_write();
        if textures.get(desc.texture).is_err() {
            drop(textures);
            unsafe { self.context.device.destroy_image_view(view, None) };
            return Err(GpuError::InvalidHandle);
        }
        self.allocator.ledger().record_image_views_created(1);
        Ok(textures.insert_view(*desc, payload))
    }

    pub(super) fn destroy_texture_view_now(&self, view: TextureViewId) {
        // Lock order: `submission` (Level 3) before `textures` (Level 8) and
        // `texture_set` (Level 9).
        let mut submission = self.submission();
        let last = submission.timeline.value();
        let completed = self.completed(&submission);
        let destroyed = {
            let mut textures = self.textures_write();
            let out = textures.destroy_view(view);
            self.bump_destroy_epoch();
            out
        };
        if let Some(view) = destroyed {
            let slots: Vec<SetSlot> = view.slots().collect();
            // Retire the view and its fixed-set descriptor slots at the exact
            // same timeline value `last` under `submission`
            // (`VUID-vkDestroyImageView-imageView-01026`). `release_due` scrubs
            // due slots before destroying due views.
            submission.views_retired.push((last, view));
            if !slots.is_empty() {
                if let Some(set) = &self.texture_set {
                    write_set(set).defer_retire(slots, last);
                }
            }
        }
        self.release_due(submission, completed);
    }
}

impl Drop for VkHost {
    fn drop(&mut self) {
        // A caller destroys its objects itself; this releases what it leaked
        // (or what a forgotten range kept mapped) once the device is idle, so
        // the context never destroys the device under a live object.
        // The bind thread first: it hands over what it holds and ends.
        if let Some(binder) = self.binder.as_mut() {
            if let Err(vk::Result::ERROR_DEVICE_LOST) = binder.stop() {
                self.report_device_lost("drop_bind_wait");
            }
        }
        if let Err(vk::Result::ERROR_DEVICE_LOST) =
            unsafe { self.context.device.device_wait_idle() }
        {
            self.report_device_lost("drop_wait_idle");
        }
        self.markers.destroy(&self.context.device, &self.allocator);
        self.call_marks.destroy(&self.allocator);
        // (RFC 0013 VH2) The scrub holds each heap's mapping: forget them all
        // before any heap buffer is released below, and overwrite every
        // occupied fixed-set slot with its harmless descriptor before views,
        // images, and samplers are destroyed.
        if let Some(set) = self.texture_set.as_mut() {
            let set = set.get_mut().unwrap_or_else(|poison| poison.into_inner());
            set.forget_heaps();
            set.clear_occupied(&self.context.device);
        }
        let leaked = self
            .buffers
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        for buffer in leaked {
            self.release_buffer(buffer);
        }
        let retired_views: Vec<VkView> = std::mem::take(
            &mut self
                .submission
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner())
                .views_retired,
        )
        .into_iter()
        .map(|(_, view)| view)
        .collect();
        let (images, views) = self
            .textures
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let mut destroyed_views = 0u64;
        for view in views
            .iter()
            .chain(retired_views.iter())
            .flat_map(VkView::views)
        {
            unsafe { self.context.device.destroy_image_view(view, None) };
            destroyed_views += 1;
        }
        if destroyed_views > 0 {
            self.allocator
                .ledger()
                .record_image_views_destroyed(destroyed_views);
        }
        for texture in images {
            self.release_texture(texture);
        }
        self.drop_sparse();
        if let Some(range) = self.empty_range.take() {
            // SAFETY: the device is idle.
            unsafe { range.destroy(&self.context.device) };
        }
        // Placed heaps drop after all buffers and textures bound to them are destroyed.
        let _placed_heaps: Vec<_> = self
            .placed_heaps
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain()
            .collect();
        let submission = self
            .submission
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut leaked = submission.commands.drain();
        // (#62) The device is idle, and every texture below is released
        // whatever it waited for, so a queued transition is just dropped.
        submission.pending_transitions.clear();
        leaked.extend(
            self.fences
                .get_mut()
                .unwrap_or_else(|poison| poison.into_inner())
                .drain()
                .into_iter()
                .map(Retired::Fence),
        );
        let mut staging: Vec<Buffer> = Vec::new();
        for entry_arc in self
            .lists
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain()
        {
            let mut entry = lock_list(&entry_arc);
            staging.extend(entry.staging.drain(..));
        }
        self.command_pools.destroy_all(&*self.context.device);
        unsafe {
            self.context
                .device
                .destroy_command_pool(self.visible_pool, None);
        }
        self.staging_pool.destroy_all(&self.allocator);
        let roots = self
            .roots
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let mut swapchains: Vec<_> = self
            .swapchains
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain()
            .collect();
        swapchains.append(&mut submission.swapchains_retired);
        // (#177) Heap memory, live or retired; the set's teardown below
        // destroys the samplers their S#s used.
        let heaps = self
            .heaps
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let query_pools = self
            .queries
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .drain();
        let clamp_dispatch = self
            .clamp_dispatch
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let timeline = submission.timeline.semaphore();
        for item in leaked {
            self.release(item);
        }
        for buffer in staging {
            self.allocator.destroy_buffer(buffer);
        }
        for buffer in heaps {
            self.allocator.destroy_buffer(buffer);
        }
        for pool in query_pools {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
        // The views over swapchain images went with the texture table above.
        if let Some(presenter) = &self.presenter {
            for swapchain in swapchains {
                self.destroy_vk_swapchain(presenter, swapchain);
            }
        }
        // Signatures give their sampler slots back before the set goes.
        for item in roots {
            self.release_root(item);
        }
        if let Some(clamp) = clamp_dispatch {
            self.allocator
                .ledger()
                .record_compute_pipelines_destroyed(1);
            clamp.destroy(&self.context.device);
        }
        if let Some(set) = self.texture_set.take() {
            let set = set
                .into_inner()
                .unwrap_or_else(|poison| poison.into_inner());
            set.destroy(&self.context.device, &self.allocator);
        }
        // Every pipeline is released above, so the synthetic RectList GS modules and shared layouts can go.
        drain_rect_list_gs_cache(&mut self.rect_list_gs_cache, &self.context.device);
        drain_pipeline_layouts(&mut self.pipeline_layouts, &self.context.device);
        unsafe {
            self.context
                .device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            self.context.device.destroy_semaphore(timeline, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::VisibleRingState;

    #[test]
    fn visible_ring_selects_in_order_and_wraps() {
        let mut ring = VisibleRingState::<4>::new();
        for i in 0..4 {
            let slot = ring.acquire(0).expect("free initial slot");
            assert_eq!(slot, i);
            ring.mark_submitted(slot, (i + 1) as u64);
        }
        assert_eq!(ring.cursor(), 0);
        assert_eq!(ring.acquire(0), None);

        // Once timeline value 2 completes, slots 0 and 1 are reusable in order.
        let slot0 = ring.acquire(2).expect("slot 0 completed");
        assert_eq!(slot0, 0);
        ring.mark_submitted(slot0, 5);
        assert_eq!(ring.cursor(), 1);

        let slot1 = ring.acquire(2).expect("slot 1 completed");
        assert_eq!(slot1, 1);
        ring.mark_submitted(slot1, 6);
        assert_eq!(ring.cursor(), 2);

        // Slot 2 (value 3) and slot 3 (value 4) remain in flight at 2.
        assert_eq!(ring.acquire(2), None);
    }

    #[test]
    fn visible_ring_boundary_is_inclusive_le() {
        let mut ring = VisibleRingState::<2>::new();
        ring.mark_submitted(0, 10);
        ring.mark_submitted(1, 20);
        assert_eq!(ring.acquire(9), None);
        assert_eq!(ring.acquire(10), Some(0));
    }

    #[test]
    fn visible_ring_refreshes_once_on_stale_hint() {
        let mut ring = VisibleRingState::<4>::new();
        for i in 0..4 {
            ring.mark_submitted(i, (i + 1) as u64);
        }

        let mut refreshes = 0;
        let slot = ring.acquire_with_refresh(0, || {
            refreshes += 1;
            2
        });
        assert_eq!(refreshes, 1);
        assert_eq!(slot, Some(0));
        // Uncommitted acquisition must not advance state.
        assert_eq!(ring.cursor(), 0);
        assert_eq!(ring.slot_value(0), 1);
    }

    #[test]
    fn visible_ring_exhaustion_returns_none_without_mutating() {
        let mut ring = VisibleRingState::<4>::new();
        for i in 0..4 {
            ring.mark_submitted(i, (i + 1) as u64);
        }

        let mut refreshes = 0;
        let slot = ring.acquire_with_refresh(0, || {
            refreshes += 1;
            0
        });
        assert_eq!(refreshes, 1);
        assert_eq!(slot, None);
        assert_eq!(ring.cursor(), 0);
        for i in 0..4 {
            assert_eq!(ring.slot_value(i), (i + 1) as u64);
        }
    }

    #[test]
    fn visible_ring_failed_submit_does_not_mark_slot() {
        let mut ring = VisibleRingState::<2>::new();
        let first = ring.acquire(0).expect("slot 0");
        assert_eq!(first, 0);
        // Simulate submit error: do not call mark_submitted.
        assert_eq!(ring.cursor(), 0);
        assert_eq!(ring.slot_value(0), 0);
        assert_eq!(ring.acquire(0), Some(0));

        // Now mark both slots in flight, complete slot 0, fail its reuse, and
        // ensure its prior timeline value and cursor stay intact.
        ring.mark_submitted(0, 1);
        ring.mark_submitted(1, 2);
        let reused = ring.acquire(1).expect("slot 0 completed");
        assert_eq!(reused, 0);
        // Simulate submit error on reuse.
        assert_eq!(ring.cursor(), 0);
        assert_eq!(ring.slot_value(0), 1);
        assert_eq!(ring.acquire(1), Some(0));
    }

    #[test]
    fn visible_ring_skips_in_flight_slots_ahead_of_cursor() {
        let mut ring = VisibleRingState::<4>::new();
        ring.mark_submitted(0, 10);
        ring.mark_submitted(1, 20);
        ring.mark_submitted(2, 2);
        ring.mark_submitted(3, 30);
        // Cursor is 0; slots 0 and 1 are still in flight at completed=5.
        assert_eq!(ring.cursor(), 0);
        let slot = ring.acquire(5).expect("slot 2 completed");
        assert_eq!(slot, 2);
        ring.mark_submitted(slot, 31);
        assert_eq!(ring.cursor(), 3);
    }
}
