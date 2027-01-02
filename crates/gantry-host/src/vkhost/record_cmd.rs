//! Command list lifecycle, barriers, transfers, fences, and queue submission
//! for [`VkHost`].

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind, SubmitDesc,
    TextureCopy, TextureResolve,
};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::handle::{CommandListId, FenceId, TextureId};
use gantry_host_api::resource::SubresourceRange;
use gantry_host_api::{GpuError, GpuResult};

use super::a8;
use super::call_marks;
use super::commands::{
    check_barrier_with_separate, check_copy, check_fill_buffer, Checked, ListState, Retired,
    SignalPath, WRONG_KIND,
};
use super::device::vk_error;
use super::draws::{PASS_STILL_OPEN, TRANSFER_IN_PASS};
use super::execution::plan as plan_global_barriers;
use super::markers::Record;
use super::pool_cache::{PoolKey, CMD_BARRIER_BYTES, CMD_BASE_BYTES};
use super::swapchain::presentable;
use super::textures::{
    block_staging_plan, check_buffer_texture_copy, check_clear_color_texture, check_texture_copy,
    check_texture_resolve,
};
use super::{
    begin_recording_raw, lock_list, lock_list_live, OwnedSemaphore, VkHost, VkList, VkListEntry,
};
use crate::barriers::covers_attachment_sync;
use crate::command::record_buffer_copy;
use crate::sync::{barrier as memory_barrier, timeline_semaphore};

/// Command list entries looked up outside `submission`, avoiding heap
/// allocation for the common 0- and 1-list submissions.
enum ListArcs {
    Empty,
    One(Arc<Mutex<VkListEntry>>),
    Many(Vec<(CommandListId, Arc<Mutex<VkListEntry>>)>),
}

/// Per-list locks held across validation and submission, matching [`ListArcs`].
enum LockedEntries<'a> {
    Empty,
    One(MutexGuard<'a, VkListEntry>),
    Many(Vec<MutexGuard<'a, VkListEntry>>),
}

impl<'a> LockedEntries<'a> {
    fn as_slice(&self) -> &[MutexGuard<'a, VkListEntry>] {
        match self {
            Self::Empty => &[],
            Self::One(guard) => std::slice::from_ref(guard),
            Self::Many(guards) => guards.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [MutexGuard<'a, VkListEntry>] {
        match self {
            Self::Empty => &mut [],
            Self::One(guard) => std::slice::from_mut(guard),
            Self::Many(guards) => guards.as_mut_slice(),
        }
    }
}

/// Maximum validated barriers stored on the stack without allocating.
const INLINE_BARRIERS: usize = 16;

/// Validated barrier batch, stack-allocated for common `barriers.len() <= 16`
/// calls.
enum CheckedBarriers {
    Inline {
        items: [Option<Checked>; INLINE_BARRIERS],
        len: usize,
    },
    Heap(Vec<Checked>),
}

impl CheckedBarriers {
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(items) => items.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Checked {
        match self {
            Self::Inline { items, len } => {
                debug_assert!(index < *len);
                items[index].expect("checked barrier slot")
            }
            Self::Heap(items) => items[index],
        }
    }
}

/// Maximum caller command lists stored on the stack in `submit_now` without
/// allocating.
const INLINE_SUBMIT_CMDS: usize = 8;

/// Stack capacity for the merged `[transition?, caller..., visible?]` slice
/// when `marked` is `None`.
const INLINE_MERGED_SUBMIT_CMDS: usize = INLINE_SUBMIT_CMDS + 2;

/// Pre-built `VkCommandBufferSubmitInfo` slice constructed outside
/// `submission`, stack-allocated for 0..=8-list submissions.
enum SubmitCmds {
    Inline {
        items: [vk::CommandBufferSubmitInfo<'static>; INLINE_SUBMIT_CMDS],
        len: usize,
    },
    Many(Vec<vk::CommandBufferSubmitInfo<'static>>),
}

impl SubmitCmds {
    fn as_slice(&self) -> &[vk::CommandBufferSubmitInfo<'static>] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Many(vec) => vec.as_slice(),
        }
    }
}

impl VkHost {
    /// The shared half of the two buffer/texture copies.
    pub(super) fn copy_buffer_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
        to_texture: bool,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let buffers = self.buffers_read();
        let textures = self.textures_read();
        let region = check_buffer_texture_copy(
            copy,
            to_texture,
            |texture| textures.desc(texture),
            |buffer| buffers.desc(buffer),
        )?;
        let buffer = buffers.payload(copy.buffer)?.buffer;
        let image = textures.get(copy.texture.texture)?.payload.image;
        let device = &self.context.device;
        unsafe {
            if to_texture {
                let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                device.cmd_copy_buffer_to_image(vk_list.cmd, buffer, image, layout, &[region]);
            } else {
                let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                device.cmd_copy_image_to_buffer(vk_list.cmd, image, layout, buffer, &[region]);
            }
        }
        let used = [copy.buffer.into(), copy.texture.texture.into()];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn create_command_list_now(
        &self,
        kind: CommandListKind,
    ) -> GpuResult<CommandListId> {
        // A new list holds nothing: it takes a shared pool when it begins.
        let entry = Arc::new(Mutex::new(VkListEntry::new(kind)));
        Ok(self.lists_write().insert(entry))
    }

    pub(super) fn destroy_command_list_now(&self, list: CommandListId) {
        // Runs completely outside `self.submission()`:
        // 1. Remove from `lists` (brief Level 1 write lock) and drop it.
        // 2. Lock only this list's mutex (Level 2), set `destroyed = true` so
        //    any concurrent `submit` or recorder that cloned the `Arc` before
        //    removal rejects it with `InvalidHandle` without touching the pool,
        //    let go of its buffer and move out its unsubmitted staging buffers.
        // 3. Free stale staging outside the lock.
        let removed = self.lists_write().remove(list);
        let Some(entry_arc) = removed else {
            return;
        };
        let stale = {
            let mut entry = lock_list(&entry_arc);
            entry.destroyed = true;
            if let Some(cm) = entry.call_marks.take() {
                self.call_marks.discard(cm);
            }
            self.drop_vk_list(&mut entry.list);
            std::mem::take(&mut entry.staging)
        };
        self.staging_pool
            .recycle_unsubmitted(&self.allocator, stale);
        // A pool that this let go of for good need not wait for a submission.
        self.reclaim_waiting_command_pools();
    }

    pub(super) fn begin_command_list_now(&self, list: CommandListId) -> GpuResult<()> {
        // Never blocks: the list takes a buffer no submission has, from a pool
        // no list records into. Takes no global lock beyond the brief
        // `lists_read()` lookup (and the leaf `command_pools` lock), so
        // concurrent recording threads never contend with `submit`.
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        entry.list.to_begin()?;
        let vk_list = self.acquire_vk_list(PoolKey::List {
            family: self.context.family,
            kind: entry.list.kind,
        })?;
        if let Err(err) = begin_recording_raw(device, vk_list.cmd) {
            self.close_vk_list(vk_list, 0);
            self.finish_vk_list(vk_list, 0);
            drop(entry);
            return Err(self.map_vk_error("begin_command_list", err));
        }
        entry.list.begun(vk_list);
        entry.clear_cached_vk_state();
        if let Some(old) = entry.call_marks.take() {
            self.call_marks.discard(old);
        }
        entry.call_marks = self
            .call_marks
            .begin_list(self.last_completed.load(Ordering::Acquire));
        // The new recording discards the old one's, which no submission ran.
        let stale = std::mem::take(&mut entry.staging);
        drop(entry);
        self.staging_pool
            .recycle_unsubmitted(&self.allocator, stale);
        Ok(())
    }

    pub(super) fn end_command_list_now(&self, list: CommandListId) -> GpuResult<()> {
        // Takes no global lock beyond the brief `lists_read()` lookup (and
        // shared table reads only if an invalidation epoch moved).
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.draw.active_query.is_some() {
            return Err(GpuError::InvalidArgument("query is still active"));
        }
        if entry.list.in_pass() {
            return Err(PASS_STILL_OPEN);
        }
        // Visibility to the host and subsequent submissions is recorded once at
        // submission tail via `submission.visible_ring` rather than per command list.
        let ended = unsafe { device.end_command_buffer(vk_list.cmd) };
        self.close_vk_list(vk_list, entry.list.recorded_bytes);
        if ended.is_err() {
            self.finish_vk_list(vk_list, 0);
            entry.list.payload = VkList::default();
            if let Some(cm) = entry.call_marks.take() {
                self.call_marks.discard(cm);
            }
        } else if let Some(cm) = entry.call_marks.as_mut() {
            self.call_marks.release_unused_slot(cm);
        }
        entry.list.ended(ended.is_ok());
        drop(entry);
        ended.map_err(|err| self.map_vk_error("end_command_list", err))
    }

    pub(super) fn reset_command_list_now(&self, list: CommandListId) -> GpuResult<()> {
        // Takes no global lock beyond the brief `lists_read()` lookup.
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        if let Some(cm) = entry.call_marks.take() {
            self.call_marks.discard(cm);
        }
        self.drop_vk_list(&mut entry.list);
        entry.list.reset();
        entry.clear_cached_vk_state();
        // The discarded recording was never submitted.
        let stale = std::mem::take(&mut entry.staging);
        drop(entry);
        self.staging_pool
            .recycle_unsubmitted(&self.allocator, stale);
        self.reclaim_waiting_command_pools();
        Ok(())
    }

    pub(super) fn barriers_now(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if barriers.is_empty() {
            return Ok(());
        }
        let has_buf = barriers
            .iter()
            .any(|b| matches!(b.target, gantry_host_api::command::BarrierTarget::Buffer(_)));
        let has_tex = barriers.iter().any(|b| {
            matches!(
                b.target,
                gantry_host_api::command::BarrierTarget::Texture { .. }
            )
        });
        let buffers = has_buf.then(|| self.buffers_read());
        let textures = has_tex.then(|| self.textures_read());
        // The whole batch is checked before any of it is recorded.
        let checked = if barriers.len() <= INLINE_BARRIERS {
            let mut items = [None; INLINE_BARRIERS];
            for (slot, barrier) in items.iter_mut().zip(barriers) {
                *slot = Some(check_barrier_with_separate(
                    barrier,
                    |buffer| buffers.as_ref().expect("buffer guard").desc(buffer),
                    |texture| textures.as_ref().expect("texture guard").desc(texture),
                    self.context.features.separate_depth_stencil_layouts,
                )?);
            }
            CheckedBarriers::Inline {
                items,
                len: barriers.len(),
            }
        } else {
            let mut items = Vec::with_capacity(barriers.len());
            for barrier in barriers {
                items.push(check_barrier_with_separate(
                    barrier,
                    |buffer| buffers.as_ref().expect("buffer guard").desc(buffer),
                    |texture| textures.as_ref().expect("texture guard").desc(texture),
                    self.context.features.separate_depth_stencil_layouts,
                )?);
            }
            CheckedBarriers::Heap(items)
        };
        // Without dynamic-rendering local read, Vulkan allows no barrier
        // inside a rendering instance; an empty batch records nothing.
        if !checked.is_empty() && entry.list.in_pass() {
            return Err(GpuError::Unsupported("barrier inside a render pass"));
        }
        // One vkCmdPipelineBarrier2 with repeated transitions merged, split
        // only where a texture window overlaps a different queued one, so the
        // batch keeps D3D12's in-order meaning; an empty batch records
        // nothing.
        let entry = &mut *entry;
        let batch = &mut entry.barrier_scratch;
        batch.clear();
        let mut cleared_attachments = false;
        for index in 0..checked.len() {
            match checked.get(index) {
                Checked::Buffer(buffer, before, after) => {
                    let buffer = buffers
                        .as_ref()
                        .expect("buffer guard")
                        .payload(buffer)?
                        .buffer;
                    batch.transition_buffer(buffer, before, after);
                }
                Checked::Texture(texture) => {
                    let tex_entry = textures
                        .as_ref()
                        .expect("texture guard")
                        .get(texture.texture)?;
                    let image = tex_entry.payload.image;
                    // (#165) `Present` and `Common` name PRESENT_SRC_KHR on a
                    // swapchain image.
                    let texture = if tex_entry.swapchain {
                        presentable(texture)
                    } else {
                        texture
                    };
                    if batch.overlaps_pending_aspect(image, texture.aspect, texture.window) {
                        cleared_attachments |= batch.buffers_cover_attachment_sync();
                        batch.record(device, vk_list.cmd);
                    }
                    let (window, before) = (texture.window, texture.before);
                    batch.transition_window(image, texture.aspect, window, before, texture.after);
                }
            }
        }
        cleared_attachments |= batch.buffers_cover_attachment_sync();
        batch.record(device, vk_list.cmd);
        if cleared_attachments {
            entry.attachments_dirty = false;
        }
        for index in 0..checked.len() {
            entry.list.use_one(checked.get(index).used());
        }
        entry
            .list
            .note_recorded_bytes((checked.len() as u64).saturating_mul(CMD_BARRIER_BYTES));
        Ok(())
    }

    pub(super) fn copy_buffer_now(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let buffers = self.buffers_read();
        check_copy(copy, |buffer| buffers.desc(buffer))?;
        let region = vk::BufferCopy {
            src_offset: copy.src.offset,
            dst_offset: copy.dst_offset,
            size: copy.src.size,
        };
        record_buffer_copy(
            &self.context.device,
            vk_list.cmd,
            buffers.payload(copy.src.buffer)?,
            buffers.payload(copy.dst_buffer)?,
            &[region],
        )
        // `check_copy` already applied the recorder's range and overlap rules.
        .map_err(|_| GpuError::InvalidArgument("buffer copy"))?;
        let used = [copy.src.buffer.into(), copy.dst_buffer.into()];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn copy_texture_now(
        &self,
        list: CommandListId,
        copy: &TextureCopy,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let textures = self.textures_read();
        let regions = check_texture_copy(copy, |texture| textures.desc(texture))?;
        let (src_desc, dst_desc) = (
            textures.desc(copy.src.texture)?,
            textures.desc(copy.dst.texture)?,
        );
        let src = textures.get(copy.src.texture)?.payload.image;
        let dst = textures.get(copy.dst.texture)?.payload.image;
        let (src_layout, dst_layout) = (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let device = &self.context.device;
        let staging_plan = if a8::crosses_paths(&src_desc, &dst_desc, &self.features.a8) {
            Some(a8::staging_plan(&regions))
        } else {
            block_staging_plan(&src_desc, &dst_desc, &regions)
        };
        if let Some(plan) = staging_plan {
            let staging = match self.acquire_staging(plan.size) {
                Ok(staging) => staging,
                Err(error) => {
                    drop(textures);
                    drop(entry);
                    return Err(self.map_allocation_error("copy_texture_staging", &error));
                }
            };
            let (out, back): (Vec<_>, Vec<_>) = plan.regions.into_iter().unzip();
            let copy_count = (out.len() + back.len()) as u64;
            let barrier = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(staging.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            unsafe {
                device.cmd_copy_image_to_buffer(vk_list.cmd, src, src_layout, staging.buffer, &out);
                device.cmd_pipeline_barrier2(
                    vk_list.cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&[barrier]),
                );
                device.cmd_copy_buffer_to_image(
                    vk_list.cmd,
                    staging.buffer,
                    dst,
                    dst_layout,
                    &back,
                );
            }
            entry.staging.push(staging);
            entry.list.note_recorded_bytes(
                copy_count
                    .saturating_mul(CMD_BASE_BYTES)
                    .saturating_add(CMD_BARRIER_BYTES),
            );
        } else {
            unsafe {
                device.cmd_copy_image(vk_list.cmd, src, src_layout, dst, dst_layout, &regions)
            };
            entry
                .list
                .note_recorded_bytes((regions.len() as u64).saturating_mul(CMD_BASE_BYTES));
        }
        let used = [copy.src.texture.into(), copy.dst.texture.into()];
        entry.list.uses(&used);
        Ok(())
    }

    pub(super) fn create_fence_now(&self, initial_value: u64) -> GpuResult<FenceId> {
        let semaphore = timeline_semaphore(&self.context.device, initial_value)
            .map_err(|err| self.map_vk_error("create_fence", err))?;
        let owned = Arc::new(OwnedSemaphore::new(self.context.device.clone(), semaphore));
        Ok(self.fences_write().create_fence(owned, initial_value))
    }

    pub(super) fn signal_fence_now(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        // A bind that will signal the fence has to have done so: nothing else
        // keeps the two signals in order.
        if let (Some(bind), Some(binder)) = (self.bind_behind_fence(fence)?, &self.binder) {
            let semaphores = [binder.timeline()];
            let values = [bind];
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            unsafe { self.context.device.wait_semaphores(&info, u64::MAX) }
                .map_err(|e| self.map_vk_error("signal_fence", e))?;
        }
        // `submission` first (the lock order, matching `destroy_fence_now`),
        // then `fences_write()` held across the check, signal, and `scheduled`
        // update so a concurrent `submit` cannot overwrite `scheduled`
        // downwards or race on pending queue signals.
        let device_lost = std::cell::Cell::new(false);
        let result = {
            let mut submission = self.submission();
            let mut fences = self.fences_write();
            let device = &self.context.device;
            fences.signal_fence(
                fence,
                value,
                |semaphore| {
                    unsafe { device.get_semaphore_counter_value(semaphore.raw()) }.map_err(|e| {
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            device_lost.set(true);
                        }
                        vk_error(e)
                    })
                },
                self.max_fence_step,
                |semaphore, value, path| match path {
                    SignalPath::Host => {
                        let info = vk::SemaphoreSignalInfo::default()
                            .semaphore(semaphore.raw())
                            .value(value);
                        unsafe { device.signal_semaphore(&info) }.map_err(|e| {
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                device_lost.set(true);
                            }
                            vk_error(e)
                        })?;
                        Ok(None)
                    }
                    SignalPath::Queue => {
                        // A queue signal is still in flight on this fence;
                        // calling `vkSignalSemaphore` directly would violate
                        // `VUID-VkSemaphoreSignalInfo-value-03259`. Enqueue a
                        // signal-only submission so FIFO queue order advances
                        // the semaphore strictly after the pending signal.
                        let timeline_value = submission.timeline.next();
                        let signals = [
                            vk::SemaphoreSubmitInfo::default()
                                .semaphore(semaphore.raw())
                                .value(value)
                                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                            vk::SemaphoreSubmitInfo::default()
                                .semaphore(submission.timeline.semaphore())
                                .value(timeline_value)
                                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                        ];
                        let info = vk::SubmitInfo2::default().signal_semaphore_infos(&signals);
                        self.queue_submit(info).map_err(|e| {
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                device_lost.set(true);
                            }
                            vk_error(e)
                        })?;
                        self.commit_timeline(&mut submission, timeline_value);
                        Ok(Some(timeline_value))
                    }
                },
            )
        };
        if device_lost.get() {
            self.report_device_lost("signal_fence");
        }
        result
    }

    pub(super) fn destroy_fence_now(&self, fence: FenceId) {
        // `submission` first (the lock order), so the retire decision sees
        // every submission made so far.
        let mut submission = self.submission();
        let completed = self.completed(&submission);
        let removed = self.fences_write().destroy_fence(fence);
        let retired_at = removed
            .as_ref()
            .and_then(|(last_use, _)| (*last_use > completed).then_some(*last_use));
        let released = submission.commands.release_fence(removed, completed);
        if let Some(value) = retired_at {
            self.note_other_retired(value);
        }
        drop(submission);
        if let Some(semaphore) = released {
            self.release(Retired::Fence(semaphore));
        }
    }

    pub(super) fn fence_value_now(&self, fence: FenceId) -> GpuResult<u64> {
        // Clone the device-owning `Arc` under the registry read lock and drop
        // the lock before querying Vulkan so a concurrent `destroy_fence`
        // cannot destroy the semaphore while this call is in flight.
        let semaphore = self.fences_read().fence(fence)?;
        unsafe {
            self.context
                .device
                .get_semaphore_counter_value(semaphore.raw())
        }
        .map_err(|e| self.map_vk_error("fence_value", e))
    }

    /// Whether every object the locked lists use is still live. Takes the
    /// table locks only when an epoch moved since a list was last checked.
    /// Uses `SeqCst` on `buf_destroy_epoch` to pair with `SubmitBufferGate`.
    fn verify_lists_still_live(&self, lists: &[MutexGuard<'_, VkListEntry>]) -> GpuResult<()> {
        let epochs = (
            self.destroy_epoch.load(Ordering::Acquire),
            self.buf_destroy_epoch.load(Ordering::SeqCst),
            self.range_epoch.load(Ordering::Acquire),
        );
        if lists.iter().all(|entry| entry.list.is_verified_at(epochs)) {
            return Ok(());
        }
        let tables = self.read_tables();
        lists.iter().try_for_each(|entry| {
            entry
                .list
                .verify_used(tables.epochs, |used| tables.live(used))
        })
    }

    pub(super) fn submit_now(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let device = &self.context.device;
        if desc.is_empty() {
            return Err(GpuError::InvalidArgument("empty submission"));
        }
        for (index, list) in desc.command_lists.iter().enumerate() {
            if desc.command_lists[..index].contains(list) {
                // A one-time-submit command buffer runs once per submission.
                return Err(GpuError::InvalidArgument(
                    "duplicate command list in submission",
                ));
            }
        }

        // Phase 1 (outside `submission`): look up command lists, lock them in
        // ascending `id.index()` order (Level 2), verify Ready state and
        // recorded-resource liveness (dropping `read_tables` before Level 3),
        // and build the `VkCommandBufferSubmitInfo` slice.
        let arcs = match desc.command_lists {
            [] => ListArcs::Empty,
            &[id] => ListArcs::One(self.list_entry(id)?),
            ids => {
                let lists = self.lists_read();
                let mut vec = Vec::with_capacity(ids.len());
                for &id in ids {
                    vec.push((id, Arc::clone(lists.get(id)?)));
                }
                ListArcs::Many(vec)
            }
        };
        let mut guards = match &arcs {
            ListArcs::Empty => LockedEntries::Empty,
            ListArcs::One(arc) => LockedEntries::One(lock_list_live(arc)?),
            ListArcs::Many(vec) => {
                let mut lock_order: Vec<usize> = (0..vec.len()).collect();
                lock_order.sort_unstable_by_key(|&i| vec[i].0.index());
                let mut guards_by_pos: Vec<Option<MutexGuard<'_, VkListEntry>>> =
                    (0..vec.len()).map(|_| None).collect();
                for pos in lock_order {
                    guards_by_pos[pos] = Some(lock_list_live(&vec[pos].1)?);
                }
                let locked = guards_by_pos
                    .into_iter()
                    .map(|g| g.expect("every list locked"))
                    .collect();
                LockedEntries::Many(locked)
            }
        };
        let epochs = (
            self.destroy_epoch.load(Ordering::Acquire),
            self.buf_destroy_epoch.load(Ordering::Acquire),
            self.range_epoch.load(Ordering::Acquire),
        );
        let cmd_infos = {
            let mut tables = None;
            let guard_slice = guards.as_slice();
            for guard in guard_slice {
                if guard.list.state != ListState::Ready {
                    return Err(GpuError::InvalidArgument("command list is not closed"));
                }
                if !guard.list.is_verified_at(epochs) {
                    let t = tables.get_or_insert_with(|| self.read_tables());
                    guard.list.verify_used(t.epochs, |used| t.live(used))?;
                }
            }
            drop(tables);
            if guard_slice.len() <= INLINE_SUBMIT_CMDS {
                let mut items = [vk::CommandBufferSubmitInfo::default(); INLINE_SUBMIT_CMDS];
                for (dst, guard) in items.iter_mut().zip(guard_slice) {
                    *dst = vk::CommandBufferSubmitInfo::default()
                        .command_buffer(guard.list.payload.cmd);
                }
                SubmitCmds::Inline {
                    items,
                    len: guard_slice.len(),
                }
            } else {
                SubmitCmds::Many(
                    guard_slice
                        .iter()
                        .map(|guard| {
                            vk::CommandBufferSubmitInfo::default()
                                .command_buffer(guard.list.payload.cmd)
                        })
                        .collect(),
                )
            }
        };

        // Pre-query fence semaphore counters outside `submission` (and outside
        // `fences`) so `plan_fences_with_hints` avoids Vulkan driver calls
        // under `submission` on the common path. Lookup errors are ignored here
        // so authoritative error ordering runs inside `plan_fences_with_hints`.
        let has_fences = desc.wait.is_some() || desc.signal.is_some();
        let (wait_hint, signal_hint) = if has_fences {
            let (wait_sem, signal_sem) = {
                let fences = self.fences_read();
                (
                    desc.wait.and_then(|w| fences.fence(w.fence).ok()),
                    desc.signal.and_then(|s| fences.fence(s.fence).ok()),
                )
            };
            let wait_hint = wait_sem.map(|sem| {
                let counter = unsafe { device.get_semaphore_counter_value(sem.raw()) };
                (sem, counter)
            });
            let signal_hint = signal_sem.map(|sem| {
                let counter = match &wait_hint {
                    Some((w_sem, w_counter)) if Arc::ptr_eq(w_sem, &sem) => *w_counter,
                    _ => unsafe { device.get_semaphore_counter_value(sem.raw()) },
                };
                (sem, counter)
            });
            let pre_query_lost = wait_hint
                .as_ref()
                .is_some_and(|(_, res)| *res == Err(vk::Result::ERROR_DEVICE_LOST))
                || signal_hint
                    .as_ref()
                    .is_some_and(|(_, res)| *res == Err(vk::Result::ERROR_DEVICE_LOST));
            if pre_query_lost {
                self.report_device_lost("submit");
            }
            (wait_hint, signal_hint)
        } else {
            (None, None)
        };
        let wait_hint_ref = wait_hint
            .as_ref()
            .and_then(|(sem, res)| res.ok().map(|v| (sem, v)));
        let signal_hint_ref = signal_hint
            .as_ref()
            .and_then(|(sem, res)| res.ok().map(|v| (sem, v)));

        // Phase 2 (under `submission`): the submission lock now protects ONLY:
        // 1. atomic fence planning and scheduling (`plan_fences_with_hints` ->
        //    `vkQueueSubmit2` -> `submitted_fences`) so concurrent submits on a
        //    shared timeline fence submit signals in strict ascending order and
        //    never race `destroy_fence` or `signal_fence`;
        // 2. recording queued initial texture transitions (`pending_transitions`)
        //    to run as element 0 of this `vkQueueSubmit2` batch;
        // 3. allocating the contiguous host-timeline value (`next`), submitting
        //    to the externally synchronised queue (`queue_lock`), and
        //    committing the timeline value only after `vkQueueSubmit2` succeeds;
        // 4. moving any per-list cross-path staging buffers to `staging_retired`
        //    so a subsequent `wait_idle` observes them.
        let fence_device_lost = std::cell::Cell::new(false);
        let submit_result: Result<u64, vk::Result> = {
            // Every recorded tile mapping runs before this submission, which
            // may use any of those textures, and a wait for a fence that a bind
            // signals goes to the queue after the bind does. A signal of one
            // waits for the bind's signal (`behind`). The wait for the bind
            // thread is made before `submission` is held.
            let (mut submission, behind) = self.submission_after_binds(
                desc.wait.map(|wait| wait.fence),
                desc.signal.map(|signal| signal.fence),
            )?;
            // Close the TOCTOU window between `verify_lists_still_live` and
            // `vkQueueSubmit2` for buffers without holding `buffers` across the
            // submit: `destroy_buffer` / `destroy_on_unmap` waits on this gate
            // only if it actually races with this window.
            let buf_gate = (!desc.command_lists.is_empty()).then(|| self.buf_submit_gate.enter());
            // A destroy on another thread may have run between the check in
            // phase 1 and this lock. It retires its object against the last
            // committed value, which does not cover this submission, so the
            // object could go while the queue still reads it. A destroy of an
            // object that retires against the timeline holds this lock, so for
            // those a second look here is final. Buffers are guarded across
            // `[verify_lists_still_live .. vkQueueSubmit2]` by `buf_gate` (post-
            // submit GPU lifetime remains the caller's contract), and swapchain
            // images leave `self.textures` under this lock before resize/destroy
            // waits. The look costs three loads unless something was destroyed
            // meanwhile.
            if let Err(err) = self.verify_lists_still_live(guards.as_slice()) {
                drop(buf_gate);
                drop(submission);
                drop(guards);
                return Err(err);
            }
            let (wait, signal) = if has_fences {
                match self.fences_read().plan_fences_with_hints(
                    desc,
                    |semaphore| {
                        unsafe { device.get_semaphore_counter_value(semaphore.raw()) }.map_err(
                            |err| {
                                if err == vk::Result::ERROR_DEVICE_LOST {
                                    fence_device_lost.set(true);
                                }
                                vk_error(err)
                            },
                        )
                    },
                    self.max_fence_step,
                    wait_hint_ref,
                    signal_hint_ref,
                    Arc::ptr_eq,
                ) {
                    Ok(planned) => planned,
                    Err(err) => {
                        drop(buf_gate);
                        drop(submission);
                        drop(guards);
                        if fence_device_lost.get() {
                            self.report_device_lost("submit");
                        }
                        return Err(err);
                    }
                }
            } else {
                (None, None)
            };
            // (#62) Every queued initial transition runs as element 0 of this
            // submission, which may use any of those textures. A recording
            // failure aborts the submit before anything is marked submitted.
            let transition_list = match self.record_transitions(&submission) {
                Ok(list) => list,
                Err(err) => {
                    drop(buf_gate);
                    drop(submission);
                    drop(guards);
                    return Err(err);
                }
            };
            let transition_cmd_info = transition_list
                .map(|list| vk::CommandBufferSubmitInfo::default().command_buffer(list.cmd));
            let mut completed_hint = self.last_completed.load(Ordering::Acquire);
            enum VisibleTail {
                Ring { slot: usize, cmd: vk::CommandBuffer },
                Fallback(VkList),
            }
            let visible_tail = if !desc.command_lists.is_empty() {
                let mut refreshed = completed_hint;
                match submission
                    .visible_ring
                    .select_with_refresh(completed_hint, || {
                        refreshed = self.completed(&submission);
                        refreshed
                    }) {
                    Some((slot, cmd)) => {
                        completed_hint = completed_hint.max(refreshed);
                        Some(VisibleTail::Ring { slot, cmd })
                    }
                    None => {
                        completed_hint = completed_hint.max(refreshed);
                        match self.record_visible_fallback() {
                            Ok(list) => Some(VisibleTail::Fallback(list)),
                            Err(err) => {
                                if let Some(t_list) = transition_list {
                                    self.finish_vk_list(t_list, 0);
                                }
                                drop(buf_gate);
                                drop(submission);
                                drop(guards);
                                return Err(err);
                            }
                        }
                    }
                }
            } else {
                None
            };
            let visible_cmd_info = visible_tail.as_ref().map(|tail| {
                let cmd = match tail {
                    VisibleTail::Ring { cmd, .. } => *cmd,
                    VisibleTail::Fallback(list) => list.cmd,
                };
                vk::CommandBufferSubmitInfo::default().command_buffer(cmd)
            });
            let semaphore_info = |semaphore, value| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .value(value)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            };
            let mut waits_buf = [vk::SemaphoreSubmitInfo::default(); 2];
            let mut waits_len = 0;
            if let Some((semaphore, value)) = &wait {
                waits_buf[waits_len] = semaphore_info(semaphore.raw(), *value);
                waits_len += 1;
            }
            if let (Some(bind), Some(binder)) = (behind, &self.binder) {
                waits_buf[waits_len] = semaphore_info(binder.timeline(), bind);
                waits_len += 1;
            }
            // The host timeline's value is committed only after the submit
            // succeeds; otherwise a later wait for it would never return.
            let value = submission.timeline.next();
            let mut signals_buf = [vk::SemaphoreSubmitInfo::default(); 2];
            let mut signals_len = 0;
            if let Some((semaphore, sig_value)) = &signal {
                signals_buf[signals_len] = semaphore_info(semaphore.raw(), *sig_value);
                signals_len += 1;
            }
            signals_buf[signals_len] = semaphore_info(submission.timeline.semaphore(), value);
            signals_len += 1;
            // A start and an end mark around the lists, where the device writes marks.
            let marked: Option<Vec<vk::CommandBufferSubmitInfo>> = self
                .markers
                .begin(
                    Record {
                        serial: value,
                        lists: desc.command_lists.len(),
                        wait: desc.wait.map(|wait| (wait.fence, wait.value)),
                        signal: desc.signal.map(|signal| (signal.fence, signal.value)),
                    },
                    completed_hint,
                )
                .map(|marks| {
                    let list =
                        |buffer| vk::CommandBufferSubmitInfo::default().command_buffer(buffer);
                    let between =
                        cmd_infos
                            .as_slice()
                            .iter()
                            .enumerate()
                            .flat_map(|(index, info)| {
                                std::iter::once(*info).chain(marks.after(index).map(list))
                            });
                    transition_cmd_info
                        .into_iter()
                        .chain(std::iter::once(list(marks.start())))
                        .chain(between)
                        .chain(visible_cmd_info)
                        .chain(std::iter::once(list(marks.end())))
                        .collect()
                });
            let staged_calls = if self.call_marks.is_on() && !desc.command_lists.is_empty() {
                let mut recorders: Vec<Option<call_marks::ListCallRecorder>> = guards
                    .as_mut_slice()
                    .iter_mut()
                    .map(|guard| guard.call_marks.take())
                    .collect();
                self.call_marks.begin_submit(
                    value,
                    completed_hint,
                    marked.is_some(),
                    &mut recorders,
                )
            } else {
                None
            };
            let mut merged_stack =
                [vk::CommandBufferSubmitInfo::default(); INLINE_MERGED_SUBMIT_CMDS];
            let mut merged_vec: Vec<vk::CommandBufferSubmitInfo> = Vec::new();
            let command_buffer_infos: &[vk::CommandBufferSubmitInfo] =
                if let Some(ref marks_vec) = marked {
                    marks_vec.as_slice()
                } else {
                    let caller = cmd_infos.as_slice();
                    let extra = usize::from(transition_cmd_info.is_some())
                        + usize::from(visible_cmd_info.is_some());
                    let total = caller.len() + extra;
                    if extra == 0 {
                        caller
                    } else if total <= INLINE_MERGED_SUBMIT_CMDS {
                        let mut len = 0;
                        if let Some(t_info) = transition_cmd_info {
                            merged_stack[len] = t_info;
                            len += 1;
                        }
                        merged_stack[len..len + caller.len()].copy_from_slice(caller);
                        len += caller.len();
                        if let Some(v_info) = visible_cmd_info {
                            merged_stack[len] = v_info;
                            len += 1;
                        }
                        &merged_stack[..len]
                    } else {
                        merged_vec.reserve(total);
                        if let Some(t_info) = transition_cmd_info {
                            merged_vec.push(t_info);
                        }
                        merged_vec.extend_from_slice(caller);
                        if let Some(v_info) = visible_cmd_info {
                            merged_vec.push(v_info);
                        }
                        &merged_vec
                    }
                };
            let info = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits_buf[..waits_len])
                .command_buffer_infos(command_buffer_infos)
                .signal_semaphore_infos(&signals_buf[..signals_len]);
            let queue_res = self.queue_submit(info);
            drop(buf_gate);
            match queue_res {
                Ok(()) => {
                    self.commit_timeline(&mut submission, value);
                    if let Some(t_list) = transition_list {
                        self.commit_transitions(&mut submission, t_list, value);
                    }
                    match visible_tail {
                        Some(VisibleTail::Ring { slot, .. }) => {
                            submission.visible_ring.mark_submitted(slot, value);
                        }
                        Some(VisibleTail::Fallback(list)) => {
                            self.finish_vk_list(list, value);
                        }
                        None => {}
                    }
                    if let Some(binder) = &self.binder {
                        binder.submitted_work();
                    }
                    // (RFC 0011 section 6.7) Retire per-list staging while still
                    // holding `submission` so a subsequent `wait_idle` sees it.
                    for guard in guards.as_mut_slice() {
                        if !guard.staging.is_empty() {
                            self.staging_pool.retire_submitted(
                                &self.allocator,
                                value,
                                guard.staging.drain(..),
                            );
                        }
                    }
                    if has_fences {
                        self.fences_write().submitted_fences(desc, value);
                    }
                    Ok(value)
                }
                Err(err) => {
                    if let Some(t_list) = transition_list {
                        self.finish_vk_list(t_list, 0);
                    }
                    if let Some(VisibleTail::Fallback(list)) = visible_tail {
                        self.finish_vk_list(list, 0);
                    }
                    // A lost device may have taken it; its marks are then worth reading.
                    if err != vk::Result::ERROR_DEVICE_LOST {
                        self.markers.cancel(value);
                        if let Some(staged) = staged_calls {
                            let mut restored: Vec<Option<call_marks::ListCallRecorder>> =
                                (0..guards.as_slice().len()).map(|_| None).collect();
                            self.call_marks.cancel_submit(staged, &mut restored);
                            for (guard, rec) in guards.as_mut_slice().iter_mut().zip(restored) {
                                guard.call_marks = rec;
                            }
                        }
                    }
                    Err(err)
                }
            }
        };
        let value = match submit_result {
            Ok(value) => value,
            Err(err) => {
                drop(guards);
                return Err(self.map_vk_error("submit", err));
            }
        };

        // Phase 3 (outside `submission`, still holding per-list `guards`):
        // close lists, which gives their buffers up against this submission,
        // then drop per-list locks.
        for guard in guards.as_mut_slice() {
            let vk_list = std::mem::take(&mut guard.list.payload);
            self.finish_vk_list(vk_list, value);
            guard.list.mark_submitted(value);
            guard.clear_cached_vk_state();
        }
        drop(guards);
        drop(wait_hint);
        drop(signal_hint);

        // Phase 4 (outside all locks): poll completion lock-free, destroy the
        // command pools that have nothing left, and only take
        // `submission` when non-pool retirements are actually due.
        let completed = self.poll_timeline_completed();
        self.reclaim_due_command_pools(completed);
        if self.staging_pool.has_due_retired(completed) {
            self.staging_pool.reclaim(&self.allocator, completed);
        }
        if completed >= self.other_retired_min.load(Ordering::Acquire) {
            let submission = self.submission();
            self.release_due(submission, completed);
        } else {
            // What waits for a bind is not in `other_retired_min`.
            self.release_sparse_due(completed);
        }
        Ok(())
    }

    pub(super) fn wait_fence_now(
        &self,
        fence: FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> GpuResult<()> {
        // Release the registry lock before waiting so another thread can
        // submit the signal, while keeping the `Arc` alive so a concurrent
        // `destroy_fence` cannot destroy the semaphore until the wait returns.
        let semaphore = self.fences_read().fence(fence)?;
        // A wait that may block lets a bind that signals the fence go, and
        // reports one that fails.
        if timeout_ns != Some(0) {
            self.bind_behind_fence(fence)?;
        }
        let semaphores = [semaphore.raw()];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        unsafe {
            self.context
                .device
                .wait_semaphores(&info, timeout_ns.unwrap_or(u64::MAX))
        }
        .map_err(|e| self.map_vk_error("wait_fence", e))
    }

    pub(super) fn wait_idle_now(&self) -> GpuResult<()> {
        // vkDeviceWaitIdle synchronises every queue of the device, so it runs
        // under the queue lock, and under `submission` so no submission is
        // made meanwhile.
        //
        // Fenced binds are work too, held ones included: the bind thread gets
        // those made by now to the queue first, without `submission`.
        let mut queued = None;
        let mut submission = loop {
            let submission = self.submission_after_binds(None, None)?.0;
            let Some(binder) = &self.binder else {
                break submission;
            };
            // What is mapped from here on is concurrent with this call.
            let target = *queued.get_or_insert_with(|| binder.queued());
            if binder.submitted() >= target {
                break submission;
            }
            drop(submission);
            binder
                .wait_submitted(target, binder.failures())
                .map_err(|error| self.map_vk_error("bind_sparse", error))?;
        };
        // (#62) Queued initial transitions are submitted work the wait covers.
        self.flush_transitions(&mut submission)?;
        if let (Some(binder), Some(queued)) = (&self.binder, queued) {
            binder
                .wait_ran(queued)
                .map_err(|error| self.map_vk_error("bind_sparse", error))?;
        }
        if let Err(err) = self.device_idle() {
            drop(submission);
            return Err(self.map_vk_error("wait_idle", err));
        }
        // Every submission is made under this lock, so the wait covered each
        // one up to the last committed value; a submission made after the
        // lock is dropped is newer, and its objects stay retired.
        let completed = submission.timeline.value();
        self.last_completed.fetch_max(completed, Ordering::AcqRel);
        self.release_due(submission, completed);
        Ok(())
    }

    pub(super) fn global_barriers_now(
        &self,
        list: CommandListId,
        barriers: &[GlobalBarrier],
    ) -> GpuResult<()> {
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        // Rows 1 and 2: a stale or unknown list, and one not recording.
        let vk_list = self.recording_live(&entry.list)?;
        let in_pass = entry.list.in_pass();
        let kind = entry.list.kind;
        // Rows 3-6, whole slice first: nothing is recorded on a refusal.
        let plan = plan_global_barriers(kind, in_pass, barriers)?;
        // An empty slice and a call of no-ops record nothing. No resource
        // changes state: this is never a layout transition, and the list
        // remembers no resource.
        if plan.is_empty() {
            return Ok(());
        }
        let memory: Vec<_> = plan
            .iter()
            .map(|d| memory_barrier(d.src_stage, d.src_access, d.dst_stage, d.dst_access))
            .collect();
        unsafe {
            device.cmd_pipeline_barrier2(
                vk_list.cmd,
                &vk::DependencyInfo::default().memory_barriers(&memory),
            )
        };
        if plan
            .iter()
            .any(|d| covers_attachment_sync(d.src_stage, d.src_access, d.dst_stage, d.dst_access))
        {
            entry.attachments_dirty = false;
        }
        entry
            .list
            .note_recorded_bytes((memory.len() as u64).saturating_mul(CMD_BARRIER_BYTES));
        Ok(())
    }

    pub(super) fn resolve_texture_now(
        &self,
        list: CommandListId,
        resolve: &TextureResolve,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_graphics() {
            return Err(WRONG_KIND);
        }
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let textures = self.textures_read();
        let region = check_texture_resolve(resolve, &self.features.a8, |id| textures.desc(id))?;
        let src = textures.get(resolve.src.texture)?.payload.image;
        let dst = textures.get(resolve.dst.texture)?.payload.image;
        unsafe {
            self.context.device.cmd_resolve_image(
                vk_list.cmd,
                src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        let used = [resolve.src.texture.into(), resolve.dst.texture.into()];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn fill_buffer_now(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let buffers = self.buffers_read();
        check_fill_buffer(fill, |id| buffers.desc(id))?;
        let buffer = buffers.payload(fill.buffer)?.buffer;
        unsafe {
            self.context.device.cmd_fill_buffer(
                vk_list.cmd,
                buffer,
                fill.offset,
                fill.size,
                fill.data,
            );
        }
        let used = [fill.buffer.into()];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn clear_color_texture_now(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if !entry.list.kind.allows_clears() {
            return Err(WRONG_KIND);
        }
        if entry.list.in_pass() {
            return Err(TRANSFER_IN_PASS);
        }
        let textures = self.textures_read();
        let (range, vk_color) =
            check_clear_color_texture(texture, subresource, color, &self.features.a8, |id| {
                textures.desc(id)
            })?;
        let image = textures.get(texture)?.payload.image;
        unsafe {
            self.context.device.cmd_clear_color_image(
                vk_list.cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk_color,
                &[range],
            );
        }
        let used = [texture.into()];
        entry.list.uses(&used);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }
}
