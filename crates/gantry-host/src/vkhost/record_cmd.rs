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
use super::commands::{
    check_barriers_with_separate, check_copy, check_fill_buffer, Begin, Checked, List, ListState,
    Retired, SignalPath, Used, WRONG_KIND,
};
use super::device::{allocation_error, vk_error};
use super::draws::{PASS_STILL_OPEN, TRANSFER_IN_PASS};
use super::execution::plan as plan_global_barriers;
use super::swapchain::presentable;
use super::textures::{
    block_staging_plan, check_buffer_texture_copy, check_clear_color_texture, check_texture_copy,
    check_texture_resolve,
};
use super::{
    begin_recording, lock_list, lock_list_live, record_visible, OwnedSemaphore, VkHost, VkListEntry,
};
use crate::barriers::Barriers;
use crate::command::record_buffer_copy;
use crate::resources::MemoryKind;
use crate::sync::{barrier as memory_barrier, timeline_semaphore};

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
        Ok(())
    }

    pub(super) fn create_command_list_now(
        &self,
        kind: CommandListKind,
    ) -> GpuResult<CommandListId> {
        // Every kind records barriers and copies; the kind decides which
        // pipelines it binds and whether it takes root bindings.
        let vk_list = self.create_vk_list()?;
        let entry = Arc::new(Mutex::new(VkListEntry {
            list: List::new(vk_list, kind),
            staging: Vec::new(),
            destroyed: false,
        }));
        Ok(self.lists_write().insert(entry))
    }

    pub(super) fn destroy_command_list_now(&self, list: CommandListId) {
        let mut submission = self.submission();
        let removed = self.lists_write().remove(list);
        let (released, stale) = match removed {
            Some(entry_arc) => {
                let mut entry = lock_list(&entry_arc);
                entry.destroyed = true;
                let stale = std::mem::take(&mut entry.staging);
                let submitted = entry.list.submitted;
                let completed = if submitted == 0 {
                    0
                } else {
                    let cached = self.last_completed.load(Ordering::Acquire);
                    if submitted <= cached {
                        cached
                    } else {
                        self.completed(&submission)
                    }
                };
                let released = if submitted > completed {
                    submission
                        .commands
                        .retire(submitted, Retired::List(entry.list.payload));
                    None
                } else {
                    Some(entry.list.payload)
                };
                (released, stale)
            }
            None => (None, Vec::new()),
        };
        drop(submission);
        for buffer in stale {
            self.allocator.destroy_buffer(buffer);
        }
        if let Some(list) = released {
            self.release(Retired::List(list));
        }
    }

    pub(super) fn begin_command_list_now(&self, list: CommandListId) -> GpuResult<()> {
        // Never blocks: a pool its last submission may still read is neither
        // reset nor destroyed here. Runs outside `self.submission()` so
        // concurrent recording threads never contend with queue submit/present.
        let device = &self.context.device;
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        let submitted = entry.list.submitted;
        let completed = if submitted == 0 {
            0
        } else {
            let cached = self.last_completed.load(Ordering::Acquire);
            if submitted <= cached {
                cached
            } else {
                self.poll_timeline_completed()
            }
        };
        let fresh = match entry.list.to_begin(completed)? {
            Begin::Reuse(vk_list) => {
                unsafe {
                    device.reset_command_pool(vk_list.pool, vk::CommandPoolResetFlags::empty())
                }
                .map_err(vk_error)?;
                begin_recording(device, vk_list.cmd)?;
                None
            }
            // `begun` retires the old pool against that submission.
            Begin::Fresh => {
                let vk_list = self.create_vk_list()?;
                if let Err(error) = begin_recording(device, vk_list.cmd) {
                    // Never submitted, so it can go at once.
                    self.release(Retired::List(vk_list));
                    return Err(error);
                }
                Some(vk_list)
            }
        };
        let retire = entry.list.begun(fresh);
        // The new recording discards the old one's, which no submission ran.
        let stale = std::mem::take(&mut entry.staging);
        drop(entry);
        if let Some((submitted, old)) = retire {
            self.submission()
                .commands
                .retire(submitted, Retired::List(old));
        }
        for buffer in stale {
            self.allocator.destroy_buffer(buffer);
        }
        Ok(())
    }

    pub(super) fn end_command_list_now(&self, list: CommandListId) -> GpuResult<()> {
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
        // A fence wait then orders a readback map or the next list with no
        // barrier of the caller's.
        record_visible(device, vk_list.cmd);
        let ended = unsafe { device.end_command_buffer(vk_list.cmd) };
        entry.list.ended(ended.is_ok());
        ended.map_err(vk_error)
    }

    pub(super) fn reset_command_list_now(&self, list: CommandListId) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = lock_list_live(&entry_arc)?;
        entry.list.reset();
        // The discarded recording was never submitted.
        let stale = std::mem::take(&mut entry.staging);
        drop(entry);
        for buffer in stale {
            self.allocator.destroy_buffer(buffer);
        }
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
        let checked = check_barriers_with_separate(
            barriers,
            |buffer| buffers.as_ref().expect("buffer guard").desc(buffer),
            |texture| textures.as_ref().expect("texture guard").desc(texture),
            self.context.features.separate_depth_stencil_layouts,
        )?;
        // Without dynamic-rendering local read, Vulkan allows no barrier
        // inside a rendering instance; an empty batch records nothing.
        if !checked.is_empty() && entry.list.in_pass() {
            return Err(GpuError::Unsupported("barrier inside a render pass"));
        }
        // One vkCmdPipelineBarrier2 with repeated transitions merged, split
        // only where a texture window overlaps a different queued one, so the
        // batch keeps D3D12's in-order meaning; an empty batch records
        // nothing.
        let mut batch = Barriers::new();
        for barrier in &checked {
            match *barrier {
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
                        batch.record(device, vk_list.cmd);
                    }
                    let (window, before) = (texture.window, texture.before);
                    batch.transition_window(image, texture.aspect, window, before, texture.after);
                }
            }
        }
        batch.record(device, vk_list.cmd);
        let used: Vec<Used> = checked.iter().map(Checked::used).collect();
        entry.list.uses(&used);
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
            let staging = self
                .allocator
                .create_staging_buffer(
                    plan.size,
                    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                    MemoryKind::Device,
                )
                .map_err(|error| allocation_error(&error))?;
            let (out, back): (Vec<_>, Vec<_>) = plan.regions.into_iter().unzip();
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
        } else {
            unsafe {
                device.cmd_copy_image(vk_list.cmd, src, src_layout, dst, dst_layout, &regions)
            };
        }
        let used = [copy.src.texture.into(), copy.dst.texture.into()];
        entry.list.uses(&used);
        Ok(())
    }

    pub(super) fn create_fence_now(&self, initial_value: u64) -> GpuResult<FenceId> {
        let semaphore =
            timeline_semaphore(&self.context.device, initial_value).map_err(vk_error)?;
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
                        submission.timeline.commit(timeline_value);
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
        let released = submission.commands.release_fence(removed, completed);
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
        let mut submission = self.submission();
        let arcs: Vec<(CommandListId, Arc<Mutex<VkListEntry>>)> = {
            let lists = self.lists_read();
            desc.command_lists
                .iter()
                .map(|&id| Ok((id, Arc::clone(lists.get(id)?))))
                .collect::<GpuResult<_>>()?
        };
        let mut lock_order: Vec<usize> = (0..arcs.len()).collect();
        lock_order.sort_unstable_by_key(|&i| arcs[i].0.index());
        let mut guards_by_pos: Vec<Option<MutexGuard<'_, VkListEntry>>> =
            (0..arcs.len()).map(|_| None).collect();
        for pos in lock_order {
            guards_by_pos[pos] = Some(lock_list(&arcs[pos].1));
        }
        let mut guards: Vec<MutexGuard<'_, VkListEntry>> = guards_by_pos
            .into_iter()
            .map(|g| g.expect("every list locked"))
            .collect();
        let tables = self.read_tables();
        let mut plan_lists = Vec::with_capacity(guards.len());
        for guard in &guards {
            if guard.list.state != ListState::Ready {
                return Err(GpuError::InvalidArgument("command list is not closed"));
            }
            guard
                .list
                .verify_used(tables.epochs, |used| tables.live(used))?;
            plan_lists.push(guard.list.payload);
        }
        let (wait, signal) = self.fences_read().plan_fences(
            desc,
            |semaphore| {
                unsafe { device.get_semaphore_counter_value(semaphore.raw()) }.map_err(vk_error)
            },
            self.max_fence_step,
        )?;
        drop(tables);
        // A wait for a fence that a bind signals goes to the queue after the
        // bind does. A signal of one waits for the bind's signal.
        if let Some(wait) = desc.wait {
            self.bind_behind_fence(wait.fence)?;
        }
        let behind = match desc.signal {
            Some(signal) => self.bind_behind_fence(signal.fence)?,
            None => None,
        };
        // (#62) Every queued initial transition runs before this submission,
        // which may use any of those textures. A failure aborts the submit
        // before anything is marked submitted.
        self.flush_transitions(&mut submission)?;
        let semaphore_info = |semaphore, value| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        };
        let mut waits: Vec<_> = wait
            .iter()
            .map(|(semaphore, value)| semaphore_info(semaphore.raw(), *value))
            .collect();
        if let (Some(bind), Some(binder)) = (behind, &self.binder) {
            waits.push(semaphore_info(binder.timeline(), bind));
        }
        // The host timeline's value is committed only after the submit
        // succeeds; otherwise a later wait for it would never return.
        let value = submission.timeline.next();
        let mut signals: Vec<_> = signal
            .iter()
            .map(|(semaphore, value)| semaphore_info(semaphore.raw(), *value))
            .collect();
        signals.push(semaphore_info(submission.timeline.semaphore(), value));
        let lists: Vec<_> = plan_lists
            .iter()
            .map(|list| vk::CommandBufferSubmitInfo::default().command_buffer(list.cmd))
            .collect();
        let info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&lists)
            .signal_semaphore_infos(&signals);
        if let Err(err) = self.queue_submit(info) {
            return Err(self.map_vk_error("submit", err));
        }
        submission.timeline.commit(value);
        if let Some(binder) = &self.binder {
            binder.submitted_work();
        }
        // (RFC 0011 section 6.7) Mark submitted and retire per-list staging.
        for guard in &mut guards {
            guard.list.mark_submitted(value);
            submission
                .staging_retired
                .extend(guard.staging.drain(..).map(|buffer| (value, buffer)));
        }
        drop(guards);
        self.fences_write().submitted_fences(desc, value);
        let completed = self.completed(&submission);
        self.release_due(submission, completed);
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
        let mut submission = self.submission();
        // (#62) Queued initial transitions are submitted work the wait covers.
        self.flush_transitions(&mut submission)?;
        // Fenced binds are work too, held ones included.
        if let Some(binder) = &self.binder {
            let queued = binder.queued();
            binder
                .wait_submitted(queued, binder.failures())
                .and_then(|()| binder.wait_ran(queued))
                .map_err(|error| self.map_vk_error("bind_sparse", error))?;
        }
        if let Err(err) = self.device_idle() {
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
        let entry = lock_list_live(&entry_arc)?;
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
        if entry.list.kind != CommandListKind::Graphics {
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
        if entry.list.kind == CommandListKind::Copy {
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
        Ok(())
    }
}
