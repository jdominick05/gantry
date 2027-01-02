//! Lock accessors, invalidation epochs, recording table guards, and the
//! generational [`BufferTable`] for [`VkHost`].

use std::collections::btree_map::Entry as MapEntry;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use gantry_host_api::handle::{BufferId, CommandListId, CommandListTag};
use gantry_host_api::resource::{BufferDesc, HostToken, MappedRange};
use gantry_host_api::{GpuError, GpuResult};

use super::commands::{Fences, List, Registry, Used};
use super::heaps::{range_live, Heaps};
use super::pipelines::{TextureSet, VkPipeline};
use super::placed::VkBuffer;
use super::present::VkSwapchain;
use super::queries::Queries;
use super::roots::Roots;
use super::swapchain::Swapchains;
use super::textures::TextureTable;
use super::{
    OwnedSemaphore, SignaturePayload, Submission, VkHost, VkList, VkListEntry, VkTexture, VkView,
};
use crate::resources::Buffer;

/// Generational buffer ids and the mapping state behind them.
///
/// Generic over the payload so the whole lifecycle - stale ids, one window per
/// buffer, the host token on every unmap, deferred release of a buffer
/// destroyed while mapped - is unit-tested without a device. `VkHost` stores
/// [`Buffer`]s; every method that returns a payload hands it back for the
/// caller to release outside the lock.
pub(crate) struct BufferTable<T> {
    token: HostToken,
    pub(super) slots: Vec<Slot<T>>,
    free_slots: Vec<u32>,
    pub(super) by_address: BTreeMap<u64, Vec<BufferId>>,
}

pub(super) struct Slot<T> {
    pub(super) generation: u32,
    entry: Option<Entry<T>>,
}

pub(super) struct Entry<T> {
    pub(super) desc: BufferDesc,
    payload: T,
    gpu_address: u64,
    /// Host address of byte 0, kept only for a host-visible class.
    host_base: Option<u64>,
    /// The live window as `(offset, len)`.
    mapped: Option<(u64, u64)>,
    /// Set by a destroy while mapped; the unmap releases the payload, so the
    /// window never points at freed memory.
    destroy_on_unmap: bool,
}

impl<T> BufferTable<T> {
    pub(crate) fn new(token: HostToken) -> Self {
        Self {
            token,
            slots: Vec::new(),
            free_slots: Vec::new(),
            by_address: BTreeMap::new(),
        }
    }

    /// The token every range from [`BufferTable::map`] must carry.
    pub(crate) fn token(&self) -> HostToken {
        self.token
    }

    /// Store a buffer and mint its id. A free slot is reused with the next
    /// generation; a slot whose generation reached `u32::MAX` is never reused,
    /// so a stale id can never alias a later buffer.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn insert(
        &mut self,
        desc: BufferDesc,
        host_base: Option<u64>,
        payload: T,
    ) -> BufferId {
        self.insert_with_address(desc, host_base, 0, payload)
    }

    /// Store a buffer along with its GPU device address and mint its id.
    pub(crate) fn insert_with_address(
        &mut self,
        desc: BufferDesc,
        host_base: Option<u64>,
        gpu_address: u64,
        payload: T,
    ) -> BufferId {
        let entry = Entry {
            desc,
            payload,
            gpu_address,
            host_base: host_base.filter(|_| desc.memory.is_host_visible()),
            mapped: None,
            destroy_on_unmap: false,
        };
        let id = match self.free_slots.pop() {
            Some(index) => {
                let slot = &mut self.slots[index as usize];
                debug_assert!(slot.entry.is_none() && slot.generation < u32::MAX);
                slot.generation += 1;
                slot.entry = Some(entry);
                BufferId::new(index, slot.generation)
            }
            None => {
                let index =
                    u32::try_from(self.slots.len()).expect("buffer table capacity overflow");
                self.slots.push(Slot {
                    generation: 0,
                    entry: Some(entry),
                });
                BufferId::new(index, 0)
            }
        };
        if gpu_address != 0 {
            self.by_address.entry(gpu_address).or_default().push(id);
        }
        id
    }

    /// Resolve a GPU device address back to `(id, offset, desc)` when it lies
    /// inside a live buffer.
    ///
    /// Walks bases at or below `address` from nearest to furthest so a smaller
    /// nested placed buffer never shadows a larger outer buffer past the nested
    /// buffer's end, and aliased buffers sharing one base coexist.
    pub(crate) fn resolve_address(&self, address: u64) -> Option<(BufferId, u64, BufferDesc)> {
        if address == 0 {
            return None;
        }
        for (&base, ids) in self.by_address.range(..=address).rev() {
            let offset = address - base;
            for &id in ids {
                if let Ok(entry) = self.entry(id) {
                    if offset < entry.desc.size {
                        return Some((id, offset, entry.desc));
                    }
                }
            }
        }
        None
    }

    pub(super) fn entry(&self, id: BufferId) -> GpuResult<&Entry<T>> {
        let slot = self
            .slots
            .get(id.index() as usize)
            .filter(|slot| slot.generation == id.generation())
            .ok_or(GpuError::InvalidHandle)?;
        slot.entry.as_ref().ok_or(GpuError::InvalidHandle)
    }

    fn entry_mut(&mut self, id: BufferId) -> GpuResult<&mut Entry<T>> {
        let slot = self
            .slots
            .get_mut(id.index() as usize)
            .filter(|slot| slot.generation == id.generation())
            .ok_or(GpuError::InvalidHandle)?;
        slot.entry.as_mut().ok_or(GpuError::InvalidHandle)
    }

    pub(crate) fn desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        Ok(self.entry(id)?.desc)
    }

    pub(crate) fn payload(&self, id: BufferId) -> GpuResult<&T> {
        Ok(&self.entry(id)?.payload)
    }

    /// Return the persistently-mapped CPU base pointer for a host-visible
    /// buffer without consuming the exclusive `map_buffer` window slot.
    pub(crate) fn host_ptr(&self, id: BufferId) -> GpuResult<*mut u8> {
        let entry = self.entry(id)?;
        if !entry.desc.memory.is_host_visible() {
            return Err(GpuError::Unsupported("device-local memory is not mappable"));
        }
        let base = entry
            .host_base
            .ok_or(GpuError::Unsupported("host-visible memory"))?;
        Ok(base as *mut u8)
    }

    /// Open the one window of a host-visible buffer and return the host
    /// address of its first byte.
    pub(crate) fn map(&mut self, id: BufferId, offset: u64, size: u64) -> GpuResult<u64> {
        if size == 0 {
            return Err(GpuError::InvalidArgument("zero-size mapping"));
        }
        let entry = self.entry_mut(id)?;
        if !entry.desc.memory.is_host_visible() {
            return Err(GpuError::Unsupported("device-local memory is not mappable"));
        }
        let end = offset.checked_add(size).ok_or(GpuError::OutOfRange)?;
        if end > entry.desc.size {
            return Err(GpuError::OutOfRange);
        }
        if entry.mapped.is_some() {
            return Err(GpuError::InvalidArgument("buffer is already mapped"));
        }
        let base = entry
            .host_base
            .ok_or(GpuError::Unsupported("host-visible memory"))?;
        let address = base.checked_add(offset).ok_or(GpuError::OutOfRange)?;
        entry.mapped = Some((offset, size));
        Ok(address)
    }

    /// Roll back a mapping opened by [`Self::map`] when a post-map device call
    /// (such as `vkInvalidateMappedMemoryRanges`) fails before returning a
    /// `MappedRange`.
    pub(crate) fn cancel_map(&mut self, id: BufferId) {
        if let Ok(entry) = self.entry_mut(id) {
            entry.mapped = None;
        }
    }

    /// Close the window `range` names. A range with another host's token, a
    /// stale id or a different window is ignored. Returns the payload when a
    /// destroy was waiting for this unmap.
    pub(crate) fn unmap(&mut self, range: &MappedRange<'_>) -> Option<T> {
        if range.host() != self.token {
            return None;
        }
        let id = range.buffer();
        let entry = self.entry_mut(id).ok()?;
        if entry.mapped != Some((range.offset(), range.len())) {
            return None;
        }
        entry.mapped = None;
        if entry.destroy_on_unmap {
            self.take(id)
        } else {
            None
        }
    }

    /// Destroy `id`: return its payload to release now, or `None` when the id
    /// is unknown, already destroyed, or mapped (the unmap releases it).
    pub(crate) fn destroy(&mut self, id: BufferId) -> Option<T> {
        let entry = self.entry_mut(id).ok()?;
        if entry.mapped.is_some() {
            entry.destroy_on_unmap = true;
            return None;
        }
        self.take(id)
    }

    fn take(&mut self, id: BufferId) -> Option<T> {
        let slot = self.slots.get_mut(id.index() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }
        let entry = slot.entry.take()?;
        if slot.generation < u32::MAX {
            self.free_slots.push(id.index());
        }
        if entry.gpu_address != 0 {
            if let MapEntry::Occupied(mut occupied) = self.by_address.entry(entry.gpu_address) {
                occupied.get_mut().retain(|&candidate| candidate != id);
                if occupied.get().is_empty() {
                    occupied.remove();
                }
            }
        }
        Some(entry.payload)
    }

    /// Every payload still stored, mapped or not, for the host's teardown.
    pub(crate) fn drain(&mut self) -> Vec<T> {
        self.by_address.clear();
        self.free_slots.clear();
        let mut drained = Vec::new();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = slot.entry.take() {
                drained.push(entry.payload);
            }
            if slot.generation < u32::MAX {
                self.free_slots.push(index as u32);
            }
        }
        drained
    }
}

pub(super) fn lock_list(entry: &Mutex<VkListEntry>) -> MutexGuard<'_, VkListEntry> {
    entry.lock().unwrap_or_else(|poison| poison.into_inner())
}

pub(super) fn lock_list_live(entry: &Mutex<VkListEntry>) -> GpuResult<MutexGuard<'_, VkListEntry>> {
    let guard = lock_list(entry);
    if guard.destroyed {
        return Err(GpuError::InvalidHandle);
    }
    Ok(guard)
}

pub(super) fn write_set(set: &Mutex<TextureSet>) -> MutexGuard<'_, TextureSet> {
    set.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Shared read locks on all resource registries, acquired in strict ascending
/// order (Levels 4 -> 5 -> 6 -> 7 -> 8) so no resource can die between a
/// list's liveness check and its recording, while allowing all worker threads
/// to record into distinct command lists concurrently.
pub(super) struct RecordTables<'a> {
    roots: RwLockReadGuard<'a, Roots<SignaturePayload, VkPipeline>>,
    heaps: RwLockReadGuard<'a, Heaps<Buffer>>,
    queries: RwLockReadGuard<'a, Queries<vk::QueryPool>>,
    buffers: RwLockReadGuard<'a, BufferTable<VkBuffer>>,
    textures: RwLockReadGuard<'a, TextureTable<VkTexture, VkView>>,
    pub(super) epochs: (u64, u64, u64),
}

impl RecordTables<'_> {
    pub(super) fn live(&self, used: Used) -> bool {
        let roots = &*self.roots;
        match used {
            Used::Buffer(buffer) => self.buffers.desc(buffer).is_ok(),
            Used::Texture(texture) => self.textures.desc(texture).is_ok(),
            Used::View(view) => self.textures.view_texture(view).is_ok(),
            Used::Signature(signature) => roots.signatures.get(signature).is_ok(),
            Used::Graphics(pipeline) => roots.graphics.get(pipeline).is_ok(),
            Used::Compute(pipeline) => roots.compute.get(pipeline).is_ok(),
            // (#177) The range's current records, not the ones it was bound
            // with: the shader reads the heap when the list runs.
            Used::Range(range) => range_live(&self.heaps, &range, |view| {
                self.textures.view_texture(view).is_ok()
            }),
            Used::Heap(heap) => self.heaps.get(heap).is_ok(),
            Used::QueryHeap(heap) => self.queries.is_live(heap),
        }
    }

    /// The payload of a recording list whose recorded resources all live.
    pub(super) fn recording(&self, list: &List<VkList>) -> GpuResult<VkList> {
        list.recording_at(self.epochs, |used| self.live(used))
    }
}

impl VkHost {
    pub(super) fn submission(&self) -> MutexGuard<'_, Submission> {
        self.submission
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn fences_read(&self) -> RwLockReadGuard<'_, Fences<Arc<OwnedSemaphore>>> {
        self.fences
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn fences_write(&self) -> RwLockWriteGuard<'_, Fences<Arc<OwnedSemaphore>>> {
        self.fences
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn swapchains_read(
        &self,
    ) -> RwLockReadGuard<'_, Swapchains<VkSwapchain, vk::Semaphore>> {
        self.swapchains
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn swapchains_write(
        &self,
    ) -> RwLockWriteGuard<'_, Swapchains<VkSwapchain, vk::Semaphore>> {
        self.swapchains
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// `vkQueueSubmit2` on the host's queue, which is externally
    /// synchronised by `queue_lock`. The caller holds `submission` when the
    /// submit carries a host-timeline value, so those reach the queue in order.
    pub(super) fn queue_submit(&self, info: vk::SubmitInfo2<'_>) -> Result<(), vk::Result> {
        // A sparse bind is not ordered with submissions by the queue, so this
        // one waits for the last ordered bind until the GPU is seen past it.
        let ordered = self.binder.as_ref().and_then(|binder| {
            let value = binder.ordered_submitted();
            if value <= self.bind_completed.load(Ordering::Acquire) {
                return None;
            }
            let completed = self.poll_bind_completed(binder);
            self.bind_completed.fetch_max(completed, Ordering::AcqRel);
            (value > completed).then_some((binder.timeline(), value))
        });
        let mut waits = Vec::new();
        if let Some((timeline, value)) = ordered {
            if info.wait_semaphore_info_count > 0 {
                // SAFETY: the builder set the pointer and count from a slice
                // that outlives `info`.
                waits.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(
                        info.p_wait_semaphore_infos,
                        info.wait_semaphore_info_count as usize,
                    )
                });
            }
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(timeline)
                    .value(value)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let mut info: vk::SubmitInfo2<'_> = info;
        if !waits.is_empty() {
            info = info.wait_semaphore_infos(&waits);
        }
        let _queue = self
            .queue_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        unsafe {
            self.context
                .device
                .queue_submit2(self.context.queue, &[info], vk::Fence::null())
        }
    }

    /// `vkDeviceWaitIdle`, which needs every queue externally synchronised,
    /// under `queue_lock` and the bind queue's.
    pub(super) fn device_idle(&self) -> Result<(), vk::Result> {
        let _queue = self
            .queue_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let _bind_queue = self
            .binder
            .as_ref()
            .map(|binder| binder.queue_lock())
            .filter(|lock| !Arc::ptr_eq(lock, &self.queue_lock))
            .map(|lock| lock.lock().unwrap_or_else(|poison| poison.into_inner()));
        unsafe { self.context.device.device_wait_idle() }
    }

    pub(super) fn lists_read(
        &self,
    ) -> RwLockReadGuard<'_, Registry<CommandListTag, Arc<Mutex<VkListEntry>>>> {
        self.lists
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn lists_write(
        &self,
    ) -> RwLockWriteGuard<'_, Registry<CommandListTag, Arc<Mutex<VkListEntry>>>> {
        self.lists
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn list_entry(&self, list: CommandListId) -> GpuResult<Arc<Mutex<VkListEntry>>> {
        self.lists_read().get(list).cloned()
    }

    pub(super) fn note_other_retired(&self, value: u64) {
        self.other_retired_min.fetch_min(value, Ordering::SeqCst);
    }

    pub(super) fn is_device_lost(&self) -> bool {
        self.loss.is_lost()
    }

    /// Commit `value` to `submission.timeline` and publish it to the lock-free
    /// `last_submitted` atomic for device-loss diagnostics.
    pub(super) fn commit_timeline(&self, submission: &mut Submission, value: u64) {
        submission.timeline.commit(value);
        self.last_submitted.store(value, Ordering::Release);
        self.allocator.retired().note_submitted(value);
        if let Some(report) = &self.context.address_report {
            report.log().note_submitted(value);
        }
    }

    /// Query the sparse bind timeline's completed value and report device loss
    /// if the semaphore counter query returns `VK_ERROR_DEVICE_LOST`.
    pub(super) fn poll_bind_completed(&self, binder: &super::binder::Binder) -> u64 {
        match binder.poll_completed() {
            Ok(completed) => completed,
            Err(err) => {
                if err == vk::Result::ERROR_DEVICE_LOST {
                    self.report_device_lost("bind_timeline");
                }
                0
            }
        }
    }

    pub(super) fn roots_read(&self) -> RwLockReadGuard<'_, Roots<SignaturePayload, VkPipeline>> {
        self.roots
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn roots_write(&self) -> RwLockWriteGuard<'_, Roots<SignaturePayload, VkPipeline>> {
        self.roots
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn heaps_read(&self) -> RwLockReadGuard<'_, Heaps<Buffer>> {
        self.heaps
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn heaps_write(&self) -> RwLockWriteGuard<'_, Heaps<Buffer>> {
        self.heaps
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn queries_read(&self) -> RwLockReadGuard<'_, Queries<vk::QueryPool>> {
        self.queries
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn queries_write(&self) -> RwLockWriteGuard<'_, Queries<vk::QueryPool>> {
        self.queries
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn buffers_read(&self) -> RwLockReadGuard<'_, BufferTable<VkBuffer>> {
        self.buffers
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn buffers_write(&self) -> RwLockWriteGuard<'_, BufferTable<VkBuffer>> {
        self.buffers
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn textures_read(&self) -> RwLockReadGuard<'_, TextureTable<VkTexture, VkView>> {
        self.textures
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    pub(super) fn textures_write(&self) -> RwLockWriteGuard<'_, TextureTable<VkTexture, VkView>> {
        self.textures
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Bump `destroy_epoch` by 2 (always odd, never 0) while holding the write
    /// lock that removed the object so any subsequent `read_tables()` observes it.
    pub(super) fn bump_destroy_epoch(&self) {
        self.destroy_epoch
            .fetch_add(2, std::sync::atomic::Ordering::Release);
    }

    /// Bump `buf_destroy_epoch` by 2 (always odd, never 0) while holding
    /// `buffers.write()` when a buffer is destroyed. Uses `SeqCst` to pair
    /// with `SubmitBufferGate` so no buffer release overlaps an active submit.
    pub(super) fn bump_buf_destroy_epoch(&self) {
        self.buf_destroy_epoch
            .fetch_add(2, std::sync::atomic::Ordering::SeqCst);
    }

    /// Bump `range_epoch` by 2 (always odd, never 0) when `copy_descriptors`
    /// has mutated descriptor slots, while still holding what it wrote under:
    /// `heaps.write()`, or `heaps.read()` with the slots' record blocks, so a
    /// check that reads the new epoch also reads the new records.
    pub(super) fn bump_range_epoch(&self) {
        self.range_epoch
            .fetch_add(2, std::sync::atomic::Ordering::Release);
    }

    /// Verify `list` is recording and live. Fast path takes ZERO table locks
    /// when no relevant epoch changed since last check; if only
    /// `buf_destroy_epoch` moved, takes only `buffers_read()` and verifies only
    /// `Used::Buffer` entries; if only `range_epoch` moved, takes only
    /// `heaps_read()` + `textures_read()` and verifies only `Used::Range`.
    #[inline]
    pub(super) fn recording_live(&self, list: &List<VkList>) -> GpuResult<VkList> {
        let epochs = (
            self.destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.buf_destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
        );
        if let Some(vk_list) = list.is_recording_fast(epochs) {
            return Ok(vk_list);
        }
        if list.only_buffers_stale(epochs) {
            let buffers = self.buffers_read();
            let buf_epochs = (
                self.destroy_epoch
                    .load(std::sync::atomic::Ordering::Acquire),
                self.buf_destroy_epoch
                    .load(std::sync::atomic::Ordering::Acquire),
                self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
            );
            if let Some(res) =
                list.verify_buffers_only(buf_epochs, |buffer| buffers.desc(buffer).is_ok())
            {
                return res;
            }
        }
        if list.only_ranges_stale(epochs) {
            let heaps = self.heaps_read();
            let textures = self.textures_read();
            let range_epochs = (
                self.destroy_epoch
                    .load(std::sync::atomic::Ordering::Acquire),
                self.buf_destroy_epoch
                    .load(std::sync::atomic::Ordering::Acquire),
                self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
            );
            if let Some(res) = list.verify_ranges_only(range_epochs, |range| {
                range_live(&heaps, range, |view| textures.view_texture(view).is_ok())
            }) {
                return res;
            }
        }
        self.read_tables().recording(list)
    }

    /// Acquire shared read locks on all resource registries in strict ascending
    /// order (Levels 4 -> 5 -> 6 -> 7 -> 8) and capture the invalidation epochs.
    /// Zero contention between concurrent recording workers on distinct lists.
    pub(super) fn read_tables(&self) -> RecordTables<'_> {
        let roots = self.roots_read();
        let heaps = self.heaps_read();
        let queries = self.queries_read();
        let buffers = self.buffers_read();
        let textures = self.textures_read();
        let epochs = (
            self.destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.buf_destroy_epoch
                .load(std::sync::atomic::Ordering::Acquire),
            self.range_epoch.load(std::sync::atomic::Ordering::Acquire),
        );
        RecordTables {
            roots,
            heaps,
            queries,
            buffers,
            textures,
            epochs,
        }
    }

    /// Lock-free query of the host-timeline value the GPU has finished.
    /// Per Vulkan spec, `vkGetSemaphoreCounterValue` needs no external
    /// synchronization on the semaphore.
    pub(super) fn poll_timeline_completed(&self) -> u64 {
        let observed = match unsafe {
            self.context
                .device
                .get_semaphore_counter_value(self.timeline_semaphore)
        } {
            Ok(value) => value,
            Err(err) => {
                if err == vk::Result::ERROR_DEVICE_LOST {
                    self.report_device_lost("timeline");
                }
                0
            }
        };
        let prev = self.last_completed.fetch_max(observed, Ordering::AcqRel);
        prev.max(observed)
    }

    /// The host-timeline value the GPU has finished, or 0 when the device
    /// cannot say; a 0 only keeps a retired object waiting longer.
    pub(super) fn completed(&self, submission: &Submission) -> u64 {
        let observed = match submission.timeline.completed(&self.context.device) {
            Ok(value) => value,
            Err(err) => {
                if err.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST) {
                    self.report_device_lost("timeline");
                }
                0
            }
        };
        let prev = self.last_completed.fetch_max(observed, Ordering::AcqRel);
        prev.max(observed)
    }
}
