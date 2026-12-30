//! Query heaps, timestamps, and active-query scope tracking for `VkHost`.
//!
//! Device-free validation and retirement live here so every rule can be
//! unit-tested without a Vulkan device, matching [`super::heaps`] and
//! [`super::draws`].

use gantry_host_api::handle::QueryHeapTag;
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::BufferDesc;
use gantry_host_api::{BufferId, GpuError, GpuResult, QueryHeapId};

use super::commands::Registry;
use super::pool_cache::CMD_BASE_BYTES;
use super::reclaim::AllocError;

/// One query heap stored in [`Queries`].
pub(crate) struct QueryHeapEntry<Q> {
    pub(crate) desc: QueryHeapDesc,
    pub(crate) payload: Q,
}

/// An occlusion query currently open on a graphics command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ActiveQuery {
    pub(crate) heap: QueryHeapId,
    pub(crate) index: u32,
    /// `true` when `begin_query` ran inside an open render pass, so
    /// `end_query` must run before `end_render_pass`.
    pub(crate) in_pass: bool,
}

/// Every query heap owned by a host and any destroyed pools waiting on a
/// timeline value.
pub(crate) struct Queries<Q> {
    heaps: Registry<QueryHeapTag, QueryHeapEntry<Q>>,
    retired: Vec<(u64, Q)>,
}

impl<Q> Queries<Q> {
    pub(crate) fn new() -> Self {
        Self {
            heaps: Registry::new(),
            retired: Vec::new(),
        }
    }

    pub(crate) fn insert(&mut self, desc: QueryHeapDesc, payload: Q) -> QueryHeapId {
        self.heaps.insert(QueryHeapEntry { desc, payload })
    }

    pub(crate) fn get(&self, id: QueryHeapId) -> GpuResult<&QueryHeapEntry<Q>> {
        self.heaps.get(id)
    }

    pub(crate) fn is_live(&self, id: QueryHeapId) -> bool {
        self.heaps.get(id).is_ok()
    }

    /// Remove `id` and return its payload if `last <= completed`, or retire it
    /// against `last` when a submission may still reference it. Returns
    /// `None` for an unknown/stale id or when deferred.
    pub(crate) fn destroy(&mut self, id: QueryHeapId, last: u64, completed: u64) -> Option<Q> {
        let entry = self.heaps.remove(id)?;
        if last > completed {
            self.retired.push((last, entry.payload));
            None
        } else {
            Some(entry.payload)
        }
    }

    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Pools whose last possible submission completed at or before `completed`.
    pub(crate) fn due(&mut self, completed: u64) -> Vec<Q> {
        let (due, keep): (Vec<_>, Vec<_>) = self
            .retired
            .drain(..)
            .partition(|&(value, _)| value <= completed);
        self.retired = keep;
        due.into_iter().map(|(_, payload)| payload).collect()
    }

    /// Every pool still alive or waiting for retirement, for host teardown.
    pub(crate) fn drain(&mut self) -> Vec<Q> {
        let mut all: Vec<Q> = self.retired.drain(..).map(|(_, payload)| payload).collect();
        all.extend(self.heaps.drain().map(|entry| entry.payload));
        all
    }
}

/// Check `create_query_heap` inputs against host feature gates.
pub(crate) fn check_heap_desc(
    desc: &QueryHeapDesc,
    queries_enabled: bool,
    timestamps_enabled: bool,
) -> GpuResult<()> {
    match desc.kind {
        QueryKind::Occlusion => {
            if !queries_enabled {
                return Err(GpuError::Unsupported("queries"));
            }
        }
        QueryKind::Timestamp => {
            if !timestamps_enabled {
                return Err(GpuError::Unsupported("timestamps"));
            }
        }
        _ => return Err(GpuError::Unsupported("query kind")),
    }
    if desc.count == 0 {
        return Err(GpuError::InvalidArgument("empty query heap"));
    }
    Ok(())
}

/// Checked plan for `reset_queries`. `record` is `false` for a validated zero
/// count so Vulkan never sees `queryCount == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResetPlan {
    pub(crate) heap: QueryHeapId,
    pub(crate) first: u32,
    pub(crate) count: u32,
    pub(crate) record: bool,
}

fn check_not_active(
    active: Option<ActiveQuery>,
    range: QueryRange,
    what: &'static str,
) -> GpuResult<()> {
    if let Some(q) = active {
        let end = range.first.saturating_add(range.count);
        if q.heap == range.heap && (range.first..end).contains(&q.index) {
            return Err(GpuError::InvalidArgument(what));
        }
    }
    Ok(())
}

pub(crate) fn check_reset<Q>(
    queries: &Queries<Q>,
    queries_enabled: bool,
    timestamps_enabled: bool,
    in_pass: bool,
    active: Option<ActiveQuery>,
    range: QueryRange,
) -> GpuResult<ResetPlan> {
    if !queries_enabled && !timestamps_enabled {
        return Err(GpuError::Unsupported("queries"));
    }
    let entry = queries.get(range.heap)?;
    if in_pass {
        return Err(GpuError::InvalidArgument(
            "query reset inside a render pass",
        ));
    }
    let end = range
        .first
        .checked_add(range.count)
        .ok_or(GpuError::OutOfRange)?;
    if end > entry.desc.count {
        return Err(GpuError::OutOfRange);
    }
    check_not_active(active, range, "query reset covers an active query")?;
    Ok(ResetPlan {
        heap: range.heap,
        first: range.first,
        count: range.count,
        record: range.count > 0,
    })
}

pub(crate) fn check_begin_query<Q>(
    queries: &Queries<Q>,
    queries_enabled: bool,
    active: Option<ActiveQuery>,
    in_pass: bool,
    heap: QueryHeapId,
    index: u32,
) -> GpuResult<ActiveQuery> {
    if !queries_enabled {
        return Err(GpuError::Unsupported("queries"));
    }
    let entry = queries.get(heap)?;
    if entry.desc.kind != QueryKind::Occlusion {
        return Err(GpuError::InvalidArgument(
            "query heap is not an occlusion heap",
        ));
    }
    if index >= entry.desc.count {
        return Err(GpuError::OutOfRange);
    }
    if active.is_some() {
        return Err(GpuError::InvalidArgument("query is already active"));
    }
    Ok(ActiveQuery {
        heap,
        index,
        in_pass,
    })
}

pub(crate) fn check_end_query<Q>(
    queries: &Queries<Q>,
    queries_enabled: bool,
    active: Option<ActiveQuery>,
    in_pass: bool,
    heap: QueryHeapId,
    index: u32,
) -> GpuResult<()> {
    if !queries_enabled {
        return Err(GpuError::Unsupported("queries"));
    }
    let entry = queries.get(heap)?;
    if entry.desc.kind != QueryKind::Occlusion {
        return Err(GpuError::InvalidArgument(
            "query heap is not an occlusion heap",
        ));
    }
    if index >= entry.desc.count {
        return Err(GpuError::OutOfRange);
    }
    match active {
        None => Err(GpuError::InvalidArgument("no active query")),
        Some(q) if q.heap != heap || q.index != index => Err(GpuError::InvalidArgument(
            "query does not match active query",
        )),
        Some(q) if q.in_pass != in_pass => Err(GpuError::InvalidArgument(
            "query must end in the same render pass scope it began in",
        )),
        Some(_) => Ok(()),
    }
}

pub(crate) fn check_write_timestamp<Q>(
    queries: &Queries<Q>,
    timestamps_enabled: bool,
    heap: QueryHeapId,
    index: u32,
) -> GpuResult<()> {
    if !timestamps_enabled {
        return Err(GpuError::Unsupported("timestamps"));
    }
    let entry = queries.get(heap)?;
    if entry.desc.kind != QueryKind::Timestamp {
        return Err(GpuError::InvalidArgument(
            "query heap is not a timestamp heap",
        ));
    }
    if index >= entry.desc.count {
        return Err(GpuError::OutOfRange);
    }
    Ok(())
}

/// Checked plan for `resolve_queries`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvePlan {
    pub(crate) heap: QueryHeapId,
    pub(crate) first: u32,
    pub(crate) count: u32,
    pub(crate) dst_buffer: BufferId,
    pub(crate) dst_offset: u64,
    pub(crate) record: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_resolve<Q>(
    queries: &Queries<Q>,
    queries_enabled: bool,
    timestamps_enabled: bool,
    in_pass: bool,
    active: Option<ActiveQuery>,
    range: QueryRange,
    destination: u64,
    resolve_buffer: impl FnOnce(u64) -> Option<(BufferId, u64, BufferDesc)>,
) -> GpuResult<ResolvePlan> {
    if !queries_enabled && !timestamps_enabled {
        return Err(GpuError::Unsupported("queries"));
    }
    let entry = queries.get(range.heap)?;
    if in_pass {
        return Err(GpuError::InvalidArgument(
            "query resolve inside a render pass",
        ));
    }
    let end = range
        .first
        .checked_add(range.count)
        .ok_or(GpuError::OutOfRange)?;
    if end > entry.desc.count {
        return Err(GpuError::OutOfRange);
    }
    check_not_active(active, range, "query resolve covers an active query")?;
    if destination % QueryRange::RESULT_BYTES != 0 {
        return Err(GpuError::InvalidArgument(
            "query resolve destination alignment",
        ));
    }
    let (dst_buffer, dst_offset, desc) = resolve_buffer(destination)
        .ok_or(GpuError::InvalidArgument("address is not in a buffer"))?;
    if !desc.usage.copy_dest {
        return Err(GpuError::InvalidArgument(
            "destination buffer is not a copy destination",
        ));
    }
    let write_end = dst_offset
        .checked_add(range.resolved_bytes())
        .ok_or(GpuError::OutOfRange)?;
    if write_end > desc.size {
        return Err(GpuError::OutOfRange);
    }
    Ok(ResolvePlan {
        heap: range.heap,
        first: range.first,
        count: range.count,
        dst_buffer,
        dst_offset,
        record: range.count > 0,
    })
}

impl super::VkHost {
    pub(super) fn create_query_heap_now(&self, desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        check_heap_desc(desc, self.features.queries, self.features.timestamps)?;
        let query_type = match desc.kind {
            QueryKind::Occlusion => ash::vk::QueryType::OCCLUSION,
            QueryKind::Timestamp => ash::vk::QueryType::TIMESTAMP,
            _ => return Err(GpuError::Unsupported("query kind")),
        };
        let info = ash::vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(desc.count);
        let pool = self.retry_on_oom("create_query_heap", || {
            unsafe { self.context.device.create_query_pool(&info, None) }.map_err(AllocError::Vk)
        })?;
        Ok(self.queries_write().insert(*desc, pool))
    }

    pub(super) fn destroy_query_heap_now(&self, heap: QueryHeapId) {
        let submission = self.submission();
        let completed = self.completed(&submission);
        let last = submission.timeline.value();
        let released = {
            let mut queries = self.queries_write();
            let out = queries.destroy(heap, last, completed);
            self.bump_destroy_epoch();
            out
        };
        self.release_due(submission, completed);
        if let Some(pool) = released {
            unsafe { self.context.device.destroy_query_pool(pool, None) };
        }
    }

    pub(super) fn reset_queries_now(
        &self,
        list: gantry_host_api::CommandListId,
        range: QueryRange,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = super::lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == gantry_host_api::command::CommandListKind::Copy {
            return Err(super::commands::WRONG_KIND);
        }
        let queries = self.queries_read();
        let state = &entry.list.draw;
        let plan = check_reset(
            &queries,
            self.features.queries,
            self.features.timestamps,
            state.pass.is_some(),
            state.active_query,
            range,
        )?;
        if !plan.record {
            return Ok(());
        }
        let pool = queries.get(plan.heap)?.payload;
        unsafe {
            self.context
                .device
                .cmd_reset_query_pool(vk_list.cmd, pool, plan.first, plan.count);
        }
        entry
            .list
            .uses(&[super::commands::Used::QueryHeap(plan.heap)]);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn begin_query_now(
        &self,
        list: gantry_host_api::CommandListId,
        heap: QueryHeapId,
        index: u32,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = super::lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != gantry_host_api::command::CommandListKind::Graphics {
            return Err(super::commands::WRONG_KIND);
        }
        let queries = self.queries_read();
        let active = check_begin_query(
            &queries,
            self.features.queries,
            entry.list.draw.active_query,
            entry.list.draw.pass.is_some(),
            heap,
            index,
        )?;
        let pool = queries.get(heap)?.payload;
        unsafe {
            self.context.device.cmd_begin_query(
                vk_list.cmd,
                pool,
                index,
                ash::vk::QueryControlFlags::PRECISE,
            );
        }
        entry.list.draw.active_query = Some(active);
        entry.list.uses(&[super::commands::Used::QueryHeap(heap)]);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn end_query_now(
        &self,
        list: gantry_host_api::CommandListId,
        heap: QueryHeapId,
        index: u32,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = super::lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind != gantry_host_api::command::CommandListKind::Graphics {
            return Err(super::commands::WRONG_KIND);
        }
        let queries = self.queries_read();
        check_end_query(
            &queries,
            self.features.queries,
            entry.list.draw.active_query,
            entry.list.draw.pass.is_some(),
            heap,
            index,
        )?;
        let pool = queries.get(heap)?.payload;
        unsafe {
            self.context.device.cmd_end_query(vk_list.cmd, pool, index);
        }
        entry.list.draw.active_query = None;
        entry.list.uses(&[super::commands::Used::QueryHeap(heap)]);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn resolve_queries_now(
        &self,
        list: gantry_host_api::CommandListId,
        range: QueryRange,
        destination: gantry_host_api::resource::GpuAddress,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = super::lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == gantry_host_api::command::CommandListKind::Copy {
            return Err(super::commands::WRONG_KIND);
        }
        let queries = self.queries_read();
        let buffers = self.buffers_read();
        let state = &entry.list.draw;
        let plan = check_resolve(
            &queries,
            self.features.queries,
            self.features.timestamps,
            state.pass.is_some(),
            state.active_query,
            range,
            destination,
            |addr| buffers.resolve_address(addr),
        )?;
        if !plan.record {
            return Ok(());
        }
        let pool = queries.get(plan.heap)?.payload;
        let dst_buffer = buffers.payload(plan.dst_buffer)?.buffer;
        unsafe {
            self.context.device.cmd_copy_query_pool_results(
                vk_list.cmd,
                pool,
                plan.first,
                plan.count,
                dst_buffer,
                plan.dst_offset,
                QueryRange::RESULT_BYTES,
                ash::vk::QueryResultFlags::TYPE_64 | ash::vk::QueryResultFlags::WAIT,
            );
        }
        entry.list.uses(&[
            super::commands::Used::QueryHeap(plan.heap),
            super::commands::Used::Buffer(plan.dst_buffer),
        ]);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }

    pub(super) fn write_timestamp_now(
        &self,
        list: gantry_host_api::CommandListId,
        heap: QueryHeapId,
        index: u32,
    ) -> GpuResult<()> {
        let entry_arc = self.list_entry(list)?;
        let mut entry = super::lock_list_live(&entry_arc)?;
        let vk_list = self.recording_live(&entry.list)?;
        if entry.list.kind == gantry_host_api::command::CommandListKind::Copy {
            return Err(super::commands::WRONG_KIND);
        }
        let queries = self.queries_read();
        check_write_timestamp(&queries, self.features.timestamps, heap, index)?;
        let pool = queries.get(heap)?.payload;
        unsafe {
            self.context.device.cmd_write_timestamp2(
                vk_list.cmd,
                ash::vk::PipelineStageFlags2::ALL_COMMANDS,
                pool,
                index,
            );
        }
        entry.list.uses(&[super::commands::Used::QueryHeap(heap)]);
        entry.list.note_recorded_bytes(CMD_BASE_BYTES);
        Ok(())
    }
}
