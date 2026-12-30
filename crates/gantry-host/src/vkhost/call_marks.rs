//! Opt-in per-call GPU execution markers (`GANTRY_SUBMIT_MARKERS=calls`) for
//! narrowing a device hang to the draw or dispatch it got stuck in.
//!
//! # Opt-in and default cost
//!
//! Off by default. Unless `GANTRY_SUBMIT_MARKERS=calls` is set, [`CallMarks`] is
//! [`CallMarks::Off`], allocates no Vulkan memory, attaches `None` to every command
//! list, and adds at most one `Option` branch per shader-invoking call with zero
//! change to the recorded Vulkan command stream.
//!
//! # Marker protocol
//!
//! Each command list recorded while this mode is active leases one slot from a
//! bounded ring in host-visible `TRANSFER_DST` memory (`MemoryKind::Readback`),
//! holding two 32-bit words initialized to `0`:
//!
//! - word 0 (`reached`): written at `VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT` immediately
//!   before each shader-invoking call with its 1-based recording number;
//! - word 1 (`finished`): written at `VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT`
//!   immediately after the call with the same number.
//!
//! The host keeps a compact per-list log of `(CallKind, pipeline_id)` in recording
//! order up to [`MAX_CALL_ENTRIES`] (65,536) entries; beyond that it keeps counting
//! calls and writing markers without growing the entry vector.
//!
//! A slot submitted to the queue is never reused or zeroed until the host timeline
//! proves its submission has completed; re-recording a command list while an earlier
//! submission of that list is still in flight leases a distinct slot. `VkHost`
//! command lists are one-time-submit (duplicate lists in one batch are refused and
//! submitting closes the list), so a slot is normally submitted once; the slot book
//! still defensively flags any slot submitted more than once while in flight as
//! ambiguous rather than attributing overwritten words to one execution.
//!
//! # `VK_AMD_buffer_marker` valid usage (`ash 0.38.0+1.3.281`)
//!
//! `ash::amd::buffer_marker::Device::cmd_write_buffer_marker` invokes
//! `vkCmdWriteBufferMarkerAMD` (`VK_AMD_buffer_marker` spec version 1). In the
//! Khronos Vulkan registry (`vk.xml` / `validusage.json`),
//! `vkCmdWriteBufferMarkerAMD` has `renderpass="both"` and
//! `queues="VK_QUEUE_TRANSFER_BIT,VK_QUEUE_GRAPHICS_BIT,VK_QUEUE_COMPUTE_BIT"`:
//!
//! - It **is legal both inside and outside a render pass instance**, including
//!   inside dynamic rendering (`vkCmdBeginRendering`..`vkCmdEndRendering`).
//! - `VUID-vkCmdWriteBufferMarkerAMD-suspended`: must not be called between
//!   suspended render pass instances (`VkHost` never uses `RENDERING_SUSPENDING`).
//! - `VUID-vkCmdWriteBufferMarkerAMD-videocoding`: must only be called outside a
//!   video coding scope (`VkHost` has no video coding).
//! - `VUID-vkCmdWriteBufferMarkerAMD-pipelineStage-04074`: `TOP_OF_PIPE` and
//!   `BOTTOM_OF_PIPE` are valid pipeline stages on Graphics, Compute, and Transfer
//!   queue families.
//! - `VUID-vkCmdWriteBufferMarkerAMD-dstBuffer-01799` / `01800` and
//!   `dstOffset-01798` / `01801`: the ring buffer is non-sparse, created with
//!   `TRANSFER_DST`, bound contiguously to one allocation, and every write offset
//!   is 4-byte aligned within `size - 4`.
//!
//! Because `vkCmdWriteBufferMarkerAMD` is legal inside dynamic rendering, marks are
//! placed directly around each draw (plain, indexed, mesh, and all indirect / count
//! forms) inside a render pass as well as around each compute dispatch (direct,
//! indirect, multi-indirect, and the host-internal indirect-dispatch clamp pass)
//! outside one.
//!
//! # Ordering of repeated writes to the same marker words
//!
//! Consecutive calls in one command list write to the same two 4-byte offsets
//! (`offset` at `TOP_OF_PIPE`, `offset + 4` at `BOTTOM_OF_PIPE`) without an
//! intervening pipeline barrier (which would also be illegal inside dynamic
//! rendering without `dynamicRenderingLocalRead`,
//! `VUID-vkCmdPipelineBarrier2-None-09553` / `09554`). Per the Vulkan specification
//! for `vkCmdWriteBufferMarkerAMD`, each marker write defines an execution and
//! memory dependency whose first synchronization scope includes earlier buffer
//! marker write commands in submission order at the same `pipelineStage` or a
//! logically earlier stage. Because every write to `reached` uses `TOP_OF_PIPE`,
//! every write to `finished` uses `BOTTOM_OF_PIPE`, and the two words occupy
//! disjoint 4-byte offsets, consecutive writes to each word are ordered by the
//! command itself and require no barrier; host visibility at submission end is
//! provided by the trailing `record_visible` barrier in `end_command_list`.
//!
//! # Interpreting a lost-device report
//!
//! - `reached` is the highest call number the queue front end reached
//!   (`TOP_OF_PIPE`), so the stuck call is one of those in `(finished + 1)..=reached`.
//! - `finished` (`BOTTOM_OF_PIPE`) may lag behind by marker writes that had not left
//!   the GPU's caches when the device stopped; a set mark proves more than an unset
//!   one.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use ash::vk;
use gantry_host_api::loss::{CallEntry, CallKind, CallMarkStatus, OpenListCalls};

use super::markers::{self, Record};
use crate::context::Context;
use crate::resources::{Allocator, Buffer, MemoryKind};

/// Distinct marked command lists that can be recording or in flight at once.
/// `2048 * 2 * 4 = 16 KiB` of host-visible readback memory.
pub(super) const CALL_MARK_SLOTS: usize = 2048;

/// Tracked submission entries, matching [`markers`] ring capacity.
const SUBMISSION_SLOTS: usize = markers::SLOTS;

/// Maximum per-list call entries stored in recording order; beyond this, calls are
/// still counted and marked on the GPU, but no further entries are pushed.
pub(super) const MAX_CALL_ENTRIES: usize = 65_536;

/// Maximum call entries emitted per open list in a lost-device report.
pub(super) const MAX_REPORTED_CALLS: usize = 32;

/// Compact entry kept per recorded shader-invoking call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordedCall {
    pub(super) kind: CallKind,
    pub(super) pipeline: u64,
}

/// Lifecycle state of one two-word slot in the bounded call-marker ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    /// Assigned to an open or ended (unsubmitted) command list.
    Recording,
    /// Submitted to the queue; words must not be reused until `completed >= retire_serial`.
    /// `submit_count > 1` means the same recorded slot was submitted multiple times
    /// concurrently and its words are ambiguous.
    InFlight {
        retire_serial: u64,
        submit_count: u32,
    },
}

/// Why a submitted list carries no GPU marker slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnmarkedReason {
    /// The list recorded zero shader-invoking calls, so no GPU words were needed.
    ZeroCalls,
    /// The bounded ring had no free or completed slot when the list began recording.
    RingFull,
    /// Call markers were unavailable when the list was recorded.
    Unavailable,
}

/// Per-list call record attached to a submitted batch.
#[derive(Debug)]
struct SubmittedListCalls {
    slot: Option<usize>,
    calls_recorded: u32,
    entries: Vec<RecordedCall>,
    unmarked_reason: UnmarkedReason,
}

/// All command-list call records belonging to one submission.
#[derive(Debug)]
struct SubmissionCalls {
    serial: u64,
    lists: Vec<SubmittedListCalls>,
}

/// Device-free bookkeeping for the bounded slot ring and submission call logs.
struct SlotBook {
    slots: Vec<SlotState>,
    cursor: usize,
    submissions: Vec<Option<SubmissionCalls>>,
}

impl SlotBook {
    fn new(slot_count: usize, submission_slots: usize) -> Self {
        Self {
            slots: vec![SlotState::Free; slot_count],
            cursor: 0,
            submissions: (0..submission_slots).map(|_| None).collect(),
        }
    }

    /// Lease a free or already-completed slot for a newly begun command list.
    fn acquire_slot(&mut self, completed: u64) -> Option<usize> {
        let len = self.slots.len();
        if len == 0 {
            return None;
        }
        for step in 0..len {
            let idx = (self.cursor + step) % len;
            let reusable = match self.slots[idx] {
                SlotState::Free => true,
                SlotState::Recording => false,
                SlotState::InFlight { retire_serial, .. } => retire_serial <= completed,
            };
            if reusable {
                self.slots[idx] = SlotState::Recording;
                self.cursor = (idx + 1) % len;
                return Some(idx);
            }
        }
        None
    }

    /// Release a slot whose command list was never submitted (reset, failed end, or
    /// destroyed while unsubmitted, or ended with zero shader calls).
    fn release_recording_slot(&mut self, slot: usize) {
        if let Some(state) = self.slots.get_mut(slot) {
            if *state == SlotState::Recording {
                *state = SlotState::Free;
            }
        }
    }

    /// Mark `slot` as in flight for submission `serial`, returning its previous state
    /// so a failed non-device-lost submit can roll it back.
    fn submit_slot(&mut self, slot: usize, serial: u64, completed: u64) -> SlotState {
        let prev = self.slots[slot];
        self.slots[slot] = match prev {
            SlotState::InFlight {
                retire_serial,
                submit_count,
            } if retire_serial > completed => SlotState::InFlight {
                retire_serial: retire_serial.max(serial),
                submit_count: submit_count.saturating_add(1),
            },
            _ => SlotState::InFlight {
                retire_serial: serial,
                submit_count: 1,
            },
        };
        prev
    }

    fn restore_slot(&mut self, slot: usize, prev: SlotState) {
        if let Some(state) = self.slots.get_mut(slot) {
            *state = prev;
        }
    }

    fn is_ambiguous(&self, slot: usize) -> bool {
        matches!(
            self.slots.get(slot),
            Some(SlotState::InFlight { submit_count, .. }) if *submit_count > 1
        )
    }

    /// Store `lists` for submission `serial` if its ring entry is free or finished.
    fn record_submission(
        &mut self,
        serial: u64,
        completed: u64,
        lists: Vec<SubmittedListCalls>,
    ) -> Result<(), Vec<SubmittedListCalls>> {
        let idx = (serial as usize) % self.submissions.len();
        if self.submissions[idx]
            .as_ref()
            .is_some_and(|old| old.serial > completed)
        {
            return Err(lists);
        }
        self.submissions[idx] = Some(SubmissionCalls { serial, lists });
        Ok(())
    }

    /// Transition every list's slot to `InFlight` for `serial`, and store `lists` in
    /// the submission ring only when `track_submission` is true (i.e. `Markers::begin`
    /// also accepted `serial`). Untracked submissions still keep their slots protected
    /// until `serial` completes without poisoning a ring entry held by an earlier
    /// marked submission.
    fn stage_submit(
        &mut self,
        serial: u64,
        completed: u64,
        track_submission: bool,
        lists: Vec<SubmittedListCalls>,
    ) -> StagedSubmit {
        let mut prev_states = Vec::with_capacity(lists.len());
        for list in &lists {
            if let Some(s) = list.slot {
                let prev = self.submit_slot(s, serial, completed);
                prev_states.push((s, prev));
            }
        }
        let overflow_lists = if track_submission {
            match self.record_submission(serial, completed, lists) {
                Ok(()) => None,
                Err(overflow) => Some(overflow),
            }
        } else {
            Some(lists)
        };
        StagedSubmit {
            serial,
            prev_states,
            overflow_lists,
        }
    }

    fn take_submission(&mut self, serial: u64) -> Option<Vec<SubmittedListCalls>> {
        let idx = (serial as usize) % self.submissions.len();
        if self.submissions[idx]
            .as_ref()
            .is_some_and(|s| s.serial == serial)
        {
            self.submissions[idx].take().map(|s| s.lists)
        } else {
            None
        }
    }

    fn read_open_lists(
        &self,
        serial: u64,
        open_from: usize,
        read_words: impl Fn(usize) -> (u32, u32),
    ) -> Vec<OpenListCalls> {
        let idx = (serial as usize) % self.submissions.len();
        let Some(sub) = self.submissions[idx]
            .as_ref()
            .filter(|s| s.serial == serial)
        else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(sub.lists.len().saturating_sub(open_from));
        for (list_index, list) in sub.lists.iter().enumerate().skip(open_from) {
            let status = match list.slot {
                Some(slot) if self.is_ambiguous(slot) => CallMarkStatus::Ambiguous,
                Some(slot) => {
                    let (reached, finished) = read_words(slot);
                    CallMarkStatus::Marked { reached, finished }
                }
                None => match list.unmarked_reason {
                    UnmarkedReason::ZeroCalls => CallMarkStatus::Marked {
                        reached: 0,
                        finished: 0,
                    },
                    UnmarkedReason::RingFull => CallMarkStatus::RingFull,
                    UnmarkedReason::Unavailable => CallMarkStatus::Unavailable,
                },
            };
            out.push(build_open_list_calls(
                list_index,
                list.calls_recorded,
                &list.entries,
                status,
            ));
        }
        out
    }

    #[cfg(test)]
    fn read_submission_words(
        &self,
        serial: u64,
        read_words: impl Fn(usize) -> (u32, u32),
    ) -> Option<Vec<(u32, u32, u32)>> {
        let idx = (serial as usize) % self.submissions.len();
        let sub = self.submissions[idx]
            .as_ref()
            .filter(|s| s.serial == serial)?;
        Some(
            sub.lists
                .iter()
                .map(|list| match list.slot {
                    Some(slot) => {
                        let (reached, finished) = read_words(slot);
                        (list.calls_recorded, reached, finished)
                    }
                    None => (list.calls_recorded, 0, 0),
                })
                .collect(),
        )
    }
}

/// GPU slot handle stored directly on a recording command list so draw/dispatch
/// recording never takes a lock.
#[derive(Clone, Copy, Debug)]
struct SlotHandle {
    slot: usize,
    buffer: vk::Buffer,
    /// Byte offset of the `reached` word; `finished` is at `offset + 4`.
    offset: u64,
}

/// Per-command-list call-marker state while recording or ready to submit.
pub(super) struct ListCallRecorder {
    slot: Option<SlotHandle>,
    ring_full: bool,
    total_calls: u32,
    entries: Vec<RecordedCall>,
}

impl ListCallRecorder {
    fn marked(slot: usize, buffer: vk::Buffer, offset: u64) -> Self {
        Self {
            slot: Some(SlotHandle {
                slot,
                buffer,
                offset,
            }),
            ring_full: false,
            total_calls: 0,
            entries: Vec::new(),
        }
    }

    fn ring_full() -> Self {
        Self {
            slot: None,
            ring_full: true,
            total_calls: 0,
            entries: Vec::new(),
        }
    }

    fn from_submitted(submitted: SubmittedListCalls, buffer: vk::Buffer) -> Self {
        Self {
            slot: submitted.slot.map(|slot| SlotHandle {
                slot,
                buffer,
                offset: (slot * 2 * 4) as u64,
            }),
            ring_full: submitted.unmarked_reason == UnmarkedReason::RingFull,
            total_calls: submitted.calls_recorded,
            entries: submitted.entries,
        }
    }

    pub(super) fn total_calls(&self) -> u32 {
        self.total_calls
    }

    /// Record a shader-invoking call into the host log and emit the `TOP_OF_PIPE`
    /// `reached` marker before the Vulkan draw or dispatch.
    pub(super) fn before_call(
        &mut self,
        kind: CallKind,
        pipeline: u64,
        loader: Option<&ash::amd::buffer_marker::Device>,
        cmd: vk::CommandBuffer,
    ) -> u32 {
        self.total_calls = self.total_calls.saturating_add(1);
        let call = self.total_calls;
        if let Some(handle) = self.slot {
            if self.entries.len() < MAX_CALL_ENTRIES {
                self.entries.push(RecordedCall { kind, pipeline });
            }
            if let Some(loader) = loader {
                // SAFETY: `cmd` is recording; `handle.buffer` is a non-sparse
                // `TRANSFER_DST` buffer on the same device; `handle.offset` is 8-byte
                // aligned within `size - 4`; `TOP_OF_PIPE` is valid on Graphics,
                // Compute, and Transfer queues; `vkCmdWriteBufferMarkerAMD` has
                // `renderpass="both"` and `VkHost` never suspends render passes or
                // enters video coding scopes.
                unsafe {
                    loader.cmd_write_buffer_marker(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        handle.buffer,
                        handle.offset,
                        call,
                    );
                }
            }
        }
        call
    }

    /// Emit the `BOTTOM_OF_PIPE` `finished` marker after the Vulkan draw or dispatch.
    pub(super) fn after_call(
        &self,
        call: u32,
        loader: Option<&ash::amd::buffer_marker::Device>,
        cmd: vk::CommandBuffer,
    ) {
        if let (Some(handle), Some(loader)) = (self.slot, loader) {
            // SAFETY: as in `before_call`; `handle.offset + 4` is 4-byte aligned
            // within `size - 4` and `BOTTOM_OF_PIPE` is valid on Graphics, Compute,
            // and Transfer queues.
            unsafe {
                loader.cmd_write_buffer_marker(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    handle.buffer,
                    handle.offset + 4,
                    call,
                );
            }
        }
    }
}

/// Bracket one shader-invoking call with `TOP_OF_PIPE` / `BOTTOM_OF_PIPE` markers
/// when call marks are enabled. When `recorder` is `None` (the default), pays one
/// branch and emits nothing extra.
#[inline(always)]
pub(super) fn record_marked_call(
    recorder: Option<&mut ListCallRecorder>,
    loader: Option<&ash::amd::buffer_marker::Device>,
    cmd: vk::CommandBuffer,
    kind: CallKind,
    pipeline: u64,
    emit: impl FnOnce(),
) {
    if let Some(cm) = recorder {
        let call = cm.before_call(kind, pipeline, loader, cmd);
        emit();
        cm.after_call(call, loader, cmd);
    } else {
        emit();
    }
}

/// Rollback token returned by [`CallMarks::begin_submit`] so a non-device-lost
/// submit error leaves every command list's recording intact.
pub(super) struct StagedSubmit {
    serial: u64,
    prev_states: Vec<(usize, SlotState)>,
    overflow_lists: Option<Vec<SubmittedListCalls>>,
}

/// Host-wide bounded ring for opt-in per-call GPU markers.
pub(super) enum CallMarks {
    /// Default: `GANTRY_SUBMIT_MARKERS` is not `calls`.
    Off,
    /// `GANTRY_SUBMIT_MARKERS=calls`, but `VK_AMD_buffer_marker` is absent or the
    /// ring buffer could not be allocated.
    NotAvailable,
    /// Active bounded ring in host-visible memory.
    On(Box<CallMarkRing>),
}

pub(super) struct CallMarkRing {
    buffer: Buffer,
    /// Mapped host pointer to `2 * CALL_MARK_SLOTS` `u32` words.
    words: u64,
    book: Mutex<SlotBook>,
}

impl CallMarkRing {
    fn new(allocator: &Allocator) -> anyhow::Result<Self> {
        let buffer = allocator.create_staging_buffer(
            (CALL_MARK_SLOTS * 2 * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryKind::Readback,
        )?;
        let Some(words) = buffer.mapped() else {
            allocator.destroy_buffer(buffer);
            anyhow::bail!("the call-marker buffer is not mapped");
        };
        Ok(Self {
            buffer,
            words: words as u64,
            book: Mutex::new(SlotBook::new(CALL_MARK_SLOTS, SUBMISSION_SLOTS)),
        })
    }

    fn book(&self) -> MutexGuard<'_, SlotBook> {
        self.book
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn word(&self, slot: usize, which: usize) -> *mut u32 {
        (self.words as *mut u32).wrapping_add(slot * 2 + which)
    }

    fn zero_slot(&self, slot: usize) {
        // SAFETY: the slot is `Free` or its prior submission completed (`<= completed`),
        // so the device is not writing these words.
        unsafe {
            self.word(slot, 0).write_volatile(0);
            self.word(slot, 1).write_volatile(0);
        }
    }

    fn read_slot(&self, slot: usize) -> (u32, u32) {
        // SAFETY: words live in the persistently mapped readback buffer; volatile reads
        // observe GPU writes without creating shared references over device-written memory.
        unsafe {
            (
                self.word(slot, 0).read_volatile(),
                self.word(slot, 1).read_volatile(),
            )
        }
    }
}

/// Initialization decision for [`CallMarks::new`], separated for device-free testing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallMarksInit {
    Off,
    NotAvailable,
    Enable,
}

fn call_marks_init(
    submit_markers_calls: bool,
    markers_on: bool,
    has_buffer_marker: bool,
) -> CallMarksInit {
    if !submit_markers_calls {
        return CallMarksInit::Off;
    }
    if !markers_on || !has_buffer_marker {
        return CallMarksInit::NotAvailable;
    }
    CallMarksInit::Enable
}

impl CallMarks {
    pub(super) fn new(context: &Context, allocator: &Allocator, markers_on: bool) -> Self {
        match call_marks_init(
            context.submit_markers_calls,
            markers_on,
            context.buffer_marker.is_some(),
        ) {
            CallMarksInit::Off => Self::Off,
            CallMarksInit::NotAvailable => Self::NotAvailable,
            CallMarksInit::Enable => match CallMarkRing::new(allocator) {
                Ok(ring) => Self::On(Box::new(ring)),
                Err(error) => {
                    eprintln!("[gantry] call markers not made: {error}");
                    Self::NotAvailable
                }
            },
        }
    }

    #[inline]
    pub(super) fn is_on(&self) -> bool {
        matches!(self, Self::On(_))
    }

    /// Label appended to the first loss-report line when `calls` mode was requested.
    pub(super) fn state_label(&self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::NotAvailable => Some("not available"),
            Self::On(_) => Some("on"),
        }
    }

    /// Standalone `[vk-marker]` line when `calls` mode was requested but unavailable
    /// and submission markers themselves are not active.
    pub(super) fn unavailable_note(&self) -> Option<&'static str> {
        match self {
            Self::NotAvailable => Some(
                "[vk-marker] call marks not available (submission markers or VK_AMD_buffer_marker unavailable)",
            ),
            _ => None,
        }
    }

    /// Lease a fresh slot for a command list beginning recording.
    pub(super) fn begin_list(&self, completed: u64) -> Option<ListCallRecorder> {
        let Self::On(ring) = self else {
            return None;
        };
        let mut book = ring.book();
        match book.acquire_slot(completed) {
            Some(slot) => {
                ring.zero_slot(slot);
                Some(ListCallRecorder::marked(
                    slot,
                    ring.buffer.buffer,
                    (slot * 2 * 4) as u64,
                ))
            }
            None => Some(ListCallRecorder::ring_full()),
        }
    }

    /// Release a recording list's GPU slot at `end_command_list` when it recorded zero
    /// shader calls, keeping the recorder attached so it still reports `calls=0`.
    pub(super) fn release_unused_slot(&self, recorder: &mut ListCallRecorder) {
        if recorder.total_calls() != 0 {
            return;
        }
        if let (Self::On(ring), Some(handle)) = (self, recorder.slot.take()) {
            ring.book().release_recording_slot(handle.slot);
        }
    }

    /// Release a slot owned by an unsubmitted list (reset, failed end, or destroy).
    pub(super) fn discard(&self, recorder: ListCallRecorder) {
        if let (Self::On(ring), Some(handle)) = (self, recorder.slot) {
            ring.book().release_recording_slot(handle.slot);
        }
    }

    /// Register all lists of submission `serial` before `vkQueueSubmit2`.
    /// `track_submission` must match whether `Markers::begin` accepted `serial`.
    pub(super) fn begin_submit(
        &self,
        serial: u64,
        completed: u64,
        track_submission: bool,
        recorders: &mut [Option<ListCallRecorder>],
    ) -> Option<StagedSubmit> {
        let Self::On(ring) = self else {
            return None;
        };
        let mut book = ring.book();
        let mut lists = Vec::with_capacity(recorders.len());
        for slot_rec in recorders.iter_mut() {
            match slot_rec.take() {
                Some(rec) => {
                    let slot = rec.slot.map(|h| h.slot);
                    let unmarked_reason = if rec.ring_full {
                        UnmarkedReason::RingFull
                    } else {
                        UnmarkedReason::ZeroCalls
                    };
                    lists.push(SubmittedListCalls {
                        slot,
                        calls_recorded: rec.total_calls,
                        entries: rec.entries,
                        unmarked_reason,
                    });
                }
                None => {
                    lists.push(SubmittedListCalls {
                        slot: None,
                        calls_recorded: 0,
                        entries: Vec::new(),
                        unmarked_reason: UnmarkedReason::Unavailable,
                    });
                }
            }
        }
        Some(book.stage_submit(serial, completed, track_submission, lists))
    }

    /// Roll back [`Self::begin_submit`] after a non-device-lost `vkQueueSubmit2` error.
    pub(super) fn cancel_submit(
        &self,
        staged: StagedSubmit,
        recorders: &mut [Option<ListCallRecorder>],
    ) {
        let Self::On(ring) = self else {
            return;
        };
        let mut book = ring.book();
        for &(slot, prev) in staged.prev_states.iter().rev() {
            book.restore_slot(slot, prev);
        }
        let restored = staged
            .overflow_lists
            .or_else(|| book.take_submission(staged.serial));
        if let Some(lists) = restored {
            for (dst, submitted) in recorders.iter_mut().zip(lists) {
                if submitted.slot.is_some()
                    || submitted.unmarked_reason != UnmarkedReason::Unavailable
                {
                    *dst = Some(ListCallRecorder::from_submitted(
                        submitted,
                        ring.buffer.buffer,
                    ));
                }
            }
        }
    }

    /// Snapshot per-list call marks for every open submission in `markers`.
    pub(super) fn read_open_submissions(
        &self,
        markers: &[(Record, bool, bool, Option<usize>)],
    ) -> BTreeMap<u64, Vec<OpenListCalls>> {
        let mut out = BTreeMap::new();
        match self {
            Self::Off => {}
            Self::NotAvailable => {
                for &(record, started, ended, lists_ended) in markers {
                    if started && !ended {
                        let open_from = lists_ended.unwrap_or(0);
                        let lists = (open_from..record.lists)
                            .map(|list_index| OpenListCalls {
                                list_index,
                                calls_recorded: 0,
                                status: CallMarkStatus::Unavailable,
                                in_flight_calls: Vec::new(),
                                omitted_calls: 0,
                            })
                            .collect();
                        out.insert(record.serial, lists);
                    }
                }
            }
            Self::On(ring) => {
                let book = ring.book();
                let read = |slot| ring.read_slot(slot);
                for &(record, started, ended, lists_ended) in markers {
                    if started && !ended {
                        let open_from = lists_ended.unwrap_or(0);
                        let lists = book.read_open_lists(record.serial, open_from, read);
                        if !lists.is_empty() {
                            out.insert(record.serial, lists);
                        }
                    }
                }
            }
        }
        out
    }

    /// For a device test: read `(calls_recorded, reached, finished)` for every list of
    /// submission `serial`, or `None` when call marks are off or `serial` is untracked.
    #[cfg(test)]
    pub(super) fn read_submission_words(&self, serial: u64) -> Option<Vec<(u32, u32, u32)>> {
        let Self::On(ring) = self else {
            return None;
        };
        let book = ring.book();
        book.read_submission_words(serial, |slot| ring.read_slot(slot))
    }

    /// Free the ring buffer at host shutdown (including after a device loss).
    pub(super) fn destroy(&mut self, allocator: &Allocator) {
        if let Self::On(ring) = std::mem::replace(self, Self::Off) {
            allocator.destroy_buffer(ring.buffer);
        }
    }
}

/// Build the API [`OpenListCalls`] value from a list's call log and marker status.
pub(super) fn build_open_list_calls(
    list_index: usize,
    calls_recorded: u32,
    entries: &[RecordedCall],
    status: CallMarkStatus,
) -> OpenListCalls {
    let mut in_flight_calls = Vec::new();
    let mut omitted_calls = 0u32;
    if let CallMarkStatus::Marked { reached, finished } = status {
        if reached > finished {
            let first = finished.saturating_add(1);
            let total_window = reached - finished;
            let stored_len = entries.len() as u32;
            let stored_end = reached.min(stored_len);
            if first <= stored_end {
                let avail = stored_end - first + 1;
                let shown = avail.min(MAX_REPORTED_CALLS as u32);
                let start_idx = (first - 1) as usize;
                in_flight_calls.reserve(shown as usize);
                for offset in 0..shown {
                    let entry = entries[start_idx + offset as usize];
                    in_flight_calls.push(CallEntry {
                        call: first + offset,
                        kind: entry.kind,
                        pipeline: entry.pipeline,
                    });
                }
                omitted_calls = total_window - shown;
            } else {
                omitted_calls = total_window;
            }
        }
    }
    OpenListCalls {
        list_index,
        calls_recorded,
        status,
        in_flight_calls,
        omitted_calls,
    }
}

/// Format `[vk-marker]` lines for one open command list.
pub(super) fn format_open_list_lines(list: &OpenListCalls) -> Vec<String> {
    let idx = list.list_index;
    let calls = list.calls_recorded;
    match list.status {
        CallMarkStatus::Ambiguous => vec![format!(
            "[vk-marker]     list[{idx}]: calls={calls} ambiguous (list submitted more than once while in flight; marker words not attributable)"
        )],
        CallMarkStatus::RingFull => vec![format!(
            "[vk-marker]     list[{idx}]: calls={calls} no call marks (call-marker ring was full)"
        )],
        CallMarkStatus::Unavailable => vec![format!(
            "[vk-marker]     list[{idx}]: calls={calls} no call marks (VK_AMD_buffer_marker unavailable)"
        )],
        CallMarkStatus::Marked { reached, finished } => {
            if calls == 0 && reached == 0 && finished == 0 {
                return vec![format!(
                    "[vk-marker]     list[{idx}]: calls=0 reached=0 finished=0 (no shader calls recorded)"
                )];
            }
            if reached == 0 && finished == 0 {
                return vec![format!(
                    "[vk-marker]     list[{idx}]: calls={calls} reached=0 finished=0 (nothing reached, or marker writes had not left caches)"
                )];
            }
            if finished >= calls && reached >= calls {
                return vec![format!(
                    "[vk-marker]     list[{idx}]: calls={calls} reached={reached} finished={finished} (all recorded calls finished)"
                )];
            }
            if finished == reached {
                let next = reached.saturating_add(1);
                return vec![format!(
                    "[vk-marker]     list[{idx}]: calls={calls} reached={reached} finished={finished} (front end reached {reached} and those finished; call {next} not reached or writes had not left caches)"
                )];
            }
            if finished > reached {
                return vec![format!(
                    "[vk-marker]     list[{idx}]: calls={calls} reached={reached} finished={finished} (finished ahead of reached; marker writes may have lagged in caches)"
                )];
            }
            let first = finished.saturating_add(1);
            let window = reached - finished;
            let suffix = if list.omitted_calls == 0 {
                String::new()
            } else if list.in_flight_calls.is_empty() {
                format!(
                    "; {} beyond {MAX_CALL_ENTRIES} entry cap not stored",
                    list.omitted_calls
                )
            } else if reached as usize > MAX_CALL_ENTRIES {
                format!(
                    "; showing {} of {window} ({} omitted or beyond {MAX_CALL_ENTRIES} entry cap)",
                    list.in_flight_calls.len(),
                    list.omitted_calls
                )
            } else {
                format!(
                    "; showing {} of {window} ({} omitted)",
                    list.in_flight_calls.len(),
                    list.omitted_calls
                )
            };
            let mut lines = Vec::with_capacity(1 + list.in_flight_calls.len());
            lines.push(format!(
                "[vk-marker]     list[{idx}]: calls={calls} reached={reached} finished={finished} (front end reached {reached}; stuck call is among {first}..={reached}, finished may lag due to caches{suffix})"
            ));
            for entry in &list.in_flight_calls {
                if entry.kind == CallKind::InternalDispatch {
                    lines.push(format!(
                        "[vk-marker]       call {}: {} pipeline=internal",
                        entry.call,
                        entry.kind.name()
                    ));
                } else {
                    lines.push(format!(
                        "[vk-marker]       call {}: {} pipeline={:#x}",
                        entry.call,
                        entry.kind.name(),
                        entry.pipeline
                    ));
                }
            }
            lines
        }
    }
}

#[cfg(test)]
mod tests {
    use gantry_host_api::{ComputePipelineId, FenceId, GraphicsPipelineId};

    use super::super::loss_report::loss_report_with_calls;
    use super::super::markers::format_marks_with_calls;
    use super::*;
    use crate::context::parse_submit_markers_env;

    fn make_entries(count: usize) -> Vec<RecordedCall> {
        let kinds = [
            CallKind::Draw,
            CallKind::DrawIndexed,
            CallKind::DrawIndirect,
            CallKind::DrawIndirectCount,
            CallKind::DrawIndexedIndirect,
            CallKind::DrawIndexedIndirectCount,
            CallKind::DrawMeshTasks,
            CallKind::DrawMeshTasksIndirect,
            CallKind::DrawMeshTasksIndirectCount,
            CallKind::Dispatch,
            CallKind::DispatchIndirect,
            CallKind::InternalDispatch,
        ];
        (0..count)
            .map(|i| {
                let kind = kinds[i % kinds.len()];
                let pipeline = match kind {
                    CallKind::InternalDispatch => 0,
                    CallKind::Dispatch | CallKind::DispatchIndirect => {
                        ComputePipelineId::new(i as u32, 1).to_u64()
                    }
                    _ => GraphicsPipelineId::new(i as u32, 2).to_u64(),
                };
                RecordedCall { kind, pipeline }
            })
            .collect()
    }

    fn open_record(serial: u64, lists: usize) -> Record {
        Record {
            serial,
            lists,
            wait: None,
            signal: Some((FenceId::new(1, 0), serial)),
        }
    }

    #[test]
    fn env_parsing_keeps_call_marks_off_by_default() {
        assert_eq!(parse_submit_markers_env(None), (false, true, false));
        assert_eq!(parse_submit_markers_env(Some("1")), (false, true, false));
        assert_eq!(
            parse_submit_markers_env(Some("submits")),
            (false, false, false)
        );
        assert_eq!(parse_submit_markers_env(Some("0")), (true, false, false));
        assert_eq!(parse_submit_markers_env(Some("off")), (true, false, false));
        assert_eq!(parse_submit_markers_env(Some("calls")), (false, true, true));
    }

    #[test]
    fn call_numbering_starts_at_one_and_unset_records_nothing() {
        let mut ran = 0u32;
        let null_cmd = vk::CommandBuffer::null();
        record_marked_call(None, None, null_cmd, CallKind::Dispatch, 99, || {
            ran += 1;
        });
        assert_eq!(ran, 1);

        let mut rec = ListCallRecorder::marked(0, vk::Buffer::null(), 0);
        let gfx = GraphicsPipelineId::new(3, 1).to_u64();
        let cmp = ComputePipelineId::new(7, 2).to_u64();
        let n1 = rec.before_call(CallKind::Draw, gfx, None, vk::CommandBuffer::null());
        rec.after_call(n1, None, vk::CommandBuffer::null());
        let n2 = rec.before_call(CallKind::Dispatch, cmp, None, vk::CommandBuffer::null());
        rec.after_call(n2, None, vk::CommandBuffer::null());
        let n3 = rec.before_call(
            CallKind::InternalDispatch,
            0,
            None,
            vk::CommandBuffer::null(),
        );
        rec.after_call(n3, None, vk::CommandBuffer::null());
        assert_eq!((n1, n2, n3), (1, 2, 3));
        assert_eq!(rec.total_calls(), 3);
        assert_eq!(
            rec.entries,
            vec![
                RecordedCall {
                    kind: CallKind::Draw,
                    pipeline: gfx,
                },
                RecordedCall {
                    kind: CallKind::Dispatch,
                    pipeline: cmp,
                },
                RecordedCall {
                    kind: CallKind::InternalDispatch,
                    pipeline: 0,
                },
            ]
        );
    }

    #[test]
    fn nothing_reached_report_text_and_api_value() {
        let entries = make_entries(10);
        let mut book = SlotBook::new(4, 16);
        let slot = book.acquire_slot(0).unwrap();
        book.submit_slot(slot, 5, 0);
        book.record_submission(
            5,
            0,
            vec![SubmittedListCalls {
                slot: Some(slot),
                calls_recorded: 10,
                entries,
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        )
        .unwrap();

        let open_lists = book.read_open_lists(5, 0, |_| (0, 0));
        assert_eq!(open_lists.len(), 1);
        assert_eq!(
            open_lists[0],
            OpenListCalls {
                list_index: 0,
                calls_recorded: 10,
                status: CallMarkStatus::Marked {
                    reached: 0,
                    finished: 0,
                },
                in_flight_calls: Vec::new(),
                omitted_calls: 0,
            }
        );

        let mut map = BTreeMap::new();
        map.insert(5, open_lists);
        let marker_entries = vec![(open_record(5, 1), true, false, Some(0))];
        let api = loss_report_with_calls(&[], &marker_entries, &map);
        assert_eq!(api.open.len(), 1);
        assert_eq!(api.open[0].open_lists, map[&5]);

        let lines = format_marks_with_calls(&marker_entries, &map);
        let has_none = lines.iter().any(|l| {
            l.contains("list[0]: calls=10 reached=0 finished=0") && l.contains("nothing reached")
        });
        assert!(has_none, "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("call ")), "{lines:?}");
    }

    #[test]
    fn reached_7_finished_5_report_text_and_api_value() {
        let entries = make_entries(10);
        let expected_6 = CallEntry {
            call: 6,
            kind: entries[5].kind,
            pipeline: entries[5].pipeline,
        };
        let expected_7 = CallEntry {
            call: 7,
            kind: entries[6].kind,
            pipeline: entries[6].pipeline,
        };

        let mut book = SlotBook::new(4, 16);
        let slot = book.acquire_slot(0).unwrap();
        book.submit_slot(slot, 11, 0);
        book.record_submission(
            11,
            0,
            vec![SubmittedListCalls {
                slot: Some(slot),
                calls_recorded: 10,
                entries,
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        )
        .unwrap();

        let open_lists = book.read_open_lists(11, 0, |_| (7, 5));
        assert_eq!(open_lists.len(), 1);
        assert_eq!(
            open_lists[0],
            OpenListCalls {
                list_index: 0,
                calls_recorded: 10,
                status: CallMarkStatus::Marked {
                    reached: 7,
                    finished: 5,
                },
                in_flight_calls: vec![expected_6, expected_7],
                omitted_calls: 0,
            }
        );

        let mut map = BTreeMap::new();
        map.insert(11, open_lists);
        let marker_entries = vec![(open_record(11, 1), true, false, Some(0))];
        let api = loss_report_with_calls(&[], &marker_entries, &map);
        assert_eq!(
            api.open[0].open_lists[0].in_flight_calls,
            vec![expected_6, expected_7]
        );

        let lines = format_marks_with_calls(&marker_entries, &map);
        let has_header = lines.iter().any(|l| {
            l.contains("list[0]: calls=10 reached=7 finished=5")
                && l.contains("front end reached 7")
                && l.contains("6..=7")
                && l.contains("finished may lag due to caches")
        });
        assert!(has_header, "{lines:?}");
        let has_6 = lines.iter().any(|l| {
            l.contains("call 6:")
                && l.contains(expected_6.kind.name())
                && l.contains(&format!("{:#x}", expected_6.pipeline))
        });
        assert!(has_6, "{lines:?}");
        let has_7 = lines.iter().any(|l| {
            l.contains("call 7:")
                && l.contains(expected_7.kind.name())
                && l.contains(&format!("{:#x}", expected_7.pipeline))
        });
        assert!(has_7, "{lines:?}");
    }

    #[test]
    fn report_caps_in_flight_call_lines_at_32() {
        let entries = make_entries(100);
        let open = build_open_list_calls(
            0,
            100,
            &entries,
            CallMarkStatus::Marked {
                reached: 50,
                finished: 5,
            },
        );
        assert_eq!(open.in_flight_calls.len(), MAX_REPORTED_CALLS);
        assert_eq!(open.in_flight_calls.first().unwrap().call, 6);
        assert_eq!(open.in_flight_calls.last().unwrap().call, 37);
        assert_eq!(open.omitted_calls, 13);

        let lines = format_open_list_lines(&open);
        assert_eq!(lines.len(), 1 + MAX_REPORTED_CALLS);
        assert!(
            lines[0].contains("showing 32 of 45 (13 omitted)"),
            "{lines:?}"
        );
    }

    #[test]
    fn all_finished_report_text_and_api_value() {
        let entries = make_entries(10);
        let open = build_open_list_calls(
            2,
            10,
            &entries,
            CallMarkStatus::Marked {
                reached: 10,
                finished: 10,
            },
        );
        assert_eq!(
            open,
            OpenListCalls {
                list_index: 2,
                calls_recorded: 10,
                status: CallMarkStatus::Marked {
                    reached: 10,
                    finished: 10,
                },
                in_flight_calls: Vec::new(),
                omitted_calls: 0,
            }
        );

        let lines = format_open_list_lines(&open);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("list[2]: calls=10 reached=10 finished=10")
                && lines[0].contains("all recorded calls finished"),
            "{lines:?}"
        );
    }

    #[test]
    fn list_submitted_several_times_at_once_is_reported_ambiguous() {
        let entries = make_entries(6);
        let mut book = SlotBook::new(4, 16);
        let slot = book.acquire_slot(0).unwrap();

        // First submission while in flight (`completed = 0`).
        book.submit_slot(slot, 1, 0);
        book.record_submission(
            1,
            0,
            vec![SubmittedListCalls {
                slot: Some(slot),
                calls_recorded: 6,
                entries: entries.clone(),
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        )
        .unwrap();
        assert!(!book.is_ambiguous(slot));

        // Same slot submitted a second time before serial 1 completed.
        book.submit_slot(slot, 2, 0);
        book.record_submission(
            2,
            0,
            vec![SubmittedListCalls {
                slot: Some(slot),
                calls_recorded: 6,
                entries,
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        )
        .unwrap();
        assert!(book.is_ambiguous(slot));

        // Both open submissions report the slot as ambiguous rather than trusting its words.
        for serial in [1u64, 2] {
            let open_lists = book.read_open_lists(serial, 0, |_| (4, 2));
            assert_eq!(open_lists.len(), 1);
            assert_eq!(open_lists[0].status, CallMarkStatus::Ambiguous);
            assert!(open_lists[0].in_flight_calls.is_empty());
            assert_eq!(open_lists[0].omitted_calls, 0);

            let lines = format_open_list_lines(&open_lists[0]);
            assert_eq!(lines.len(), 1);
            assert!(lines[0].contains("ambiguous"), "{lines:?}");
            assert!(!lines[0].contains("reached="), "{lines:?}");
        }

        // Slot must not be reclaimed until the latest serial (2) completes.
        let mut single = SlotBook::new(1, 16);
        let s = single.acquire_slot(0).unwrap();
        single.submit_slot(s, 1, 0);
        single.submit_slot(s, 2, 0);
        assert_eq!(single.acquire_slot(1), None);
        assert_eq!(single.acquire_slot(2), Some(s));
    }

    #[test]
    fn sixty_five_thousand_five_hundred_thirty_six_entry_limit_counts_only_beyond_cap() {
        let mut rec = ListCallRecorder::marked(0, vk::Buffer::null(), 0);
        let total = MAX_CALL_ENTRIES + 64;
        for i in 0..total {
            let num = rec.before_call(
                CallKind::Dispatch,
                ComputePipelineId::new(i as u32, 0).to_u64(),
                None,
                vk::CommandBuffer::null(),
            );
            assert_eq!(num, (i + 1) as u32);
        }
        assert_eq!(rec.total_calls(), total as u32);
        assert_eq!(rec.entries.len(), MAX_CALL_ENTRIES);

        // Window straddling the 65,536 boundary: entries 65,535 and 65,536 are reported,
        // calls 65,537..=65,540 are counted as omitted.
        let straddle = build_open_list_calls(
            0,
            rec.total_calls(),
            &rec.entries,
            CallMarkStatus::Marked {
                reached: 65_540,
                finished: 65_534,
            },
        );
        assert_eq!(straddle.calls_recorded, total as u32);
        assert_eq!(straddle.in_flight_calls.len(), 2);
        assert_eq!(straddle.in_flight_calls[0].call, 65_535);
        assert_eq!(straddle.in_flight_calls[1].call, 65_536);
        assert_eq!(straddle.omitted_calls, 4);
        let straddle_lines = format_open_list_lines(&straddle);
        assert_eq!(straddle_lines.len(), 3);
        assert!(
            straddle_lines[0].contains("65536 entry cap"),
            "{straddle_lines:?}"
        );

        // Window entirely beyond 65,536: no stored entries, all 4 counted as omitted.
        let beyond = build_open_list_calls(
            0,
            rec.total_calls(),
            &rec.entries,
            CallMarkStatus::Marked {
                reached: 65_540,
                finished: 65_536,
            },
        );
        assert!(beyond.in_flight_calls.is_empty());
        assert_eq!(beyond.omitted_calls, 4);
        let beyond_lines = format_open_list_lines(&beyond);
        assert_eq!(beyond_lines.len(), 1);
        assert!(
            beyond_lines[0].contains("4 beyond 65536 entry cap not stored"),
            "{beyond_lines:?}"
        );
    }

    #[test]
    fn list_recorded_twice_gets_fresh_words_while_first_is_in_flight() {
        let mut book = SlotBook::new(3, 16);
        let mut words = [(0u32, 0u32); 3];

        // First recording of the list: 3 calls, submitted as serial 1.
        let s1 = book.acquire_slot(0).unwrap();
        words[s1] = (0, 0);
        let first_entries = make_entries(3);
        book.submit_slot(s1, 1, 0);
        book.record_submission(
            1,
            0,
            vec![SubmittedListCalls {
                slot: Some(s1),
                calls_recorded: 3,
                entries: first_entries.clone(),
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        )
        .unwrap();

        // Simulate GPU reaching call 2, finishing call 1 on first submission.
        words[s1] = (2, 1);

        // Second recording of the same command list while serial 1 is still in flight
        // (`completed = 0`): must get a distinct slot and must not touch `words[s1]`.
        let s2 = book.acquire_slot(0).unwrap();
        assert_ne!(s2, s1);
        words[s2] = (0, 0);
        let second_entries = make_entries(5);
        book.submit_slot(s2, 2, 0);
        book.record_submission(
            2,
            0,
            vec![SubmittedListCalls {
                slot: Some(s2),
                calls_recorded: 5,
                entries: second_entries,
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        )
        .unwrap();
        words[s2] = (5, 5);

        // First submission still reads its own untouched words and entries.
        let open1 = book.read_open_lists(1, 0, |s| words[s]);
        assert_eq!(open1.len(), 1);
        assert_eq!(
            open1[0].status,
            CallMarkStatus::Marked {
                reached: 2,
                finished: 1,
            }
        );
        assert_eq!(open1[0].in_flight_calls.len(), 1);
        assert_eq!(open1[0].in_flight_calls[0].call, 2);
        assert_eq!(
            open1[0].in_flight_calls[0].pipeline,
            first_entries[1].pipeline
        );

        // Second submission independently reports all 5 calls finished.
        let open2 = book.read_open_lists(2, 0, |s| words[s]);
        assert_eq!(open2.len(), 1);
        assert_eq!(
            open2[0].status,
            CallMarkStatus::Marked {
                reached: 5,
                finished: 5,
            }
        );
        assert!(open2[0].in_flight_calls.is_empty());

        // Once serial 1 completes (`completed = 1`), `s1` can be reused while `s2` stays protected.
        let s3 = book.acquire_slot(1).unwrap();
        assert_ne!(s3, s2);
        let s4 = book.acquire_slot(1).unwrap();
        assert_eq!(s4, s1);
        assert_eq!(book.acquire_slot(1), None, "s2 is still in flight");
    }

    #[test]
    fn full_ring_and_unavailable_extension_are_reported_clearly() {
        let mut book = SlotBook::new(1, 16);
        let only = book.acquire_slot(0).unwrap();
        book.submit_slot(only, 1, 0);
        assert_eq!(book.acquire_slot(0), None);

        book.record_submission(
            2,
            0,
            vec![SubmittedListCalls {
                slot: None,
                calls_recorded: 4,
                entries: Vec::new(),
                unmarked_reason: UnmarkedReason::RingFull,
            }],
        )
        .unwrap();
        let full = book.read_open_lists(2, 0, |_| (0, 0));
        assert_eq!(full[0].status, CallMarkStatus::RingFull);
        let full_lines = format_open_list_lines(&full[0]);
        assert!(
            full_lines[0].contains("calls=4 no call marks (call-marker ring was full)"),
            "{full_lines:?}"
        );

        let unavail = build_open_list_calls(0, 0, &[], CallMarkStatus::Unavailable);
        let unavail_lines = format_open_list_lines(&unavail);
        assert!(
            unavail_lines[0].contains("no call marks (VK_AMD_buffer_marker unavailable)"),
            "{unavail_lines:?}"
        );
    }

    #[test]
    fn untracked_overflow_submission_does_not_poison_later_tracked_submission() {
        // Reproduces the 512-ring wrap with a 4-slot submission ring:
        // 1. serial=1 was fence-only (markers took slot 1, call_marks skipped begin_submit).
        // 2. serial=5 (5 % 4 == 1, completed=0) overflows markers (`track_submission=false`).
        // 3. serial=1 finishes (`completed=1`), serial=5 is still in flight.
        // 4. serial=9 (9 % 4 == 1, completed=1) is tracked by markers (`track_submission=true`).
        let mut book = SlotBook::new(2, 4);
        let s5 = book.acquire_slot(0).unwrap();
        let staged5 = book.stage_submit(
            5,
            0,
            false,
            vec![SubmittedListCalls {
                slot: Some(s5),
                calls_recorded: 2,
                entries: make_entries(2),
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        );
        // Untracked submission parked its list for rollback and did not occupy slot 1,
        // yet its GPU slot `s5` remains protected until serial 5 completes.
        assert!(staged5.overflow_lists.is_some());
        drop(staged5);
        assert!(book.read_open_lists(5, 0, |_| (1, 0)).is_empty());

        let s9 = book.acquire_slot(1).unwrap();
        assert_ne!(s9, s5, "untracked serial 5 slot must stay in flight");
        assert_eq!(
            book.acquire_slot(1),
            None,
            "s5 must not be reused at completed=1"
        );

        let entries9 = make_entries(4);
        let staged9 = book.stage_submit(
            9,
            1,
            true,
            vec![SubmittedListCalls {
                slot: Some(s9),
                calls_recorded: 4,
                entries: entries9.clone(),
                unmarked_reason: UnmarkedReason::ZeroCalls,
            }],
        );
        assert!(staged9.overflow_lists.is_none());
        drop(staged9);

        let open9 = book.read_open_lists(9, 0, |_| (3, 1));
        assert_eq!(open9.len(), 1);
        assert_eq!(open9[0].calls_recorded, 4);
        assert_eq!(open9[0].in_flight_calls.len(), 2);
        assert_eq!(open9[0].in_flight_calls[0].call, 2);
        assert_eq!(open9[0].in_flight_calls[0].pipeline, entries9[1].pipeline);
        assert_eq!(open9[0].in_flight_calls[1].call, 3);
        assert_eq!(open9[0].in_flight_calls[1].pipeline, entries9[2].pipeline);
    }

    #[test]
    fn call_marks_stay_unavailable_when_submission_markers_are_not_on() {
        assert_eq!(call_marks_init(false, true, true), CallMarksInit::Off);
        assert_eq!(call_marks_init(false, false, true), CallMarksInit::Off);
        assert_eq!(
            call_marks_init(true, false, true),
            CallMarksInit::NotAvailable
        );
        assert_eq!(
            call_marks_init(true, true, false),
            CallMarksInit::NotAvailable
        );
        assert_eq!(call_marks_init(true, true, true), CallMarksInit::Enable);

        let unavailable = CallMarks::NotAvailable;
        assert!(!unavailable.is_on());
        assert_eq!(unavailable.state_label(), Some("not available"));
        assert!(unavailable.unavailable_note().is_some());
        assert!(unavailable.begin_list(0).is_none());
    }
}
