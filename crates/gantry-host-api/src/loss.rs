//! What a host knows about the device it lost, for a caller that keeps its own account of
//! what it gave the host.

use crate::FenceId;

/// A device loss as the host saw it. Every field may be empty: a driver need not give fault
/// addresses, and a host need not mark its submissions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LostDeviceReport {
    /// Device addresses the driver reported as faulting. A zero is left out.
    pub fault_addresses: Vec<u64>,
    /// Submissions that started and were not seen to end, oldest first. Only marked ones, so
    /// the list may be incomplete: a host marks a limited number at once.
    pub open: Vec<OpenSubmission>,
}

/// One submission in flight at a device loss, named by what it was submitted with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenSubmission {
    /// What the submission waited for.
    pub wait: Option<(FenceId, u64)>,
    /// What it signals when it ends.
    pub signal: Option<(FenceId, u64)>,
    /// Command lists in the submission.
    pub lists: usize,
    /// How many of them, from the first, were seen to end. `None` where the host marks
    /// whole submissions only. A host marks a limited number of lists, so this can stay
    /// below what did end.
    pub lists_ended: Option<usize>,
    /// Per-call marker state for each command list of this submission that was not seen to
    /// end, in submission order. Empty when per-call markers are off.
    pub open_lists: Vec<OpenListCalls>,
}

/// The kind of shader-invoking command recorded in a command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallKind {
    /// Non-indexed draw (`draw`).
    Draw,
    /// Indexed draw (`draw_indexed`).
    DrawIndexed,
    /// Indirect draw (`draw_indirect` without a count buffer).
    DrawIndirect,
    /// Counted indirect draw (`draw_indirect` with a count buffer).
    DrawIndirectCount,
    /// Indexed indirect draw (`draw_indexed_indirect` without a count buffer).
    DrawIndexedIndirect,
    /// Counted indexed indirect draw (`draw_indexed_indirect` with a count buffer).
    DrawIndexedIndirectCount,
    /// Mesh-task draw (`draw_mesh_tasks`).
    DrawMeshTasks,
    /// Indirect mesh-task draw (`draw_mesh_tasks_indirect` without a count buffer).
    DrawMeshTasksIndirect,
    /// Counted indirect mesh-task draw (`draw_mesh_tasks_indirect` with a count buffer).
    DrawMeshTasksIndirectCount,
    /// Direct compute dispatch (`dispatch`).
    Dispatch,
    /// Indirect compute dispatch (`dispatch_indirect` or `dispatch_indirect_ex`).
    DispatchIndirect,
    /// Host-internal compute dispatch (such as the indirect-dispatch clamp pass).
    InternalDispatch,
}

impl CallKind {
    /// Short label for diagnostic output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Draw => "draw",
            Self::DrawIndexed => "draw_indexed",
            Self::DrawIndirect => "draw_indirect",
            Self::DrawIndirectCount => "draw_indirect_count",
            Self::DrawIndexedIndirect => "draw_indexed_indirect",
            Self::DrawIndexedIndirectCount => "draw_indexed_indirect_count",
            Self::DrawMeshTasks => "draw_mesh_tasks",
            Self::DrawMeshTasksIndirect => "draw_mesh_tasks_indirect",
            Self::DrawMeshTasksIndirectCount => "draw_mesh_tasks_indirect_count",
            Self::Dispatch => "dispatch",
            Self::DispatchIndirect => "dispatch_indirect",
            Self::InternalDispatch => "internal_dispatch",
        }
    }
}

/// One shader-invoking call recorded in a command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallEntry {
    /// 1-based recording order within the command list.
    pub call: u32,
    /// What kind of draw or dispatch was recorded.
    pub kind: CallKind,
    /// Packed pipeline id (`(u64::from(generation) << 32) | u64::from(index)`, matching
    /// [`Id::to_u64`](crate::Id::to_u64)) for caller pipelines, or `0` for
    /// [`CallKind::InternalDispatch`].
    pub pipeline: u64,
}

/// State of per-call markers for one open command list at device loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallMarkStatus {
    /// Per-call marks were recorded and read from host-visible memory.
    ///
    /// `reached` is what the queue front end got to (`TOP_OF_PIPE`), so the stuck call is
    /// among `(finished + 1)..=reached`; `finished` (`BOTTOM_OF_PIPE`) may lag behind by
    /// writes that had not left the GPU's caches when the device stopped.
    Marked {
        /// Highest 1-based call number written at `TOP_OF_PIPE` (`0` if nothing reached).
        reached: u32,
        /// Highest 1-based call number written at `BOTTOM_OF_PIPE` (`0` if nothing finished).
        finished: u32,
    },
    /// The same recorded command list was submitted more than once while in flight, so its
    /// marker words cannot be attributed to one execution.
    Ambiguous,
    /// The command list had no call marks because the bounded call-marker ring was full
    /// when it began recording.
    RingFull,
    /// The command list had no call marks because the buffer-marker extension was missing
    /// or its memory could not be allocated.
    Unavailable,
}

/// Per-call marker reading for one open command list in an [`OpenSubmission`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenListCalls {
    /// 0-based position of this command list within the submission.
    pub list_index: usize,
    /// Total shader-invoking calls recorded in this list (may exceed the stored-entry cap).
    pub calls_recorded: u32,
    /// Marker status and (when marked) the `reached` / `finished` counts.
    pub status: CallMarkStatus,
    /// Recorded calls in `(finished + 1)..=reached`, capped at 32 entries. Empty when
    /// `reached == 0`, when all reached calls finished, when ambiguous or unmarked, or when
    /// the range lies past the 65,536 stored-entry cap.
    pub in_flight_calls: Vec<CallEntry>,
    /// Number of calls in `(finished + 1)..=reached` omitted from `in_flight_calls` due to
    /// the 32-entry report cap or the 65,536 stored-entry cap.
    pub omitted_calls: u32,
}
