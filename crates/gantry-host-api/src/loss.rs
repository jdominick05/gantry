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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}
