//! Counts of work that has to stay linear in the size of a program. A test reads a count
//! instead of a clock. Outside tests, counting does nothing.

#[derive(Debug, Clone, Copy)]
pub(super) enum Work {
    /// A predecessor asked for its edge set where edge sets meet.
    EdgeSetLookups,
    /// A map of the whole program's scalar definitions was built.
    ScalarDefMaps,
    /// A predecessor visited, or a step up the tree, while dominators are found.
    DominatorSteps,
    /// One arm of a ladder phi checked.
    PhiArmChecks,
    /// A walk over the whole program to see what reads a value.
    ProgramReadWalks,
}

#[cfg(not(test))]
#[inline(always)]
pub(super) fn count(_: Work) {}

#[cfg(test)]
thread_local! {
    static COUNTS: [std::cell::Cell<u64>; 5] = Default::default();
}

#[cfg(test)]
pub(super) fn count(work: Work) {
    COUNTS.with(|counts| counts[work as usize].set(counts[work as usize].get() + 1));
}

/// The count of this thread since the last call, which starts again at zero.
#[cfg(test)]
pub(super) fn take(work: Work) -> u64 {
    COUNTS.with(|counts| counts[work as usize].replace(0))
}
