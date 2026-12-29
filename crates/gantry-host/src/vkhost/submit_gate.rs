//! Lock-free submit-window gate for buffer destruction.
//!
//! `HostGpu::destroy_buffer` leaves post-submission GPU lifetime to the caller,
//! so `VkHost` does not retire buffers against the GPU timeline and does not
//! hold `buffers` across `vkQueueSubmit2`. However, there is a narrow CPU
//! TOCTOU window in `submit_now` Phase 2 between `verify_lists_still_live`
//! (which drops `buffers_read()`) and `vkQueueSubmit2` returning.
//!
//! [`SubmitBufferGate`] closes that window without locking `buffers` across
//! `vkQueueSubmit2` and without taking any lock or allocating on the normal
//! submit path:
//! - Under `submission` (so at most one submitter is active at a time),
//!   [`SubmitBufferGate::enter`] advances an atomic `phase` counter from even
//!   (`2k`) to odd (`2k + 1`, `SeqCst`) before `verify_lists_still_live` loads
//!   `buf_destroy_epoch` (`SeqCst`).
//! - Dropping the guard immediately after `vkQueueSubmit2` returns advances
//!   `phase` from `2k + 1` to `2k + 2` (`SeqCst`) and wakes waiting destroyers
//!   only when `waiters > 0`.
//! - `destroy_buffer_now` (and `unmap_buffer_now` on `destroy_on_unmap`)
//!   removes the buffer and bumps `buf_destroy_epoch` (`SeqCst`) under
//!   `buffers_write()`, drops `buffers_write()`, and calls
//!   [`SubmitBufferGate::wait_if_active`] before destroying `VkBuffer` and
//!   freeing its memory. If `phase` is even, it returns immediately with no
//!   lock; if `phase` is odd (`seen`), it waits only until `phase != seen` (the
//!   in-progress `vkQueueSubmit2` finishes), never starving behind later
//!   submissions.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

/// Coordinates `submit_now` Phase 2 (`[verify_lists_still_live .. queue_submit]`)
/// with buffer teardown (`release_buffer`) without holding `buffers` across
/// submission.
pub(super) struct SubmitBufferGate {
    /// Even = no submit in the `[verify .. queue_submit]` window.
    /// Odd  = one submit (serialized by `submission`) is inside the window.
    phase: AtomicU64,
    /// Number of `destroy_buffer`/`unmap_buffer` threads waiting on `done`.
    waiters: AtomicU32,
    mutex: Mutex<()>,
    done: Condvar,
}

impl Default for SubmitBufferGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SubmitBufferGate {
    pub(super) fn new() -> Self {
        Self {
            phase: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            mutex: Mutex::new(()),
            done: Condvar::new(),
        }
    }

    /// Enter the `[verify_lists_still_live .. queue_submit]` critical section.
    ///
    /// The caller must hold `submission` so at most one guard exists at a time.
    /// Cost: one `SeqCst` atomic increment on enter; one `SeqCst` atomic
    /// increment and one `SeqCst` load on drop (zero locks, zero allocations
    /// unless a concurrent buffer destroy is actively waiting).
    #[inline]
    pub(super) fn enter(&self) -> SubmitBufferGuard<'_> {
        let prev = self.phase.fetch_add(1, Ordering::SeqCst);
        debug_assert_eq!(
            prev & 1,
            0,
            "SubmitBufferGate::enter requires an externally serialized submitter"
        );
        SubmitBufferGuard { gate: self }
    }

    /// Wait until any `submit_now` Phase 2 that was between
    /// `verify_lists_still_live` and `vkQueueSubmit2` has finished its submit.
    ///
    /// Must be called **after** removing the buffer from `BufferTable`, bumping
    /// `buf_destroy_epoch` (`SeqCst`), and dropping `buffers_write()`.
    #[inline]
    pub(super) fn wait_if_active(&self) {
        let seen = self.phase.load(Ordering::SeqCst);
        if seen & 1 == 0 {
            return;
        }
        self.wait_slow(seen);
    }

    #[cold]
    fn wait_slow(&self, seen: u64) {
        let mut guard = self
            .mutex
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let _waiter = ActiveWaiter::new(&self.waiters);
        while self.phase.load(Ordering::SeqCst) == seen {
            guard = self
                .done
                .wait(guard)
                .unwrap_or_else(|poison| poison.into_inner());
        }
    }
}

/// RAII guard for an active `[verify_lists_still_live .. queue_submit]` window.
pub(super) struct SubmitBufferGuard<'a> {
    gate: &'a SubmitBufferGate,
}

impl Drop for SubmitBufferGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.gate.phase.fetch_add(1, Ordering::SeqCst);
        debug_assert_eq!(prev & 1, 1);
        if self.gate.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .gate
                .mutex
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            self.gate.done.notify_all();
        }
    }
}

struct ActiveWaiter<'a> {
    waiters: &'a AtomicU32,
}

impl<'a> ActiveWaiter<'a> {
    fn new(waiters: &'a AtomicU32) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self { waiters }
    }
}

impl Drop for ActiveWaiter<'_> {
    fn drop(&mut self) {
        self.waiters.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc, RwLock};
    use std::thread;
    use std::time::Duration;

    use gantry_host_api::resource::{BufferDesc, BufferUsage, HostToken};
    use gantry_host_api::GpuError;

    use super::super::BufferTable;
    use super::*;

    #[test]
    fn uncontended_wait_returns_immediately() {
        let gate = SubmitBufferGate::new();
        gate.wait_if_active();
        {
            let _guard = gate.enter();
        }
        gate.wait_if_active();
    }

    #[test]
    fn destroy_waits_for_active_submit_window_and_not_for_later_ones() {
        let gate = Arc::new(SubmitBufferGate::new());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (reentered_tx, reentered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let submit_done = Arc::new(AtomicBool::new(false));

        let g1 = Arc::clone(&gate);
        let sd1 = Arc::clone(&submit_done);
        let submitter = thread::spawn(move || {
            let guard = g1.enter();
            let _ = entered_tx.send(());
            release_rx.recv().unwrap();
            sd1.store(true, Ordering::Release);
            drop(guard);
            // Immediately enter a second submit window; the destroyer that
            // observed the first window must still wake without waiting for
            // this second one to end.
            let _guard2 = g1.enter();
            let _ = reentered_tx.send(());
            done_rx.recv().unwrap();
        });

        entered_rx.recv().unwrap();

        let g2 = Arc::clone(&gate);
        let sd2 = Arc::clone(&submit_done);
        let (wait_done_tx, wait_done_rx) = mpsc::channel();
        let destroyer = thread::spawn(move || {
            g2.wait_if_active();
            let _ = wait_done_tx.send(sd2.load(Ordering::Acquire));
        });

        assert!(
            wait_done_rx
                .recv_timeout(Duration::from_millis(60))
                .is_err(),
            "buffer teardown must wait while the submit window is active"
        );

        release_tx.send(()).unwrap();
        reentered_rx.recv().unwrap();
        let saw_done = wait_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("destroyer must not starve behind a later submit window");
        assert!(
            saw_done,
            "destroyer resumed before the active submit finished"
        );

        done_tx.send(()).unwrap();
        submitter.join().unwrap();
        destroyer.join().unwrap();
    }

    /// Reproduces the Finding 1 TOCTOU window (`verify_lists_still_live` drops
    /// `buffers_read()` before `vkQueueSubmit2`) and proves that with
    /// `SubmitBufferGate` either `verify` rejects a destroyed buffer or
    /// `release_buffer` waits until `vkQueueSubmit2` has finished.
    #[test]
    fn buffer_release_never_overlaps_active_submit_after_verify() {
        let gate = Arc::new(SubmitBufferGate::new());
        let epoch = Arc::new(AtomicU64::new(1));
        let buffers = Arc::new(RwLock::new(BufferTable::<Arc<AtomicBool>>::new(
            HostToken::new(1),
        )));
        let desc = BufferDesc::new(64, BufferUsage::STAGING);

        for _ in 0..200 {
            let released_flag = Arc::new(AtomicBool::new(false));
            let id = buffers
                .write()
                .unwrap()
                .insert(desc, None, Arc::clone(&released_flag));
            let verified_epoch = epoch.load(Ordering::Acquire);

            let (start_tx, start_rx) = mpsc::channel();
            let g_sub = Arc::clone(&gate);
            let e_sub = Arc::clone(&epoch);
            let b_sub = Arc::clone(&buffers);
            let rf_sub = Arc::clone(&released_flag);

            let submit = thread::spawn(move || {
                let _ = start_tx.send(());
                let _guard = g_sub.enter();
                // Mirrors `verify_lists_still_live`: check epoch, re-verify
                // under `buffers_read()`, then drop `buffers_read()`.
                let cur_epoch = e_sub.load(Ordering::SeqCst);
                if cur_epoch != verified_epoch {
                    let table = b_sub.read().unwrap();
                    if table.desc(id).is_err() {
                        return Err(GpuError::InvalidHandle);
                    }
                }
                // Simulated `flush_transitions` + `vkQueueSubmit2` outside
                // `buffers_read()`. The buffer must not have been released yet.
                assert!(
                    !rf_sub.load(Ordering::Acquire),
                    "buffer was released between verify and queue_submit"
                );
                thread::yield_now();
                assert!(
                    !rf_sub.load(Ordering::Acquire),
                    "buffer was released during queue_submit"
                );
                Ok(())
            });

            let g_des = Arc::clone(&gate);
            let e_des = Arc::clone(&epoch);
            let b_des = Arc::clone(&buffers);
            let destroy = thread::spawn(move || {
                start_rx.recv().unwrap();
                let payload = {
                    let mut table = b_des.write().unwrap();
                    let payload = table.destroy(id);
                    e_des.fetch_add(2, Ordering::SeqCst);
                    payload
                };
                if let Some(flag) = payload {
                    g_des.wait_if_active();
                    flag.store(true, Ordering::Release);
                }
            });

            let res = submit.join().unwrap();
            destroy.join().unwrap();
            assert!(res == Ok(()) || res == Err(GpuError::InvalidHandle));
            assert!(released_flag.load(Ordering::Acquire));
        }
    }
}
