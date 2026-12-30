//! Device-loss coordination and fault-report formatting for [`VkHost`](super::VkHost).
//!
//! When any Vulkan call observes `VK_ERROR_DEVICE_LOST`:
//! - Exactly one thread queries `VK_EXT_device_fault` **before** anything in
//!   the loss handler touches the device (such as draining idle command pools).
//! - Any racing thread that observes device loss while that report is being
//!   written waits up to [`LOSS_REPORT_WAIT_TIMEOUT`] so it does not return
//!   `GpuError::DeviceLost` (letting the caller abort) before the fault lines
//!   hit stderr; if the wait expires, it logs one line noting that another
//!   thread is still writing the report.
//! - When the driver offers no fault information (extension absent, query
//!   failed, or empty payload), one line still states that the device was lost,
//!   at which call, and the last finished and last submitted timeline values.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use ash::vk;

use crate::context::DeviceFaultQuery;

/// Maximum time a second thread waits for the first thread's fault report
/// before logging that another thread is writing it and returning.
pub(super) const LOSS_REPORT_WAIT_TIMEOUT: Duration = Duration::from_secs(2);

const STATE_LIVE: u8 = 0;
const STATE_REPORTING: u8 = 1;
const STATE_REPORTED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LossState {
    Live,
    Reporting,
    Reported,
}

/// Outcome of [`DeviceLossGate::report_with_timeout`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LossReportOutcome {
    /// This thread won the first transition and wrote the fault report.
    Reported,
    /// Another thread was writing the report and finished within the wait bound.
    WaitedForReport,
    /// Another thread was still writing the report when the bounded wait expired.
    TimedOutWaiting,
    /// The report had already completed before this thread arrived.
    AlreadyReported,
}

/// Single-shot device-loss latch with bounded waiting for racing threads.
///
/// The hot-path `is_lost()` check is a single `Acquire` load with no lock.
pub(super) struct DeviceLossGate {
    atomic: AtomicU8,
    state: Mutex<LossState>,
    done: Condvar,
    /// Threads that entered the wait, counted under the state lock.
    #[cfg(test)]
    waiters: std::sync::atomic::AtomicUsize,
}

impl Default for DeviceLossGate {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceLossGate {
    pub(super) fn new() -> Self {
        Self {
            atomic: AtomicU8::new(STATE_LIVE),
            state: Mutex::new(LossState::Live),
            done: Condvar::new(),
            #[cfg(test)]
            waiters: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Lock-free check of whether device loss has been observed.
    #[inline]
    pub(super) fn is_lost(&self) -> bool {
        self.atomic.load(Ordering::Acquire) != STATE_LIVE
    }

    /// Transition straight to `Reported` without running a fault query (used by
    /// `mark_device_lost` in live-device tests where `vkGetDeviceFaultInfoEXT`
    /// would be invalid usage). Returns `true` only on the first transition.
    #[cfg(test)]
    pub(super) fn mark_lost_without_report(&self) -> bool {
        if self.atomic.load(Ordering::Acquire) != STATE_LIVE {
            return false;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if *guard != LossState::Live {
            return false;
        }
        *guard = LossState::Reported;
        self.atomic.store(STATE_REPORTED, Ordering::Release);
        self.done.notify_all();
        true
    }

    /// Coordinate a single fault report across racing threads.
    ///
    /// - The first thread runs `report` before anything else touches the
    ///   device, marks the report complete (even if `report` unwinds) so
    ///   waiting threads unblock immediately, and then runs `after_report`
    ///   (such as draining idle command pools).
    /// - A thread arriving while `report` is running waits up to `timeout`; if
    ///   still in progress when the deadline passes, it invokes `on_timeout`.
    pub(super) fn report_with_timeout(
        &self,
        timeout: Duration,
        report: impl FnOnce(),
        after_report: impl FnOnce(),
        on_timeout: impl FnOnce(),
    ) -> LossReportOutcome {
        if self.atomic.load(Ordering::Acquire) == STATE_REPORTED {
            return LossReportOutcome::AlreadyReported;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match *guard {
            LossState::Live => {
                *guard = LossState::Reporting;
                self.atomic.store(STATE_REPORTING, Ordering::Release);
                drop(guard);
                {
                    let _finish = FinishReport { gate: self };
                    report();
                }
                after_report();
                LossReportOutcome::Reported
            }
            LossState::Reporting => {
                #[cfg(test)]
                self.waiters.fetch_add(1, Ordering::Release);
                let deadline = Instant::now() + timeout;
                while *guard == LossState::Reporting {
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if remaining.is_zero() {
                        break;
                    }
                    let (next, result) = self
                        .done
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|poison| poison.into_inner());
                    guard = next;
                    if result.timed_out() {
                        break;
                    }
                }
                let finished = *guard == LossState::Reported;
                drop(guard);
                if finished {
                    LossReportOutcome::WaitedForReport
                } else {
                    on_timeout();
                    LossReportOutcome::TimedOutWaiting
                }
            }
            LossState::Reported => LossReportOutcome::AlreadyReported,
        }
    }
}

struct FinishReport<'a> {
    gate: &'a DeviceLossGate,
}

impl Drop for FinishReport<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .gate
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        *guard = LossState::Reported;
        self.gate.atomic.store(STATE_REPORTED, Ordering::Release);
        self.gate.done.notify_all();
    }
}

/// Format the `[vk-fault]` lines for a device-loss query.
///
/// Whenever the driver supplies no fault information (extension unavailable,
/// query failed, or empty payload), returns exactly one line stating that the
/// device was lost, at `site`, with the last finished (`completed`) and last
/// submitted (`submitted`) timeline values.
pub(super) fn format_loss_report(
    site: &str,
    completed: u64,
    submitted: u64,
    query: &DeviceFaultQuery,
) -> Vec<String> {
    match query {
        DeviceFaultQuery::ExtensionUnavailable => vec![format!(
            "[vk-fault] device lost at {site} (timeline completed={completed} submitted={submitted}): no fault information (VK_EXT_device_fault not enabled)"
        )],
        DeviceFaultQuery::CountQueryFailed(res) => vec![format!(
            "[vk-fault] device lost at {site} (timeline completed={completed} submitted={submitted}): no fault information (count query returned {res:?})"
        )],
        DeviceFaultQuery::Info {
            result,
            description,
            addresses,
            vendors,
            vendor_binary_size,
        } => {
            let query_ok = *result == vk::Result::SUCCESS || *result == vk::Result::INCOMPLETE;
            let has_info = query_ok
                && (!description.is_empty()
                    || !addresses.is_empty()
                    || !vendors.is_empty()
                    || *vendor_binary_size != 0);
            if !has_info {
                return vec![format!(
                    "[vk-fault] device lost at {site} (timeline completed={completed} submitted={submitted}): no fault information (res={result:?})"
                )];
            }
            let mut lines = Vec::with_capacity(1 + addresses.len() + vendors.len());
            lines.push(format!(
                "[vk-fault] device lost at {site} (timeline completed={completed} submitted={submitted}) res={result:?} desc={description:?} addrs={} vendors={} vendor_bin={vendor_binary_size}",
                addresses.len(),
                vendors.len()
            ));
            for (i, a) in addresses.iter().enumerate() {
                lines.push(format!(
                    "[vk-fault]   addr[{i}]: type={:?} reported={:#018x} precision={:#x}",
                    a.address_type, a.reported_address, a.address_precision
                ));
            }
            for (i, v) in vendors.iter().enumerate() {
                lines.push(format!(
                    "[vk-fault]   vendor[{i}]: desc={:?} code={:#x} data={:#x}",
                    v.description, v.fault_code, v.fault_data
                ));
            }
            lines
        }
    }
}

/// One-line diagnostic emitted by a racing thread whose bounded wait expired
/// while the winning thread is still writing the fault report.
pub(super) fn format_other_thread_reporting(site: &str, completed: u64, submitted: u64) -> String {
    format!(
        "[vk-fault] device lost at {site} (timeline completed={completed} submitted={submitted}): another thread is writing the fault report"
    )
}

/// The line for a fault entry whose reported address is 0. No buffer can be
/// mapped to it, and the kind of the entry says what the 0 stands for.
pub(super) fn null_fault_line(
    index: usize,
    kind: vk::DeviceFaultAddressTypeEXT,
    precision: vk::DeviceSize,
) -> String {
    use vk::DeviceFaultAddressTypeEXT as Kind;
    let meaning = match kind {
        Kind::READ_INVALID => "an invalid read at a null or near-null address",
        Kind::WRITE_INVALID => "an invalid write at a null or near-null address",
        Kind::EXECUTE_INVALID => "an invalid execution at a null or near-null address",
        Kind::INSTRUCTION_POINTER_UNKNOWN
        | Kind::INSTRUCTION_POINTER_INVALID
        | Kind::INSTRUCTION_POINTER_FAULT => "an instruction pointer the driver did not report",
        _ => "no kind of access: a placeholder, not a null access",
    };
    format!(
        "[vk-fault]   addr[{index}] type={kind:?} address 0 precision={precision:#x}: {meaning}"
    )
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{mpsc, Arc};
    use std::thread;

    use super::*;
    use crate::context::DeviceFaultVendorEntry;

    #[test]
    fn fault_addresses_are_read_only_from_a_query_the_driver_answered() {
        let query = |result| DeviceFaultQuery::Info {
            result,
            description: String::new(),
            addresses: vec![vk::DeviceFaultAddressInfoEXT::default()],
            vendors: Vec::new(),
            vendor_binary_size: 0,
        };
        assert_eq!(query(vk::Result::SUCCESS).addresses().len(), 1);
        assert_eq!(query(vk::Result::INCOMPLETE).addresses().len(), 1);
        let failed = query(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert!(failed.addresses().is_empty());
        assert!(DeviceFaultQuery::ExtensionUnavailable
            .addresses()
            .is_empty());
    }

    #[test]
    fn fault_query_runs_once_before_device_cleanup_and_second_thread_waits_for_report() {
        let gate = Arc::new(DeviceLossGate::new());
        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let report_calls = Arc::new(AtomicUsize::new(0));
        let cleanup_calls = Arc::new(AtomicUsize::new(0));
        let report_written = Arc::new(AtomicBool::new(false));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let g1 = Arc::clone(&gate);
        let e1 = Arc::clone(&events);
        let rc1 = Arc::clone(&report_calls);
        let cc1 = Arc::clone(&cleanup_calls);
        let rw1 = Arc::clone(&report_written);
        let t1 = thread::spawn(move || {
            g1.report_with_timeout(
                Duration::from_secs(5),
                || {
                    rc1.fetch_add(1, Ordering::SeqCst);
                    e1.lock().unwrap().push("query_and_write");
                    let _ = entered_tx.send(());
                    release_rx.recv().unwrap();
                    rw1.store(true, Ordering::Release);
                },
                || {
                    cc1.fetch_add(1, Ordering::SeqCst);
                    e1.lock().unwrap().push("drain_pools");
                },
                || panic!("winning thread must not time out"),
            )
        });

        // Wait until Thread 1 is actively querying/writing the fault report.
        entered_rx.recv().unwrap();
        assert!(gate.is_lost());

        let g2 = Arc::clone(&gate);
        let rc2 = Arc::clone(&report_calls);
        let rw2 = Arc::clone(&report_written);
        let (t2_done_tx, t2_done_rx) = mpsc::channel();
        let t2 = thread::spawn(move || {
            let outcome = g2.report_with_timeout(
                Duration::from_secs(5),
                || {
                    rc2.fetch_add(1, Ordering::SeqCst);
                },
                || panic!("second thread must not run after_report"),
                || panic!("second thread must wait for report within timeout"),
            );
            let saw_written = rw2.load(Ordering::Acquire);
            let _ = t2_done_tx.send((outcome, saw_written));
        });

        // Thread 2 must still be waiting while Thread 1 has not finished the report.
        assert!(
            t2_done_rx.recv_timeout(Duration::from_millis(60)).is_err(),
            "second thread returned before the fault report was written"
        );

        // Release Thread 1 to finish writing the report.
        release_tx.send(()).unwrap();
        let (outcome2, saw_written) = t2_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(outcome2, LossReportOutcome::WaitedForReport);
        assert!(
            saw_written,
            "second thread returned before the report flag became visible"
        );
        assert_eq!(t1.join().unwrap(), LossReportOutcome::Reported);
        t2.join().unwrap();

        // A third call after completion returns immediately without re-querying.
        let outcome3 = gate.report_with_timeout(
            Duration::from_secs(5),
            || panic!("must not query a second time"),
            || panic!("must not clean up a second time"),
            || panic!("must not time out after report completed"),
        );
        assert_eq!(outcome3, LossReportOutcome::AlreadyReported);
        assert_eq!(report_calls.load(Ordering::SeqCst), 1);
        assert_eq!(cleanup_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            *events.lock().unwrap(),
            vec!["query_and_write", "drain_pools"]
        );
    }

    #[test]
    fn second_thread_reports_when_bounded_wait_expires() {
        let gate = Arc::new(DeviceLossGate::new());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            g1.report_with_timeout(
                Duration::from_secs(5),
                || {
                    let _ = entered_tx.send(());
                    release_rx.recv().unwrap();
                },
                || {},
                || {},
            )
        });

        entered_rx.recv().unwrap();

        let timed_out_msg = Arc::new(Mutex::new(None::<String>));
        let msg_clone = Arc::clone(&timed_out_msg);
        let outcome = gate.report_with_timeout(
            Duration::from_millis(40),
            || panic!("second thread must not query"),
            || panic!("second thread must not clean up"),
            || {
                *msg_clone.lock().unwrap() =
                    Some(format_other_thread_reporting("acquire_next_image", 12, 15));
            },
        );
        assert_eq!(outcome, LossReportOutcome::TimedOutWaiting);
        let line = timed_out_msg
            .lock()
            .unwrap()
            .clone()
            .expect("timeout callback must log a line");
        assert!(line.contains("device lost"), "{line}");
        assert!(line.contains("acquire_next_image"), "{line}");
        assert!(line.contains("completed=12"), "{line}");
        assert!(line.contains("submitted=15"), "{line}");
        assert!(line.contains("another thread"), "{line}");

        release_tx.send(()).unwrap();
        assert_eq!(t1.join().unwrap(), LossReportOutcome::Reported);
    }

    #[test]
    fn no_fault_info_variants_emit_one_line_with_site_and_timeline() {
        let cases = [
            DeviceFaultQuery::ExtensionUnavailable,
            DeviceFaultQuery::CountQueryFailed(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            DeviceFaultQuery::Info {
                result: vk::Result::SUCCESS,
                description: String::new(),
                addresses: Vec::new(),
                vendors: Vec::new(),
                vendor_binary_size: 0,
            },
            DeviceFaultQuery::Info {
                result: vk::Result::ERROR_DEVICE_LOST,
                description: "ignored on error".into(),
                addresses: Vec::new(),
                vendors: Vec::new(),
                vendor_binary_size: 0,
            },
        ];
        for query in &cases {
            let lines = format_loss_report("present", 41, 45, query);
            assert_eq!(lines.len(), 1, "expected one line for {query:?}: {lines:?}");
            let line = &lines[0];
            assert!(line.contains("device lost"), "{line}");
            assert!(line.contains("present"), "{line}");
            assert!(line.contains("completed=41"), "{line}");
            assert!(line.contains("submitted=45"), "{line}");
        }
    }

    #[test]
    fn fault_info_formats_header_addresses_and_vendors() {
        let query = DeviceFaultQuery::Info {
            result: vk::Result::SUCCESS,
            description: "page fault".into(),
            addresses: vec![vk::DeviceFaultAddressInfoEXT {
                address_type: vk::DeviceFaultAddressTypeEXT::READ_INVALID,
                reported_address: 0x0000_0001_2345_6000,
                address_precision: 0x1000,
            }],
            vendors: vec![DeviceFaultVendorEntry {
                description: "mmu".into(),
                fault_code: 0x7,
                fault_data: 0x99,
            }],
            vendor_binary_size: 16,
        };
        let lines = format_loss_report("submit", 10, 12, &query);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(lines[0].contains("device lost at submit"));
        assert!(lines[0].contains("completed=10 submitted=12"));
        assert!(lines[0].contains("page fault"));
        assert!(lines[1].contains("0x0000000123456000"));
        assert!(lines[2].contains("mmu"));
    }

    #[test]
    fn a_fault_at_address_zero_names_the_kind_of_entry() {
        use vk::DeviceFaultAddressTypeEXT as Kind;
        let line = null_fault_line(2, Kind::READ_INVALID, 0x1000);
        assert!(line.contains("addr[2]"), "{line}");
        assert!(line.contains("precision=0x1000"), "{line}");
        assert!(line.contains("invalid read at a null"), "{line}");
        let line = null_fault_line(0, Kind::WRITE_INVALID, 4);
        assert!(line.contains("invalid write at a null"), "{line}");
        let line = null_fault_line(0, Kind::INSTRUCTION_POINTER_UNKNOWN, 0);
        assert!(line.contains("instruction pointer"), "{line}");
        let line = null_fault_line(0, Kind::NONE, 0);
        assert!(line.contains("placeholder"), "{line}");
    }

    #[test]
    fn panic_in_report_still_releases_waiting_thread() {
        let gate = Arc::new(DeviceLossGate::new());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let g1 = Arc::clone(&gate);
        let t1 = thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                g1.report_with_timeout(
                    Duration::from_secs(5),
                    || {
                        let _ = entered_tx.send(());
                        release_rx.recv().unwrap();
                        panic!("simulated failure inside fault reporter");
                    },
                    || panic!("after_report must not run after panic"),
                    || {},
                );
            }));
        });

        entered_rx.recv().unwrap();
        let g2 = Arc::clone(&gate);
        let (done_tx, done_rx) = mpsc::channel();
        let t2 = thread::spawn(move || {
            let outcome = g2.report_with_timeout(
                Duration::from_secs(5),
                || {},
                || {},
                || panic!("waiter must unblock when reporter unwinds"),
            );
            let _ = done_tx.send(outcome);
        });

        // The report may end only once the second thread waits for it.
        let deadline = Instant::now() + Duration::from_secs(5);
        while gate.waiters.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "the second thread never waited");
            thread::yield_now();
        }
        release_tx.send(()).unwrap();
        let outcome = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(outcome, LossReportOutcome::WaitedForReport);
        t1.join().unwrap();
        t2.join().unwrap();
    }
}
