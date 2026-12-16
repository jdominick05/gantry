//! V4: the replay side - run a trace on a target host and compare.

use core::fmt;

use crate::command::{Barrier, BufferCopy, BufferRange, SubmitDesc};
use crate::error::{GpuError, GpuResult};
use crate::handle::{BufferId, CommandListId, FenceId, Id};
use crate::host::HostGpu;
use crate::resource::MappedRange;

use super::TraceError;
use super::digest::sha256;
use super::model::{Capability, Expect, Logical, Outcome, Refusal, Trace, TraceOp};

/// The default bound on a wait the trace recorded without a timeout: ten
/// seconds, generous for any synthetic script and short enough that a target
/// that never signals fails instead of hanging the test.
const DEFAULT_WAIT_LIMIT_NS: u64 = 10_000_000_000;

/// Replays one [`Trace`] on target hosts.
///
/// The player maps each [`Logical`] id to the handle the target returned for
/// the creating operation, runs the operations in order, and stops at the
/// first one whose outcome, readback, fence value or description differs from
/// the trace. Whatever windows are still mapped when it stops are unmapped;
/// other objects are left to the target's owner.
#[derive(Clone, Copy, Debug)]
pub struct TracePlayer<'t> {
    trace: &'t Trace,
    exact_reasons: bool,
    wait_limit_ns: u64,
}

/// What a replay found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Report {
    /// Every operation matched.
    Pass {
        /// How many operations ran.
        ops: usize,
    },
    /// The target lacks a capability the trace requires, so nothing ran. A
    /// skip is not a pass.
    Skip {
        /// The missing capabilities, in header order.
        missing: Vec<Capability>,
    },
    /// An operation diverged; nothing after it ran.
    Fail(Divergence),
}

impl Report {
    /// Whether the replay passed.
    pub const fn passed(&self) -> bool {
        matches!(self, Report::Pass { .. })
    }
}

/// The first operation whose result differs from the trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Divergence {
    /// The operation's index in [`Trace::ops`].
    pub index: usize,
    /// Its JSONL line (the header is line 1).
    pub line: usize,
    /// Its name.
    pub op: &'static str,
    /// What the trace recorded.
    pub expected: String,
    /// What the target did.
    pub actual: String,
}

impl fmt::Display for Divergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "line {} ({}): expected {}, got {}",
            self.line, self.op, self.expected, self.actual
        )
    }
}

/// A mismatch inside one operation, before it is placed in the trace.
struct Mismatch {
    expected: String,
    actual: String,
}

fn mismatch(expected: impl Into<String>, actual: impl Into<String>) -> Mismatch {
    Mismatch {
        expected: expected.into(),
        actual: actual.into(),
    }
}

fn describe_refusal(refusal: &Refusal) -> String {
    format!("error {} {:?}", refusal.kind.name(), refusal.what)
}

fn describe_error(error: GpuError) -> String {
    describe_refusal(&Refusal::of(error))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The target-side state of one replay.
struct Run<'h> {
    host: &'h dyn HostGpu,
    buffers: Vec<BufferId>,
    lists: Vec<CommandListId>,
    fences: Vec<FenceId>,
    windows: Vec<(Logical, MappedRange<'h>)>,
}

/// The target handle a validated trace's logical id names.
fn handle<T>(handles: &[Id<T>], id: Logical) -> Id<T> {
    handles[id as usize - 1]
}

impl<'t> TracePlayer<'t> {
    /// A player for `trace`, which must [validate](Trace::validate).
    pub fn new(trace: &'t Trace) -> Result<Self, TraceError> {
        trace.validate()?;
        Ok(Self {
            trace,
            exact_reasons: false,
            wait_limit_ns: DEFAULT_WAIT_LIMIT_NS,
        })
    }

    /// Also require every refusal's reason text to be identical.
    ///
    /// Off by default: hosts word their reasons differently, and the
    /// documentation names categories. Turn it on to replay a trace against
    /// the kind of host it was recorded on.
    pub const fn exact_reasons(mut self) -> Self {
        self.exact_reasons = true;
        self
    }

    /// Bound every wait the trace recorded without a timeout to `limit`
    /// nanoseconds (ten seconds by default). A recorded timeout is used as it
    /// is.
    pub const fn wait_limit_ns(mut self, limit: u64) -> Self {
        self.wait_limit_ns = limit;
        self
    }

    /// Replay the trace on `host`.
    pub fn play(&self, host: &dyn HostGpu) -> Report {
        let features = host.features();
        let missing: Vec<Capability> = self
            .trace
            .header
            .requires
            .iter()
            .copied()
            .filter(|capability| !capability.present_in(features))
            .collect();
        if !missing.is_empty() {
            return Report::Skip { missing };
        }
        let mut run = Run {
            host,
            buffers: Vec::new(),
            lists: Vec::new(),
            fences: Vec::new(),
            windows: Vec::new(),
        };
        let mut report = Report::Pass {
            ops: self.trace.ops.len(),
        };
        for (index, op) in self.trace.ops.iter().enumerate() {
            if let Err(Mismatch { expected, actual }) = self.step(&mut run, op) {
                report = Report::Fail(Divergence {
                    index,
                    line: index + 2,
                    op: op.name(),
                    expected,
                    actual,
                });
                break;
            }
        }
        for (_, range) in run.windows.drain(..) {
            host.unmap_buffer(range);
        }
        report
    }

    /// Compare a result's outcome with the recorded one.
    fn outcome<T, U>(&self, expected: &Outcome<T>, actual: &GpuResult<U>) -> Result<(), Mismatch> {
        match (expected, actual) {
            (Ok(_), Ok(_)) => Ok(()),
            (Err(refusal), Err(error)) if refusal.matches(*error, self.exact_reasons) => Ok(()),
            (Err(refusal), Err(error)) => {
                Err(mismatch(describe_refusal(refusal), describe_error(*error)))
            }
            (Ok(_), Err(error)) => Err(mismatch("ok", describe_error(*error))),
            (Err(refusal), Ok(_)) => Err(mismatch(describe_refusal(refusal), "ok")),
        }
    }

    /// Compare a creating operation and remember the target's handle.
    fn created<T>(
        &self,
        handles: &mut Vec<Id<T>>,
        expected: &Outcome<Logical>,
        actual: GpuResult<Id<T>>,
    ) -> Result<(), Mismatch> {
        self.outcome(expected, &actual)?;
        if let Ok(id) = actual {
            handles.push(id);
        }
        Ok(())
    }

    fn step<'h>(&self, run: &mut Run<'h>, op: &TraceOp) -> Result<(), Mismatch> {
        let host = run.host;
        match op {
            TraceOp::CreateBuffer { desc, outcome } => {
                self.created(&mut run.buffers, outcome, host.create_buffer(desc))
            }
            TraceOp::DestroyBuffer { buffer } => {
                host.destroy_buffer(handle(&run.buffers, *buffer));
                Ok(())
            }
            TraceOp::BufferDesc { buffer, outcome } => {
                let actual = host.buffer_desc(handle(&run.buffers, *buffer));
                self.outcome(outcome, &actual)?;
                match (outcome, actual) {
                    (Ok(expected), Ok(actual)) if *expected != actual => {
                        Err(mismatch(format!("{expected:?}"), format!("{actual:?}")))
                    }
                    _ => Ok(()),
                }
            }
            TraceOp::BufferAddress { buffer, outcome } => {
                self.outcome(outcome, &host.buffer_address(handle(&run.buffers, *buffer)))
            }
            TraceOp::Map {
                buffer,
                offset,
                size,
                outcome,
            } => {
                let actual = host.map_buffer(handle(&run.buffers, *buffer), *offset, *size);
                let checked = self.outcome(outcome, &actual);
                // Keep even a window the trace says should have been refused,
                // so the replay's cleanup unmaps it after the divergence.
                if let Ok(range) = actual {
                    run.windows.push((*buffer, range));
                }
                checked
            }
            TraceOp::Write {
                buffer,
                offset,
                data,
                outcome,
            } => {
                let range = run.window(*buffer);
                self.outcome(outcome, &range.write(*offset, &data.bytes()))
            }
            TraceOp::Read {
                buffer,
                offset,
                size,
                outcome,
            } => {
                let range = run.window(*buffer);
                let mut actual = vec![0; *size as usize];
                let result = range.read(*offset, &mut actual);
                self.outcome(outcome, &result)?;
                match outcome {
                    Ok(expect) if result.is_ok() && !expect.matches(&actual) => {
                        Err(readback_mismatch(expect, &actual))
                    }
                    _ => Ok(()),
                }
            }
            TraceOp::Unmap { buffer } => {
                let index = run
                    .windows
                    .iter()
                    .position(|(mapped, _)| mapped == buffer)
                    .expect("a validated trace unmaps a mapped window");
                let (_, range) = run.windows.remove(index);
                host.unmap_buffer(range);
                Ok(())
            }
            TraceOp::CreateCommandList { kind, outcome } => {
                self.created(&mut run.lists, outcome, host.create_command_list(*kind))
            }
            TraceOp::DestroyCommandList { list } => {
                host.destroy_command_list(handle(&run.lists, *list));
                Ok(())
            }
            TraceOp::BeginCommandList { list, outcome } => {
                self.outcome(outcome, &host.begin_command_list(handle(&run.lists, *list)))
            }
            TraceOp::EndCommandList { list, outcome } => {
                self.outcome(outcome, &host.end_command_list(handle(&run.lists, *list)))
            }
            TraceOp::ResetCommandList { list, outcome } => {
                self.outcome(outcome, &host.reset_command_list(handle(&run.lists, *list)))
            }
            TraceOp::Barriers {
                list,
                barriers,
                outcome,
            } => {
                let batch: Vec<Barrier> = barriers
                    .iter()
                    .map(|barrier| {
                        Barrier::buffer(
                            handle(&run.buffers, barrier.buffer),
                            barrier.before,
                            barrier.after,
                        )
                    })
                    .collect();
                self.outcome(outcome, &host.barriers(handle(&run.lists, *list), &batch))
            }
            TraceOp::CopyBuffer {
                list,
                src,
                src_offset,
                size,
                dst,
                dst_offset,
                outcome,
            } => {
                let copy = BufferCopy::new(
                    BufferRange::new(handle(&run.buffers, *src), *src_offset, *size),
                    handle(&run.buffers, *dst),
                    *dst_offset,
                );
                self.outcome(outcome, &host.copy_buffer(handle(&run.lists, *list), &copy))
            }
            TraceOp::CreateFence { initial, outcome } => {
                self.created(&mut run.fences, outcome, host.create_fence(*initial))
            }
            TraceOp::DestroyFence { fence } => {
                host.destroy_fence(handle(&run.fences, *fence));
                Ok(())
            }
            TraceOp::FenceValue { fence, outcome } => {
                let actual = host.fence_value(handle(&run.fences, *fence));
                self.outcome(outcome, &actual)?;
                match (outcome, actual) {
                    (Ok(expected), Ok(actual)) if *expected != actual => Err(mismatch(
                        format!("fence value {expected}"),
                        format!("fence value {actual}"),
                    )),
                    _ => Ok(()),
                }
            }
            TraceOp::Submit {
                lists,
                wait,
                signal,
                outcome,
            } => {
                let lists: Vec<CommandListId> =
                    lists.iter().map(|list| handle(&run.lists, *list)).collect();
                let mut desc = SubmitDesc::new(&lists);
                if let Some(wait) = wait {
                    desc = desc.waiting_on(handle(&run.fences, wait.fence), wait.value);
                }
                if let Some(signal) = signal {
                    desc = desc.signalling(handle(&run.fences, signal.fence), signal.value);
                }
                self.outcome(outcome, &host.submit(&desc))
            }
            TraceOp::WaitFence {
                fence,
                value,
                timeout_ns,
                outcome,
            } => {
                let timeout = timeout_ns.unwrap_or(self.wait_limit_ns);
                let actual = host.wait_fence(handle(&run.fences, *fence), *value, Some(timeout));
                self.outcome(outcome, &actual)
            }
            TraceOp::WaitIdle { outcome } => self.outcome(outcome, &host.wait_idle()),
        }
    }
}

impl<'h> Run<'h> {
    /// The live window on `buffer`; a validated trace only reads and writes
    /// mapped buffers, and a map the target refused has already failed the
    /// replay.
    fn window(&mut self, buffer: Logical) -> &mut MappedRange<'h> {
        self.windows
            .iter_mut()
            .find(|(mapped, _)| *mapped == buffer)
            .map(|(_, range)| range)
            .expect("a validated trace reads and writes mapped windows")
    }
}

/// Name a readback mismatch: the first differing byte for hex, the digest
/// otherwise.
fn readback_mismatch(expect: &Expect, actual: &[u8]) -> Mismatch {
    match expect {
        Expect::Hex(expected) => {
            let at = expected
                .iter()
                .zip(actual)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            mismatch(
                format!(
                    "readback {} (byte {at} = {:#04x})",
                    hex(expected),
                    expected[at]
                ),
                format!("readback {} (byte {at} = {:#04x})", hex(actual), actual[at]),
            )
        }
        Expect::Sha256(digest) => mismatch(
            format!("readback sha256 {}", hex(digest)),
            format!("readback sha256 {}", hex(&sha256(actual))),
        ),
    }
}
