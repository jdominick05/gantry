//! V4: the cross-host trace oracle - record a synthetic `HostGpu` script,
//! keep it as versioned JSONL, replay it on another host and compare.
//!
//! The [conformance suite](mod@crate::conformance) asks one host whether it keeps
//! the documented contract. A trace asks a second question: does another host
//! produce the *same observable results* as the host the script was recorded
//! on? A [`RecordingHost`] wraps any `Box<dyn HostGpu>`, forwards every call,
//! and writes down what the caller asked for and what came back. A
//! [`TracePlayer`] runs the same operations on a target host and reports the
//! first divergence in an outcome, a readback or a fence value.
//!
//! ```
//! use gantry_host_api::mock::MockHost;
//! use gantry_host_api::trace::{Report, Trace, TracePlayer, fixture};
//!
//! // Record the synthetic buffer path on one host...
//! let trace = fixture::record_buffer_copy(Box::new(MockHost::new())).unwrap();
//! // ...keep it as canonical JSONL...
//! let jsonl = trace.to_jsonl();
//! assert_eq!(jsonl, fixture::BUFFER_COPY_JSONL);
//! // ...and replay it on another host with its own handles.
//! let trace = Trace::from_jsonl(&jsonl).unwrap();
//! let report = TracePlayer::new(&trace).unwrap().play(&MockHost::new());
//! assert!(matches!(report, Report::Pass { .. }));
//! ```
//!
//! # A trace is a synthetic script
//!
//! A trace is test support, not a capture. Every trace in this repository is
//! written by a function like [`fixture::buffer_copy`] that drives a host
//! through a scripted path with generated data. It holds no game data, no title
//! name, no shader dump, no frame capture and no absolute path, and nothing may
//! be recorded from a running title into this format.
//!
//! # What a trace records, and what it leaves out
//!
//! - **Logical ids.** Every object is named by a logical id: the first buffer
//!   the script creates is buffer 1, the second buffer 2, and so on, per kind.
//!   A trace never holds a host's handle values or a GPU address; the player
//!   maps each logical id to the handle the target returns.
//! - **Expected outcomes.** Every fallible operation carries `ok` or
//!   `error { kind, what }`. The player always compares the kind and requires
//!   a non-empty reason where the kind has one; with
//!   [`TracePlayer::exact_reasons`] it compares the reason too, which only
//!   makes sense against the host the trace was recorded on.
//! - **Observable results.** Readbacks are `expect_hex` (64 bytes or fewer) or
//!   `expect_sha256`, a fence read records its value, and a description query
//!   records the description.
//! - **Payloads.** Writes are hex, or a deterministic [`Pattern`] plus its
//!   SHA-256 so a large upload stays one short line.
//! - **No host bookkeeping.** No timestamps, thread ids, submission counts,
//!   descriptor-flush counts or allocation order. Those are host policy and
//!   stay in the MockHost oracle, [`conformance_with_counters`](crate::conformance_with_counters).
//!
//! # Capabilities: pass, skip, fail
//!
//! The header lists the [`Capability`] flags the script needs. A target whose
//! [`Features`](crate::device::Features) lacks one is a [`Report::Skip`], never
//! a pass. Inside a run, a target that answers
//! [`GpuError::Unsupported`](crate::GpuError::Unsupported) passes only where
//! the trace recorded the same named refusal.
//!
//! # Schema version 1
//!
//! The format is one header line followed by one operation per line, each a
//! JSON object with no whitespace and a fixed key order. [`Trace::to_jsonl`]
//! writes that canonical form; [`Trace::from_jsonl`] reads it (and any valid
//! JSON spelling of the same records) and returns a named [`TraceError`] for
//! an unknown version or a malformed record. The reader and writer are written
//! for this schema alone, so the crate keeps its zero-dependency rule.
//!
//! Version 1 covers the buffer path: buffers, mapping, command lists with
//! buffer barriers and buffer copies, fences, submission and waits. A
//! [`RecordingHost`] still forwards every other call, but it marks the
//! recording unrepresentable, so [`RecordingHost::trace`] returns
//! [`TraceError::Unrecordable`] instead of a trace with a gap. Textures,
//! descriptors, pipelines, draws, presentation and the RFC 0009 growth
//! methods are later schema versions. The shaders and surface they need are
//! the conformance suite's [`Fixtures`](crate::conformance::Fixtures)
//! (host-trace design): a later
//! schema takes each stage from the same provider and presents to the
//! caller's surface, rather than recording shader bytes or window handles.

mod codec;
mod digest;
pub mod fixture;
mod model;
mod player;
mod recorder;

use core::fmt;

pub use codec::{FORMAT, SCHEMA_VERSION};
pub use digest::sha256;
pub use model::{
    BufferBarrier, Capability, ErrorKind, Expect, FenceValue, HEX_LIMIT, Header, Logical,
    MAX_PAYLOAD_BYTES, Outcome, Pattern, Payload, Refusal, Trace, TraceOp,
};
pub use player::{Divergence, Report, TracePlayer};
pub use recorder::RecordingHost;

/// Why a trace could not be read, validated or recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TraceError {
    /// The input has no header line.
    MissingHeader,
    /// The header names a schema version this reader does not know.
    UnknownVersion {
        /// The version the header names.
        version: u64,
    },
    /// A line is not a valid record of schema version 1, or the operations do
    /// not form a valid script (an unknown logical id, a write outside a
    /// mapped window, ...).
    Malformed {
        /// The 1-based JSONL line: the header is line 1, operation `i` is line
        /// `i + 2`.
        line: usize,
        /// The rule the line breaks.
        what: &'static str,
        /// The field the rule concerns, or empty when it concerns the line.
        field: String,
    },
    /// The recorder saw a call schema version 1 cannot express. The call was
    /// still forwarded, but the recording is not a faithful trace.
    Unrecordable {
        /// The first such call.
        call: &'static str,
        /// Why it cannot be recorded.
        what: &'static str,
    },
}

impl TraceError {
    pub(crate) fn malformed(line: usize, what: &'static str, field: &str) -> Self {
        TraceError::Malformed {
            line,
            what,
            field: field.to_owned(),
        }
    }
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TraceError::MissingHeader => f.write_str("trace has no header line"),
            TraceError::UnknownVersion { version } => {
                write!(f, "unknown trace schema version {version}")
            }
            TraceError::Malformed { line, what, field } if field.is_empty() => {
                write!(f, "line {line}: {what}")
            }
            TraceError::Malformed { line, what, field } => {
                write!(f, "line {line}: {what} (`{field}`)")
            }
            TraceError::Unrecordable { call, what } => {
                write!(f, "`{call}` cannot be recorded: {what}")
            }
        }
    }
}

impl std::error::Error for TraceError {}

#[cfg(test)]
mod tests;
