//! V4: the trace model - one header and the ordered operations of a script.
//!
//! The model is the canonical form; JSONL is one encoding of it
//! ([`Trace::to_jsonl`], [`Trace::from_jsonl`]). Every operation names objects
//! by [`Logical`] id and carries the outcome the recording host produced, so a
//! player can hold another host to the same results without knowing either
//! host's handles.

use std::collections::BTreeSet;

use crate::command::CommandListKind;
use crate::device::{Api, Features};
use crate::error::GpuError;
use crate::resource::{BufferDesc, ResourceState};

use super::TraceError;
use super::digest::sha256;

/// A logical object id: the `n`th object of its kind the script created
/// successfully, counting from 1.
///
/// Buffers, command lists and fences are numbered independently, and a
/// destroyed object keeps its id, so a later use of it replays as a stale
/// handle.
pub type Logical = u32;

/// The largest readback recorded as `expect_hex`; a larger one is recorded as
/// `expect_sha256`.
pub const HEX_LIMIT: usize = 64;

/// The largest payload or readback a trace may describe, in bytes (256 MiB).
///
/// The bound keeps a malformed trace from asking the player for an unbounded
/// allocation; a synthetic script never comes near it.
pub const MAX_PAYLOAD_BYTES: u64 = 1 << 28;

/// An optional [`Features`] flag a trace needs: one per boolean field.
///
/// A target that lacks one skips the trace rather than passing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Capability {
    /// [`Features::timeline_fences`]: every fence operation needs it.
    TimelineFences,
    /// [`Features::descriptor_buffers`].
    DescriptorBuffers,
    /// [`Features::dynamic_rendering`].
    DynamicRendering,
    /// [`Features::single_plane_swapchain`].
    SinglePlaneSwapchain,
    /// [`Features::coherent_memory`].
    CoherentMemory,
    /// [`Features::indirect_draws`].
    IndirectDraws,
    /// [`Features::queries`].
    Queries,
    /// [`Features::timestamps`].
    Timestamps,
    /// [`Features::mesh_shaders`].
    MeshShaders,
    /// [`Features::sparse_resources`].
    SparseResources,
}

impl Capability {
    /// Every capability, in canonical order.
    pub const ALL: [Capability; 10] = [
        Capability::TimelineFences,
        Capability::DescriptorBuffers,
        Capability::DynamicRendering,
        Capability::SinglePlaneSwapchain,
        Capability::CoherentMemory,
        Capability::IndirectDraws,
        Capability::Queries,
        Capability::Timestamps,
        Capability::MeshShaders,
        Capability::SparseResources,
    ];

    /// The name a trace header uses, which is the [`Features`] field name.
    pub const fn name(self) -> &'static str {
        match self {
            Capability::TimelineFences => "timeline_fences",
            Capability::DescriptorBuffers => "descriptor_buffers",
            Capability::DynamicRendering => "dynamic_rendering",
            Capability::SinglePlaneSwapchain => "single_plane_swapchain",
            Capability::CoherentMemory => "coherent_memory",
            Capability::IndirectDraws => "indirect_draws",
            Capability::Queries => "queries",
            Capability::Timestamps => "timestamps",
            Capability::MeshShaders => "mesh_shaders",
            Capability::SparseResources => "sparse_resources",
        }
    }

    /// The capability a header name stands for.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|cap| cap.name() == name)
    }

    /// Whether `features` reports the capability.
    pub const fn present_in(self, features: &Features) -> bool {
        match self {
            Capability::TimelineFences => features.timeline_fences,
            Capability::DescriptorBuffers => features.descriptor_buffers,
            Capability::DynamicRendering => features.dynamic_rendering,
            Capability::SinglePlaneSwapchain => features.single_plane_swapchain,
            Capability::CoherentMemory => features.coherent_memory,
            Capability::IndirectDraws => features.indirect_draws,
            Capability::Queries => features.queries,
            Capability::Timestamps => features.timestamps,
            Capability::MeshShaders => features.mesh_shaders,
            Capability::SparseResources => features.sparse_resources,
        }
    }
}

/// What the trace's first line declares.
///
/// The schema version and the payload encoding (hex) are fixed by the codec
/// and are not fields: a reader that accepts the header has already checked
/// them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// The API of the host the script was recorded on. Informational: the
    /// player replays on any host.
    pub source_api: Api,
    /// The capabilities the script needs, in [`Capability::ALL`] order with
    /// no repeats.
    pub requires: Vec<Capability>,
}

/// One trace: a header and the operations, in the order they ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    /// The first line.
    pub header: Header,
    /// One operation per following line.
    pub ops: Vec<TraceOp>,
}

/// The category of a recorded [`GpuError`], named as a trace spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// [`GpuError::OutOfMemory`].
    OutOfMemory,
    /// [`GpuError::DeviceLost`].
    DeviceLost,
    /// [`GpuError::InvalidHandle`].
    InvalidHandle,
    /// [`GpuError::InvalidArgument`].
    InvalidArgument,
    /// [`GpuError::Unsupported`].
    Unsupported,
    /// [`GpuError::OutOfRange`].
    OutOfRange,
    /// [`GpuError::Timeout`].
    Timeout,
    /// [`GpuError::SurfaceLost`].
    SurfaceLost,
    /// [`GpuError::OutOfDate`].
    OutOfDate,
    /// [`GpuError::HostClosed`].
    HostClosed,
}

impl ErrorKind {
    /// Every kind, in declaration order.
    pub const ALL: [ErrorKind; 10] = [
        ErrorKind::OutOfMemory,
        ErrorKind::DeviceLost,
        ErrorKind::InvalidHandle,
        ErrorKind::InvalidArgument,
        ErrorKind::Unsupported,
        ErrorKind::OutOfRange,
        ErrorKind::Timeout,
        ErrorKind::SurfaceLost,
        ErrorKind::OutOfDate,
        ErrorKind::HostClosed,
    ];

    /// The kind of `error`.
    pub const fn of(error: GpuError) -> Self {
        match error {
            GpuError::OutOfMemory => ErrorKind::OutOfMemory,
            GpuError::DeviceLost => ErrorKind::DeviceLost,
            GpuError::InvalidHandle => ErrorKind::InvalidHandle,
            GpuError::InvalidArgument(_) => ErrorKind::InvalidArgument,
            GpuError::Unsupported(_) => ErrorKind::Unsupported,
            GpuError::OutOfRange => ErrorKind::OutOfRange,
            GpuError::Timeout => ErrorKind::Timeout,
            GpuError::SurfaceLost => ErrorKind::SurfaceLost,
            GpuError::OutOfDate => ErrorKind::OutOfDate,
            GpuError::HostClosed => ErrorKind::HostClosed,
        }
    }

    /// The name a trace uses.
    pub const fn name(self) -> &'static str {
        match self {
            ErrorKind::OutOfMemory => "out_of_memory",
            ErrorKind::DeviceLost => "device_lost",
            ErrorKind::InvalidHandle => "invalid_handle",
            ErrorKind::InvalidArgument => "invalid_argument",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::OutOfRange => "out_of_range",
            ErrorKind::Timeout => "timeout",
            ErrorKind::SurfaceLost => "surface_lost",
            ErrorKind::OutOfDate => "out_of_date",
            ErrorKind::HostClosed => "host_closed",
        }
    }

    /// The kind a trace name stands for.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// Whether the host supplies the reason ([`GpuError::InvalidArgument`]
    /// and [`GpuError::Unsupported`]) rather than a fixed message.
    pub const fn names_its_rule(self) -> bool {
        matches!(self, ErrorKind::InvalidArgument | ErrorKind::Unsupported)
    }
}

/// A recorded refusal: the error's kind and its reason text.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Refusal {
    /// The category.
    pub kind: ErrorKind,
    /// [`GpuError::message`]: the host's reason for `invalid_argument` and
    /// `unsupported`, the fixed message otherwise.
    pub what: String,
}

impl Refusal {
    /// The refusal `error` is.
    pub fn of(error: GpuError) -> Self {
        Self {
            kind: ErrorKind::of(error),
            what: error.message().to_owned(),
        }
    }

    /// Whether `error` is this refusal.
    ///
    /// The kind must match, and a kind that names its rule must name one. With
    /// `exact_reason` the reason text must also be identical; without it any
    /// wording passes, because the documentation names categories, not one
    /// host's sentences.
    pub fn matches(&self, error: GpuError, exact_reason: bool) -> bool {
        let what = error.message();
        ErrorKind::of(error) == self.kind
            && (!self.kind.names_its_rule() || !what.is_empty())
            && (!exact_reason || what == self.what)
    }
}

/// What a fallible operation returned: its value on success, the refusal
/// otherwise.
pub type Outcome<T> = Result<T, Refusal>;

/// A deterministic byte stream for a large write: xorshift32 from `seed`.
///
/// Each step is `x ^= x << 13; x ^= x >> 17; x ^= x << 5`, and each state is
/// emitted as four little-endian bytes, truncated to `len`. The period is
/// 2^32 - 1 steps, so no 4-byte word repeats inside any payload a trace can
/// describe, and a copy that lands at the wrong offset or drops a word cannot
/// read back the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pattern {
    /// The non-zero starting state.
    pub seed: u32,
    /// How many bytes the pattern has.
    pub len: u64,
}

impl Pattern {
    /// `len` bytes of xorshift32 from `seed`.
    pub const fn xorshift32(seed: u32, len: u64) -> Self {
        Self { seed, len }
    }

    /// The bytes the pattern stands for.
    pub fn bytes(&self) -> Vec<u8> {
        let len = usize::try_from(self.len).expect("a pattern fits in memory");
        let mut out = Vec::with_capacity(len);
        let mut state = self.seed;
        while out.len() < len {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let take = (len - out.len()).min(4);
            out.extend_from_slice(&state.to_le_bytes()[..take]);
        }
        out
    }
}

/// The bytes a write puts into a mapped window.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Payload {
    /// Literal bytes, written as hex.
    Hex(Vec<u8>),
    /// A generated stream, written as its parameters and its SHA-256.
    Pattern(Pattern),
}

impl Payload {
    /// The payload's length in bytes.
    pub fn len(&self) -> u64 {
        match self {
            Payload::Hex(bytes) => bytes.len() as u64,
            Payload::Pattern(pattern) => pattern.len,
        }
    }

    /// Whether the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes the payload writes.
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Payload::Hex(bytes) => bytes.clone(),
            Payload::Pattern(pattern) => pattern.bytes(),
        }
    }
}

/// What a readback must return.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Expect {
    /// Exactly these bytes.
    Hex(Vec<u8>),
    /// Bytes with this SHA-256.
    Sha256([u8; 32]),
}

impl Expect {
    /// The expectation a recorder writes for `bytes`: the bytes themselves up
    /// to [`HEX_LIMIT`], their digest above it.
    pub fn of(bytes: &[u8]) -> Self {
        if bytes.len() <= HEX_LIMIT {
            Expect::Hex(bytes.to_vec())
        } else {
            Expect::Sha256(sha256(bytes))
        }
    }

    /// Whether `bytes` meet the expectation.
    pub fn matches(&self, bytes: &[u8]) -> bool {
        match self {
            Expect::Hex(expected) => expected == bytes,
            Expect::Sha256(digest) => sha256(bytes) == *digest,
        }
    }
}

/// One buffer transition inside a [`TraceOp::Barriers`] batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferBarrier {
    /// The buffer.
    pub buffer: Logical,
    /// Its state before the barrier.
    pub before: ResourceState,
    /// Its state after.
    pub after: ResourceState,
}

/// A fence and a value: a submission's wait or signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FenceValue {
    /// The fence.
    pub fence: Logical,
    /// The value.
    pub value: u64,
}

/// One recorded operation.
///
/// Each variant mirrors one [`HostGpu`](crate::HostGpu) method, or one
/// [`MappedRange`](crate::MappedRange) access, with its operands in logical
/// form and its outcome. A creating operation's outcome is the new object's
/// logical id.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TraceOp {
    /// [`HostGpu::create_buffer`](crate::HostGpu::create_buffer).
    CreateBuffer {
        /// The description.
        desc: BufferDesc,
        /// The new buffer's id, or the refusal.
        outcome: Outcome<Logical>,
    },
    /// [`HostGpu::destroy_buffer`](crate::HostGpu::destroy_buffer).
    DestroyBuffer {
        /// The buffer.
        buffer: Logical,
    },
    /// [`HostGpu::buffer_desc`](crate::HostGpu::buffer_desc).
    BufferDesc {
        /// The buffer.
        buffer: Logical,
        /// The description it reported.
        outcome: Outcome<BufferDesc>,
    },
    /// [`HostGpu::buffer_address`](crate::HostGpu::buffer_address). Only the
    /// outcome is recorded: an address is not portable.
    BufferAddress {
        /// The buffer.
        buffer: Logical,
        /// Whether the address was available.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::map_buffer`](crate::HostGpu::map_buffer).
    Map {
        /// The buffer.
        buffer: Logical,
        /// The window's first byte inside the buffer.
        offset: u64,
        /// The window's length.
        size: u64,
        /// Whether the window was mapped.
        outcome: Outcome<()>,
    },
    /// [`MappedRange::write`](crate::MappedRange::write) into the buffer's
    /// live window.
    Write {
        /// The buffer whose window is written.
        buffer: Logical,
        /// The offset inside the window.
        offset: u64,
        /// The bytes.
        data: Payload,
        /// Whether the write fit the window.
        outcome: Outcome<()>,
    },
    /// [`MappedRange::read`](crate::MappedRange::read) from the buffer's live
    /// window.
    Read {
        /// The buffer whose window is read.
        buffer: Logical,
        /// The offset inside the window.
        offset: u64,
        /// How many bytes are read.
        size: u64,
        /// What the bytes must be, or the refusal.
        outcome: Outcome<Expect>,
    },
    /// [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer) of the buffer's
    /// live window.
    Unmap {
        /// The buffer.
        buffer: Logical,
    },
    /// [`HostGpu::create_command_list`](crate::HostGpu::create_command_list).
    CreateCommandList {
        /// What the list may record.
        kind: CommandListKind,
        /// The new list's id, or the refusal.
        outcome: Outcome<Logical>,
    },
    /// [`HostGpu::destroy_command_list`](crate::HostGpu::destroy_command_list).
    DestroyCommandList {
        /// The list.
        list: Logical,
    },
    /// [`HostGpu::begin_command_list`](crate::HostGpu::begin_command_list).
    BeginCommandList {
        /// The list.
        list: Logical,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::end_command_list`](crate::HostGpu::end_command_list).
    EndCommandList {
        /// The list.
        list: Logical,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::reset_command_list`](crate::HostGpu::reset_command_list).
    ResetCommandList {
        /// The list.
        list: Logical,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::barriers`](crate::HostGpu::barriers) over buffers.
    Barriers {
        /// The list.
        list: Logical,
        /// The batch, in order.
        barriers: Vec<BufferBarrier>,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::copy_buffer`](crate::HostGpu::copy_buffer).
    CopyBuffer {
        /// The list.
        list: Logical,
        /// The source buffer.
        src: Logical,
        /// The source's first byte.
        src_offset: u64,
        /// How many bytes are copied.
        size: u64,
        /// The destination buffer.
        dst: Logical,
        /// The destination's first byte.
        dst_offset: u64,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::create_fence`](crate::HostGpu::create_fence).
    CreateFence {
        /// The fence's starting value.
        initial: u64,
        /// The new fence's id, or the refusal.
        outcome: Outcome<Logical>,
    },
    /// [`HostGpu::destroy_fence`](crate::HostGpu::destroy_fence).
    DestroyFence {
        /// The fence.
        fence: Logical,
    },
    /// [`HostGpu::fence_value`](crate::HostGpu::fence_value).
    FenceValue {
        /// The fence.
        fence: Logical,
        /// The completed value it reported.
        outcome: Outcome<u64>,
    },
    /// [`HostGpu::submit`](crate::HostGpu::submit).
    Submit {
        /// The lists, in order.
        lists: Vec<Logical>,
        /// The value the submission waits for first.
        wait: Option<FenceValue>,
        /// The value it signals when it completes.
        signal: Option<FenceValue>,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::wait_fence`](crate::HostGpu::wait_fence).
    WaitFence {
        /// The fence.
        fence: Logical,
        /// The value it must reach.
        value: u64,
        /// The caller's timeout; `None` waits forever. The player bounds an
        /// unbounded wait (see [`TracePlayer::wait_limit_ns`](super::TracePlayer::wait_limit_ns)).
        timeout_ns: Option<u64>,
        /// The outcome.
        outcome: Outcome<()>,
    },
    /// [`HostGpu::wait_idle`](crate::HostGpu::wait_idle).
    WaitIdle {
        /// The outcome.
        outcome: Outcome<()>,
    },
}

impl TraceOp {
    /// The operation's name, as the JSONL `op` field spells it.
    pub const fn name(&self) -> &'static str {
        match self {
            TraceOp::CreateBuffer { .. } => "create_buffer",
            TraceOp::DestroyBuffer { .. } => "destroy_buffer",
            TraceOp::BufferDesc { .. } => "buffer_desc",
            TraceOp::BufferAddress { .. } => "buffer_address",
            TraceOp::Map { .. } => "map_buffer",
            TraceOp::Write { .. } => "write",
            TraceOp::Read { .. } => "read",
            TraceOp::Unmap { .. } => "unmap_buffer",
            TraceOp::CreateCommandList { .. } => "create_command_list",
            TraceOp::DestroyCommandList { .. } => "destroy_command_list",
            TraceOp::BeginCommandList { .. } => "begin_command_list",
            TraceOp::EndCommandList { .. } => "end_command_list",
            TraceOp::ResetCommandList { .. } => "reset_command_list",
            TraceOp::Barriers { .. } => "barriers",
            TraceOp::CopyBuffer { .. } => "copy_buffer",
            TraceOp::CreateFence { .. } => "create_fence",
            TraceOp::DestroyFence { .. } => "destroy_fence",
            TraceOp::FenceValue { .. } => "fence_value",
            TraceOp::Submit { .. } => "submit",
            TraceOp::WaitFence { .. } => "wait_fence",
            TraceOp::WaitIdle { .. } => "wait_idle",
        }
    }

    /// Whether the operation uses a fence, and so needs
    /// [`Capability::TimelineFences`].
    pub const fn uses_fences(&self) -> bool {
        match self {
            TraceOp::CreateFence { .. }
            | TraceOp::DestroyFence { .. }
            | TraceOp::FenceValue { .. }
            | TraceOp::WaitFence { .. } => true,
            TraceOp::Submit { wait, signal, .. } => wait.is_some() || signal.is_some(),
            _ => false,
        }
    }
}

impl Trace {
    /// Check that the operations form a valid script.
    ///
    /// Creating operations number their objects 1, 2, ... per kind; every
    /// operand names an object an earlier operation created; a write, read or
    /// unmap names a buffer with a live window and a successful map names one
    /// without; payloads and readbacks stay under [`MAX_PAYLOAD_BYTES`]; an
    /// `expect_hex` is as long as its read; a pattern's seed is not zero; and
    /// a script with a fence operation requires
    /// [`Capability::TimelineFences`]. The reader runs this on every trace, the
    /// player and the recorder before they hand one out.
    pub fn validate(&self) -> Result<(), TraceError> {
        let requires = &self.header.requires;
        if requires.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(TraceError::malformed(
                1,
                "capabilities are repeated or out of order",
                "requires",
            ));
        }
        let fences_allowed = requires.contains(&Capability::TimelineFences);
        let mut script = Script::default();
        for (index, op) in self.ops.iter().enumerate() {
            let line = index + 2;
            if op.uses_fences() && !fences_allowed {
                return Err(TraceError::malformed(
                    line,
                    "fence operation without the timeline_fences capability",
                    "requires",
                ));
            }
            script.check(op, line)?;
        }
        Ok(())
    }
}

/// What the script has created and mapped so far, while validating.
#[derive(Default)]
struct Script {
    buffers: Logical,
    lists: Logical,
    fences: Logical,
    mapped: BTreeSet<Logical>,
}

impl Script {
    fn check(&mut self, op: &TraceOp, line: usize) -> Result<(), TraceError> {
        let known = |count: Logical, id: Logical, field: &str| {
            if id == 0 || id > count {
                Err(TraceError::malformed(
                    line,
                    "logical id was never created",
                    field,
                ))
            } else {
                Ok(())
            }
        };
        let size = |bytes: u64, field: &str| {
            if bytes > MAX_PAYLOAD_BYTES {
                Err(TraceError::malformed(line, "payload is too large", field))
            } else {
                Ok(())
            }
        };
        match op {
            TraceOp::CreateBuffer { outcome, .. } => created(&mut self.buffers, outcome, line)?,
            TraceOp::DestroyBuffer { buffer }
            | TraceOp::BufferDesc { buffer, .. }
            | TraceOp::BufferAddress { buffer, .. } => known(self.buffers, *buffer, "buffer")?,
            TraceOp::Map {
                buffer, outcome, ..
            } => {
                known(self.buffers, *buffer, "buffer")?;
                if outcome.is_ok() && !self.mapped.insert(*buffer) {
                    return Err(TraceError::malformed(
                        line,
                        "buffer already has a mapped window",
                        "buffer",
                    ));
                }
            }
            TraceOp::Write { buffer, data, .. } => {
                self.window(*buffer, line)?;
                match data {
                    Payload::Hex(bytes) => size(bytes.len() as u64, "hex")?,
                    Payload::Pattern(pattern) => {
                        size(pattern.len, "len")?;
                        if pattern.seed == 0 {
                            return Err(TraceError::malformed(
                                line,
                                "pattern seed is zero",
                                "seed",
                            ));
                        }
                    }
                }
            }
            TraceOp::Read {
                buffer,
                size: bytes,
                outcome,
                ..
            } => {
                self.window(*buffer, line)?;
                size(*bytes, "size")?;
                if let Ok(Expect::Hex(expected)) = outcome
                    && expected.len() as u64 != *bytes
                {
                    return Err(TraceError::malformed(
                        line,
                        "expect_hex length differs from the read size",
                        "expect_hex",
                    ));
                }
            }
            TraceOp::Unmap { buffer } => {
                self.window(*buffer, line)?;
                self.mapped.remove(buffer);
            }
            TraceOp::CreateCommandList { outcome, .. } => created(&mut self.lists, outcome, line)?,
            TraceOp::DestroyCommandList { list }
            | TraceOp::BeginCommandList { list, .. }
            | TraceOp::EndCommandList { list, .. }
            | TraceOp::ResetCommandList { list, .. } => known(self.lists, *list, "list")?,
            TraceOp::Barriers { list, barriers, .. } => {
                known(self.lists, *list, "list")?;
                for barrier in barriers {
                    known(self.buffers, barrier.buffer, "barriers")?;
                }
            }
            TraceOp::CopyBuffer { list, src, dst, .. } => {
                known(self.lists, *list, "list")?;
                known(self.buffers, *src, "src")?;
                known(self.buffers, *dst, "dst")?;
            }
            TraceOp::CreateFence { outcome, .. } => created(&mut self.fences, outcome, line)?,
            TraceOp::DestroyFence { fence }
            | TraceOp::FenceValue { fence, .. }
            | TraceOp::WaitFence { fence, .. } => known(self.fences, *fence, "fence")?,
            TraceOp::Submit {
                lists,
                wait,
                signal,
                ..
            } => {
                for list in lists {
                    known(self.lists, *list, "lists")?;
                }
                if let Some(wait) = wait {
                    known(self.fences, wait.fence, "wait")?;
                }
                if let Some(signal) = signal {
                    known(self.fences, signal.fence, "signal")?;
                }
            }
            TraceOp::WaitIdle { .. } => {}
        }
        Ok(())
    }

    /// Require a live window on `buffer`.
    fn window(&self, buffer: Logical, line: usize) -> Result<(), TraceError> {
        if self.mapped.contains(&buffer) {
            Ok(())
        } else {
            Err(TraceError::malformed(
                line,
                "buffer has no mapped window",
                "buffer",
            ))
        }
    }
}

/// Count a creating operation: a success must take the next id of its kind.
fn created(count: &mut Logical, outcome: &Outcome<Logical>, line: usize) -> Result<(), TraceError> {
    if let Ok(id) = outcome {
        if count.checked_add(1) != Some(*id) {
            return Err(TraceError::malformed(
                line,
                "logical id out of sequence",
                "id",
            ));
        }
        *count = *id;
    }
    Ok(())
}
