//! V4: the first synthetic trace - the buffer path.
//!
//! [`buffer_copy`] is the script: upload and readback buffers, a unique
//! xorshift pattern written through a mapped window, a copy list with buffer
//! barriers, a fenced submission, a wait and an exact readback, plus the two
//! refusals the trait documents on that path (mapping device-local memory is
//! `Unsupported`, a write past the window is `OutOfRange`).
//! [`record_buffer_copy`] runs it on any host and returns the trace, and
//! [`BUFFER_COPY_JSONL`] is that trace recorded on
//! [`MockHost`](crate::mock::MockHost), in canonical form.
//!
//! An adapter crate holds itself to the fixture in two directions: replay
//! [`BUFFER_COPY_JSONL`] on the adapter, and record [`record_buffer_copy`] on
//! the adapter and replay that on `MockHost`. Both must pass; a failure names
//! the first diverging line.
//!
//! ```
//! use gantry_host_api::mock::MockHost;
//! use gantry_host_api::trace::{Trace, TracePlayer, fixture};
//!
//! // The adapter under test; MockHost stands in for it here.
//! let adapter = || Box::new(MockHost::new());
//!
//! let fixture = Trace::from_jsonl(fixture::BUFFER_COPY_JSONL).unwrap();
//! assert!(TracePlayer::new(&fixture).unwrap().play(&*adapter()).passed());
//!
//! let recorded = fixture::record_buffer_copy(adapter()).unwrap();
//! assert!(TracePlayer::new(&recorded).unwrap().play(&MockHost::new()).passed());
//! ```

use crate::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use crate::error::GpuResult;
use crate::host::HostGpu;
use crate::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

use super::{Pattern, RecordingHost, Trace, TraceError};

/// [`buffer_copy`] recorded on [`MockHost`](crate::mock::MockHost), in
/// canonical JSONL.
pub const BUFFER_COPY_JSONL: &str = include_str!("buffer_copy.jsonl");

/// The size of the upload and readback buffers, in bytes.
pub const BUFFER_COPY_BYTES: u64 = 4096;

/// The pattern's xorshift32 seed.
pub const BUFFER_COPY_SEED: u32 = 0x9e37_79b9;

/// The size of the device-local buffer whose map is refused.
const DEVICE_BYTES: u64 = 256;

/// The timeout the script waits with: generous, so an asynchronous host is
/// never timed out by the script.
const WAIT_NS: u64 = 10_000_000_000;

/// Run [`buffer_copy`] on `host` and return the trace.
///
/// A step the host refuses is recorded as its outcome and ends the script, so
/// a host that diverges still yields a trace, and a replay on another host
/// names the diverging line.
pub fn record_buffer_copy(host: Box<dyn HostGpu>) -> Result<Trace, TraceError> {
    let recorder = RecordingHost::new(host);
    let _ = buffer_copy(&recorder);
    recorder.trace()
}

/// The buffer-path script, run through a [`RecordingHost`].
///
/// Stops at the first unexpected refusal and returns it; every window it maps
/// is unmapped first.
pub fn buffer_copy(host: &RecordingHost) -> GpuResult<()> {
    let size = BUFFER_COPY_BYTES;
    let staging = BufferDesc::new(size, BufferUsage::STAGING);
    let upload = host.create_buffer(&staging.in_memory(MemoryClass::Upload))?;
    let readback = host.create_buffer(&staging.in_memory(MemoryClass::Readback))?;
    let device = host.create_buffer(&BufferDesc::new(DEVICE_BYTES, BufferUsage::STAGING))?;

    // Documented refusal: a device-local buffer is not mappable.
    if let Ok(range) = host.map_buffer(device, 0, DEVICE_BYTES) {
        host.unmap_buffer(range);
    }
    host.buffer_desc(upload)?;
    host.buffer_address(readback)?;

    // Fill the upload buffer with a pattern in which no word repeats.
    let mut window = host.map_buffer(upload, 0, size)?;
    let written = host.write_pattern(&mut window, 0, Pattern::xorshift32(BUFFER_COPY_SEED, size));
    // Documented refusal: a write that leaves the window is OutOfRange.
    let _ = host.write_mapped(&mut window, size - 6, &[0xee; 16]);
    host.unmap_buffer(window);
    written?;

    // Copy it on a copy list, signal a fence and wait for it.
    let fence = host.create_fence(0)?;
    let list = host.create_command_list(CommandListKind::Copy)?;
    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[
            Barrier::buffer(upload, ResourceState::Common, ResourceState::CopySource),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(upload, 0, size), readback, 0),
    )?;
    host.end_command_list(list)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(WAIT_NS))?;
    host.fence_value(fence)?;

    // Read back the whole buffer (a digest) and its first 16 bytes (hex).
    let mut window = host.map_buffer(readback, 0, size)?;
    let mut whole = vec![0; size as usize];
    let read_whole = host.read_mapped(&mut window, 0, &mut whole);
    let mut head = [0; 16];
    let read_head = host.read_mapped(&mut window, 0, &mut head);
    host.unmap_buffer(window);
    read_whole?;
    read_head?;

    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_buffer(device);
    host.destroy_buffer(readback);
    host.destroy_buffer(upload);
    Ok(())
}
