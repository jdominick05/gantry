use core::marker::PhantomData;

#[cfg(doc)]
use super::memory::GpuAddress;
use crate::error::{GpuError, GpuResult};
use crate::handle::BufferId;

/// The opaque identity of the host that minted a [`MappedRange`].
///
/// Handles are only unique inside one host: two live hosts can both mint
/// `BufferId` slot 0, so the range itself must say whose mapping state it
/// names. A host mints one token at construction and compares it in
/// [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer); a range carrying a
/// different token is ignored rather than clearing a colliding buffer's
/// mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostToken(u64);

impl HostToken {
    /// Wrap a host-chosen identity.
    ///
    /// The value must be stable for the host's lifetime and distinct from
    /// every other live host's token, because [`MappedRange::new`]'s safety
    /// contract rests on the two matching. A host that cannot prove uniqueness
    /// should refuse to mint a range at all.
    pub const fn new(id: u64) -> Self {
        Self(id)
    }
}

/// A host-visible window of one buffer.
///
/// The range owns nothing: it borrows the host, is valid until
/// [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer) consumes it, and it
/// does not keep the buffer alive. It carries the host address as a `usize`
/// because the containing buffer is mapped for CPU access, which is the one
/// place a raw address appears in this API; a GPU address is a `u64`
/// ([`GpuAddress`]).
///
/// A mapping is exclusive, host-owned and single-threaded:
///
/// - it borrows the host for its whole life, so safe code cannot drop the host
///   while an address it handed out is still reachable;
/// - it is neither `Copy` nor `Clone`, so unmapping cannot leave a usable
///   duplicate behind and a mapping is consumed exactly once;
/// - it is not `Send` and not `Sync` (the private raw-pointer marker), so two
///   threads cannot reach one mapping through safe code;
/// - it carries the minting host's [`HostToken`], so a range passed to another
///   host's `unmap_buffer` cannot clear a buffer that merely shares its id;
/// - [`MappedRange::write`] and [`MappedRange::read`] take `&mut self`, so two
///   live references to one mapping cannot both access it.
///
/// The read/write helpers also bounds-check against `len`. Hosts may hand out
/// only one live range per buffer (`map_buffer` refuses a second), and
/// destroying a mapped buffer defers the release to `unmap_buffer`, so the
/// storage behind a live range is never freed.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct MappedRange<'a> {
    buffer: BufferId,
    offset: u64,
    len: u64,
    address: usize,
    host: HostToken,
    /// `&'a ()` keeps the host borrowed; `*mut u8` keeps the type `!Send` and
    /// `!Sync`, because the window must stay on the thread that mapped it.
    marker: PhantomData<(&'a (), *mut u8)>,
}

impl<'a> MappedRange<'a> {
    /// Build a range from a host address.
    ///
    /// # Safety
    ///
    /// **Hosts only.** `address` must point at `len` bytes of CPU-accessible
    /// memory that stays valid and exclusively owned by the device until the
    /// matching [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer), and it
    /// must not alias memory a Rust value owns. `host` must be the token of the
    /// host that will consume the range: that host's `unmap_buffer` must ignore
    /// any range carrying a different token, so a foreign range can never clear
    /// another host's mapping state or release its storage. Application code
    /// never calls this: it receives a range back from
    /// [`HostGpu::map_buffer`](crate::HostGpu::map_buffer), whose safe
    /// [`MappedRange::write`] and [`MappedRange::read`] are bounded by `len`.
    pub const unsafe fn new(
        buffer: BufferId,
        offset: u64,
        len: u64,
        address: usize,
        host: HostToken,
    ) -> Self {
        Self {
            buffer,
            offset,
            len,
            address,
            host,
            marker: PhantomData,
        }
    }

    /// The mapped buffer.
    pub const fn buffer(&self) -> BufferId {
        self.buffer
    }

    /// The identity of the host that minted the range.
    pub const fn host(&self) -> HostToken {
        self.host
    }

    /// The byte offset of the window inside the buffer.
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// The window's length in bytes.
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether the window is empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The host address of the first byte, for a host that needs the raw
    /// pointer. Application code should use [`MappedRange::write`] and
    /// [`MappedRange::read`] instead.
    pub const fn address(&self) -> usize {
        self.address
    }

    /// Copy `bytes` into the window at `offset`.
    ///
    /// Fails with [`GpuError::OutOfRange`] when the write would leave the
    /// window. A zero-length write succeeds at any offset at or below `len`.
    /// The exclusive `&mut self` is what stops two live accesses racing.
    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> GpuResult<()> {
        self.check(offset, bytes.len() as u64)?;
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: `check` proved the window covers `offset..offset + len`,
        // the mapping is live until `unmap_buffer`, and `bytes` cannot alias
        // device memory the host owns.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.address as *mut u8).add(offset as usize),
                bytes.len(),
            );
        }
        Ok(())
    }

    /// Copy the window's `offset..offset + out.len()` into `out`.
    pub fn read(&mut self, offset: u64, out: &mut [u8]) -> GpuResult<()> {
        self.check(offset, out.len() as u64)?;
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: `check` proved the window covers the requested range and the
        // mapping is live until `unmap_buffer`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                (self.address as *const u8).add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(())
    }

    fn check(&self, offset: u64, len: u64) -> GpuResult<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(GpuError::OutOfRange),
        }
    }
}
