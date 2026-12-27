/// A GPU virtual address, in bytes.
///
/// Buffers expose one through
/// [`HostGpu::buffer_address`](crate::HostGpu::buffer_address), and the
/// console-model descriptors and translated shaders pass it around as an
/// integer. It is deliberately a plain `u64`, not a pointer: it is only
/// meaningful to the device that minted it.
pub type GpuAddress = u64;

/// Where a resource should live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryClass {
    /// Device-local: the normal target for GPU reads. Not mappable.
    #[default]
    Device,
    /// Host-visible, coherent, not device-local: staging uploads.
    Upload,
    /// Host-visible, coherent, cached: read-back.
    Readback,
    /// Device-local, host-visible, coherent memory (for example resizable BAR
    /// discrete VRAM or unified APU memory).
    ///
    /// Supports CPU mapping ([`HostGpu::map_buffer`](crate::HostGpu::map_buffer)),
    /// persistent CPU pointer access
    /// ([`HostGpu::buffer_host_ptr`](crate::HostGpu::buffer_host_ptr)), and
    /// GPU-native [`HostGpu::buffer_address`](crate::HostGpu::buffer_address)
    /// with all [`BufferUsage`](crate::resource::BufferUsage) flags. Fails
    /// closed with [`GpuError::Unsupported`](crate::GpuError::Unsupported) when
    /// the device exposes no matching memory type.
    DeviceHostCoherent,
}

impl MemoryClass {
    /// Whether [`HostGpu::map_buffer`](crate::HostGpu::map_buffer) and
    /// [`HostGpu::buffer_host_ptr`](crate::HostGpu::buffer_host_ptr) may
    /// succeed for a buffer in this class.
    pub const fn is_host_visible(self) -> bool {
        matches!(
            self,
            MemoryClass::Upload | MemoryClass::Readback | MemoryClass::DeviceHostCoherent
        )
    }
}

/// Description of an explicit GPU memory heap for placed and aliased resources (RFC 0021).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryHeapDesc {
    /// Size of the heap in bytes.
    pub size: u64,
    /// Memory placement class (`Device`, `Upload`, `Readback`, or `DeviceHostCoherent`).
    pub memory: MemoryClass,
    /// Minimum byte alignment of the heap's base allocation (advisory on hosts
    /// whose driver already aligns device memory to at least 64 KiB; defaults
    /// to 64 KiB).
    pub alignment: u64,
}

impl MemoryHeapDesc {
    /// Default heap alignment (64 KiB).
    pub const DEFAULT_ALIGNMENT: u64 = 64 * 1024;

    /// Create a heap description with the given size, memory class, and default 64 KiB alignment.
    pub const fn new(size: u64, memory: MemoryClass) -> Self {
        Self {
            size,
            memory,
            alignment: Self::DEFAULT_ALIGNMENT,
        }
    }

    /// Override the heap alignment (must be a non-zero power of two).
    pub const fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment;
        self
    }
}

/// Size and alignment required to place a buffer or texture in a memory heap (RFC 0021).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryRequirements {
    /// Minimum byte size required in the heap.
    pub size: u64,
    /// Required byte alignment for the placement offset (power of two).
    pub alignment: u64,
}
