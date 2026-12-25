use super::memory::MemoryClass;

/// How a buffer is used. Every flag is a promise by the caller and a
/// requirement the host validates when it can.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferUsage {
    /// Source of [`HostGpu::copy_buffer`](crate::HostGpu::copy_buffer).
    pub copy_source: bool,
    /// Destination of a buffer copy or buffer-to-texture copy.
    pub copy_dest: bool,
    /// Vertex buffer input.
    pub vertex: bool,
    /// Index buffer input.
    pub index: bool,
    /// Constant-buffer contents, read by a shader through a descriptor.
    pub constant: bool,
    /// Read by a shader through a shader-resource descriptor.
    pub shader_read: bool,
    /// Written by a shader through an unordered-access descriptor.
    pub unordered_access: bool,
    /// Read as an indirect argument buffer.
    pub indirect: bool,
}

impl BufferUsage {
    /// No usage; a description with no usage is invalid.
    pub const NONE: Self = Self {
        copy_source: false,
        copy_dest: false,
        vertex: false,
        index: false,
        constant: false,
        shader_read: false,
        unordered_access: false,
        indirect: false,
    };

    /// A staging buffer: copy source and copy destination, host visible.
    pub const STAGING: Self = Self {
        copy_source: true,
        copy_dest: true,
        constant: false,
        vertex: false,
        index: false,
        shader_read: false,
        unordered_access: false,
        indirect: false,
    };

    /// A vertex buffer.
    pub const VERTEX: Self = Self {
        vertex: true,
        ..Self::NONE
    };

    /// An index buffer.
    pub const INDEX: Self = Self {
        index: true,
        ..Self::NONE
    };

    /// A uniform buffer, read by shaders.
    pub const CONSTANT: Self = Self {
        constant: true,
        shader_read: true,
        ..Self::NONE
    };

    /// Whether any flag is set.
    pub const fn any(self) -> bool {
        self.copy_source
            || self.copy_dest
            || self.vertex
            || self.index
            || self.constant
            || self.shader_read
            || self.unordered_access
            || self.indirect
    }
}

/// The state a resource is in for a barrier.
///
/// Names are semantic, not API values: a host maps them to its own layouts,
/// stages and access masks. `Common` is the state a resource starts in when the
/// description does not ask for another one; `Undefined` means "contents are
/// not preserved" and is only a barrier source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResourceState {
    /// Contents undefined; only valid before a barrier.
    Undefined,
    /// No defined layout; both read and write are allowed after a barrier.
    #[default]
    Common,
    /// Colour or depth attachment being written.
    RenderTarget,
    /// Depth/stencil attachment read without writes.
    DepthStencilRead,
    /// Depth/stencil attachment written.
    DepthStencilWrite,
    /// Read by a shader through a descriptor.
    ShaderResource,
    /// Read and written by a shader through an unordered-access descriptor.
    UnorderedAccess,
    /// Source of a copy.
    CopySource,
    /// Destination of a copy.
    CopyDest,
    /// Vertex buffer input.
    VertexBuffer,
    /// Index buffer input.
    IndexBuffer,
    /// Indirect argument buffer.
    IndirectArgument,
    /// Presented to a surface; the state a swapchain image ends in.
    Present,
}

/// A buffer to create.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    /// Size in bytes; must be non-zero.
    pub size: u64,
    /// How the buffer is used.
    pub usage: BufferUsage,
    /// Where it lives.
    pub memory: MemoryClass,
    /// The state the first barrier must expect it in.
    pub initial_state: ResourceState,
}

impl BufferDesc {
    /// A device-local buffer of `size` bytes with the given usage, starting in
    /// [`ResourceState::Common`].
    pub const fn new(size: u64, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// The same buffer in another memory class.
    pub const fn in_memory(mut self, memory: MemoryClass) -> Self {
        self.memory = memory;
        self
    }

    /// The same buffer starting in another state.
    pub const fn starting_in(mut self, state: ResourceState) -> Self {
        self.initial_state = state;
        self
    }
}
