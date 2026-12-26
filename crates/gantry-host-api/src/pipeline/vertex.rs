use crate::error::{GpuError, GpuResult};

/// How the vertex assembler interprets vertex indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
    /// Each vertex is a point.
    PointList,
    /// Each pair of vertices is a line.
    LineList,
    /// Consecutive vertices form a strip of lines.
    LineStrip,
    /// Every three vertices are a triangle.
    #[default]
    TriangleList,
    /// Every vertex continues a triangle strip.
    TriangleStrip,
    /// Every three vertices `(v0, v1, v2)` define a rectangle expanded to a
    /// four-vertex strip. The right-angle corner `c` opposite the longest
    /// projected 2D edge is emitted first, and the fourth corner is computed in
    /// NDC as `(pos_a.xyz / pos_a.w) + (pos_b.xyz / pos_b.w) - (pos_c.xyz / pos_c.w)`
    /// with `w = 1.0` (guarding `abs(w) > 0.0` with fallback to `pos.xyz`).
    RectList,
}

impl PrimitiveTopology {
    /// Vertices consumed per primitive for the non-strip forms.
    pub const fn vertices_per_primitive(self) -> Option<u32> {
        match self {
            PrimitiveTopology::PointList => Some(1),
            PrimitiveTopology::LineList => Some(2),
            PrimitiveTopology::TriangleList | PrimitiveTopology::RectList => Some(3),
            PrimitiveTopology::LineStrip | PrimitiveTopology::TriangleStrip => None,
        }
    }
}

/// The type of one vertex attribute.
///
/// Every variant is a Vulkan 1.3 mandatory
/// `VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT` format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VertexFormat {
    /// Two unsigned normalised bytes (`R8G8_UNORM`).
    Unorm8x2,
    /// Two signed normalised bytes (`R8G8_SNORM`).
    Snorm8x2,
    /// Two unsigned 8-bit integers (`R8G8_UINT`).
    Uint8x2,
    /// Two signed 8-bit integers (`R8G8_SINT`).
    Sint8x2,
    /// Four unsigned normalised bytes (`R8G8B8A8_UNORM`).
    Unorm8x4,
    /// Four signed normalised bytes (`R8G8B8A8_SNORM`).
    Snorm8x4,
    /// Four unsigned 8-bit integers (`R8G8B8A8_UINT`).
    Uint8x4,
    /// Four signed 8-bit integers (`R8G8B8A8_SINT`).
    Sint8x4,
    /// One half-precision float (`R16_SFLOAT`).
    Float16,
    /// One unsigned normalised 16-bit integer (`R16_UNORM`).
    Unorm16,
    /// One signed normalised 16-bit integer (`R16_SNORM`).
    Snorm16,
    /// One unsigned 16-bit integer (`R16_UINT`).
    Uint16,
    /// One signed 16-bit integer (`R16_SINT`).
    Sint16,
    /// Two half-precision floats (`R16G16_SFLOAT`).
    Float16x2,
    /// Two unsigned normalised 16-bit integers (`R16G16_UNORM`).
    Unorm16x2,
    /// Two signed normalised 16-bit integers (`R16G16_SNORM`).
    Snorm16x2,
    /// Two unsigned 16-bit integers (`R16G16_UINT`).
    Uint16x2,
    /// Two signed 16-bit integers (`R16G16_SINT`).
    Sint16x2,
    /// Four half-precision floats (`R16G16B16A16_SFLOAT`).
    Float16x4,
    /// Four unsigned normalised 16-bit integers (`R16G16B16A16_UNORM`).
    Unorm16x4,
    /// Four signed normalised 16-bit integers (`R16G16B16A16_SNORM`).
    Snorm16x4,
    /// Four unsigned 16-bit integers (`R16G16B16A16_UINT`).
    Uint16x4,
    /// Four signed 16-bit integers (`R16G16B16A16_SINT`).
    Sint16x4,
    /// One f32 (`R32_SFLOAT`).
    Float32,
    /// Two f32 (`R32G32_SFLOAT`).
    Float32x2,
    /// Three f32 (`R32G32B32_SFLOAT`).
    Float32x3,
    /// Four f32 (`R32G32B32A32_SFLOAT`).
    Float32x4,
    /// One u32 (`R32_UINT`).
    Uint32,
    /// Two u32 (`R32G32_UINT`).
    Uint32x2,
    /// Three u32 (`R32G32B32_UINT`).
    Uint32x3,
    /// Four u32 (`R32G32B32A32_UINT`).
    Uint32x4,
    /// One i32 (`R32_SINT`).
    Sint32,
    /// Two i32 (`R32G32_SINT`).
    Sint32x2,
    /// Three i32 (`R32G32B32_SINT`).
    Sint32x3,
    /// Four i32 (`R32G32B32A32_SINT`).
    Sint32x4,
    /// Packed unsigned normalised 10-10-10-2 (`A2B10G10R10_UNORM_PACK32`):
    /// little-endian R in bits `9:0`, G in `19:10`, B in `29:20`, A in `31:30`.
    Unorm10_10_10_2,
}

impl VertexFormat {
    /// The attribute's size in bytes.
    pub const fn size(self) -> u32 {
        match self {
            VertexFormat::Unorm8x2
            | VertexFormat::Snorm8x2
            | VertexFormat::Uint8x2
            | VertexFormat::Sint8x2
            | VertexFormat::Float16
            | VertexFormat::Unorm16
            | VertexFormat::Snorm16
            | VertexFormat::Uint16
            | VertexFormat::Sint16 => 2,
            VertexFormat::Unorm8x4
            | VertexFormat::Snorm8x4
            | VertexFormat::Uint8x4
            | VertexFormat::Sint8x4
            | VertexFormat::Float16x2
            | VertexFormat::Unorm16x2
            | VertexFormat::Snorm16x2
            | VertexFormat::Uint16x2
            | VertexFormat::Sint16x2
            | VertexFormat::Float32
            | VertexFormat::Uint32
            | VertexFormat::Sint32
            | VertexFormat::Unorm10_10_10_2 => 4,
            VertexFormat::Float16x4
            | VertexFormat::Unorm16x4
            | VertexFormat::Snorm16x4
            | VertexFormat::Uint16x4
            | VertexFormat::Sint16x4
            | VertexFormat::Float32x2
            | VertexFormat::Uint32x2
            | VertexFormat::Sint32x2 => 8,
            VertexFormat::Float32x3 | VertexFormat::Uint32x3 | VertexFormat::Sint32x3 => 12,
            VertexFormat::Float32x4 | VertexFormat::Uint32x4 | VertexFormat::Sint32x4 => 16,
        }
    }

    /// Required byte alignment of each fetched attribute address: the component
    /// size for unpacked formats (`1`, `2`, or `4`) and the whole 32-bit word
    /// (`4`) for packed formats.
    pub const fn alignment(self) -> u32 {
        match self {
            VertexFormat::Unorm8x2
            | VertexFormat::Snorm8x2
            | VertexFormat::Uint8x2
            | VertexFormat::Sint8x2
            | VertexFormat::Unorm8x4
            | VertexFormat::Snorm8x4
            | VertexFormat::Uint8x4
            | VertexFormat::Sint8x4 => 1,
            VertexFormat::Float16
            | VertexFormat::Unorm16
            | VertexFormat::Snorm16
            | VertexFormat::Uint16
            | VertexFormat::Sint16
            | VertexFormat::Float16x2
            | VertexFormat::Unorm16x2
            | VertexFormat::Snorm16x2
            | VertexFormat::Uint16x2
            | VertexFormat::Sint16x2
            | VertexFormat::Float16x4
            | VertexFormat::Unorm16x4
            | VertexFormat::Snorm16x4
            | VertexFormat::Uint16x4
            | VertexFormat::Sint16x4 => 2,
            VertexFormat::Float32
            | VertexFormat::Float32x2
            | VertexFormat::Float32x3
            | VertexFormat::Float32x4
            | VertexFormat::Uint32
            | VertexFormat::Uint32x2
            | VertexFormat::Uint32x3
            | VertexFormat::Uint32x4
            | VertexFormat::Sint32
            | VertexFormat::Sint32x2
            | VertexFormat::Sint32x3
            | VertexFormat::Sint32x4
            | VertexFormat::Unorm10_10_10_2 => 4,
        }
    }
}

/// One vertex attribute read from a bound vertex buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexElement {
    /// The shader input location.
    pub location: u32,
    /// The vertex-buffer slot the attribute is read from.
    pub buffer_slot: u32,
    /// The byte offset inside the vertex.
    pub offset: u32,
    /// The attribute's type.
    pub format: VertexFormat,
}

impl VertexElement {
    /// An attribute at `location`, read from `buffer_slot` at `offset`.
    pub const fn new(location: u32, buffer_slot: u32, offset: u32, format: VertexFormat) -> Self {
        Self {
            location,
            buffer_slot,
            offset,
            format,
        }
    }
}

/// How a vertex buffer binding advances across vertices or instances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VertexInputRate {
    /// Advance by one stride per vertex (default).
    #[default]
    Vertex,
    /// Advance by one stride per instance (step rate / divisor = 1).
    Instance,
}

/// Per-binding input rate for one vertex buffer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBindingDesc {
    /// Vertex buffer slot (`VertexElement::buffer_slot`).
    pub slot: u32,
    /// Step rate for this binding.
    pub input_rate: VertexInputRate,
}

impl VertexBindingDesc {
    /// A per-vertex binding on `slot`.
    pub const fn vertex(slot: u32) -> Self {
        Self {
            slot,
            input_rate: VertexInputRate::Vertex,
        }
    }

    /// A per-instance (divisor 1) binding on `slot`.
    pub const fn instance(slot: u32) -> Self {
        Self {
            slot,
            input_rate: VertexInputRate::Instance,
        }
    }
}

/// Validate per-binding vertex input rates (duplicate slots, slot limit,
/// and supported input rate variants).
pub fn check_vertex_bindings(
    bindings: &[VertexBindingDesc],
    max_vertex_buffers: u32,
) -> GpuResult<()> {
    for (index, binding) in bindings.iter().enumerate() {
        if bindings[..index]
            .iter()
            .any(|earlier| earlier.slot == binding.slot)
        {
            return Err(GpuError::InvalidArgument("duplicate vertex binding slot"));
        }
        if binding.slot >= max_vertex_buffers {
            return Err(GpuError::Unsupported("vertex element limits"));
        }
        if !matches!(
            binding.input_rate,
            VertexInputRate::Vertex | VertexInputRate::Instance
        ) {
            return Err(GpuError::Unsupported("vertex input rate"));
        }
    }
    Ok(())
}
