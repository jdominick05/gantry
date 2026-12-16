//! V4: root signatures, neutral shader code, and graphics/compute pipelines.
//!
//! [`ShaderFormat`] is the only place the API names the two shader encodings the
//! V4 seam carries: `Dxil` is a container of bytes, `Spirv` is a stream of
//! 32-bit words. The companion [`ShaderCode`] enum ties the bytes to the format
//! so a host can never be handed a slice with the wrong width.
//!
//! A pipeline is described entirely from neutral state. Where a host has no
//! equivalent it refuses the description with
//! [`GpuError::Unsupported`] rather than
//! approximating: a boot/menu frame must render identically through every
//! implementation.

use crate::descriptor::{CompareOp, DescriptorKind, SamplerDesc, SamplerDescEx};
use crate::error::{GpuError, GpuResult};
use crate::handle::RootSignatureId;
use crate::resource::Format;

/// One root signature parameter.
///
/// The first five forms are the D3D12-family taxonomy every host can express:
/// inline constants, a single-buffer CBV/SRV/UAV descriptor, and a table over a
/// descriptor heap. A table may name several ranges, which is what a shader's
/// `t0`/`t1` register window needs when its heaps differ. The two heap roots
/// (RFC 0013) are optional: a host reports them through
/// [`Features::descriptor_heap_roots`](crate::device::Features::descriptor_heap_roots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RootParameter<'a> {
    /// A block of 32-bit constants bound inline.
    Constants {
        /// The first shader register the block occupies.
        shader_register: u32,
        /// The register space (namespace) the register lives in.
        register_space: u32,
        /// The block's length in 32-bit words.
        dword_count: u32,
    },
    /// A single constant-buffer view, addressed as a GPU address.
    Cbv {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
    },
    /// A single shader-resource view, addressed as a GPU address.
    Srv {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
    },
    /// A single unordered-access view, addressed as a GPU address.
    Uav {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
    },
    /// A descriptor table over one or more heap ranges.
    Table {
        /// The shader register.
        shader_register: u32,
        /// The register space.
        register_space: u32,
        /// The heap ranges the table spans, in register order.
        ranges: &'a [TableRange],
    },
    /// The whole shader-visible CBV/SRV/UAV heap, indexed directly by the
    /// shader (RFC 0013; D3D12's `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` root
    /// signature flag, SM 6.6 `ResourceDescriptorHeap[i]`).
    ///
    /// It has no register and no register space: D3D12 reaches the heap
    /// "without requiring resource binding locations". It still takes a root
    /// parameter index like any other parameter, so the numbering a caller's
    /// `set_root_*` calls use is the one the layout gave it. The heap itself
    /// comes from [`HostGpu::set_descriptor_heaps`](crate::HostGpu::set_descriptor_heaps);
    /// there is no `set_root_heap`, and a `set_root_*` call that names this
    /// parameter is `InvalidArgument("root parameter kind mismatch")`. At most
    /// one per signature ([`RootParameter::check_heap_roots`]). Requires
    /// [`Features::descriptor_heap_roots`](crate::device::Features::descriptor_heap_roots);
    /// a host without it answers `Unsupported("descriptor heap roots")` from
    /// signature creation.
    ResourceHeap,
    /// The whole shader-visible sampler heap, indexed directly by the shader
    /// (RFC 0013; D3D12's `SAMPLER_HEAP_DIRECTLY_INDEXED` flag,
    /// `SamplerDescriptorHeap[i]`). Same rules as
    /// [`RootParameter::ResourceHeap`].
    SamplerHeap,
}

impl RootParameter<'_> {
    /// Whether this is a [`ResourceHeap`](Self::ResourceHeap) or a
    /// [`SamplerHeap`](Self::SamplerHeap) root.
    pub const fn is_heap_root(&self) -> bool {
        matches!(self, Self::ResourceHeap | Self::SamplerHeap)
    }

    /// The shared heap-root row of a signature (RFC 0013 sections 9.1 and 14):
    /// a second `ResourceHeap`, or a second `SamplerHeap`, is
    /// `InvalidArgument("duplicate heap root")`.
    ///
    /// It looks at the parameter kinds alone and calls no device, so a host
    /// that accepts heap roots runs it once, over the whole slice, before its
    /// budget rows, and a host that refuses them
    /// (`Unsupported("descriptor heap roots")`) never reaches it.
    pub fn check_heap_roots(parameters: &[RootParameter<'_>]) -> GpuResult<()> {
        let count = |wanted: fn(&RootParameter<'_>) -> bool| {
            parameters
                .iter()
                .filter(|parameter| wanted(parameter))
                .count()
        };
        if count(|p| matches!(p, RootParameter::ResourceHeap)) > 1
            || count(|p| matches!(p, RootParameter::SamplerHeap)) > 1
        {
            return Err(GpuError::InvalidArgument("duplicate heap root"));
        }
        Ok(())
    }
}

/// One contiguous register range of a descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableRange {
    /// The kind of descriptor the range holds.
    pub kind: DescriptorKind,
    /// The number of consecutive descriptors, starting at the table's first
    /// register.
    pub count: u32,
}

impl TableRange {
    /// A range of `count` descriptors of `kind`.
    pub const fn new(kind: DescriptorKind, count: u32) -> Self {
        Self { kind, count }
    }
}

/// A sampler baked into the root signature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticSampler {
    /// The shader register the sampler answers at.
    pub shader_register: u32,
    /// The register space.
    pub register_space: u32,
    /// The sampler state.
    pub desc: SamplerDesc,
}

/// An extended sampler baked into the root signature (RFC 0012 section 13):
/// [`StaticSampler`]'s fields with a [`SamplerDescEx`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticSamplerEx {
    /// The shader register the sampler answers at.
    pub shader_register: u32,
    /// The register space.
    pub register_space: u32,
    /// The sampler state.
    pub desc: SamplerDescEx,
}

/// A root signature to create.
///
/// `parameters` and every `Table`'s ranges are borrowed for the duration of the
/// call only; a host copies what it needs, so the description never has to
/// outlive [`HostGpu::create_root_signature`](crate::HostGpu::create_root_signature).
#[derive(Clone, Copy, Debug)]
pub struct RootSignatureDesc<'a> {
    /// Parameters in root-parameter order.
    pub parameters: &'a [RootParameter<'a>],
    /// Samplers the signature provides without a sampler heap.
    pub static_samplers: &'a [StaticSampler],
}

impl<'a> RootSignatureDesc<'a> {
    /// A signature from the given parameters and no static samplers.
    pub const fn new(parameters: &'a [RootParameter<'a>]) -> Self {
        Self {
            parameters,
            static_samplers: &[],
        }
    }

    /// The same signature plus static samplers.
    pub const fn with_static_samplers(mut self, samplers: &'a [StaticSampler]) -> Self {
        self.static_samplers = samplers;
        self
    }
}

/// A root signature to create with extended static samplers, for
/// [`HostGpu::create_root_signature_ex`](crate::HostGpu::create_root_signature_ex).
///
/// The same fields as [`RootSignatureDesc`], with [`StaticSamplerEx`]es; the
/// two share one register space, so a register is one sampler whichever
/// description names it.
#[derive(Clone, Copy, Debug)]
pub struct RootSignatureDescEx<'a> {
    /// Parameters in root-parameter order.
    pub parameters: &'a [RootParameter<'a>],
    /// Samplers the signature provides without a sampler heap.
    pub static_samplers: &'a [StaticSamplerEx],
}

impl<'a> RootSignatureDescEx<'a> {
    /// A signature from the given parameters and no static samplers.
    pub const fn new(parameters: &'a [RootParameter<'a>]) -> Self {
        Self {
            parameters,
            static_samplers: &[],
        }
    }

    /// The same signature plus extended static samplers.
    pub const fn with_static_samplers(mut self, samplers: &'a [StaticSamplerEx]) -> Self {
        self.static_samplers = samplers;
        self
    }
}

/// The encoding of a shader module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderFormat {
    /// A DXIL/DXBC container: an opaque byte stream handed to the platform
    /// compiler or a DXIL consumer.
    Dxil,
    /// A SPIR-V module: a sequence of 32-bit words.
    Spirv,
}

/// Shader code in the format that names it.
///
/// The two variants exist because the two encodings have different element
/// widths; a single `&[u8]` view of SPIR-V would invite misaligned reads, and a
/// `&[u32]` view of DXIL is not a container. No variant is ever reinterpreted
/// as the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderCode<'a> {
    /// A DXIL/DXBC container as bytes.
    Dxil(&'a [u8]),
    /// A SPIR-V module as words.
    Spirv(&'a [u32]),
}

impl<'a> ShaderCode<'a> {
    /// The format this code is in.
    pub const fn format(&self) -> ShaderFormat {
        match self {
            ShaderCode::Dxil(_) => ShaderFormat::Dxil,
            ShaderCode::Spirv(_) => ShaderFormat::Spirv,
        }
    }

    /// Whether the module has no code at all.
    pub const fn is_empty(&self) -> bool {
        match self {
            ShaderCode::Dxil(bytes) => bytes.is_empty(),
            ShaderCode::Spirv(words) => words.is_empty(),
        }
    }

    /// The module's length in bytes, without reinterpreting the words.
    pub const fn byte_len(&self) -> usize {
        match self {
            ShaderCode::Dxil(bytes) => bytes.len(),
            ShaderCode::Spirv(words) => words.len() * core::mem::size_of::<u32>(),
        }
    }
}

/// The pipeline stage a shader implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ShaderStage {
    /// The vertex stage.
    Vertex,
    /// The pixel (fragment) stage.
    Fragment,
    /// The compute stage.
    Compute,
    /// The optional task (D3D12: amplification) stage of a mesh pipeline
    /// (RFC 0009).
    Task,
    /// The mesh stage of a mesh pipeline (RFC 0009).
    Mesh,
}

/// A shader module for a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderDesc<'a> {
    /// The stage this module implements.
    pub stage: ShaderStage,
    /// The module's code and encoding.
    pub code: ShaderCode<'a>,
    /// The entry point to call.
    pub entry_point: &'a str,
}

impl<'a> ShaderDesc<'a> {
    /// A shader of `stage` with the given code and entry point.
    pub const fn new(stage: ShaderStage, code: ShaderCode<'a>, entry_point: &'a str) -> Self {
        Self {
            stage,
            code,
            entry_point,
        }
    }
}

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
}

impl PrimitiveTopology {
    /// Vertices consumed per primitive for the non-strip forms.
    pub const fn vertices_per_primitive(self) -> Option<u32> {
        match self {
            PrimitiveTopology::PointList => Some(1),
            PrimitiveTopology::LineList => Some(2),
            PrimitiveTopology::TriangleList => Some(3),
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

/// Which triangle faces are discarded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CullMode {
    /// Draw both faces.
    #[default]
    None,
    /// Discard front faces.
    Front,
    /// Discard back faces.
    Back,
}

/// The winding order that counts as front-facing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrontFace {
    /// Clockwise triangles are front-facing.
    #[default]
    Clockwise,
    /// Counter-clockwise triangles are front-facing.
    CounterClockwise,
}

/// How triangles are filled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillMode {
    /// Filled triangles.
    #[default]
    Solid,
    /// Edges only.
    Wireframe,
}

/// How a primitive's coverage is decided (D3D12's `ConservativeRaster`
/// rasterizer-desc mode).
///
/// [`Off`](Self::Off) is coverage at the primitive's samples, as always.
/// [`Overestimate`](Self::Overestimate) generates a fragment for every pixel
/// whose rectangle the primitive touches at all (its edges and corners
/// included), with every sample on: the primitive is grown by the device's
/// base overestimation size at each edge, which may add pixels the exact
/// rule would not, so the covered set is a superset of the exact one and
/// within that growth of it, never smaller. This API exposes only the
/// overestimate mode: a host refuses any other mode a future variant names
/// with `Unsupported("conservative rasterization mode")` rather than
/// approximating it. Requires
/// [`Features::conservative_rasterization`](crate::device::Features::conservative_rasterization);
/// it is pipeline state, not a method, so a host without the flag refuses
/// the pipeline that asks for it with
/// `Unsupported("conservative rasterization")`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ConservativeRaster {
    /// Coverage at the primitive's samples: the default.
    #[default]
    Off,
    /// A fragment for every pixel the primitive touches, grown by the
    /// device's base overestimation size at each edge.
    Overestimate,
}

/// Rasteriser polygon depth bias (`VkPipelineRasterizationStateCreateInfo` /
/// D3D12 `DepthBias`, `DepthBiasClamp`, `SlopeScaledDepthBias`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthBias {
    /// Constant depth offset added to each fragment (`depthBiasConstantFactor`).
    pub constant_factor: f32,
    /// Maximum (or minimum, if negative) depth bias clamp (`depthBiasClamp`).
    /// A non-zero value requires [`Features::depth_bias_clamp`](crate::device::Features::depth_bias_clamp).
    pub clamp: f32,
    /// Slope-scaled factor multiplied by maximum depth slope (`depthBiasSlopeFactor`).
    pub slope_factor: f32,
}

impl DepthBias {
    /// No depth bias (`depthBiasEnable = false`).
    pub const NONE: Self = Self {
        constant_factor: 0.0,
        clamp: 0.0,
        slope_factor: 0.0,
    };

    /// Construct a depth bias configuration.
    pub const fn new(constant_factor: f32, clamp: f32, slope_factor: f32) -> Self {
        Self {
            constant_factor,
            clamp,
            slope_factor,
        }
    }

    /// Whether depth bias is active (`constant_factor != 0.0 || slope_factor != 0.0`).
    pub const fn is_enabled(&self) -> bool {
        self.constant_factor != 0.0 || self.slope_factor != 0.0
    }
}

/// Validate [`DepthBias`] finiteness and clamp gating.
pub fn check_depth_bias(bias: DepthBias, depth_bias_clamp: bool) -> GpuResult<()> {
    if !bias.constant_factor.is_finite()
        || !bias.clamp.is_finite()
        || !bias.slope_factor.is_finite()
    {
        return Err(GpuError::InvalidArgument("depth bias"));
    }
    if bias.clamp != 0.0 && !depth_bias_clamp {
        return Err(GpuError::Unsupported("depth bias clamp"));
    }
    Ok(())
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

/// Validate optional sparse render-target slots against `base_targets` and
/// [`Features::sparse_render_targets`](crate::device::Features::sparse_render_targets).
pub fn check_render_target_slots(
    base_targets: &[RenderTargetState],
    slots: Option<&[Option<RenderTargetState>]>,
    sparse_render_targets: bool,
) -> GpuResult<()> {
    if let Some(slots) = slots {
        if !base_targets.is_empty() {
            return Err(GpuError::InvalidArgument("conflicting render target lists"));
        }
        if slots.iter().any(Option::is_none) && !sparse_render_targets {
            return Err(GpuError::Unsupported("sparse render targets"));
        }
    }
    Ok(())
}

/// Rasteriser state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RasterState {
    /// Triangle fill.
    pub fill: FillMode,
    /// Face culling.
    pub cull: CullMode,
    /// Front-face winding.
    pub front_face: FrontFace,
    /// Whether to clip depth outside `[0, 1]`.
    pub depth_clip: bool,
    /// Conservative rasterization: off unless set.
    pub conservative_raster: ConservativeRaster,
}

impl Default for RasterState {
    fn default() -> Self {
        Self {
            fill: FillMode::Solid,
            cull: CullMode::None,
            front_face: FrontFace::Clockwise,
            depth_clip: true,
            conservative_raster: ConservativeRaster::Off,
        }
    }
}

impl RasterState {
    /// The same rasteriser state with another conservative-raster mode.
    pub const fn with_conservative_raster(mut self, mode: ConservativeRaster) -> Self {
        self.conservative_raster = mode;
        self
    }
}

/// What a stencil test does to the stored stencil value.
///
/// The eight D3D12 `D3D12_STENCIL_OP` values, which are Vulkan's `VkStencilOp`
/// values too. The stencil value is unsigned and eight bits wide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StencilOp {
    /// Keep the stored value.
    #[default]
    Keep,
    /// Set the stored value to 0.
    Zero,
    /// Set the stored value to the stencil reference.
    Replace,
    /// Add 1 to the stored value, clamping at 255 (`INCR_SAT`).
    IncrementClamp,
    /// Subtract 1 from the stored value, clamping at 0 (`DECR_SAT`).
    DecrementClamp,
    /// Invert every bit of the stored value.
    Invert,
    /// Add 1 to the stored value, wrapping 255 to 0 (`INCR`).
    IncrementWrap,
    /// Subtract 1 from the stored value, wrapping 0 to 255 (`DECR`).
    DecrementWrap,
}

/// One face's stencil test: the comparison and the three ops.
///
/// The comparison is `(reference & read_mask) compare (stored & read_mask)`:
/// [`CompareOp::Less`] passes when the masked reference is less than the
/// masked stored value, as Vulkan's `VkCompareOp` and D3D12's
/// `D3D12_COMPARISON_FUNC` both state it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilFaceState {
    /// The stencil comparison.
    pub compare: CompareOp,
    /// The op when the stencil test fails.
    pub fail: StencilOp,
    /// The op when the stencil and depth tests both pass.
    pub pass: StencilOp,
    /// The op when the stencil test passes and the depth test fails.
    pub depth_fail: StencilOp,
}

impl StencilFaceState {
    /// A face that always passes and never changes the stored value: D3D12's
    /// default `D3D12_DEPTH_STENCILOP_DESC` (`ALWAYS`, three `KEEP`).
    pub const fn keep() -> Self {
        Self {
            compare: CompareOp::Always,
            fail: StencilOp::Keep,
            pass: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
        }
    }

    /// The same face with another comparison.
    pub const fn with_compare(mut self, compare: CompareOp) -> Self {
        self.compare = compare;
        self
    }

    /// The same face with another op for a failed stencil test.
    pub const fn with_fail(mut self, fail: StencilOp) -> Self {
        self.fail = fail;
        self
    }

    /// The same face with another op for a passed stencil and depth test.
    pub const fn with_pass(mut self, pass: StencilOp) -> Self {
        self.pass = pass;
        self
    }

    /// The same face with another op for a passed stencil test and a failed
    /// depth test.
    pub const fn with_depth_fail(mut self, depth_fail: StencilOp) -> Self {
        self.depth_fail = depth_fail;
        self
    }
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self::keep()
    }
}

/// The stencil test of a pipeline: both faces and one read and write mask.
///
/// D3D12's `D3D12_DEPTH_STENCIL_DESC` shape: one `StencilReadMask` and one
/// `StencilWriteMask` for both faces. The reference is not part of the state:
/// it is set per draw with
/// [`HostGpu::set_stencil_reference`](crate::HostGpu::set_stencil_reference)
/// (D3D12's `OMSetStencilRef`, one reference for both faces), so one pipeline
/// serves every reference. The state needs a pipeline whose depth format has a
/// stencil plane ([`Format::has_stencil`]); a host refuses it by name
/// otherwise.
///
/// A triangle's face is front or back by the pipeline's
/// [`RasterState::front_face`]; points and lines use the front face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilState {
    /// The test for front-facing primitives.
    pub front: StencilFaceState,
    /// The test for back-facing primitives.
    pub back: StencilFaceState,
    /// Masks the reference and the stored value before the comparison.
    pub read_mask: u8,
    /// The stencil bits an op may change; the others keep their value.
    pub write_mask: u8,
}

impl StencilState {
    /// The same face state on both faces, with both masks all ones (D3D12's
    /// `D3D12_DEFAULT_STENCIL_READ_MASK` and `WRITE_MASK`).
    pub const fn new(face: StencilFaceState) -> Self {
        Self {
            front: face,
            back: face,
            read_mask: 0xff,
            write_mask: 0xff,
        }
    }

    /// The same state with other front and back faces.
    pub const fn with_faces(mut self, front: StencilFaceState, back: StencilFaceState) -> Self {
        self.front = front;
        self.back = back;
        self
    }

    /// The same state with other read and write masks.
    pub const fn with_masks(mut self, read_mask: u8, write_mask: u8) -> Self {
        self.read_mask = read_mask;
        self.write_mask = write_mask;
        self
    }
}

impl Default for StencilState {
    /// Both faces [`StencilFaceState::keep`] with both masks `0xff`: a
    /// stencil test that always passes and writes nothing.
    fn default() -> Self {
        Self::new(StencilFaceState::keep())
    }
}

/// Depth/stencil test state.
///
/// [`DepthState::stencil`] is the stencil test, `None` for none, and
/// [`DepthState::depth_bounds_test`] is the depth bounds test, off by
/// default. Both live here rather than on the pipeline descriptions because
/// they have public fields and no constructor (RFC 0009 section 2.4), and
/// both [`GraphicsPipelineDesc`] and [`MeshPipelineDesc`] carry a
/// `DepthState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthState {
    /// Whether the depth test runs.
    pub test: bool,
    /// Whether a passing fragment writes depth.
    pub write: bool,
    /// The depth comparison.
    pub compare: CompareOp,
    /// The stencil test, or `None` for no stencil test (the default).
    pub stencil: Option<StencilState>,
    /// Whether the depth bounds test runs: a sample whose stored depth is
    /// outside the range set by
    /// [`HostGpu::set_depth_bounds`](crate::HostGpu::set_depth_bounds) discards
    /// its coverage (D3D12's `DepthBoundsTestEnable` to
    /// `OMSetDepthBounds`). Off by default.
    pub depth_bounds_test: bool,
}

impl Default for DepthState {
    fn default() -> Self {
        Self {
            test: true,
            write: true,
            compare: CompareOp::LessEqual,
            stencil: None,
            depth_bounds_test: false,
        }
    }
}

impl DepthState {
    /// Depth testing and writes off, no stencil test, no depth bounds test.
    pub const fn disabled() -> Self {
        Self {
            test: false,
            write: false,
            compare: CompareOp::Always,
            stencil: None,
            depth_bounds_test: false,
        }
    }

    /// The same depth state with a stencil test.
    pub const fn with_stencil(mut self, stencil: StencilState) -> Self {
        self.stencil = Some(stencil);
        self
    }

    /// The same depth state with no stencil test.
    pub const fn without_stencil(mut self) -> Self {
        self.stencil = None;
        self
    }

    /// The same depth state with the depth bounds test on or off. The range
    /// is not part of the state: it is set per draw with
    /// [`HostGpu::set_depth_bounds`](crate::HostGpu::set_depth_bounds), so
    /// one pipeline serves every range.
    pub const fn with_depth_bounds_test(mut self, on: bool) -> Self {
        self.depth_bounds_test = on;
        self
    }
}

/// The refusal every host gives a stencil state on a pipeline with no stencil
/// plane: `depth_format` is `None` or has no stencil
/// ([`Format::has_stencil`]).
///
/// Shared so `MockHost` and `VkHost` agree on the name and on the row: it
/// follows the depth-format check (`"depth format is not depth"`) and
/// precedes every other row of a pipeline's description.
pub fn check_stencil_format(depth_format: Option<Format>, depth: &DepthState) -> GpuResult<()> {
    if depth.stencil.is_some() && !depth_format.is_some_and(Format::has_stencil) {
        return Err(GpuError::InvalidArgument(
            "stencil state without a stencil format",
        ));
    }
    Ok(())
}

/// The refusal every host gives a depth bounds test on a pipeline with no
/// depth attachment: `depth_format` is `None`. A bounds test compares the
/// stored depth of a depth attachment, so without one it has nothing to
/// compare; a depth-only format carries it as well as a combined one.
///
/// Shared so `MockHost` and `VkHost` agree on the name and on the row: it
/// follows [`check_stencil_format`]'s row and precedes every other row of a
/// pipeline's description. A host whose device lacks the depth bounds
/// feature refuses a bounds pipeline of its own, by the device's name
/// (`Unsupported("depth bounds")`), after this row.
pub fn check_depth_bounds_format(
    depth_format: Option<Format>,
    depth: &DepthState,
) -> GpuResult<()> {
    if depth.depth_bounds_test && depth_format.is_none() {
        return Err(GpuError::InvalidArgument(
            "depth bounds without a depth format",
        ));
    }
    Ok(())
}

/// The range [`HostGpu::set_depth_bounds`](crate::HostGpu::set_depth_bounds)
/// accepts: `0.0 <= min_depth <= max_depth <= 1.0`, both bounds inside the
/// attachment's depth range and the minimum not past the maximum. A NaN is
/// in no range and is refused with the rest, before anything is recorded.
///
/// The neutral contract narrows D3D12 here: `OMSetDepthBounds` accepts an
/// inverted range (every sample then fails) and converts a NaN bound to 0,
/// but this API refuses both shapes, and any bound outside `[0, 1]`, with
/// `InvalidArgument("depth bounds range")`. A caller modelling D3D12 must
/// map those cases itself (an inverted range, for instance, cannot be
/// expressed and the caller must not issue the draw it was meant to blank).
pub fn check_depth_bounds_range(min_depth: f32, max_depth: f32) -> GpuResult<()> {
    if !(0.0..=1.0).contains(&min_depth)
        || !(0.0..=1.0).contains(&max_depth)
        || min_depth > max_depth
    {
        return Err(GpuError::InvalidArgument("depth bounds range"));
    }
    Ok(())
}

/// A blend factor.
///
/// A factor applies to the colour channels as named. When used in an alpha
/// factor slot (`src_alpha` or `dst_alpha` on [`BlendState`]), the alpha
/// channel uses the factor's alpha form (RFC 0011 section 4.4): `SrcColor` and
/// `SrcAlpha` read the source alpha, `DstColor` reads the destination alpha,
/// and each `OneMinus*` is one minus that. This is Vulkan's alpha-factor rule,
/// and D3D12's once a `*_COLOR` factor is written as its `*_ALPHA` form, as
/// `SrcBlendAlpha` and `DestBlendAlpha` require. On an
/// [`A8Unorm`](crate::resource::Format::A8Unorm) target the alpha channel is
/// the only channel, so only the alpha forms act there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlendFactor {
    /// `0`.
    Zero,
    /// `1`.
    One,
    /// The source colour.
    SrcColor,
    /// One minus the source colour.
    OneMinusSrcColor,
    /// The source alpha.
    SrcAlpha,
    /// One minus the source alpha.
    OneMinusSrcAlpha,
    /// The destination colour.
    DstColor,
    /// One minus the destination colour.
    OneMinusDstColor,
    /// The destination alpha.
    DstAlpha,
    /// One minus the destination alpha.
    OneMinusDstAlpha,
    /// `min(src.a, 1 - dst.a)` for RGB, `1` for alpha.
    SrcAlphaSaturate,
    /// The constant blend factor colour set by `set_blend_factor`.
    ConstantColor,
    /// One minus the constant blend factor colour.
    OneMinusConstantColor,
    /// The constant blend factor alpha set by `set_blend_factor`.
    ConstantAlpha,
    /// One minus the constant blend factor alpha.
    OneMinusConstantAlpha,
    /// The secondary fragment output colour (`Location 0, Index 1`).
    Src1Color,
    /// One minus the secondary fragment output colour.
    OneMinusSrc1Color,
    /// The secondary fragment output alpha (`Location 0, Index 1`).
    Src1Alpha,
    /// One minus the secondary fragment output alpha.
    OneMinusSrc1Alpha,
}

impl BlendFactor {
    /// Whether this factor reads the dynamic blend constant factor set by
    /// [`HostGpu::set_blend_factor`](crate::HostGpu::set_blend_factor).
    pub const fn uses_constant(self) -> bool {
        matches!(
            self,
            Self::ConstantColor
                | Self::OneMinusConstantColor
                | Self::ConstantAlpha
                | Self::OneMinusConstantAlpha
        )
    }

    /// Whether this factor reads the secondary fragment output (`Index 1`)
    /// requiring [`Features::dual_source_blend`](crate::device::Features::dual_source_blend).
    pub const fn is_dual_source(self) -> bool {
        matches!(
            self,
            Self::Src1Color | Self::OneMinusSrc1Color | Self::Src1Alpha | Self::OneMinusSrc1Alpha
        )
    }
}

/// A blend operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlendOp {
    /// `src + dst`.
    Add,
    /// `src - dst`.
    Subtract,
    /// `dst - src`.
    ReverseSubtract,
    /// The smaller of the two.
    Min,
    /// The larger of the two.
    Max,
}

/// Colour and alpha blending for one render target.
///
/// `(src, dst, op)` blend the RGB colour channels and `(src_alpha, dst_alpha,
/// alpha_op)` blend the alpha channel, using each factor's alpha form (see
/// [`BlendFactor`]). An integer target
/// ([`Format::is_integer`](crate::resource::Format::is_integer)) never blends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendState {
    /// Whether blending is applied; disabled means the source replaces the
    /// destination.
    pub enabled: bool,
    /// Source factor for the colour channels.
    pub src: BlendFactor,
    /// Destination factor for the colour channels.
    pub dst: BlendFactor,
    /// How the colour terms are combined.
    pub op: BlendOp,
    /// Source factor for the alpha channel.
    pub src_alpha: BlendFactor,
    /// Destination factor for the alpha channel.
    pub dst_alpha: BlendFactor,
    /// How the alpha terms are combined.
    pub alpha_op: BlendOp,
}

impl Default for BlendState {
    fn default() -> Self {
        Self::replace()
    }
}

impl BlendState {
    /// No blending: the source replaces the destination.
    pub const fn replace() -> Self {
        Self {
            enabled: false,
            src: BlendFactor::One,
            dst: BlendFactor::Zero,
            op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Add,
        }
    }

    /// Straight alpha blending: `src * src.a + dst * (1 - src.a)` for both
    /// colour and alpha channels.
    pub const fn alpha() -> Self {
        Self {
            enabled: true,
            src: BlendFactor::SrcAlpha,
            dst: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
            src_alpha: BlendFactor::SrcAlpha,
            dst_alpha: BlendFactor::OneMinusSrcAlpha,
            alpha_op: BlendOp::Add,
        }
    }

    /// Blending with separate colour and alpha equations: `(src, dst, op)`
    /// for RGB and `(src_alpha, dst_alpha, alpha_op)` for alpha.
    pub const fn separate(
        src: BlendFactor,
        dst: BlendFactor,
        op: BlendOp,
        src_alpha: BlendFactor,
        dst_alpha: BlendFactor,
        alpha_op: BlendOp,
    ) -> Self {
        Self {
            enabled: true,
            src,
            dst,
            op,
            src_alpha,
            dst_alpha,
            alpha_op,
        }
    }
}

/// Which channels of a render target a draw writes: D3D12's
/// `RenderTargetWriteMask`, four bits (RFC 0011 section 8.5).
///
/// A channel outside the mask keeps the value the target already holds, after
/// blending (the mask gates the blended result), and an empty mask writes
/// nothing. A channel the target's format does not have is ignored: an
/// [`A8Unorm`](crate::resource::Format::A8Unorm) target has the alpha channel
/// only, so a mask without [`ColorWriteMask::ALPHA`] writes nothing there.
/// The default is every channel, which is a target with no mask.
///
/// Bits above the fourth are not representable, so a mask is always valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorWriteMask {
    bits: u8,
}

impl ColorWriteMask {
    /// No channel: a draw writes nothing to the target.
    pub const NONE: Self = Self { bits: 0 };
    /// The red channel.
    pub const RED: Self = Self { bits: 1 };
    /// The green channel.
    pub const GREEN: Self = Self { bits: 2 };
    /// The blue channel.
    pub const BLUE: Self = Self { bits: 4 };
    /// The alpha channel.
    pub const ALPHA: Self = Self { bits: 8 };
    /// All four channels.
    pub const ALL: Self = Self { bits: 15 };

    /// The mask of `bits` (red 1, green 2, blue 4, alpha 8), or `None` when a
    /// bit above the fourth is set.
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits <= Self::ALL.bits {
            Some(Self { bits })
        } else {
            None
        }
    }

    /// The four bits: red 1, green 2, blue 4, alpha 8.
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Whether every channel of `other` is in this mask.
    pub const fn contains(self, other: Self) -> bool {
        self.bits & other.bits == other.bits
    }

    /// The channels of either mask.
    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }
}

impl Default for ColorWriteMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl core::ops::BitOr for ColorWriteMask {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

/// One colour attachment of a graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderTargetState {
    /// The attachment's format.
    pub format: Format,
    /// The attachment's blend.
    pub blend: BlendState,
    /// The channels a draw writes; every channel unless set.
    pub write_mask: ColorWriteMask,
}

impl RenderTargetState {
    /// An attachment of `format` with blending off and every channel written.
    pub const fn new(format: Format) -> Self {
        Self {
            format,
            blend: BlendState::replace(),
            write_mask: ColorWriteMask::ALL,
        }
    }

    /// The same attachment with another blend.
    pub const fn with_blend(mut self, blend: BlendState) -> Self {
        self.blend = blend;
        self
    }

    /// The same attachment writing only the channels of `write_mask`.
    pub const fn with_write_mask(mut self, write_mask: ColorWriteMask) -> Self {
        self.write_mask = write_mask;
        self
    }
}

/// A graphics pipeline to create.
#[derive(Clone, Copy, Debug)]
pub struct GraphicsPipelineDesc<'a> {
    /// The root signature the draw binds.
    pub root_signature: RootSignatureId,
    /// The vertex stage.
    pub vertex: ShaderDesc<'a>,
    /// The fragment (pixel) stage.
    pub fragment: ShaderDesc<'a>,
    /// Vertex attributes.
    pub vertices: &'a [VertexElement],
    /// How vertices assemble.
    pub topology: PrimitiveTopology,
    /// Colour attachments, in order.
    pub render_targets: &'a [RenderTargetState],
    /// Depth format, or `None` for no depth attachment.
    pub depth_format: Option<Format>,
    /// Depth/stencil state.
    pub depth: DepthState,
    /// Rasteriser state.
    pub raster: RasterState,
    /// Sample count; must equal every attachment's.
    pub sample_count: u32,
}

/// A compute pipeline to create.
#[derive(Clone, Copy, Debug)]
pub struct ComputePipelineDesc<'a> {
    /// The root signature the dispatch binds.
    pub root_signature: RootSignatureId,
    /// The compute stage.
    pub shader: ShaderDesc<'a>,
    /// Optional exact subgroup size (lanes per subgroup) requested for the
    /// compute stage, or `None` for the device default.
    ///
    /// When `Some(size)`, `size` must be a non-zero power of two; a host that
    /// cannot enforce that subgroup size refuses creation with
    /// [`GpuError::Unsupported`].
    pub subgroup_size: Option<u32>,
}

impl<'a> ComputePipelineDesc<'a> {
    /// A compute pipeline description with no requested subgroup size.
    pub const fn new(root_signature: RootSignatureId, shader: ShaderDesc<'a>) -> Self {
        Self {
            root_signature,
            shader,
            subgroup_size: None,
        }
    }

    /// The same pipeline requesting an exact subgroup size of `size` lanes.
    pub const fn with_subgroup_size(mut self, size: u32) -> Self {
        self.subgroup_size = Some(size);
        self
    }
}

/// A mesh pipeline to create (RFC 0009).
///
/// A mesh pipeline is a graphics pipeline whose geometry comes from a mesh
/// stage, optionally fed by a task stage, instead of vertex buffers and a
/// vertex stage. Everything after geometry (attachments, depth, raster,
/// samples) is described as in [`GraphicsPipelineDesc`].
/// [`HostGpu::create_mesh_pipeline`](crate::HostGpu::create_mesh_pipeline)
/// returns a [`GraphicsPipelineId`](crate::GraphicsPipelineId), bound and
/// destroyed like any other graphics pipeline.
#[derive(Clone, Copy, Debug)]
pub struct MeshPipelineDesc<'a> {
    /// The root signature the draw binds.
    pub root_signature: RootSignatureId,
    /// The task stage ([`ShaderStage::Task`]), or `None`.
    pub task: Option<ShaderDesc<'a>>,
    /// The mesh stage ([`ShaderStage::Mesh`]).
    pub mesh: ShaderDesc<'a>,
    /// The fragment (pixel) stage.
    pub fragment: ShaderDesc<'a>,
    /// Colour attachments, in order.
    pub render_targets: &'a [RenderTargetState],
    /// Depth format, or `None` for no depth attachment.
    pub depth_format: Option<Format>,
    /// Depth/stencil state.
    pub depth: DepthState,
    /// Rasteriser state.
    pub raster: RasterState,
    /// Sample count; must equal every attachment's.
    pub sample_count: u32,
}

/// A mesh pipeline with an optional exact subgroup size (RFC 0014 section
/// 7.1) and an optional fragment-stage subgroup size.
///
/// [`MeshPipelineDesc`] has public fields, so adding subgroup sizes to it
/// would be a signature change (RFC 0009 section 2.4). This wrapper carries them
/// beside the unchanged description, as [`RootSignatureDescEx`] does for
/// samplers and [`ComputePipelineDesc::subgroup_size`] does for compute.
/// [`HostGpu::create_mesh_pipeline_ex`](crate::HostGpu::create_mesh_pipeline_ex)
/// takes it; `create_mesh_pipeline` is the same call with `None`.
#[derive(Clone, Copy, Debug)]
pub struct MeshPipelineDescEx<'a> {
    /// The mesh pipeline, exactly as [`HostGpu::create_mesh_pipeline`](crate::HostGpu::create_mesh_pipeline)
    /// takes it.
    pub base: MeshPipelineDesc<'a>,
    /// Exact subgroup size (lanes per subgroup) requested for the mesh stage,
    /// or `None` for the device default.
    ///
    /// Pass `SpirvModule::required_subgroup_size` for a wave-state module;
    /// the host does not compare them.
    ///
    /// A size the mesh stage cannot be pinned to (not a power of two the
    /// device offers, or a stage that cannot carry a required size) is refused
    /// with [`GpuError::Unsupported`], never
    /// split into smaller subgroups (RFC 0014 section 7.3 row 8).
    pub subgroup_size: Option<u32>,
    /// Required subgroup size (lanes per subgroup) requested for the fragment
    /// stage (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` without
    /// `REQUIRE_FULL_SUBGROUPS_BIT`), or `None` for the device default.
    ///
    /// Zero or a non-power-of-two size is refused with
    /// [`GpuError::InvalidArgument`]; a power
    /// of two the fragment stage cannot be pinned to is refused with
    /// [`GpuError::Unsupported`].
    pub fragment_subgroup_size: Option<u32>,
    /// Rasteriser polygon depth bias (`DepthBias::NONE` disables depth bias).
    pub depth_bias: DepthBias,
    /// Optional sparse colour attachment slots (`None` entries represent
    /// unbound `VK_FORMAT_UNDEFINED` holes). When `Some`, `base.render_targets`
    /// must be empty.
    pub render_target_slots: Option<&'a [Option<RenderTargetState>]>,
}

impl<'a> MeshPipelineDescEx<'a> {
    /// A mesh pipeline description with no requested subgroup size on either
    /// stage.
    pub const fn new(base: MeshPipelineDesc<'a>) -> Self {
        Self {
            base,
            subgroup_size: None,
            fragment_subgroup_size: None,
            depth_bias: DepthBias::NONE,
            render_target_slots: None,
        }
    }

    /// The same pipeline requesting an exact subgroup size of `size` lanes for
    /// the mesh stage.
    pub const fn with_subgroup_size(mut self, size: u32) -> Self {
        self.subgroup_size = Some(size);
        self
    }

    /// Pin the fragment stage's subgroup size on a mesh pipeline
    /// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, without
    /// `REQUIRE_FULL_SUBGROUPS_BIT`).
    pub const fn with_fragment_subgroup_size(mut self, size: u32) -> Self {
        self.fragment_subgroup_size = Some(size);
        self
    }

    /// Set rasteriser polygon depth bias on this mesh pipeline.
    pub const fn with_depth_bias(mut self, bias: DepthBias) -> Self {
        self.depth_bias = bias;
        self
    }

    /// Set sparse colour attachment slots (`None` entries represent unbound
    /// `VK_FORMAT_UNDEFINED` holes). `base.render_targets` must be empty when
    /// this is set.
    pub const fn with_render_target_slots(
        mut self,
        slots: &'a [Option<RenderTargetState>],
    ) -> Self {
        self.render_target_slots = Some(slots);
        self
    }
}

/// Extended graphics pipeline description carrying optional per-stage
/// Vulkan 1.3 required subgroup sizes (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`),
/// depth bias, per-binding vertex input rates, and sparse colour attachment slots.
///
/// Mirrors [`MeshPipelineDescEx`] and [`ComputePipelineDesc::with_subgroup_size`]:
/// construct via [`Self::new`] so future fields can be added without breaking
/// struct literals (RFC 0009 section 2.4).
#[derive(Clone, Copy, Debug)]
pub struct GraphicsPipelineDescEx<'a> {
    /// The graphics pipeline, exactly as
    /// [`HostGpu::create_graphics_pipeline`](crate::HostGpu::create_graphics_pipeline)
    /// takes it.
    pub base: GraphicsPipelineDesc<'a>,
    /// Required subgroup size for the vertex stage (`None` uses the device
    /// default).
    pub vertex_subgroup_size: Option<u32>,
    /// Required subgroup size for the fragment stage (`None` uses the device
    /// default).
    pub fragment_subgroup_size: Option<u32>,
    /// Rasteriser polygon depth bias (`DepthBias::NONE` disables depth bias).
    pub depth_bias: DepthBias,
    /// Per-binding vertex input rates (slots not listed default to
    /// [`VertexInputRate::Vertex`]).
    pub vertex_bindings: &'a [VertexBindingDesc],
    /// Optional sparse colour attachment slots (`None` entries represent
    /// unbound `VK_FORMAT_UNDEFINED` holes). When `Some`, `base.render_targets`
    /// must be empty.
    pub render_target_slots: Option<&'a [Option<RenderTargetState>]>,
}

impl<'a> GraphicsPipelineDescEx<'a> {
    /// Wrap a [`GraphicsPipelineDesc`] with default extended state.
    pub const fn new(base: GraphicsPipelineDesc<'a>) -> Self {
        Self {
            base,
            vertex_subgroup_size: None,
            fragment_subgroup_size: None,
            depth_bias: DepthBias::NONE,
            vertex_bindings: &[],
            render_target_slots: None,
        }
    }

    /// Pin the vertex stage's subgroup size
    /// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, without
    /// `REQUIRE_FULL_SUBGROUPS_BIT`).
    pub const fn with_vertex_subgroup_size(mut self, size: u32) -> Self {
        self.vertex_subgroup_size = Some(size);
        self
    }

    /// Pin the fragment stage's subgroup size
    /// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, without
    /// `REQUIRE_FULL_SUBGROUPS_BIT`).
    pub const fn with_fragment_subgroup_size(mut self, size: u32) -> Self {
        self.fragment_subgroup_size = Some(size);
        self
    }

    /// Set rasteriser polygon depth bias on this graphics pipeline.
    pub const fn with_depth_bias(mut self, bias: DepthBias) -> Self {
        self.depth_bias = bias;
        self
    }

    /// Set per-binding vertex input rates on this graphics pipeline.
    pub const fn with_vertex_bindings(mut self, bindings: &'a [VertexBindingDesc]) -> Self {
        self.vertex_bindings = bindings;
        self
    }

    /// Set sparse colour attachment slots (`None` entries represent unbound
    /// `VK_FORMAT_UNDEFINED` holes). `base.render_targets` must be empty when
    /// this is set.
    pub const fn with_render_target_slots(
        mut self,
        slots: &'a [Option<RenderTargetState>],
    ) -> Self {
        self.render_target_slots = Some(slots);
        self
    }
}

/// The format a pipeline's depth attachment uses, if any.
impl<'a> GraphicsPipelineDesc<'a> {
    /// Whether the description names a depth attachment.
    pub const fn has_depth(&self) -> bool {
        self.depth_format.is_some()
    }

    /// The vertex buffer slots the attributes read, as a count.
    ///
    /// A slot number is used as an index, so the count is one past the highest
    /// slot; an attribute at slot 3 means four slots must be bound even when
    /// the middle ones are empty.
    pub fn vertex_slot_count(&self) -> u32 {
        self.vertices
            .iter()
            .map(|element| element.buffer_slot.saturating_add(1))
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_stencil_is_the_default_and_the_defaults_are_d3d12s() {
        assert_eq!(DepthState::default().stencil, None);
        assert_eq!(DepthState::disabled().stencil, None);
        // D3D12_DEFAULT_STENCIL_{READ,WRITE}_MASK and a pass-through face.
        let state = StencilState::default();
        assert_eq!((state.read_mask, state.write_mask), (0xff, 0xff));
        for face in [state.front, state.back] {
            assert_eq!(face.compare, CompareOp::Always);
            assert_eq!(
                (face.fail, face.pass, face.depth_fail),
                (StencilOp::Keep, StencilOp::Keep, StencilOp::Keep)
            );
        }
        // The same face on both sides, then each part replaced on its own.
        let write = StencilFaceState::keep().with_pass(StencilOp::Replace);
        let test = StencilFaceState::keep()
            .with_compare(CompareOp::Equal)
            .with_fail(StencilOp::Zero)
            .with_depth_fail(StencilOp::Invert);
        let both = StencilState::new(write).with_masks(0x0f, 0xf0);
        assert_eq!(both.front, both.back);
        assert_eq!((both.read_mask, both.write_mask), (0x0f, 0xf0));
        let split = both.with_faces(write, test);
        assert_eq!(split.front, write);
        assert_eq!(split.back, test);
        assert_eq!(test.compare, CompareOp::Equal);
        assert_eq!(test.fail, StencilOp::Zero);
        assert_eq!(test.pass, StencilOp::Keep);
        assert_eq!(test.depth_fail, StencilOp::Invert);
        // The builder changes the stencil and nothing of the depth test.
        let depth = DepthState::default().with_stencil(split);
        assert_eq!(depth.stencil, Some(split));
        assert_eq!(
            (depth.test, depth.write, depth.compare),
            (true, true, CompareOp::LessEqual)
        );
        assert_eq!(depth.without_stencil(), DepthState::default());
    }

    #[test]
    fn a_stencil_state_needs_a_stencil_plane() {
        let none = DepthState::disabled();
        let with = DepthState::disabled().with_stencil(StencilState::default());
        for format in [
            None,
            Some(Format::D16Unorm),
            Some(Format::D32Float),
            Some(Format::D24UnormS8Uint),
            Some(Format::D32FloatS8Uint),
        ] {
            assert_eq!(check_stencil_format(format, &none), Ok(()), "{format:?}");
        }
        for format in [None, Some(Format::D16Unorm), Some(Format::D32Float)] {
            assert_eq!(
                check_stencil_format(format, &with),
                Err(GpuError::InvalidArgument(
                    "stencil state without a stencil format"
                )),
                "{format:?}"
            );
        }
        for format in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
            assert_eq!(check_stencil_format(Some(format), &with), Ok(()));
        }
    }

    #[test]
    fn no_depth_bounds_test_is_the_default_and_the_range_is_checked() {
        // Off in both presets, and the builder changes nothing else.
        assert!(!DepthState::default().depth_bounds_test);
        assert!(!DepthState::disabled().depth_bounds_test);
        let on = DepthState::default().with_depth_bounds_test(true);
        assert!(on.depth_bounds_test);
        assert_eq!(
            (on.test, on.write, on.compare, on.stencil),
            (true, true, CompareOp::LessEqual, None)
        );
        assert_eq!(on.with_depth_bounds_test(false), DepthState::default());

        // A bounds test needs a depth attachment, depth-only included; the
        // off state needs nothing.
        let off = DepthState::disabled();
        for format in [
            None,
            Some(Format::D16Unorm),
            Some(Format::D32Float),
            Some(Format::D24UnormS8Uint),
            Some(Format::D32FloatS8Uint),
        ] {
            assert_eq!(
                check_depth_bounds_format(format, &off),
                Ok(()),
                "{format:?}"
            );
        }
        let refusing = Err(GpuError::InvalidArgument(
            "depth bounds without a depth format",
        ));
        assert_eq!(check_depth_bounds_format(None, &on), refusing);
        for format in [
            Format::D16Unorm,
            Format::D32Float,
            Format::D24UnormS8Uint,
            Format::D32FloatS8Uint,
        ] {
            assert_eq!(
                check_depth_bounds_format(Some(format), &on),
                Ok(()),
                "{format:?}"
            );
        }

        // The range: both endpoints and every interior range pass, whatever
        // is outside `[0, 1]`, inverted or NaN refuses by name.
        for (min, max) in [(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.25, 0.75)] {
            assert_eq!(check_depth_bounds_range(min, max), Ok(()), "{min}..={max}");
        }
        let range = Err(GpuError::InvalidArgument("depth bounds range"));
        for (min, max) in [
            (-f32::EPSILON, 1.0),
            (0.0, 1.0 + f32::EPSILON),
            (0.75, 0.25),
            (f32::NAN, 1.0),
            (0.0, f32::NAN),
            (f32::NEG_INFINITY, f32::INFINITY),
        ] {
            assert_eq!(check_depth_bounds_range(min, max), range, "{min}..={max}");
        }
    }

    #[test]
    fn conservative_raster_is_off_unless_set() {
        assert_eq!(
            RasterState::default().conservative_raster,
            ConservativeRaster::Off
        );
        let on = RasterState::default().with_conservative_raster(ConservativeRaster::Overestimate);
        assert_eq!(on.conservative_raster, ConservativeRaster::Overestimate);
        // The builder changes the mode and nothing else.
        assert_eq!(
            (on.fill, on.cull, on.front_face, on.depth_clip),
            (FillMode::Solid, CullMode::None, FrontFace::Clockwise, true)
        );
        assert_eq!(
            on.with_conservative_raster(ConservativeRaster::Off),
            RasterState::default()
        );
    }

    #[test]
    fn a_render_target_writes_every_channel_unless_a_mask_is_set() {
        let target = RenderTargetState::new(Format::R8G8B8A8Unorm);
        assert_eq!(target.write_mask, ColorWriteMask::ALL);
        assert_eq!(ColorWriteMask::default(), ColorWriteMask::ALL);
        assert_eq!(ColorWriteMask::ALL.bits(), 0b1111);
        // The mask is part of the state: two targets that differ only in it
        // are different targets, and the blend is untouched by it.
        let masked = target.with_write_mask(ColorWriteMask::RED | ColorWriteMask::BLUE);
        assert_ne!(masked, target);
        assert_eq!(masked.blend, target.blend);
        assert_eq!(masked.write_mask.bits(), 0b0101);
        assert_eq!(masked.with_write_mask(ColorWriteMask::ALL), target);
        assert_eq!(
            target.with_blend(BlendState::alpha()).write_mask,
            ColorWriteMask::ALL
        );
        assert_eq!(
            masked.with_blend(BlendState::alpha()).write_mask,
            masked.write_mask
        );
    }

    #[test]
    fn a_write_mask_is_four_bits_in_d3d12_order() {
        let channels = [
            ColorWriteMask::RED,
            ColorWriteMask::GREEN,
            ColorWriteMask::BLUE,
            ColorWriteMask::ALPHA,
        ];
        for (index, channel) in channels.into_iter().enumerate() {
            assert_eq!(channel.bits(), 1 << index);
            assert!(ColorWriteMask::ALL.contains(channel));
            assert!(!ColorWriteMask::NONE.contains(channel));
        }
        assert_eq!(ColorWriteMask::NONE.bits(), 0);
        assert!(ColorWriteMask::NONE.contains(ColorWriteMask::NONE));
        for bits in 0..=15u8 {
            let mask = ColorWriteMask::from_bits(bits).unwrap();
            assert_eq!(mask.bits(), bits);
            assert_eq!(
                channels
                    .into_iter()
                    .fold(ColorWriteMask::NONE, |all, channel| {
                        if mask.contains(channel) {
                            all | channel
                        } else {
                            all
                        }
                    }),
                mask
            );
        }
        // A bit above the fourth is not a channel, so no mask holds it.
        for bits in 16..=255u8 {
            assert_eq!(ColorWriteMask::from_bits(bits), None, "{bits:#x}");
        }
        assert_eq!(
            ColorWriteMask::RED.union(ColorWriteMask::ALPHA),
            ColorWriteMask::from_bits(0b1001).unwrap()
        );
    }

    #[test]
    fn shader_code_keeps_its_encoding() {
        let words = [0x0723_0203u32, 0x0001_0000];
        let spirv = ShaderCode::Spirv(&words);
        assert_eq!(spirv.format(), ShaderFormat::Spirv);
        assert_eq!(spirv.byte_len(), 8);
        assert!(!spirv.is_empty());

        let dxil = ShaderCode::Dxil(b"DXBC");
        assert_eq!(dxil.format(), ShaderFormat::Dxil);
        assert_eq!(dxil.byte_len(), 4);

        assert!(ShaderCode::Spirv(&[]).is_empty());
        assert!(ShaderCode::Dxil(&[]).is_empty());

        let desc = ShaderDesc::new(ShaderStage::Fragment, dxil, "main");
        assert_eq!(desc.code.format(), ShaderFormat::Dxil);
        assert_eq!(desc.entry_point, "main");
    }

    #[test]
    fn vertex_attributes_size_the_slots_they_read() {
        let elements = [
            VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
            VertexElement::new(1, 2, 12, VertexFormat::Float32x2),
        ];
        assert_eq!(VertexFormat::Float32x3.size(), 12);
        assert_eq!(VertexFormat::Uint32x4.size(), 16);

        let expected = [
            (VertexFormat::Unorm8x2, 2, 1),
            (VertexFormat::Snorm8x2, 2, 1),
            (VertexFormat::Uint8x2, 2, 1),
            (VertexFormat::Sint8x2, 2, 1),
            (VertexFormat::Unorm8x4, 4, 1),
            (VertexFormat::Snorm8x4, 4, 1),
            (VertexFormat::Uint8x4, 4, 1),
            (VertexFormat::Sint8x4, 4, 1),
            (VertexFormat::Float16, 2, 2),
            (VertexFormat::Unorm16, 2, 2),
            (VertexFormat::Snorm16, 2, 2),
            (VertexFormat::Uint16, 2, 2),
            (VertexFormat::Sint16, 2, 2),
            (VertexFormat::Float16x2, 4, 2),
            (VertexFormat::Unorm16x2, 4, 2),
            (VertexFormat::Snorm16x2, 4, 2),
            (VertexFormat::Uint16x2, 4, 2),
            (VertexFormat::Sint16x2, 4, 2),
            (VertexFormat::Float16x4, 8, 2),
            (VertexFormat::Unorm16x4, 8, 2),
            (VertexFormat::Snorm16x4, 8, 2),
            (VertexFormat::Uint16x4, 8, 2),
            (VertexFormat::Sint16x4, 8, 2),
            (VertexFormat::Float32, 4, 4),
            (VertexFormat::Float32x2, 8, 4),
            (VertexFormat::Float32x3, 12, 4),
            (VertexFormat::Float32x4, 16, 4),
            (VertexFormat::Uint32, 4, 4),
            (VertexFormat::Uint32x2, 8, 4),
            (VertexFormat::Uint32x3, 12, 4),
            (VertexFormat::Uint32x4, 16, 4),
            (VertexFormat::Sint32, 4, 4),
            (VertexFormat::Sint32x2, 8, 4),
            (VertexFormat::Sint32x3, 12, 4),
            (VertexFormat::Sint32x4, 16, 4),
            (VertexFormat::Unorm10_10_10_2, 4, 4),
        ];
        for (format, size, align) in expected {
            assert_eq!(format.size(), size, "{format:?} size");
            assert_eq!(format.alignment(), align, "{format:?} alignment");
        }

        let desc = GraphicsPipelineDesc {
            root_signature: RootSignatureId::new(0, 0),
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&[]), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&[]), "ps"),
            vertices: &elements,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[],
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        // Slot 2 is bound even though slot 1 is not used.
        assert_eq!(desc.vertex_slot_count(), 3);
        assert!(!desc.has_depth());

        let empty = GraphicsPipelineDesc {
            vertices: &[],
            ..desc
        };
        assert_eq!(empty.vertex_slot_count(), 0);
    }

    #[test]
    fn topology_and_blend_defaults_are_the_boot_path() {
        assert_eq!(
            PrimitiveTopology::default(),
            PrimitiveTopology::TriangleList
        );
        assert_eq!(
            PrimitiveTopology::TriangleList.vertices_per_primitive(),
            Some(3)
        );
        assert_eq!(
            PrimitiveTopology::TriangleStrip.vertices_per_primitive(),
            None
        );

        let replace = BlendState::replace();
        assert!(!replace.enabled);
        assert_eq!(BlendState::default(), replace);
        assert_eq!(replace.src, BlendFactor::One);
        assert_eq!(replace.dst, BlendFactor::Zero);
        assert_eq!(replace.op, BlendOp::Add);
        assert_eq!(replace.src_alpha, BlendFactor::One);
        assert_eq!(replace.dst_alpha, BlendFactor::Zero);
        assert_eq!(replace.alpha_op, BlendOp::Add);

        let alpha = BlendState::alpha();
        assert!(alpha.enabled);
        assert_eq!(alpha.src, BlendFactor::SrcAlpha);
        assert_eq!(alpha.dst, BlendFactor::OneMinusSrcAlpha);
        assert_eq!(alpha.op, BlendOp::Add);
        assert_eq!(alpha.src_alpha, BlendFactor::SrcAlpha);
        assert_eq!(alpha.dst_alpha, BlendFactor::OneMinusSrcAlpha);
        assert_eq!(alpha.alpha_op, BlendOp::Add);

        let separate = BlendState::separate(
            BlendFactor::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::One,
            BlendFactor::Zero,
            BlendOp::Subtract,
        );
        assert!(separate.enabled);
        assert_eq!(separate.src, BlendFactor::SrcAlpha);
        assert_eq!(separate.dst, BlendFactor::OneMinusSrcAlpha);
        assert_eq!(separate.op, BlendOp::Add);
        assert_eq!(separate.src_alpha, BlendFactor::One);
        assert_eq!(separate.dst_alpha, BlendFactor::Zero);
        assert_eq!(separate.alpha_op, BlendOp::Subtract);

        assert!(RasterState::default().depth_clip);
        assert_eq!(DepthState::default().compare, CompareOp::LessEqual);
        assert!(!DepthState::disabled().test);
    }

    #[test]
    fn table_ranges_and_root_parameters_are_plain_data() {
        const RANGES: [TableRange; 2] = [
            TableRange::new(DescriptorKind::ShaderResourceView, 4),
            TableRange::new(DescriptorKind::Sampler, 2),
        ];
        let parameters = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 8,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &RANGES,
            },
        ];
        // The table is t0-t3 and s0-s1 (RFC 0008 section 3), so the static
        // sampler takes s2: D3D12 refuses a signature whose registers overlap
        // (#149).
        let samplers = [StaticSampler {
            shader_register: 2,
            register_space: 0,
            desc: SamplerDesc::linear_wrap(),
        }];
        let desc = RootSignatureDesc::new(&parameters).with_static_samplers(&samplers);
        assert_eq!(desc.parameters.len(), 2);
        assert_eq!(desc.static_samplers.len(), 1);
        assert!(matches!(
            desc.parameters[0],
            RootParameter::Constants { dword_count: 8, .. }
        ));
        // A table's ranges are borrowed from the caller, so a signature built
        // from a runtime vector is expressible too.
        let runtime_ranges = vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)];
        let runtime = [RootParameter::Table {
            shader_register: 1,
            register_space: 0,
            ranges: &runtime_ranges,
        }];
        let desc = RootSignatureDesc::new(&runtime);
        assert_eq!(desc.parameters.len(), 1);
    }

    #[test]
    fn compute_pipeline_desc_defaults_and_sets_subgroup_size() {
        let sig = RootSignatureId::new(0, 0);
        let shader = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "cs");
        let default_desc = ComputePipelineDesc::new(sig, shader);
        assert_eq!(default_desc.subgroup_size, None);
        let sized_desc = default_desc.with_subgroup_size(64);
        assert_eq!(sized_desc.subgroup_size, Some(64));
    }

    #[test]
    fn mesh_pipeline_desc_ex_carries_the_base_unchanged_and_a_subgroup_size() {
        let spirv: &[u32] = &[];
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        let base = MeshPipelineDesc {
            root_signature: RootSignatureId::new(3, 5),
            task: None,
            mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(spirv), "ms"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(spirv), "ps"),
            render_targets: &targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 4,
        };
        // No size by default, so the extended form of a description is the
        // landed one; the base is carried field for field.
        let default_desc = MeshPipelineDescEx::new(base);
        assert_eq!(default_desc.subgroup_size, None);
        assert_eq!(default_desc.fragment_subgroup_size, None);
        assert_eq!(default_desc.base.root_signature, RootSignatureId::new(3, 5));
        assert_eq!(default_desc.base.mesh.entry_point, "ms");
        assert_eq!(default_desc.base.fragment.entry_point, "ps");
        assert_eq!(default_desc.base.depth_format, Some(Format::D32Float));
        assert_eq!(default_desc.base.sample_count, 4);
        assert_eq!(default_desc.base.render_targets, &targets);
        // The size is set by the builder, replaces an earlier one, and leaves
        // the base alone.
        let sized = default_desc.with_subgroup_size(64);
        assert_eq!(sized.subgroup_size, Some(64));
        assert_eq!(sized.fragment_subgroup_size, None);
        assert_eq!(sized.with_subgroup_size(32).subgroup_size, Some(32));
        let frag_sized = sized.with_fragment_subgroup_size(32);
        assert_eq!(frag_sized.subgroup_size, Some(64));
        assert_eq!(frag_sized.fragment_subgroup_size, Some(32));
        assert_eq!(sized.base.sample_count, 4);
        assert_eq!(default_desc.subgroup_size, None);
        assert_eq!(default_desc.fragment_subgroup_size, None);
    }

    #[test]
    fn graphics_pipeline_desc_ex_carries_the_base_unchanged_and_stage_subgroup_sizes() {
        let spirv: &[u32] = &[];
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        let base = GraphicsPipelineDesc {
            root_signature: RootSignatureId::new(2, 7),
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(spirv), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(spirv), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        let default_desc = GraphicsPipelineDescEx::new(base);
        assert_eq!(default_desc.vertex_subgroup_size, None);
        assert_eq!(default_desc.fragment_subgroup_size, None);
        assert_eq!(default_desc.base.root_signature, RootSignatureId::new(2, 7));
        assert_eq!(default_desc.base.vertex.entry_point, "vs");
        assert_eq!(default_desc.base.fragment.entry_point, "ps");
        assert_eq!(default_desc.base.depth_format, Some(Format::D32Float));
        assert_eq!(default_desc.base.render_targets, &targets);

        let vs_sized = default_desc.with_vertex_subgroup_size(32);
        assert_eq!(vs_sized.vertex_subgroup_size, Some(32));
        assert_eq!(vs_sized.fragment_subgroup_size, None);

        let both = vs_sized.with_fragment_subgroup_size(64);
        assert_eq!(both.vertex_subgroup_size, Some(32));
        assert_eq!(both.fragment_subgroup_size, Some(64));
        assert_eq!(
            both.with_fragment_subgroup_size(32).fragment_subgroup_size,
            Some(32)
        );
        assert_eq!(default_desc.vertex_subgroup_size, None);
        assert_eq!(default_desc.fragment_subgroup_size, None);
    }

    #[test]
    fn depth_bias_blend_factors_vertex_bindings_and_sparse_slots_validate() {
        assert!(!DepthBias::NONE.is_enabled());
        assert!(DepthBias::new(1.0, 0.0, 0.0).is_enabled());
        assert!(DepthBias::new(0.0, 0.0, -1.5).is_enabled());
        assert!(!DepthBias::new(0.0, 0.5, 0.0).is_enabled());
        assert_eq!(check_depth_bias(DepthBias::NONE, false), Ok(()));
        assert_eq!(
            check_depth_bias(DepthBias::new(-2.0, 0.0, -1.0), false),
            Ok(())
        );
        assert_eq!(
            check_depth_bias(DepthBias::new(1.0, 0.01, 0.0), false),
            Err(GpuError::Unsupported("depth bias clamp"))
        );
        assert_eq!(
            check_depth_bias(DepthBias::new(1.0, 0.01, 0.0), true),
            Ok(())
        );
        for bad in [
            DepthBias::new(f32::NAN, 0.0, 0.0),
            DepthBias::new(0.0, f32::INFINITY, 0.0),
            DepthBias::new(0.0, 0.0, f32::NEG_INFINITY),
        ] {
            assert_eq!(
                check_depth_bias(bad, true),
                Err(GpuError::InvalidArgument("depth bias"))
            );
        }

        for f in [
            BlendFactor::ConstantColor,
            BlendFactor::OneMinusConstantColor,
            BlendFactor::ConstantAlpha,
            BlendFactor::OneMinusConstantAlpha,
        ] {
            assert!(f.uses_constant());
            assert!(!f.is_dual_source());
        }
        for f in [
            BlendFactor::Src1Color,
            BlendFactor::OneMinusSrc1Color,
            BlendFactor::Src1Alpha,
            BlendFactor::OneMinusSrc1Alpha,
        ] {
            assert!(!f.uses_constant());
            assert!(f.is_dual_source());
        }
        for f in [
            BlendFactor::DstAlpha,
            BlendFactor::OneMinusDstAlpha,
            BlendFactor::SrcAlphaSaturate,
        ] {
            assert!(!f.uses_constant());
            assert!(!f.is_dual_source());
        }

        let bindings = [VertexBindingDesc::vertex(0), VertexBindingDesc::instance(1)];
        assert_eq!(check_vertex_bindings(&bindings, 4), Ok(()));
        assert_eq!(
            check_vertex_bindings(
                &[VertexBindingDesc::vertex(1), VertexBindingDesc::instance(1)],
                4
            ),
            Err(GpuError::InvalidArgument("duplicate vertex binding slot"))
        );
        assert_eq!(
            check_vertex_bindings(&[VertexBindingDesc::instance(4)], 4),
            Err(GpuError::Unsupported("vertex element limits"))
        );

        let rt = RenderTargetState::new(Format::R8G8B8A8Unorm);
        let sparse = [Some(rt), None, Some(rt)];
        assert_eq!(
            check_render_target_slots(&[rt], Some(&sparse), true),
            Err(GpuError::InvalidArgument("conflicting render target lists"))
        );
        assert_eq!(
            check_render_target_slots(&[], Some(&sparse), false),
            Err(GpuError::Unsupported("sparse render targets"))
        );
        assert_eq!(check_render_target_slots(&[], Some(&sparse), true), Ok(()));
        assert_eq!(
            check_render_target_slots(&[], Some(&[Some(rt)]), false),
            Ok(())
        );
    }
}
