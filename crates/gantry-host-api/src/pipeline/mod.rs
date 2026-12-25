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

mod blend;
mod desc;
mod raster;
mod root_signature;
mod shader;
mod vertex;

#[cfg(test)]
mod tests;

#[cfg(doc)]
use crate::error::GpuError;

pub use blend::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, RenderTargetState, check_render_target_slots,
};
pub use desc::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx,
};
pub use raster::{
    ConservativeRaster, CullMode, DepthBias, DepthState, FillMode, FrontFace, RasterState,
    StencilFaceState, StencilOp, StencilState, check_depth_bias, check_depth_bounds_format,
    check_depth_bounds_range, check_stencil_format,
};
pub use root_signature::{
    RootParameter, RootSignatureDesc, RootSignatureDescEx, StaticSampler, StaticSamplerEx,
    TableRange,
};
pub use shader::{ShaderCode, ShaderDesc, ShaderFormat, ShaderStage};
pub use vertex::{
    PrimitiveTopology, VertexBindingDesc, VertexElement, VertexFormat, VertexInputRate,
    check_vertex_bindings,
};
