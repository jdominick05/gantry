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
