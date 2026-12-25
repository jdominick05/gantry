//! Vertex and Fragment stage entry points (`emit_vertex_root*`,
//! `emit_fragment_root*`).
use super::*;

fn root_mode<'a>(block: &'a RootBlock, bindings: &'a [(u8, SgprBinding)]) -> RootMode<'a> {
    RootMode::Root(StageRoot { block, bindings })
}

/// Emit a Vertex SPIR-V module using an RFC 0008 [`RootBlock`] and user-SGPR
/// [`SgprBinding`]s.
pub fn emit_vertex_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    options: VertexOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_vertex_root_with(
        program,
        io,
        root,
        bindings,
        options,
        &ParamWidths::default(),
    )
}

/// [`emit_vertex_root`] with the caller's [`ParamWidths`] (RFC 0015): a
/// compressed export, or a plain export of packed halves, to a half row writes
/// each enabled half widened exactly into the row's `Location`. With
/// `ParamWidths::default()` this is `emit_vertex_root`.
pub fn emit_vertex_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    options: VertexOptions,
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        root_mode(root, bindings),
        StageConfig::Vertex,
        options,
        widths,
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}

/// Emit a Fragment SPIR-V module using an RFC 0008 [`RootBlock`] and user-SGPR
/// [`SgprBinding`]s.
pub fn emit_fragment_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
) -> Result<SpirvModule, ShaderError> {
    emit_fragment_root_with(program, io, root, bindings, &ParamWidths::default())
}

/// [`emit_fragment_root`] with the caller's [`ParamWidths`] (RFC 0015): a
/// `v_interp_p1ll_f16` / `v_interp_p2_f16` pair on a half row reads the row's
/// `Location`, rounds the interpolated f32 once to f16 and writes the half
/// `op_sel[3]` selects. With `ParamWidths::default()` this is
/// `emit_fragment_root`.
pub fn emit_fragment_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        root_mode(root, bindings),
        StageConfig::Fragment,
        VertexOptions::default(),
        widths,
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}
