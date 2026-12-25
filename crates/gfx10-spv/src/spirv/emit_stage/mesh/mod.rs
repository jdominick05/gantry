//! RFC 0014 S8a: the one-wave `MeshEXT` stage (`emit_mesh_root`).
//!
//! A GFX10 mesh program sends an output allocation request (`s_sendmsg` of
//! message 9), then lane *n* exports vertex *n* (`exp pos0`, `exp param<k>`)
//! and primitive *n* (`exp prim`). This lowers to one `MeshEXT` entry point with
//! no task stage: the thread index is `LocalInvocationIndex` (also the lane, and
//! the wave index is 0, section 5.2); the request becomes `OpSetMeshOutputsEXT`
//! with both counts clamped (5.4); an export writes the output arrays at the
//! thread index in a helper, under EXEC and the counts (5.5, 5.6); every
//! primitive slot below `P'` starts as `(0, 0, 0)` (5.4); `Input::MeshGroup` is the
//! row-major `WorkgroupId` over `NumWorkgroups` times the group size (5.3).
//! A program with a whole-wave decision is wave-state (RFC 0014 S8c, section
//! 5.2): the thread index is `SubgroupId * W + SubgroupLocalInvocationId`.
//! The `exp prim` word's layout is the decoder's convention (RFC 0014 open
//! item O1): 9-bit indices at bits 0, 10 and 20, bit 31 culls, as the degenerate triangle `(0, 0, 0)`
//! (no `CullPrimitiveEXT` output: see RFC 0014 section 12.5).

mod analysis;
mod decls;
mod ids;
mod plan;
mod stage;

use super::graphics::plan_param_export;
use super::pos_outputs::ActivePosOutputs;
use super::*;
use crate::io::{Input, Target};

use analysis::{check_join, check_late_join, check_wave_info_use, on_every_path};
pub(super) use analysis::mbcnt_reads_a_mask;
pub(super) use decls::MeshTypes;
use ids::MeshIds;
pub(super) use ids::MeshEmit;
pub(super) use plan::MeshPlan;

const EXECUTION_MODE_OUTPUT_VERTICES: u32 = 26;
const EXECUTION_MODE_OUTPUT_PRIMITIVES: u32 = 5270;
const EXECUTION_MODE_OUTPUT_TRIANGLES: u32 = 5298;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_POINT_SIZE: u32 = 1;
const BUILTIN_CLIP_DISTANCE: u32 = 3;
const BUILTIN_CULL_DISTANCE: u32 = 4;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_SUBGROUP_ID: u32 = 40;
const BUILTIN_PRIMITIVE_TRIANGLE_INDICES: u32 = 5296;
const OP_SET_MESH_OUTPUTS: u32 = 5295;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_MEMBER_DECORATE: u32 = 72;
const GLSL_UMIN: u32 = 38;
const GLSL_UMAX: u32 = 41;
/// The largest group, vertex count and primitive count D3D12 allows, and the
/// bounds RFC 0014 section 6's `mesh group size` and `mesh output counts` use.
const MESH_LIMIT: u32 = 256;

/// The output topology of a mesh container. Only triangles translate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshTopology {
    Triangles,
    Lines,
    Points,
}

/// The container's mesh shape (RFC 0014 section 5.10): the thread-group size
/// and the declared output maxima. The translator does not derive them from
/// the code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshShape {
    /// Threads in the group (`numthreads`), the module's `LocalSize.x`.
    pub group_size: u32,
    /// The module's `OutputVertices`.
    pub max_vertices: u32,
    /// The module's `OutputPrimitivesEXT`.
    pub max_primitives: u32,
    pub topology: MeshTopology,
    /// The program's LDS allocation in bytes (RFC 0014 section 5.9, S8d): the
    /// length of the one `Workgroup` array a `ds_*` access reads, rounded up
    /// to a dword, as `emit_compute_with_lds`'s `lds_bytes` is. 0 is no
    /// allocation, and a `ds_*` access then refuses `lds size`.
    pub lds_bytes: u32,
}

/// Options for mesh stage emission: the vertex stage's `flip_y`, unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshOptions {
    /// Negate clip-space `Position.y` when exporting `pos0`.
    pub flip_y: bool,
}

/// Emit a one-wave `MeshEXT` SPIR-V module using an RFC 0008 [`RootBlock`] and
/// user-SGPR [`SgprBinding`]s (RFC 0014 sections 5.1 to 5.10). Every parameter
/// row is 32-bit: [`emit_mesh_root_with`] with `ParamWidths::default()`.
pub fn emit_mesh_root(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    shape: MeshShape,
    options: MeshOptions,
) -> Result<SpirvModule, ShaderError> {
    emit_mesh_root_with(
        program,
        io,
        root,
        bindings,
        shape,
        options,
        &ParamWidths::default(),
    )
}

/// [`emit_mesh_root`] with the caller's [`ParamWidths`] (RFC 0015 section
/// 10.2): a compressed export, or a plain export of packed halves, to a half
/// row writes each enabled half widened exactly into the row's `Location`
/// output array, as [`emit_vertex_root_with`] does. The pixel stage that reads
/// the row takes the same widths (`emit_fragment_root_with`), from one
/// signature, and [`check_param_link`] is the width contract between them.
pub fn emit_mesh_root_with(
    program: &Program,
    io: &Io,
    root: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    shape: MeshShape,
    options: MeshOptions,
    widths: &ParamWidths,
) -> Result<SpirvModule, ShaderError> {
    emit_stage_with_options(
        program,
        io,
        RootMode::Root(StageRoot {
            block: root,
            bindings,
        }),
        StageConfig::Mesh(shape),
        VertexOptions {
            flip_y: options.flip_y,
        },
        widths,
        crate::spirv::setreg::FP_ROUND_RNE,
    )
}

fn err<T>(offset: usize, what: &'static str) -> Result<T, ShaderError> {
    Err(ShaderError::Unsupported { offset, what })
}

/// Which per-vertex output array an export writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VertexOut {
    Position,
    PosAux(u8),
    Param(u8),
}

/// What an `exp` instruction is, for a mesh program.
enum ExportKind {
    Vertex(VertexOut),
    Primitive,
}

fn export_kind(
    target: u8,
    offset: usize,
    pos_outputs: Option<&PositionOutputs>,
) -> Result<ExportKind, ShaderError> {
    match target {
        12 => Ok(ExportKind::Vertex(VertexOut::Position)),
        13..=15 if pos_outputs.and_then(|pos| pos.slot(target - 12)).is_some() => {
            Ok(ExportKind::Vertex(VertexOut::PosAux(target - 12)))
        }
        20 => Ok(ExportKind::Primitive),
        32..=63 => Ok(ExportKind::Vertex(VertexOut::Param(target - 32))),
        _ => err(offset, "mesh export target"),
    }
}

/// Optional `position_block` auxiliary member indices (member `0` is always `Position`).
#[derive(Clone, Copy, Debug)]
struct PosBlockLayout {
    point_size_member: Option<u32>,
    clip_member: Option<u32>,
    cull_member: Option<u32>,
}

/// The capability and extension the module declares.
pub(super) const CAPABILITY: u32 = 5283;
pub(super) const EXTENSION: &str = "SPV_EXT_mesh_shader";
