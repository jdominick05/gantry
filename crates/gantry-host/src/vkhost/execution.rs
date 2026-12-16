//! V6a (#189): the device-free half of `VkHost`'s global barriers, RFC 0010
//! sections 4.2-4.6. The Vulkan half is `VkHost::global_barriers`.
//!
//! [`plan`] answers a call's refusals in section 4.5's order and maps each
//! element that orders something to one `VkMemoryBarrier2`'s four masks. Rows 5
//! and 6 are `GlobalBarrier::check`, so every host answers the same strings.
//! A global barrier never changes a resource's state or layout: nothing here
//! names a resource.

use ash::vk;
use gantry_host_api::command::CommandListKind;
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::{GpuError, GpuResult};

/// Row 3: a non-empty slice inside an open rendering instance. Vulkan allows
/// only framebuffer-local dependencies there and VkHost has no local-read
/// support; the words are `barriers`' own.
pub(crate) const BARRIER_IN_PASS: GpuError = GpuError::Unsupported("barrier inside a render pass");

/// Row 4: a stage or access bit this host does not map.
pub(crate) const UNMAPPED_SCOPE: GpuError = GpuError::Unsupported("global barrier scope");

/// One `VkMemoryBarrier2`'s masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dependency {
    pub(crate) src_stage: vk::PipelineStageFlags2,
    pub(crate) src_access: vk::AccessFlags2,
    pub(crate) dst_stage: vk::PipelineStageFlags2,
    pub(crate) dst_access: vk::AccessFlags2,
}

type Stage = vk::PipelineStageFlags2;
type Access = vk::AccessFlags2;

/// Section 4.6's stage table, one row per `SyncStages` bit except `NONE`.
pub(crate) const STAGES: [(SyncStages, Stage); 9] = [
    (SyncStages::INDIRECT, Stage::DRAW_INDIRECT),
    (SyncStages::INDEX_INPUT, Stage::INDEX_INPUT),
    (
        SyncStages::VERTEX_SHADING,
        Stage::from_raw(
            Stage::VERTEX_ATTRIBUTE_INPUT.as_raw() | Stage::PRE_RASTERIZATION_SHADERS.as_raw(),
        ),
    ),
    (SyncStages::PIXEL_SHADING, Stage::FRAGMENT_SHADER),
    (
        SyncStages::DEPTH_STENCIL,
        Stage::from_raw(Stage::EARLY_FRAGMENT_TESTS.as_raw() | Stage::LATE_FRAGMENT_TESTS.as_raw()),
    ),
    (SyncStages::RENDER_TARGET, Stage::COLOR_ATTACHMENT_OUTPUT),
    (SyncStages::COMPUTE_SHADING, Stage::COMPUTE_SHADER),
    (SyncStages::COPY, Stage::ALL_TRANSFER),
    (SyncStages::ALL, Stage::ALL_COMMANDS),
];

/// Section 4.6's access table, one row per `MemoryAccess` bit except `NONE`.
/// `CONSTANT_READ` and `SHADER_READ` include `SHADER_STORAGE_READ` because a
/// translated shader reads every buffer through a physical storage buffer
/// address (RFC 0004, RFC 0008).
pub(crate) const ACCESSES: [(MemoryAccess, Access); 14] = [
    (MemoryAccess::INDIRECT_READ, Access::INDIRECT_COMMAND_READ),
    (MemoryAccess::INDEX_READ, Access::INDEX_READ),
    (MemoryAccess::VERTEX_READ, Access::VERTEX_ATTRIBUTE_READ),
    (
        MemoryAccess::CONSTANT_READ,
        Access::from_raw(Access::UNIFORM_READ.as_raw() | Access::SHADER_STORAGE_READ.as_raw()),
    ),
    (
        MemoryAccess::SHADER_READ,
        Access::from_raw(
            Access::SHADER_SAMPLED_READ.as_raw() | Access::SHADER_STORAGE_READ.as_raw(),
        ),
    ),
    (MemoryAccess::SHADER_WRITE, Access::SHADER_STORAGE_WRITE),
    (
        MemoryAccess::RENDER_TARGET_READ,
        Access::COLOR_ATTACHMENT_READ,
    ),
    (
        MemoryAccess::RENDER_TARGET_WRITE,
        Access::COLOR_ATTACHMENT_WRITE,
    ),
    (
        MemoryAccess::DEPTH_STENCIL_READ,
        Access::DEPTH_STENCIL_ATTACHMENT_READ,
    ),
    (
        MemoryAccess::DEPTH_STENCIL_WRITE,
        Access::from_raw(
            Access::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                | Access::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
        ),
    ),
    (MemoryAccess::COPY_READ, Access::TRANSFER_READ),
    (MemoryAccess::COPY_WRITE, Access::TRANSFER_WRITE),
    (MemoryAccess::ANY_READ, Access::MEMORY_READ),
    (MemoryAccess::ANY_WRITE, Access::MEMORY_WRITE),
];

/// The masks of `stages` under `table`, or `None` when a bit is in no row:
/// a bit added to the neutral type after this table was written is refused,
/// never dropped.
fn map_stages(table: &[(SyncStages, Stage)], stages: SyncStages) -> Option<Stage> {
    let mut mapped = SyncStages::NONE;
    let mut mask = Stage::NONE;
    for &(bit, flags) in table {
        if stages.contains(bit) {
            mapped = mapped | bit;
            mask |= flags;
        }
    }
    (mapped == stages).then_some(mask)
}

/// [`map_stages`] for accesses.
fn map_access(table: &[(MemoryAccess, Access)], access: MemoryAccess) -> Option<Access> {
    let mut mapped = MemoryAccess::NONE;
    let mut mask = Access::NONE;
    for &(bit, flags) in table {
        if access.contains(bit) {
            mapped = mapped | bit;
            mask |= flags;
        }
    }
    (mapped == access).then_some(mask)
}

/// The masks of `barrier` under the given tables, or `None` when a bit is
/// unmapped.
fn map_barrier(
    stages: &[(SyncStages, Stage)],
    accesses: &[(MemoryAccess, Access)],
    barrier: &GlobalBarrier,
) -> Option<Dependency> {
    Some(Dependency {
        src_stage: map_stages(stages, barrier.before)?,
        src_access: map_access(accesses, barrier.before_access)?,
        dst_stage: map_stages(stages, barrier.after)?,
        dst_access: map_access(accesses, barrier.after_access)?,
    })
}

/// The dependencies one `global_barriers` call records on a recording list of
/// `kind`, `in_pass` when a render pass is open; empty when the call records
/// nothing. The refusals are section 4.5's rows 3-6 (rows 1 and 2 are the
/// registry's), checked over the whole slice before anything is recorded: row
/// 3 on a non-empty slice, row 4 on every element, then rows 5 and 6 on every
/// element in order through `GlobalBarrier::check`. An element whose `before`
/// or `after` is `NONE` passes the same checks and then orders nothing.
pub(crate) fn plan(
    kind: CommandListKind,
    in_pass: bool,
    barriers: &[GlobalBarrier],
) -> GpuResult<Vec<Dependency>> {
    plan_with(&STAGES, &ACCESSES, kind, in_pass, barriers)
}

/// [`plan`] over the given tables, so a test can leave a bit unmapped.
pub(crate) fn plan_with(
    stages: &[(SyncStages, Stage)],
    accesses: &[(MemoryAccess, Access)],
    kind: CommandListKind,
    in_pass: bool,
    barriers: &[GlobalBarrier],
) -> GpuResult<Vec<Dependency>> {
    if in_pass && !barriers.is_empty() {
        return Err(BARRIER_IN_PASS);
    }
    let mapped = barriers
        .iter()
        .map(|barrier| map_barrier(stages, accesses, barrier).ok_or(UNMAPPED_SCOPE))
        .collect::<GpuResult<Vec<_>>>()?;
    for barrier in barriers {
        barrier.check(kind)?;
    }
    Ok(barriers
        .iter()
        .zip(mapped)
        .filter(|(barrier, _)| !barrier.is_noop())
        .map(|(_, dependency)| dependency)
        .collect())
}
