//! RFC 0014 H2 (section 7.3): what `VkHost` checks in a mesh pipeline
//! description before it creates a Vulkan object, with no Vulkan call in it.
//!
//! [`check_mesh_pipeline`] runs rows 1 to 8 of section 7.3's table, in its
//! order, each row a stable refusal name. Row 9 (the fragment stage's own
//! checks, which need the root signature's layout) and the pipeline itself are
//! H3's.
//!
//! Where the table is silent, H2 decided (the RFC's section 12.3 records it):
//!
//! - Row 4's "not SPIR-V, or does not scan as `MeshEXT`" covers DXIL, a module
//!   the scan cannot read and an entry point of another execution model, all
//!   `Unsupported("mesh shader module")`. An entry point the module does not
//!   have at all is `InvalidArgument("shader entry point")`, the name the other
//!   stages use for it.
//! - Row 5 also refuses a `LocalSize` the scan cannot resolve to constants and
//!   a zero component, because the host cannot prove either within the limits.
//! - Row 8's "multiple of `s`" is the X dimension
//!   (`VUID-VkPipelineShaderStageCreateInfo-pNext-02757`), which is the group
//!   size for the one-dimensional groups every mesh program in the evidence
//!   has.

use gantry_host_api::pipeline::{
    GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc, MeshPipelineDescEx,
    PrimitiveTopology, ShaderCode, ShaderStage,
};
use gantry_host_api::{GpuError, GpuResult};

use ash::vk;

use super::metrics::{MetricStage, ModuleScanCache, PipelineMetrics};
use super::shaders::{MeshShape, Module, SubgroupCaps};
use crate::context::{plan_subgroup_size, MeshLimits, SubgroupSizePlan};

const MODULE: GpuError = GpuError::Unsupported("mesh shader module");

/// Round `value` up to a multiple of `granularity` (`align` in Vulkan's *Mesh
/// Shader Output*); a granularity of 0, which a conformant device never
/// reports, counts as 1.
fn align(value: u64, granularity: u32) -> u64 {
    let granularity = u64::from(granularity.max(1));
    value.div_ceil(granularity) * granularity
}

/// Vulkan's *Mesh Shader Output* storage formula for `shape` (RFC 0014
/// section 5.8), in bytes, for a single view:
///
/// `n_v * 4 * align(m_v, g_v) + n_p * 4 * align(m_p, g_p)`
pub(crate) fn output_memory_bytes(shape: &MeshShape, limits: &MeshLimits) -> u64 {
    let per_vertex = u64::from(shape.per_vertex_scalars)
        * 4
        * align(
            u64::from(shape.output_vertices),
            limits.output_per_vertex_granularity,
        );
    let per_primitive = u64::from(shape.per_primitive_scalars)
        * 4
        * align(
            u64::from(shape.output_primitives),
            limits.output_per_primitive_granularity,
        );
    per_vertex + per_primitive
}

/// Section 7.3 rows 1 to 8 for `desc` on a device that reports `limits` and
/// `subgroup`, in order. On success the mesh module's [`MeshShape`] (what the
/// later rows read) is returned.
pub(crate) fn check_mesh_pipeline(
    desc: &MeshPipelineDescEx<'_>,
    limits: &MeshLimits,
    subgroup: &SubgroupCaps,
) -> GpuResult<MeshShape> {
    check_mesh_stage(desc, limits, subgroup).map(|(_, shape, _)| shape)
}

/// `desc` in the terms the graphics pipeline code reads (RFC 0014 section
/// 7.3): the same render targets, depth, raster state and samples, the mesh
/// stage where the vertex stage is, no vertex attributes and a triangle list
/// (the mesh module's `OutputTrianglesEXT`; no input assembly exists).
pub(crate) fn as_graphics<'a>(desc: &MeshPipelineDesc<'a>) -> GraphicsPipelineDesc<'a> {
    GraphicsPipelineDesc {
        root_signature: desc.root_signature,
        vertex: desc.mesh,
        fragment: desc.fragment,
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: desc.render_targets,
        depth_format: desc.depth_format,
        depth: desc.depth,
        raster: desc.raster,
        sample_count: desc.sample_count,
    }
}

/// [`as_graphics`] preserving `depth_bias` and `render_target_slots` from [`MeshPipelineDescEx`].
pub(crate) fn as_graphics_ex<'a>(desc: &MeshPipelineDescEx<'a>) -> GraphicsPipelineDescEx<'a> {
    GraphicsPipelineDescEx {
        base: as_graphics(&desc.base),
        vertex_subgroup_size: None,
        fragment_subgroup_size: desc.fragment_subgroup_size,
        depth_bias: desc.depth_bias,
        vertex_bindings: &[],
        render_target_slots: desc.render_target_slots,
    }
}

/// [`check_mesh_pipeline`] that also returns the scanned mesh module, which
/// the rest of the pipeline's checks read, and the selected subgroup-size plan
/// (`None` when the description requests no width).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_mesh_stage(
    desc: &MeshPipelineDescEx<'_>,
    limits: &MeshLimits,
    subgroup: &SubgroupCaps,
) -> GpuResult<(Module, MeshShape, Option<SubgroupSizePlan>)> {
    check_mesh_stage_with_cache(desc, limits, subgroup, None, None)
        .map(|(module, shape, plan)| ((*module).clone(), shape, plan))
}

pub(crate) fn check_mesh_stage_with_cache(
    desc: &MeshPipelineDescEx<'_>,
    limits: &MeshLimits,
    subgroup: &SubgroupCaps,
    cache: Option<&ModuleScanCache>,
    metrics: Option<&PipelineMetrics>,
) -> GpuResult<(std::sync::Arc<Module>, MeshShape, Option<SubgroupSizePlan>)> {
    // Row 1: the device can run mesh pipelines at all. This is the condition
    // `Features::mesh_shaders` takes in H3.
    if !limits.meets_floor() {
        return Err(GpuError::Unsupported("mesh shaders"));
    }
    let base = &desc.base;
    // Row 2: task (amplification) shaders are deferred (D12).
    if base.task.is_some() {
        return Err(GpuError::Unsupported("task shaders"));
    }
    // Row 3.
    if base.mesh.stage != ShaderStage::Mesh || base.fragment.stage != ShaderStage::Fragment {
        return Err(GpuError::InvalidArgument("mesh pipeline stages"));
    }
    // Row 4.
    let ShaderCode::Spirv(words) = base.mesh.code else {
        return Err(MODULE);
    };
    let module = match (cache, metrics) {
        (Some(cache), Some(metrics)) => cache
            .scan_with_metrics(MetricStage::Mesh, words, metrics)
            .map_err(|_| MODULE)?,
        (Some(cache), None) => cache.scan(words).map(|(m, _)| m).map_err(|_| MODULE)?,
        (None, Some(metrics)) => {
            let scan_t0 = metrics.start_timer();
            let scanned = Module::scan(words).map_err(|_| MODULE)?;
            metrics.record_module_scan(
                MetricStage::Mesh,
                false,
                u64::try_from(scan_t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
            std::sync::Arc::new(scanned)
        }
        (None, None) => std::sync::Arc::new(Module::scan(words).map_err(|_| MODULE)?),
    };
    let shape = module.mesh_shape(base.mesh.entry_point)?;
    // Row 5: Vulkan's `maxMeshWorkGroupInvocations` and `maxMeshWorkGroupSize`
    // limits (`VUID-RuntimeSpirv-x-07299` and its siblings), made earlier and
    // by name.
    let local = shape
        .local_size
        .filter(|size| size.iter().all(|&component| component > 0))
        .ok_or(GpuError::Unsupported("mesh workgroup size"))?;
    let invocations: u128 = local
        .iter()
        .map(|&component| u128::from(component))
        .product();
    if invocations > u128::from(limits.max_work_group_invocations)
        || local
            .iter()
            .zip(limits.max_work_group_size)
            .any(|(&component, limit)| component > limit)
    {
        return Err(GpuError::Unsupported("mesh workgroup size"));
    }
    // Row 6.
    if shape.output_vertices > limits.max_output_vertices
        || shape.output_primitives > limits.max_output_primitives
    {
        return Err(GpuError::Unsupported("mesh output counts"));
    }
    // Row 7: for the shapes the scan recognises.
    let out_bytes = output_memory_bytes(&shape, limits);
    if out_bytes > u64::from(limits.max_output_memory_size) {
        return Err(GpuError::Unsupported("mesh output memory"));
    }
    // Row 7b (RFC 0014 section 5.9, S8d): the `Workgroup` storage the module
    // declares, the join form's word included. A pipeline has no task stage, so
    // its payload is empty and the payload-and-shared bound applies to the
    // shared memory alone. A `Workgroup` variable whose type the scan cannot
    // size is refused here too, never silently left out of the bound.
    if shape.shared_unsized
        || shape.shared_bytes > u64::from(limits.max_shared_memory_size)
        || shape.shared_bytes > u64::from(limits.max_payload_and_shared_memory_size)
    {
        return Err(GpuError::Unsupported("mesh shared memory"));
    }
    // Row 8: RFC 0006 section 4.6's check with the mesh stage as the stage,
    // through RFC 0024's shared predicate.
    let subgroup_plan = match desc.subgroup_size {
        Some(width) => Some(check_subgroup_size(width, local, &module, subgroup)?),
        None => None,
    };
    Ok((module, shape, subgroup_plan))
}

/// Row 8: a pinned `width` must be a power of two and the mesh stage must run
/// full subgroups (`VUID-VkPipelineShaderStageCreateInfo-flags-02785`,
/// `-flags-08988`). In explicit mode (`subgroupSizeControl`, mesh in
/// `requiredSubgroupSizeStages`) the X size must be a multiple of `width`
/// (`-pNext-02757`) and the whole group at most
/// `width * maxComputeWorkgroupSubgroups` (`-pNext-02756`), chaining the
/// required-size structure. In default-width fallback the width must equal the
/// device's reported default subgroup width, the mesh stage and module ops
/// must be supported, and X must be a multiple of that width
/// (`-flags-02759`); the required-size structure is omitted while
/// `REQUIRE_FULL_SUBGROUPS` stays set. A module that cannot get its width is
/// refused, never split (RFC 0006 section 4.7, RFC 0024).
fn check_subgroup_size(
    width: u32,
    local: [u32; 3],
    module: &Module,
    caps: &SubgroupCaps,
) -> GpuResult<SubgroupSizePlan> {
    plan_subgroup_size(
        &caps.size_capabilities(),
        width,
        vk::ShaderStageFlags::MESH_EXT,
        module.subgroup_size_ops(),
        true,
        Some(local),
        true,
    )
    .map_err(|_| GpuError::Unsupported("mesh subgroup size"))
}
