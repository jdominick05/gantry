use ash::vk;
use gantry_host_api::device::is_supported_sample_count;
use gantry_host_api::pipeline::{
    check_depth_bias, check_depth_bounds_format, check_render_target_slots, check_stencil_format,
    check_vertex_bindings, ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx,
    PrimitiveTopology, RenderTargetState, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, GpuResult};

use super::super::roots::RootLayout;
use super::{
    target_output, GraphicsCaps, Module, COMPUTE_MODEL, FRAGMENT_MODEL, MESH_MODEL, VERTEX_MODEL,
};
use crate::context::{
    plan_subgroup_size, SubgroupSizeCapabilities, SubgroupSizeOps, SubgroupSizePlan,
    SubgroupSizeRefusal,
};

impl Module {
    /// RFC 0008 section 6.3 for one stage: the entry point, the push block
    /// against `layout`, the bindings, then subgroup capability and stage support.
    pub(crate) fn check(
        &self,
        model: u32,
        entry_point: &str,
        layout: &RootLayout,
        subgroup_caps: &SubgroupCaps,
    ) -> GpuResult<()> {
        let entry = self
            .entry_points
            .iter()
            .any(|entry| entry.model == model && entry.name == entry_point);
        if !entry {
            return Err(GpuError::InvalidArgument("shader entry point"));
        }
        let expected = layout.members();
        if !matches!(self.push_blocks.as_slice(), [Some(members)] if *members == expected) {
            return Err(GpuError::InvalidArgument(
                "shader root fields do not match the root signature",
            ));
        }
        if !self.bindings_fixed {
            return Err(GpuError::Unsupported(
                "shader declares a descriptor binding",
            ));
        }
        if self.legacy_subgroup_capability {
            return Err(GpuError::Unsupported("subgroup operations"));
        }
        if self.uses_dynamic_subgroup_broadcast && !subgroup_caps.subgroup_broadcast_dynamic_id {
            return Err(GpuError::Unsupported("subgroup operations"));
        }
        if self.uses_subgroup_extended_types && !subgroup_caps.shader_subgroup_extended_types {
            return Err(GpuError::Unsupported("subgroup operations"));
        }
        if !self.subgroup_ops.is_empty() {
            let stage = match model {
                VERTEX_MODEL => vk::ShaderStageFlags::VERTEX,
                FRAGMENT_MODEL => vk::ShaderStageFlags::FRAGMENT,
                COMPUTE_MODEL => vk::ShaderStageFlags::COMPUTE,
                MESH_MODEL => vk::ShaderStageFlags::MESH_EXT,
                _ => vk::ShaderStageFlags::empty(),
            };
            if stage.is_empty()
                || !subgroup_caps.supported_stages.contains(stage)
                || !subgroup_caps
                    .supported_operations
                    .contains(self.subgroup_ops)
            {
                return Err(GpuError::Unsupported("subgroup operations"));
            }
            if self.subgroup_ops.contains(vk::SubgroupFeatureFlags::QUAD)
                && !subgroup_caps.quad_operations_in_all_stages
                && !matches!(
                    stage,
                    vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE
                )
            {
                return Err(GpuError::Unsupported("subgroup operations"));
            }
        }
        if self.uses_demote
            && (model != FRAGMENT_MODEL || !subgroup_caps.shader_demote_to_helper_invocation)
        {
            return Err(GpuError::Unsupported("demote to helper invocation"));
        }
        if self.uses_fragment_barycentric && model != FRAGMENT_MODEL {
            return Err(GpuError::Unsupported("fragment shader barycentric"));
        }
        if self.uses_signed_zero_inf_nan_preserve_f32
            && !subgroup_caps.shader_signed_zero_inf_nan_preserve_float32
        {
            return Err(GpuError::Unsupported(
                "signed zero inf nan preserve float32",
            ));
        }
        if self.uses_denorm_flush_to_zero_f32 && !subgroup_caps.shader_denorm_flush_to_zero_float32
        {
            return Err(GpuError::Unsupported("denorm flush to zero float32"));
        }
        Ok(())
    }

    /// Check `FragmentBarycentricKHR` against the device's extension and
    /// triangle-strip vertex-order rules (issue #373): `BaryCoordKHR` matches
    /// GFX10 hardware `(P0, P1, P2)` order on `TriangleList`, `PointList`,
    /// `LineList`, `LineStrip`, and mesh `OutputTrianglesEXT` under Vulkan's
    /// default first-vertex provoking mode, and on `TriangleStrip` only when
    /// `triStripVertexOrderIndependentOfProvokingVertex` is `false`.
    pub(crate) fn check_fragment_barycentric(
        &self,
        topology: PrimitiveTopology,
        caps: &GraphicsCaps,
    ) -> GpuResult<()> {
        if !self.uses_fragment_barycentric {
            return Ok(());
        }
        if !caps.fragment_shader_barycentric {
            return Err(GpuError::Unsupported("fragment shader barycentric"));
        }
        if matches!(
            topology,
            PrimitiveTopology::TriangleStrip | PrimitiveTopology::RectList
        ) && caps.barycentric_tri_strip_independent
        {
            return Err(GpuError::Unsupported(
                "barycentric triangle strip vertex order",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_image_caps(
        &self,
        cube_array: bool,
        gather_extended: bool,
        min_lod: bool,
        image_int64_atomics: bool,
        storage_image_read_without_format: bool,
    ) -> GpuResult<()> {
        if self.uses_cube_array && !cube_array {
            return Err(GpuError::Unsupported("cube array"));
        }
        if self.uses_gather_extended && !gather_extended {
            return Err(GpuError::Unsupported("image gather extended"));
        }
        if self.uses_min_lod && !min_lod {
            return Err(GpuError::Unsupported("shader min lod"));
        }
        if self.uses_image_int64_atomics && !image_int64_atomics {
            return Err(GpuError::Unsupported("image int64 atomics"));
        }
        if self.uses_storage_image_read_without_format && !storage_image_read_without_format {
            return Err(GpuError::Unsupported("storage image read without format"));
        }
        Ok(())
    }

    /// Validate Vulkan 1.3 position-output capabilities (`ClipDistance`,
    /// `CullDistance`, `ShaderLayer`, `ShaderViewportIndex`, `MultiViewport`),
    /// reject legacy `ShaderViewportIndexLayerEXT` (`5254`), reject all of them
    /// on `Compute`, and enforce `maxClipDistances`, `maxCullDistances`, and
    /// `maxCombinedClipAndCullDistances` (`VUID-RuntimeSpirv-*-00708/00709/00710`).
    pub(crate) fn check_position_output_caps(
        &self,
        model: u32,
        entry_point: &str,
        caps: &GraphicsCaps,
    ) -> GpuResult<()> {
        if self.uses_shader_viewport_index_layer_ext {
            return Err(GpuError::Unsupported("shader viewport index layer ext"));
        }
        let entry = self
            .entry_points
            .iter()
            .find(|entry| entry.model == model && entry.name == entry_point)
            .ok_or(GpuError::InvalidArgument("shader entry point"))?;
        let is_compute = model == COMPUTE_MODEL;
        let clip_lengths: Vec<Option<u32>> = self
            .clip_distances
            .iter()
            .filter(|(var, _)| entry.interface.contains(var))
            .map(|&(_, len)| len)
            .collect();
        let cull_lengths: Vec<Option<u32>> = self
            .cull_distances
            .iter()
            .filter(|(var, _)| entry.interface.contains(var))
            .map(|&(_, len)| len)
            .collect();

        if (self.uses_clip_distance || !clip_lengths.is_empty())
            && (is_compute || !caps.shader_clip_distance)
        {
            return Err(GpuError::Unsupported("shader clip distance"));
        }
        if (self.uses_cull_distance || !cull_lengths.is_empty())
            && (is_compute || !caps.shader_cull_distance)
        {
            return Err(GpuError::Unsupported("shader cull distance"));
        }
        if self.uses_shader_layer && (is_compute || !caps.shader_output_layer) {
            return Err(GpuError::Unsupported("shader output layer"));
        }
        if self.uses_shader_viewport_index
            && (is_compute || !(caps.shader_output_viewport_index && caps.multi_viewport))
        {
            return Err(GpuError::Unsupported("shader output viewport index"));
        }
        if self.uses_multi_viewport && (is_compute || !caps.multi_viewport) {
            return Err(GpuError::Unsupported("multi viewport"));
        }

        let clip_len =
            max_distance_len(&clip_lengths).ok_or(GpuError::Unsupported("clip distance limit"))?;
        if clip_len > caps.max_clip_distances {
            return Err(GpuError::Unsupported("clip distance limit"));
        }
        let cull_len =
            max_distance_len(&cull_lengths).ok_or(GpuError::Unsupported("cull distance limit"))?;
        if cull_len > caps.max_cull_distances {
            return Err(GpuError::Unsupported("cull distance limit"));
        }
        if u64::from(clip_len) + u64::from(cull_len)
            > u64::from(caps.max_combined_clip_and_cull_distances)
        {
            return Err(GpuError::Unsupported(
                "combined clip and cull distance limit",
            ));
        }
        Ok(())
    }

    /// (RFC 0011 section 6.5) The fragment stage's outputs against the
    /// pipeline's render targets. Vulkan writes an attachment from the output
    /// at its location: the output's numeric class must match the format's,
    /// and a component the output does not have is undefined. So a target
    /// whose output has another class (a float output at `R8Uint`, an integer
    /// output at a float format), or fewer components than the format writes
    /// (one for `R8Uint`/`R16Uint`, two for `R32G32Float` and `R16G16Unorm`,
    /// three for `B5G6R5Unorm`, four for `A8Unorm`/`B5G5R5A1Unorm`), is
    /// `Unsupported("render target output")`. A target with no
    /// output at its location keeps today's behaviour, and so does an output
    /// the scan could not classify.
    ///
    /// Only the outputs the fragment entry point `entry_point` lists in its
    /// interface are checked: another entry point of the same module may
    /// write another class at the same location. An entry point the module
    /// does not have is `"shader entry point"`, as [`Module::check`] answers.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn check_outputs(
        &self,
        entry_point: &str,
        targets: &[RenderTargetState],
    ) -> GpuResult<()> {
        let slots: Vec<Option<RenderTargetState>> = targets.iter().copied().map(Some).collect();
        self.check_outputs_slots(entry_point, &slots)
    }

    /// [`check_outputs`] over sparse render-target slots (`None` leaves the slot unused).
    pub(crate) fn check_outputs_slots(
        &self,
        entry_point: &str,
        targets: &[Option<RenderTargetState>],
    ) -> GpuResult<()> {
        let entry = self
            .entry_points
            .iter()
            .find(|entry| entry.model == FRAGMENT_MODEL && entry.name == entry_point)
            .ok_or(GpuError::InvalidArgument("shader entry point"))?;
        for (index, slot) in targets.iter().enumerate() {
            let Some(target) = slot else {
                continue;
            };
            let (class, written) = target_output(target.format);
            for output in self.outputs.iter().filter(|output| {
                output.location == index as u32 && entry.interface.contains(&output.variable)
            }) {
                if output.class != class || written.is_some_and(|need| output.components < need) {
                    return Err(GpuError::Unsupported("render target output"));
                }
            }
        }
        Ok(())
    }
}

fn max_distance_len(lengths: &[Option<u32>]) -> Option<u32> {
    let mut max = 0u32;
    for &len in lengths {
        max = max.max(len?);
    }
    Some(max)
}

/// The SPIR-V words of a stage, after `MockHost`'s checks: VkHost consumes
/// only SPIR-V (RFC 0008 section 6.3).
pub(crate) fn spirv<'a>(shader: &ShaderDesc<'a>) -> GpuResult<&'a [u32]> {
    match shader.code {
        ShaderCode::Spirv(words) => Ok(words),
        ShaderCode::Dxil(_) => Err(GpuError::Unsupported("dxil shader on VkHost")),
    }
}

/// Resolve effective sparse render-target slots from a pipeline description.
pub(crate) fn effective_render_targets(
    base: &[RenderTargetState],
    slots: Option<&[Option<RenderTargetState>]>,
) -> Vec<Option<RenderTargetState>> {
    match slots {
        Some(slots) => slots.to_vec(),
        None => base.iter().copied().map(Some).collect(),
    }
}

/// `MockHost`'s rows for a graphics pipeline, in its order. The signature
/// lookup follows them.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_graphics(desc: &GraphicsPipelineDesc<'_>) -> GpuResult<()> {
    if desc.vertex.stage != ShaderStage::Vertex || desc.fragment.stage != ShaderStage::Fragment {
        return Err(GpuError::InvalidArgument("graphics pipeline stages"));
    }
    if desc.vertex.code.is_empty() || desc.fragment.code.is_empty() {
        return Err(GpuError::InvalidArgument("empty shader"));
    }
    check_pass_shape(desc.sample_count, desc.render_targets, desc.depth_format)?;
    // `MockHost`'s rows for a stencil state and a depth bounds test, which
    // follow the depth format's.
    check_stencil_format(desc.depth_format, &desc.depth)?;
    check_depth_bounds_format(desc.depth_format, &desc.depth)
}

/// [`check_graphics`] for an extended graphics pipeline description.
pub(crate) fn check_graphics_ex(
    desc: &GraphicsPipelineDescEx<'_>,
    caps: &GraphicsCaps,
) -> GpuResult<()> {
    if desc.base.vertex.stage != ShaderStage::Vertex
        || desc.base.fragment.stage != ShaderStage::Fragment
    {
        return Err(GpuError::InvalidArgument("graphics pipeline stages"));
    }
    if desc.base.vertex.code.is_empty() || desc.base.fragment.code.is_empty() {
        return Err(GpuError::InvalidArgument("empty shader"));
    }
    check_render_target_slots(desc.base.render_targets, desc.render_target_slots, true)?;
    let slots = effective_render_targets(desc.base.render_targets, desc.render_target_slots);
    check_pass_shape_slots(desc.base.sample_count, &slots, desc.base.depth_format)?;
    check_stencil_format(desc.base.depth_format, &desc.base.depth)?;
    check_depth_bounds_format(desc.base.depth_format, &desc.base.depth)?;
    check_depth_bias(desc.depth_bias, caps.depth_bias_clamp)?;
    check_vertex_bindings(desc.vertex_bindings, caps.max_vertex_bindings)?;
    if desc.base.topology == PrimitiveTopology::RectList && !caps.geometry_shader {
        return Err(GpuError::Unsupported("rect list"));
    }
    Ok(())
}

/// `MockHost`'s rows for the attachments and samples of a graphics or mesh
/// pipeline, in its order.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn check_pass_shape(
    sample_count: u32,
    render_targets: &[RenderTargetState],
    depth_format: Option<Format>,
) -> GpuResult<()> {
    let slots: Vec<Option<RenderTargetState>> = render_targets.iter().copied().map(Some).collect();
    check_pass_shape_slots(sample_count, &slots, depth_format)
}

/// [`check_pass_shape`] over sparse render-target slots (`None` entries are unbound holes).
pub(crate) fn check_pass_shape_slots(
    sample_count: u32,
    render_targets: &[Option<RenderTargetState>],
    depth_format: Option<Format>,
) -> GpuResult<()> {
    let _ = render_targets;
    if !is_supported_sample_count(sample_count) {
        return Err(GpuError::InvalidArgument("unsupported sample count"));
    }
    if depth_format.is_some_and(|format| !format.is_depth()) {
        return Err(GpuError::InvalidArgument("depth format is not depth"));
    }
    Ok(())
}

/// `MockHost`'s rows for a compute pipeline, in its order.
pub(crate) fn check_compute(desc: &ComputePipelineDesc<'_>) -> GpuResult<()> {
    if desc.shader.stage != ShaderStage::Compute {
        return Err(GpuError::InvalidArgument("compute pipeline stage"));
    }
    if desc.shader.code.is_empty() {
        return Err(GpuError::InvalidArgument("empty shader"));
    }
    if let Some(size) = desc.subgroup_size {
        if size == 0 || !size.is_power_of_two() {
            return Err(GpuError::InvalidArgument("subgroup size"));
        }
    }
    Ok(())
}

/// What the device offers for subgroup operations and subgroup-size control,
/// read once by the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubgroupCaps {
    pub(crate) supported_stages: vk::ShaderStageFlags,
    pub(crate) supported_operations: vk::SubgroupFeatureFlags,
    pub(crate) quad_operations_in_all_stages: bool,
    pub(crate) subgroup_broadcast_dynamic_id: bool,
    pub(crate) shader_subgroup_extended_types: bool,
    pub(crate) shader_demote_to_helper_invocation: bool,
    pub(crate) shader_signed_zero_inf_nan_preserve_float32: bool,
    pub(crate) shader_denorm_flush_to_zero_float32: bool,
    pub(crate) subgroup_size_control: bool,
    pub(crate) compute_full_subgroups: bool,
    /// The device's reported default subgroup width
    /// (`VkPhysicalDeviceSubgroupProperties::subgroupSize`), read through
    /// `Context::features.subgroup_size`.
    pub(crate) subgroup_size: u32,
    pub(crate) min_subgroup_size: u32,
    pub(crate) max_subgroup_size: u32,
    pub(crate) max_compute_workgroup_subgroups: u32,
    pub(crate) required_subgroup_size_stages: vk::ShaderStageFlags,
}

impl SubgroupCaps {
    /// Copy the subgroup capability snapshot from `Context::features`.
    pub(crate) fn from_features(features: &crate::context::Features) -> Self {
        Self {
            supported_stages: features.subgroup_supported_stages,
            supported_operations: features.subgroup_supported_operations,
            quad_operations_in_all_stages: features.quad_operations_in_all_stages,
            subgroup_broadcast_dynamic_id: features.subgroup_broadcast_dynamic_id,
            shader_subgroup_extended_types: features.shader_subgroup_extended_types,
            shader_demote_to_helper_invocation: features.shader_demote_to_helper_invocation,
            shader_signed_zero_inf_nan_preserve_float32: false,
            shader_denorm_flush_to_zero_float32: false,
            subgroup_size_control: features.subgroup_size_control,
            compute_full_subgroups: features.compute_full_subgroups,
            subgroup_size: features.subgroup_size,
            min_subgroup_size: features.min_subgroup_size,
            max_subgroup_size: features.max_subgroup_size,
            max_compute_workgroup_subgroups: features.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: features.required_subgroup_size_stages,
        }
    }

    pub(crate) fn size_capabilities(&self) -> SubgroupSizeCapabilities {
        SubgroupSizeCapabilities {
            subgroup_size_control: self.subgroup_size_control,
            compute_full_subgroups: self.compute_full_subgroups,
            min_subgroup_size: self.min_subgroup_size,
            max_subgroup_size: self.max_subgroup_size,
            max_compute_workgroup_subgroups: self.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: self.required_subgroup_size_stages,
            default_subgroup_size: self.subgroup_size,
            supported_stages: self.supported_stages,
            supported_operations: self.supported_operations,
            subgroup_broadcast_dynamic_id: self.subgroup_broadcast_dynamic_id,
        }
    }
}

/// Validate a graphics-stage subgroup size argument (device-free).
pub(crate) fn check_graphics_subgroup_size_arg(width: Option<u32>) -> GpuResult<()> {
    if let Some(w) = width {
        if w == 0 || !w.is_power_of_two() {
            return Err(GpuError::InvalidArgument("subgroup size"));
        }
    }
    Ok(())
}

/// Validate a graphics-stage (`VERTEX` or `FRAGMENT`) required subgroup size
/// through the shared predicate (RFC 0024) and return the selected plan.
///
/// In explicit mode this enforces:
/// - `VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02760`
/// - `VUID-VkPipelineShaderStageCreateInfo-pNext-02755`
/// - `VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02761`
/// - `VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02762`
///
/// When explicit stage size control is unavailable, `ops` and the reported
/// default subgroup width must still match exactly; the returned plan then
/// omits the required-size structure. Deliberately does NOT check
/// `computeFullSubgroups` or workgroup dimensions: `REQUIRE_FULL_SUBGROUPS_BIT`
/// is forbidden for `VERTEX`/`FRAGMENT`
/// (`VUID-VkPipelineShaderStageCreateInfo-flags-08988`).
pub(crate) fn check_graphics_subgroup_size(
    stage: vk::ShaderStageFlags,
    width: u32,
    ops: SubgroupSizeOps,
    caps: &SubgroupCaps,
) -> GpuResult<SubgroupSizePlan> {
    plan_subgroup_size(
        &caps.size_capabilities(),
        width,
        stage,
        ops,
        false,
        None,
        false,
    )
    .map_err(|refusal| match refusal {
        SubgroupSizeRefusal::InvalidWidth => GpuError::InvalidArgument("subgroup size"),
        _ => GpuError::Unsupported("subgroup size"),
    })
}

/// Validate an explicit `ComputePipelineDesc::subgroup_size` against the
/// device's Vulkan 1.3 subgroup-size control caps, the module's subgroup
/// operations and the module's workgroup size
/// (`VUID-VkPipelineShaderStageCreateInfo-pNext-02756`), through the shared
/// predicate (RFC 0024). Returns the selected plan: explicit chains the
/// required-size structure, default-width fallback omits it.
pub(crate) fn check_compute_subgroup_size(
    width: u32,
    local_size: Option<[u32; 3]>,
    ops: SubgroupSizeOps,
    caps: &SubgroupCaps,
) -> GpuResult<SubgroupSizePlan> {
    plan_subgroup_size(
        &caps.size_capabilities(),
        width,
        vk::ShaderStageFlags::COMPUTE,
        ops,
        false,
        local_size,
        true,
    )
    .map_err(|refusal| match refusal {
        SubgroupSizeRefusal::InvalidWidth => GpuError::InvalidArgument("subgroup size"),
        _ => GpuError::Unsupported("subgroup size"),
    })
}
