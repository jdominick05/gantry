use super::{
    DepthBias, DepthState, PrimitiveTopology, RasterState, RenderTargetState, ShaderDesc,
    VertexBindingDesc, VertexElement,
};
#[cfg(doc)]
use super::{RootSignatureDescEx, ShaderStage, VertexInputRate};
#[cfg(doc)]
use crate::error::GpuError;
use crate::handle::RootSignatureId;
use crate::resource::Format;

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
