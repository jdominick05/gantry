use ash::vk;
use gantry_host_api::descriptor::CompareOp;
use gantry_host_api::device::A8Path;
use gantry_host_api::pipeline::{
    check_depth_bias, check_render_target_slots, check_vertex_bindings, BlendFactor, BlendOp,
    BlendState, ColorWriteMask, ConservativeRaster, CullMode, DepthBias, FillMode, FrontFace,
    GraphicsPipelineDesc, GraphicsPipelineDescEx, PrimitiveTopology, StencilFaceState, StencilOp,
    StencilState, VertexFormat, VertexInputRate,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, GpuResult};

use super::super::a8::A8_BLENDING;
use super::super::textures::{a8_storage_format, vk_format};
use super::effective_render_targets;

/// What the device offers a graphics pipeline, read once by the host.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphicsCaps {
    pub(crate) max_color_attachments: u32,
    pub(crate) max_vertex_attributes: u32,
    pub(crate) max_vertex_bindings: u32,
    pub(crate) max_vertex_offset: u32,
    pub(crate) color_samples: vk::SampleCountFlags,
    pub(crate) depth_samples: vk::SampleCountFlags,
    pub(crate) stencil_samples: vk::SampleCountFlags,
    pub(crate) no_attachments_samples: vk::SampleCountFlags,
    pub(crate) depth_clamp: bool,
    pub(crate) fill_mode_non_solid: bool,
    pub(crate) independent_blend: bool,
    /// The core `depthBounds` feature, enabled: a bounds-test pipeline
    /// needs it.
    pub(crate) depth_bounds: bool,
    /// `VK_EXT_conservative_rasterization`, enabled: a conservative
    /// pipeline needs it.
    pub(crate) conservative_rasterization: bool,
    /// `conservativePointAndLineRasterization`: conservative rasterization
    /// may name point and line primitives, not only triangles.
    pub(crate) conservative_point_and_line_rasterization: bool,
    /// `VK_KHR_fragment_shader_barycentric`, enabled: fragment shaders may
    /// declare `Capability FragmentBarycentricKHR`.
    pub(crate) fragment_shader_barycentric: bool,
    /// `triStripVertexOrderIndependentOfProvokingVertex`: when `true`,
    /// triangle strips do not follow provoking-vertex order in `BaryCoordKHR`.
    pub(crate) barycentric_tri_strip_independent: bool,
    /// `VkPhysicalDeviceFeatures::shaderClipDistance`, enabled.
    pub(crate) shader_clip_distance: bool,
    /// `VkPhysicalDeviceFeatures::shaderCullDistance`, enabled.
    pub(crate) shader_cull_distance: bool,
    /// `VkPhysicalDeviceLimits::maxClipDistances`.
    pub(crate) max_clip_distances: u32,
    /// `VkPhysicalDeviceLimits::maxCullDistances`.
    pub(crate) max_cull_distances: u32,
    /// `VkPhysicalDeviceLimits::maxCombinedClipAndCullDistances`.
    pub(crate) max_combined_clip_and_cull_distances: u32,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputLayer`, enabled.
    pub(crate) shader_output_layer: bool,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputViewportIndex`, enabled.
    pub(crate) shader_output_viewport_index: bool,
    /// `VkPhysicalDeviceFeatures::multiViewport`, enabled.
    pub(crate) multi_viewport: bool,
    /// `VkPhysicalDeviceFeatures::largePoints`, enabled.
    #[allow(dead_code)]
    pub(crate) large_points: bool,
    /// `VkPhysicalDeviceLimits::pointSizeRange`.
    #[allow(dead_code)]
    pub(crate) point_size_range: [f32; 2],
    /// `VkPhysicalDeviceFeatures::depthBiasClamp`, enabled.
    pub(crate) depth_bias_clamp: bool,
    /// `VkPhysicalDeviceFeatures::dualSrcBlend`, enabled.
    pub(crate) dual_src_blend: bool,
    /// `VkPhysicalDeviceLimits::maxFragmentDualSrcAttachments`.
    pub(crate) max_fragment_dual_src_attachments: u32,
    /// `VkPhysicalDeviceFeatures::geometryShader`, enabled: `RectList` pipelines need it.
    pub(crate) geometry_shader: bool,
    /// Constant blend factors are supported when
    /// `VK_KHR_portability_subset` advertises them, or always when the
    /// extension is not present.
    pub(crate) constant_alpha_color_blend_factors: bool,
}

/// One vertex attribute and the binding it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attribute {
    pub(crate) location: u32,
    pub(crate) binding: u32,
    pub(crate) format: vk::Format,
    pub(crate) offset: u32,
}

/// Vulkan colour and alpha blend equations for an enabled attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VulkanBlend {
    pub(crate) src_color: vk::BlendFactor,
    pub(crate) dst_color: vk::BlendFactor,
    pub(crate) color_op: vk::BlendOp,
    pub(crate) src_alpha: vk::BlendFactor,
    pub(crate) dst_alpha: vk::BlendFactor,
    pub(crate) alpha_op: vk::BlendOp,
}

/// One colour attachment's format, blend and write mask.
///
/// `GraphicsState` equality, which is all the pipeline variants and the
/// independent-blend row compare, therefore includes the mask. `VkHost` creates
/// graphics pipelines using its host-owned `VkPipelineCache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Target {
    pub(crate) format: vk::Format,
    pub(crate) blend: Option<VulkanBlend>,
    /// The channels the attachment's `colorWriteMask` writes, in the
    /// attachment's own storage (see [`write_mask`]).
    pub(crate) write_mask: vk::ColorComponentFlags,
}

/// One face of a pipeline's stencil test, in Vulkan's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StencilFace {
    pub(crate) compare: vk::CompareOp,
    pub(crate) fail: vk::StencilOp,
    pub(crate) pass: vk::StencilOp,
    pub(crate) depth_fail: vk::StencilOp,
}

/// A pipeline's stencil test, in Vulkan's terms: both faces and the one
/// `compareMask` and `writeMask` D3D12's description gives them. The
/// reference is dynamic state (`VK_DYNAMIC_STATE_STENCIL_REFERENCE`), so it
/// is not here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stencil {
    pub(crate) front: StencilFace,
    pub(crate) back: StencilFace,
    pub(crate) compare_mask: u32,
    pub(crate) write_mask: u32,
}

impl Stencil {
    /// The `VkStencilOpState` of `face`, whose reference is set per draw.
    pub(crate) fn op_state(&self, face: StencilFace) -> vk::StencilOpState {
        vk::StencilOpState {
            fail_op: face.fail,
            pass_op: face.pass,
            depth_fail_op: face.depth_fail,
            compare_op: face.compare,
            compare_mask: self.compare_mask,
            write_mask: self.write_mask,
            reference: 0,
        }
    }
}

/// The fixed-function state of a graphics pipeline, in Vulkan's terms.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphicsState {
    pub(crate) attributes: Vec<Attribute>,
    /// The vertex-buffer slots the attributes read, each once, ascending.
    pub(crate) bindings: Vec<u32>,
    /// Per-binding step rates parallel to `bindings`.
    pub(crate) binding_rates: Vec<vk::VertexInputRate>,
    pub(crate) topology: vk::PrimitiveTopology,
    pub(crate) targets: Vec<Target>,
    pub(crate) depth_format: vk::Format,
    pub(crate) stencil_format: vk::Format,
    pub(crate) depth_test: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_compare: vk::CompareOp,
    /// The stencil test, or `None` for `stencilTestEnable = false`.
    pub(crate) stencil: Option<Stencil>,
    /// The depth bounds test (`depthBoundsTestEnable`); its range is
    /// dynamic state (`VK_DYNAMIC_STATE_DEPTH_BOUNDS`), so it is not here.
    pub(crate) depth_bounds_test: bool,
    pub(crate) polygon_mode: vk::PolygonMode,
    pub(crate) cull_mode: vk::CullModeFlags,
    pub(crate) front_face: vk::FrontFace,
    pub(crate) depth_clamp: bool,
    /// Conservative rasterization in overestimate mode
    /// (`VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT` with no extra
    /// size), or `false` for the exact rules.
    pub(crate) conservative_overestimate: bool,
    pub(crate) depth_bias: DepthBias,
    pub(crate) uses_blend_constants: bool,
    pub(crate) samples: vk::SampleCountFlags,
}

pub(crate) fn vertex_format(format: VertexFormat) -> GpuResult<vk::Format> {
    Ok(match format {
        VertexFormat::Unorm8x2 => vk::Format::R8G8_UNORM,
        VertexFormat::Snorm8x2 => vk::Format::R8G8_SNORM,
        VertexFormat::Uint8x2 => vk::Format::R8G8_UINT,
        VertexFormat::Sint8x2 => vk::Format::R8G8_SINT,
        VertexFormat::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
        VertexFormat::Snorm8x4 => vk::Format::R8G8B8A8_SNORM,
        VertexFormat::Uint8x4 => vk::Format::R8G8B8A8_UINT,
        VertexFormat::Sint8x4 => vk::Format::R8G8B8A8_SINT,
        VertexFormat::Float16 => vk::Format::R16_SFLOAT,
        VertexFormat::Unorm16 => vk::Format::R16_UNORM,
        VertexFormat::Snorm16 => vk::Format::R16_SNORM,
        VertexFormat::Uint16 => vk::Format::R16_UINT,
        VertexFormat::Sint16 => vk::Format::R16_SINT,
        VertexFormat::Float16x2 => vk::Format::R16G16_SFLOAT,
        VertexFormat::Unorm16x2 => vk::Format::R16G16_UNORM,
        VertexFormat::Snorm16x2 => vk::Format::R16G16_SNORM,
        VertexFormat::Uint16x2 => vk::Format::R16G16_UINT,
        VertexFormat::Sint16x2 => vk::Format::R16G16_SINT,
        VertexFormat::Float16x4 => vk::Format::R16G16B16A16_SFLOAT,
        VertexFormat::Unorm16x4 => vk::Format::R16G16B16A16_UNORM,
        VertexFormat::Snorm16x4 => vk::Format::R16G16B16A16_SNORM,
        VertexFormat::Uint16x4 => vk::Format::R16G16B16A16_UINT,
        VertexFormat::Sint16x4 => vk::Format::R16G16B16A16_SINT,
        VertexFormat::Float32 => vk::Format::R32_SFLOAT,
        VertexFormat::Float32x2 => vk::Format::R32G32_SFLOAT,
        VertexFormat::Float32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::Float32x4 => vk::Format::R32G32B32A32_SFLOAT,
        VertexFormat::Uint32 => vk::Format::R32_UINT,
        VertexFormat::Uint32x2 => vk::Format::R32G32_UINT,
        VertexFormat::Uint32x3 => vk::Format::R32G32B32_UINT,
        VertexFormat::Uint32x4 => vk::Format::R32G32B32A32_UINT,
        VertexFormat::Sint32 => vk::Format::R32_SINT,
        VertexFormat::Sint32x2 => vk::Format::R32G32_SINT,
        VertexFormat::Sint32x3 => vk::Format::R32G32B32_SINT,
        VertexFormat::Sint32x4 => vk::Format::R32G32B32A32_SINT,
        VertexFormat::Unorm10_10_10_2 => vk::Format::A2B10G10R10_UNORM_PACK32,
        _ => return Err(GpuError::Unsupported("vertex format")),
    })
}

fn blend_factor(factor: BlendFactor) -> GpuResult<vk::BlendFactor> {
    Ok(match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlphaSaturate => vk::BlendFactor::SRC_ALPHA_SATURATE,
        BlendFactor::ConstantColor => vk::BlendFactor::CONSTANT_COLOR,
        BlendFactor::OneMinusConstantColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        BlendFactor::ConstantAlpha => vk::BlendFactor::CONSTANT_ALPHA,
        BlendFactor::OneMinusConstantAlpha => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        BlendFactor::Src1Color => vk::BlendFactor::SRC1_COLOR,
        BlendFactor::OneMinusSrc1Color => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        BlendFactor::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
        BlendFactor::OneMinusSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        _ => return Err(GpuError::Unsupported("blend state")),
    })
}

fn blend_op(op: BlendOp) -> GpuResult<vk::BlendOp> {
    Ok(match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
        _ => return Err(GpuError::Unsupported("blend state")),
    })
}

fn blend(
    state: BlendState,
    caps: &GraphicsCaps,
    slot_index: usize,
    active_target_count: usize,
) -> GpuResult<Option<VulkanBlend>> {
    if !state.enabled {
        return Ok(None);
    }
    // VUID-VkPipelineColorBlendAttachmentState-constantAlphaColorBlendFactors-04454/04455:
    // only `srcColorBlendFactor`/`dstColorBlendFactor` being `CONSTANT_ALPHA`
    // or `ONE_MINUS_CONSTANT_ALPHA` is restricted by the portability subset
    // feature. `CONSTANT_COLOR`/`ONE_MINUS_CONSTANT_COLOR` and the alpha-slot
    // factors are allowed even when the feature is false.
    let color_factor_uses_constant_alpha = |factor: BlendFactor| {
        matches!(
            factor,
            BlendFactor::ConstantAlpha | BlendFactor::OneMinusConstantAlpha
        )
    };
    if (color_factor_uses_constant_alpha(state.src) || color_factor_uses_constant_alpha(state.dst))
        && !caps.constant_alpha_color_blend_factors
    {
        return Err(GpuError::Unsupported("constant alpha color blend factors"));
    }
    let factors = [state.src, state.dst, state.src_alpha, state.dst_alpha];
    if factors.iter().any(|factor| factor.is_dual_source())
        && (!caps.dual_src_blend
            || caps.max_fragment_dual_src_attachments == 0
            || slot_index >= caps.max_fragment_dual_src_attachments as usize
            || active_target_count > caps.max_fragment_dual_src_attachments as usize)
    {
        return Err(GpuError::Unsupported("dual source blend"));
    }
    Ok(Some(VulkanBlend {
        src_color: blend_factor(state.src)?,
        dst_color: blend_factor(state.dst)?,
        color_op: blend_op(state.op)?,
        src_alpha: blend_factor(state.src_alpha)?,
        dst_alpha: blend_factor(state.dst_alpha)?,
        alpha_op: blend_op(state.alpha_op)?,
    }))
}

fn blend_uses_constants(state: BlendState) -> bool {
    state.enabled
        && [state.src, state.dst, state.src_alpha, state.dst_alpha]
            .iter()
            .any(|factor| factor.uses_constant())
}

/// The Vulkan `colorWriteMask` of a neutral [`ColorWriteMask`] on an
/// attachment of `format`: red, green, blue and alpha map to their own
/// component bits, a zero mask to the empty set (the attachment is written by
/// nothing, which Vulkan allows).
///
/// An `A8Unorm` attachment, native `A8_UNORM` or the `R8_UNORM` fallback,
/// stores its alpha alone (RFC 0011 section 7), so on either path the mask is
/// the alpha bit alone, spelled the way an unmasked attachment always was: all
/// four components when the mask has alpha (the other three name no channel
/// the format has, and a target next to an RGBA one must not differ from it
/// without `independentBlend`), none otherwise. Both paths therefore build the
/// same state, so whether `independentBlend` is needed does not depend on
/// which path the host chose.
fn write_mask(mask: ColorWriteMask, format: Format) -> vk::ColorComponentFlags {
    let has = |channel| mask.contains(channel);
    if format == Format::A8Unorm {
        return if has(ColorWriteMask::ALPHA) {
            vk::ColorComponentFlags::RGBA
        } else {
            vk::ColorComponentFlags::empty()
        };
    }
    let mut flags = vk::ColorComponentFlags::empty();
    for (channel, component) in [
        (ColorWriteMask::RED, vk::ColorComponentFlags::R),
        (ColorWriteMask::GREEN, vk::ColorComponentFlags::G),
        (ColorWriteMask::BLUE, vk::ColorComponentFlags::B),
        (ColorWriteMask::ALPHA, vk::ColorComponentFlags::A),
    ] {
        if has(channel) {
            flags |= component;
        }
    }
    flags
}

pub(crate) fn compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

pub(crate) fn stencil_op(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

/// A pipeline's stencil test in Vulkan's terms, or `None` for none.
pub(crate) fn stencil_state(state: Option<StencilState>) -> Option<Stencil> {
    let face = |face: StencilFaceState| StencilFace {
        compare: compare_op(face.compare),
        fail: stencil_op(face.fail),
        pass: stencil_op(face.pass),
        depth_fail: stencil_op(face.depth_fail),
    };
    state.map(|state| Stencil {
        front: face(state.front),
        back: face(state.back),
        compare_mask: u32::from(state.read_mask),
        write_mask: u32::from(state.write_mask),
    })
}

/// The fixed-function state of `desc`, after [`check_graphics`], or the
/// first thing the device cannot take, by name. `features` answers a
/// format's optimal-tiling features.
///
/// The host builds each pipeline variant through [`graphics_state_with`]; this
/// is the no-path form (every `A8Unorm` target native) the format and blend
/// tests drive.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn graphics_state(
    desc: &GraphicsPipelineDesc<'_>,
    caps: &GraphicsCaps,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> GpuResult<GraphicsState> {
    graphics_state_with(desc, caps, features, None)
}

/// [`graphics_state`] for one pipeline variant (RFC 0011 section 6.5):
/// `paths` gives the path of each colour target, and an `A8Unorm` target on
/// the fallback path is an `R8_UNORM` attachment that never blends
/// (`"a8 blending"`). Without `paths` every `A8Unorm` target is native.
pub(crate) fn graphics_state_with(
    desc: &GraphicsPipelineDesc<'_>,
    caps: &GraphicsCaps,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
    paths: Option<&[Option<A8Path>]>,
) -> GpuResult<GraphicsState> {
    let ex = GraphicsPipelineDescEx::new(*desc);
    graphics_state_with_ex(&ex, caps, features, paths)
}

/// [`graphics_state_with`] for an extended graphics pipeline description
/// carrying depth bias, per-binding vertex step rates, and sparse colour slots.
pub(crate) fn graphics_state_with_ex(
    desc: &GraphicsPipelineDescEx<'_>,
    caps: &GraphicsCaps,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags,
    paths: Option<&[Option<A8Path>]>,
) -> GpuResult<GraphicsState> {
    check_depth_bias(desc.depth_bias, caps.depth_bias_clamp)?;
    check_vertex_bindings(desc.vertex_bindings, caps.max_vertex_bindings)?;
    check_render_target_slots(desc.base.render_targets, desc.render_target_slots, true)?;
    let base = &desc.base;
    // Vertex input: one binding per slot read, its stride dynamic (Vulkan
    // 1.3 core), so the draw slice's vertex-buffer views supply it.
    let mut attributes = Vec::with_capacity(base.vertices.len());
    for (index, element) in base.vertices.iter().enumerate() {
        if base.vertices[..index]
            .iter()
            .any(|earlier| earlier.location == element.location)
        {
            return Err(GpuError::InvalidArgument("duplicate vertex location"));
        }
        if element.location >= caps.max_vertex_attributes
            || element.buffer_slot >= caps.max_vertex_bindings
            || element.offset > caps.max_vertex_offset
        {
            return Err(GpuError::Unsupported("vertex element limits"));
        }
        attributes.push(Attribute {
            location: element.location,
            binding: element.buffer_slot,
            format: vertex_format(element.format)?,
            offset: element.offset,
        });
    }
    let mut bindings: Vec<u32> = attributes
        .iter()
        .map(|attribute| attribute.binding)
        .collect();
    bindings.sort_unstable();
    bindings.dedup();
    let binding_rates: Vec<vk::VertexInputRate> = bindings
        .iter()
        .map(|&slot| {
            let rate = desc
                .vertex_bindings
                .iter()
                .find(|entry| entry.slot == slot)
                .map_or(VertexInputRate::Vertex, |entry| entry.input_rate);
            match rate {
                VertexInputRate::Instance => vk::VertexInputRate::INSTANCE,
                VertexInputRate::Vertex | _ => vk::VertexInputRate::VERTEX,
            }
        })
        .collect();
    let topology = match base.topology {
        PrimitiveTopology::PointList => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TriangleList | PrimitiveTopology::RectList => {
            vk::PrimitiveTopology::TRIANGLE_LIST
        }
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
    };

    // Attachments.
    let slots = effective_render_targets(base.render_targets, desc.render_target_slots);
    if slots.len() > caps.max_color_attachments as usize {
        return Err(GpuError::Unsupported("render target count"));
    }
    let active_target_count = slots.iter().filter(|slot| slot.is_some()).count();
    let samples = vk::SampleCountFlags::from_raw(base.sample_count);
    let mut targets = Vec::with_capacity(slots.len());
    let mut uses_blend_constants = false;
    for (index, slot) in slots.iter().enumerate() {
        let Some(target) = slot else {
            targets.push(Target {
                format: vk::Format::UNDEFINED,
                blend: None,
                write_mask: vk::ColorComponentFlags::empty(),
            });
            continue;
        };
        let path = paths
            .and_then(|paths| paths.get(index))
            .copied()
            .flatten()
            .filter(|_| target.format == Format::A8Unorm);
        let format = match path {
            Some(path) => Some(a8_storage_format(path)?),
            None => vk_format(target.format),
        }
        .filter(|_| !target.format.is_depth())
        .ok_or(GpuError::Unsupported("render target format"))?;
        let offered = features(format);
        if !offered.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            return Err(GpuError::Unsupported("render target format"));
        }
        let blend = blend(target.blend, caps, index, active_target_count)?;
        uses_blend_constants |= blend_uses_constants(target.blend);
        // The fallback's `R8_UNORM` attachment would blend its red channel
        // with the colour factors, which is not D3D12's alpha blend.
        if path == Some(A8Path::Fallback) && blend.is_some() {
            return Err(A8_BLENDING);
        }
        // D3D12 never blends an integer target, whatever the device reports
        // (RFC 0011 section 3.1).
        if blend.is_some()
            && (target.format.is_integer()
                || !offered.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND))
        {
            return Err(GpuError::Unsupported("render target blend"));
        }
        if !caps.color_samples.contains(samples) {
            return Err(GpuError::Unsupported("sample count"));
        }
        targets.push(Target {
            format,
            blend,
            write_mask: write_mask(target.write_mask, target.format),
        });
    }
    // Without `independentBlend` Vulkan requires every attachment's blend
    // state to be identical, `colorWriteMask` included
    // (`VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605`), so
    // targets that differ only in their mask are the same refusal.
    let independent = targets
        .windows(2)
        .any(|pair| pair[0].blend != pair[1].blend || pair[0].write_mask != pair[1].write_mask);
    if independent && !caps.independent_blend {
        return Err(GpuError::Unsupported("independent blend"));
    }
    let (depth_format, stencil_format) = match base.depth_format {
        Some(format) => {
            let depth = vk_format(format).ok_or(GpuError::Unsupported("depth format"))?;
            if !features(depth).contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                return Err(GpuError::Unsupported("depth format"));
            }
            let stencil = format.has_stencil();
            if !caps.depth_samples.contains(samples)
                || (stencil && !caps.stencil_samples.contains(samples))
            {
                return Err(GpuError::Unsupported("sample count"));
            }
            let stencil = if stencil {
                depth
            } else {
                vk::Format::UNDEFINED
            };
            (depth, stencil)
        }
        None => (vk::Format::UNDEFINED, vk::Format::UNDEFINED),
    };
    if active_target_count == 0
        && base.depth_format.is_none()
        && !caps.no_attachments_samples.contains(samples)
    {
        return Err(GpuError::Unsupported("sample count"));
    }

    // Rasteriser. D3D12 clamps depth when it does not clip it.
    let polygon_mode = match base.raster.fill {
        FillMode::Solid => vk::PolygonMode::FILL,
        FillMode::Wireframe if caps.fill_mode_non_solid => vk::PolygonMode::LINE,
        FillMode::Wireframe => return Err(GpuError::Unsupported("wireframe fill")),
    };
    let depth_clamp = !base.raster.depth_clip;
    if depth_clamp && !caps.depth_clamp {
        return Err(GpuError::Unsupported("depth clamp"));
    }
    // The depth bounds test needs the core `depthBounds` feature. The
    // attachment row (`check_depth_bounds_format`) has already refused a
    // bounds test with no depth format; this is the device's own refusal.
    if base.depth.depth_bounds_test && !caps.depth_bounds {
        return Err(GpuError::Unsupported("depth bounds"));
    }
    // Conservative rasterization in overestimate mode needs the extension,
    // and for point and line primitives the property that allows them
    // (triangles always may). Any other mode is refused by name rather
    // than approximated.
    let conservative_overestimate = match base.raster.conservative_raster {
        ConservativeRaster::Off => false,
        ConservativeRaster::Overestimate => {
            let triangles = matches!(
                base.topology,
                PrimitiveTopology::TriangleList
                    | PrimitiveTopology::TriangleStrip
                    | PrimitiveTopology::RectList
            );
            if !caps.conservative_rasterization
                || (!triangles && !caps.conservative_point_and_line_rasterization)
            {
                return Err(GpuError::Unsupported("conservative rasterization"));
            }
            true
        }
        _ => return Err(GpuError::Unsupported("conservative rasterization mode")),
    };
    Ok(GraphicsState {
        attributes,
        bindings,
        binding_rates,
        topology,
        targets,
        depth_format,
        stencil_format,
        depth_test: base.depth.test,
        depth_write: base.depth.write,
        depth_compare: compare_op(base.depth.compare),
        stencil: stencil_state(base.depth.stencil),
        depth_bounds_test: base.depth.depth_bounds_test,
        polygon_mode,
        cull_mode: match base.raster.cull {
            CullMode::None => vk::CullModeFlags::NONE,
            CullMode::Front => vk::CullModeFlags::FRONT,
            CullMode::Back => vk::CullModeFlags::BACK,
        },
        front_face: match base.raster.front_face {
            FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
            FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        },
        depth_clamp,
        conservative_overestimate,
        depth_bias: desc.depth_bias,
        uses_blend_constants,
        samples,
    })
}
