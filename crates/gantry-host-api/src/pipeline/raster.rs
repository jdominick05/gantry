#[cfg(doc)]
use super::{GraphicsPipelineDesc, MeshPipelineDesc};
use crate::descriptor::CompareOp;
use crate::error::{GpuError, GpuResult};
use crate::resource::Format;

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
