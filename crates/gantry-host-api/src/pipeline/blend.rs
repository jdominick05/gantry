use crate::error::{GpuError, GpuResult};
use crate::resource::Format;

/// A blend factor.
///
/// A factor applies to the colour channels as named. When used in an alpha
/// factor slot (`src_alpha` or `dst_alpha` on [`BlendState`]), the alpha
/// channel uses the factor's alpha form (RFC 0011 section 4.4): `SrcColor` and
/// `SrcAlpha` read the source alpha, `DstColor` reads the destination alpha,
/// and each `OneMinus*` is one minus that. This is Vulkan's alpha-factor rule,
/// and D3D12's once a `*_COLOR` factor is written as its `*_ALPHA` form, as
/// `SrcBlendAlpha` and `DestBlendAlpha` require. On an
/// [`A8Unorm`](crate::resource::Format::A8Unorm) target the alpha channel is
/// the only channel, so only the alpha forms act there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlendFactor {
    /// `0`.
    Zero,
    /// `1`.
    One,
    /// The source colour.
    SrcColor,
    /// One minus the source colour.
    OneMinusSrcColor,
    /// The source alpha.
    SrcAlpha,
    /// One minus the source alpha.
    OneMinusSrcAlpha,
    /// The destination colour.
    DstColor,
    /// One minus the destination colour.
    OneMinusDstColor,
    /// The destination alpha.
    DstAlpha,
    /// One minus the destination alpha.
    OneMinusDstAlpha,
    /// `min(src.a, 1 - dst.a)` for RGB, `1` for alpha.
    SrcAlphaSaturate,
    /// The constant blend factor colour set by `set_blend_factor`.
    ConstantColor,
    /// One minus the constant blend factor colour.
    OneMinusConstantColor,
    /// The constant blend factor alpha set by `set_blend_factor`.
    ConstantAlpha,
    /// One minus the constant blend factor alpha.
    OneMinusConstantAlpha,
    /// The secondary fragment output colour (`Location 0, Index 1`).
    Src1Color,
    /// One minus the secondary fragment output colour.
    OneMinusSrc1Color,
    /// The secondary fragment output alpha (`Location 0, Index 1`).
    Src1Alpha,
    /// One minus the secondary fragment output alpha.
    OneMinusSrc1Alpha,
}

impl BlendFactor {
    /// Whether this factor reads the dynamic blend constant factor set by
    /// [`HostGpu::set_blend_factor`](crate::HostGpu::set_blend_factor).
    pub const fn uses_constant(self) -> bool {
        matches!(
            self,
            Self::ConstantColor
                | Self::OneMinusConstantColor
                | Self::ConstantAlpha
                | Self::OneMinusConstantAlpha
        )
    }

    /// Whether this factor reads the secondary fragment output (`Index 1`)
    /// requiring [`Features::dual_source_blend`](crate::device::Features::dual_source_blend).
    pub const fn is_dual_source(self) -> bool {
        matches!(
            self,
            Self::Src1Color | Self::OneMinusSrc1Color | Self::Src1Alpha | Self::OneMinusSrc1Alpha
        )
    }
}

/// A blend operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlendOp {
    /// `src + dst`.
    Add,
    /// `src - dst`.
    Subtract,
    /// `dst - src`.
    ReverseSubtract,
    /// The smaller of the two.
    Min,
    /// The larger of the two.
    Max,
}

/// Colour and alpha blending for one render target.
///
/// `(src, dst, op)` blend the RGB colour channels and `(src_alpha, dst_alpha,
/// alpha_op)` blend the alpha channel, using each factor's alpha form (see
/// [`BlendFactor`]). An integer target
/// ([`Format::is_integer`](crate::resource::Format::is_integer)) never blends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendState {
    /// Whether blending is applied; disabled means the source replaces the
    /// destination.
    pub enabled: bool,
    /// Source factor for the colour channels.
    pub src: BlendFactor,
    /// Destination factor for the colour channels.
    pub dst: BlendFactor,
    /// How the colour terms are combined.
    pub op: BlendOp,
    /// Source factor for the alpha channel.
    pub src_alpha: BlendFactor,
    /// Destination factor for the alpha channel.
    pub dst_alpha: BlendFactor,
    /// How the alpha terms are combined.
    pub alpha_op: BlendOp,
}

impl Default for BlendState {
    fn default() -> Self {
        Self::replace()
    }
}

impl BlendState {
    /// No blending: the source replaces the destination.
    pub const fn replace() -> Self {
        Self {
            enabled: false,
            src: BlendFactor::One,
            dst: BlendFactor::Zero,
            op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Add,
        }
    }

    /// Straight alpha blending: `src * src.a + dst * (1 - src.a)` for both
    /// colour and alpha channels.
    pub const fn alpha() -> Self {
        Self {
            enabled: true,
            src: BlendFactor::SrcAlpha,
            dst: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
            src_alpha: BlendFactor::SrcAlpha,
            dst_alpha: BlendFactor::OneMinusSrcAlpha,
            alpha_op: BlendOp::Add,
        }
    }

    /// Blending with separate colour and alpha equations: `(src, dst, op)`
    /// for RGB and `(src_alpha, dst_alpha, alpha_op)` for alpha.
    pub const fn separate(
        src: BlendFactor,
        dst: BlendFactor,
        op: BlendOp,
        src_alpha: BlendFactor,
        dst_alpha: BlendFactor,
        alpha_op: BlendOp,
    ) -> Self {
        Self {
            enabled: true,
            src,
            dst,
            op,
            src_alpha,
            dst_alpha,
            alpha_op,
        }
    }
}

/// Which channels of a render target a draw writes: D3D12's
/// `RenderTargetWriteMask`, four bits (RFC 0011 section 8.5).
///
/// A channel outside the mask keeps the value the target already holds, after
/// blending (the mask gates the blended result), and an empty mask writes
/// nothing. A channel the target's format does not have is ignored: an
/// [`A8Unorm`](crate::resource::Format::A8Unorm) target has the alpha channel
/// only, so a mask without [`ColorWriteMask::ALPHA`] writes nothing there.
/// The default is every channel, which is a target with no mask.
///
/// Bits above the fourth are not representable, so a mask is always valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorWriteMask {
    bits: u8,
}

impl ColorWriteMask {
    /// No channel: a draw writes nothing to the target.
    pub const NONE: Self = Self { bits: 0 };
    /// The red channel.
    pub const RED: Self = Self { bits: 1 };
    /// The green channel.
    pub const GREEN: Self = Self { bits: 2 };
    /// The blue channel.
    pub const BLUE: Self = Self { bits: 4 };
    /// The alpha channel.
    pub const ALPHA: Self = Self { bits: 8 };
    /// All four channels.
    pub const ALL: Self = Self { bits: 15 };

    /// The mask of `bits` (red 1, green 2, blue 4, alpha 8), or `None` when a
    /// bit above the fourth is set.
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits <= Self::ALL.bits {
            Some(Self { bits })
        } else {
            None
        }
    }

    /// The four bits: red 1, green 2, blue 4, alpha 8.
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Whether every channel of `other` is in this mask.
    pub const fn contains(self, other: Self) -> bool {
        self.bits & other.bits == other.bits
    }

    /// The channels of either mask.
    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }
}

impl Default for ColorWriteMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl core::ops::BitOr for ColorWriteMask {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

/// One colour attachment of a graphics pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderTargetState {
    /// The attachment's format.
    pub format: Format,
    /// The attachment's blend.
    pub blend: BlendState,
    /// The channels a draw writes; every channel unless set.
    pub write_mask: ColorWriteMask,
}

impl RenderTargetState {
    /// An attachment of `format` with blending off and every channel written.
    pub const fn new(format: Format) -> Self {
        Self {
            format,
            blend: BlendState::replace(),
            write_mask: ColorWriteMask::ALL,
        }
    }

    /// The same attachment with another blend.
    pub const fn with_blend(mut self, blend: BlendState) -> Self {
        self.blend = blend;
        self
    }

    /// The same attachment writing only the channels of `write_mask`.
    pub const fn with_write_mask(mut self, write_mask: ColorWriteMask) -> Self {
        self.write_mask = write_mask;
        self
    }
}

/// Validate optional sparse render-target slots against `base_targets` and
/// [`Features::sparse_render_targets`](crate::device::Features::sparse_render_targets).
pub fn check_render_target_slots(
    base_targets: &[RenderTargetState],
    slots: Option<&[Option<RenderTargetState>]>,
    sparse_render_targets: bool,
) -> GpuResult<()> {
    if let Some(slots) = slots {
        if !base_targets.is_empty() {
            return Err(GpuError::InvalidArgument("conflicting render target lists"));
        }
        if slots.iter().any(Option::is_none) && !sparse_render_targets {
            return Err(GpuError::Unsupported("sparse render targets"));
        }
    }
    Ok(())
}
