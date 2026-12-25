/// The neutral format set the boot/menu path uses.
///
/// Formats are named by channel layout and interpretation, never by an API
/// enum value. `R8G8B8A8UnormSrgb` and `B8G8R8A8UnormSrgb` are both present
/// because a swapchain may prefer either; the host picks one it supports and
/// reports it through [`SwapchainInfo`](crate::SwapchainInfo).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// One unorm channel, 8 bits.
    R8Unorm,
    /// Four unorm channels, 8 bits each.
    R8G8B8A8Unorm,
    /// Four unorm channels with sRGB transfer, 8 bits each.
    R8G8B8A8UnormSrgb,
    /// Four unorm channels in B,G,R,A order, 8 bits each.
    B8G8R8A8Unorm,
    /// Four unorm channels in B,G,R,A order with sRGB transfer.
    B8G8R8A8UnormSrgb,
    /// One float channel, 16 bits.
    R16Float,
    /// Two float channels, 16 bits each.
    R16G16Float,
    /// Four float channels, 16 bits each.
    R16G16B16A16Float,
    /// Packed 11/11/10-bit float RGB.
    R11G11B10Float,
    /// One float channel, 32 bits.
    R32Float,
    /// One unsigned integer channel, 32 bits.
    R32Uint,
    /// Three float channels, 32 bits each (`DXGI_FORMAT_R32G32B32_FLOAT`).
    R32G32B32Float,
    /// Four float channels, 32 bits each.
    R32G32B32A32Float,
    /// Two float channels, 32 bits each (`DXGI_FORMAT_R32G32_FLOAT`, RFC
    /// 0011).
    ///
    /// A texel is 8 bytes: two little-endian `f32`. A shader read (load or
    /// sample) returns `(r, g, 0, 1)` as floats. A render target stores
    /// output components 0 and 1 as `f32`, and a clear stores `color[0..2]`.
    /// It blends where the host reports the format blendable. Copies are
    /// raw bytes, so NaN, infinity, negative zero and denormal patterns
    /// survive them. Its D3D12 typeless group is `R32G32_TYPELESS`, but no
    /// other member is in this enum, so a copy keeps to the same format.
    R32G32Float,
    /// Two unorm channels, 16 bits each (`DXGI_FORMAT_R16G16_UNORM`, RFC
    /// 0011).
    ///
    /// A texel is 4 bytes: two `u16`. A shader read returns
    /// `(r / 65535, g / 65535, 0, 1)`. A render target converts output
    /// components 0 and 1, clamped to `[0, 1]`, to unorm16, and a clear
    /// converts `color[0..2]` the same way. It blends. A texture copy may
    /// pair it with [`Format::R16G16Float`], its `R16G16_TYPELESS` partner,
    /// as raw bytes; a view keeps the texture's own format.
    R16G16Unorm,
    /// One unsigned integer channel, 8 bits (`DXGI_FORMAT_R8_UINT`, RFC
    /// 0011).
    ///
    /// A texel is 1 byte. A shader read returns `(r, 0, 0, 1)` as unsigned
    /// integers and is never filtered. A render target stores component 0 of
    /// an unsigned-integer output, and it never blends: an integer target
    /// cannot. A clear converts each float as the clear methods document for
    /// integer formats (round toward zero, NaN to 0, clamp to `0..=255`). A
    /// texture copy may pair it with [`Format::R8Unorm`], its `R8_TYPELESS`
    /// partner, as raw bytes.
    R8Uint,
    /// One alpha channel, 8 bits unorm (`DXGI_FORMAT_A8_UNORM`, RFC 0011).
    ///
    /// Reads return `(0, 0, 0, a)` with `a = byte / 255`. A render target
    /// stores the output's fourth component, a clear stores the colour's
    /// fourth component, blending computes the alpha channel with each
    /// factor's alpha form (see [`BlendState`](crate::pipeline::BlendState)),
    /// and copies move one byte per texel to another `A8Unorm` texture; it
    /// has no typeless group. [`Features::a8`](crate::device::Features::a8)
    /// says which textures carry all of this and which carry the reduced
    /// fallback contract; a host whose rule accepts no usage refuses the
    /// texture by name.
    A8Unorm,
    /// One unsigned integer channel, 16 bits (`DXGI_FORMAT_R16_UINT`, RFC
    /// 0011).
    ///
    /// A texel is 2 bytes (`u16`). A shader read returns `(r, 0, 0, 1)` as
    /// unsigned integers and is never filtered. A render target stores
    /// component 0 of an unsigned-integer output, and it never blends: an
    /// integer target cannot. A clear converts each float as the clear methods
    /// document for integer formats (round toward zero, NaN to 0, clamp to
    /// `0..=65535`). A texture copy may pair it with [`Format::R16Float`], its
    /// `R16_TYPELESS` partner, as raw bytes; a view keeps the texture's own
    /// format.
    R16Uint,
    /// Single 8-bit signed normalized channel.
    R8Snorm,
    /// Single 8-bit signed integer channel (`-128..=127`).
    R8Sint,
    /// Two 8-bit unsigned normalized channels.
    R8G8Unorm,
    /// Two 8-bit signed normalized channels.
    R8G8Snorm,
    /// Two 8-bit unsigned integer channels (`0..=255`).
    R8G8Uint,
    /// Two 8-bit signed integer channels (`-128..=127`).
    R8G8Sint,
    /// Four 8-bit signed normalized channels.
    R8G8B8A8Snorm,
    /// Four 8-bit unsigned integer channels (`0..=255`).
    R8G8B8A8Uint,
    /// Four 8-bit signed integer channels (`-128..=127`).
    R8G8B8A8Sint,
    /// Single 16-bit unsigned normalized channel.
    R16Unorm,
    /// Single 16-bit signed normalized channel.
    R16Snorm,
    /// Single 16-bit signed integer channel (`-32768..=32767`).
    R16Sint,
    /// Two 16-bit signed normalized channels.
    R16G16Snorm,
    /// Two 16-bit unsigned integer channels (`0..=65535`).
    R16G16Uint,
    /// Two 16-bit signed integer channels (`-32768..=32767`).
    R16G16Sint,
    /// Four 16-bit unsigned normalized channels.
    R16G16B16A16Unorm,
    /// Four 16-bit signed normalized channels.
    R16G16B16A16Snorm,
    /// Four 16-bit unsigned integer channels (`0..=65535`).
    R16G16B16A16Uint,
    /// Four 16-bit signed integer channels (`-32768..=32767`).
    R16G16B16A16Sint,
    /// Single 32-bit signed integer channel.
    R32Sint,
    /// Two 32-bit unsigned integer channels.
    R32G32Uint,
    /// Two 32-bit signed integer channels.
    R32G32Sint,
    /// Four 32-bit unsigned integer channels.
    R32G32B32A32Uint,
    /// Four 32-bit signed integer channels.
    R32G32B32A32Sint,
    /// Packed 10:10:10:2 unsigned normalized RGBA (`VK_FORMAT_A2B10G10R10_UNORM_PACK32`).
    R10G10B10A2Unorm,
    /// Packed 10:10:10:2 unsigned integer RGBA (`VK_FORMAT_A2B10G10R10_UINT_PACK32`).
    R10G10B10A2Uint,
    /// Packed shared-exponent RGB9E5 unsigned float (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32`).
    R9G9B9E5Ufloat,
    /// Packed 5:6:5 unsigned normalized BGR (`DXGI_FORMAT_B5G6R5_UNORM`,
    /// `VK_FORMAT_R5G6B5_UNORM_PACK16`).
    ///
    /// A texel is 2 bytes (`u16`, LSB-to-MSB): blue in bits 0..5 (`b / 31`),
    /// green in bits 5..11 (`g / 63`), red in bits 11..16 (`r / 31`). Shader
    /// reads return `(r, g, b, 1)`. It supports sampling with linear filtering,
    /// colour attachments with blending, and copies. It is not a typed buffer
    /// format and has no typeless group.
    B5G6R5Unorm,
    /// Packed 5:5:5:1 unsigned normalized BGRA (`DXGI_FORMAT_B5G5R5A1_UNORM`,
    /// `VK_FORMAT_A1R5G5B5_UNORM_PACK16`).
    ///
    /// A texel is 2 bytes (`u16`, LSB-to-MSB): blue in bits 0..5 (`b / 31`),
    /// green in bits 5..10 (`g / 31`), red in bits 10..15 (`r / 31`), alpha in
    /// bit 15 (`a / 1`). Shader reads return `(r, g, b, a)`. It supports
    /// sampling with linear filtering, colour attachments with blending, and
    /// copies. It is not a typed buffer format and has no typeless group.
    B5G5R5A1Unorm,
    /// BC1 block-compressed 4x4 RGBA unsigned normalized (8 bytes per block).
    Bc1Unorm,
    /// BC1 block-compressed 4x4 sRGB + 1-bit alpha (8 bytes per block).
    Bc1UnormSrgb,
    /// BC2 block-compressed 4x4 RGBA unsigned normalized (16 bytes per block).
    Bc2Unorm,
    /// BC2 block-compressed 4x4 sRGB + 4-bit alpha (16 bytes per block).
    Bc2UnormSrgb,
    /// BC3 block-compressed 4x4 RGBA unsigned normalized (16 bytes per block).
    Bc3Unorm,
    /// BC3 block-compressed 4x4 sRGB + interpolated alpha (16 bytes per block).
    Bc3UnormSrgb,
    /// BC4 block-compressed 4x4 single-channel unsigned normalized (8 bytes per block).
    Bc4Unorm,
    /// BC4 block-compressed 4x4 single-channel signed normalized (8 bytes per block).
    Bc4Snorm,
    /// BC5 block-compressed 4x4 two-channel unsigned normalized (16 bytes per block).
    Bc5Unorm,
    /// BC5 block-compressed 4x4 two-channel signed normalized (16 bytes per block).
    Bc5Snorm,
    /// BC6H block-compressed 4x4 RGB unsigned half-float (16 bytes per block).
    Bc6hUfloat,
    /// BC6H block-compressed 4x4 RGB signed half-float (16 bytes per block).
    Bc6hSfloat,
    /// BC7 block-compressed 4x4 RGBA unsigned normalized (16 bytes per block).
    Bc7Unorm,
    /// BC7 block-compressed 4x4 sRGB + alpha (16 bytes per block).
    Bc7UnormSrgb,
    /// Depth only, 16-bit unorm.
    D16Unorm,
    /// Depth 24-bit unorm plus 8-bit stencil.
    D24UnormS8Uint,
    /// Depth only, 32-bit float.
    D32Float,
    /// Depth 32-bit float plus 8-bit stencil.
    D32FloatS8Uint,
}

/// Which part of a format a view or a barrier addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureAspect {
    /// Colour channels.
    Color,
    /// Depth only.
    Depth,
    /// Stencil only, read as unsigned integer `(0, stencil, 0, 1)` in sampled texture slots.
    Stencil,
    /// Depth and stencil together.
    DepthStencil,
}

impl Format {
    /// Whether this is a 4x4 block-compressed BC1-BC7 format.
    pub const fn is_block_compressed(self) -> bool {
        matches!(
            self,
            Format::Bc1Unorm
                | Format::Bc1UnormSrgb
                | Format::Bc2Unorm
                | Format::Bc2UnormSrgb
                | Format::Bc3Unorm
                | Format::Bc3UnormSrgb
                | Format::Bc4Unorm
                | Format::Bc4Snorm
                | Format::Bc5Unorm
                | Format::Bc5Snorm
                | Format::Bc6hUfloat
                | Format::Bc6hSfloat
                | Format::Bc7Unorm
                | Format::Bc7UnormSrgb
        )
    }

    /// Texel block dimensions `(width, height)`: `(4, 4)` for BC1-BC7, `(1, 1)`
    /// for uncompressed formats.
    pub const fn block_extent(self) -> (u32, u32) {
        if self.is_block_compressed() {
            (4, 4)
        } else {
            (1, 1)
        }
    }

    /// Bytes per texel block (8 or 16 for BC1-BC7, equal to [`bytes_per_pixel`](Self::bytes_per_pixel)
    /// for uncompressed formats).
    pub const fn block_bytes(self) -> Option<u32> {
        match self {
            Format::R8Unorm
            | Format::R8Snorm
            | Format::R8Uint
            | Format::R8Sint
            | Format::A8Unorm => Some(1),
            Format::R8G8Unorm
            | Format::R8G8Snorm
            | Format::R8G8Uint
            | Format::R8G8Sint
            | Format::R16Unorm
            | Format::R16Snorm
            | Format::R16Float
            | Format::R16Uint
            | Format::R16Sint
            | Format::B5G6R5Unorm
            | Format::B5G5R5A1Unorm
            | Format::D16Unorm => Some(2),
            Format::R8G8B8A8Unorm
            | Format::R8G8B8A8UnormSrgb
            | Format::R8G8B8A8Snorm
            | Format::R8G8B8A8Uint
            | Format::R8G8B8A8Sint
            | Format::B8G8R8A8Unorm
            | Format::B8G8R8A8UnormSrgb
            | Format::R16G16Unorm
            | Format::R16G16Snorm
            | Format::R16G16Float
            | Format::R16G16Uint
            | Format::R16G16Sint
            | Format::R10G10B10A2Unorm
            | Format::R10G10B10A2Uint
            | Format::R11G11B10Float
            | Format::R9G9B9E5Ufloat
            | Format::R32Float
            | Format::R32Uint
            | Format::R32Sint
            | Format::D24UnormS8Uint
            | Format::D32Float => Some(4),
            Format::R16G16B16A16Unorm
            | Format::R16G16B16A16Snorm
            | Format::R16G16B16A16Float
            | Format::R16G16B16A16Uint
            | Format::R16G16B16A16Sint
            | Format::R32G32Float
            | Format::R32G32Uint
            | Format::R32G32Sint
            | Format::D32FloatS8Uint
            | Format::Bc1Unorm
            | Format::Bc1UnormSrgb
            | Format::Bc4Unorm
            | Format::Bc4Snorm => Some(8),
            Format::R32G32B32Float => Some(12),
            Format::R32G32B32A32Float
            | Format::R32G32B32A32Uint
            | Format::R32G32B32A32Sint
            | Format::Bc2Unorm
            | Format::Bc2UnormSrgb
            | Format::Bc3Unorm
            | Format::Bc3UnormSrgb
            | Format::Bc5Unorm
            | Format::Bc5Snorm
            | Format::Bc6hUfloat
            | Format::Bc6hSfloat
            | Format::Bc7Unorm
            | Format::Bc7UnormSrgb => Some(16),
        }
    }

    /// Bytes per texel for uncompressed formats, or `None` for block-compressed
    /// formats (call [`block_bytes`](Self::block_bytes) instead so a block size is
    /// never mistaken for a per-texel size).
    pub const fn bytes_per_pixel(self) -> Option<u32> {
        if self.is_block_compressed() {
            None
        } else {
            self.block_bytes()
        }
    }

    /// Bytes per texel when a buffer view may carry this format (RFC 0012
    /// section 7.4), `None` otherwise.
    ///
    /// Returns `Some` for the 39 buffer-capable formats (1, 2, 4, 8 or 16 bytes
    /// per texel) and `None` for the 25 refused formats (sRGB, `B8G8R8A8Unorm`,
    /// `A8Unorm`, `R9G9B9E5Ufloat`, `B5G6R5Unorm`, `B5G5R5A1Unorm`, the 14
    /// `BC1`-`BC7` formats and the four depth/stencil formats).
    pub const fn buffer_texel_bytes(self) -> Option<u32> {
        if self.is_block_compressed()
            || self.is_srgb()
            || self.is_depth()
            || matches!(
                self,
                Format::B8G8R8A8Unorm
                    | Format::A8Unorm
                    | Format::R9G9B9E5Ufloat
                    | Format::B5G6R5Unorm
                    | Format::B5G5R5A1Unorm
            )
        {
            None
        } else {
            self.block_bytes()
        }
    }

    /// Whether the format's channels are unsigned integers (`Uint`), which do
    /// not filter linearly or blend and convert float clear colours.
    pub const fn is_unsigned_integer(self) -> bool {
        matches!(
            self,
            Format::R8Uint
                | Format::R8G8Uint
                | Format::R8G8B8A8Uint
                | Format::R16Uint
                | Format::R16G16Uint
                | Format::R16G16B16A16Uint
                | Format::R10G10B10A2Uint
                | Format::R32Uint
                | Format::R32G32Uint
                | Format::R32G32B32A32Uint
        )
    }

    /// Whether the format's channels are signed integers (`Sint`), which do
    /// not filter linearly or blend and convert float clear colours.
    pub const fn is_signed_integer(self) -> bool {
        matches!(
            self,
            Format::R8Sint
                | Format::R8G8Sint
                | Format::R8G8B8A8Sint
                | Format::R16Sint
                | Format::R16G16Sint
                | Format::R16G16B16A16Sint
                | Format::R32Sint
                | Format::R32G32Sint
                | Format::R32G32B32A32Sint
        )
    }

    /// Whether the format's channels are integers (`Uint` or `Sint`), which a
    /// float clear must convert and a render target must not blend.
    pub const fn is_integer(self) -> bool {
        self.is_unsigned_integer() || self.is_signed_integer()
    }

    /// Whether the format carries signed normalized (`Snorm`) values.
    pub const fn is_signed_normalized(self) -> bool {
        matches!(
            self,
            Format::R8Snorm
                | Format::R8G8Snorm
                | Format::R8G8B8A8Snorm
                | Format::R16Snorm
                | Format::R16G16Snorm
                | Format::R16G16B16A16Snorm
                | Format::Bc4Snorm
                | Format::Bc5Snorm
        )
    }

    /// Whether the format carries depth.
    pub const fn is_depth(self) -> bool {
        matches!(
            self,
            Format::D16Unorm | Format::D24UnormS8Uint | Format::D32Float | Format::D32FloatS8Uint
        )
    }

    /// Whether the format is a depth or combined depth/stencil format.
    pub const fn is_depth_stencil(self) -> bool {
        self.is_depth()
    }

    /// Whether the format carries stencil.
    pub const fn has_stencil(self) -> bool {
        matches!(self, Format::D24UnormS8Uint | Format::D32FloatS8Uint)
    }

    /// Whether the format applies the sRGB transfer function.
    pub const fn is_srgb(self) -> bool {
        matches!(
            self,
            Format::R8G8B8A8UnormSrgb
                | Format::B8G8R8A8UnormSrgb
                | Format::Bc1UnormSrgb
                | Format::Bc2UnormSrgb
                | Format::Bc3UnormSrgb
                | Format::Bc7UnormSrgb
        )
    }

    /// The aspect a view or barrier uses for this format.
    pub const fn aspect(self) -> TextureAspect {
        if self.has_stencil() {
            TextureAspect::DepthStencil
        } else if self.is_depth() {
            TextureAspect::Depth
        } else {
            TextureAspect::Color
        }
    }

    /// Bytes per texel of one aspect for uncompressed formats, or `None` when
    /// this format has no such aspect or is block-compressed.
    ///
    /// A combined depth/stencil format's colour-side texel is not what a
    /// depth-only transfer moves: the depth plane is 4 bytes for
    /// `D24UnormS8Uint` and `D32FloatS8Uint`, and 8 bytes is the combined
    /// depth-plus-stencil texel. A buffer copy that names `Depth` must size its
    /// rows with the plane, not the combined texel.
    pub const fn texel_size(self, aspect: TextureAspect) -> Option<u32> {
        match aspect {
            TextureAspect::Color => self.bytes_per_pixel(),
            TextureAspect::Depth => match self {
                Format::D16Unorm => Some(2),
                Format::D24UnormS8Uint | Format::D32Float | Format::D32FloatS8Uint => Some(4),
                _ => None,
            },
            TextureAspect::Stencil => match self {
                Format::D24UnormS8Uint | Format::D32FloatS8Uint => Some(1),
                _ => None,
            },
            TextureAspect::DepthStencil => self.bytes_per_pixel(),
        }
    }

    /// The byte width of one row of `texels` texels for uncompressed formats,
    /// or `None` for block-compressed formats (call [`block_row_bytes`](Self::block_row_bytes)).
    ///
    /// The product cannot overflow `u64`: a texel is at most 16 bytes and the
    /// row is at most `u32::MAX` texels. The host still rejects a copy whose
    /// pitch is smaller than this.
    pub const fn row_bytes(self, texels: u32) -> Option<u64> {
        match self.bytes_per_pixel() {
            Some(size) => Some(texels as u64 * size as u64),
            None => None,
        }
    }

    /// The byte width of one block-row covering `texels` horizontal texels
    /// (`ceil(texels / block_width) * block_bytes`).
    pub const fn block_row_bytes(self, texels: u32) -> Option<u64> {
        let (bw, _) = self.block_extent();
        match self.block_bytes() {
            Some(size) => {
                let blocks = ((texels as u64) + (bw as u64 - 1)) / (bw as u64);
                Some(blocks * size as u64)
            }
            None => None,
        }
    }
}

/// Whether a view of format `view` may be made over a texture of format
/// `texture`: the formats are identical, they are the linear and sRGB
/// encodings of one layout (`R8G8B8A8`, `B8G8R8A8`, `Bc1`, `Bc2`, `Bc3`, `Bc7`),
/// or they are the 32-bit colour pair `R32Uint <-> R9G9B9E5Ufloat`.
///
/// `MockHost` and `VkHost` share this one rule. Each sRGB pair has the same
/// block/texel size, channels and order and differs only in transfer function.
/// `R32Uint <-> R9G9B9E5Ufloat` is a single 32-bit layout exception allowing
/// packed RGB9E5 words written as `R32Uint` to be sampled as
/// `R9G9B9E5Ufloat` (and symmetrically). Other members of a D3D12 typeless
/// group are not views of each other here (RFC 0011 section 4.2): that is a
/// copy/cast across textures.
pub const fn format_compatible(texture: Format, view: Format) -> bool {
    use Format::*;
    matches!(
        (texture, view),
        (R8G8B8A8Unorm, R8G8B8A8UnormSrgb)
            | (R8G8B8A8UnormSrgb, R8G8B8A8Unorm)
            | (B8G8R8A8Unorm, B8G8R8A8UnormSrgb)
            | (B8G8R8A8UnormSrgb, B8G8R8A8Unorm)
            | (Bc1Unorm, Bc1UnormSrgb)
            | (Bc1UnormSrgb, Bc1Unorm)
            | (Bc2Unorm, Bc2UnormSrgb)
            | (Bc2UnormSrgb, Bc2Unorm)
            | (Bc3Unorm, Bc3UnormSrgb)
            | (Bc3UnormSrgb, Bc3Unorm)
            | (Bc7Unorm, Bc7UnormSrgb)
            | (Bc7UnormSrgb, Bc7Unorm)
            | (R32Uint, R9G9B9E5Ufloat)
            | (R9G9B9E5Ufloat, R32Uint)
    ) || texture as u32 == view as u32
}

/// Whether `aspect` is a legal aspect for `format`.
///
/// A colour format is only addressable as colour; a depth-only format only as
/// depth; a combined depth/stencil format may be addressed as depth alone,
/// stencil alone, or both aspects together.
pub const fn aspect_compatible(format: Format, aspect: TextureAspect) -> bool {
    matches!(
        (format.aspect(), aspect),
        (TextureAspect::Color, TextureAspect::Color)
            | (TextureAspect::Depth, TextureAspect::Depth)
            | (TextureAspect::DepthStencil, TextureAspect::Depth)
            | (TextureAspect::DepthStencil, TextureAspect::Stencil)
            | (TextureAspect::DepthStencil, TextureAspect::DepthStencil)
    )
}

pub(super) const fn typeless_group(format: Format) -> u8 {
    use Format::*;
    match format {
        R8Unorm | R8Snorm | R8Uint | R8Sint => 1,
        R8G8Unorm | R8G8Snorm | R8G8Uint | R8G8Sint => 2,
        R16Unorm | R16Snorm | R16Float | R16Uint | R16Sint => 3,
        R8G8B8A8Unorm | R8G8B8A8UnormSrgb | R8G8B8A8Snorm | R8G8B8A8Uint | R8G8B8A8Sint => 4,
        B8G8R8A8Unorm | B8G8R8A8UnormSrgb => 5,
        R16G16Unorm | R16G16Snorm | R16G16Float | R16G16Uint | R16G16Sint => 6,
        R10G10B10A2Unorm | R10G10B10A2Uint => 7,
        R32Float | R32Uint | R32Sint => 8,
        R16G16B16A16Unorm | R16G16B16A16Snorm | R16G16B16A16Float | R16G16B16A16Uint
        | R16G16B16A16Sint => 9,
        R32G32Float | R32G32Uint | R32G32Sint => 10,
        R32G32B32Float => 19,
        R32G32B32A32Float | R32G32B32A32Uint | R32G32B32A32Sint => 11,
        Bc1Unorm | Bc1UnormSrgb => 12,
        Bc2Unorm | Bc2UnormSrgb => 13,
        Bc3Unorm | Bc3UnormSrgb => 14,
        Bc4Unorm | Bc4Snorm => 15,
        Bc5Unorm | Bc5Snorm => 16,
        Bc6hUfloat | Bc6hSfloat => 17,
        Bc7Unorm | Bc7UnormSrgb => 18,
        A8Unorm | R11G11B10Float | R9G9B9E5Ufloat | B5G6R5Unorm | B5G5R5A1Unorm | D16Unorm
        | D24UnormS8Uint | D32Float | D32FloatS8Uint => 0,
    }
}

/// Whether a texture copy may move texels or blocks from a `src` texture to a
/// `dst` one: [`format_compatible`], two formats of one D3D12 typeless group
/// that share the same block size and byte layout (for example `R8G8B8A8_*`,
/// `R16G16_*`, `R32_*`, `R10G10B10A2_*`, `Bc4Unorm`/`Bc4Snorm`,
/// `Bc5Unorm`/`Bc5Snorm`, `Bc6hUfloat`/`Bc6hSfloat`), `R32Uint <->
/// R9G9B9E5Ufloat` (both 32-bit uncompressed colour formats), or a
/// size-compatible compressed <-> uncompressed colour pair of equal block/texel
/// byte width (64-bit `Bc1*`/`Bc4*` <-> 8-byte `R16G16B16A16*`/`R32G32*`, and
/// 128-bit `Bc2*`/`Bc3*`/`Bc5*`/`Bc6h*`/`Bc7*` <-> 16-byte `R32G32B32A32*`).
///
/// Cross-layout uncompressed copies (such as `R32G32Float` and `R16G16Float`
/// or `R32G32Uint` and `R16G16B16A16Uint`), cross-family BC copies (such as
/// `Bc1Unorm` and `Bc4Unorm`), `A8Unorm`, `R11G11B10Float`, and depth/stencil
/// formats (including 8-byte `D32FloatS8Uint`) stay refused. Views keep
/// [`format_compatible`].
pub const fn copy_compatible(src: Format, dst: Format) -> bool {
    if format_compatible(src, dst) {
        return true;
    }
    if matches!(
        (src, dst),
        (Format::R32Uint, Format::R9G9B9E5Ufloat) | (Format::R9G9B9E5Ufloat, Format::R32Uint)
    ) {
        return true;
    }
    let g = typeless_group(src);
    if g != 0 && g == typeless_group(dst) {
        return true;
    }
    if src.is_block_compressed() != dst.is_block_compressed() && !src.is_depth() && !dst.is_depth()
    {
        return matches!(
            (src.block_bytes(), dst.block_bytes()),
            (Some(a), Some(b)) if a == b
        );
    }
    false
}
