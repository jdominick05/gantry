//! V4: neutral resources - memory classes, formats, buffers, textures, views
//! and the mapped range of a host-visible buffer.
//!
//! Everything here is plain old data: `Copy` or owning `String`-free structs
//! with public fields, no driver types and no layout an implementation has to
//! agree on. A format the boot/menu path does not use is not in [`Format`];
//! adding one is a later slice, and the host must answer
//! [`GpuError::Unsupported`] for anything outside
//! the set instead of guessing.

use core::marker::PhantomData;

use crate::error::{GpuError, GpuResult};
use crate::handle::{BufferId, TextureId};

/// A GPU virtual address, in bytes.
///
/// Buffers expose one through
/// [`HostGpu::buffer_address`](crate::HostGpu::buffer_address), and the
/// console-model descriptors and translated shaders pass it around as an
/// integer. It is deliberately a plain `u64`, not a pointer: it is only
/// meaningful to the device that minted it.
pub type GpuAddress = u64;

/// Where a resource should live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryClass {
    /// Device-local: the normal target for GPU reads. Not mappable.
    #[default]
    Device,
    /// Host-visible, coherent, not device-local: staging uploads.
    Upload,
    /// Host-visible, coherent, cached: read-back.
    Readback,
}

impl MemoryClass {
    /// Whether [`HostGpu::map_buffer`](crate::HostGpu::map_buffer) may succeed
    /// for a buffer in this class.
    pub const fn is_host_visible(self) -> bool {
        matches!(self, MemoryClass::Upload | MemoryClass::Readback)
    }
}

/// Description of an explicit GPU memory heap for placed and aliased resources (RFC 0021).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryHeapDesc {
    /// Size of the heap in bytes.
    pub size: u64,
    /// Memory placement class (`Device`, `Upload`, or `Readback`).
    pub memory: MemoryClass,
    /// Minimum byte alignment of the heap's base allocation (advisory on hosts
    /// whose driver already aligns device memory to at least 64 KiB; defaults
    /// to 64 KiB).
    pub alignment: u64,
}

impl MemoryHeapDesc {
    /// Default heap alignment (64 KiB).
    pub const DEFAULT_ALIGNMENT: u64 = 64 * 1024;

    /// Create a heap description with the given size, memory class, and default 64 KiB alignment.
    pub const fn new(size: u64, memory: MemoryClass) -> Self {
        Self {
            size,
            memory,
            alignment: Self::DEFAULT_ALIGNMENT,
        }
    }

    /// Override the heap alignment (must be a non-zero power of two).
    pub const fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment;
        self
    }
}

/// Size and alignment required to place a buffer or texture in a memory heap (RFC 0021).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryRequirements {
    /// Minimum byte size required in the heap.
    pub size: u64,
    /// Required byte alignment for the placement offset (power of two).
    pub alignment: u64,
}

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

const fn typeless_group(format: Format) -> u8 {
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

/// How a buffer is used. Every flag is a promise by the caller and a
/// requirement the host validates when it can.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferUsage {
    /// Source of [`HostGpu::copy_buffer`](crate::HostGpu::copy_buffer).
    pub copy_source: bool,
    /// Destination of a buffer copy or buffer-to-texture copy.
    pub copy_dest: bool,
    /// Vertex buffer input.
    pub vertex: bool,
    /// Index buffer input.
    pub index: bool,
    /// Constant-buffer contents, read by a shader through a descriptor.
    pub constant: bool,
    /// Read by a shader through a shader-resource descriptor.
    pub shader_read: bool,
    /// Written by a shader through an unordered-access descriptor.
    pub unordered_access: bool,
    /// Read as an indirect argument buffer.
    pub indirect: bool,
}

impl BufferUsage {
    /// No usage; a description with no usage is invalid.
    pub const NONE: Self = Self {
        copy_source: false,
        copy_dest: false,
        vertex: false,
        index: false,
        constant: false,
        shader_read: false,
        unordered_access: false,
        indirect: false,
    };

    /// A staging buffer: copy source and copy destination, host visible.
    pub const STAGING: Self = Self {
        copy_source: true,
        copy_dest: true,
        constant: false,
        vertex: false,
        index: false,
        shader_read: false,
        unordered_access: false,
        indirect: false,
    };

    /// A vertex buffer.
    pub const VERTEX: Self = Self {
        vertex: true,
        ..Self::NONE
    };

    /// An index buffer.
    pub const INDEX: Self = Self {
        index: true,
        ..Self::NONE
    };

    /// A uniform buffer, read by shaders.
    pub const CONSTANT: Self = Self {
        constant: true,
        shader_read: true,
        ..Self::NONE
    };

    /// Whether any flag is set.
    pub const fn any(self) -> bool {
        self.copy_source
            || self.copy_dest
            || self.vertex
            || self.index
            || self.constant
            || self.shader_read
            || self.unordered_access
            || self.indirect
    }
}

/// The state a resource is in for a barrier.
///
/// Names are semantic, not API values: a host maps them to its own layouts,
/// stages and access masks. `Common` is the state a resource starts in when the
/// description does not ask for another one; `Undefined` means "contents are
/// not preserved" and is only a barrier source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResourceState {
    /// Contents undefined; only valid before a barrier.
    Undefined,
    /// No defined layout; both read and write are allowed after a barrier.
    #[default]
    Common,
    /// Colour or depth attachment being written.
    RenderTarget,
    /// Depth/stencil attachment read without writes.
    DepthStencilRead,
    /// Depth/stencil attachment written.
    DepthStencilWrite,
    /// Read by a shader through a descriptor.
    ShaderResource,
    /// Read and written by a shader through an unordered-access descriptor.
    UnorderedAccess,
    /// Source of a copy.
    CopySource,
    /// Destination of a copy.
    CopyDest,
    /// Vertex buffer input.
    VertexBuffer,
    /// Index buffer input.
    IndexBuffer,
    /// Indirect argument buffer.
    IndirectArgument,
    /// Presented to a surface; the state a swapchain image ends in.
    Present,
}

/// A buffer to create.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    /// Size in bytes; must be non-zero.
    pub size: u64,
    /// How the buffer is used.
    pub usage: BufferUsage,
    /// Where it lives.
    pub memory: MemoryClass,
    /// The state the first barrier must expect it in.
    pub initial_state: ResourceState,
}

impl BufferDesc {
    /// A device-local buffer of `size` bytes with the given usage, starting in
    /// [`ResourceState::Common`].
    pub const fn new(size: u64, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// The same buffer in another memory class.
    pub const fn in_memory(mut self, memory: MemoryClass) -> Self {
        self.memory = memory;
        self
    }

    /// The same buffer starting in another state.
    pub const fn starting_in(mut self, state: ResourceState) -> Self {
        self.initial_state = state;
        self
    }
}

/// The dimensionality of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    /// One-dimensional: `height` and `depth` are 1, `array_layers` may exceed 1.
    D1,
    /// Two-dimensional: `depth` is 1, `array_layers` may exceed 1.
    D2,
    /// Three-dimensional: `array_layers` is 1, `depth` may exceed 1.
    D3,
}

/// How a texture is used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUsage {
    /// Sampled by a shader through a view.
    pub sampled: bool,
    /// Colour attachment.
    pub render_target: bool,
    /// Depth/stencil attachment.
    pub depth_stencil: bool,
    /// Read and written by a shader through an unordered-access descriptor.
    pub unordered_access: bool,
    /// Source of a copy.
    pub copy_source: bool,
    /// Destination of a copy.
    pub copy_dest: bool,
}

impl TextureUsage {
    /// No usage; a description with no usage is invalid.
    pub const NONE: Self = Self {
        sampled: false,
        render_target: false,
        depth_stencil: false,
        unordered_access: false,
        copy_source: false,
        copy_dest: false,
    };

    /// A sampled texture that can also receive a copy.
    pub const SAMPLED: Self = Self {
        sampled: true,
        copy_source: true,
        copy_dest: true,
        render_target: false,
        depth_stencil: false,
        unordered_access: false,
    };

    /// A colour attachment that can also receive and provide copies.
    pub const RENDER_TARGET: Self = Self {
        render_target: true,
        copy_source: true,
        copy_dest: true,
        sampled: false,
        depth_stencil: false,
        unordered_access: false,
    };

    /// Whether any flag is set.
    pub const fn any(self) -> bool {
        self.sampled
            || self.render_target
            || self.depth_stencil
            || self.unordered_access
            || self.copy_source
            || self.copy_dest
    }
}

/// A texture to create.
///
/// `width`, `height` and `depth` are texels; `height` and `depth` are 1 for
/// [`TextureDimension::D1`], `depth` is 1 for [`TextureDimension::D2`] and
/// `array_layers` is 1 for [`TextureDimension::D3`]. A cube map is a D2 array
/// of six layers and is named as such by [`TextureViewDimension::Cube`], not by
/// the description.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    /// 1D, 2D or 3D.
    pub dimension: TextureDimension,
    /// Texel format.
    pub format: Format,
    /// Width in texels; must be non-zero.
    pub width: u32,
    /// Height in texels; must be non-zero.
    pub height: u32,
    /// Depth in texels; 1 for 2D.
    pub depth: u32,
    /// Mip levels; at least 1.
    pub mip_levels: u32,
    /// Array layers; 1 unless the texture is an array or a cube map.
    pub array_layers: u32,
    /// Sample count: 1 unless multisampled.
    pub sample_count: u32,
    /// How it is used.
    pub usage: TextureUsage,
    /// Where it lives.
    pub memory: MemoryClass,
    /// The state the first barrier must expect it in.
    pub initial_state: ResourceState,
}

impl TextureDesc {
    /// A single-mip, single-layer, single-sample 1D texture.
    pub const fn texture_1d(width: u32, format: Format, usage: TextureUsage) -> Self {
        Self {
            dimension: TextureDimension::D1,
            format,
            width,
            height: 1,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// A single-mip, single-layer, single-sample 2D texture.
    pub const fn texture_2d(width: u32, height: u32, format: Format, usage: TextureUsage) -> Self {
        Self {
            dimension: TextureDimension::D2,
            format,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// A 3D texture.
    pub const fn texture_3d(
        width: u32,
        height: u32,
        depth: u32,
        format: Format,
        usage: TextureUsage,
    ) -> Self {
        Self {
            dimension: TextureDimension::D3,
            format,
            width,
            height,
            depth,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage,
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        }
    }

    /// The same texture with another mip count.
    pub const fn with_mips(mut self, mip_levels: u32) -> Self {
        self.mip_levels = mip_levels;
        self
    }

    /// The same texture as an array of `array_layers`.
    pub const fn with_layers(mut self, array_layers: u32) -> Self {
        self.array_layers = array_layers;
        self
    }

    /// The same texture in another memory class.
    pub const fn in_memory(mut self, memory: MemoryClass) -> Self {
        self.memory = memory;
        self
    }

    /// The same texture starting in another state.
    pub const fn starting_in(mut self, state: ResourceState) -> Self {
        self.initial_state = state;
        self
    }

    /// A mip's dimensions, clamped to at least one texel per axis.
    ///
    /// Level 0 is the description; each further level halves every axis,
    /// stopping at 1. `level` at or beyond `mip_levels` still returns the
    /// smallest level rather than panicking, so a caller's range check stays
    /// explicit.
    pub fn mip_extent(&self, level: u32) -> (u32, u32, u32) {
        let shift = level.min(self.mip_levels.saturating_sub(1));
        let scale = |value: u32| value.checked_shr(shift).unwrap_or(0).max(1);
        (scale(self.width), scale(self.height), scale(self.depth))
    }
}

/// The shape a view presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureViewDimension {
    /// A single 1D layer.
    D1,
    /// An array of 1D layers.
    D1Array,
    /// A single 2D layer.
    D2,
    /// An array of 2D layers.
    D2Array,
    /// A 3D view.
    D3,
    /// Six layers as a cube.
    Cube,
    /// A cube array.
    CubeArray,
}

/// A view over a texture, or over one swapchain image.
///
/// The view names the format, the mip/layer window and the aspect; descriptors
/// and render passes only ever see a view, never a raw texture. Creating a view
/// over a swapchain [`TextureId`] is allowed and is how a frame renders to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureViewDesc {
    /// The texture (or swapchain image) being viewed.
    pub texture: TextureId,
    /// The view's shape.
    pub dimension: TextureViewDimension,
    /// The view's format; must be compatible with the texture's.
    pub format: Format,
    /// The aspect the view reads or writes.
    pub aspect: TextureAspect,
    /// First mip level.
    pub base_mip: u32,
    /// Number of mip levels in the view.
    pub mip_count: u32,
    /// First array layer.
    pub base_layer: u32,
    /// Number of array layers in the view.
    pub layer_count: u32,
}

impl TextureViewDesc {
    /// Level 0 of layer 0: the whole surface of the usual single-mip,
    /// single-layer texture, and the shape the boot/menu path uses.
    ///
    /// A mipmapped or array texture needs [`TextureViewDesc::with_mips`] or
    /// [`TextureViewDesc::array`]; this constructor never pretends to cover
    /// levels or layers the caller did not name.
    pub const fn level_zero(texture: TextureId, format: Format) -> Self {
        Self {
            texture,
            dimension: TextureViewDimension::D2,
            format,
            aspect: format.aspect(),
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    }

    /// A whole-texture array view: level 0 of every one of `layers` layers.
    pub const fn array(texture: TextureId, format: Format, layers: u32) -> Self {
        Self {
            texture,
            dimension: TextureViewDimension::D2Array,
            format,
            aspect: format.aspect(),
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: layers,
        }
    }

    /// The same view over `mip_count` levels starting at `base_mip`.
    pub const fn with_mips(mut self, base_mip: u32, mip_count: u32) -> Self {
        self.base_mip = base_mip;
        self.mip_count = mip_count;
        self
    }
}

/// One texture subresource window: mip levels and array layers of one aspect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubresourceRange {
    /// The aspect the range addresses.
    pub aspect: TextureAspect,
    /// First mip level.
    pub base_mip: u32,
    /// Number of mip levels; at least 1.
    pub mip_count: u32,
    /// First array layer.
    pub base_layer: u32,
    /// Number of array layers; at least 1.
    pub layer_count: u32,
}

impl SubresourceRange {
    /// Exactly one mip and one layer of `aspect`.
    pub const fn single(aspect: TextureAspect) -> Self {
        Self {
            aspect,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        }
    }

    /// Every mip and every layer of `aspect`.
    ///
    /// `mip_count`/`layer_count` are the counts the texture was created with,
    /// not a sentinel: the neutral API never asks a host to interpret a magic
    /// maximum.
    pub const fn whole(aspect: TextureAspect, mip_levels: u32, array_layers: u32) -> Self {
        Self {
            aspect,
            base_mip: 0,
            mip_count: mip_levels,
            base_layer: 0,
            layer_count: array_layers,
        }
    }

    /// The mip window as a half-open range.
    pub const fn mips(&self) -> core::ops::Range<u32> {
        self.base_mip..self.base_mip.saturating_add(self.mip_count)
    }

    /// The layer window as a half-open range.
    pub const fn layers(&self) -> core::ops::Range<u32> {
        self.base_layer..self.base_layer.saturating_add(self.layer_count)
    }
}

/// The opaque identity of the host that minted a [`MappedRange`].
///
/// Handles are only unique inside one host: two live hosts can both mint
/// `BufferId` slot 0, so the range itself must say whose mapping state it
/// names. A host mints one token at construction and compares it in
/// [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer); a range carrying a
/// different token is ignored rather than clearing a colliding buffer's
/// mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostToken(u64);

impl HostToken {
    /// Wrap a host-chosen identity.
    ///
    /// The value must be stable for the host's lifetime and distinct from
    /// every other live host's token, because [`MappedRange::new`]'s safety
    /// contract rests on the two matching. A host that cannot prove uniqueness
    /// should refuse to mint a range at all.
    pub const fn new(id: u64) -> Self {
        Self(id)
    }
}

/// A host-visible window of one buffer.
///
/// The range owns nothing: it borrows the host, is valid until
/// [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer) consumes it, and it
/// does not keep the buffer alive. It carries the host address as a `usize`
/// because the containing buffer is mapped for CPU access, which is the one
/// place a raw address appears in this API; a GPU address is a `u64`
/// ([`GpuAddress`]).
///
/// A mapping is exclusive, host-owned and single-threaded:
///
/// - it borrows the host for its whole life, so safe code cannot drop the host
///   while an address it handed out is still reachable;
/// - it is neither `Copy` nor `Clone`, so unmapping cannot leave a usable
///   duplicate behind and a mapping is consumed exactly once;
/// - it is not `Send` and not `Sync` (the private raw-pointer marker), so two
///   threads cannot reach one mapping through safe code;
/// - it carries the minting host's [`HostToken`], so a range passed to another
///   host's `unmap_buffer` cannot clear a buffer that merely shares its id;
/// - [`MappedRange::write`] and [`MappedRange::read`] take `&mut self`, so two
///   live references to one mapping cannot both access it.
///
/// The read/write helpers also bounds-check against `len`. Hosts may hand out
/// only one live range per buffer (`map_buffer` refuses a second), and
/// destroying a mapped buffer defers the release to `unmap_buffer`, so the
/// storage behind a live range is never freed.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct MappedRange<'a> {
    buffer: BufferId,
    offset: u64,
    len: u64,
    address: usize,
    host: HostToken,
    /// `&'a ()` keeps the host borrowed; `*mut u8` keeps the type `!Send` and
    /// `!Sync`, because the window must stay on the thread that mapped it.
    marker: PhantomData<(&'a (), *mut u8)>,
}

impl<'a> MappedRange<'a> {
    /// Build a range from a host address.
    ///
    /// # Safety
    ///
    /// **Hosts only.** `address` must point at `len` bytes of CPU-accessible
    /// memory that stays valid and exclusively owned by the device until the
    /// matching [`HostGpu::unmap_buffer`](crate::HostGpu::unmap_buffer), and it
    /// must not alias memory a Rust value owns. `host` must be the token of the
    /// host that will consume the range: that host's `unmap_buffer` must ignore
    /// any range carrying a different token, so a foreign range can never clear
    /// another host's mapping state or release its storage. Application code
    /// never calls this: it receives a range back from
    /// [`HostGpu::map_buffer`](crate::HostGpu::map_buffer), whose safe
    /// [`MappedRange::write`] and [`MappedRange::read`] are bounded by `len`.
    pub const unsafe fn new(
        buffer: BufferId,
        offset: u64,
        len: u64,
        address: usize,
        host: HostToken,
    ) -> Self {
        Self {
            buffer,
            offset,
            len,
            address,
            host,
            marker: PhantomData,
        }
    }

    /// The mapped buffer.
    pub const fn buffer(&self) -> BufferId {
        self.buffer
    }

    /// The identity of the host that minted the range.
    pub const fn host(&self) -> HostToken {
        self.host
    }

    /// The byte offset of the window inside the buffer.
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// The window's length in bytes.
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether the window is empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The host address of the first byte, for a host that needs the raw
    /// pointer. Application code should use [`MappedRange::write`] and
    /// [`MappedRange::read`] instead.
    pub const fn address(&self) -> usize {
        self.address
    }

    /// Copy `bytes` into the window at `offset`.
    ///
    /// Fails with [`GpuError::OutOfRange`] when the write would leave the
    /// window. A zero-length write succeeds at any offset at or below `len`.
    /// The exclusive `&mut self` is what stops two live accesses racing.
    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> GpuResult<()> {
        self.check(offset, bytes.len() as u64)?;
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: `check` proved the window covers `offset..offset + len`,
        // the mapping is live until `unmap_buffer`, and `bytes` cannot alias
        // device memory the host owns.
        unsafe {
            core::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.address as *mut u8).add(offset as usize),
                bytes.len(),
            );
        }
        Ok(())
    }

    /// Copy the window's `offset..offset + out.len()` into `out`.
    pub fn read(&mut self, offset: u64, out: &mut [u8]) -> GpuResult<()> {
        self.check(offset, out.len() as u64)?;
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: `check` proved the window covers the requested range and the
        // mapping is live until `unmap_buffer`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                (self.address as *const u8).add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(())
    }

    fn check(&self, offset: u64, len: u64) -> GpuResult<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(GpuError::OutOfRange),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::TextureId;

    #[test]
    fn every_format_reports_a_block_size_and_a_matching_aspect() {
        for format in ALL_FORMATS {
            let block_bytes = format.block_bytes().expect("block size");
            let (bw, bh) = format.block_extent();
            if format.is_block_compressed() {
                assert_eq!((bw, bh), (4, 4), "{format:?}");
                assert!(matches!(block_bytes, 8 | 16), "{format:?}");
                assert_eq!(format.bytes_per_pixel(), None, "{format:?}");
                assert_eq!(format.row_bytes(4), None, "{format:?}");
                assert_eq!(format.texel_size(TextureAspect::Color), None, "{format:?}");
                assert_eq!(
                    format.block_row_bytes(5),
                    Some(2 * u64::from(block_bytes)),
                    "{format:?}"
                );
            } else {
                assert_eq!((bw, bh), (1, 1), "{format:?}");
                assert!(matches!(block_bytes, 1 | 2 | 4 | 8 | 16), "{format:?}");
                assert_eq!(format.bytes_per_pixel(), Some(block_bytes), "{format:?}");
                assert_eq!(
                    format.row_bytes(5),
                    Some(5 * u64::from(block_bytes)),
                    "{format:?}"
                );
                assert_eq!(format.block_row_bytes(5), format.row_bytes(5), "{format:?}");
            }
            if format.is_depth() {
                assert_ne!(format.aspect(), TextureAspect::Color, "{format:?}");
                assert!(format.is_depth_stencil(), "{format:?}");
            } else {
                assert_eq!(format.aspect(), TextureAspect::Color, "{format:?}");
                assert!(!format.has_stencil(), "{format:?}");
                assert!(!format.is_depth_stencil(), "{format:?}");
            }
            assert_eq!(
                format.has_stencil(),
                format.aspect() == TextureAspect::DepthStencil
            );
        }
        for srgb in [
            Format::R8G8B8A8UnormSrgb,
            Format::B8G8R8A8UnormSrgb,
            Format::Bc1UnormSrgb,
            Format::Bc2UnormSrgb,
            Format::Bc3UnormSrgb,
            Format::Bc7UnormSrgb,
        ] {
            assert!(srgb.is_srgb(), "{srgb:?}");
        }
        assert!(!Format::R8G8B8A8Unorm.is_srgb());
        assert!(!Format::Bc1Unorm.is_srgb());
        assert!(!Format::Bc7Unorm.is_srgb());
    }

    /// RFC 0011 section 4.1: the four neutral formats' sizes, rows, aspect
    /// and integer class.
    #[test]
    fn the_rfc_0011_formats_have_their_sizes_rows_and_class() {
        let rows: [(Format, u32, bool); 5] = [
            (Format::R32G32Float, 8, false),
            (Format::R16G16Unorm, 4, false),
            (Format::R8Uint, 1, true),
            (Format::A8Unorm, 1, false),
            (Format::R16Uint, 2, true),
        ];
        for (format, bytes, integer) in rows {
            assert_eq!(format.bytes_per_pixel(), Some(bytes), "{format:?}");
            assert_eq!(
                format.texel_size(TextureAspect::Color),
                Some(bytes),
                "{format:?}"
            );
            assert_eq!(format.texel_size(TextureAspect::Depth), None, "{format:?}");
            // 13 texels, the odd width the evidence uses, and the empty row.
            assert_eq!(format.row_bytes(13), Some(13 * u64::from(bytes)));
            assert_eq!(format.row_bytes(0), Some(0));
            assert_eq!(
                format.row_bytes(u32::MAX),
                Some(u64::from(u32::MAX) * u64::from(bytes))
            );
            assert_eq!(format.aspect(), TextureAspect::Color, "{format:?}");
            assert!(!format.is_depth() && !format.has_stencil() && !format.is_srgb());
            assert_eq!(format.is_integer(), integer, "{format:?}");
        }
    }

    #[test]
    fn integer_and_signed_normalized_helpers_cover_every_matching_format() {
        let unsigned: Vec<Format> = ALL_FORMATS
            .iter()
            .copied()
            .filter(|f| f.is_unsigned_integer())
            .collect();
        let signed: Vec<Format> = ALL_FORMATS
            .iter()
            .copied()
            .filter(|f| f.is_signed_integer())
            .collect();
        let integers: Vec<Format> = ALL_FORMATS
            .iter()
            .copied()
            .filter(|f| f.is_integer())
            .collect();
        let snorm: Vec<Format> = ALL_FORMATS
            .iter()
            .copied()
            .filter(|f| f.is_signed_normalized())
            .collect();
        assert_eq!(
            unsigned,
            [
                Format::R32Uint,
                Format::R8Uint,
                Format::R16Uint,
                Format::R8G8Uint,
                Format::R8G8B8A8Uint,
                Format::R16G16Uint,
                Format::R16G16B16A16Uint,
                Format::R32G32Uint,
                Format::R32G32B32A32Uint,
                Format::R10G10B10A2Uint,
            ]
        );
        assert_eq!(
            signed,
            [
                Format::R8Sint,
                Format::R8G8Sint,
                Format::R8G8B8A8Sint,
                Format::R16Sint,
                Format::R16G16Sint,
                Format::R16G16B16A16Sint,
                Format::R32Sint,
                Format::R32G32Sint,
                Format::R32G32B32A32Sint,
            ]
        );
        assert_eq!(integers.len(), unsigned.len() + signed.len());
        for f in ALL_FORMATS {
            assert_eq!(
                f.is_integer(),
                f.is_unsigned_integer() || f.is_signed_integer(),
                "{f:?}"
            );
            assert!(!(f.is_unsigned_integer() && f.is_signed_integer()), "{f:?}");
        }
        assert_eq!(
            snorm,
            [
                Format::R8Snorm,
                Format::R8G8Snorm,
                Format::R8G8B8A8Snorm,
                Format::R16Snorm,
                Format::R16G16Snorm,
                Format::R16G16B16A16Snorm,
                Format::Bc4Snorm,
                Format::Bc5Snorm,
            ]
        );
        const R8_U: bool = Format::R8Uint.is_integer();
        const R32_S: bool = Format::R32Sint.is_signed_integer();
        assert!(R8_U && R32_S);
    }

    #[test]
    fn compressed_and_packed_formats_have_exact_block_sizes() {
        let cases = [
            (Format::R10G10B10A2Unorm, (1, 1), 4),
            (Format::R10G10B10A2Uint, (1, 1), 4),
            (Format::R9G9B9E5Ufloat, (1, 1), 4),
            (Format::B5G6R5Unorm, (1, 1), 2),
            (Format::B5G5R5A1Unorm, (1, 1), 2),
            (Format::Bc1Unorm, (4, 4), 8),
            (Format::Bc1UnormSrgb, (4, 4), 8),
            (Format::Bc2Unorm, (4, 4), 16),
            (Format::Bc2UnormSrgb, (4, 4), 16),
            (Format::Bc3Unorm, (4, 4), 16),
            (Format::Bc3UnormSrgb, (4, 4), 16),
            (Format::Bc4Unorm, (4, 4), 8),
            (Format::Bc4Snorm, (4, 4), 8),
            (Format::Bc5Unorm, (4, 4), 16),
            (Format::Bc5Snorm, (4, 4), 16),
            (Format::Bc6hUfloat, (4, 4), 16),
            (Format::Bc6hSfloat, (4, 4), 16),
            (Format::Bc7Unorm, (4, 4), 16),
            (Format::Bc7UnormSrgb, (4, 4), 16),
        ];
        for (format, ext, bytes) in cases {
            assert_eq!(format.block_extent(), ext, "{format:?}");
            assert_eq!(format.block_bytes(), Some(bytes), "{format:?}");
            if ext == (4, 4) {
                assert_eq!(format.block_row_bytes(0), Some(0), "{format:?}");
                assert_eq!(
                    format.block_row_bytes(1),
                    Some(u64::from(bytes)),
                    "{format:?}"
                );
                assert_eq!(
                    format.block_row_bytes(4),
                    Some(u64::from(bytes)),
                    "{format:?}"
                );
                assert_eq!(
                    format.block_row_bytes(5),
                    Some(2 * u64::from(bytes)),
                    "{format:?}"
                );
            }
        }
    }

    /// Every neutral format, so a new variant that is left out of a rule's
    /// table fails the rule's test.
    const ALL_FORMATS: [Format; 64] = [
        Format::R8Unorm,
        Format::R8G8B8A8Unorm,
        Format::R8G8B8A8UnormSrgb,
        Format::B8G8R8A8Unorm,
        Format::B8G8R8A8UnormSrgb,
        Format::R16Float,
        Format::R16G16Float,
        Format::R16G16B16A16Float,
        Format::R11G11B10Float,
        Format::R32Float,
        Format::R32Uint,
        Format::R32G32B32A32Float,
        Format::R32G32Float,
        Format::R16G16Unorm,
        Format::R8Uint,
        Format::A8Unorm,
        Format::R16Uint,
        Format::R8Snorm,
        Format::R8Sint,
        Format::R8G8Unorm,
        Format::R8G8Snorm,
        Format::R8G8Uint,
        Format::R8G8Sint,
        Format::R8G8B8A8Snorm,
        Format::R8G8B8A8Uint,
        Format::R8G8B8A8Sint,
        Format::R16Unorm,
        Format::R16Snorm,
        Format::R16Sint,
        Format::R16G16Snorm,
        Format::R16G16Uint,
        Format::R16G16Sint,
        Format::R16G16B16A16Unorm,
        Format::R16G16B16A16Snorm,
        Format::R16G16B16A16Uint,
        Format::R16G16B16A16Sint,
        Format::R32Sint,
        Format::R32G32Uint,
        Format::R32G32Sint,
        Format::R32G32B32A32Uint,
        Format::R32G32B32A32Sint,
        Format::R10G10B10A2Unorm,
        Format::R10G10B10A2Uint,
        Format::R9G9B9E5Ufloat,
        Format::B5G6R5Unorm,
        Format::B5G5R5A1Unorm,
        Format::Bc1Unorm,
        Format::Bc1UnormSrgb,
        Format::Bc2Unorm,
        Format::Bc2UnormSrgb,
        Format::Bc3Unorm,
        Format::Bc3UnormSrgb,
        Format::Bc4Unorm,
        Format::Bc4Snorm,
        Format::Bc5Unorm,
        Format::Bc5Snorm,
        Format::Bc6hUfloat,
        Format::Bc6hSfloat,
        Format::Bc7Unorm,
        Format::Bc7UnormSrgb,
        Format::D16Unorm,
        Format::D24UnormS8Uint,
        Format::D32Float,
        Format::D32FloatS8Uint,
    ];

    /// RFC 0011 section 4.2: a view keeps the exact/sRGB rule, a copy also
    /// takes the typeless groups and size-compatible compressed <->
    /// uncompressed colour pairs (64-bit 8 B and 128-bit 16 B), and nothing
    /// else widens.
    #[test]
    fn copies_take_the_typeless_groups_and_views_do_not() {
        let srgb = [
            (Format::R8G8B8A8Unorm, Format::R8G8B8A8UnormSrgb),
            (Format::B8G8R8A8Unorm, Format::B8G8R8A8UnormSrgb),
            (Format::Bc1Unorm, Format::Bc1UnormSrgb),
            (Format::Bc2Unorm, Format::Bc2UnormSrgb),
            (Format::Bc3Unorm, Format::Bc3UnormSrgb),
            (Format::Bc7Unorm, Format::Bc7UnormSrgb),
        ];
        let bc64 = [
            Format::Bc1Unorm,
            Format::Bc1UnormSrgb,
            Format::Bc4Unorm,
            Format::Bc4Snorm,
        ];
        let uncomp64 = [
            Format::R16G16B16A16Unorm,
            Format::R16G16B16A16Snorm,
            Format::R16G16B16A16Float,
            Format::R16G16B16A16Uint,
            Format::R16G16B16A16Sint,
            Format::R32G32Float,
            Format::R32G32Uint,
            Format::R32G32Sint,
        ];
        let bc128 = [
            Format::Bc2Unorm,
            Format::Bc2UnormSrgb,
            Format::Bc3Unorm,
            Format::Bc3UnormSrgb,
            Format::Bc5Unorm,
            Format::Bc5Snorm,
            Format::Bc6hUfloat,
            Format::Bc6hSfloat,
            Format::Bc7Unorm,
            Format::Bc7UnormSrgb,
        ];
        let uncomp128 = [
            Format::R32G32B32A32Float,
            Format::R32G32B32A32Uint,
            Format::R32G32B32A32Sint,
        ];
        let size_compat = |a: Format, b: Format| {
            (bc64.contains(&a) && uncomp64.contains(&b))
                || (uncomp64.contains(&a) && bc64.contains(&b))
                || (bc128.contains(&a) && uncomp128.contains(&b))
                || (uncomp128.contains(&a) && bc128.contains(&b))
        };
        let paired = |a: Format, b: Format, pairs: &[(Format, Format)]| {
            pairs
                .iter()
                .any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b))
        };
        for a in ALL_FORMATS {
            for b in ALL_FORMATS {
                let rgb9e5_pair = matches!(
                    (a, b),
                    (Format::R32Uint, Format::R9G9B9E5Ufloat)
                        | (Format::R9G9B9E5Ufloat, Format::R32Uint)
                );
                let view = a == b || paired(a, b, &srgb) || rgb9e5_pair;
                assert_eq!(format_compatible(a, b), view, "view {a:?} -> {b:?}");
                let copy = view
                    || (typeless_group(a) != 0 && typeless_group(a) == typeless_group(b))
                    || size_compat(a, b);
                assert_eq!(copy_compatible(a, b), copy, "copy {a:?} -> {b:?}");
            }
        }
        // Cross-layout refusals and typeless group checks.
        assert!(format_compatible(Format::Bc1Unorm, Format::Bc1UnormSrgb));
        assert!(format_compatible(Format::Bc7UnormSrgb, Format::Bc7Unorm));
        assert!(copy_compatible(Format::R8Unorm, Format::R8Sint));
        assert!(copy_compatible(
            Format::R10G10B10A2Unorm,
            Format::R10G10B10A2Uint
        ));
        assert!(copy_compatible(Format::Bc4Unorm, Format::Bc4Snorm));
        assert!(copy_compatible(Format::Bc5Unorm, Format::Bc5Snorm));
        assert!(copy_compatible(Format::Bc6hUfloat, Format::Bc6hSfloat));
        assert!(copy_compatible(Format::R32G32B32A32Uint, Format::Bc3Unorm));
        assert!(copy_compatible(Format::Bc3Unorm, Format::R32G32B32A32Uint));
        assert!(copy_compatible(
            Format::R32G32B32A32Float,
            Format::Bc7UnormSrgb
        ));
        assert!(copy_compatible(
            Format::Bc7UnormSrgb,
            Format::R32G32B32A32Float
        ));
        assert!(copy_compatible(Format::R32G32Uint, Format::Bc1Unorm));
        assert!(copy_compatible(Format::Bc1Unorm, Format::R32G32Uint));
        assert!(copy_compatible(Format::R16G16B16A16Uint, Format::Bc4Unorm));
        assert!(copy_compatible(Format::Bc4Unorm, Format::R16G16B16A16Uint));
        assert!(copy_compatible(Format::R9G9B9E5Ufloat, Format::R32Uint));
        assert!(copy_compatible(Format::R32Uint, Format::R9G9B9E5Ufloat));
        assert!(format_compatible(Format::R9G9B9E5Ufloat, Format::R32Uint));
        assert!(format_compatible(Format::R32Uint, Format::R9G9B9E5Ufloat));
        assert!(!format_compatible(Format::R16Float, Format::R16Uint));
        assert!(!copy_compatible(Format::R11G11B10Float, Format::R32Float));
        assert!(!copy_compatible(Format::B5G6R5Unorm, Format::B5G5R5A1Unorm));
        assert!(!copy_compatible(Format::B5G6R5Unorm, Format::R16Unorm));
        assert!(!copy_compatible(Format::B5G5R5A1Unorm, Format::R16Unorm));
        assert!(!copy_compatible(Format::R32G32Float, Format::R16G16Float));
        assert!(!copy_compatible(
            Format::R32G32Uint,
            Format::R16G16B16A16Uint
        ));
        assert!(!copy_compatible(Format::A8Unorm, Format::R8Unorm));
        assert!(!copy_compatible(Format::R8Uint, Format::A8Unorm));
        assert!(!copy_compatible(Format::R16Uint, Format::D16Unorm));
        assert!(!copy_compatible(Format::R32Float, Format::D32Float));
        assert!(!copy_compatible(Format::Bc1Unorm, Format::D32FloatS8Uint));
        assert!(!copy_compatible(Format::D32FloatS8Uint, Format::Bc1Unorm));
        assert!(!copy_compatible(Format::Bc1Unorm, Format::Bc4Unorm));
        assert!(!copy_compatible(Format::Bc2Unorm, Format::Bc3Unorm));
        assert!(!copy_compatible(Format::Bc1Unorm, Format::R32G32B32A32Uint));
        assert!(!copy_compatible(Format::R32G32B32A32Uint, Format::Bc1Unorm));
        assert!(!copy_compatible(Format::Bc3Unorm, Format::R32G32Uint));
        assert!(!copy_compatible(Format::R32G32Uint, Format::Bc3Unorm));
        assert!(!copy_compatible(Format::Bc3Unorm, Format::R16G16B16A16Uint));
        assert!(!copy_compatible(Format::R16G16B16A16Uint, Format::Bc3Unorm));
        assert!(!format_compatible(Format::R8Unorm, Format::R8Uint));
        assert!(!format_compatible(
            Format::R10G10B10A2Unorm,
            Format::R10G10B10A2Uint
        ));
        assert!(!format_compatible(Format::Bc4Unorm, Format::Bc4Snorm));
        assert!(!format_compatible(Format::Bc6hUfloat, Format::Bc6hSfloat));
        assert!(!format_compatible(
            Format::R32G32B32A32Uint,
            Format::Bc3Unorm
        ));
        assert!(!format_compatible(Format::Bc1Unorm, Format::R32G32Uint));
    }

    #[test]
    fn a_combined_format_has_a_depth_plane_size() {
        assert_eq!(
            Format::D32FloatS8Uint.texel_size(TextureAspect::Depth),
            Some(4)
        );
        assert_eq!(
            Format::D32FloatS8Uint.texel_size(TextureAspect::Stencil),
            Some(1)
        );
        assert_eq!(
            Format::D32FloatS8Uint.texel_size(TextureAspect::DepthStencil),
            Some(8)
        );
        assert_eq!(
            Format::D24UnormS8Uint.texel_size(TextureAspect::Depth),
            Some(4)
        );
        assert_eq!(
            Format::D24UnormS8Uint.texel_size(TextureAspect::Stencil),
            Some(1)
        );
        assert_eq!(Format::D16Unorm.texel_size(TextureAspect::Depth), Some(2));
        assert_eq!(Format::D16Unorm.texel_size(TextureAspect::Stencil), None);
        assert_eq!(
            Format::R8G8B8A8Unorm.texel_size(TextureAspect::Color),
            Some(4)
        );
        assert_eq!(Format::R8G8B8A8Unorm.texel_size(TextureAspect::Depth), None);
        assert_eq!(
            Format::R8G8B8A8Unorm.texel_size(TextureAspect::Stencil),
            None
        );
        assert!(aspect_compatible(
            Format::D24UnormS8Uint,
            TextureAspect::Stencil
        ));
        assert!(aspect_compatible(
            Format::D32FloatS8Uint,
            TextureAspect::Stencil
        ));
        assert!(!aspect_compatible(Format::D16Unorm, TextureAspect::Stencil));
        assert!(!aspect_compatible(Format::D32Float, TextureAspect::Stencil));
        assert!(!aspect_compatible(
            Format::R8G8B8A8Unorm,
            TextureAspect::Stencil
        ));
    }

    #[test]
    fn mip_extents_halve_and_stop_at_one_texel() {
        let desc = TextureDesc::texture_2d(64, 32, Format::R8Unorm, TextureUsage::SAMPLED)
            .with_layers(6)
            .with_mips(8);
        assert_eq!(desc.mip_extent(0), (64, 32, 1));
        assert_eq!(desc.mip_extent(1), (32, 16, 1));
        assert_eq!(desc.mip_extent(5), (2, 1, 1));
        assert_eq!(desc.mip_extent(6), (1, 1, 1));
        // Past the mip count: the smallest level, never a panic and never zero.
        assert_eq!(desc.mip_extent(99), (1, 1, 1));

        let volume =
            TextureDesc::texture_3d(8, 8, 8, Format::R32Float, TextureUsage::SAMPLED).with_mips(4);
        assert_eq!(volume.mip_extent(1), (4, 4, 4));
        assert_eq!(volume.mip_extent(3), (1, 1, 1));
        // A one-mip texture has only level 0; a higher level reports it rather
        // than a level the texture does not have.
        let single = TextureDesc::texture_3d(8, 8, 8, Format::R32Float, TextureUsage::SAMPLED);
        assert_eq!(single.mip_extent(1), (8, 8, 8));
    }

    #[test]
    fn subresource_windows_do_not_wrap() {
        let whole = SubresourceRange::whole(TextureAspect::Color, 4, 6);
        assert_eq!(whole.mips(), 0..4);
        assert_eq!(whole.layers(), 0..6);

        let window = SubresourceRange {
            aspect: TextureAspect::Depth,
            base_mip: 1,
            mip_count: 2,
            base_layer: 3,
            layer_count: 2,
        };
        assert_eq!(window.mips(), 1..3);
        assert_eq!(window.layers(), 3..5);

        // A malicious/u32::MAX count saturates instead of wrapping to 0.
        let extreme = SubresourceRange {
            base_mip: 1,
            mip_count: u32::MAX,
            ..SubresourceRange::single(TextureAspect::Color)
        };
        assert_eq!(extreme.mips(), 1..u32::MAX);
    }

    #[test]
    fn view_descriptions_follow_the_format() {
        let texture = TextureId::new(2, 0);
        let depth = TextureViewDesc::level_zero(texture, Format::D24UnormS8Uint);
        assert_eq!(depth.aspect, TextureAspect::DepthStencil);
        assert_eq!(depth.dimension, TextureViewDimension::D2);
        assert_eq!(depth.mip_count, 1);
        assert_eq!(depth.layer_count, 1);

        let array = TextureViewDesc::array(texture, Format::R8G8B8A8Unorm, 6);
        assert_eq!(array.layer_count, 6);
        assert_eq!(array.mip_count, 1);
        assert_eq!(array.aspect, TextureAspect::Color);

        // A mip window is explicit: the base view never claims levels it does
        // not name, and `with_mips` is how a mipmapped texture is viewed.
        let mips = TextureViewDesc::level_zero(texture, Format::R8Unorm).with_mips(1, 3);
        assert_eq!(mips.base_mip, 1);
        assert_eq!(mips.mip_count, 3);
        assert_eq!(mips.layer_count, 1);
    }

    #[test]
    fn memory_classes_say_whether_they_map() {
        assert!(!MemoryClass::Device.is_host_visible());
        assert!(MemoryClass::Upload.is_host_visible());
        assert!(MemoryClass::Readback.is_host_visible());
        assert_eq!(MemoryClass::default(), MemoryClass::Device);
    }

    #[test]
    fn buffer_usage_constants_are_what_they_say() {
        assert!(!BufferUsage::NONE.any());
        assert!(BufferUsage::STAGING.any());
        assert!(BufferUsage::VERTEX.vertex);
        assert!(BufferUsage::VERTEX.any());
        assert!(BufferUsage::CONSTANT.constant && BufferUsage::CONSTANT.shader_read);
        assert!(BufferUsage::INDEX.index);

        let staging = BufferDesc::new(16, BufferUsage::STAGING)
            .in_memory(MemoryClass::Upload)
            .starting_in(ResourceState::CopySource);
        assert_eq!(staging.size, 16);
        assert_eq!(staging.memory, MemoryClass::Upload);
        assert_eq!(staging.initial_state, ResourceState::CopySource);
        assert_eq!(staging.usage, BufferUsage::STAGING);
    }

    #[test]
    fn mapped_range_bounds_check_both_directions() {
        let mut storage = [0u8; 8];
        // SAFETY: the array outlives the range in this test, is not aliased
        // while the range is alive, and is exactly `len` bytes.
        let mut range = unsafe {
            MappedRange::new(
                BufferId::new(0, 0),
                0,
                8,
                storage.as_mut_ptr() as usize,
                HostToken::new(1),
            )
        };
        assert_eq!(range.len(), 8);
        assert!(!range.is_empty());
        assert_eq!(range.buffer(), BufferId::new(0, 0));
        assert_eq!(range.host(), HostToken::new(1));

        range.write(0, b"abcd").unwrap();
        range.write(4, b"wxyz").unwrap();
        assert_eq!(&storage, b"abcdwxyz");

        let mut out = [0u8; 4];
        range.read(2, &mut out).unwrap();
        assert_eq!(&out, b"cdwx");

        // One byte past the end, and an offset that overflows u64.
        assert_eq!(range.write(5, b"abcd"), Err(GpuError::OutOfRange));
        assert_eq!(range.read(9, &mut out), Err(GpuError::OutOfRange));
        assert_eq!(range.write(u64::MAX, b"a"), Err(GpuError::OutOfRange));
        // A zero-length access at the very end is fine.
        assert_eq!(range.write(8, b""), Ok(()));

        // SAFETY: an empty window never dereferences `address`.
        let mut empty =
            unsafe { MappedRange::new(BufferId::new(0, 0), 8, 0, 0, HostToken::new(1)) };
        assert!(empty.is_empty());
        assert_eq!(empty.write(0, b"a"), Err(GpuError::OutOfRange));
    }

    #[test]
    fn buffer_texel_bytes_covers_the_39_buffer_capable_formats_and_refuses_the_23_others() {
        let accepted = [
            (Format::R8Unorm, 1),
            (Format::R8Snorm, 1),
            (Format::R8Uint, 1),
            (Format::R8Sint, 1),
            (Format::R16Unorm, 2),
            (Format::R16Snorm, 2),
            (Format::R16Uint, 2),
            (Format::R16Sint, 2),
            (Format::R16Float, 2),
            (Format::R8G8Unorm, 2),
            (Format::R8G8Snorm, 2),
            (Format::R8G8Uint, 2),
            (Format::R8G8Sint, 2),
            (Format::R32Uint, 4),
            (Format::R32Sint, 4),
            (Format::R32Float, 4),
            (Format::R16G16Unorm, 4),
            (Format::R16G16Snorm, 4),
            (Format::R16G16Uint, 4),
            (Format::R16G16Sint, 4),
            (Format::R16G16Float, 4),
            (Format::R11G11B10Float, 4),
            (Format::R10G10B10A2Unorm, 4),
            (Format::R10G10B10A2Uint, 4),
            (Format::R8G8B8A8Unorm, 4),
            (Format::R8G8B8A8Snorm, 4),
            (Format::R8G8B8A8Uint, 4),
            (Format::R8G8B8A8Sint, 4),
            (Format::R32G32Uint, 8),
            (Format::R32G32Sint, 8),
            (Format::R32G32Float, 8),
            (Format::R16G16B16A16Unorm, 8),
            (Format::R16G16B16A16Snorm, 8),
            (Format::R16G16B16A16Uint, 8),
            (Format::R16G16B16A16Sint, 8),
            (Format::R16G16B16A16Float, 8),
            (Format::R32G32B32A32Uint, 16),
            (Format::R32G32B32A32Sint, 16),
            (Format::R32G32B32A32Float, 16),
        ];
        let refused = [
            Format::R8G8B8A8UnormSrgb,
            Format::B8G8R8A8Unorm,
            Format::B8G8R8A8UnormSrgb,
            Format::A8Unorm,
            Format::R9G9B9E5Ufloat,
            Format::B5G6R5Unorm,
            Format::B5G5R5A1Unorm,
            Format::Bc1Unorm,
            Format::Bc1UnormSrgb,
            Format::Bc2Unorm,
            Format::Bc2UnormSrgb,
            Format::Bc3Unorm,
            Format::Bc3UnormSrgb,
            Format::Bc4Unorm,
            Format::Bc4Snorm,
            Format::Bc5Unorm,
            Format::Bc5Snorm,
            Format::Bc6hUfloat,
            Format::Bc6hSfloat,
            Format::Bc7Unorm,
            Format::Bc7UnormSrgb,
            Format::D16Unorm,
            Format::D24UnormS8Uint,
            Format::D32Float,
            Format::D32FloatS8Uint,
        ];
        assert_eq!(accepted.len() + refused.len(), ALL_FORMATS.len());
        for (format, bytes) in accepted {
            assert_eq!(format.buffer_texel_bytes(), Some(bytes), "{format:?}");
            assert_eq!(format.block_bytes(), Some(bytes), "{format:?}");
        }
        for format in refused {
            assert_eq!(format.buffer_texel_bytes(), None, "{format:?}");
        }
        for format in ALL_FORMATS {
            let in_accepted = accepted.iter().any(|&(f, _)| f == format);
            let in_refused = refused.contains(&format);
            assert_ne!(in_accepted, in_refused, "{format:?}");
        }
        const R32_BYTES: Option<u32> = Format::R32Uint.buffer_texel_bytes();
        const BC1_BYTES: Option<u32> = Format::Bc1Unorm.buffer_texel_bytes();
        assert_eq!(R32_BYTES, Some(4));
        assert_eq!(BC1_BYTES, None);
    }
}
