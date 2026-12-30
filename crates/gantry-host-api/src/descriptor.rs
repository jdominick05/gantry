//! V4: semantic descriptors - heaps, buffer and texture views, samplers, and
//! descriptor copies.
//!
//! Descriptors here are addresses, not bindings. The console model that the
//! translated shaders target passes raw device addresses through constant
//! buffers and dereferences them, so a [`BufferView`] carries a
//! [`GpuAddress`](crate::GpuAddress) and a size rather than an API binding
//! number. A host may back a heap with a descriptor buffer or with a
//! conventional descriptor set; the neutral API only requires that a heap is an
//! indexable array of one [`DescriptorKind`] and that
//! [`HostGpu::descriptors_written`](crate::HostGpu::descriptors_written) is the
//! one point where new contents become visible to the GPU.

use crate::error::{GpuError, GpuResult};
use crate::handle::{DescriptorHeapId, TextureViewId};
use crate::resource::Format;

/// The kind of descriptor a heap holds.
///
/// A heap is homogeneous: every slot has the same kind and therefore the same
/// size. That is what makes a descriptor copy between two heaps of the same
/// kind a byte copy, and what lets a host size a descriptor buffer once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DescriptorKind {
    /// A constant buffer read by a shader.
    ConstantBufferView,
    /// A buffer or texture read by a shader.
    ShaderResourceView,
    /// A buffer or texture read and written by a shader.
    UnorderedAccessView,
    /// A sampler.
    Sampler,
}

impl DescriptorKind {
    /// Whether the kind stores a sampler rather than a memory view.
    pub const fn is_sampler(self) -> bool {
        matches!(self, DescriptorKind::Sampler)
    }
}

/// A descriptor heap to create.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DescriptorHeapDesc {
    /// The kind every slot holds.
    pub kind: DescriptorKind,
    /// Number of slots; must be non-zero.
    pub count: u32,
    /// Whether a shader may address the heap directly. A heap that is only a
    /// copy source (staging descriptors) is not shader visible.
    pub shader_visible: bool,
}

impl DescriptorHeapDesc {
    /// A shader-visible heap of `count` slots of `kind`.
    pub const fn new(kind: DescriptorKind, count: u32) -> Self {
        Self {
            kind,
            count,
            shader_visible: true,
        }
    }
}

/// A buffer view for a descriptor.
///
/// `address` is the buffer's GPU address (the host reports one through
/// [`HostGpu::buffer_address`](crate::HostGpu::buffer_address)); `size` is the
/// window in bytes and `stride` is the element stride, with 0 meaning "raw,
/// not structured". `format` is `None` for a raw/structured view and `Some` for
/// a typed one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferView {
    /// The first byte's GPU address.
    pub address: u64,
    /// The window's size in bytes.
    pub size: u64,
    /// Element stride in bytes; 0 for a raw view.
    pub stride: u32,
    /// Texel/buffer format for a typed view.
    ///
    /// **Neutral contract (RFC 0012 section 8):** when a host reports
    /// [`Features::typed_buffer_views`](crate::device::Features::typed_buffer_views)
    /// as `true` and accepts the view in an SRV or UAV heap:
    ///
    /// - an in-range load returns the format's components converted to float
    ///   (`UNORM`, `SNORM`, `USCALED`, `SSCALED`, `FLOAT`) or integer (`UINT`,
    ///   `SINT`) per D3D12 data-conversion rules, with `0` in any missing
    ///   component before the fourth and `1` (`1.0` / `1`) in the fourth
    ///   component when the format has no alpha;
    /// - an out-of-range load returns `0` in every component the format has
    ///   and `1` (`1.0` / `1`) in the fourth component of a format without
    ///   alpha;
    /// - an out-of-range store writes nothing;
    /// - typed integer atomics are valid only on [`Format::R32Uint`] and
    ///   [`Format::R32Sint`] and are not validated by the host, since an atomic
    ///   is a shader instruction the host does not inspect.
    pub format: Option<Format>,
}

impl BufferView {
    /// A raw view of `size` bytes at `address`.
    pub const fn raw(address: u64, size: u64) -> Self {
        Self {
            address,
            size,
            stride: 0,
            format: None,
        }
    }

    /// A structured view with `stride`-byte elements.
    pub const fn structured(address: u64, size: u64, stride: u32) -> Self {
        Self {
            address,
            size,
            stride,
            format: None,
        }
    }

    /// Checks the counter address of a [`Descriptor::CountedBuffer`].
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidArgument`] when the address is zero or not a
    /// multiple of 4, [`GpuError::Unsupported`] when the word at it is not
    /// inside the canonical 48-bit address space.
    pub fn check_counter_address(address: u64) -> GpuResult<()> {
        if address == 0 || address % 4 != 0 {
            return Err(GpuError::InvalidArgument("buffer counter address"));
        }
        if !Self::is_canonical_48bit_range(address, 4) {
            return Err(GpuError::Unsupported("buffer address above 48 bits"));
        }
        Ok(())
    }

    /// Returns `true` when `address` is a canonical 48-bit virtual address
    /// (low half `0x0000_0000_0000_0000..=0x0000_7FFF_FFFF_FFFF` or
    /// sign-extended high half `0xFFFF_8000_0000_0000..=0xFFFF_FFFF_FFFF_FFFF`)
    /// and `[address, address + size)` stays within that same canonical half
    /// without crossing the VA hole or overflowing `u64::MAX`.
    pub const fn is_canonical_48bit_range(address: u64, size: u64) -> bool {
        const fn is_canonical(addr: u64) -> bool {
            ((addr as i64) << 16 >> 16) as u64 == addr
        }
        if !is_canonical(address) {
            return false;
        }
        if size == 0 {
            return true;
        }
        let Some(last) = address.checked_add(size - 1) else {
            return false;
        };
        is_canonical(last) && ((address ^ last) >> 47 == 0)
    }

    /// RFC 0012 section 8: rows 5–9 of a typed view in a heap of `kind`
    /// (called after rows 1–4). Returns `Ok(())` when `format` is `None`.
    pub fn check_typed(&self, kind: DescriptorKind) -> GpuResult<()> {
        let Some(format) = self.format else {
            return Ok(());
        };
        if kind == DescriptorKind::ConstantBufferView {
            return Err(GpuError::InvalidArgument("typed constant buffer view"));
        }
        let Some(texel) = format.buffer_texel_bytes() else {
            return Err(GpuError::Unsupported("typed buffer view format"));
        };
        if self.size % u64::from(texel) != 0 {
            return Err(GpuError::InvalidArgument("typed buffer view size"));
        }
        let align = if texel == 12 { 4 } else { texel };
        if self.address % u64::from(align) != 0 {
            return Err(GpuError::InvalidArgument("typed buffer view alignment"));
        }
        if self.size / u64::from(texel) > u64::from(u32::MAX) {
            return Err(GpuError::Unsupported("buffer view size"));
        }
        if !Self::is_canonical_48bit_range(self.address, self.size) {
            return Err(GpuError::Unsupported("buffer address above 48 bits"));
        }
        Ok(())
    }
}

/// One descriptor's contents.
///
/// The variant has to match the heap's [`DescriptorKind`]; a host answers
/// [`GpuError::InvalidArgument`] otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Descriptor {
    /// A buffer view; used by CBV, SRV and UAV heaps.
    Buffer(BufferView),
    /// A texture view; used by SRV and UAV heaps.
    Texture(TextureViewId),
    /// A storage texture (unordered-access) view; used by SRV and UAV heaps.
    StorageTexture(TextureViewId),
    /// A sampler; used by sampler heaps.
    Sampler(SamplerDesc),
    /// An extended sampler (RFC 0012): separate min/mag filters, a reduction
    /// mode and a custom border colour; used by sampler heaps. A host that
    /// reports [`Features::extended_samplers`](crate::device::Features::extended_samplers)
    /// as `false` answers `Unsupported("extended samplers")`.
    SamplerEx(SamplerDescEx),
    /// A buffer view with the address of a counter that belongs to it, valid
    /// where [`Buffer`](Self::Buffer) is. The host stores the address in the
    /// slot's record and copies it with the slot; only a shader reads or
    /// changes the counter. A host that reports
    /// [`Features::buffer_counters`](crate::device::Features::buffer_counters)
    /// as `false` answers `Unsupported("buffer counter")`.
    CountedBuffer {
        /// The view, under the rules of [`Buffer`](Self::Buffer).
        view: BufferView,
        /// The GPU address of the counter, a 32-bit word: not zero and a
        /// multiple of 4 (`InvalidArgument("buffer counter address")`), in the
        /// canonical 48-bit space (`Unsupported("buffer address above 48 bits")`).
        counter_address: u64,
    },
}

/// How a sampler filters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Filter {
    /// One texel, no blending.
    Nearest,
    /// Linear interpolation between texels.
    #[default]
    Linear,
}

/// What a sampler does outside `[0, 1]` on one axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AddressMode {
    /// Repeat the texture.
    #[default]
    Wrap,
    /// Repeat mirrored.
    Mirror,
    /// Clamp to the edge texel.
    Clamp,
    /// Use the border colour.
    Border,
    /// Mirror once, then clamp. A host accepts it only when
    /// [`Features::sampler_mirror_once`](crate::device::Features::sampler_mirror_once)
    /// is set (Vulkan's `samplerMirrorClampToEdge`).
    MirrorOnce,
}

/// The comparison a shadow sampler performs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    /// Always fail.
    Never,
    /// Pass when the reference is less than the sampled value.
    Less,
    /// Pass when equal.
    Equal,
    /// Pass when less or equal.
    LessEqual,
    /// Pass when greater.
    Greater,
    /// Pass when not equal.
    NotEqual,
    /// Pass when greater or equal.
    GreaterEqual,
    /// Always pass.
    Always,
}

/// Built-in border colour used when an address mode is [`AddressMode::Border`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BorderColor {
    /// Transparent black `(0, 0, 0, 0)`.
    #[default]
    TransparentBlack,
    /// Opaque black `(0, 0, 0, 1)`.
    OpaqueBlack,
    /// Opaque white `(1, 1, 1, 1)`.
    OpaqueWhite,
}

/// A sampler to store in a sampler heap.
///
/// The field set is the one the boot/menu path needs; anything richer
/// (reduction filters, table border colours, unnormalised coordinates) is not
/// expressible and a host must not invent it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDesc {
    /// Minification and magnification filtering use this filter.
    pub filter: Filter,
    /// Mip-level filtering.
    pub mip_filter: Filter,
    /// Addressing on U.
    pub address_u: AddressMode,
    /// Addressing on V.
    pub address_v: AddressMode,
    /// Addressing on W.
    pub address_w: AddressMode,
    /// LOD bias added before sampling.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy; 1 disables it.
    pub max_anisotropy: u32,
    /// Comparison for a shadow sampler; `None` for an ordinary sampler.
    pub compare: Option<CompareOp>,
    /// Lowest LOD the sampler may use.
    pub min_lod: f32,
    /// Highest LOD the sampler may use.
    pub max_lod: f32,
    /// Border colour used when an address mode is [`AddressMode::Border`].
    pub border_color: BorderColor,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            filter: Filter::Linear,
            mip_filter: Filter::Linear,
            address_u: AddressMode::Wrap,
            address_v: AddressMode::Wrap,
            address_w: AddressMode::Wrap,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            compare: None,
            min_lod: 0.0,
            max_lod: f32::MAX,
            border_color: BorderColor::TransparentBlack,
        }
    }
}

impl SamplerDesc {
    /// A linear, wrapping, non-comparing sampler with no LOD bias.
    pub const fn linear_wrap() -> Self {
        Self {
            filter: Filter::Linear,
            mip_filter: Filter::Linear,
            address_u: AddressMode::Wrap,
            address_v: AddressMode::Wrap,
            address_w: AddressMode::Wrap,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            compare: None,
            min_lod: 0.0,
            max_lod: f32::MAX,
            border_color: BorderColor::TransparentBlack,
        }
    }
}

/// How the texels in a sampling footprint combine (D3D12's filter reduction
/// type, minus comparison, which [`SamplerDescEx::compare`] already carries).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SamplerReduction {
    /// The usual weighted average of the footprint.
    #[default]
    WeightedAverage,
    /// The smallest texel of the footprint, per component.
    Min,
    /// The largest texel of the footprint, per component.
    Max,
}

/// An extended sampler's border colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SamplerBorder {
    /// Transparent black `(0, 0, 0, 0)`.
    #[default]
    TransparentBlack,
    /// Opaque black `(0, 0, 0, 1)`.
    OpaqueBlack,
    /// Opaque white `(1, 1, 1, 1)`.
    OpaqueWhite,
    /// Float RGBA, held as bit patterns so that equality and hashing are by
    /// bits.
    CustomFloat([u32; 4]),
}

impl SamplerBorder {
    /// A custom float RGBA colour, stored as its bit patterns.
    pub const fn custom_float(rgba: [f32; 4]) -> Self {
        Self::CustomFloat([
            rgba[0].to_bits(),
            rgba[1].to_bits(),
            rgba[2].to_bits(),
            rgba[3].to_bits(),
        ])
    }

    /// The same colour with a [`CustomFloat`](Self::CustomFloat) that equals
    /// a built-in colour by value (`-0.0` equals `0.0`) replaced by that
    /// built-in, so it takes no custom-colour budget and shares a sampler
    /// with the built-in (RFC 0012 section 15).
    pub fn canonical(self) -> Self {
        let Self::CustomFloat(bits) = self else {
            return self;
        };
        let rgba = bits.map(f32::from_bits);
        if rgba == [0.0, 0.0, 0.0, 0.0] {
            Self::TransparentBlack
        } else if rgba == [0.0, 0.0, 0.0, 1.0] {
            Self::OpaqueBlack
        } else if rgba == [1.0, 1.0, 1.0, 1.0] {
            Self::OpaqueWhite
        } else {
            self
        }
    }
}

/// A sampler description with the capabilities [`SamplerDesc`] cannot grow
/// (RFC 0012 section 13; RFC 0009 section 2.4 forbids adding to a struct a
/// method takes): independent minification, magnification and mip filters, a
/// reduction mode and a custom border colour.
///
/// The struct is `#[non_exhaustive]` so a later capability adds a field, and
/// so a caller builds one with [`from_legacy`](Self::from_legacy) and the
/// `with_*` constructors, or by assigning the public fields of a value it
/// already holds.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SamplerDescEx {
    /// Minification filter.
    pub min_filter: Filter,
    /// Magnification filter.
    pub mag_filter: Filter,
    /// Mip-level filtering.
    pub mip_filter: Filter,
    /// How the footprint's texels combine.
    pub reduction: SamplerReduction,
    /// Addressing on U.
    pub address_u: AddressMode,
    /// Addressing on V.
    pub address_v: AddressMode,
    /// Addressing on W.
    pub address_w: AddressMode,
    /// LOD bias added before sampling.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy; 1 disables it.
    pub max_anisotropy: u32,
    /// Comparison for a shadow sampler; `None` for an ordinary sampler.
    pub compare: Option<CompareOp>,
    /// Lowest LOD the sampler may use.
    pub min_lod: f32,
    /// Highest LOD the sampler may use.
    pub max_lod: f32,
    /// Border colour used when an address mode is [`AddressMode::Border`].
    pub border: SamplerBorder,
}

impl Default for SamplerDescEx {
    fn default() -> Self {
        Self::from_legacy(&SamplerDesc::linear_wrap())
    }
}

impl From<&SamplerDesc> for SamplerDescEx {
    fn from(desc: &SamplerDesc) -> Self {
        Self::from_legacy(desc)
    }
}

impl From<&SamplerDescEx> for SamplerDescEx {
    fn from(desc: &SamplerDescEx) -> Self {
        *desc
    }
}

impl SamplerDescEx {
    /// The extended form of `desc`: both filters are `desc.filter`, the
    /// reduction is a weighted average and the border is the built-in
    /// colour. A legacy sampler and its `from_legacy` form are equal samplers
    /// and share one slot.
    pub const fn from_legacy(desc: &SamplerDesc) -> Self {
        Self {
            min_filter: desc.filter,
            mag_filter: desc.filter,
            mip_filter: desc.mip_filter,
            reduction: SamplerReduction::WeightedAverage,
            address_u: desc.address_u,
            address_v: desc.address_v,
            address_w: desc.address_w,
            mip_lod_bias: desc.mip_lod_bias,
            max_anisotropy: desc.max_anisotropy,
            compare: desc.compare,
            min_lod: desc.min_lod,
            max_lod: desc.max_lod,
            border: match desc.border_color {
                BorderColor::TransparentBlack => SamplerBorder::TransparentBlack,
                BorderColor::OpaqueBlack => SamplerBorder::OpaqueBlack,
                BorderColor::OpaqueWhite => SamplerBorder::OpaqueWhite,
            },
        }
    }

    /// The same sampler with `min_filter`.
    pub const fn with_min_filter(mut self, filter: Filter) -> Self {
        self.min_filter = filter;
        self
    }

    /// The same sampler with `mag_filter`.
    pub const fn with_mag_filter(mut self, filter: Filter) -> Self {
        self.mag_filter = filter;
        self
    }

    /// The same sampler with `reduction`.
    pub const fn with_reduction(mut self, reduction: SamplerReduction) -> Self {
        self.reduction = reduction;
        self
    }

    /// The same sampler with `border`.
    pub const fn with_border(mut self, border: SamplerBorder) -> Self {
        self.border = border;
        self
    }

    /// This description with its border canonicalised
    /// ([`SamplerBorder::canonical`]); the form a host keys its sampler slots
    /// by (RFC 0012 section 15).
    pub fn canonical(&self) -> Self {
        Self {
            border: self.border.canonical(),
            ..*self
        }
    }

    /// The legacy description of this sampler, when it has one: `Some`
    /// exactly when `min_filter == mag_filter`, the reduction is
    /// [`WeightedAverage`](SamplerReduction::WeightedAverage) and the border
    /// is a built-in colour after canonicalisation.
    pub fn to_legacy(&self) -> Option<SamplerDesc> {
        if self.min_filter != self.mag_filter || self.reduction != SamplerReduction::WeightedAverage
        {
            return None;
        }
        let border_color = match self.border.canonical() {
            SamplerBorder::TransparentBlack => BorderColor::TransparentBlack,
            SamplerBorder::OpaqueBlack => BorderColor::OpaqueBlack,
            SamplerBorder::OpaqueWhite => BorderColor::OpaqueWhite,
            SamplerBorder::CustomFloat(_) => return None,
        };
        Some(SamplerDesc {
            filter: self.min_filter,
            mip_filter: self.mip_filter,
            address_u: self.address_u,
            address_v: self.address_v,
            address_w: self.address_w,
            mip_lod_bias: self.mip_lod_bias,
            max_anisotropy: self.max_anisotropy,
            compare: self.compare,
            min_lod: self.min_lod,
            max_lod: self.max_lod,
            border_color,
        })
    }

    /// The device-free rows both hosts share (RFC 0012 section 14, P1 and
    /// P2), in this order:
    ///
    /// - a `Min` or `Max` reduction with a `compare` is
    ///   `InvalidArgument("sampler reduction with compare")`: D3D12's filter
    ///   enum encodes comparison as a reduction type, so the combination
    ///   cannot be expressed;
    /// - a custom border component that is NaN or infinite is
    ///   `InvalidArgument("sampler border colour")`.
    pub fn check(&self) -> GpuResult<()> {
        if self.reduction != SamplerReduction::WeightedAverage && self.compare.is_some() {
            return Err(GpuError::InvalidArgument("sampler reduction with compare"));
        }
        if let SamplerBorder::CustomFloat(bits) = self.border {
            if bits.iter().any(|&bits| !f32::from_bits(bits).is_finite()) {
                return Err(GpuError::InvalidArgument("sampler border colour"));
            }
        }
        Ok(())
    }
}

/// A contiguous run of slots in one heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DescriptorRange {
    /// The heap the slots live in.
    pub heap: DescriptorHeapId,
    /// First slot.
    pub first: u32,
    /// Number of slots.
    pub count: u32,
}

impl DescriptorRange {
    /// A range of `count` slots starting at `first`.
    pub const fn new(heap: DescriptorHeapId, first: u32, count: u32) -> Self {
        Self { heap, first, count }
    }

    /// The exclusive end slot, saturating instead of wrapping.
    pub const fn end(&self) -> u32 {
        self.first.saturating_add(self.count)
    }

    /// Whether the range is empty.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// A copy between two equally sized descriptor runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DescriptorCopy {
    /// Where the descriptors are written.
    pub dst: DescriptorRange,
    /// Where they are read from.
    pub src: DescriptorRange,
}

impl DescriptorCopy {
    /// A copy from `src` to `dst`.
    pub const fn new(dst: DescriptorRange, src: DescriptorRange) -> Self {
        Self { dst, src }
    }

    /// Whether both sides have the same non-zero length.
    ///
    /// Hosts call this before recording anything; a mismatch is
    /// [`GpuError::InvalidArgument`].
    pub const fn is_balanced(&self) -> bool {
        self.dst.count != 0 && self.dst.count == self.src.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::DescriptorHeapId;

    #[test]
    fn ranges_and_copies_are_checked_without_a_device() {
        let heap = DescriptorHeapId::new(0, 0);
        let other = DescriptorHeapId::new(1, 0);
        let range = DescriptorRange::new(heap, 4, 3);
        assert_eq!(range.end(), 7);
        assert!(!range.is_empty());
        assert_eq!(DescriptorRange::new(heap, u32::MAX, 8).end(), u32::MAX);

        let balanced = DescriptorCopy::new(
            DescriptorRange::new(heap, 0, 3),
            DescriptorRange::new(other, 4, 3),
        );
        assert!(balanced.is_balanced());

        // A length mismatch and a zero-length copy are both refused.
        let mismatch = DescriptorCopy::new(
            DescriptorRange::new(heap, 0, 3),
            DescriptorRange::new(other, 4, 2),
        );
        assert!(!mismatch.is_balanced());
        let empty = DescriptorCopy::new(
            DescriptorRange::new(heap, 0, 0),
            DescriptorRange::new(other, 0, 0),
        );
        assert!(!empty.is_balanced());
    }

    #[test]
    fn default_sampler_is_neutral_and_explicit() {
        let sampler = SamplerDesc::default();
        assert_eq!(sampler.filter, Filter::Linear);
        assert_eq!(sampler.mip_filter, Filter::Linear);
        assert_eq!(sampler.address_u, AddressMode::Wrap);
        assert_eq!(sampler.address_w, AddressMode::Wrap);
        assert_eq!(sampler.max_anisotropy, 1);
        assert_eq!(sampler.compare, None);
        assert_eq!(sampler.min_lod, 0.0);
        assert_eq!(sampler.max_lod, f32::MAX);
        assert_eq!(sampler.border_color, BorderColor::TransparentBlack);
        assert_eq!(BorderColor::default(), BorderColor::TransparentBlack);
        assert_eq!(sampler, SamplerDesc::linear_wrap());

        assert_ne!(
            SamplerDesc {
                mip_filter: Filter::Nearest,
                ..sampler
            },
            sampler
        );
        assert_ne!(
            SamplerDesc {
                compare: Some(CompareOp::LessEqual),
                ..sampler
            },
            sampler
        );
        assert_ne!(
            SamplerDesc {
                border_color: BorderColor::OpaqueWhite,
                ..sampler
            },
            sampler
        );
    }

    #[test]
    fn buffer_views_distinguish_raw_and_structured() {
        let raw = BufferView::raw(0x1000, 64);
        assert_eq!(raw.stride, 0);
        assert_eq!(raw.format, None);
        let structured = BufferView::structured(0x2000, 256, 16);
        assert_eq!(structured.stride, 16);
        assert_eq!(structured.address, 0x2000);
        assert_ne!(raw, structured);
    }

    #[test]
    fn a_heap_is_homogeneous() {
        let heap = DescriptorHeapDesc::new(DescriptorKind::Sampler, 8);
        assert!(heap.shader_visible);
        assert_eq!(heap.count, 8);
        assert!(heap.kind.is_sampler());
        assert!(!DescriptorKind::ShaderResourceView.is_sampler());

        let descriptor = Descriptor::Sampler(SamplerDesc::linear_wrap());
        assert!(matches!(descriptor, Descriptor::Sampler(_)));
        let storage = Descriptor::StorageTexture(TextureViewId::new(0, 0));
        assert!(matches!(storage, Descriptor::StorageTexture(_)));
    }

    #[test]
    fn check_typed_enforces_rfc_0012_rows_5_to_9_in_exact_order() {
        let view = |address, size, format| BufferView {
            format: Some(format),
            ..BufferView::raw(address, size)
        };
        // Untyped view: rows 5-9 do not apply.
        assert_eq!(
            BufferView::raw(0, u64::MAX).check_typed(DescriptorKind::ConstantBufferView),
            Ok(())
        );
        // Valid typed views in SRV and UAV heaps (including size 0 and
        // element-aligned sub-4-byte formats).
        for kind in [
            DescriptorKind::ShaderResourceView,
            DescriptorKind::UnorderedAccessView,
        ] {
            assert_eq!(view(0x1000, 64, Format::R32Float).check_typed(kind), Ok(()));
            assert_eq!(view(0x1000, 0, Format::R8Unorm).check_typed(kind), Ok(()));
            assert_eq!(view(0x1001, 1, Format::R8Uint).check_typed(kind), Ok(()));
            assert_eq!(view(0x1002, 2, Format::R16Uint).check_typed(kind), Ok(()));
            assert_eq!(
                view(0x1000, u64::from(u32::MAX) * 16, Format::R32G32B32A32Float).check_typed(kind),
                Ok(())
            );
            assert_eq!(
                view((1u64 << 47) - 16, 16, Format::R32G32B32A32Float).check_typed(kind),
                Ok(())
            );
            assert_eq!(
                view(0xFFFF_8000_0000_0000, 16, Format::R32G32B32A32Float).check_typed(kind),
                Ok(())
            );
            assert_eq!(
                view(0xFFFF_FFFF_FFFF_FFF0, 16, Format::R32G32B32A32Float).check_typed(kind),
                Ok(())
            );
        }
        // VA-hole and out-of-half ranges are rejected as above 48 bits.
        for bad in [
            view(1u64 << 47, 16, Format::R32G32B32A32Float),
            view((1u64 << 47) - 16, 32, Format::R32G32B32A32Float),
            view((1u64 << 48) - 16, 16, Format::R32G32B32A32Float),
            view(0xFFFF_7FFF_FFFF_FFF0, 16, Format::R32G32B32A32Float),
            view(0xFFFF_FFFF_FFFF_FFF0, 32, Format::R32G32B32A32Float),
        ] {
            assert_eq!(
                bad.check_typed(DescriptorKind::ShaderResourceView),
                Err(GpuError::Unsupported("buffer address above 48 bits"))
            );
        }
        // Row 5 beats row 6, 7, 8, 9.
        assert_eq!(
            view(1u64 << 48, u64::MAX, Format::Bc1Unorm)
                .check_typed(DescriptorKind::ConstantBufferView),
            Err(GpuError::InvalidArgument("typed constant buffer view"))
        );
        // Row 6 beats row 7, 8, 9.
        assert_eq!(
            view(1u64 << 48, 3, Format::D32Float).check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::Unsupported("typed buffer view format"))
        );
        // Row 7 beats row 8, 9.
        assert_eq!(
            view(
                (1u64 << 48) + 4,
                u64::from(u32::MAX) * 8 + 4,
                Format::R32G32Float
            )
            .check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::InvalidArgument("typed buffer view size"))
        );
        // Row 8 beats row 9 across all texel widths (2, 4, 8, and 16 bytes).
        assert_eq!(
            view((1u64 << 48) + 1, 2, Format::R16Uint)
                .check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::InvalidArgument("typed buffer view alignment"))
        );
        assert_eq!(
            view((1u64 << 48) + 2, 4, Format::R32Float)
                .check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::InvalidArgument("typed buffer view alignment"))
        );
        assert_eq!(
            view(
                (1u64 << 48) + 4,
                (u64::from(u32::MAX) + 1) * 8,
                Format::R32G32Float
            )
            .check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::InvalidArgument("typed buffer view alignment"))
        );
        assert_eq!(
            view(0x1008, 16, Format::R32G32B32A32Float)
                .check_typed(DescriptorKind::UnorderedAccessView),
            Err(GpuError::InvalidArgument("typed buffer view alignment"))
        );
        // Row 9a (buffer view size) beats row 9b (48-bit address).
        assert_eq!(
            view(1u64 << 48, (u64::from(u32::MAX) + 1) * 4, Format::R32Uint)
                .check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::Unsupported("buffer view size"))
        );
        assert_eq!(
            view(1u64 << 48, 16, Format::R32Uint).check_typed(DescriptorKind::ShaderResourceView),
            Err(GpuError::Unsupported("buffer address above 48 bits"))
        );
    }
}

/// The slots of a host's fixed bindless set that hold one texture view: the
/// indexes a shader reads out of the view's descriptor records. Answered by
/// [`HostGpu::texture_view_slots`](crate::HostGpu::texture_view_slots).
///
/// A field is `None` while the view holds no slot of that array. The three
/// are independent: one view can hold all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureViewSlots {
    /// Index into the sampled-image array (word 0 of a shader resource
    /// view's record).
    pub sampled: Option<u32>,
    /// Index into the storage-image array (word 0 of an unordered access
    /// view's record).
    pub storage: Option<u32>,
    /// A second index into the storage-image array, through which 64-bit
    /// atomics reach an `R32G32Uint` view (word 7 of its record).
    pub storage_atomic64: Option<u32>,
}
