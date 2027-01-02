//! V5 (#177): `HostGpu` descriptor heaps on `VkHost` (G1 of the VkHost epic
//! #145), with no Vulkan call in it, so every rule is unit-tested without a
//! device. `records.rs` is the Vulkan half.
//!
//! A heap is plain addressable memory holding console records (RFC 0008
//! section 4), not `VK_EXT_descriptor_buffer`: a shader-visible heap is one
//! upload buffer the host writes through its persistent mapping, and a
//! staging heap is a CPU array, used only as a copy source. A slot of a CBV,
//! SRV or UAV heap is a 32-byte record and a slot of a sampler heap a 16-byte
//! one, the console's strides (RFC 0004 section 1):
//!
//! - a buffer view is a V# ([`buffer_record`]): word 0 the address bits 31:0,
//!   word 1 bits 47:32 with the 14-bit `stride` in bits 29:16 (texel bytes for
//!   a typed view), word 2 `NUM_RECORDS` (the byte size when `stride == 0`,
//!   `size / stride` when structured, or `size / texel_bytes` when typed),
//!   word 3 (`OOB_SELECT = 0`, plus `RESOURCE_LEVEL = 1`, `FORMAT` code and
//!   `DST_SEL` `0xFAC`/`0x3AC` when typed) and bytes 16-31 zero. An unaligned
//!   address, a non-multiple structured or typed size, a stride above 14 bits,
//!   an address above 48 bits, a record/byte/texel count above `u32::MAX`, and
//!   an unsupported typed view format are refused by name;
//! - a buffer view with a counter ([`counted_buffer_record`]) is the same
//!   record with the counter's address in words 4 (bits 31:0) and 5 (bits
//!   63:32, so an address of the upper canonical half is stored whole), words
//!   6-7 zero. Words 4-7 of a buffer record are otherwise zero,
//!   so words 4-5 of any buffer record read as the counter's address or 0.
//!   They belong to that address: a T# uses all eight words, so only buffer
//!   records have them free;
//! - a texture view in an SRV or UAV heap is a translated T#
//!   ([`texture_record`]): word 0 is the view's RFC 0005 image slot
//!   (`Descriptor::Texture` in an SRV heap) or storage-image slot
//!   (`Descriptor::StorageTexture`, or `Descriptor::Texture` in a UAV heap),
//!   words 1-3 its extent, resource level, identity swizzle and 2D type,
//!   `FORMAT` 0 (the view's format is authoritative and no shader reads the
//!   field), words 4-7 zero;
//! - a sampler is a translated S# ([`sampler_record`]): word 0 its RFC 0005
//!   sampler slot, words 1-3 zero. The record keeps one use of the slot, so
//!   the slot outlives every record that names it.
//!
//! [`check_heap`], [`check_write`] and [`check_copies`] are `MockHost`'s rows
//! in its order and categories, run before anything changes; VkHost's own
//! rows follow in the Vulkan half. [`Heap::resolve`] is the mock's
//! `set_descriptor_table` row for one range (bounds, visibility, unwritten
//! slots) and answers the range's address, `heap address + first * stride`,
//! which RFC 0008 section 2.1 puts in the table's `uvec2`. [`Heaps`] mints
//! the ids and retires a destroyed heap's memory against the last
//! submission, like a root signature.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard};

use gantry_host_api::descriptor::{
    AddressMode, BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind,
    DescriptorRange, Filter, SamplerDescEx,
};
use gantry_host_api::handle::DescriptorHeapTag;
use gantry_host_api::resource::{Format, TextureAspect, TextureUsage, TextureViewDimension};
use gantry_host_api::{DescriptorHeapId, GpuError, GpuResult, TextureViewId};

use super::commands::Registry;
use crate::texture;

/// The record of a CBV, SRV or UAV slot: a V# or a T#.
pub(crate) const VIEW_STRIDE: u32 = 32;
/// The record of a sampler slot: an S#.
pub(crate) const SAMPLER_STRIDE: u32 = 16;
/// The largest heap, in slots of either kind: 2^22 = 4,194,304, a safety
/// bound and not a device limit (RFC 0013 section 17.1). A heap is one
/// buffer, so the device's largest buffer bounds it first on a device with
/// less ([`max_heap_slots`]); this is what stops a caller from asking a
/// device with a 4 GiB buffer limit for 4 GiB of records. The bound keeps a
/// full heap of 32-byte records at 128 MiB, the host's per-slot shadow
/// (`Heap::records`, a few dozen bytes a slot) in the low hundreds of
/// megabytes, and clear of the two `u32` widths that are real limits: the
/// heap root's size word and a V#'s `NUM_RECORDS` hold at most 2^32 - 1
/// bytes, which is 2^27 - 1 records of 32 bytes. 3.4 times the 1,245,184
/// slots a console-class heap needs, and above D3D12's 1,000,000.
pub(crate) const MAX_HEAP_SLOTS: u32 = 1 << 22;
// A full heap's byte size is the heap root's `u32` size word (RFC 0013
// section 6.2) and the guard's `u32` operand (`emit_stage/heap.rs`), so the
// bound and the stride must keep it within `u32`, with the 32-bit byte offset
// a console program computes (`index << 5`) as exact as the heap.
const _: () = assert!(MAX_HEAP_SLOTS as u64 * VIEW_STRIDE as u64 <= u32::MAX as u64);
/// A T#'s extent fields hold `n - 1` in 14 bits (RFC 0005 section 4.4).
pub(crate) const T_SHARP_MAX_EXTENT: u32 = 1 << 14;

/// The record size of a heap of `kind`.
pub(crate) fn stride(kind: DescriptorKind) -> u32 {
    if kind.is_sampler() {
        SAMPLER_STRIDE
    } else {
        VIEW_STRIDE
    }
}

/// `Features::max_descriptor_heap_size`: [`MAX_HEAP_SLOTS`], or fewer when
/// the 32-byte records of a full heap would not fit the largest buffer. A
/// sampler heap's 16-byte records are half the bytes, so the same count
/// always fits.
pub(crate) fn max_heap_slots(max_buffer_bytes: u64) -> u32 {
    (max_buffer_bytes / u64::from(VIEW_STRIDE)).min(u64::from(MAX_HEAP_SLOTS)) as u32
}

/// What a record names besides its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Names {
    /// A V#: nothing the host owns.
    Buffer,
    /// A T#: the view whose RFC 0005 image slot is word 0. The slot is the
    /// view's, so a table that reads the record needs the view alive.
    Texture(TextureViewId),
    /// An S#: one use of the RFC 0005 sampler slot in word 0, which the
    /// record keeps until it is overwritten or its heap is destroyed.
    Sampler,
}

/// One written slot: its words (the first `stride / 4` are the record) and
/// what they name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub(crate) words: [u32; 8],
    pub(crate) names: Names,
}

impl Record {
    /// The sampler slot whose use this record keeps, for an S#.
    pub(crate) fn sampler_slot(&self) -> Option<u32> {
        (self.names == Names::Sampler).then_some(self.words[0])
    }
}

/// Table 47 `BUF_FMT` code and `has_alpha` for the 39 buffer-capable formats
/// (RFC 0012 sections 7.4 and 10), or `None` for the 25 refused formats.
pub(crate) const fn typed_buffer_format(format: Format) -> Option<(u32, bool)> {
    Some(match format {
        Format::R8Unorm => (1, false),
        Format::R8Snorm => (2, false),
        Format::R8Uint => (5, false),
        Format::R8Sint => (6, false),
        Format::R16Unorm => (7, false),
        Format::R16Snorm => (8, false),
        Format::R16Uint => (11, false),
        Format::R16Sint => (12, false),
        Format::R16Float => (13, false),
        Format::R8G8Unorm => (14, false),
        Format::R8G8Snorm => (15, false),
        Format::R8G8Uint => (18, false),
        Format::R8G8Sint => (19, false),
        Format::R32Uint => (20, false),
        Format::R32Sint => (21, false),
        Format::R32Float => (22, false),
        Format::R16G16Unorm => (23, false),
        Format::R16G16Snorm => (24, false),
        Format::R16G16Uint => (27, false),
        Format::R16G16Sint => (28, false),
        Format::R16G16Float => (29, false),
        Format::R11G11B10Float => (36, false),
        Format::R10G10B10A2Unorm => (50, true),
        Format::R10G10B10A2Uint => (54, true),
        Format::R8G8B8A8Unorm => (56, true),
        Format::R8G8B8A8Snorm => (57, true),
        Format::R8G8B8A8Uint => (60, true),
        Format::R8G8B8A8Sint => (61, true),
        Format::R32G32Uint => (62, false),
        Format::R32G32Sint => (63, false),
        Format::R32G32Float => (64, false),
        Format::R16G16B16A16Unorm => (65, true),
        Format::R16G16B16A16Snorm => (66, true),
        Format::R16G16B16A16Uint => (69, true),
        Format::R16G16B16A16Sint => (70, true),
        Format::R16G16B16A16Float => (71, true),
        Format::R32G32B32Float => (74, false),
        Format::R32G32B32A32Uint => (75, true),
        Format::R32G32B32A32Sint => (76, true),
        Format::R32G32B32A32Float => (77, true),
        Format::R8G8B8A8UnormSrgb
        | Format::B8G8R8A8Unorm
        | Format::B8G8R8A8UnormSrgb
        | Format::A8Unorm
        | Format::R9G9B9E5Ufloat
        | Format::B5G6R5Unorm
        | Format::B5G5R5A1Unorm
        | Format::Bc1Unorm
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
        | Format::D16Unorm
        | Format::D24UnormS8Uint
        | Format::D32Float
        | Format::D32FloatS8Uint
        | _ => return None,
    })
}

/// `MockHost`'s rows for a buffer view (optionally counted) in a heap of
/// `kind`, in its exact check order.
pub(crate) fn check_buffer_view_mock(
    view: &BufferView,
    counter_address: Option<u64>,
    kind: DescriptorKind,
) -> GpuResult<()> {
    if view.stride != 0 && view.format.is_some() {
        return Err(GpuError::InvalidArgument(
            "structured buffer view cannot have a format",
        ));
    }
    if view.stride != 0 && view.size % u64::from(view.stride) != 0 {
        return Err(GpuError::InvalidArgument("structured buffer view size"));
    }
    if view.format.is_none() && view.address % 4 != 0 {
        return Err(GpuError::InvalidArgument("buffer view alignment"));
    }
    view.check_typed(kind)?;
    if let Some(counter_address) = counter_address {
        BufferView::check_counter_address(counter_address)?;
    }
    Ok(())
}

/// Encode a buffer view (optionally counted) whose `MockHost` checks
/// ([`check_buffer_view_mock`]) have already passed, running only the
/// remaining `VkHost`-specific checks (RFC 0008 section 7.3, RFC 0012 sections
/// 8 and 10).
pub(crate) fn encode_checked_buffer_record(
    view: &BufferView,
    counter_address: Option<u64>,
) -> GpuResult<Record> {
    let mut record = if let Some(format) = view.format {
        let (code, has_alpha) =
            typed_buffer_format(format).ok_or(GpuError::Unsupported("typed buffer view format"))?;
        let texel = format
            .buffer_texel_bytes()
            .ok_or(GpuError::Unsupported("typed buffer view format"))?;
        let records = (view.size / u64::from(texel)) as u32;
        let dst_sel = if has_alpha { 0xFAC } else { 0x3AC };
        Record {
            words: [
                view.address as u32,
                ((view.address >> 32) as u32 & 0xFFFF) | (texel << 16),
                records,
                0x0100_0000 | (code << 12) | dst_sel,
                0,
                0,
                0,
                0,
            ],
            names: Names::Buffer,
        }
    } else {
        if !BufferView::is_canonical_48bit_range(view.address, view.size) {
            return Err(GpuError::Unsupported("buffer address above 48 bits"));
        }
        if view.stride > 0x3FFF {
            return Err(GpuError::Unsupported("structured buffer stride"));
        }
        let count = if view.stride != 0 {
            view.size / u64::from(view.stride)
        } else {
            view.size
        };
        let records =
            u32::try_from(count).map_err(|_| GpuError::Unsupported("buffer view size"))?;
        Record {
            words: [
                view.address as u32,
                // Bits 47:32, and the 14-bit stride in bits 29:16.
                ((view.address >> 32) as u32 & 0xFFFF) | (view.stride << 16),
                records,
                0,
                0,
                0,
                0,
                0,
            ],
            names: Names::Buffer,
        }
    };
    if let Some(counter_address) = counter_address {
        record.words[4] = counter_address as u32;
        record.words[5] = (counter_address >> 32) as u32;
    }
    Ok(record)
}

/// VkHost's rows for a buffer view in a heap of `kind` (RFC 0008 section 7.3,
/// RFC 0012 sections 8 and 10), then its V#.
#[cfg(test)]
pub(crate) fn buffer_record(view: &BufferView, kind: DescriptorKind) -> GpuResult<Record> {
    check_buffer_view_mock(view, None, kind)?;
    encode_checked_buffer_record(view, None)
}

/// [`buffer_record`] with the address of the view's counter in words 4 and 5
/// (the module doc has the layout). A record written without a counter is
/// [`buffer_record`]'s own, whose words 4-7 are zero, so writing over a
/// counted slot leaves no address behind.
#[cfg(test)]
pub(crate) fn counted_buffer_record(
    view: &BufferView,
    counter_address: u64,
    kind: DescriptorKind,
) -> GpuResult<Record> {
    BufferView::check_counter_address(counter_address)?;
    let mut record = buffer_record(view, kind)?;
    record.words[4] = counter_address as u32;
    record.words[5] = (counter_address >> 32) as u32;
    Ok(record)
}

/// VkHost's row for a T#'s extent: each edge must fit the 14-bit `n - 1`
/// fields. Checked before the view takes an image slot.
pub(crate) fn check_texture_extent(width: u32, height: u32, depth: u32) -> GpuResult<()> {
    if width == 0
        || height == 0
        || depth == 0
        || width > T_SHARP_MAX_EXTENT
        || height > T_SHARP_MAX_EXTENT
        || depth > T_SHARP_MAX_EXTENT
    {
        return Err(GpuError::Unsupported("texture descriptor extent"));
    }
    Ok(())
}

/// The translated T# of `view` in image `slot`, `width` x `height` texels
/// (the view's mip, which [`check_texture_extent`] accepted).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn texture_record(view: TextureViewId, slot: u32, width: u32, height: u32) -> Record {
    texture_record_shaped(view, slot, TextureViewDimension::D2, width, height, 1)
}

/// The translated T# of `view` in image `slot` for `dimension`, with
/// `width` x `height` x `depth_or_layers` texels/layers and `FORMAT = 0`.
pub(crate) fn texture_record_shaped(
    view: TextureViewId,
    slot: u32,
    dimension: TextureViewDimension,
    width: u32,
    height: u32,
    depth_or_layers: u32,
) -> Record {
    texture_record_shaped_formatted(view, slot, dimension, 0, width, height, depth_or_layers)
}

/// The translated T# of `view` in image `slot` for `dimension`, with explicit
/// `format_field` in `SQ_IMG_RSRC_WORD1[28:20]` (`0` for float/unorm views,
/// `FORMAT_R32_UINT` for `R32Uint` storage views).
pub(crate) fn texture_record_shaped_formatted(
    view: TextureViewId,
    slot: u32,
    dimension: TextureViewDimension,
    format_field: u32,
    width: u32,
    height: u32,
    depth_or_layers: u32,
) -> Record {
    let rsrc_type = match dimension {
        TextureViewDimension::D1 => 8,
        TextureViewDimension::D2 => 9,
        TextureViewDimension::D3 => 10,
        TextureViewDimension::Cube => 11,
        TextureViewDimension::D1Array => 12,
        TextureViewDimension::D2Array | TextureViewDimension::CubeArray => 13,
    };
    Record {
        words: texture::image_words_shaped(
            slot,
            format_field,
            rsrc_type,
            width,
            height,
            depth_or_layers,
        ),
        names: Names::Texture(view),
    }
}

/// S# `word 1` bit 0: set when a sampler is not integer/stencil-compatible
/// (any `AddressMode::Border`, `Filter::Linear`, `max_anisotropy > 1`, or
/// `compare.is_some()`), so typed `%uint`/`%int` image branches return zero
/// instead of sampling with float-only sampler state.
pub(crate) const SAMPLER_FLOAT_ONLY: u32 = 1;

/// Whether `desc` uses sampler state that cannot be paired with integer or
/// stencil views (float border colors, linear filtering, anisotropy > 1, or
/// depth comparison).
pub(crate) fn sampler_is_float_only(desc: &SamplerDescEx) -> bool {
    matches!(desc.min_filter, Filter::Linear)
        || matches!(desc.mag_filter, Filter::Linear)
        || matches!(desc.mip_filter, Filter::Linear)
        || [desc.address_u, desc.address_v, desc.address_w].contains(&AddressMode::Border)
        || desc.max_anisotropy > 1
        || desc.compare.is_some()
}

/// The translated S# of the sampler in `slot`: words 1-3 are zero, because
/// VkHost builds it from a `SamplerDesc` and has no title words to keep (RFC
/// 0008 section 4).
#[cfg(test)]
pub(crate) fn sampler_record(slot: u32) -> Record {
    Record {
        words: [slot, 0, 0, 0, 0, 0, 0, 0],
        names: Names::Sampler,
    }
}

/// The translated S# for `desc` in `slot`: word 0 is the binding-1 slot and
/// word 1 carries [`SAMPLER_FLOAT_ONLY`] in bit 0 when [`sampler_is_float_only`].
pub(crate) fn sampler_record_for(slot: u32, desc: &SamplerDescEx) -> Record {
    let word1 = if sampler_is_float_only(desc) {
        SAMPLER_FLOAT_ONLY
    } else {
        0
    };
    Record {
        words: [slot, word1, 0, 0, 0, 0, 0, 0],
        names: Names::Sampler,
    }
}

/// `MockHost`'s `create_descriptor_heap` rows. `max_slots` is
/// `Features::max_descriptor_heap_size`.
pub(crate) fn check_heap(desc: &DescriptorHeapDesc, max_slots: u32) -> GpuResult<()> {
    if desc.count == 0 {
        return Err(GpuError::InvalidArgument("empty descriptor heap"));
    }
    if desc.count > max_slots {
        return Err(GpuError::OutOfMemory);
    }
    Ok(())
}

/// `MockHost`'s bounds check for a descriptor write run.
pub(crate) fn check_run_bounds<B>(heap: &Heap<B>, first: u32, count: usize) -> GpuResult<()> {
    let end = u32::try_from(count)
        .ok()
        .and_then(|count| first.checked_add(count))
        .ok_or(GpuError::OutOfRange)?;
    if end > heap.desc.count {
        return Err(GpuError::OutOfRange);
    }
    Ok(())
}

/// `MockHost`'s descriptor-kind check against a heap of `kind`.
pub(crate) fn check_descriptor_kind(
    kind: DescriptorKind,
    descriptor: &Descriptor,
) -> GpuResult<()> {
    let matches = match descriptor {
        Descriptor::Sampler(_) | Descriptor::SamplerEx(_) => kind == DescriptorKind::Sampler,
        Descriptor::Buffer(_) | Descriptor::CountedBuffer { .. } => matches!(
            kind,
            DescriptorKind::ConstantBufferView
                | DescriptorKind::ShaderResourceView
                | DescriptorKind::UnorderedAccessView
        ),
        Descriptor::Texture(_) | Descriptor::StorageTexture(_) => matches!(
            kind,
            DescriptorKind::ShaderResourceView | DescriptorKind::UnorderedAccessView
        ),
        _ => false,
    };
    if !matches {
        return Err(GpuError::InvalidArgument("descriptor kind mismatch"));
    }
    Ok(())
}

/// `MockHost`'s usage, aspect, and sRGB checks for a texture view descriptor.
pub(crate) fn check_texture_view_mock(
    kind: DescriptorKind,
    is_storage: bool,
    usage: TextureUsage,
    format: Format,
    aspect: TextureAspect,
) -> GpuResult<()> {
    let storage = is_storage || kind == DescriptorKind::UnorderedAccessView;
    if storage {
        if !usage.unordered_access {
            return Err(GpuError::InvalidArgument(
                "texture is not an unordered access",
            ));
        }
        if aspect == TextureAspect::Stencil {
            return Err(GpuError::InvalidArgument(
                "storage texture view cannot name stencil aspect",
            ));
        }
        if format.is_srgb() {
            return Err(GpuError::InvalidArgument("storage view in an sRGB format"));
        }
    } else if kind == DescriptorKind::ShaderResourceView && !usage.sampled {
        return Err(GpuError::InvalidArgument(
            "texture is not a shader resource",
        ));
    }
    Ok(())
}

/// `MockHost`'s `write_descriptors` rows for the whole run: its end
/// (`OutOfRange` when it wraps or leaves the heap), then each descriptor in
/// order: its kind against the heap's, and for a texture view the view
/// (`view` answers its texture's usage and its own format, or
/// `InvalidHandle`), the usage the heap's kind needs and, for a storage
/// record, that the view's format is not sRGB (a UAV has no sRGB format, as
/// on D3D12: write through the linear partner's view).
#[cfg(test)]
pub(crate) fn check_write<B>(
    heap: &Heap<B>,
    first: u32,
    descriptors: &[Descriptor],
    view: impl Fn(TextureViewId) -> GpuResult<(TextureUsage, Format, TextureAspect)>,
) -> GpuResult<()> {
    check_run_bounds(heap, first, descriptors.len())?;
    let kind = heap.desc.kind;
    for descriptor in descriptors {
        check_descriptor_kind(kind, descriptor)?;
        match descriptor {
            Descriptor::Buffer(view) => check_buffer_view_mock(view, None, kind)?,
            Descriptor::CountedBuffer {
                view,
                counter_address,
            } => check_buffer_view_mock(view, Some(*counter_address), kind)?,
            Descriptor::Texture(id) => {
                let (usage, format, aspect) = view(*id)?;
                check_texture_view_mock(kind, false, usage, format, aspect)?;
            }
            Descriptor::StorageTexture(id) => {
                let (usage, format, aspect) = view(*id)?;
                check_texture_view_mock(kind, true, usage, format, aspect)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Run [`check_write`] for every run in `runs` before anything changes. When
/// `check_empty` is `false`, empty runs are skipped.
#[cfg(test)]
pub(crate) fn check_write_runs<B>(
    heap: &Heap<B>,
    runs: &[(u32, &[Descriptor])],
    check_empty: bool,
    view: impl Fn(TextureViewId) -> GpuResult<(TextureUsage, Format, TextureAspect)>,
) -> GpuResult<()> {
    for &(first, descriptors) in runs {
        if !check_empty && descriptors.is_empty() {
            continue;
        }
        check_write(heap, first, descriptors, &view)?;
    }
    Ok(())
}

/// `MockHost`'s `copy_descriptors` rows, for every copy before any is
/// applied, so a refused batch changes nothing: balanced lengths, the source
/// heap and range, the destination heap and range, and equal kinds.
pub(crate) fn check_copies<B>(heaps: &Heaps<B>, copies: &[DescriptorCopy]) -> GpuResult<()> {
    for copy in copies {
        if !copy.is_balanced() {
            return Err(GpuError::InvalidArgument("descriptor copy length mismatch"));
        }
        let src = heaps.get(copy.src.heap)?;
        if copy.src.end() > src.desc.count {
            return Err(GpuError::OutOfRange);
        }
        let dst = heaps.get(copy.dst.heap)?;
        if copy.dst.end() > dst.desc.count {
            return Err(GpuError::OutOfRange);
        }
        if dst.desc.kind != src.desc.kind {
            return Err(GpuError::InvalidArgument("descriptor copy kind mismatch"));
        }
    }
    Ok(())
}

/// Slots to a record block. A writer that does not exclude every other heap
/// call holds whole blocks ([`super::heap_blocks`]).
pub(crate) const RECORD_BLOCK: usize = 1024;

/// Per-block record storage and slot summary counts maintained on every write
/// under the block's write lock.
pub(crate) struct BlockData {
    pub(crate) records: Box<[Option<Record>]>,
    /// Number of `None` (unwritten) slots in `records`.
    pub(crate) unwritten: usize,
    /// Number of non-buffer (`Names::Texture` or `Names::Sampler`) slots in
    /// `records`.
    pub(crate) non_buffer_count: usize,
}

impl BlockData {
    fn new(slots: usize) -> Self {
        Self {
            records: vec![None; slots].into_boxed_slice(),
            unwritten: slots,
            non_buffer_count: 0,
        }
    }

    #[inline]
    pub(crate) fn replace_slot(&mut self, index: usize, new: Option<Record>) -> Option<Record> {
        let old = std::mem::replace(&mut self.records[index], new);
        self.update_counts(old, new);
        old
    }

    #[inline]
    pub(crate) fn update_counts(&mut self, old: Option<Record>, new: Option<Record>) {
        match old {
            None => self.unwritten -= 1,
            Some(record) if record.names != Names::Buffer => self.non_buffer_count -= 1,
            Some(_) => {}
        }
        match new {
            None => self.unwritten += 1,
            Some(record) if record.names != Names::Buffer => self.non_buffer_count += 1,
            Some(_) => {}
        }
    }
}

/// The records of one block of slots, paired with the
/// `TextureTable::destroy_epoch()` (`0` = unvalidated/invalidated) at which
/// every texture view in the block was confirmed live (`validated_tex_epoch`),
/// or at which a scan outside a partial slice already observed a dead texture
/// view (`unpromotable_tex_epoch`) so repeated partial scans avoid rescanning
/// the rest of the block until the epoch advances or the block is mutated.
pub(crate) struct RecordBlock {
    pub(crate) data: RwLock<BlockData>,
    pub(crate) validated_tex_epoch: AtomicU64,
    pub(crate) unpromotable_tex_epoch: AtomicU64,
}

impl RecordBlock {
    fn new(slots: usize) -> Self {
        Self {
            data: RwLock::new(BlockData::new(slots)),
            validated_tex_epoch: AtomicU64::new(0),
            unpromotable_tex_epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn read_data(&self) -> RwLockReadGuard<'_, BlockData> {
        self.data.read().unwrap_or_else(|p| p.into_inner())
    }

    #[inline]
    pub(crate) fn clear_validation(&self) {
        self.validated_tex_epoch.store(0, Ordering::Release);
        self.unpromotable_tex_epoch.store(0, Ordering::Release);
    }
}

/// The bytes of `records` as a heap of `stride` holds them, little-endian: each
/// record's first `stride / 4` words, zero where a slot is unwritten.
#[cfg(test)]
pub(crate) fn record_bytes(stride: u32, records: &[Option<Record>]) -> Vec<u8> {
    let words = (stride / 4) as usize;
    records
        .iter()
        .flat_map(|record| {
            let all = record.map_or([0; 8], |record| record.words);
            all.into_iter().take(words)
        })
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// One heap: its description, its device memory and address (a staging heap
/// has neither), and each slot's record.
pub(crate) struct Heap<B> {
    pub(crate) desc: DescriptorHeapDesc,
    /// The upload buffer of a shader-visible heap; `None` for a staging heap,
    /// which is a CPU array (RFC 0008 section 4).
    pub(crate) memory: Option<B>,
    /// The GPU address of slot 0; 0 for a staging heap.
    pub(crate) address: u64,
    records: Box<[RecordBlock]>,
}

impl<B> Heap<B> {
    /// A heap whose every slot is unwritten.
    pub(crate) fn new(desc: DescriptorHeapDesc, memory: Option<B>, address: u64) -> Self {
        Self {
            desc,
            memory,
            address,
            records: (0..(desc.count as usize).div_ceil(RECORD_BLOCK))
                .map(|block| {
                    let slots = (desc.count as usize - block * RECORD_BLOCK).min(RECORD_BLOCK);
                    RecordBlock::new(slots)
                })
                .collect(),
        }
    }

    /// The record size of every slot.
    pub(crate) fn stride(&self) -> u32 {
        stride(self.desc.kind)
    }

    /// The bytes the heap's memory holds: `count * stride`.
    pub(crate) fn bytes_len(&self) -> u64 {
        u64::from(self.desc.count) * u64::from(self.stride())
    }

    /// The lock over block `at` of the records.
    pub(crate) fn record_block(&self, at: usize) -> &RecordBlock {
        &self.records[at]
    }

    fn read_block(&self, at: usize) -> RwLockReadGuard<'_, BlockData> {
        self.records[at].read_data()
    }

    /// Whether `each` holds for every block's part of `first..first + count`,
    /// which the caller checked. Each part is read under its block's lock, and
    /// the first that fails ends it.
    fn every(
        &self,
        first: u32,
        count: u32,
        mut each: impl FnMut(&[Option<Record>]) -> bool,
    ) -> bool {
        let (mut slot, end) = (first as usize, first as usize + count as usize);
        while slot < end {
            let block = slot / RECORD_BLOCK;
            let next = ((block + 1) * RECORD_BLOCK).min(end);
            let data = self.read_block(block);
            if !each(&data.records[slot % RECORD_BLOCK..][..next - slot]) {
                return false;
            }
            slot = next;
        }
        true
    }

    /// Slot `slot`'s record, or `None` when it is unwritten or outside.
    #[cfg(test)]
    pub(crate) fn record(&self, slot: u32) -> Option<Record> {
        (slot < self.desc.count)
            .then(|| self.records(slot, 1)[0])
            .flatten()
    }

    /// The records of `count` slots from `first`, which the caller checked.
    pub(crate) fn records(&self, first: u32, count: u32) -> Vec<Option<Record>> {
        let mut records = Vec::with_capacity(count as usize);
        self.every(first, count, |part| {
            records.extend_from_slice(part);
            true
        });
        records
    }

    /// Whether any slot in `first..first + count` holds a non-buffer record
    /// (a T# or an S#). The caller has checked `first + count <= desc.count`.
    #[cfg(test)]
    pub(crate) fn has_non_buffer(&self, first: u32, count: u32) -> bool {
        !self.every(first, count, |part| {
            part.iter()
                .flatten()
                .all(|record| record.names == Names::Buffer)
        })
    }

    /// Store `records` from slot `first`, which the caller checked, invoking
    /// `on_slot(slot, old)` for each written slot. Locks each record block
    /// once per chunk and allocates nothing.
    pub(crate) fn store_with(
        &mut self,
        first: u32,
        records: impl IntoIterator<Item = Option<Record>>,
        mut on_slot: impl FnMut(u32, Option<Record>),
    ) {
        let mut slot = first as usize;
        let mut iter = records.into_iter();
        while let Some(first_rec) = iter.next() {
            let block_idx = slot / RECORD_BLOCK;
            let block = &mut self.records[block_idx];
            block.clear_validation();
            let data = block.data.get_mut().unwrap_or_else(|p| p.into_inner());
            let in_block = slot % RECORD_BLOCK;
            let old = data.replace_slot(in_block, first_rec);
            on_slot(slot as u32, old);
            slot += 1;
            for idx in (in_block + 1)..data.records.len() {
                let Some(record) = iter.next() else {
                    return;
                };
                let old = data.replace_slot(idx, record);
                on_slot(slot as u32, old);
                slot += 1;
            }
        }
    }

    /// Store `records` from slot `first`, which the caller checked. An
    /// unwritten source slot leaves the destination unwritten (its bytes
    /// zero), as a copy of an unwritten slot does. Returns the written
    /// records this replaced, whose uses go.
    #[cfg(test)]
    pub(crate) fn store(&mut self, first: u32, records: Vec<Option<Record>>) -> Vec<Record> {
        let mut replaced = Vec::new();
        self.store_with(first, records, |_, old| {
            replaced.extend(old);
        });
        replaced
    }

    /// The bytes of `count` slots from `first` as the memory holds them
    /// ([`record_bytes`]). `first * stride` is their offset.
    #[cfg(test)]
    pub(crate) fn bytes(&self, first: u32, count: u32) -> Vec<u8> {
        record_bytes(self.stride(), &self.records(first, count))
    }

    /// Like [`resolve`](Self::resolve), validating each T#'s view inline with
    /// `check_view` without allocating a `Vec<TextureViewId>`. Defers the
    /// first view error until every slot is confirmed written so error
    /// precedence matches `resolve`.
    pub(crate) fn resolve_with(
        &self,
        range: &DescriptorRange,
        mut check_view: impl FnMut(TextureViewId) -> GpuResult<()>,
    ) -> GpuResult<u64> {
        self.resolve_with_checked(range, |query| match query {
            None => Ok(None),
            Some(view) => check_view(view).map(|()| None),
        })
    }

    /// Like [`resolve_with`](Self::resolve_with), using per-block `unwritten`,
    /// `non_buffer_count`, and `validated_tex_epoch` metadata to skip redundant
    /// scans and view checks while preserving exact error precedence:
    /// `OutOfRange` -> `shader_visible` -> unwritten -> first view error.
    ///
    /// `query(None)` is invoked only when a block holds non-buffer records and
    /// must return `Ok(Some(epoch))` (`epoch != 0`) only while the caller holds
    /// the texture table shared so no view can be destroyed concurrently;
    /// `query(Some(view))` checks that `view` is live.
    pub(crate) fn resolve_with_checked(
        &self,
        range: &DescriptorRange,
        mut query: impl FnMut(Option<TextureViewId>) -> GpuResult<Option<u64>>,
    ) -> GpuResult<u64> {
        if range.end() > self.desc.count {
            return Err(GpuError::OutOfRange);
        }
        if !self.desc.shader_visible {
            return Err(GpuError::InvalidArgument(
                "descriptor heap is not shader visible",
            ));
        }
        let mut first_view_err = None;
        let (mut slot, end) = (range.first as usize, range.end() as usize);
        let mut written = true;
        while slot < end {
            let block_idx = slot / RECORD_BLOCK;
            let next = ((block_idx + 1) * RECORD_BLOCK).min(end);
            let in_block = slot % RECORD_BLOCK;
            let count = next - slot;
            let block = &self.records[block_idx];
            let data = block.read_data();
            let block_all_written = data.unwritten == 0;
            let block_no_non_buffer = data.non_buffer_count == 0;
            if block_all_written && block_no_non_buffer {
                slot = next;
                continue;
            }
            let tex_epoch = if block_no_non_buffer {
                None
            } else {
                query(None)?
            };
            let epoch_valid = tex_epoch.is_some_and(|epoch| {
                epoch != 0 && block.validated_tex_epoch.load(Ordering::Acquire) == epoch
            });
            if block_all_written && epoch_valid {
                slot = next;
                continue;
            }
            if block_no_non_buffer || epoch_valid {
                if !data.records[in_block..][..count]
                    .iter()
                    .all(Option::is_some)
                {
                    written = false;
                    break;
                }
                slot = next;
                continue;
            }
            let mut block_view_err = None;
            let mut seen_non_buffer = 0usize;
            let part_written =
                data.records[in_block..][..count]
                    .iter()
                    .all(|record| match record {
                        None => false,
                        Some(Record {
                            names: Names::Texture(view),
                            ..
                        }) => {
                            seen_non_buffer += 1;
                            if first_view_err.is_none() && block_view_err.is_none() {
                                if let Err(err) = query(Some(*view)) {
                                    block_view_err = Some(err);
                                }
                            }
                            true
                        }
                        Some(Record { names, .. }) => {
                            if *names != Names::Buffer {
                                seen_non_buffer += 1;
                            }
                            true
                        }
                    });
            if !part_written {
                written = false;
                break;
            }
            if let Some(err) = block_view_err {
                if first_view_err.is_none() {
                    first_view_err = Some(err);
                }
            } else if let Some(epoch) = tex_epoch {
                if epoch != 0 && first_view_err.is_none() {
                    let is_full_block = in_block == 0 && count == data.records.len();
                    if is_full_block || seen_non_buffer == data.non_buffer_count {
                        block.validated_tex_epoch.store(epoch, Ordering::Release);
                    } else if block.unpromotable_tex_epoch.load(Ordering::Acquire) != epoch {
                        let mut remaining = data.non_buffer_count - seen_non_buffer;
                        let mut check_other = |slice: &[Option<Record>]| -> bool {
                            for record in slice {
                                if remaining == 0 {
                                    return true;
                                }
                                match record {
                                    Some(Record {
                                        names: Names::Texture(view),
                                        ..
                                    }) => {
                                        remaining -= 1;
                                        if query(Some(*view)).is_err() {
                                            return false;
                                        }
                                    }
                                    Some(Record { names, .. }) if *names != Names::Buffer => {
                                        remaining -= 1;
                                    }
                                    _ => {}
                                }
                            }
                            true
                        };
                        let rest_ok = check_other(&data.records[..in_block])
                            && check_other(&data.records[in_block + count..]);
                        if rest_ok {
                            block.validated_tex_epoch.store(epoch, Ordering::Release);
                        } else {
                            block.unpromotable_tex_epoch.store(epoch, Ordering::Release);
                        }
                    }
                }
            }
            slot = next;
        }
        if !written {
            return Err(GpuError::InvalidArgument("descriptor range is not written"));
        }
        if let Some(err) = first_view_err {
            return Err(err);
        }
        let offset = u64::from(range.first) * u64::from(self.stride());
        Ok(self.address + offset)
    }

    /// `MockHost`'s `set_descriptor_table` row for one range: inside the heap
    /// (`OutOfRange`), shader visible, every slot written. Answers the
    /// range's GPU address, `address + first * stride`, and the views of its
    /// T#s, which the caller checks are alive (a destroyed view lets its
    /// image slot go).
    #[cfg(test)]
    pub(crate) fn resolve(&self, range: &DescriptorRange) -> GpuResult<(u64, Vec<TextureViewId>)> {
        let mut views = Vec::new();
        let address = self.resolve_with(range, |view| {
            views.push(view);
            Ok(())
        })?;
        Ok((address, views))
    }

    /// Whether `range` still passes [`resolve`](Self::resolve)'s rows on the
    /// records it holds now, with each T#'s view `live`. Allocates nothing:
    /// a list checks every range it bound whenever it records, ends or is
    /// submitted ([`range_live`]).
    pub(crate) fn admits(
        &self,
        range: &DescriptorRange,
        live: impl Fn(TextureViewId) -> bool,
    ) -> bool {
        range.end() <= self.desc.count
            && self.desc.shader_visible
            && self.every(range.first, range.count, |records| {
                records.iter().all(|record| match record {
                    None => false,
                    Some(Record {
                        names: Names::Texture(view),
                        ..
                    }) => live(*view),
                    Some(_) => true,
                })
            })
    }

    /// The sampler slot of every S# the heap holds, one per record.
    pub(crate) fn sampler_slots(&self) -> Vec<u32> {
        let mut slots = Vec::new();
        self.every(0, self.desc.count, |records| {
            slots.extend(records.iter().flatten().filter_map(Record::sampler_slot));
            true
        });
        slots
    }
}

/// Whether a range a list's table names is still safe to run: its heap is
/// alive and its current records pass the rows `set_descriptor_table` ran
/// ([`Heap::admits`]), with `live` answering whether a T#'s view still
/// exists. The shader reads the records when the list runs, so a record
/// rewritten to a live view is simply read, while one rewritten to a view
/// that was then destroyed (whose image slot may already name another view),
/// a slot a copy emptied, or a destroyed heap makes the range dead and the
/// recording answers `InvalidHandle`.
pub(crate) fn range_live<B>(
    heaps: &Heaps<B>,
    range: &DescriptorRange,
    live: impl Fn(TextureViewId) -> bool,
) -> bool {
    heaps
        .get(range.heap)
        .is_ok_and(|heap| heap.admits(range, live))
}

/// What destroying a heap lets go.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Destroyed<B> {
    /// Its memory, to release now; `None` when a submission may still read
    /// it (it is retired against that submission) or the heap had none.
    pub(crate) memory: Option<B>,
    /// The sampler slot uses its S#s kept, which the caller retires against
    /// the last submission.
    pub(crate) samplers: Vec<u32>,
}

/// Every heap of one host, and the memory retired against a submission.
pub(crate) struct Heaps<B> {
    heaps: Registry<DescriptorHeapTag, Heap<B>>,
    retired: Vec<(u64, B)>,
    /// Minimum timeline value present in `retired`, or `u64::MAX` when empty.
    retired_min: u64,
}

impl<B> Heaps<B> {
    pub(crate) fn new() -> Self {
        Self {
            heaps: Registry::new(),
            retired: Vec::new(),
            retired_min: u64::MAX,
        }
    }

    pub(crate) fn insert(&mut self, heap: Heap<B>) -> DescriptorHeapId {
        self.heaps.insert(heap)
    }

    pub(crate) fn get(&self, id: DescriptorHeapId) -> GpuResult<&Heap<B>> {
        self.heaps.get(id)
    }

    pub(crate) fn get_mut(&mut self, id: DescriptorHeapId) -> GpuResult<&mut Heap<B>> {
        self.heaps.get_mut(id)
    }

    /// Remove `id`. Its memory is released now when the last submission
    /// (`last`, the host timeline's latest value) has `completed`, else
    /// retired against `last`: any submission so far may read it, and a list
    /// that bound it and was not submitted answers `InvalidHandle` from now
    /// on. `None` for a stale id.
    pub(crate) fn destroy(
        &mut self,
        id: DescriptorHeapId,
        last: u64,
        completed: u64,
    ) -> Option<Destroyed<B>> {
        let heap = self.heaps.remove(id)?;
        let samplers = heap.sampler_slots();
        let memory = match heap.memory {
            Some(memory) if last > completed => {
                self.retired.push((last, memory));
                if last < self.retired_min {
                    self.retired_min = last;
                }
                None
            }
            memory => memory,
        };
        Some(Destroyed { memory, samplers })
    }

    pub(crate) fn has_retired(&self) -> bool {
        !self.retired.is_empty()
    }

    /// Every retired memory whose submission is at or below `completed`.
    pub(crate) fn due(&mut self, completed: u64) -> Vec<B> {
        if self.retired.is_empty() || self.retired_min > completed {
            return Vec::new();
        }
        let mut due = Vec::new();
        let mut next_min = u64::MAX;
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].0 <= completed {
                due.push(self.retired.swap_remove(i).1);
            } else {
                next_min = next_min.min(self.retired[i].0);
                i += 1;
            }
        }
        self.retired_min = next_min;
        due
    }

    /// Every memory still held, live or retired, for the host's teardown.
    pub(crate) fn drain(&mut self) -> Vec<B> {
        self.retired_min = u64::MAX;
        let mut all: Vec<B> = self.retired.drain(..).map(|(_, memory)| memory).collect();
        all.extend(self.heaps.drain().filter_map(|heap| heap.memory));
        all
    }
}
