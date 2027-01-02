//! V5 (#177): device-free tests of `VkHost`'s descriptor heaps. The device
//! proof is `resources --vkhost`, whose table-backed dispatch reads its
//! inputs and writes its result through heap records.
//!
//! `MockHost` is the second implementation: every `create`, `write` and
//! `copy` row VkHost shares with it is run on both, case by case, and the
//! answers must be equal. VkHost's own rows are asserted by their names, the
//! records by their words, and the table addresses by value.

use std::collections::{HashMap, HashSet};

use gantry_host_api::command::{CommandListKind, DescriptorTable, SubmitDesc};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    SamplerDesc,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{RootParameter, RootSignatureDesc, TableRange};
use gantry_host_api::resource::{
    Format, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{
    CommandListId, DescriptorHeapId, GpuError, GpuResult, HostGpu, TextureViewId,
};

use super::commands::{Commands, Fences, Used};
use super::heaps::{
    buffer_record, check_copies, check_heap, check_texture_extent, check_write,
    counted_buffer_record, max_heap_slots, range_live, sampler_is_float_only, sampler_record,
    sampler_record_for, stride, texture_record, texture_record_shaped_formatted,
    typed_buffer_format, Destroyed, Heap, Heaps, Names, Record, MAX_HEAP_SLOTS, SAMPLER_FLOAT_ONLY,
    SAMPLER_STRIDE, T_SHARP_MAX_EXTENT, VIEW_STRIDE,
};
use super::roots::{root_layout, BoundPipeline, RootState, SetSlot, TextureSlots};
use crate::texture::{self, TranslatedImageDescriptor, FORMAT_RGBA8_UNORM};
use gantry_host_api::{ComputePipelineId, RootSignatureId};

const CBV: DescriptorKind = DescriptorKind::ConstantBufferView;
const SRV: DescriptorKind = DescriptorKind::ShaderResourceView;
const UAV: DescriptorKind = DescriptorKind::UnorderedAccessView;
const SAMPLER: DescriptorKind = DescriptorKind::Sampler;
const KINDS: [DescriptorKind; 4] = [CBV, SRV, UAV, SAMPLER];

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

/// A heap with no memory at `address`, as the device-free half sees one.
fn heap(kind: DescriptorKind, count: u32, address: u64) -> Heap<&'static str> {
    Heap::new(DescriptorHeapDesc::new(kind, count), None, address)
}

fn v_sharp(address: u64, size: u32) -> Record {
    buffer_record(&BufferView::raw(address, u64::from(size)), SRV).unwrap()
}

// ── create ──────────────────────────────────────────────────────────────────

#[test]
fn heap_rows_match_the_mock() {
    let mock = MockHost::new();
    let max = mock.features().max_descriptor_heap_size;
    for kind in KINDS {
        for count in [0, 1, max, max + 1, u32::MAX] {
            for shader_visible in [true, false] {
                let desc = DescriptorHeapDesc {
                    kind,
                    count,
                    shader_visible,
                };
                let on_mock = mock.create_descriptor_heap(&desc).map(|_| ());
                assert_eq!(check_heap(&desc, max), on_mock, "{desc:?}");
            }
        }
    }
    assert_eq!(
        check_heap(&DescriptorHeapDesc::new(SRV, 0), max),
        invalid("empty descriptor heap")
    );
    assert_eq!(
        check_heap(&DescriptorHeapDesc::new(SAMPLER, max + 1), max),
        Err(GpuError::OutOfMemory)
    );
}

#[test]
fn records_are_the_consoles_strides_and_the_limit_fits_a_buffer() {
    assert_eq!((VIEW_STRIDE, SAMPLER_STRIDE), (32, 16));
    for kind in [CBV, SRV, UAV] {
        assert_eq!(stride(kind), 32);
    }
    assert_eq!(stride(SAMPLER), 16);
    assert_eq!(heap(SRV, 4, 0).bytes_len(), 128);
    assert_eq!(heap(SAMPLER, 4, 0).bytes_len(), 64);
    // The heap bound, unless a full heap's records would not fit.
    assert_eq!(max_heap_slots(u64::MAX), MAX_HEAP_SLOTS);
    assert_eq!(
        max_heap_slots(32 * u64::from(MAX_HEAP_SLOTS)),
        MAX_HEAP_SLOTS
    );
    assert_eq!(max_heap_slots(32 * 7 + 31), 7);
    assert_eq!(max_heap_slots(31), 0);
}

/// The size a heap root carries is `count * 32` in a `u32` (RFC 0013 section
/// 6.2), so the bound cannot be raised past 2^27 - 1 slots; and the slots of
/// the console-class heap RFC 0013 section 17.1 names (1,245,184) fit it.
#[test]
fn the_heap_bound_fits_the_size_word_and_a_console_class_heap() {
    const CONSOLE_CLASS: u32 = 1_245_184;
    assert_eq!(MAX_HEAP_SLOTS, 4_194_304);
    assert!(MAX_HEAP_SLOTS > CONSOLE_CLASS && MAX_HEAP_SLOTS > 1_000_000);
    let full = u64::from(MAX_HEAP_SLOTS) * u64::from(VIEW_STRIDE);
    assert_eq!(full, 128 << 20);
    assert!(u32::try_from(full).is_ok());
    // The widest count a `u32` size word holds, and one past it.
    let widest = u32::MAX / VIEW_STRIDE;
    assert_eq!(widest, (1 << 27) - 1);
    assert!(MAX_HEAP_SLOTS <= widest);
    assert!(u32::try_from(u64::from(widest + 1) * u64::from(VIEW_STRIDE)).is_err());
}

/// `max_heap_slots` at, around and past the bound, for the buffer limits a
/// device can report (RDNA3 reports 4 GiB).
#[test]
fn max_heap_slots_is_the_buffer_limit_up_to_the_bound() {
    let bound = u64::from(MAX_HEAP_SLOTS) * 32;
    assert_eq!(max_heap_slots(bound - 1), MAX_HEAP_SLOTS - 1);
    assert_eq!(max_heap_slots(bound), MAX_HEAP_SLOTS);
    assert_eq!(max_heap_slots(bound + 31), MAX_HEAP_SLOTS);
    assert_eq!(max_heap_slots(bound + 32), MAX_HEAP_SLOTS);
    assert_eq!(max_heap_slots(4 << 30), MAX_HEAP_SLOTS);
    // A buffer that holds exactly the console-class heap, and 31 bytes short
    // of it.
    assert_eq!(max_heap_slots(1_245_184 * 32), 1_245_184);
    assert_eq!(max_heap_slots(1_245_184 * 32 - 1), 1_245_183);
    // The device's own limit is the one that counts below the bound.
    assert_eq!(max_heap_slots(64 << 20), 2 << 20);
}

/// `check_heap` accepts a view heap and a sampler heap of the console-class
/// size and of the bound, and refuses one slot more, for every kind and both
/// visibilities; a device whose buffer holds less refuses what it cannot hold.
#[test]
fn check_heap_accepts_the_bound_and_refuses_one_past_it() {
    let device_max = max_heap_slots(4 << 30);
    assert_eq!(device_max, MAX_HEAP_SLOTS);
    for kind in KINDS {
        for shader_visible in [true, false] {
            let heap = |count| DescriptorHeapDesc {
                kind,
                count,
                shader_visible,
            };
            for count in [1_000_000, 1_000_001, 1_245_184, MAX_HEAP_SLOTS] {
                assert_eq!(check_heap(&heap(count), device_max), Ok(()), "{kind:?}");
            }
            assert_eq!(
                check_heap(&heap(MAX_HEAP_SLOTS + 1), device_max),
                Err(GpuError::OutOfMemory),
                "{kind:?}"
            );
            assert_eq!(
                check_heap(&heap(u32::MAX), device_max),
                Err(GpuError::OutOfMemory),
                "{kind:?}"
            );
        }
    }
    // A device whose largest buffer is 32 MiB: 2^20 slots, so the
    // console-class heap is refused there and 2^20 is the edge.
    let small = max_heap_slots(32 << 20);
    assert_eq!(small, 1 << 20);
    assert_eq!(
        check_heap(&DescriptorHeapDesc::new(SRV, small), small),
        Ok(())
    );
    assert_eq!(
        check_heap(&DescriptorHeapDesc::new(SRV, small + 1), small),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(
        check_heap(&DescriptorHeapDesc::new(SRV, 1_245_184), small),
        Err(GpuError::OutOfMemory)
    );
}

// ── records ─────────────────────────────────────────────────────────────────

#[test]
fn a_buffer_view_is_a_v_sharp_with_its_size() {
    let address = 0x0000_7fff_dead_bee0;
    assert_eq!(
        buffer_record(&BufferView::raw(address, 64), SRV),
        Ok(Record {
            words: [0xdead_bee0, 0x7fff, 64, 0, 0, 0, 0, 0],
            names: Names::Buffer,
        })
    );
    // The last address and size the fields hold; a null view is a size-0
    // V#, which every access reads as out of bounds.
    let low_top = (1 << 47) - 4;
    assert_eq!(
        buffer_record(&BufferView::raw(low_top, 4), SRV).map(|r| r.words),
        Ok([0xffff_fffc, 0x7fff, 4, 0, 0, 0, 0, 0])
    );
    assert_eq!(
        buffer_record(&BufferView::raw(low_top, 8), SRV),
        unsupported("buffer address above 48 bits")
    );
    let high_base = 0xFFFF_8000_0000_0000;
    assert_eq!(
        buffer_record(&BufferView::raw(high_base, u64::from(u32::MAX)), SRV).map(|r| r.words),
        Ok([0, 0x8000, u32::MAX, 0, 0, 0, 0, 0])
    );
    let high_top = 0xFFFF_FFFF_FFFF_FFFC;
    assert_eq!(
        buffer_record(&BufferView::raw(high_top, 4), SRV).map(|r| r.words),
        Ok([0xffff_fffc, 0xffff, 4, 0, 0, 0, 0, 0])
    );
    assert_eq!(
        buffer_record(&BufferView::raw(high_top, 8), SRV),
        unsupported("buffer address above 48 bits")
    );
    assert_eq!(
        buffer_record(&BufferView::raw(0, 0), SRV).map(|r| r.words),
        Ok([0; 8])
    );
    // VkHost's rows, in RFC 0008 section 7.3's order.
    let typed = BufferView {
        format: Some(Format::R32Float),
        ..BufferView::raw(256, 64)
    };
    let typed_structured = BufferView {
        format: Some(Format::R32Float),
        ..BufferView::structured(256, 64, 16)
    };
    assert_eq!(
        buffer_record(&BufferView::structured(address, 64, 16), SRV),
        Ok(Record {
            words: [0xdead_bee0, 0x0010_7fff, 4, 0, 0, 0, 0, 0],
            names: Names::Buffer,
        })
    );
    assert_eq!(
        buffer_record(
            &BufferView::structured(high_base, u64::from(u32::MAX) * 16, 16),
            SRV
        )
        .map(|r| r.words),
        Ok([0, 0x0010_8000, u32::MAX, 0, 0, 0, 0, 0])
    );
    assert_eq!(
        buffer_record(&BufferView::structured(high_top, 0, 16), SRV).map(|r| r.words),
        Ok([0xffff_fffc, 0x0010_ffff, 0, 0, 0, 0, 0, 0])
    );
    assert_eq!(
        buffer_record(&BufferView::structured(256, 0, 16), SRV).map(|r| r.words),
        Ok([256, 0x0010_0000, 0, 0, 0, 0, 0, 0])
    );
    assert_eq!(
        buffer_record(&BufferView::structured(256, 0x3FFF * 2, 0x3FFF), SRV).map(|r| r.words),
        Ok([256, 0x3FFF_0000, 2, 0, 0, 0, 0, 0])
    );
    let cases = [
        (
            typed_structured,
            invalid("structured buffer view cannot have a format"),
        ),
        (
            BufferView::structured(256, 65, 16),
            invalid("structured buffer view size"),
        ),
        (
            BufferView::structured(258, 64, 16),
            invalid("buffer view alignment"),
        ),
        (
            typed,
            Ok(Record {
                words: [256, 0x0004_0000, 16, 0x0101_63AC, 0, 0, 0, 0],
                names: Names::Buffer,
            }),
        ),
        (
            BufferView {
                format: Some(Format::R8Uint),
                ..BufferView::raw(257, 1)
            },
            Ok(Record {
                words: [257, 0x0001_0000, 1, 0x0100_53AC, 0, 0, 0, 0],
                names: Names::Buffer,
            }),
        ),
        (
            BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(258, 2)
            },
            Ok(Record {
                words: [258, 0x0002_0000, 1, 0x0100_B3AC, 0, 0, 0, 0],
                names: Names::Buffer,
            }),
        ),
        (
            BufferView {
                format: Some(Format::R8G8Uint),
                ..BufferView::raw(258, 2)
            },
            Ok(Record {
                words: [258, 0x0002_0000, 1, 0x0101_23AC, 0, 0, 0, 0],
                names: Names::Buffer,
            }),
        ),
        (
            BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(257, 2)
            },
            invalid("typed buffer view alignment"),
        ),
        (
            BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(259, 2)
            },
            invalid("typed buffer view alignment"),
        ),
        (
            BufferView {
                format: Some(Format::R8G8Uint),
                ..BufferView::raw(257, 2)
            },
            invalid("typed buffer view alignment"),
        ),
        (
            BufferView {
                format: Some(Format::R32Float),
                ..BufferView::raw(258, 16)
            },
            invalid("typed buffer view alignment"),
        ),
        (BufferView::raw(258, 64), invalid("buffer view alignment")),
        (
            BufferView::raw(1 << 48, 64),
            unsupported("buffer address above 48 bits"),
        ),
        (
            BufferView::structured(256, 0x4000, 0x4000),
            unsupported("structured buffer stride"),
        ),
        (
            BufferView::raw(256, 1 << 32),
            unsupported("buffer view size"),
        ),
        (
            BufferView::structured(256, (u64::from(u32::MAX) + 1) * 16, 16),
            unsupported("buffer view size"),
        ),
    ];
    for (view, expected) in cases {
        assert_eq!(buffer_record(&view, SRV), expected, "{view:?}");
    }
}

#[test]
fn a_texture_view_is_a_translated_t_sharp_without_a_format() {
    let view = TextureViewId::new(3, 1);
    let record = texture_record(view, 5, 64, 32);
    assert_eq!(record.names, Names::Texture(view));
    assert_eq!(record.words, texture::image_words(5, 0, 64, 32));
    // Bit for bit the T# `texload` proves, but for the FORMAT field (word 1
    // [28:20]), which VkHost leaves 0 because the view's format is
    // authoritative and no shader reads it.
    let proven = TranslatedImageDescriptor::new(5, FORMAT_RGBA8_UNORM, 64, 32)
        .unwrap()
        .words();
    let format_field = 0x1FF << 20;
    for (index, (&ours, &theirs)) in record.words.iter().zip(&proven).enumerate() {
        let mask = if index == 1 { !format_field } else { !0 };
        assert_eq!(ours & mask, theirs & mask, "word {index}");
    }
    assert_eq!(record.words[1] & format_field, 0);
    let r32_record = texture_record_shaped_formatted(
        view,
        5,
        TextureViewDimension::D2,
        texture::FORMAT_R32_UINT,
        64,
        32,
        1,
    );
    assert_eq!(
        r32_record.words[1] & format_field,
        texture::FORMAT_R32_UINT << 20
    );
    for (index, (&ours, &r32)) in record.words.iter().zip(&r32_record.words).enumerate() {
        let mask = if index == 1 { !format_field } else { !0 };
        assert_eq!(ours & mask, r32 & mask, "r32 word {index}");
    }
    // The extent fields decode back by RFC 0005 section 4.4's formula, at
    // both ends of the 14-bit range.
    let extent = |words: [u32; 8]| {
        let width = ((words[1] >> 30) & 3) | ((words[2] & 0x3FFF) << 2);
        let height = (words[2] >> 14) & 0xFFFF;
        (width + 1, height + 1)
    };
    for (width, height, depth) in [(1, 1, 1), (3, 5, 4), (64, 32, 1), (16384, 16384, 16384)] {
        assert_eq!(check_texture_extent(width, height, depth), Ok(()));
        let words = texture_record(view, 1, width, height).words;
        assert_eq!(extent(words), (width, height));
        assert_eq!(words[0], 1);
        assert_eq!(words[2] >> 31, 1, "RESOURCE_LEVEL");
        assert_eq!(words[3], 0x9000_0FAC, "identity DST_SEL, one level, 2D");
        assert_eq!(&words[4..], &[0; 4]);
    }
    assert_eq!(T_SHARP_MAX_EXTENT, 16384);
    for (width, height, depth) in [
        (16385, 1, 1),
        (1, 16385, 1),
        (1, 1, 16385),
        (0, 4, 1),
        (4, 0, 1),
        (4, 4, 0),
    ] {
        assert_eq!(
            check_texture_extent(width, height, depth),
            unsupported("texture descriptor extent")
        );
    }
}

#[test]
fn a_sampler_is_a_sixteen_byte_s_sharp_holding_its_slot() {
    let record = sampler_record(7);
    assert_eq!(record.words, [7, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(record.sampler_slot(), Some(7));
    assert_eq!(v_sharp(256, 16).sampler_slot(), None);
    assert_eq!(
        texture_record(TextureViewId::new(0, 0), 7, 4, 4).sampler_slot(),
        None
    );
    // A sampler heap's memory holds four words a slot.
    let mut heap = heap(SAMPLER, 2, 0);
    heap.store(1, vec![Some(record)]);
    let bytes = heap.bytes(0, 2);
    assert_eq!(bytes.len(), 32);
    assert_eq!(&bytes[..16], &[0; 16]);
    assert_eq!(&bytes[16..20], &7u32.to_le_bytes());
    assert_eq!(&bytes[20..], &[0; 12]);
}

#[test]
fn sampler_record_for_marks_float_only_samplers_in_word1_bit0() {
    use gantry_host_api::descriptor::{
        AddressMode, CompareOp, Filter, SamplerBorder, SamplerDesc, SamplerDescEx, SamplerReduction,
    };

    let base = SamplerDescEx::from_legacy(&SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::linear_wrap()
    });
    assert!(!sampler_is_float_only(&base));
    assert_eq!(sampler_record_for(3, &base).words, [3, 0, 0, 0, 0, 0, 0, 0]);

    let with = |f: fn(&mut SamplerDescEx)| {
        let mut d = base;
        f(&mut d);
        d
    };

    // Mirror/Wrap/Reduction::Min/Max remain integer/stencil-compatible.
    let compatible = with(|d| {
        d.address_u = AddressMode::Wrap;
        d.address_v = AddressMode::Mirror;
        d.address_w = AddressMode::MirrorOnce;
        d.reduction = SamplerReduction::Min;
    });
    assert!(!sampler_is_float_only(&compatible));
    assert_eq!(
        sampler_record_for(4, &compatible).words,
        [4, 0, 0, 0, 0, 0, 0, 0]
    );

    // Border, Linear min/mag/mip, anisotropy > 1, and CompareOp set SAMPLER_FLOAT_ONLY.
    let float_only_cases = [
        with(|d| {
            d.address_u = AddressMode::Border;
            d.border = SamplerBorder::OpaqueWhite;
        }),
        with(|d| d.address_w = AddressMode::Border),
        with(|d| d.min_filter = Filter::Linear),
        with(|d| d.mag_filter = Filter::Linear),
        with(|d| d.mip_filter = Filter::Linear),
        with(|d| d.max_anisotropy = 4),
        with(|d| d.compare = Some(CompareOp::Less)),
    ];
    for case in &float_only_cases {
        assert!(
            sampler_is_float_only(case),
            "expected float_only for {case:?}"
        );
        assert_eq!(
            sampler_record_for(9, case).words,
            [9, SAMPLER_FLOAT_ONLY, 0, 0, 0, 0, 0, 0]
        );
    }
}

// ── write ───────────────────────────────────────────────────────────────────

/// One `MockHost` with a 4-slot heap of each kind and six views: sampled,
/// render-target only, sampled plus storage, storage only, one whose texture
/// is gone and an sRGB-format view of a sampled plus storage texture.
struct Fixture {
    mock: MockHost,
    heaps: Vec<(DescriptorHeapId, Heap<&'static str>)>,
    usages: HashMap<TextureViewId, (TextureUsage, Format, TextureAspect)>,
    srgb: TextureViewId,
    stencil: TextureViewId,
    sampled: TextureViewId,
    target: TextureViewId,
    storage: TextureViewId,
    uav_only: TextureViewId,
    dead: TextureViewId,
}

impl Fixture {
    fn new() -> Self {
        let mock = MockHost::new();
        let mut usages = HashMap::new();
        let mut view_as = |usage: TextureUsage, format: Format| {
            let texture = mock
                .create_texture(&TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, usage))
                .unwrap();
            let view = mock
                .create_texture_view(&TextureViewDesc::level_zero(texture, format))
                .unwrap();
            usages.insert(view, (usage, format, TextureAspect::Color));
            (texture, view)
        };
        let mut view = |usage: TextureUsage| view_as(usage, Format::R8G8B8A8Unorm);
        let (_, sampled) = view(TextureUsage::SAMPLED);
        let (_, target) = view(TextureUsage::RENDER_TARGET);
        let (_, storage) = view(TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        });
        let (_, uav_only) = view(TextureUsage {
            unordered_access: true,
            ..TextureUsage::NONE
        });
        let (gone, dead) = view(TextureUsage::SAMPLED);
        mock.destroy_texture(gone);
        let (_, srgb) = view_as(
            TextureUsage {
                sampled: true,
                unordered_access: true,
                ..TextureUsage::NONE
            },
            Format::R8G8B8A8UnormSrgb,
        );
        let stencil_usage = TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        };
        let stencil_tex = mock
            .create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::D32FloatS8Uint,
                stencil_usage,
            ))
            .unwrap();
        let stencil = mock
            .create_texture_view(&TextureViewDesc {
                aspect: TextureAspect::Stencil,
                ..TextureViewDesc::level_zero(stencil_tex, Format::D32FloatS8Uint)
            })
            .unwrap();
        usages.insert(
            stencil,
            (
                stencil_usage,
                Format::D32FloatS8Uint,
                TextureAspect::Stencil,
            ),
        );
        usages.remove(&dead);
        let heaps = KINDS
            .iter()
            .map(|&kind| {
                let desc = DescriptorHeapDesc::new(kind, 4);
                (
                    mock.create_descriptor_heap(&desc).unwrap(),
                    heap(kind, 4, 0),
                )
            })
            .collect();
        Self {
            mock,
            heaps,
            usages,
            sampled,
            target,
            storage,
            uav_only,
            dead,
            srgb,
            stencil,
        }
    }

    /// The texture usage, own format, and aspect of a live view, or `InvalidHandle`.
    fn usage(&self, view: TextureViewId) -> GpuResult<(TextureUsage, Format, TextureAspect)> {
        self.usages
            .get(&view)
            .copied()
            .ok_or(GpuError::InvalidHandle)
    }

    fn descriptors(&self) -> [Descriptor; 25] {
        [
            Descriptor::Buffer(BufferView::raw(0x1000, 16)),
            Descriptor::Buffer(BufferView::structured(0x1000, 64, 16)),
            Descriptor::Buffer(BufferView::structured(0x1000, 65, 16)),
            Descriptor::Buffer(BufferView::raw(0x1002, 16)),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::structured(0x1000, 64, 16)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::raw(0x1000, 16)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::Bc1Unorm),
                ..BufferView::raw(0x1000, 16)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32Float),
                ..BufferView::raw(0x1000, 12)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32Float),
                ..BufferView::raw(0x1004, 16)
            }),
            Descriptor::Texture(self.sampled),
            Descriptor::Texture(self.target),
            Descriptor::Texture(self.storage),
            Descriptor::Texture(self.dead),
            Descriptor::StorageTexture(self.uav_only),
            Descriptor::StorageTexture(self.sampled),
            Descriptor::StorageTexture(self.dead),
            Descriptor::Sampler(SamplerDesc::linear_wrap()),
            Descriptor::Texture(self.srgb),
            Descriptor::StorageTexture(self.srgb),
            Descriptor::Texture(self.stencil),
            Descriptor::StorageTexture(self.stencil),
            counted(BufferView::raw(0x1000, 16), 0x2000),
            counted(BufferView::raw(0x1000, 16), 0),
            counted(BufferView::raw(0x1000, 16), 0x2002),
            counted(BufferView::raw(0x1002, 16), 0x2000),
        ]
    }

    /// `check_write` and `MockHost::write_descriptors` on heap `index`.
    fn both(&self, index: usize, first: u32, run: &[Descriptor]) -> (GpuResult<()>, GpuResult<()>) {
        let (mock_heap, heap) = &self.heaps[index];
        let ours = check_write(heap, first, run, |view| self.usage(view));
        (ours, self.mock.write_descriptors(*mock_heap, first, run))
    }
}

fn counted(view: BufferView, counter_address: u64) -> Descriptor {
    Descriptor::CountedBuffer {
        view,
        counter_address,
    }
}

#[test]
fn write_rows_match_the_mock_for_every_kind_and_descriptor() {
    let fixture = Fixture::new();
    let descriptors = fixture.descriptors();
    let mut refusals = 0;
    for index in 0..KINDS.len() {
        for first in [0, 2, 3, 4, u32::MAX] {
            for a in &descriptors {
                let (ours, mock) = fixture.both(index, first, &[*a]);
                assert_eq!(ours, mock, "{:?} slot {first} {a:?}", KINDS[index]);
                refusals += usize::from(ours.is_err());
                for b in &descriptors {
                    let run = [*a, *b];
                    let (ours, mock) = fixture.both(index, first, &run);
                    assert_eq!(ours, mock, "{:?} slot {first} {run:?}", KINDS[index]);
                }
            }
            let (ours, mock) = fixture.both(index, first, &[]);
            assert_eq!(ours, mock, "{:?} empty run at {first}", KINDS[index]);
        }
    }
    // The table covered refusals of every row, not only acceptances.
    assert!(refusals > 50);
}

#[test]
fn write_rows_name_each_refusal_in_the_mocks_order() {
    let fixture = Fixture::new();
    let [buffer, structured, bad_structured_size, unaligned_buffer, bad_typed_structured, typed_ok, typed_bad_format, typed_bad_size, typed_bad_align, sampled, target, storage, dead, storage_uav, storage_sampled, storage_dead, sampler, srgb, storage_srgb, stencil, storage_stencil, counted_ok, counter_zero, counter_unaligned, counted_bad_view] =
        fixture.descriptors();
    let check = |index: usize, first, run: &[Descriptor]| fixture.both(index, first, run).0;
    let mismatch = invalid("descriptor kind mismatch");
    // Kinds: CBV, SRV, UAV, sampler heaps.
    assert_eq!(check(0, 0, &[buffer]), Ok(()));
    assert_eq!(check(0, 0, &[structured]), Ok(()));
    assert_eq!(check(1, 0, &[structured]), Ok(()));
    assert_eq!(check(2, 0, &[structured]), Ok(()));
    assert_eq!(check(1, 0, &[typed_ok]), Ok(()));
    assert_eq!(check(2, 0, &[typed_ok]), Ok(()));
    assert_eq!(
        check(0, 0, &[typed_ok]),
        invalid("typed constant buffer view")
    );
    assert_eq!(
        check(0, 0, &[typed_bad_format]),
        invalid("typed constant buffer view")
    );
    assert_eq!(
        check(1, 0, &[typed_bad_format]),
        unsupported("typed buffer view format")
    );
    assert_eq!(
        check(1, 0, &[typed_bad_size]),
        invalid("typed buffer view size")
    );
    assert_eq!(
        check(1, 0, &[typed_bad_align]),
        invalid("typed buffer view alignment")
    );
    assert_eq!(
        check(1, 0, &[bad_structured_size]),
        invalid("structured buffer view size")
    );
    assert_eq!(
        check(1, 0, &[unaligned_buffer]),
        invalid("buffer view alignment")
    );
    assert_eq!(
        check(1, 0, &[bad_typed_structured]),
        invalid("structured buffer view cannot have a format")
    );
    assert_eq!(check(3, 0, &[bad_structured_size]), mismatch);
    assert_eq!(check(0, 0, &[sampled]), mismatch);
    assert_eq!(check(0, 0, &[storage_uav]), mismatch);
    assert_eq!(check(3, 0, &[buffer]), mismatch);
    assert_eq!(check(3, 0, &[storage_uav]), mismatch);
    assert_eq!(check(1, 0, &[sampler]), mismatch);
    assert_eq!(
        check(1, 0, &[target]),
        invalid("texture is not a shader resource")
    );
    assert_eq!(
        check(1, 0, &[storage_sampled]),
        invalid("texture is not an unordered access")
    );
    assert_eq!(
        check(2, 0, &[sampled]),
        invalid("texture is not an unordered access")
    );
    assert_eq!(
        check(2, 0, &[storage_sampled]),
        invalid("texture is not an unordered access")
    );
    assert_eq!(check(1, 0, &[dead]), Err(GpuError::InvalidHandle));
    assert_eq!(check(1, 0, &[storage_dead]), Err(GpuError::InvalidHandle));
    // A UAV has no sRGB format: a storage record of an sRGB-format view is
    // refused whichever way it is written, but the same texture's sRGB view
    // is a fine shader resource, and its linear view a fine UAV.
    let storage_srgb_refusal = invalid("storage view in an sRGB format");
    assert_eq!(check(2, 0, &[srgb]), storage_srgb_refusal);
    assert_eq!(check(1, 0, &[storage_srgb]), storage_srgb_refusal);
    assert_eq!(check(2, 0, &[storage_srgb]), storage_srgb_refusal);
    let storage_stencil_refusal = invalid("storage texture view cannot name stencil aspect");
    assert_eq!(check(2, 0, &[stencil]), storage_stencil_refusal);
    assert_eq!(check(1, 0, &[storage_stencil]), storage_stencil_refusal);
    assert_eq!(check(2, 0, &[storage_stencil]), storage_stencil_refusal);
    assert_eq!(check(1, 0, &[stencil]), Ok(()));
    assert_eq!(check(1, 0, &[counted_ok]), Ok(()));
    assert_eq!(check(2, 0, &[counted_ok]), Ok(()));
    assert_eq!(check(3, 0, &[counted_ok]), mismatch);
    for bad in [counter_zero, counter_unaligned] {
        assert_eq!(check(1, 0, &[bad]), invalid("buffer counter address"));
    }
    assert_eq!(
        check(1, 0, &[counted_bad_view]),
        invalid("buffer view alignment")
    );
    assert_eq!(check(1, 0, &[srgb]), Ok(()));
    assert_eq!(check(2, 0, &[storage]), Ok(()));
    assert_eq!(check(1, 0, &[storage_uav]), Ok(()));
    assert_eq!(check(2, 0, &[storage_uav]), Ok(()));
    // The run's end before any descriptor; the last slot and one past it.
    assert_eq!(check(1, 3, &[buffer]), Ok(()));
    assert_eq!(check(1, 3, &[buffer, buffer]), Err(GpuError::OutOfRange));
    assert_eq!(check(1, 4, &[sampler]), Err(GpuError::OutOfRange));
    assert_eq!(check(1, u32::MAX, &[buffer]), Err(GpuError::OutOfRange));
    assert_eq!(check(1, 4, &[]), Ok(()));
    assert_eq!(check(1, 5, &[]), Err(GpuError::OutOfRange));
    // Descriptors in order: the first refusal answers.
    assert_eq!(check(1, 0, &[dead, sampler]), Err(GpuError::InvalidHandle));
    assert_eq!(check(1, 0, &[sampler, dead]), mismatch);
    assert_eq!(
        check(1, 0, &[buffer, target, dead]),
        invalid("texture is not a shader resource")
    );
}

// ── memory and ranges ───────────────────────────────────────────────────────

#[test]
fn stored_records_are_the_heap_bytes_and_unwritten_slots_are_zero() {
    let mut views = heap(SRV, 4, 0x1_0000);
    let (a, b) = (v_sharp(0x2000, 64), v_sharp(0x3000, 128));
    assert_eq!(views.store(1, vec![Some(a), Some(b)]), vec![]);
    assert_eq!(views.record(0), None);
    assert_eq!(views.record(1), Some(a));
    let bytes = views.bytes(0, 4);
    assert_eq!(bytes.len(), 128);
    assert_eq!(&bytes[..32], &[0; 32]);
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(&words[8..16], &a.words);
    assert_eq!(&words[16..24], &b.words);
    assert_eq!(&words[24..], &[0; 8]);
    // One slot's bytes sit at `first * 32`.
    assert_eq!(views.bytes(2, 1), bytes[64..96].to_vec());

    // An overwrite answers what it replaced; an unwritten source empties
    // the slot, as a copy of an unwritten slot does.
    let sampler = sampler_record(3);
    let mut samplers = heap(SAMPLER, 2, 0);
    samplers.store(0, vec![Some(sampler), Some(sampler)]);
    assert_eq!(samplers.sampler_slots(), vec![3, 3]);
    assert_eq!(samplers.store(1, vec![None]), vec![sampler]);
    assert_eq!(samplers.sampler_slots(), vec![3]);
    assert_eq!(samplers.bytes(1, 1), vec![0; 16]);

    // An overlapping copy reads its source before it writes: slots 1-2
    // move to 2-3.
    let records = views.records(1, 2);
    assert_eq!(views.store(2, records), vec![b]);
    assert_eq!(
        (views.record(1), views.record(2), views.record(3)),
        (Some(a), Some(a), Some(b))
    );
}

#[test]
fn a_counted_buffer_record_holds_its_counter_and_a_plain_one_holds_none() {
    let view = BufferView::structured(0x2000, 64, 16);
    let counter = 0x1234_5678_9ABC_u64;
    let plain = buffer_record(&view, SRV).unwrap();
    let with = counted_buffer_record(&view, counter, SRV).unwrap();
    assert_eq!(with.words[..4], plain.words[..4]);
    assert_eq!(with.words[4..], [0x5678_9ABC, 0x1234, 0, 0]);
    assert_eq!(plain.words[4..], [0; 4]);

    // A copy of the slot carries the counter; a plain view or an unwritten
    // source written over it leaves no address in the heap's bytes.
    let mut views = heap(SRV, 3, 0x1_0000);
    views.store(0, vec![Some(with)]);
    let copy = views.records(0, 1);
    views.store(1, copy);
    assert_eq!(views.bytes(1, 1), views.bytes(0, 1));
    assert_eq!(views.bytes(1, 1)[16..24], counter.to_le_bytes());
    views.store(1, vec![Some(plain)]);
    assert_eq!(views.bytes(1, 1)[16..], [0; 16]);
    views.store(0, vec![None]);
    assert_eq!(views.bytes(0, 1), [0; 32]);

    // An address of the upper canonical half keeps its high bits.
    let upper = 0xFFFF_8000_0000_1000_u64;
    let high = counted_buffer_record(&view, upper, SRV).unwrap();
    assert_eq!(high.words[4..], [0x0000_1000, 0xFFFF_8000, 0, 0]);

    assert_eq!(
        counted_buffer_record(&view, 1 << 48, SRV),
        unsupported("buffer address above 48 bits")
    );
}

#[test]
fn a_range_resolves_to_its_heap_address_after_the_mocks_rows() {
    let base = 0x0000_7fff_0000_0100;
    let mut views = heap(SRV, 8, base);
    let view = TextureViewId::new(6, 2);
    views.store(
        2,
        vec![
            Some(v_sharp(0x2000, 16)),
            Some(texture_record(view, 4, 8, 8)),
            Some(v_sharp(0x3000, 16)),
        ],
    );
    let id = DescriptorHeapId::new(0, 0);
    let range = |first, count| DescriptorRange::new(id, first, count);
    // `heap address + first * 32`, and the views of the range's T#s.
    assert_eq!(views.resolve(&range(2, 3)), Ok((base + 64, vec![view])));
    assert_eq!(views.resolve(&range(4, 1)), Ok((base + 128, vec![])));
    // The heap's rows: inside the heap (a wrapped end too), then written.
    assert_eq!(views.resolve(&range(7, 2)), Err(GpuError::OutOfRange));
    assert_eq!(
        views.resolve(&range(u32::MAX, 2)),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        views.resolve(&range(1, 2)),
        invalid("descriptor range is not written")
    );
    assert_eq!(
        views.resolve(&range(4, 2)),
        invalid("descriptor range is not written")
    );
    // A sampler heap's slots are 16 bytes apart.
    let mut samplers = heap(SAMPLER, 4, base);
    samplers.store(0, vec![Some(sampler_record(1)); 4]);
    assert_eq!(samplers.resolve(&range(3, 1)), Ok((base + 48, vec![])));
    // A staging heap is a copy source only: refused even when written, and
    // before its holes are looked at.
    let mut staging = Heap::<&str>::new(
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 2)
        },
        None,
        0,
    );
    let hidden = invalid("descriptor heap is not shader visible");
    assert_eq!(staging.resolve(&range(0, 2)), hidden);
    staging.store(0, vec![Some(v_sharp(0x2000, 16)); 2]);
    assert_eq!(staging.resolve(&range(0, 2)), hidden);
    assert_eq!(staging.resolve(&range(1, 2)), Err(GpuError::OutOfRange));
}

#[test]
fn a_table_writes_heap_addresses_into_the_root_shadow() {
    // `[Constants { 2 }, Table { [Srv x 2, Uav x 1] }]`: the constants at
    // dwords 0-1, the SRV range's address at 2-3 and the UAV range's at 4-5.
    let ranges = [TableRange::new(SRV, 2), TableRange::new(UAV, 1)];
    let parameters = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
    ];
    let layout = root_layout(&RootSignatureDesc::new(&parameters), 32).unwrap();
    let mut root = RootState::default();
    root.bind(
        BoundPipeline::Compute(ComputePipelineId::new(0, 0)),
        RootSignatureId::new(0, 0),
        std::sync::Arc::new(layout),
        0,
    );
    root.shadow[..2].copy_from_slice(&[3, 7]);

    let mut heaps: Heaps<&str> = Heaps::new();
    let (srv_base, uav_base) = (0x0000_0001_0000_0000u64, 0x0000_0002_0000_0040u64);
    let mut srv = heap(SRV, 4, srv_base);
    srv.store(0, vec![Some(v_sharp(0x10, 16)); 4]);
    let mut uav = heap(UAV, 2, uav_base);
    uav.store(1, vec![Some(v_sharp(0x20, 16))]);
    let (srv, uav) = (heaps.insert(srv), heaps.insert(uav));
    let resolve = |range: &DescriptorRange| Ok(heaps.get(range.heap)?.resolve(range)?.0);
    let kind = |id| Ok(heaps.get(id)?.desc.kind);
    let table = [
        DescriptorRange::new(srv, 1, 2),
        DescriptorRange::new(uav, 1, 1),
    ];
    assert_eq!(
        root.table(DescriptorTable::new(1, &table), kind, resolve),
        Ok(2..6)
    );
    // Range 0 at `srv + 1 * 32`, range 1 at `uav + 1 * 32`, low dword first;
    // the constants are untouched.
    assert_eq!(root.shadow, vec![3, 7, 0x20, 0x1, 0x60, 0x2]);

    // A range whose heap slot is a hole, a dead heap and a staging range are
    // refused, and the shadow keeps the last good table.
    let before = root.shadow.clone();
    let hole = [
        DescriptorRange::new(srv, 1, 2),
        DescriptorRange::new(uav, 0, 1),
    ];
    assert_eq!(
        root.table(DescriptorTable::new(1, &hole), kind, resolve),
        invalid("descriptor range is not written")
    );
    let dead = DescriptorHeapId::new(7, 0);
    let stale = [
        DescriptorRange::new(srv, 1, 2),
        DescriptorRange::new(dead, 1, 1),
    ];
    assert_eq!(
        root.table(DescriptorTable::new(1, &stale), kind, resolve),
        Err(GpuError::InvalidHandle)
    );
    let past = [
        DescriptorRange::new(srv, 3, 2),
        DescriptorRange::new(uav, 1, 1),
    ];
    assert_eq!(
        root.table(DescriptorTable::new(1, &past), kind, resolve),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(root.shadow, before);
}

// ── copy ────────────────────────────────────────────────────────────────────

#[test]
fn copy_rows_match_the_mock() {
    let mock = MockHost::new();
    let mut heaps: Heaps<&str> = Heaps::new();
    let mut ids = Vec::new();
    for desc in [
        DescriptorHeapDesc::new(SRV, 4),
        DescriptorHeapDesc::new(SRV, 2),
        DescriptorHeapDesc::new(SAMPLER, 4),
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 4)
        },
    ] {
        let on_mock = mock.create_descriptor_heap(&desc).unwrap();
        let ours = heaps.insert(Heap::new(desc, None, 0));
        // Both registries mint the same first ids.
        assert_eq!(on_mock, ours);
        ids.push(ours);
    }
    let dead = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 4))
        .unwrap();
    mock.destroy_descriptor_heap(dead);
    let range = |heap: usize, first, count| {
        DescriptorRange::new(ids.get(heap).copied().unwrap_or(dead), first, count)
    };
    let copy = |dst, src| DescriptorCopy::new(dst, src);
    let cases = [
        copy(range(0, 0, 2), range(1, 0, 2)),
        copy(range(0, 2, 2), range(0, 0, 2)),
        copy(range(0, 0, 4), range(3, 0, 4)),
        copy(range(0, 0, 2), range(1, 0, 1)),
        copy(range(0, 0, 0), range(1, 0, 0)),
        copy(range(0, 0, 2), range(9, 0, 2)),
        copy(range(9, 0, 2), range(1, 0, 2)),
        copy(range(0, 0, 2), range(1, 1, 2)),
        copy(range(0, 3, 2), range(1, 0, 2)),
        copy(range(0, u32::MAX, 2), range(1, 0, 2)),
        copy(range(2, 0, 2), range(1, 0, 2)),
        copy(range(9, 0, 3), range(1, 0, 2)),
        copy(range(9, 3, 2), range(2, 0, 2)),
    ];
    for case in cases {
        let ours = check_copies(&heaps, &[case]);
        assert_eq!(ours, mock.copy_descriptors(&[case]), "{case:?}");
    }
    // The rows by name, in the mock's order: the lengths before any heap.
    assert_eq!(
        check_copies(&heaps, &[copy(range(9, 0, 3), range(1, 0, 2))]),
        invalid("descriptor copy length mismatch")
    );
    assert_eq!(
        check_copies(&heaps, &[copy(range(2, 0, 2), range(1, 0, 2))]),
        invalid("descriptor copy kind mismatch")
    );
    assert_eq!(
        check_copies(&heaps, &[copy(range(9, 3, 2), range(2, 0, 2))]),
        Err(GpuError::InvalidHandle)
    );
    // A batch is checked whole: a bad second copy refuses the first too.
    assert_eq!(
        check_copies(&heaps, &[cases[0], copy(range(0, 3, 2), range(1, 0, 2))]),
        Err(GpuError::OutOfRange)
    );
}

// ── bound ranges ────────────────────────────────────────────────────────────

/// A compute list that bound `ranges` through a table, as `set_descriptor_
/// table` marks them.
fn bound_list(ranges: &[DescriptorRange]) -> (Commands<&'static str, u32>, CommandListId) {
    let mut commands = Commands::new();
    let list = commands.create_list("list", CommandListKind::Compute);
    commands.begun(list, None);
    let used: Vec<Used> = ranges.iter().copied().map(Used::Range).collect();
    commands.uses(list, &used);
    (commands, list)
}

/// `Locked::live` for a table's ranges: the shared `range_live` on the
/// heaps' current records, with `views` the views still alive.
fn live<'a>(
    heaps: &'a Heaps<&'static str>,
    views: &'a HashSet<TextureViewId>,
) -> impl Fn(Used) -> bool + Copy + 'a {
    move |used| match used {
        Used::Range(range) => range_live(heaps, &range, |view| views.contains(&view)),
        _ => true,
    }
}

/// What a recording call and then the submission answer for `list`.
fn record_then_submit(
    commands: &mut Commands<&'static str, u32>,
    list: CommandListId,
    live: impl Fn(Used) -> bool + Copy,
) -> (GpuResult<&'static str>, GpuResult<()>) {
    let recording = commands.recording(list, live);
    commands.ended(list, true);
    let submitted = commands
        .plan(
            &SubmitDesc::new(&[list]),
            &Fences::new(),
            live,
            |_| Ok(0),
            u64::MAX,
        )
        .map(drop);
    (recording, submitted)
}

/// A shader-visible SRV heap of two slots: a V#, then a T# of `view`.
fn textured(view: TextureViewId) -> Heap<&'static str> {
    let mut heap = heap(SRV, 2, 0x1_0000);
    heap.store(
        0,
        vec![
            Some(v_sharp(0x2000, 16)),
            Some(texture_record(view, 1, 4, 4)),
        ],
    );
    heap
}

#[test]
fn a_bound_range_rewritten_to_a_live_view_runs_and_names_it() {
    let (a, b) = (TextureViewId::new(0, 0), TextureViewId::new(1, 0));
    let mut heaps: Heaps<&str> = Heaps::new();
    let id = heaps.insert(textured(a));
    let range = DescriptorRange::new(id, 0, 2);
    let (mut commands, list) = bound_list(&[range]);
    let mut views: HashSet<TextureViewId> = [a, b].into();
    assert_eq!(commands.recording(list, live(&heaps, &views)), Ok("list"));
    // Rewritten after the binding to live view B: still valid, and the
    // range's record is B's T#, which is what the shader reads.
    heaps
        .get_mut(id)
        .unwrap()
        .store(1, vec![Some(texture_record(b, 2, 4, 4))]);
    assert_eq!(
        heaps.get(id).unwrap().record(1).map(|r| r.names),
        Some(Names::Texture(b))
    );
    // A is no longer named, so destroying it takes nothing from the list.
    views.remove(&a);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Ok("list"), Ok(()))
    );
}

#[test]
fn a_bound_range_rewritten_to_a_view_destroyed_before_the_run_is_refused() {
    let (a, b) = (TextureViewId::new(0, 0), TextureViewId::new(1, 0));
    let mut heaps: Heaps<&str> = Heaps::new();
    let id = heaps.insert(textured(a));
    let range = DescriptorRange::new(id, 0, 2);
    let (mut commands, list) = bound_list(&[range]);
    let mut views: HashSet<TextureViewId> = [a, b].into();
    heaps
        .get_mut(id)
        .unwrap()
        .store(1, vec![Some(texture_record(b, 2, 4, 4))]);
    // B dies after it was written: its image slot may name another view by
    // the time the list runs, so the recording and the submission refuse.
    views.remove(&b);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Err(GpuError::InvalidHandle), Err(GpuError::InvalidHandle))
    );
    // The same refusal when the rewrite and the destroy follow the end: the
    // submission checks the records as they are.
    let (mut commands, list) = bound_list(&[range]);
    commands.ended(list, true);
    let views: HashSet<TextureViewId> = [a].into();
    heaps
        .get_mut(id)
        .unwrap()
        .store(1, vec![Some(texture_record(a, 1, 4, 4))]);
    let submit = |commands: &Commands<&str, u32>, views: &HashSet<TextureViewId>| {
        commands
            .plan(
                &SubmitDesc::new(&[list]),
                &Fences::new(),
                live(&heaps, views),
                |_| Ok(0),
                u64::MAX,
            )
            .map(drop)
    };
    assert_eq!(submit(&commands, &views), Ok(()));
    assert_eq!(
        submit(&commands, &HashSet::new()),
        Err(GpuError::InvalidHandle)
    );
}

#[test]
fn a_copy_into_a_bound_range_is_checked_on_its_new_records() {
    let (a, c) = (TextureViewId::new(0, 0), TextureViewId::new(2, 0));
    let mut heaps: Heaps<&str> = Heaps::new();
    let id = heaps.insert(textured(a));
    let mut staging = Heap::<&str>::new(
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 2)
        },
        None,
        0,
    );
    staging.store(0, vec![Some(texture_record(c, 3, 4, 4))]);
    let staging = heaps.insert(staging);
    let range = DescriptorRange::new(id, 0, 2);
    let (commands, list) = bound_list(&[range]);
    let mut views: HashSet<TextureViewId> = [a, c].into();
    // `copy_descriptors` stores the source's records over the bound slot.
    let copy = |heaps: &mut Heaps<&str>, first: u32| {
        let records = heaps.get(staging).unwrap().records(first, 1);
        heaps.get_mut(id).unwrap().store(1, records);
    };
    copy(&mut heaps, 0);
    assert_eq!(commands.recording(list, live(&heaps, &views)), Ok("list"));
    views.remove(&c);
    assert_eq!(
        commands.recording(list, live(&heaps, &views)),
        Err(GpuError::InvalidHandle)
    );
    // A copy of an unwritten slot empties the bound slot: refused too,
    // rather than reading a zero T# as image slot 0.
    let (mut commands, list) = bound_list(&[range]);
    copy(&mut heaps, 1);
    assert_eq!(heaps.get(id).unwrap().record(1), None);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Err(GpuError::InvalidHandle), Err(GpuError::InvalidHandle))
    );
}

#[test]
fn a_destroyed_heap_that_a_table_names_invalidates_only_its_lists() {
    let a = TextureViewId::new(0, 0);
    let mut heaps: Heaps<&str> = Heaps::new();
    let (first, second) = (heaps.insert(textured(a)), heaps.insert(textured(a)));
    let views: HashSet<TextureViewId> = [a].into();
    let (mut commands, list) = bound_list(&[DescriptorRange::new(first, 0, 2)]);
    let (mut others, other) = bound_list(&[DescriptorRange::new(second, 1, 1)]);
    heaps.destroy(first, 0, 0);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Err(GpuError::InvalidHandle), Err(GpuError::InvalidHandle))
    );
    assert_eq!(
        record_then_submit(&mut others, other, live(&heaps, &views)),
        (Ok("list"), Ok(()))
    );
    // V#s and S#s name no view: a range of them stays live through any
    // rewrite that keeps every slot written.
    let mut buffers = heap(SRV, 1, 0x1000);
    buffers.store(0, vec![Some(v_sharp(0x10, 16))]);
    let buffers = heaps.insert(buffers);
    let range = DescriptorRange::new(buffers, 0, 1);
    heaps
        .get_mut(buffers)
        .unwrap()
        .store(0, vec![Some(v_sharp(0x20, 32))]);
    assert!(range_live(&heaps, &range, |_| false));
}

// ── destroy ─────────────────────────────────────────────────────────────────

#[test]
fn a_destroyed_heap_waits_for_the_last_submission_and_gives_its_slots_back() {
    let mut heaps: Heaps<&str> = Heaps::new();
    let visible = |memory| Heap::new(DescriptorHeapDesc::new(SAMPLER, 2), Some(memory), 0x1000);
    let mut first = visible("first");
    first.store(0, vec![Some(sampler_record(4)), Some(sampler_record(9))]);
    let first = heaps.insert(first);
    let second = heaps.insert(visible("second"));
    let staging = heaps.insert(Heap::new(
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 1)
        },
        None,
        0,
    ));
    // Submission 5 may still read it: retired, with its S#s' slot uses.
    assert_eq!(
        heaps.destroy(first, 5, 4),
        Some(Destroyed {
            memory: None,
            samplers: vec![4, 9],
        })
    );
    assert!(heaps.get(first).is_err());
    assert_eq!(heaps.destroy(first, 5, 4), None, "a stale id");
    // Nothing in flight: released now.
    assert_eq!(
        heaps.destroy(second, 5, 5),
        Some(Destroyed {
            memory: Some("second"),
            samplers: vec![],
        })
    );
    assert_eq!(
        heaps.destroy(staging, 9, 0),
        Some(Destroyed {
            memory: None,
            samplers: vec![],
        })
    );
    assert_eq!(heaps.due(4), Vec::<&str>::new());
    assert_eq!(heaps.due(5), vec!["first"]);
    // A freed slot is reused with a new generation; the old ids stay dead.
    let third = heaps.insert(visible("third"));
    assert_eq!(third.index(), staging.index());
    assert_ne!(third, staging);
    assert!(heaps.get(staging).is_err());
    assert!(heaps.get(first).is_err());
    let fourth = heaps.insert(visible("fourth"));
    heaps.destroy(fourth, 8, 0);
    let mut drained = heaps.drain();
    drained.sort_unstable();
    assert_eq!(drained, vec!["fourth", "third"]);
}

#[test]
fn record_uses_keep_a_sampler_slot_apart_from_a_callers_holds() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    let mut destroyed = Vec::new();
    let clamp = SamplerDesc {
        address_u: gantry_host_api::descriptor::AddressMode::Clamp,
        ..SamplerDesc::linear_wrap()
    };
    // A written S# takes a use; its copy shares the slot.
    let slot = slots
        .acquire_sampler(&clamp, 0, |s| destroyed.push(s), |slot| Ok(100 + slot))
        .unwrap();
    assert_eq!(slot, 1);
    assert!(slots.share_sampler(slot));
    assert!(!slots.share_sampler(2), "no sampler in slot 2");
    // A caller's stray release takes nothing from the records.
    assert!(!slots.retire(1, SetSlot::Sampler(slot)));
    // Overwriting both records retires both uses against submission 3.
    assert!(slots.retire(3, SetSlot::Record(slot)));
    assert!(slots.retire(3, SetSlot::Record(slot)));
    assert_eq!(slots.due(2), Vec::<u32>::new());
    assert_eq!(slots.due(3), vec![101]);
    // The slot is free again for another description.
    let other = slots
        .acquire_sampler(
            &SamplerDesc::linear_wrap(),
            3,
            |s| destroyed.push(s),
            |slot| Ok(200 + slot),
        )
        .unwrap();
    assert_eq!(other, 1);
    assert!(destroyed.is_empty());
}

#[test]
fn uav_texture_view_write_and_copy_keep_t_sharp_liveness() {
    let view_a = TextureViewId::new(4, 0);
    let view_b = TextureViewId::new(5, 0);
    let mut heaps: Heaps<&str> = Heaps::new();
    let mut uav = heap(UAV, 2, 0x2_0000);
    let mut staging = Heap::<&str>::new(
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(UAV, 1)
        },
        None,
        0,
    );
    staging.store(0, vec![Some(texture_record(view_b, 2, 4, 4))]);
    uav.store(0, vec![Some(texture_record(view_a, 1, 4, 4))]);

    let uav_id = heaps.insert(uav);
    let staging_id = heaps.insert(staging);
    let uav_usage = TextureUsage {
        unordered_access: true,
        ..TextureUsage::NONE
    };
    assert_eq!(
        check_write(
            heaps.get(uav_id).unwrap(),
            0,
            &[Descriptor::Texture(view_a)],
            |_| Ok((uav_usage, Format::R8G8B8A8Unorm, TextureAspect::Color))
        ),
        Ok(())
    );
    assert_eq!(
        check_write(
            heaps.get(uav_id).unwrap(),
            0,
            &[Descriptor::Texture(view_a)],
            |_| Ok((
                TextureUsage::SAMPLED,
                Format::R8G8B8A8Unorm,
                TextureAspect::Color
            ))
        ),
        invalid("texture is not an unordered access")
    );

    let range = DescriptorRange::new(uav_id, 0, 1);
    let (mut commands, list) = bound_list(&[range]);
    let mut views: HashSet<TextureViewId> = [view_a, view_b].into();
    assert_eq!(commands.recording(list, live(&heaps, &views)), Ok("list"));

    // Copy from staging UAV heap over bound UAV slot and then destroy view_b.
    let copied = heaps.get(staging_id).unwrap().records(0, 1);
    heaps.get_mut(uav_id).unwrap().store(0, copied);
    assert_eq!(
        heaps.get(uav_id).unwrap().resolve(&range),
        Ok((0x2_0000, vec![view_b]))
    );
    views.remove(&view_b);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Err(GpuError::InvalidHandle), Err(GpuError::InvalidHandle))
    );
}

#[test]
fn srv_storage_texture_view_write_and_copy_keep_t_sharp_liveness() {
    let view_a = TextureViewId::new(6, 0);
    let view_b = TextureViewId::new(7, 0);
    let mut heaps: Heaps<&str> = Heaps::new();
    let mut srv = heap(SRV, 3, 0x3_0000);
    let mut staging = Heap::<&str>::new(
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 1)
        },
        None,
        0,
    );
    staging.store(0, vec![Some(texture_record(view_b, 2, 4, 4))]);
    srv.store(
        0,
        vec![
            Some(texture_record(view_a, 1, 4, 4)),
            Some(v_sharp(0x1000, 64)),
            Some(texture_record(view_a, 1, 4, 4)),
        ],
    );

    let srv_id = heaps.insert(srv);
    let staging_id = heaps.insert(staging);
    let uav_only = TextureUsage {
        unordered_access: true,
        ..TextureUsage::NONE
    };
    // `Descriptor::StorageTexture` is accepted in an SRV heap with `unordered_access`,
    // and refused when `unordered_access` is missing.
    assert_eq!(
        check_write(
            heaps.get(srv_id).unwrap(),
            2,
            &[Descriptor::StorageTexture(view_a)],
            |_| Ok((uav_only, Format::R8G8B8A8Unorm, TextureAspect::Color))
        ),
        Ok(())
    );
    assert_eq!(
        check_write(
            heaps.get(srv_id).unwrap(),
            2,
            &[Descriptor::StorageTexture(view_a)],
            |_| Ok((
                TextureUsage::SAMPLED,
                Format::R8G8B8A8Unorm,
                TextureAspect::Color
            ))
        ),
        invalid("texture is not an unordered access")
    );

    let range = DescriptorRange::new(srv_id, 0, 3);
    let (mut commands, list) = bound_list(&[range]);
    let mut views: HashSet<TextureViewId> = [view_a, view_b].into();
    assert_eq!(commands.recording(list, live(&heaps, &views)), Ok("list"));

    // Copy StorageTexture T# from staging SRV heap into mixed SRV slot 2, then destroy view_b.
    let copied = heaps.get(staging_id).unwrap().records(0, 1);
    heaps.get_mut(srv_id).unwrap().store(2, copied);
    assert_eq!(
        heaps.get(srv_id).unwrap().resolve(&range),
        Ok((0x3_0000, vec![view_a, view_b]))
    );
    views.remove(&view_b);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Err(GpuError::InvalidHandle), Err(GpuError::InvalidHandle))
    );
}

#[test]
fn srv_2d_and_3d_sampled_views_share_one_heap() {
    let mock = MockHost::new();
    let tex_2d = mock
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view_2d = mock
        .create_texture_view(&TextureViewDesc::level_zero(tex_2d, Format::R8G8B8A8Unorm))
        .unwrap();
    let tex_3d = mock
        .create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view_3d = mock
        .create_texture_view(&TextureViewDesc {
            texture: tex_3d,
            dimension: TextureViewDimension::D3,
            format: Format::R8G8B8A8Unorm,
            aspect: gantry_host_api::resource::TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .unwrap();
    let srv_id = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 2))
        .unwrap();
    assert_eq!(
        mock.write_descriptors(
            srv_id,
            0,
            &[Descriptor::Texture(view_2d), Descriptor::Texture(view_3d)],
        ),
        Ok(())
    );

    let mut heaps: Heaps<&str> = Heaps::new();
    let mut srv = heap(SRV, 2, 0x4_0000);
    srv.store(
        0,
        vec![
            Some(texture_record(view_2d, 1, 4, 4)),
            Some(texture_record(view_3d, 2, 4, 4)),
        ],
    );
    let heap_id = heaps.insert(srv);
    assert_eq!(
        check_write(
            heaps.get(heap_id).unwrap(),
            0,
            &[Descriptor::Texture(view_2d), Descriptor::Texture(view_3d)],
            |_| Ok((
                TextureUsage::SAMPLED,
                Format::R8G8B8A8Unorm,
                TextureAspect::Color
            )),
        ),
        Ok(())
    );
    let range = DescriptorRange::new(heap_id, 0, 2);
    let (mut commands, list) = bound_list(&[range]);
    let mut views: HashSet<TextureViewId> = [view_2d, view_3d].into();
    assert_eq!(commands.recording(list, live(&heaps, &views)), Ok("list"));
    assert_eq!(
        heaps.get(heap_id).unwrap().resolve(&range),
        Ok((0x4_0000, vec![view_2d, view_3d]))
    );
    views.remove(&view_3d);
    assert_eq!(
        record_then_submit(&mut commands, list, live(&heaps, &views)),
        (Err(GpuError::InvalidHandle), Err(GpuError::InvalidHandle))
    );
}

#[test]
fn typed_buffer_view_words_cover_all_39_formats_and_worked_values() {
    let accepted: [(Format, u32, u32, bool); 39] = [
        (Format::R8Unorm, 1, 1, false),
        (Format::R8Snorm, 2, 1, false),
        (Format::R8Uint, 5, 1, false),
        (Format::R8Sint, 6, 1, false),
        (Format::R16Unorm, 7, 2, false),
        (Format::R16Snorm, 8, 2, false),
        (Format::R16Uint, 11, 2, false),
        (Format::R16Sint, 12, 2, false),
        (Format::R16Float, 13, 2, false),
        (Format::R8G8Unorm, 14, 2, false),
        (Format::R8G8Snorm, 15, 2, false),
        (Format::R8G8Uint, 18, 2, false),
        (Format::R8G8Sint, 19, 2, false),
        (Format::R32Uint, 20, 4, false),
        (Format::R32Sint, 21, 4, false),
        (Format::R32Float, 22, 4, false),
        (Format::R16G16Unorm, 23, 4, false),
        (Format::R16G16Snorm, 24, 4, false),
        (Format::R16G16Uint, 27, 4, false),
        (Format::R16G16Sint, 28, 4, false),
        (Format::R16G16Float, 29, 4, false),
        (Format::R11G11B10Float, 36, 4, false),
        (Format::R10G10B10A2Unorm, 50, 4, true),
        (Format::R10G10B10A2Uint, 54, 4, true),
        (Format::R8G8B8A8Unorm, 56, 4, true),
        (Format::R8G8B8A8Snorm, 57, 4, true),
        (Format::R8G8B8A8Uint, 60, 4, true),
        (Format::R8G8B8A8Sint, 61, 4, true),
        (Format::R32G32Uint, 62, 8, false),
        (Format::R32G32Sint, 63, 8, false),
        (Format::R32G32Float, 64, 8, false),
        (Format::R16G16B16A16Unorm, 65, 8, true),
        (Format::R16G16B16A16Snorm, 66, 8, true),
        (Format::R16G16B16A16Uint, 69, 8, true),
        (Format::R16G16B16A16Sint, 70, 8, true),
        (Format::R16G16B16A16Float, 71, 8, true),
        (Format::R32G32B32A32Uint, 75, 16, true),
        (Format::R32G32B32A32Sint, 76, 16, true),
        (Format::R32G32B32A32Float, 77, 16, true),
    ];
    let refused: [Format; 25] = [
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

    let address = 0xFFFF_ABCD_1234_5680u64;
    for (format, code, texel, has_alpha) in accepted {
        assert_eq!(typed_buffer_format(format), Some((code, has_alpha)));
        assert_eq!(format.buffer_texel_bytes(), Some(texel));
        let view = BufferView {
            format: Some(format),
            ..BufferView::raw(address, u64::from(texel) * 5)
        };
        let dst_sel = if has_alpha { 0xFAC } else { 0x3AC };
        let expected_w3 = 0x0100_0000 | (code << 12) | dst_sel;
        assert_eq!(
            buffer_record(&view, SRV),
            Ok(Record {
                words: [
                    address as u32,
                    ((address >> 32) as u32 & 0xFFFF) | (texel << 16),
                    5,
                    expected_w3,
                    0,
                    0,
                    0,
                    0,
                ],
                names: Names::Buffer,
            }),
            "{format:?}"
        );
    }

    // RFC 0012 section 10 worked values.
    assert_eq!(
        buffer_record(
            &BufferView {
                format: Some(Format::R32Uint),
                ..BufferView::raw(0x1000, 16)
            },
            SRV
        )
        .unwrap()
        .words[3],
        0x0101_43AC
    );
    assert_eq!(
        buffer_record(
            &BufferView {
                format: Some(Format::R8G8B8A8Unorm),
                ..BufferView::raw(0x1000, 16)
            },
            UAV
        )
        .unwrap()
        .words[3],
        0x0103_8FAC
    );

    for format in refused {
        assert_eq!(typed_buffer_format(format), None);
        assert_eq!(format.buffer_texel_bytes(), None);
        assert_eq!(
            buffer_record(
                &BufferView {
                    format: Some(format),
                    ..BufferView::raw(address, 64)
                },
                SRV
            ),
            unsupported("typed buffer view format"),
            "{format:?}"
        );
    }
}

#[test]
fn typed_buffer_view_rows_enforce_exact_rfc_0012_order_and_match_mock() {
    let mock = MockHost::new();
    let mock_cbv = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(CBV, 4))
        .unwrap();
    let mock_srv = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 4))
        .unwrap();
    let mock_uav = mock
        .create_descriptor_heap(&DescriptorHeapDesc::new(UAV, 4))
        .unwrap();

    let vk_cbv = heap(CBV, 4, 0);
    let vk_srv = heap(SRV, 4, 0);
    let vk_uav = heap(UAV, 4, 0);

    let typed = |address, size, stride, format| {
        Descriptor::Buffer(BufferView {
            address,
            size,
            stride,
            format: Some(format),
        })
    };

    // Exact RFC 0012 section 8 row order (1..=9; row 4 is true on both hosts).
    let cases = [
        // Row 1 beats rows 2, 3, 5, 6, 7, 8, 9.
        (
            CBV,
            typed(1u64 << 48 | 2, 17, 16, Format::Bc1Unorm),
            invalid("structured buffer view cannot have a format"),
        ),
        // Row 2 beats rows 3, 9 (untyped structured).
        (
            SRV,
            Descriptor::Buffer(BufferView::structured(0x1002, 17, 16)),
            invalid("structured buffer view size"),
        ),
        // Row 3 (untyped views) beats row 9 (buffer view size / 48-bit address).
        (
            CBV,
            Descriptor::Buffer(BufferView::raw((1u64 << 48) + 2, 1 << 32)),
            invalid("buffer view alignment"),
        ),
        // Row 5 beats rows 6, 7, 8, 9 even when address % 4 != 0.
        (
            CBV,
            typed((1u64 << 48) + 2, 3, 0, Format::Bc1Unorm),
            invalid("typed constant buffer view"),
        ),
        // Row 6 beats rows 7, 8, 9.
        (
            SRV,
            typed(1u64 << 48, 3, 0, Format::D32Float),
            unsupported("typed buffer view format"),
        ),
        // Row 7 beats rows 8, 9.
        (
            UAV,
            typed(
                (1u64 << 48) + 4,
                u64::from(u32::MAX) * 8 + 4,
                0,
                Format::R32G32Float,
            ),
            invalid("typed buffer view size"),
        ),
        // Row 8 beats row 9 across 2-, 4-, 8-, and 16-byte texels.
        (
            SRV,
            typed((1u64 << 48) + 1, 2, 0, Format::R16Uint),
            invalid("typed buffer view alignment"),
        ),
        (
            SRV,
            typed((1u64 << 48) + 3, 2, 0, Format::R16Uint),
            invalid("typed buffer view alignment"),
        ),
        (
            SRV,
            typed((1u64 << 48) + 1, 2, 0, Format::R8G8Uint),
            invalid("typed buffer view alignment"),
        ),
        (
            SRV,
            typed((1u64 << 48) + 2, 4, 0, Format::R32Float),
            invalid("typed buffer view alignment"),
        ),
        (
            SRV,
            typed(
                (1u64 << 48) + 4,
                (u64::from(u32::MAX) + 1) * 8,
                0,
                Format::R32G32Float,
            ),
            invalid("typed buffer view alignment"),
        ),
        (
            UAV,
            typed(0x1008, 16, 0, Format::R32G32B32A32Float),
            invalid("typed buffer view alignment"),
        ),
        // Row 9a (`buffer view size`) beats row 9b (`buffer address above 48 bits`).
        (
            SRV,
            typed(
                1u64 << 48,
                (u64::from(u32::MAX) + 1) * 4,
                0,
                Format::R32Uint,
            ),
            unsupported("buffer view size"),
        ),
        (
            SRV,
            typed(1u64 << 48, 16, 0, Format::R32Uint),
            unsupported("buffer address above 48 bits"),
        ),
    ];

    for (kind, desc, expected) in cases {
        let (mock_heap, vk_heap) = match kind {
            CBV => (mock_cbv, &vk_cbv),
            SRV => (mock_srv, &vk_srv),
            UAV => (mock_uav, &vk_uav),
            _ => unreachable!(),
        };
        let vk_res = check_write(vk_heap, 0, &[desc], |_| unreachable!());
        let mock_res = mock.write_descriptors(mock_heap, 0, &[desc]);
        assert_eq!(vk_res, expected, "{kind:?} {desc:?}");
        assert_eq!(mock_res, expected, "{kind:?} {desc:?}");
        let Descriptor::Buffer(view) = desc else {
            unreachable!();
        };
        assert_eq!(
            buffer_record(&view, kind).map(drop),
            expected,
            "{kind:?} {view:?}"
        );
    }

    // Element-aligned 1-byte and 2-byte typed views succeed across MockHost,
    // check_write, and buffer_record.
    let sub4_ok = [
        (SRV, typed(0x1001, 1, 0, Format::R8Uint)),
        (UAV, typed(0x1001, 1, 0, Format::R8Uint)),
        (SRV, typed(0x1002, 2, 0, Format::R16Uint)),
        (UAV, typed(0x1002, 2, 0, Format::R16Uint)),
        (SRV, typed(0x1002, 2, 0, Format::R8G8Uint)),
        (UAV, typed(0x1002, 2, 0, Format::R8G8Uint)),
    ];
    for (kind, desc) in sub4_ok {
        let (mock_heap, vk_heap) = if kind == SRV {
            (mock_srv, &vk_srv)
        } else {
            (mock_uav, &vk_uav)
        };
        assert_eq!(check_write(vk_heap, 0, &[desc], |_| unreachable!()), Ok(()));
        assert_eq!(mock.write_descriptors(mock_heap, 0, &[desc]), Ok(()));
        let Descriptor::Buffer(view) = desc else {
            unreachable!();
        };
        assert!(buffer_record(&view, kind).is_ok(), "{kind:?} {view:?}");
    }
}

#[test]
fn heap_has_non_buffer_detects_texture_and_sampler_records() {
    let mut srv = heap(SRV, 4, 0x1000);
    assert!(!srv.has_non_buffer(0, 4));

    srv.store(
        0,
        vec![Some(v_sharp(0x2000, 32)), Some(v_sharp(0x3000, 32))],
    );
    assert!(!srv.has_non_buffer(0, 4));
    assert!(!srv.has_non_buffer(0, 0));

    let view = TextureViewId::new(1, 0);
    srv.store(2, vec![Some(texture_record(view, 7, 4, 4))]);
    assert!(!srv.has_non_buffer(0, 2));
    assert!(srv.has_non_buffer(2, 1));
    assert!(srv.has_non_buffer(0, 4));
    assert!(!srv.has_non_buffer(3, 1));

    let mut samp = heap(SAMPLER, 2, 0x4000);
    assert!(!samp.has_non_buffer(0, 2));
    samp.store(1, vec![Some(sampler_record(3))]);
    assert!(!samp.has_non_buffer(0, 1));
    assert!(samp.has_non_buffer(1, 1));
    assert!(samp.has_non_buffer(0, 2));
}

#[test]
fn write_records_to_ptr_matches_record_bytes_and_bounds() {
    use super::heaps::{record_bytes, RECORD_BLOCK};
    use super::records::write_records_to_ptr;

    let view = TextureViewId::new(3, 1);
    let view_records = vec![
        None,
        Some(v_sharp(0x2000, 64)),
        Some(
            counted_buffer_record(&BufferView::raw(0x4000, 128), 0xFFFF_8000_0000_1000, UAV)
                .unwrap(),
        ),
        Some(texture_record(view, 9, 16, 8)),
        None,
    ];
    let expected = record_bytes(VIEW_STRIDE, &view_records);
    let total_slots = 12usize;
    let first = 3u32;
    let mut mem = vec![0xAAu8; total_slots * VIEW_STRIDE as usize];
    let size = mem.len() as u64;
    unsafe { write_records_to_ptr(mem.as_mut_ptr(), size, VIEW_STRIDE, first, &view_records) }
        .unwrap();
    let start = first as usize * VIEW_STRIDE as usize;
    assert_eq!(&mem[..start], &vec![0xAAu8; start][..]);
    assert_eq!(&mem[start..start + expected.len()], &expected[..]);
    assert_eq!(
        &mem[start + expected.len()..],
        &vec![0xAAu8; mem.len() - start - expected.len()][..]
    );

    // Out-of-range write fails without mutating memory.
    let snapshot = mem.clone();
    assert_eq!(
        unsafe { write_records_to_ptr(mem.as_mut_ptr(), size, VIEW_STRIDE, 10, &view_records) },
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        unsafe {
            write_records_to_ptr(mem.as_mut_ptr(), size, VIEW_STRIDE, u32::MAX, &view_records)
        },
        Err(GpuError::OutOfRange)
    );
    assert_eq!(mem, snapshot);

    // Empty write is a no-op even at the end of the buffer.
    assert_eq!(
        unsafe {
            write_records_to_ptr(mem.as_mut_ptr(), size, VIEW_STRIDE, total_slots as u32, &[])
        },
        Ok(())
    );

    // Sampler stride (16 bytes).
    let sampler_records = vec![
        Some(sampler_record_for(4, &(&SamplerDesc::default()).into())),
        None,
        Some(sampler_record(7)),
    ];
    let expected_s = record_bytes(SAMPLER_STRIDE, &sampler_records);
    let mut smem = vec![0x55u8; 6 * SAMPLER_STRIDE as usize];
    let ssize = smem.len() as u64;
    unsafe {
        write_records_to_ptr(
            smem.as_mut_ptr(),
            ssize,
            SAMPLER_STRIDE,
            2,
            &sampler_records,
        )
    }
    .unwrap();
    assert_eq!(&smem[..32], &[0x55u8; 32]);
    assert_eq!(&smem[32..32 + expected_s.len()], &expected_s[..]);
    assert_eq!(&smem[32 + expected_s.len()..], &[0x55u8; 16]);

    // Sanity: record_block constant matches boundary used below.
    assert_eq!(RECORD_BLOCK, 1024);
}

#[test]
fn store_with_across_record_blocks_matches_store() {
    use super::heaps::RECORD_BLOCK;

    let count = (RECORD_BLOCK + 16) as u32;
    let first = (RECORD_BLOCK - 4) as u32;
    let mut via_store = heap(SRV, count, 0x10_0000);
    let mut via_store_with = heap(SRV, count, 0x10_0000);

    let initial = vec![
        Some(v_sharp(0x1000, 16)),
        None,
        Some(texture_record(TextureViewId::new(1, 0), 2, 4, 4)),
        Some(v_sharp(0x2000, 32)),
        None,
        Some(texture_record(TextureViewId::new(2, 0), 3, 8, 8)),
        Some(v_sharp(0x3000, 48)),
        None,
    ];
    let next = vec![
        Some(v_sharp(0x4000, 64)),
        Some(v_sharp(0x5000, 80)),
        Some(v_sharp(0x6000, 96)),
        None,
        Some(texture_record(TextureViewId::new(4, 0), 5, 2, 2)),
        Some(v_sharp(0x7000, 112)),
        None,
        Some(v_sharp(0x8000, 128)),
    ];

    assert_eq!(via_store.store(first, initial.clone()), vec![]);
    let mut seen_init = Vec::new();
    via_store_with.store_with(first, initial, |slot, old| seen_init.push((slot, old)));
    assert_eq!(
        seen_init,
        (first..first + 8).map(|s| (s, None)).collect::<Vec<_>>()
    );

    let expected_replaced = via_store.store(first, next.clone());
    let mut actual_replaced = Vec::new();
    let mut seen_slots = Vec::new();
    via_store_with.store_with(first, next, |slot, old| {
        seen_slots.push(slot);
        actual_replaced.extend(old);
    });
    assert_eq!(seen_slots, (first..first + 8).collect::<Vec<_>>());
    assert_eq!(actual_replaced, expected_replaced);
    assert_eq!(via_store_with.bytes(first, 8), via_store.bytes(first, 8));
}

#[test]
fn check_write_runs_validates_all_runs_and_empty_policy() {
    use super::heaps::check_write_runs;

    let srv = heap(SRV, 4, 0x1000);
    let buf = Descriptor::Buffer(BufferView::raw(0x2000, 16));
    let unaligned = Descriptor::Buffer(BufferView::raw(0x2002, 16));
    let sampler = Descriptor::Sampler(SamplerDesc::default());
    let view = |_: TextureViewId| Err(GpuError::InvalidHandle);

    // Empty runs are skipped when `check_empty` is false.
    assert_eq!(
        check_write_runs(&srv, &[(99, &[]), (1, &[buf])], false, view),
        Ok(())
    );
    assert_eq!(
        check_write_runs(&srv, &[(99, &[])], true, view),
        Err(GpuError::OutOfRange)
    );
    // Out-of-range or invalid descriptor in a later run rejects the whole batch.
    assert_eq!(
        check_write_runs(&srv, &[(0, &[buf]), (3, &[buf, buf])], false, view),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        check_write_runs(&srv, &[(0, &[buf]), (2, &[unaligned])], false, view),
        invalid("buffer view alignment")
    );
    assert_eq!(
        check_write_runs(&srv, &[(0, &[buf]), (1, &[sampler])], false, view),
        invalid("descriptor kind mismatch")
    );
}

#[test]
fn blocks_has_non_buffer_matches_records_across_blocks() {
    use super::heaps::RECORD_BLOCK;

    let mut heaps = Heaps::<&'static str>::new();
    let id = heaps.insert(heap(SRV, (RECORD_BLOCK + 8) as u32, 0x1000));
    let first = (RECORD_BLOCK - 2) as u32;
    let range = DescriptorRange::new(id, first, 4);
    {
        let mut blocks = heaps.blocks(&[], &[range]).unwrap();
        assert!(!blocks.has_non_buffer(&range));
        let recs = [
            Some(v_sharp(0x2000, 16)),
            Some(v_sharp(0x3000, 16)),
            Some(texture_record(TextureViewId::new(1, 0), 5, 4, 4)),
            None,
        ];
        blocks.store(id, first, &recs);
        assert!(blocks.has_non_buffer(&range));
        assert!(!blocks.has_non_buffer(&DescriptorRange::new(id, first, 2)));
        assert!(blocks.has_non_buffer(&DescriptorRange::new(id, first + 2, 1)));
    }
    // `store_with` notifies every slot across block boundaries.
    let mut blocks = heaps.blocks(&[], &[range]).unwrap();
    let mut overwritten = Vec::new();
    let replacement = [
        Some(v_sharp(0x4000, 16)),
        None,
        Some(v_sharp(0x5000, 16)),
        Some(v_sharp(0x6000, 16)),
    ];
    blocks.store_with(id, first, &replacement, |slot, old| {
        overwritten.push((slot, old.map(|r| r.names)));
    });
    assert_eq!(
        overwritten,
        vec![
            (first, Some(Names::Buffer)),
            (first + 1, Some(Names::Buffer)),
            (first + 2, Some(Names::Texture(TextureViewId::new(1, 0)))),
            (first + 3, None),
        ]
    );
    assert!(!blocks.has_non_buffer(&range));
}

#[test]
fn batched_descriptor_runs_match_sequential_memory_scrub_and_retirement() {
    use super::heaps::check_write_runs;
    use super::records::write_records_to_ptr;
    use super::scrub::{HeapMemory, Scrub};

    struct World {
        heap: Heap<&'static str>,
        heap_id: DescriptorHeapId,
        memory: Vec<u8>,
        scrub: Scrub,
        slots: TextureSlots<u32>,
    }

    impl World {
        fn new(kind: DescriptorKind, count: u32) -> Self {
            let h = heap(kind, count, 0x10_0000);
            let mem = vec![0u8; h.bytes_len() as usize];
            Self {
                heap: h,
                heap_id: DescriptorHeapId::new(1, 0),
                memory: mem,
                scrub: Scrub::default(),
                slots: TextureSlots::new(16),
            }
        }

        fn apply_runs(
            &mut self,
            runs: &[(u32, &[Descriptor])],
            last: u64,
            completed: u64,
            sampler_map: &HashMap<u32, u32>,
        ) -> GpuResult<()> {
            let view_meta = |_: TextureViewId| {
                Ok((
                    TextureUsage {
                        sampled: true,
                        unordered_access: true,
                        ..TextureUsage::NONE
                    },
                    Format::R8G8B8A8Unorm,
                    TextureAspect::Color,
                ))
            };
            check_write_runs(&self.heap, runs, false, view_meta)?;
            let mut materialized: Vec<(u32, Vec<Option<Record>>, Vec<Option<SetSlot>>)> =
                Vec::new();
            for &(first, descs) in runs {
                if descs.is_empty() {
                    continue;
                }
                let mut recs = Vec::with_capacity(descs.len());
                let mut named = Vec::with_capacity(descs.len());
                for desc in descs {
                    match desc {
                        Descriptor::Buffer(v) => {
                            recs.push(Some(buffer_record(v, self.heap.desc.kind)?));
                            named.push(None);
                        }
                        Descriptor::CountedBuffer {
                            view,
                            counter_address,
                        } => {
                            recs.push(Some(counted_buffer_record(
                                view,
                                *counter_address,
                                self.heap.desc.kind,
                            )?));
                            named.push(None);
                        }
                        Descriptor::Texture(view) => {
                            let slot = view.index() + 1;
                            recs.push(Some(texture_record(*view, slot, 4, 4)));
                            named.push(Some(SetSlot::Image(slot)));
                        }
                        Descriptor::StorageTexture(view) => {
                            let slot = view.index() + 1;
                            recs.push(Some(texture_record(*view, slot, 4, 4)));
                            named.push(Some(SetSlot::StorageImage(slot)));
                        }
                        Descriptor::Sampler(s) => {
                            let key = (s.min_lod * 100.0) as u32;
                            let payload = *sampler_map.get(&key).unwrap_or(&key);
                            let slot = self.slots.acquire_sampler(
                                s,
                                completed,
                                |_| {},
                                |_| Ok(payload),
                            )?;
                            recs.push(Some(sampler_record_for(slot, &s.into())));
                            named.push(None);
                        }
                        _ => return Err(GpuError::InvalidArgument("descriptor kind mismatch")),
                    }
                }
                materialized.push((first, recs, named));
            }
            let stride = self.heap.stride();
            let base = self.memory.as_mut_ptr();
            let size = self.memory.len() as u64;
            let hm = unsafe { HeapMemory::new(base, size, stride) };
            let mut replaced_samplers = Vec::new();
            for (first, recs, named) in materialized {
                unsafe { write_records_to_ptr(base, size, stride, first, &recs) }?;
                self.heap.store_with(first, recs, |slot, old| {
                    let old_tex = if let Some(old) = old {
                        if let Some(s) = old.sampler_slot() {
                            replaced_samplers.push(s);
                        }
                        matches!(old.names, Names::Texture(_))
                    } else {
                        false
                    };
                    let new_slot = named[(slot - first) as usize];
                    if old_tex || new_slot.is_some() {
                        self.scrub.set(self.heap_id, slot, new_slot, Some(hm));
                    }
                });
            }
            for s in replaced_samplers {
                self.slots.retire(last, SetSlot::Record(s));
            }
            let _ = self.slots.due(completed);
            Ok(())
        }
    }

    let buf_a = Descriptor::Buffer(BufferView::raw(0x2000, 64));
    let buf_b = Descriptor::Buffer(BufferView::raw(0x3000, 128));
    let counted = Descriptor::CountedBuffer {
        view: BufferView::raw(0x4000, 32),
        counter_address: 0x5000,
    };
    let tex_1 = Descriptor::Texture(TextureViewId::new(1, 0));
    let tex_2 = Descriptor::StorageTexture(TextureViewId::new(2, 0));
    let runs: &[(u32, &[Descriptor])] = &[
        (0, &[]),
        (1, &[buf_a, tex_1]),
        (3, &[counted, tex_2]),
        (2, &[buf_b]), // overwrites tex_1 -> must drop scrub entry for slot 2!
        (5, &[]),
        (6, &[tex_1, buf_a]),
    ];

    let mut seq = World::new(UAV, 8);
    let mut batched = World::new(UAV, 8);
    let empty_map = HashMap::new();
    for run in runs {
        seq.apply_runs(std::slice::from_ref(run), 10, 0, &empty_map)
            .unwrap();
    }
    batched.apply_runs(runs, 10, 0, &empty_map).unwrap();
    assert_eq!(batched.memory, seq.memory);
    for slot in 0..8 {
        assert_eq!(batched.heap.record(slot), seq.heap.record(slot));
        assert_eq!(
            batched.scrub.slot_of(batched.heap_id, slot),
            seq.scrub.slot_of(seq.heap_id, slot)
        );
    }

    // Atomic error: a bad descriptor in a later run must leave earlier slots unchanged.
    let before_mem = batched.memory.clone();
    let before_records: Vec<_> = (0..8).map(|s| batched.heap.record(s)).collect();
    let before_scrub: Vec<_> = (0..8)
        .map(|s| batched.scrub.slot_of(batched.heap_id, s))
        .collect();
    let bad = Descriptor::Buffer(BufferView::raw(0x2002, 16));
    assert_eq!(
        batched.apply_runs(&[(0, &[buf_a]), (7, &[bad])], 11, 0, &empty_map),
        invalid("buffer view alignment")
    );
    assert_eq!(
        batched.apply_runs(&[(0, &[buf_a]), (7, &[buf_a, buf_b])], 11, 0, &empty_map),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(batched.memory, before_mem);
    assert_eq!(
        (0..8).map(|s| batched.heap.record(s)).collect::<Vec<_>>(),
        before_records
    );
    assert_eq!(
        (0..8)
            .map(|s| batched.scrub.slot_of(batched.heap_id, s))
            .collect::<Vec<_>>(),
        before_scrub
    );

    // Sampler heap: batched vs sequential retirement parity.
    let s1 = Descriptor::Sampler(SamplerDesc {
        min_lod: 1.0,
        ..SamplerDesc::default()
    });
    let s2 = Descriptor::Sampler(SamplerDesc {
        min_lod: 2.0,
        ..SamplerDesc::default()
    });
    let mut seq_s = World::new(SAMPLER, 4);
    let mut bat_s = World::new(SAMPLER, 4);
    let s_init: &[(u32, &[Descriptor])] = &[(0, &[s1, s2])];
    let s_overwrite: &[(u32, &[Descriptor])] = &[(0, &[s2]), (1, &[s1])];
    for run in s_init.iter().chain(s_overwrite.iter()) {
        seq_s
            .apply_runs(std::slice::from_ref(run), 5, 0, &empty_map)
            .unwrap();
    }
    bat_s.apply_runs(s_init, 5, 0, &empty_map).unwrap();
    bat_s.apply_runs(s_overwrite, 5, 0, &empty_map).unwrap();
    assert_eq!(bat_s.memory, seq_s.memory);
    assert_eq!(bat_s.slots.due(4), seq_s.slots.due(4));
    assert_eq!(bat_s.slots.due(5), seq_s.slots.due(5));
}

#[test]
fn retired_due_fast_path_and_non_monotonic_order() {
    use super::roots::{RetiredRoot, Roots};

    // TextureSlots: non-monotonic retirement values preserve FIFO order of freed slots.
    let mut slots: TextureSlots<u32> = TextureSlots::new(8);
    assert!(slots.due(0).is_empty());
    let mut imgs = Vec::new();
    for _ in 0..4 {
        imgs.push(slots.acquire_image(0, |_| {}, |_| Ok(())).unwrap());
    }
    assert!(slots.retire(10, SetSlot::Image(imgs[0])));
    assert!(slots.retire(3, SetSlot::Image(imgs[1])));
    assert!(slots.retire(7, SetSlot::Image(imgs[2])));
    assert!(slots.retire(3, SetSlot::Image(imgs[3])));

    // Fast path: nothing due below min (3).
    assert!(slots.due(2).is_empty());
    assert!(slots.take_freed().is_empty());

    // Mature value 3 -> frees imgs[1], imgs[3] in FIFO order; next min is 7.
    assert!(slots.due(3).is_empty());
    assert_eq!(
        slots.take_freed(),
        vec![SetSlot::Image(imgs[1]), SetSlot::Image(imgs[3])]
    );
    assert!(slots.due(6).is_empty());
    assert!(slots.take_freed().is_empty());

    // Mature value 7 -> frees imgs[2]; next min is 10.
    assert!(slots.due(7).is_empty());
    assert_eq!(slots.take_freed(), vec![SetSlot::Image(imgs[2])]);
    assert!(slots.due(9).is_empty());
    assert!(slots.take_freed().is_empty());

    // Mature value 10 -> frees imgs[0].
    assert!(slots.due(10).is_empty());
    assert_eq!(slots.take_freed(), vec![SetSlot::Image(imgs[0])]);
    assert!(!slots.has_retired());

    // Heaps: non-monotonic retirement values.
    let mut heaps = Heaps::<&'static str>::new();
    let h1 = heaps.insert(Heap::new(DescriptorHeapDesc::new(SRV, 1), Some("a"), 0));
    let h2 = heaps.insert(Heap::new(DescriptorHeapDesc::new(SRV, 1), Some("b"), 0));
    let h3 = heaps.insert(Heap::new(DescriptorHeapDesc::new(SRV, 1), Some("c"), 0));
    assert_eq!(heaps.destroy(h1, 10, 0).unwrap().memory, None);
    assert_eq!(heaps.destroy(h2, 3, 0).unwrap().memory, None);
    assert_eq!(heaps.destroy(h3, 7, 0).unwrap().memory, None);
    assert!(heaps.due(2).is_empty());
    assert_eq!(heaps.due(3), vec!["b"]);
    assert!(heaps.due(6).is_empty());
    assert_eq!(heaps.due(7), vec!["c"]);
    assert!(heaps.due(9).is_empty());
    assert_eq!(heaps.due(10), vec!["a"]);
    assert!(!heaps.has_retired());

    // Roots: non-monotonic retirement values.
    let mut roots = Roots::<&'static str, &'static str>::new();
    let layout = std::sync::Arc::new(root_layout(&RootSignatureDesc::new(&[]), 32).unwrap());
    let s1 = roots.signatures.insert(super::roots::Signature {
        layout: layout.clone(),
        payload: "s1",
        sampler_table: 0,
    });
    let s2 = roots.signatures.insert(super::roots::Signature {
        layout: layout.clone(),
        payload: "s2",
        sampler_table: 0,
    });
    let s3 = roots.signatures.insert(super::roots::Signature {
        layout,
        payload: "s3",
        sampler_table: 0,
    });
    assert_eq!(roots.destroy_signature(s1, 10, 0), None);
    assert_eq!(roots.destroy_signature(s2, 3, 0), None);
    assert_eq!(roots.destroy_signature(s3, 7, 0), None);
    assert!(roots.due(2).is_empty());
    assert_eq!(roots.due(3), vec![RetiredRoot::Signature("s2")]);
    assert!(roots.due(6).is_empty());
    assert_eq!(roots.due(7), vec![RetiredRoot::Signature("s3")]);
    assert!(roots.due(9).is_empty());
    assert_eq!(roots.due(10), vec![RetiredRoot::Signature("s1")]);
    assert!(!roots.has_retired());
}

#[test]
fn plan_non_buffer_plans_samplers_without_texture_table() {
    use super::records::{plan_non_buffer, Planned};
    use gantry_host_api::descriptor::SamplerDescEx;

    let legacy = SamplerDesc::default();
    let extended = SamplerDescEx::from_legacy(&legacy);

    // Regression: sampler-heap writes pass `textures = None` (skipping the
    // texture-table write lock) and must succeed instead of returning
    // `GpuError::InvalidHandle`.
    let planned_legacy = plan_non_buffer(
        Option::<()>::None,
        &Descriptor::Sampler(legacy),
        |_, _, _| unreachable!("sampler must not touch texture table"),
        |desc| Ok(Planned::Sampler(desc)),
    )
    .unwrap();
    assert!(matches!(planned_legacy, Planned::Sampler(desc) if desc == extended));

    let planned_ex = plan_non_buffer(
        Option::<()>::None,
        &Descriptor::SamplerEx(extended),
        |_, _, _| unreachable!("sampler must not touch texture table"),
        |desc| Ok(Planned::Sampler(desc)),
    )
    .unwrap();
    assert!(matches!(planned_ex, Planned::Sampler(desc) if desc == extended));

    // Texture descriptors still require a texture table.
    let view = TextureViewId::new(1, 0);
    for desc in [Descriptor::Texture(view), Descriptor::StorageTexture(view)] {
        let err = plan_non_buffer(
            Option::<()>::None,
            &desc,
            |_, _, _| unreachable!(),
            |_| unreachable!(),
        );
        assert!(matches!(err, Err(GpuError::InvalidHandle)));
    }

    // Texture descriptors forward the storage flag when `textures` is present.
    for (desc, expect_storage) in [
        (Descriptor::Texture(view), false),
        (Descriptor::StorageTexture(view), true),
    ] {
        let mut saw = None;
        let _ = plan_non_buffer(
            Some(42u32),
            &desc,
            |token, got_view, storage| {
                saw = Some((token, got_view, storage));
                Ok(Planned::Ready(v_sharp(0x2000, 16)))
            },
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(saw, Some((42u32, view, expect_storage)));
    }
}

#[test]
fn prepare_runs_fused_preserves_error_precedence_and_atomicity() {
    use super::records::Planned;
    use super::records_shared::prepare_runs_fused;
    use super::textures::TextureTable;

    struct SlotPayload {
        slot: Option<u32>,
        storage_slot: Option<u32>,
        storage_slot_r64: Option<u32>,
    }

    let mut textures = TextureTable::<(), SlotPayload>::new();
    let tex_desc = TextureDesc::texture_2d(
        8,
        8,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    let tex = textures.insert(tex_desc, (), 0);
    let slotted_view = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(11),
            storage_slot: None,
            storage_slot_r64: None,
        },
    );
    let unslotted_view = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: None,
            storage_slot: None,
            storage_slot_r64: None,
        },
    );
    let bad_tex = textures.insert(
        TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED),
        (),
        0,
    );
    let host_err_view = textures.insert_view(
        TextureViewDesc::level_zero(bad_tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(12),
            storage_slot: None,
            storage_slot_r64: None,
        },
    );
    let (gone_tex, dead_view) = {
        let t = textures.insert(tex_desc, (), 0);
        let v = textures.insert_view(
            TextureViewDesc::level_zero(t, Format::R8G8B8A8Unorm),
            SlotPayload {
                slot: Some(13),
                storage_slot: None,
                storage_slot_r64: None,
            },
        );
        (t, v)
    };
    let _ = textures.destroy(gone_tex, 0);

    let srv_heap = heap(SRV, 8, 0x1000);
    let ok_buf = Descriptor::Buffer(BufferView::raw(0x2000, 64));
    let unaligned_buf = Descriptor::Buffer(BufferView::raw(0x2002, 16));
    let above_48_buf = Descriptor::Buffer(BufferView::raw(1 << 48, 64));
    let sampler = Descriptor::Sampler(SamplerDesc::default());
    let tex_slotted = Descriptor::Texture(slotted_view);
    let tex_unslotted = Descriptor::Texture(unslotted_view);
    let tex_host_err = Descriptor::Texture(host_err_view);
    let tex_dead = Descriptor::Texture(dead_view);

    let plan_tex = |view: TextureViewId,
                    desc: &TextureViewDesc,
                    _payload: &SlotPayload,
                    t_desc: &TextureDesc,
                    kind: DescriptorKind,
                    is_storage: bool| {
        if view == host_err_view {
            return Err(GpuError::Unsupported("texture slot filter"));
        }
        let (w, h, _) = t_desc.mip_extent(desc.base_mip);
        Ok(Planned::Texture {
            view,
            dimension: desc.dimension,
            width: w,
            height: h,
            depth_or_layers: 1,
            storage: is_storage || kind == UAV,
            format_field: 0,
        })
    };
    let taken = |_desc: &TextureViewDesc, p: &SlotPayload, _t: &TextureDesc, storage: bool| {
        if storage {
            p.storage_slot.map(|s| (s, p.storage_slot_r64.unwrap_or(0)))
        } else {
            p.slot.map(|s| (s, 0))
        }
    };
    let check_backing = |_: &Heap<&'static str>, _: u32, _: u32| Ok(());

    // Later MockHost errors beat earlier host-specific errors (Unsupported).
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[above_48_buf, tex_slotted]), (2, &[tex_dead])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::InvalidHandle)
    );
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[tex_host_err]), (1, &[unaligned_buf])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::InvalidArgument("buffer view alignment"))
    );
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[tex_host_err]), (1, &[sampler])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::InvalidArgument("descriptor kind mismatch"))
    );
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[tex_host_err]), (7, &[ok_buf, ok_buf])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::OutOfRange)
    );

    // Backing-buffer failure in an earlier run also yields to a later MockHost error.
    let fail_backing = |_: &Heap<&'static str>, first: u32, _: u32| {
        if first == 0 {
            Err(GpuError::Unsupported("host-visible memory"))
        } else {
            Ok(())
        }
    };
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[ok_buf]), (1, &[unaligned_buf])],
            false,
            0,
            fail_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::InvalidArgument("buffer view alignment"))
    );

    // All-or-nothing atomicity: an unslotted valid view followed by a host-specific
    // error returns Err instead of NeedsSlots, so no slot is minted.
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[ok_buf, tex_unslotted, tex_host_err])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::Unsupported("texture slot filter"))
    );

    // Invalid view with textures = None fails cleanly.
    assert_eq!(
        prepare_runs_fused(
            &srv_heap,
            Option::<&TextureTable<(), SlotPayload>>::None,
            &[(0, &[tex_slotted])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .err(),
        Some(GpuError::InvalidHandle)
    );
}

#[test]
fn prepare_runs_fused_mints_only_missing_slots_and_handles_destroy_epoch() {
    use super::records::Planned;
    use super::records_shared::{fill_missing_records, prepare_runs_fused, PrepareOutcome};
    use super::textures::TextureTable;

    struct SlotPayload {
        slot: Option<u32>,
        storage_slot: Option<u32>,
    }

    let mut textures = TextureTable::<(), SlotPayload>::new();
    let tex_desc = TextureDesc::texture_2d(
        16,
        16,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    let tex = textures.insert(tex_desc, (), 0);
    let slotted_a = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(5),
            storage_slot: Some(6),
        },
    );
    let unslotted_b = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: None,
            storage_slot: None,
        },
    );
    let unrelated = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(99),
            storage_slot: None,
        },
    );

    let srv_heap = heap(SRV, 64, 0x1000);
    let buf = Descriptor::Buffer(BufferView::raw(0x4000, 128));
    let batch: &[(u32, &[Descriptor])] = &[
        (
            0,
            &[
                buf,
                Descriptor::Texture(slotted_a),
                Descriptor::Texture(unslotted_b),
                Descriptor::Texture(unslotted_b), // duplicate -> deduplicated
                Descriptor::StorageTexture(unslotted_b), // distinct storage flag
            ],
        ),
        (8, &[Descriptor::StorageTexture(slotted_a), buf]),
    ];

    let plan_tex = |view: TextureViewId,
                    desc: &TextureViewDesc,
                    _payload: &SlotPayload,
                    t_desc: &TextureDesc,
                    kind: DescriptorKind,
                    is_storage: bool| {
        let (w, h, _) = t_desc.mip_extent(desc.base_mip);
        Ok(Planned::Texture {
            view,
            dimension: desc.dimension,
            width: w,
            height: h,
            depth_or_layers: 1,
            storage: is_storage || kind == UAV,
            format_field: 0,
        })
    };
    let taken = |_desc: &TextureViewDesc, p: &SlotPayload, _t: &TextureDesc, storage: bool| {
        if storage {
            p.storage_slot.map(|s| (s, 0))
        } else {
            p.slot.map(|s| (s, 0))
        }
    };
    let check_backing = |_: &Heap<&'static str>, _: u32, _: u32| Ok(());

    let outcome = prepare_runs_fused(
        &srv_heap,
        Some(&textures),
        batch,
        false,
        0,
        check_backing,
        plan_tex,
        taken,
    )
    .ok()
    .expect("prepare succeeds");
    let (mut prepared, missing, saved_epoch) = match outcome {
        PrepareOutcome::NeedsSlots {
            prepared,
            missing,
            tex_epoch,
        } => (prepared, missing, tex_epoch),
        _ => panic!("expected NeedsSlots"),
    };
    // Only the two unique missing pairs are requested.
    assert_eq!(
        missing.unique,
        vec![(unslotted_b, false), (unslotted_b, true)]
    );
    assert_eq!(missing.entries.len(), 3);
    assert_eq!(saved_epoch, textures.destroy_epoch());

    // Build expected batch with all slots already populated.
    let mut ref_textures = TextureTable::<(), SlotPayload>::new();
    let ref_tex = ref_textures.insert(tex_desc, (), 0);
    let ref_a = ref_textures.insert_view(
        TextureViewDesc::level_zero(ref_tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(5),
            storage_slot: Some(6),
        },
    );
    let ref_b = ref_textures.insert_view(
        TextureViewDesc::level_zero(ref_tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(21),
            storage_slot: Some(22),
        },
    );
    let ref_batch: &[(u32, &[Descriptor])] = &[
        (
            0,
            &[
                buf,
                Descriptor::Texture(ref_a),
                Descriptor::Texture(ref_b),
                Descriptor::Texture(ref_b),
                Descriptor::StorageTexture(ref_b),
            ],
        ),
        (8, &[Descriptor::StorageTexture(ref_a), buf]),
    ];
    let expected = match prepare_runs_fused(
        &srv_heap,
        Some(&ref_textures),
        ref_batch,
        false,
        0,
        check_backing,
        plan_tex,
        taken,
    )
    .ok()
    .expect("ref prepare succeeds")
    {
        PrepareOutcome::Ready(p) => p,
        _ => panic!("expected Ready"),
    };

    // Unchanged epoch fast path fills only missing records with identical words and tags.
    let minted = [(21, 0), (22, 0)];
    fill_missing_records(&mut prepared, &missing, &minted, saved_epoch, &textures, 0).unwrap();
    assert_eq!(prepared.spans, expected.spans);
    assert_eq!(prepared.named, expected.named);
    for (got, exp) in prepared.records.iter().zip(expected.records.iter()) {
        assert_eq!(got.map(|r| r.words), exp.map(|r| r.words));
    }

    // Destroying an unrelated view bumps destroy_epoch, but batch views remain live.
    let _ = textures.destroy_view(unrelated);
    assert_ne!(textures.destroy_epoch(), saved_epoch);
    fill_missing_records(&mut prepared, &missing, &minted, saved_epoch, &textures, 0).unwrap();

    // Destroying a previously-missing view across the window returns InvalidHandle.
    let _ = textures.destroy_view(unslotted_b);
    assert_eq!(
        fill_missing_records(&mut prepared, &missing, &minted, saved_epoch, &textures, 0),
        Err(GpuError::InvalidHandle)
    );

    // Destroying an already-slotted view across the window also returns InvalidHandle.
    let epoch_before_a = textures.destroy_epoch();
    let _ = textures.destroy_view(slotted_a);
    let empty_missing = super::records_shared::MissingSlots::default();
    assert_eq!(
        fill_missing_records(
            &mut prepared,
            &empty_missing,
            &[],
            epoch_before_a,
            &textures,
            0,
        ),
        Err(GpuError::InvalidHandle)
    );

    // Large missing set (> 16 unique views) exercises HashMap deduplication.
    let tex2 = textures.insert(tex_desc, (), 0);
    let mut views = Vec::new();
    for _ in 0..20 {
        views.push(textures.insert_view(
            TextureViewDesc::level_zero(tex2, Format::R8G8B8A8Unorm),
            SlotPayload {
                slot: None,
                storage_slot: None,
            },
        ));
    }
    let mut large_descs: Vec<Descriptor> = views.iter().copied().map(Descriptor::Texture).collect();
    large_descs.push(Descriptor::Texture(views[0]));
    large_descs.push(Descriptor::Texture(views[19]));
    let large_outcome = prepare_runs_fused(
        &srv_heap,
        Some(&textures),
        &[(0, &large_descs)],
        false,
        0,
        check_backing,
        plan_tex,
        taken,
    )
    .ok()
    .expect("large prepare succeeds");
    match large_outcome {
        PrepareOutcome::NeedsSlots { missing, .. } => {
            assert_eq!(missing.unique.len(), 20);
            assert_eq!(missing.entries.len(), 22);
            assert_eq!(missing.entries[20].unique_idx, 0);
            assert_eq!(missing.entries[21].unique_idx, 19);
        }
        _ => panic!("expected NeedsSlots"),
    }

    // Destroying the parent texture bumps destroy_epoch and invalidates its views.
    let epoch_before_tex = textures.destroy_epoch();
    let _ = textures.destroy(tex2, 0);
    assert_ne!(textures.destroy_epoch(), epoch_before_tex);
    assert!(textures.view(views[0]).is_err());
}

#[test]
fn resolve_with_streams_views_with_exact_error_precedence() {
    let base = 0x0000_7fff_0000_1000;
    let mut views = heap(SRV, 8, base);
    let dead = TextureViewId::new(1, 0);
    let live = TextureViewId::new(2, 0);
    views.store(
        0,
        vec![
            Some(v_sharp(0x2000, 16)),
            Some(texture_record(dead, 1, 4, 4)),
            None,
            Some(texture_record(live, 2, 4, 4)),
        ],
    );
    let id = DescriptorHeapId::new(0, 0);

    // Dead view before unwritten slot: unwritten slot error still wins.
    let mut seen = Vec::new();
    assert_eq!(
        views.resolve_with(&DescriptorRange::new(id, 0, 3), |view| {
            seen.push(view);
            if view == dead {
                Err(GpuError::InvalidHandle)
            } else {
                Ok(())
            }
        }),
        invalid("descriptor range is not written")
    );
    assert_eq!(seen, vec![dead]);

    // Written range with dead view returns InvalidHandle.
    seen.clear();
    assert_eq!(
        views.resolve_with(&DescriptorRange::new(id, 0, 2), |view| {
            seen.push(view);
            if view == dead {
                Err(GpuError::InvalidHandle)
            } else {
                Ok(())
            }
        }),
        Err(GpuError::InvalidHandle)
    );
    assert_eq!(seen, vec![dead]);

    // Written range with live view returns exact address.
    seen.clear();
    assert_eq!(
        views.resolve_with(&DescriptorRange::new(id, 3, 1), |view| {
            seen.push(view);
            Ok(())
        }),
        Ok(base + 3 * 32)
    );
    assert_eq!(seen, vec![live]);

    // Out-of-range and non-shader-visible never invoke the callback.
    let mut called = false;
    assert_eq!(
        views.resolve_with(&DescriptorRange::new(id, 7, 2), |_| {
            called = true;
            Ok(())
        }),
        Err(GpuError::OutOfRange)
    );
    assert!(!called);
}

#[test]
fn verify_ranges_only_checks_only_ranges_and_stale_guards() {
    use super::commands::{List, Used};
    use gantry_host_api::command::CommandListKind;
    use gantry_host_api::BufferId;

    let buf = BufferId::new(1, 0);
    let heap_id = DescriptorHeapId::new(2, 0);
    let range_a = DescriptorRange::new(heap_id, 0, 1);
    let range_b = DescriptorRange::new(heap_id, 1, 1);

    let mut list = List::new(99u32, CommandListKind::Graphics);
    list.begun(99u32);
    list.uses(&[
        Used::Buffer(buf),
        Used::Range(range_a),
        Used::Range(range_b),
    ]);

    // Initial full verify at (d=1, b=1, r=1).
    assert_eq!(list.recording_at((1, 1, 1), |_| true), Ok(99));
    assert_eq!(list.is_recording_fast((1, 1, 1)), Some(99));
    assert!(!list.only_buffers_stale((1, 1, 1)));
    assert!(!list.only_ranges_stale((1, 1, 1)));

    // Only range_epoch moved: only_ranges_stale is true, only_buffers_stale is false.
    assert!(list.only_ranges_stale((1, 1, 3)));
    assert!(!list.only_buffers_stale((1, 1, 3)));

    // Dead range returns InvalidHandle and does NOT advance verified_range_epoch.
    let mut checked = Vec::new();
    let res = list.verify_ranges_only((1, 1, 3), |r| {
        checked.push(*r);
        *r != range_b
    });
    assert_eq!(res, Some(Err(GpuError::InvalidHandle)));
    assert!(checked.contains(&range_b));
    assert!(list.only_ranges_stale((1, 1, 3)));

    // All ranges live advances verified_range_epoch so fast path succeeds again.
    let res = list.verify_ranges_only((1, 1, 3), |_| true);
    assert_eq!(res, Some(Ok(99)));
    assert_eq!(list.is_recording_fast((1, 1, 3)), Some(99));

    // If destroy_epoch or buf_epoch also moved, verify_ranges_only declines (None).
    assert_eq!(list.verify_ranges_only((3, 1, 5), |_| true), None);
    assert_eq!(list.verify_ranges_only((1, 3, 5), |_| true), None);
    assert!(!list.only_ranges_stale((3, 1, 5)));
    assert!(!list.only_ranges_stale((1, 3, 5)));

    // Only buf_epoch moved: only_buffers_stale is true, only_ranges_stale is false.
    assert!(list.only_buffers_stale((1, 3, 3)));
    assert!(!list.only_ranges_stale((1, 3, 3)));

    // Buffer-only list is never marked only_ranges_stale.
    let mut buf_only = List::new(7u32, CommandListKind::Copy);
    buf_only.begun(7u32);
    buf_only.uses(&[Used::Buffer(buf)]);
    assert_eq!(buf_only.recording_at((1, 1, 1), |_| true), Ok(7));
    assert_eq!(buf_only.is_recording_fast((1, 1, 9)), Some(7));
    assert!(!buf_only.only_ranges_stale((1, 1, 9)));
}

#[test]
fn record_may_invalidate_classifies_records_accurately() {
    use super::records_shared::record_may_invalidate;
    use super::textures::TextureTable;
    use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};

    let mut textures: TextureTable<(), ()> = TextureTable::new();
    let tex_desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let tex = textures.insert(tex_desc, (), 0);
    let live_view =
        textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let dead_view =
        textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let _ = textures.destroy_view(dead_view);

    let none: Option<&TextureTable<(), ()>> = None;

    // None (unwritten or scrubbed) always may invalidate.
    assert!(record_may_invalidate(None, Some(&textures)));
    assert!(record_may_invalidate(None, none));

    // Buffer and sampler records never invalidate.
    assert!(!record_may_invalidate(
        Some(v_sharp(0x2000, 16)),
        Some(&textures)
    ));
    assert!(!record_may_invalidate(Some(v_sharp(0x2000, 16)), none));
    assert!(!record_may_invalidate(
        Some(sampler_record(3)),
        Some(&textures)
    ));
    assert!(!record_may_invalidate(Some(sampler_record(3)), none));

    // Live texture view does not invalidate when textures table is available;
    // conservatively invalidates when textures table is None (contended try_read).
    assert!(!record_may_invalidate(
        Some(texture_record(live_view, 1, 4, 4)),
        Some(&textures)
    ));
    assert!(record_may_invalidate(
        Some(texture_record(live_view, 1, 4, 4)),
        none
    ));

    // Dead texture view always may invalidate.
    assert!(record_may_invalidate(
        Some(texture_record(dead_view, 2, 4, 4)),
        Some(&textures)
    ));
}

#[test]
fn prepare_runs_fused_mru_cache_preserves_records_and_error_precedence() {
    use super::records::Planned;
    use super::records_shared::{
        names_texture_set, prepare_runs_fused, prepare_runs_fused_into, MissingSlots,
        PrepareOutcome, PrepareStatus, PreparedBatch,
    };
    use super::textures::TextureTable;

    struct SlotPayload {
        slot: Option<u32>,
        storage_slot: Option<u32>,
    }

    let mut textures = TextureTable::<(), SlotPayload>::new();
    let tex_desc = TextureDesc::texture_2d(
        16,
        16,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    let tex = textures.insert(tex_desc, (), 0);
    let view_a = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(7),
            storage_slot: Some(17),
        },
    );
    let view_b = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(8),
            storage_slot: Some(18),
        },
    );
    let unslotted = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: None,
            storage_slot: None,
        },
    );
    let host_err_view = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(9),
            storage_slot: None,
        },
    );

    let srv_heap = heap(SRV, 32, 0x1000);
    let buf = Descriptor::Buffer(BufferView::raw(0x2000, 64));
    let unaligned_buf = Descriptor::Buffer(BufferView::raw(0x2002, 16));
    let check_backing = |_: &Heap<&'static str>, _: u32, _: u32| Ok(());
    let taken = |_desc: &TextureViewDesc, p: &SlotPayload, _t: &TextureDesc, storage: bool| {
        if storage {
            p.storage_slot.map(|s| (s, 0))
        } else {
            p.slot.map(|s| (s, 0))
        }
    };

    // Repeated sampled and storage views hit the one-entry MRU cache; changing
    // `is_storage` or `view` misses and produces distinct records/slots.
    let batch: &[(u32, &[Descriptor])] = &[(
        0,
        &[
            buf,
            Descriptor::Texture(view_a), // miss 1: caches (view_a, false)
            Descriptor::Texture(view_a), // MRU hit
            Descriptor::Texture(view_a), // MRU hit
            Descriptor::StorageTexture(view_a), // miss 2: replaces with (view_a, true)
            Descriptor::StorageTexture(view_a), // MRU hit
            buf,
            Descriptor::Texture(view_a), // miss 3: replaced by (view_a, true); caches (view_a, false)
            Descriptor::Texture(view_b), // miss 4: view changed; caches (view_b, false)
            Descriptor::Texture(view_b), // MRU hit
        ],
    )];

    let mut plan_calls = 0usize;
    let mut taken_calls = 0usize;
    let mut prepared = PreparedBatch::default();
    let mut missing = MissingSlots::default();
    let status = prepare_runs_fused_into(
        &srv_heap,
        Some(&textures),
        batch,
        false,
        0x100,
        &mut prepared,
        &mut missing,
        check_backing,
        |_, _, _| None,
        |view, desc, _p, t_desc, kind, is_storage| {
            plan_calls += 1;
            let (w, h, _) = t_desc.mip_extent(desc.base_mip);
            Ok(Planned::Texture {
                view,
                dimension: desc.dimension,
                width: w,
                height: h,
                depth_or_layers: 1,
                storage: is_storage || kind == UAV,
                format_field: 0,
            })
        },
        |_desc, p, _t, storage| {
            taken_calls += 1;
            if storage {
                p.storage_slot.map(|s| (s, 0))
            } else {
                p.slot.map(|s| (s, 0))
            }
        },
    )
    .ok()
    .expect("repeated views succeed");
    assert!(matches!(status, PrepareStatus::Ready));
    // 4 misses: (view_a, false), (view_a, true), (view_a, false), (view_b, false).
    assert_eq!(plan_calls, 4);
    assert_eq!(taken_calls, 4);
    assert!(prepared.has_non_buffer);
    assert_eq!(
        prepared.has_non_buffer,
        names_texture_set(&prepared.records)
    );

    // Bit-identical to uncached per-descriptor encoding.
    assert_eq!(
        prepared.records[1].map(|r| (r.words, r.names)),
        prepared.records[2].map(|r| (r.words, r.names))
    );
    assert_eq!(
        prepared.records[1].map(|r| (r.words, r.names)),
        prepared.records[3].map(|r| (r.words, r.names))
    );
    assert_eq!(
        prepared.records[1].map(|r| (r.words, r.names)),
        prepared.records[7].map(|r| (r.words, r.names))
    );
    assert_eq!(
        prepared.records[4].map(|r| (r.words, r.names)),
        prepared.records[5].map(|r| (r.words, r.names))
    );
    assert_ne!(
        prepared.records[1].map(|r| r.words),
        prepared.records[4].map(|r| r.words)
    );
    assert_eq!(prepared.named[1], Some(SetSlot::Image(7)));
    assert_eq!(prepared.named[4], Some(SetSlot::StorageImage(17)));
    assert_eq!(prepared.named[8], Some(SetSlot::Image(8)));
    assert_eq!(prepared.named[9], Some(SetSlot::Image(8)));

    // Unslotted views are never cached: each occurrence is tracked in `missing`.
    let mut unslotted_plan_calls = 0usize;
    let outcome = prepare_runs_fused(
        &srv_heap,
        Some(&textures),
        &[(
            0,
            &[
                Descriptor::Texture(unslotted),
                Descriptor::Texture(unslotted),
                Descriptor::StorageTexture(unslotted),
            ],
        )],
        false,
        0,
        check_backing,
        |view, desc, _p, t_desc, kind, is_storage| {
            unslotted_plan_calls += 1;
            let (w, h, _) = t_desc.mip_extent(desc.base_mip);
            Ok(Planned::Texture {
                view,
                dimension: desc.dimension,
                width: w,
                height: h,
                depth_or_layers: 1,
                storage: is_storage || kind == UAV,
                format_field: 0,
            })
        },
        taken,
    )
    .ok()
    .expect("missing slots outcome");
    assert_eq!(unslotted_plan_calls, 3);
    match outcome {
        PrepareOutcome::NeedsSlots { missing, .. } => {
            assert_eq!(missing.unique, vec![(unslotted, false), (unslotted, true)]);
            assert_eq!(missing.entries.len(), 3);
        }
        _ => panic!("expected NeedsSlots"),
    }

    // Error precedence: once `first_host_err` is set, repeated cached views do
    // not suppress a later MockHost error in the same batch.
    let err = prepare_runs_fused(
        &srv_heap,
        Some(&textures),
        &[(
            0,
            &[
                Descriptor::Texture(view_a),
                Descriptor::Texture(host_err_view),
                Descriptor::Texture(view_a),
                unaligned_buf,
            ],
        )],
        false,
        0,
        check_backing,
        |view, desc, _p, t_desc, kind, is_storage| {
            if view == host_err_view {
                return Err(GpuError::Unsupported("texture slot filter"));
            }
            let (w, h, _) = t_desc.mip_extent(desc.base_mip);
            Ok(Planned::Texture {
                view,
                dimension: desc.dimension,
                width: w,
                height: h,
                depth_or_layers: 1,
                storage: is_storage || kind == UAV,
                format_field: 0,
            })
        },
        taken,
    )
    .err();
    assert_eq!(
        err,
        Some(GpuError::InvalidArgument("buffer view alignment"))
    );
}

#[test]
fn prepare_runs_fused_has_non_buffer_matches_scan() {
    use super::records::Planned;
    use super::records_shared::{
        fill_missing_records, names_texture_set, prepare_runs_fused, PrepareOutcome,
    };
    use super::textures::TextureTable;

    struct SlotPayload {
        slot: Option<u32>,
        storage_slot: Option<u32>,
    }

    let mut textures = TextureTable::<(), SlotPayload>::new();
    let tex_desc = TextureDesc::texture_2d(
        8,
        8,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    let tex = textures.insert(tex_desc, (), 0);
    let slotted = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: Some(3),
            storage_slot: Some(4),
        },
    );
    let unslotted = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        SlotPayload {
            slot: None,
            storage_slot: None,
        },
    );
    let srv_heap = heap(SRV, 16, 0x1000);
    let buf = Descriptor::Buffer(BufferView::raw(0x2000, 64));
    let counted = Descriptor::CountedBuffer {
        view: BufferView::raw(0x3000, 64),
        counter_address: 0x4000,
    };
    let check_backing = |_: &Heap<&'static str>, _: u32, _: u32| Ok(());
    let plan_tex = |view: TextureViewId,
                    desc: &TextureViewDesc,
                    _p: &SlotPayload,
                    t_desc: &TextureDesc,
                    kind: DescriptorKind,
                    is_storage: bool| {
        let (w, h, _) = t_desc.mip_extent(desc.base_mip);
        Ok(Planned::Texture {
            view,
            dimension: desc.dimension,
            width: w,
            height: h,
            depth_or_layers: 1,
            storage: is_storage || kind == UAV,
            format_field: 0,
        })
    };
    let taken = |_desc: &TextureViewDesc, p: &SlotPayload, _t: &TextureDesc, storage: bool| {
        if storage {
            p.storage_slot.map(|s| (s, 0))
        } else {
            p.slot.map(|s| (s, 0))
        }
    };

    // Buffer-only (including empty run and CountedBuffer).
    match prepare_runs_fused(
        &srv_heap,
        Some(&textures),
        &[(0, &[]), (0, &[buf, counted])],
        false,
        0,
        check_backing,
        plan_tex,
        taken,
    )
    .ok()
    .unwrap()
    {
        PrepareOutcome::Ready(p) => {
            assert!(!p.has_non_buffer);
            assert_eq!(p.has_non_buffer, names_texture_set(&p.records));
        }
        _ => panic!("expected Ready"),
    }

    // Sampled texture and storage texture.
    for desc in [
        Descriptor::Texture(slotted),
        Descriptor::StorageTexture(slotted),
    ] {
        match prepare_runs_fused(
            &srv_heap,
            Some(&textures),
            &[(0, &[buf, desc])],
            false,
            0,
            check_backing,
            plan_tex,
            taken,
        )
        .ok()
        .unwrap()
        {
            PrepareOutcome::Ready(p) => {
                assert!(p.has_non_buffer);
                assert_eq!(p.has_non_buffer, names_texture_set(&p.records));
            }
            _ => panic!("expected Ready"),
        }
    }

    // NeedsSlots: false before fill (only buffer + None placeholders), true after.
    match prepare_runs_fused(
        &srv_heap,
        Some(&textures),
        &[(0, &[buf, Descriptor::Texture(unslotted)])],
        false,
        0,
        check_backing,
        plan_tex,
        taken,
    )
    .ok()
    .unwrap()
    {
        PrepareOutcome::NeedsSlots {
            mut prepared,
            missing,
            tex_epoch,
        } => {
            assert!(!prepared.has_non_buffer);
            assert_eq!(
                prepared.has_non_buffer,
                names_texture_set(&prepared.records)
            );
            fill_missing_records(&mut prepared, &missing, &[(15, 0)], tex_epoch, &textures, 0)
                .unwrap();
            assert!(prepared.has_non_buffer);
            assert_eq!(
                prepared.has_non_buffer,
                names_texture_set(&prepared.records)
            );
        }
        _ => panic!("expected NeedsSlots"),
    }
}

#[test]
fn shared_write_scratch_reuses_clears_and_trims_cleanly() {
    use super::records_shared::{ScratchGuard, SCRATCH_MAX_RECORDS, SCRATCH_MAX_SPANS};

    // First use allocates and populates all scratch vectors.
    let ptr = {
        let mut guard = ScratchGuard::take();
        let s = guard.get_mut();
        s.prepared.records.resize(64, None);
        s.prepared.named.resize(64, Some(SetSlot::Image(1)));
        s.prepared.spans.push((0, 0, 64));
        s.prepared.has_non_buffer = true;
        s.ranges.push(DescriptorRange::new(
            gantry_host_api::handle::Id::new(0, 0),
            0,
            64,
        ));
        s.prepared.records.as_ptr()
    };

    // Subsequent use reuses the exact allocation with zero stale state.
    {
        let mut guard = ScratchGuard::take();
        let s = guard.get_mut();
        assert_eq!(s.prepared.records.as_ptr(), ptr);
        assert!(s.prepared.records.is_empty());
        assert!(s.prepared.named.is_empty());
        assert!(s.prepared.spans.is_empty());
        assert!(!s.prepared.has_non_buffer);
        assert!(s.ranges.is_empty());
        assert!(s.missing.is_empty());

        // Re-entrant take does not panic or disturb the outer guard.
        let mut inner = ScratchGuard::take();
        inner.get_mut().prepared.has_non_buffer = true;
        drop(inner);
        assert!(!s.prepared.has_non_buffer);
    }

    // Oversized burst is trimmed back to caps on drop.
    {
        let mut guard = ScratchGuard::take();
        let s = guard.get_mut();
        s.prepared.records.resize(SCRATCH_MAX_RECORDS + 1024, None);
        s.prepared.named.resize(SCRATCH_MAX_RECORDS + 1024, None);
        s.prepared.spans.resize(SCRATCH_MAX_SPANS + 128, (0, 0, 0));
        s.ranges.resize(
            SCRATCH_MAX_SPANS + 128,
            DescriptorRange::new(gantry_host_api::handle::Id::new(0, 0), 0, 1),
        );
    }
    {
        let mut guard = ScratchGuard::take();
        let s = guard.get_mut();
        assert!(s.prepared.records.is_empty());
        assert!(s.prepared.records.capacity() <= SCRATCH_MAX_RECORDS);
        assert!(s.prepared.named.capacity() <= SCRATCH_MAX_RECORDS);
        assert!(s.prepared.spans.capacity() <= SCRATCH_MAX_SPANS);
        assert!(s.ranges.capacity() <= SCRATCH_MAX_SPANS);
    }
}

#[test]
fn batch_set_unchanged_slot_fastpath_preserves_scrubbing() {
    use super::scrub::{HeapMemory, Scrub};
    use gantry_host_api::handle::DescriptorHeapTag;

    let heap_id: gantry_host_api::handle::Id<DescriptorHeapTag> =
        gantry_host_api::handle::Id::new(3, 0);
    let mut bytes = vec![0xABu8; 4 * 32];
    // SAFETY: `bytes` outlives `scrub` and is only written through `scrub`.
    let mem = unsafe { HeapMemory::new(bytes.as_mut_ptr(), bytes.len() as u64, 32) };
    let mut scrub = Scrub::default();

    {
        let mut batch = scrub.begin_heap(heap_id, Some(mem));
        batch.set(1, Some(SetSlot::Image(12)));
        batch.set(1, Some(SetSlot::Image(12)));
        batch.set(1, Some(SetSlot::Image(12)));
        batch.set(2, Some(SetSlot::StorageImage(12)));
        batch.set(2, Some(SetSlot::StorageImage(12)));
    }
    let view = scrub.heap_view(heap_id);
    assert_eq!(view.slot_of(1), Some(SetSlot::Image(12)));
    assert_eq!(view.slot_of(2), Some(SetSlot::StorageImage(12)));

    assert_eq!(scrub.scrub([SetSlot::Image(12)]), 1);
    assert_eq!(&bytes[32..64], &[0u8; 32]);
    assert_eq!(&bytes[64..96], &[0xABu8; 32]);
    assert_eq!(scrub.heap_view(heap_id).slot_of(1), None);
    assert_eq!(
        scrub.heap_view(heap_id).slot_of(2),
        Some(SetSlot::StorageImage(12))
    );

    assert_eq!(scrub.scrub([SetSlot::StorageImage(12)]), 1);
    assert_eq!(&bytes[64..96], &[0u8; 32]);
    assert_eq!(scrub.heap_view(heap_id).slot_of(2), None);
}

#[test]
fn prepare_runs_fused_cached_record_skips_planning_and_preserves_errors() {
    use super::heaps::texture_record;
    use super::records::Planned;
    use super::records_shared::{
        prepare_runs_fused_into, MissingSlots, PrepareStatus, PreparedBatch,
    };
    use super::textures::TextureTable;

    struct CachedPayload {
        srv: Option<(Record, SetSlot)>,
        uav: Option<(Record, SetSlot)>,
    }

    let mut textures = TextureTable::<(), CachedPayload>::new();
    let tex_desc = TextureDesc::texture_2d(
        8,
        8,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            sampled: true,
            unordered_access: true,
            ..TextureUsage::NONE
        },
    );
    let tex = textures.insert(tex_desc, (), 0);
    let v1 = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        CachedPayload {
            srv: None,
            uav: None,
        },
    );
    let v2 = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        CachedPayload {
            srv: None,
            uav: None,
        },
    );
    let dead = textures.insert_view(
        TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm),
        CachedPayload {
            srv: None,
            uav: None,
        },
    );
    let _ = textures.destroy_view(dead);

    let r1_srv = texture_record(v1, 11, 8, 8);
    let r2_srv = texture_record(v2, 12, 8, 8);
    let r1_uav = texture_record(v1, 21, 8, 8);
    textures.view_payload_mut(v1).unwrap().srv = Some((r1_srv, SetSlot::Image(11)));
    textures.view_payload_mut(v1).unwrap().uav = Some((r1_uav, SetSlot::StorageImage(21)));
    textures.view_payload_mut(v2).unwrap().srv = Some((r2_srv, SetSlot::Image(12)));

    let srv_heap = heap(SRV, 16, 0x1000);
    let uav_heap = heap(UAV, 16, 0x2000);
    let mut prepared = PreparedBatch::default();
    let mut missing = MissingSlots::default();
    let mut plan_calls = 0usize;
    let mut taken_calls = 0usize;

    // Alternating cached views in SRV heap hit `cached_record` (never `plan_texture` or `taken_slots`).
    let status = prepare_runs_fused_into(
        &srv_heap,
        Some(&textures),
        &[(
            0,
            &[
                Descriptor::Texture(v1),
                Descriptor::Texture(v2),
                Descriptor::Texture(v1),
                Descriptor::StorageTexture(v1),
            ],
        )],
        false,
        0,
        &mut prepared,
        &mut missing,
        |_, _, _| Ok(()),
        |_view, payload, storage| {
            if storage {
                payload.uav
            } else {
                payload.srv
            }
        },
        |_v, _d, _p, _t, _k, _s| {
            plan_calls += 1;
            Err(GpuError::Unsupported("should not be called"))
        },
        |_d, _p, _t, _s| {
            taken_calls += 1;
            None
        },
    )
    .ok()
    .expect("cached prepare succeeds");
    assert!(matches!(status, PrepareStatus::Ready));
    assert_eq!(plan_calls, 0);
    assert_eq!(taken_calls, 0);
    assert!(prepared.has_non_buffer);
    assert_eq!(
        prepared.records,
        vec![Some(r1_srv), Some(r2_srv), Some(r1_srv), Some(r1_uav)]
    );
    assert_eq!(
        prepared.named,
        vec![
            Some(SetSlot::Image(11)),
            Some(SetSlot::Image(12)),
            Some(SetSlot::Image(11)),
            Some(SetSlot::StorageImage(21)),
        ]
    );

    // `Descriptor::Texture(v1)` in a UAV heap must select the `uav` cache entry, not `srv`.
    let status = prepare_runs_fused_into(
        &uav_heap,
        Some(&textures),
        &[(0, &[Descriptor::Texture(v1)])],
        false,
        0,
        &mut prepared,
        &mut missing,
        |_, _, _| Ok(()),
        |_view, payload, storage| {
            if storage {
                payload.uav
            } else {
                payload.srv
            }
        },
        |view, desc, _p, t_desc, kind, is_storage| {
            plan_calls += 1;
            let (w, h, _) = t_desc.mip_extent(desc.base_mip);
            Ok(Planned::Texture {
                view,
                dimension: desc.dimension,
                width: w,
                height: h,
                depth_or_layers: 1,
                storage: is_storage || kind == UAV,
                format_field: 0,
            })
        },
        |_d, _p, _t, _s| None,
    )
    .ok()
    .expect("uav cached prepare succeeds");
    assert!(matches!(status, PrepareStatus::Ready));
    assert_eq!(plan_calls, 0);
    assert_eq!(prepared.records, vec![Some(r1_uav)]);
    assert_eq!(prepared.named, vec![Some(SetSlot::StorageImage(21))]);

    // Dead view still fails with InvalidHandle even after cached views.
    let err = prepare_runs_fused_into(
        &srv_heap,
        Some(&textures),
        &[(0, &[Descriptor::Texture(v1), Descriptor::Texture(dead)])],
        false,
        0,
        &mut prepared,
        &mut missing,
        |_, _, _| Ok(()),
        |_view, payload, storage| {
            if storage {
                payload.uav
            } else {
                payload.srv
            }
        },
        |_v, _d, _p, _t, _k, _s| {
            plan_calls += 1;
            Ok(Planned::Ready(r1_srv))
        },
        |_d, _p, _t, _s| None,
    )
    .err();
    assert_eq!(err, Some(GpuError::InvalidHandle));
    assert_eq!(plan_calls, 0);
}

#[test]
fn resolve_with_checked_caches_full_blocks_and_invalidates_on_write_or_epoch() {
    use super::heaps::RECORD_BLOCK;
    use super::textures::TextureTable;

    let mut textures = TextureTable::<(), ()>::new();
    let tex_desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let tex = textures.insert(tex_desc, (), 0);
    let live = textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let dead = textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let _ = textures.destroy_view(dead);

    let id = DescriptorHeapId::new(0, 0);
    let base = 0x10_0000;
    let count = RECORD_BLOCK as u32;
    let mut h = heap(SRV, count, base);

    // Fill entire block with buffers: skips both `get_tex_epoch` and `check_view`.
    h.store(0, vec![Some(v_sharp(0x2000, 16)); count as usize]);
    let mut epoch_calls = 0usize;
    let mut view_calls = 0usize;
    let addr = h
        .resolve_with_checked(&DescriptorRange::new(id, 0, count), |query| match query {
            None => {
                epoch_calls += 1;
                Ok(Some(textures.destroy_epoch()))
            }
            Some(_) => {
                view_calls += 1;
                Ok(None)
            }
        })
        .unwrap();
    assert_eq!(addr, base);
    assert_eq!(epoch_calls, 0);
    assert_eq!(view_calls, 0);

    // Replace slot 0 with a live T#: first full-block scan validates once and caches epoch.
    h.store(0, vec![Some(texture_record(live, 1, 4, 4))]);
    let epoch1 = textures.destroy_epoch();
    assert_ne!(epoch1, 0);
    h.resolve_with_checked(&DescriptorRange::new(id, 0, count), |query| match query {
        None => Ok(Some(epoch1)),
        Some(view) => {
            view_calls += 1;
            textures.view_texture(view).map(|_| None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 1);

    // Second full-block scan at the same epoch skips `check_view` completely (O(1)).
    h.resolve_with_checked(&DescriptorRange::new(id, 0, count), |query| match query {
        None => Ok(Some(epoch1)),
        Some(_) => {
            view_calls += 1;
            Ok(None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 1);

    // Subrange of a cached full block also skips `check_view`.
    h.resolve_with_checked(&DescriptorRange::new(id, 0, 8), |query| match query {
        None => Ok(Some(epoch1)),
        Some(_) => {
            view_calls += 1;
            Ok(None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 1);

    // Bumping `destroy_epoch` invalidates the cached epoch immediately.
    let epoch2 = epoch1 + 1;
    h.resolve_with_checked(&DescriptorRange::new(id, 0, count), |query| match query {
        None => Ok(Some(epoch2)),
        Some(view) => {
            view_calls += 1;
            textures.view_texture(view).map(|_| None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 2);

    // Writing a dead view into slot 0 clears `validated_tex_epoch` and fails with InvalidHandle.
    h.store(0, vec![Some(texture_record(dead, 2, 4, 4))]);
    assert_eq!(
        h.resolve_with_checked(&DescriptorRange::new(id, 0, count), |query| match query {
            None => Ok(Some(epoch2)),
            Some(view) => textures.view_texture(view).map(|_| None),
        }),
        Err(GpuError::InvalidHandle)
    );

    // Writing `None` into slot 5 takes precedence over the dead view at slot 0.
    h.store(5, vec![None]);
    assert_eq!(
        h.resolve_with_checked(&DescriptorRange::new(id, 0, count), |query| match query {
            None => Ok(Some(epoch2)),
            Some(view) => textures.view_texture(view).map(|_| None),
        }),
        invalid("descriptor range is not written")
    );
}

#[test]
fn resolve_with_checked_promotes_partial_blocks_and_guards_outside_dead_views() {
    use std::sync::atomic::Ordering;

    use super::heaps::RECORD_BLOCK;
    use super::textures::TextureTable;

    let mut textures = TextureTable::<(), ()>::new();
    let tex_desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let tex = textures.insert(tex_desc, (), 0);
    let live_a = textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let live_b = textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let dead = textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let _ = textures.destroy_view(dead);
    let epoch1 = textures.destroy_epoch();

    let id = DescriptorHeapId::new(0, 0);
    let base = 0x20_0000;
    let count = RECORD_BLOCK as u32;
    let mut h = heap(SRV, count, base);
    // Write live views inside [4..8] and [100..101], leaving the rest unwritten.
    h.store(4, vec![Some(texture_record(live_a, 1, 4, 4)); 4]);
    h.store(100, vec![Some(texture_record(live_b, 2, 4, 4))]);

    // First partial resolve validates [4..8] plus remaining live_b at slot 100
    // and promotes validated_tex_epoch for the whole block.
    let mut view_calls = 0usize;
    let addr = h
        .resolve_with_checked(&DescriptorRange::new(id, 4, 4), |query| match query {
            None => Ok(Some(epoch1)),
            Some(view) => {
                view_calls += 1;
                textures.view_texture(view).map(|_| None)
            }
        })
        .unwrap();
    assert_eq!(addr, base + 4 * u64::from(h.stride()));
    assert_eq!(view_calls, 5); // 4 in slice + 1 outside slice
    assert_eq!(
        h.record_block(0)
            .validated_tex_epoch
            .load(Ordering::Acquire),
        epoch1
    );

    // Subsequent partial resolves anywhere in the same block at the same epoch
    // make ZERO view lookups.
    h.resolve_with_checked(&DescriptorRange::new(id, 4, 4), |query| match query {
        None => Ok(Some(epoch1)),
        Some(_) => {
            view_calls += 1;
            Ok(None)
        }
    })
    .unwrap();
    h.resolve_with_checked(&DescriptorRange::new(id, 100, 1), |query| match query {
        None => Ok(Some(epoch1)),
        Some(_) => {
            view_calls += 1;
            Ok(None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 5);

    // Unwritten slots still fail even while validated_tex_epoch is cached.
    assert_eq!(
        h.resolve_with_checked(&DescriptorRange::new(id, 0, 8), |query| match query {
            None => Ok(Some(epoch1)),
            Some(_) => {
                view_calls += 1;
                Ok(None)
            }
        }),
        invalid("descriptor range is not written")
    );
    assert_eq!(view_calls, 5);

    // Dead view outside the requested partial slice must NOT fail the slice and
    // must NOT set validated_tex_epoch.
    h.store(200, vec![Some(texture_record(dead, 3, 4, 4))]);
    assert_eq!(
        h.record_block(0)
            .validated_tex_epoch
            .load(Ordering::Acquire),
        0
    );
    view_calls = 0;
    let addr = h
        .resolve_with_checked(&DescriptorRange::new(id, 4, 4), |query| match query {
            None => Ok(Some(epoch1)),
            Some(view) => {
                view_calls += 1;
                textures.view_texture(view).map(|_| None)
            }
        })
        .unwrap();
    assert_eq!(addr, base + 4 * u64::from(h.stride()));
    assert_eq!(
        h.record_block(0)
            .validated_tex_epoch
            .load(Ordering::Acquire),
        0
    );
    assert_eq!(
        h.record_block(0)
            .unpromotable_tex_epoch
            .load(Ordering::Acquire),
        epoch1
    );
    let first_pass_calls = view_calls;
    assert!(first_pass_calls >= 5);

    // Second partial call at the same epoch validates only the requested slice
    // (does not re-scan the dead slot outside).
    view_calls = 0;
    h.resolve_with_checked(&DescriptorRange::new(id, 4, 4), |query| match query {
        None => Ok(Some(epoch1)),
        Some(view) => {
            view_calls += 1;
            textures.view_texture(view).map(|_| None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 4);

    // Querying the dead slot itself still fails with InvalidHandle.
    assert_eq!(
        h.resolve_with_checked(&DescriptorRange::new(id, 200, 1), |query| match query {
            None => Ok(Some(epoch1)),
            Some(view) => textures.view_texture(view).map(|_| None),
        }),
        Err(GpuError::InvalidHandle)
    );

    // Replacing the dead slot with a live view clears unpromotable_tex_epoch
    // and allows full-block promotion again.
    h.store(200, vec![Some(texture_record(live_a, 4, 4, 4))]);
    assert_eq!(
        h.record_block(0)
            .unpromotable_tex_epoch
            .load(Ordering::Acquire),
        0
    );
    h.resolve_with_checked(&DescriptorRange::new(id, 4, 4), |query| match query {
        None => Ok(Some(epoch1)),
        Some(view) => textures.view_texture(view).map(|_| None),
    })
    .unwrap();
    assert_eq!(
        h.record_block(0)
            .validated_tex_epoch
            .load(Ordering::Acquire),
        epoch1
    );

    // Destroying live_b (advancing epoch) invalidates the cached epoch and
    // catches the newly dead view immediately when queried.
    let _ = textures.destroy_view(live_b);
    let epoch2 = textures.destroy_epoch();
    assert_ne!(epoch2, epoch1);
    assert_eq!(
        h.resolve_with_checked(&DescriptorRange::new(id, 100, 1), |query| match query {
            None => Ok(Some(epoch2)),
            Some(view) => textures.view_texture(view).map(|_| None),
        }),
        Err(GpuError::InvalidHandle)
    );

    // Error precedence: OutOfRange -> shader_visible -> unwritten -> first view error.
    let non_sv: Heap<&'static str> = Heap::new(
        DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, count)
        },
        None,
        base,
    );
    assert_eq!(
        non_sv.resolve_with_checked(&DescriptorRange::new(id, count, 1), |_| Ok(Some(epoch2))),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        non_sv.resolve_with_checked(&DescriptorRange::new(id, 0, 1), |_| Ok(Some(epoch2))),
        invalid("descriptor heap is not shader visible")
    );
    // Block 0 has dead view at 100 (all written if we fill it) vs unwritten in block 1.
    let mut h2 = heap(SRV, count * 2, base);
    h2.store(0, vec![Some(v_sharp(0x2000, 16)); count as usize]);
    h2.store(100, vec![Some(texture_record(live_b, 5, 4, 4))]);
    h2.store(count, vec![Some(v_sharp(0x2000, 16)); 4]);
    assert_eq!(
        h2.resolve_with_checked(
            &DescriptorRange::new(id, 0, count + 5),
            |query| match query {
                None => Ok(Some(epoch2)),
                Some(view) => textures.view_texture(view).map(|_| None),
            }
        ),
        invalid("descriptor range is not written")
    );
    // With slot `count + 4` written, the first view error is returned instead.
    h2.store(count + 4, vec![Some(v_sharp(0x2000, 16))]);
    assert_eq!(
        h2.resolve_with_checked(
            &DescriptorRange::new(id, 0, count + 5),
            |query| match query {
                None => Ok(Some(epoch2)),
                Some(view) => textures.view_texture(view).map(|_| None),
            }
        ),
        Err(GpuError::InvalidHandle)
    );
}

#[test]
fn resolve_with_checked_partial_block_with_all_non_buffers_inside_skips_rest() {
    use std::sync::atomic::Ordering;

    use super::heaps::RECORD_BLOCK;
    use super::textures::TextureTable;

    let mut textures = TextureTable::<(), ()>::new();
    let tex_desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED);
    let tex = textures.insert(tex_desc, (), 0);
    let live = textures.insert_view(TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm), ());
    let epoch = textures.destroy_epoch();

    let id = DescriptorHeapId::new(0, 0);
    let mut h = heap(SRV, RECORD_BLOCK as u32, 0x30_0000);
    h.store(0, vec![Some(texture_record(live, 1, 4, 4)); 2]);
    // Outside slots are only buffers/unwritten, so seen_non_buffer == non_buffer_count.
    h.store(10, vec![Some(v_sharp(0x4000, 16)); 16]);

    let mut view_calls = 0usize;
    h.resolve_with_checked(&DescriptorRange::new(id, 0, 2), |query| match query {
        None => Ok(Some(epoch)),
        Some(view) => {
            view_calls += 1;
            textures.view_texture(view).map(|_| None)
        }
    })
    .unwrap();
    assert_eq!(view_calls, 2);
    assert_eq!(
        h.record_block(0)
            .validated_tex_epoch
            .load(Ordering::Acquire),
        epoch
    );
}
