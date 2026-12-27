use super::format::typeless_group;
use super::*;
use crate::error::GpuError;
use crate::handle::{BufferId, TextureId};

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
    assert!(MemoryClass::DeviceHostCoherent.is_host_visible());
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
    let mut empty = unsafe { MappedRange::new(BufferId::new(0, 0), 8, 0, 0, HostToken::new(1)) };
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
