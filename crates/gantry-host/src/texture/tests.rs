use ash::vk;

use crate::context::{PortabilitySubset, UpdateAfterBindLimits};
use crate::descriptors::DescriptorSizes;
use crate::pipeline::BindingKind;
use gfx10_spv::spirv::TextureReflection;

use super::image::{WORD2_RESOURCE_LEVEL, WORD3_2D_LINEAR};
use super::sampler::{check_sampler_lod_bias, SAMP_WORD0_CLAMP_LAST};
use super::slots::{fitting_slots, settle};
use super::*;

/// The RFC 0005 section 8 example for a 4x4 RGBA8 image at slot 1.
#[test]
fn the_rfc_example_t_sharp_round_trips() {
    let descriptor = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4).unwrap();
    assert_eq!(
        descriptor.words(),
        [
            1,
            (3 << 30) | (0x38 << 20),
            (3 << 14) | WORD2_RESOURCE_LEVEL,
            WORD3_2D_LINEAR,
            0,
            0,
            0,
            0,
        ]
    );
    assert_eq!(descriptor.slot(), 1);
    assert_eq!(descriptor.width(), 4);
    assert_eq!(descriptor.height(), 4);
    assert_eq!(descriptor.vk_format(), vk::Format::R8G8B8A8_UNORM);
    // The words decode back to the same fields.
    let decoded = TranslatedImageDescriptor::decode(descriptor.words()).unwrap();
    assert_eq!(decoded, descriptor);
}

#[test]
fn the_extent_fields_reach_their_full_range() {
    for (width, height) in [(1, 1), (3, 7), (4, 4), (1 << 14, 1 << 14), (255, 256)] {
        let descriptor =
            TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, width, height).unwrap();
        let decoded = TranslatedImageDescriptor::decode(descriptor.words()).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (width, height));
    }
    // One past the 14-bit fields.
    assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 1 << 14 | 1, 4).is_err());
    assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 1 << 14 | 1).is_err());
    assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 0, 4).is_err());
    assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 0).is_err());
    assert!(TranslatedImageDescriptor::new(0, FORMAT_RGBA8_UNORM, 4, 4).is_err());
}

/// `new` takes the 9-bit `FORMAT` field, not an arbitrary u32. A value
/// whose low nine bits are RGBA8 but whose bit 29 is set used to be
/// shifted into the reserved bit and decode back as a valid RGBA8 T#,
/// silently ignoring the format the caller asked for.
#[test]
fn the_t_sharp_writer_refuses_a_format_outside_the_field() {
    for format in [0, 1, 4, 0x100, 0x200, 0x238, 0x438, u32::MAX] {
        let error = TranslatedImageDescriptor::new(1, format, 4, 4)
            .unwrap_err()
            .to_string();
        assert_eq!(error, format!("texture format {format} is not RGBA8 UNORM"));
    }
    assert!(TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4).is_ok());
}

/// Every field the runtime validates is refused by name.
#[test]
fn unsupported_t_sharps_are_refused_by_name() {
    let words = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4)
        .unwrap()
        .words();
    let with = |index: usize, value: u32| {
        let mut changed = words;
        changed[index] = value;
        TranslatedImageDescriptor::decode(changed)
            .unwrap_err()
            .to_string()
    };
    // Null and mutable descriptors.
    assert_eq!(with(0, NULL_SLOT), "null texture descriptor");
    assert_eq!(with(1, words[1] & !(0x1FF << 20)), "mutable texture format");
    // Integer, depth, compressed or typed: any other format is not exact.
    // GFX9's RGBA8 value 4 is 8_SSCALED on GFX10 and is refused too.
    for format in [1, 2, 3, 4, 5, 10, 13, 0x7F] {
        let message = with(1, (words[1] & !(0x1FF << 20)) | (format << 20));
        assert_eq!(
            message,
            format!("texture format {format} is not RGBA8 UNORM")
        );
    }
    // The base address high byte must be cleared.
    assert_eq!(
        with(1, words[1] | 0x40),
        "translated T# still carries a base address"
    );
    // MIN_LOD, BASE_LEVEL/LAST_LEVEL, MAX_MIP and words 4/5 are one mip.
    assert_eq!(with(1, words[1] | (1 << 8)), "texture minimum LOD");
    assert_eq!(with(3, words[3] | (1 << 12)), "texture mip levels");
    assert_eq!(with(5, words[5] | (1 << 4)), "texture mip levels");
    assert_eq!(
        with(2, words[2] & !WORD2_RESOURCE_LEVEL),
        "texture resource level is not 1"
    );
    assert_eq!(with(4, 1), "texture layers or custom pitch");
    // ARRAY_PITCH is word 5 [3:0]; MAX_MIP is [7:4]. Every bit of both
    // fields is a field the runtime refuses, not just their low bit.
    for bit in 0..4 {
        assert_eq!(with(5, 1 << bit), "texture array pitch", "bit {bit}");
    }
    for bit in 4..8 {
        assert_eq!(with(5, 1 << bit), "texture mip levels", "bit {bit}");
    }
    assert_eq!(with(6, 1), "compressed texture metadata");
    assert_eq!(with(6, u32::MAX), "compressed texture metadata");
    assert_eq!(with(7, 1), "compressed texture metadata");
    assert_eq!(with(7, u32::MAX), "compressed texture metadata");
    // Tiled data and a non-identity swizzle.
    assert_eq!(with(3, words[3] | (1 << 20)), "tiled texture");
    assert_eq!(with(3, words[3] & !0x800), "non-identity texture dst_sel");
    // TYPE: 1D, 3D, cube, arrays and MSAA are named shapes.
    for (ty, name) in [
        (0, "1D texture"),
        (10, "3D texture"),
        (3, "cube texture"),
        (11, "cube texture"),
        (4, "1D array texture"),
        (5, "2D array texture"),
        (13, "2D array texture"),
        (6, "MSAA texture"),
        (15, "MSAA texture"),
    ] {
        let message = with(3, (words[3] & !(0xF << 28)) | (ty << 28));
        assert_eq!(message, format!("{name} (texture type {ty})"), "type {ty}");
    }
    // TYPE 1 is 2D without the depth bit; the RFC still requires 9.
    assert_eq!(
        with(3, (words[3] & !(0xF << 28)) | (1 << 28)),
        "texture type 1 is not the GFX10 2D form 9"
    );
}

/// A translated T# has a slot in word 0, not a console base address. A
/// base whose high byte is nonzero is still a base, including one at the
/// top of the 48-bit space; a base plus an offset that wraps back to zero
/// would otherwise look like a small slot, so the high byte is the
/// marker the runtime checks.
#[test]
fn a_translated_t_sharp_refuses_a_console_base_address() {
    let words = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4)
        .unwrap()
        .words();
    for high in [1u32, 0x7F, 0x80, 0xFF] {
        let mut changed = words;
        changed[1] |= high;
        assert_eq!(
            TranslatedImageDescriptor::decode(changed)
                .unwrap_err()
                .to_string(),
            "translated T# still carries a base address",
            "base high byte {high:#x}"
        );
    }
    // The low half of the address is word 0. With the base high byte set
    // (an address at the 48-bit edge) and a wrapping low half it is still
    // a base, not a slot: the high byte refuses it before the slot is
    // used.
    let mut wrapped = words;
    wrapped[0] = u32::MAX;
    wrapped[1] |= 0xFF;
    assert_eq!(
        TranslatedImageDescriptor::decode(wrapped)
            .unwrap_err()
            .to_string(),
        "translated T# still carries a base address"
    );
    // The same low half with a cleared high byte is the largest slot the
    // shader can name; the host writer, not the decoder, bounds it.
    let largest_slot = TranslatedImageDescriptor::new(u32::MAX, FORMAT_RGBA8_UNORM, 4, 4)
        .expect("the decoder does not know the array count");
    assert_eq!(largest_slot.slot(), u32::MAX);
}

#[test]
fn a_t_sharp_must_match_the_view_extent() {
    let descriptor = TranslatedImageDescriptor::new(1, FORMAT_RGBA8_UNORM, 4, 4).unwrap();
    let extent = |width, height, depth| vk::Extent3D {
        width,
        height,
        depth,
    };
    assert!(descriptor.matches_extent(extent(4, 4, 1)));
    assert!(!descriptor.matches_extent(extent(8, 4, 1)));
    assert!(!descriptor.matches_extent(extent(4, 8, 1)));
    assert!(!descriptor.matches_extent(extent(4, 4, 2)), "one layer");
}

#[test]
fn slot_budget_is_clamped_by_the_limits_and_ranges() {
    let mut limits = vk::PhysicalDeviceLimits::default();
    limits.max_per_stage_descriptor_sampled_images = 16;
    limits.max_per_stage_descriptor_samplers = 8;
    limits.max_per_stage_descriptor_storage_images = 12;
    limits.max_sampler_allocation_count = u32::MAX;
    let sizes = DescriptorSizes {
        alignment: 1,
        storage_buffer: 32,
        uniform_buffer: 32,
        sampled_image: 16,
        storage_image: 16,
        combined_image_sampler: 32,
        sampler: 16,
        max_bindings: 8,
        max_resource_range: 1 << 20,
        max_sampler_range: 1 << 20,
    };
    assert_eq!(slot_budget(&limits, sizes, 4, 0, 0, 0).unwrap(), 4);
    assert_eq!(
        slot_budget(&limits, sizes, 64, 0, 0, 0).unwrap(),
        8,
        "samplers cap it"
    );
    limits.max_per_stage_descriptor_samplers = 0;
    assert!(slot_budget(&limits, sizes, 4, 0, 0, 0).is_err());
    limits.max_per_stage_descriptor_samplers = 16;
    assert_eq!(
        slot_budget(&limits, sizes, 64, 0, 0, 0).unwrap(),
        12,
        "storage images cap it"
    );
    limits.max_per_stage_descriptor_storage_images = 0;
    assert!(slot_budget(&limits, sizes, 4, 0, 0, 0).is_err());
    limits.max_per_stage_descriptor_samplers = 8;
    limits.max_per_stage_descriptor_storage_images = 12;
    let tight = DescriptorSizes {
        max_resource_range: 16 * 3,
        ..sizes
    };
    assert_eq!(slot_budget(&limits, tight, 4, 0, 0, 0).unwrap(), 3);
    let no_images = DescriptorSizes {
        max_resource_range: 15,
        ..sizes
    };
    assert!(slot_budget(&limits, no_images, 1, 0, 0, 0).is_err());

    // The binding offsets are measured from the bound base, so they shrink
    // the room an array has: (80 - 32) / 16 = 3 image slots,
    // (100 - 52) / 16 = 3 sampler slots, and (80 - 48) / 16 = 2 storage
    // image slots.
    let bounded = DescriptorSizes {
        sampled_image: 16,
        storage_image: 16,
        sampler: 16,
        max_resource_range: 80,
        max_sampler_range: 100,
        ..sizes
    };
    assert_eq!(slot_budget(&limits, bounded, 8, 0, 0, 0).unwrap(), 5);
    // Three slots fit when storage images start at 32: 32 + 3*16 == 80.
    assert_eq!(slot_budget(&limits, bounded, 8, 0, 52, 32).unwrap(), 3);
    // Storage images starting at 48 leave room for only 2 slots.
    assert_eq!(slot_budget(&limits, bounded, 8, 0, 52, 48).unwrap(), 2);
    let one_past = DescriptorSizes {
        max_resource_range: 79,
        max_sampler_range: 99,
        ..bounded
    };
    assert_eq!(slot_budget(&limits, one_past, 8, 32, 52, 0).unwrap(), 2);
    // A binding offset at or past the range leaves no slot.
    assert!(slot_budget(&limits, bounded, 8, 80, 0, 0).is_err());
    assert!(slot_budget(&limits, bounded, 8, 0, 100, 0).is_err());
    assert!(slot_budget(&limits, bounded, 8, 0, 0, 80).is_err());
    // A trial whose offset exhausts a range fits nothing, but the same
    // layout built with fewer slots can still fit (the offsets move with
    // the count); `layout` retries with half the trial.
    let sampler_bound = DescriptorSizes {
        sampler: 16,
        max_sampler_range: 64,
        ..sizes
    };
    assert_eq!(fitting_slots(&limits, sampler_bound, 4, 0, 64, 0), 0);
    assert_eq!(fitting_slots(&limits, sampler_bound, 4, 0, 32, 0), 2);
    let storage_bound = DescriptorSizes {
        storage_image: 16,
        max_resource_range: 64,
        ..sizes
    };
    assert_eq!(fitting_slots(&limits, storage_bound, 4, 0, 0, 64), 0);
    assert_eq!(fitting_slots(&limits, storage_bound, 4, 0, 0, 32), 2);
}

fn bindless_limits() -> (vk::PhysicalDeviceLimits, DescriptorSizes) {
    let mut limits = vk::PhysicalDeviceLimits::default();
    limits.max_per_stage_descriptor_sampled_images = 1 << 20;
    limits.max_per_stage_descriptor_samplers = 1 << 20;
    limits.max_per_stage_descriptor_storage_images = 1 << 20;
    limits.max_sampler_allocation_count = 1 << 20;
    let sizes = DescriptorSizes {
        alignment: 1,
        storage_buffer: 16,
        uniform_buffer: 16,
        sampled_image: 32,
        storage_image: 32,
        combined_image_sampler: 64,
        sampler: 16,
        max_bindings: 8,
        max_resource_range: 1 << 30,
        max_sampler_range: 1 << 30,
    };
    (limits, sizes)
}

/// (RFC 0013 section 8.3) Each array has its own budget: a limit on one
/// array lowers that array alone, and the sampler array is also held to
/// `maxSamplerAllocationCount`, because every slot is a live `VkSampler`.
#[test]
fn each_array_is_lowered_by_its_own_limits() {
    let (mut limits, sizes) = bindless_limits();
    let none = BindingOffsets::default();
    assert_eq!(
        fit_counts(&limits, sizes, SlotCounts::BINDLESS, none),
        SlotCounts::BINDLESS
    );
    limits.max_per_stage_descriptor_sampled_images = 5_000;
    limits.max_sampler_allocation_count = 2_000;
    let fit = fit_counts(&limits, sizes, SlotCounts::BINDLESS, none);
    assert_eq!(
        fit,
        SlotCounts {
            images: 5_000,
            samplers: 2_000,
            storage_images: SlotCounts::BINDLESS.storage_images,
        }
    );
    // Only the arrays that fell short are named, by their refusal.
    assert_eq!(
        fit.shortfalls(SlotCounts::BINDLESS),
        ["image slots exhausted", "sampler slots exhausted"]
    );
    assert!(SlotCounts::BINDLESS
        .shortfalls(SlotCounts::BINDLESS)
        .is_empty());
    assert_eq!(fit.least(), 2_000);
    // A range holds `(range - offset) / size` descriptors of its array,
    // and the resource range is shared by images and storage images but
    // measured from each binding's own offset.
    let ranged = DescriptorSizes {
        max_resource_range: 32 * 1_000,
        max_sampler_range: 16 * 100,
        ..sizes
    };
    let fit = fit_counts(
        &bindless_limits().0,
        ranged,
        SlotCounts::BINDLESS,
        BindingOffsets {
            images: 32 * 200,
            samplers: 16 * 40,
            storage_images: 0,
        },
    );
    assert_eq!(
        fit,
        SlotCounts {
            images: 800,
            samplers: 60,
            storage_images: 1_000
        }
    );
}

/// A model of the driver's layout: the three bindings follow one another
/// in binding order, so the sampler binding starts after the whole image
/// array and the storage-image binding after the sampler array.
fn modelled_offsets(sizes: DescriptorSizes, counts: SlotCounts) -> BindingOffsets {
    let samplers = u64::from(counts.images) * sizes.sampled_image;
    BindingOffsets {
        images: 0,
        samplers,
        storage_images: samplers + u64::from(counts.samplers) * sizes.sampler,
    }
}

/// (RFC 0013 section 8.3) A trial that does not fit its own offsets is
/// rebuilt smaller until it does, and the result is exactly what its
/// layout holds: the counts only shrink, a count the offsets left no room
/// for halves, and a device that holds the whole proposal gets it.
#[test]
fn a_layout_settles_on_counts_that_fit_their_own_offsets() {
    let (limits, sizes) = bindless_limits();
    let counts = |wanted: SlotCounts, sizes: DescriptorSizes| {
        let mut trials = Vec::new();
        let settled = settle(
            &limits,
            sizes,
            wanted,
            |counts| {
                trials.push(counts);
                Ok(((), modelled_offsets(sizes, counts)))
            },
            |()| {},
        );
        (settled.map(|(counts, ())| counts), trials)
    };

    // Room for everything: one trial, the whole proposal.
    let (settled, trials) = counts(SlotCounts::BINDLESS, sizes);
    assert_eq!(settled.unwrap(), SlotCounts::BINDLESS);
    assert_eq!(trials, [SlotCounts::BINDLESS]);

    // The sampler range ends 2,000 samplers into the layout, and the
    // image array alone is 16,384 * 32 bytes: the first trial's sampler
    // binding starts past the range, so images shrink until it fits.
    let tight = DescriptorSizes {
        max_sampler_range: 16 * 2_000 + 32 * 1_000,
        ..sizes
    };
    let (settled, trials) = counts(SlotCounts::BINDLESS, tight);
    let settled = settled.unwrap();
    // Whatever it settled on fits its own offsets exactly ...
    assert_eq!(
        fit_counts(&limits, tight, settled, modelled_offsets(tight, settled)),
        settled
    );
    // ... never exceeds the request, and every trial is no larger than
    // the one before.
    assert!(trials.iter().all(|trial| {
        trial.images <= SlotCounts::BINDLESS.images
            && trial.samplers <= SlotCounts::BINDLESS.samplers
            && trial.storage_images <= SlotCounts::BINDLESS.storage_images
    }));
    assert!(trials.windows(2).all(|pair| {
        pair[1].images <= pair[0].images
            && pair[1].samplers <= pair[0].samplers
            && pair[1].storage_images <= pair[0].storage_images
            && pair[1] != pair[0]
    }));
    assert!(settled.samplers >= 1 && settled.images >= 1 && settled.storage_images >= 1);
    // The image array is what pushed the sampler binding out of its
    // range, so the images are what shrank, and the last trial is the
    // layout that was kept.
    assert!(settled.images < SlotCounts::BINDLESS.images, "{settled:?}");
    assert_eq!(trials.last(), Some(&settled));

    // `max_per_stage_resources` caps `images + storage_images` proportionally.
    let mut capped = limits;
    capped.max_per_stage_resources = 65_536;
    let fit = fit_counts(
        &capped,
        sizes,
        SlotCounts::BINDLESS,
        BindingOffsets::default(),
    );
    assert!(fit.images + fit.storage_images <= 65_536, "{fit:?}");
    assert!(fit.images >= 1 && fit.storage_images >= 1, "{fit:?}");

    // A device that cannot hold one slot of an array is refused.
    let mut no_samplers = limits;
    no_samplers.max_per_stage_descriptor_samplers = 0;
    let refused = settle(
        &no_samplers,
        sizes,
        SlotCounts::BINDLESS,
        |counts| Ok(((), modelled_offsets(sizes, counts))),
        |()| {},
    );
    assert!(refused.is_err());
}

/// The RFC 0005 section 8 S#: nearest, clamp-to-edge, one mip, word 0
/// overwritten by the slot.
#[test]
fn the_rfc_example_s_sharp_round_trips() {
    let descriptor = TranslatedSamplerDescriptor::nearest_clamp(1).unwrap();
    assert_eq!(
        descriptor.original_words(),
        [SAMP_WORD0_CLAMP_LAST, 0, 0, 0]
    );
    assert_eq!(descriptor.words(), [1, 0, 0, 0]);
    assert_eq!(descriptor.slot(), 1);
    let state = descriptor.state();
    assert_eq!(state.mag_filter, vk::Filter::NEAREST);
    assert_eq!(state.min_filter, vk::Filter::NEAREST);
    assert_eq!(state.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    assert_eq!(state.address_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(state.address_v, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(state.address_w, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(state.border_color, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    assert_eq!((state.min_lod, state.max_lod), (0.0, 0.0));
    let info = descriptor.create_info();
    assert_eq!(info.mag_filter, vk::Filter::NEAREST);
    assert_eq!(info.min_filter, vk::Filter::NEAREST);
    assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    assert_eq!(info.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(info.address_mode_v, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(info.address_mode_w, vk::SamplerAddressMode::CLAMP_TO_EDGE);
    assert_eq!(info.border_color, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    assert_eq!(info.anisotropy_enable, vk::FALSE);
    assert_eq!(info.compare_enable, vk::FALSE);
    assert_eq!(info.unnormalized_coordinates, vk::FALSE);
    assert_eq!((info.min_lod, info.max_lod), (0.0, 0.0));
    // The decode is device-free and sees the same state.
    assert_eq!(
        TranslatedSamplerDescriptor::decode(descriptor.original_words()).unwrap(),
        state
    );
}

#[test]
fn every_supported_sampler_field_maps_to_the_vk_sampler() {
    // Repeat U, mirrored V, clamp-to-border W; bilinear mag/min, linear
    // mip; opaque white border.
    let words = [
        (0 << 0) | (1 << 3) | (6 << 6),
        0,
        (1 << 20) | (1 << 22) | (2 << 26),
        2 << 30,
    ];
    let state = TranslatedSamplerDescriptor::decode(words).unwrap();
    assert_eq!(state.address_u, vk::SamplerAddressMode::REPEAT);
    assert_eq!(state.address_v, vk::SamplerAddressMode::MIRRORED_REPEAT);
    assert_eq!(state.address_w, vk::SamplerAddressMode::CLAMP_TO_BORDER);
    assert_eq!(state.mag_filter, vk::Filter::LINEAR);
    assert_eq!(state.min_filter, vk::Filter::LINEAR);
    assert_eq!(state.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
    assert_eq!(state.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
    // Mip filter 0 (none) and 1 (point) are both nearest for one mip.
    for mip in [0, 1] {
        let state =
            TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0, mip << 26, 0]).unwrap();
        assert_eq!(state.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    }
    // MIN_LOD/MAX_LOD and LOD_BIAS are U4.8/S6.8 fixed point.
    let state =
        TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0x456_123, 0x3FF2, 0]).unwrap();
    assert_eq!(state.min_lod, 0x123 as f32 / 256.0);
    assert_eq!(state.max_lod, 0x456 as f32 / 256.0);
    assert_eq!(state.mip_lod_bias, -14.0 / 256.0);
    for (border, want) in [
        (0, vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
        (1, vk::BorderColor::FLOAT_OPAQUE_BLACK),
        (2, vk::BorderColor::FLOAT_OPAQUE_WHITE),
    ] {
        let state =
            TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0, 0, border << 30])
                .unwrap();
        assert_eq!(state.border_color, want, "border {border}");
    }
    // The bilinear demo descriptor carries linear mag/min.
    let bilinear = TranslatedSamplerDescriptor::bilinear_clamp(2).unwrap();
    assert_eq!(bilinear.words(), [2, 0, (1 << 20) | (1 << 22), 0]);
    assert_eq!(bilinear.state().mag_filter, vk::Filter::LINEAR);
    assert_eq!(bilinear.state().min_filter, vk::Filter::LINEAR);
}

/// (RFC 0012 SX1) `XY_MAG_FILTER` and `XY_MIN_FILTER` are separate fields
/// and reach the `VkSampler` separately.
#[test]
fn separate_min_and_mag_filters_reach_the_vk_sampler() {
    for (mag, min) in [(0u32, 1u32), (1, 0)] {
        let words = [SAMP_WORD0_CLAMP_LAST, 0, (mag << 20) | (min << 22), 0];
        let descriptor = TranslatedSamplerDescriptor::new(3, words).unwrap();
        let filter = |bits| {
            if bits == 0 {
                vk::Filter::NEAREST
            } else {
                vk::Filter::LINEAR
            }
        };
        let state = descriptor.state();
        assert_eq!(
            (state.mag_filter, state.min_filter),
            (filter(mag), filter(min))
        );
        let info = descriptor.create_info();
        assert_eq!(
            (info.mag_filter, info.min_filter),
            (filter(mag), filter(min))
        );
    }
}

/// (RFC 0012 SX2) `FILTER_MODE` [30:29] (Table 46) maps 0 to the weighted
/// average, 1 to `MIN` and 2 to `MAX`, independently of every other field;
/// 3 is reserved.
#[test]
fn filter_mode_maps_to_the_reduction_mode() {
    for (mode, want) in [
        (0u32, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        (1, vk::SamplerReductionMode::MIN),
        (2, vk::SamplerReductionMode::MAX),
    ] {
        for extra in [0u32, (1 << 20) | (1 << 22)] {
            let words = [SAMP_WORD0_CLAMP_LAST | (mode << 29), 0, extra, 0];
            let state = TranslatedSamplerDescriptor::decode(words).unwrap();
            assert_eq!(state.reduction_mode, want, "FILTER_MODE {mode}");
            // Nothing else in the state moves with the mode.
            let plain =
                TranslatedSamplerDescriptor::decode([SAMP_WORD0_CLAMP_LAST, 0, extra, 0]).unwrap();
            assert_eq!(
                SamplerState {
                    reduction_mode: plain.reduction_mode,
                    ..state
                },
                plain
            );
            // The translated words keep the title's mode; only word 0's
            // slot is replaced by the sampler array's.
            let descriptor = TranslatedSamplerDescriptor::new(3, words).unwrap();
            assert_eq!(descriptor.state(), state);
            assert_eq!(descriptor.original_words(), words);
        }
    }
}

/// Every field S5e2 cannot express exactly is refused by name.
#[test]
fn unsupported_s_sharps_are_refused_by_name() {
    let base = TranslatedSamplerDescriptor::nearest_clamp(1)
        .unwrap()
        .original_words();
    let with = |index: usize, value: u32| {
        let mut changed = base;
        changed[index] = value;
        TranslatedSamplerDescriptor::decode(changed)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(with(0, base[0] | (1 << 9)), "sampler anisotropy");
    assert_eq!(with(0, base[0] | (7 << 9)), "sampler anisotropy");
    assert_eq!(with(0, base[0] | (1 << 12)), "sampler compare");
    assert_eq!(with(0, base[0] | (7 << 12)), "sampler compare");
    assert_eq!(
        with(0, base[0] | (1 << 15)),
        "unnormalized sampler coordinates"
    );
    assert_eq!(with(0, base[0] | (1 << 16)), "sampler tuning field");
    assert_eq!(with(0, base[0] | (1 << 28)), "sampler tuning field");
    assert_eq!(with(0, base[0] | (1 << 31)), "sampler compatibility mode");
    // `FILTER_MODE` 3 is reserved; 1 and 2 are the min and max reductions.
    assert_eq!(
        with(0, base[0] | (3 << 29)),
        "sampler min/max filter",
        "filter mode 3"
    );
    // The four supported address modes reach the `VkSampler` and the
    // shader's coordinate is wrapped before the texel is selected.
    for (mode, want) in [
        (0, vk::SamplerAddressMode::REPEAT),
        (1, vk::SamplerAddressMode::MIRRORED_REPEAT),
        (2, vk::SamplerAddressMode::CLAMP_TO_EDGE),
        (6, vk::SamplerAddressMode::CLAMP_TO_BORDER),
    ] {
        let descriptor =
            TranslatedSamplerDescriptor::new(1, [mode | (mode << 3) | (mode << 6), 0, 0, 0])
                .unwrap();
        assert_eq!(descriptor.create_info().address_mode_u, want);
        assert_eq!(descriptor.create_info().address_mode_v, want);
        assert_eq!(descriptor.create_info().address_mode_w, want);
    }
    // Address modes: 3 is mirror-once, 4/5 half-border, 7 mirror-border.
    for (mode, name) in [
        (3, "sampler mirror-once address mode"),
        (4, "sampler half-border address mode"),
        (5, "sampler half-border address mode"),
        (7, "sampler mirror-border address mode"),
    ] {
        for shift in [0, 3, 6] {
            let changed = (base[0] & !(7 << shift)) | (mode << shift);
            assert_eq!(with(0, changed), name, "mode {mode} shift {shift}");
        }
    }
    // One mip: the clamp and bias map, but an inverted clamp is not a
    // legal `VkSamplerCreateInfo`. `LOD_BIAS_SEC` is not mapped.
    assert_eq!(with(1, (1 << 12) | 2), "inverted sampler LOD clamp");
    assert_eq!(with(2, 1 << 14), "sampler LOD bias");
    // Point and bilinear are the only filters.
    assert_eq!(with(2, 2 << 20), "sampler filter");
    assert_eq!(with(2, 3 << 22), "sampler filter");
    assert_eq!(with(2, 3 << 26), "sampler mip filter");
    // Table border colours and the reserved word 3 bits.
    assert_eq!(with(3, 3 << 30), "sampler border color table");
    assert_eq!(with(3, 1 << 12), "sampler tuning field");
    // Slot 0 is the null sentinel, not a translated sampler.
    assert_eq!(
        TranslatedSamplerDescriptor::nearest_clamp(NULL_SLOT)
            .unwrap_err()
            .to_string(),
        "slot 0 is the null sampler sentinel, not a translated sampler"
    );
    assert_eq!(
        TranslatedSamplerDescriptor::translated_slot([NULL_SLOT, 0, 0, 0])
            .unwrap_err()
            .to_string(),
        "null sampler descriptor"
    );
}

/// A copy of the translated 16 bytes names the same sampler slot: the slot
/// lives in word 0, so a table copy still points at the runtime's sampler.
#[test]
fn a_copied_sampler_descriptor_keeps_its_slot() {
    let descriptor = TranslatedSamplerDescriptor::bilinear_clamp(2).unwrap();
    let copy = descriptor.words();
    assert_eq!(
        TranslatedSamplerDescriptor::translated_slot(copy).unwrap(),
        descriptor.slot()
    );
    assert_eq!(copy[1..], descriptor.original_words()[1..]);
}

/// (#12) The legacy S# path consults the effective
/// `maxSamplerLodBias`: a portability device without `samplerMipLodBias`
/// accepts only zero even when the raw device limit is non-zero.
#[test]
fn legacy_sampler_lod_bias_follows_the_portability_subset() {
    let restricted = PortabilitySubset {
        extension: true,
        ..PortabilitySubset::default()
    };
    assert!(check_sampler_lod_bias(0.0, 16.0, &restricted).is_ok());
    let error = check_sampler_lod_bias(1.0 / 256.0, 16.0, &restricted)
        .unwrap_err()
        .to_string();
    assert!(error.contains("sampler lod bias"), "{error}");
    assert!(error.contains("effective maxSamplerLodBias 0"), "{error}");

    let allowed = PortabilitySubset {
        sampler_mip_lod_bias: true,
        ..restricted
    };
    assert!(check_sampler_lod_bias(1.0 / 256.0, 16.0, &allowed).is_ok());
    assert!(check_sampler_lod_bias(17.0, 16.0, &allowed).is_err());

    // No extension means the raw device limit alone; extension=false
    // ignores a raw false bit.
    let plain = PortabilitySubset::default();
    assert!(check_sampler_lod_bias(16.0, 16.0, &plain).is_ok());
    assert!(check_sampler_lod_bias(17.0, 16.0, &plain).is_err());
}

fn moltenvk_caps() -> TextureBindingCaps {
    TextureBindingCaps {
        descriptor_buffer: false,
        descriptor_indexing: true,
        runtime_descriptor_array: true,
        descriptor_binding_partially_bound: true,
        shader_sampled_image_array_non_uniform_indexing: true,
        shader_storage_image_array_non_uniform_indexing: true,
        shader_storage_image_write_without_format: true,
        descriptor_binding_sampled_image_update_after_bind: true,
        descriptor_binding_storage_image_update_after_bind: true,
    }
}

fn moltenvk_uab() -> UpdateAfterBindLimits {
    UpdateAfterBindLimits {
        max_per_stage_descriptor_samplers: 500_000,
        max_per_stage_descriptor_sampled_images: 1_000_000,
        max_per_stage_descriptor_storage_images: 1_000_000,
        max_per_stage_resources: 500_000,
        max_descriptor_set_samplers: 500_000,
        max_descriptor_set_sampled_images: 1_000_000,
        max_descriptor_set_storage_images: 1_000_000,
        max_descriptors_in_all_pools: 1_073_741_824,
        max_per_set_descriptors: u32::MAX,
    }
}

fn moltenvk_limits() -> vk::PhysicalDeviceLimits {
    let mut limits = vk::PhysicalDeviceLimits::default();
    // Non-update-after-bind limits are tiny on MoltenVK; the legacy fit
    // must ignore them.
    limits.max_per_stage_descriptor_samplers = 16;
    limits.max_per_stage_descriptor_sampled_images = 256;
    limits.max_per_stage_descriptor_storage_images = 256;
    limits.max_sampler_allocation_count = 1_048_576;
    limits
}

#[test]
fn descriptor_buffer_is_preferred_when_available() {
    let caps = TextureBindingCaps {
        descriptor_buffer: true,
        ..moltenvk_caps()
    };
    let (path, counts) = select_binding(
        &caps,
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap();
    assert_eq!(path, TextureBindingPath::DescriptorBuffer);
    assert_eq!(counts, SlotCounts::BINDLESS);
}

#[test]
fn moltenvk_without_descriptor_buffer_selects_the_legacy_path() {
    let (path, counts) = select_binding(
        &moltenvk_caps(),
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap();
    assert_eq!(path, TextureBindingPath::LegacyUpdateAfterBind);
    assert_eq!(counts, SlotCounts::BINDLESS);
}

#[test]
fn missing_features_are_named_by_selection() {
    let mut caps = moltenvk_caps();
    caps.descriptor_indexing = false;
    let err = select_binding(
        &caps,
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap_err();
    assert!(err.contains("descriptorIndexing"), "{err}");
    assert!(err.contains("VK_EXT_descriptor_buffer"), "{err}");

    let mut caps = moltenvk_caps();
    caps.descriptor_binding_sampled_image_update_after_bind = false;
    let err = select_binding(
        &caps,
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap_err();
    assert!(
        err.contains("descriptorBindingSampledImageUpdateAfterBind"),
        "{err}"
    );

    let mut caps = moltenvk_caps();
    caps.descriptor_binding_storage_image_update_after_bind = false;
    let err = select_binding(
        &caps,
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap_err();
    assert!(
        err.contains("descriptorBindingStorageImageUpdateAfterBind"),
        "{err}"
    );

    // A descriptor-buffer device missing a common feature names only that
    // feature, not the legacy-only UAB features.
    let caps = TextureBindingCaps {
        descriptor_buffer: true,
        ..moltenvk_caps()
    };
    let mut caps = caps;
    caps.runtime_descriptor_array = false;
    let err = select_binding(
        &caps,
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap_err();
    assert!(err.contains("runtimeDescriptorArray"), "{err}");
    assert!(!err.contains("UpdateAfterBind"), "{err}");
}

#[test]
fn legacy_fit_clamps_each_array_and_refuses_unusable_limits() {
    let mut uab = moltenvk_uab();
    let limits = moltenvk_limits();
    let fit = fit_counts_legacy(&limits, &uab, SlotCounts::BINDLESS);
    assert_eq!(fit, SlotCounts::BINDLESS);

    // Non-UAB limits do not clamp the legacy path.
    let fit = fit_counts_legacy(
        &moltenvk_limits(),
        &uab,
        SlotCounts {
            images: 1000,
            samplers: 1000,
            storage_images: 1000,
        },
    );
    assert_eq!(
        fit,
        SlotCounts {
            images: 1000,
            samplers: 1000,
            storage_images: 1000
        }
    );

    uab.max_per_stage_descriptor_sampled_images = 100;
    uab.max_descriptor_set_sampled_images = 80;
    uab.max_per_stage_descriptor_samplers = 10;
    uab.max_descriptor_set_samplers = 12;
    uab.max_descriptor_set_storage_images = 60;
    let fit = fit_counts_legacy(&limits, &uab, SlotCounts::BINDLESS);
    assert_eq!(
        fit,
        SlotCounts {
            images: 80,
            samplers: 10,
            storage_images: 60
        }
    );
    assert_eq!(
        fit.shortfalls(SlotCounts::BINDLESS),
        [
            "image slots exhausted",
            "sampler slots exhausted",
            "storage slots exhausted"
        ]
    );

    // One live sampler per slot: maxSamplerAllocationCount clamps samplers.
    let mut small_sampler = moltenvk_uab();
    small_sampler.max_per_stage_descriptor_samplers = 500_000;
    let mut limits = moltenvk_limits();
    limits.max_sampler_allocation_count = 5;
    let fit = fit_counts_legacy(&limits, &small_sampler, SlotCounts::BINDLESS);
    assert_eq!(fit.samplers, 5);

    // Per-stage resource cap scales sampled + storage images.
    let mut tight_resources = moltenvk_uab();
    tight_resources.max_per_stage_resources = 100;
    let fit = fit_counts_legacy(
        &limits,
        &tight_resources,
        SlotCounts {
            images: 1000,
            samplers: 10,
            storage_images: 1000,
        },
    );
    assert!(fit.images + fit.storage_images <= 100, "{fit:?}");
    assert!(fit.images >= 1 && fit.storage_images >= 1, "{fit:?}");

    // All-pools cap scales all three and never raises a count.
    let mut tight_pool = moltenvk_uab();
    tight_pool.max_descriptors_in_all_pools = 100;
    let fit = fit_counts_legacy(
        &limits,
        &tight_pool,
        SlotCounts {
            images: 1000,
            samplers: 1000,
            storage_images: 1000,
        },
    );
    assert!(
        fit.images + fit.samplers + fit.storage_images <= 100,
        "{fit:?}"
    );
    assert!(fit.images >= 1 && fit.samplers >= 1 && fit.storage_images >= 1);

    // Zero limits or fewer than two slots per array make the path
    // unusable and selection refuses by name.
    let mut no_samplers = moltenvk_uab();
    no_samplers.max_per_stage_descriptor_samplers = 1;
    let fit = fit_counts_legacy(&limits, &no_samplers, SlotCounts::BINDLESS);
    assert_eq!(fit.samplers, 1);
    let err = select_binding(
        &moltenvk_caps(),
        &limits,
        &no_samplers,
        SlotCounts::BINDLESS,
    )
    .unwrap_err();
    assert!(err.contains("at least two slots per array"), "{err}");
    assert!(
        err.contains("maxPerStageDescriptorUpdateAfterBind"),
        "{err}"
    );

    let mut zero_pool = moltenvk_uab();
    zero_pool.max_descriptors_in_all_pools = 0;
    let fit = fit_counts_legacy(&limits, &zero_pool, SlotCounts::BINDLESS);
    assert_eq!(fit.least(), 0);
    assert!(select_binding(&moltenvk_caps(), &limits, &zero_pool, SlotCounts::BINDLESS).is_err());
}

#[test]
fn legacy_fit_respects_max_per_set_descriptors() {
    let limits = moltenvk_limits();
    let mut uab = moltenvk_uab();
    // MoltenVK 1.4.2 reports maxPerSetDescriptors = 1212 while its
    // update-after-bind limits and all-pools budget are huge. The total
    // must be scaled down to 1212, keeping every array usable.
    uab.max_per_set_descriptors = 1212;
    let fit = fit_counts_legacy(&limits, &uab, SlotCounts::BINDLESS);
    let total = fit.images + fit.samplers + fit.storage_images;
    assert_eq!(total, 1212, "{fit:?}");
    assert!(fit.images >= 2 && fit.samplers >= 2 && fit.storage_images >= 2);
    assert!(fit.images <= SlotCounts::BINDLESS.images);
    assert!(fit.samplers <= SlotCounts::BINDLESS.samplers);
    assert!(fit.storage_images <= SlotCounts::BINDLESS.storage_images);
    assert_eq!(
        fit.shortfalls(SlotCounts::BINDLESS),
        [
            "image slots exhausted",
            "sampler slots exhausted",
            "storage slots exhausted"
        ]
    );
    let (path, selected) =
        select_binding(&moltenvk_caps(), &limits, &uab, SlotCounts::BINDLESS).unwrap();
    assert_eq!(path, TextureBindingPath::LegacyUpdateAfterBind);
    assert_eq!(selected, fit);

    // The effective total cap is the smaller of maxPerSetDescriptors and
    // maxUpdateAfterBindDescriptorsInAllPools.
    let mut pool_limited = uab;
    pool_limited.max_descriptors_in_all_pools = 500;
    let fit = fit_counts_legacy(&limits, &pool_limited, SlotCounts::BINDLESS);
    assert_eq!(
        fit.images + fit.samplers + fit.storage_images,
        500,
        "{fit:?}"
    );
    assert!(fit.images >= 2 && fit.samplers >= 2 && fit.storage_images >= 2);

    let mut set_limited = moltenvk_uab();
    set_limited.max_per_set_descriptors = 500;
    let fit = fit_counts_legacy(&limits, &set_limited, SlotCounts::BINDLESS);
    assert_eq!(
        fit.images + fit.samplers + fit.storage_images,
        500,
        "{fit:?}"
    );
    assert!(fit.images >= 2 && fit.samplers >= 2 && fit.storage_images >= 2);

    // A skewed request still keeps two slots for the tiny array when the
    // cap allows six descriptors.
    let mut skewed = moltenvk_uab();
    skewed.max_per_set_descriptors = 1212;
    let fit = fit_counts_legacy(
        &limits,
        &skewed,
        SlotCounts {
            images: 100_000,
            samplers: 3,
            storage_images: 100_000,
        },
    );
    assert_eq!(fit.samplers, 2, "{fit:?}");
    assert!(fit.images >= 2 && fit.storage_images >= 2, "{fit:?}");
    assert!(
        fit.images + fit.samplers + fit.storage_images <= 1212,
        "{fit:?}"
    );

    // Six descriptors is the smallest total that gives every array a
    // sentinel plus one usable slot; smaller caps refuse by name.
    let mut six = moltenvk_uab();
    six.max_per_set_descriptors = 6;
    let fit = fit_counts_legacy(&limits, &six, SlotCounts::BINDLESS);
    assert_eq!(
        fit,
        SlotCounts {
            images: 2,
            samplers: 2,
            storage_images: 2
        }
    );
    assert!(select_binding(&moltenvk_caps(), &limits, &six, SlotCounts::BINDLESS).is_ok());

    let mut five = moltenvk_uab();
    five.max_per_set_descriptors = 5;
    let fit = fit_counts_legacy(&limits, &five, SlotCounts::BINDLESS);
    assert!(
        fit.images + fit.samplers + fit.storage_images <= 5,
        "{fit:?}"
    );
    let err = select_binding(&moltenvk_caps(), &limits, &five, SlotCounts::BINDLESS).unwrap_err();
    assert!(err.contains("at least two slots per array"), "{err}");
    assert!(err.contains("maxPerSetDescriptors=5"), "{err}");

    let mut two = moltenvk_uab();
    two.max_per_set_descriptors = 2;
    let fit = fit_counts_legacy(&limits, &two, SlotCounts::BINDLESS);
    assert_eq!(fit.least(), 0);
    assert!(select_binding(&moltenvk_caps(), &limits, &two, SlotCounts::BINDLESS).is_err());

    let mut zero = moltenvk_uab();
    zero.max_per_set_descriptors = 0;
    let fit = fit_counts_legacy(&limits, &zero, SlotCounts::BINDLESS);
    assert_eq!(fit.least(), 0);
    assert!(select_binding(&moltenvk_caps(), &limits, &zero, SlotCounts::BINDLESS).is_err());
}

#[test]
fn default_features_offer_no_fixed_set_backend() {
    let caps = TextureBindingCaps::from_features(&crate::context::Features::default());
    let err = select_binding(
        &caps,
        &moltenvk_limits(),
        &moltenvk_uab(),
        SlotCounts::BINDLESS,
    )
    .unwrap_err();
    assert!(err.contains("descriptorIndexing"), "{err}");
    assert!(err.contains("runtimeDescriptorArray"), "{err}");
    assert!(
        err.contains("descriptorBindingSampledImageUpdateAfterBind"),
        "{err}"
    );
    assert!(
        err.contains("descriptorBindingStorageImageUpdateAfterBind"),
        "{err}"
    );
    assert!(err.contains("VK_EXT_descriptor_buffer"), "{err}");
}

#[test]
fn legacy_bindings_are_partially_bound_and_update_after_bind() {
    let counts = SlotCounts {
        images: 8,
        samplers: 3,
        storage_images: 5,
    };
    let bindings = legacy_bindings(STAGES, counts);
    assert_eq!(bindings[0].binding, TextureReflection::IMAGE_BINDING);
    assert_eq!(bindings[0].kind, BindingKind::SampledImage);
    assert_eq!(bindings[0].count, 8);
    assert_eq!(bindings[1].binding, TextureReflection::SAMPLER_BINDING);
    assert_eq!(bindings[1].kind, BindingKind::Sampler);
    assert_eq!(bindings[1].count, 3);
    assert_eq!(
        bindings[2].binding,
        TextureReflection::STORAGE_IMAGE_BINDING
    );
    assert_eq!(bindings[2].kind, BindingKind::StorageImage);
    assert_eq!(bindings[2].count, 5);
    for binding in bindings {
        assert_eq!(binding.stages, STAGES);
        assert!(binding.partially_bound);
        assert!(binding.update_after_bind);
    }
}
