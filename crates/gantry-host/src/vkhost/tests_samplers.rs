//! RFC 0012 SX1-SX3: extended samplers on `VkHost`, device-free. The device
//! proof is `texsample --vkhost` (separate min/mag filters read back, one slot
//! for a legacy sampler and its `from_legacy` form, reduction, custom border
//! colours) and `resources --vkhost`
//! (`Descriptor::SamplerEx` and `create_root_signature_ex` through the
//! neutral API).

use std::cell::RefCell;

use ash::vk;
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, Descriptor, DescriptorHeapDesc, DescriptorKind, Filter,
    SamplerBorder, SamplerDesc, SamplerDescEx, SamplerReduction,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    RootParameter, RootSignatureDesc, RootSignatureDescEx, StaticSampler, StaticSamplerEx,
};
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use super::heaps::{check_write, Heap};
use super::pipelines::{custom_border_info, reduction_info, sampler_info};
use super::roots::{
    check_sampler, check_sampler_for_device, check_slot_sampler, root_layout, root_layout_ex,
    CustomBorders, SamplerSlots, SetSlot, TextureSlots,
};

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

/// The check every entry point runs, with the limits of a device that has
/// anisotropy up to 16 and mirror-once and no min/max reduction.
fn check(desc: &SamplerDescEx) -> GpuResult<()> {
    check_sampler(desc, 16.0, 16.0, true, false, false)
}

/// The same device with `Features::sampler_reduction` (RFC 0012 SX2).
fn check_reducing(desc: &SamplerDescEx) -> GpuResult<()> {
    check_sampler(desc, 16.0, 16.0, true, true, false)
}

/// The same device with `Features::sampler_custom_border_colors` (SX3) and
/// without reduction.
fn check_customising(desc: &SamplerDescEx) -> GpuResult<()> {
    check_sampler(desc, 16.0, 16.0, true, false, true)
}

#[test]
fn min_and_mag_filters_map_independently() {
    let base = SamplerDescEx::default();
    for (min, mag) in [
        (Filter::Nearest, Filter::Nearest),
        (Filter::Nearest, Filter::Linear),
        (Filter::Linear, Filter::Nearest),
        (Filter::Linear, Filter::Linear),
    ] {
        let info = sampler_info(&base.with_min_filter(min).with_mag_filter(mag)).unwrap();
        let vk_filter = |filter| match filter {
            Filter::Nearest => vk::Filter::NEAREST,
            _ => vk::Filter::LINEAR,
        };
        assert_eq!(info.min_filter, vk_filter(min), "{min:?}/{mag:?}");
        assert_eq!(info.mag_filter, vk_filter(mag), "{min:?}/{mag:?}");
    }
    // The mip filter stays its own field.
    let mut mixed = base
        .with_min_filter(Filter::Nearest)
        .with_mag_filter(Filter::Linear);
    mixed.mip_filter = Filter::Nearest;
    let info = sampler_info(&mixed).unwrap();
    assert_eq!(info.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    // A legacy description maps both filters to its one.
    let legacy = SamplerDesc {
        filter: Filter::Nearest,
        ..SamplerDesc::linear_wrap()
    };
    let info = sampler_info(&SamplerDescEx::from_legacy(&legacy)).unwrap();
    assert_eq!(
        (info.min_filter, info.mag_filter),
        (vk::Filter::NEAREST, vk::Filter::NEAREST)
    );
}

#[test]
fn a_reduction_maps_to_its_mode() {
    let base = SamplerDescEx::default();
    // The weighted average is the default: no struct is chained.
    assert!(reduction_info(&base).unwrap().is_none());
    for (reduction, mode) in [
        (SamplerReduction::Min, vk::SamplerReductionMode::MIN),
        (SamplerReduction::Max, vk::SamplerReductionMode::MAX),
    ] {
        let desc = base.with_reduction(reduction);
        let info = reduction_info(&desc).unwrap().expect("a chained struct");
        assert_eq!(info.reduction_mode, mode, "{reduction:?}");
        // The rest of the create info is untouched by the mode.
        let (reduced, plain) = (sampler_info(&desc).unwrap(), sampler_info(&base).unwrap());
        assert_eq!(
            (reduced.min_filter, reduced.mag_filter, reduced.border_color),
            (plain.min_filter, plain.mag_filter, plain.border_color)
        );
    }
}

#[test]
fn a_custom_colour_chains_its_value_with_no_format() {
    // RFC 0012 section 16: `FLOAT_CUSTOM_EXT` plus the value, whose format
    // is `UNDEFINED` because a sampler meets its image at run time.
    let base = SamplerDescEx::default();
    let rgba = [0.25f32, 0.5, 0.75, 0.125];
    let custom = base.with_border(SamplerBorder::custom_float(rgba));
    assert_eq!(
        sampler_info(&custom).unwrap().border_color,
        vk::BorderColor::FLOAT_CUSTOM_EXT
    );
    let info = custom_border_info(&custom).expect("a chained struct");
    // SAFETY: every member of the union is four 32-bit words.
    assert_eq!(unsafe { info.custom_border_color.float32 }, rgba);
    assert_eq!(info.format, vk::Format::UNDEFINED);

    // A custom colour equal by value to a built-in one is that built-in one:
    // no chained struct, and the built-in Vulkan colour.
    for (rgba, built_in) in [
        ([0.0; 4], vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
        ([-0.0; 4], vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
        ([0.0, 0.0, 0.0, 1.0], vk::BorderColor::FLOAT_OPAQUE_BLACK),
        ([1.0; 4], vk::BorderColor::FLOAT_OPAQUE_WHITE),
    ] {
        let desc = base.with_border(SamplerBorder::custom_float(rgba));
        assert_eq!(sampler_info(&desc).unwrap().border_color, built_in);
        assert!(custom_border_info(&desc).is_none(), "{rgba:?}");
    }
    // The built-ins themselves chain nothing, and the colour is the only
    // thing the chain depends on.
    for border in [
        SamplerBorder::TransparentBlack,
        SamplerBorder::OpaqueBlack,
        SamplerBorder::OpaqueWhite,
    ] {
        assert!(custom_border_info(&base.with_border(border)).is_none());
    }
    let other = base.with_border(SamplerBorder::custom_float([0.5; 4]));
    let (a, b) = (
        custom_border_info(&custom).unwrap(),
        custom_border_info(&other).unwrap(),
    );
    assert_ne!(unsafe { a.custom_border_color.float32 }, unsafe {
        b.custom_border_color.float32
    });
}

#[test]
fn comparison_samplers_follow_portability_mutable_comparison_samplers() {
    let plain = SamplerDesc::linear_wrap();
    let comparing = SamplerDesc {
        compare: Some(CompareOp::Less),
        ..plain
    };
    assert_eq!(
        check_sampler_for_device(&comparing, 16.0, 16.0, true, false, false, true),
        Ok(())
    );
    assert_eq!(
        check_sampler_for_device(&comparing, 16.0, 16.0, true, false, false, false),
        unsupported("mutable comparison samplers")
    );
    assert_eq!(
        check_sampler_for_device(&plain, 16.0, 16.0, true, false, false, false),
        Ok(())
    );
    // The extended form carries the same comparison state.
    let extended = SamplerDescEx::from_legacy(&comparing);
    assert_eq!(
        check_sampler_for_device(&extended, 16.0, 16.0, true, false, false, false),
        unsupported("mutable comparison samplers")
    );
    // Shared InvalidArgument rows still run before the capability gate.
    let reduction_compare = extended.with_reduction(SamplerReduction::Min);
    assert_eq!(
        check_sampler_for_device(&reduction_compare, 16.0, 16.0, true, false, false, false),
        invalid("sampler reduction with compare")
    );
}

#[test]
fn the_extended_rows_are_checked_in_order_and_by_name() {
    let base = SamplerDescEx::default();
    assert_eq!(check(&base), Ok(()));
    assert_eq!(
        check(&base.with_min_filter(Filter::Nearest)),
        Ok(()),
        "separate filters are accepted"
    );

    // Shared rows first: InvalidArgument beats Unsupported.
    let mut compare = base.with_reduction(SamplerReduction::Min);
    compare.compare = Some(CompareOp::Less);
    assert_eq!(check(&compare), invalid("sampler reduction with compare"));
    let nan = base
        .with_reduction(SamplerReduction::Max)
        .with_border(SamplerBorder::custom_float([f32::NAN, 0.0, 0.0, 0.0]));
    assert_eq!(check(&nan), invalid("sampler border colour"));

    // P3: a device that does not report reduction refuses Min and Max by
    // name, and accepts them when it does (SX2); the weighted average needs
    // no capability.
    for reduction in [SamplerReduction::Min, SamplerReduction::Max] {
        assert_eq!(
            check(&base.with_reduction(reduction)),
            unsupported("sampler reduction")
        );
        assert_eq!(check_reducing(&base.with_reduction(reduction)), Ok(()));
    }
    assert_eq!(check_reducing(&base), Ok(()));
    // P1 and P2 are `InvalidArgument` whatever the device reports.
    assert_eq!(
        check_reducing(&compare),
        invalid("sampler reduction with compare")
    );
    assert_eq!(check_reducing(&nan), invalid("sampler border colour"));
    // A reducing device without custom colours still refuses the colour, and
    // names the colour (not the reduction) when both apply.
    assert_eq!(
        check_reducing(
            &base
                .with_reduction(SamplerReduction::Max)
                .with_border(SamplerBorder::custom_float([0.25, 0.5, 0.75, 0.125]))
        ),
        unsupported("sampler custom border colour")
    );
    let custom = base.with_border(SamplerBorder::custom_float([0.25, 0.5, 0.75, 0.125]));
    // P4: refused by name without the capability, accepted with it (SX3),
    // and P1/P2 are `InvalidArgument` either way.
    assert_eq!(check(&custom), unsupported("sampler custom border colour"));
    assert_eq!(check_customising(&custom), Ok(()));
    assert_eq!(check_customising(&nan), invalid("sampler border colour"));
    assert_eq!(
        check_customising(&compare),
        invalid("sampler reduction with compare")
    );
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(
            check_customising(&base.with_border(SamplerBorder::custom_float([0.0, 0.0, bad, 0.0]))),
            invalid("sampler border colour"),
            "{bad}"
        );
    }
    // Colours outside [0, 1] are finite and accepted.
    assert_eq!(
        check_customising(&base.with_border(SamplerBorder::custom_float([-3.0, 7.5, 0.0, 2.0]))),
        Ok(())
    );
    // The reduction row still names itself when the colour is fine.
    assert_eq!(
        check_customising(&custom.with_reduction(SamplerReduction::Min)),
        unsupported("sampler reduction")
    );
    // Reduction is named before the colour when both apply.
    assert_eq!(
        check(&custom.with_reduction(SamplerReduction::Min)),
        unsupported("sampler reduction")
    );
    // A colour equal to a built-in one takes no custom budget and is accepted.
    for rgba in [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0; 4], [-0.0; 4]] {
        let desc = base.with_border(SamplerBorder::custom_float(rgba));
        assert_eq!(check(&desc), Ok(()), "{rgba:?}");
    }

    // The existing rows apply to the extended form, with the legacy names.
    let mut aniso = base;
    aniso.max_anisotropy = 32;
    assert_eq!(check(&aniso), unsupported("sampler anisotropy"));
    aniso.max_anisotropy = 0;
    assert_eq!(check(&aniso), unsupported("sampler anisotropy"));
    let mut bias = base;
    bias.mip_lod_bias = 17.0;
    assert_eq!(check(&bias), unsupported("sampler lod bias"));
    let mut lod = base;
    (lod.min_lod, lod.max_lod) = (3.0, 2.0);
    assert_eq!(check(&lod), unsupported("sampler lod range"));
    let mut once = base;
    once.address_v = AddressMode::MirrorOnce;
    assert_eq!(check(&once), Ok(()));
    assert_eq!(
        check_sampler(&once, 16.0, 16.0, false, false, false),
        unsupported("sampler mirror once")
    );
}

#[test]
fn a_legacy_description_gets_the_same_answer_in_either_form() {
    let mut cases = vec![SamplerDesc::default(), SamplerDesc::linear_wrap()];
    for (anisotropy, bias, lod) in [
        (0, 0.0, (0.0, 1.0)),
        (32, 0.0, (0.0, 1.0)),
        (1, 99.0, (0.0, 1.0)),
        (1, 0.0, (2.0, 1.0)),
    ] {
        cases.push(SamplerDesc {
            max_anisotropy: anisotropy,
            mip_lod_bias: bias,
            min_lod: lod.0,
            max_lod: lod.1,
            ..SamplerDesc::default()
        });
    }
    for desc in cases {
        for mirror_once in [false, true] {
            assert_eq!(
                check_sampler(&desc, 16.0, 16.0, mirror_once, false, false),
                check_sampler(
                    &SamplerDescEx::from_legacy(&desc),
                    16.0,
                    16.0,
                    mirror_once,
                    false,
                    false
                ),
                "{desc:?}"
            );
            assert_eq!(
                check_slot_sampler(&desc, 16.0, 1.0, mirror_once, false, false),
                check_sampler(&desc, 16.0, 1.0, mirror_once, false, false)
            );
        }
    }
}

#[test]
fn a_legacy_sampler_and_its_extended_form_share_one_slot() {
    let mut slots: SamplerSlots<u32> = SamplerSlots::new(8);
    let made = RefCell::new(Vec::new());
    let mut make = |slot: u32| {
        made.borrow_mut().push(slot);
        Ok(100 + slot)
    };
    let legacy = SamplerDesc {
        filter: Filter::Nearest,
        address_u: AddressMode::Border,
        border_color: BorderColor::OpaqueWhite,
        ..SamplerDesc::default()
    };
    let ex = SamplerDescEx::from_legacy(&legacy);
    let first = slots.acquire(&legacy, &mut make).unwrap();
    assert_eq!(slots.acquire(&ex, &mut make), Ok(first));
    assert_eq!(slots.acquire(&legacy, &mut make), Ok(first));
    // A custom colour equal to the built-in one shares it too.
    let by_value = ex.with_border(SamplerBorder::custom_float([1.0; 4]));
    assert_eq!(slots.acquire(&by_value, &mut make), Ok(first));
    assert_eq!(*made.borrow(), [first], "one sampler was made");

    // Separate min and mag filters are a different sampler, in either order,
    // and an equal pair shares.
    let nearest_linear = ex
        .with_min_filter(Filter::Nearest)
        .with_mag_filter(Filter::Linear);
    let linear_nearest = ex
        .with_min_filter(Filter::Linear)
        .with_mag_filter(Filter::Nearest);
    let a = slots.acquire(&nearest_linear, &mut make).unwrap();
    let b = slots.acquire(&linear_nearest, &mut make).unwrap();
    assert_ne!(a, first);
    assert_ne!(b, first);
    assert_ne!(a, b);
    assert_eq!(slots.acquire(&nearest_linear, &mut make), Ok(a));
    assert_eq!(slots.acquire(&linear_nearest, &mut make), Ok(b));
    // Both filters nearest is the legacy nearest sampler again.
    let both_nearest = nearest_linear.with_mag_filter(Filter::Nearest);
    assert_eq!(slots.acquire(&both_nearest, &mut make), Ok(first));
}

#[test]
fn the_reduction_is_part_of_the_slot_key() {
    // RFC 0012 section 15: the key is the canonical description, so the same
    // filters under three reduction modes are three samplers, and the weighted
    // average is the legacy sampler again.
    let mut slots: SamplerSlots<u32> = SamplerSlots::new(8);
    let made = RefCell::new(Vec::new());
    let mut make = |slot: u32| {
        made.borrow_mut().push(slot);
        Ok(100 + slot)
    };
    let linear = SamplerDesc::linear_wrap();
    let average = SamplerDescEx::from_legacy(&linear);
    let first = slots.acquire(&linear, &mut make).unwrap();
    let min = slots
        .acquire(&average.with_reduction(SamplerReduction::Min), &mut make)
        .unwrap();
    let max = slots
        .acquire(&average.with_reduction(SamplerReduction::Max), &mut make)
        .unwrap();
    assert_eq!(
        [first, min, max]
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3
    );
    assert_eq!(
        slots.acquire(&average.with_reduction(SamplerReduction::Min), &mut make),
        Ok(min)
    );
    assert_eq!(
        slots.acquire(
            &average.with_reduction(SamplerReduction::WeightedAverage),
            &mut make
        ),
        Ok(first)
    );
    assert_eq!(made.borrow().len(), 3, "three samplers were made");
}

#[test]
fn a_custom_colour_is_keyed_by_its_bits() {
    // Section 15: equal bits share a slot, different bits do not.
    let mut slots: SamplerSlots<u32> = SamplerSlots::new(8);
    let mut make = |slot: u32| Ok(100 + slot);
    let base = SamplerDescEx::default();
    let colour = |rgba: [f32; 4]| base.with_border(SamplerBorder::custom_float(rgba));
    let a = slots
        .acquire(&colour([0.25, 0.5, 0.75, 0.125]), &mut make)
        .unwrap();
    assert_eq!(
        slots.acquire(&colour([0.25, 0.5, 0.75, 0.125]), &mut make),
        Ok(a)
    );
    let b = slots
        .acquire(&colour([0.25, 0.5, 0.75, 0.25]), &mut make)
        .unwrap();
    assert_ne!(a, b);
    // Colours that differ only in the bits of a value are distinct keys.
    let c = slots
        .acquire(
            &colour([0.25, 0.5, 0.75, f32::from_bits(0.125f32.to_bits() + 1)]),
            &mut make,
        )
        .unwrap();
    assert_ne!(c, a);
    // A custom colour is not the built-in one it is near.
    let white = slots
        .acquire(&base.with_border(SamplerBorder::OpaqueWhite), &mut make)
        .unwrap();
    let near_white = slots
        .acquire(&colour([1.0, 1.0, 1.0, 0.999]), &mut make)
        .unwrap();
    assert_ne!(white, near_white);
}

#[test]
fn caller_holds_and_static_samplers_share_across_the_two_forms() {
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    let mut made = Vec::new();
    let legacy = SamplerDesc::linear_wrap();
    let ex = SamplerDescEx::from_legacy(&legacy);
    let mut make = |slot: u32| {
        made.push(slot);
        Ok(100 + slot)
    };
    let held = slots.hold_sampler(&legacy, 0, |_| {}, &mut make).unwrap();
    assert_eq!(slots.acquire_sampler(&ex, 0, |_| {}, &mut make), Ok(held));
    assert_eq!(slots.hold_sampler(&ex, 0, |_| {}, &mut make), Ok(held));
    assert_eq!(made, [held]);
    // Every user is counted: the sampler outlives all but the last.
    assert_eq!(slots.release_sampler(held), None);
}

#[test]
fn the_two_root_signature_forms_have_one_layout_and_one_set_of_rows() {
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 4,
    }];
    let statics = |registers: &[(u32, u32)]| -> (Vec<StaticSampler>, Vec<StaticSamplerEx>) {
        (
            registers
                .iter()
                .map(|&(space, register)| StaticSampler {
                    shader_register: register,
                    register_space: space,
                    desc: SamplerDesc::linear_wrap(),
                })
                .collect(),
            registers
                .iter()
                .map(|&(space, register)| StaticSamplerEx {
                    shader_register: register,
                    register_space: space,
                    desc: SamplerDescEx::default().with_min_filter(Filter::Nearest),
                })
                .collect(),
        )
    };
    for registers in [
        &[][..],
        &[(0, 0)],
        &[(0, 0), (0, 1), (1, 0)],
        &[(0, 3), (0, 3)],
        &[(0, u32::MAX), (2, 0)],
    ] {
        let (legacy, extended) = statics(registers);
        let a = root_layout(
            &RootSignatureDesc::new(&params).with_static_samplers(&legacy),
            64,
        );
        let b = root_layout_ex(
            &RootSignatureDescEx::new(&params).with_static_samplers(&extended),
            64,
        );
        assert_eq!(a, b, "{registers:?}");
    }
    // The overlap row names the same registers on both.
    let (_, extended) = statics(&[(0, 3), (0, 3)]);
    assert_eq!(
        root_layout_ex(
            &RootSignatureDescEx::new(&params).with_static_samplers(&extended),
            64
        )
        .map(drop),
        invalid("root register overlap")
    );
    // The S# table address takes its field after the parameters, as before.
    let (_, one) = statics(&[(0, 0)]);
    let layout = root_layout_ex(
        &RootSignatureDescEx::new(&params).with_static_samplers(&one),
        64,
    )
    .unwrap();
    assert!(layout.sampler_table.is_some());
}

#[test]
fn an_extended_sampler_descriptor_has_the_sampler_kind_row() {
    let mock = MockHost::new();
    let extended = [Descriptor::SamplerEx(SamplerDescEx::default())];
    for kind in [
        DescriptorKind::ConstantBufferView,
        DescriptorKind::ShaderResourceView,
        DescriptorKind::UnorderedAccessView,
        DescriptorKind::Sampler,
    ] {
        let heap = Heap::<&'static str>::new(DescriptorHeapDesc::new(kind, 4), None, 0);
        let mock_heap = mock
            .create_descriptor_heap(&DescriptorHeapDesc::new(kind, 4))
            .unwrap();
        let ours = check_write(&heap, 0, &extended, |_| Err(GpuError::InvalidHandle));
        let theirs = mock.write_descriptors(mock_heap, 0, &extended);
        if kind == DescriptorKind::Sampler {
            // The kind row agrees; the mock then refuses the capability that
            // VkHost reports.
            assert_eq!(ours, Ok(()));
            assert_eq!(theirs, unsupported("extended samplers"));
        } else {
            assert_eq!(ours, invalid("descriptor kind mismatch"), "{kind:?}");
            assert_eq!(theirs, ours, "{kind:?}");
        }
        // Past the end is the range row on both, before any kind row.
        assert_eq!(
            check_write(&heap, 4, &extended, |_| Err(GpuError::InvalidHandle)),
            Err(GpuError::OutOfRange)
        );
        assert_eq!(
            mock.write_descriptors(mock_heap, 4, &extended),
            Err(GpuError::OutOfRange)
        );
    }
}

#[test]
fn custom_border_samplers_are_counted_until_they_are_destroyed() {
    // RFC 0012 section 14.2, P5: the count is of samplers created and not yet
    // destroyed, so a slot let go whose submission has not completed still
    // counts, and the device's number is a hard limit.
    let mut borders: CustomBorders<u32> = CustomBorders::new(2);
    assert_eq!(borders.admit(), Ok(()));
    borders.created(1);
    assert_eq!(borders.admit(), Ok(()));
    borders.created(2);
    assert_eq!(borders.live(), 2);
    assert_eq!(
        borders.admit(),
        unsupported("custom border colour samplers exhausted")
    );
    // Destroying a sampler that was never counted (a built-in colour) frees
    // nothing; destroying a counted one frees one.
    borders.destroyed(99);
    assert_eq!(
        borders.admit(),
        unsupported("custom border colour samplers exhausted")
    );
    borders.destroyed(1);
    assert_eq!(borders.admit(), Ok(()));
    borders.created(3);
    assert_eq!(borders.live(), 2);
    // A device that reports none admits none.
    let none: CustomBorders<u32> = CustomBorders::new(0);
    assert_eq!(
        none.admit(),
        unsupported("custom border colour samplers exhausted")
    );
}

#[test]
fn a_retired_custom_sampler_counts_until_its_submission_completes() {
    // The set's two halves together, as `write_sampler` and `destroy_sampler`
    // drive them: a hold let go is retired against timeline value 7, so its
    // sampler (and its count) survives until `completed` reaches 7, and a new
    // custom colour is refused meanwhile even though a slot's description is
    // gone. Equal descriptions share one sampler and one count.
    let borders = RefCell::new(CustomBorders::<u32>::new(1));
    let mut slots: TextureSlots<u32> = TextureSlots::new(4);
    let base = SamplerDescEx::default();
    let red = base.with_border(SamplerBorder::custom_float([1.0, 0.0, 0.0, 1.0]));
    let green = base.with_border(SamplerBorder::custom_float([0.0, 1.0, 0.0, 1.0]));
    let create = |slot: u32| {
        borders.borrow().admit()?;
        borders.borrow_mut().created(100 + slot);
        Ok(100 + slot)
    };
    let destroy = |sampler: u32| borders.borrow_mut().destroyed(sampler);

    let held = slots.hold_sampler(&red, 0, destroy, create).unwrap();
    // The same colour shares the slot and creates nothing.
    assert_eq!(slots.hold_sampler(&red, 0, destroy, create), Ok(held));
    assert_eq!(borders.borrow().live(), 1);
    // A second colour is a second sampler, and the device allows one.
    assert_eq!(
        slots.hold_sampler(&green, 0, destroy, create),
        unsupported("custom border colour samplers exhausted")
    );
    // Let both holds go, retired against submission 7.
    assert!(slots.retire(7, SetSlot::Sampler(held)));
    assert!(slots.retire(7, SetSlot::Sampler(held)));
    // Submission 6 is done, 7 is not: the sampler is alive and still counts.
    assert_eq!(
        slots.hold_sampler(&green, 6, destroy, create),
        unsupported("custom border colour samplers exhausted")
    );
    assert_eq!(borders.borrow().live(), 1);
    // Once 7 completes the retirement is collected first, the sampler is
    // destroyed and uncounted, and the new colour is admitted.
    let next = slots.hold_sampler(&green, 7, destroy, create).unwrap();
    assert_eq!(borders.borrow().live(), 1);
    assert_eq!(slots.drain(), vec![100 + next]);
}
