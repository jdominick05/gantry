//! RFC 0012 SX1: the extended sampler description, its shared rows, its
//! canonical form and the way `MockHost` and the presets stand.
//!
//! Everything here is device-free. The Vulkan half is `texsample --vkhost`
//! and `resources --vkhost`.

use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, Descriptor, DescriptorHeapDesc, DescriptorKind, Filter,
    SamplerBorder, SamplerDesc, SamplerDescEx, SamplerReduction,
};
use gantry_host_api::device::Features;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{RootSignatureDescEx, StaticSamplerEx};
use gantry_host_api::{GpuError, HostGpu};

/// A legacy description that differs from the default in every field.
fn busy_legacy() -> SamplerDesc {
    SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Mirror,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Border,
        mip_lod_bias: 0.5,
        max_anisotropy: 4,
        compare: Some(CompareOp::GreaterEqual),
        min_lod: 1.0,
        max_lod: 6.0,
        border_color: BorderColor::OpaqueBlack,
    }
}

#[test]
fn a_legacy_description_round_trips_through_the_extended_one() {
    for legacy in [SamplerDesc::default(), busy_legacy()] {
        let ex = SamplerDescEx::from_legacy(&legacy);
        assert_eq!(ex.min_filter, legacy.filter);
        assert_eq!(ex.mag_filter, legacy.filter);
        assert_eq!(ex.mip_filter, legacy.mip_filter);
        assert_eq!(ex.reduction, SamplerReduction::WeightedAverage);
        assert_eq!(ex.compare, legacy.compare);
        assert_eq!(ex.max_anisotropy, legacy.max_anisotropy);
        assert_eq!(ex.to_legacy(), Some(legacy));
        assert_eq!(SamplerDescEx::from(&legacy), ex);
        assert_eq!(ex.check(), Ok(()));
    }
    assert_eq!(
        SamplerDescEx::default(),
        SamplerDescEx::from_legacy(&SamplerDesc::linear_wrap())
    );
}

#[test]
fn each_built_in_border_maps_both_ways() {
    for (legacy, ex) in [
        (
            BorderColor::TransparentBlack,
            SamplerBorder::TransparentBlack,
        ),
        (BorderColor::OpaqueBlack, SamplerBorder::OpaqueBlack),
        (BorderColor::OpaqueWhite, SamplerBorder::OpaqueWhite),
    ] {
        let desc = SamplerDescEx::from_legacy(&SamplerDesc {
            border_color: legacy,
            ..SamplerDesc::default()
        });
        assert_eq!(desc.border, ex);
        assert_eq!(desc.to_legacy().unwrap().border_color, legacy);
    }
}

#[test]
fn only_a_sampler_the_legacy_form_can_say_has_a_legacy_form() {
    let base = SamplerDescEx::default();
    // Separate min and mag filters.
    assert_eq!(base.with_min_filter(Filter::Nearest).to_legacy(), None);
    assert_eq!(base.with_mag_filter(Filter::Nearest).to_legacy(), None);
    // Both set to the same filter is the legacy filter again.
    let nearest = base
        .with_min_filter(Filter::Nearest)
        .with_mag_filter(Filter::Nearest);
    assert_eq!(nearest.to_legacy().unwrap().filter, Filter::Nearest);
    // A reduction and a custom colour have none.
    assert_eq!(base.with_reduction(SamplerReduction::Min).to_legacy(), None);
    assert_eq!(base.with_reduction(SamplerReduction::Max).to_legacy(), None);
    let custom = base.with_border(SamplerBorder::custom_float([0.25, 0.5, 0.75, 0.125]));
    assert_eq!(custom.to_legacy(), None);
    // A custom colour equal to a built-in one does (section 15).
    let white = base.with_border(SamplerBorder::custom_float([1.0; 4]));
    assert_eq!(
        white.to_legacy().unwrap().border_color,
        BorderColor::OpaqueWhite
    );
}

#[test]
fn the_const_constructors_work_in_const_context() {
    const NEAREST_MIN: SamplerDescEx = SamplerDescEx::from_legacy(&SamplerDesc::linear_wrap())
        .with_min_filter(Filter::Nearest)
        .with_border(SamplerBorder::custom_float([0.0, 0.0, 0.0, 1.0]))
        .with_reduction(SamplerReduction::WeightedAverage)
        .with_mag_filter(Filter::Linear);
    assert_eq!(NEAREST_MIN.min_filter, Filter::Nearest);
    assert_eq!(NEAREST_MIN.mag_filter, Filter::Linear);
    assert_eq!(
        NEAREST_MIN.border,
        SamplerBorder::CustomFloat([0, 0, 0, 1.0f32.to_bits()])
    );
}

#[test]
fn a_custom_border_equal_to_a_built_in_one_canonicalises_to_it() {
    let canonical = |rgba: [f32; 4]| SamplerBorder::custom_float(rgba).canonical();
    assert_eq!(canonical([0.0; 4]), SamplerBorder::TransparentBlack);
    // Negative zero is zero by value.
    assert_eq!(
        canonical([-0.0, 0.0, -0.0, -0.0]),
        SamplerBorder::TransparentBlack
    );
    assert_eq!(canonical([0.0, 0.0, 0.0, 1.0]), SamplerBorder::OpaqueBlack);
    assert_eq!(canonical([-0.0, 0.0, 0.0, 1.0]), SamplerBorder::OpaqueBlack);
    assert_eq!(canonical([1.0; 4]), SamplerBorder::OpaqueWhite);
    // One component off, in any position, stays custom, and compares by bits.
    for at in 0..4 {
        let mut rgba = [1.0f32; 4];
        rgba[at] = 0.999;
        assert_eq!(canonical(rgba), SamplerBorder::custom_float(rgba));
        let mut rgba = [0.0f32, 0.0, 0.0, 1.0];
        rgba[at] = 0.5;
        assert_eq!(canonical(rgba), SamplerBorder::custom_float(rgba));
    }
    assert_ne!(
        SamplerBorder::custom_float([0.25; 4]),
        SamplerBorder::custom_float([0.5; 4])
    );
    // A built-in colour is its own canonical form.
    for border in [
        SamplerBorder::TransparentBlack,
        SamplerBorder::OpaqueBlack,
        SamplerBorder::OpaqueWhite,
    ] {
        assert_eq!(border.canonical(), border);
    }
    // Two samplers that differ only by a built-in-equal custom colour
    // canonicalise to the same description.
    let a = SamplerDescEx::default().with_border(SamplerBorder::custom_float([1.0; 4]));
    let b = SamplerDescEx::default().with_border(SamplerBorder::OpaqueWhite);
    assert_ne!(a, b);
    assert_eq!(a.canonical(), b.canonical());
    assert_eq!(a.canonical().canonical(), a.canonical());
}

#[test]
fn p1_a_reduction_with_a_comparison_is_refused_by_name() {
    let mut compare = SamplerDescEx::default();
    compare.compare = Some(CompareOp::Less);
    assert_eq!(compare.check(), Ok(()));
    for reduction in [SamplerReduction::Min, SamplerReduction::Max] {
        assert_eq!(
            compare.with_reduction(reduction).check(),
            Err(GpuError::InvalidArgument("sampler reduction with compare"))
        );
        // Without a comparison the same reduction is a valid description (a
        // host that cannot do it refuses it by its own name).
        assert_eq!(
            SamplerDescEx::default().with_reduction(reduction).check(),
            Ok(())
        );
    }
    assert_eq!(
        compare
            .with_reduction(SamplerReduction::WeightedAverage)
            .check(),
        Ok(())
    );
}

#[test]
fn p2_a_border_component_that_is_not_finite_is_refused_by_name() {
    let refused = Err(GpuError::InvalidArgument("sampler border colour"));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -f32::NAN] {
        for at in 0..4 {
            let mut rgba = [0.25f32; 4];
            rgba[at] = bad;
            let desc = SamplerDescEx::default().with_border(SamplerBorder::custom_float(rgba));
            assert_eq!(desc.check(), refused, "component {at} = {bad}");
        }
    }
    // Finite colours outside [0, 1] are valid floats, as in D3D12.
    for rgba in [[2.0, -1.0, 0.0, 1e30], [f32::MAX, f32::MIN, 0.0, 0.0]] {
        let desc = SamplerDescEx::default().with_border(SamplerBorder::custom_float(rgba));
        assert_eq!(desc.check(), Ok(()));
    }
    // P1 comes first when both apply.
    let mut both = SamplerDescEx::default()
        .with_reduction(SamplerReduction::Max)
        .with_border(SamplerBorder::custom_float([f32::NAN; 4]));
    both.compare = Some(CompareOp::Always);
    assert_eq!(
        both.check(),
        Err(GpuError::InvalidArgument("sampler reduction with compare"))
    );
}

#[test]
fn both_presets_and_the_mock_report_no_extended_sampler_capability() {
    let mock = MockHost::new();
    for features in [Features::default(), Features::minimal(), *mock.features()] {
        assert!(!features.extended_samplers);
        assert!(!features.sampler_reduction);
        assert!(!features.sampler_custom_border_colors);
        assert_eq!(features.max_custom_border_colors, 0);
    }
    // A host built on a preset keeps the defaults.
    let built = Features {
        timeline_fences: true,
        ..Features::default()
    };
    assert!(!built.extended_samplers);
}

#[test]
fn the_default_signature_method_and_the_mock_answer_extended_samplers_unsupported() {
    let unsupported = Err(GpuError::Unsupported("extended samplers"));
    let host: Box<dyn HostGpu> = Box::new(MockHost::new());
    assert_eq!(
        host.create_root_signature_ex(&RootSignatureDescEx::new(&[]))
            .map(drop),
        unsupported
    );
    let statics = [StaticSamplerEx {
        shader_register: 3,
        register_space: 1,
        desc: SamplerDescEx::default().with_min_filter(Filter::Nearest),
    }];
    assert_eq!(
        host.create_root_signature_ex(
            &RootSignatureDescEx::new(&[]).with_static_samplers(&statics)
        )
        .map(drop),
        unsupported
    );

    // A descriptor write: the kind row first, then the capability's name, and
    // a refused batch stores nothing.
    let samplers = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 4))
        .unwrap();
    let views = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let extended = Descriptor::SamplerEx(SamplerDescEx::default());
    let plain = Descriptor::Sampler(SamplerDesc::default());
    assert_eq!(
        host.write_descriptors(samplers, 0, &[extended]),
        unsupported.map(drop)
    );
    assert_eq!(
        host.write_descriptors(samplers, 0, &[plain, extended]),
        unsupported.map(drop)
    );
    assert_eq!(
        host.write_descriptors(views, 0, &[extended]),
        Err(GpuError::InvalidArgument("descriptor kind mismatch"))
    );
    // The legacy sampler still writes.
    assert_eq!(host.write_descriptors(samplers, 0, &[plain]), Ok(()));
}
