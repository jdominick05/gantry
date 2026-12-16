//! RFC 0013 HR1: the heap root parameters, `set_descriptor_heaps` and
//! `Features::descriptor_heap_roots`, as far as the neutral API goes.
//!
//! Everything here is device-free. The shared `duplicate heap root` row is
//! asserted through [`RootParameter::check_heap_roots`], which a host that
//! accepts heap roots runs; `MockHost` opts in to nothing, so it refuses the
//! variants by name before that row. The Vulkan half is `resources --vkhost`.

use gantry_host_api::command::CommandListKind;
use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
use gantry_host_api::device::Features;
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    RootParameter, RootSignatureDesc, RootSignatureDescEx, TableRange,
};
use gantry_host_api::{GpuError, HostGpu};

const NAME: &str = "descriptor heap roots";

fn constants(dword_count: u32) -> RootParameter<'static> {
    RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count,
    }
}

#[test]
fn the_flag_is_false_in_both_presets_and_on_the_mock() {
    let mock = MockHost::new();
    for features in [Features::default(), Features::minimal(), *mock.features()] {
        assert!(!features.descriptor_heap_roots);
    }
    // A host built on a preset keeps the default.
    let built = Features {
        timeline_fences: true,
        ..Features::default()
    };
    assert!(!built.descriptor_heap_roots);
}

#[test]
fn only_the_two_heap_forms_are_heap_roots() {
    const RANGES: [TableRange; 1] = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
    assert!(RootParameter::ResourceHeap.is_heap_root());
    assert!(RootParameter::SamplerHeap.is_heap_root());
    for other in [
        constants(1),
        RootParameter::Cbv {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &RANGES,
        },
    ] {
        assert!(!other.is_heap_root());
    }
    // Plain data: copyable, comparable, and the two forms differ.
    assert_eq!(RootParameter::ResourceHeap, RootParameter::ResourceHeap);
    assert_ne!(RootParameter::ResourceHeap, RootParameter::SamplerHeap);
}

#[test]
fn the_shared_row_refuses_a_second_heap_root_of_either_kind() {
    let duplicate = Err(GpuError::InvalidArgument("duplicate heap root"));
    let heap = RootParameter::ResourceHeap;
    let sampler = RootParameter::SamplerHeap;

    // Accepted: no heap root, one of each kind, one alone, in either order,
    // and with other parameters between them.
    for accepted in [
        &[][..],
        &[constants(4)],
        &[heap],
        &[sampler],
        &[heap, sampler],
        &[sampler, heap],
        &[constants(2), heap, constants(2), sampler],
    ] {
        assert_eq!(RootParameter::check_heap_roots(accepted), Ok(()));
    }

    // Refused: a second of one kind, adjacent or not, whatever else is there.
    for refused in [
        &[heap, heap][..],
        &[sampler, sampler],
        &[heap, sampler, heap],
        &[sampler, heap, sampler],
        &[heap, constants(1), heap],
        &[constants(1), sampler, constants(1), sampler],
        &[heap, heap, sampler],
    ] {
        assert_eq!(RootParameter::check_heap_roots(refused), duplicate);
    }
}

#[test]
fn the_mock_refuses_a_heap_root_by_name_in_its_parameter_position() {
    let host = MockHost::new();
    let unsupported = Err(GpuError::Unsupported(NAME));

    for parameters in [
        &[RootParameter::ResourceHeap][..],
        &[RootParameter::SamplerHeap],
        &[RootParameter::ResourceHeap, RootParameter::SamplerHeap],
        // The shared duplicate row belongs to a host that accepts the form:
        // the mock's flag is false, so it never gets that far.
        &[RootParameter::ResourceHeap, RootParameter::ResourceHeap],
        &[constants(4), RootParameter::SamplerHeap],
    ] {
        assert_eq!(
            host.create_root_signature(&RootSignatureDesc::new(parameters)),
            unsupported,
            "{parameters:?}"
        );
    }

    // A parameter before the heap root keeps its own row: the refusal is in
    // parameter position, like every per-parameter row.
    assert_eq!(
        host.create_root_signature(&RootSignatureDesc::new(&[
            constants(0),
            RootParameter::ResourceHeap,
        ])),
        Err(GpuError::InvalidArgument("root constants size"))
    );
    assert_eq!(
        host.create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::ResourceHeap,
            constants(0),
        ])),
        unsupported
    );

    // Nothing was recorded: the same host still takes an ordinary signature.
    let signature = host
        .create_root_signature(&RootSignatureDesc::new(&[constants(4)]))
        .unwrap();
    host.destroy_root_signature(signature);
}

#[test]
fn a_heap_root_reaches_the_extended_signature_method_unchanged() {
    // `RootSignatureDescEx` takes the same parameter type; the mock keeps the
    // default `create_root_signature_ex`, whose refusal names its own
    // capability (RFC 0012), not this one.
    let host: Box<dyn HostGpu> = Box::new(MockHost::new());
    assert_eq!(
        host.create_root_signature_ex(&RootSignatureDescEx::new(&[RootParameter::ResourceHeap])),
        Err(GpuError::Unsupported("extended samplers"))
    );
}

/// Every list kind and slice shape, on whichever way the host is held.
fn every_shape_answers_unsupported<H: HostGpu + ?Sized>(host: &H) {
    let resource = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .unwrap();
    let sampler = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 4))
        .unwrap();
    let mut lists = Vec::new();
    for kind in [
        CommandListKind::Graphics,
        CommandListKind::Compute,
        CommandListKind::Copy,
    ] {
        let list = host.create_command_list(kind).unwrap();
        host.begin_command_list(list).unwrap();
        lists.push(list);
    }
    for &list in &lists {
        for heaps in [
            &[][..],
            &[resource],
            &[sampler],
            &[resource, sampler],
            // The default body looks at nothing: two of one class is a
            // host's row, not the default's.
            &[resource, resource],
        ] {
            assert_eq!(
                host.set_descriptor_heaps(list, heaps),
                Err(GpuError::Unsupported(NAME)),
                "{heaps:?}"
            );
        }
    }
    // The refusals recorded nothing: every list still ends.
    for list in lists {
        host.end_command_list(list).unwrap();
        host.destroy_command_list(list);
    }
    host.destroy_descriptor_heap(sampler);
    host.destroy_descriptor_heap(resource);
}

#[test]
fn set_descriptor_heaps_answers_unsupported_boxed_and_static() {
    let boxed: Box<dyn HostGpu> = Box::new(MockHost::new());
    every_shape_answers_unsupported(&*boxed);
    every_shape_answers_unsupported(&MockHost::new());
}
