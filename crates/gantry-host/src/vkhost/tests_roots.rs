//! Device-free tests for #159: RFC 0008 root signatures and their refusals,
//! the root shadow and its binding checks, the signature and pipeline
//! registries, the SPIR-V scan, and the pipeline-description checks. The
//! device proof is `resources --vkhost`.

use std::ops::Range;
use std::sync::Arc;

use ash::vk;
use gantry_host_api::command::{DescriptorTable, RootConstants, RootDescriptor};
use gantry_host_api::descriptor::{
    AddressMode, BorderColor, CompareOp, DescriptorKind, DescriptorRange, Filter, SamplerDesc,
    SamplerDescEx,
};
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, BlendState, ComputePipelineDesc, ConservativeRaster, DepthState,
    FillMode, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, RootSignatureDescEx, ShaderCode, ShaderDesc, ShaderStage,
    StaticSampler, StencilFaceState, StencilOp, StencilState, TableRange, VertexElement,
    VertexFormat,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{
    ComputePipelineId, DescriptorHeapId, GpuError, GpuResult, GraphicsPipelineId, RootSignatureId,
};

use super::pipelines::{
    color_blend_attachment, conservative_info, depth_stencil_info, graphics_dynamic_states,
    sampler_info,
};
use super::roots::{
    check_sampler, heap_pair, root_layout, root_layout_ex, BoundPipeline, Field, HeapClass,
    HeapPair, HeapRef, Member, RetiredRoot, RootLayout, RootState, Roots, SamplerSlots,
};
use super::shaders::{
    check_compute, check_compute_subgroup_size, check_graphics, check_graphics_subgroup_size,
    check_graphics_subgroup_size_arg, graphics_state, spirv, vertex_format, GraphicsCaps, Module,
    SubgroupCaps, VulkanBlend, COMPUTE_MODEL, FRAGMENT_MODEL, VERTEX_MODEL,
};
use crate::context::{SubgroupOps, SubgroupSizeMode, SubgroupSizeOps, SubgroupSizePlan};

/// Vulkan's guaranteed `maxPushConstantsSize`, in dwords.
const SMALL: u32 = 32;
/// A 256-byte device.
const LARGE: u32 = 64;

fn invalid<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::InvalidArgument(what))
}

fn unsupported<T>(what: &'static str) -> GpuResult<T> {
    Err(GpuError::Unsupported(what))
}

fn constants(register: u32, dword_count: u32) -> RootParameter<'static> {
    RootParameter::Constants {
        shader_register: register,
        register_space: 0,
        dword_count,
    }
}

fn cbv(register: u32) -> RootParameter<'static> {
    RootParameter::Cbv {
        shader_register: register,
        register_space: 0,
    }
}

fn srv(register: u32) -> RootParameter<'static> {
    RootParameter::Srv {
        shader_register: register,
        register_space: 0,
    }
}

fn uav(register: u32) -> RootParameter<'static> {
    RootParameter::Uav {
        shader_register: register,
        register_space: 0,
    }
}

fn table(register: u32, ranges: &[TableRange]) -> RootParameter<'_> {
    RootParameter::Table {
        shader_register: register,
        register_space: 0,
        ranges,
    }
}

fn sampler(register: u32) -> StaticSampler {
    StaticSampler {
        shader_register: register,
        register_space: 0,
        desc: SamplerDesc::linear_wrap(),
    }
}

const SRV: DescriptorKind = DescriptorKind::ShaderResourceView;
const UAV: DescriptorKind = DescriptorKind::UnorderedAccessView;
const SAMPLER: DescriptorKind = DescriptorKind::Sampler;

fn layout_of(parameters: &[RootParameter<'_>], samplers: &[StaticSampler]) -> RootLayout {
    let desc = RootSignatureDesc::new(parameters).with_static_samplers(samplers);
    root_layout(&desc, LARGE).unwrap()
}

fn refusal(parameters: &[RootParameter<'_>], samplers: &[StaticSampler], push: u32) -> GpuError {
    let desc = RootSignatureDesc::new(parameters).with_static_samplers(samplers);
    root_layout(&desc, push).unwrap_err()
}

// ── the field list ──────────────────────────────────────────────────────────

#[test]
fn the_rfc_worked_example_lays_out_as_section_2_2_says() {
    // The RFC names no registers; the table at 1 is t1-t4 and u1, clear of
    // the root UAV's u0.
    let ranges = [TableRange::new(SRV, 4), TableRange::new(UAV, 1)];
    let layout = layout_of(&[constants(0, 3), uav(0), table(1, &ranges)], &[sampler(0)]);
    assert_eq!(
        layout.fields,
        vec![
            Field::Constants { at: 0, count: 3 },
            // Dword 3 is padding.
            Field::Descriptor { at: 4 },
            Field::Table {
                at: 8,
                ranges: ranges.to_vec()
            },
        ]
    );
    assert_eq!(layout.sampler_table, Some(12));
    assert_eq!(layout.dwords, 14);
    assert_eq!(
        layout.members(),
        vec![
            (0, Member::U32),
            (4, Member::U32),
            (8, Member::U32),
            (16, Member::UVec4),
            (32, Member::UVec2),
            (40, Member::UVec2),
            (48, Member::UVec2),
        ]
    );
}

#[test]
fn the_demo_signature_pads_its_v_sharp_to_dword_4() {
    // RFC 0008 section 8: constants at 0-1, padding at 2-3, the V# at 4-7.
    let layout = layout_of(&[constants(0, 2), uav(0)], &[]);
    assert_eq!(
        layout.members(),
        vec![(0, Member::U32), (4, Member::U32), (16, Member::UVec4)]
    );
    assert_eq!(layout.dwords, 8);
    assert_eq!(layout.push_dwords(), 8);
}

#[test]
fn every_v_sharp_starts_on_a_multiple_of_4_and_every_address_on_an_even_dword() {
    let one_srv = [TableRange::new(SRV, 1)];
    let layout = layout_of(
        &[
            constants(0, 1),
            cbv(1),
            constants(2, 1),
            srv(0),
            constants(3, 1),
            table(1, &one_srv),
        ],
        &[],
    );
    assert_eq!(
        layout.fields,
        vec![
            Field::Constants { at: 0, count: 1 },
            Field::Descriptor { at: 4 },
            Field::Constants { at: 8, count: 1 },
            Field::Descriptor { at: 12 },
            Field::Constants { at: 16, count: 1 },
            Field::Table {
                at: 18,
                ranges: one_srv.to_vec()
            },
        ]
    );
    assert_eq!(layout.dwords, 20);
    // The S# table address follows an odd end on the next even dword.
    let layout = layout_of(&[constants(0, 3)], &[sampler(0)]);
    assert_eq!(layout.sampler_table, Some(4));
    assert_eq!(layout.dwords, 6);
}

#[test]
fn an_empty_signature_pushes_one_dword_and_declares_one_u32() {
    let layout = layout_of(&[], &[]);
    assert_eq!(layout.dwords, 0);
    assert_eq!(layout.push_dwords(), 1);
    assert_eq!(layout.members(), vec![(0, Member::U32)]);
}

// ── the shared rows, in order ───────────────────────────────────────────────

#[test]
fn each_parameter_row_is_refused_by_name() {
    assert_eq!(
        refusal(&[constants(0, 0)], &[], LARGE),
        GpuError::InvalidArgument("root constants size")
    );
    assert_eq!(
        refusal(&[constants(0, 65)], &[], LARGE),
        GpuError::InvalidArgument("root constants size")
    );
    assert_eq!(
        refusal(&[table(0, &[])], &[], LARGE),
        GpuError::InvalidArgument("empty descriptor table")
    );
    assert_eq!(
        refusal(
            &[table(
                0,
                &[TableRange::new(SRV, 1), TableRange::new(SRV, 0)]
            )],
            &[],
            LARGE
        ),
        GpuError::InvalidArgument("empty descriptor table")
    );
    assert_eq!(
        refusal(
            &[table(
                0,
                &[TableRange::new(SRV, 4), TableRange::new(SAMPLER, 1)]
            )],
            &[],
            LARGE
        ),
        GpuError::Unsupported("descriptor table mixes samplers and views")
    );
    // Registers u32::MAX - 1 and u32::MAX fit; one more does not.
    let two = [TableRange::new(SRV, 2)];
    assert!(root_layout(&RootSignatureDesc::new(&[table(u32::MAX - 1, &two)]), LARGE).is_ok());
    assert_eq!(
        refusal(&[table(u32::MAX, &two)], &[], LARGE),
        GpuError::InvalidArgument("root register range")
    );
    // A second range of one class runs on past the first.
    let runs_on = [TableRange::new(SRV, 1), TableRange::new(SRV, 1)];
    assert_eq!(
        refusal(&[table(u32::MAX, &runs_on)], &[], LARGE),
        GpuError::InvalidArgument("root register range")
    );
}

#[test]
fn a_heap_root_is_a_uvec4_field_with_no_d3d12_cost() {
    // RFC 0013 sections 6.2, 9.1 and 14: a heap root is a V#-shaped `uvec4` at
    // a multiple of 4, costs 0 D3D12 dwords, and has no register.
    let resource = Field::Heap {
        at: 0,
        class: HeapClass::Resource,
    };
    let layout = layout_of(&[RootParameter::ResourceHeap], &[]);
    assert_eq!(layout.fields, vec![resource]);
    assert_eq!(layout.dwords, 4);
    assert_eq!(layout.members(), vec![(0, Member::UVec4)]);
    // Rounded up to a multiple of 4, in parameter order, like a root
    // descriptor; the sampler heap root is its own class.
    let layout = layout_of(
        &[constants(0, 1), RootParameter::SamplerHeap, uav(0)],
        &[sampler(0)],
    );
    assert_eq!(
        layout.fields,
        vec![
            Field::Constants { at: 0, count: 1 },
            Field::Heap {
                at: 4,
                class: HeapClass::Sampler
            },
            Field::Descriptor { at: 8 },
        ]
    );
    assert_eq!(layout.sampler_table, Some(12));
    // A heap root and a root descriptor in its place have the same members,
    // which is what the block comparison sees.
    let heap = layout_of(&[constants(0, 2), RootParameter::ResourceHeap], &[]);
    let descriptor = layout_of(&[constants(0, 2), uav(0)], &[]);
    assert_eq!(heap.members(), descriptor.members());
    // No register, no D3D12 dwords: 64 root constants and both heap roots
    // stay inside D3D12's 64 dwords (the block budget is the device's).
    assert_eq!(
        refusal(
            &[
                constants(0, 64),
                RootParameter::ResourceHeap,
                RootParameter::SamplerHeap
            ],
            &[],
            LARGE
        ),
        GpuError::Unsupported("root signature exceeds push constants")
    );
    let big = 80;
    let parameters = [
        constants(0, 64),
        RootParameter::ResourceHeap,
        RootParameter::SamplerHeap,
    ];
    let desc = RootSignatureDesc::new(&parameters);
    assert_eq!(root_layout(&desc, big).unwrap().dwords, 72);
    // And the same through the extended description.
    let parameters = [RootParameter::SamplerHeap, RootParameter::ResourceHeap];
    let ex = RootSignatureDescEx::new(&parameters);
    assert_eq!(root_layout_ex(&ex, LARGE).unwrap().dwords, 8);
}

#[test]
fn the_heap_root_boundary_shapes_of_rfc_0013_section_14() {
    let heap = RootParameter::ResourceHeap;
    let samplers = RootParameter::SamplerHeap;
    // `[Constants { 24 }, ResourceHeap, SamplerHeap]` is exactly 32 dwords.
    let layout = root_layout(
        &RootSignatureDesc::new(&[constants(0, 24), heap, samplers]),
        SMALL,
    )
    .unwrap();
    assert_eq!(layout.dwords, 32);
    // `[Constants { 25 }, ResourceHeap]` rounds the field to dword 28 and ends
    // at 32: accepted; adding `SamplerHeap` ends at 36.
    let layout = root_layout(&RootSignatureDesc::new(&[constants(0, 25), heap]), SMALL).unwrap();
    assert_eq!(layout.dwords, 32);
    assert_eq!(
        refusal(&[constants(0, 25), heap, samplers], &[], SMALL),
        GpuError::Unsupported("root signature exceeds push constants")
    );
    // A static sampler adds its 2-dword S# table address last, which moves
    // each total up by 2.
    assert_eq!(
        refusal(&[constants(0, 24), heap, samplers], &[sampler(0)], SMALL),
        GpuError::Unsupported("root signature exceeds push constants")
    );
}

#[test]
fn a_second_heap_root_of_one_kind_is_refused_before_the_budget_rows() {
    let duplicate = GpuError::InvalidArgument("duplicate heap root");
    for parameters in [
        &[RootParameter::ResourceHeap, RootParameter::ResourceHeap][..],
        &[
            RootParameter::SamplerHeap,
            uav(0),
            RootParameter::SamplerHeap,
        ],
        // Even where the block could not hold them: the shared row first.
        &[
            constants(0, 64),
            RootParameter::ResourceHeap,
            RootParameter::ResourceHeap,
        ],
    ] {
        assert_eq!(refusal(parameters, &[], SMALL), duplicate, "{parameters:?}");
        let ex = RootSignatureDescEx::new(parameters);
        assert_eq!(root_layout_ex(&ex, SMALL).unwrap_err(), duplicate);
    }
    // A parameter's own rows still come first, and the register rows after.
    assert_eq!(
        refusal(
            &[
                constants(0, 0),
                RootParameter::ResourceHeap,
                RootParameter::ResourceHeap
            ],
            &[],
            LARGE
        ),
        GpuError::InvalidArgument("root constants size")
    );
    assert_eq!(
        refusal(&[uav(0), RootParameter::SamplerHeap, uav(0)], &[], LARGE),
        GpuError::InvalidArgument("root register overlap")
    );
}

/// A heap `set_descriptor_heaps` names, as `heap_pair` is asked about it.
fn heap(
    index: u32,
    kind: DescriptorKind,
    address: u64,
    bytes: u64,
) -> (
    DescriptorHeapId,
    GpuResult<(DescriptorKind, bool, u64, u64)>,
) {
    (
        DescriptorHeapId::new(index, 0),
        Ok((kind, true, address, bytes)),
    )
}

fn pair_of(
    heaps: &[(
        DescriptorHeapId,
        GpuResult<(DescriptorKind, bool, u64, u64)>,
    )],
) -> GpuResult<HeapPair> {
    let ids: Vec<DescriptorHeapId> = heaps.iter().map(|(id, _)| *id).collect();
    heap_pair(&ids, |id| {
        heaps
            .iter()
            .find(|(found, _)| *found == id)
            .map_or(Err(GpuError::InvalidHandle), |(_, answer)| *answer)
    })
}

#[test]
fn set_descriptor_heaps_rows_run_in_order() {
    let view = heap(0, SRV, 0x1000, 320);
    let other = heap(1, DescriptorKind::ConstantBufferView, 0x9000, 64);
    let sampler = heap(2, SAMPLER, 0x2000, 32);
    // An empty slice is the empty pair (both unset).
    assert_eq!(pair_of(&[]), Ok(HeapPair::default()));
    // One of each class; any non-sampler kind is the resource heap.
    let both = pair_of(&[view, sampler]).unwrap();
    assert_eq!(both.resource.unwrap().address, 0x1000);
    assert_eq!(both.resource.unwrap().size, 320);
    assert_eq!(both.sampler.unwrap().id, DescriptorHeapId::new(2, 0));
    assert_eq!(
        pair_of(&[sampler, other]).unwrap().resource.unwrap().size,
        64
    );
    // Two of one class, in either order and whatever the kinds.
    let one_kind = GpuError::InvalidArgument("descriptor heaps of one kind");
    assert_eq!(pair_of(&[view, other]), Err(one_kind));
    assert_eq!(pair_of(&[view, sampler, other]), Err(one_kind));
    let second_sampler = heap(3, SAMPLER, 0x3000, 16);
    assert_eq!(pair_of(&[sampler, second_sampler]), Err(one_kind));
    // A heap that is not alive is `InvalidHandle`; one that is not shader
    // visible is named; both come before the class row.
    let dead = (DescriptorHeapId::new(9, 0), Err(GpuError::InvalidHandle));
    assert_eq!(pair_of(&[view, other, dead]), Err(GpuError::InvalidHandle));
    let staging = (DescriptorHeapId::new(4, 0), Ok((SRV, false, 0, 320)));
    assert_eq!(
        pair_of(&[view, other, staging]),
        invalid("descriptor heap is not shader visible")
    );
}

#[test]
fn a_heap_must_fit_a_v_sharp_address_and_size() {
    // RFC 0013 section 8.5: the heap's end must stay within one canonical
    // 48-bit half.
    let low_limit = 1u64 << 47;
    let high_base = 0xFFFF_8000_0000_0000;
    let limit = 1u64 << 48;
    let name = GpuError::Unsupported("buffer address above 48 bits");
    assert!(pair_of(&[heap(0, SRV, low_limit - 320, 320)]).is_ok());
    assert_eq!(pair_of(&[heap(0, SRV, low_limit - 319, 320)]), Err(name));
    assert_eq!(pair_of(&[heap(0, SRV, low_limit, 16)]), Err(name));
    assert!(pair_of(&[heap(0, SRV, high_base, 320)]).is_ok());
    assert!(pair_of(&[heap(0, SRV, u64::MAX - 319, 320)]).is_ok());
    assert_eq!(pair_of(&[heap(0, SRV, u64::MAX - 318, 320)]), Err(name));
    assert_eq!(pair_of(&[heap(0, SRV, limit - 320, 320)]), Err(name));
    assert_eq!(pair_of(&[heap(0, SRV, limit, 16)]), Err(name));
    assert_eq!(pair_of(&[heap(0, SRV, u64::MAX, 32)]), Err(name));
    // The size is at most `u32::MAX` bytes.
    assert_eq!(
        pair_of(&[heap(0, SRV, 0x1000, u64::from(u32::MAX) + 1)]),
        Err(name)
    );
    assert!(pair_of(&[heap(0, SRV, 0x1000, u64::from(u32::MAX))]).is_ok());
    // (#326) The largest heap the host creates, 2^22 slots of 32 bytes, and
    // a console-class one, 1,245,184 slots, travel as the heap root's size
    // word whole.
    for slots in [1_245_184u64, 1 << 22] {
        let bytes = slots * 32;
        let pair = pair_of(&[heap(0, SRV, 0x1000, bytes)]).unwrap();
        assert_eq!(u64::from(pair.resource.unwrap().size), bytes);
    }
    // The 48-bit row is the last: a not-visible heap or a duplicate comes first.
    let too_high = heap(0, SRV, limit, 16);
    let same_kind = heap(1, DescriptorKind::UnorderedAccessView, 0x1000, 32);
    assert_eq!(
        pair_of(&[too_high, same_kind]),
        invalid("descriptor heaps of one kind")
    );
}

fn heap_ref(index: u32, address: u64, size: u32) -> HeapRef {
    HeapRef {
        id: DescriptorHeapId::new(index, 0),
        address,
        size,
    }
}

#[test]
fn heap_fields_follow_the_heaps_set_on_every_bind_and_every_change() {
    // `[Constants { 2 }, ResourceHeap, SamplerHeap]`: constants at 0-1, the
    // resource field at 4-7, the sampler field at 8-11.
    let layout = layout_of(
        &[
            constants(0, 2),
            RootParameter::ResourceHeap,
            RootParameter::SamplerHeap,
        ],
        &[],
    );
    let a = HeapPair {
        resource: Some(heap_ref(0, 0x0000_0001_2345_6780, 320)),
        sampler: Some(heap_ref(1, 0x0000_0002_0000_4000, 64)),
    };
    let b = HeapPair {
        resource: Some(heap_ref(2, 0x0000_0003_0000_8000, 128)),
        sampler: None,
    };
    let mut root = RootState::default();
    // Heaps set before any pipeline: nothing to push, and the bind writes them.
    assert_eq!(root.set_heaps(a), None);
    assert_eq!(root.shadow, Vec::<u32>::new());
    let written = root.bind(compute(0), signature(0), Arc::new(layout.clone()), 0);
    assert_eq!(written, 0..12);
    assert_eq!(
        root.shadow,
        vec![
            0,
            0,
            0,
            0,
            0x2345_6780,
            0x1,
            320,
            0,
            0x0000_4000,
            0x2,
            64,
            0
        ]
    );
    assert!(!root.bound.as_ref().unwrap().unset_heap());
    root.constants(RootConstants::new(0, &[7, 8]), 64).unwrap();
    // A heap change rewrites both fields and pushes the span they cover.
    assert_eq!(root.set_heaps(b), Some(4..12));
    assert_eq!(
        root.shadow,
        vec![7, 8, 0, 0, 0x0000_8000, 0x3, 128, 0, 0, 0, 0, 0]
    );
    // The sampler class has no heap now: a draw is refused, not the bind.
    assert!(root.bound.as_ref().unwrap().unset_heap());
    // A bind of the same signature keeps the constants and rewrites the heap
    // fields from the pair set at that moment.
    root.set_heaps(a);
    root.bind(compute(1), signature(0), Arc::new(layout.clone()), 0);
    assert_eq!(&root.shadow[..2], &[7, 8]);
    assert_eq!(&root.shadow[4..8], &[0x2345_6780, 0x1, 320, 0]);
    // Another signature zeroes the shadow and still writes the heap fields.
    let other = layout_of(&[RootParameter::SamplerHeap], &[]);
    root.bind(compute(2), signature(1), Arc::new(other), 0);
    assert_eq!(root.shadow, vec![0x0000_4000, 0x2, 64, 0]);
    // Unsetting both zeroes the field, and an empty set pushes nothing for a
    // signature with no heap root.
    assert_eq!(root.set_heaps(HeapPair::default()), Some(0..4));
    assert_eq!(root.shadow, vec![0; 4]);
    assert!(root.bound.as_ref().unwrap().unset_heap());
    let plain = layout_of(&[constants(0, 1)], &[]);
    root.bind(compute(3), signature(2), Arc::new(plain), 0);
    assert_eq!(root.set_heaps(a), None);
    assert!(!root.bound.as_ref().unwrap().unset_heap());
}

#[test]
fn a_table_past_the_64th_parameter_still_counts_as_written() {
    // Heap roots cost no D3D12 dword, so one heap root, 62 one-dword constant
    // parameters and two tables (parameters 63 and 64) is a signature D3D12
    // could create (64 dwords); the table's bit is its ordinal among the tables, not its
    // parameter index.
    let ranges = [TableRange::new(SRV, 2)];
    let mut parameters = vec![RootParameter::ResourceHeap];
    parameters.extend((0..62).map(|register| constants(register, 1)));
    parameters.push(table(0, &ranges));
    parameters.push(table(8, &ranges));
    let desc = RootSignatureDesc::new(&parameters);
    let layout = root_layout(&desc, 256).unwrap();
    assert_eq!(parameters.len(), 65);
    let mut root = RootState::default();
    root.bind(compute(0), signature(0), Arc::new(layout), 0);
    root.set_heaps(HeapPair {
        resource: Some(heap_ref(0, 0x1000, 320)),
        sampler: None,
    });
    let heap = DescriptorHeapId::new(0, 0);
    let range = [DescriptorRange::new(heap, 0, 2)];
    let one = |parameter| DescriptorTable::new(parameter, &range);
    let kind = |_| Ok(SRV);
    let address = |_: &DescriptorRange| Ok(0x2000);
    assert!(root.bound.as_ref().unwrap().unbound_table());
    root.table(one(63), kind, address).unwrap();
    // The first of the two is written; the second (parameter 64) still is not.
    assert!(root.bound.as_ref().unwrap().unbound_table());
    root.table(one(64), kind, address).unwrap();
    assert!(!root.bound.as_ref().unwrap().unbound_table());
}

#[test]
fn no_root_binding_writes_a_heap_field() {
    let layout = layout_of(&[RootParameter::ResourceHeap, uav(0)], &[]);
    let mut root = bound(&layout, signature(0), 0);
    let kind = "root parameter kind mismatch";
    assert_eq!(
        root.constants(RootConstants::new(0, &[1]), 64),
        invalid(kind)
    );
    assert_eq!(root.descriptor(root_descriptor(0, 256, 16)), invalid(kind));
    let heap = DescriptorHeapId::new(0, 0);
    let ranges = [DescriptorRange::new(heap, 0, 1)];
    assert_eq!(
        root.table(
            DescriptorTable::new(0, &ranges),
            |_| Ok(SRV),
            |_| Ok(0x1000)
        ),
        invalid(kind)
    );
    assert_eq!(root.shadow, vec![0; 8]);
}

#[test]
fn a_border_sampler_is_accepted_after_the_parameters() {
    for border_color in [
        BorderColor::TransparentBlack,
        BorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite,
    ] {
        let border = StaticSampler {
            desc: SamplerDesc {
                address_v: AddressMode::Border,
                border_color,
                ..SamplerDesc::linear_wrap()
            },
            ..sampler(0)
        };
        let layout = layout_of(&[constants(0, 1)], &[border]);
        assert_eq!(layout.sampler_table, Some(2));
        // A parameter row still comes first.
        assert_eq!(
            refusal(&[constants(0, 0)], &[border], LARGE),
            GpuError::InvalidArgument("root constants size")
        );
    }
}

#[test]
fn registers_overlap_within_one_class_and_space_only() {
    let overlap = GpuError::InvalidArgument("root register overlap");
    // Constants and a CBV both at b0.
    assert_eq!(refusal(&[constants(0, 4), cbv(0)], &[], LARGE), overlap);
    // A table's t0-t3 covers a root SRV at t2.
    let four = [TableRange::new(SRV, 4)];
    assert_eq!(refusal(&[table(0, &four), srv(2)], &[], LARGE), overlap);
    // `[Srv x 4, Srv x 1]` is t0-t3 and t4.
    let five = [TableRange::new(SRV, 4), TableRange::new(SRV, 1)];
    assert_eq!(refusal(&[table(0, &five), srv(4)], &[], LARGE), overlap);
    assert!(root_layout(&RootSignatureDesc::new(&[table(0, &five), srv(5)]), LARGE).is_ok());
    // Two static samplers at one register, and a sampler table's s0.
    assert_eq!(refusal(&[], &[sampler(1), sampler(1)], LARGE), overlap);
    let samplers = [TableRange::new(SAMPLER, 1)];
    assert_eq!(
        refusal(&[table(0, &samplers)], &[sampler(0)], LARGE),
        overlap
    );
    // Different classes and different spaces share register numbers freely.
    let spaced = RootParameter::Cbv {
        shader_register: 0,
        register_space: 1,
    };
    assert!(root_layout(
        &RootSignatureDesc::new(&[constants(0, 1), spaced, srv(0), uav(0)]),
        LARGE
    )
    .is_ok());
}

#[test]
fn the_moved_boot_shape_passes_the_register_rows() {
    let mixed = [TableRange::new(SRV, 4), TableRange::new(SAMPLER, 1)];
    let s1 = [StaticSampler {
        desc: SamplerDesc {
            address_u: AddressMode::Clamp,
            ..SamplerDesc::linear_wrap()
        },
        ..sampler(1)
    }];
    // The boot signature as written: b0, b1, t0-t3 + s0 in one table, s1. Its
    // registers are legal, but one table cannot hold views and samplers.
    assert_eq!(
        refusal(&[constants(0, 4), cbv(1), table(0, &mixed)], &s1, LARGE),
        GpuError::Unsupported("descriptor table mixes samplers and views")
    );
    // The same registers with the sampler range in its own table: accepted.
    let views = [TableRange::new(SRV, 4)];
    let samplers = [TableRange::new(SAMPLER, 1)];
    let boot = [
        constants(0, 4),
        cbv(1),
        table(0, &views),
        table(0, &samplers),
    ];
    let layout = layout_of(&boot, &s1);
    assert_eq!(
        layout.fields,
        vec![
            Field::Constants { at: 0, count: 4 },
            Field::Descriptor { at: 4 },
            Field::Table {
                at: 8,
                ranges: views.to_vec()
            },
            Field::Table {
                at: 10,
                ranges: samplers.to_vec()
            },
        ]
    );
    assert_eq!(layout.sampler_table, Some(12));
    assert_eq!(layout.dwords, 14);
    // The layout before the move overlaps twice.
    let unmoved = [
        constants(0, 4),
        cbv(0),
        table(0, &views),
        table(0, &samplers),
    ];
    assert_eq!(
        refusal(&unmoved, &[sampler(0)], LARGE),
        GpuError::InvalidArgument("root register overlap")
    );
    assert_eq!(
        refusal(&boot, &[sampler(0)], LARGE),
        GpuError::InvalidArgument("root register overlap")
    );
}

#[test]
fn both_budgets_hold_at_the_limit_and_refuse_one_past_it() {
    // D3D12: 32 + 2 * 16 = 64 dwords fits, 32 + 2 * 17 = 66 does not.
    let mut parameters = vec![constants(0, 32)];
    parameters.extend((1..=16).map(cbv));
    assert!(root_layout(&RootSignatureDesc::new(&parameters), 1024).is_ok());
    parameters.push(cbv(17));
    assert_eq!(
        refusal(&parameters, &[], 1024),
        GpuError::Unsupported("root signature exceeds 64 dwords")
    );
    // Sixteen SRV ranges are 32 dwords: they fit a 128-byte device, and the
    // S# table address takes the block to 34. The D3D12 cost stays 1.
    let ranges: Vec<_> = (0..16).map(|_| TableRange::new(SRV, 1)).collect();
    let sixteen = [table(0, &ranges)];
    let layout = root_layout(&RootSignatureDesc::new(&sixteen), SMALL).unwrap();
    assert_eq!(layout.dwords, 32);
    assert_eq!(
        refusal(&sixteen, &[sampler(0)], SMALL),
        GpuError::Unsupported("root signature exceeds push constants")
    );
    assert!(root_layout(
        &RootSignatureDesc::new(&sixteen).with_static_samplers(&[sampler(0)]),
        34
    )
    .is_ok());
    // One constants block passes D3D12 at 40 and not a 32-dword block.
    assert_eq!(
        refusal(&[constants(0, 40)], &[], SMALL),
        GpuError::Unsupported("root signature exceeds push constants")
    );
    assert!(root_layout(&RootSignatureDesc::new(&[constants(0, 40)]), LARGE).is_ok());
}

#[test]
fn the_signature_wide_rows_run_in_order() {
    // Overlap before the D3D12 cost.
    let mut parameters = vec![constants(0, 64), cbv(0)];
    assert_eq!(
        refusal(&parameters, &[], 1024),
        GpuError::InvalidArgument("root register overlap")
    );
    // The D3D12 cost before VkHost's block.
    parameters[1] = cbv(1);
    assert_eq!(
        refusal(&parameters, &[], SMALL),
        GpuError::Unsupported("root signature exceeds 64 dwords")
    );
    // A border sampler is accepted and participates in register overlap.
    let border = StaticSampler {
        desc: SamplerDesc {
            address_w: AddressMode::Border,
            border_color: BorderColor::OpaqueWhite,
            ..SamplerDesc::linear_wrap()
        },
        ..sampler(0)
    };
    assert_eq!(
        refusal(&[], &[sampler(0), border], LARGE),
        GpuError::InvalidArgument("root register overlap")
    );
}

// ── static samplers ─────────────────────────────────────────────────────────

#[test]
fn a_static_sampler_must_be_the_rfc_0005_subset() {
    let base = SamplerDesc::linear_wrap();
    assert_eq!(
        check_sampler(&base, 16.0, 16.0, false, false, false),
        Ok(())
    );
    assert_eq!(check_sampler(&base, 16.0, 1.0, false, false, false), Ok(()));
    for anisotropy in [2, 4, 16] {
        let desc = SamplerDesc {
            max_anisotropy: anisotropy,
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            Ok(())
        );
    }
    for (anisotropy, limit) in [
        (0, 16.0),
        (0, 1.0),
        (17, 16.0),
        (2, 1.0),
        (2, f32::NAN),
        (2, f32::INFINITY),
    ] {
        let desc = SamplerDesc {
            max_anisotropy: anisotropy,
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, limit, false, false, false),
            unsupported("sampler anisotropy")
        );
    }
    for (filter, mip_filter) in [
        (Filter::Linear, Filter::Nearest),
        (Filter::Nearest, Filter::Linear),
    ] {
        let desc = SamplerDesc {
            filter,
            mip_filter,
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            Ok(())
        );
    }
    for op in [
        CompareOp::Never,
        CompareOp::Less,
        CompareOp::Equal,
        CompareOp::LessEqual,
        CompareOp::Greater,
        CompareOp::NotEqual,
        CompareOp::GreaterEqual,
        CompareOp::Always,
    ] {
        let desc = SamplerDesc {
            compare: Some(op),
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            Ok(())
        );
    }
    for border_color in [
        BorderColor::TransparentBlack,
        BorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite,
    ] {
        let desc = SamplerDesc {
            address_u: AddressMode::Border,
            border_color,
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            Ok(())
        );
    }
    let desc = SamplerDesc {
        address_w: AddressMode::MirrorOnce,
        ..base
    };
    assert_eq!(
        check_sampler(&desc, 16.0, 16.0, false, false, false),
        unsupported("sampler mirror once")
    );
    // (#274) With `samplerMirrorClampToEdge` the mode is accepted on every
    // axis, and no other row changes.
    for axis in 0..3 {
        let mut desc = base;
        match axis {
            0 => desc.address_u = AddressMode::MirrorOnce,
            1 => desc.address_v = AddressMode::MirrorOnce,
            _ => desc.address_w = AddressMode::MirrorOnce,
        }
        assert_eq!(check_sampler(&desc, 16.0, 16.0, true, false, false), Ok(()));
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            unsupported("sampler mirror once")
        );
        assert_eq!(
            check_sampler(
                &SamplerDesc {
                    max_anisotropy: 0,
                    ..desc
                },
                16.0,
                16.0,
                true,
                false,
                false
            ),
            unsupported("sampler anisotropy")
        );
        assert_eq!(
            check_sampler(
                &SamplerDesc {
                    mip_lod_bias: 32.0,
                    ..desc
                },
                16.0,
                16.0,
                true,
                false,
                false
            ),
            unsupported("sampler lod bias")
        );
    }
    for bias in [16.5, -16.5, f32::NAN] {
        let desc = SamplerDesc {
            mip_lod_bias: bias,
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            unsupported("sampler lod bias")
        );
    }
    let desc = SamplerDesc {
        mip_lod_bias: -16.0,
        ..base
    };
    assert_eq!(
        check_sampler(&desc, 16.0, 16.0, false, false, false),
        Ok(())
    );
    for (min_lod, max_lod) in [(2.0, 1.0), (f32::NAN, 1.0), (0.0, f32::NAN)] {
        let desc = SamplerDesc {
            min_lod,
            max_lod,
            ..base
        };
        assert_eq!(
            check_sampler(&desc, 16.0, 16.0, false, false, false),
            unsupported("sampler lod range")
        );
    }
}

/// The `VkSamplerCreateInfo` of a legacy description, through its extended
/// form (RFC 0012: one mapping serves both).
fn legacy_info(desc: &SamplerDesc) -> vk::SamplerCreateInfo<'static> {
    sampler_info(&SamplerDescEx::from_legacy(desc)).unwrap()
}

#[test]
fn a_sampler_maps_its_filters_axes_compare_and_border() {
    let desc = SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Mirror,
        address_w: AddressMode::Wrap,
        mip_lod_bias: 0.5,
        min_lod: 1.0,
        max_lod: 4.0,
        ..SamplerDesc::linear_wrap()
    };
    let info = legacy_info(&desc);
    assert_eq!(
        (info.mag_filter, info.min_filter, info.mipmap_mode),
        (
            vk::Filter::NEAREST,
            vk::Filter::NEAREST,
            vk::SamplerMipmapMode::NEAREST
        )
    );
    assert_eq!(
        (
            info.address_mode_u,
            info.address_mode_v,
            info.address_mode_w
        ),
        (
            vk::SamplerAddressMode::CLAMP_TO_EDGE,
            vk::SamplerAddressMode::MIRRORED_REPEAT,
            vk::SamplerAddressMode::REPEAT
        )
    );
    // (#274) Mirror-once is `MIRROR_CLAMP_TO_EDGE` on each axis alone.
    for axis in 0..3 {
        let mut desc = SamplerDesc::linear_wrap();
        match axis {
            0 => desc.address_u = AddressMode::MirrorOnce,
            1 => desc.address_v = AddressMode::MirrorOnce,
            _ => desc.address_w = AddressMode::MirrorOnce,
        }
        let info = legacy_info(&desc);
        let modes = [
            info.address_mode_u,
            info.address_mode_v,
            info.address_mode_w,
        ];
        for (index, mode) in modes.into_iter().enumerate() {
            let expected = if index == axis {
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
            } else {
                vk::SamplerAddressMode::REPEAT
            };
            assert_eq!(mode, expected, "axis {axis}, mode of axis {index}");
        }
    }
    assert_eq!(
        (info.mip_lod_bias, info.min_lod, info.max_lod),
        (0.5, 1.0, 4.0)
    );
    assert_eq!(info.anisotropy_enable, vk::FALSE);
    assert_eq!(info.max_anisotropy, 1.0);
    assert_eq!(info.compare_enable, vk::FALSE);
    assert_eq!(info.compare_op, vk::CompareOp::NEVER);
    let linear = legacy_info(&SamplerDesc::linear_wrap());
    assert_eq!(linear.min_filter, vk::Filter::LINEAR);
    assert_eq!(linear.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
    assert_eq!(linear.anisotropy_enable, vk::FALSE);
    assert_eq!(linear.max_anisotropy, 1.0);
    for anisotropy in [2, 4, 16] {
        let info = legacy_info(&SamplerDesc {
            max_anisotropy: anisotropy,
            ..SamplerDesc::linear_wrap()
        });
        assert_eq!(info.anisotropy_enable, vk::TRUE);
        assert_eq!(info.max_anisotropy, anisotropy as f32);
    }
    // Mixed filter / mip_filter in both directions.
    let lin_near = legacy_info(&SamplerDesc {
        filter: Filter::Linear,
        mip_filter: Filter::Nearest,
        ..SamplerDesc::linear_wrap()
    });
    assert_eq!(
        (
            lin_near.mag_filter,
            lin_near.min_filter,
            lin_near.mipmap_mode
        ),
        (
            vk::Filter::LINEAR,
            vk::Filter::LINEAR,
            vk::SamplerMipmapMode::NEAREST
        )
    );
    let near_lin = legacy_info(&SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Linear,
        ..SamplerDesc::linear_wrap()
    });
    assert_eq!(
        (
            near_lin.mag_filter,
            near_lin.min_filter,
            near_lin.mipmap_mode
        ),
        (
            vk::Filter::NEAREST,
            vk::Filter::NEAREST,
            vk::SamplerMipmapMode::LINEAR
        )
    );
    // All CompareOp variants map to exact VkCompareOp with compare_enable = TRUE.
    for (op, vk_op) in [
        (CompareOp::Never, vk::CompareOp::NEVER),
        (CompareOp::Less, vk::CompareOp::LESS),
        (CompareOp::Equal, vk::CompareOp::EQUAL),
        (CompareOp::LessEqual, vk::CompareOp::LESS_OR_EQUAL),
        (CompareOp::Greater, vk::CompareOp::GREATER),
        (CompareOp::NotEqual, vk::CompareOp::NOT_EQUAL),
        (CompareOp::GreaterEqual, vk::CompareOp::GREATER_OR_EQUAL),
        (CompareOp::Always, vk::CompareOp::ALWAYS),
    ] {
        let info = legacy_info(&SamplerDesc {
            compare: Some(op),
            ..SamplerDesc::linear_wrap()
        });
        assert_eq!(info.compare_enable, vk::TRUE);
        assert_eq!(info.compare_op, vk_op);
    }
    // AddressMode::Border and all three BorderColor variants.
    for (border_color, vk_color) in [
        (
            BorderColor::TransparentBlack,
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        ),
        (
            BorderColor::OpaqueBlack,
            vk::BorderColor::FLOAT_OPAQUE_BLACK,
        ),
        (
            BorderColor::OpaqueWhite,
            vk::BorderColor::FLOAT_OPAQUE_WHITE,
        ),
    ] {
        let info = legacy_info(&SamplerDesc {
            address_u: AddressMode::Border,
            address_v: AddressMode::Border,
            address_w: AddressMode::Border,
            border_color,
            ..SamplerDesc::linear_wrap()
        });
        assert_eq!(
            (
                info.address_mode_u,
                info.address_mode_v,
                info.address_mode_w,
                info.border_color
            ),
            (
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk::SamplerAddressMode::CLAMP_TO_BORDER,
                vk_color
            )
        );
    }
}

#[test]
fn sampler_slots_distinguish_mip_filter_compare_and_border_color() {
    let mut slots: SamplerSlots<u32> = SamplerSlots::new(6);
    let base = SamplerDesc::linear_wrap();
    let mip_nearest = SamplerDesc {
        mip_filter: Filter::Nearest,
        ..base
    };
    let compare_less = SamplerDesc {
        compare: Some(CompareOp::Less),
        ..base
    };
    let compare_greater = SamplerDesc {
        compare: Some(CompareOp::Greater),
        ..base
    };
    let border_white = SamplerDesc {
        address_u: AddressMode::Border,
        border_color: BorderColor::OpaqueWhite,
        ..base
    };
    let border_black = SamplerDesc {
        address_u: AddressMode::Border,
        border_color: BorderColor::OpaqueBlack,
        ..base
    };
    let mut make = |slot: u32| Ok(100 + slot);
    assert_eq!(slots.acquire(&base, &mut make), Ok(1));
    assert_eq!(slots.acquire(&mip_nearest, &mut make), Ok(2));
    assert_eq!(slots.acquire(&compare_less, &mut make), Ok(3));
    assert_eq!(slots.acquire(&compare_greater, &mut make), Ok(4));
    assert_eq!(slots.acquire(&border_white, &mut make), Ok(5));
    assert_eq!(
        slots.acquire(&border_black, &mut make),
        unsupported("sampler slots exhausted")
    );
    // Matching descriptions share the existing slot.
    assert_eq!(slots.acquire(&mip_nearest, &mut make), Ok(2));
    assert_eq!(slots.acquire(&compare_less, &mut make), Ok(3));
    assert_eq!(slots.acquire(&border_white, &mut make), Ok(5));
}

#[test]
fn equal_samplers_share_a_slot_and_slot_0_is_never_handed_out() {
    let mut slots: SamplerSlots<u32> = SamplerSlots::new(3);
    let linear = SamplerDesc::linear_wrap();
    let nearest = SamplerDesc {
        filter: Filter::Nearest,
        ..linear
    };
    let mut made = Vec::new();
    let mut make = |slot: u32| {
        made.push(slot);
        Ok(100 + slot)
    };
    assert_eq!(slots.acquire(&linear, &mut make), Ok(1));
    assert_eq!(slots.acquire(&linear, &mut make), Ok(1));
    assert_eq!(slots.acquire(&nearest, &mut make), Ok(2));
    assert_eq!(made, vec![1, 2]);
    // Slots 1 and 2 are taken and 0 is the sentinel.
    let clamp = SamplerDesc {
        address_u: AddressMode::Clamp,
        ..linear
    };
    assert_eq!(
        slots.acquire(&clamp, |_| Ok(0)),
        unsupported("sampler slots exhausted")
    );
    // A failed create takes nothing.
    assert_eq!(slots.release(2), Some(102));
    assert_eq!(
        slots.acquire(&clamp, |_| Err(GpuError::OutOfMemory)),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(slots.acquire(&clamp, |slot| Ok(200 + slot)), Ok(2));
    // The shared sampler goes with its last user.
    assert_eq!(slots.release(1), None);
    assert_eq!(slots.release(1), Some(101));
    assert_eq!(slots.release(1), None);
    assert_eq!(slots.release(9), None);
    assert_eq!(slots.drain(), vec![202]);
}

// ── the root shadow ─────────────────────────────────────────────────────────

fn signature(index: u32) -> RootSignatureId {
    RootSignatureId::new(index, 0)
}

fn compute(index: u32) -> BoundPipeline {
    BoundPipeline::Compute(ComputePipelineId::new(index, 0))
}

fn bound(layout: &RootLayout, id: RootSignatureId, table: u64) -> RootState {
    let mut root = RootState::default();
    root.bind(compute(0), id, Arc::new(layout.clone()), table);
    root
}

fn root_descriptor(parameter: u32, address: u64, size: u64) -> RootDescriptor {
    RootDescriptor {
        parameter,
        address,
        size,
    }
}

#[test]
fn a_root_binding_needs_a_bound_pipeline() {
    let mut root = RootState::default();
    let none = GpuError::InvalidArgument("root binding without a pipeline");
    assert_eq!(root.constants(RootConstants::new(0, &[1]), 64), Err(none));
    assert_eq!(root.descriptor(root_descriptor(0, 256, 16)), Err(none));
    let heap = DescriptorHeapId::new(0, 0);
    let ranges = [DescriptorRange::new(heap, 0, 1)];
    let srv_heap = |_| Ok(SRV);
    // (#177) A table runs every `MockHost` row first, the heap's included:
    // with no pipeline the mock has no signature to check and accepts a
    // valid range, which VkHost then refuses by name.
    let table = DescriptorTable::new(0, &ranges);
    assert_eq!(root.table(table, srv_heap, |_| Ok(0x1000)), Err(none));
    for refusal in [
        GpuError::OutOfRange,
        GpuError::InvalidHandle,
        GpuError::InvalidArgument("descriptor heap is not shader visible"),
        GpuError::InvalidArgument("descriptor range is not written"),
    ] {
        assert_eq!(root.table(table, srv_heap, |_| Err(refusal)), Err(refusal));
    }
    assert_eq!(root.shadow, Vec::<u32>::new());
    // `MockHost`'s argument rows still come first.
    assert_eq!(
        root.constants(RootConstants::new(0, &[0; 65]), 64),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        root.descriptor(root_descriptor(0, 256, 0)),
        invalid("empty root descriptor")
    );
    assert_eq!(
        root.table(DescriptorTable::new(0, &[]), srv_heap, |_| Ok(0x1000)),
        invalid("empty descriptor table")
    );
}

#[test]
fn a_bind_zeroes_the_shadow_and_writes_the_sampler_table() {
    let layout = layout_of(&[constants(0, 3)], &[sampler(0)]);
    let mut root = RootState::default();
    let table = 0x0000_1234_5678_9ab0;
    let written = root.bind(compute(0), signature(0), Arc::new(layout.clone()), table);
    assert_eq!(written, 0..6);
    assert_eq!(root.shadow, vec![0, 0, 0, 0, 0x5678_9ab0, 0x1234]);
    // The same signature keeps every field.
    root.constants(RootConstants::new(0, &[7, 8]), 64).unwrap();
    root.bind(compute(1), signature(0), Arc::new(layout.clone()), table);
    assert_eq!(root.shadow, vec![7, 8, 0, 0, 0x5678_9ab0, 0x1234]);
    assert_eq!(root.bound.as_ref().unwrap().pipeline, compute(1));
    // Another signature zeroes them, as D3D12 invalidates root arguments.
    let other = layout_of(&[constants(0, 2)], &[]);
    let written = root.bind(compute(2), signature(1), Arc::new(other), 0);
    assert_eq!(written, 0..2);
    assert_eq!(root.shadow, vec![0, 0]);
    // An empty signature still pushes one dword.
    let empty = layout_of(&[], &[]);
    assert_eq!(
        root.bind(compute(3), signature(2), Arc::new(empty), 0),
        0..1
    );
}

#[test]
fn root_constants_follow_the_mock_rows_and_write_a_prefix() {
    let layout = layout_of(&[constants(0, 3), uav(0)], &[]);
    let mut root = bound(&layout, signature(0), 0);
    assert_eq!(root.constants(RootConstants::new(0, &[1, 2]), 64), Ok(0..2));
    assert_eq!(&root.shadow[..3], &[1, 2, 0]);
    assert_eq!(
        root.constants(RootConstants::new(0, &[4, 5, 6]), 64),
        Ok(0..3)
    );
    assert_eq!(
        root.constants(RootConstants::new(0, &[0; 4]), 64),
        invalid("root constants exceed the signature")
    );
    assert_eq!(
        root.constants(RootConstants::new(1, &[1]), 64),
        invalid("root parameter kind mismatch")
    );
    assert_eq!(
        root.constants(RootConstants::new(2, &[1]), 64),
        invalid("root parameter does not exist")
    );
    // More words than the host's limit is `OutOfRange` before the signature.
    assert_eq!(
        root.constants(RootConstants::new(7, &[0; 33]), 32),
        Err(GpuError::OutOfRange)
    );
    // No refusal touched the shadow.
    assert_eq!(&root.shadow[..3], &[4, 5, 6]);
    // No words writes nothing.
    assert_eq!(root.constants(RootConstants::new(0, &[]), 64), Ok(0..0));
}

#[test]
fn a_root_descriptor_writes_a_v_sharp_with_its_size() {
    let layout = layout_of(&[constants(0, 2), uav(0)], &[]);
    let mut root = bound(&layout, signature(0), 0);
    let address = 0x0000_7fff_dead_bee0;
    assert_eq!(root.descriptor(root_descriptor(1, address, 64)), Ok(4..8));
    assert_eq!(&root.shadow[4..8], &[0xdead_bee0, 0x7fff, 64, 0]);
    let before = root.shadow.clone();
    let cases = [
        (root_descriptor(1, 256, 0), invalid("empty root descriptor")),
        (
            root_descriptor(0, 256, 16),
            invalid("root parameter kind mismatch"),
        ),
        (
            root_descriptor(2, 256, 16),
            invalid("root parameter does not exist"),
        ),
        (
            root_descriptor(1, 258, 16),
            invalid("root descriptor alignment"),
        ),
        (
            root_descriptor(1, 1 << 48, 16),
            unsupported("buffer address above 48 bits"),
        ),
        (
            root_descriptor(1, 256, 1 << 32),
            unsupported("root descriptor size"),
        ),
    ];
    for (descriptor, expected) in cases {
        assert_eq!(root.descriptor(descriptor), expected, "{descriptor:?}");
    }
    assert_eq!(root.shadow, before);
    // The last address and size the fields hold in both canonical halves,
    // keeping bits 31:16 of word 1 clear even when bits 63:48 are 0xFFFF.
    let low_top = (1 << 47) - 4;
    assert_eq!(root.descriptor(root_descriptor(1, low_top, 4)), Ok(4..8));
    assert_eq!(&root.shadow[4..8], &[0xffff_fffc, 0x7fff, 4, 0]);
    assert_eq!(
        root.descriptor(root_descriptor(1, low_top, 8)),
        unsupported("buffer address above 48 bits")
    );
    let high_base = 0xFFFF_8000_0000_0000;
    assert_eq!(
        root.descriptor(root_descriptor(1, high_base, u64::from(u32::MAX))),
        Ok(4..8)
    );
    assert_eq!(&root.shadow[4..8], &[0, 0x8000, u32::MAX, 0]);
    let high_top = 0xFFFF_FFFF_FFFF_FFFC;
    assert_eq!(root.descriptor(root_descriptor(1, high_top, 4)), Ok(4..8));
    assert_eq!(&root.shadow[4..8], &[0xffff_fffc, 0xffff, 4, 0]);
    assert_eq!(
        root.descriptor(root_descriptor(1, high_top, 8)),
        unsupported("buffer address above 48 bits")
    );
}

#[test]
fn a_table_writes_each_range_address_after_the_mock_rows() {
    // The constant at dword 0, the table's two `uvec2`s at dwords 2-3 and
    // 4-5 (RFC 0008 section 2.2), padding at 1.
    let ranges = [TableRange::new(SRV, 4), TableRange::new(SRV, 1)];
    let layout = layout_of(&[constants(0, 1), table(0, &ranges)], &[]);
    let mut root = bound(&layout, signature(0), 0);
    assert!(root.bound.as_ref().unwrap().unbound_table());
    let (heap, uav_heap) = (DescriptorHeapId::new(3, 0), DescriptorHeapId::new(4, 0));
    let kind = |id: DescriptorHeapId| match id.index() {
        3 => Ok(SRV),
        4 => Ok(UAV),
        _ => Err(GpuError::InvalidHandle),
    };
    // The heap answers `base + first * 32`; the base sits above 32 bits, so
    // both dwords of each address are checked.
    let base = 0x0000_7fff_0001_0000u64;
    let address = |range: &DescriptorRange| Ok(base + u64::from(range.first) * 32);
    let matching = [
        DescriptorRange::new(heap, 0, 4),
        DescriptorRange::new(heap, 8, 1),
    ];
    assert_eq!(
        root.table(DescriptorTable::new(1, &matching), kind, address),
        Ok(2..6)
    );
    assert_eq!(
        root.shadow,
        vec![0, 0, 0x0001_0000, 0x7fff, 0x0001_0100, 0x7fff]
    );
    assert!(!root.bound.as_ref().unwrap().unbound_table());

    // Every refusal leaves the shadow as it was.
    let before = root.shadow.clone();
    let mismatch = || invalid("descriptor table does not match the signature");
    let dead = DescriptorHeapId::new(9, 0);
    let unwritten =
        |_: &DescriptorRange| Err(GpuError::InvalidArgument("descriptor range is not written"));
    let cases: [(u32, Vec<DescriptorRange>, GpuResult<Range<usize>>); 7] = [
        (1, vec![DescriptorRange::new(heap, 0, 4)], mismatch()),
        (
            1,
            vec![
                DescriptorRange::new(heap, 0, 4),
                DescriptorRange::new(heap, 8, 2),
            ],
            mismatch(),
        ),
        // The heap's kind is the range's: a UAV heap in an SRV range.
        (
            1,
            vec![
                DescriptorRange::new(heap, 0, 4),
                DescriptorRange::new(uav_heap, 8, 1),
            ],
            mismatch(),
        ),
        (
            1,
            vec![
                DescriptorRange::new(heap, 0, 4),
                DescriptorRange::new(dead, 8, 1),
            ],
            Err(GpuError::InvalidHandle),
        ),
        (
            1,
            vec![
                DescriptorRange::new(heap, 0, 4),
                DescriptorRange::new(heap, 8, 0),
            ],
            invalid("empty descriptor table"),
        ),
        (
            0,
            matching.to_vec(),
            invalid("root parameter kind mismatch"),
        ),
        (
            2,
            matching.to_vec(),
            invalid("root parameter does not exist"),
        ),
    ];
    for (parameter, ranges, expected) in cases {
        // The signature's rows run before any range resolves.
        let table = DescriptorTable::new(parameter, &ranges);
        assert_eq!(root.table(table, kind, unwritten), expected, "{ranges:?}");
        assert_eq!(root.shadow, before);
    }
    // A matching table whose heap refuses a range answers the heap's row.
    assert_eq!(
        root.table(DescriptorTable::new(1, &matching), kind, unwritten),
        invalid("descriptor range is not written")
    );
    assert_eq!(root.shadow, before);

    // The same signature keeps the written table; another forgets it.
    let shared = Arc::new(layout.clone());
    root.bind(compute(1), signature(0), shared.clone(), 0);
    assert!(!root.bound.as_ref().unwrap().unbound_table());
    assert_eq!(root.shadow, before);
    root.bind(compute(2), signature(1), shared, 0);
    assert!(root.bound.as_ref().unwrap().unbound_table());
    assert_eq!(root.shadow, vec![0; 6]);
}

#[test]
fn every_table_of_a_signature_must_be_written() {
    // Two tables (parameters 1 and 2) around a root UAV (parameter 0): each
    // counts on its own.
    let srv_range = [TableRange::new(SRV, 2)];
    let sampler_range = [TableRange::new(SAMPLER, 1)];
    let layout = layout_of(
        &[uav(0), table(0, &srv_range), table(0, &sampler_range)],
        &[],
    );
    let mut root = bound(&layout, signature(0), 0);
    let heap = DescriptorHeapId::new(0, 0);
    let samplers = DescriptorHeapId::new(1, 0);
    let kind = |id: DescriptorHeapId| Ok(if id == heap { SRV } else { SAMPLER });
    let address = |range: &DescriptorRange| Ok(0x1000 + u64::from(range.heap.index()) * 0x100);
    root.table(
        DescriptorTable::new(1, &[DescriptorRange::new(heap, 0, 2)]),
        kind,
        address,
    )
    .unwrap();
    assert!(root.bound.as_ref().unwrap().unbound_table());
    assert_eq!(
        root.table(
            DescriptorTable::new(2, &[DescriptorRange::new(samplers, 0, 1)]),
            kind,
            address,
        ),
        Ok(6..8)
    );
    assert!(!root.bound.as_ref().unwrap().unbound_table());
    assert_eq!(&root.shadow[4..8], &[0x1000, 0, 0x1100, 0]);
}

// ── the registries ──────────────────────────────────────────────────────────

#[test]
fn a_destroyed_signature_or_pipeline_waits_for_the_last_submission() {
    let mut roots: Roots<&str, &str> = Roots::new();
    let layout = Arc::new(layout_of(&[constants(0, 1)], &[]));
    let id = roots.signatures.insert(super::roots::Signature {
        layout: layout.clone(),
        payload: "signature",
        sampler_table: 0,
    });
    let pipeline = super::roots::Pipeline {
        payload: "graphics",
        signature: id,
        layout: layout.clone(),
    };
    let graphics = roots.graphics.insert(pipeline);
    let compute = roots.compute.insert(super::roots::Pipeline {
        payload: "compute",
        signature: id,
        layout,
    });
    assert_eq!(
        roots
            .pipeline(BoundPipeline::Graphics(graphics))
            .unwrap()
            .payload,
        "graphics"
    );
    assert_eq!(
        roots
            .pipeline(BoundPipeline::Compute(compute))
            .unwrap()
            .payload,
        "compute"
    );

    // Submission 5 may still run: retired against it.
    assert_eq!(roots.destroy_graphics(graphics, 5, 4), None);
    assert_eq!(
        roots.pipeline(BoundPipeline::Graphics(graphics)).err(),
        Some(GpuError::InvalidHandle)
    );
    assert_eq!(roots.destroy_graphics(graphics, 5, 4), None);
    // Everything submitted has completed: released at once.
    assert_eq!(
        roots.destroy_signature(id, 5, 5),
        Some(RetiredRoot::Signature("signature"))
    );
    // The pipeline outlives its signature, as on D3D12.
    assert_eq!(
        roots
            .pipeline(BoundPipeline::Compute(compute))
            .unwrap()
            .signature,
        id
    );
    assert_eq!(roots.due(4), vec![]);
    assert_eq!(roots.due(5), vec![RetiredRoot::Pipeline("graphics")]);
    assert_eq!(roots.destroy_compute(compute, 9, 6), None);
    assert_eq!(roots.drain(), vec![RetiredRoot::Pipeline("compute")]);

    // A reused slot gets a new generation; the stale id stays dead.
    let again = roots.graphics.insert(super::roots::Pipeline {
        payload: "again",
        signature: id,
        layout: Arc::new(layout_of(&[], &[])),
    });
    assert_eq!(again.index(), graphics.index());
    assert_ne!(again.generation(), graphics.generation());
    assert!(roots.graphics.get(graphics).is_err());
    assert_eq!(
        roots.destroy_graphics(GraphicsPipelineId::new(7, 0), 0, 0),
        None
    );
}

// ── the SPIR-V scan ─────────────────────────────────────────────────────────

/// A member type a hand-built module can declare.
#[derive(Clone, Copy)]
enum Ty {
    U32,
    I32,
    U64,
    UVec2,
    UVec4,
}

/// What a descriptor variable is.
#[derive(Clone, Copy)]
enum Res {
    Images,
    Samplers,
    StorageImages2d,
    StorageImages3d,
    StorageImagesBuffer,
    StorageImagesSampled1,
    Storage,
}

/// A hand-built module: just the declarations the scan reads.
struct Shape<'a> {
    model: u32,
    name: &'a str,
    members: &'a [(u32, Ty)],
    block: bool,
    push_variables: usize,
    bindings: &'a [(u32, u32, Res)],
    capability: Option<u32>,
    built_in: Option<u32>,
    local_size: Option<[u32; 3]>,
}

impl Default for Shape<'_> {
    fn default() -> Self {
        Self {
            model: COMPUTE_MODEL,
            name: "main",
            members: &[(0, Ty::U32)],
            block: true,
            push_variables: 1,
            bindings: &[],
            capability: None,
            built_in: None,
            local_size: None,
        }
    }
}

fn full_subgroup_caps() -> SubgroupCaps {
    SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE,
        supported_operations: vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::SHUFFLE
            | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
            | vk::SubgroupFeatureFlags::CLUSTERED
            | vk::SubgroupFeatureFlags::QUAD,
        quad_operations_in_all_stages: true,
        subgroup_broadcast_dynamic_id: true,
        shader_subgroup_extended_types: true,
        shader_demote_to_helper_invocation: true,
        shader_signed_zero_inf_nan_preserve_float32: false,
        shader_denorm_flush_to_zero_float32: false,
        subgroup_size_control: true,
        compute_full_subgroups: true,
        subgroup_size: 0,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 16,
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE,
    }
}

fn basic_ops() -> SubgroupSizeOps {
    SubgroupOps::default().requirements()
}

fn explicit(width: u32) -> GpuResult<SubgroupSizePlan> {
    Ok(SubgroupSizePlan {
        width,
        mode: SubgroupSizeMode::Explicit,
    })
}

fn fallback(width: u32) -> GpuResult<SubgroupSizePlan> {
    Ok(SubgroupSizePlan {
        width,
        mode: SubgroupSizeMode::DefaultWidthFallback,
    })
}

fn words_of(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes
        .chunks(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn build(shape: &Shape<'_>) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0500, 0, 0, 0];
    let mut next = 1;
    let mut id = || {
        next += 1;
        next - 1
    };
    let op = |words: &mut Vec<u32>, opcode: u32, operands: &[u32]| {
        words.push(((operands.len() as u32 + 1) << 16) | opcode);
        words.extend_from_slice(operands);
    };
    op(&mut words, 17, &[1]);
    if let Some(capability) = shape.capability {
        op(&mut words, 17, &[capability]);
    }
    let main = id();
    let mut entry = vec![shape.model, main];
    entry.extend(words_of(shape.name));
    op(&mut words, 15, &entry);
    if let Some([lx, ly, lz]) = shape.local_size {
        op(&mut words, 16, &[main, 17, lx, ly, lz]);
    }
    let (block, uint, int, ulong) = (id(), id(), id(), id());
    let (uvec2, uvec4) = (id(), id());
    if shape.block {
        op(&mut words, 71, &[block, 2]);
    }
    if let Some(built_in) = shape.built_in {
        let var = id();
        op(&mut words, 71, &[var, 11, built_in]);
    }
    for (index, &(offset, _)) in shape.members.iter().enumerate() {
        op(&mut words, 72, &[block, index as u32, 35, offset]);
    }
    let resources: Vec<u32> = shape.bindings.iter().map(|_| id()).collect();
    for (&(set, binding, _), &variable) in shape.bindings.iter().zip(&resources) {
        op(&mut words, 71, &[variable, 34, set]);
        op(&mut words, 71, &[variable, 33, binding]);
    }
    op(&mut words, 21, &[uint, 32, 0]);
    op(&mut words, 21, &[int, 32, 1]);
    op(&mut words, 21, &[ulong, 64, 0]);
    op(&mut words, 23, &[uvec2, uint, 2]);
    op(&mut words, 23, &[uvec4, uint, 4]);
    let members: Vec<u32> = std::iter::once(block)
        .chain(shape.members.iter().map(|&(_, ty)| match ty {
            Ty::U32 => uint,
            Ty::I32 => int,
            Ty::U64 => ulong,
            Ty::UVec2 => uvec2,
            Ty::UVec4 => uvec4,
        }))
        .collect();
    op(&mut words, 30, &members);
    let pointer = id();
    op(&mut words, 32, &[pointer, 9, block]);
    for _ in 0..shape.push_variables {
        let variable = id();
        op(&mut words, 59, &[pointer, variable, 9]);
    }
    for (&(_, _, res), &variable) in shape.bindings.iter().zip(&resources) {
        let float = id();
        op(&mut words, 22, &[float, 32]);
        let element = id();
        let (array, storage) = match res {
            Res::Images => {
                op(&mut words, 25, &[element, float, 1, 0, 0, 0, 1, 0]);
                (id(), 0)
            }
            Res::Samplers => {
                op(&mut words, 26, &[element]);
                (id(), 0)
            }
            Res::StorageImages2d => {
                op(&mut words, 25, &[element, float, 1, 0, 0, 0, 2, 0]);
                (id(), 0)
            }
            Res::StorageImages3d => {
                op(&mut words, 25, &[element, float, 2, 0, 0, 0, 2, 0]);
                (id(), 0)
            }
            Res::StorageImagesBuffer => {
                op(&mut words, 25, &[element, float, 5, 0, 0, 0, 2, 0]);
                (id(), 0)
            }
            Res::StorageImagesSampled1 => {
                op(&mut words, 25, &[element, float, 1, 0, 0, 0, 1, 0]);
                (id(), 0)
            }
            Res::Storage => {
                op(&mut words, 30, &[element, uint]);
                (id(), 12)
            }
        };
        op(&mut words, 29, &[array, element]);
        let pointer = id();
        op(&mut words, 32, &[pointer, storage, array]);
        op(&mut words, 59, &[pointer, variable, storage]);
    }
    words[3] = next;
    words
}

fn checked(shape: &Shape<'_>, layout: &RootLayout) -> GpuResult<Module> {
    checked_with(shape, layout, &full_subgroup_caps())
}

fn checked_with(
    shape: &Shape<'_>,
    layout: &RootLayout,
    subgroup_caps: &SubgroupCaps,
) -> GpuResult<Module> {
    let module = Module::scan(&build(shape))?;
    module.check(shape.model, shape.name, layout, subgroup_caps)?;
    Ok(module)
}

const FIELDS: GpuError =
    GpuError::InvalidArgument("shader root fields do not match the root signature");
const BINDING: GpuError = GpuError::Unsupported("shader declares a descriptor binding");

#[test]
fn todays_emitted_module_is_the_constants_only_layout() {
    // RFC 0008 section 6.3: `emit_compute(.., push_dwords, ..)` declares
    // `max(push_dwords, 1)` `u32` members at `4 * i`, which is exactly
    // `[Constants { push_dwords }]`.
    let code: Vec<u8> = 0xBF81_0000u32.to_le_bytes().to_vec(); // s_endpgm
    let program = gfx10_spv::ir::build(&code, false, 1).unwrap();
    let io = gfx10_spv::io::Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    for push_dwords in [0, 1, 3, 8] {
        let emitted =
            gfx10_spv::spirv::emit_compute(&program, &io, push_dwords, [1, 1, 1]).unwrap();
        let module = Module::scan(&emitted.words).unwrap();
        let parameters: Vec<_> = (push_dwords > 0)
            .then(|| constants(0, push_dwords))
            .into_iter()
            .collect();
        let layout = layout_of(&parameters, &[]);
        let subgroup_caps = full_subgroup_caps();
        assert_eq!(
            module.check(COMPUTE_MODEL, "main", &layout, &subgroup_caps),
            Ok(()),
            "{push_dwords}"
        );
        assert!(!module.texture_set);
        // Another field list with the same size does not pass.
        let other = layout_of(&[constants(0, push_dwords.max(1) + 1)], &[]);
        assert_eq!(
            module.check(COMPUTE_MODEL, "main", &other, &subgroup_caps),
            Err(FIELDS)
        );
    }
    // RFC 0004's address probe declares a `u64`, which is no root field.
    let probe = gfx10_spv::spirv::emit_address_probe();
    let module = Module::scan(&probe.words).unwrap();
    let layout = layout_of(&[constants(0, 2)], &[]);
    assert_eq!(
        module.check(COMPUTE_MODEL, "main", &layout, &full_subgroup_caps()),
        Err(FIELDS)
    );
}

#[test]
fn the_push_block_must_be_the_field_list_member_for_member() {
    let layout = layout_of(&[constants(0, 2), uav(0)], &[]);
    let members = [(0, Ty::U32), (4, Ty::U32), (16, Ty::UVec4)];
    let shape = Shape {
        members: &members,
        ..Shape::default()
    };
    assert!(checked(&shape, &layout).is_ok());
    let wrong: [&[(u32, Ty)]; 5] = [
        // The V# at the wrong offset, which has the same size.
        &[(0, Ty::U32), (4, Ty::U32), (8, Ty::UVec4)],
        // A signed constant.
        &[(0, Ty::I32), (4, Ty::U32), (16, Ty::UVec4)],
        // A `uvec2` where the V# is.
        &[(0, Ty::U32), (4, Ty::U32), (16, Ty::UVec2)],
        // A member for the padding.
        &[(0, Ty::U32), (4, Ty::U32), (8, Ty::U32), (16, Ty::UVec4)],
        // A missing constant.
        &[(0, Ty::U32), (16, Ty::UVec4)],
    ];
    for members in wrong {
        let shape = Shape {
            members,
            ..Shape::default()
        };
        assert_eq!(checked(&shape, &layout).err(), Some(FIELDS));
    }
    for (block, push_variables) in [(false, 1), (true, 0), (true, 2)] {
        let shape = Shape {
            members: &members,
            block,
            push_variables,
            ..Shape::default()
        };
        assert_eq!(checked(&shape, &layout).err(), Some(FIELDS));
    }
    // The table and S# table addresses are `uvec2`s.
    let ranges = [TableRange::new(SRV, 1)];
    let layout = layout_of(&[table(0, &ranges)], &[sampler(0)]);
    let shape = Shape {
        members: &[(0, Ty::UVec2), (8, Ty::UVec2)],
        ..Shape::default()
    };
    assert!(checked(&shape, &layout).is_ok());
    let shape = Shape {
        members: &[(0, Ty::U64), (8, Ty::UVec2)],
        ..Shape::default()
    };
    assert_eq!(checked(&shape, &layout).err(), Some(FIELDS));
}

#[test]
fn only_rfc_0005_set_0_may_be_declared() {
    let layout = layout_of(&[], &[]);
    let fixed = [(0, 0, Res::Images), (0, 1, Res::Samplers)];
    let shape = Shape {
        bindings: &fixed,
        ..Shape::default()
    };
    assert!(checked(&shape, &layout).unwrap().texture_set);
    let images = [(0, 0, Res::Images)];
    let shape = Shape {
        bindings: &images,
        ..Shape::default()
    };
    assert!(checked(&shape, &layout).unwrap().texture_set);
    // (#210) Binding 2 accepts 2D and 3D storage images (`Sampled = 2`),
    // alone or alongside bindings 0 and 1.
    for valid in [
        &[(0, 2, Res::StorageImages2d)][..],
        &[(0, 2, Res::StorageImages3d)][..],
        &[
            (0, 0, Res::Images),
            (0, 1, Res::Samplers),
            (0, 2, Res::StorageImages2d),
        ][..],
        &[(0, 0, Res::Images), (0, 2, Res::StorageImages3d)][..],
    ] {
        let shape = Shape {
            bindings: valid,
            ..Shape::default()
        };
        assert!(checked(&shape, &layout).unwrap().texture_set);
    }
    let wrong: [&[(u32, u32, Res)]; 8] = [
        &[(1, 0, Res::Images)],
        &[(1, 2, Res::StorageImages2d)],
        &[(0, 2, Res::Samplers)],
        &[(0, 2, Res::StorageImagesSampled1)],
        &[(0, 2, Res::StorageImagesBuffer)],
        &[(0, 1, Res::Images)],
        &[(0, 0, Res::StorageImages2d)],
        &[(0, 0, Res::Storage)],
    ];
    for bindings in wrong {
        let shape = Shape {
            bindings,
            ..Shape::default()
        };
        assert_eq!(checked(&shape, &layout).err(), Some(BINDING));
    }
}

#[test]
fn the_entry_point_and_subgroup_capabilities_are_checked_by_name() {
    let layout = layout_of(&[], &[]);
    let subgroup_caps = full_subgroup_caps();
    let shape = Shape {
        local_size: Some([8, 8, 1]),
        ..Shape::default()
    };
    let module = Module::scan(&build(&shape)).unwrap();
    assert_eq!(module.local_size(COMPUTE_MODEL, "main"), Some([8, 8, 1]));
    assert_eq!(
        module.check(COMPUTE_MODEL, "main", &layout, &subgroup_caps),
        Ok(())
    );
    let entry = invalid("shader entry point");
    assert_eq!(
        module.check(COMPUTE_MODEL, "cs", &layout, &subgroup_caps),
        entry
    );
    assert_eq!(
        module.check(COMPUTE_MODEL, "main\0", &layout, &subgroup_caps),
        entry
    );
    assert_eq!(
        module.check(FRAGMENT_MODEL, "main", &layout, &subgroup_caps),
        entry
    );
    let vertex = Shape {
        model: VERTEX_MODEL,
        name: "vs_main",
        ..Shape::default()
    };
    assert!(checked(&vertex, &layout).is_ok());

    // GroupNonUniformBallot passes when the device supports BALLOT in compute.
    let wave = Shape {
        capability: Some(64),
        ..Shape::default()
    };
    let wave_module = checked_with(&wave, &layout, &subgroup_caps).unwrap();
    assert_eq!(wave_module.subgroup_ops, vk::SubgroupFeatureFlags::BALLOT);

    // Refused when the device lacks BALLOT or lacks the shader stage.
    let no_ballot = SubgroupCaps {
        supported_operations: vk::SubgroupFeatureFlags::BASIC,
        ..subgroup_caps
    };
    assert_eq!(
        checked_with(&wave, &layout, &no_ballot).err(),
        Some(GpuError::Unsupported("subgroup operations"))
    );
    let no_compute_stage = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::FRAGMENT,
        ..subgroup_caps
    };
    assert_eq!(
        checked_with(&wave, &layout, &no_compute_stage).err(),
        Some(GpuError::Unsupported("subgroup operations"))
    );

    // Every core GroupNonUniform capability maps to its exact flag.
    let cap_flags = [
        (61, vk::SubgroupFeatureFlags::BASIC),
        (62, vk::SubgroupFeatureFlags::VOTE),
        (63, vk::SubgroupFeatureFlags::ARITHMETIC),
        (64, vk::SubgroupFeatureFlags::BALLOT),
        (65, vk::SubgroupFeatureFlags::SHUFFLE),
        (66, vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE),
        (67, vk::SubgroupFeatureFlags::CLUSTERED),
        (68, vk::SubgroupFeatureFlags::QUAD),
    ];
    for (cap, flag) in cap_flags {
        let shape = Shape {
            capability: Some(cap),
            ..Shape::default()
        };
        let module = checked_with(&shape, &layout, &subgroup_caps).unwrap();
        assert_eq!(module.subgroup_ops, flag, "capability {cap}");
        let missing = SubgroupCaps {
            supported_operations: subgroup_caps.supported_operations & !flag,
            ..subgroup_caps
        };
        assert_eq!(
            checked_with(&shape, &layout, &missing).err(),
            Some(GpuError::Unsupported("subgroup operations")),
            "missing flag for capability {cap}"
        );
    }

    // Subgroup built-ins map to BASIC or BASIC | BALLOT.
    for built_in in [36, 41] {
        let shape = Shape {
            built_in: Some(built_in),
            ..Shape::default()
        };
        let module = checked_with(&shape, &layout, &subgroup_caps).unwrap();
        assert_eq!(module.subgroup_ops, vk::SubgroupFeatureFlags::BASIC);
    }
    for built_in in 4416..=4420 {
        let shape = Shape {
            built_in: Some(built_in),
            ..Shape::default()
        };
        let module = checked_with(&shape, &layout, &subgroup_caps).unwrap();
        assert_eq!(
            module.subgroup_ops,
            vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT
        );
        let basic_only = SubgroupCaps {
            supported_operations: vk::SubgroupFeatureFlags::BASIC,
            ..subgroup_caps
        };
        assert_eq!(
            checked_with(&shape, &layout, &basic_only).err(),
            Some(GpuError::Unsupported("subgroup operations"))
        );
    }

    // Legacy KHR subgroup capabilities (4423, 4431) remain refused.
    for legacy in [4423, 4431] {
        let shape = Shape {
            capability: Some(legacy),
            ..Shape::default()
        };
        assert_eq!(
            checked_with(&shape, &layout, &subgroup_caps).err(),
            Some(GpuError::Unsupported("subgroup operations")),
            "legacy capability {legacy}"
        );
    }
}

#[test]
fn compute_subgroup_size_validation_enforces_vulkan_13_limits() {
    let caps = full_subgroup_caps();
    let ops = basic_ops();
    // Invalid power-of-two arguments.
    assert_eq!(
        check_compute_subgroup_size(0, Some([8, 8, 1]), ops, &caps),
        invalid("subgroup size")
    );
    assert_eq!(
        check_compute_subgroup_size(3, Some([8, 8, 1]), ops, &caps),
        invalid("subgroup size")
    );

    // `[8, 8, 1]` with `width = 64` and `max_compute_workgroup_subgroups = 1` is valid.
    let one_subgroup = SubgroupCaps {
        max_compute_workgroup_subgroups: 1,
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(64, Some([8, 8, 1]), ops, &one_subgroup),
        explicit(64)
    );
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), ops, &caps),
        explicit(32)
    );

    // Exceeding `width * max_compute_workgroup_subgroups` is refused (02756).
    assert_eq!(
        check_compute_subgroup_size(64, Some([8, 8, 2]), ops, &one_subgroup),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), ops, &one_subgroup),
        unsupported("subgroup size")
    );
    // Overflow-safe check on large LocalSize dimensions.
    assert_eq!(
        check_compute_subgroup_size(64, Some([u32::MAX, 2, 1]), ops, &caps),
        unsupported("subgroup size")
    );

    // Out-of-range sizes, missing compute stage, or disabled subgroupSizeControl.
    assert_eq!(
        check_compute_subgroup_size(8, Some([1, 1, 1]), ops, &caps),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_compute_subgroup_size(128, Some([1, 1, 1]), ops, &caps),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_compute_subgroup_size(
            64,
            Some([8, 8, 1]),
            ops,
            &SubgroupCaps {
                subgroup_size_control: false,
                ..caps
            }
        ),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_compute_subgroup_size(
            64,
            Some([8, 8, 1]),
            ops,
            &SubgroupCaps {
                required_subgroup_size_stages: vk::ShaderStageFlags::FRAGMENT,
                ..caps
            }
        ),
        unsupported("subgroup size")
    );
    // Undetermined workgroup size is refused rather than assumed [1, 1, 1].
    assert_eq!(
        check_compute_subgroup_size(64, None, ops, &caps),
        unsupported("subgroup size")
    );
}

#[test]
fn graphics_subgroup_size_validation_enforces_vulkan_13_without_full_subgroups() {
    assert_eq!(check_graphics_subgroup_size_arg(None), Ok(()));
    assert_eq!(check_graphics_subgroup_size_arg(Some(32)), Ok(()));
    assert_eq!(check_graphics_subgroup_size_arg(Some(64)), Ok(()));
    for bad in [0, 3, 6] {
        assert_eq!(
            check_graphics_subgroup_size_arg(Some(bad)),
            invalid("subgroup size")
        );
    }

    let caps = SubgroupCaps {
        required_subgroup_size_stages: vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT,
        compute_full_subgroups: false,
        ..full_subgroup_caps()
    };
    let ops = basic_ops();
    for stage in [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT] {
        // Invalid power-of-two arguments.
        for bad in [0, 3, 6] {
            assert_eq!(
                check_graphics_subgroup_size(stage, bad, ops, &caps),
                invalid("subgroup size")
            );
        }
        // Valid power-of-two arguments inside min..=max succeed even when
        // `compute_full_subgroups` is false (VUID-08988).
        assert_eq!(
            check_graphics_subgroup_size(stage, 32, ops, &caps),
            explicit(32)
        );
        assert_eq!(
            check_graphics_subgroup_size(stage, 64, ops, &caps),
            explicit(64)
        );
        // Below min_subgroup_size or above max_subgroup_size -> Unsupported.
        assert_eq!(
            check_graphics_subgroup_size(stage, 16, ops, &caps),
            unsupported("subgroup size")
        );
        assert_eq!(
            check_graphics_subgroup_size(stage, 128, ops, &caps),
            unsupported("subgroup size")
        );
        // Disabled subgroupSizeControl -> Unsupported.
        assert_eq!(
            check_graphics_subgroup_size(
                stage,
                32,
                ops,
                &SubgroupCaps {
                    subgroup_size_control: false,
                    ..caps
                }
            ),
            unsupported("subgroup size")
        );
    }
    // Stage missing from requiredSubgroupSizeStages (e.g. AMD Windows driver
    // reporting FRAGMENT without VERTEX).
    let fragment_only = SubgroupCaps {
        required_subgroup_size_stages: vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE,
        ..caps
    };
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::FRAGMENT, 32, ops, &fragment_only),
        explicit(32)
    );
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::FRAGMENT, 64, ops, &fragment_only),
        explicit(64)
    );
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::VERTEX, 32, ops, &fragment_only),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::VERTEX, 64, ops, &fragment_only),
        unsupported("subgroup size")
    );
}

#[test]
fn compute_and_graphics_fallback_plans_accept_only_the_default_width() {
    let caps = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::VERTEX,
        supported_operations: vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::SHUFFLE,
        subgroup_size_control: true,
        compute_full_subgroups: true,
        subgroup_size: 32,
        min_subgroup_size: 4,
        max_subgroup_size: 32,
        max_compute_workgroup_subgroups: 256,
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        subgroup_broadcast_dynamic_id: true,
        ..full_subgroup_caps()
    };
    let wave = SubgroupOps::WAVE.requirements();
    let basic = basic_ops();
    // Compute fallback at exact default width 32.
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &caps),
        fallback(32)
    );
    for bad in [8u32, 16, 64] {
        assert_eq!(
            check_compute_subgroup_size(bad, Some([8, 8, 1]), wave, &caps),
            unsupported("subgroup size"),
            "{bad}"
        );
    }
    // Invalid widths keep InvalidArgument("subgroup size").
    for bad in [0u32, 3] {
        assert_eq!(
            check_compute_subgroup_size(bad, Some([8, 8, 1]), wave, &caps),
            invalid("subgroup size")
        );
    }
    // Fragment fallback at 32; other widths and missing stage/ops refuse.
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::FRAGMENT, 32, basic, &caps),
        fallback(32)
    );
    for bad in [8u32, 16, 64] {
        assert_eq!(
            check_graphics_subgroup_size(vk::ShaderStageFlags::FRAGMENT, bad, basic, &caps),
            unsupported("subgroup size"),
            "{bad}"
        );
    }
    let no_dynamic = SubgroupCaps {
        subgroup_broadcast_dynamic_id: false,
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &no_dynamic),
        unsupported("subgroup size")
    );
    let no_ballot = SubgroupCaps {
        supported_operations: vk::SubgroupFeatureFlags::BASIC,
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &no_ballot),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::FRAGMENT, 32, wave, &no_ballot),
        unsupported("subgroup size")
    );
    let no_stage = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::COMPUTE,
        ..caps
    };
    assert_eq!(
        check_graphics_subgroup_size(vk::ShaderStageFlags::VERTEX, 32, basic, &no_stage),
        unsupported("subgroup size")
    );
    // subgroupSizeControl=false still allows the exact default-width fallback.
    let no_control = SubgroupCaps {
        subgroup_size_control: false,
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &no_control),
        fallback(32)
    );
    assert_eq!(
        check_compute_subgroup_size(16, Some([8, 8, 1]), wave, &no_control),
        unsupported("subgroup size")
    );
    // Default 0 never falls back.
    let default_zero = SubgroupCaps {
        subgroup_size: 0,
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &default_zero),
        unsupported("subgroup size")
    );
    // Explicit stage control still wins and chains the struct.
    let explicit_caps = SubgroupCaps {
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        subgroup_size: 32,
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(64, Some([8, 8, 1]), wave, &explicit_caps),
        explicit(64)
    );
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &explicit_caps),
        explicit(32)
    );
    // Explicit no-op module: empty scanned module ops do not gain a new
    // stage-support gate, matching pre-RFC-0024 VkHost acceptance; the same
    // module requesting BASIC ops still requires stage support.
    let explicit_no_stage = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::empty(),
        required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT,
        ..caps
    };
    let no_ops = SubgroupSizeOps::default();
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), no_ops, &explicit_no_stage),
        explicit(32)
    );
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), wave, &explicit_no_stage),
        unsupported("subgroup size")
    );
    for stage in [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT] {
        assert_eq!(
            check_graphics_subgroup_size(stage, 32, no_ops, &explicit_no_stage),
            explicit(32)
        );
        assert_eq!(
            check_graphics_subgroup_size(stage, 32, basic, &explicit_no_stage),
            unsupported("subgroup size")
        );
    }
    // Fallback still requires the stage even when the module has no ops.
    let fallback_no_stage = SubgroupCaps {
        supported_stages: vk::ShaderStageFlags::empty(),
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        ..caps
    };
    assert_eq!(
        check_compute_subgroup_size(32, Some([8, 8, 1]), no_ops, &fallback_no_stage),
        unsupported("subgroup size")
    );
    assert_eq!(
        check_graphics_subgroup_size(
            vk::ShaderStageFlags::FRAGMENT,
            32,
            no_ops,
            &fallback_no_stage
        ),
        unsupported("subgroup size")
    );
}

#[test]
fn subgroup_caps_copy_the_default_width_and_capabilities_from_features() {
    let features = crate::context::Features {
        subgroup_supported_stages: vk::ShaderStageFlags::COMPUTE,
        subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::BALLOT,
        quad_operations_in_all_stages: true,
        subgroup_broadcast_dynamic_id: true,
        shader_subgroup_extended_types: true,
        shader_demote_to_helper_invocation: true,
        subgroup_size_control: true,
        compute_full_subgroups: true,
        subgroup_size: 32,
        min_subgroup_size: 4,
        max_subgroup_size: 32,
        max_compute_workgroup_subgroups: 256,
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        ..crate::context::Features::default()
    };
    let caps = SubgroupCaps::from_features(&features);
    assert_eq!(caps.subgroup_size, 32);
    assert_eq!(caps.subgroup_size_control, features.subgroup_size_control);
    assert_eq!(caps.compute_full_subgroups, features.compute_full_subgroups);
    assert_eq!(caps.min_subgroup_size, features.min_subgroup_size);
    assert_eq!(caps.max_subgroup_size, features.max_subgroup_size);
    assert_eq!(
        caps.max_compute_workgroup_subgroups,
        features.max_compute_workgroup_subgroups
    );
    assert_eq!(
        caps.required_subgroup_size_stages,
        features.required_subgroup_size_stages
    );
    assert_eq!(caps.supported_stages, features.subgroup_supported_stages);
    assert_eq!(
        caps.supported_operations,
        features.subgroup_supported_operations
    );
    assert_eq!(
        caps.subgroup_broadcast_dynamic_id,
        features.subgroup_broadcast_dynamic_id
    );
}

#[test]
fn subgroup_dynamic_broadcast_and_extended_types_are_validated() {
    let layout = layout_of(&[], &[]);
    let caps = full_subgroup_caps();
    let op = |words: &mut Vec<u32>, opcode: u32, operands: &[u32]| {
        words.push(((operands.len() as u32 + 1) << 16) | opcode);
        words.extend_from_slice(operands);
    };

    // Build a compute module with `OpGroupNonUniformBroadcast` using a dynamic
    // lane id (non-constant) vs a constant lane id.
    let broadcast_module = |dynamic: bool| -> Vec<u32> {
        let mut words = build(&Shape {
            capability: Some(64),
            ..Shape::default()
        });
        let base = (words[3]).max(100);
        let (void, fn_ty, bool_ty, uint, scope, val, lane_var, lane_ptr, dyn_id, out) = (
            base,
            base + 1,
            base + 2,
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
            base + 8,
            base + 9,
        );
        let label = base + 10;
        let main = 1;
        op(&mut words, 19, &[void]);
        op(&mut words, 33, &[fn_ty, void]);
        op(&mut words, 20, &[bool_ty]);
        op(&mut words, 21, &[uint, 32, 0]);
        op(&mut words, 43, &[uint, scope, 3]);
        op(&mut words, 43, &[uint, val, 42]);
        op(&mut words, 32, &[lane_ptr, 6, uint]); // Private
        op(&mut words, 59, &[lane_ptr, lane_var, 6]);
        op(&mut words, 54, &[void, main, 0, fn_ty]);
        op(&mut words, 248, &[label]);
        let lane_id = if dynamic {
            op(&mut words, 61, &[uint, dyn_id, lane_ptr]);
            dyn_id
        } else {
            scope
        };
        op(&mut words, 337, &[uint, out, scope, val, lane_id]); // OpGroupNonUniformBroadcast
        op(&mut words, 253, &[]);
        op(&mut words, 56, &[]);
        words[3] = base + 11;
        words
    };

    let no_dynamic = SubgroupCaps {
        subgroup_broadcast_dynamic_id: false,
        ..caps
    };
    let dyn_mod = Module::scan(&broadcast_module(true)).unwrap();
    assert_eq!(dyn_mod.check(COMPUTE_MODEL, "main", &layout, &caps), Ok(()));
    assert_eq!(
        dyn_mod.check(COMPUTE_MODEL, "main", &layout, &no_dynamic),
        unsupported("subgroup operations")
    );
    let const_mod = Module::scan(&broadcast_module(false)).unwrap();
    assert_eq!(
        const_mod.check(COMPUTE_MODEL, "main", &layout, &no_dynamic),
        Ok(())
    );

    // 64-bit integer `OpGroupNonUniformIAdd` (and `OpGroupNonUniformAllEqual`)
    // requires `shader_subgroup_extended_types`.
    let extended_module = |all_equal_only: bool| -> Vec<u32> {
        let mut words = build(&Shape {
            capability: Some(if all_equal_only { 61 } else { 63 }),
            ..Shape::default()
        });
        let base = (words[3]).max(100);
        let (void, fn_ty, bool_ty, uint, ulong, scope, val64, out) = (
            base,
            base + 1,
            base + 2,
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
        );
        let label = base + 8;
        let main = 1;
        op(&mut words, 19, &[void]);
        op(&mut words, 33, &[fn_ty, void]);
        op(&mut words, 20, &[bool_ty]);
        op(&mut words, 21, &[uint, 32, 0]);
        op(&mut words, 21, &[ulong, 64, 0]);
        op(&mut words, 43, &[uint, scope, 3]);
        op(&mut words, 43, &[ulong, val64, 7, 0]);
        op(&mut words, 54, &[void, main, 0, fn_ty]);
        op(&mut words, 248, &[label]);
        if all_equal_only {
            op(&mut words, 336, &[bool_ty, out, scope, val64]); // OpGroupNonUniformAllEqual
        } else {
            op(&mut words, 349, &[ulong, out, scope, 0, val64]); // OpGroupNonUniformIAdd
        }
        op(&mut words, 253, &[]);
        op(&mut words, 56, &[]);
        words[3] = base + 9;
        words
    };

    let no_extended = SubgroupCaps {
        shader_subgroup_extended_types: false,
        ..caps
    };
    for all_equal_only in [false, true] {
        let ext_mod = Module::scan(&extended_module(all_equal_only)).unwrap();
        assert_eq!(ext_mod.check(COMPUTE_MODEL, "main", &layout, &caps), Ok(()));
        assert_eq!(
            ext_mod.check(COMPUTE_MODEL, "main", &layout, &no_extended),
            unsupported("subgroup operations")
        );
    }
}

#[test]
fn workgroup_size_resolves_local_size_id_and_builtin_and_refuses_unknown() {
    let op = |words: &mut Vec<u32>, opcode: u32, operands: &[u32]| {
        words.push(((operands.len() as u32 + 1) << 16) | opcode);
        words.extend_from_slice(operands);
    };
    let header = || vec![0x0723_0203, 0x0001_0500, 0, 32, 0];

    // 1. `OpExecutionModeId LocalSizeId` with constant dimensions [16, 4, 1].
    let mut w = header();
    op(&mut w, 17, &[1]); // Capability Shader
    op(
        &mut w,
        15,
        &[COMPUTE_MODEL, 1, u32::from_le_bytes(*b"main"), 0],
    );
    op(&mut w, 331, &[1, 38, 10, 11, 12]); // OpExecutionModeId %1 LocalSizeId %10 %11 %12
    op(&mut w, 21, &[2, 32, 0]); // OpTypeInt 32 0
    op(&mut w, 43, &[2, 10, 16]);
    op(&mut w, 43, &[2, 11, 4]);
    op(&mut w, 43, &[2, 12, 1]);
    let m = Module::scan(&w).unwrap();
    assert_eq!(m.local_size(COMPUTE_MODEL, "main"), Some([16, 4, 1]));

    // 2. `OpExecutionModeId LocalSizeId` with `OpSpecConstant` (unknown at scan time) -> None.
    let mut w_spec = header();
    op(&mut w_spec, 17, &[1]);
    op(
        &mut w_spec,
        15,
        &[COMPUTE_MODEL, 1, u32::from_le_bytes(*b"main"), 0],
    );
    op(&mut w_spec, 331, &[1, 38, 10, 11, 12]);
    op(&mut w_spec, 21, &[2, 32, 0]);
    op(&mut w_spec, 50, &[2, 10, 16]); // OpSpecConstant
    op(&mut w_spec, 43, &[2, 11, 4]);
    op(&mut w_spec, 43, &[2, 12, 1]);
    let m_spec = Module::scan(&w_spec).unwrap();
    assert_eq!(m_spec.local_size(COMPUTE_MODEL, "main"), None);
    assert_eq!(
        check_compute_subgroup_size(
            64,
            m_spec.local_size(COMPUTE_MODEL, "main"),
            basic_ops(),
            &full_subgroup_caps()
        ),
        unsupported("subgroup size")
    );

    // 3. `BuiltIn WorkgroupSize` constant composite [8, 8, 1] overrides LocalSize.
    let mut w_ws = header();
    op(&mut w_ws, 17, &[1]);
    op(
        &mut w_ws,
        15,
        &[COMPUTE_MODEL, 1, u32::from_le_bytes(*b"main"), 0],
    );
    op(&mut w_ws, 16, &[1, 17, 1, 1, 1]);
    op(&mut w_ws, 71, &[20, 11, 25]); // BuiltIn WorkgroupSize
    op(&mut w_ws, 21, &[2, 32, 0]);
    op(&mut w_ws, 23, &[3, 2, 3]); // uvec3
    op(&mut w_ws, 43, &[2, 10, 8]);
    op(&mut w_ws, 43, &[2, 11, 1]);
    op(&mut w_ws, 44, &[3, 20, 10, 10, 11]); // OpConstantComposite [8, 8, 1]
    let m_ws = Module::scan(&w_ws).unwrap();
    assert_eq!(m_ws.local_size(COMPUTE_MODEL, "main"), Some([8, 8, 1]));
}

#[test]
fn quad_operations_in_vertex_stage_require_quad_operations_in_all_stages() {
    let caps = full_subgroup_caps();
    let restricted = SubgroupCaps {
        quad_operations_in_all_stages: false,
        ..caps
    };
    let layout = layout_of(&[], &[]);

    let quad_vertex = Shape {
        model: VERTEX_MODEL,
        capability: Some(68),
        ..Shape::default()
    };
    assert!(checked_with(&quad_vertex, &layout, &caps).is_ok());
    assert_eq!(
        checked_with(&quad_vertex, &layout, &restricted).err(),
        Some(GpuError::Unsupported("subgroup operations"))
    );

    // Fragment and compute stages keep QUAD support even when
    // `quad_operations_in_all_stages` is false.
    for model in [FRAGMENT_MODEL, COMPUTE_MODEL] {
        let quad_allowed = Shape {
            model,
            capability: Some(68),
            ..Shape::default()
        };
        assert!(checked_with(&quad_allowed, &layout, &restricted).is_ok());
    }

    // `OpGroupNonUniformQuadSwap` in a vertex shader is refused when
    // `quad_operations_in_all_stages` is false.
    let op = |words: &mut Vec<u32>, opcode: u32, operands: &[u32]| {
        words.push(((operands.len() as u32 + 1) << 16) | opcode);
        words.extend_from_slice(operands);
    };
    let mut words = build(&Shape {
        model: VERTEX_MODEL,
        capability: Some(68),
        ..Shape::default()
    });
    let base = words[3].max(100);
    let (void, fn_ty, uint, scope, val, dir, out, label) = (
        base,
        base + 1,
        base + 2,
        base + 3,
        base + 4,
        base + 5,
        base + 6,
        base + 7,
    );
    op(&mut words, 19, &[void]);
    op(&mut words, 33, &[fn_ty, void]);
    op(&mut words, 21, &[uint, 32, 0]);
    op(&mut words, 43, &[uint, scope, 3]);
    op(&mut words, 43, &[uint, val, 42]);
    op(&mut words, 43, &[uint, dir, 0]);
    op(&mut words, 54, &[void, 1, 0, fn_ty]);
    op(&mut words, 248, &[label]);
    op(&mut words, 366, &[uint, out, scope, val, dir]); // OpGroupNonUniformQuadSwap
    op(&mut words, 253, &[]);
    op(&mut words, 56, &[]);
    words[3] = base + 8;
    let quad_swap = Module::scan(&words).unwrap();
    assert_eq!(
        quad_swap.check(VERTEX_MODEL, "main", &layout, &caps),
        Ok(())
    );
    assert_eq!(
        quad_swap.check(VERTEX_MODEL, "main", &layout, &restricted),
        unsupported("subgroup operations")
    );
}

#[test]
fn demote_capability_requires_fragment_stage_and_feature() {
    let layout = layout_of(&[], &[]);
    let caps = full_subgroup_caps();
    let no_demote = SubgroupCaps {
        shader_demote_to_helper_invocation: false,
        ..caps
    };
    let frag = Shape {
        model: FRAGMENT_MODEL,
        capability: Some(5379),
        ..Shape::default()
    };
    assert!(checked_with(&frag, &layout, &caps).is_ok());
    assert_eq!(
        checked_with(&frag, &layout, &no_demote).err(),
        Some(GpuError::Unsupported("demote to helper invocation"))
    );
    for model in [VERTEX_MODEL, COMPUTE_MODEL] {
        let bad = Shape {
            model,
            capability: Some(5379),
            ..Shape::default()
        };
        assert_eq!(
            checked_with(&bad, &layout, &caps).err(),
            Some(GpuError::Unsupported("demote to helper invocation"))
        );
    }
}

#[test]
fn signed_zero_inf_nan_preserve_f32_follows_feature_flag() {
    let layout = layout_of(&[], &[]);
    let supported = SubgroupCaps {
        shader_signed_zero_inf_nan_preserve_float32: true,
        ..full_subgroup_caps()
    };
    let unsupported_caps = SubgroupCaps {
        shader_signed_zero_inf_nan_preserve_float32: false,
        shader_denorm_flush_to_zero_float32: false,
        ..full_subgroup_caps()
    };
    let mut words = build(&Shape {
        model: COMPUTE_MODEL,
        capability: Some(4466),
        ..Shape::default()
    });
    // Insert `OpExecutionMode %main SignedZeroInfNanPreserve(4461) 32` right
    // after `OpEntryPoint`.
    let mut at = 5usize;
    let mut insert_at = 5usize;
    let mut entry_id = 0u32;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xFFFF;
        if opcode == 15 {
            entry_id = words[at + 2];
            insert_at = at + count;
            break;
        }
        at += count;
    }
    assert_ne!(entry_id, 0);
    let mode_inst = [(4u32 << 16) | 16, entry_id, 4461, 32];
    words.splice(insert_at..insert_at, mode_inst);

    let scanned = Module::scan(&words).expect("scan float-controls module");
    assert!(scanned.uses_signed_zero_inf_nan_preserve_f32);
    assert_eq!(
        scanned.check(COMPUTE_MODEL, "main", &layout, &supported),
        Ok(())
    );
    assert_eq!(
        scanned.check(COMPUTE_MODEL, "main", &layout, &unsupported_caps),
        Err(GpuError::Unsupported(
            "signed zero inf nan preserve float32"
        ))
    );
}

#[test]
fn denorm_flush_to_zero_f32_follows_feature_flag() {
    let layout = layout_of(&[], &[]);
    let supported = SubgroupCaps {
        shader_denorm_flush_to_zero_float32: true,
        ..full_subgroup_caps()
    };
    let unsupported_caps = SubgroupCaps {
        shader_denorm_flush_to_zero_float32: false,
        ..full_subgroup_caps()
    };
    let mut words = build(&Shape {
        model: COMPUTE_MODEL,
        capability: Some(4465),
        ..Shape::default()
    });
    let mut at = 5usize;
    let mut insert_at = 5usize;
    let mut entry_id = 0u32;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xFFFF;
        if opcode == 15 {
            entry_id = words[at + 2];
            insert_at = at + count;
            break;
        }
        at += count;
    }
    assert_ne!(entry_id, 0);
    let mode_inst = [(4u32 << 16) | 16, entry_id, 4460, 32];
    words.splice(insert_at..insert_at, mode_inst);

    let scanned = Module::scan(&words).expect("scan denorm-ftz module");
    assert!(scanned.uses_denorm_flush_to_zero_f32);
    assert_eq!(
        scanned.check(COMPUTE_MODEL, "main", &layout, &supported),
        Ok(())
    );
    assert_eq!(
        scanned.check(COMPUTE_MODEL, "main", &layout, &unsupported_caps),
        Err(GpuError::Unsupported("denorm flush to zero float32"))
    );

    // 64-bit DenormFlushToZero does not set the 32-bit flag.
    words[insert_at + 3] = 64;
    let scanned64 = Module::scan(&words).expect("scan denorm-ftz-64 module");
    assert!(!scanned64.uses_denorm_flush_to_zero_f32);
}

#[test]
fn words_that_are_not_a_module_are_refused() {
    let malformed = Err(GpuError::InvalidArgument("malformed spir-v"));
    let good = build(&Shape::default());
    assert!(Module::scan(&good).is_ok());
    assert_eq!(Module::scan(&good[..4]), malformed);
    let mut bad = good.clone();
    bad[0] = 0x0302_2307;
    assert_eq!(Module::scan(&bad), malformed);
    // SPIR-V 1.7 is newer than Vulkan 1.3 consumes.
    let mut bad = good.clone();
    bad[1] = 0x0001_0700;
    assert_eq!(Module::scan(&bad), malformed);
    // A zero word count, and an instruction past the end.
    let mut bad = good.clone();
    bad[5] = 17;
    assert_eq!(Module::scan(&bad), malformed);
    assert_eq!(Module::scan(&good[..good.len() - 1]), malformed);
}

// ── the pipeline descriptions ───────────────────────────────────────────────

const STUB: [u32; 2] = [0x0723_0203, 0x0001_0000];

fn graphics_desc<'a>(targets: &'a [RenderTargetState]) -> GraphicsPipelineDesc<'a> {
    GraphicsPipelineDesc {
        root_signature: signature(0),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&STUB), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&STUB), "fs"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }
}

#[test]
fn the_mock_rows_run_first_in_its_order() {
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let desc = graphics_desc(&targets);
    assert_eq!(check_graphics(&desc), Ok(()));
    let swapped = GraphicsPipelineDesc {
        vertex: desc.fragment,
        ..desc
    };
    assert_eq!(
        check_graphics(&swapped),
        invalid("graphics pipeline stages")
    );
    let empty = GraphicsPipelineDesc {
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&[]), "fs"),
        sample_count: 3,
        ..desc
    };
    assert_eq!(check_graphics(&empty), invalid("empty shader"));
    let samples = GraphicsPipelineDesc {
        sample_count: 3,
        render_targets: &[],
        ..desc
    };
    assert_eq!(
        check_graphics(&samples),
        invalid("unsupported sample count")
    );
    let bare = GraphicsPipelineDesc {
        render_targets: &[],
        ..desc
    };
    assert_eq!(check_graphics(&bare), Ok(()));
    let not_depth = GraphicsPipelineDesc {
        depth_format: Some(Format::R32Float),
        ..desc
    };
    assert_eq!(
        check_graphics(&not_depth),
        invalid("depth format is not depth")
    );

    let shader = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&STUB), "cs");
    let compute = ComputePipelineDesc::new(signature(0), shader);
    assert_eq!(check_compute(&compute), Ok(()));
    assert_eq!(
        check_compute(&compute.with_subgroup_size(0)),
        invalid("subgroup size")
    );
    assert_eq!(
        check_compute(&compute.with_subgroup_size(3)),
        invalid("subgroup size")
    );
    assert_eq!(check_compute(&compute.with_subgroup_size(64)), Ok(()));
    let wrong = ComputePipelineDesc {
        shader: ShaderDesc {
            stage: ShaderStage::Vertex,
            ..shader
        },
        ..compute
    };
    assert_eq!(check_compute(&wrong), invalid("compute pipeline stage"));
    let empty = ComputePipelineDesc {
        shader: ShaderDesc {
            code: ShaderCode::Spirv(&[]),
            ..shader
        },
        ..compute
    };
    assert_eq!(check_compute(&empty), invalid("empty shader"));
    // DXIL is refused once the mock's rows pass.
    let dxil = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Dxil(b"DXBC"), "cs");
    assert_eq!(spirv(&dxil), unsupported("dxil shader on VkHost"));
    assert_eq!(spirv(&shader), Ok(&STUB[..]));
}

fn caps() -> GraphicsCaps {
    GraphicsCaps {
        max_color_attachments: 8,
        max_vertex_attributes: 16,
        max_vertex_bindings: 16,
        max_vertex_offset: 2047,
        color_samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        depth_samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        stencil_samples: vk::SampleCountFlags::TYPE_1,
        no_attachments_samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        depth_clamp: true,
        fill_mode_non_solid: true,
        independent_blend: true,
        depth_bounds: true,
        conservative_rasterization: true,
        conservative_point_and_line_rasterization: true,
        fragment_shader_barycentric: true,
        barycentric_tri_strip_independent: false,
        shader_clip_distance: true,
        shader_cull_distance: true,
        max_clip_distances: 8,
        max_cull_distances: 8,
        max_combined_clip_and_cull_distances: 8,
        shader_output_layer: true,
        shader_output_viewport_index: true,
        multi_viewport: true,
        large_points: true,
        point_size_range: [1.0, 64.0],
        depth_bias_clamp: true,
        dual_src_blend: true,
        max_fragment_dual_src_attachments: 1,
        geometry_shader: true,
        constant_alpha_color_blend_factors: true,
    }
}

/// Every colour format renders and blends except `R32Uint`, which renders
/// only; depth formats are depth attachments.
fn features(format: vk::Format) -> vk::FormatFeatureFlags {
    use vk::FormatFeatureFlags as F;
    match format {
        vk::Format::R32_UINT => F::COLOR_ATTACHMENT,
        vk::Format::D16_UNORM
        | vk::Format::D32_SFLOAT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => F::DEPTH_STENCIL_ATTACHMENT,
        vk::Format::R8_UNORM => F::empty(),
        _ => F::COLOR_ATTACHMENT | F::COLOR_ATTACHMENT_BLEND,
    }
}

#[test]
fn the_fixed_function_state_maps_to_vulkan() {
    let targets = [
        RenderTargetState::new(Format::B8G8R8A8UnormSrgb).with_blend(BlendState::alpha()),
        RenderTargetState::new(Format::R32Uint),
    ];
    let vertices = [
        VertexElement::new(1, 2, 12, VertexFormat::Float32x2),
        VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(2, 2, 0, VertexFormat::Uint32),
    ];
    let desc = GraphicsPipelineDesc {
        vertices: &vertices,
        topology: PrimitiveTopology::TriangleStrip,
        depth_format: Some(Format::D24UnormS8Uint),
        depth: DepthState::default(),
        ..graphics_desc(&targets)
    };
    let state = graphics_state(&desc, &caps(), features).unwrap();
    assert_eq!(state.bindings, vec![0, 2]);
    assert_eq!(state.attributes[0].format, vk::Format::R32G32_SFLOAT);
    assert_eq!(
        (state.attributes[0].binding, state.attributes[0].offset),
        (2, 12)
    );
    assert_eq!(state.attributes[2].format, vk::Format::R32_UINT);
    assert_eq!(state.topology, vk::PrimitiveTopology::TRIANGLE_STRIP);
    assert_eq!(state.targets[0].format, vk::Format::B8G8R8A8_SRGB);
    assert_eq!(
        state.targets[0].blend,
        Some(VulkanBlend {
            src_color: vk::BlendFactor::SRC_ALPHA,
            dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::SRC_ALPHA,
            dst_alpha: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            alpha_op: vk::BlendOp::ADD,
        })
    );
    assert_eq!(state.targets[1].blend, None);
    assert_eq!(state.depth_format, vk::Format::D24_UNORM_S8_UINT);
    assert_eq!(state.stencil_format, vk::Format::D24_UNORM_S8_UINT);
    assert!(state.depth_test && state.depth_write);
    assert_eq!(state.depth_compare, vk::CompareOp::LESS_OR_EQUAL);
    assert_eq!(state.polygon_mode, vk::PolygonMode::FILL);
    assert_eq!(state.cull_mode, vk::CullModeFlags::NONE);
    assert_eq!(state.front_face, vk::FrontFace::CLOCKWISE);
    // D3D12 clips depth by default; clamping is off.
    assert!(!state.depth_clamp);
    assert_eq!(state.samples, vk::SampleCountFlags::TYPE_1);

    let depth_only = GraphicsPipelineDesc {
        render_targets: &[],
        depth_format: Some(Format::D32Float),
        raster: RasterState {
            fill: FillMode::Wireframe,
            depth_clip: false,
            ..RasterState::default()
        },
        sample_count: 4,
        ..graphics_desc(&[])
    };
    let state = graphics_state(&depth_only, &caps(), features).unwrap();
    assert_eq!(state.stencil_format, vk::Format::UNDEFINED);
    assert_eq!(state.polygon_mode, vk::PolygonMode::LINE);
    assert!(state.depth_clamp);
    assert_eq!(state.samples, vk::SampleCountFlags::TYPE_4);
}

/// #174: only a pipeline that reads a vertex binding has a dynamic vertex
/// stride. Its draws bind every slot it reads with `vkCmdBindVertexBuffers2`;
/// a pipeline with no vertex input binds nothing, and a dynamic stride made
/// each of its draws invalid (`VUID-vkCmdDrawIndexed-pStrides-04913`, found by
/// the portable conformance suite's vertex-less pipelines on the device).
#[test]
fn only_a_pipeline_that_reads_vertices_has_a_dynamic_stride() {
    use vk::DynamicState as D;
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let none = graphics_state(&graphics_desc(&rgba), &caps(), features).unwrap();
    assert!(none.bindings.is_empty());
    assert_eq!(
        graphics_dynamic_states(&none),
        [D::VIEWPORT_WITH_COUNT, D::SCISSOR_WITH_COUNT]
    );

    let vertices = [VertexElement::new(0, 3, 0, VertexFormat::Float32x3)];
    let desc = GraphicsPipelineDesc {
        vertices: &vertices,
        ..graphics_desc(&rgba)
    };
    let read = graphics_state(&desc, &caps(), features).unwrap();
    assert_eq!(read.bindings, vec![3]);
    assert_eq!(
        graphics_dynamic_states(&read),
        [
            D::VIEWPORT_WITH_COUNT,
            D::SCISSOR_WITH_COUNT,
            D::VERTEX_INPUT_BINDING_STRIDE
        ]
    );
}

/// A stencil state maps to `stencilTestEnable`, `front` and `back`: every one
/// of the eight ops and the eight compares reaches the right Vulkan value in
/// every op slot of both faces (front and back carry different values, so a
/// swap or a shared face fails), both masks arrive whole, the reference is
/// left to dynamic state, and no stencil leaves the depth state as it was.
#[test]
fn a_stencil_state_maps_to_vulkan_face_by_face() {
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let with = |depth: DepthState, format| {
        graphics_state(
            &GraphicsPipelineDesc {
                depth_format: Some(format),
                depth,
                ..graphics_desc(&rgba)
            },
            &caps(),
            features,
        )
        .unwrap()
    };

    let ops = [
        (StencilOp::Keep, vk::StencilOp::KEEP),
        (StencilOp::Zero, vk::StencilOp::ZERO),
        (StencilOp::Replace, vk::StencilOp::REPLACE),
        (
            StencilOp::IncrementClamp,
            vk::StencilOp::INCREMENT_AND_CLAMP,
        ),
        (
            StencilOp::DecrementClamp,
            vk::StencilOp::DECREMENT_AND_CLAMP,
        ),
        (StencilOp::Invert, vk::StencilOp::INVERT),
        (StencilOp::IncrementWrap, vk::StencilOp::INCREMENT_AND_WRAP),
        (StencilOp::DecrementWrap, vk::StencilOp::DECREMENT_AND_WRAP),
    ];
    let compares = [
        (CompareOp::Never, vk::CompareOp::NEVER),
        (CompareOp::Less, vk::CompareOp::LESS),
        (CompareOp::Equal, vk::CompareOp::EQUAL),
        (CompareOp::LessEqual, vk::CompareOp::LESS_OR_EQUAL),
        (CompareOp::Greater, vk::CompareOp::GREATER),
        (CompareOp::NotEqual, vk::CompareOp::NOT_EQUAL),
        (CompareOp::GreaterEqual, vk::CompareOp::GREATER_OR_EQUAL),
        (CompareOp::Always, vk::CompareOp::ALWAYS),
    ];
    // Slide the op and compare tables against each other so each of the
    // eight values appears in each slot, and give the back face the table
    // shifted by a different amount than the front's.
    for shift in 0..8 {
        let at = |table: usize, slot: usize, back: usize| (table + slot * 3 + back * 5 + shift) % 8;
        let face = |back: usize| {
            let compare = compares[at(0, 0, back)];
            let fail = ops[at(1, 1, back)];
            let pass = ops[at(2, 2, back)];
            let depth_fail = ops[at(3, 3, back)];
            (
                StencilFaceState::keep()
                    .with_compare(compare.0)
                    .with_fail(fail.0)
                    .with_pass(pass.0)
                    .with_depth_fail(depth_fail.0),
                compare.1,
                fail.1,
                pass.1,
                depth_fail.1,
            )
        };
        let (front, f_compare, f_fail, f_pass, f_depth_fail) = face(0);
        let (back, b_compare, b_fail, b_pass, b_depth_fail) = face(1);
        assert_ne!(front, back);
        let masks = (0x0f | shift as u8, 0xf0 ^ shift as u8);
        let state = StencilState::new(front)
            .with_faces(front, back)
            .with_masks(masks.0, masks.1);
        for format in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
            let mapped = with(DepthState::disabled().with_stencil(state), format);
            let info = depth_stencil_info(&mapped);
            assert_eq!(info.stencil_test_enable, vk::TRUE);
            let expected = |compare, fail, pass, depth_fail| vk::StencilOpState {
                fail_op: fail,
                pass_op: pass,
                depth_fail_op: depth_fail,
                compare_op: compare,
                compare_mask: u32::from(masks.0),
                write_mask: u32::from(masks.1),
                reference: 0,
            };
            let front_state = expected(f_compare, f_fail, f_pass, f_depth_fail);
            let back_state = expected(b_compare, b_fail, b_pass, b_depth_fail);
            for (got, want) in [(info.front, front_state), (info.back, back_state)] {
                assert_eq!(
                    (
                        got.fail_op,
                        got.pass_op,
                        got.depth_fail_op,
                        got.compare_op,
                        got.compare_mask,
                        got.write_mask,
                        got.reference
                    ),
                    (
                        want.fail_op,
                        want.pass_op,
                        want.depth_fail_op,
                        want.compare_op,
                        want.compare_mask,
                        want.write_mask,
                        want.reference
                    ),
                    "shift {shift}"
                );
            }
        }
    }

    // All eight ops in each of the three op slots and all eight compares,
    // on both faces, each against its own expected Vulkan value.
    for (index, (op, expected)) in ops.into_iter().enumerate() {
        let (compare, expected_compare) = compares[index];
        let face = StencilFaceState::keep()
            .with_compare(compare)
            .with_fail(op)
            .with_pass(op)
            .with_depth_fail(op);
        let mapped = with(
            DepthState::disabled().with_stencil(StencilState::new(face)),
            Format::D32FloatS8Uint,
        );
        let stencil = mapped.stencil.unwrap();
        for face in [stencil.front, stencil.back] {
            assert_eq!(
                (face.compare, face.fail, face.pass, face.depth_fail),
                (expected_compare, expected, expected, expected)
            );
        }
    }

    // No stencil: not enabled, both faces zeroed, the depth test as given,
    // for a depth-only format and for a stencil one.
    for format in [Format::D32Float, Format::D32FloatS8Uint] {
        let mapped = with(DepthState::default(), format);
        assert_eq!(mapped.stencil, None);
        let info = depth_stencil_info(&mapped);
        assert_eq!(info.stencil_test_enable, vk::FALSE);
        assert_eq!(info.depth_test_enable, vk::TRUE);
        assert_eq!(info.depth_compare_op, vk::CompareOp::LESS_OR_EQUAL);
        for face in [info.front, info.back] {
            assert_eq!(face.compare_op, vk::CompareOp::NEVER);
            assert_eq!(
                (face.compare_mask, face.write_mask, face.reference),
                (0, 0, 0)
            );
        }
    }
    // The stencil leaves the depth test alone.
    let both = with(
        DepthState::default().with_stencil(StencilState::default()),
        Format::D24UnormS8Uint,
    );
    let info = depth_stencil_info(&both);
    assert_eq!(
        (
            info.depth_test_enable,
            info.depth_write_enable,
            info.depth_compare_op
        ),
        (vk::TRUE, vk::TRUE, vk::CompareOp::LESS_OR_EQUAL)
    );
    // The stencil is part of the state a variant is built from.
    assert_ne!(both, with(DepthState::default(), Format::D24UnormS8Uint));
}

/// The reference is dynamic state on a pipeline with a stencil test and on no
/// other: a pipeline without stencil is created with exactly the dynamic
/// states it had, and one with it adds `STENCIL_REFERENCE` after them, with
/// or without vertex strides.
#[test]
fn only_a_stencil_pipeline_has_a_dynamic_stencil_reference() {
    use vk::DynamicState as D;
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let vertices = [VertexElement::new(0, 3, 0, VertexFormat::Float32x3)];
    let stencil = DepthState::disabled().with_stencil(StencilState::default());
    let state = |vertices: &[VertexElement], depth: DepthState| {
        graphics_state(
            &GraphicsPipelineDesc {
                vertices,
                depth_format: Some(Format::D32FloatS8Uint),
                depth,
                ..graphics_desc(&rgba)
            },
            &caps(),
            features,
        )
        .unwrap()
    };
    let counts = [D::VIEWPORT_WITH_COUNT, D::SCISSOR_WITH_COUNT];
    let strides = [
        D::VIEWPORT_WITH_COUNT,
        D::SCISSOR_WITH_COUNT,
        D::VERTEX_INPUT_BINDING_STRIDE,
    ];
    assert_eq!(
        graphics_dynamic_states(&state(&[], DepthState::disabled())),
        counts
    );
    assert_eq!(
        graphics_dynamic_states(&state(&vertices, DepthState::default())),
        strides
    );
    assert_eq!(
        graphics_dynamic_states(&state(&[], stencil)),
        [counts[0], counts[1], D::STENCIL_REFERENCE]
    );
    assert_eq!(
        graphics_dynamic_states(&state(&vertices, stencil)),
        [strides[0], strides[1], strides[2], D::STENCIL_REFERENCE]
    );
}

/// The depth bounds range is dynamic state on a pipeline with a bounds test
/// and on no other, like the stencil reference: after the base states, with
/// or without vertex strides, and beside a stencil reference when both
/// tests run.
#[test]
fn only_a_depth_bounds_pipeline_has_a_dynamic_depth_bounds_range() {
    use vk::DynamicState as D;
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let vertices = [VertexElement::new(0, 3, 0, VertexFormat::Float32x3)];
    let bounded = DepthState::disabled().with_depth_bounds_test(true);
    let both = bounded.with_stencil(StencilState::default());
    let state = |vertices: &[VertexElement], depth: DepthState| {
        graphics_state(
            &GraphicsPipelineDesc {
                vertices,
                depth_format: Some(Format::D32FloatS8Uint),
                depth,
                ..graphics_desc(&rgba)
            },
            &caps(),
            features,
        )
        .unwrap()
    };
    let counts = [D::VIEWPORT_WITH_COUNT, D::SCISSOR_WITH_COUNT];
    let strides = [
        D::VIEWPORT_WITH_COUNT,
        D::SCISSOR_WITH_COUNT,
        D::VERTEX_INPUT_BINDING_STRIDE,
    ];
    assert_eq!(
        graphics_dynamic_states(&state(&[], bounded)),
        [counts[0], counts[1], D::DEPTH_BOUNDS]
    );
    assert_eq!(
        graphics_dynamic_states(&state(&vertices, bounded)),
        [strides[0], strides[1], strides[2], D::DEPTH_BOUNDS]
    );
    assert_eq!(
        graphics_dynamic_states(&state(&[], both)),
        [counts[0], counts[1], D::STENCIL_REFERENCE, D::DEPTH_BOUNDS]
    );
    assert_eq!(
        graphics_dynamic_states(&state(&vertices, both)),
        [
            strides[0],
            strides[1],
            strides[2],
            D::STENCIL_REFERENCE,
            D::DEPTH_BOUNDS
        ]
    );
}

/// (#360) A depth bounds test maps to `depthBoundsTestEnable` with the
/// whole static range, needs a depth attachment by `MockHost`'s row and
/// the core feature by the device's; conservative rasterization maps to
/// the overestimate chain, needs the extension (and the point/line
/// property off triangles), and any other mode is refused by name.
#[test]
fn depth_bounds_and_conservative_raster_map_and_refuse_by_name() {
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let bounded = DepthState::default().with_depth_bounds_test(true);
    let conservative =
        RasterState::default().with_conservative_raster(ConservativeRaster::Overestimate);
    let desc = |depth_format: Option<Format>, depth: DepthState, raster: RasterState| {
        GraphicsPipelineDesc {
            depth_format,
            depth,
            raster,
            ..graphics_desc(&rgba)
        }
    };

    // The attachment row: none is refused by name, depth-only and combined
    // formats pass, and the off state passes everywhere.
    let refused = Err(GpuError::InvalidArgument(
        "depth bounds without a depth format",
    ));
    assert_eq!(
        check_graphics(&desc(None, bounded, RasterState::default())),
        refused
    );
    for format in [
        Some(Format::D16Unorm),
        Some(Format::D32Float),
        Some(Format::D24UnormS8Uint),
    ] {
        assert_eq!(
            check_graphics(&desc(format, bounded, RasterState::default())),
            Ok(()),
            "{format:?}"
        );
    }
    assert_eq!(
        check_graphics(&desc(None, DepthState::default(), RasterState::default())),
        Ok(())
    );

    // The mapping: enable on, static range the whole [0, 1] the dynamic
    // range replaces per draw.
    let mapped = graphics_state(
        &desc(Some(Format::D32Float), bounded, conservative),
        &caps(),
        features,
    )
    .unwrap();
    assert!(mapped.depth_bounds_test);
    assert!(mapped.conservative_overestimate);
    let info = depth_stencil_info(&mapped);
    assert_eq!(
        (
            info.depth_bounds_test_enable,
            info.min_depth_bounds,
            info.max_depth_bounds
        ),
        (vk::TRUE, 0.0, 1.0)
    );
    let plain = graphics_state(
        &desc(
            Some(Format::D32Float),
            DepthState::default(),
            RasterState::default(),
        ),
        &caps(),
        features,
    )
    .unwrap();
    assert!(!plain.depth_bounds_test);
    assert!(!plain.conservative_overestimate);
    assert_eq!(
        depth_stencil_info(&plain).depth_bounds_test_enable,
        vk::FALSE
    );
    assert!(conservative_info(&plain).is_none());
    let chain = conservative_info(&mapped).expect("the overestimate chain");
    assert_eq!(
        chain.conservative_rasterization_mode,
        vk::ConservativeRasterizationModeEXT::OVERESTIMATE
    );
    assert_eq!(chain.extra_primitive_overestimation_size, 0.0);

    // The device rows: no core feature, no bounds pipeline; no extension,
    // no conservative pipeline; the bounds refusal precedes the raster's.
    let no_bounds = GraphicsCaps {
        depth_bounds: false,
        ..caps()
    };
    assert_eq!(
        graphics_state(
            &desc(Some(Format::D32Float), bounded, RasterState::default()),
            &no_bounds,
            features,
        ),
        Err(GpuError::Unsupported("depth bounds"))
    );
    let no_conservative = GraphicsCaps {
        conservative_rasterization: false,
        ..caps()
    };
    assert_eq!(
        graphics_state(
            &desc(Some(Format::D32Float), DepthState::default(), conservative),
            &no_conservative,
            features,
        ),
        Err(GpuError::Unsupported("conservative rasterization"))
    );
    let neither = GraphicsCaps {
        depth_bounds: false,
        conservative_rasterization: false,
        ..caps()
    };
    assert_eq!(
        graphics_state(
            &desc(Some(Format::D32Float), bounded, conservative),
            &neither,
            features,
        ),
        Err(GpuError::Unsupported("depth bounds"))
    );

    // Off triangles the point/line property decides; triangles always may.
    let no_point_line = GraphicsCaps {
        conservative_point_and_line_rasterization: false,
        ..caps()
    };
    for topology in [PrimitiveTopology::PointList, PrimitiveTopology::LineList] {
        let lined = GraphicsPipelineDesc {
            topology,
            ..desc(Some(Format::D32Float), DepthState::default(), conservative)
        };
        assert_eq!(
            graphics_state(&lined, &no_point_line, features),
            Err(GpuError::Unsupported("conservative rasterization")),
            "{topology:?}"
        );
        assert!(
            graphics_state(&lined, &caps(), features).is_ok(),
            "{topology:?}"
        );
    }
    assert!(graphics_state(
        &desc(Some(Format::D32Float), DepthState::default(), conservative),
        &no_point_line,
        features,
    )
    .is_ok());
}

/// A stencil state needs a stencil plane, by `MockHost`'s row, before any
/// device row; a stencil format the device does not take is its own named
/// refusal, and the stencil sample limit applies.
#[test]
fn a_stencil_state_is_refused_without_a_stencil_plane_by_name() {
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let stencil = DepthState::default().with_stencil(StencilState::default());
    let refused = Err(GpuError::InvalidArgument(
        "stencil state without a stencil format",
    ));
    for depth_format in [None, Some(Format::D16Unorm), Some(Format::D32Float)] {
        let desc = GraphicsPipelineDesc {
            depth_format,
            depth: stencil,
            ..graphics_desc(&rgba)
        };
        assert_eq!(check_graphics(&desc), refused, "{depth_format:?}");
        // The same state without a stencil test passes the same rows.
        let plain = GraphicsPipelineDesc {
            depth: DepthState::default(),
            ..desc
        };
        assert_eq!(check_graphics(&plain), Ok(()), "{depth_format:?}");
    }
    for depth_format in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
        let desc = GraphicsPipelineDesc {
            depth_format: Some(depth_format),
            depth: stencil,
            ..graphics_desc(&rgba)
        };
        assert_eq!(check_graphics(&desc), Ok(()));
        // A stencil format the device cannot attach is the depth refusal.
        assert_eq!(
            graphics_state(&desc, &caps(), |format| match format {
                vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
                    vk::FormatFeatureFlags::empty()
                }
                other => features(other),
            })
            .unwrap_err(),
            GpuError::Unsupported("depth format")
        );
        // The device's stencil sample limit applies to the stencil plane.
        let samples = GraphicsPipelineDesc {
            sample_count: 4,
            ..desc
        };
        assert_eq!(
            graphics_state(&samples, &caps(), features).unwrap_err(),
            GpuError::Unsupported("sample count")
        );
    }
    // The depth-format row still comes first.
    let colour = GraphicsPipelineDesc {
        depth_format: Some(Format::R8G8B8A8Unorm),
        depth: stencil,
        ..graphics_desc(&rgba)
    };
    assert_eq!(
        check_graphics(&colour),
        Err(GpuError::InvalidArgument("depth format is not depth"))
    );
}

#[test]
fn what_the_device_cannot_take_is_refused_by_name() {
    let rgba = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = graphics_desc(&rgba);
    let refuse = |desc: &GraphicsPipelineDesc<'_>, caps: GraphicsCaps| {
        graphics_state(desc, &caps, features).unwrap_err()
    };

    let duplicate = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32),
        VertexElement::new(0, 1, 0, VertexFormat::Float32),
    ];
    let desc = GraphicsPipelineDesc {
        vertices: &duplicate,
        ..base
    };
    assert_eq!(
        refuse(&desc, caps()),
        GpuError::InvalidArgument("duplicate vertex location")
    );
    for element in [
        VertexElement::new(16, 0, 0, VertexFormat::Float32),
        VertexElement::new(0, 16, 0, VertexFormat::Float32),
        VertexElement::new(0, 0, 2048, VertexFormat::Float32),
    ] {
        let vertices = [element];
        let desc = GraphicsPipelineDesc {
            vertices: &vertices,
            ..base
        };
        assert_eq!(
            refuse(&desc, caps()),
            GpuError::Unsupported("vertex element limits")
        );
    }
    let nine = [RenderTargetState::new(Format::R8G8B8A8Unorm); 9];
    assert_eq!(
        refuse(&graphics_desc(&nine), caps()),
        GpuError::Unsupported("render target count")
    );
    for format in [Format::R8Unorm, Format::D32Float] {
        let targets = [RenderTargetState::new(format)];
        assert_eq!(
            refuse(&graphics_desc(&targets), caps()),
            GpuError::Unsupported("render target format")
        );
    }
    let blended = [RenderTargetState::new(Format::R32Uint).with_blend(BlendState::alpha())];
    assert_eq!(
        refuse(&graphics_desc(&blended), caps()),
        GpuError::Unsupported("render target blend")
    );
    let eight = GraphicsPipelineDesc {
        sample_count: 8,
        ..base
    };
    assert_eq!(
        refuse(&eight, caps()),
        GpuError::Unsupported("sample count")
    );
    // Four samples render colour and depth, but not stencil, here.
    let stencil = GraphicsPipelineDesc {
        sample_count: 4,
        depth_format: Some(Format::D32FloatS8Uint),
        ..base
    };
    assert_eq!(
        refuse(&stencil, caps()),
        GpuError::Unsupported("sample count")
    );
    let different = [
        RenderTargetState::new(Format::R8G8B8A8Unorm),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::separate(
            BlendFactor::One,
            BlendFactor::One,
            BlendOp::Max,
            BlendFactor::One,
            BlendFactor::One,
            BlendOp::Max,
        )),
    ];
    let shared = GraphicsCaps {
        independent_blend: false,
        ..caps()
    };
    assert_eq!(
        refuse(&graphics_desc(&different), shared),
        GpuError::Unsupported("independent blend")
    );
    let same = [RenderTargetState::new(Format::R8G8B8A8Unorm); 2];
    assert!(graphics_state(&graphics_desc(&same), &shared, features).is_ok());
    let no_depth = |format| match format {
        vk::Format::D16_UNORM => vk::FormatFeatureFlags::empty(),
        other => features(other),
    };
    let desc = GraphicsPipelineDesc {
        depth_format: Some(Format::D16Unorm),
        ..base
    };
    assert_eq!(
        graphics_state(&desc, &caps(), no_depth).unwrap_err(),
        GpuError::Unsupported("depth format")
    );
    let wireframe = GraphicsPipelineDesc {
        raster: RasterState {
            fill: FillMode::Wireframe,
            ..RasterState::default()
        },
        ..base
    };
    let solid_only = GraphicsCaps {
        fill_mode_non_solid: false,
        ..caps()
    };
    assert_eq!(
        refuse(&wireframe, solid_only),
        GpuError::Unsupported("wireframe fill")
    );
    let unclipped = GraphicsPipelineDesc {
        raster: RasterState {
            depth_clip: false,
            ..RasterState::default()
        },
        ..base
    };
    let no_clamp = GraphicsCaps {
        depth_clamp: false,
        ..caps()
    };
    assert_eq!(
        refuse(&unclipped, no_clamp),
        GpuError::Unsupported("depth clamp")
    );
}

/// RFC 0011 section 3.1: an integer target never blends, even where the
/// device claims the blend feature for the format (this fixture does), and
/// the two float-class formats blend where it is reported. The three map to
/// their exact Vulkan format.
#[test]
fn an_integer_target_never_blends_and_the_new_formats_map_exactly() {
    for format in [Format::R8Uint, Format::R16Uint, Format::R32Uint] {
        // The fixture reports blend for `R8_UINT`; the rule is D3D12's.
        let blended = [RenderTargetState::new(format).with_blend(BlendState::alpha())];
        assert_eq!(
            graphics_state(&graphics_desc(&blended), &caps(), |_| {
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
            })
            .unwrap_err(),
            GpuError::Unsupported("render target blend"),
            "{format:?}"
        );
        let plain = [RenderTargetState::new(format)];
        assert!(graphics_state(&graphics_desc(&plain), &caps(), features).is_ok());
    }
    for (format, vulkan) in [
        (Format::R32G32Float, vk::Format::R32G32_SFLOAT),
        (Format::R16G16Unorm, vk::Format::R16G16_UNORM),
        (Format::R16Uint, vk::Format::R16_UINT),
        (Format::R8Uint, vk::Format::R8_UINT),
    ] {
        let targets = [RenderTargetState::new(format)];
        let state = graphics_state(&graphics_desc(&targets), &caps(), features).unwrap();
        assert_eq!(state.targets[0].format, vulkan, "{format:?}");
    }
    for format in [Format::R32G32Float, Format::R16G16Unorm] {
        let blended = [RenderTargetState::new(format).with_blend(BlendState::alpha())];
        let state = graphics_state(&graphics_desc(&blended), &caps(), features).unwrap();
        assert!(state.targets[0].blend.is_some(), "{format:?}");
        // Without the device's blend feature the format refuses it, as ever.
        assert_eq!(
            graphics_state(&graphics_desc(&blended), &caps(), |_| {
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
            })
            .unwrap_err(),
            GpuError::Unsupported("render target blend")
        );
    }
    // A format the device cannot render to is its own refusal, not a
    // substitute: no other Vulkan format is tried.
    let targets = [RenderTargetState::new(Format::R16G16Unorm)];
    assert_eq!(
        graphics_state(&graphics_desc(&targets), &caps(), |_| {
            vk::FormatFeatureFlags::empty()
        })
        .unwrap_err(),
        GpuError::Unsupported("render target format")
    );
}

#[test]
fn separate_alpha_blend_maps_to_vulkan_and_enforces_independent_blend() {
    let blend = BlendState::separate(
        BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
        BlendFactor::One,
        BlendFactor::Zero,
        BlendOp::Subtract,
    );
    let targets = [
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(blend),
        RenderTargetState::new(Format::R8G8B8A8Unorm),
    ];
    let state = graphics_state(&graphics_desc(&targets), &caps(), features).unwrap();
    let expected = VulkanBlend {
        src_color: vk::BlendFactor::SRC_ALPHA,
        dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_op: vk::BlendOp::ADD,
        src_alpha: vk::BlendFactor::ONE,
        dst_alpha: vk::BlendFactor::ZERO,
        alpha_op: vk::BlendOp::SUBTRACT,
    };
    assert_eq!(state.targets[0].blend, Some(expected));
    assert_eq!(state.targets[1].blend, None);

    let attachment = color_blend_attachment(state.targets[0].blend, state.targets[0].write_mask);
    assert_eq!(attachment.blend_enable, vk::TRUE);
    assert_eq!(
        attachment.src_color_blend_factor,
        vk::BlendFactor::SRC_ALPHA
    );
    assert_eq!(
        attachment.dst_color_blend_factor,
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA
    );
    assert_eq!(attachment.color_blend_op, vk::BlendOp::ADD);
    assert_eq!(attachment.src_alpha_blend_factor, vk::BlendFactor::ONE);
    assert_eq!(attachment.dst_alpha_blend_factor, vk::BlendFactor::ZERO);
    assert_eq!(attachment.alpha_blend_op, vk::BlendOp::SUBTRACT);
    assert_eq!(
        color_blend_attachment(None, vk::ColorComponentFlags::RGBA).blend_enable,
        vk::FALSE
    );

    // Targets that share colour factors/op but differ only in alpha still
    // require `independent_blend`.
    let diff_alpha = [
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::separate(
            BlendFactor::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::One,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
        )),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::separate(
            BlendFactor::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::Zero,
            BlendFactor::One,
            BlendOp::ReverseSubtract,
        )),
    ];
    let shared = GraphicsCaps {
        independent_blend: false,
        ..caps()
    };
    assert_eq!(
        graphics_state(&graphics_desc(&diff_alpha), &shared, features).unwrap_err(),
        GpuError::Unsupported("independent blend")
    );
    assert!(graphics_state(&graphics_desc(&diff_alpha), &caps(), features).is_ok());

    // An integer target still refuses blending when separate alpha is set.
    let int_target = [RenderTargetState::new(Format::R32Uint).with_blend(blend)];
    assert_eq!(
        graphics_state(&graphics_desc(&int_target), &caps(), features).unwrap_err(),
        GpuError::Unsupported("render target blend")
    );

    // Every neutral BlendFactor and BlendOp variant maps cleanly in both slots.
    let all_factors = [
        BlendFactor::Zero,
        BlendFactor::One,
        BlendFactor::SrcColor,
        BlendFactor::OneMinusSrcColor,
        BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha,
        BlendFactor::DstColor,
        BlendFactor::OneMinusDstColor,
    ];
    let all_ops = [
        BlendOp::Add,
        BlendOp::Subtract,
        BlendOp::ReverseSubtract,
        BlendOp::Min,
        BlendOp::Max,
    ];
    for (&src_alpha, &alpha_op) in all_factors.iter().zip(all_ops.iter().cycle()) {
        let state = graphics_state(
            &graphics_desc(&[RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(
                BlendState::separate(
                    BlendFactor::One,
                    BlendFactor::Zero,
                    BlendOp::Add,
                    src_alpha,
                    src_alpha,
                    alpha_op,
                ),
            )]),
            &caps(),
            features,
        )
        .unwrap();
        let attachment =
            color_blend_attachment(state.targets[0].blend, state.targets[0].write_mask);
        assert_eq!(attachment.blend_enable, vk::TRUE);
    }
}

/// The colour write mask maps bit for bit to `colorWriteMask`, an empty mask
/// is a valid attachment state that writes nothing, no mask is the four
/// components every attachment had before the field existed, and (Vulkan,
/// without `independentBlend`) targets that differ only in their mask are the
/// `"independent blend"` refusal.
#[test]
fn the_write_mask_maps_to_vulkan_and_enforces_independent_blend() {
    use gantry_host_api::pipeline::ColorWriteMask as M;
    let channels = [
        (M::RED, vk::ColorComponentFlags::R),
        (M::GREEN, vk::ColorComponentFlags::G),
        (M::BLUE, vk::ColorComponentFlags::B),
        (M::ALPHA, vk::ColorComponentFlags::A),
    ];
    // Every one of the sixteen masks, blended and not, reaches the Vulkan
    // attachment as exactly its channels.
    for bits in 0..=15u8 {
        let mask = M::from_bits(bits).unwrap();
        let expected = channels
            .iter()
            .filter(|(channel, _)| mask.contains(*channel))
            .fold(vk::ColorComponentFlags::empty(), |all, (_, flag)| {
                all | *flag
            });
        for blend in [BlendState::replace(), BlendState::alpha()] {
            let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)
                .with_blend(blend)
                .with_write_mask(mask)];
            let state = graphics_state(&graphics_desc(&targets), &caps(), features).unwrap();
            assert_eq!(state.targets[0].write_mask, expected, "{bits:#06b}");
            let attachment =
                color_blend_attachment(state.targets[0].blend, state.targets[0].write_mask);
            assert_eq!(attachment.color_write_mask, expected, "{bits:#06b}");
            assert_eq!(attachment.blend_enable == vk::TRUE, blend.enabled);
        }
    }
    assert_eq!(
        color_blend_attachment(None, vk::ColorComponentFlags::empty()).color_write_mask,
        vk::ColorComponentFlags::empty()
    );

    // No mask is RGBA, in every format class.
    for format in [
        Format::R8G8B8A8Unorm,
        Format::B8G8R8A8UnormSrgb,
        Format::R32Uint,
        Format::R16G16Unorm,
    ] {
        let targets = [RenderTargetState::new(format)];
        let state = graphics_state(&graphics_desc(&targets), &caps(), features).unwrap();
        assert_eq!(state.targets[0].write_mask, vk::ColorComponentFlags::RGBA);
    }
    // An integer target takes a mask like any other (it never blends).
    let integer = [RenderTargetState::new(Format::R32Uint).with_write_mask(M::GREEN | M::ALPHA)];
    let state = graphics_state(&graphics_desc(&integer), &caps(), features).unwrap();
    assert_eq!(
        state.targets[0].write_mask,
        vk::ColorComponentFlags::G | vk::ColorComponentFlags::A
    );

    // The mask is part of the state a variant is built from.
    let plain = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let masked = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(M::RED)];
    assert_ne!(
        graphics_state(&graphics_desc(&plain), &caps(), features).unwrap(),
        graphics_state(&graphics_desc(&masked), &caps(), features).unwrap()
    );

    // Targets that share their blend and differ only in the mask need
    // `independentBlend`; equal masks, partial or empty, do not.
    let shared = GraphicsCaps {
        independent_blend: false,
        ..caps()
    };
    let differ = [
        RenderTargetState::new(Format::R8G8B8A8Unorm),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(M::RED | M::BLUE),
    ];
    assert_eq!(
        graphics_state(&graphics_desc(&differ), &shared, features).unwrap_err(),
        GpuError::Unsupported("independent blend")
    );
    assert!(graphics_state(&graphics_desc(&differ), &caps(), features).is_ok());
    let to_nothing = [
        RenderTargetState::new(Format::R8G8B8A8Unorm),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(M::NONE),
    ];
    assert_eq!(
        graphics_state(&graphics_desc(&to_nothing), &shared, features).unwrap_err(),
        GpuError::Unsupported("independent blend")
    );
    for mask in [M::RED | M::BLUE, M::NONE] {
        let alike = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(mask); 2];
        assert!(graphics_state(&graphics_desc(&alike), &shared, features).is_ok());
    }
}

#[test]
fn every_standard_vertex_format_maps_to_its_vulkan_format() {
    let expected = [
        (VertexFormat::Unorm8x2, vk::Format::R8G8_UNORM),
        (VertexFormat::Snorm8x2, vk::Format::R8G8_SNORM),
        (VertexFormat::Uint8x2, vk::Format::R8G8_UINT),
        (VertexFormat::Sint8x2, vk::Format::R8G8_SINT),
        (VertexFormat::Unorm8x4, vk::Format::R8G8B8A8_UNORM),
        (VertexFormat::Snorm8x4, vk::Format::R8G8B8A8_SNORM),
        (VertexFormat::Uint8x4, vk::Format::R8G8B8A8_UINT),
        (VertexFormat::Sint8x4, vk::Format::R8G8B8A8_SINT),
        (VertexFormat::Float16, vk::Format::R16_SFLOAT),
        (VertexFormat::Unorm16, vk::Format::R16_UNORM),
        (VertexFormat::Snorm16, vk::Format::R16_SNORM),
        (VertexFormat::Uint16, vk::Format::R16_UINT),
        (VertexFormat::Sint16, vk::Format::R16_SINT),
        (VertexFormat::Float16x2, vk::Format::R16G16_SFLOAT),
        (VertexFormat::Unorm16x2, vk::Format::R16G16_UNORM),
        (VertexFormat::Snorm16x2, vk::Format::R16G16_SNORM),
        (VertexFormat::Uint16x2, vk::Format::R16G16_UINT),
        (VertexFormat::Sint16x2, vk::Format::R16G16_SINT),
        (VertexFormat::Float16x4, vk::Format::R16G16B16A16_SFLOAT),
        (VertexFormat::Unorm16x4, vk::Format::R16G16B16A16_UNORM),
        (VertexFormat::Snorm16x4, vk::Format::R16G16B16A16_SNORM),
        (VertexFormat::Uint16x4, vk::Format::R16G16B16A16_UINT),
        (VertexFormat::Sint16x4, vk::Format::R16G16B16A16_SINT),
        (VertexFormat::Float32, vk::Format::R32_SFLOAT),
        (VertexFormat::Float32x2, vk::Format::R32G32_SFLOAT),
        (VertexFormat::Float32x3, vk::Format::R32G32B32_SFLOAT),
        (VertexFormat::Float32x4, vk::Format::R32G32B32A32_SFLOAT),
        (VertexFormat::Uint32, vk::Format::R32_UINT),
        (VertexFormat::Uint32x2, vk::Format::R32G32_UINT),
        (VertexFormat::Uint32x3, vk::Format::R32G32B32_UINT),
        (VertexFormat::Uint32x4, vk::Format::R32G32B32A32_UINT),
        (VertexFormat::Sint32, vk::Format::R32_SINT),
        (VertexFormat::Sint32x2, vk::Format::R32G32_SINT),
        (VertexFormat::Sint32x3, vk::Format::R32G32B32_SINT),
        (VertexFormat::Sint32x4, vk::Format::R32G32B32A32_SINT),
        (
            VertexFormat::Unorm10_10_10_2,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        ),
    ];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    for (format, vk_fmt) in expected {
        assert_eq!(vertex_format(format), Ok(vk_fmt), "{format:?}");
        let elements = [VertexElement::new(0, 0, 0, format)];
        let desc = GraphicsPipelineDesc {
            vertices: &elements,
            ..graphics_desc(&targets)
        };
        let state = graphics_state(&desc, &caps(), features).unwrap();
        assert_eq!(state.attributes[0].format, vk_fmt, "{format:?}");
    }
}

#[test]
fn fragment_barycentric_capability_is_gated_by_feature_and_strip_order() {
    let layout = layout_of(&[], &[]);
    let sub = full_subgroup_caps();
    let frag = Shape {
        model: FRAGMENT_MODEL,
        capability: Some(5284), // FragmentBarycentricKHR
        ..Shape::default()
    };
    let module = Module::scan(&build(&frag)).unwrap();
    assert!(module.uses_fragment_barycentric);
    assert!(
        !Module::scan(&build(&Shape::default()))
            .unwrap()
            .uses_fragment_barycentric
    );
    assert!(module.check(FRAGMENT_MODEL, "main", &layout, &sub).is_ok());

    // Non-fragment stages refuse FragmentBarycentricKHR by name.
    let vs = Shape {
        model: VERTEX_MODEL,
        capability: Some(5284),
        ..Shape::default()
    };
    assert_eq!(
        Module::scan(&build(&vs))
            .unwrap()
            .check(VERTEX_MODEL, "main", &layout, &sub),
        Err(GpuError::Unsupported("fragment shader barycentric"))
    );

    // Feature off refuses every topology.
    let off = GraphicsCaps {
        fragment_shader_barycentric: false,
        ..caps()
    };
    for topology in [
        PrimitiveTopology::PointList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip,
        PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip,
    ] {
        assert_eq!(
            module.check_fragment_barycentric(topology, &off),
            Err(GpuError::Unsupported("fragment shader barycentric")),
            "{topology:?}"
        );
    }

    // Feature on + tri_strip_independent false accepts every topology.
    let on = caps();
    for topology in [
        PrimitiveTopology::PointList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip,
        PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip,
    ] {
        assert_eq!(
            module.check_fragment_barycentric(topology, &on),
            Ok(()),
            "{topology:?}"
        );
    }

    // When triStripVertexOrderIndependentOfProvokingVertex is true, TriangleStrip
    // is refused by name while other topologies remain accepted.
    let indep = GraphicsCaps {
        barycentric_tri_strip_independent: true,
        ..caps()
    };
    assert_eq!(
        module.check_fragment_barycentric(PrimitiveTopology::TriangleStrip, &indep),
        Err(GpuError::Unsupported(
            "barycentric triangle strip vertex order"
        ))
    );
    assert_eq!(
        module.check_fragment_barycentric(PrimitiveTopology::RectList, &indep),
        Err(GpuError::Unsupported(
            "barycentric triangle strip vertex order"
        ))
    );
    for topology in [
        PrimitiveTopology::PointList,
        PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip,
        PrimitiveTopology::TriangleList,
    ] {
        assert_eq!(
            module.check_fragment_barycentric(topology, &indep),
            Ok(()),
            "{topology:?}"
        );
    }
}

#[test]
fn rect_list_requires_geometry_shader_and_maps_to_triangle_list() {
    use super::shaders::{check_graphics_ex, graphics_state_with_ex};
    use gantry_host_api::pipeline::{ConservativeRaster, GraphicsPipelineDescEx};
    let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[1]), "main");
    let fs = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[1]), "main");
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let desc = GraphicsPipelineDescEx::new(GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        vertex: vs,
        fragment: fs,
        vertices: &[],
        topology: PrimitiveTopology::RectList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState {
            conservative_raster: ConservativeRaster::Overestimate,
            ..RasterState::default()
        },
        sample_count: 1,
    });
    let no_gs = GraphicsCaps {
        geometry_shader: false,
        ..caps()
    };
    assert_eq!(
        check_graphics_ex(&desc, &no_gs),
        Err(GpuError::Unsupported("rect list"))
    );
    let with_gs = GraphicsCaps {
        geometry_shader: true,
        conservative_rasterization: true,
        conservative_point_and_line_rasterization: false,
        ..caps()
    };
    assert_eq!(check_graphics_ex(&desc, &with_gs), Ok(()));
    let state = graphics_state_with_ex(
        &desc,
        &with_gs,
        |_| vk::FormatFeatureFlags::COLOR_ATTACHMENT,
        None,
    )
    .unwrap();
    assert_eq!(state.topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert!(state.conservative_overestimate);
}

#[test]
fn graphics_state_ex_handles_depth_bias_blend_constants_dual_src_instancing_and_sparse_slots() {
    use super::pipelines::graphics_dynamic_states;
    use super::shaders::graphics_state_with_ex;
    use gantry_host_api::pipeline::{
        BlendFactor, BlendState, DepthBias, GraphicsPipelineDescEx, VertexBindingDesc,
    };

    let base_targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let vertices = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(1, 1, 0, VertexFormat::Float32x4),
    ];
    let mut base = graphics_desc(&base_targets);
    base.vertices = &vertices;

    // DepthBias with clamp != 0 refuses when depth_bias_clamp is false.
    let no_bias_clamp = GraphicsCaps {
        depth_bias_clamp: false,
        ..caps()
    };
    let biased = GraphicsPipelineDescEx::new(base).with_depth_bias(DepthBias::new(1.0, 0.25, 2.0));
    assert_eq!(
        graphics_state_with_ex(&biased, &no_bias_clamp, features, None),
        Err(GpuError::Unsupported("depth bias clamp"))
    );
    let biased_ok = graphics_state_with_ex(&biased, &caps(), features, None).unwrap();
    assert_eq!(biased_ok.depth_bias, DepthBias::new(1.0, 0.25, 2.0));

    // Per-instance step rate on binding slot 1.
    let bindings = [VertexBindingDesc::vertex(0), VertexBindingDesc::instance(1)];
    let instanced = GraphicsPipelineDescEx::new(base).with_vertex_bindings(&bindings);
    let inst_state = graphics_state_with_ex(&instanced, &caps(), features, None).unwrap();
    assert_eq!(
        inst_state.binding_rates,
        vec![vk::VertexInputRate::VERTEX, vk::VertexInputRate::INSTANCE]
    );

    // Constant blend factor enables VK_DYNAMIC_STATE_BLEND_CONSTANTS.
    let const_targets = [RenderTargetState {
        blend: BlendState {
            src: BlendFactor::ConstantColor,
            dst: BlendFactor::OneMinusConstantAlpha,
            ..BlendState::alpha()
        },
        ..RenderTargetState::new(Format::R8G8B8A8Unorm)
    }];
    let const_desc = graphics_desc(&const_targets);
    let const_state = graphics_state(&const_desc, &caps(), features).unwrap();
    assert!(const_state.uses_blend_constants);
    assert!(graphics_dynamic_states(&const_state).contains(&vk::DynamicState::BLEND_CONSTANTS));

    // Dual-source blend checks dual_src_blend and single active attachment limit.
    let dual_targets = [RenderTargetState {
        blend: BlendState {
            src: BlendFactor::Src1Color,
            dst: BlendFactor::OneMinusSrc1Alpha,
            ..BlendState::alpha()
        },
        ..RenderTargetState::new(Format::R8G8B8A8Unorm)
    }];
    let dual_desc = graphics_desc(&dual_targets);
    let no_dual = GraphicsCaps {
        dual_src_blend: false,
        ..caps()
    };
    assert_eq!(
        graphics_state(&dual_desc, &no_dual, features),
        Err(GpuError::Unsupported("dual source blend"))
    );
    assert!(graphics_state(&dual_desc, &caps(), features).is_ok());

    let two_with_dual = [
        dual_targets[0],
        RenderTargetState::new(Format::R8G8B8A8Unorm),
    ];
    assert_eq!(
        graphics_state(&graphics_desc(&two_with_dual), &caps(), features),
        Err(GpuError::Unsupported("dual source blend"))
    );

    // Sparse MRT color holes map None -> VK_FORMAT_UNDEFINED.
    let sparse_slots = [None, Some(RenderTargetState::new(Format::R8G8B8A8Unorm))];
    let mut sparse_base = graphics_desc(&[]);
    sparse_base.vertices = &[];
    let sparse_desc =
        GraphicsPipelineDescEx::new(sparse_base).with_render_target_slots(&sparse_slots);
    let sparse_state = graphics_state_with_ex(&sparse_desc, &caps(), features, None).unwrap();
    assert_eq!(sparse_state.targets.len(), 2);
    assert_eq!(sparse_state.targets[0].format, vk::Format::UNDEFINED);
    assert_eq!(sparse_state.targets[1].format, vk::Format::R8G8B8A8_UNORM);
}

/// (#12) VUID-VkPipelineColorBlendAttachmentState-constantAlphaColorBlendFactors-04454/04455
/// restrict only `CONSTANT_ALPHA`/`ONE_MINUS_CONSTANT_ALPHA` in the colour
/// source/destination factors. `CONSTANT_COLOR`/`ONE_MINUS_CONSTANT_COLOR`
/// and the alpha-slot factors stay permitted when the portability feature is
/// false; the disallowed colour factors are refused by name.
#[test]
fn constant_alpha_blend_factors_follow_the_portability_vuid_scope() {
    let mut no_constant_alpha = caps();
    no_constant_alpha.constant_alpha_color_blend_factors = false;
    let check = |blend: BlendState, caps: &GraphicsCaps| {
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(blend)];
        graphics_state(&graphics_desc(&targets), caps, features).map(|_| ())
    };
    let with = |src, dst, src_alpha, dst_alpha| BlendState {
        enabled: true,
        src,
        dst,
        src_alpha,
        dst_alpha,
        ..BlendState::alpha()
    };

    // Restricted only as the colour factors (VUIDs 04454/04455).
    for blend in [
        with(
            BlendFactor::ConstantAlpha,
            BlendFactor::One,
            BlendFactor::One,
            BlendFactor::Zero,
        ),
        with(
            BlendFactor::One,
            BlendFactor::ConstantAlpha,
            BlendFactor::One,
            BlendFactor::Zero,
        ),
        with(
            BlendFactor::OneMinusConstantAlpha,
            BlendFactor::One,
            BlendFactor::One,
            BlendFactor::Zero,
        ),
        with(
            BlendFactor::One,
            BlendFactor::OneMinusConstantAlpha,
            BlendFactor::One,
            BlendFactor::Zero,
        ),
    ] {
        assert_eq!(
            check(blend, &no_constant_alpha),
            Err(GpuError::Unsupported("constant alpha color blend factors"))
        );
        assert!(check(blend, &caps()).is_ok());
    }

    // Constant colour factors and alpha-slot constant-alpha factors are
    // allowed even where the portability feature is false.
    for blend in [
        with(
            BlendFactor::ConstantColor,
            BlendFactor::OneMinusConstantColor,
            BlendFactor::One,
            BlendFactor::Zero,
        ),
        with(
            BlendFactor::One,
            BlendFactor::ConstantColor,
            BlendFactor::One,
            BlendFactor::Zero,
        ),
        with(
            BlendFactor::ConstantColor,
            BlendFactor::OneMinusConstantColor,
            BlendFactor::ConstantAlpha,
            BlendFactor::OneMinusConstantAlpha,
        ),
    ] {
        assert_eq!(check(blend, &no_constant_alpha), Ok(()));
    }
}

#[test]
fn root_state_bind_reuses_shadow_capacity_and_direct_roots_stay_independent() {
    use super::commands::List;
    use super::roots::ActiveRoot;
    use gantry_host_api::command::CommandListKind;

    let large = layout_of(&[constants(0, 8)], &[]);
    let small = layout_of(&[constants(0, 2)], &[]);
    let mut root = RootState::default();
    root.bind(compute(0), signature(0), Arc::new(large), 0);
    let cap_before = root.shadow.capacity();
    let ptr_before = root.shadow.as_ptr();
    assert!(cap_before >= 8);

    // Switching to a smaller root signature clears & resizes without reallocating.
    root.bind(compute(1), signature(1), Arc::new(small), 0);
    assert_eq!(root.shadow, vec![0, 0]);
    assert_eq!(root.shadow.capacity(), cap_before);
    assert_eq!(root.shadow.as_ptr(), ptr_before);

    // Direct list tracks graphics and compute roots independently and propagates
    // set_descriptor_heaps to both.
    let heap_sig = layout_of(&[RootParameter::ResourceHeap], &[]);
    let mut list = List::new(0u32, CommandListKind::Direct);
    list.begun(0u32);
    list.graphics_root.bind(
        BoundPipeline::Graphics(GraphicsPipelineId::new(1, 0)),
        signature(2),
        Arc::new(heap_sig.clone()),
        0,
    );
    list.compute_root.bind(
        BoundPipeline::Compute(ComputePipelineId::new(1, 0)),
        signature(2),
        Arc::new(heap_sig),
        0,
    );
    list.active_root = Some(ActiveRoot::Compute);
    list.pushed_root = Some(ActiveRoot::Compute);
    let pair = HeapPair {
        resource: Some(HeapRef {
            id: DescriptorHeapId::new(3, 0),
            address: 0x2000_0000,
            size: 1024,
        }),
        sampler: None,
    };
    assert_eq!(list.graphics_root.set_heaps(pair), Some(0..4));
    assert_eq!(list.compute_root.set_heaps(pair), Some(0..4));
    assert_eq!(list.graphics_root.shadow[0], 0x2000_0000);
    assert_eq!(list.graphics_root.shadow[2], 1024);
    assert_eq!(list.compute_root.shadow[0], 0x2000_0000);
    assert_eq!(list.compute_root.shadow[2], 1024);

    // Resetting clears bindings and flags while keeping shadow allocations.
    let gfx_cap = list.graphics_root.shadow.capacity();
    let cmp_cap = list.compute_root.shadow.capacity();
    list.reset();
    assert!(list.graphics_root.bound.is_none());
    assert!(list.compute_root.bound.is_none());
    assert_eq!(list.active_root, None);
    assert_eq!(list.pushed_root, None);
    assert_eq!(list.graphics_root.shadow.capacity(), gfx_cap);
    assert_eq!(list.compute_root.shadow.capacity(), cmp_cap);
}
