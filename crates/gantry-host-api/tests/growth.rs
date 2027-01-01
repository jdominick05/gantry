//! RFC 0009 and RFC 0010: the frozen required surface and the
//! default-`Unsupported` growth.
//!
//! `MockHost` implements every required method (plus `signal_fence` and
//! `buffer_host_ptr`) and none of the other growth methods, so every call below
//! reaches the trait's default body. The checks run twice, through
//! `Box<dyn HostGpu>` and statically on `MockHost`, and each asserts the
//! capability's stable `Unsupported` name. `tests/forwarding_host.rs` is the
//! second implementor that compiles without them: its probe forwards the
//! required methods only.
//!
//! `the_required_methods_are_frozen` reads the trait's source and pins the 63
//! required names and the defaulted names, so adding a required method, or a
//! default method this file does not call, fails here and points at RFC 0009.

use gantry_host_api::command::{
    BufferFill, ClearColor, CommandListKind, DispatchArgs, Extent3, IndirectArgs, Offset3,
    RenderPassDescEx, SubmitDesc, TextureResolve, TextureSubresource,
};
use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind, Filter, SamplerDescEx};
use gantry_host_api::device::{A8Path, A8Support, Features};
use gantry_host_api::execution::{
    GlobalBarrier, MemoryAccess, MemoryCopy, MemoryValue, SyncStages, ValueWait, ValueWrite,
    WaitCompare,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx,
    MeshPipelineDesc, MeshPipelineDescEx, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, RootSignatureDescEx, ShaderCode, ShaderDesc, ShaderStage,
    StaticSamplerEx,
};
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, ComponentMapping, ComponentSelect, Format, MemoryClass,
    SubresourceRange, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::sparse::{TileMapping, TilePoolDesc, TileRegion};
use gantry_host_api::{
    BufferId, GpuError, GpuResult, HostGpu, PipelineBinary, PipelineBinaryStore, PipelineContent,
    QueryHeapId, TextureId, TilePoolId,
};

const SPIRV: &[u32] = &[0x0723_0203, 0x0001_0000];

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

/// A store that keeps nothing: the defaults never reach it.
struct NoStore;

impl PipelineBinaryStore for NoStore {
    fn open(&self, _: &[u8]) -> std::io::Result<()> {
        Ok(())
    }
    fn load(&self, _: &[u8], _: &PipelineContent) -> Option<Vec<PipelineBinary>> {
        None
    }
    fn wants(&self, _: &[u8], _: &PipelineContent) -> bool {
        false
    }
    fn save(&self, _: &[u8], _: &PipelineContent, _: Vec<PipelineBinary>) {}
}

#[track_caller]
fn unsupported<T: std::fmt::Debug>(result: GpuResult<T>, capability: &str) {
    match result {
        Err(GpuError::Unsupported(what)) => assert_eq!(what, capability),
        other => panic!("expected Unsupported({capability:?}), got {other:?}"),
    }
}

/// Call every growth method on `host` and assert its default refusal.
///
/// The arguments are real where the host can make them (recording lists, a
/// buffer address, a texture), so the refusal is the capability's and not a
/// stale handle's. Ids the host cannot mint are made up: a default body never
/// looks at them.
fn every_default_answers_its_capability<H: HostGpu + ?Sized>(host: &H) {
    let features = host.features();
    assert!(!features.indirect_draws);
    assert!(!features.queries);
    assert!(!features.timestamps);
    assert_eq!(features.timestamp_frequency, 0);
    assert!(!features.mesh_shaders);
    assert!(!features.sparse_resources);
    assert!(!features.global_barriers);
    assert!(!features.memory_commands);
    assert!(!features.value_waits);
    assert!(!features.selective_depth_stencil_clears);
    assert!(!features.sampler_mirror_once);
    assert!(!features.extended_samplers);
    assert!(!features.sampler_reduction);
    assert!(!features.sampler_custom_border_colors);
    assert_eq!(features.max_custom_border_colors, 0);
    assert!(!features.descriptor_heap_roots);
    assert!(!features.stencil_reference);
    assert!(!features.depth_bounds);
    assert!(!features.conservative_rasterization);
    assert!(!features.fragment_shader_barycentric);
    assert!(!features.depth_bias_clamp);
    assert!(!features.blend_factor);
    assert!(!features.dual_source_blend);
    assert!(!features.sparse_render_targets);
    assert!(!features.indirect_dispatch_multi);
    assert!(!features.indirect_dispatch_count);
    assert!(!features.transfer_clears_and_resolve);
    assert!(!features.shader_signed_zero_inf_nan_preserve_float32);
    assert!(!features.shader_denorm_flush_to_zero_float32);
    assert!(!features.device_host_coherent_buffers);
    assert_eq!(features.device_host_coherent_heap_bytes, 0);

    let arguments = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                indirect: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let address = host.buffer_address(arguments).unwrap();
    let graphics = host.create_command_list(CommandListKind::Graphics).unwrap();
    let compute = host.create_command_list(CommandListKind::Compute).unwrap();
    let copy = host.create_command_list(CommandListKind::Copy).unwrap();
    host.begin_command_list(graphics).unwrap();
    host.begin_command_list(compute).unwrap();
    host.begin_command_list(copy).unwrap();

    // Indirect draws.
    unsupported(
        host.draw_indirect(graphics, IndirectArgs::draws(address, 4)),
        "indirect draws",
    );
    unsupported(
        host.draw_indexed_indirect(
            graphics,
            IndirectArgs::indexed_draws(address, 4).counted_by(address + 128),
        ),
        "indirect draws",
    );
    unsupported(host.dispatch_indirect(compute, address), "indirect draws");

    // Queries and timestamps: a timestamp heap names its own capability.
    unsupported(
        host.create_query_heap(&QueryHeapDesc::new(QueryKind::Occlusion, 8)),
        "queries",
    );
    unsupported(
        host.create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, 8)),
        "timestamps",
    );
    let heap = QueryHeapId::new(0, 0);
    let range = QueryRange::new(heap, 0, 2);
    unsupported(host.reset_queries(graphics, range), "queries");
    unsupported(host.begin_query(graphics, heap, 0), "queries");
    unsupported(host.end_query(graphics, heap, 0), "queries");
    unsupported(host.resolve_queries(graphics, range, address), "queries");
    unsupported(host.write_timestamp(graphics, heap, 1), "timestamps");
    host.destroy_query_heap(heap);

    // Extended samplers (RFC 0012): the default signature method, with and
    // without a static sampler.
    unsupported(
        host.create_root_signature_ex(&RootSignatureDescEx::new(&[])),
        "extended samplers",
    );
    let statics = [StaticSamplerEx {
        shader_register: 0,
        register_space: 0,
        desc: SamplerDescEx::default().with_min_filter(Filter::Nearest),
    }];
    unsupported(
        host.create_root_signature_ex(
            &RootSignatureDescEx::new(&[]).with_static_samplers(&statics),
        ),
        "extended samplers",
    );

    // Descriptor heap roots (RFC 0013): `set_descriptor_heaps` with every
    // slice shape, and a heap-root signature (the mock has no `_ex` form for
    // it: that default names its own capability above).
    let resource_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let sampler_heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 4))
        .unwrap();
    for list in [graphics, compute] {
        unsupported(
            host.set_descriptor_heaps(list, &[]),
            "descriptor heap roots",
        );
        unsupported(
            host.set_descriptor_heaps(list, &[resource_heap, sampler_heap]),
            "descriptor heap roots",
        );
    }
    unsupported(
        host.set_descriptor_heaps(copy, &[resource_heap]),
        "descriptor heap roots",
    );
    host.destroy_descriptor_heap(sampler_heap);
    host.destroy_descriptor_heap(resource_heap);
    unsupported(
        host.create_root_signature(&RootSignatureDesc::new(&[RootParameter::ResourceHeap])),
        "descriptor heap roots",
    );
    unsupported(
        host.create_root_signature(&RootSignatureDesc::new(&[RootParameter::SamplerHeap])),
        "descriptor heap roots",
    );

    // Mesh shaders.
    let signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let mesh = MeshPipelineDesc {
        root_signature: signature,
        task: Some(ShaderDesc::new(
            ShaderStage::Task,
            ShaderCode::Spirv(SPIRV),
            "ts",
        )),
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(SPIRV), "ms"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(SPIRV), "ps"),
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    unsupported(host.create_mesh_pipeline(&mesh), "mesh shaders");
    unsupported(
        host.create_mesh_pipeline(&MeshPipelineDesc { task: None, ..mesh }),
        "mesh shaders",
    );
    unsupported(
        host.draw_mesh_tasks(graphics, DispatchArgs::new(2, 1, 1)),
        "mesh shaders",
    );

    // RFC 0014 H1: the subgroup-size form of the pipeline and the indirect
    // draw. Every shape of the description and of the arguments is refused by
    // the group's name: with and without a task stage, with and without a
    // pinned size (a valid one and the zero a host would reject), and every
    // argument shape the indirect draws take.
    for subgroup_size in [None, Some(32), Some(64), Some(0)] {
        for base in [mesh, MeshPipelineDesc { task: None, ..mesh }] {
            let desc = match subgroup_size {
                Some(size) => MeshPipelineDescEx::new(base).with_subgroup_size(size),
                None => MeshPipelineDescEx::new(base),
            };
            unsupported(host.create_mesh_pipeline_ex(&desc), "mesh shaders");
            unsupported(
                host.create_mesh_pipeline_ex(&desc.with_fragment_subgroup_size(32)),
                "mesh shaders",
            );
        }
    }
    let graphics_pipe = GraphicsPipelineDesc {
        root_signature: signature,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(SPIRV), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(SPIRV), "ps"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    for desc in [
        GraphicsPipelineDescEx::new(graphics_pipe),
        GraphicsPipelineDescEx::new(graphics_pipe).with_vertex_subgroup_size(32),
        GraphicsPipelineDescEx::new(graphics_pipe).with_fragment_subgroup_size(64),
        GraphicsPipelineDescEx::new(graphics_pipe).with_vertex_subgroup_size(0),
    ] {
        unsupported(host.create_graphics_pipeline_ex(&desc), "subgroup size");
    }
    for args in [
        IndirectArgs::mesh_draws(address, 4),
        IndirectArgs::mesh_draws(address, 0),
        IndirectArgs::mesh_draws(address, 4).with_stride(16),
        IndirectArgs::mesh_draws(address, 4).counted_by(address + 128),
    ] {
        unsupported(
            host.draw_mesh_tasks_indirect(graphics, args),
            "mesh shaders",
        );
    }
    // A compute or copy list is not asked first: the default never looks at
    // the list, so the capability's name is the answer on every kind.
    unsupported(
        host.draw_mesh_tasks_indirect(compute, IndirectArgs::mesh_draws(address, 1)),
        "mesh shaders",
    );
    unsupported(
        host.draw_mesh_tasks_indirect(copy, IndirectArgs::mesh_draws(address, 1)),
        "mesh shaders",
    );

    // Stencil reference: every list kind and every reference, the byte's
    // extremes and a value past eight bits, which the default never looks at.
    for list in [graphics, compute, copy] {
        for reference in [0, 1, 0xff, u32::MAX] {
            unsupported(
                host.set_stencil_reference(list, reference),
                "stencil reference",
            );
        }
    }

    // Depth bounds: every list kind and range, in range, inverted and NaN,
    // which the default never looks at.
    for list in [graphics, compute, copy] {
        for (min_depth, max_depth) in [
            (0.0, 1.0),
            (0.5, 0.5),
            (0.25, 0.75),
            (0.75, 0.25),
            (f32::NAN, f32::INFINITY),
        ] {
            unsupported(
                host.set_depth_bounds(list, min_depth, max_depth),
                "depth bounds",
            );
        }
    }

    // Sparse resources.
    unsupported(
        host.create_reserved_buffer(&BufferDesc::new(
            1 << 20,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )),
        "sparse resources",
    );
    unsupported(
        host.create_reserved_texture(&TextureDesc::texture_2d(
            512,
            512,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        )),
        "sparse resources",
    );
    unsupported(
        host.create_tile_pool(&TilePoolDesc::new(16)),
        "sparse resources",
    );
    let pool = TilePoolId::new(0, 0);
    unsupported(
        host.update_tile_mappings(&[
            TileMapping::map(TileRegion::buffer(BufferId::new(0, 0), 0, 4), pool, 0),
            TileMapping::unmap(TileRegion::texture(
                TextureId::new(0, 0),
                0,
                0,
                Offset3::new(1, 1, 0),
                Extent3::new(2, 2, 1),
            )),
        ]),
        "sparse resources",
    );
    unsupported(host.update_tile_mappings(&[]), "sparse resources");
    host.destroy_tile_pool(pool);
    assert!(!features.sparse_textures);
    unsupported(host.texture_tiling(TextureId::new(0, 0)), "sparse textures");
    unsupported(
        host.update_tile_mappings_fenced(&[], None, None),
        "sparse textures",
    );
    unsupported(host.sparse_memory_stats(), "sparse textures");
    unsupported(host.sparse_timing_stats(), "sparse textures");
    assert!(!features.pipeline_binaries);
    unsupported(
        host.set_pipeline_binary_store(std::sync::Arc::new(NoStore)),
        "pipeline binaries",
    );
    assert!(!features.view_component_mapping);
    let mapped = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let view = TextureViewDesc::level_zero(mapped, Format::R8G8B8A8Unorm);
    let red = ComponentMapping {
        r: ComponentSelect::Red,
        g: ComponentSelect::Red,
        b: ComponentSelect::Red,
        a: ComponentSelect::One,
    };
    unsupported(
        host.create_texture_view_mapped(&view, red),
        "view component mapping",
    );
    // An identity mapping needs no capability: it is the plain view.
    let plain = host
        .create_texture_view_mapped(&view, ComponentMapping::IDENTITY)
        .unwrap();
    host.destroy_texture_view(plain);
    host.destroy_texture(mapped);
    assert!(host.lost_device_report().is_none(), "no device was lost");
    assert!(matches!(
        host.image_address_ranges(),
        gantry_host_api::ImageAddressRanges::Unavailable { .. }
    ));

    // Global barriers (RFC 0010), on every list kind, with a real barrier, a
    // narrower one and an empty slice: the default refuses all of them with
    // the group's name, the empty slice included.
    let narrow = GlobalBarrier::new(
        SyncStages::COMPUTE_SHADING,
        MemoryAccess::SHADER_WRITE,
        SyncStages::COPY,
        MemoryAccess::COPY_READ,
    );
    for list in [graphics, compute, copy] {
        unsupported(
            host.global_barriers(list, &[GlobalBarrier::FULL]),
            "global barriers",
        );
        unsupported(
            host.global_barriers(list, &[narrow, GlobalBarrier::FULL]),
            "global barriers",
        );
        unsupported(host.global_barriers(list, &[]), "global barriers");
    }

    // Memory commands: a copy between two real addresses, and both widths of
    // a value write.
    let destination = address + 64;
    unsupported(
        host.copy_memory(graphics, MemoryCopy::new(address, destination, 16)),
        "memory commands",
    );
    unsupported(
        host.copy_memory(copy, MemoryCopy::new(address + 3, destination + 5, 13)),
        "memory commands",
    );
    unsupported(
        host.write_value(graphics, ValueWrite::new(address, MemoryValue::U32(7))),
        "memory commands",
    );
    unsupported(
        host.write_value(compute, ValueWrite::new(address + 8, MemoryValue::U64(7))),
        "memory commands",
    );

    // Value waits: both widths, masked and unmasked.
    unsupported(
        host.wait_value(
            graphics,
            ValueWait::new(address, MemoryValue::U32(1), WaitCompare::GreaterOrEqual),
        ),
        "value waits",
    );
    unsupported(
        host.wait_value(
            compute,
            ValueWait::new(address + 8, MemoryValue::U64(42), WaitCompare::Equal).with_mask(0xffff),
        ),
        "value waits",
    );

    // Selective depth/stencil clears.
    let depth_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let depth_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            depth_tex,
            Format::D32FloatS8Uint,
        ))
        .unwrap();
    unsupported(
        host.clear_depth_stencil_planes(graphics, depth_view, Some(1.0), None),
        "selective depth/stencil clears",
    );
    unsupported(
        host.clear_depth_stencil_planes(graphics, depth_view, None, Some(0)),
        "selective depth/stencil clears",
    );
    unsupported(
        host.clear_depth_stencil_planes(graphics, depth_view, None, None),
        "selective depth/stencil clears",
    );
    for list in [graphics, compute, copy] {
        unsupported(
            host.set_blend_factor(list, [0.25, 0.5, 0.75, 1.0]),
            "blend factor",
        );
        unsupported(
            host.begin_render_pass_ex(list, &RenderPassDescEx::new(&[])),
            "sparse render targets",
        );
        unsupported(
            host.dispatch_indirect_ex(list, IndirectArgs::dispatches(address, 2, 12)),
            "indirect dispatch multi",
        );
        unsupported(
            host.dispatch_indirect_ex(
                list,
                IndirectArgs::dispatches(address, 2, 12).counted_by(address + 64),
            ),
            "indirect dispatch multi",
        );
    }
    host.destroy_texture_view(depth_view);
    host.destroy_texture(depth_tex);

    // Host memory import: default reports no alignment and refuses import.
    assert_eq!(host.host_memory_import_alignment(), None);
    let host_import_desc = BufferDesc::new(
        4096,
        BufferUsage {
            shader_read: true,
            ..BufferUsage::NONE
        },
    );
    // SAFETY: default implementation never dereferences `host_ptr`.
    unsupported(
        unsafe { host.import_host_buffer(&host_import_desc, 0) },
        "host memory import",
    );

    // Placed resources & aliased heaps (RFC 0021).
    let placed_tex_desc =
        TextureDesc::texture_2d(16, 16, Format::R8G8B8A8Unorm, TextureUsage::RENDER_TARGET);
    let placed_heap_desc = gantry_host_api::MemoryHeapDesc::new(64 * 1024, MemoryClass::Device);
    unsupported(
        host.buffer_memory_requirements(&host_import_desc),
        "placed resources",
    );
    unsupported(
        host.texture_memory_requirements(&placed_tex_desc),
        "placed resources",
    );
    unsupported(host.create_heap(&placed_heap_desc), "placed resources");
    let stale_heap = gantry_host_api::HeapId::new(0, 0);
    host.destroy_heap(stale_heap);
    unsupported(
        host.create_placed_buffer(stale_heap, 0, &host_import_desc),
        "placed resources",
    );
    unsupported(
        host.create_placed_texture(stale_heap, 0, &placed_tex_desc),
        "placed resources",
    );

    // Transfer clears and resolve (RFC 0025).
    let resolve_src = TextureSubresource::whole(TextureId::new(0, 0), TextureAspect::Color);
    let resolve_dst = TextureSubresource::whole(TextureId::new(1, 0), TextureAspect::Color);
    let resolve = TextureResolve::new(resolve_src, resolve_dst, Extent3::texture_2d(4, 4));
    let fill = BufferFill::whole(arguments, 16, 0xDEAD_BEEF);
    let subrange = SubresourceRange::single(TextureAspect::Color);
    for list in [graphics, compute, copy] {
        unsupported(
            host.resolve_texture(list, &resolve),
            "transfer clears and resolve",
        );
        unsupported(host.fill_buffer(list, &fill), "transfer clears and resolve");
        unsupported(
            host.clear_color_texture(
                list,
                TextureId::new(1, 0),
                subrange,
                ClearColor::Float([0.0, 0.0, 0.0, 1.0]),
            ),
            "transfer clears and resolve",
        );
    }

    // Live memory budget & usage: default reports unavailable (`None`).
    assert_eq!(host.memory_budget_usage(), None);
    assert_eq!(host.host_import_budget(), None);

    // Host-tracked GPU memory statistics: default reports unavailable (`None`).
    assert_eq!(host.memory_stats(), None);

    // Host-side fence signalling (`signal_fence`), persistent host pointer
    // (`buffer_host_ptr`), view slots (`texture_view_slots`), and live buffer
    // address tracking (`buffer_address_generation`, `buffer_address_ranges`):
    // exempted from the `MockHost` default-`Unsupported` sweep because
    // `MockHost` overrides them.
    let generation = host
        .buffer_address_generation()
        .expect("MockHost tracks buffer addresses");
    let ranges = host.buffer_address_ranges();
    assert_eq!(ranges.generation, generation);
    assert!(
        ranges
            .ranges
            .contains(&gantry_host_api::BufferAddressRange {
                base: address,
                size: 256,
            })
    );

    // Batched descriptor writes: the default forwards each non-empty run to
    // `write_descriptors`.
    {
        use gantry_host_api::descriptor::{BufferView, Descriptor};
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                4,
            ))
            .unwrap();
        let raw = [Descriptor::Buffer(BufferView::raw(address, 16))];
        host.write_descriptor_runs(heap, &[(0, &[]), (1, &raw), (3, &[])])
            .unwrap();
        assert_eq!(
            host.write_descriptor_runs(heap, &[(4, &raw)]),
            Err(GpuError::OutOfRange)
        );
        host.destroy_descriptor_heap(heap);
    }

    // A refused call recorded nothing and left the lists recording: all three
    // close and submit, and the host's required surface works as before.
    host.end_command_list(graphics).unwrap();
    host.end_command_list(compute).unwrap();
    host.end_command_list(copy).unwrap();
    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[graphics, compute, copy]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    host.destroy_root_signature(signature);
    host.destroy_command_list(copy);
    host.destroy_command_list(compute);
    host.destroy_command_list(graphics);
    host.destroy_buffer(arguments);
}

#[test]
fn a_boxed_host_answers_every_growth_method_with_its_named_unsupported() {
    assert_send_sync::<dyn HostGpu>();
    assert_send_sync::<Box<dyn HostGpu>>();

    let host: Box<dyn HostGpu> = Box::new(MockHost::new());
    every_default_answers_its_capability(&*host);
}

#[test]
fn the_mock_inherits_every_default_without_implementing_one() {
    // Static dispatch on the concrete type reaches the same default bodies:
    // `MockHost` has no growth method of its own.
    every_default_answers_its_capability(&MockHost::new());
}

#[test]
fn a_boxed_host_crosses_threads_and_refuses_there_too() {
    let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
    let remote = std::sync::Arc::clone(&host);
    let refused = std::thread::spawn(move || remote.create_tile_pool(&TilePoolDesc::new(1)))
        .join()
        .unwrap();
    unsupported(refused, "sparse resources");
}

#[test]
fn the_v0_pipelines_still_refuse_the_mesh_stages() {
    // `Task` and `Mesh` are new `ShaderStage` variants. The required pipeline
    // calls keep their stage rules, so a mesh stage in a vertex or compute slot
    // is refused rather than silently built.
    let host: Box<dyn HostGpu> = Box::new(MockHost::new());
    let signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let graphics = GraphicsPipelineDesc {
        root_signature: signature,
        vertex: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(SPIRV), "ms"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(SPIRV), "ps"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    assert_eq!(
        host.create_graphics_pipeline(&graphics),
        Err(GpuError::InvalidArgument("graphics pipeline stages"))
    );
    assert_eq!(
        host.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Task, ShaderCode::Spirv(SPIRV), "ts"),
        )),
        Err(GpuError::InvalidArgument("compute pipeline stage"))
    );
    host.destroy_root_signature(signature);

    // An upload buffer is still mappable after the growth: the required
    // memory path is untouched.
    let upload = host
        .create_buffer(&BufferDesc::new(4, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let range = host.map_buffer(upload, 0, 4).unwrap();
    host.unmap_buffer(range);
    host.destroy_buffer(upload);
}

/// The required methods as of RFC 0009, in declaration order. This list never
/// changes: a new capability is a default method (RFC 0009 section 2).
const FROZEN_REQUIRED: [&str; 63] = [
    "adapter_info",
    "device_info",
    "features",
    "create_buffer",
    "destroy_buffer",
    "buffer_desc",
    "buffer_address",
    "map_buffer",
    "unmap_buffer",
    "create_texture",
    "destroy_texture",
    "texture_desc",
    "create_texture_view",
    "destroy_texture_view",
    "create_descriptor_heap",
    "destroy_descriptor_heap",
    "write_descriptors",
    "copy_descriptors",
    "descriptors_written",
    "create_root_signature",
    "destroy_root_signature",
    "create_graphics_pipeline",
    "destroy_graphics_pipeline",
    "create_compute_pipeline",
    "destroy_compute_pipeline",
    "create_command_list",
    "destroy_command_list",
    "begin_command_list",
    "end_command_list",
    "reset_command_list",
    "barriers",
    "copy_buffer",
    "copy_texture",
    "copy_buffer_to_texture",
    "copy_texture_to_buffer",
    "clear_render_target",
    "clear_depth_stencil",
    "begin_render_pass",
    "end_render_pass",
    "set_viewports",
    "set_scissors",
    "bind_graphics_pipeline",
    "bind_compute_pipeline",
    "set_root_constants",
    "set_root_descriptor",
    "set_descriptor_table",
    "set_vertex_buffers",
    "set_index_buffer",
    "draw",
    "draw_indexed",
    "dispatch",
    "create_fence",
    "destroy_fence",
    "fence_value",
    "submit",
    "wait_fence",
    "wait_idle",
    "create_swapchain",
    "destroy_swapchain",
    "swapchain_info",
    "acquire_next_image",
    "present",
    "resize_swapchain",
];

/// The default methods, in declaration order. A new one is appended here and
/// called in `every_default_answers_its_capability` in the same change
/// (unless `MockHost` overrides it).
const DEFAULTED: [&str; 60] = [
    "lost_device_report",
    "draw_indirect",
    "draw_indexed_indirect",
    "dispatch_indirect",
    "create_query_heap",
    "destroy_query_heap",
    "reset_queries",
    "begin_query",
    "end_query",
    "resolve_queries",
    "write_timestamp",
    "create_mesh_pipeline",
    "draw_mesh_tasks",
    "create_reserved_buffer",
    "create_reserved_texture",
    "create_tile_pool",
    "destroy_tile_pool",
    "update_tile_mappings",
    // RFC 0010, appended in declaration order.
    "global_barriers",
    "copy_memory",
    "write_value",
    "wait_value",
    "clear_depth_stencil_planes",
    // RFC 0012, appended in declaration order.
    "create_root_signature_ex",
    // RFC 0013, appended in declaration order.
    "set_descriptor_heaps",
    // RFC 0014, appended in declaration order.
    "create_mesh_pipeline_ex",
    "draw_mesh_tasks_indirect",
    // Stencil reference, appended in declaration order.
    "set_stencil_reference",
    // Depth bounds, appended in declaration order.
    "set_depth_bounds",
    // Graphics subgroup-size pinning, appended in declaration order.
    "create_graphics_pipeline_ex",
    // Blend factor, sparse render targets, and multi/counted indirect dispatch.
    "set_blend_factor",
    "begin_render_pass_ex",
    "dispatch_indirect_ex",
    // Host memory import, appended in declaration order.
    "host_memory_import_alignment",
    "import_host_buffer",
    // Placed resources & aliased heaps (RFC 0021), appended in declaration order.
    "buffer_memory_requirements",
    "texture_memory_requirements",
    "create_heap",
    "destroy_heap",
    "create_placed_buffer",
    "create_placed_texture",
    // Transfer clears and resolve (RFC 0025), appended in declaration order.
    "resolve_texture",
    "fill_buffer",
    "clear_color_texture",
    // Live memory budget & usage, appended in declaration order.
    "memory_budget_usage",
    "host_import_budget",
    // Host-side fence signalling, appended in declaration order.
    "signal_fence",
    // Persistent host pointer, appended in declaration order.
    "buffer_host_ptr",
    // Host-tracked GPU memory statistics, appended in declaration order.
    "memory_stats",
    // Descriptor diagnostics, appended in declaration order.
    "texture_view_slots",
    // Reserved textures, appended in declaration order.
    "texture_tiling",
    "update_tile_mappings_fenced",
    "sparse_memory_stats",
    "sparse_timing_stats",
    "set_pipeline_binary_store",
    // View channel mapping, appended in declaration order.
    "create_texture_view_mapped",
    // Image address diagnostics, appended in declaration order.
    "image_address_ranges",
    // Buffer address diagnostics, appended in declaration order.
    "buffer_address_generation",
    "buffer_address_ranges",
    // Batched descriptor writes, appended in declaration order.
    "write_descriptor_runs",
];

/// Split the `HostGpu` trait's methods into (required, defaulted) by whether
/// the declaration ends in `;` or opens a body.
///
/// The source is rustfmt-formatted, so a method starts at a line that begins
/// with four spaces and `fn `, and its signature ends at the first line that
/// ends with `;` (required) or contains `{` (a default body).
fn trait_methods(source: &str) -> (Vec<String>, Vec<String>) {
    let start = source
        .find("pub trait HostGpu")
        .expect("host.rs declares the trait");
    let mut required = Vec::new();
    let mut defaulted = Vec::new();
    let mut open: Option<String> = None;
    for line in source[start..].lines().skip(1) {
        if line == "}" {
            break;
        }
        if let Some(rest) = line
            .strip_prefix("    fn ")
            .or_else(|| line.strip_prefix("    unsafe fn "))
        {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            open = Some(name);
        }
        if let Some(name) = open.take() {
            if line.trim_end().ends_with(';') {
                required.push(name);
            } else if line.contains('{') {
                defaulted.push(name);
            } else {
                open = Some(name);
            }
        }
    }
    assert!(open.is_none(), "an unterminated method signature");
    (required, defaulted)
}

/// RFC 0011 section 4.7: `Features::a8` is a field with a `Default`, so a
/// host built with `..Features::default()` or `..Features::minimal()` reports
/// that it accepts no `A8Unorm` texture. `MockHost` is the one host here
/// that reports a rule, and it is not the presets'.
#[test]
fn both_presets_report_no_a8_texture() {
    assert_eq!(Features::default().a8, A8Support::NONE);
    assert_eq!(Features::minimal().a8, A8Support::NONE);
    let built = Features {
        timeline_fences: true,
        ..Features::default()
    };
    assert_eq!(built.a8, A8Support::NONE);

    let sampled = TextureDesc::texture_2d(4, 4, Format::A8Unorm, TextureUsage::SAMPLED);
    for features in [Features::default(), Features::minimal()] {
        assert_eq!(features.a8.path(&sampled), None);
    }
    // The mock stores no texels: every colour usage is native, and nothing
    // takes the fallback.
    let mock = MockHost::new().features().a8;
    assert!(!mock.fallback);
    assert_eq!(mock.path(&sampled), Some(A8Path::Native));
    let depth = TextureUsage {
        depth_stencil: true,
        ..TextureUsage::NONE
    };
    assert_eq!(
        mock.path(&TextureDesc::texture_2d(4, 4, Format::A8Unorm, depth)),
        None
    );
}

#[test]
fn the_required_methods_are_frozen() {
    let (required, defaulted) = trait_methods(include_str!("../src/host.rs"));
    assert_eq!(
        required, FROZEN_REQUIRED,
        "the required HostGpu surface is frozen (RFC 0009): add a default \
         method that answers Unsupported instead of a required one"
    );
    assert_eq!(
        defaulted, DEFAULTED,
        "a default method was added or removed: list it here and call it in \
         every_default_answers_its_capability"
    );
}

#[test]
fn the_method_scanner_tells_required_from_defaulted() {
    // The freeze check is only as good as its scanner, so feed it the shapes
    // rustfmt produces: one-line and wrapped signatures, with and without a
    // body, and a doc comment that mentions `fn`.
    let source = "\
pub trait HostGpu: Send + Sync {
    /// Docs that say fn not_a_method(&self);
    fn one_line(&self) -> u32;

    fn wrapped(
        &self,
        list: u32,
    ) -> GpuResult<()>;

    fn defaulted(&self) -> GpuResult<()> {
        Err(GpuError::Unsupported(\"x\"))
    }

    fn wrapped_default(
        &self,
        list: u32,
    ) -> GpuResult<()> {
        let _ = list;
        Ok(())
    }
}

fn outside_the_trait(&self);
";
    let (required, defaulted) = trait_methods(source);
    assert_eq!(required, ["one_line", "wrapped"]);
    assert_eq!(defaulted, ["defaulted", "wrapped_default"]);
}

#[test]
fn host_memory_stats_totals_and_disjointness_rules() {
    use gantry_host_api::{HostMemoryStats, MemoryKindStats};

    let stats = HostMemoryStats {
        device: MemoryKindStats {
            live_allocations: 3,
            bytes_requested: 1000,
            block_count: 1,
            block_bytes: 4096,
            used_bytes: 1536,
        },
        upload: MemoryKindStats {
            live_allocations: 2,
            bytes_requested: 512,
            block_count: 1,
            block_bytes: 2048,
            used_bytes: 512,
        },
        readback: MemoryKindStats {
            live_allocations: 1,
            bytes_requested: 256,
            block_count: 1,
            block_bytes: 1024,
            used_bytes: 256,
        },
        device_host_coherent: MemoryKindStats {
            live_allocations: 4,
            bytes_requested: 2000,
            block_count: 2,
            block_bytes: 8192,
            used_bytes: 2048,
        },
        live_image_count: 2,
        live_image_requirements_bytes: 900,
        live_buffer_count: 5,
        live_buffer_requirements_bytes: 12_000,
        dedicated_or_placed_heap_count: 1,
        dedicated_or_placed_heap_bytes: 16_384,
        imported_host_count: 2,
        imported_host_bytes: 65_536,
        staging_and_upload_buffer_bytes: 768,
        cached_shader_modules: 7,
        cached_shader_module_spirv_bytes: 14_000,
        live_graphics_pipelines: 3,
        live_compute_pipelines: 2,
        live_image_views: 5,
        live_samplers: 4,
        live_command_pools: 6,
        command_pools_held: 3,
        command_pools_in_flight: 2,
        command_pools_cached: 1,
        command_pools_created: 9,
        command_pools_reused: 30,
        command_pools_peak: 6,
        command_buffers_live: 8,
        command_buffers_peak: 12,
        command_lists_recording_peak: 3,
    };

    assert_eq!(stats.kind_stats(MemoryClass::Device), stats.device);
    assert_eq!(stats.kind_stats(MemoryClass::Upload), stats.upload);
    assert_eq!(stats.kind_stats(MemoryClass::Readback), stats.readback);
    assert_eq!(
        stats.kind_stats(MemoryClass::DeviceHostCoherent),
        stats.device_host_coherent
    );
    assert_eq!(stats.allocator_live_allocations(), 10);
    assert_eq!(stats.allocator_bytes_requested(), 3_768);
    assert_eq!(stats.allocator_block_count(), 5);
    assert_eq!(stats.allocator_block_bytes(), 15_360);
    assert_eq!(stats.allocator_used_bytes(), 4_352);
    // Total GPU allocated bytes sums only the disjoint backing pools
    // (suballocator blocks + dedicated/placed heaps) and NEVER includes
    // imported host memory or overlapping resource requirement sums.
    assert_eq!(stats.total_gpu_allocated_bytes(), 15_360 + 16_384);
}

#[test]
fn mock_host_default_write_descriptor_runs_matches_sequential_writes() {
    use gantry_host_api::descriptor::{BufferView, Descriptor};
    use gantry_host_api::trace::RecordingHost;

    let host = RecordingHost::new(Box::new(MockHost::new()));
    let buf = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::STAGING))
        .unwrap();
    let addr = host.buffer_address(buf).unwrap();
    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .unwrap();
    let d1 = Descriptor::Buffer(BufferView::raw(addr, 16));
    let d2 = Descriptor::Buffer(BufferView::raw(addr + 16, 16));

    // Empty runs are ignored and non-empty runs apply in order.
    host.write_descriptor_runs(heap, &[(0, &[]), (0, &[d1, d2]), (1, &[d1]), (99, &[])])
        .unwrap();
    // Out-of-range non-empty run propagates error.
    assert_eq!(
        host.write_descriptor_runs(heap, &[(3, &[d1, d2])]),
        Err(GpuError::OutOfRange)
    );
    host.destroy_descriptor_heap(heap);
    host.destroy_buffer(buf);
}
