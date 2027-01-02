use super::*;
use crate::command::DepthAttachment;
use crate::pipeline::{
    BlendFactor, BlendOp, DepthState, PrimitiveTopology, RasterState, RenderTargetState,
    ShaderCode, ShaderDesc, VertexElement, VertexFormat,
};
use crate::resource::BufferUsage;

#[test]
fn graphics_pipeline_keeps_separate_alpha_blend_and_refuses_integer_blend() {
    let host = MockHost::new();
    let root_signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let separate = BlendState::separate(
        BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
        BlendFactor::One,
        BlendFactor::Zero,
        BlendOp::Subtract,
    );
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(separate)];
    let dxil: [u8; 4] = *b"DXBC";
    let pipeline = host
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    {
        let mut state = host.lock();
        let stored = get(&mut state.graphics, pipeline).unwrap();
        assert_eq!(stored.blends, vec![separate]);
    }

    let int_targets = [RenderTargetState::new(Format::R32Uint).with_blend(separate)];
    assert_eq!(
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &int_targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        }),
        Err(GpuError::Unsupported("render target blend"))
    );

    host.destroy_graphics_pipeline(pipeline);
    host.destroy_root_signature(root_signature);
}

#[test]
fn graphics_pipeline_keeps_each_targets_write_mask() {
    let host = MockHost::new();
    let root_signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let make = |targets: &'static [RenderTargetState]| {
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
    };
    let stored = |pipeline: GraphicsPipelineId| {
        let mut state = host.lock();
        get(&mut state.graphics, pipeline)
            .unwrap()
            .write_masks
            .clone()
    };

    // No mask is every channel, on a plain, a blended and an integer target.
    static PLAIN: [RenderTargetState; 3] = [
        RenderTargetState::new(Format::R8G8B8A8Unorm),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::alpha()),
        RenderTargetState::new(Format::R32Uint),
    ];
    let plain = make(&PLAIN).unwrap();
    assert_eq!(stored(plain), vec![ColorWriteMask::ALL; 3]);

    // A partial mask, a zero mask and a single channel are kept in order,
    // beside a blend; the zero mask is accepted (it writes nothing).
    static MASKED: [RenderTargetState; 4] = [
        RenderTargetState::new(Format::R8G8B8A8Unorm)
            .with_write_mask(ColorWriteMask::from_bits(0b0101).unwrap()),
        RenderTargetState::new(Format::R8G8B8A8Unorm).with_write_mask(ColorWriteMask::NONE),
        RenderTargetState::new(Format::R8G8B8A8Unorm)
            .with_blend(BlendState::alpha())
            .with_write_mask(ColorWriteMask::ALPHA),
        RenderTargetState::new(Format::R32Uint).with_write_mask(ColorWriteMask::RED),
    ];
    let masked = make(&MASKED).unwrap();
    assert_eq!(
        stored(masked),
        vec![
            ColorWriteMask::RED | ColorWriteMask::BLUE,
            ColorWriteMask::NONE,
            ColorWriteMask::ALPHA,
            ColorWriteMask::RED,
        ]
    );

    // A mask never changes what else the description is refused for: an
    // integer target still never blends.
    static INTEGER_BLEND: [RenderTargetState; 1] = [RenderTargetState::new(Format::R32Uint)
        .with_blend(BlendState::alpha())
        .with_write_mask(ColorWriteMask::RED)];
    assert_eq!(
        make(&INTEGER_BLEND),
        Err(GpuError::Unsupported("render target blend"))
    );

    host.destroy_graphics_pipeline(plain);
    host.destroy_graphics_pipeline(masked);
    host.destroy_root_signature(root_signature);
}

#[test]
fn graphics_pipeline_keeps_its_stencil_state_and_needs_a_stencil_format() {
    use crate::descriptor::CompareOp;
    use crate::pipeline::{StencilFaceState, StencilOp, StencilState};

    let host = MockHost::new();
    let root_signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    static TARGET: [RenderTargetState; 1] = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let make = |depth_format: Option<Format>, depth: DepthState| {
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &TARGET,
            depth_format,
            depth,
            raster: RasterState::default(),
            sample_count: 1,
        })
    };
    let stored = |pipeline: GraphicsPipelineId| {
        let mut state = host.lock();
        get(&mut state.graphics, pipeline).unwrap().stencil
    };

    // No stencil is no stencil, with or without a depth plane.
    for depth_format in [None, Some(Format::D32Float), Some(Format::D24UnormS8Uint)] {
        let plain = make(depth_format, DepthState::disabled()).unwrap();
        assert_eq!(stored(plain), None);
        host.destroy_graphics_pipeline(plain);
    }

    // A stencil state is kept whole, faces and masks, on both stencil
    // formats and beside a disabled depth test.
    let state = StencilState::new(
        StencilFaceState::keep()
            .with_compare(CompareOp::NotEqual)
            .with_fail(StencilOp::DecrementWrap)
            .with_pass(StencilOp::Replace)
            .with_depth_fail(StencilOp::IncrementClamp),
    )
    .with_faces(
        StencilFaceState::keep().with_pass(StencilOp::Zero),
        StencilFaceState::keep().with_compare(CompareOp::Less),
    )
    .with_masks(0x3c, 0xc3);
    for format in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
        let pipeline = make(Some(format), DepthState::disabled().with_stencil(state)).unwrap();
        assert_eq!(stored(pipeline), Some(state));
        host.destroy_graphics_pipeline(pipeline);
    }

    // Without a stencil plane it is refused by name, whatever the state.
    let refused = Err(GpuError::InvalidArgument(
        "stencil state without a stencil format",
    ));
    for format in [None, Some(Format::D16Unorm), Some(Format::D32Float)] {
        assert_eq!(
            make(format, DepthState::default().with_stencil(state)),
            refused,
            "{format:?}"
        );
    }
    // The depth-format row comes first.
    assert_eq!(
        make(
            Some(Format::R8G8B8A8Unorm),
            DepthState::default().with_stencil(state)
        ),
        Err(GpuError::InvalidArgument("depth format is not depth"))
    );

    host.destroy_root_signature(root_signature);
}

#[test]
fn graphics_pipeline_keeps_its_depth_bounds_test_and_refuses_conservative_raster() {
    let host = MockHost::new();
    let root_signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    static TARGET: [RenderTargetState; 1] = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let make = |depth_format: Option<Format>, depth: DepthState, raster: RasterState| {
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &TARGET,
            depth_format,
            depth,
            raster,
            sample_count: 1,
        })
    };
    let stored = |pipeline: GraphicsPipelineId| {
        let mut state = host.lock();
        get(&mut state.graphics, pipeline)
            .unwrap()
            .depth_bounds_test
    };

    // The enable is recorded whole, on a depth-only and a combined
    // format alike, and off is off.
    let on = DepthState::disabled().with_depth_bounds_test(true);
    for format in [Format::D32Float, Format::D24UnormS8Uint] {
        let pipeline = make(Some(format), on, RasterState::default()).unwrap();
        assert!(stored(pipeline), "{format:?}");
        host.destroy_graphics_pipeline(pipeline);
        let pipeline = make(Some(format), DepthState::disabled(), RasterState::default()).unwrap();
        assert!(!stored(pipeline), "{format:?}");
        host.destroy_graphics_pipeline(pipeline);
    }
    // Without a depth attachment the bounds test is refused by name, and
    // the depth-format row still comes first.
    let refused = Err(GpuError::InvalidArgument(
        "depth bounds without a depth format",
    ));
    assert_eq!(make(None, on, RasterState::default()), refused);
    assert_eq!(
        make(Some(Format::R8G8B8A8Unorm), on, RasterState::default()),
        Err(GpuError::InvalidArgument("depth format is not depth"))
    );

    // Conservative rasterization is gated by its flag, which the mock
    // reports false: the pipeline is refused by name and nothing is
    // recorded, whatever the depth state beside it.
    let conservative =
        RasterState::default().with_conservative_raster(ConservativeRaster::Overestimate);
    let refused = Err(GpuError::Unsupported("conservative rasterization"));
    assert_eq!(make(None, DepthState::disabled(), conservative), refused);
    assert_eq!(make(Some(Format::D32Float), on, conservative), refused);
    // The stencil row precedes it, as the depth rows do.
    assert_eq!(
        make(
            None,
            DepthState::disabled()
                .with_stencil(StencilState::default())
                .with_depth_bounds_test(true),
            conservative,
        ),
        Err(GpuError::InvalidArgument(
            "stencil state without a stencil format"
        ))
    );
    assert!(!host.features().depth_bounds);
    assert!(!host.features().conservative_rasterization);
    assert!(!host.features().rect_list);
    assert_eq!(
        host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
            vertices: &[],
            topology: PrimitiveTopology::RectList,
            render_targets: &TARGET,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        }),
        Err(GpuError::Unsupported("rect list"))
    );

    host.destroy_root_signature(root_signature);
}

#[test]
fn graphics_pipeline_and_vertex_buffers_validate_all_vertex_formats() {
    let host = MockHost::new();
    let root_signature = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .unwrap();
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let dxil: [u8; 4] = *b"DXBC";
    let make = |vertices| GraphicsPipelineDesc {
        root_signature,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&dxil), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&dxil), "ps"),
        vertices,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    let all_formats = [
        VertexFormat::Unorm8x2,
        VertexFormat::Snorm8x2,
        VertexFormat::Uint8x2,
        VertexFormat::Sint8x2,
        VertexFormat::Unorm8x4,
        VertexFormat::Snorm8x4,
        VertexFormat::Uint8x4,
        VertexFormat::Sint8x4,
        VertexFormat::Float16,
        VertexFormat::Unorm16,
        VertexFormat::Snorm16,
        VertexFormat::Uint16,
        VertexFormat::Sint16,
        VertexFormat::Float16x2,
        VertexFormat::Unorm16x2,
        VertexFormat::Snorm16x2,
        VertexFormat::Uint16x2,
        VertexFormat::Sint16x2,
        VertexFormat::Float16x4,
        VertexFormat::Unorm16x4,
        VertexFormat::Snorm16x4,
        VertexFormat::Uint16x4,
        VertexFormat::Sint16x4,
        VertexFormat::Float32,
        VertexFormat::Float32x2,
        VertexFormat::Float32x3,
        VertexFormat::Float32x4,
        VertexFormat::Uint32,
        VertexFormat::Uint32x2,
        VertexFormat::Uint32x3,
        VertexFormat::Uint32x4,
        VertexFormat::Sint32,
        VertexFormat::Sint32x2,
        VertexFormat::Sint32x3,
        VertexFormat::Sint32x4,
        VertexFormat::Unorm10_10_10_2,
    ];
    let mut offset = 0u32;
    let elements: Vec<VertexElement> = all_formats
        .iter()
        .enumerate()
        .map(|(loc, &format)| {
            let el = VertexElement::new(loc as u32, (loc % 8) as u32, offset, format);
            offset += format.size();
            el
        })
        .collect();
    let pipeline = host.create_graphics_pipeline(&make(&elements)).unwrap();
    host.destroy_graphics_pipeline(pipeline);

    // Duplicate location, out-of-range buffer slot, and offset overflow.
    let dup = [
        VertexElement::new(0, 0, 0, VertexFormat::Unorm8x4),
        VertexElement::new(0, 1, 0, VertexFormat::Sint16x2),
    ];
    assert_eq!(
        host.create_graphics_pipeline(&make(&dup)),
        Err(GpuError::InvalidArgument("duplicate vertex location"))
    );
    let bad_slot = [VertexElement::new(0, 8, 0, VertexFormat::Unorm10_10_10_2)];
    assert_eq!(
        host.create_graphics_pipeline(&make(&bad_slot)),
        Err(GpuError::Unsupported("vertex element limits"))
    );
    let overflow = [VertexElement::new(
        0,
        0,
        u32::MAX - 2,
        VertexFormat::Float16x2,
    )];
    assert_eq!(
        host.create_graphics_pipeline(&make(&overflow)),
        Err(GpuError::OutOfRange)
    );

    // Stride and offset checks on `set_vertex_buffers`.
    let vbuf = host
        .create_buffer(&BufferDesc::new(32, BufferUsage::VERTEX))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    assert_eq!(
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vbuf,
                offset: 0,
                stride: 0,
                size: 16,
            }]
        ),
        Err(GpuError::OutOfRange)
    );
    assert_eq!(
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vbuf,
                offset: 24,
                stride: 4,
                size: 10,
            }]
        ),
        Err(GpuError::OutOfRange)
    );
    host.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 2,
            stride: 6,
            size: 30,
        }],
    )
    .unwrap();
    host.end_command_list(list).unwrap();
    host.destroy_command_list(list);
    host.destroy_buffer(vbuf);
    host.destroy_root_signature(root_signature);
}

#[test]
fn buffer_view_descriptors_validate_alignment_and_structured_size() {
    use crate::descriptor::BufferView;
    let host = MockHost::new();
    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            6,
        ))
        .unwrap();
    let cbv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ConstantBufferView,
            2,
        ))
        .unwrap();
    let uav = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            2,
        ))
        .unwrap();

    // Valid raw and structured views (including size 0 and large stride/record count).
    for heap in [cbv, srv, uav] {
        host.write_descriptors(
            heap,
            0,
            &[
                Descriptor::Buffer(BufferView::raw(0x1000, 64)),
                Descriptor::Buffer(BufferView::structured(0x2000, 64, 16)),
            ],
        )
        .unwrap();
    }
    host.write_descriptors(
        srv,
        2,
        &[
            Descriptor::Buffer(BufferView::structured(0x3000, 0, 16)),
            Descriptor::Buffer(BufferView::structured(0x4000, 0x1_0000, 0x4000)),
        ],
    )
    .unwrap();

    // Non-multiple structured size, formatted+structured, and unaligned addresses fail.
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::structured(0x1000, 65, 16))],
        ),
        Err(GpuError::InvalidArgument("structured buffer view size"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::structured(0x1000, 64, 16)
            })],
        ),
        Err(GpuError::InvalidArgument(
            "structured buffer view cannot have a format"
        ))
    );
    assert_eq!(
        host.write_descriptors(srv, 0, &[Descriptor::Buffer(BufferView::raw(0x1002, 64))]),
        Err(GpuError::InvalidArgument("buffer view alignment"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView::structured(0x1002, 64, 16))],
        ),
        Err(GpuError::InvalidArgument("buffer view alignment"))
    );

    // RFC 0012 section 8: typed buffer views on MockHost (rows 1-9),
    // including element-aligned sub-4-byte formats (#546).
    assert!(host.features().typed_buffer_views);
    host.write_descriptors(
        srv,
        0,
        &[
            Descriptor::Buffer(BufferView {
                format: Some(Format::R8Unorm),
                ..BufferView::raw(0x1000, 1)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R8Uint),
                ..BufferView::raw(0x1001, 1)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(0x1002, 2)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R8G8Uint),
                ..BufferView::raw(0x1002, 2)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R32Uint),
                ..BufferView::raw(0x1000, 16)
            }),
            Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32B32A32Float),
                ..BufferView::raw(0x1000, 0)
            }),
        ],
    )
    .unwrap();
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(0x1001, 2)
            })],
        ),
        Err(GpuError::InvalidArgument("typed buffer view alignment"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R16Uint),
                ..BufferView::raw(0x1003, 2)
            })],
        ),
        Err(GpuError::InvalidArgument("typed buffer view alignment"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R8G8Uint),
                ..BufferView::raw(0x1001, 2)
            })],
        ),
        Err(GpuError::InvalidArgument("typed buffer view alignment"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Float),
                ..BufferView::raw(0x1002, 64)
            })],
        ),
        Err(GpuError::InvalidArgument("typed buffer view alignment"))
    );
    assert_eq!(
        host.write_descriptors(
            cbv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::Bc1Unorm),
                ..BufferView::raw(0x1000, 64)
            })],
        ),
        Err(GpuError::InvalidArgument("typed constant buffer view"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::D32Float),
                ..BufferView::raw(0x1000, 64)
            })],
        ),
        Err(GpuError::Unsupported("typed buffer view format"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32Float),
                ..BufferView::raw(0x1004, 12)
            })],
        ),
        Err(GpuError::InvalidArgument("typed buffer view size"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32G32Float),
                ..BufferView::raw(0x1004, 16)
            })],
        ),
        Err(GpuError::InvalidArgument("typed buffer view alignment"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Uint),
                ..BufferView::raw(1u64 << 48, (u64::from(u32::MAX) + 1) * 4)
            })],
        ),
        Err(GpuError::Unsupported("buffer view size"))
    );
    assert_eq!(
        host.write_descriptors(
            srv,
            0,
            &[Descriptor::Buffer(BufferView {
                format: Some(Format::R32Uint),
                ..BufferView::raw(1u64 << 48, 16)
            })],
        ),
        Err(GpuError::Unsupported("buffer address above 48 bits"))
    );

    host.destroy_descriptor_heap(uav);
    host.destroy_descriptor_heap(cbv);
    host.destroy_descriptor_heap(srv);
}

#[test]
fn stencil_aspect_rules_cover_views_copies_attachments_and_descriptors() {
    let host = MockHost::new();
    let ds_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage {
                sampled: true,
                depth_stencil: true,
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let ds_copy_dst = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    let stencil_view = host
        .create_texture_view(&TextureViewDesc {
            aspect: TextureAspect::Stencil,
            ..TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint)
        })
        .unwrap();
    let depth_only_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            TextureUsage::SAMPLED,
        ))
        .unwrap();
    assert_eq!(
        host.create_texture_view(&TextureViewDesc {
            aspect: TextureAspect::Stencil,
            ..TextureViewDesc::level_zero(depth_only_tex, Format::D32Float)
        }),
        Err(GpuError::InvalidArgument(
            "view aspect does not match the format"
        ))
    );

    let srv = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            1,
        ))
        .unwrap();
    let uav = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::UnorderedAccessView,
            2,
        ))
        .unwrap();
    host.write_descriptors(srv, 0, &[Descriptor::Texture(stencil_view)])
        .unwrap();
    assert_eq!(
        host.write_descriptors(uav, 0, &[Descriptor::StorageTexture(stencil_view)]),
        Err(GpuError::InvalidArgument(
            "texture is not an unordered access"
        ))
    );

    // Even if a texture carries `unordered_access`, stencil views are refused for UAV/storage writes.
    let ds_uav_tex = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32FloatS8Uint,
            TextureUsage {
                sampled: true,
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))
        .unwrap();
    let ds_uav_stencil_view = host
        .create_texture_view(&TextureViewDesc {
            aspect: TextureAspect::Stencil,
            ..TextureViewDesc::level_zero(ds_uav_tex, Format::D32FloatS8Uint)
        })
        .unwrap();
    assert_eq!(
        host.write_descriptors(uav, 0, &[Descriptor::StorageTexture(ds_uav_stencil_view)]),
        Err(GpuError::InvalidArgument(
            "storage texture view cannot name stencil aspect"
        ))
    );
    assert_eq!(
        host.write_descriptors(uav, 1, &[Descriptor::Texture(ds_uav_stencil_view)]),
        Err(GpuError::InvalidArgument(
            "storage texture view cannot name stencil aspect"
        ))
    );

    let buf = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    assert_eq!(
        host.clear_depth_stencil(list, stencil_view, 1.0, 0),
        Err(GpuError::InvalidArgument("depth view is not depth"))
    );
    assert_eq!(
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&[]).with_depth(DepthAttachment::clear(stencil_view, 1.0)),
        ),
        Err(GpuError::InvalidArgument(
            "depth attachment view is not depth"
        ))
    );
    assert_eq!(
        host.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 1,
                row_pitch: 4,
                slice_pitch: 16,
                texture: TextureSubresource::whole(ds_tex, TextureAspect::Stencil),
                extent: Extent3::new(4, 4, 1),
            },
        ),
        Err(GpuError::InvalidArgument(
            "buffer offset is not texel-aligned"
        ))
    );
    host.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: buf,
            buffer_offset: 4,
            row_pitch: 4,
            slice_pitch: 16,
            texture: TextureSubresource::whole(ds_tex, TextureAspect::Stencil),
            extent: Extent3::new(4, 4, 1),
        },
    )
    .unwrap();
    host.copy_texture(
        list,
        &TextureCopy {
            src: TextureSubresource::whole(ds_tex, TextureAspect::Stencil),
            dst: TextureSubresource::whole(ds_copy_dst, TextureAspect::Stencil),
            extent: Extent3::new(4, 4, 1),
        },
    )
    .unwrap();
    host.end_command_list(list).unwrap();

    host.destroy_command_list(list);
    host.destroy_buffer(buf);
    host.destroy_descriptor_heap(uav);
    host.destroy_descriptor_heap(srv);
    host.destroy_texture_view(ds_uav_stencil_view);
    host.destroy_texture(ds_uav_tex);
    host.destroy_texture_view(stencil_view);
    host.destroy_texture(depth_only_tex);
    host.destroy_texture(ds_copy_dst);
    host.destroy_texture(ds_tex);
}

#[test]
fn signal_fence_wakes_waiter_and_ignores_non_advancing_values() {
    use std::sync::{Arc, mpsc};

    let host = Arc::new(MockHost::new());
    let fence = host.create_fence(2).unwrap();

    // Non-advancing signals (`<= current`) are no-ops and leave the value intact.
    assert_eq!(host.signal_fence(fence, 0), Ok(()));
    assert_eq!(host.signal_fence(fence, 2), Ok(()));
    assert_eq!(host.fence_value(fence), Ok(2));

    // A thread blocked in `wait_fence` wakes when the CPU signals past the target.
    let (entered_tx, entered_rx) = mpsc::channel();
    let other = Arc::clone(&host);
    let waiter = std::thread::spawn(move || {
        let _ = entered_tx.send(());
        other.wait_fence(fence, 5, Some(5_000_000_000))
    });
    entered_rx.recv().unwrap();
    std::thread::sleep(Duration::from_millis(10));

    assert_eq!(host.signal_fence(fence, 5), Ok(()));
    assert_eq!(waiter.join().unwrap(), Ok(()));
    assert_eq!(host.fence_value(fence), Ok(5));

    // Non-advancing after an advance is still a no-op.
    assert_eq!(host.signal_fence(fence, 3), Ok(()));
    assert_eq!(host.signal_fence(fence, 5), Ok(()));
    assert_eq!(host.fence_value(fence), Ok(5));

    // Stale or destroyed fence returns InvalidHandle.
    host.destroy_fence(fence);
    assert_eq!(host.signal_fence(fence, 6), Err(GpuError::InvalidHandle));
}

#[test]
fn device_host_coherent_respects_capability_and_buffer_host_ptr() {
    let desc = BufferDesc::new(
        64,
        BufferUsage {
            shader_read: true,
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::DeviceHostCoherent);

    let tex_desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
        .in_memory(MemoryClass::DeviceHostCoherent);

    // Disabled by default: fails closed with Unsupported.
    let disabled = MockHost::new();
    assert!(!disabled.features().device_host_coherent_buffers);
    assert_eq!(disabled.features().device_host_coherent_heap_bytes, 0);
    assert_eq!(
        disabled.create_buffer(&desc),
        Err(GpuError::Unsupported(
            "device-local host-coherent memory unavailable"
        ))
    );
    assert_eq!(
        disabled.create_texture(&tex_desc),
        Err(GpuError::Unsupported(
            "device-local host-coherent textures are unsupported"
        ))
    );

    // Enabled: supports create, buffer_address, map_buffer, and buffer_host_ptr.
    let heap_bytes = 24u64 << 30;
    let host = MockHost::new().with_device_host_coherent(heap_bytes);
    assert!(host.features().device_host_coherent_buffers);
    assert_eq!(host.features().device_host_coherent_heap_bytes, heap_bytes);
    assert_eq!(
        host.create_texture(&tex_desc),
        Err(GpuError::Unsupported(
            "device-local host-coherent textures are unsupported"
        ))
    );

    let buf = host.create_buffer(&desc).unwrap();
    assert_eq!(host.buffer_desc(buf).unwrap(), desc);
    assert_ne!(host.buffer_address(buf).unwrap(), 0);

    let ptr = host.buffer_host_ptr(buf).unwrap();
    assert!(!ptr.is_null());

    // Growing the slot Vec with extra buffers keeps the heap Vec pointer stable.
    let mut extras = Vec::new();
    for _ in 0..32 {
        extras.push(host.create_buffer(&desc).unwrap());
    }
    assert_eq!(host.buffer_host_ptr(buf).unwrap(), ptr);

    // Write via buffer_host_ptr, read back via map_buffer.
    let payload: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    // SAFETY: `buf` is live, 64 bytes long, and not accessed concurrently.
    unsafe {
        std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
    }
    let mut range = host.map_buffer(buf, 0, 8).unwrap();
    // Calling buffer_host_ptr does not conflict with an active MappedRange.
    assert_eq!(host.buffer_host_ptr(buf).unwrap(), ptr);
    let mut back = [0u8; 8];
    range.read(0, &mut back).unwrap();
    assert_eq!(back, payload);
    host.unmap_buffer(range);

    // Non-host-visible Device buffer refuses buffer_host_ptr.
    let dev = host
        .create_buffer(&BufferDesc::new(64, BufferUsage::VERTEX))
        .unwrap();
    assert_eq!(
        host.buffer_host_ptr(dev),
        Err(GpuError::Unsupported("device-local memory is not mappable"))
    );

    for extra in extras {
        host.destroy_buffer(extra);
    }
    host.destroy_buffer(dev);
    host.destroy_buffer(buf);
    assert_eq!(host.buffer_host_ptr(buf), Err(GpuError::InvalidHandle));
}

#[test]
fn buffer_address_ranges_track_live_buffers_and_deferred_unmap() {
    use crate::trace::RecordingHost;

    let host = RecordingHost::new(Box::new(MockHost::new()));
    assert_eq!(host.buffer_address_generation(), Some(0));
    assert_eq!(
        host.buffer_address_ranges(),
        BufferAddressRanges {
            generation: 0,
            ranges: Vec::new(),
        }
    );

    let a = host
        .create_buffer(&BufferDesc::new(128, BufferUsage::STAGING).in_memory(MemoryClass::Upload))
        .unwrap();
    let addr_a = host.buffer_address(a).unwrap();
    assert_eq!(host.buffer_address_generation(), Some(1));
    assert_eq!(
        host.buffer_address_ranges(),
        BufferAddressRanges {
            generation: 1,
            ranges: vec![BufferAddressRange {
                base: addr_a,
                size: 128,
            }],
        }
    );
    // Reads do not advance generation.
    assert_eq!(host.buffer_address_generation(), Some(1));

    // Destroying a mapped buffer keeps its range live until unmap.
    let mapped = host.map_buffer(a, 0, 16).unwrap();
    host.destroy_buffer(a);
    assert_eq!(host.buffer_address_generation(), Some(1));
    assert_eq!(
        host.buffer_address_ranges(),
        BufferAddressRanges {
            generation: 1,
            ranges: vec![BufferAddressRange {
                base: addr_a,
                size: 128,
            }],
        }
    );
    host.unmap_buffer(mapped);
    assert_eq!(host.buffer_address_generation(), Some(2));
    assert_eq!(
        host.buffer_address_ranges(),
        BufferAddressRanges {
            generation: 2,
            ranges: Vec::new(),
        }
    );

    // Destroying an already-destroyed id does not bump generation.
    host.destroy_buffer(a);
    assert_eq!(host.buffer_address_generation(), Some(2));

    // Diagnostic queries did not mark the trace unrecordable.
    assert!(host.trace().is_ok());
}

#[test]
fn direct_command_list_keeps_separate_roots_and_kind_rules() {
    use crate::command::{
        ColorAttachment, DispatchArgs, DrawArgs, RenderPassDesc, RootConstants, ScissorRect,
        Viewport,
    };
    use crate::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, RootParameter, RootSignatureDesc, ShaderCode,
        ShaderDesc, ShaderStage,
    };

    const {
        assert!(CommandListKind::Graphics.allows_graphics());
        assert!(!CommandListKind::Graphics.allows_compute());
        assert!(CommandListKind::Graphics.allows_clears());
        assert!(!CommandListKind::Compute.allows_graphics());
        assert!(CommandListKind::Compute.allows_compute());
        assert!(CommandListKind::Compute.allows_clears());
        assert!(CommandListKind::Direct.allows_graphics());
        assert!(CommandListKind::Direct.allows_compute());
        assert!(CommandListKind::Direct.allows_clears());
        assert!(!CommandListKind::Copy.allows_graphics());
        assert!(!CommandListKind::Copy.allows_compute());
        assert!(!CommandListKind::Copy.allows_clears());
    }

    let host = MockHost::new();
    let gfx_params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let cmp_params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 1,
    }];
    let gfx_sig = host
        .create_root_signature(&RootSignatureDesc::new(&gfx_params))
        .unwrap();
    let cmp_sig = host
        .create_root_signature(&RootSignatureDesc::new(&cmp_params))
        .unwrap();
    let words = [0x0723_0203u32, 0x0001_0000];
    let gfx_pipe = host
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: gfx_sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&words), "vs"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&words), "fs"),
            vertices: &[],
            topology: crate::pipeline::PrimitiveTopology::TriangleList,
            render_targets: &[crate::pipeline::RenderTargetState::new(
                Format::R8G8B8A8Unorm,
            )],
            depth_format: None,
            depth: crate::pipeline::DepthState::disabled(),
            raster: crate::pipeline::RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let cmp_pipe = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            cmp_sig,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "cs"),
        ))
        .unwrap();
    let rt = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::RENDER_TARGET,
        ))
        .unwrap();
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(rt, Format::R8G8B8A8Unorm))
        .unwrap();

    // Existing Graphics / Compute / Copy WRONG_KIND rules stay unchanged.
    let gfx_only = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(gfx_only).unwrap();
    assert_eq!(
        host.bind_compute_pipeline(gfx_only, cmp_pipe),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    assert_eq!(
        host.dispatch(gfx_only, DispatchArgs::new(1, 1, 1)),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    host.end_command_list(gfx_only).unwrap();
    host.destroy_command_list(gfx_only);

    let cmp_only = host.create_command_list(CommandListKind::Compute).unwrap();
    host.begin_command_list(cmp_only).unwrap();
    assert_eq!(
        host.bind_graphics_pipeline(cmp_only, gfx_pipe),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    assert_eq!(
        host.draw(cmp_only, DrawArgs::new(3)),
        Err(GpuError::InvalidArgument(
            "command list kind does not allow this"
        ))
    );
    host.end_command_list(cmp_only).unwrap();
    host.destroy_command_list(cmp_only);

    // Direct list allows both, rejects unbound side, rejects dispatch in pass,
    // and keeps active root tracking per pipeline bind point.
    let direct = host.create_command_list(CommandListKind::Direct).unwrap();
    host.begin_command_list(direct).unwrap();
    host.bind_graphics_pipeline(direct, gfx_pipe).unwrap();
    // Graphics sig allows 2 constant dwords.
    host.set_root_constants(direct, RootConstants::new(0, &[1, 2]))
        .unwrap();
    // Only graphics pipeline bound: dispatch refused.
    assert_eq!(
        host.dispatch(direct, DispatchArgs::new(1, 1, 1)),
        Err(GpuError::InvalidArgument("dispatch needs a bound pipeline"))
    );
    // Reset and test compute-only bound: draw refused.
    host.end_command_list(direct).unwrap();
    host.reset_command_list(direct).unwrap();
    host.begin_command_list(direct).unwrap();
    host.bind_compute_pipeline(direct, cmp_pipe).unwrap();
    // Active root is compute (1 dword max): 2 dwords refused.
    assert_eq!(
        host.set_root_constants(direct, RootConstants::new(0, &[1, 2])),
        Err(GpuError::InvalidArgument(
            "root constants exceed the signature"
        ))
    );
    host.set_root_constants(direct, RootConstants::new(0, &[7]))
        .unwrap();
    host.begin_render_pass(
        direct,
        &RenderPassDesc::color(&[ColorAttachment::load(rt_view)]),
    )
    .unwrap();
    assert_eq!(
        host.draw(direct, DrawArgs::new(3)),
        Err(GpuError::InvalidArgument("draw needs a bound pipeline"))
    );
    assert_eq!(
        host.dispatch(direct, DispatchArgs::new(1, 1, 1)),
        Err(GpuError::InvalidArgument("dispatch inside a render pass"))
    );
    host.end_render_pass(direct).unwrap();
    host.dispatch(direct, DispatchArgs::new(1, 1, 1)).unwrap();

    // Rebinding graphics switches active root back to graphics (2 dwords ok).
    host.bind_graphics_pipeline(direct, gfx_pipe).unwrap();
    host.set_root_constants(direct, RootConstants::new(0, &[3, 4]))
        .unwrap();
    host.begin_render_pass(
        direct,
        &RenderPassDesc::color(&[ColorAttachment::load(rt_view)]),
    )
    .unwrap();
    host.set_viewports(direct, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
        .unwrap();
    host.set_scissors(direct, &[ScissorRect::new(0, 0, 4, 4)])
        .unwrap();
    assert_eq!(
        host.dispatch(direct, DispatchArgs::new(1, 1, 1)),
        Err(GpuError::InvalidArgument("dispatch inside a render pass"))
    );
    host.draw(direct, DrawArgs::new(3)).unwrap();
    host.end_render_pass(direct).unwrap();
    host.dispatch(direct, DispatchArgs::new(1, 1, 1)).unwrap();
    host.end_command_list(direct).unwrap();

    host.destroy_command_list(direct);
    host.destroy_texture_view(rt_view);
    host.destroy_texture(rt);
    host.destroy_compute_pipeline(cmp_pipe);
    host.destroy_graphics_pipeline(gfx_pipe);
    host.destroy_root_signature(cmp_sig);
    host.destroy_root_signature(gfx_sig);
}
