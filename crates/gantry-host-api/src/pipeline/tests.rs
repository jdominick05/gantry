use super::*;
use crate::descriptor::{CompareOp, DescriptorKind, SamplerDesc};
use crate::error::GpuError;
use crate::handle::RootSignatureId;
use crate::resource::Format;

#[test]
fn no_stencil_is_the_default_and_the_defaults_are_d3d12s() {
    assert_eq!(DepthState::default().stencil, None);
    assert_eq!(DepthState::disabled().stencil, None);
    // D3D12_DEFAULT_STENCIL_{READ,WRITE}_MASK and a pass-through face.
    let state = StencilState::default();
    assert_eq!((state.read_mask, state.write_mask), (0xff, 0xff));
    for face in [state.front, state.back] {
        assert_eq!(face.compare, CompareOp::Always);
        assert_eq!(
            (face.fail, face.pass, face.depth_fail),
            (StencilOp::Keep, StencilOp::Keep, StencilOp::Keep)
        );
    }
    // The same face on both sides, then each part replaced on its own.
    let write = StencilFaceState::keep().with_pass(StencilOp::Replace);
    let test = StencilFaceState::keep()
        .with_compare(CompareOp::Equal)
        .with_fail(StencilOp::Zero)
        .with_depth_fail(StencilOp::Invert);
    let both = StencilState::new(write).with_masks(0x0f, 0xf0);
    assert_eq!(both.front, both.back);
    assert_eq!((both.read_mask, both.write_mask), (0x0f, 0xf0));
    let split = both.with_faces(write, test);
    assert_eq!(split.front, write);
    assert_eq!(split.back, test);
    assert_eq!(test.compare, CompareOp::Equal);
    assert_eq!(test.fail, StencilOp::Zero);
    assert_eq!(test.pass, StencilOp::Keep);
    assert_eq!(test.depth_fail, StencilOp::Invert);
    // The builder changes the stencil and nothing of the depth test.
    let depth = DepthState::default().with_stencil(split);
    assert_eq!(depth.stencil, Some(split));
    assert_eq!(
        (depth.test, depth.write, depth.compare),
        (true, true, CompareOp::LessEqual)
    );
    assert_eq!(depth.without_stencil(), DepthState::default());
}

#[test]
fn a_stencil_state_needs_a_stencil_plane() {
    let none = DepthState::disabled();
    let with = DepthState::disabled().with_stencil(StencilState::default());
    for format in [
        None,
        Some(Format::D16Unorm),
        Some(Format::D32Float),
        Some(Format::D24UnormS8Uint),
        Some(Format::D32FloatS8Uint),
    ] {
        assert_eq!(check_stencil_format(format, &none), Ok(()), "{format:?}");
    }
    for format in [None, Some(Format::D16Unorm), Some(Format::D32Float)] {
        assert_eq!(
            check_stencil_format(format, &with),
            Err(GpuError::InvalidArgument(
                "stencil state without a stencil format"
            )),
            "{format:?}"
        );
    }
    for format in [Format::D24UnormS8Uint, Format::D32FloatS8Uint] {
        assert_eq!(check_stencil_format(Some(format), &with), Ok(()));
    }
}

#[test]
fn no_depth_bounds_test_is_the_default_and_the_range_is_checked() {
    // Off in both presets, and the builder changes nothing else.
    assert!(!DepthState::default().depth_bounds_test);
    assert!(!DepthState::disabled().depth_bounds_test);
    let on = DepthState::default().with_depth_bounds_test(true);
    assert!(on.depth_bounds_test);
    assert_eq!(
        (on.test, on.write, on.compare, on.stencil),
        (true, true, CompareOp::LessEqual, None)
    );
    assert_eq!(on.with_depth_bounds_test(false), DepthState::default());

    // A bounds test needs a depth attachment, depth-only included; the
    // off state needs nothing.
    let off = DepthState::disabled();
    for format in [
        None,
        Some(Format::D16Unorm),
        Some(Format::D32Float),
        Some(Format::D24UnormS8Uint),
        Some(Format::D32FloatS8Uint),
    ] {
        assert_eq!(
            check_depth_bounds_format(format, &off),
            Ok(()),
            "{format:?}"
        );
    }
    let refusing = Err(GpuError::InvalidArgument(
        "depth bounds without a depth format",
    ));
    assert_eq!(check_depth_bounds_format(None, &on), refusing);
    for format in [
        Format::D16Unorm,
        Format::D32Float,
        Format::D24UnormS8Uint,
        Format::D32FloatS8Uint,
    ] {
        assert_eq!(
            check_depth_bounds_format(Some(format), &on),
            Ok(()),
            "{format:?}"
        );
    }

    // The range: both endpoints and every interior range pass, whatever
    // is outside `[0, 1]`, inverted or NaN refuses by name.
    for (min, max) in [(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.25, 0.75)] {
        assert_eq!(check_depth_bounds_range(min, max), Ok(()), "{min}..={max}");
    }
    let range = Err(GpuError::InvalidArgument("depth bounds range"));
    for (min, max) in [
        (-f32::EPSILON, 1.0),
        (0.0, 1.0 + f32::EPSILON),
        (0.75, 0.25),
        (f32::NAN, 1.0),
        (0.0, f32::NAN),
        (f32::NEG_INFINITY, f32::INFINITY),
    ] {
        assert_eq!(check_depth_bounds_range(min, max), range, "{min}..={max}");
    }
}

#[test]
fn conservative_raster_is_off_unless_set() {
    assert_eq!(
        RasterState::default().conservative_raster,
        ConservativeRaster::Off
    );
    let on = RasterState::default().with_conservative_raster(ConservativeRaster::Overestimate);
    assert_eq!(on.conservative_raster, ConservativeRaster::Overestimate);
    // The builder changes the mode and nothing else.
    assert_eq!(
        (on.fill, on.cull, on.front_face, on.depth_clip),
        (FillMode::Solid, CullMode::None, FrontFace::Clockwise, true)
    );
    assert_eq!(
        on.with_conservative_raster(ConservativeRaster::Off),
        RasterState::default()
    );
}

#[test]
fn a_render_target_writes_every_channel_unless_a_mask_is_set() {
    let target = RenderTargetState::new(Format::R8G8B8A8Unorm);
    assert_eq!(target.write_mask, ColorWriteMask::ALL);
    assert_eq!(ColorWriteMask::default(), ColorWriteMask::ALL);
    assert_eq!(ColorWriteMask::ALL.bits(), 0b1111);
    // The mask is part of the state: two targets that differ only in it
    // are different targets, and the blend is untouched by it.
    let masked = target.with_write_mask(ColorWriteMask::RED | ColorWriteMask::BLUE);
    assert_ne!(masked, target);
    assert_eq!(masked.blend, target.blend);
    assert_eq!(masked.write_mask.bits(), 0b0101);
    assert_eq!(masked.with_write_mask(ColorWriteMask::ALL), target);
    assert_eq!(
        target.with_blend(BlendState::alpha()).write_mask,
        ColorWriteMask::ALL
    );
    assert_eq!(
        masked.with_blend(BlendState::alpha()).write_mask,
        masked.write_mask
    );
}

#[test]
fn a_write_mask_is_four_bits_in_d3d12_order() {
    let channels = [
        ColorWriteMask::RED,
        ColorWriteMask::GREEN,
        ColorWriteMask::BLUE,
        ColorWriteMask::ALPHA,
    ];
    for (index, channel) in channels.into_iter().enumerate() {
        assert_eq!(channel.bits(), 1 << index);
        assert!(ColorWriteMask::ALL.contains(channel));
        assert!(!ColorWriteMask::NONE.contains(channel));
    }
    assert_eq!(ColorWriteMask::NONE.bits(), 0);
    assert!(ColorWriteMask::NONE.contains(ColorWriteMask::NONE));
    for bits in 0..=15u8 {
        let mask = ColorWriteMask::from_bits(bits).unwrap();
        assert_eq!(mask.bits(), bits);
        assert_eq!(
            channels
                .into_iter()
                .fold(ColorWriteMask::NONE, |all, channel| {
                    if mask.contains(channel) {
                        all | channel
                    } else {
                        all
                    }
                }),
            mask
        );
    }
    // A bit above the fourth is not a channel, so no mask holds it.
    for bits in 16..=255u8 {
        assert_eq!(ColorWriteMask::from_bits(bits), None, "{bits:#x}");
    }
    assert_eq!(
        ColorWriteMask::RED.union(ColorWriteMask::ALPHA),
        ColorWriteMask::from_bits(0b1001).unwrap()
    );
}

#[test]
fn shader_code_keeps_its_encoding() {
    let words = [0x0723_0203u32, 0x0001_0000];
    let spirv = ShaderCode::Spirv(&words);
    assert_eq!(spirv.format(), ShaderFormat::Spirv);
    assert_eq!(spirv.byte_len(), 8);
    assert!(!spirv.is_empty());

    let dxil = ShaderCode::Dxil(b"DXBC");
    assert_eq!(dxil.format(), ShaderFormat::Dxil);
    assert_eq!(dxil.byte_len(), 4);

    assert!(ShaderCode::Spirv(&[]).is_empty());
    assert!(ShaderCode::Dxil(&[]).is_empty());

    let desc = ShaderDesc::new(ShaderStage::Fragment, dxil, "main");
    assert_eq!(desc.code.format(), ShaderFormat::Dxil);
    assert_eq!(desc.entry_point, "main");
}

#[test]
fn vertex_attributes_size_the_slots_they_read() {
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x3),
        VertexElement::new(1, 2, 12, VertexFormat::Float32x2),
    ];
    assert_eq!(VertexFormat::Float32x3.size(), 12);
    assert_eq!(VertexFormat::Uint32x4.size(), 16);

    let expected = [
        (VertexFormat::Unorm8x2, 2, 1),
        (VertexFormat::Snorm8x2, 2, 1),
        (VertexFormat::Uint8x2, 2, 1),
        (VertexFormat::Sint8x2, 2, 1),
        (VertexFormat::Unorm8x4, 4, 1),
        (VertexFormat::Snorm8x4, 4, 1),
        (VertexFormat::Uint8x4, 4, 1),
        (VertexFormat::Sint8x4, 4, 1),
        (VertexFormat::Float16, 2, 2),
        (VertexFormat::Unorm16, 2, 2),
        (VertexFormat::Snorm16, 2, 2),
        (VertexFormat::Uint16, 2, 2),
        (VertexFormat::Sint16, 2, 2),
        (VertexFormat::Float16x2, 4, 2),
        (VertexFormat::Unorm16x2, 4, 2),
        (VertexFormat::Snorm16x2, 4, 2),
        (VertexFormat::Uint16x2, 4, 2),
        (VertexFormat::Sint16x2, 4, 2),
        (VertexFormat::Float16x4, 8, 2),
        (VertexFormat::Unorm16x4, 8, 2),
        (VertexFormat::Snorm16x4, 8, 2),
        (VertexFormat::Uint16x4, 8, 2),
        (VertexFormat::Sint16x4, 8, 2),
        (VertexFormat::Float32, 4, 4),
        (VertexFormat::Float32x2, 8, 4),
        (VertexFormat::Float32x3, 12, 4),
        (VertexFormat::Float32x4, 16, 4),
        (VertexFormat::Uint32, 4, 4),
        (VertexFormat::Uint32x2, 8, 4),
        (VertexFormat::Uint32x3, 12, 4),
        (VertexFormat::Uint32x4, 16, 4),
        (VertexFormat::Sint32, 4, 4),
        (VertexFormat::Sint32x2, 8, 4),
        (VertexFormat::Sint32x3, 12, 4),
        (VertexFormat::Sint32x4, 16, 4),
        (VertexFormat::Unorm10_10_10_2, 4, 4),
    ];
    for (format, size, align) in expected {
        assert_eq!(format.size(), size, "{format:?} size");
        assert_eq!(format.alignment(), align, "{format:?} alignment");
    }

    let desc = GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(0, 0),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Dxil(&[]), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Dxil(&[]), "ps"),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &[],
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    // Slot 2 is bound even though slot 1 is not used.
    assert_eq!(desc.vertex_slot_count(), 3);
    assert!(!desc.has_depth());

    let empty = GraphicsPipelineDesc {
        vertices: &[],
        ..desc
    };
    assert_eq!(empty.vertex_slot_count(), 0);
}

#[test]
fn topology_and_blend_defaults_are_the_boot_path() {
    assert_eq!(
        PrimitiveTopology::default(),
        PrimitiveTopology::TriangleList
    );
    assert_eq!(
        PrimitiveTopology::TriangleList.vertices_per_primitive(),
        Some(3)
    );
    assert_eq!(
        PrimitiveTopology::RectList.vertices_per_primitive(),
        Some(3)
    );
    assert_eq!(
        PrimitiveTopology::TriangleStrip.vertices_per_primitive(),
        None
    );

    let replace = BlendState::replace();
    assert!(!replace.enabled);
    assert_eq!(BlendState::default(), replace);
    assert_eq!(replace.src, BlendFactor::One);
    assert_eq!(replace.dst, BlendFactor::Zero);
    assert_eq!(replace.op, BlendOp::Add);
    assert_eq!(replace.src_alpha, BlendFactor::One);
    assert_eq!(replace.dst_alpha, BlendFactor::Zero);
    assert_eq!(replace.alpha_op, BlendOp::Add);

    let alpha = BlendState::alpha();
    assert!(alpha.enabled);
    assert_eq!(alpha.src, BlendFactor::SrcAlpha);
    assert_eq!(alpha.dst, BlendFactor::OneMinusSrcAlpha);
    assert_eq!(alpha.op, BlendOp::Add);
    assert_eq!(alpha.src_alpha, BlendFactor::SrcAlpha);
    assert_eq!(alpha.dst_alpha, BlendFactor::OneMinusSrcAlpha);
    assert_eq!(alpha.alpha_op, BlendOp::Add);

    let separate = BlendState::separate(
        BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha,
        BlendOp::Add,
        BlendFactor::One,
        BlendFactor::Zero,
        BlendOp::Subtract,
    );
    assert!(separate.enabled);
    assert_eq!(separate.src, BlendFactor::SrcAlpha);
    assert_eq!(separate.dst, BlendFactor::OneMinusSrcAlpha);
    assert_eq!(separate.op, BlendOp::Add);
    assert_eq!(separate.src_alpha, BlendFactor::One);
    assert_eq!(separate.dst_alpha, BlendFactor::Zero);
    assert_eq!(separate.alpha_op, BlendOp::Subtract);

    assert!(RasterState::default().depth_clip);
    assert_eq!(DepthState::default().compare, CompareOp::LessEqual);
    assert!(!DepthState::disabled().test);
}

#[test]
fn table_ranges_and_root_parameters_are_plain_data() {
    const RANGES: [TableRange; 2] = [
        TableRange::new(DescriptorKind::ShaderResourceView, 4),
        TableRange::new(DescriptorKind::Sampler, 2),
    ];
    let parameters = [
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &RANGES,
        },
    ];
    // The table is t0-t3 and s0-s1 (RFC 0008 section 3), so the static
    // sampler takes s2: D3D12 refuses a signature whose registers overlap
    // (#149).
    let samplers = [StaticSampler {
        shader_register: 2,
        register_space: 0,
        desc: SamplerDesc::linear_wrap(),
    }];
    let desc = RootSignatureDesc::new(&parameters).with_static_samplers(&samplers);
    assert_eq!(desc.parameters.len(), 2);
    assert_eq!(desc.static_samplers.len(), 1);
    assert!(matches!(
        desc.parameters[0],
        RootParameter::Constants { dword_count: 8, .. }
    ));
    // A table's ranges are borrowed from the caller, so a signature built
    // from a runtime vector is expressible too.
    let runtime_ranges = vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)];
    let runtime = [RootParameter::Table {
        shader_register: 1,
        register_space: 0,
        ranges: &runtime_ranges,
    }];
    let desc = RootSignatureDesc::new(&runtime);
    assert_eq!(desc.parameters.len(), 1);
}

#[test]
fn compute_pipeline_desc_defaults_and_sets_subgroup_size() {
    let sig = RootSignatureId::new(0, 0);
    let shader = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "cs");
    let default_desc = ComputePipelineDesc::new(sig, shader);
    assert_eq!(default_desc.subgroup_size, None);
    let sized_desc = default_desc.with_subgroup_size(64);
    assert_eq!(sized_desc.subgroup_size, Some(64));
}

#[test]
fn mesh_pipeline_desc_ex_carries_the_base_unchanged_and_a_subgroup_size() {
    let spirv: &[u32] = &[];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = MeshPipelineDesc {
        root_signature: RootSignatureId::new(3, 5),
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(spirv), "ms"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(spirv), "ps"),
        render_targets: &targets,
        depth_format: Some(Format::D32Float),
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 4,
    };
    // No size by default, so the extended form of a description is the
    // landed one; the base is carried field for field.
    let default_desc = MeshPipelineDescEx::new(base);
    assert_eq!(default_desc.subgroup_size, None);
    assert_eq!(default_desc.fragment_subgroup_size, None);
    assert_eq!(default_desc.base.root_signature, RootSignatureId::new(3, 5));
    assert_eq!(default_desc.base.mesh.entry_point, "ms");
    assert_eq!(default_desc.base.fragment.entry_point, "ps");
    assert_eq!(default_desc.base.depth_format, Some(Format::D32Float));
    assert_eq!(default_desc.base.sample_count, 4);
    assert_eq!(default_desc.base.render_targets, &targets);
    // The size is set by the builder, replaces an earlier one, and leaves
    // the base alone.
    let sized = default_desc.with_subgroup_size(64);
    assert_eq!(sized.subgroup_size, Some(64));
    assert_eq!(sized.fragment_subgroup_size, None);
    assert_eq!(sized.with_subgroup_size(32).subgroup_size, Some(32));
    let frag_sized = sized.with_fragment_subgroup_size(32);
    assert_eq!(frag_sized.subgroup_size, Some(64));
    assert_eq!(frag_sized.fragment_subgroup_size, Some(32));
    assert_eq!(sized.base.sample_count, 4);
    assert_eq!(default_desc.subgroup_size, None);
    assert_eq!(default_desc.fragment_subgroup_size, None);
}

#[test]
fn graphics_pipeline_desc_ex_carries_the_base_unchanged_and_stage_subgroup_sizes() {
    let spirv: &[u32] = &[];
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = GraphicsPipelineDesc {
        root_signature: RootSignatureId::new(2, 7),
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(spirv), "vs"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(spirv), "ps"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: Some(Format::D32Float),
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let default_desc = GraphicsPipelineDescEx::new(base);
    assert_eq!(default_desc.vertex_subgroup_size, None);
    assert_eq!(default_desc.fragment_subgroup_size, None);
    assert_eq!(default_desc.base.root_signature, RootSignatureId::new(2, 7));
    assert_eq!(default_desc.base.vertex.entry_point, "vs");
    assert_eq!(default_desc.base.fragment.entry_point, "ps");
    assert_eq!(default_desc.base.depth_format, Some(Format::D32Float));
    assert_eq!(default_desc.base.render_targets, &targets);

    let vs_sized = default_desc.with_vertex_subgroup_size(32);
    assert_eq!(vs_sized.vertex_subgroup_size, Some(32));
    assert_eq!(vs_sized.fragment_subgroup_size, None);

    let both = vs_sized.with_fragment_subgroup_size(64);
    assert_eq!(both.vertex_subgroup_size, Some(32));
    assert_eq!(both.fragment_subgroup_size, Some(64));
    assert_eq!(
        both.with_fragment_subgroup_size(32).fragment_subgroup_size,
        Some(32)
    );
    assert_eq!(default_desc.vertex_subgroup_size, None);
    assert_eq!(default_desc.fragment_subgroup_size, None);
}

#[test]
fn depth_bias_blend_factors_vertex_bindings_and_sparse_slots_validate() {
    assert!(!DepthBias::NONE.is_enabled());
    assert!(DepthBias::new(1.0, 0.0, 0.0).is_enabled());
    assert!(DepthBias::new(0.0, 0.0, -1.5).is_enabled());
    assert!(!DepthBias::new(0.0, 0.5, 0.0).is_enabled());
    assert_eq!(check_depth_bias(DepthBias::NONE, false), Ok(()));
    assert_eq!(
        check_depth_bias(DepthBias::new(-2.0, 0.0, -1.0), false),
        Ok(())
    );
    assert_eq!(
        check_depth_bias(DepthBias::new(1.0, 0.01, 0.0), false),
        Err(GpuError::Unsupported("depth bias clamp"))
    );
    assert_eq!(
        check_depth_bias(DepthBias::new(1.0, 0.01, 0.0), true),
        Ok(())
    );
    for bad in [
        DepthBias::new(f32::NAN, 0.0, 0.0),
        DepthBias::new(0.0, f32::INFINITY, 0.0),
        DepthBias::new(0.0, 0.0, f32::NEG_INFINITY),
    ] {
        assert_eq!(
            check_depth_bias(bad, true),
            Err(GpuError::InvalidArgument("depth bias"))
        );
    }

    for f in [
        BlendFactor::ConstantColor,
        BlendFactor::OneMinusConstantColor,
        BlendFactor::ConstantAlpha,
        BlendFactor::OneMinusConstantAlpha,
    ] {
        assert!(f.uses_constant());
        assert!(!f.is_dual_source());
    }
    for f in [
        BlendFactor::Src1Color,
        BlendFactor::OneMinusSrc1Color,
        BlendFactor::Src1Alpha,
        BlendFactor::OneMinusSrc1Alpha,
    ] {
        assert!(!f.uses_constant());
        assert!(f.is_dual_source());
    }
    for f in [
        BlendFactor::DstAlpha,
        BlendFactor::OneMinusDstAlpha,
        BlendFactor::SrcAlphaSaturate,
    ] {
        assert!(!f.uses_constant());
        assert!(!f.is_dual_source());
    }

    let bindings = [VertexBindingDesc::vertex(0), VertexBindingDesc::instance(1)];
    assert_eq!(check_vertex_bindings(&bindings, 4), Ok(()));
    assert_eq!(
        check_vertex_bindings(
            &[VertexBindingDesc::vertex(1), VertexBindingDesc::instance(1)],
            4
        ),
        Err(GpuError::InvalidArgument("duplicate vertex binding slot"))
    );
    assert_eq!(
        check_vertex_bindings(&[VertexBindingDesc::instance(4)], 4),
        Err(GpuError::Unsupported("vertex element limits"))
    );

    let rt = RenderTargetState::new(Format::R8G8B8A8Unorm);
    let sparse = [Some(rt), None, Some(rt)];
    assert_eq!(
        check_render_target_slots(&[rt], Some(&sparse), true),
        Err(GpuError::InvalidArgument("conflicting render target lists"))
    );
    assert_eq!(
        check_render_target_slots(&[], Some(&sparse), false),
        Err(GpuError::Unsupported("sparse render targets"))
    );
    assert_eq!(check_render_target_slots(&[], Some(&sparse), true), Ok(()));
    assert_eq!(
        check_render_target_slots(&[], Some(&[Some(rt)]), false),
        Ok(())
    );
}
