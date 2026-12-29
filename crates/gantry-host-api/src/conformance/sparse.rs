//! The cases of the sparse capabilities.

use super::*;
use crate::command::FenceSignal;
use crate::sparse::{TILE_BYTES, TileMapping, TilePoolDesc, TileRegion};

/// `Features::sparse_textures`: reserved textures, tile pools, their mappings
/// and the counts of them.
pub(super) fn sparse_textures_follow_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
    let desc = TextureDesc {
        mip_levels: 10,
        ..TextureDesc::texture_2d(512, 512, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
    };
    let pool_desc = TilePoolDesc::new(4);
    if !host.features().sparse_textures {
        println!("conformance:   sparse textures not supported: refusal branch only");
        let resources = GpuError::Unsupported("sparse resources");
        let textures = GpuError::Unsupported("sparse textures");
        cx.refused(host.create_reserved_texture(&desc), resources);
        cx.refused(host.create_tile_pool(&pool_desc), resources);
        cx.refused(host.update_tile_mappings(&[]), resources);
        cx.refused(host.update_tile_mappings_fenced(&[], None, None), textures);
        cx.refused(host.sparse_memory_stats(), textures);
        return;
    }

    let stats = || host.sparse_memory_stats().unwrap();
    let texture = host.create_reserved_texture(&desc).unwrap();
    let tiling = host.texture_tiling(texture).unwrap();
    assert!(tiling.tile_width > 0 && tiling.tile_height > 0);
    assert!(tiling.first_tail_mip > 0 && tiling.first_tail_mip <= desc.mip_levels);
    let pool = host.create_tile_pool(&pool_desc).unwrap();
    assert!(stats().reserved_bytes > 0);
    assert_eq!(stats().pool_bytes, pool_desc.bytes());
    assert_eq!(stats().bound_bytes, 0);

    // One tile of level 0, and a mapping past the pool's end.
    let tile = TileRegion::texture(texture, 0, 0, Offset3::new(0, 0, 0), Extent3::new(1, 1, 1));
    cx.refused_as(
        host.update_tile_mappings(&[TileMapping::map(tile, pool, 4)]),
        GpuError::OutOfRange,
    );
    host.update_tile_mappings(&[TileMapping::map(tile, pool, 3)])
        .unwrap();
    assert_eq!(stats().bound_bytes, TILE_BYTES);

    // With a signal, the mapping is in effect at its value.
    let fence = host.create_fence(0).unwrap();
    let signal = FenceSignal { fence, value: 1 };
    host.update_tile_mappings_fenced(&[TileMapping::unmap(tile)], None, Some(signal))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();
    assert_eq!(host.fence_value(fence), Ok(1));
    assert_eq!(stats().bound_bytes, 0);

    host.destroy_tile_pool(pool);
    host.destroy_texture(texture);
    host.destroy_fence(fence);
    host.wait_idle().unwrap();
    assert_eq!((stats().reserved_bytes, stats().pool_bytes), (0, 0));
}

/// `HostGpu::begin_render_pass_ex` and sparse `render_target_slots` follow
/// `Features::sparse_render_targets`.
pub(super) fn sparse_render_targets_follow_its_flag(cx: &Cx<'_>) {
    let host = cx.host;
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
    let list = host.create_command_list(CommandListKind::Graphics).unwrap();
    host.begin_command_list(list).unwrap();
    host.barriers(
        list,
        &[Barrier::texture(
            rt,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )
    .unwrap();

    if !host.features().sparse_render_targets {
        println!("conformance:   sparse render targets not supported: refusal branch only");
        cx.refused(
            host.begin_render_pass_ex(
                list,
                &RenderPassDescEx::new(&[None, Some(ColorAttachment::clear(rt_view, [0.0; 4]))]),
            ),
            GpuError::Unsupported("sparse render targets"),
        );
        host.end_command_list(list).unwrap();
        host.destroy_command_list(list);
        host.destroy_texture_view(rt_view);
        host.destroy_texture(rt);
        return;
    }

    cx.refused_as(
        host.begin_render_pass_ex(list, &RenderPassDescEx::new(&[None, None])),
        GpuError::InvalidArgument("render pass has no attachments"),
    );

    let sig_desc = RootSignatureDesc::new(&[]);
    let sig = host.create_root_signature(&sig_desc).unwrap();
    let dxil: [u8; 4] = *b"DXBC";
    let vs = cx.shader(
        ShaderStage::Vertex,
        ShaderCode::Dxil(&dxil),
        "vs",
        &sig_desc,
    );
    let fs = cx.shader(
        ShaderStage::Fragment,
        ShaderCode::Dxil(&dxil),
        "ps",
        &sig_desc,
    );
    let rt_state = RenderTargetState::new(Format::R8G8B8A8Unorm);
    let slots = [None, Some(rt_state)];
    cx.refused_as(
        host.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(GraphicsPipelineDesc {
                root_signature: sig,
                vertex: vs.desc(),
                fragment: fs.desc(),
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[rt_state],
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })
            .with_render_target_slots(&slots),
        ),
        GpuError::InvalidArgument("conflicting render target lists"),
    );
    let pipe = cx.supported(
        host.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(GraphicsPipelineDesc {
                root_signature: sig,
                vertex: vs.desc(),
                fragment: fs.desc(),
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[],
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })
            .with_render_target_slots(&slots),
        ),
    );

    host.begin_render_pass_ex(
        list,
        &RenderPassDescEx::new(&[
            None,
            Some(ColorAttachment::clear(rt_view, [0.2, 0.4, 0.6, 1.0])),
        ]),
    )
    .unwrap();
    if let Some(pipe) = pipe {
        host.bind_graphics_pipeline(list, pipe).unwrap();
        host.set_viewports(list, &[Viewport::new(0.0, 0.0, 4.0, 4.0)])
            .unwrap();
        host.set_scissors(list, &[ScissorRect::new(0, 0, 4, 4)])
            .unwrap();
        host.draw(list, DrawArgs::new(3)).unwrap();
    }
    host.end_render_pass(list).unwrap();
    host.end_command_list(list).unwrap();

    let fence = host.create_fence(0).unwrap();
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))
        .unwrap();
    host.wait_fence(fence, 1, Some(10_000_000_000)).unwrap();

    host.destroy_fence(fence);
    if let Some(pipe) = pipe {
        host.destroy_graphics_pipeline(pipe);
    }
    host.destroy_root_signature(sig);
    host.destroy_command_list(list);
    host.destroy_texture_view(rt_view);
    host.destroy_texture(rt);
}

#[cfg(test)]
mod tests;
