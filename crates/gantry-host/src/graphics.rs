//! V3c: a graphics pipeline on dynamic rendering.
//!
//! No render passes: the pipeline carries a `VkPipelineRenderingCreateInfo`
//! with the colour format, and the command buffer begins/ends rendering around
//! the draw. That is the closest match to D3D12's `OMSetRenderTargets` model
//! and avoids render-pass compatibility rules the console never had.

#[cfg(feature = "wgsl")]
use anyhow::anyhow;
use anyhow::Result;
use ash::vk;

use crate::command::{check_indexed_draw, CommandList};
#[cfg(feature = "wgsl")]
use crate::pipeline::wgsl_to_spirv;
use crate::resources::Buffer;

/// One interleaved vertex: `vec2` position + `vec3` colour.
pub const VERTEX_STRIDE: u32 = 20;

pub struct GraphicsPipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

impl GraphicsPipeline {
    /// `vertex_spirv` and `fragment_spirv` each contain one `main` entry point.
    pub fn new(
        device: &ash::Device,
        vertex_spirv: &[u32],
        fragment_spirv: &[u32],
        color_format: vk::Format,
    ) -> Result<Self> {
        let layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?
        };
        let vertex = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(vertex_spirv),
                None,
            )?
        };
        let fragment = match unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(fragment_spirv),
                None,
            )
        } {
            Ok(module) => module,
            Err(error) => {
                unsafe {
                    device.destroy_shader_module(vertex, None);
                    device.destroy_pipeline_layout(layout, None);
                }
                return Err(error.into());
            }
        };
        let modules = [vertex, fragment];
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(modules[0])
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(c"main"),
        ];

        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(VERTEX_STRIDE)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(8),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let formats = [color_format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);

        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);

        let pipelines =
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe {
            for module in modules {
                device.destroy_shader_module(module, None);
            }
        }
        let pipeline = match pipelines {
            Ok(pipelines) => pipelines[0],
            Err((_, error)) => {
                unsafe { device.destroy_pipeline_layout(layout, None) };
                return Err(error.into());
            }
        };
        Ok(Self { pipeline, layout })
    }

    /// Record a draw into a colour attachment in
    /// `COLOR_ATTACHMENT_OPTIMAL`; the caller brackets it with barriers.
    ///
    /// An empty render area is invalid usage
    /// (`VUID-VkRenderingInfo-None-08994`), so it is refused before recording.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        view: vk::ImageView,
        extent: vk::Extent2D,
        vertex_buffer: vk::Buffer,
        vertex_count: u32,
        clear: [f32; 4],
    ) -> Result<()> {
        ensure_extent(extent)?;
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: clear },
            })];
        let area = vk::Rect2D::default().extent(extent);
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachment);
        let viewport = [vk::Viewport::default()
            .width(extent.width as f32)
            .height(extent.height as f32)
            .max_depth(1.0)];
        let scissor = [vk::Rect2D::default().extent(extent)];
        unsafe {
            device.cmd_begin_rendering(cmd, &rendering);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
            device.cmd_draw(cmd, vertex_count, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
        Ok(())
    }

    /// Record an indexed draw into a colour attachment in
    /// `COLOR_ATTACHMENT_OPTIMAL`; the caller brackets it with barriers.
    /// `index_buffer` holds `index_count` indices of `index_type`.
    ///
    /// The render area and the index range are checked before any command is
    /// recorded, so a refused draw leaves the list untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(
        &self,
        cmd: &mut CommandList<'_>,
        view: vk::ImageView,
        extent: vk::Extent2D,
        vertex_buffer: vk::Buffer,
        index_buffer: &Buffer,
        index_type: vk::IndexType,
        index_count: u32,
        clear: [f32; 4],
    ) -> Result<()> {
        ensure_extent(extent)?;
        check_indexed_draw(index_buffer, 0, index_type, index_count, 0)?;
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: clear },
            })];
        let area = vk::Rect2D::default().extent(extent);
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachment);
        let viewport = [vk::Viewport::default()
            .width(extent.width as f32)
            .height(extent.height as f32)
            .max_depth(1.0)];
        let scissor = [vk::Rect2D::default().extent(extent)];
        cmd.begin_rendering(&rendering)?;
        cmd.bind_graphics(self.pipeline);
        cmd.set_viewport(&viewport);
        cmd.set_scissor(&scissor);
        cmd.bind_vertex_buffer(0, vertex_buffer, 0);
        cmd.bind_index_buffer(index_buffer, 0, index_type)?;
        cmd.draw_indexed(index_count, 1, 0, 0, 0)?;
        cmd.end_rendering();
        Ok(())
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Refuse a render area no attachment can cover.
fn ensure_extent(extent: vk::Extent2D) -> Result<()> {
    anyhow::ensure!(
        extent.width > 0 && extent.height > 0,
        "render area {}x{} is empty",
        extent.width,
        extent.height
    );
    Ok(())
}

/// The four vertices of a clip-space quad, in [`VERTEX_STRIDE`] layout. Two
/// triangles from [`QUAD_INDICES`] cover the viewport.
pub fn quad_vertices(color: [f32; 3]) -> [f32; 20] {
    [
        -1.0, -1.0, color[0], color[1], color[2], 1.0, -1.0, color[0], color[1], color[2], 1.0,
        1.0, color[0], color[1], color[2], -1.0, 1.0, color[0], color[1], color[2],
    ]
}

/// Six `u16` indices making two triangles over [`quad_vertices`].
pub const QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

/// The shaders every graphics self-test uses: a triangle whose vertices come
/// from a vertex buffer, with a constant interpolated colour. They are WGSL,
/// so they exist only with the `wgsl` feature.
#[cfg(feature = "wgsl")]
pub const TRIANGLE_VERTEX_WGSL: &str = r#"
struct In {
    @location(0) position: vec2<f32>,
    @location(1) color: vec3<f32>,
};

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn main(vertex: In) -> Out {
    var out: Out;
    out.clip = vec4<f32>(vertex.position, 0.0, 1.0);
    out.color = vertex.color;
    return out;
}
"#;

#[cfg(feature = "wgsl")]
pub const TRIANGLE_FRAGMENT_WGSL: &str = r#"
@fragment
fn main(@location(0) color: vec3<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(color, 1.0);
}
"#;

/// Compile the pair, for callers that do not bring their own SPIR-V.
#[cfg(feature = "wgsl")]
pub fn triangle_shaders() -> Result<(Vec<u32>, Vec<u32>)> {
    let vertex =
        wgsl_to_spirv(TRIANGLE_VERTEX_WGSL).map_err(|error| anyhow!("vertex shader: {error}"))?;
    let fragment = wgsl_to_spirv(TRIANGLE_FRAGMENT_WGSL)
        .map_err(|error| anyhow!("fragment shader: {error}"))?;
    Ok((vertex, fragment))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_is_four_vertices_and_six_indices() {
        let vertices = quad_vertices([0.25, 0.5, 0.75]);
        assert_eq!(vertices.len() as u32 * 4, 4 * VERTEX_STRIDE);
        assert_eq!(QUAD_INDICES.len(), 6);
        assert!(QUAD_INDICES.iter().all(|&index| (index as usize) < 4));
        assert_eq!(
            crate::command::index_bytes(QUAD_INDICES.len() as u32, vk::IndexType::UINT16),
            12
        );
    }

    #[test]
    fn quad_covers_the_clip_volume() {
        let vertices = quad_vertices([1.0, 1.0, 1.0]);
        let positions: Vec<(f32, f32)> = (0..4)
            .map(|index| (vertices[index * 5], vertices[index * 5 + 1]))
            .collect();
        let mut area = 0.0;
        for triangle in QUAD_INDICES.chunks_exact(3) {
            let a = positions[triangle[0] as usize];
            let b = positions[triangle[1] as usize];
            let c = positions[triangle[2] as usize];
            area += ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() * 0.5;
        }
        // The quad spans -1..1 in both axes.
        assert!((area - 4.0).abs() < 1e-6, "quad area is {area}, expected 4");
    }
}
