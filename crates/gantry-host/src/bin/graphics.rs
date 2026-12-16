//! V3c: draw a triangle with the graphics pipeline, read the image back and
//! verify every pixel.
//!
//! `cargo run --release --bin graphics -- [--device N] [--validation]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::barriers::{Barriers, ResourceState};
use gantry_host::context::Context;
use gantry_host::graphics::GraphicsPipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const SIZE: u32 = 64;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// Exact in UNORM: 64, 128, 255.
const COLOR: [f32; 3] = [64.0 / 255.0, 128.0 / 255.0, 1.0];

/// The console-shaped constant fragment shader: two moves of 0.5, one
/// `v_add_f32` (so the ALU path is exercised, not just literals), one export
/// of `mrt0`, then `s_endpgm`.
///
/// Encoded with the decoder's own rules: VOP1 `[31:25] = 0x3F`, opcode
/// `(w>>9)&0xFF`, source `w&0x1FF`; VOP2 `[30:25]` opcode, `[16:9]` vsrc1;
/// inline 0.5 is 240, and a VGPR source is 256 + reg.
fn emitted_fragment_shader() -> anyhow::Result<Vec<u32>> {
    use gfx10_spv::io::{Export, Io, Target};
    use gfx10_spv::ir::{build, Reg};
    use gfx10_spv::spirv::{emit_io, Stage};

    let words = [0x7E00_02F0u32, 0x7E02_02F0, 0x0604_0300, 0xBF81_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let value = program.blocks[0].insts[2]
        .write(Reg::V(2))
        .ok_or_else(|| anyhow!("the add did not write v2"))?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: vec![Export {
            site: (0, 0),
            target: Target::Color(0),
            values: [Some(value), Some(value), Some(value), Some(value)],
            compressed: false,
            done: true,
        }],
        initialized_sgprs: None,
    };
    Ok(emit_io(&program, &io, Stage::Fragment)?.words)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    let emitted = args.iter().any(|arg| arg == "--emitted");
    run(&context, emitted)?;
    context.finish()
}

fn run(context: &Context, emitted: bool) -> Result<()> {
    let device = &context.device;
    let mem = unsafe {
        context
            .instance
            .get_physical_device_memory_properties(context.pd)
    };
    let allocator = Allocator::new(
        context.device.clone(),
        mem,
        context.limits.buffer_image_granularity as u64,
    );
    let mut frames = Frames::new(device, context.family, 2)?;

    let extent = vk::Extent3D {
        width: SIZE,
        height: SIZE,
        depth: 1,
    };
    let image = allocator.create_image(
        extent,
        FORMAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;

    // A triangle that covers the whole clip volume: (-1,-1), (3,-1), (-1,3).
    let vertices: [f32; 15] = [
        -1.0, -1.0, COLOR[0], COLOR[1], COLOR[2], 3.0, -1.0, COLOR[0], COLOR[1], COLOR[2], -1.0,
        3.0, COLOR[0], COLOR[1], COLOR[2],
    ];
    let vertex_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            vertices.as_ptr() as *const u8,
            std::mem::size_of_val(&vertices),
        )
    };
    let vertex_buffer = allocator.create_buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        MemoryKind::Upload,
    )?;
    unsafe { vertex_buffer.allocation.write(vertex_bytes) }
        .ok_or_else(|| anyhow!("vertex buffer is not mapped"))?;

    let pixel_bytes = (SIZE * SIZE * 4) as u64;
    let readback = allocator.create_buffer(
        pixel_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    let (vertex_spirv, mut fragment_spirv) = gantry_host::graphics::triangle_shaders()?;
    if emitted {
        fragment_spirv = emitted_fragment_shader()?;
    }
    let pipeline = GraphicsPipeline::new(device, &vertex_spirv, &fragment_spirv, FORMAT)?;

    let mut barriers = Barriers::new();
    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    barriers.transition_image(&image, ResourceState::Common, ResourceState::RenderTarget);
    barriers.record(device, cmd);
    pipeline.draw(
        device,
        cmd,
        image.view,
        vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
        vertex_buffer.buffer,
        3,
        [0.0, 0.0, 0.0, 1.0],
    )?;
    barriers.transition_image(
        &image,
        ResourceState::RenderTarget,
        ResourceState::CopySource,
    );
    barriers.record(device, cmd);
    unsafe {
        device.cmd_copy_image_to_buffer(
            cmd,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(extent)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )]),
        );
    }

    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    // The emitted shader exports 1.0 in every channel; the naga path exports
    // the vertex colour.
    let expected = if emitted {
        [255, 255, 255, 255]
    } else {
        [
            (COLOR[0] * 255.0) as u8,
            (COLOR[1] * 255.0) as u8,
            (COLOR[2] * 255.0) as u8,
            255,
        ]
    };
    let pixels = unsafe { readback.allocation.read(pixel_bytes as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    if let Some(index) = pixels.chunks_exact(4).position(|pixel| pixel != expected) {
        return Err(anyhow!(
            "pixel {index} is {:?}, expected {expected:?}",
            &pixels[index * 4..index * 4 + 4]
        ));
    }

    println!(
        "device: {} | {SIZE}x{SIZE} triangle drawn | {} pixels {expected:?} | timeline value {value}",
        context.name,
        SIZE * SIZE
    );

    pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(vertex_buffer);
    allocator.destroy_image(image);
    frames.destroy(device);
    Ok(())
}
