//! RFC 0015 F4, `gfxstage --f16io --native`: what the driver does with a
//! native 16-bit interface (path A, section 6.1), measured and not relied on.
//!
//! A hand-assembled SPIR-V pair declares `Float16` and `StorageInputOutput16`.
//! The vertex module writes one `f16vec4` at `Location 0` (the four halves of
//! RFC 0015 section 12.2, `(P0, P1 = P2)` of `0x3C00/0x3C08`, `0x3555/0x3555`,
//! `0x3C00/0x3C02`, `0xC000/0xC008`) for the three vertices of the right
//! triangle with 8-pixel legs, selected by `VertexIndex`; the pixel module
//! reads the interpolated `f16vec4` and widens it with `OpFConvert` (exact) to
//! a `vec4<f32>` written to an `R32G32B32A32Sfloat` target. The CPU narrows
//! each f32 back to its f16 bits (every f16 is an f32, so nothing is lost).
//!
//! The interpolation of those halves is the driver's: whether pixel `(1, 1)`
//! of half 0 reads `0x3C03` (an f32 interpolation and one rounding, the ISA's
//! semantics, section 5.2) or `0x3C04` (a half-precision multiply-add) is the
//! answer to open item O7. The mode prints it and does not judge it: the hard
//! failures are only the sanity checks that show the geometry and the half
//! layout are right (the constant half is `0x3555` at all 28 pixels and every
//! half stays within a few ulps of the section 12.1 oracle).
//!
//! The `Context` the demo runs beside enables neither feature (D1: no
//! `Features` change), so this mode creates its own logical device on the same
//! physical device, from the `Context`'s instance, so that the instance's
//! debug messenger and validation count cover it. Where the device lacks
//! `storageInputOutput16` or `shaderFloat16` the mode prints a named
//! `SKIPPED:` line instead.

use std::ffi::CStr;

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::Context;

use crate::f16interp::{magnitudes, oracle, rne16, value_of, LEG, SIZE, VERTEX_HALVES};

const PIXEL_BYTES: usize = 16;
/// Most an interpolated half may differ from the oracle's single rounding
/// before the mode calls it a layout bug and not a driver's evaluation order.
const SANITY_ULPS: u32 = 4;

/// One SPIR-V module under construction: the sections in their required
/// order, ids handed out in sequence.
struct Module {
    declarations: Vec<u32>,
    types: Vec<u32>,
    body: Vec<u32>,
    next: u32,
}

fn push_op(into: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    into.push(((operands.len() as u32 + 1) << 16) | opcode);
    into.extend_from_slice(operands);
}

impl Module {
    fn new() -> Self {
        Self {
            declarations: Vec::new(),
            types: Vec::new(),
            body: Vec::new(),
            next: 1,
        }
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn declare(&mut self, opcode: u32, operands: &[u32]) {
        push_op(&mut self.declarations, opcode, operands);
    }

    /// A type, constant or global variable; returns its result id.
    fn ty(&mut self, opcode: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![id];
        all.extend_from_slice(operands);
        push_op(&mut self.types, opcode, &all);
        id
    }

    /// A 32-bit (or narrower) scalar constant: result type first, then the id.
    fn constant(&mut self, ty: u32, bits: u32) -> u32 {
        let id = self.id();
        push_op(&mut self.types, OP_CONSTANT, &[ty, id, bits]);
        id
    }

    /// An instruction with a result type and result id; returns the id.
    fn value(&mut self, opcode: u32, result_type: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![result_type, id];
        all.extend_from_slice(operands);
        push_op(&mut self.body, opcode, &all);
        id
    }

    fn op(&mut self, opcode: u32, operands: &[u32]) {
        push_op(&mut self.body, opcode, operands);
    }

    fn finish(self) -> Vec<u32> {
        // Magic, version 1.3, generator 0, id bound, schema 0.
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, self.next, 0];
        words.extend(self.declarations);
        words.extend(self.types);
        words.extend(self.body);
        words
    }
}

// Opcodes and enumerants of the SPIR-V specification used below.
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_DECORATE: u32 = 71;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_F_CONVERT: u32 = 115;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_STORAGE_INPUT_OUTPUT16: u32 = 4436;
const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const EXECUTION_MODEL_VERTEX: u32 = 0;
const EXECUTION_MODEL_FRAGMENT: u32 = 4;
const EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

/// `"main"` as SPIR-V literal-string words.
const MAIN: [u32; 2] = [0x6E69_616D, 0];

/// The module header up to the entry point: capabilities, memory model and
/// the entry point with its interface.
fn open(m: &mut Module, model: u32, main: u32, interface: &[u32]) {
    for cap in [CAP_SHADER, CAP_FLOAT16, CAP_STORAGE_INPUT_OUTPUT16] {
        m.declare(OP_CAPABILITY, &[cap]);
    }
    m.declare(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
    let mut entry = vec![model, main, MAIN[0], MAIN[1]];
    entry.extend_from_slice(interface);
    m.declare(OP_ENTRY_POINT, &entry);
}

/// Types shared by both modules; ids are `(void, fn, half, v4half, float,
/// v4float)`.
fn scalar_types(m: &mut Module) -> (u32, u32, u32, u32, u32, u32) {
    let void = m.ty(OP_TYPE_VOID, &[]);
    let function = m.ty(OP_TYPE_FUNCTION, &[void]);
    let half = m.ty(OP_TYPE_FLOAT, &[16]);
    let v4half = m.ty(OP_TYPE_VECTOR, &[half, 4]);
    let float = m.ty(OP_TYPE_FLOAT, &[32]);
    let v4float = m.ty(OP_TYPE_VECTOR, &[float, 4]);
    (void, function, half, v4half, float, v4float)
}

/// The vertex module: `f16vec4` at `Location 0` chosen by `VertexIndex`, and
/// the triangle's corners (NDC, `y = -1` is the top row of the target).
fn vertex_module() -> Vec<u32> {
    let mut m = Module::new();
    let main = m.id();
    // Ids of the globals are needed by the entry point before they exist.
    let attribute = m.id();
    let position = m.id();
    let vertex_index = m.id();
    open(
        &mut m,
        EXECUTION_MODEL_VERTEX,
        main,
        &[attribute, position, vertex_index],
    );
    m.declare(OP_DECORATE, &[attribute, DECORATION_LOCATION, 0]);
    m.declare(
        OP_DECORATE,
        &[position, DECORATION_BUILTIN, BUILTIN_POSITION],
    );
    m.declare(
        OP_DECORATE,
        &[vertex_index, DECORATION_BUILTIN, BUILTIN_VERTEX_INDEX],
    );

    let (void, function, half, v4half, float, v4float) = scalar_types(&mut m);
    let int = m.ty(OP_TYPE_INT, &[32, 1]);
    let boolean = m.ty(OP_TYPE_BOOL, &[]);
    let out_v4half = m.ty(OP_TYPE_POINTER, &[STORAGE_OUTPUT, v4half]);
    let out_v4float = m.ty(OP_TYPE_POINTER, &[STORAGE_OUTPUT, v4float]);
    let in_int = m.ty(OP_TYPE_POINTER, &[STORAGE_INPUT, int]);
    for (id, ptr, storage) in [
        (attribute, out_v4half, STORAGE_OUTPUT),
        (position, out_v4float, STORAGE_OUTPUT),
        (vertex_index, in_int, STORAGE_INPUT),
    ] {
        push_op(&mut m.types, OP_VARIABLE, &[ptr, id, storage]);
    }
    let int0 = m.constant(int, 0);
    let int1 = m.constant(int, 1);
    let int2 = m.constant(int, 2);
    let leg = -1.0 + 2.0 * LEG as f32 / SIZE as f32;
    let f_zero = m.constant(float, 0.0f32.to_bits());
    let f_one = m.constant(float, 1.0f32.to_bits());
    let f_minus_one = m.constant(float, (-1.0f32).to_bits());
    let f_leg = m.constant(float, leg.to_bits());
    let mut halves = Vec::new();
    for (p0, p1) in VERTEX_HALVES {
        // A 16-bit literal sits in the low bits of one word, high bits zero.
        let a = m.constant(half, p0);
        let b = m.constant(half, p1);
        halves.push((a, b));
    }

    m.op(OP_FUNCTION, &[void, main, 0, function]);
    let label = m.id();
    m.op(OP_LABEL, &[label]);
    let index = m.value(OP_LOAD, int, &[vertex_index]);
    let is_first = m.value(OP_I_EQUAL, boolean, &[index, int0]);
    let is_second = m.value(OP_I_EQUAL, boolean, &[index, int1]);
    let is_third = m.value(OP_I_EQUAL, boolean, &[index, int2]);
    let mut components = Vec::new();
    for (a, b) in halves {
        components.push(m.value(OP_SELECT, half, &[is_first, a, b]));
    }
    let attribute_value = m.value(OP_COMPOSITE_CONSTRUCT, v4half, &components);
    m.op(OP_STORE, &[attribute, attribute_value]);
    let x = m.value(OP_SELECT, float, &[is_second, f_leg, f_minus_one]);
    let y = m.value(OP_SELECT, float, &[is_third, f_leg, f_minus_one]);
    let clip = m.value(OP_COMPOSITE_CONSTRUCT, v4float, &[x, y, f_zero, f_one]);
    m.op(OP_STORE, &[position, clip]);
    m.op(OP_RETURN, &[]);
    m.op(OP_FUNCTION_END, &[]);
    m.finish()
}

/// The pixel module: the interpolated `f16vec4` at `Location 0`, widened.
fn fragment_module() -> Vec<u32> {
    let mut m = Module::new();
    let main = m.id();
    let input = m.id();
    let output = m.id();
    open(&mut m, EXECUTION_MODEL_FRAGMENT, main, &[input, output]);
    m.declare(OP_EXECUTION_MODE, &[main, EXECUTION_MODE_ORIGIN_UPPER_LEFT]);
    m.declare(OP_DECORATE, &[input, DECORATION_LOCATION, 0]);
    m.declare(OP_DECORATE, &[output, DECORATION_LOCATION, 0]);

    let (void, function, _half, v4half, _float, v4float) = scalar_types(&mut m);
    let in_v4half = m.ty(OP_TYPE_POINTER, &[STORAGE_INPUT, v4half]);
    let out_v4float = m.ty(OP_TYPE_POINTER, &[STORAGE_OUTPUT, v4float]);
    push_op(
        &mut m.types,
        OP_VARIABLE,
        &[in_v4half, input, STORAGE_INPUT],
    );
    push_op(
        &mut m.types,
        OP_VARIABLE,
        &[out_v4float, output, STORAGE_OUTPUT],
    );

    m.op(OP_FUNCTION, &[void, main, 0, function]);
    let label = m.id();
    m.op(OP_LABEL, &[label]);
    let halves = m.value(OP_LOAD, v4half, &[input]);
    let floats = m.value(OP_F_CONVERT, v4float, &[halves]);
    m.op(OP_STORE, &[output, floats]);
    m.op(OP_RETURN, &[]);
    m.op(OP_FUNCTION_END, &[]);
    m.finish()
}

/// The two features path A needs, as the device reports them.
fn feature_flags(ctx: &Context) -> (bool, bool) {
    let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut v11)
        .push_next(&mut v12);
    unsafe {
        ctx.instance
            .get_physical_device_features2(ctx.pd, &mut features)
    };
    (
        v11.storage_input_output16 == vk::TRUE,
        v12.shader_float16 == vk::TRUE,
    )
}

fn memory_type(
    ctx: &Context,
    requirements: vk::MemoryRequirements,
    want: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let props = unsafe { ctx.instance.get_physical_device_memory_properties(ctx.pd) };
    (0..props.memory_type_count)
        .find(|&i| {
            requirements.memory_type_bits & (1 << i) != 0
                && props.memory_types[i as usize].property_flags.contains(want)
        })
        .ok_or_else(|| anyhow!("no memory type with {want:?}"))
}

/// The f16 bits of an f32 that is exactly an f16.
fn half_bits(table: &[f64], f: f32) -> Result<u32> {
    ensure!(f.is_finite(), "a non-finite value {f} came back");
    let bits = rne16(table, f64::from(f));
    ensure!(
        f.to_bits() == half_to_f32(table, bits).to_bits(),
        "{f} is not an f16 value"
    );
    Ok(bits)
}

fn half_to_f32(table: &[f64], bits: u32) -> f32 {
    let m = table[(bits & 0x7FFF) as usize] as f32;
    if bits & 0x8000 != 0 {
        -m
    } else {
        m
    }
}

/// Draw the triangle through the native pair on a device with both features
/// and return the four halves at each pixel as bits, row-major.
fn draw(ctx: &Context) -> Result<Vec<f32>> {
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(ctx.family)
        .queue_priorities(&[1.0])];
    let mut v11 = vk::PhysicalDeviceVulkan11Features::default().storage_input_output16(true);
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(true);
    let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut v11)
        .push_next(&mut v12)
        .push_next(&mut v13);
    let device_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_info)
        .push_next(&mut features);
    let device = unsafe { ctx.instance.create_device(ctx.pd, &device_info, None)? };
    let queue = unsafe { device.get_device_queue(ctx.family, 0) };

    let module = |words: &[u32]| -> Result<vk::ShaderModule> {
        Ok(unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?
        })
    };
    let (vs_words, fs_words) = (vertex_module(), fragment_module());
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        for (name, words) in [("f16native.vert", &vs_words), ("f16native.frag", &fs_words)] {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/{name}.spv"), bytes)?;
        }
    }
    let vs = module(&vs_words)?;
    let fs = module(&fs_words)?;
    let layout =
        unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)? };
    let format = vk::Format::R32G32B32A32_SFLOAT;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(CStr::from_bytes_with_nul(b"main\0")?),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs)
            .name(CStr::from_bytes_with_nul(b"main\0")?),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let formats = [format];
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    let pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, e)| e)?[0]
    };

    let extent = vk::Extent3D {
        width: SIZE,
        height: SIZE,
        depth: 1,
    };
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent)
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?
    };
    let requirements = unsafe { device.get_image_memory_requirements(image) };
    let image_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type(
                    ctx,
                    requirements,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?),
            None,
        )?
    };
    unsafe { device.bind_image_memory(image, image_memory, 0)? };
    let colour = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(colour),
            None,
        )?
    };

    let bytes = (SIZE as usize) * (SIZE as usize) * PIXEL_BYTES;
    let readback = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(bytes as u64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST),
            None,
        )?
    };
    let requirements = unsafe { device.get_buffer_memory_requirements(readback) };
    let readback_memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type(
                    ctx,
                    requirements,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?),
            None,
        )?
    };
    unsafe { device.bind_buffer_memory(readback, readback_memory, 0)? };

    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(ctx.family),
            None,
        )?
    };
    let cb = unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0]
    };
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None)? };
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: SIZE,
            height: SIZE,
        },
    };
    let layout_barrier = |old, new, src_access, dst_access| {
        vk::ImageMemoryBarrier::default()
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(colour)
    };
    unsafe {
        device.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[layout_barrier(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )],
        );
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0; 4] },
            })];
        device.cmd_begin_rendering(
            cb,
            &vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&attachment),
        );
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_set_viewport(
            cb,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: SIZE as f32,
                height: SIZE as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        device.cmd_set_scissor(cb, 0, &[area]);
        device.cmd_draw(cb, 3, 1, 0, 0);
        device.cmd_end_rendering(cb);
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[layout_barrier(
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            )],
        );
        device.cmd_copy_image_to_buffer(
            cb,
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback,
            &[vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(extent)],
        );
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[],
            &[vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(readback)
                .size(vk::WHOLE_SIZE)],
            &[],
        );
        device.end_command_buffer(cb)?;
        let buffers = [cb];
        device.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&buffers)],
            fence,
        )?;
        device.wait_for_fences(&[fence], true, crate::f16io::DEADLINE_NS)?;
    }

    let mut floats = vec![0f32; bytes / 4];
    unsafe {
        let mapped = device.map_memory(
            readback_memory,
            0,
            bytes as u64,
            vk::MemoryMapFlags::empty(),
        )?;
        std::ptr::copy_nonoverlapping(mapped as *const f32, floats.as_mut_ptr(), floats.len());
        device.unmap_memory(readback_memory);
        device.device_wait_idle()?;
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(vs, None);
        device.destroy_shader_module(fs, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
        device.free_memory(image_memory, None);
        device.destroy_buffer(readback, None);
        device.free_memory(readback_memory, None);
        device.destroy_device(None);
    }
    Ok(floats)
}

/// The exact interpolant of one half at pixel `(x, y)` (RFC 0015 section
/// 12.1's `exact`, with `P1 = P2`) and its rounding toward zero, the one
/// alternative to nearest-even that a driver converting an f32 interpolant
/// might use.
fn toward_zero(table: &[f64], half: usize, x: u32, y: u32) -> u32 {
    let (p0, p1) = VERTEX_HALVES[half];
    let (v0, v1) = (value_of(table, p0), value_of(table, p1));
    let weights = (f64::from(x) + 0.5) / f64::from(LEG) + (f64::from(y) + 0.5) / f64::from(LEG);
    let exact = v0 + weights * (v1 - v0);
    let below = table.partition_point(|&v| v <= exact.abs()) - 1;
    (if exact < 0.0 { 0x8000 } else { 0 }) | below as u32
}

/// Run the measurement on `ctx`'s physical device; the returned text is the
/// `device:` line's segment, and its first words are the line RFC 0015 names.
pub fn run(ctx: &Context) -> Result<String> {
    let (io16, float16) = feature_flags(ctx);
    let missing: Vec<&str> = [
        (!io16).then_some("storageInputOutput16"),
        (!float16).then_some("shaderFloat16"),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !missing.is_empty() {
        let line = format!(
            "SKIPPED: native_f16_io: the device lacks {}",
            missing.join(" and ")
        );
        println!("{line}");
        return Ok(line);
    }
    let table = magnitudes();
    let floats = draw(ctx)?;
    let half_at = |x: u32, y: u32, half: usize| -> Result<u32> {
        let at = ((y * SIZE + x) as usize) * 4 + half;
        half_bits(&table, floats[at])
    };

    // The measurement: pixel (1, 1) of every half against the two roundings.
    let (mut got, mut single, mut stepped) = ([0u32; 4], [0u32; 4], [0u32; 4]);
    for half in 0..4 {
        got[half] = half_at(1, 1, half)?;
        (single[half], stepped[half]) = oracle(&table, half, 1, 1);
    }
    // The sanity checks: the layout and geometry are right when the constant
    // half is exact everywhere inside the triangle and every half is close to
    // the oracle; neither says which rounding the driver does.
    let (mut pixels, mut worst) = (0, 0u32);
    // Over the 28 pixels, how many of the 112 halves equal nearest-even of the
    // exact value and how many equal its rounding toward zero (a half can
    // equal both).
    let (mut is_single, mut is_toward_zero) = (0, 0);
    for y in 0..LEG {
        for x in 0..LEG - 1 - y {
            pixels += 1;
            ensure!(
                half_at(x, y, 1)? == 0x3555,
                "constant half at pixel ({x},{y}): {:#06x}",
                half_at(x, y, 1)?
            );
            for half in 0..4 {
                let off = half_at(x, y, half)?.abs_diff(oracle(&table, half, x, y).0);
                ensure!(
                    off <= SANITY_ULPS,
                    "half {half} at pixel ({x},{y}): {off} ulp from the oracle, a layout or geometry fault"
                );
                worst = worst.max(off);
                is_single += usize::from(off == 0);
                is_toward_zero +=
                    usize::from(half_at(x, y, half)? == toward_zero(&table, half, x, y));
            }
        }
    }
    ensure!(pixels == 28, "{pixels} pixels checked, expected 28");

    let all_halves = got == single;
    let value = got[0];
    let matches_isa = value == single[0];
    let hex = |v: &[u32]| {
        v.iter()
            .map(|x| format!("{x:#06X}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let line = format!(
        "native_f16_io: matches_isa={matches_isa} value={value:#06X}{}",
        if matches_isa || value == stepped[0] {
            ""
        } else {
            " (neither the one-rounding nor the per-step value)"
        }
    );
    println!("{line}");
    Ok(format!(
        "F4 {line}: pixel (1,1) halves [{}], one rounding [{}], per-step [{}], all_four_halves_match_isa={all_halves}; over {pixels} pixels x 4 halves: {is_single} equal the one rounding, {is_toward_zero} equal the rounding toward zero, constant half exact, worst {worst} ulp from the oracle",
        hex(&got),
        hex(&single),
        hex(&stepped),
    ))
}
