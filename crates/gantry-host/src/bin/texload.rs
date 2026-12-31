//! S5e1: `image_load` through RFC 0005's fixed texture set.
//!
//! The shader is a console program: it loads a translated T# from a descriptor
//! table in memory, indexes the sampled-image runtime array with T# word 0,
//! fetches one 2D texel with `OpImageFetch` and stores the four floats through
//! a physical address. The host uploads the RFC 0005 section 8 4x4 RGBA8
//! texture, writes the image's view at slot 1 of the fixed set through
//! `VK_EXT_descriptor_buffer`, runs the shader and compares every texel.
//!
//! Forty-eight invocations cover every in-bounds texel and every kind of
//! out-of-bounds coordinate: `x` runs -2..5 and `y` -1..4, so the fetch sees
//! a negative (far-outside unsigned) coordinate, `width`/`height` itself and
//! one past both. Out-of-bounds invocations are clamped for the fetch and the
//! select returns zero, which is the ISA's result without
//! `robustImageAccess`. Slot 1 is the last valid image slot: the fixed set is
//! built with two entries, and writing slot 2 is refused by name.
//!
//! `--waterfall` runs RFC 0013 G3's non-uniform image index instead
//! (`texload/waterfall.rs`).
//! `--bvh-stub` runs opt-in `BvhMode::StubMiss` for `image_bvh*_intersect_ray`
//! (`texload/bvh_stub.rs`).
//! `--bvh` runs RFC 0017 BV2–BV4 software `box16`/`box32`/triangle BVH
//! lowering and the 2-level stack-walk proof (`texload/bvh.rs`), with optional
//! `--bvh-float-mode <checked|native>`, `--bvh-bench` GPU timestamp timing, and
//! `--bvh-telemetry` counter readback verification (`texload/bvh_telemetry.rs`).
//!
//! `cargo run --release --bin texload -- [--waterfall | --bvh-stub | --bvh [--bvh-float-mode checked|native] [--bvh-bench] [--bvh-telemetry]] [--device N] [--validation]`

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::barriers::Barriers;
use gantry_host::context::{validation_errors, Context};
use gantry_host::descriptors::FixedTextureSet;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use gantry_host::texture::{self, SlotCounts, TranslatedImageDescriptor, FORMAT_RGBA8_UNORM};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, Extent3, Offset3, RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState as ApiResourceState,
    SubresourceRange, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    TextureViewDimension,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_compute, emit_compute_root, RootBlock, RootShape, SgprBinding, TextureReflection,
};

const SIZE: u32 = 4;
const IMAGE_SLOT: u32 = 1;
/// The image slot is the last valid index: slot 0 is the null sentinel.
const IMAGE_SLOTS: u32 = 2;
/// One workgroup: `x = (tid & 7) - 2` and `y = (tid >> 3) - 1`, so all 16
/// texels are covered and the rest address a negative or past-the-edge
/// coordinate. `v0` is `gl_LocalInvocationID.x`, so a second workgroup would
/// repeat the ids.
const INVOCATIONS: u32 = 48;
const OUTPUT_BYTES: u64 = INVOCATIONS as u64 * 16;
const TEXEL_BYTES: u64 = (SIZE * SIZE * 4) as u64;
const PUSH_BYTES: u32 = 16;

/// RFC 0005 section 8: red, green, blue, white; yellow, cyan, magenta, black;
/// three greys and white; a red row.
const TEXELS: [[u8; 4]; 16] = [
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [255, 255, 255, 255],
    [255, 255, 0, 255],
    [0, 255, 255, 255],
    [255, 0, 255, 255],
    [0, 0, 0, 255],
    [64, 64, 64, 255],
    [128, 128, 128, 255],
    [192, 192, 192, 255],
    [255, 255, 255, 255],
    [255, 0, 0, 255],
    [255, 0, 0, 255],
    [255, 0, 0, 255],
    [255, 0, 0, 255],
];

/// The console program, hand-encoded from the ISA:
///
/// ```text
/// v_and_b32       v4, 7, v0                       ; x = (tid & 7) - 2
/// v_lshrrev_b32   v5, 3, v0                       ; y = (tid >> 3) - 1
/// v_mov_b32       v1, -1
/// v_add_nc_u32    v4, v4, v1
/// v_add_nc_u32    v4, v4, v1
/// v_add_nc_u32    v5, v5, v1
/// s_load_dwordx8  s[8:15], s[0:1], null           ; the translated T#
/// image_load      v[6:9], v[4:5], s[8:15] dmask:0xf dim:2D
/// v_lshlrev_b32   v10, 4, v0                      ; out = tid * 16
/// global_store_dword v10, v6, s[2:3]
/// global_store_dword v10, v7, s[2:3] offset:4
/// global_store_dword v10, v8, s[2:3] offset:8
/// global_store_dword v10, v9, s[2:3] offset:12
/// s_endpgm
/// ```
///
/// `spirv/tests.rs` duplicates these words in
/// `texload_demo_program_declares_the_fixed_texture_set`; change both.
const PROGRAM: [u32; 21] = [
    0x3608_0087,
    0x2C0A_0083,
    0x7E02_02FF,
    0xFFFF_FFFF,
    0x4A08_0304,
    0x4A08_0304,
    0x4A0A_0305,
    0xF40C_0200,
    0xFA00_0000,
    0xF000_0F08,
    0x0002_0604,
    0x3414_0084,
    0xDC70_8000,
    0x0002_060A,
    0xDC70_8004,
    0x0002_070A,
    0xDC70_8008,
    0x0002_080A,
    0xDC70_800C,
    0x0002_090A,
    0xBF81_0000,
];

#[path = "texload/bvh.rs"]
mod bvh;
#[path = "texload/bvh_stub.rs"]
mod bvh_stub;
#[path = "texload/masked.rs"]
mod masked;
#[path = "texload/waterfall.rs"]
mod waterfall;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    if args.iter().any(|arg| arg == "--waterfall") {
        return waterfall::run(context);
    }
    if args.iter().any(|arg| arg == "--bvh-stub") {
        return bvh_stub::run(context);
    }
    if args.iter().any(|arg| arg == "--bvh") {
        let mut float_mode = gfx10_spv::spirv::BvhFloatMode::CheckedPortable;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--bvh-float-mode" {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--bvh-float-mode requires <checked|native>"))?;
                float_mode = match value.as_str() {
                    "checked" => gfx10_spv::spirv::BvhFloatMode::CheckedPortable,
                    "native" => gfx10_spv::spirv::BvhFloatMode::NativeFloatPreserve,
                    other => {
                        return Err(anyhow!(
                            "unknown --bvh-float-mode {other:?} (expected checked or native)"
                        ));
                    }
                };
                i += 2;
                continue;
            }
            i += 1;
        }
        let bench = args.iter().any(|arg| arg == "--bvh-bench");
        let telemetry = args.iter().any(|arg| arg == "--bvh-telemetry");
        return bvh::run(
            context,
            bvh::BvhCli {
                float_mode,
                bench,
                telemetry,
            },
        );
    }
    run(&context)?;
    context.finish()?;
    drop(context);

    let vk_ctx = Context::new(validation, device, None)?;
    let summary = verify_vkhost_dimensions(vk_ctx)?;
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("{summary}");
    Ok(())
}

fn run(context: &Context) -> Result<()> {
    let device = &context.device;
    // RFC 0005 section 6: no fallback when a feature is missing.
    texture::check_features(context)?;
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

    // The upload is linear RGBA8; the image is OPTIMAL and uploaded with
    // vkCmdCopyBufferToImage, as the RFC requires (no detile path in S5e1).
    let upload = allocator.create_buffer(
        TEXEL_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let texels: Vec<u8> = TEXELS.iter().flatten().copied().collect();
    unsafe { upload.allocation.write(&texels) }
        .ok_or_else(|| anyhow!("texture upload buffer is not mapped"))?;
    let image = allocator.create_image(
        vk::Extent3D {
            width: SIZE,
            height: SIZE,
            depth: 1,
        },
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED,
        MemoryKind::Device,
    )?;
    let output = allocator.create_buffer(
        OUTPUT_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        OUTPUT_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    // Pre-fill the output so an invocation that never ran leaves 0xCCCCCCCC
    // rather than a zero that could be mistaken for the out-of-bounds texel.
    let clear = allocator.create_buffer(
        OUTPUT_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    unsafe { clear.allocation.write(&vec![0xCC; OUTPUT_BYTES as usize]) }
        .ok_or_else(|| anyhow!("clear buffer is not mapped"))?;

    // The translated T# the runtime would write: slot 1, RGBA8, 4x4. It lives
    // in GPU memory because the shader loads it like any table entry.
    let descriptor = TranslatedImageDescriptor::new(IMAGE_SLOT, FORMAT_RGBA8_UNORM, SIZE, SIZE)?;
    // Decode it back: the runtime validates every field before it writes.
    ensure!(
        TranslatedImageDescriptor::decode(descriptor.words())? == descriptor,
        "the translated T# does not round-trip"
    );
    // RFC 0005 section 6: the view's format and extent are authoritative, so
    // the translated T# must agree with them.
    ensure!(
        descriptor.vk_format() == image.format,
        "the T# format and the view format differ"
    );
    ensure!(
        descriptor.matches_extent(image.extent),
        "the T# extent and the view extent differ"
    );
    let table =
        allocator.create_buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryKind::Upload)?;
    let table_bytes: Vec<u8> = descriptor
        .words()
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    unsafe { table.allocation.write(&table_bytes) }
        .ok_or_else(|| anyhow!("descriptor table buffer is not mapped"))?;

    // The fixed set from the module's reflection, not the demo's constants.
    let program = {
        let code: Vec<u8> = PROGRAM.iter().flat_map(|word| word.to_le_bytes()).collect();
        gfx10_spv::ir::build(&code, false, 4)?
    };
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("the program does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let module = emit_compute(&program, &io, PUSH_BYTES / 4, [INVOCATIONS, 1, 1])?;
    let reflection: TextureReflection = module
        .texture
        .ok_or_else(|| anyhow!("the texture module declares no fixed set"))?;
    ensure!(
        reflection
            == TextureReflection {
                uses_storage_images: true,
                ..TextureReflection::image_only()
            },
        "unexpected texture reflection {reflection:?}"
    );

    let mut fixed = FixedTextureSet::new(
        context,
        &allocator,
        SlotCounts::uniform(IMAGE_SLOTS),
        context.features.pipeline_stages(),
    )?;
    let counts = fixed.counts();
    ensure!(
        counts.images > IMAGE_SLOT,
        "the device's texture budget of {} image slots cannot hold slot {IMAGE_SLOT}",
        counts.images
    );
    fixed.write_sampled_image(
        device,
        IMAGE_SLOT,
        image.view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    // One past the fixed set's image array is refused by name, before any
    // command records the bad slot.
    let past = fixed
        .write_sampled_image(
            device,
            counts.images,
            image.view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .unwrap_err()
        .to_string();
    ensure!(
        past == format!(
            "image slot {} is outside the {}-entry binding 0",
            counts.images, counts.images
        ),
        "unexpected one-past image slot error: {past}"
    );

    let pipeline = ComputePipeline::new(
        context,
        Some(fixed.layout_handle()),
        &module.words,
        PUSH_BYTES,
        context.limits.max_push_constants_size,
        module.required_subgroup_size,
        module.lds_array_bytes,
        fixed.uses_descriptor_buffer(),
    )?;

    let mut push = [0u8; PUSH_BYTES as usize];
    push[0..4].copy_from_slice(&(table.address as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&((table.address >> 32) as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push[12..16].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    let mut barriers = Barriers::new();
    use gantry_host::barriers::ResourceState;
    // UNDEFINED -> TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL; the
    // output starts as TRANSFER_DST for the 0xCCCCCCCC pre-fill.
    barriers.transition_image(&image, ResourceState::Common, ResourceState::CopyDest);
    barriers.transition_buffer(
        output.buffer,
        ResourceState::Common,
        ResourceState::CopyDest,
    );
    barriers.record(device, cmd);
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            clear.buffer,
            output.buffer,
            &[vk::BufferCopy::default().size(OUTPUT_BYTES)],
        );
        device.cmd_copy_buffer_to_image(
            cmd,
            upload.buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: SIZE,
                    height: SIZE,
                    depth: 1,
                })],
        );
    }
    barriers.transition_image(
        &image,
        ResourceState::CopyDest,
        ResourceState::NonPixelShaderResource,
    );
    barriers.transition_buffer(
        output.buffer,
        ResourceState::CopyDest,
        ResourceState::UnorderedAccess,
    );
    barriers.record(device, cmd);

    pipeline.bind_only(device, cmd, &push)?;
    fixed.bind(device, cmd, vk::PipelineBindPoint::COMPUTE, pipeline.layout);
    unsafe { device.cmd_dispatch(cmd, 1, 1, 1) };

    barriers.transition_buffer(
        output.buffer,
        ResourceState::UnorderedAccess,
        ResourceState::CopySource,
    );
    barriers.record(device, cmd);
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            output.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(OUTPUT_BYTES)],
        );
        // Execution ordering is not memory visibility for the host.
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

    let bytes = unsafe { readback.allocation.read(OUTPUT_BYTES as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    let got: &[f32] = unsafe {
        std::slice::from_raw_parts(bytes.as_ptr() as *const f32, INVOCATIONS as usize * 4)
    };
    // The shader computes x = (tid & 7) - 2 and y = (tid >> 3) - 1. In-bounds
    // invocations must return their texel; every other coordinate pair
    // (negative, width/height itself, or one past) must return the zero
    // texel. The four corners are 0.0/1.0 channels and must be bit-exact; the
    // greys round-trip through u8 so a driver's last-bit UNORM rounding point
    // does not matter.
    let mut exact = 0;
    let mut inside = 0;
    let mut outside = 0;
    let mut saw = [false; 5]; // negative x, past x, negative y, past y, far
    for tid in 0..INVOCATIONS as i32 {
        let x = (tid & 7) - 2;
        let y = (tid >> 3) - 1;
        let in_bounds = (0..SIZE as i32).contains(&x) && (0..SIZE as i32).contains(&y);
        if in_bounds {
            inside += 1;
        } else {
            outside += 1;
        }
        saw[0] |= x < 0;
        saw[1] |= x >= SIZE as i32;
        saw[2] |= y < 0;
        saw[3] |= y >= SIZE as i32;
        saw[4] |= x < -1 || y < -1;
        for channel in 0..4 {
            let value = got[tid as usize * 4 + channel];
            if !in_bounds {
                if value.to_bits() != 0 {
                    return Err(anyhow!(
                        "out-of-bounds invocation {tid} ({x}, {y}) channel {channel} returned {value}, expected 0.0"
                    ));
                }
                continue;
            }
            let byte = TEXELS[y as usize * SIZE as usize + x as usize][channel];
            let want = f32::from(byte) / 255.0;
            if byte == 0 || byte == 255 {
                if value.to_bits() != want.to_bits() {
                    return Err(anyhow!(
                        "invocation {tid} texel ({x}, {y}) channel {channel} is {value}, expected exactly {want}"
                    ));
                }
            }
            let round_trip = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            if round_trip != byte {
                return Err(anyhow!(
                    "invocation {tid} texel ({x}, {y}) channel {channel} reads {value} ({round_trip}), expected {byte}"
                ));
            }
            exact += 1;
        }
    }
    ensure!(
        (inside, outside) == (16, 32),
        "coordinate coverage is {inside} inside and {outside} outside, expected 16 and 32"
    );
    ensure!(
        saw.iter().all(|&seen| seen),
        "the out-of-bounds coordinate classes were not all exercised: {saw:?}"
    );

    println!(
        "device: {} | texload 4x4 RGBA8: {exact} channels exact (16 texels), {outside} out-of-bounds invocations zero (x -2..5, y -1..4) | image slot {IMAGE_SLOT} of {} | timeline value {value}",
        context.name,
        counts.images,
    );

    pipeline.destroy(device);
    fixed.destroy(device, &allocator);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(clear);
    allocator.destroy_buffer(output);
    allocator.destroy_buffer(table);
    allocator.destroy_image(image);
    allocator.destroy_buffer(upload);
    frames.destroy(device);
    Ok(())
}

/// Hand-encoded GFX10 compute program for `emit_compute_root`:
/// - `s[0:3]` = root UAV V# (output buffer, 64 bytes/thread: 1D, 1DArray, 2DArray, 3D)
/// - `s4`     = `TablePtr32` to SRV heap `[1D_T#, 1DArray_T#, 2DArray_T#, 3D_T#, coord_V#]`
/// - `v0`     = `ThreadIdInGroup(0)` (`0..6`)
const LOAD_DIMS_PROGRAM: [u32; 32] = [
    0xBE86_0304, // s_mov_b32 s6, s4
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF40C_0203, // s_load_dwordx8 s[8:15], s[6:7], 0
    0xFA00_0000,
    0xF40C_0403, // s_load_dwordx8 s[16:23], s[6:7], 32
    0xFA00_0020,
    0xF40C_0603, // s_load_dwordx8 s[24:31], s[6:7], 64
    0xFA00_0040,
    0xF40C_0803, // s_load_dwordx8 s[32:39], s[6:7], 96
    0xFA00_0060,
    0xF408_0A03, // s_load_dwordx4 s[40:43], s[6:7], 128
    0xFA00_0080,
    0xE038_2000, // buffer_load_dwordx4 v[4:7], v0, s[40:43], null idxen
    0x7D0A_0400,
    0xF000_0F00, // image_load v[8:11], v4, s[8:15] dmask:0xf dim:1D
    0x0002_0804,
    0xF000_0F20, // image_load v[12:15], v[4:5], s[16:23] dmask:0xf dim:1D_ARRAY
    0x0004_0C04,
    0xF000_0F28, // image_load v[16:19], v[4:6], s[24:31] dmask:0xf dim:2D_ARRAY
    0x0006_1004,
    0xF000_0F10, // image_load v[20:23], v[4:6], s[32:39] dmask:0xf dim:3D
    0x0008_1404,
    0x3402_0086, // v_lshlrev_b32 v1, 6, v0
    0xE078_1000, // buffer_store_dwordx4 v[8:11], v1, s[0:3], null offen offset:0
    0x7D00_0801,
    0xE078_1010, // buffer_store_dwordx4 v[12:15], v1, s[0:3], null offen offset:16
    0x7D00_0C01,
    0xE078_1020, // buffer_store_dwordx4 v[16:19], v1, s[0:3], null offen offset:32
    0x7D00_1001,
    0xE078_1030, // buffer_store_dwordx4 v[20:23], v1, s[0:3], null offen offset:48
    0x7D00_1401,
    0xBF81_0000, // s_endpgm
];

fn verify_vkhost_dimensions(context: Context) -> Result<String> {
    use ApiResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    const THREADS: u32 = 6;
    const OUT_STRIDE: usize = 16; // 4 * vec4 f32s
    const OUT_BYTES: u64 = (THREADS as usize * OUT_STRIDE * 4) as u64;
    const DEADLINE_NS: u64 = 5_000_000_000;

    texture::check_features(&context)?;
    let name = context.name.clone();
    let host = VkHost::new(context)?;
    let gpu: &dyn HostGpu = &host;

    let code: Vec<u8> = LOAD_DIMS_PROGRAM
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&code, false, 44)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("load_dims shader does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;
    ensure!(
        module.texture
            == Some(TextureReflection {
                uses_storage_images: true,
                ..TextureReflection::image_only()
            }),
        "unexpected reflection: {:?}",
        module.texture
    );

    let tex_1d = gpu.create_texture(&TextureDesc::texture_1d(
        4,
        Format::R8G8B8A8Unorm,
        TextureUsage::SAMPLED,
    ))?;
    let view_1d = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_1d,
        dimension: TextureViewDimension::D1,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;
    let tex_1da = gpu.create_texture(
        &TextureDesc::texture_1d(4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED).with_layers(3),
    )?;
    let view_1da = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_1da,
        dimension: TextureViewDimension::D1Array,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 3,
    })?;
    let tex_2da = gpu.create_texture(
        &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED).with_layers(2),
    )?;
    let view_2da =
        gpu.create_texture_view(&TextureViewDesc::array(tex_2da, Format::R8G8B8A8Unorm, 2))?;
    let tex_3d = gpu.create_texture(&TextureDesc::texture_3d(
        4,
        4,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage::SAMPLED,
    ))?;
    let view_3d = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_3d,
        dimension: TextureViewDimension::D3,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    let mk_texel = |tag: u8, x: u32, y: u32, z: u32| -> [u8; 4] {
        [tag, (x * 64) as u8, (y * 64) as u8, (z * 85) as u8]
    };
    let bytes_1d: Vec<u8> = (0..4).flat_map(|x| mk_texel(10, x, 0, 0)).collect();
    let bytes_1da: Vec<u8> = (0..3)
        .flat_map(|l| (0..4).flat_map(move |x| mk_texel(20, x, l, 0)))
        .collect();
    let bytes_2da: Vec<u8> = (0..2)
        .flat_map(|l| (0..4).flat_map(move |y| (0..4).flat_map(move |x| mk_texel(30, x, y, l))))
        .collect();
    let bytes_3d: Vec<u8> = (0..2)
        .flat_map(|z| (0..4).flat_map(move |y| (0..4).flat_map(move |x| mk_texel(40, x, y, z))))
        .collect();

    let upload_buf = |bytes: &[u8]| -> Result<_> {
        let id = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut map = gpu.map_buffer(id, 0, bytes.len() as u64)?;
        map.write(0, bytes)?;
        gpu.unmap_buffer(map);
        Ok(id)
    };
    let up_1d = upload_buf(&bytes_1d)?;
    let up_1da = upload_buf(&bytes_1da)?;
    let up_2da = upload_buf(&bytes_2da)?;
    let up_3d = upload_buf(&bytes_3d)?;

    // (x, y_or_layer, layer2d_or_z, 0): threads 0..4 in-bounds, 4..6 OOB on different axes.
    let coords: [[u32; 4]; THREADS as usize] = [
        [0, 0, 0, 0],
        [3, 2, 1, 0],
        [2, 1, 1, 0],
        [1, 2, 0, 0],
        [4, 0, 0, 0], // OOB x for all 4
        [1, 3, 2, 0], // in-bounds 1D, OOB layer/z for 1DArray/2DArray/3D
    ];
    let coord_bytes: Vec<u8> = coords
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let coord_buf = gpu.create_buffer(
        &BufferDesc::new(
            coord_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut cmap = gpu.map_buffer(coord_buf, 0, coord_bytes.len() as u64)?;
    cmap.write(0, &coord_bytes)?;
    gpu.unmap_buffer(cmap);

    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        5,
    ))?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(view_1d),
            Descriptor::Texture(view_1da),
            Descriptor::Texture(view_2da),
            Descriptor::Texture(view_3d),
            Descriptor::Buffer(BufferView::structured(
                gpu.buffer_address(coord_buf)?,
                coord_bytes.len() as u64,
                16,
            )),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 5));

    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 5)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
    ]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let all_1d = SubresourceRange::single(TextureAspect::Color);
    let all_1da = SubresourceRange::whole(TextureAspect::Color, 1, 3);
    let all_2da = SubresourceRange::whole(TextureAspect::Color, 1, 2);
    let all_3d = SubresourceRange::single(TextureAspect::Color);
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_1d, all_1d, Common, CopyDest),
            Barrier::texture(tex_1da, all_1da, Common, CopyDest),
            Barrier::texture(tex_2da, all_2da, Common, CopyDest),
            Barrier::texture(tex_3d, all_3d, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    for (buf, tex, pitch, slice, layers, ext) in [
        (up_1d, tex_1d, 16, 0, 1, Extent3::new(4, 1, 1)),
        (up_1da, tex_1da, 16, 16, 3, Extent3::new(4, 1, 1)),
        (up_2da, tex_2da, 16, 64, 2, Extent3::new(4, 4, 1)),
        (up_3d, tex_3d, 16, 64, 1, Extent3::new(4, 4, 2)),
    ] {
        for layer in 0..layers {
            gpu.copy_buffer_to_texture(
                list,
                &BufferTextureCopy {
                    buffer: buf,
                    buffer_offset: u64::from(layer) * u64::from(slice),
                    row_pitch: pitch,
                    slice_pitch: if ext.depth > 1 { slice } else { 0 },
                    texture: TextureSubresource {
                        texture: tex,
                        subresource: SubresourceRange {
                            aspect: TextureAspect::Color,
                            base_mip: 0,
                            mip_count: 1,
                            base_layer: layer,
                            layer_count: 1,
                        },
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: ext,
                },
            )?;
        }
    }
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_1d, all_1d, CopyDest, ShaderResource),
            Barrier::texture(tex_1da, all_1da, CopyDest, ShaderResource),
            Barrier::texture(tex_2da, all_2da, CopyDest, ShaderResource),
            Barrier::texture(tex_3d, all_3d, CopyDest, ShaderResource),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: gpu.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 5)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    let mut rmap = gpu.map_buffer(readback, 0, OUT_BYTES)?;
    rmap.read(0, &mut raw)?;
    gpu.unmap_buffer(rmap);
    let got: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for (tid, &[x, y, z, _]) in coords.iter().enumerate() {
        let base = tid * OUT_STRIDE;
        let check_dim = |slot_idx: usize, want: Option<[u8; 4]>, label: &str| -> Result<()> {
            for ch in 0..4 {
                let v = got[base + slot_idx * 4 + ch];
                match want {
                    None => ensure!(
                        v.to_bits() == 0,
                        "OOB {label} tid={tid} ({x},{y},{z}) ch={ch}: got {v}, expected 0"
                    ),
                    Some(w) => {
                        let r = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                        ensure!(
                            r == w[ch],
                            "{label} tid={tid} ({x},{y},{z}) ch={ch}: got {v} ({r}), expected {}",
                            w[ch]
                        );
                    }
                }
            }
            Ok(())
        };
        check_dim(0, (x < 4).then(|| mk_texel(10, x, 0, 0)), "1D")?;
        check_dim(
            1,
            (x < 4 && y < 3).then(|| mk_texel(20, x, y, 0)),
            "1DArray",
        )?;
        check_dim(
            2,
            (x < 4 && y < 4 && z < 2).then(|| mk_texel(30, x, y, z)),
            "2DArray",
        )?;
        check_dim(
            3,
            (x < 4 && y < 4 && z < 2).then(|| mk_texel(40, x, y, z)),
            "3D",
        )?;
    }

    gpu.wait_idle()?;
    let mip_summary = verify_mip_and_resinfo(&host, view_1da, view_2da, view_3d)?;
    let masked_summary = masked::verify_masked_slot_guard(&host)?;
    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    for buf in [readback, out_buf, coord_buf, up_3d, up_2da, up_1da, up_1d] {
        gpu.destroy_buffer(buf);
    }
    for view in [view_3d, view_2da, view_1da, view_1d] {
        gpu.destroy_texture_view(view);
    }
    for tex in [tex_3d, tex_2da, tex_1da, tex_1d] {
        gpu.destroy_texture(tex);
    }
    Ok(format!(
        "device: {name} | texload VkHost 1D/1DArray/2DArray/3D: 6/6 threads exact (in-bounds + OOB zero) | {mip_summary} | {masked_summary}"
    ))
}

fn mimg_inst(op: u32, dmask: u32, dim: u32, vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
    let w0 = 0xF000_0000 | ((op & 0x7F) << 18) | (op >> 7) | (dmask << 8) | (dim << 3);
    let w1 = (vaddr & 0xFF) | ((vdata & 0xFF) << 8) | ((srsrc >> 2) << 16);
    [w0, w1]
}

fn sload_x8(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF40C_0000 | ((sdata & 0x7F) << 6) | (sbase >> 1),
        0xFA00_0000 | offset,
    ]
}

fn sload_x4(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF408_0000 | ((sdata & 0x7F) << 6) | (sbase >> 1),
        0xFA00_0000 | offset,
    ]
}

fn verify_mip_and_resinfo(
    host: &VkHost,
    view_1da: gantry_host_api::TextureViewId,
    view_2da: gantry_host_api::TextureViewId,
    view_3d: gantry_host_api::TextureViewId,
) -> Result<String> {
    use ApiResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    const THREADS: u32 = 4;
    const OUT_STRIDE: usize = 32; // 8 * vec4 per thread (128 bytes)
    const OUT_BYTES: u64 = (THREADS as usize * OUT_STRIDE * 4) as u64;
    const DEADLINE_NS: u64 = 5_000_000_000;

    let gpu: &dyn HostGpu = host;
    let has_cube_array = host.context().features.image_cube_array;

    let mut words = vec![0xBE86_0304, 0xBE87_0380]; // s_mov_b32 s[6:7], {s4, 0}
    words.extend_from_slice(&sload_x8(8, 6, 0)); // view_mip (2D)
    words.extend_from_slice(&sload_x8(16, 6, 32)); // view_cube (Cube)
    words.extend_from_slice(&sload_x8(24, 6, 64)); // view_1da (1DArray)
    words.extend_from_slice(&sload_x8(32, 6, 96)); // view_2da (2DArray)
    words.extend_from_slice(&sload_x8(40, 6, 128)); // view_3d (3D)
    words.extend_from_slice(&sload_x8(48, 6, 160)); // view_cubearr (CubeArray or Cube fallback)
    words.extend_from_slice(&sload_x4(56, 6, 192)); // coord_buf V#
    words.extend_from_slice(&[
        0xE038_2000,
        0x7D0E_0400, // buffer_load_dwordx4 v[4:7], v0, s[56:59], null idxen
        0x3610_0C81, // v_and_b32 v8, 1, v6 (clamped valid mip for 2-mip textures)
        0x7E12_0280, // v_mov_b32 v9, 0
    ]);
    words.extend_from_slice(&mimg_inst(0x001, 0xF, 1, 12, 4, 8)); // image_load_mip 2D
    words.extend_from_slice(&mimg_inst(0x00E, 0xF, 1, 16, 8, 8)); // resinfo 2D
    words.extend_from_slice(&mimg_inst(0x00E, 0xF, 3, 20, 8, 16)); // resinfo Cube
    words.extend_from_slice(&mimg_inst(0x00E, 0xF, 4, 24, 9, 24)); // resinfo 1DArray
    words.extend_from_slice(&mimg_inst(0x00E, 0xF, 5, 28, 9, 32)); // resinfo 2DArray
    words.extend_from_slice(&mimg_inst(0x00E, 0xF, 2, 32, 9, 40)); // resinfo 3D
    words.extend_from_slice(&mimg_inst(0x00E, 0xF, 3, 36, 9, 48)); // resinfo CubeArray
    words.push(0x3402_0087); // v_lshlrev_b32 v1, 7, v0
    for (slot, vdata) in [12u32, 16, 20, 24, 28, 32, 36].into_iter().enumerate() {
        words.push(0xE078_1000 | (slot as u32 * 16));
        words.push(0x7D00_0001 | (vdata << 8));
    }
    words.push(0xBF81_0000); // s_endpgm

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("mip_resinfo shader does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;

    let tex_mip = gpu.create_texture(
        &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED).with_mips(2),
    )?;
    let view_mip = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_mip,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 2,
        base_layer: 0,
        layer_count: 1,
    })?;
    let tex_cube = gpu.create_texture(
        &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
            .with_mips(2)
            .with_layers(6),
    )?;
    let view_cube = gpu.create_texture_view(&TextureViewDesc {
        texture: tex_cube,
        dimension: TextureViewDimension::Cube,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 2,
        base_layer: 0,
        layer_count: 6,
    })?;
    let tex_cubearr = if has_cube_array {
        let tex = gpu.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(12),
        )?;
        let view = gpu.create_texture_view(&TextureViewDesc {
            texture: tex,
            dimension: TextureViewDimension::CubeArray,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 12,
        })?;
        Some((tex, view))
    } else {
        None
    };

    let mip0_bytes: Vec<u8> = (0..4u8)
        .flat_map(|y| (0..4u8).flat_map(move |x| [50, x * 64, y * 64, 255]))
        .collect();
    let mip1_bytes: Vec<u8> = (0..2u8)
        .flat_map(|y| (0..2u8).flat_map(move |x| [90, x * 128, y * 128, 255]))
        .collect();
    let up_mip0 = gpu.create_buffer(
        &BufferDesc::new(
            mip0_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let up_mip1 = gpu.create_buffer(
        &BufferDesc::new(
            mip1_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut m = gpu.map_buffer(up_mip0, 0, mip0_bytes.len() as u64)?;
        m.write(0, &mip0_bytes)?;
        gpu.unmap_buffer(m);
    }
    {
        let mut m = gpu.map_buffer(up_mip1, 0, mip1_bytes.len() as u64)?;
        m.write(0, &mip1_bytes)?;
        gpu.unmap_buffer(m);
    }

    let coords: [[u32; 4]; THREADS as usize] = [
        [1, 0, 0, 0], // mip 0 in-bounds
        [1, 1, 1, 0], // mip 1 in-bounds
        [2, 1, 1, 0], // mip 1 OOB x (2 >= 2)
        [0, 0, 2, 0], // OOB mip (2 >= 2)
    ];
    let coord_bytes: Vec<u8> = coords
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let coord_buf = gpu.create_buffer(
        &BufferDesc::new(
            coord_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut m = gpu.map_buffer(coord_buf, 0, coord_bytes.len() as u64)?;
        m.write(0, &coord_bytes)?;
        gpu.unmap_buffer(m);
    }

    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        7,
    ))?;
    let slot5_view = tex_cubearr.map(|(_, v)| v).unwrap_or(view_cube);
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(view_mip),
            Descriptor::Texture(view_cube),
            Descriptor::Texture(view_1da),
            Descriptor::Texture(view_2da),
            Descriptor::Texture(view_3d),
            Descriptor::Texture(slot5_view),
            Descriptor::Buffer(BufferView::structured(
                gpu.buffer_address(coord_buf)?,
                coord_bytes.len() as u64,
                16,
            )),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 7));

    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 7)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
    ]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let all_mip = SubresourceRange::whole(TextureAspect::Color, 2, 1);
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_mip, all_mip, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    for (mip, buf, w, h) in [(0u32, up_mip0, 4u32, 4u32), (1u32, up_mip1, 2u32, 2u32)] {
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 0,
                row_pitch: w * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex_mip,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(w, h),
            },
        )?;
    }
    gpu.barriers(
        list,
        &[Barrier::texture(tex_mip, all_mip, CopyDest, ShaderResource)],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: gpu.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 7)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    let mut rmap = gpu.map_buffer(readback, 0, OUT_BYTES)?;
    rmap.read(0, &mut raw)?;
    gpu.unmap_buffer(rmap);
    let words_out: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for tid in 0..THREADS as usize {
        let base = tid * OUT_STRIDE;
        let expected_mip = match tid {
            0 => Some([50u8, 64, 0, 255]),
            1 => Some([90u8, 128, 128, 255]),
            _ => None,
        };
        for ch in 0..4 {
            let f = f32::from_bits(words_out[base + ch]);
            match expected_mip {
                None => ensure!(
                    f.to_bits() == 0,
                    "image_load_mip OOB tid={tid} ch={ch}: got {f}, expected 0"
                ),
                Some(w) => {
                    let r = (f.clamp(0.0, 1.0) * 255.0).round() as u8;
                    ensure!(
                        r == w[ch],
                        "image_load_mip tid={tid} ch={ch}: got {f} ({r}), expected {}",
                        w[ch]
                    );
                }
            }
        }
        let lod = (coords[tid][2] & 1) as usize;
        let dim = 4u32 >> lod;
        ensure!(
            (
                words_out[base + 4],
                words_out[base + 5],
                words_out[base + 7]
            ) == (dim, dim, 2),
            "resinfo 2D tid={tid}: got {:?}",
            &words_out[base + 4..base + 8]
        );
        ensure!(
            &words_out[base + 8..base + 12] == [dim, dim, 6, 2],
            "resinfo Cube tid={tid}: got {:?}",
            &words_out[base + 8..base + 12]
        );
        ensure!(
            (
                words_out[base + 12],
                words_out[base + 13],
                words_out[base + 15]
            ) == (4, 3, 1),
            "resinfo 1DArray tid={tid}: got {:?}",
            &words_out[base + 12..base + 16]
        );
        ensure!(
            &words_out[base + 16..base + 20] == [4, 4, 2, 1],
            "resinfo 2DArray tid={tid}: got {:?}",
            &words_out[base + 16..base + 20]
        );
        ensure!(
            &words_out[base + 20..base + 24] == [4, 4, 2, 1],
            "resinfo 3D tid={tid}: got {:?}",
            &words_out[base + 20..base + 24]
        );
        if has_cube_array {
            ensure!(
                &words_out[base + 24..base + 28] == [4, 4, 12, 1],
                "resinfo CubeArray tid={tid}: got {:?}",
                &words_out[base + 24..base + 28]
            );
        }
    }

    gpu.wait_idle()?;
    let masked_mip_summary = verify_masked_load_mip(host, view_mip)?;
    gpu.wait_idle()?;
    let d16_summary = verify_d16_load(host)?;
    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(srv_heap);
    for buf in [readback, out_buf, coord_buf, up_mip1, up_mip0] {
        gpu.destroy_buffer(buf);
    }
    if let Some((tex, view)) = tex_cubearr {
        gpu.destroy_texture_view(view);
        gpu.destroy_texture(tex);
    }
    gpu.destroy_texture_view(view_cube);
    gpu.destroy_texture(tex_cube);
    gpu.destroy_texture_view(view_mip);
    gpu.destroy_texture(tex_mip);

    Ok(format!(
        "image_load_mip (4/4 mips+OOB) + image_get_resinfo (2D/Cube/1DArray/2DArray/3D{}): exact | {masked_mip_summary} | {d16_summary}",
        if has_cube_array { "/CubeArray" } else { "" }
    ))
}

fn verify_masked_load_mip(
    host: &VkHost,
    view_mip: gantry_host_api::TextureViewId,
) -> Result<String> {
    use ApiResourceState::{Common, CopyDest, CopySource, UnorderedAccess};
    const THREADS: u32 = 8;
    const OUT_BYTES: u64 = (THREADS as u64) * 16;
    const DEADLINE_NS: u64 = 5_000_000_000;

    let gpu: &dyn HostGpu = host;
    let mut words = vec![0xBE86_0304, 0xBE87_0380]; // s_mov_b32 s[6:7], {s4, 0}
    words.extend_from_slice(&sload_x8(8, 6, 0)); // view_mip (2D, wave-uniform)
    words.extend_from_slice(&sload_x4(16, 6, 32)); // coord_buf V#
    words.extend_from_slice(&[
        0xE038_2000,
        0x7D04_0400, // buffer_load_dwordx4 v[4:7], v0, s[16:19], null idxen
    ]);
    for k in 0..4u32 {
        words.extend_from_slice(&[0x7E00_02FF | ((16 + k) << 17), 0xDEAD_0010 + k]);
    }
    words.extend_from_slice(&[
        0x3602_0081, // v_and_b32 v1, 1, v0
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7DA4_0280, // v_cmpx_eq_u32 0, v1 (even lanes active)
    ]);
    words.extend_from_slice(&mimg_inst(0x001, 0xF, 1, 16, 4, 8)); // masked image_load_mip 2D
    words.extend_from_slice(&[
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0x3404_0084, // v_lshlrev_b32 v2, 4, v0
        0xE078_1000, // buffer_store_dwordx4 v[16:19], v2, s[0:3], null offen
        0x7D00_1002,
        0xBF81_0000, // s_endpgm
    ]);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("masked_load_mip shader does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;
    ensure!(
        module.required_subgroup_size.is_none(),
        "masked image_load_mip unexpectedly required subgroup size {:?}",
        module.required_subgroup_size
    );

    let coords: [[u32; 4]; THREADS as usize] = [
        [1, 0, 0, 0],                          // 0 (active): mip 0 in-bounds
        [0, 1, 0, 0],                          // 1 (inactive): in-bounds
        [1, 1, 1, 0],                          // 2 (active): mip 1 in-bounds
        [2, 1, 1, 0],                          // 3 (inactive): mip 1 OOB x
        [2, 1, 1, 0],                          // 4 (active): mip 1 OOB x
        [1000, 1000, 99, 0],                   // 5 (inactive): huge OOB coords + mip
        [0, 0, 2, 0],                          // 6 (active): OOB mip
        [u32::MAX, u32::MAX - 1, u32::MAX, 0], // 7 (inactive): max OOB coords + mip
    ];
    let coord_bytes: Vec<u8> = coords
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let coord_buf = gpu.create_buffer(
        &BufferDesc::new(
            coord_bytes.len() as u64,
            BufferUsage {
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut m = gpu.map_buffer(coord_buf, 0, coord_bytes.len() as u64)?;
        m.write(0, &coord_bytes)?;
        gpu.unmap_buffer(m);
    }

    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        2,
    ))?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(view_mip),
            Descriptor::Buffer(BufferView::structured(
                gpu.buffer_address(coord_buf)?,
                coord_bytes.len() as u64,
                16,
            )),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 2));

    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
    ]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: gpu.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 2)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    let mut rmap = gpu.map_buffer(readback, 0, OUT_BYTES)?;
    rmap.read(0, &mut raw)?;
    gpu.unmap_buffer(rmap);
    let words_out: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for tid in 0..THREADS as usize {
        let base = tid * 4;
        if (tid & 1) == 0 {
            let expected = match tid {
                0 => Some([50u8, 64, 0, 255]),
                2 => Some([90u8, 128, 128, 255]),
                _ => None,
            };
            for ch in 0..4 {
                let f = f32::from_bits(words_out[base + ch]);
                match expected {
                    None => ensure!(
                        f.to_bits() == 0,
                        "masked image_load_mip OOB tid={tid} ch={ch}: got {f}, expected 0"
                    ),
                    Some(w) => {
                        let r = (f.clamp(0.0, 1.0) * 255.0).round() as u8;
                        ensure!(
                            r == w[ch],
                            "masked image_load_mip tid={tid} ch={ch}: got {f} ({r}), expected {}",
                            w[ch]
                        );
                    }
                }
            }
        } else {
            for ch in 0..4 {
                let want = 0xDEAD_0010 + ch as u32;
                let got_bits = words_out[base + ch];
                ensure!(
                    got_bits == want,
                    "masked image_load_mip inactive tid={tid} ch={ch}: got 0x{got_bits:08X}, expected sentinel 0x{want:08X}"
                );
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(srv_heap);
    for buf in [readback, out_buf, coord_buf] {
        gpu.destroy_buffer(buf);
    }

    Ok(
        "masked image_load_mip (4 active mips+OOB + 4 inactive OOB sentinels preserved)"
            .to_string(),
    )
}

fn d16_load_program() -> Vec<u32> {
    let mut words = vec![0xBE86_0304, 0xBE87_0380]; // s_mov_b32 s[6:7], {s4, 0}
    words.extend_from_slice(&sload_x8(8, 6, 0)); // RGBA8Unorm T#
    words.extend_from_slice(&sload_x8(16, 6, 32)); // RGBA16F (2 mips) T#
    words.extend_from_slice(&sload_x8(24, 6, 64)); // R16Uint T#
    words.extend_from_slice(&sload_x8(32, 6, 96)); // R32Uint T#
    words.extend_from_slice(&sload_x8(40, 6, 128)); // R32Sint T#
    words.extend_from_slice(&[
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E08_02FF,
        0xDEAD_BEEF, // v4 = 0xDEAD_BEEF (proves dmask:0x1 d16 zeros hi16)
        0x7E0C_02FF,
        0xDEAD_BEEF, // v6 = 0xDEAD_BEEF (proves dmask:0x7 d16 zeros hi16)
        0x7E28_0280, // v20 = 0
        0x7E2A_0280, // v21 = 0
        0x7E2C_0300, // v22 = v0 (mip = tid)
    ]);
    let mut mimg_d16 = |op: u32, dmask: u32, vdata: u32, vaddr: u32, srsrc: u32| {
        let mut inst = mimg_inst(op, dmask, 1, vdata, vaddr, srsrc);
        inst[1] |= 1 << 31; // d16 = 1
        words.extend_from_slice(&inst);
    };
    mimg_d16(0x000, 0x1, 4, 0, 8); // v4 = RGBA8 dmask:0x1 d16
    mimg_d16(0x000, 0x7, 5, 0, 8); // v[5:6] = RGBA8 dmask:0x7 d16
    mimg_d16(0x001, 0xF, 7, 20, 16); // v[7:8] = RGBA16F mip=tid d16
    mimg_d16(0x000, 0x1, 9, 0, 24); // v9 = R16Uint d16
    mimg_d16(0x000, 0x1, 10, 0, 32); // v10 = R32Uint d16 (saturates >65535)
    mimg_d16(0x000, 0x1, 11, 0, 40); // v11 = R32Sint d16 (clamps [-32768, 32767])
    words.extend_from_slice(&[
        0x3418_0085, // v_lshlrev_b32 v12, 5, v0 (tid * 32)
        0xE078_1000, // buffer_store_dwordx4 v[4:7], v12, s[0:3], null offen offset:0
        0x7D00_040C,
        0xE078_1010, // buffer_store_dwordx4 v[8:11], v12, s[0:3], null offen offset:16
        0x7D00_080C,
        0xBF81_0000, // s_endpgm
    ]);
    words
}

fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mag = bits & 0x7FFF_FFFF;
    if mag == 0 {
        return sign;
    }
    let exp = ((mag >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = mag & 0x7F_FFFF;
    let rounded = if exp <= 0 {
        0u16
    } else if exp >= 31 {
        0x7C00u16
    } else {
        let m10 = (mant >> 13) as u16;
        let rem = mant & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (m10 & 1) != 0);
        ((exp as u16) << 10) + m10 + u16::from(round_up)
    };
    sign | rounded
}

fn verify_d16_load(host: &VkHost) -> Result<String> {
    use ApiResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    const THREADS: u32 = 2;
    const OUT_STRIDE: usize = 8;
    const OUT_BYTES: u64 = (THREADS as usize * OUT_STRIDE * 4) as u64;
    const DEADLINE_NS: u64 = 5_000_000_000;

    let gpu: &dyn HostGpu = host;
    let words = d16_load_program();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 32)?;
    let thread = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("d16_load shader does not read v0"))?;
    let io = Io {
        inputs: vec![(thread, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;

    let usage = TextureUsage {
        sampled: true,
        copy_dest: true,
        ..TextureUsage::NONE
    };
    let tex_rgba8 =
        gpu.create_texture(&TextureDesc::texture_2d(2, 1, Format::R8G8B8A8Unorm, usage))?;
    let tex_f16 = gpu.create_texture(
        &TextureDesc::texture_2d(2, 2, Format::R16G16B16A16Float, usage).with_mips(2),
    )?;
    let tex_r16u = gpu.create_texture(&TextureDesc::texture_2d(2, 1, Format::R16Uint, usage))?;
    let tex_r32u = gpu.create_texture(&TextureDesc::texture_2d(2, 1, Format::R32Uint, usage))?;
    let tex_r32s = gpu.create_texture(&TextureDesc::texture_2d(2, 1, Format::R32Sint, usage))?;

    let view_rgba8 = gpu.create_texture_view(&TextureViewDesc::level_zero(
        tex_rgba8,
        Format::R8G8B8A8Unorm,
    ))?;
    let view_f16 = gpu.create_texture_view(&TextureViewDesc {
        mip_count: 2,
        ..TextureViewDesc::level_zero(tex_f16, Format::R16G16B16A16Float)
    })?;
    let view_r16u =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_r16u, Format::R16Uint))?;
    let view_r32u =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_r32u, Format::R32Uint))?;
    let view_r32s =
        gpu.create_texture_view(&TextureViewDesc::level_zero(tex_r32s, Format::R32Sint))?;

    let make_upload = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut m = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        m.write(0, bytes)?;
        gpu.unmap_buffer(m);
        Ok(buf)
    };
    let rgba8_data: [[u8; 4]; 2] = [[255, 0, 128, 255], [0, 255, 64, 128]];
    let up_rgba8 = make_upload(&rgba8_data.iter().flatten().copied().collect::<Vec<_>>())?;
    let f16_m0: [u16; 16] = [
        0x3800, 0xBE00, 0x4000, 0x3400, // (0,0): [0.5, -1.5, 2.0, 0.25]
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let f16_m1: [u16; 4] = [0x3C00, 0x4200, 0xB800, 0x4400]; // [1.0, 3.0, -0.5, 4.0]
    let up_f16_m0 = make_upload(
        &f16_m0
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let up_f16_m1 = make_upload(
        &f16_m1
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let up_r16u = make_upload(
        &[1234u16, 65000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let up_r32u = make_upload(
        &[70000u32, 42]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let up_r32s = make_upload(
        &[-42i32, 40000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;

    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        5,
    ))?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(view_rgba8),
            Descriptor::Texture(view_f16),
            Descriptor::Texture(view_r16u),
            Descriptor::Texture(view_r32u),
            Descriptor::Texture(view_r32s),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 5));

    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &[TableRange::new(DescriptorKind::ShaderResourceView, 5)],
        },
    ]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;

    let color = SubresourceRange::single(TextureAspect::Color);
    let mips2 = SubresourceRange::whole(TextureAspect::Color, 2, 1);
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_rgba8, color, Common, CopyDest),
            Barrier::texture(tex_f16, mips2, Common, CopyDest),
            Barrier::texture(tex_r16u, color, Common, CopyDest),
            Barrier::texture(tex_r32u, color, Common, CopyDest),
            Barrier::texture(tex_r32s, color, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    let copy_2d = |list, buffer, texture, width, height, row_pitch, mip| -> Result<()> {
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer,
                buffer_offset: 0,
                row_pitch,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(width, height),
            },
        )?;
        Ok(())
    };
    copy_2d(list, up_rgba8, tex_rgba8, 2, 1, 8, 0)?;
    copy_2d(list, up_f16_m0, tex_f16, 2, 2, 16, 0)?;
    copy_2d(list, up_f16_m1, tex_f16, 1, 1, 8, 1)?;
    copy_2d(list, up_r16u, tex_r16u, 2, 1, 4, 0)?;
    copy_2d(list, up_r32u, tex_r32u, 2, 1, 8, 0)?;
    copy_2d(list, up_r32s, tex_r32s, 2, 1, 8, 0)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex_rgba8, color, CopyDest, ShaderResource),
            Barrier::texture(tex_f16, mips2, CopyDest, ShaderResource),
            Barrier::texture(tex_r16u, color, CopyDest, ShaderResource),
            Barrier::texture(tex_r32u, color, CopyDest, ShaderResource),
            Barrier::texture(tex_r32s, color, CopyDest, ShaderResource),
        ],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: gpu.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 5)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    gpu.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    let mut rmap = gpu.map_buffer(readback, 0, OUT_BYTES)?;
    rmap.read(0, &mut raw)?;
    gpu.unmap_buffer(rmap);
    let words_out: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for tid in 0..THREADS as usize {
        let base = tid * OUT_STRIDE;
        let rgba = rgba8_data[tid];
        let r16 = f32_to_f16_rne(f32::from(rgba[0]) / 255.0);
        let g16 = f32_to_f16_rne(f32::from(rgba[1]) / 255.0);
        let b16 = f32_to_f16_rne(f32::from(rgba[2]) / 255.0);
        ensure!(
            words_out[base] == u32::from(r16),
            "d16 dmask:0x1 tid={tid}: got 0x{:08X}, expected 0x{:08X}",
            words_out[base],
            r16
        );
        ensure!(
            words_out[base + 1] == (u32::from(r16) | (u32::from(g16) << 16)),
            "d16 dmask:0x7[0] tid={tid}: got 0x{:08X}",
            words_out[base + 1]
        );
        ensure!(
            words_out[base + 2] == u32::from(b16),
            "d16 dmask:0x7[1] tid={tid}: got 0x{:08X}, expected 0x{:08X}",
            words_out[base + 2],
            b16
        );
        let want_f16 = if tid == 0 {
            [0xBE00_3800u32, 0x3400_4000]
        } else {
            [0x4200_3C00u32, 0x4400_B800]
        };
        ensure!(
            words_out[base + 3] == want_f16[0] && words_out[base + 4] == want_f16[1],
            "d16 load_mip RGBA16F tid={tid}: got [{:#X}, {:#X}], expected [{:#X}, {:#X}]",
            words_out[base + 3],
            words_out[base + 4],
            want_f16[0],
            want_f16[1]
        );
        let want_r16u = if tid == 0 { 1234 } else { 65000 };
        let want_r32u = if tid == 0 { 0xFFFF } else { 42 };
        let want_r32s = if tid == 0 { 0xFFD6 } else { 0x7FFF };
        ensure!(words_out[base + 5] == want_r16u, "d16 R16Uint tid={tid}");
        ensure!(words_out[base + 6] == want_r32u, "d16 R32Uint tid={tid}");
        ensure!(words_out[base + 7] == want_r32s, "d16 R32Sint tid={tid}");
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(srv_heap);
    for buf in [
        readback, out_buf, up_r32s, up_r32u, up_r16u, up_f16_m1, up_f16_m0, up_rgba8,
    ] {
        gpu.destroy_buffer(buf);
    }
    for view in [view_r32s, view_r32u, view_r16u, view_f16, view_rgba8] {
        gpu.destroy_texture_view(view);
    }
    for tex in [tex_r32s, tex_r32u, tex_r16u, tex_f16, tex_rgba8] {
        gpu.destroy_texture(tex);
    }

    Ok("d16 image_load/load_mip (RGBA8 odd hi16=0, RGBA16F mips, R16Uint, R32Uint sat, R32Sint clamp)".to_string())
}
