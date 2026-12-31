//! V2b: allocator, image, timeline and deferred destruction, headless.
//!
//! Allocates buffers of every memory kind from shared blocks, copies a pattern
//! upload -> device -> readback, clears an image and copies it back, then
//! retires everything through the timeline. No window and no swapchain, so it
//! runs on any Vulkan 1.3 device.
//!
//! RFC 0014 H2 and H3: `--vkhost` also reads the mesh-shader bring-up, runs the
//! device-free mesh pipeline checks on the device and, where the device meets
//! the floor (`Features::mesh_shaders`), draws a hand-assembled mesh module
//! directly and from indirect records (`resources/mesh.rs`).
//!
//! V5 (#153): `--vkhost` runs the same allocator through `VkHost` instead,
//! boxed as `Box<dyn HostGpu>`, and checks through the trait object only:
//!
//! - the adapter, device and feature reports against the physical device:
//!   name, PCI ids, API 1.3 and limits, `coherent_memory` set and every
//!   capability the host does not implement reported false;
//! - an upload buffer mapped, filled with a 4 KiB pattern, unmapped and read
//!   back through a second mapping and through a 64-byte window at offset
//!   1000, and a readback buffer through the cached host path;
//! - the named refusals: zero size, no usage, above `max_buffer_bytes`, mapping
//!   device-local memory, a second window, a window past the end, a zero-size
//!   window, a write past the window and another host's range;
//! - a destroyed id rejected with `InvalidHandle` after its slot is reused
//!   with a new generation;
//! - a buffer destroyed while mapped staying usable until its unmap;
//! - (#155) a 4 KiB pattern mapped into an upload buffer, copied upload ->
//!   device -> readback on one copy list with buffer barriers, submitted with
//!   a fence signal, waited on and read back exactly; the same list recorded
//!   again, submitted waiting on value 1 and signalling 2, copying 64 bytes
//!   to the readback buffer's end; a fence created at 5; a wait from another
//!   thread released by a submission; a list begun again right after its
//!   submit with no wait (its first submission carries a 64 MiB copy, so it
//!   is still running), re-recorded, submitted and read back exactly; a wait
//!   for a value nothing signals
//!   timing out; the named recording and submission refusals, each leaving
//!   the list as it was; destroyed list, fence and recorded-buffer ids
//!   rejected with `InvalidHandle`; and the canonical `buffer_copy` trace
//!   replayed through `TracePlayer`;
//! - (#157) a 16x16 RGBA8 texture with 5 mips and 2 layers, an sRGB array
//!   view over mips 1-3, cube and volume views; an upload buffer copied into
//!   three of its subresources with a padded row pitch and back out with two
//!   other pitches; two texture -> texture copies into an sRGB texture, one of
//!   them two mips at once; a D32 depth plane, a texture created in
//!   `CopyDest` (copied into with no barrier) and one created `Undefined`,
//!   each round-tripped; all read back and compared byte for byte, padding
//!   included, after a barrier chain Common -> CopyDest -> CopySource ->
//!   ShaderResource -> CopySource whose batch splits on an overlapping window;
//!   a texture destroyed while its initial transition may still run; the named
//!   texture, view, copy, barrier and clear refusals; and destroyed texture,
//!   view and recorded-texture ids rejected with `InvalidHandle`;
//! - (#159) RFC 0008 root signatures: section 8's `[Constants { 2 }, Uav]`,
//!   today's emitter's `[Constants { 4 }]` and the boot shape with `b1`/`s1`
//!   moved off the table's registers and a static sampler (where the device
//!   has RFC 0005's texture set); a hand-written compute module, an emitted
//!   `s_endpgm` module and a hand-written graphics pair whose fragment stage
//!   declares set 0, each created and bound on its list kind; root constants
//!   and a root V# pushed, the boot signature's table checked against its
//!   shape; the lists submitted and waited on; the named signature, pipeline
//!   and binding refusals; and destroyed pipeline and signature ids rejected
//!   with `InvalidHandle`;
//! - (#161) a 16x16 RGBA8 target and its D32 depth plane cleared through
//!   `clear_render_target`/`clear_depth_stencil`, then one render pass that
//!   loads both and draws a triangle at depth 0.5, a covering triangle at
//!   0.25 through two scissors (one with a negative origin) and an indexed
//!   quad at 0.625 (first index 3, base vertex 8, ending at the index view's
//!   last index) that the depth test hides behind both, and a second pass
//!   whose clear load is bounded by a 4x4 render area; colours come from
//!   root constants through a hand-written vertex/fragment pair. A compute
//!   list dispatches a hand-written module that reads two root constants and
//!   a root SRV and writes a root UAV through their V# addresses. Every
//!   colour, depth and result word is compared with a CPU model; the named
//!   pass, viewport, scissor, vertex/index, draw, dispatch and clear
//!   refusals, a destroyed bound index buffer and a destroyed attachment view
//!   are checked, and (#168) a draw through RFC 0005's set (where the device
//!   has it) binds the host's set and records a degenerate triangle; (#184)
//!   a pass over a separate 4x4 target and D32 plane takes two colour clears
//!   and a depth clear inside it (`vkCmdClearAttachments` on the pass's own
//!   instance, read back after its clear load), and a clear of a view the
//!   pass does not attach or of a view larger than its render area is
//!   refused by name;
//! - (#177) descriptor heaps in buffer memory: an SRV heap whose V#s are
//!   written, one of them copied from a staging heap, plus a T# where the
//!   device has RFC 0005's set, and a UAV heap; an RFC 0008
//!   `[Constants { 2 }, Table { [Srv x 2, Uav x 1] }]` signature whose table
//!   names slots 1-2 and 1 (each heap's slot 0 is a decoy), and a
//!   hand-written module that follows each range's address to its V#s and
//!   copies the SRV range's records out. The dispatch's results, including
//!   a read past one V#'s size, and the 24 record dwords are compared
//!   exactly; the named heap, write, copy and table refusals leave the
//!   records as they were (the readback proves it), and a destroyed heap
//!   that a recorded table names invalidates the recording;
//! - (#189) RFC 0010 global barriers (V6a): a dispatch writes a root UAV,
//!   `GlobalBarrier::new(COMPUTE_SHADING, SHADER_WRITE, COPY, COPY_READ)`
//!   orders it before a copy to a readback buffer, and a copy, `FULL`, then a
//!   dispatch that reads the copy through a root SRV and writes a root UAV
//!   each read back exactly. Both orders are hazards without their barrier,
//!   so synchronization validation is the negative half and the unbarriered
//!   form is never recorded. An empty slice and elements with a `NONE` side
//!   record nothing; the named refusals (a list that is not recording or
//!   destroyed, a non-empty slice inside a render pass, a compute stage on a
//!   copy list, an access outside its side's stages) leave their lists
//!   recording, which a copy after them proves;
//! - (#165) the swapchain answering `Unsupported("swapchain")` on this
//!   headless context, whose `single_plane_swapchain` stays false (`present
//!   --vkhost` is the swapchain's proof).
//!
//! The host is dropped before the validation count is read, so the count
//! includes device destruction: a buffer the host failed to release fails the
//! run.
//!
//! `cargo run --release --bin resources -- [--device N] [--validation] [--vkhost]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::barriers::{Barriers as VkBarriers, ResourceState};
use gantry_host::context::Context;
use gantry_host::resources::{Allocator, MemoryKind, Retired, RetiredItem};
use gantry_host::sync::{barrier, Frames};

const BUFFER_SIZE: u64 = 64 * 1024;
const IMAGE_EXTENT: vk::Extent3D = vk::Extent3D {
    width: 64,
    height: 64,
    depth: 1,
};
const IMAGE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
/// Chosen so the UNORM conversion is exact: 64/255, 128/255, 255/255.
const CLEAR: [f32; 4] = [64.0 / 255.0, 128.0 / 255.0, 1.0, 1.0];

#[path = "resources/heap.rs"]
mod heap;
#[path = "resources/hoststate.rs"]
mod hoststate;
#[path = "resources/mesh.rs"]
mod mesh;
#[path = "resources/stencil.rs"]
mod stencil;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    if args.iter().any(|arg| arg == "--vkhost") {
        if args.iter().any(|arg| arg == "--heap") {
            return heap::run(context);
        }
        return vkhost::run(context);
    }
    run(&context)
}

fn run(context: &Context) -> Result<()> {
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

    // Staging in host memory, the real resource device-local, results back in
    // cached host memory. Each comes from its own block.
    let upload = allocator.create_buffer(
        BUFFER_SIZE,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let staging = allocator.create_buffer(
        BUFFER_SIZE,
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        BUFFER_SIZE,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let pixels = allocator.create_buffer(
        (IMAGE_EXTENT.width * IMAGE_EXTENT.height * 4) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    // Suballocation: eight small buffers must share the block the staging
    // buffer already lives in.
    let smalls: Vec<_> = (0..8)
        .map(|_| {
            allocator.create_buffer(
                4096,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                MemoryKind::Device,
            )
        })
        .collect::<Result<_>>()?;

    let image = allocator.create_image(
        IMAGE_EXTENT,
        IMAGE_FORMAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;

    let pattern: Vec<u8> = (0..BUFFER_SIZE).map(|i| (i % 251) as u8).collect();
    unsafe { upload.allocation.write(&pattern) }
        .ok_or_else(|| anyhow!("upload buffer is not mapped"))?;

    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    let mut barriers = VkBarriers::new();
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            staging.buffer,
            &[vk::BufferCopy::default().size(BUFFER_SIZE)],
        );
        // Consecutive writes need a dependency even when the resource state stays the same.
        barriers.transition_buffer(
            staging.buffer,
            ResourceState::CopyDest,
            ResourceState::CopyDest,
        );
        barriers.record(device, cmd);
        device.cmd_copy_buffer(
            cmd,
            upload.buffer,
            staging.buffer,
            &[vk::BufferCopy::default().size(BUFFER_SIZE)],
        );
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            )]),
        );
        device.cmd_copy_buffer(
            cmd,
            staging.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(BUFFER_SIZE)],
        );

        let color = vk::ImageAspectFlags::COLOR;
        // D3D12-state transitions; the translator picks stages, access and
        // layouts, and merges repeated transitions of the same image.
        barriers.transition_image(&image, ResourceState::Common, ResourceState::CopyDest);
        barriers.record(device, cmd);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(color)
            .level_count(1)
            .layer_count(1);
        let clear = |float32| {
            device.cmd_clear_color_image(
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32 },
                &[range],
            );
        };
        clear([0.0; 4]);
        barriers.transition_image(&image, ResourceState::CopyDest, ResourceState::CopyDest);
        barriers.record(device, cmd);
        clear(CLEAR);
        barriers.transition_image(&image, ResourceState::CopyDest, ResourceState::CopySource);
        barriers.record(device, cmd);
        device.cmd_copy_image_to_buffer(
            cmd,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            pixels.buffer,
            &[vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(color)
                        .layer_count(1),
                )
                .image_extent(IMAGE_EXTENT)],
        );
        // A timeline wait orders execution; it does not make device writes
        // visible to the host.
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
    *image.layout.lock().expect("layout") = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;

    let value = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, value)?;

    // Buffer round trip.
    let got = unsafe { readback.allocation.read(BUFFER_SIZE as usize) }
        .ok_or_else(|| anyhow!("readback buffer is not mapped"))?;
    if got != &pattern[..] {
        let at = got.iter().zip(&pattern).position(|(a, b)| a != b);
        return Err(anyhow!("buffer mismatch at byte {at:?}"));
    }

    // Image round trip: every pixel must be the clear colour.
    let want = [
        (CLEAR[0] * 255.0) as u8,
        (CLEAR[1] * 255.0) as u8,
        (CLEAR[2] * 255.0) as u8,
        255,
    ];
    let got = unsafe {
        pixels
            .allocation
            .read((IMAGE_EXTENT.width * IMAGE_EXTENT.height * 4) as usize)
    }
    .ok_or_else(|| anyhow!("pixel buffer is not mapped"))?;
    let bad = got.chunks_exact(4).position(|pixel| pixel != want);
    if let Some(index) = bad {
        let pixel = &got[index * 4..index * 4 + 4];
        return Err(anyhow!(
            "image mismatch at pixel {index}: {pixel:?} != {want:?}"
        ));
    }

    // Retire everything on the timeline value that used it. The retired queue
    // owns the resources, so there is exactly one destroy path.
    let mut retired = Retired::default();
    for small in smalls {
        retired.push(value, RetiredItem::Buffer(small));
    }
    retired.push(value, RetiredItem::Buffer(upload));
    retired.push(value, RetiredItem::Buffer(staging));
    retired.push(value, RetiredItem::Buffer(readback));
    retired.push(value, RetiredItem::Buffer(pixels));
    retired.push(value, RetiredItem::Image(image));

    let completed = frames.timeline().completed(device)?;
    let due = retired.due(completed);
    let released = due.len();
    if released != 13 {
        return Err(anyhow!("retired {released} items, expected 13"));
    }
    let (reserved, used) = allocator.stats();
    let blocks = allocator.block_count();
    for item in due {
        match item {
            RetiredItem::Buffer(buffer) => allocator.destroy_buffer(buffer),
            RetiredItem::Image(image) => allocator.destroy_image(image),
            RetiredItem::Memory(memory) => unsafe { device.free_memory(memory, None) },
        }
    }

    let (after, _) = allocator.stats();
    println!(
        "device: {} | blocks {blocks} | reserved {} KiB | used {} KiB | after release {} KiB | retired {released} at value {value}",
        context.name,
        reserved / 1024,
        used / 1024,
        after / 1024,
    );
    frames.destroy(device);
    Ok(())
}

/// `--vkhost`: the module documentation's V5 checks.
mod vkhost {
    use std::time::Duration;

    use anyhow::{anyhow, ensure, Result};
    use ash::vk;
    use gantry_host::context::{validation_errors, Context, Features, SubgroupOps};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DrawArgs, Extent3,
        Offset3, SubmitDesc, TextureCopy, TextureSubresource,
    };
    use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind, DescriptorRange};
    use gantry_host_api::device::Api;
    use gantry_host_api::pipeline::RenderTargetState;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, HostToken, MappedRange, MemoryClass, ResourceState,
        SubresourceRange, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
        TextureViewDimension,
    };
    use gantry_host_api::swapchain::{SurfaceTarget, SwapchainDesc};
    use gantry_host_api::trace::{fixture, Report, Trace, TracePlayer};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, FenceId, GpuError, GpuResult, HostGpu,
        RootSignatureId, TextureId,
    };

    const SIZE: u64 = 4096;
    /// The generous deadline for a wait that must succeed: long enough to
    /// never race, short enough that a lost signal fails instead of hanging.
    pub(crate) const DEADLINE_NS: u64 = 10_000_000_000;
    /// A copy long enough that the submission carrying it is still running
    /// when the next call returns.
    const LARGE: u64 = 64 << 20;

    const NOT_RECORDING: GpuError = GpuError::InvalidArgument("command list is not recording");
    const ALREADY_OPEN: GpuError = GpuError::InvalidArgument("command list is already open");
    const NOT_CLOSED: GpuError = GpuError::InvalidArgument("command list is not closed");

    /// What the physical device reports, read from Vulkan before the host
    /// exists.
    struct Physical {
        name: String,
        vendor_id: u32,
        device_id: u32,
        max_image_2d: u32,
        max_image_3d: u32,
        max_layers: u32,
        max_push_dwords: u32,
        max_sampler_anisotropy: f32,
        max_vertex_bindings: u32,
        max_dispatch: [u32; 3],
        /// The subgroup capability snapshot for RFC 0024's shared predicate.
        features: Features,
    }

    impl Physical {
        fn read(context: &Context) -> Self {
            let properties = unsafe { context.instance.get_physical_device_properties(context.pd) };
            let limits = properties.limits;
            Self {
                name: properties
                    .device_name_as_c_str()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                vendor_id: properties.vendor_id,
                device_id: properties.device_id,
                max_image_2d: limits.max_image_dimension2_d,
                max_image_3d: limits.max_image_dimension3_d,
                max_layers: limits.max_image_array_layers,
                max_push_dwords: limits.max_push_constants_size / 4,
                max_sampler_anisotropy: if context.features.sampler_anisotropy {
                    limits.max_sampler_anisotropy
                } else {
                    1.0
                },
                max_vertex_bindings: limits.max_vertex_input_bindings,
                max_dispatch: limits.max_compute_work_group_count,
                features: context.features,
            }
        }
    }

    pub fn run(context: Context) -> Result<()> {
        let physical = Physical::read(&context);
        let vk_host = VkHost::new(context)?;
        // (RFC 0014 H2) The mesh bring-up and the device-free checks read
        // `VkHost`'s host-specific methods, so they run before it is boxed.
        let mesh = format!(
            "{} | {} | {} | {} | {}",
            super::mesh::check(&vk_host)?,
            super::mesh::draws(&vk_host)?,
            super::mesh::stencil(&vk_host)?,
            super::hoststate::run(&vk_host)?,
            super::mesh::host_state(&vk_host)?
        );
        let host: Box<dyn HostGpu> = Box::new(vk_host);
        let line = format!("{} | {mesh}", check(&*host, &physical)?);
        // The host owns the device; dropping it destroys the device, so
        // anything the layer reports there is counted below.
        drop(host);
        let errors = validation_errors();
        if errors > 0 {
            return Err(anyhow!("{errors} Vulkan validation error(s)"));
        }
        println!("{line}");
        Ok(())
    }

    /// `result` must be exactly `expected`.
    fn refused<T>(what: &str, result: GpuResult<T>, expected: GpuError) -> Result<()> {
        match result {
            Err(error) if error == expected => Ok(()),
            Err(error) => Err(anyhow!("{what}: expected {expected:?}, got {error:?}")),
            Ok(_) => Err(anyhow!("{what}: expected {expected:?}, got success")),
        }
    }

    fn first_difference(got: &[u8], want: &[u8]) -> Option<usize> {
        got.iter().zip(want).position(|(a, b)| a != b)
    }

    /// Write `bytes` through one window, then read them back through another.
    fn round_trip(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
        let len = bytes.len() as u64;
        let mut window = host.map_buffer(buffer, 0, len)?;
        window.write(0, bytes)?;
        host.unmap_buffer(window);
        let mut back = vec![0u8; bytes.len()];
        let mut window = host.map_buffer(buffer, 0, len)?;
        window.read(0, &mut back)?;
        host.unmap_buffer(window);
        ensure!(
            back == bytes,
            "readback mismatch at byte {:?}",
            first_difference(&back, bytes)
        );
        Ok(())
    }

    fn check(host: &dyn HostGpu, physical: &Physical) -> Result<String> {
        // Reports: the physical device, through the trait.
        let adapter = host.adapter_info();
        ensure!(
            adapter.name == physical.name,
            "adapter name {:?}, device reports {:?}",
            adapter.name,
            physical.name
        );
        ensure!(
            (adapter.vendor_id, adapter.device_id) == (physical.vendor_id, physical.device_id),
            "adapter ids {:04x}:{:04x}, device reports {:04x}:{:04x}",
            adapter.vendor_id,
            adapter.device_id,
            physical.vendor_id,
            physical.device_id
        );
        ensure!(adapter.api == Api::Vulkan, "adapter API {:?}", adapter.api);
        let info = host.device_info();
        ensure!(
            info.api_version == (1, 3),
            "API version {:?}",
            info.api_version
        );
        let features = *host.features();
        ensure!(
            (
                features.max_texture_2d,
                features.max_texture_3d,
                features.max_array_layers,
                features.max_vertex_buffers,
            ) == (
                physical.max_image_2d,
                physical.max_image_3d,
                physical.max_layers,
                physical.max_vertex_bindings,
            ),
            "image or vertex limits differ from the device: {features:?}"
        );
        ensure!(
            features.max_root_constants_dwords == physical.max_push_dwords.min(64),
            "root constants {} dwords, device push block {} dwords",
            features.max_root_constants_dwords,
            physical.max_push_dwords
        );
        ensure!(features.coherent_memory, "mapped memory is not coherent");
        ensure!(features.timeline_fences, "timeline fences are not reported");
        ensure!(
            features.dynamic_rendering,
            "dynamic rendering is not reported"
        );
        // (#177) Heaps in buffer memory, addressed by GPU address.
        ensure!(
            features.descriptor_buffers,
            "descriptor heaps are not reported"
        );
        ensure!(
            !features.single_plane_swapchain,
            "a capability this host does not implement is reported: {features:?}"
        );
        // (#189) RFC 0010's global barriers are the one group implemented;
        // memory commands and value waits wait for their slices.
        ensure!(
            features.global_barriers && !features.memory_commands && !features.value_waits,
            "an RFC 0010 capability is reported wrongly: {features:?}"
        );
        ensure!(
            features.indirect_draws && features.selective_depth_stencil_clears,
            "indirect_draws or selective_depth_stencil_clears not reported: {features:?}"
        );
        if features.timestamps {
            ensure!(
                features.timestamp_frequency > 0,
                "timestamps enabled with zero frequency"
            );
        }
        // (RFC 0014 H3) `mesh_shaders` is the mesh section's: it equals the
        // device's floor there.
        ensure!(
            !features.sparse_resources,
            "an RFC 0009 growth capability is reported: {features:?}"
        );
        ensure!(
            features.max_buffer_bytes >= SIZE,
            "max buffer {} bytes",
            features.max_buffer_bytes
        );

        // Refused before anything is allocated.
        refused(
            "zero-size buffer",
            host.create_buffer(&BufferDesc::new(0, BufferUsage::STAGING)),
            GpuError::InvalidArgument("zero-size buffer"),
        )?;
        refused(
            "buffer without usage",
            host.create_buffer(&BufferDesc::new(SIZE, BufferUsage::NONE)),
            GpuError::InvalidArgument("buffer has no usage"),
        )?;
        refused(
            "buffer above the limit",
            host.create_buffer(&BufferDesc::new(
                features.max_buffer_bytes.saturating_add(1),
                BufferUsage::STAGING,
            )),
            GpuError::OutOfMemory,
        )?;

        // Upload: fill, read back through a second window and an offset
        // window.
        let upload_desc =
            BufferDesc::new(SIZE, BufferUsage::STAGING).in_memory(MemoryClass::Upload);
        let upload = host.create_buffer(&upload_desc)?;
        ensure!(
            host.buffer_desc(upload)? == upload_desc,
            "upload description changed"
        );
        let pattern: Vec<u8> = (0..SIZE).map(|i| (i % 251) as u8).collect();
        round_trip(host, upload, &pattern)?;
        let mut slice = [0u8; 64];
        let mut window = host.map_buffer(upload, 1000, 64)?;
        window.read(0, &mut slice)?;
        refused(
            "write past the window",
            window.write(63, &[0, 0]),
            GpuError::OutOfRange,
        )?;
        refused(
            "second window",
            host.map_buffer(upload, 0, SIZE),
            GpuError::InvalidArgument("buffer is already mapped"),
        )?;
        host.unmap_buffer(window);
        ensure!(
            slice[..] == pattern[1000..1064],
            "offset window mismatch at byte {:?}",
            first_difference(&slice, &pattern[1000..1064])
        );
        refused(
            "window past the end",
            host.map_buffer(upload, SIZE - 1, 2),
            GpuError::OutOfRange,
        )?;
        refused(
            "zero-size window",
            host.map_buffer(upload, 0, 0),
            GpuError::InvalidArgument("zero-size mapping"),
        )?;

        // Another host's range names that host's buffer, even with this id.
        let window = host.map_buffer(upload, 0, 8)?;
        let mut scratch = [0u8; 8];
        // SAFETY: `scratch` outlives the range and nothing touches it while
        // the range exists; the range is only handed to an unmap that must
        // ignore it.
        let foreign = unsafe {
            MappedRange::new(
                upload,
                0,
                8,
                scratch.as_mut_ptr() as usize,
                HostToken::new(1),
            )
        };
        host.unmap_buffer(foreign);
        refused(
            "window after a foreign unmap",
            host.map_buffer(upload, 0, 8),
            GpuError::InvalidArgument("buffer is already mapped"),
        )?;
        host.unmap_buffer(window);

        // Readback: the cached host path.
        let readback_desc =
            BufferDesc::new(SIZE, BufferUsage::STAGING).in_memory(MemoryClass::Readback);
        let readback = host.create_buffer(&readback_desc)?;
        let reversed: Vec<u8> = pattern.iter().rev().copied().collect();
        round_trip(host, readback, &reversed)?;

        // Device-local: addressable, never mappable.
        let device_desc = BufferDesc::new(SIZE, BufferUsage::VERTEX);
        let device = host.create_buffer(&device_desc)?;
        refused(
            "mapping device-local memory",
            host.map_buffer(device, 0, SIZE),
            GpuError::Unsupported("device-local memory is not mappable"),
        )?;
        let addresses = [
            host.buffer_address(upload)?,
            host.buffer_address(readback)?,
            host.buffer_address(device)?,
        ];
        ensure!(
            addresses
                .iter()
                .all(|&address| address != 0 && address % 4 == 0),
            "buffer addresses {addresses:x?} are not dword-aligned"
        );
        ensure!(
            addresses[0] != addresses[1]
                && addresses[1] != addresses[2]
                && addresses[0] != addresses[2],
            "buffer addresses {addresses:x?} collide"
        );

        // A destroyed id stays dead after its slot is reused.
        host.destroy_buffer(device);
        refused(
            "description of a destroyed id",
            host.buffer_desc(device),
            GpuError::InvalidHandle,
        )?;
        let reused = host.create_buffer(&device_desc)?;
        ensure!(
            reused.index() == device.index() && reused.generation() != device.generation(),
            "the freed slot was not reused with a new generation: {device:?} -> {reused:?}"
        );
        refused(
            "description of a stale id",
            host.buffer_desc(device),
            GpuError::InvalidHandle,
        )?;
        refused(
            "address of a stale id",
            host.buffer_address(device),
            GpuError::InvalidHandle,
        )?;
        refused(
            "window of a stale id",
            host.map_buffer(device, 0, 4),
            GpuError::InvalidHandle,
        )?;
        host.destroy_buffer(device);
        ensure!(
            host.buffer_desc(reused)? == device_desc,
            "a stale destroy touched the new buffer"
        );

        // Destroyed while mapped: usable until the unmap releases it.
        let mut live = host.map_buffer(readback, 0, 8)?;
        host.destroy_buffer(readback);
        ensure!(
            host.buffer_desc(readback)?.size == SIZE,
            "a mapped buffer was released by its destroy"
        );
        live.write(0, b"deferred")?;
        let mut word = [0u8; 8];
        live.read(0, &mut word)?;
        ensure!(&word == b"deferred", "deferred window read {word:?}");
        host.unmap_buffer(live);
        refused(
            "description after the deferred release",
            host.buffer_desc(readback),
            GpuError::InvalidHandle,
        )?;

        let commands = commands(host, &pattern)?;
        let textures = textures(host)?;
        let pipelines = pipelines(
            host,
            physical.max_push_dwords,
            physical.max_sampler_anisotropy,
        )?;
        let draws = draws(host, physical)?;
        let vertex_formats = vertex_formats(host)?;
        let blends = separate_alpha_blends(host)?;
        let masks = color_write_masks(host)?;
        let stencil = super::stencil::run(host)?;
        let subgroups = subgroup_ballot(host, physical)?;
        let heaps = heaps(host, physical.max_sampler_anisotropy)?;
        let structured = structured_buffer_views(host)?;
        let barriers = global_barriers(host)?;
        let execution = execution_sweep(host)?;
        let rebar = device_host_coherent(host)?;

        // (#165) A context opened without a window has no presentation
        // extensions; `present --vkhost` proves the swapchain.
        refused(
            "swapchain on a headless context",
            host.create_swapchain(&SwapchainDesc::new(
                SurfaceTarget::win32(1, 1),
                320,
                200,
                Format::B8G8R8A8Unorm,
            )),
            GpuError::Unsupported("swapchain"),
        )?;
        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        refused(
            "draw outside a pass",
            host.draw(list, DrawArgs::new(3)),
            GpuError::InvalidArgument("draw needs an active render pass"),
        )?;
        host.end_command_list(list)?;
        host.destroy_command_list(list);
        host.wait_idle()?;

        host.destroy_buffer(reused);
        host.destroy_buffer(upload);

        Ok(format!(
            "device: {} [{:04x}:{:04x}] | VkHost | Vulkan {}.{} driver {}.{} | budget {} MiB | max buffer {} MiB | 2D {} | root {} dwords | upload + readback {SIZE} B round trip | stale {device:?} -> {reused:?} rejected | deferred unmap | {commands} | {textures} | {pipelines} | {draws} | {vertex_formats} | {blends} | {masks} | {stencil} | {subgroups} | {heaps} | {structured} | {barriers} | {execution} | {rebar} | headless swapchain unsupported",
            adapter.name,
            adapter.vendor_id,
            adapter.device_id,
            info.api_version.0,
            info.api_version.1,
            info.driver_version.0,
            info.driver_version.1,
            info.memory_budget >> 20,
            features.max_buffer_bytes >> 20,
            features.max_texture_2d,
            features.max_root_constants_dwords,
        ))
    }

    /// Write `bytes` at offset 0 through one mapped window.
    pub(crate) fn fill(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) -> Result<()> {
        let mut window = host.map_buffer(buffer, 0, bytes.len() as u64)?;
        window.write(0, bytes)?;
        host.unmap_buffer(window);
        Ok(())
    }

    /// Read the first `len` bytes through one mapped window.
    pub(crate) fn read(host: &dyn HostGpu, buffer: BufferId, len: u64) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; len as usize];
        let mut window = host.map_buffer(buffer, 0, len)?;
        window.read(0, &mut bytes)?;
        host.unmap_buffer(window);
        Ok(bytes)
    }

    fn whole(src: BufferId, dst: BufferId) -> BufferCopy {
        BufferCopy::new(BufferRange::new(src, 0, SIZE), dst, 0)
    }

    /// #155: command lists, buffer barriers and copies, fences and
    /// submission, through the trait object only. Returns the output line's
    /// fragment.
    fn commands(host: &dyn HostGpu, pattern: &[u8]) -> Result<String> {
        use ResourceState::{Common, CopyDest, CopySource, ShaderResource, Undefined};

        let staging = BufferDesc::new(SIZE, BufferUsage::STAGING);
        let upload = host.create_buffer(&staging.in_memory(MemoryClass::Upload))?;
        let device = host.create_buffer(&staging)?;
        let readback = host.create_buffer(&staging.in_memory(MemoryClass::Readback))?;
        let vertex = host.create_buffer(&BufferDesc::new(SIZE, BufferUsage::VERTEX))?;
        fill(host, upload, pattern)?;
        // A copy that never ran cannot pass the compare.
        fill(host, readback, &[0xee; SIZE as usize])?;

        let fence = host.create_fence(0)?;
        ensure!(host.fence_value(fence)? == 0, "a new fence is not at 0");
        let list = host.create_command_list(CommandListKind::Copy)?;

        // A closed list records, ends and runs nothing.
        refused(
            "copy on a closed list",
            host.copy_buffer(list, &whole(upload, device)),
            NOT_RECORDING,
        )?;
        refused(
            "end without begin",
            host.end_command_list(list),
            NOT_RECORDING,
        )?;
        host.begin_command_list(list)?;
        refused("second begin", host.begin_command_list(list), ALREADY_OPEN)?;

        // Upload -> device -> readback, with the states a D3D12 caller names.
        host.barriers(
            list,
            &[
                Barrier::buffer(upload, Common, CopySource),
                Barrier::buffer(device, Common, CopyDest),
            ],
        )?;
        host.copy_buffer(list, &whole(upload, device))?;
        host.barriers(
            list,
            &[
                Barrier::buffer(device, CopyDest, CopySource),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        host.copy_buffer(list, &whole(device, readback))?;
        host.barriers(list, &[])?;

        // Refused while recording, before anything reaches the command buffer.
        refused(
            "overlapping copy",
            host.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(upload, 0, 64), upload, 32),
            ),
            GpuError::InvalidArgument("overlapping buffer copy"),
        )?;
        refused(
            "copy past the end",
            host.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(upload, SIZE - 4, 8), readback, 0),
            ),
            GpuError::OutOfRange,
        )?;
        refused(
            "copy from a vertex buffer",
            host.copy_buffer(list, &whole(vertex, readback)),
            GpuError::InvalidArgument("source buffer is not a copy source"),
        )?;
        refused(
            "barrier on a texture id that names nothing",
            host.barriers(
                list,
                &[Barrier::texture(
                    TextureId::new(0, 0),
                    SubresourceRange::single(TextureAspect::Color),
                    Common,
                    ShaderResource,
                )],
            ),
            GpuError::InvalidHandle,
        )?;
        refused(
            "barrier to undefined",
            host.barriers(list, &[Barrier::buffer(device, CopySource, Undefined)]),
            GpuError::InvalidArgument("barrier to the undefined state"),
        )?;
        let lists = [list];
        refused(
            "submitting an open list",
            host.submit(&SubmitDesc::new(&lists).signalling(fence, 1)),
            NOT_CLOSED,
        )?;
        host.end_command_list(list)?;

        // Refused submissions leave the list ready for the one that runs.
        refused(
            "wait for a value nothing signals",
            host.submit(
                &SubmitDesc::new(&lists)
                    .waiting_on(fence, 1)
                    .signalling(fence, 2),
            ),
            GpuError::InvalidArgument("submission waits on a value that was never signalled"),
        )?;
        refused(
            "signal that does not advance",
            host.submit(&SubmitDesc::new(&lists).signalling(fence, 0)),
            GpuError::InvalidArgument("fence signal does not advance the fence"),
        )?;
        refused(
            "the same list twice",
            host.submit(&SubmitDesc::new(&[list, list]).signalling(fence, 1)),
            GpuError::InvalidArgument("duplicate command list in submission"),
        )?;
        host.submit(&SubmitDesc::new(&lists).signalling(fence, 1))?;
        host.wait_fence(fence, 1, None)?;
        ensure!(host.fence_value(fence)? == 1, "the signal did not land");
        // An already reached value returns at once, even with no budget.
        host.wait_fence(fence, 1, Some(0))?;
        let got = read(host, readback, SIZE)?;
        ensure!(
            got == pattern,
            "copy readback mismatch at byte {:?}",
            first_difference(&got, pattern)
        );
        refused(
            "resubmitting a consumed list",
            host.submit(&SubmitDesc::new(&lists).signalling(fence, 2)),
            NOT_CLOSED,
        )?;

        // The same list again, ordered after the first by the fence: the
        // device buffer's first 64 bytes land at the readback buffer's end.
        host.begin_command_list(list)?;
        // Every list ends with its writes visible, so the readback buffer is
        // back in the common state.
        host.barriers(list, &[Barrier::buffer(readback, Common, CopyDest)])?;
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(device, 0, 64), readback, SIZE - 64),
        )?;
        host.end_command_list(list)?;
        host.submit(
            &SubmitDesc::new(&lists)
                .waiting_on(fence, 1)
                .signalling(fence, 2),
        )?;
        refused(
            "wait that runs out of time",
            host.wait_fence(fence, 3, Some(1_000_000)),
            GpuError::Timeout,
        )?;
        host.wait_fence(fence, 2, Some(DEADLINE_NS))?;
        let mut want = pattern.to_vec();
        want[SIZE as usize - 64..].copy_from_slice(&pattern[..64]);
        let got = read(host, readback, SIZE)?;
        ensure!(
            got == want,
            "second readback mismatch at byte {:?}",
            first_difference(&got, &want)
        );

        // A fence starts at its initial value.
        let initial = host.create_fence(5)?;
        ensure!(host.fence_value(initial)? == 5, "initial value lost");
        host.wait_fence(initial, 5, Some(0))?;

        // A wait on another thread blocks until a submission signals it.
        let crossed = host.create_fence(0)?;
        std::thread::scope(|scope| -> Result<()> {
            let waiter = scope.spawn(|| host.wait_fence(crossed, 1, Some(DEADLINE_NS)));
            std::thread::sleep(Duration::from_millis(20));
            host.begin_command_list(list)?;
            host.end_command_list(list)?;
            host.submit(&SubmitDesc::new(&lists).signalling(crossed, 1))?;
            waiter
                .join()
                .map_err(|_| anyhow!("the waiting thread panicked"))??;
            Ok(())
        })?;
        ensure!(host.fence_value(crossed)? == 1, "cross-thread signal lost");

        // A list begun again right after its submit, with no wait: `begin`
        // must not block, and the first submission (a large copy, so it is
        // still running) keeps its own command buffer.
        let large = BufferDesc::new(LARGE, BufferUsage::STAGING);
        let large_src = host.create_buffer(&large)?;
        let large_dst = host.create_buffer(&large)?;
        let sink = host.create_buffer(&staging.in_memory(MemoryClass::Readback))?;
        fill(host, sink, &[0xee; SIZE as usize])?;
        let rebegun = host.create_fence(0)?;
        let half = SIZE / 2;
        host.begin_command_list(list)?;
        host.barriers(
            list,
            &[
                Barrier::buffer(large_src, Common, CopySource),
                Barrier::buffer(large_dst, Common, CopyDest),
                Barrier::buffer(sink, Common, CopyDest),
            ],
        )?;
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(large_src, 0, LARGE), large_dst, 0),
        )?;
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(upload, 0, half), sink, 0),
        )?;
        host.end_command_list(list)?;
        host.submit(&SubmitDesc::new(&lists).signalling(rebegun, 1))?;
        host.begin_command_list(list)?;
        let in_flight = host.fence_value(rebegun)? < 1;
        host.barriers(list, &[Barrier::buffer(sink, Common, CopyDest)])?;
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(upload, half, half), sink, half),
        )?;
        host.end_command_list(list)?;
        host.submit(&SubmitDesc::new(&lists).signalling(rebegun, 2))?;
        host.wait_fence(rebegun, 2, Some(DEADLINE_NS))?;
        let got = read(host, sink, SIZE)?;
        ensure!(
            got == pattern,
            "re-begun readback mismatch at byte {:?}",
            first_difference(&got, pattern)
        );
        let rebegin = if in_flight {
            "while the first ran"
        } else {
            "after the first finished"
        };

        // Destroyed ids are rejected, and so is a list whose recorded buffer
        // was destroyed: Vulkan invalidated its command buffer.
        let gone = host.create_command_list(CommandListKind::Copy)?;
        host.destroy_command_list(gone);
        refused(
            "begin of a destroyed list",
            host.begin_command_list(gone),
            GpuError::InvalidHandle,
        )?;
        refused(
            "submission of a destroyed list",
            host.submit(&SubmitDesc::new(&[gone])),
            GpuError::InvalidHandle,
        )?;
        host.destroy_fence(initial);
        refused(
            "value of a destroyed fence",
            host.fence_value(initial),
            GpuError::InvalidHandle,
        )?;
        refused(
            "wait on a destroyed fence",
            host.wait_fence(initial, 5, Some(0)),
            GpuError::InvalidHandle,
        )?;
        host.begin_command_list(list)?;
        host.end_command_list(list)?;
        refused(
            "signal of a destroyed fence",
            host.submit(&SubmitDesc::new(&lists).signalling(initial, 6)),
            GpuError::InvalidHandle,
        )?;
        host.reset_command_list(list)?;
        let doomed = host.create_buffer(&staging)?;
        host.begin_command_list(list)?;
        host.copy_buffer(list, &whole(upload, doomed))?;
        host.destroy_buffer(doomed);
        refused(
            "end with a destroyed buffer",
            host.end_command_list(list),
            GpuError::InvalidHandle,
        )?;
        host.reset_command_list(list)?;
        host.begin_command_list(list)?;
        host.end_command_list(list)?;

        // The canonical map/fill/copy/submit/wait/compare trace, recorded on
        // MockHost, replays on this host by logical id.
        let trace = Trace::from_jsonl(fixture::BUFFER_COPY_JSONL)
            .map_err(|error| anyhow!("buffer_copy trace: {error:?}"))?;
        let player =
            TracePlayer::new(&trace).map_err(|error| anyhow!("buffer_copy trace: {error:?}"))?;
        let ops = match player.play(host) {
            Report::Pass { ops } => ops,
            other => return Err(anyhow!("buffer_copy trace on VkHost: {other:?}")),
        };

        host.destroy_command_list(list);
        host.destroy_fence(rebegun);
        host.destroy_fence(crossed);
        host.destroy_fence(fence);
        for buffer in [sink, large_dst, large_src, vertex, readback, device, upload] {
            host.destroy_buffer(buffer);
        }
        Ok(format!(
            "copy upload -> device -> readback {SIZE} B exact | fence 0 -> 1 -> 2, initial 5, cross-thread wait | wait for 3 timed out | list re-begun with no wait {rebegin}, {SIZE} B exact | stale list/fence/recorded buffer rejected | buffer_copy trace {ops} ops pass"
        ))
    }

    /// Copy `count` rows of `row` bytes from `src` (rows `src_pitch` apart
    /// from `src_offset`) into `dst` (rows `dst_pitch` apart from
    /// `dst_offset`): the CPU model of a buffer/texture layout.
    #[allow(clippy::too_many_arguments)]
    fn copy_rows(
        dst: &mut [u8],
        dst_offset: usize,
        dst_pitch: usize,
        src: &[u8],
        src_offset: usize,
        src_pitch: usize,
        row: usize,
        count: usize,
    ) {
        for y in 0..count {
            let (to, from) = (dst_offset + y * dst_pitch, src_offset + y * src_pitch);
            dst[to..to + row].copy_from_slice(&src[from..from + row]);
        }
    }

    /// One mip and layer of `texture`'s colour or depth aspect, at `(x, y)`.
    pub(crate) fn at(
        texture: TextureId,
        aspect: TextureAspect,
        mip: u32,
        layer: u32,
        x: u32,
        y: u32,
    ) -> TextureSubresource {
        TextureSubresource {
            texture,
            subresource: SubresourceRange {
                aspect,
                base_mip: mip,
                mip_count: 1,
                base_layer: layer,
                layer_count: 1,
            },
            offset: Offset3::new(x, y, 0),
        }
    }

    /// The rows of `extent` at `buffer_offset`, `row_pitch` apart.
    pub(crate) fn rows(
        buffer: BufferId,
        buffer_offset: u64,
        row_pitch: u32,
        texture: TextureSubresource,
        extent: Extent3,
    ) -> BufferTextureCopy {
        BufferTextureCopy {
            buffer,
            buffer_offset,
            row_pitch,
            slice_pitch: 0,
            texture,
            extent,
        }
    }

    /// #157: textures, views, texture barriers and texture copies, through the
    /// trait object only. Returns the output line's fragment.
    fn textures(host: &dyn HostGpu) -> Result<String> {
        use ResourceState::{
            Common, CopyDest, CopySource, DepthStencilRead, DepthStencilWrite, RenderTarget,
            ShaderResource, Undefined, VertexBuffer,
        };
        use TextureAspect::{Color, Depth};
        let depth_usage = TextureUsage {
            depth_stencil: true,
            copy_source: true,
            copy_dest: true,
            ..TextureUsage::NONE
        };
        let square = |side| Extent3::texture_2d(side, side);

        refused(
            "zero-extent texture",
            host.create_texture(&TextureDesc::texture_2d(
                0,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage::SAMPLED,
            )),
            GpuError::InvalidArgument("zero texture extent"),
        )?;
        refused(
            "mips past the extent",
            host.create_texture(
                &TextureDesc::texture_2d(4, 4, Format::R8Unorm, TextureUsage::SAMPLED).with_mips(4),
            ),
            GpuError::InvalidArgument("mip count exceeds the texture dimensions"),
        )?;

        // A: 16x16 RGBA8, five mips, two layers. B: its sRGB twin. D: a depth
        // plane. C starts in CopyDest and E starts Undefined.
        let color_desc =
            TextureDesc::texture_2d(16, 16, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_mips(5)
                .with_layers(2);
        let a = host.create_texture(&color_desc)?;
        ensure!(
            host.texture_desc(a)? == color_desc,
            "texture description changed"
        );
        let b = host.create_texture(&TextureDesc {
            format: Format::R8G8B8A8UnormSrgb,
            ..color_desc
        })?;
        let d = host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::D32Float,
            depth_usage,
        ))?;
        let c = host.create_texture(
            &TextureDesc::texture_2d(8, 8, Format::R32Uint, TextureUsage::SAMPLED)
                .starting_in(CopyDest),
        )?;
        let e = host.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .starting_in(Undefined),
        )?;
        // Released only once its initial transition has run.
        let quick = host.create_texture(&color_desc)?;
        host.destroy_texture(quick);

        // Views: the sRGB partner over mips 1-3 of both layers, a cube and a
        // cube array, a volume; and the shapes Vulkan cannot take.
        let mips_view = host.create_texture_view(
            &TextureViewDesc::array(a, Format::R8G8B8A8UnormSrgb, 2).with_mips(1, 3),
        )?;
        let depth_view =
            host.create_texture_view(&TextureViewDesc::level_zero(d, Format::D32Float))?;
        let f = host.create_texture(
            &TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
                .with_layers(12),
        )?;
        let cube = TextureViewDesc {
            dimension: TextureViewDimension::Cube,
            base_layer: 6,
            layer_count: 6,
            ..TextureViewDesc::level_zero(f, Format::R8G8B8A8Unorm)
        };
        let cube_view = host.create_texture_view(&cube)?;
        let cube_array = TextureViewDesc {
            dimension: TextureViewDimension::CubeArray,
            base_layer: 0,
            layer_count: 12,
            ..cube
        };
        let cube_arrays = match host.create_texture_view(&cube_array) {
            Ok(_) => "cube array",
            Err(GpuError::Unsupported("cube array views")) => "no cube arrays",
            Err(error) => return Err(anyhow!("cube array view: {error:?}")),
        };
        let volume = host.create_texture(&TextureDesc::texture_3d(
            4,
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        host.create_texture_view(&TextureViewDesc {
            dimension: TextureViewDimension::D3,
            ..TextureViewDesc::level_zero(volume, Format::R8G8B8A8Unorm)
        })?;
        refused(
            "2D view of a volume",
            host.create_texture_view(&TextureViewDesc::level_zero(volume, Format::R8G8B8A8Unorm)),
            GpuError::Unsupported("2D view of a 3D texture"),
        )?;
        refused(
            "cube view of two layers",
            host.create_texture_view(&TextureViewDesc {
                layer_count: 2,
                ..cube
            }),
            GpuError::InvalidArgument("view dimension does not match the texture"),
        )?;
        refused(
            "BGRA view of RGBA",
            host.create_texture_view(&TextureViewDesc::level_zero(a, Format::B8G8R8A8Unorm)),
            GpuError::InvalidArgument("view format is incompatible with the texture"),
        )?;
        let copy_only = host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8Unorm,
            TextureUsage {
                copy_source: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))?;
        refused(
            "view of a copy-only texture",
            host.create_texture_view(&TextureViewDesc::level_zero(copy_only, Format::R8Unorm)),
            GpuError::Unsupported("view of a copy-only texture"),
        )?;
        host.destroy_texture(copy_only);

        // The upload: a pattern, with D's region as depths in [0, 1].
        const UP: u64 = 4096;
        let mut bytes: Vec<u8> = (0..UP).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        for i in 0..16 {
            let depth = (i as f32 / 16.0).to_le_bytes();
            bytes[1856 + 4 * i..1860 + 4 * i].copy_from_slice(&depth);
        }
        let staging = BufferDesc::new(UP, BufferUsage::STAGING);
        let upload = host.create_buffer(&staging.in_memory(MemoryClass::Upload))?;
        let readback = host.create_buffer(&staging.in_memory(MemoryClass::Readback))?;
        fill(host, upload, &bytes)?;
        fill(host, readback, &[0xee; UP as usize])?;

        // Every mip and layer of a 5-mip, 2-layer texture.
        let whole = |texture, before, after| {
            Barrier::texture(texture, SubresourceRange::whole(Color, 5, 2), before, after)
        };
        let single = SubresourceRange::single;
        let mip1 = SubresourceRange {
            base_mip: 1,
            base_layer: 1,
            ..single(Color)
        };
        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        host.barriers(
            list,
            &[
                Barrier::buffer(upload, Common, CopySource),
                Barrier::buffer(readback, Common, CopyDest),
                whole(a, Common, CopyDest),
                whole(b, Common, CopyDest),
                Barrier::texture(d, single(Depth), Common, CopyDest),
                Barrier::texture(e, single(Color), Undefined, CopyDest),
            ],
        )?;

        // Refused while recording, before anything reaches the command buffer.
        let texture_copy = |src, dst, side| TextureCopy {
            src,
            dst,
            extent: square(side),
        };
        let two_layers = TextureSubresource {
            subresource: SubresourceRange {
                layer_count: 2,
                ..single(Color)
            },
            ..at(a, Color, 0, 0, 0, 0)
        };
        let refusals = [
            (
                "overlapping texture copy",
                host.copy_texture(
                    list,
                    &texture_copy(at(a, Color, 0, 1, 0, 0), at(a, Color, 0, 1, 1, 0), 4),
                ),
                GpuError::InvalidArgument("overlapping texture copy"),
            ),
            (
                "copy within one subresource",
                host.copy_texture(
                    list,
                    &texture_copy(at(a, Color, 0, 1, 0, 0), at(a, Color, 0, 1, 8, 0), 4),
                ),
                GpuError::Unsupported("copy within one subresource"),
            ),
            (
                "buffer copy over two layers",
                host.copy_buffer_to_texture(list, &rows(upload, 0, 64, two_layers, square(16))),
                GpuError::InvalidArgument("buffer copy addresses one subresource"),
            ),
            (
                "row pitch below the row",
                host.copy_buffer_to_texture(
                    list,
                    &rows(upload, 0, 60, at(a, Color, 0, 0, 0, 0), square(16)),
                ),
                GpuError::InvalidArgument("row pitch is too small"),
            ),
            (
                "box past the texture",
                host.copy_texture_to_buffer(
                    list,
                    &rows(readback, 0, 256, at(a, Color, 0, 0, 0, 0), square(64)),
                ),
                GpuError::OutOfRange,
            ),
            (
                "state the usage has no layout for",
                host.barriers(
                    list,
                    &[Barrier::texture(a, single(Color), Common, RenderTarget)],
                ),
                GpuError::InvalidArgument("texture usage does not allow the state"),
            ),
            (
                "barrier past the mips",
                host.barriers(
                    list,
                    &[Barrier::texture(
                        a,
                        SubresourceRange {
                            base_mip: 5,
                            ..mip1
                        },
                        Common,
                        CopyDest,
                    )],
                ),
                GpuError::OutOfRange,
            ),
            (
                "buffer state on a texture",
                host.barriers(
                    list,
                    &[Barrier::texture(a, single(Color), Common, VertexBuffer)],
                ),
                GpuError::InvalidArgument("texture barrier names a buffer state"),
            ),
            (
                "colour aspect of a depth texture",
                host.barriers(
                    list,
                    &[Barrier::texture(d, single(Color), CopyDest, CopySource)],
                ),
                GpuError::InvalidArgument("aspect does not match the format"),
            ),
            (
                "colour clear of a sampled texture",
                host.clear_render_target(list, mips_view, [0.0; 4]),
                GpuError::InvalidArgument("colour attachment is not a render target"),
            ),
            (
                "depth clear past 1",
                host.clear_depth_stencil(list, depth_view, 2.0, 0),
                GpuError::InvalidArgument("depth clear outside 0..=1"),
            ),
        ];
        let refusal_count = refusals.len();
        for (what, result, expected) in refusals {
            refused(what, result, expected)?;
        }

        // Upload into A (three subresources, a padded pitch), D, C and E.
        let copies_in = [
            rows(upload, 256, 80, at(a, Color, 0, 1, 0, 0), square(16)),
            rows(upload, 1536, 16, at(a, Color, 2, 0, 0, 0), square(4)),
            rows(upload, 1600, 32, at(a, Color, 1, 1, 0, 0), square(8)),
            rows(upload, 1856, 16, at(d, Depth, 0, 0, 0, 0), square(4)),
            rows(upload, 1920, 32, at(c, Color, 0, 0, 0, 0), square(8)),
            rows(upload, 2176, 16, at(e, Color, 0, 0, 0, 0), square(4)),
        ];
        for copy in &copies_in {
            host.copy_buffer_to_texture(list, copy)?;
        }
        // The whole of A becomes a source, then one window of it a shader
        // resource: the windows overlap, so the batch records in two.
        host.barriers(
            list,
            &[
                whole(a, CopyDest, CopySource),
                Barrier::texture(a, mip1, CopySource, ShaderResource),
                Barrier::texture(d, single(Depth), CopyDest, DepthStencilWrite),
                Barrier::texture(c, single(Color), CopyDest, CopySource),
                Barrier::texture(e, single(Color), CopyDest, CopySource),
            ],
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 0, 64, at(a, Color, 0, 1, 0, 0), square(16)),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1024, 32, at(a, Color, 2, 0, 0, 0), square(4)),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1600, 32, at(c, Color, 0, 0, 0, 0), square(8)),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1856, 16, at(e, Color, 0, 0, 0, 0), square(4)),
        )?;
        host.barriers(
            list,
            &[
                Barrier::texture(a, mip1, ShaderResource, CopySource),
                Barrier::texture(d, single(Depth), DepthStencilWrite, DepthStencilRead),
            ],
        )?;
        // A -> B: an 8x8 box into the sRGB twin, then two mips at once.
        host.copy_texture(
            list,
            &texture_copy(at(a, Color, 0, 1, 2, 3), at(b, Color, 0, 0, 5, 1), 8),
        )?;
        let two_mips = |texture, base_mip| TextureSubresource {
            subresource: SubresourceRange {
                base_mip,
                mip_count: 2,
                ..mip1
            },
            ..at(texture, Color, 0, 1, 0, 0)
        };
        host.copy_texture(list, &texture_copy(two_mips(a, 0), two_mips(b, 1), 4))?;
        host.barriers(
            list,
            &[
                whole(b, CopyDest, CopySource),
                Barrier::texture(d, single(Depth), DepthStencilRead, CopySource),
            ],
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1152, 32, at(b, Color, 0, 0, 5, 1), square(8)),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1408, 16, at(b, Color, 1, 1, 0, 0), square(4)),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1472, 16, at(b, Color, 2, 1, 0, 0), square(4)),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(readback, 1536, 16, at(d, Depth, 0, 0, 0, 0), square(4)),
        )?;

        // A destroyed texture takes its views with it, and its id stays dead
        // after the slot is reused.
        host.destroy_texture(f);
        refused(
            "description of a destroyed texture",
            host.texture_desc(f),
            GpuError::InvalidHandle,
        )?;
        refused(
            "clear through a view of a destroyed texture",
            host.clear_render_target(list, cube_view, [0.0; 4]),
            GpuError::InvalidHandle,
        )?;
        refused(
            "view of a destroyed texture",
            host.create_texture_view(&cube),
            GpuError::InvalidHandle,
        )?;
        refused(
            "barrier on a destroyed texture",
            host.barriers(list, &[whole(f, Common, CopyDest)]),
            GpuError::InvalidHandle,
        )?;
        refused(
            "copy from a destroyed texture",
            host.copy_texture(
                list,
                &texture_copy(at(f, Color, 0, 0, 0, 0), at(b, Color, 0, 0, 0, 0), 4),
            ),
            GpuError::InvalidHandle,
        )?;
        host.destroy_texture_view(cube_view);
        let g = host.create_texture(&TextureDesc::texture_2d(
            8,
            8,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        ensure!(
            g.index() == f.index() && g.generation() != f.generation(),
            "the freed texture slot was not reused with a new generation: {f:?} -> {g:?}"
        );
        refused(
            "description of a stale texture",
            host.texture_desc(f),
            GpuError::InvalidHandle,
        )?;

        let fence = host.create_fence(0)?;
        host.end_command_list(list)?;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        // The CPU model of every copy: each region from the upload, every
        // byte between them still 0xee.
        let mut want = vec![0xeeu8; UP as usize];
        copy_rows(&mut want, 0, 64, &bytes, 256, 80, 64, 16);
        copy_rows(&mut want, 1024, 32, &bytes, 1536, 16, 16, 4);
        copy_rows(&mut want, 1152, 32, &bytes, 256 + 3 * 80 + 2 * 4, 80, 32, 8);
        copy_rows(&mut want, 1408, 16, &bytes, 256, 80, 16, 4);
        copy_rows(&mut want, 1472, 16, &bytes, 1600, 32, 16, 4);
        copy_rows(&mut want, 1536, 16, &bytes, 1856, 16, 16, 4);
        copy_rows(&mut want, 1600, 32, &bytes, 1920, 32, 32, 8);
        copy_rows(&mut want, 1856, 16, &bytes, 2176, 16, 16, 4);
        let got = read(host, readback, UP)?;
        ensure!(
            got == want,
            "texture readback mismatch at byte {:?}",
            first_difference(&got, &want)
        );

        // A list that recorded a texture is invalid once it is destroyed.
        let doomed = host.create_command_list(CommandListKind::Copy)?;
        host.begin_command_list(doomed)?;
        host.barriers(
            doomed,
            &[Barrier::texture(g, single(Color), Common, CopyDest)],
        )?;
        host.destroy_texture(g);
        refused(
            "end with a destroyed texture",
            host.end_command_list(doomed),
            GpuError::InvalidHandle,
        )?;
        host.reset_command_list(doomed)?;

        host.destroy_command_list(doomed);
        host.destroy_command_list(list);
        host.destroy_fence(fence);
        host.destroy_texture_view(depth_view);
        host.destroy_texture_view(mips_view);
        for texture in [volume, e, c, d, b, a] {
            host.destroy_texture(texture);
        }
        refused(
            "view of the texture after its destroy",
            host.create_texture_view(&TextureViewDesc::level_zero(a, Format::R8G8B8A8Unorm)),
            GpuError::InvalidHandle,
        )?;
        host.destroy_buffer(readback);
        host.destroy_buffer(upload);
        Ok(format!(
            "textures 16x16x2 RGBA8 5 mips, sRGB array view over mips 1-3, cube, {cube_arrays}, volume views | upload -> texture -> readback 3 subresources exact (row pitch 80 -> 64/32) | texture -> texture 8x8 into sRGB + 2 mips exact | D32 depth plane exact | initial CopyDest/Undefined exact | barrier chain Common -> CopyDest -> CopySource -> ShaderResource -> CopySource, split batch | {UP} B compared | stale texture/view/recorded texture rejected | {refusal_count} recording refusals"
        ))
    }

    /// Hand-written SPIR-V 1.5 modules for the pipeline checks: each declares
    /// one push block of the given members and does no work beyond reading
    /// its first member (and writing its stage's output), so the validation
    /// layer checks the block against the pipeline layout.
    pub(crate) mod spirv {
        const SHADER: u32 = 1;
        const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;

        /// A push-block member: `(byte offset, u32 components)`.
        pub type Member = (u32, u32);

        #[derive(Clone, Copy, PartialEq, Eq)]
        pub enum Stage {
            Vertex,
            Fragment,
            Compute,
        }

        struct Writer {
            words: Vec<u32>,
            next: u32,
        }

        impl Writer {
            fn id(&mut self) -> u32 {
                self.next += 1;
                self.next - 1
            }

            fn op(&mut self, opcode: u32, operands: &[u32]) {
                self.words
                    .push(((operands.len() as u32 + 1) << 16) | opcode);
                self.words.extend_from_slice(operands);
            }
        }

        /// A module for `stage` whose entry point is `main`, with the push
        /// block `members` and, with `texture_set`, RFC 0005's set 0: a
        /// runtime array of sampled images at binding 0 and of samplers at
        /// binding 1. (#168) `main` then loads element 0 of each, so the set
        /// is statically used and the validation layer checks at each draw
        /// that it is bound; the element is the unwritten sentinel, so a
        /// draw through this module must produce no fragment.
        pub fn module(stage: Stage, members: &[Member], texture_set: bool) -> Vec<u32> {
            let mut w = Writer {
                words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
                next: 1,
            };
            w.op(17, &[SHADER]);
            if texture_set {
                w.op(17, &[RUNTIME_DESCRIPTOR_ARRAY]);
            }
            w.op(14, &[0, 1]);
            let (main, push, output, input) = (w.id(), w.id(), w.id(), w.id());
            let (images, samplers) = (w.id(), w.id());
            let graphics = stage != Stage::Compute;
            let model = match stage {
                Stage::Vertex => 0,
                Stage::Fragment => 4,
                Stage::Compute => 5,
            };
            let mut entry = vec![model, main, u32::from_le_bytes(*b"main"), 0, push];
            if graphics {
                entry.push(output);
            }
            if stage == Stage::Vertex {
                entry.push(input);
            }
            if texture_set {
                entry.extend([images, samplers]);
            }
            w.op(15, &entry);
            match stage {
                Stage::Compute => w.op(16, &[main, 17, 1, 1, 1]),
                Stage::Fragment => w.op(16, &[main, 7]),
                Stage::Vertex => {}
            }
            let block = w.id();
            w.op(71, &[block, 2]);
            for (index, &(offset, _)) in members.iter().enumerate() {
                w.op(72, &[block, index as u32, 35, offset]);
            }
            match stage {
                Stage::Vertex => {
                    w.op(71, &[output, 11, 0]);
                    w.op(71, &[input, 30, 0]);
                }
                Stage::Fragment => w.op(71, &[output, 30, 0]),
                Stage::Compute => {}
            }
            if texture_set {
                w.op(71, &[images, 34, 0]);
                w.op(71, &[images, 33, 0]);
                w.op(71, &[samplers, 34, 0]);
                w.op(71, &[samplers, 33, 1]);
            }
            let (void, function, uint) = (w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            let (uvec2, uvec4) = (w.id(), w.id());
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            let mut fields = vec![block];
            fields.extend(members.iter().map(|&(_, count)| match count {
                1 => uint,
                2 => uvec2,
                _ => uvec4,
            }));
            w.op(30, &fields);
            let (push_pointer, member_pointer, zero) = (w.id(), w.id(), w.id());
            w.op(32, &[push_pointer, 9, block]);
            w.op(32, &[member_pointer, 9, uint]);
            w.op(59, &[push_pointer, push, 9]);
            w.op(43, &[uint, zero, 0]);
            let float = w.id();
            let color = w.id();
            if graphics || texture_set {
                w.op(22, &[float, 32]);
            }
            if graphics {
                let (vec4, output_pointer, f0, f1) = (w.id(), w.id(), w.id(), w.id());
                w.op(23, &[vec4, float, 4]);
                w.op(32, &[output_pointer, 3, vec4]);
                w.op(59, &[output_pointer, output, 3]);
                w.op(43, &[float, f0, 0]);
                w.op(43, &[float, f1, 1.0f32.to_bits()]);
                w.op(44, &[vec4, color, f0, f0, f0, f1]);
            }
            if stage == Stage::Vertex {
                // The position attribute the pipeline's location 0 feeds.
                let (vec3, input_pointer) = (w.id(), w.id());
                w.op(23, &[vec3, float, 3]);
                w.op(32, &[input_pointer, 1, vec3]);
                w.op(59, &[input_pointer, input, 1]);
            }
            // `(element type, element pointer, array)` of each binding.
            let mut elements = Vec::new();
            if texture_set {
                let (image, image_array, image_pointer) = (w.id(), w.id(), w.id());
                w.op(25, &[image, float, 1, 0, 0, 0, 1, 0]);
                w.op(29, &[image_array, image]);
                w.op(32, &[image_pointer, 0, image_array]);
                w.op(59, &[image_pointer, images, 0]);
                let (sampler, sampler_array, sampler_pointer) = (w.id(), w.id(), w.id());
                w.op(26, &[sampler]);
                w.op(29, &[sampler_array, sampler]);
                w.op(32, &[sampler_pointer, 0, sampler_array]);
                w.op(59, &[sampler_pointer, samplers, 0]);
                let (image_element, sampler_element) = (w.id(), w.id());
                w.op(32, &[image_element, 0, image]);
                w.op(32, &[sampler_element, 0, sampler]);
                elements = vec![
                    (image, image_element, images),
                    (sampler, sampler_element, samplers),
                ];
            }
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            for (ty, element, array) in elements {
                let (pointer, loaded) = (w.id(), w.id());
                w.op(65, &[element, pointer, array, zero]);
                w.op(61, &[ty, loaded, pointer]);
            }
            if members
                .first()
                .is_some_and(|&(offset, count)| offset == 0 && count == 1)
            {
                let (pointer, value) = (w.id(), w.id());
                w.op(65, &[member_pointer, pointer, push, zero]);
                w.op(61, &[uint, value, pointer]);
            }
            if graphics {
                w.op(62, &[output, color]);
            }
            w.op(253, &[]);
            w.op(56, &[]);
            w.words[3] = w.next;
            w.words
        }

        /// The SPIR-V string operand of `name`.
        fn string(name: &str) -> Vec<u32> {
            let mut bytes = name.as_bytes().to_vec();
            bytes.resize(bytes.len() / 4 * 4 + 4, 0);
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect()
        }

        /// `OpTypeStruct` `block` of `members` (`u32`s, `uvec2`s or
        /// `uvec4`s); `types` are the caller's `uint`, `uvec2` and `uvec4`.
        fn push_block(w: &mut Writer, block: u32, members: &[Member], types: [u32; 3]) {
            let mut fields = vec![block];
            fields.extend(members.iter().map(|&(_, count)| match count {
                1 => types[0],
                2 => types[1],
                _ => types[2],
            }));
            w.op(30, &fields);
        }

        fn decorate_block(w: &mut Writer, block: u32, members: &[Member]) {
            w.op(71, &[block, 2]);
            for (index, &(offset, _)) in members.iter().enumerate() {
                w.op(72, &[block, index as u32, 35, offset]);
            }
        }

        fn writer() -> Writer {
            Writer {
                words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
                next: 1,
            }
        }

        fn finish(mut w: Writer) -> Vec<u32> {
            w.words[3] = w.next;
            w.words
        }

        /// #161's vertex stage: location 0's `vec3` is the clip position with
        /// `w = 1`. It declares the push block `members` and does not read it.
        pub fn position(members: &[Member]) -> Vec<u32> {
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(14, &[0, 1]);
            let (main, push, position, input) = (w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![0, main];
            entry.extend(string("main"));
            entry.extend([push, position, input]);
            w.op(15, &entry);
            let block = w.id();
            decorate_block(&mut w, block, members);
            w.op(71, &[position, 11, 0]);
            w.op(71, &[input, 30, 0]);
            let (void, function, uint, float) = (w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec4, vec3, vec4) = (w.id(), w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(22, &[float, 32]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            w.op(23, &[vec3, float, 3]);
            w.op(23, &[vec4, float, 4]);
            push_block(&mut w, block, members, [uint, uvec2, uvec4]);
            let (push_pointer, out_pointer, in_pointer) = (w.id(), w.id(), w.id());
            w.op(32, &[push_pointer, 9, block]);
            w.op(59, &[push_pointer, push, 9]);
            w.op(32, &[out_pointer, 3, vec4]);
            w.op(59, &[out_pointer, position, 3]);
            w.op(32, &[in_pointer, 1, vec3]);
            w.op(59, &[in_pointer, input, 1]);
            let one = w.id();
            w.op(43, &[float, one, 1.0f32.to_bits()]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let (p, x, y, z, clip) = (w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(61, &[vec3, p, input]);
            w.op(81, &[float, x, p, 0]);
            w.op(81, &[float, y, p, 1]);
            w.op(81, &[float, z, p, 2]);
            w.op(80, &[vec4, clip, x, y, z, one]);
            w.op(62, &[position, clip]);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// #161's fragment stage: its four push `u32`s, as float bits, are
        /// the colour at location 0. `members` must be those four.
        pub fn constant_colour(members: &[Member]) -> Vec<u32> {
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(14, &[0, 1]);
            let (main, push, color) = (w.id(), w.id(), w.id());
            let mut entry = vec![4, main];
            entry.extend(string("main"));
            entry.extend([push, color]);
            w.op(15, &entry);
            w.op(16, &[main, 7]);
            let block = w.id();
            decorate_block(&mut w, block, members);
            w.op(71, &[color, 30, 0]);
            let (void, function, uint, float) = (w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec4, vec4) = (w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(22, &[float, 32]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            w.op(23, &[vec4, float, 4]);
            push_block(&mut w, block, members, [uint, uvec2, uvec4]);
            let (push_pointer, member_pointer, out_pointer) = (w.id(), w.id(), w.id());
            w.op(32, &[push_pointer, 9, block]);
            w.op(59, &[push_pointer, push, 9]);
            w.op(32, &[member_pointer, 9, uint]);
            w.op(32, &[out_pointer, 3, vec4]);
            w.op(59, &[out_pointer, color, 3]);
            let indices: Vec<u32> = (0..4).map(|_| w.id()).collect();
            for (value, &index) in indices.iter().enumerate() {
                w.op(43, &[uint, index, value as u32]);
            }
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let mut channels = Vec::new();
            for &index in &indices {
                let (pointer, bits, channel) = (w.id(), w.id(), w.id());
                w.op(65, &[member_pointer, pointer, push, index]);
                w.op(61, &[uint, bits, pointer]);
                w.op(124, &[float, channel, bits]);
                channels.push(channel);
            }
            let value = w.id();
            let mut construct = vec![vec4, value];
            construct.extend(&channels);
            w.op(80, &construct);
            w.op(62, &[color, value]);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// #161's compute stage, 64 lanes a group, on RFC 0008's
        /// `[Constants { 2 }, Srv, Uav]` block (`c0`, `c1`, the SRV's V# at
        /// byte 16, the UAV's at 32): lane `i` stores
        /// `srv[i] * c0 + c1 + srv.size` to `uav[i]`, reading and writing
        /// through each V#'s 48-bit base address.
        pub fn root_views() -> Vec<u32> {
            const ALIGNED_4: [u32; 2] = [2, 4];
            let members: [Member; 4] = [(0, 1), (4, 1), (16, 4), (32, 4)];
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(17, &[11]); // Int64
            w.op(17, &[5347]); // PhysicalStorageBufferAddresses
            let mut extension = vec![];
            extension.extend(string("SPV_KHR_physical_storage_buffer"));
            w.op(10, &extension);
            w.op(14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450
            let (main, push, gid) = (w.id(), w.id(), w.id());
            let mut entry = vec![5, main];
            entry.extend(string("main"));
            entry.extend([push, gid]);
            w.op(15, &entry);
            w.op(16, &[main, 17, 64, 1, 1]);
            let block = w.id();
            decorate_block(&mut w, block, &members);
            w.op(71, &[gid, 11, 28]);
            let (void, function, uint, ulong) = (w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec3, uvec4) = (w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(21, &[ulong, 64, 0]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec3, uint, 3]);
            w.op(23, &[uvec4, uint, 4]);
            push_block(&mut w, block, &members, [uint, uvec2, uvec4]);
            let (push_pointer, uint_pointer, uvec4_pointer) = (w.id(), w.id(), w.id());
            w.op(32, &[push_pointer, 9, block]);
            w.op(59, &[push_pointer, push, 9]);
            w.op(32, &[uint_pointer, 9, uint]);
            w.op(32, &[uvec4_pointer, 9, uvec4]);
            let (gid_pointer, memory_pointer) = (w.id(), w.id());
            w.op(32, &[gid_pointer, 1, uvec3]);
            w.op(59, &[gid_pointer, gid, 1]);
            w.op(32, &[memory_pointer, 5349, uint]);
            let k: Vec<u32> = (0..4).map(|_| w.id()).collect();
            for (value, &id) in k.iter().enumerate() {
                w.op(43, &[uint, id, value as u32]);
            }
            let (four, mask, shift) = (w.id(), w.id(), w.id());
            w.op(43, &[uint, four, 4]);
            w.op(43, &[uint, mask, 0xFFFF]);
            w.op(43, &[uint, shift, 32]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let (lanes, lane) = (w.id(), w.id());
            w.op(61, &[uvec3, lanes, gid]);
            w.op(81, &[uint, lane, lanes, 0]);
            let load = |w: &mut Writer, pointer_type: u32, ty: u32, member: u32| {
                let (pointer, value) = (w.id(), w.id());
                w.op(65, &[pointer_type, pointer, push, member]);
                w.op(61, &[ty, value, pointer]);
                value
            };
            let scale = load(&mut w, uint_pointer, uint, k[0]);
            let bias = load(&mut w, uint_pointer, uint, k[1]);
            let srv = load(&mut w, uvec4_pointer, uvec4, k[2]);
            let uav = load(&mut w, uvec4_pointer, uvec4, k[3]);
            let (offset32, offset) = (w.id(), w.id());
            w.op(132, &[uint, offset32, lane, four]);
            w.op(113, &[ulong, offset, offset32]);
            // A V#'s base: word 0, then bits 47:32 in word 1's low half.
            let address = |w: &mut Writer, v_sharp: u32| {
                let ids: Vec<u32> = (0..9).map(|_| w.id()).collect();
                let [low, high, high16, low64, high64, shifted, base, sum, pointer] = ids[..]
                else {
                    unreachable!()
                };
                w.op(81, &[uint, low, v_sharp, 0]);
                w.op(81, &[uint, high, v_sharp, 1]);
                w.op(199, &[uint, high16, high, mask]);
                w.op(113, &[ulong, low64, low]);
                w.op(113, &[ulong, high64, high16]);
                w.op(196, &[ulong, shifted, high64, shift]);
                w.op(197, &[ulong, base, shifted, low64]);
                w.op(128, &[ulong, sum, base, offset]);
                w.op(120, &[memory_pointer, pointer, sum]);
                pointer
            };
            let source = address(&mut w, srv);
            let target = address(&mut w, uav);
            let (value, size, product, biased, result) = (w.id(), w.id(), w.id(), w.id(), w.id());
            let mut read = vec![uint, value, source];
            read.extend(ALIGNED_4);
            w.op(61, &read);
            w.op(81, &[uint, size, srv, 2]);
            w.op(132, &[uint, product, value, scale]);
            w.op(128, &[uint, biased, product, bias]);
            w.op(128, &[uint, result, biased, size]);
            let mut write = vec![target, result];
            write.extend(ALIGNED_4);
            w.op(62, &write);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// `OpX %ty %result operands..`: one instruction with a result.
        fn value(w: &mut Writer, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
            let id = w.id();
            let mut words = vec![ty, id];
            words.extend_from_slice(operands);
            w.op(opcode, &words);
            id
        }

        /// #177's compute stage, 64 lanes a group, on RFC 0008's
        /// `[Constants { 2 }, Table { [Srv x 2, Uav x 1] }]` block (`c0`,
        /// `c1`, then the SRV range's address as a `uvec2` at byte 8 and the
        /// UAV range's at byte 16). Lane `i` loads the V# at `SRV range + 32 *
        /// (i & 1)`, reads dword `i >> 1` of its window through the V#'s
        /// 48-bit base (0 when the dword's end passes the V#'s size), and
        /// stores `value * c0 + c1 + size` to dword `i` through the UAV
        /// range's V#. Lanes 0-23 also copy dword `i` of the SRV range itself
        /// to dword `64 + i`, so the readback holds the records as the heap
        /// holds them. The source dword is read unconditionally and selected
        /// out; the demo's buffers are large enough that it stays inside them.
        pub fn table_views() -> Vec<u32> {
            table_module(true, 24, 256)
        }

        /// The same block's records-only stage: lanes 0-15 copy dword `i` of
        /// the SRV range (two 32-byte records) to dword `i` through the UAV
        /// range's V#, and nothing follows an SRV record. The range may hold
        /// T#s, which a V# reader would dereference as addresses.
        pub fn table_records() -> Vec<u32> {
            table_module(false, 16, 0)
        }

        /// [`table_views`] when `follow`, [`table_records`] otherwise: lanes
        /// below `dumped` copy the SRV range's dwords to byte `dump_at` of
        /// the UAV range's window.
        fn table_module(follow: bool, dumped: u64, dump_at: u64) -> Vec<u32> {
            const ALIGNED_4: [u32; 2] = [2, 4];
            let members: [Member; 4] = [(0, 1), (4, 1), (8, 2), (16, 2)];
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(17, &[11]); // Int64
            w.op(17, &[5347]); // PhysicalStorageBufferAddresses
            w.op(10, &string("SPV_KHR_physical_storage_buffer"));
            w.op(14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450
            let (main, push, gid) = (w.id(), w.id(), w.id());
            let mut entry = vec![5, main];
            entry.extend(string("main"));
            entry.extend([push, gid]);
            w.op(15, &entry);
            w.op(16, &[main, 17, 64, 1, 1]);
            let block = w.id();
            decorate_block(&mut w, block, &members);
            w.op(71, &[gid, 11, 28]);
            let (void, function, boolean, uint, ulong) = (w.id(), w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec3, uvec4) = (w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(20, &[boolean]);
            w.op(21, &[uint, 32, 0]);
            w.op(21, &[ulong, 64, 0]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec3, uint, 3]);
            w.op(23, &[uvec4, uint, 4]);
            push_block(&mut w, block, &members, [uint, uvec2, uvec4]);
            let (push_pointer, uint_pointer, uvec2_pointer) = (w.id(), w.id(), w.id());
            w.op(32, &[push_pointer, 9, block]);
            w.op(59, &[push_pointer, push, 9]);
            w.op(32, &[uint_pointer, 9, uint]);
            w.op(32, &[uvec2_pointer, 9, uvec2]);
            let (gid_pointer, memory_pointer) = (w.id(), w.id());
            w.op(32, &[gid_pointer, 1, uvec3]);
            w.op(59, &[gid_pointer, gid, 1]);
            w.op(32, &[memory_pointer, 5349, uint]);
            let mut constant = |ty: u32, value: u64| {
                let id = w.id();
                if ty == ulong {
                    w.op(43, &[ty, id, value as u32, (value >> 32) as u32]);
                } else {
                    w.op(43, &[ty, id, value as u32]);
                }
                id
            };
            let indices: Vec<u32> = (0..4).map(|index| constant(uint, index)).collect();
            let (zero, one, four) = (indices[0], indices[1], constant(uint, 4));
            let (thirty_two, mask, dumped) = (
                constant(uint, 32),
                constant(uint, 0xFFFF),
                constant(uint, dumped),
            );
            let (four_bytes, eight_bytes, dump_at) = (
                constant(ulong, 4),
                constant(ulong, 8),
                constant(ulong, dump_at),
            );
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let lanes = value(&mut w, 61, uvec3, &[gid]);
            let lane = value(&mut w, 81, uint, &[lanes, 0]);
            let member = |w: &mut Writer, pointer_type: u32, ty: u32, index: u32| {
                let pointer = value(w, 65, pointer_type, &[push, index]);
                value(w, 61, ty, &[pointer])
            };
            let scale = member(&mut w, uint_pointer, uint, indices[0]);
            let bias = member(&mut w, uint_pointer, uint, indices[1]);
            let srv_pair = member(&mut w, uvec2_pointer, uvec2, indices[2]);
            let uav_pair = member(&mut w, uvec2_pointer, uvec2, indices[3]);
            // `(high << 32) | low` as a `u64`.
            let wide = |w: &mut Writer, low: u32, high: u32| {
                let low = value(w, 113, ulong, &[low]);
                let high = value(w, 113, ulong, &[high]);
                let shifted = value(w, 196, ulong, &[high, thirty_two]);
                value(w, 197, ulong, &[shifted, low])
            };
            // A range's `uvec2` address, low dword first (RFC 0008 2.1).
            let address = |w: &mut Writer, pair: u32| {
                let low = value(w, 81, uint, &[pair, 0]);
                let high = value(w, 81, uint, &[pair, 1]);
                wide(w, low, high)
            };
            let load = |w: &mut Writer, at: u32| {
                let pointer = value(w, 120, memory_pointer, &[at]);
                let id = w.id();
                let mut read = vec![uint, id, pointer];
                read.extend(ALIGNED_4);
                w.op(61, &read);
                id
            };
            let store = |w: &mut Writer, at: u32, word: u32| {
                let pointer = value(w, 120, memory_pointer, &[at]);
                let mut write = vec![pointer, word];
                write.extend(ALIGNED_4);
                w.op(62, &write);
            };
            // A V# at `record`: its base (word 0, then word 1's low 16 bits)
            // and its size (word 2).
            let v_sharp = |w: &mut Writer, record: u32| {
                let low = load(w, record);
                let at = value(w, 128, ulong, &[record, four_bytes]);
                let high = load(w, at);
                let at = value(w, 128, ulong, &[record, eight_bytes]);
                let size = load(w, at);
                let high = value(w, 199, uint, &[high, mask]);
                (wide(w, low, high), size)
            };
            let srv_table = address(&mut w, srv_pair);
            let uav_table = address(&mut w, uav_pair);
            let (target, _) = v_sharp(&mut w, uav_table);
            let lane_bytes = value(&mut w, 132, uint, &[lane, four]);
            let lane_bytes = value(&mut w, 113, ulong, &[lane_bytes]);
            if follow {
                let which = value(&mut w, 199, uint, &[lane, one]);
                let element = value(&mut w, 194, uint, &[lane, one]);
                let offset = value(&mut w, 132, uint, &[which, thirty_two]);
                let offset = value(&mut w, 113, ulong, &[offset]);
                let record = value(&mut w, 128, ulong, &[srv_table, offset]);
                let (base, size) = v_sharp(&mut w, record);
                let start = value(&mut w, 132, uint, &[element, four]);
                let start_bytes = value(&mut w, 113, ulong, &[start]);
                let source = value(&mut w, 128, ulong, &[base, start_bytes]);
                let loaded = load(&mut w, source);
                let end = value(&mut w, 128, uint, &[start, four]);
                let inside = value(&mut w, 178, boolean, &[end, size]);
                let read = value(&mut w, 169, uint, &[inside, loaded, zero]);
                let product = value(&mut w, 132, uint, &[read, scale]);
                let biased = value(&mut w, 128, uint, &[product, bias]);
                let result = value(&mut w, 128, uint, &[biased, size]);
                let at = value(&mut w, 128, ulong, &[target, lane_bytes]);
                store(&mut w, at, result);
            }
            // The first `dumped` dwords of the SRV range, at `dump_at`.
            let dumps = value(&mut w, 176, boolean, &[lane, dumped]);
            let (then, merge) = (w.id(), w.id());
            w.op(247, &[merge, 0]);
            w.op(250, &[dumps, then, merge]);
            w.op(248, &[then]);
            let from = value(&mut w, 128, ulong, &[srv_table, lane_bytes]);
            let word = load(&mut w, from);
            let dump = value(&mut w, 128, ulong, &[target, dump_at]);
            let dump = value(&mut w, 128, ulong, &[dump, lane_bytes]);
            store(&mut w, dump, word);
            w.op(249, &[merge]);
            w.op(248, &[merge]);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// Fragment stage forwarding `Location 0` `vec4` input to `Location 0`
        /// output, with push block `members`.
        pub fn passthrough_colour(members: &[Member]) -> Vec<u32> {
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(14, &[0, 1]);
            let (main, push, input, output) = (w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![4, main];
            entry.extend(string("main"));
            entry.extend([push, input, output]);
            w.op(15, &entry);
            w.op(16, &[main, 7]);
            let block = w.id();
            decorate_block(&mut w, block, members);
            w.op(71, &[input, 30, 0]);
            w.op(71, &[output, 30, 0]);
            let (void, function, uint, float) = (w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec4, vec4) = (w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(22, &[float, 32]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            w.op(23, &[vec4, float, 4]);
            push_block(&mut w, block, members, [uint, uvec2, uvec4]);
            let (push_ptr, in_ptr, out_ptr) = (w.id(), w.id(), w.id());
            w.op(32, &[push_ptr, 9, block]);
            w.op(59, &[push_ptr, push, 9]);
            w.op(32, &[in_ptr, 1, vec4]);
            w.op(59, &[in_ptr, input, 1]);
            w.op(32, &[out_ptr, 3, vec4]);
            w.op(59, &[out_ptr, output, 3]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let color = value(&mut w, 61, vec4, &[input]);
            w.op(62, &[output, color]);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// Vertex stage taking `vec2` position at `Location 0` and `vec4` at
        /// `Location 1`. When `negate_xy`, outputs `(-c.x, -c.y, c.z, c.w)`
        /// to test signed normalized negative values; otherwise forwards `c`.
        pub fn vertex_float_attr(members: &[Member], negate_xy: bool) -> Vec<u32> {
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(14, &[0, 1]);
            let (main, push, position, in_pos, in_attr, out_color) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![0, main];
            entry.extend(string("main"));
            entry.extend([push, position, in_pos, in_attr, out_color]);
            w.op(15, &entry);
            let block = w.id();
            decorate_block(&mut w, block, members);
            w.op(71, &[position, 11, 0]);
            w.op(71, &[in_pos, 30, 0]);
            w.op(71, &[in_attr, 30, 1]);
            w.op(71, &[out_color, 30, 0]);
            let (void, function, uint, float) = (w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec4, vec2, vec4) = (w.id(), w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(21, &[uint, 32, 0]);
            w.op(22, &[float, 32]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            w.op(23, &[vec2, float, 2]);
            w.op(23, &[vec4, float, 4]);
            push_block(&mut w, block, members, [uint, uvec2, uvec4]);
            let (push_ptr, pos_out_ptr, pos_in_ptr, attr_ptr, out_ptr) =
                (w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(32, &[push_ptr, 9, block]);
            w.op(59, &[push_ptr, push, 9]);
            w.op(32, &[pos_out_ptr, 3, vec4]);
            w.op(59, &[pos_out_ptr, position, 3]);
            w.op(32, &[pos_in_ptr, 1, vec2]);
            w.op(59, &[pos_in_ptr, in_pos, 1]);
            w.op(32, &[attr_ptr, 1, vec4]);
            w.op(59, &[attr_ptr, in_attr, 1]);
            w.op(32, &[out_ptr, 3, vec4]);
            w.op(59, &[out_ptr, out_color, 3]);
            let (f0, f1) = (w.id(), w.id());
            w.op(43, &[float, f0, 0.0f32.to_bits()]);
            w.op(43, &[float, f1, 1.0f32.to_bits()]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let p = value(&mut w, 61, vec2, &[in_pos]);
            let px = value(&mut w, 81, float, &[p, 0]);
            let py = value(&mut w, 81, float, &[p, 1]);
            let clip = value(&mut w, 80, vec4, &[px, py, f0, f1]);
            w.op(62, &[position, clip]);
            let attr = value(&mut w, 61, vec4, &[in_attr]);
            let exported = if negate_xy {
                let cx = value(&mut w, 81, float, &[attr, 0]);
                let cy = value(&mut w, 81, float, &[attr, 1]);
                let cz = value(&mut w, 81, float, &[attr, 2]);
                let cw = value(&mut w, 81, float, &[attr, 3]);
                let nx = value(&mut w, 127, float, &[cx]);
                let ny = value(&mut w, 127, float, &[cy]);
                value(&mut w, 80, vec4, &[nx, ny, cz, cw])
            } else {
                attr
            };
            w.op(62, &[out_color, exported]);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// Vertex stage taking `vec2` position at `Location 0` and signed
        /// `ivec2` attributes at `Location 1` (`a = (-70000, 140000)`) and
        /// `Location 2` (`b = (-300, 420)`), encoding `(a.x + 70100, b.x + 420,
        /// (a.x < 0 && b.x < 0) ? 255 : 0, (a.y == 140000 && b.y == 420) ? 255 : 0) / 255.0`.
        pub fn vertex_sint_attrs(members: &[Member]) -> Vec<u32> {
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(14, &[0, 1]);
            let (main, push, position, in_pos, in_a, in_b, out_color) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            let mut entry = vec![0, main];
            entry.extend(string("main"));
            entry.extend([push, position, in_pos, in_a, in_b, out_color]);
            w.op(15, &entry);
            let block = w.id();
            decorate_block(&mut w, block, members);
            w.op(71, &[position, 11, 0]);
            w.op(71, &[in_pos, 30, 0]);
            w.op(71, &[in_a, 30, 1]);
            w.op(71, &[in_b, 30, 2]);
            w.op(71, &[out_color, 30, 0]);
            let (void, function, boolean, uint, sint, float) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec4, ivec2, ivec4, vec2, vec4) =
                (w.id(), w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(20, &[boolean]);
            w.op(21, &[uint, 32, 0]);
            w.op(21, &[sint, 32, 1]);
            w.op(22, &[float, 32]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            w.op(23, &[ivec2, sint, 2]);
            w.op(23, &[ivec4, sint, 4]);
            w.op(23, &[vec2, float, 2]);
            w.op(23, &[vec4, float, 4]);
            push_block(&mut w, block, members, [uint, uvec2, uvec4]);
            let (push_ptr, pos_out_ptr, pos_in_ptr, ivec2_ptr, out_ptr) =
                (w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(32, &[push_ptr, 9, block]);
            w.op(59, &[push_ptr, push, 9]);
            w.op(32, &[pos_out_ptr, 3, vec4]);
            w.op(59, &[pos_out_ptr, position, 3]);
            w.op(32, &[pos_in_ptr, 1, vec2]);
            w.op(59, &[pos_in_ptr, in_pos, 1]);
            w.op(32, &[ivec2_ptr, 1, ivec2]);
            w.op(59, &[ivec2_ptr, in_a, 1]);
            w.op(59, &[ivec2_ptr, in_b, 1]);
            w.op(32, &[out_ptr, 3, vec4]);
            w.op(59, &[out_ptr, out_color, 3]);
            let (f0, f1, f255, v255) = (w.id(), w.id(), w.id(), w.id());
            w.op(43, &[float, f0, 0.0f32.to_bits()]);
            w.op(43, &[float, f1, 1.0f32.to_bits()]);
            w.op(43, &[float, f255, 255.0f32.to_bits()]);
            w.op(44, &[vec4, v255, f255, f255, f255, f255]);
            let (s0, s70100, s420, s140000, s255) = (w.id(), w.id(), w.id(), w.id(), w.id());
            w.op(43, &[sint, s0, 0]);
            w.op(43, &[sint, s70100, 70_100]);
            w.op(43, &[sint, s420, 420]);
            w.op(43, &[sint, s140000, 140_000]);
            w.op(43, &[sint, s255, 255]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let p = value(&mut w, 61, vec2, &[in_pos]);
            let px = value(&mut w, 81, float, &[p, 0]);
            let py = value(&mut w, 81, float, &[p, 1]);
            let clip = value(&mut w, 80, vec4, &[px, py, f0, f1]);
            w.op(62, &[position, clip]);
            let a = value(&mut w, 61, ivec2, &[in_a]);
            let b = value(&mut w, 61, ivec2, &[in_b]);
            let ax = value(&mut w, 81, sint, &[a, 0]);
            let ay = value(&mut w, 81, sint, &[a, 1]);
            let bx = value(&mut w, 81, sint, &[b, 0]);
            let by = value(&mut w, 81, sint, &[b, 1]);
            let c0 = value(&mut w, 128, sint, &[ax, s70100]);
            let c1 = value(&mut w, 128, sint, &[bx, s420]);
            let ax_neg = value(&mut w, 177, boolean, &[ax, s0]);
            let bx_neg = value(&mut w, 177, boolean, &[bx, s0]);
            let both_neg = value(&mut w, 167, boolean, &[ax_neg, bx_neg]);
            let c2 = value(&mut w, 169, sint, &[both_neg, s255, s0]);
            let ay_ok = value(&mut w, 170, boolean, &[ay, s140000]);
            let by_ok = value(&mut w, 170, boolean, &[by, s420]);
            let both_ok = value(&mut w, 167, boolean, &[ay_ok, by_ok]);
            let c3 = value(&mut w, 169, sint, &[both_ok, s255, s0]);
            let ivec = value(&mut w, 80, ivec4, &[c0, c1, c2, c3]);
            let fvec = value(&mut w, 111, vec4, &[ivec]);
            let out = value(&mut w, 136, vec4, &[fvec, v255]);
            w.op(62, &[out_color, out]);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }

        /// #238: `[8, 8, 1]` compute stage (64 threads, `lx = 8`) using
        /// `GroupNonUniformBallot`. Each invocation `idx` ballots
        /// `(idx & 1) == 0` across `Scope::Subgroup` and writes the low two
        /// `uvec4` words `(ballot.x, ballot.y)` to `uav[idx * 2..idx * 2 + 2]`.
        pub fn subgroup_ballot() -> Vec<u32> {
            const ALIGNED_4: [u32; 2] = [2, 4];
            let members: [Member; 1] = [(0, 4)];
            let mut w = writer();
            w.op(17, &[SHADER]);
            w.op(17, &[11]); // Int64
            w.op(17, &[5347]); // PhysicalStorageBufferAddresses
            w.op(17, &[61]); // GroupNonUniform
            w.op(17, &[64]); // GroupNonUniformBallot
            w.op(10, &string("SPV_KHR_physical_storage_buffer"));
            w.op(14, &[5348, 1]); // PhysicalStorageBuffer64, GLSL450
            let (main, push, lid) = (w.id(), w.id(), w.id());
            let mut entry = vec![5, main];
            entry.extend(string("main"));
            entry.extend([push, lid]);
            w.op(15, &entry);
            w.op(16, &[main, 17, 8, 8, 1]); // LocalSize [8, 8, 1]
            let block = w.id();
            decorate_block(&mut w, block, &members);
            w.op(71, &[lid, 11, 29]); // BuiltIn LocalInvocationIndex
            let (void, function, boolean, uint, ulong) = (w.id(), w.id(), w.id(), w.id(), w.id());
            let (uvec2, uvec4) = (w.id(), w.id());
            w.op(19, &[void]);
            w.op(33, &[function, void]);
            w.op(20, &[boolean]);
            w.op(21, &[uint, 32, 0]);
            w.op(21, &[ulong, 64, 0]);
            w.op(23, &[uvec2, uint, 2]);
            w.op(23, &[uvec4, uint, 4]);
            push_block(&mut w, block, &members, [uint, uvec2, uvec4]);
            let (push_pointer, uvec4_pointer, lid_pointer, mem_pointer) =
                (w.id(), w.id(), w.id(), w.id());
            w.op(32, &[push_pointer, 9, block]);
            w.op(59, &[push_pointer, push, 9]);
            w.op(32, &[uvec4_pointer, 9, uvec4]);
            w.op(32, &[lid_pointer, 1, uint]);
            w.op(59, &[lid_pointer, lid, 1]);
            w.op(32, &[mem_pointer, 5349, uint]);
            let mut c32 = |v: u32| {
                let id = w.id();
                w.op(43, &[uint, id, v]);
                id
            };
            let (c0, c1, c3, c8, c32_shift, c_mask) = (
                c32(0),
                c32(1),
                c32(3), // Scope::Subgroup
                c32(8),
                c32(32),
                c32(0xFFFF),
            );
            let c4_bytes = w.id();
            w.op(43, &[ulong, c4_bytes, 4, 0]);
            let label = w.id();
            w.op(54, &[void, main, 0, function]);
            w.op(248, &[label]);
            let v_sharp_ptr = value(&mut w, 65, uvec4_pointer, &[push, c0]);
            let v_sharp = value(&mut w, 61, uvec4, &[v_sharp_ptr]);
            let low = value(&mut w, 81, uint, &[v_sharp, 0]);
            let high = value(&mut w, 81, uint, &[v_sharp, 1]);
            let high16 = value(&mut w, 199, uint, &[high, c_mask]);
            let low64 = value(&mut w, 113, ulong, &[low]);
            let high64 = value(&mut w, 113, ulong, &[high16]);
            let shifted = value(&mut w, 196, ulong, &[high64, c32_shift]);
            let base = value(&mut w, 197, ulong, &[shifted, low64]);

            let idx = value(&mut w, 61, uint, &[lid]);
            let odd = value(&mut w, 199, uint, &[idx, c1]);
            let pred = value(&mut w, 170, boolean, &[odd, c0]);
            let ballot = value(&mut w, 339, uvec4, &[c3, pred]); // OpGroupNonUniformBallot
            let b0 = value(&mut w, 81, uint, &[ballot, 0]);
            let b1 = value(&mut w, 81, uint, &[ballot, 1]);

            let slot_bytes = value(&mut w, 132, uint, &[idx, c8]);
            let slot_off = value(&mut w, 113, ulong, &[slot_bytes]);
            let addr0 = value(&mut w, 128, ulong, &[base, slot_off]);
            let addr1 = value(&mut w, 128, ulong, &[addr0, c4_bytes]);
            let ptr0 = value(&mut w, 120, mem_pointer, &[addr0]);
            let ptr1 = value(&mut w, 120, mem_pointer, &[addr1]);
            let mut write0 = vec![ptr0, b0];
            write0.extend(ALIGNED_4);
            w.op(62, &write0);
            let mut write1 = vec![ptr1, b1];
            write1.extend(ALIGNED_4);
            w.op(62, &write1);
            w.op(253, &[]);
            w.op(56, &[]);
            finish(w)
        }
    }

    /// #159: RFC 0008 root signatures, SPIR-V pipelines and root bindings,
    /// through the trait object only. `max_push_dwords` is the device's
    /// `maxPushConstantsSize / 4`. Returns the output line's fragment.
    fn pipelines(
        host: &dyn HostGpu,
        max_push_dwords: u32,
        max_sampler_anisotropy: f32,
    ) -> Result<String> {
        use gantry_host_api::command::RootDescriptor;
        use gantry_host_api::command::{DescriptorTable, DispatchArgs, RootConstants};
        use gantry_host_api::descriptor::{
            AddressMode, BorderColor, CompareOp, DescriptorRange, Filter, SamplerBorder,
            SamplerDesc, SamplerDescEx, SamplerReduction,
        };
        use gantry_host_api::pipeline::{
            BlendState, ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology,
            RasterState, RenderTargetState, RootParameter, RootSignatureDesc, RootSignatureDescEx,
            ShaderCode, ShaderDesc, ShaderStage, StaticSampler, StaticSamplerEx, TableRange,
            VertexElement, VertexFormat,
        };
        use gantry_host_api::RootSignatureId;
        use spirv::{module, Stage};

        let b = |register, dword_count| RootParameter::Constants {
            shader_register: register,
            register_space: 0,
            dword_count,
        };
        let cbv = |register| RootParameter::Cbv {
            shader_register: register,
            register_space: 0,
        };
        let table = |register, ranges| RootParameter::Table {
            shader_register: register,
            register_space: 0,
            ranges,
        };
        let sampler = |register, desc| StaticSampler {
            shader_register: register,
            register_space: 0,
            desc,
        };
        let clamp_u = SamplerDesc {
            address_u: AddressMode::Clamp,
            ..SamplerDesc::linear_wrap()
        };
        let views = [TableRange::new(DescriptorKind::ShaderResourceView, 4)];
        let sampler_range = [TableRange::new(DescriptorKind::Sampler, 1)];
        let mixed = [views[0], sampler_range[0]];

        // RFC 0008 section 8's signature: constants at dwords 0-1, padding,
        // the root UAV's V# at 4-7.
        let demo_parameters = [
            b(0, 2),
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let demo = host.create_root_signature(&RootSignatureDesc::new(&demo_parameters))?;
        let demo_members: [spirv::Member; 3] = [(0, 1), (4, 1), (16, 4)];
        // Today's emitter: `[Constants { 4 }]`.
        let emitted_parameters = [b(0, 4)];
        let emitted_signature =
            host.create_root_signature(&RootSignatureDesc::new(&emitted_parameters))?;
        // The boot shape with b1 and s1 moved off the table's registers, and
        // its sampler range in a table of its own: 14 dwords with the S#
        // table address at 12-13.
        let boot_parameters = [
            b(0, 4),
            cbv(1),
            table(0, &views[..]),
            table(0, &sampler_range[..]),
        ];
        let boot_samplers = [sampler(1, clamp_u)];
        let boot_desc =
            RootSignatureDesc::new(&boot_parameters).with_static_samplers(&boot_samplers);
        let boot = match host.create_root_signature(&boot_desc) {
            Ok(boot) => Some(boot),
            Err(GpuError::Unsupported("texture binding features")) => None,
            Err(error) => return Err(anyhow!("boot signature: {error:?}")),
        };
        let boot_members: [spirv::Member; 8] = [
            (0, 1),
            (4, 1),
            (8, 1),
            (12, 1),
            (16, 4),
            (32, 2),
            (40, 2),
            (48, 2),
        ];

        let overlapping = [b(0, 4), cbv(0), table(0, &mixed[..])];
        let unmoved = [
            b(0, 4),
            cbv(1),
            table(0, &views[..]),
            table(0, &sampler_range[..]),
        ];
        let unmoved_samplers = [sampler(0, clamp_u)];
        let mut too_costly = vec![b(0, 32)];
        too_costly.extend((1..=17).map(cbv));
        // 32 root descriptors: D3D12 cost 64, a 128-dword block.
        let descriptors: Vec<_> = (0..32).map(cbv).collect();
        let valid_aniso = if max_sampler_anisotropy.is_finite() && max_sampler_anisotropy >= 2.0 {
            Some((max_sampler_anisotropy.floor() as u32).min(4))
        } else {
            None
        };
        let over_aniso = if max_sampler_anisotropy.is_finite() && max_sampler_anisotropy >= 1024.0 {
            (max_sampler_anisotropy.floor() as u32).saturating_add(1)
        } else {
            1024
        };
        let zero_anisotropy = [sampler(
            0,
            SamplerDesc {
                max_anisotropy: 0,
                ..SamplerDesc::linear_wrap()
            },
        )];
        let over_anisotropy = [sampler(
            0,
            SamplerDesc {
                max_anisotropy: over_aniso,
                ..SamplerDesc::linear_wrap()
            },
        )];
        let border = [sampler(
            0,
            SamplerDesc {
                address_v: AddressMode::Border,
                border_color: BorderColor::OpaqueWhite,
                mip_filter: Filter::Nearest,
                compare: Some(CompareOp::LessEqual),
                ..SamplerDesc::linear_wrap()
            },
        )];
        let mirror_once = [sampler(
            0,
            SamplerDesc {
                address_u: AddressMode::MirrorOnce,
                ..SamplerDesc::linear_wrap()
            },
        )];
        let mut refusals = vec![
            (
                "the boot table mixing views and a sampler",
                host.create_root_signature(
                    &RootSignatureDesc::new(&[b(0, 4), cbv(1), table(0, &mixed[..])])
                        .with_static_samplers(&boot_samplers),
                ),
                GpuError::Unsupported("descriptor table mixes samplers and views"),
            ),
            (
                "constants and a CBV at b0",
                host.create_root_signature(&RootSignatureDesc::new(&overlapping[..2])),
                GpuError::InvalidArgument("root register overlap"),
            ),
            (
                "a static sampler on the sampler table's s0",
                host.create_root_signature(
                    &RootSignatureDesc::new(&unmoved).with_static_samplers(&unmoved_samplers),
                ),
                GpuError::InvalidArgument("root register overlap"),
            ),
            (
                "a 66-dword signature",
                host.create_root_signature(&RootSignatureDesc::new(&too_costly)),
                GpuError::Unsupported("root signature exceeds 64 dwords"),
            ),
            (
                "empty constants",
                host.create_root_signature(&RootSignatureDesc::new(&[b(0, 0)])),
                GpuError::InvalidArgument("root constants size"),
            ),
        ];
        if boot.is_some() {
            let extended_sig = host.create_root_signature(
                &RootSignatureDesc::new(&[]).with_static_samplers(&border),
            )?;
            host.destroy_root_signature(extended_sig);
            // (#274) Mirror-once follows `Features::sampler_mirror_once`: a
            // device with `samplerMirrorClampToEdge` creates the signature,
            // one without it is refused by name.
            if host.features().sampler_mirror_once {
                let mirror_sig = host.create_root_signature(
                    &RootSignatureDesc::new(&[]).with_static_samplers(&mirror_once),
                )?;
                host.destroy_root_signature(mirror_sig);
            } else {
                refusals.push((
                    "a mirror-once static sampler",
                    host.create_root_signature(
                        &RootSignatureDesc::new(&[]).with_static_samplers(&mirror_once),
                    ),
                    GpuError::Unsupported("sampler mirror once"),
                ));
            }
            // (RFC 0012 SX1) Extended static samplers: a nearest-min,
            // linear-mag sampler is a signature of its own, an equal legacy
            // sampler is one in the same table, and the capability's rows
            // are named.
            let extended_sampler = |register, desc: SamplerDescEx| StaticSamplerEx {
                shader_register: register,
                register_space: 0,
                desc,
            };
            let nearest_min = SamplerDescEx::default().with_min_filter(Filter::Nearest);
            let ex_ok = [extended_sampler(0, nearest_min)];
            let ex_pair = [
                extended_sampler(0, nearest_min),
                extended_sampler(0, SamplerDescEx::default()),
            ];
            let ex_reduction = [extended_sampler(
                0,
                SamplerDescEx::default().with_reduction(SamplerReduction::Min),
            )];
            let ex_custom = [extended_sampler(
                0,
                SamplerDescEx::default().with_border(SamplerBorder::custom_float([0.25; 4])),
            )];
            let mut ex_compare = SamplerDescEx::default().with_reduction(SamplerReduction::Max);
            ex_compare.compare = Some(CompareOp::Less);
            let ex_compare = [extended_sampler(0, ex_compare)];
            if host.features().extended_samplers {
                let ex_sig = host.create_root_signature_ex(
                    &RootSignatureDescEx::new(&[]).with_static_samplers(&ex_ok),
                )?;
                host.destroy_root_signature(ex_sig);
                // A built-in-equal custom colour is the built-in colour.
                let white = [extended_sampler(
                    0,
                    SamplerDescEx::default().with_border(SamplerBorder::custom_float([1.0; 4])),
                )];
                let white_sig = host.create_root_signature_ex(
                    &RootSignatureDescEx::new(&[]).with_static_samplers(&white),
                )?;
                host.destroy_root_signature(white_sig);
                // (RFC 0012 SX2) A min/max static sampler follows
                // `Features::sampler_reduction`: built where it is reported,
                // `Unsupported("sampler reduction")` where it is not.
                let reduction_result = host.create_root_signature_ex(
                    &RootSignatureDescEx::new(&[]).with_static_samplers(&ex_reduction),
                );
                if host.features().sampler_reduction {
                    host.destroy_root_signature(reduction_result?);
                } else {
                    refusals.push((
                        "a reduction static sampler",
                        reduction_result,
                        GpuError::Unsupported("sampler reduction"),
                    ));
                }
                // (RFC 0012 SX3) A custom-colour static sampler follows
                // `Features::sampler_custom_border_colors` the same way.
                let custom_result = host.create_root_signature_ex(
                    &RootSignatureDescEx::new(&[]).with_static_samplers(&ex_custom),
                );
                if host.features().sampler_custom_border_colors {
                    host.destroy_root_signature(custom_result?);
                } else {
                    refusals.push((
                        "a custom-colour static sampler",
                        custom_result,
                        GpuError::Unsupported("sampler custom border colour"),
                    ));
                }
                refusals.extend([
                    (
                        "two extended static samplers on one register",
                        host.create_root_signature_ex(
                            &RootSignatureDescEx::new(&[]).with_static_samplers(&ex_pair),
                        ),
                        GpuError::InvalidArgument("root register overlap"),
                    ),
                    (
                        "a reduction static sampler with a comparison",
                        host.create_root_signature_ex(
                            &RootSignatureDescEx::new(&[]).with_static_samplers(&ex_compare),
                        ),
                        GpuError::InvalidArgument("sampler reduction with compare"),
                    ),
                ]);
            } else {
                refusals.push((
                    "an extended static sampler",
                    host.create_root_signature_ex(
                        &RootSignatureDescEx::new(&[]).with_static_samplers(&ex_ok),
                    ),
                    GpuError::Unsupported("extended samplers"),
                ));
            }
            refusals.push((
                "a zero-anisotropy static sampler",
                host.create_root_signature(
                    &RootSignatureDesc::new(&[]).with_static_samplers(&zero_anisotropy),
                ),
                GpuError::Unsupported("sampler anisotropy"),
            ));
            refusals.push((
                "an over-limit anisotropic static sampler",
                host.create_root_signature(
                    &RootSignatureDesc::new(&[]).with_static_samplers(&over_anisotropy),
                ),
                GpuError::Unsupported("sampler anisotropy"),
            ));
            if let Some(aniso) = valid_aniso {
                let valid_anisotropy = [sampler(
                    0,
                    SamplerDesc {
                        max_anisotropy: aniso,
                        ..SamplerDesc::linear_wrap()
                    },
                )];
                let aniso_sig = host.create_root_signature(
                    &RootSignatureDesc::new(&[]).with_static_samplers(&valid_anisotropy),
                )?;
                host.destroy_root_signature(aniso_sig);
            }
        }
        let wide = host.create_root_signature(&RootSignatureDesc::new(&descriptors));
        if max_push_dwords < 128 {
            refusals.push((
                "a block past the push constants",
                wide,
                GpuError::Unsupported("root signature exceeds push constants"),
            ));
        } else {
            host.destroy_root_signature(wide?);
        }
        // RFC 0013 VH1: a heap root is accepted (it costs no D3D12 dwords and
        // no register), a second one of its class is the shared row, and the
        // flag reads true. `resources --vkhost --heap` runs them end to end.
        let duplicate = GpuError::InvalidArgument("duplicate heap root");
        let resource_heap_root = [RootParameter::ResourceHeap];
        let sampler_heap_root = [RootParameter::SamplerHeap];
        let both_heap_roots = [RootParameter::ResourceHeap, RootParameter::SamplerHeap];
        let two_resource_heap_roots = [RootParameter::ResourceHeap, RootParameter::ResourceHeap];
        let two_sampler_heap_roots = [
            RootParameter::SamplerHeap,
            b(0, 1),
            RootParameter::SamplerHeap,
        ];
        let constants_then_heap = [b(0, 2), RootParameter::SamplerHeap];
        for parameters in [
            &resource_heap_root[..],
            &sampler_heap_root[..],
            &both_heap_roots[..],
            &constants_then_heap[..],
        ] {
            host.destroy_root_signature(
                host.create_root_signature(&RootSignatureDesc::new(parameters))?,
            );
        }
        for (what, parameters) in [
            ("two resource heap roots", &two_resource_heap_roots[..]),
            ("two sampler heap roots", &two_sampler_heap_roots[..]),
        ] {
            refusals.push((
                what,
                host.create_root_signature(&RootSignatureDesc::new(parameters)),
                duplicate.clone(),
            ));
        }
        let extended_heap_root =
            host.create_root_signature_ex(&RootSignatureDescEx::new(&resource_heap_root));
        if host.features().extended_samplers {
            host.destroy_root_signature(extended_heap_root?);
        } else {
            refusals.push((
                "a heap root in an extended signature",
                extended_heap_root,
                GpuError::Unsupported("extended samplers"),
            ));
        }
        let signature_refusals = refusals.len();
        for (what, result, expected) in refusals {
            refused(what, result, expected)?;
        }
        ensure!(
            host.features().descriptor_heap_roots,
            "Features::descriptor_heap_roots is false although VH1 implements it"
        );
        {
            let resource_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                8,
            ))?;
            let other_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::UnorderedAccessView,
                8,
            ))?;
            let sampler_heap =
                host.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 4))?;
            let list = host.create_command_list(CommandListKind::Compute)?;
            host.begin_command_list(list)?;
            for (what, heaps) in [
                ("an empty heap set", &[][..]),
                ("a resource heap", &[resource_heap][..]),
                ("a sampler heap", &[sampler_heap][..]),
                ("one heap of each kind", &[sampler_heap, other_heap][..]),
            ] {
                host.set_descriptor_heaps(list, heaps)
                    .map_err(|error| anyhow!("set_descriptor_heaps with {what}: {error:?}"))?;
            }
            for (what, heaps) in [
                ("two resource-class heaps", &[resource_heap, other_heap][..]),
                (
                    "a sampler and two others",
                    &[sampler_heap, resource_heap, other_heap][..],
                ),
            ] {
                refused(
                    &format!("set_descriptor_heaps with {what}"),
                    host.set_descriptor_heaps(list, heaps),
                    GpuError::InvalidArgument("descriptor heaps of one kind"),
                )?;
            }
            host.end_command_list(list)?;
            host.destroy_command_list(list);
            host.destroy_descriptor_heap(sampler_heap);
            host.destroy_descriptor_heap(other_heap);
            host.destroy_descriptor_heap(resource_heap);
        }

        // Pipelines: a hand-written compute module and graphics pair on the
        // demo signature, an emitted module on `[Constants { 4 }]`.
        fn compute_desc(root_signature: RootSignatureId, words: &[u32]) -> ComputePipelineDesc<'_> {
            ComputePipelineDesc::new(
                root_signature,
                ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(words), "main"),
            )
        }
        let compute_words = module(Stage::Compute, &demo_members, false);
        let compute = host.create_compute_pipeline(&compute_desc(demo, &compute_words))?;
        let code: Vec<u8> = 0xBF81_0000u32.to_le_bytes().to_vec(); // s_endpgm
        let program = gfx10_spv::ir::build(&code, false, 1)?;
        let io = gfx10_spv::io::Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let emitted_words = gfx10_spv::spirv::emit_compute(&program, &io, 4, [1, 1, 1])?.words;
        let emitted =
            host.create_compute_pipeline(&compute_desc(emitted_signature, &emitted_words))?;
        let vertex_words = module(Stage::Vertex, &demo_members, false);
        let textured_words = module(Stage::Fragment, &demo_members, true);
        let plain_words = module(Stage::Fragment, &demo_members, false);
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets =
            [RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(BlendState::alpha())];
        let graphics_desc = |fragment| GraphicsPipelineDesc {
            root_signature: demo,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vertex_words),
                "main",
            ),
            fragment: ShaderDesc::new(ShaderStage::Fragment, fragment, "main"),
            vertices: &vertices,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        // The fragment stage declares RFC 0005's set 0 where the device has
        // the texture set; elsewhere that is refused by name.
        let (graphics, set_zero) = match host
            .create_graphics_pipeline(&graphics_desc(ShaderCode::Spirv(&textured_words)))
        {
            Ok(graphics) => (graphics, "set 0"),
            Err(GpuError::Unsupported("texture binding features")) if boot.is_none() => (
                host.create_graphics_pipeline(&graphics_desc(ShaderCode::Spirv(&plain_words)))?,
                "no texture set",
            ),
            Err(error) => return Err(anyhow!("graphics pipeline: {error:?}")),
        };
        let boot_words = module(Stage::Compute, &boot_members, false);
        let boot_pipeline = match boot {
            Some(boot) => Some(host.create_compute_pipeline(&compute_desc(boot, &boot_words))?),
            None => None,
        };

        // A signature destroyed after its pipeline: the pipeline lives on,
        // but a list cannot bind it.
        let doomed_signature =
            host.create_root_signature(&RootSignatureDesc::new(&emitted_parameters))?;
        let orphan =
            host.create_compute_pipeline(&compute_desc(doomed_signature, &emitted_words))?;
        host.destroy_root_signature(doomed_signature);

        let dxil: &[u8] = b"DXBC";
        let refusals = [
            (
                "a DXIL stage",
                host.create_compute_pipeline(&ComputePipelineDesc::new(
                    demo,
                    ShaderDesc::new(ShaderStage::Compute, ShaderCode::Dxil(dxil), "main"),
                )),
                GpuError::Unsupported("dxil shader on VkHost"),
            ),
            (
                "an empty module",
                host.create_compute_pipeline(&compute_desc(demo, &[])),
                GpuError::InvalidArgument("empty shader"),
            ),
            (
                "a module translated for another signature",
                host.create_compute_pipeline(&compute_desc(demo, &emitted_words)),
                GpuError::InvalidArgument("shader root fields do not match the root signature"),
            ),
            (
                "the address probe's u64 field",
                host.create_compute_pipeline(&compute_desc(
                    emitted_signature,
                    &gfx10_spv::spirv::emit_address_probe().words,
                )),
                GpuError::InvalidArgument("shader root fields do not match the root signature"),
            ),
            (
                "an entry point the module lacks",
                host.create_compute_pipeline(&ComputePipelineDesc::new(
                    demo,
                    ShaderDesc::new(
                        ShaderStage::Compute,
                        ShaderCode::Spirv(&compute_words),
                        "cs",
                    ),
                )),
                GpuError::InvalidArgument("shader entry point"),
            ),
            (
                "a destroyed signature",
                host.create_compute_pipeline(&compute_desc(doomed_signature, &emitted_words)),
                GpuError::InvalidHandle,
            ),
            (
                "a vertex module in the compute stage",
                host.create_compute_pipeline(&compute_desc(demo, &vertex_words)),
                GpuError::InvalidArgument("shader entry point"),
            ),
        ];
        let mut pipeline_refusals = refusals.len();
        for (what, result, expected) in refusals {
            refused(what, result, expected)?;
        }
        let graphics_refusals = [
            (
                "swapped stages",
                host.create_graphics_pipeline(&GraphicsPipelineDesc {
                    vertex: graphics_desc(ShaderCode::Spirv(&plain_words)).fragment,
                    ..graphics_desc(ShaderCode::Spirv(&plain_words))
                }),
                GpuError::InvalidArgument("graphics pipeline stages"),
            ),
            (
                "a DXIL fragment stage",
                host.create_graphics_pipeline(&graphics_desc(ShaderCode::Dxil(dxil))),
                GpuError::Unsupported("dxil shader on VkHost"),
            ),
            (
                "a depth format as a render target",
                host.create_graphics_pipeline(&GraphicsPipelineDesc {
                    render_targets: &[RenderTargetState::new(Format::D32Float)],
                    ..graphics_desc(ShaderCode::Spirv(&plain_words))
                }),
                GpuError::Unsupported("render target format"),
            ),
            (
                "two attributes at one location",
                host.create_graphics_pipeline(&GraphicsPipelineDesc {
                    vertices: &[vertices[0], vertices[0]],
                    ..graphics_desc(ShaderCode::Spirv(&plain_words))
                }),
                GpuError::InvalidArgument("duplicate vertex location"),
            ),
        ];
        pipeline_refusals += graphics_refusals.len();
        for (what, result, expected) in graphics_refusals {
            refused(what, result, expected)?;
        }

        // A root UAV's window: a device buffer's address and size.
        let target = host.create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))?;
        let address = host.buffer_address(target)?;
        let uav = |parameter, address, size| RootDescriptor {
            parameter,
            address,
            size,
        };
        // (#177) A real heap, never written, so the boot table's shape rows
        // pass and its heap rows refuse it.
        let heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))?;

        // Compute: bind, constants, the V#, then the boot signature's table
        // and a second signature, which zeroes the block.
        let compute_list = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(compute_list)?;
        let mut binding_refusals = vec![
            (
                "constants before a pipeline",
                host.set_root_constants(compute_list, RootConstants::new(0, &[1])),
                GpuError::InvalidArgument("root binding without a pipeline"),
            ),
            (
                "a graphics pipeline on a compute list",
                host.bind_graphics_pipeline(compute_list, graphics),
                GpuError::InvalidArgument("command list kind does not allow this"),
            ),
            (
                "a pipeline whose signature was destroyed",
                host.bind_compute_pipeline(compute_list, orphan),
                GpuError::InvalidHandle,
            ),
        ];
        host.bind_compute_pipeline(compute_list, compute)?;
        host.set_root_constants(compute_list, RootConstants::new(0, &[7, 9]))?;
        host.set_root_descriptor(compute_list, uav(1, address, 256))?;
        binding_refusals.extend([
            (
                "three constants into two",
                host.set_root_constants(compute_list, RootConstants::new(0, &[1, 2, 3])),
                GpuError::InvalidArgument("root constants exceed the signature"),
            ),
            (
                "constants into the UAV",
                host.set_root_constants(compute_list, RootConstants::new(1, &[1])),
                GpuError::InvalidArgument("root parameter kind mismatch"),
            ),
            (
                "a parameter past the signature",
                host.set_root_constants(compute_list, RootConstants::new(2, &[1])),
                GpuError::InvalidArgument("root parameter does not exist"),
            ),
            (
                "an unaligned root UAV",
                host.set_root_descriptor(compute_list, uav(1, address + 2, 16)),
                GpuError::InvalidArgument("root descriptor alignment"),
            ),
            (
                "an empty root UAV",
                host.set_root_descriptor(compute_list, uav(1, address, 0)),
                GpuError::InvalidArgument("empty root descriptor"),
            ),
            (
                "a root UAV above 48 bits",
                host.set_root_descriptor(compute_list, uav(1, 1 << 48, 16)),
                GpuError::Unsupported("buffer address above 48 bits"),
            ),
            (
                "a table into the UAV",
                host.set_descriptor_table(
                    compute_list,
                    DescriptorTable::new(1, &[DescriptorRange::new(heap, 0, 4)]),
                ),
                GpuError::InvalidArgument("root parameter kind mismatch"),
            ),
            (
                "a dispatch of no groups",
                host.dispatch(compute_list, DispatchArgs::new(1, 0, 1)),
                GpuError::InvalidArgument("zero dispatch"),
            ),
        ]);
        let table_check = if let Some(boot_pipeline) = boot_pipeline {
            host.bind_compute_pipeline(compute_list, boot_pipeline)?;
            host.set_root_constants(compute_list, RootConstants::new(0, &[1, 2, 3, 4]))?;
            host.set_root_descriptor(compute_list, uav(1, address, 64))?;
            binding_refusals.extend([
                (
                    "a table of the wrong shape",
                    host.set_descriptor_table(
                        compute_list,
                        DescriptorTable::new(2, &[DescriptorRange::new(heap, 0, 3)]),
                    ),
                    GpuError::InvalidArgument("descriptor table does not match the signature"),
                ),
                (
                    "a matching table over unwritten slots",
                    host.set_descriptor_table(
                        compute_list,
                        DescriptorTable::new(2, &[DescriptorRange::new(heap, 0, 4)]),
                    ),
                    GpuError::InvalidArgument("descriptor range is not written"),
                ),
                (
                    "a dispatch whose signature has an unbound table",
                    host.dispatch(compute_list, DispatchArgs::new(1, 1, 1)),
                    GpuError::InvalidArgument("descriptor table is not bound"),
                ),
            ]);
            "boot b1/s1 signature bound, table shape and unwritten range refused"
        } else {
            "no texture set: boot signature refused by name"
        };
        host.bind_compute_pipeline(compute_list, emitted)?;
        host.set_root_constants(compute_list, RootConstants::new(0, &[1, 2, 3, 4]))?;
        host.end_command_list(compute_list)?;

        // Graphics: the same block through the graphics bind point.
        let graphics_list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(graphics_list)?;
        binding_refusals.push((
            "a compute pipeline on a graphics list",
            host.bind_compute_pipeline(graphics_list, compute),
            GpuError::InvalidArgument("command list kind does not allow this"),
        ));
        host.bind_graphics_pipeline(graphics_list, graphics)?;
        host.set_root_constants(graphics_list, RootConstants::new(0, &[3]))?;
        host.set_root_descriptor(graphics_list, uav(1, address + 64, 128))?;
        host.end_command_list(graphics_list)?;

        let copy_list = host.create_command_list(CommandListKind::Copy)?;
        host.begin_command_list(copy_list)?;
        binding_refusals.push((
            "a root binding on a copy list",
            host.set_root_constants(copy_list, RootConstants::new(0, &[1])),
            GpuError::InvalidArgument("command list kind does not allow this"),
        ));
        host.end_command_list(copy_list)?;
        let binding_count = binding_refusals.len();
        for (what, result, expected) in binding_refusals {
            refused(what, result, expected)?;
        }

        let fence = host.create_fence(0)?;
        host.submit(
            &SubmitDesc::new(&[compute_list, graphics_list, copy_list]).signalling(fence, 1),
        )?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        // A destroyed pipeline invalidates the recording that bound it, and
        // its id stays dead.
        host.begin_command_list(compute_list)?;
        host.bind_compute_pipeline(compute_list, compute)?;
        host.destroy_compute_pipeline(compute);
        refused(
            "constants after the bound pipeline's destroy",
            host.set_root_constants(compute_list, RootConstants::new(0, &[1])),
            GpuError::InvalidHandle,
        )?;
        host.reset_command_list(compute_list)?;
        host.begin_command_list(compute_list)?;
        refused(
            "a destroyed pipeline",
            host.bind_compute_pipeline(compute_list, compute),
            GpuError::InvalidHandle,
        )?;
        host.end_command_list(compute_list)?;

        host.wait_idle()?;
        for list in [compute_list, graphics_list, copy_list] {
            host.destroy_command_list(list);
        }
        host.destroy_fence(fence);
        host.destroy_buffer(target);
        host.destroy_descriptor_heap(heap);
        host.destroy_graphics_pipeline(graphics);
        host.destroy_compute_pipeline(emitted);
        host.destroy_compute_pipeline(orphan);
        if let Some(boot_pipeline) = boot_pipeline {
            host.destroy_compute_pipeline(boot_pipeline);
        }
        if let Some(boot) = boot {
            host.destroy_root_signature(boot);
        }
        host.destroy_root_signature(emitted_signature);
        host.destroy_root_signature(demo);
        refused(
            "a pipeline on a destroyed signature",
            host.create_compute_pipeline(&compute_desc(demo, &compute_words)),
            GpuError::InvalidHandle,
        )?;
        Ok(format!(
            "root signatures [C2, UAV] 8 dwords + [C4] + boot 14 dwords | compute (hand-written, emitted) + graphics ({set_zero}) pipelines created and bound on device | root constants + V# pushed, {table_check} | {signature_refusals} signature, {pipeline_refusals} pipeline, {binding_count} binding refusals | stale pipeline/signature rejected | heap roots: 4 signature shapes accepted, 2 duplicates and 2 heap pairs refused, descriptor_heap_roots=true"
        ))
    }

    /// The side of #161's render target, in pixels.
    const SIDE: u32 = 16;

    /// #161's CPU model of the graphics list: each pixel's RGBA8 colour and
    /// D32 depth after a clear to `clear` and depth 0.75, a triangle at 0.5
    /// in `red`, a covering triangle at 0.25 in `green` through two scissors,
    /// an indexed quad at 0.625 in `blue` behind both, and a clear load of
    /// `yellow` bounded by a 4x4 render area. Coverage is exact: no edge
    /// passes a pixel centre except the quad's inner diagonal, which one of
    /// its two triangles covers either way.
    fn rendered(x: u32, y: u32, colours: [[u8; 4]; 5]) -> ([u8; 4], f32) {
        let [clear, red, green, blue, yellow] = colours;
        let inside = |x0: u32, y0: u32, w: u32, h: u32| {
            (x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y)
        };
        let (mut colour, mut depth) = (clear, 0.75f32);
        // The triangle (0, 0), (16, 0), (0, 15): 15x + 16y < 240 at the
        // pixel centre.
        if 15 * (2 * x + 1) + 16 * (2 * y + 1) < 480 {
            (colour, depth) = (red, 0.5);
        }
        // The scissors (10, 10, 4, 3) and (-4, 14, 6, 2), clamped at x = 0.
        if inside(10, 10, 4, 3) || inside(0, 14, 2, 2) {
            (colour, depth) = (green, 0.25);
        }
        // `LessEqual`: the quad passes only where nothing nearer was drawn.
        if inside(4, 6, 8, 8) && 0.625 <= depth {
            (colour, depth) = (blue, 0.625);
        }
        if inside(12, 12, 4, 4) {
            colour = yellow;
        }
        (colour, depth)
    }

    /// #161: clears, render passes, viewports, scissors, vertex and index
    /// buffers, draws and a dispatch reading root constants and a root SRV
    /// and writing a root UAV, through the trait object only. Returns the
    /// output line's fragment.
    fn draws(host: &dyn HostGpu, physical: &Physical) -> Result<String> {
        use gantry_host_api::command::{
            ColorAttachment, DepthAttachment, DispatchArgs, DrawIndexedArgs, IndexBufferView,
            IndexFormat, LoadOp, Rect, RenderPassDesc, RootConstants, RootDescriptor, ScissorRect,
            StoreOp, VertexBufferView, Viewport,
        };
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
            RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage, VertexElement, VertexFormat,
        };
        use spirv::Member;
        use ResourceState::{Common, CopyDest, CopySource, DepthStencilWrite, RenderTarget};
        use TextureAspect::{Color, Depth};

        const WRONG_KIND: GpuError =
            GpuError::InvalidArgument("command list kind does not allow this");
        let colours = [
            [16, 32, 48, 255],
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        let [clear, red, green, blue, yellow] = colours;
        // k/255 in f32 converts back to exactly k.
        let unorm = |rgba: [u8; 4]| rgba.map(|channel| f32::from(channel) / 255.0);
        let bits = |rgba: [u8; 4]| unorm(rgba).map(f32::to_bits);
        let constants = |value: u32| RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: value,
        };

        // Graphics: `[Constants { 4 }]`, the colour as float bits.
        let colour_parameters = [constants(4)];
        let colour_signature =
            host.create_root_signature(&RootSignatureDesc::new(&colour_parameters))?;
        let colour_members: [Member; 4] = [(0, 1), (4, 1), (8, 1), (12, 1)];
        let vertex_words = spirv::position(&colour_members);
        let fragment_words = spirv::constant_colour(&colour_members);
        let textured_words = spirv::module(spirv::Stage::Fragment, &colour_members, true);
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        let graphics_desc = |fragment| GraphicsPipelineDesc {
            root_signature: colour_signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vertex_words),
                "main",
            ),
            fragment: ShaderDesc::new(ShaderStage::Fragment, fragment, "main"),
            vertices: &vertices,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: Some(Format::D32Float),
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        let pipeline =
            host.create_graphics_pipeline(&graphics_desc(ShaderCode::Spirv(&fragment_words)))?;
        let textured = match host
            .create_graphics_pipeline(&graphics_desc(ShaderCode::Spirv(&textured_words)))
        {
            Ok(textured) => Some(textured),
            Err(GpuError::Unsupported("texture binding features")) => None,
            Err(error) => return Err(anyhow!("textured pipeline: {error:?}")),
        };

        // Compute: `[Constants { 2 }, Srv, Uav]`, 12 dwords.
        let compute_parameters = [
            constants(2),
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let compute_signature =
            host.create_root_signature(&RootSignatureDesc::new(&compute_parameters))?;
        let compute_words = spirv::root_views();
        let compute = host.create_compute_pipeline(&ComputePipelineDesc::new(
            compute_signature,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&compute_words),
                "main",
            ),
        ))?;

        // The target, its depth plane, each in its attachment state.
        let target = host.create_texture(
            &TextureDesc::texture_2d(
                SIDE,
                SIDE,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(RenderTarget),
        )?;
        let depth = host.create_texture(
            &TextureDesc::texture_2d(
                SIDE,
                SIDE,
                Format::D32Float,
                TextureUsage {
                    depth_stencil: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(DepthStencilWrite),
        )?;
        let target_view =
            host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
        let depth_view =
            host.create_texture_view(&TextureViewDesc::level_zero(depth, Format::D32Float))?;
        let spare_view =
            host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
        // (#184) A 4x4 target and D32 plane that only the clears inside a pass
        // touch, so the CPU model of the main target below is unchanged.
        let small = |render_target, depth_stencil| TextureUsage {
            render_target,
            depth_stencil,
            copy_source: true,
            ..TextureUsage::NONE
        };
        let small_target = host.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, small(true, false))
                .starting_in(RenderTarget),
        )?;
        let small_depth = host.create_texture(
            &TextureDesc::texture_2d(4, 4, Format::D32Float, small(false, true))
                .starting_in(DepthStencilWrite),
        )?;
        let small_target_view = host.create_texture_view(&TextureViewDesc::level_zero(
            small_target,
            Format::R8G8B8A8Unorm,
        ))?;
        let small_depth_view =
            host.create_texture_view(&TextureViewDesc::level_zero(small_depth, Format::D32Float))?;
        let small_readback = host.create_buffer(
            &BufferDesc::new(128, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        fill(host, small_readback, &[0xee; 128])?;

        // Vertices in NDC, `y = -1` the top row: pixel p is p / 8 - 1.
        let corner = |x: f32, y: f32, z: f32| [x / 8.0 - 1.0, y / 8.0 - 1.0, z];
        let positions: [[f32; 3]; 12] = [
            corner(0.0, 0.0, 0.5),
            corner(16.0, 0.0, 0.5),
            corner(0.0, 15.0, 0.5),
            [-1.0, -1.0, 0.25],
            [3.0, -1.0, 0.25],
            [-1.0, 3.0, 0.25],
            // Skipped by the indexed draw's base vertex.
            [9.0; 3],
            [9.0; 3],
            corner(4.0, 6.0, 0.625),
            corner(12.0, 6.0, 0.625),
            corner(4.0, 14.0, 0.625),
            corner(12.0, 14.0, 0.625),
        ];
        let vertex_bytes: Vec<u8> = positions
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let vertex_size = vertex_bytes.len() as u64;
        let vertex_buffer = host.create_buffer(
            &BufferDesc::new(vertex_size, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
        )?;
        fill(host, vertex_buffer, &vertex_bytes)?;
        // Nine indices in a 20-byte buffer; the quad is the last six.
        let indices: [u16; 10] = [7, 7, 7, 0, 1, 2, 2, 1, 3, 0];
        let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_buffer = host.create_buffer(
            &BufferDesc::new(index_bytes.len() as u64, BufferUsage::INDEX)
                .in_memory(MemoryClass::Upload),
        )?;
        fill(host, index_buffer, &index_bytes)?;
        let index_view = IndexBufferView::whole(index_buffer, 18, IndexFormat::Uint16);
        let staging = BufferDesc::new(2048, BufferUsage::STAGING);
        let readback = host.create_buffer(&staging.in_memory(MemoryClass::Readback))?;
        fill(host, readback, &[0xee; 2048])?;

        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        host.clear_render_target(list, target_view, unorm(clear))?;
        host.clear_depth_stencil(list, depth_view, 0.75, 0)?;
        let loaded = [ColorAttachment::load(target_view)];
        let depth_load = DepthAttachment {
            view: depth_view,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::Store,
            stencil_load: LoadOp::DontCare,
            stencil_store: StoreOp::Discard,
            clear_depth: 0.0,
            clear_stencil: 0,
            read_only: false,
            stencil_read_only: None,
        };
        let pass = RenderPassDesc::color(&loaded).with_depth(depth_load);
        let depth_as_colour = [ColorAttachment::load(depth_view)];
        let mut refusals = vec![
            (
                "a draw outside a pass",
                host.draw(list, DrawArgs::new(3)),
                GpuError::InvalidArgument("draw needs an active render pass"),
            ),
            (
                "a clearing read-only depth attachment",
                host.begin_render_pass(
                    list,
                    &RenderPassDesc::color(&loaded).with_depth(DepthAttachment {
                        depth_load: gantry_host_api::command::LoadOp::Clear,
                        ..DepthAttachment::read_only(depth_view)
                    }),
                ),
                GpuError::InvalidArgument("read-only depth attachment cannot clear"),
            ),
            (
                "a render area one pixel past the target",
                host.begin_render_pass(list, &pass.in_area(Rect::new(8, 8, 9, 8))),
                GpuError::OutOfRange,
            ),
            (
                "an empty render area",
                host.begin_render_pass(list, &pass.in_area(Rect::new(0, 0, 0, 4))),
                GpuError::InvalidArgument("empty render area"),
            ),
            (
                "a depth view as a colour attachment",
                host.begin_render_pass(list, &RenderPassDesc::color(&depth_as_colour)),
                GpuError::InvalidArgument("colour attachment view is not colour"),
            ),
            (
                "an end with no pass",
                host.end_render_pass(list),
                GpuError::InvalidArgument("no render pass is active"),
            ),
            (
                "a dispatch on a graphics list",
                host.dispatch(list, DispatchArgs::new(1, 1, 1)),
                WRONG_KIND,
            ),
        ];
        host.begin_render_pass(list, &pass)?;
        let colour_rows = rows(
            readback,
            0,
            4 * SIDE,
            at(target, Color, 0, 0, 0, 0),
            Extent3::texture_2d(SIDE, SIDE),
        );
        refusals.extend([
            (
                "a second pass",
                host.begin_render_pass(list, &pass),
                GpuError::InvalidArgument("render pass already active"),
            ),
            (
                "a copy inside the pass",
                host.copy_texture_to_buffer(list, &colour_rows),
                GpuError::InvalidArgument("transfer inside a render pass"),
            ),
            (
                "a barrier inside the pass",
                host.barriers(
                    list,
                    &[Barrier::texture(
                        target,
                        SubresourceRange::single(Color),
                        RenderTarget,
                        CopySource,
                    )],
                ),
                GpuError::Unsupported("barrier inside a render pass"),
            ),
            // (#184) A clear inside a pass is `vkCmdClearAttachments` on the
            // pass's own instance, so it names one of the pass's attachments.
            (
                "a colour clear of a view the pass does not attach",
                host.clear_render_target(list, small_target_view, unorm(red)),
                GpuError::Unsupported("clear of a view the pass does not attach"),
            ),
            (
                "a depth clear of a view the pass does not attach",
                host.clear_depth_stencil(list, small_depth_view, 0.5, 0),
                GpuError::Unsupported("clear of a view the pass does not attach"),
            ),
            (
                "a draw with no pipeline",
                host.draw(list, DrawArgs::new(3)),
                GpuError::InvalidArgument("draw needs a bound pipeline"),
            ),
            (
                "an end with the pass open",
                host.end_command_list(list),
                GpuError::InvalidArgument("render pass is still open"),
            ),
        ]);
        host.bind_graphics_pipeline(list, pipeline)?;
        host.set_root_constants(list, RootConstants::new(0, &bits(red)))?;
        let side = SIDE as f32;
        let full = ScissorRect::new(0, 0, SIDE, SIDE);
        refusals.extend([
            (
                "a draw with no viewport",
                host.draw(list, DrawArgs::new(3)),
                GpuError::Unsupported("draw without a viewport and scissor"),
            ),
            (
                "an empty viewport",
                host.set_viewports(list, &[Viewport::new(0.0, 0.0, 0.0, side)]),
                GpuError::InvalidArgument("empty viewport"),
            ),
            (
                "a viewport depth past 1",
                host.set_viewports(
                    list,
                    &[Viewport {
                        max_depth: 2.0,
                        ..Viewport::new(0.0, 0.0, side, side)
                    }],
                ),
                GpuError::Unsupported("viewport depth range"),
            ),
            (
                "an empty scissor",
                host.set_scissors(list, &[ScissorRect::new(0, 0, 0, 1)]),
                GpuError::InvalidArgument("empty scissor"),
            ),
        ]);
        host.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        refusals.push((
            "a draw with no scissor",
            host.draw(list, DrawArgs::new(3)),
            GpuError::Unsupported("draw without a viewport and scissor"),
        ));
        host.set_scissors(list, &[full])?;
        let vertex_view = VertexBufferView {
            buffer: vertex_buffer,
            offset: 0,
            stride: 12,
            size: vertex_size,
        };
        refusals.extend([
            (
                "a draw with no vertex buffer",
                host.draw(list, DrawArgs::new(3)),
                GpuError::InvalidArgument("draw reads an unbound vertex buffer slot"),
            ),
            (
                "a zero stride",
                host.set_vertex_buffers(
                    list,
                    0,
                    &[VertexBufferView {
                        stride: 0,
                        ..vertex_view
                    }],
                ),
                GpuError::OutOfRange,
            ),
            (
                "a vertex window one byte past the buffer",
                host.set_vertex_buffers(
                    list,
                    0,
                    &[VertexBufferView {
                        size: vertex_size + 1,
                        ..vertex_view
                    }],
                ),
                GpuError::OutOfRange,
            ),
            (
                "a slot past the device's",
                host.set_vertex_buffers(list, physical.max_vertex_bindings, &[vertex_view]),
                GpuError::OutOfRange,
            ),
            (
                "an index buffer as vertices",
                host.set_vertex_buffers(
                    list,
                    0,
                    &[VertexBufferView {
                        buffer: index_buffer,
                        ..vertex_view
                    }],
                ),
                GpuError::InvalidArgument("vertex buffer is missing vertex usage"),
            ),
        ]);
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                stride: 8,
                ..vertex_view
            }],
        )?;
        refusals.push((
            "a stride below the position's 12 bytes",
            host.draw(list, DrawArgs::new(3)),
            GpuError::Unsupported("vertex stride below the attributes"),
        ));
        // Every fetch must land on a 4-byte component: an offset of 1 and a
        // stride of 13 are refused before the draw records.
        for view in [
            VertexBufferView {
                offset: 1,
                size: vertex_size - 1,
                ..vertex_view
            },
            VertexBufferView {
                stride: 13,
                ..vertex_view
            },
        ] {
            host.set_vertex_buffers(list, 0, &[view])?;
            refusals.push((
                "a vertex fetch off its component alignment",
                host.draw(list, DrawArgs::new(3)),
                GpuError::Unsupported("vertex fetch alignment"),
            ));
        }
        // No view binds nothing, even from the last slot a u32 names.
        host.set_vertex_buffers(list, u32::MAX, &[])?;
        host.set_vertex_buffers(list, 0, &[vertex_view])?;
        refusals.push((
            "a draw of no vertices",
            host.draw(list, DrawArgs::new(0)),
            GpuError::InvalidArgument("zero draw"),
        ));
        let texture_set = match textured {
            Some(textured) => {
                // (#168) A draw through RFC 0005's set binds the host's set
                // first, which the validation layer checks at the draw.
                // Vertices 5-7 end on the two skipped `[9; 3]`, a degenerate
                // triangle with no fragments, so the CPU model is unchanged.
                host.bind_graphics_pipeline(list, textured)?;
                host.draw(
                    list,
                    DrawArgs {
                        first_vertex: 5,
                        ..DrawArgs::new(3)
                    },
                )?;
                // The same signature: the shadow keeps the colour.
                host.bind_graphics_pipeline(list, pipeline)?;
                "set-0 draw bound the texture set"
            }
            None => "no texture set",
        };
        // The triangle, then the covering triangle through two scissors.
        host.draw(list, DrawArgs::new(3))?;
        host.set_root_constants(list, RootConstants::new(0, &bits(green)))?;
        let covering = DrawArgs {
            first_vertex: 3,
            ..DrawArgs::new(3)
        };
        host.set_scissors(list, &[ScissorRect::new(10, 10, 4, 3)])?;
        host.draw(list, covering)?;
        host.set_scissors(list, &[ScissorRect::new(-4, 14, 6, 2)])?;
        host.draw(list, covering)?;
        host.set_scissors(list, &[full])?;
        // The indexed quad: indices 3..9 of the view, base vertex 8.
        host.set_root_constants(list, RootConstants::new(0, &bits(blue)))?;
        let quad = DrawIndexedArgs {
            first_index: 3,
            base_vertex: 8,
            ..DrawIndexedArgs::new(6)
        };
        refusals.extend([
            (
                "an indexed draw with no index buffer",
                host.draw_indexed(list, quad),
                GpuError::InvalidArgument("no index buffer bound"),
            ),
            (
                "an unaligned index offset",
                host.set_index_buffer(
                    list,
                    IndexBufferView {
                        offset: 1,
                        ..index_view
                    },
                ),
                GpuError::InvalidArgument("index buffer offset is not aligned"),
            ),
        ]);
        // A buffer destroyed after it is bound: the draw that would read it
        // is refused, and the list never recorded it.
        let doomed = host.create_buffer(
            &BufferDesc::new(64, BufferUsage::INDEX).in_memory(MemoryClass::Upload),
        )?;
        host.set_index_buffer(
            list,
            IndexBufferView::whole(doomed, 64, IndexFormat::Uint16),
        )?;
        host.destroy_buffer(doomed);
        refusals.push((
            "an indexed draw from a destroyed buffer",
            host.draw_indexed(list, quad),
            GpuError::InvalidHandle,
        ));
        host.set_index_buffer(list, index_view)?;
        refusals.extend([
            (
                "an indexed draw one index past the view",
                host.draw_indexed(
                    list,
                    DrawIndexedArgs {
                        first_index: 4,
                        ..quad
                    },
                ),
                GpuError::InvalidArgument("indexed draw exceeds the bound index buffer"),
            ),
            (
                "an indexed draw of no indices",
                host.draw_indexed(
                    list,
                    DrawIndexedArgs {
                        index_count: 0,
                        ..quad
                    },
                ),
                GpuError::InvalidArgument("zero indexed draw"),
            ),
        ]);
        // Ends exactly at the view's last index.
        host.draw_indexed(list, quad)?;
        host.end_render_pass(list)?;
        // A clear load bounded by a 4x4 render area, and no draw.
        let cleared = [ColorAttachment::clear(target_view, unorm(yellow))];
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&cleared).in_area(Rect::new(12, 12, 4, 4)),
        )?;
        refusals.extend([
            (
                "a draw whose pipeline has a depth plane the pass lacks",
                host.draw(list, DrawArgs::new(3)),
                GpuError::InvalidArgument("draw attachments do not match the pipeline"),
            ),
            // (#184) The pass renders 4x4 pixels of a 16x16 view: a clear of
            // the view would leave its other pixels uncleared.
            (
                "a clear of a view larger than the render area",
                host.clear_render_target(list, target_view, unorm(red)),
                GpuError::Unsupported("clear larger than the render area"),
            ),
        ]);
        host.end_render_pass(list)?;
        // (#184) Clears inside a pass: the pass's clear load paints red and
        // depth 1, then two colour clears and a depth clear run on the same
        // rendering instance, in order, so the target ends blue and the plane
        // at 0.25.
        let small_colors = [ColorAttachment::clear(small_target_view, unorm(red))];
        host.begin_render_pass(
            list,
            &RenderPassDesc::color(&small_colors)
                .with_depth(DepthAttachment::clear(small_depth_view, 1.0)),
        )?;
        host.clear_render_target(list, small_target_view, unorm(green))?;
        host.clear_render_target(list, small_target_view, unorm(blue))?;
        host.clear_depth_stencil(list, small_depth_view, 0.25, 0)?;
        host.end_render_pass(list)?;
        host.barriers(
            list,
            &[
                Barrier::texture(
                    target,
                    SubresourceRange::single(Color),
                    RenderTarget,
                    CopySource,
                ),
                Barrier::texture(
                    depth,
                    SubresourceRange::single(Depth),
                    DepthStencilWrite,
                    CopySource,
                ),
                Barrier::texture(
                    small_target,
                    SubresourceRange::single(Color),
                    RenderTarget,
                    CopySource,
                ),
                Barrier::texture(
                    small_depth,
                    SubresourceRange::single(Depth),
                    DepthStencilWrite,
                    CopySource,
                ),
                Barrier::buffer(readback, Common, CopyDest),
                Barrier::buffer(small_readback, Common, CopyDest),
            ],
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(
                small_readback,
                0,
                16,
                at(small_target, Color, 0, 0, 0, 0),
                Extent3::texture_2d(4, 4),
            ),
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(
                small_readback,
                64,
                16,
                at(small_depth, Depth, 0, 0, 0, 0),
                Extent3::texture_2d(4, 4),
            ),
        )?;
        host.copy_texture_to_buffer(list, &colour_rows)?;
        host.copy_texture_to_buffer(
            list,
            &rows(
                readback,
                1024,
                4 * SIDE,
                at(depth, Depth, 0, 0, 0, 0),
                Extent3::texture_2d(SIDE, SIDE),
            ),
        )?;
        host.end_command_list(list)?;

        // The dispatch: `out[i] = in[i] * 5 + 7 + 1024` over 256 lanes.
        const LANES: u32 = 256;
        let bytes = 4 * u64::from(LANES);
        let (scale, bias) = (5u32, 7u32);
        let input: Vec<u32> = (0..LANES)
            .map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0x5A5A_0000)
            .collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|word| word.to_le_bytes()).collect();
        let srv = host.create_buffer(
            &BufferDesc::new(
                bytes,
                BufferUsage {
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        fill(host, srv, &input_bytes)?;
        let uav = host.create_buffer(&BufferDesc::new(
            bytes,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let results = host.create_buffer(
            &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        let compute_list = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(compute_list)?;
        refusals.extend([
            (
                "a dispatch with no pipeline",
                host.dispatch(compute_list, DispatchArgs::new(1, 1, 1)),
                GpuError::InvalidArgument("dispatch needs a bound pipeline"),
            ),
            (
                "a draw on a compute list",
                host.draw(compute_list, DrawArgs::new(3)),
                WRONG_KIND,
            ),
            (
                "a pass on a compute list",
                host.begin_render_pass(compute_list, &pass),
                WRONG_KIND,
            ),
        ]);
        host.bind_compute_pipeline(compute_list, compute)?;
        host.set_root_constants(compute_list, RootConstants::new(0, &[scale, bias]))?;
        let view = |parameter, buffer| -> Result<RootDescriptor> {
            Ok(RootDescriptor {
                parameter,
                address: host.buffer_address(buffer)?,
                size: bytes,
            })
        };
        host.set_root_descriptor(compute_list, view(1, srv)?)?;
        host.set_root_descriptor(compute_list, view(2, uav)?)?;
        let [_, _, max_z] = physical.max_dispatch;
        if max_z < u32::MAX {
            refusals.push((
                "groups past the device's",
                host.dispatch(compute_list, DispatchArgs::new(1, 1, max_z + 1)),
                GpuError::Unsupported("dispatch group count"),
            ));
        }
        host.barriers(
            compute_list,
            &[
                Barrier::buffer(uav, Common, ResourceState::UnorderedAccess),
                Barrier::buffer(results, Common, CopyDest),
            ],
        )?;
        host.dispatch(compute_list, DispatchArgs::new(LANES / 64, 1, 1))?;
        host.barriers(
            compute_list,
            &[Barrier::buffer(
                uav,
                ResourceState::UnorderedAccess,
                CopySource,
            )],
        )?;
        host.copy_buffer(
            compute_list,
            &BufferCopy::new(BufferRange::new(uav, 0, bytes), results, 0),
        )?;
        host.end_command_list(compute_list)?;
        let refusal_count = refusals.len();
        for (what, result, expected) in refusals {
            refused(what, result, expected)?;
        }

        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[list, compute_list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let mut want = vec![0u8; 2048];
        let (mut triangle, mut quad_pixels) = (0, 0);
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (colour, depth) = rendered(x, y, colours);
                triangle += usize::from(colour == red);
                quad_pixels += usize::from(colour == blue);
                let at = 4 * (SIDE * y + x) as usize;
                want[at..at + 4].copy_from_slice(&colour);
                want[1024 + at..1024 + at + 4].copy_from_slice(&depth.to_le_bytes());
            }
        }
        let got = read(host, readback, 2048)?;
        ensure!(
            got[..1024] == want[..1024],
            "colour readback mismatch at pixel {:?}",
            first_difference(&got[..1024], &want[..1024]).map(|byte| byte / 4)
        );
        ensure!(
            got[1024..] == want[1024..],
            "depth readback mismatch at pixel {:?}",
            first_difference(&got[1024..], &want[1024..]).map(|byte| byte / 4)
        );
        let want_results: Vec<u8> = input
            .iter()
            .map(|word| {
                word.wrapping_mul(scale)
                    .wrapping_add(bias)
                    .wrapping_add(bytes as u32)
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        let got_results = read(host, results, bytes)?;
        ensure!(
            got_results == want_results,
            "dispatch readback mismatch at lane {:?}",
            first_difference(&got_results, &want_results).map(|byte| byte / 4)
        );
        // (#184) The last clear of each plane won, over the pass's clear load.
        let want_small: Vec<u8> = (0..16)
            .flat_map(|_| blue)
            .chain((0..16).flat_map(|_| 0.25f32.to_le_bytes()))
            .collect();
        let got_small = read(host, small_readback, 128)?;
        ensure!(
            got_small == want_small,
            "in-pass clear readback mismatch at byte {:?}",
            first_difference(&got_small, &want_small)
        );

        // A view destroyed after a recorded clear invalidates the recording.
        let doomed_list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(doomed_list)?;
        host.clear_render_target(doomed_list, spare_view, unorm(clear))?;
        host.destroy_texture_view(spare_view);
        refused(
            "end after the cleared view's destroy",
            host.end_command_list(doomed_list),
            GpuError::InvalidHandle,
        )?;
        host.reset_command_list(doomed_list)?;

        host.destroy_command_list(doomed_list);
        host.destroy_command_list(compute_list);
        host.destroy_command_list(list);
        host.destroy_fence(fence);
        for buffer in [
            results,
            uav,
            srv,
            readback,
            small_readback,
            index_buffer,
            vertex_buffer,
        ] {
            host.destroy_buffer(buffer);
        }
        host.destroy_texture_view(small_depth_view);
        host.destroy_texture_view(small_target_view);
        host.destroy_texture(small_depth);
        host.destroy_texture(small_target);
        host.destroy_texture_view(depth_view);
        host.destroy_texture_view(target_view);
        host.destroy_texture(depth);
        host.destroy_texture(target);
        host.destroy_compute_pipeline(compute);
        if let Some(textured) = textured {
            host.destroy_graphics_pipeline(textured);
        }
        host.destroy_graphics_pipeline(pipeline);
        host.destroy_root_signature(compute_signature);
        host.destroy_root_signature(colour_signature);
        Ok(format!(
            "clear + triangle ({triangle} px) + 2 scissored draws (one clamped at x = 0) + indexed quad ({quad_pixels} px, last index) behind them + 4x4 clear load, {SIDE}x{SIDE} RGBA8 + D32 exact | 2 colour + 1 depth clears inside a pass, 4x4 RGBA8 + D32 exact | dispatch {LANES} lanes from root constants + SRV V# into root UAV exact | {texture_set} | stale view rejected | {refusal_count} draw refusals"
        ))
    }

    /// #231: real GPU draw + pixel readback verifying normalized (`Unorm8x4`,
    /// `Unorm8x2`, `Snorm16x4`, `Unorm10_10_10_2`), half-float (`Float16x2`,
    /// `Float16x4`), and signed integer (`Sint32x2`, `Sint16x2`) vertex
    /// attributes, including a 2-byte-aligned stride and buffer view offset.
    fn vertex_formats(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::command::{
            ColorAttachment, DrawArgs, RenderPassDesc, ScissorRect, VertexBufferView, Viewport,
        };
        use gantry_host_api::pipeline::{
            DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
            RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, VertexElement, VertexFormat,
        };
        use spirv::Member;
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget};
        use TextureAspect::Color;

        let signature = host.create_root_signature(&RootSignatureDesc::new(&[]))?;
        let members: [Member; 1] = [(0, 1)];
        let frag_words = spirv::passthrough_colour(&members);
        let vs_pass = spirv::vertex_float_attr(&members, false);
        let vs_snorm = spirv::vertex_float_attr(&members, true);
        let vs_sint = spirv::vertex_sint_attrs(&members);

        let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        let make_pipeline = |vs: &[u32], elements: &[VertexElement]| {
            host.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: signature,
                vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(vs), "main"),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(&frag_words),
                    "main",
                ),
                vertices: elements,
                topology: PrimitiveTopology::TriangleList,
                render_targets: &targets,
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })
        };

        let p_unorm8x4 = make_pipeline(
            &vs_pass,
            &[
                VertexElement::new(0, 0, 0, VertexFormat::Float16x2),
                VertexElement::new(1, 0, 4, VertexFormat::Unorm8x4),
            ],
        )?;
        let p_float16x4 = make_pipeline(
            &vs_pass,
            &[
                VertexElement::new(0, 0, 0, VertexFormat::Float16x2),
                VertexElement::new(1, 0, 4, VertexFormat::Float16x4),
            ],
        )?;
        let p_unorm10 = make_pipeline(
            &vs_pass,
            &[
                VertexElement::new(0, 0, 0, VertexFormat::Float16x2),
                VertexElement::new(1, 0, 4, VertexFormat::Unorm10_10_10_2),
            ],
        )?;
        let p_unorm8x2 = make_pipeline(
            &vs_pass,
            &[
                VertexElement::new(0, 0, 0, VertexFormat::Float16x2),
                VertexElement::new(1, 0, 4, VertexFormat::Unorm8x2),
            ],
        )?;
        let p_snorm16x4 = make_pipeline(
            &vs_snorm,
            &[
                VertexElement::new(0, 0, 0, VertexFormat::Float16x2),
                VertexElement::new(1, 0, 4, VertexFormat::Snorm16x4),
            ],
        )?;
        let p_sint = make_pipeline(
            &vs_sint,
            &[
                VertexElement::new(0, 0, 0, VertexFormat::Float16x2),
                VertexElement::new(1, 0, 4, VertexFormat::Sint32x2),
                VertexElement::new(2, 0, 12, VertexFormat::Sint16x2),
            ],
        )?;

        // IEEE-754 binary16 coordinates for a full-target triangle: -1.0, 3.0.
        fn push_tri(stride: u32, mut emit: impl FnMut(&mut Vec<u8>)) -> Vec<u8> {
            const F16_NEG1: u16 = 0xBC00;
            const F16_POS3: u16 = 0x4200;
            const TRI: [[u16; 2]; 3] = [
                [F16_NEG1, F16_NEG1],
                [F16_POS3, F16_NEG1],
                [F16_NEG1, F16_POS3],
            ];
            let mut bytes = Vec::with_capacity(3 * stride as usize);
            for [x, y] in TRI {
                bytes.extend_from_slice(&x.to_le_bytes());
                bytes.extend_from_slice(&y.to_le_bytes());
                emit(&mut bytes);
            }
            bytes
        }

        let mut vb_data = Vec::new();
        let mut ranges: Vec<(u64, u64, u32)> = Vec::new();
        let mut add_vertices = |extra_pad: u64, stride: u32, chunk: Vec<u8>| {
            vb_data.resize(vb_data.len() + extra_pad as usize, 0);
            let offset = vb_data.len() as u64;
            let size = chunk.len() as u64;
            vb_data.extend_from_slice(&chunk);
            ranges.push((offset, size, stride));
        };

        // 0: Float16x2 + Unorm8x4 -> [51, 102, 170, 255]
        add_vertices(
            0,
            8,
            push_tri(8, |b| b.extend_from_slice(&[51, 102, 170, 255])),
        );
        // 1: Float16x2 + Float16x4 ([0.2, 0.4, 0.6, 0.8]) -> [51, 102, 153, 204]
        add_vertices(
            0,
            12,
            push_tri(12, |b| {
                for h in [0x3266u16, 0x3666, 0x38CD, 0x3A66] {
                    b.extend_from_slice(&h.to_le_bytes());
                }
            }),
        );
        // 2: Float16x2 + Unorm10_10_10_2 (R=682, G=341, B=1023, A=1) -> [170, 85, 255, 85]
        let packed_1010102: u32 = 682 | (341 << 10) | (1023 << 20) | (1 << 30);
        add_vertices(
            0,
            8,
            push_tri(8, |b| b.extend_from_slice(&packed_1010102.to_le_bytes())),
        );
        // 3: Float16x2 + Unorm8x2 at 2-byte offset and stride 6 -> [51, 204, 0, 255]
        add_vertices(2, 6, push_tri(6, |b| b.extend_from_slice(&[51, 204])));
        // 4: Float16x2 + Snorm16x4 ([-32767, -21845, 10922, 32767]) -> [255, 170, 85, 255]
        add_vertices(
            2,
            12,
            push_tri(12, |b| {
                for s in [-32767i16, -21845, 10922, 32767] {
                    b.extend_from_slice(&s.to_le_bytes());
                }
            }),
        );
        // 5: Float16x2 + Sint32x2 (-70000, 140000) + Sint16x2 (-300, 420) -> [100, 120, 255, 255]
        add_vertices(
            2,
            16,
            push_tri(16, |b| {
                b.extend_from_slice(&(-70_000i32).to_le_bytes());
                b.extend_from_slice(&(140_000i32).to_le_bytes());
                b.extend_from_slice(&(-300i16).to_le_bytes());
                b.extend_from_slice(&(420i16).to_le_bytes());
            }),
        );

        let vertex_buffer = host.create_buffer(
            &BufferDesc::new(vb_data.len() as u64, BufferUsage::VERTEX)
                .in_memory(MemoryClass::Upload),
        )?;
        fill(host, vertex_buffer, &vb_data)?;

        let cases = [
            ("Unorm8x4", p_unorm8x4, [51u8, 102, 170, 255]),
            ("Float16x4", p_float16x4, [51u8, 102, 153, 204]),
            ("Unorm10_10_10_2", p_unorm10, [170u8, 85, 255, 85]),
            ("Unorm8x2(s6,o+2)", p_unorm8x2, [51u8, 204, 0, 255]),
            ("Snorm16x4", p_snorm16x4, [255u8, 170, 85, 255]),
            ("Sint32x2+Sint16x2", p_sint, [100u8, 120, 255, 255]),
        ];

        let width = cases.len() as u32;
        let target = host.create_texture(
            &TextureDesc::texture_2d(
                width,
                1,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(RenderTarget),
        )?;
        let target_view =
            host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
        let row_bytes = u64::from(width) * 4;
        let readback = host.create_buffer(
            &BufferDesc::new(row_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        fill(host, readback, &vec![0xee; row_bytes as usize])?;

        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        let clear = [ColorAttachment::clear(target_view, [0.0, 0.0, 0.0, 0.0])];
        host.begin_render_pass(list, &RenderPassDesc::color(&clear))?;
        host.set_viewports(list, &[Viewport::new(0.0, 0.0, width as f32, 1.0)])?;
        for (x, (_, pipeline, _)) in cases.iter().enumerate() {
            let (offset, size, stride) = ranges[x];
            host.bind_graphics_pipeline(list, *pipeline)?;
            host.set_scissors(list, &[ScissorRect::new(x as i32, 0, 1, 1)])?;
            host.set_vertex_buffers(
                list,
                0,
                &[VertexBufferView {
                    buffer: vertex_buffer,
                    offset,
                    stride,
                    size,
                }],
            )?;
            host.draw(list, DrawArgs::new(3))?;
        }
        host.end_render_pass(list)?;
        host.barriers(
            list,
            &[
                Barrier::texture(
                    target,
                    SubresourceRange::single(Color),
                    RenderTarget,
                    CopySource,
                ),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(
                readback,
                0,
                row_bytes as u32,
                at(target, Color, 0, 0, 0, 0),
                Extent3::texture_2d(width, 1),
            ),
        )?;
        host.end_command_list(list)?;

        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let got = read(host, readback, row_bytes)?;
        for (x, (name, _, expected)) in cases.iter().enumerate() {
            let pixel = &got[x * 4..(x + 1) * 4];
            ensure!(
                pixel == expected,
                "vertex format {name} (px {x}): got {pixel:?}, expected {expected:?}"
            );
        }

        host.destroy_fence(fence);
        host.destroy_command_list(list);
        host.destroy_buffer(readback);
        host.destroy_buffer(vertex_buffer);
        host.destroy_texture_view(target_view);
        host.destroy_texture(target);
        for (_, pipeline, _) in cases {
            host.destroy_graphics_pipeline(pipeline);
        }
        host.destroy_root_signature(signature);

        Ok("vertex formats: 6 RGBA8 draws exact (Unorm8x4 [51, 102, 170, 255], Float16x4 [51, 102, 153, 204], Unorm10_10_10_2 [170, 85, 255, 85], Unorm8x2 [51, 204, 0, 255], Snorm16x4 [255, 170, 85, 255], Sint32x2+Sint16x2 [100, 120, 255, 255])".to_string())
    }

    /// The source and clear colours of the RGBA8 rows below: `255 = 15 * 17`,
    /// so fractions with denominator 15 and 17 multiply to exact integers in
    /// `0..=255` with no rounding ambiguity.
    const ROW_DST: [u8; 4] = [51, 102, 204, 85]; // [3/15, 6/15, 12/15, 5/15]
    const ROW_SRC: [u8; 4] = [170, 85, 34, 135]; // [10/15, 5/15, 2/15, 9/17]

    /// One pixel per case: an `R8G8B8A8Unorm` target cleared to `ROW_DST`, one
    /// draw of the constant colour `ROW_SRC` per case through that case's
    /// render-target state, each confined to its own pixel by a scissor, read
    /// back and compared with the case's exact bytes.
    fn rgba8_row(
        host: &dyn HostGpu,
        what: &str,
        cases: &[(&str, RenderTargetState, [u8; 4])],
    ) -> Result<()> {
        use gantry_host_api::command::{
            ColorAttachment, DrawArgs, RenderPassDesc, RootConstants, ScissorRect,
            VertexBufferView, Viewport,
        };
        use gantry_host_api::pipeline::{
            DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RootParameter,
            RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, VertexElement, VertexFormat,
        };
        use spirv::Member;
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget};
        use TextureAspect::Color;

        let unorm = |rgba: [u8; 4]| rgba.map(|c| f32::from(c) / 255.0);
        let bits = |rgba: [u8; 4]| unorm(rgba).map(f32::to_bits);
        let (dst, src) = (ROW_DST, ROW_SRC);

        let params = [RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];
        let signature = host.create_root_signature(&RootSignatureDesc::new(&params))?;
        let members: [Member; 4] = [(0, 1), (4, 1), (8, 1), (12, 1)];
        let vertex_words = spirv::position(&members);
        let fragment_words = spirv::constant_colour(&members);
        let vertices = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];

        let mut pipelines = Vec::with_capacity(cases.len());
        for &(_, state, _) in cases {
            let targets = [state];
            pipelines.push(host.create_graphics_pipeline(&GraphicsPipelineDesc {
                root_signature: signature,
                vertex: ShaderDesc::new(
                    ShaderStage::Vertex,
                    ShaderCode::Spirv(&vertex_words),
                    "main",
                ),
                fragment: ShaderDesc::new(
                    ShaderStage::Fragment,
                    ShaderCode::Spirv(&fragment_words),
                    "main",
                ),
                vertices: &vertices,
                topology: PrimitiveTopology::TriangleList,
                render_targets: &targets,
                depth_format: None,
                depth: DepthState::disabled(),
                raster: RasterState::default(),
                sample_count: 1,
            })?);
        }

        let width = cases.len() as u32;
        let target = host.create_texture(
            &TextureDesc::texture_2d(
                width,
                1,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(RenderTarget),
        )?;
        let target_view =
            host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;

        let positions: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]];
        let vertex_bytes: Vec<u8> = positions
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let vertex_size = vertex_bytes.len() as u64;
        let vertex_buffer = host.create_buffer(
            &BufferDesc::new(vertex_size, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
        )?;
        fill(host, vertex_buffer, &vertex_bytes)?;

        let row_bytes = u64::from(width) * 4;
        let readback = host.create_buffer(
            &BufferDesc::new(row_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        fill(host, readback, &vec![0xee; row_bytes as usize])?;

        let list = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list)?;
        let clear = [ColorAttachment::clear(target_view, unorm(dst))];
        host.begin_render_pass(list, &RenderPassDesc::color(&clear))?;
        host.set_viewports(list, &[Viewport::new(0.0, 0.0, width as f32, 1.0)])?;
        host.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vertex_buffer,
                offset: 0,
                stride: 12,
                size: vertex_size,
            }],
        )?;
        for (x, &pipeline) in pipelines.iter().enumerate() {
            host.bind_graphics_pipeline(list, pipeline)?;
            host.set_root_constants(list, RootConstants::new(0, &bits(src)))?;
            host.set_scissors(list, &[ScissorRect::new(x as i32, 0, 1, 1)])?;
            host.draw(list, DrawArgs::new(3))?;
        }
        host.end_render_pass(list)?;
        host.barriers(
            list,
            &[
                Barrier::texture(
                    target,
                    SubresourceRange::single(Color),
                    RenderTarget,
                    CopySource,
                ),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        host.copy_texture_to_buffer(
            list,
            &rows(
                readback,
                0,
                row_bytes as u32,
                at(target, Color, 0, 0, 0, 0),
                Extent3::texture_2d(width, 1),
            ),
        )?;
        host.end_command_list(list)?;

        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let got = read(host, readback, row_bytes)?;
        for (x, (name, _, expected)) in cases.iter().enumerate() {
            let pixel = &got[x * 4..(x + 1) * 4];
            ensure!(
                pixel == expected,
                "{what} {name} (px {x}): got {pixel:?}, expected {expected:?}"
            );
        }

        host.destroy_fence(fence);
        host.destroy_command_list(list);
        host.destroy_buffer(readback);
        host.destroy_buffer(vertex_buffer);
        host.destroy_texture_view(target_view);
        host.destroy_texture(target);
        for pipeline in pipelines {
            host.destroy_graphics_pipeline(pipeline);
        }
        host.destroy_root_signature(signature);

        Ok(())
    }

    /// #227: separate colour and alpha blend equations on an RGBA8 target,
    /// read back and verified against exact 8-bit arithmetic. Each case picks
    /// an alpha equation whose result differs from applying the colour equation
    /// to alpha.
    fn separate_alpha_blends(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::pipeline::{BlendFactor, BlendOp, BlendState};

        let cases: [(&str, BlendState, [u8; 4]); 4] = [
            (
                "over+alpha_over",
                BlendState::separate(
                    BlendFactor::SrcAlpha,
                    BlendFactor::OneMinusSrcAlpha,
                    BlendOp::Add,
                    BlendFactor::One,
                    BlendFactor::OneMinusSrcAlpha,
                    BlendOp::Add,
                ),
                // A: 9/17 + (5/15)*(8/17) = 175/255 (colour-only would give 111)
                [114, 93, 114, 175],
            ),
            (
                "over+keep_dst_alpha",
                BlendState::separate(
                    BlendFactor::SrcAlpha,
                    BlendFactor::OneMinusSrcAlpha,
                    BlendOp::Add,
                    BlendFactor::Zero,
                    BlendFactor::One,
                    BlendOp::Add,
                ),
                // A: 0*As + 1*Ad = 85 (colour-only would give 111)
                [114, 93, 114, 85],
            ),
            (
                "replace_rgb+sub_alpha",
                BlendState::separate(
                    BlendFactor::One,
                    BlendFactor::Zero,
                    BlendOp::Add,
                    BlendFactor::One,
                    BlendFactor::One,
                    BlendOp::Subtract,
                ),
                // A: As - Ad = 135 - 85 = 50 (Add would give 220; One/Zero gives 135)
                [170, 85, 34, 50],
            ),
            (
                "keep_dst_rgb+mul_alpha",
                BlendState::separate(
                    BlendFactor::Zero,
                    BlendFactor::One,
                    BlendOp::Add,
                    BlendFactor::DstColor,
                    BlendFactor::Zero,
                    BlendOp::Add,
                ),
                // A: As * Ad = (9/17)*(5/15) = 45/255 (Zero/One would give 85)
                [51, 102, 204, 45],
            ),
        ];

        let cases = cases.map(|(name, blend, expected)| {
            (
                name,
                RenderTargetState::new(Format::R8G8B8A8Unorm).with_blend(blend),
                expected,
            )
        });
        rgba8_row(host, "separate alpha blend", &cases)?;
        Ok(format!(
            "separate alpha blend: 4 RGBA8 cases exact ([114, 93, 114, 175], [114, 93, 114, 85], [170, 85, 34, 50], [51, 102, 204, 45])"
        ))
    }

    /// #331: colour write masks on an RGBA8 target pre-cleared to `ROW_DST`.
    /// A channel outside the mask keeps the clear colour, an empty mask writes
    /// nothing, the full mask is the control, and the mask gates the blended
    /// result (a blend into the colour channels leaves the masked-out alpha,
    /// a blend into alpha only leaves the colour). Read back exactly.
    fn color_write_masks(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::pipeline::{BlendFactor, BlendOp, BlendState, ColorWriteMask as M};

        let rgba8 = RenderTargetState::new(Format::R8G8B8A8Unorm);
        // Colour over, alpha `As + Ad * (1 - As)`: 135/255 + (85/255) * (120/255)
        // = 175/255, where the colour equation on alpha would give 111.
        let over = BlendState::separate(
            BlendFactor::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
            BlendFactor::One,
            BlendFactor::OneMinusSrcAlpha,
            BlendOp::Add,
        );
        // dst [51, 102, 204, 85], src [170, 85, 34, 135]; src over dst is
        // [114, 93, 114] in colour.
        let cases: [(&str, RenderTargetState, [u8; 4]); 8] = [
            ("all (control)", rgba8, [170, 85, 34, 135]),
            ("none", rgba8.with_write_mask(M::NONE), [51, 102, 204, 85]),
            (
                "red+blue",
                rgba8.with_write_mask(M::RED | M::BLUE),
                [170, 102, 34, 85],
            ),
            ("green", rgba8.with_write_mask(M::GREEN), [51, 85, 204, 85]),
            (
                "alpha",
                rgba8.with_write_mask(M::ALPHA),
                [51, 102, 204, 135],
            ),
            (
                "rgb",
                rgba8.with_write_mask(M::RED | M::GREEN | M::BLUE),
                [170, 85, 34, 85],
            ),
            (
                "over, rgb",
                rgba8
                    .with_blend(over)
                    .with_write_mask(M::RED | M::GREEN | M::BLUE),
                [114, 93, 114, 85],
            ),
            (
                "over, alpha",
                rgba8.with_blend(over).with_write_mask(M::ALPHA),
                [51, 102, 204, 175],
            ),
        ];
        rgba8_row(host, "write mask", &cases)?;
        Ok("write masks: 8 RGBA8 cases exact on a pre-cleared target (all, none, red+blue, green, alpha, rgb, and a blend into rgb only and into alpha only)".to_string())
    }

    /// #189 (V6a, RFC 0010 section 9.2): global barriers, through the trait
    /// object only. Returns the output line's fragment.
    ///
    /// Both readbacks order a hazard, so synchronization validation is the
    /// negative half: the unbarriered form is never recorded.
    fn global_barriers(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::command::{
            ColorAttachment, DispatchArgs, RenderPassDesc, RootConstants, RootDescriptor,
        };
        use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage,
        };
        use ResourceState::{Common, CopyDest, CopySource, RenderTarget, UnorderedAccess};

        const LANES: u32 = 256;
        const WRONG_KIND: GpuError =
            GpuError::InvalidArgument("command list kind does not allow this");
        const OUTSIDE: GpuError =
            GpuError::InvalidArgument("global barrier access outside its stages");
        const IN_PASS: GpuError = GpuError::Unsupported("barrier inside a render pass");
        let bytes = 4 * u64::from(LANES);
        let (scale, bias) = (3u32, 11u32);

        // RFC 0008's `[Constants { 2 }, Srv, Uav]` with #161's compute stage:
        // `out[i] = in[i] * c0 + c1 + srv.size` over 256 lanes.
        let parameters = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
        let words = spirv::root_views();
        let pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))?;
        let model = |input: &[u32]| -> Vec<u8> {
            input
                .iter()
                .map(|word| {
                    word.wrapping_mul(scale)
                        .wrapping_add(bias)
                        .wrapping_add(bytes as u32)
                })
                .flat_map(u32::to_le_bytes)
                .collect()
        };
        let words_of = |seed: u32| -> Vec<u32> {
            (0..LANES)
                .map(|i| i.wrapping_mul(0x9E37_79B9) ^ seed)
                .collect()
        };
        let as_bytes = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let upload = BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Upload);
        let readback =
            BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback);
        let uav_usage = BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        };
        let view = |parameter, buffer| -> Result<RootDescriptor> {
            Ok(RootDescriptor {
                parameter,
                address: host.buffer_address(buffer)?,
                size: bytes,
            })
        };
        // The scopes the two orders need: a dispatch's write to a copy's
        // read, and a copy's write to the dispatch that follows.
        let uav_to_copy = GlobalBarrier::new(
            SyncStages::COMPUTE_SHADING,
            MemoryAccess::SHADER_WRITE,
            SyncStages::COPY,
            MemoryAccess::COPY_READ,
        );

        // (1) A dispatch writes a root UAV, `uav_to_copy` orders it before a
        // copy to a readback buffer.
        let input_a = words_of(0xC3C3_0000);
        let source_a = host.create_buffer(
            &BufferDesc::new(
                bytes,
                BufferUsage {
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        fill(host, source_a, &as_bytes(&input_a))?;
        let uav_a = host.create_buffer(&BufferDesc::new(bytes, uav_usage))?;
        let results_a = host.create_buffer(&readback)?;
        // A copy that never ran cannot pass the compare.
        fill(host, results_a, &[0xee; 4 * LANES as usize])?;
        let list_a = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list_a)?;
        host.bind_compute_pipeline(list_a, pipeline)?;
        host.set_root_constants(list_a, RootConstants::new(0, &[scale, bias]))?;
        host.set_root_descriptor(list_a, view(1, source_a)?)?;
        host.set_root_descriptor(list_a, view(2, uav_a)?)?;
        host.barriers(
            list_a,
            &[
                Barrier::buffer(uav_a, Common, UnorderedAccess),
                Barrier::buffer(results_a, Common, CopyDest),
            ],
        )?;
        host.dispatch(list_a, DispatchArgs::new(LANES / 64, 1, 1))?;
        host.global_barriers(list_a, &[uav_to_copy])?;
        host.copy_buffer(
            list_a,
            &BufferCopy::new(BufferRange::new(uav_a, 0, bytes), results_a, 0),
        )?;
        host.end_command_list(list_a)?;

        // (2) A copy, `FULL`, then a dispatch that reads the copy's
        // destination through a root SRV and writes a root UAV; the UAV is
        // ordered before its readback copy by `uav_to_copy` again.
        let input_b = words_of(0x3C3C_0000);
        let staging_b = host.create_buffer(&upload)?;
        fill(host, staging_b, &as_bytes(&input_b))?;
        let copied_b = host.create_buffer(&BufferDesc::new(
            bytes,
            BufferUsage {
                copy_dest: true,
                shader_read: true,
                ..BufferUsage::NONE
            },
        ))?;
        let uav_b = host.create_buffer(&BufferDesc::new(bytes, uav_usage))?;
        let results_b = host.create_buffer(&readback)?;
        fill(host, results_b, &[0xee; 4 * LANES as usize])?;
        let list_b = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list_b)?;
        host.barriers(
            list_b,
            &[
                Barrier::buffer(staging_b, Common, CopySource),
                Barrier::buffer(copied_b, Common, CopyDest),
                Barrier::buffer(uav_b, Common, UnorderedAccess),
                Barrier::buffer(results_b, Common, CopyDest),
            ],
        )?;
        host.copy_buffer(
            list_b,
            &BufferCopy::new(BufferRange::new(staging_b, 0, bytes), copied_b, 0),
        )?;
        host.global_barriers(list_b, &[GlobalBarrier::FULL])?;
        host.bind_compute_pipeline(list_b, pipeline)?;
        host.set_root_constants(list_b, RootConstants::new(0, &[scale, bias]))?;
        host.set_root_descriptor(list_b, view(1, copied_b)?)?;
        host.set_root_descriptor(list_b, view(2, uav_b)?)?;
        host.dispatch(list_b, DispatchArgs::new(LANES / 64, 1, 1))?;
        host.global_barriers(list_b, &[uav_to_copy])?;
        host.copy_buffer(
            list_b,
            &BufferCopy::new(BufferRange::new(uav_b, 0, bytes), results_b, 0),
        )?;
        host.end_command_list(list_b)?;

        // Recorded no-ops: an empty slice and elements with a `NONE` side
        // order nothing and record nothing, so the lists stay valid.
        let none_before = GlobalBarrier::new(
            SyncStages::NONE,
            MemoryAccess::NONE,
            SyncStages::ALL,
            MemoryAccess::ANY_READ,
        );
        let none_after = GlobalBarrier::new(
            SyncStages::ALL,
            MemoryAccess::ANY_WRITE,
            SyncStages::NONE,
            MemoryAccess::NONE,
        );
        let list_c = host.create_command_list(CommandListKind::Copy)?;
        let list_d = host.create_command_list(CommandListKind::Copy)?;
        let mut refusals = 0;
        let mut expect = |what: &str, result: GpuResult<()>, expected: GpuError| -> Result<()> {
            refusals += 1;
            refused(what, result, expected)
        };
        // Rows 1 and 2: a stale list, and one that is not recording.
        expect(
            "a global barrier on a list that is not recording",
            host.global_barriers(list_c, &[GlobalBarrier::FULL]),
            NOT_RECORDING,
        )?;
        expect(
            "an empty global barrier call on a list that is not recording",
            host.global_barriers(list_c, &[]),
            NOT_RECORDING,
        )?;
        host.destroy_command_list(list_d);
        expect(
            "a global barrier on a destroyed list",
            host.global_barriers(list_d, &[GlobalBarrier::FULL]),
            GpuError::InvalidHandle,
        )?;
        // Row 3: a non-empty slice inside an open render pass; the same call
        // with an empty slice, and the barrier after the pass, record.
        let target = host.create_texture(
            &TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(RenderTarget),
        )?;
        let target_view =
            host.create_texture_view(&TextureViewDesc::level_zero(target, Format::R8G8B8A8Unorm))?;
        let list_e = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(list_e)?;
        let colors = [ColorAttachment::clear(target_view, [0.0, 0.0, 0.0, 1.0])];
        host.begin_render_pass(list_e, &RenderPassDesc::color(&colors))?;
        expect(
            "a global barrier inside a render pass",
            host.global_barriers(list_e, &[GlobalBarrier::FULL]),
            IN_PASS,
        )?;
        expect(
            "a slice of no-ops inside a render pass",
            host.global_barriers(list_e, &[none_before]),
            IN_PASS,
        )?;
        host.global_barriers(list_e, &[])?;
        host.end_render_pass(list_e)?;
        // The render target's own scopes, once the pass has ended.
        host.global_barriers(
            list_e,
            &[GlobalBarrier::new(
                SyncStages::RENDER_TARGET,
                MemoryAccess::RENDER_TARGET_WRITE,
                SyncStages::PIXEL_SHADING | SyncStages::VERTEX_SHADING,
                MemoryAccess::SHADER_READ | MemoryAccess::CONSTANT_READ,
            )],
        )?;
        host.end_command_list(list_e)?;
        // Rows 5 and 6 on a copy list (the list-kind row) and on a compute
        // list; each leaves its list as it was.
        let copy_source = host.create_buffer(&upload)?;
        fill(host, copy_source, &as_bytes(&words_of(0x0F0F_0000)))?;
        let copy_target = host.create_buffer(&readback)?;
        fill(host, copy_target, &[0xee; 4 * LANES as usize])?;
        host.begin_command_list(list_c)?;
        expect(
            "a compute stage on a copy list",
            host.global_barriers(list_c, &[uav_to_copy]),
            WRONG_KIND,
        )?;
        expect(
            "a pixel stage after a copy-only barrier on a copy list",
            host.global_barriers(
                list_c,
                &[
                    GlobalBarrier::FULL,
                    GlobalBarrier::new(
                        SyncStages::COPY,
                        MemoryAccess::COPY_WRITE,
                        SyncStages::PIXEL_SHADING,
                        MemoryAccess::NONE,
                    ),
                ],
            ),
            WRONG_KIND,
        )?;
        expect(
            "a shader read with only copy stages on its side",
            host.global_barriers(
                list_c,
                &[GlobalBarrier::new(
                    SyncStages::COPY,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::COPY,
                    MemoryAccess::SHADER_READ,
                )],
            ),
            OUTSIDE,
        )?;
        expect(
            "an access with no stage on its side",
            host.global_barriers(
                list_c,
                &[GlobalBarrier::new(
                    SyncStages::NONE,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::COPY,
                    MemoryAccess::NONE,
                )],
            ),
            OUTSIDE,
        )?;
        // Two valid elements record one barrier call with two memory
        // barriers; the no-ops record nothing.
        host.global_barriers(list_c, &[])?;
        host.global_barriers(list_c, &[none_before, none_after])?;
        host.barriers(
            list_c,
            &[
                Barrier::buffer(copy_source, Common, CopySource),
                Barrier::buffer(copy_target, Common, CopyDest),
            ],
        )?;
        host.copy_buffer(
            list_c,
            &BufferCopy::new(BufferRange::new(copy_source, 0, bytes), copy_target, 0),
        )?;
        host.global_barriers(
            list_c,
            &[
                none_before,
                GlobalBarrier::new(
                    SyncStages::COPY,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::COPY,
                    MemoryAccess::COPY_READ | MemoryAccess::COPY_WRITE,
                ),
                GlobalBarrier::FULL,
            ],
        )?;
        host.end_command_list(list_c)?;
        let list_f = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list_f)?;
        expect(
            "a copy read on a compute-only after stage",
            host.global_barriers(
                list_f,
                &[GlobalBarrier::new(
                    SyncStages::COMPUTE_SHADING,
                    MemoryAccess::SHADER_WRITE,
                    SyncStages::COMPUTE_SHADING,
                    MemoryAccess::COPY_READ,
                )],
            ),
            OUTSIDE,
        )?;
        expect(
            "a pixel stage on a compute list",
            host.global_barriers(
                list_f,
                &[GlobalBarrier::new(
                    SyncStages::PIXEL_SHADING,
                    MemoryAccess::NONE,
                    SyncStages::ALL,
                    MemoryAccess::NONE,
                )],
            ),
            WRONG_KIND,
        )?;
        host.end_command_list(list_f)?;

        let fence = host.create_fence(0)?;
        host.submit(
            &SubmitDesc::new(&[list_a, list_b, list_c, list_e, list_f]).signalling(fence, 1),
        )?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        for (what, buffer, want) in [
            ("dispatch -> copy", results_a, model(&input_a)),
            ("copy -> FULL -> dispatch", results_b, model(&input_b)),
            (
                "copy listed with refusals and no-ops",
                copy_target,
                as_bytes(&words_of(0x0F0F_0000)),
            ),
        ] {
            let got = read(host, buffer, bytes)?;
            ensure!(
                got == want,
                "{what} readback mismatch at lane {:?}",
                first_difference(&got, &want).map(|byte| byte / 4)
            );
        }

        host.destroy_fence(fence);
        for list in [list_f, list_e, list_c, list_b, list_a] {
            host.destroy_command_list(list);
        }
        for buffer in [
            copy_target,
            copy_source,
            results_b,
            uav_b,
            copied_b,
            staging_b,
            results_a,
            uav_a,
            source_a,
        ] {
            host.destroy_buffer(buffer);
        }
        host.destroy_texture_view(target_view);
        host.destroy_texture(target);
        host.destroy_compute_pipeline(pipeline);
        host.destroy_root_signature(signature);
        Ok(format!(
            "global barriers: dispatch -> (COMPUTE_SHADING, SHADER_WRITE -> COPY, COPY_READ) -> copy and copy -> FULL -> dispatch (SRV -> UAV), {LANES} lanes each exact | no-ops and an empty slice record nothing | {refusals} refusals (list state, inside a pass, compute stage on a copy list, access outside its stages)"
        ))
    }

    /// #177: descriptor heaps in buffer memory and an RFC 0008 table read
    /// through them, through the trait object only. Returns the output
    /// line's fragment.
    fn heaps(host: &dyn HostGpu, max_sampler_anisotropy: f32) -> Result<String> {
        use gantry_host_api::command::{DescriptorTable, DispatchArgs, RootConstants};
        use gantry_host_api::descriptor::{
            AddressMode, BorderColor, BufferView, CompareOp, Descriptor, DescriptorCopy,
            DescriptorRange, Filter, SamplerBorder, SamplerDesc, SamplerDescEx, SamplerReduction,
        };
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage, TableRange,
        };
        use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};

        const SRV: DescriptorKind = DescriptorKind::ShaderResourceView;
        const UAV: DescriptorKind = DescriptorKind::UnorderedAccessView;
        /// The dispatch's lanes, one result dword each.
        const LANES: usize = 64;
        /// The record dwords lanes 0-23 copy after the results: SRV slots
        /// 1-3, from the SRV range's address.
        const DUMPED: usize = 24;
        /// RFC 0005 section 4.4's T# words 1-3 for a 4x4 view: `width - 1`'s
        /// low bits in word 1 [31:30], `height - 1` in word 2 [29:14] with
        /// `RESOURCE_LEVEL`, then identity `DST_SEL`, one level and `TYPE` 9.
        /// `FORMAT` is 0: VkHost builds the T# from the view.
        const T_SHARP_4X4: [u32; 3] = [3 << 30, (3 << 14) | (1 << 31), 0x9000_0FAC];
        let (scale, bias) = (3u32, 7u32);
        let max = host.features().max_descriptor_heap_size;
        let mut refusals: Vec<(&str, GpuResult<()>, GpuError)> = vec![
            (
                "an empty heap",
                host.create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 0))
                    .map(drop),
                GpuError::InvalidArgument("empty descriptor heap"),
            ),
            (
                "a heap past the limit",
                host.create_descriptor_heap(&DescriptorHeapDesc::new(SRV, max.saturating_add(1)))
                    .map(drop),
                GpuError::OutOfMemory,
            ),
        ];

        // The sources: a 128-byte window of 1000.., a 64-byte window at byte
        // 64 of 2000.. (its first dword is 2016), and a decoy that every
        // wrong address would name instead.
        let dwords = |first: u32, count: u32| -> Vec<u8> {
            (first..first + count).flat_map(u32::to_le_bytes).collect()
        };
        let input = |bytes| {
            BufferDesc::new(
                bytes,
                BufferUsage {
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload)
        };
        let first_source = host.create_buffer(&input(128))?;
        fill(host, first_source, &dwords(1000, 32))?;
        let second_source = host.create_buffer(&input(256))?;
        fill(host, second_source, &dwords(2000, 64))?;
        let decoy = host.create_buffer(&input(512))?;
        fill(host, decoy, &dwords(0xBAD0_0000, 128))?;
        let output_bytes = 512;
        let output = host.create_buffer(&BufferDesc::new(
            output_bytes,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let results = host.create_buffer(
            &BufferDesc::new(output_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        let first_at = host.buffer_address(first_source)?;
        let second_at = host.buffer_address(second_source)? + 64;
        let decoy_at = host.buffer_address(decoy)?;
        let output_at = host.buffer_address(output)?;
        let raw = |address, size| Descriptor::Buffer(BufferView::raw(address, size));

        // SRV slot 0 is a decoy, 1 a written V#, 2 a V# copied from a
        // staging heap; UAV slot 0 is a decoy, 1 the output.
        let views = host.create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 4))?;
        let staging = host.create_descriptor_heap(&DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 2)
        })?;
        let outputs = host.create_descriptor_heap(&DescriptorHeapDesc::new(UAV, 2))?;
        let holes = host.create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 2))?;
        host.write_descriptors(views, 0, &[raw(decoy_at, 128), raw(first_at, 128)])?;
        host.write_descriptors(staging, 0, &[raw(second_at, 64)])?;
        host.copy_descriptors(&[DescriptorCopy::new(
            DescriptorRange::new(views, 2, 1),
            DescriptorRange::new(staging, 0, 1),
        )])?;
        host.write_descriptors(
            outputs,
            0,
            &[raw(decoy_at, 512), raw(output_at, output_bytes)],
        )?;
        // SRV slot 3 is a T# where the device has RFC 0005's set, which the
        // dispatch copies out with the V#s; a decoy V# otherwise.
        let texture = host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                unordered_access: true,
                ..TextureUsage::NONE
            },
        ))?;
        let view =
            host.create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))?;
        let t_sharp = match host.write_descriptors(views, 3, &[Descriptor::Texture(view)]) {
            Ok(()) => true,
            Err(GpuError::Unsupported("texture binding features")) => {
                host.write_descriptors(views, 3, &[raw(decoy_at, 128)])?;
                false
            }
            Err(error) => return Err(anyhow!("texture descriptor: {error:?}")),
        };
        host.descriptors_written(DescriptorRange::new(views, 0, 4));
        host.descriptors_written(DescriptorRange::new(outputs, 0, 2));
        // Two S#s of one description share a slot; a copy shares it again.
        let samplers =
            host.create_descriptor_heap(&DescriptorHeapDesc::new(DescriptorKind::Sampler, 3))?;
        let linear = Descriptor::Sampler(SamplerDesc::linear_wrap());
        let sampled = match host.write_descriptors(samplers, 0, &[linear, linear]) {
            Ok(()) => {
                host.copy_descriptors(&[DescriptorCopy::new(
                    DescriptorRange::new(samplers, 2, 1),
                    DescriptorRange::new(samplers, 0, 1),
                )])?;
                let valid_aniso =
                    if max_sampler_anisotropy.is_finite() && max_sampler_anisotropy >= 2.0 {
                        Some((max_sampler_anisotropy.floor() as u32).min(4))
                    } else {
                        None
                    };
                let over_aniso =
                    if max_sampler_anisotropy.is_finite() && max_sampler_anisotropy >= 1024.0 {
                        (max_sampler_anisotropy.floor() as u32).saturating_add(1)
                    } else {
                        1024
                    };
                if let Some(aniso) = valid_aniso {
                    let aniso_sampler = SamplerDesc {
                        max_anisotropy: aniso,
                        ..SamplerDesc::linear_wrap()
                    };
                    host.write_descriptors(samplers, 1, &[Descriptor::Sampler(aniso_sampler)])?;
                }
                let border = SamplerDesc {
                    address_u: AddressMode::Border,
                    border_color: BorderColor::OpaqueWhite,
                    mip_filter: Filter::Nearest,
                    compare: Some(CompareOp::LessEqual),
                    ..SamplerDesc::linear_wrap()
                };
                host.write_descriptors(samplers, 1, &[Descriptor::Sampler(border)])?;
                let mirror_once = SamplerDesc {
                    address_v: AddressMode::MirrorOnce,
                    ..SamplerDesc::linear_wrap()
                };
                let zero_aniso = SamplerDesc {
                    max_anisotropy: 0,
                    ..SamplerDesc::linear_wrap()
                };
                let over_limit_aniso = SamplerDesc {
                    max_anisotropy: over_aniso,
                    ..SamplerDesc::linear_wrap()
                };
                if host.features().sampler_mirror_once {
                    host.write_descriptors(samplers, 1, &[Descriptor::Sampler(mirror_once)])?;
                } else {
                    refusals.push((
                        "a mirror-once sampler",
                        host.write_descriptors(samplers, 1, &[Descriptor::Sampler(mirror_once)]),
                        GpuError::Unsupported("sampler mirror once"),
                    ));
                }
                refusals.extend([
                    (
                        "a zero-anisotropy sampler",
                        host.write_descriptors(samplers, 1, &[Descriptor::Sampler(zero_aniso)]),
                        GpuError::Unsupported("sampler anisotropy"),
                    ),
                    (
                        "an over-limit anisotropic sampler",
                        host.write_descriptors(
                            samplers,
                            1,
                            &[Descriptor::Sampler(over_limit_aniso)],
                        ),
                        GpuError::Unsupported("sampler anisotropy"),
                    ),
                ]);
                // (RFC 0012 SX1) An extended sampler is an S# too: a legacy
                // description's extended form takes the same slot as the
                // legacy one, and a nearest-min, linear-mag sampler another.
                if host.features().extended_samplers {
                    let from_legacy = SamplerDescEx::from_legacy(&SamplerDesc::linear_wrap());
                    host.write_descriptors(samplers, 1, &[Descriptor::SamplerEx(from_legacy)])?;
                    let nearest_min = SamplerDescEx::default().with_min_filter(Filter::Nearest);
                    host.write_descriptors(samplers, 1, &[Descriptor::SamplerEx(nearest_min)])?;
                    // (RFC 0012 SX2) A min/max sampler follows
                    // `Features::sampler_reduction`.
                    let reduction_write = host.write_descriptors(
                        samplers,
                        1,
                        &[Descriptor::SamplerEx(
                            nearest_min.with_reduction(SamplerReduction::Max),
                        )],
                    );
                    if host.features().sampler_reduction {
                        reduction_write?;
                    } else {
                        refusals.push((
                            "a reduction sampler",
                            reduction_write,
                            GpuError::Unsupported("sampler reduction"),
                        ));
                    }
                    // (RFC 0012 SX3) A custom border colour follows
                    // `Features::sampler_custom_border_colors`.
                    let custom_write = host.write_descriptors(
                        samplers,
                        1,
                        &[Descriptor::SamplerEx(nearest_min.with_border(
                            SamplerBorder::custom_float([0.25, 0.5, 0.75, 0.125]),
                        ))],
                    );
                    if host.features().sampler_custom_border_colors {
                        custom_write?;
                    } else {
                        refusals.push((
                            "a custom border colour sampler",
                            custom_write,
                            GpuError::Unsupported("sampler custom border colour"),
                        ));
                    }
                    refusals.extend([(
                        "an extended sampler in an SRV heap",
                        host.write_descriptors(views, 1, &[Descriptor::SamplerEx(nearest_min)]),
                        GpuError::InvalidArgument("descriptor kind mismatch"),
                    )]);
                } else {
                    refusals.push((
                        "an extended sampler",
                        host.write_descriptors(
                            samplers,
                            1,
                            &[Descriptor::SamplerEx(SamplerDescEx::default())],
                        ),
                        GpuError::Unsupported("extended samplers"),
                    ));
                }
                "3 S#s on one sampler slot"
            }
            Err(GpuError::Unsupported("texture binding features")) => "no texture set: S# refused",
            Err(error) => return Err(anyhow!("sampler descriptor: {error:?}")),
        };

        let sampled_only_tex = host.create_texture(&TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage::SAMPLED,
        ))?;
        let sampled_only_view = host.create_texture_view(&TextureViewDesc::level_zero(
            sampled_only_tex,
            Format::R8G8B8A8Unorm,
        ))?;
        if t_sharp {
            // A view with both SAMPLED | STORAGE usage can also occupy a UAV
            // heap slot (`outputs[0]` is a decoy slot outside `table[1]`).
            host.write_descriptors(outputs, 0, &[Descriptor::Texture(view)])?;
        }
        // Every refusal is checked before anything changes: the readback
        // below proves the SRV records are still the ones written above.
        let dead_view =
            host.create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))?;
        host.destroy_texture_view(dead_view);
        let typed_bad_format = BufferView {
            format: Some(Format::Bc1Unorm),
            ..BufferView::raw(first_at, 128)
        };
        let typed_structured = BufferView {
            format: Some(Format::R32Float),
            ..BufferView::structured(first_at, 128, 16)
        };
        let copy = |dst, src| host.copy_descriptors(&[DescriptorCopy::new(dst, src)]);
        refusals.extend([
            (
                "a run past the heap",
                host.write_descriptors(views, 3, &[raw(first_at, 16), raw(first_at, 16)]),
                GpuError::OutOfRange,
            ),
            (
                "a sampler in an SRV heap",
                host.write_descriptors(views, 1, &[linear]),
                GpuError::InvalidArgument("descriptor kind mismatch"),
            ),
            (
                "a destroyed view",
                host.write_descriptors(views, 3, &[Descriptor::Texture(dead_view)]),
                GpuError::InvalidHandle,
            ),
            (
                "a structured view with non-multiple size",
                host.write_descriptors(
                    views,
                    1,
                    &[Descriptor::Buffer(BufferView::structured(
                        first_at, 129, 16,
                    ))],
                ),
                GpuError::InvalidArgument("structured buffer view size"),
            ),
            (
                "a structured view with a format",
                host.write_descriptors(views, 1, &[Descriptor::Buffer(typed_structured)]),
                GpuError::InvalidArgument("structured buffer view cannot have a format"),
            ),
            (
                "a structured view past 14-bit stride",
                host.write_descriptors(
                    views,
                    1,
                    &[Descriptor::Buffer(BufferView::structured(
                        first_at, 0x4000, 0x4000,
                    ))],
                ),
                GpuError::Unsupported("structured buffer stride"),
            ),
            (
                "a structured view past u32 records",
                host.write_descriptors(
                    views,
                    1,
                    &[Descriptor::Buffer(BufferView::structured(
                        // Use a low synthetic address so ASLR near 2^47 cannot
                        // trip `is_canonical_48bit_range` before the size check.
                        0x1000,
                        (u64::from(u32::MAX) + 1) * 16,
                        16,
                    ))],
                ),
                GpuError::Unsupported("buffer view size"),
            ),
            (
                "a typed view with a non-buffer format",
                host.write_descriptors(views, 1, &[Descriptor::Buffer(typed_bad_format)]),
                GpuError::Unsupported("typed buffer view format"),
            ),
            (
                "an unaligned view",
                host.write_descriptors(views, 1, &[raw(first_at + 2, 16)]),
                GpuError::InvalidArgument("buffer view alignment"),
            ),
            (
                "a view above 48 bits",
                host.write_descriptors(views, 1, &[raw(1 << 48, 16)]),
                GpuError::Unsupported("buffer address above 48 bits"),
            ),
            (
                "a view past u32 bytes",
                // Low synthetic address avoids ASLR tripping the 48-bit range check first.
                host.write_descriptors(views, 1, &[raw(0x1000, 1 << 32)]),
                GpuError::Unsupported("buffer view size"),
            ),
            (
                "a sampled-only texture in a UAV heap",
                host.write_descriptors(outputs, 1, &[Descriptor::Texture(sampled_only_view)]),
                GpuError::InvalidArgument("texture is not an unordered access"),
            ),
            (
                "copies of unequal length",
                copy(
                    DescriptorRange::new(views, 1, 2),
                    DescriptorRange::new(staging, 0, 1),
                ),
                GpuError::InvalidArgument("descriptor copy length mismatch"),
            ),
            (
                "a copy between kinds",
                copy(
                    DescriptorRange::new(outputs, 1, 1),
                    DescriptorRange::new(views, 1, 1),
                ),
                GpuError::InvalidArgument("descriptor copy kind mismatch"),
            ),
        ]);

        // `[Constants { 2 }, Table { [Srv x 2, Uav x 1] }]`: the constants at
        // dwords 0-1, the SRV range's address at 2-3, the UAV range's at 4-5.
        let ranges = [TableRange::new(SRV, 2), TableRange::new(UAV, 1)];
        let parameters = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &ranges,
            },
        ];
        let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
        let words = spirv::table_views();
        let pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))?;
        let table = [
            DescriptorRange::new(views, 1, 2),
            DescriptorRange::new(outputs, 1, 1),
        ];
        let list = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list)?;
        refusals.push((
            "a table before a pipeline",
            host.set_descriptor_table(list, DescriptorTable::new(1, &table)),
            GpuError::InvalidArgument("root binding without a pipeline"),
        ));
        host.bind_compute_pipeline(list, pipeline)?;
        host.set_root_constants(list, RootConstants::new(0, &[scale, bias]))?;
        let set = |srv| host.set_descriptor_table(list, DescriptorTable::new(1, &[srv, table[1]]));
        let unbound = GpuError::InvalidArgument("descriptor table is not bound");
        refusals.extend([
            (
                "a dispatch before its table",
                host.dispatch(list, DispatchArgs::new(1, 1, 1)),
                unbound,
            ),
            (
                "a range over unwritten slots",
                set(DescriptorRange::new(holes, 0, 2)),
                GpuError::InvalidArgument("descriptor range is not written"),
            ),
            (
                "a staging range",
                set(DescriptorRange::new(staging, 0, 2)),
                GpuError::InvalidArgument("descriptor heap is not shader visible"),
            ),
            (
                "a range past its heap",
                set(DescriptorRange::new(views, 3, 2)),
                GpuError::OutOfRange,
            ),
            (
                "a UAV heap in the SRV range",
                set(DescriptorRange::new(outputs, 0, 2)),
                GpuError::InvalidArgument("descriptor table does not match the signature"),
            ),
            (
                "a dispatch after refused tables",
                host.dispatch(list, DispatchArgs::new(1, 1, 1)),
                unbound,
            ),
        ]);
        host.set_descriptor_table(list, DescriptorTable::new(1, &table))?;
        host.barriers(
            list,
            &[
                Barrier::buffer(output, Common, UnorderedAccess),
                Barrier::buffer(results, Common, CopyDest),
            ],
        )?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        host.barriers(
            list,
            &[Barrier::buffer(output, UnorderedAccess, CopySource)],
        )?;
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(output, 0, output_bytes), results, 0),
        )?;
        host.end_command_list(list)?;
        let refusal_count = refusals.len();
        for (what, result, expected) in refusals {
            refused(what, result, expected)?;
        }
        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        // Lane `i` read dword `i >> 1` of window `i & 1`: the second window
        // holds 16 dwords, so its lanes past 31 read 0. Then the records.
        let got: Vec<u32> = read(host, results, output_bytes)?
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        let mut want: Vec<u32> = (0..LANES as u32)
            .map(|lane| {
                let element = lane >> 1;
                let (value, size) = match (lane & 1, element) {
                    (0, _) => (1000 + element, 128),
                    (_, 0..=15) => (2016 + element, 64),
                    _ => (0, 64),
                };
                value * scale + bias + size
            })
            .collect();
        let v_sharp =
            |address: u64, size: u32| [address as u32, (address >> 32) as u32, size, 0, 0, 0, 0, 0];
        want.extend(v_sharp(first_at, 128));
        want.extend(v_sharp(second_at, 64));
        let slot3 = if t_sharp {
            // The slot is the view's; slot 0 is the sentinel, never handed out.
            let slot = got[LANES + 16];
            ensure!(slot != 0, "the T# names image slot 0");
            want.push(slot);
            want.extend(T_SHARP_4X4);
            want.extend([0; 4]);
            format!("T# in image slot {slot}")
        } else {
            want.extend(v_sharp(decoy_at, 128));
            "no texture set: decoy V#".to_string()
        };
        ensure!(
            got[..LANES + DUMPED] == want[..],
            "table dispatch readback mismatch at dword {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // A bound range is read as it is when the list runs: a T# rewritten
        // or copied over after the binding is what the shader reads while its
        // view lives, and a view destroyed before the run refuses the
        // dispatch or the submission, so no freed image slot is read.
        let rebound = if t_sharp {
            rebinds(
                host,
                (list, signature, texture),
                (table[1], output, results),
                (fence, first_at),
            )?
        } else {
            "no texture set: bound T# rewrites not run".to_string()
        };

        // A heap that a recorded table names invalidates the recording when
        // it is destroyed, and its id stays dead.
        host.begin_command_list(list)?;
        host.bind_compute_pipeline(list, pipeline)?;
        host.set_descriptor_table(list, DescriptorTable::new(1, &table))?;
        host.destroy_descriptor_heap(outputs);
        refused(
            "a dispatch after its table's heap was destroyed",
            host.dispatch(list, DispatchArgs::new(1, 1, 1)),
            GpuError::InvalidHandle,
        )?;
        refused(
            "a write into a destroyed heap",
            host.write_descriptors(outputs, 0, &[raw(output_at, 16)]),
            GpuError::InvalidHandle,
        )?;
        host.reset_command_list(list)?;

        host.wait_idle()?;
        host.destroy_command_list(list);
        host.destroy_fence(fence);
        host.destroy_compute_pipeline(pipeline);
        host.destroy_root_signature(signature);
        for heap in [samplers, holes, staging, views] {
            host.destroy_descriptor_heap(heap);
        }
        host.destroy_texture_view(sampled_only_view);
        host.destroy_texture(sampled_only_tex);
        host.destroy_texture_view(view);
        host.destroy_texture(texture);
        for buffer in [results, output, decoy, second_source, first_source] {
            host.destroy_buffer(buffer);
        }
        Ok(format!(
            "heaps: SRV 4 (V#s, one copied from a staging heap, {slot3}) + UAV 2, {sampled} | [C2, table(SRV x2, UAV x1)] dispatch {LANES} lanes through range addresses heap + first * 32 exact, {DUMPED} record dwords exact | {refusal_count} heap, write, copy and table refusals | {rebound} | destroyed heap invalidates its recording"
        ))
    }

    /// The bound-range checks of `heaps`, on a device with RFC 0005's set:
    /// a two-slot SRV heap (a V#, then a T#) under the same signature, read
    /// back by the records-only stage. `list` is idle and closed, `output`
    /// is in `CopySource` and `results` in `CopyDest`; `fence` has reached 1.
    fn rebinds(
        host: &dyn HostGpu,
        (list, signature, texture): (CommandListId, RootSignatureId, TextureId),
        (uav_range, output, results): (DescriptorRange, BufferId, BufferId),
        (fence, first_at): (FenceId, u64),
    ) -> Result<String> {
        use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorCopy};
        use gantry_host_api::pipeline::{ComputePipelineDesc, ShaderCode, ShaderDesc, ShaderStage};
        const SRV: DescriptorKind = DescriptorKind::ShaderResourceView;
        let words = spirv::table_records();
        let pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))?;
        let new_view = || {
            host.create_texture_view(&TextureViewDesc::level_zero(texture, Format::R8G8B8A8Unorm))
        };
        let (a, b) = (new_view()?, new_view()?);
        let textured = host.create_descriptor_heap(&DescriptorHeapDesc::new(SRV, 2))?;
        let staging = host.create_descriptor_heap(&DescriptorHeapDesc {
            shader_visible: false,
            ..DescriptorHeapDesc::new(SRV, 1)
        })?;
        let v_sharp = Descriptor::Buffer(BufferView::raw(first_at, 128));
        host.write_descriptors(textured, 0, &[v_sharp, Descriptor::Texture(a)])?;
        let table = [DescriptorRange::new(textured, 0, 2), uav_range];
        let write = |view| host.write_descriptors(textured, 1, &[Descriptor::Texture(view)]);
        let copy_in = || {
            host.copy_descriptors(&[DescriptorCopy::new(
                DescriptorRange::new(textured, 1, 1),
                DescriptorRange::new(staging, 0, 1),
            )])
        };
        let mut value = 1;
        let mut run = |before: &dyn Fn() -> GpuResult<()>, after: &dyn Fn() -> GpuResult<()>| {
            value += 1;
            records_run(
                host,
                (list, pipeline, &table),
                (output, results),
                (fence, value),
                before,
                after,
            )
        };
        let nothing = || -> GpuResult<()> { Ok(()) };
        // Slot 1 as the shader read it: the T#'s words, whose word 0 is the
        // view's image slot. Slot 0's V# must come back as written.
        let t_sharp = |dwords: Vec<u32>| -> Result<u32> {
            let want = [first_at as u32, (first_at >> 32) as u32, 128, 0, 0, 0, 0, 0];
            ensure!(
                dwords[..8] == want,
                "bound V# read back {:x?}",
                &dwords[..8]
            );
            ensure!(
                dwords[9..12] == [3 << 30, (3 << 14) | (1 << 31), 0x9000_0FAC]
                    && dwords[12..16] == [0; 4]
                    && dwords[8] != 0,
                "bound T# read back {:x?}",
                &dwords[8..16]
            );
            Ok(dwords[8])
        };
        let dead = GpuError::InvalidHandle;

        // A's slot, then B's: the record rewritten after the binding to a
        // live view is the one the shader reads.
        let slot_a = t_sharp(run(&nothing, &nothing)?.map_err(|e| anyhow!("A: {e:?}"))?)?;
        let slot_b = t_sharp(run(&|| write(b), &nothing)?.map_err(|e| anyhow!("B: {e:?}"))?)?;
        ensure!(slot_a != slot_b, "views A and B share image slot {slot_a}");
        // Rewritten to C, which dies before the dispatch: refused there.
        let c = new_view()?;
        let refused_dispatch = run(
            &|| {
                write(c)?;
                host.destroy_texture_view(c);
                Ok(())
            },
            &nothing,
        )?;
        ensure!(
            refused_dispatch == Err(dead),
            "a dispatch over a destroyed view's T#: {refused_dispatch:?}"
        );
        write(b)?;
        // Rewritten to D after the end, which dies before the submission:
        // refused there.
        let d = new_view()?;
        let refused_submit = run(&nothing, &|| {
            write(d)?;
            host.destroy_texture_view(d);
            Ok(())
        })?;
        ensure!(
            refused_submit == Err(dead),
            "a submission over a destroyed view's T#: {refused_submit:?}"
        );
        write(b)?;
        // A copy over the bound slot is read too: A's T# from a staging heap.
        host.write_descriptors(staging, 0, &[Descriptor::Texture(a)])?;
        let copied = t_sharp(run(&copy_in, &nothing)?.map_err(|e| anyhow!("copy: {e:?}"))?)?;
        ensure!(
            copied == slot_a,
            "the copied T# read slot {copied}, not {slot_a}"
        );
        // And a copied T# whose view dies before the dispatch is refused.
        let e = new_view()?;
        host.write_descriptors(staging, 0, &[Descriptor::Texture(e)])?;
        let refused_copy = run(
            &|| {
                copy_in()?;
                host.destroy_texture_view(e);
                Ok(())
            },
            &nothing,
        )?;
        ensure!(
            refused_copy == Err(dead),
            "a dispatch over a copied, destroyed view's T#: {refused_copy:?}"
        );

        host.wait_idle()?;
        host.destroy_descriptor_heap(staging);
        host.destroy_descriptor_heap(textured);
        host.destroy_texture_view(b);
        host.destroy_texture_view(a);
        host.destroy_compute_pipeline(pipeline);
        Ok(format!(
            "bound T# read at run time: rewrite to live view slot {slot_a} -> {slot_b}, copy -> {copied}; rewrite or copy to a view destroyed before the run refused at dispatch and submit"
        ))
    }

    /// One run of the records-only stage over `table` on `list`: `before`
    /// runs after the binding and the output barrier, just before the
    /// dispatch; `after` after the end, just before the submission. Answers
    /// the 16 dwords the shader copied out of the table's SRV range, or the
    /// refusal that stopped the dispatch, the end or the submission; the
    /// list is then reset, and nothing ran on the device.
    fn records_run(
        host: &dyn HostGpu,
        (list, pipeline, table): (CommandListId, ComputePipelineId, &[DescriptorRange]),
        (output, results): (BufferId, BufferId),
        (fence, value): (FenceId, u64),
        before: &dyn Fn() -> GpuResult<()>,
        after: &dyn Fn() -> GpuResult<()>,
    ) -> Result<GpuResult<Vec<u32>>> {
        use gantry_host_api::command::{DescriptorTable, DispatchArgs};
        use ResourceState::{CopySource, UnorderedAccess};
        host.begin_command_list(list)?;
        host.bind_compute_pipeline(list, pipeline)?;
        host.set_descriptor_table(list, DescriptorTable::new(1, table))?;
        host.barriers(
            list,
            &[Barrier::buffer(output, CopySource, UnorderedAccess)],
        )?;
        before()?;
        let recorded = host
            .dispatch(list, DispatchArgs::new(1, 1, 1))
            .and_then(|()| {
                host.barriers(
                    list,
                    &[Barrier::buffer(output, UnorderedAccess, CopySource)],
                )
            })
            .and_then(|()| {
                host.copy_buffer(
                    list,
                    &BufferCopy::new(BufferRange::new(output, 0, 64), results, 0),
                )
            })
            .and_then(|()| host.end_command_list(list));
        if let Err(error) = recorded {
            host.reset_command_list(list)?;
            return Ok(Err(error));
        }
        after()?;
        if let Err(error) = host.submit(&SubmitDesc::new(&[list]).signalling(fence, value)) {
            host.reset_command_list(list)?;
            return Ok(Err(error));
        }
        host.wait_fence(fence, value, Some(DEADLINE_NS))?;
        Ok(Ok(read(host, results, 64)?
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect()))
    }

    /// #238: `GroupNonUniformBallot` compute shader (`[8, 8, 1]` = 64 threads,
    /// `lx = 8`) through `VkHost::create_compute_pipeline` with `subgroup_size`
    /// `None`, `Some(8)`, `Some(32)` and `Some(64)`, plus invalid-size and
    /// unsupported-width refusals.
    fn subgroup_ballot(host: &dyn HostGpu, physical: &Physical) -> Result<String> {
        use gantry_host_api::command::{DispatchArgs, RootDescriptor};
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage,
        };
        use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};

        const THREADS: usize = 64;
        const BYTES: u64 = (THREADS * 8) as u64;

        let parameters = [RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        }];
        let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
        let words = spirv::subgroup_ballot();
        let shader = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main");
        let base_desc = ComputePipelineDesc::new(signature, shader);

        refused(
            "subgroup size 0",
            host.create_compute_pipeline(&base_desc.with_subgroup_size(0)),
            GpuError::InvalidArgument("subgroup size"),
        )?;
        refused(
            "non-power-of-two subgroup size 3",
            host.create_compute_pipeline(&base_desc.with_subgroup_size(3)),
            GpuError::InvalidArgument("subgroup size"),
        )?;

        let supports_ballot = physical
            .features
            .subgroup_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
            && physical
                .features
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::BALLOT);
        if !supports_ballot {
            refused(
                "GroupNonUniformBallot without compute BALLOT support",
                host.create_compute_pipeline(&base_desc),
                GpuError::Unsupported("subgroup operations"),
            )?;
            host.destroy_root_signature(signature);
            return Ok("subgroups: compute BALLOT unsupported (refused by name)".to_string());
        }

        let uav = host.create_buffer(&BufferDesc::new(
            BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let readback = host.create_buffer(
            &BufferDesc::new(BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;
        let list = host.create_command_list(CommandListKind::Compute)?;
        let fence = host.create_fence(0)?;
        let uav_addr = host.buffer_address(uav)?;
        let mut fence_value = 0u64;

        let mut run_and_read = |pipeline| -> Result<Vec<[u32; 2]>> {
            fill(host, readback, &vec![0xee; BYTES as usize])?;
            host.begin_command_list(list)?;
            host.bind_compute_pipeline(list, pipeline)?;
            host.set_root_descriptor(
                list,
                RootDescriptor {
                    parameter: 0,
                    address: uav_addr,
                    size: BYTES,
                },
            )?;
            host.barriers(
                list,
                &[
                    Barrier::buffer(uav, Common, UnorderedAccess),
                    Barrier::buffer(readback, Common, CopyDest),
                ],
            )?;
            host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
            host.barriers(list, &[Barrier::buffer(uav, UnorderedAccess, CopySource)])?;
            host.copy_buffer(
                list,
                &BufferCopy::new(BufferRange::new(uav, 0, BYTES), readback, 0),
            )?;
            host.end_command_list(list)?;
            fence_value += 1;
            host.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_value))?;
            host.wait_fence(fence, fence_value, Some(DEADLINE_NS))?;
            let bytes = read(host, readback, BYTES)?;
            Ok(bytes
                .chunks_exact(8)
                .map(|c| {
                    [
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    ]
                })
                .collect())
        };

        let expected_for_width = |w: u32| -> [u32; 2] {
            let lo = if w >= 32 {
                0x5555_5555
            } else {
                0x5555_5555 & ((1u32 << w) - 1)
            };
            let hi = if w == 64 { 0x5555_5555 } else { 0 };
            [lo, hi]
        };

        // `subgroup_size: None` must succeed on every compute BALLOT device.
        let default_pipe = host.create_compute_pipeline(&base_desc)?;
        let default_lanes = run_and_read(default_pipe)?;
        host.destroy_compute_pipeline(default_pipe);
        let first = default_lanes[0];
        ensure!(
            default_lanes.iter().all(|&pair| pair == first),
            "default subgroup ballot differed across lanes: {default_lanes:x?}"
        );
        ensure!(
            [8, 16, 32, 64]
                .into_iter()
                .any(|w| first == expected_for_width(w)),
            "unexpected default subgroup ballot {first:#x?}"
        );

        let mut summary = vec![format!("default=[{:#010x}, {:#010x}]", first[0], first[1])];
        for width in [8u32, 32, 64] {
            // RFC 0024's shared predicate: explicit compute size control, or
            // exact default-width fallback at the module's LocalSize [8,8,1].
            let fits_limits = physical
                .features
                .subgroup_size_plan(
                    width,
                    vk::ShaderStageFlags::COMPUTE,
                    SubgroupOps {
                        ballot: true,
                        shuffle: false,
                        arithmetic: false,
                        vote: false,
                        broadcast_dynamic_id: false,
                    },
                    false,
                    Some([8, 8, 1]),
                )
                .is_ok();
            let sized_desc = base_desc.with_subgroup_size(width);
            if fits_limits {
                let pipe = host.create_compute_pipeline(&sized_desc)?;
                let lanes = run_and_read(pipe)?;
                host.destroy_compute_pipeline(pipe);
                let want = expected_for_width(width);
                ensure!(
                    lanes.iter().all(|&pair| pair == want),
                    "subgroup_size={width} ballot mismatch: got {lanes:x?}, expected {want:x?}"
                );
                summary.push(format!("{width}=exact"));
            } else {
                refused(
                    &format!("unsupported subgroup size {width}"),
                    host.create_compute_pipeline(&sized_desc),
                    GpuError::Unsupported("subgroup size"),
                )?;
                summary.push(format!("{width}=refused"));
            }
        }

        host.wait_idle()?;
        host.destroy_fence(fence);
        host.destroy_command_list(list);
        host.destroy_buffer(readback);
        host.destroy_buffer(uav);
        host.destroy_root_signature(signature);
        Ok(format!(
            "subgroups: GroupNonUniformBallot [8,8,1] ({})",
            summary.join(", ")
        ))
    }

    /// #240: `BufferView::structured(addr, 64, 16)` written into a `VkHost`
    /// SRV heap and exercised through a `gfx10-spv`-compiled compute shader
    /// covering `s_buffer_load_dwordx4` (in-bounds + OOB),
    /// `buffer_load_dwordx4(idxen=true, offen=false)` (row 2 + OOB row 4), and
    /// `buffer_load_dword(idxen=true, offen=true)` with `OOB_SELECT=0` and
    /// `OOB_SELECT=1`.
    fn structured_buffer_views(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::command::{DescriptorTable, DispatchArgs, RootDescriptor};
        use gantry_host_api::descriptor::{BufferView, Descriptor};
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage, TableRange,
        };
        use gfx10_spv::io::Io;
        use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};
        use ResourceState::{Common, CopyDest, CopySource, UnorderedAccess};

        const OUT_WORDS: usize = 20;
        const OUT_BYTES: u64 = (OUT_WORDS * 4) as u64;
        const SRC_BYTES: u64 = 64;

        let src = host.create_buffer(
            &BufferDesc::new(
                SRC_BYTES,
                BufferUsage {
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let src_data: Vec<u8> = (100..116u32).flat_map(u32::to_le_bytes).collect();
        fill(host, src, &src_data)?;
        let src_addr = host.buffer_address(src)?;

        let out = host.create_buffer(&BufferDesc::new(
            OUT_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let out_addr = host.buffer_address(out)?;
        let readback = host.create_buffer(
            &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;

        let srv_heap = host.create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            1,
        ))?;
        host.write_descriptors(
            srv_heap,
            0,
            &[Descriptor::Buffer(BufferView::structured(
                src_addr, SRC_BYTES, 16,
            ))],
        )?;
        host.descriptors_written(DescriptorRange::new(srv_heap, 0, 1));

        let mubuf_enc = |opcode: u32,
                         data: u32,
                         addr: u32,
                         base: u32,
                         offset: u16,
                         idxen: bool,
                         offen: bool|
         -> [u32; 2] {
            let w0 = 0xE000_0000
                | (opcode << 18)
                | u32::from(offset)
                | if offen { 1 << 12 } else { 0 }
                | if idxen { 1 << 13 } else { 0 };
            let w1 =
                (u32::from(gfx10_spv::gfx10::NULL) << 24) | ((base / 4) << 16) | (data << 8) | addr;
            [w0, w1]
        };

        // s0 = TablePtr32(SRV slot 0), s[4:7] = RootDescriptor(UAV output V#).
        let mut words = vec![
            0xBE8A_0300u32, // s_mov_b32 s10, s0
            0xBE8B_0380,    // s_mov_b32 s11, 0
            0xF408_0205,    // s_load_dwordx4 s[8:11], s[10:11], null
            0xFA00_0000,
            // 1. s_buffer_load_dwordx4 on VkHost's stride=16 V#: in-bounds row 1 + OOB offset:64.
            0xF428_0404, // s_buffer_load_dwordx4 s[16:19], s[8:11], null offset:16
            0xFA00_0010,
            0xF428_0504, // s_buffer_load_dwordx4 s[20:23], s[8:11], null offset:64
            0xFA00_0040,
        ];
        // 2. buffer_load_dwordx4(idxen=true, offen=false): row 2 + OOB row 4.
        words.push(0x7E02_0282); // v_mov_b32 v1, 2
        words.extend(mubuf_enc(0x00E, 4, 1, 8, 0, true, false));
        words.push(0x7E02_0284); // v_mov_b32 v1, 4
        words.extend(mubuf_enc(0x00E, 8, 1, 8, 0, true, false));
        // 3. buffer_load_dword(idxen=true, offen=true) on OOB_SELECT=0:
        //    - vindex=1, voffset=12 (12 + 4 <= 16 -> 107)
        //    - vindex=1, voffset=16 (16 + 4 > 16 -> 0)
        words.push(0x7E02_0281); // v_mov_b32 v1, 1
        words.push(0x7E04_028C); // v_mov_b32 v2, 12
        words.extend(mubuf_enc(0x00C, 12, 1, 8, 0, true, true));
        words.push(0x7E04_0290); // v_mov_b32 v2, 16
        words.extend(mubuf_enc(0x00C, 13, 1, 8, 0, true, true));
        // 4. Copy V# to s[12:15] with OOB_SELECT=1 (word 3 |= 1 << 28):
        //    - vindex=1, voffset=16 reads past stride -> 108
        //    - vindex=4, voffset=0 rejects vindex >= num_records -> 0
        words.extend([
            0xBE8C_0308, // s_mov_b32 s12, s8
            0xBE8D_0309, // s_mov_b32 s13, s9
            0xBE8E_030A, // s_mov_b32 s14, s10
            0x880F_FF0B, // s_or_b32 s15, s11, 0x1000_0000
            0x1000_0000,
        ]);
        words.extend(mubuf_enc(0x00C, 14, 1, 12, 0, true, true));
        words.push(0x7E02_0284); // v_mov_b32 v1, 4
        words.push(0x7E04_0280); // v_mov_b32 v2, 0
        words.extend(mubuf_enc(0x00C, 15, 1, 12, 0, true, true));

        let mut out_index = 0u32;
        for s in 16..24u32 {
            words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * out_index)
            words.push(4 * out_index);
            words.push(0x7E06_0200 | s); // v_mov_b32 v3, s(s)
            words.extend(mubuf_enc(0x01C, 3, 0, 4, 0, false, true));
            out_index += 1;
        }
        for v in 4..16u32 {
            words.push(0x7E00_02FF); // v_mov_b32 v0, lit(4 * out_index)
            words.push(4 * out_index);
            words.extend(mubuf_enc(0x01C, v, 0, 4, 0, false, true));
            out_index += 1;
        }
        words.push(0xBF81_0000); // s_endpgm

        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = gfx10_spv::ir::build(&code, false, 16)?;
        let io = Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let root_block = RootBlock::layout(&[RootShape::Table(1), RootShape::Descriptor], false)?;
        let bindings = [
            (0, SgprBinding::TablePtr32 { field: 0, range: 0 }),
            (4, SgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, SgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, SgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, SgprBinding::Descriptor { field: 1, dword: 3 }),
        ];
        let module = emit_compute_root(&program, &io, &root_block, &bindings, [1, 1, 1], 0)?;

        let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];
        let parameters = [
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &ranges,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let signature = host.create_root_signature(&RootSignatureDesc::new(&parameters))?;
        let pipeline = host.create_compute_pipeline(&ComputePipelineDesc::new(
            signature,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&module.words),
                "main",
            ),
        ))?;

        let list = host.create_command_list(CommandListKind::Compute)?;
        let fence = host.create_fence(0)?;
        let table = [DescriptorRange::new(srv_heap, 0, 1)];
        host.begin_command_list(list)?;
        host.bind_compute_pipeline(list, pipeline)?;
        host.set_descriptor_table(list, DescriptorTable::new(0, &table))?;
        host.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 1,
                address: out_addr,
                size: OUT_BYTES,
            },
        )?;
        host.barriers(
            list,
            &[
                Barrier::buffer(out, Common, UnorderedAccess),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        host.barriers(list, &[Barrier::buffer(out, UnorderedAccess, CopySource)])?;
        host.copy_buffer(
            list,
            &BufferCopy::new(BufferRange::new(out, 0, OUT_BYTES), readback, 0),
        )?;
        host.end_command_list(list)?;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        let got: Vec<u32> = read(host, readback, OUT_BYTES)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want: Vec<u32> = vec![
            104, 105, 106, 107, // s_buffer_load_dwordx4 row 1
            0, 0, 0, 0, // s_buffer_load_dwordx4 OOB
            108, 109, 110, 111, // buffer_load_dwordx4(idxen) row 2
            0, 0, 0, 0,   // buffer_load_dwordx4(idxen) OOB row 4
            107, // buffer_load_dword(idxen+offen, OOB_SELECT=0) vindex=1, voffset=12 <= 16
            0,   // buffer_load_dword(idxen+offen, OOB_SELECT=0) voffset=16 > stride 16
            108, // buffer_load_dword(idxen+offen, OOB_SELECT=1) vindex=1, voffset=16
            0,   // buffer_load_dword(idxen+offen, OOB_SELECT=1) vindex=4 >= 4
        ];
        ensure!(
            got == want,
            "structured BufferView dispatch gave {got:?}, expected {want:?}"
        );

        host.wait_idle()?;
        host.destroy_fence(fence);
        host.destroy_command_list(list);
        host.destroy_compute_pipeline(pipeline);
        host.destroy_root_signature(signature);
        host.destroy_descriptor_heap(srv_heap);
        host.destroy_buffer(readback);
        host.destroy_buffer(out);
        host.destroy_buffer(src);
        Ok(format!(
            "structured V# (stride=16, records=4): s_buffer_load + MUBUF idxen/OOB_SELECT=0/1 {got:?}"
        ))
    }

    /// #237: `MemoryClass::DeviceHostCoherent` (ReBAR / unified APU) buffer
    /// allocation, persistent `buffer_host_ptr`, `map_buffer` coherence, and
    /// CPU -> GPU BDA compute -> CPU readback round-trip.
    fn device_host_coherent(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::command::{DispatchArgs, RootConstants, RootDescriptor};
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage,
        };
        use ResourceState::{Common, ShaderResource, UnorderedAccess};

        const BYTES: u64 = 256;
        const WORDS: usize = (BYTES / 4) as usize;
        let all_usage = BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: true,
            indirect: true,
        };
        let desc = BufferDesc::new(BYTES, all_usage).in_memory(MemoryClass::DeviceHostCoherent);
        let tex_desc = TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, TextureUsage::SAMPLED)
            .in_memory(MemoryClass::DeviceHostCoherent);
        refused(
            "DeviceHostCoherent texture",
            host.create_texture(&tex_desc),
            GpuError::Unsupported("device-local host-coherent textures are unsupported"),
        )?;

        let features = *host.features();
        if !features.device_host_coherent_buffers {
            ensure!(
                features.device_host_coherent_heap_bytes == 0,
                "heap bytes non-zero while device_host_coherent_buffers is false"
            );
            refused(
                "DeviceHostCoherent when unavailable",
                host.create_buffer(&desc),
                GpuError::Unsupported("device-local host-coherent memory unavailable"),
            )?;
            return Ok("device_host_coherent SKIPPED (unsupported)".to_owned());
        }

        ensure!(
            features.device_host_coherent_heap_bytes > 0,
            "device_host_coherent_heap_bytes must be > 0 when supported"
        );

        let src = host.create_buffer(&desc)?;
        let dst = host.create_buffer(&desc)?;
        ensure!(host.buffer_desc(src)? == desc, "src desc changed");
        let src_addr = host.buffer_address(src)?;
        let dst_addr = host.buffer_address(dst)?;
        ensure!(
            src_addr != 0 && src_addr % 4 == 0 && dst_addr != 0 && dst_addr % 4 == 0,
            "DeviceHostCoherent buffer addresses not dword-aligned"
        );
        ensure!(src_addr != dst_addr, "DeviceHostCoherent addresses collide");

        let src_ptr = host.buffer_host_ptr(src)?;
        let dst_ptr = host.buffer_host_ptr(dst)?;
        ensure!(!src_ptr.is_null() && !dst_ptr.is_null(), "null host ptr");

        // Write inputs directly via persistent `buffer_host_ptr` (no `map_buffer`).
        let mut expected = [0u32; WORDS];
        let c0: u32 = 5;
        let c1: u32 = 11;
        for (i, want) in expected.iter_mut().enumerate() {
            let input = (i as u32) * 3 + 7;
            // SAFETY: `src_ptr` and `dst_ptr` are valid for `BYTES` bytes while
            // `src` and `dst` are live and idle on the GPU.
            unsafe {
                std::ptr::write_unaligned((src_ptr as *mut u32).add(i), input);
                std::ptr::write_unaligned((dst_ptr as *mut u32).add(i), 0xCCCC_CCCCu32);
            }
            *want = input * c0 + c1 + (BYTES as u32);
        }

        // Verify `map_buffer` observes the same coherent contents and does not
        // conflict with `buffer_host_ptr`.
        let mut mapped = host.map_buffer(src, 0, BYTES)?;
        let mut seen_bytes = [0u8; BYTES as usize];
        mapped.read(0, &mut seen_bytes)?;
        ensure!(
            host.buffer_host_ptr(src)? == src_ptr,
            "buffer_host_ptr changed while mapped"
        );
        host.unmap_buffer(mapped);
        for i in 0..WORDS {
            let word = u32::from_le_bytes(seen_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            ensure!(
                word == (i as u32) * 3 + 7,
                "map_buffer mismatch at word {i}: got {word}"
            );
        }

        // Dispatch `root_views` reading `src` and writing `dst` via BDA.
        let sig_params = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let sig = host.create_root_signature(&RootSignatureDesc::new(&sig_params))?;
        let words = spirv::root_views();
        let pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
            sig,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))?;

        let list = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(list)?;
        host.barriers(
            list,
            &[
                Barrier::buffer(src, Common, ShaderResource),
                Barrier::buffer(dst, Common, UnorderedAccess),
            ],
        )?;
        host.bind_compute_pipeline(list, pipe)?;
        host.set_root_constants(
            list,
            RootConstants {
                parameter: 0,
                data: &[c0, c1],
            },
        )?;
        host.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 1,
                address: src_addr,
                size: BYTES,
            },
        )?;
        host.set_root_descriptor(
            list,
            RootDescriptor {
                parameter: 2,
                address: dst_addr,
                size: BYTES,
            },
        )?;
        host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
        host.barriers(list, &[Barrier::buffer(dst, UnorderedAccess, Common)])?;
        host.end_command_list(list)?;

        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        // Read GPU-written results directly back via `buffer_host_ptr`.
        for (i, &want) in expected.iter().enumerate() {
            // SAFETY: GPU work writing `dst` has completed after `wait_fence`.
            let got = unsafe { std::ptr::read_unaligned((dst_ptr as *const u32).add(i)) };
            ensure!(
                got == want,
                "DeviceHostCoherent compute readback mismatch at word {i}: got {got:#x}, want {want:#x}"
            );
        }

        host.destroy_fence(fence);
        host.destroy_command_list(list);
        host.destroy_compute_pipeline(pipe);
        host.destroy_root_signature(sig);
        host.destroy_buffer(dst);
        host.destroy_buffer(src);

        // Destroyed buffer rejects `buffer_host_ptr`.
        refused(
            "buffer_host_ptr on destroyed buffer",
            host.buffer_host_ptr(src),
            GpuError::InvalidHandle,
        )?;

        Ok(format!(
            "device_host_coherent {} MiB (64/64 BDA round trip)",
            features.device_host_coherent_heap_bytes >> 20
        ))
    }

    /// End-to-end GPU proof of indirect draws/indexed draws/dispatches,
    /// occlusion + timestamp queries, and selective depth-only / stencil-only clears.
    fn execution_sweep(host: &dyn HostGpu) -> Result<String> {
        use gantry_host_api::command::{
            ColorAttachment, DepthAttachment, DispatchArgs, IndexBufferView, IndexFormat,
            IndirectArgs, LoadOp, RenderPassDesc, RootConstants, RootDescriptor, ScissorRect,
            StoreOp, VertexBufferView, Viewport,
        };
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
            RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc,
            ShaderStage, VertexElement, VertexFormat,
        };
        use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
        use spirv::Member;
        use ResourceState::{
            Common, CopyDest, CopySource, DepthStencilWrite, IndirectArgument, RenderTarget,
            ShaderResource, UnorderedAccess,
        };

        const SIDE: u32 = 8;
        let read_bytes = |buffer: BufferId, len: u64| -> Result<Vec<u8>> {
            let mut dst = vec![0u8; len as usize];
            let mut window = host.map_buffer(buffer, 0, len)?;
            window.read(0, &mut dst)?;
            host.unmap_buffer(window);
            Ok(dst)
        };

        // 1. Indirect draw / indexed indirect / dispatch indirect via compute-generated args.
        // Source SRV holds 16 u32s (64 B); compute `root_views` copies each word
        // verbatim (`c0 = 1, c1 = -(64u32)`) into an INDIRECT | UAV | COPY_SRC buffer.
        const SRC_BYTES: u64 = 64;
        let srv_buf = host.create_buffer(
            &BufferDesc::new(
                SRC_BYTES,
                BufferUsage {
                    shader_read: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let indirect_buf = host.create_buffer(&BufferDesc::new(
            SRC_BYTES,
            BufferUsage {
                indirect: true,
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let dispatch_out = host.create_buffer(&BufferDesc::new(
            SRC_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let srv_addr = host.buffer_address(srv_buf)?;
        let indirect_addr = host.buffer_address(indirect_buf)?;
        let dispatch_out_addr = host.buffer_address(dispatch_out)?;

        // Pack indirect arguments into `srv_buf`:
        // - word 0..4: DrawArgs(3, 1, 0, 0)
        // - word 4..9: DrawIndexedArgs(6, 1, 0, 0, 0)
        // - word 9..12: DispatchArgs(1, 1, 1)
        // - word 12: count = 1
        let mut init_words = [0u32; 16];
        init_words[0..4].copy_from_slice(&[3, 1, 0, 0]);
        init_words[4..9].copy_from_slice(&[6, 1, 0, 0, 0]);
        init_words[9..12].copy_from_slice(&[1, 1, 1]);
        init_words[12] = 1;
        let init_bytes: Vec<u8> = init_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        fill(host, srv_buf, &init_bytes)?;

        // Vertex and index data for full-screen triangles/quads in `Upload`.
        // Triangle 0 (red, z=0.5): covers full 8x8 target.
        // Triangle 1 (occluded, z=0.9): behind z=0.5, covers full 8x8.
        // Triangle 2 (visible, z=0.25): in front of z=0.5, covers full 8x8.
        #[rustfmt::skip]
        let verts: [[f32; 3]; 10] = [
            // 0..3: full-screen tri at z = 0.5
            [-1.0, -1.0, 0.5], [3.0, -1.0, 0.5], [-1.0, 3.0, 0.5],
            // 3..7: bottom-left quad (NDC -1..0, -1..0 -> top-left 4x4 in Vulkan) at z = 0.25
            [-1.0, -1.0, 0.25], [0.0, -1.0, 0.25], [0.0, 0.0, 0.25], [-1.0, 0.0, 0.25],
            // 7..10: full-screen occluded tri at z = 0.9
            [-1.0, -1.0, 0.9], [3.0, -1.0, 0.9], [-1.0, 3.0, 0.9],
        ];
        let v_bytes: Vec<u8> = verts
            .iter()
            .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        let v_buf = host.create_buffer(
            &BufferDesc::new(v_bytes.len() as u64, BufferUsage::VERTEX)
                .in_memory(MemoryClass::Upload),
        )?;
        fill(host, v_buf, &v_bytes)?;
        let indices: [u16; 6] = [3, 4, 5, 3, 5, 6];
        let i_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let i_buf = host.create_buffer(
            &BufferDesc::new(i_bytes.len() as u64, BufferUsage::INDEX)
                .in_memory(MemoryClass::Upload),
        )?;
        fill(host, i_buf, &i_bytes)?;

        // Compute pipeline (`root_views` copies SRV -> UAV with c0=1, c1=-SRC_BYTES).
        let compute_params = [
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ];
        let compute_sig = host.create_root_signature(&RootSignatureDesc::new(&compute_params))?;
        let compute_words = spirv::root_views();
        let compute_pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
            compute_sig,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&compute_words),
                "main",
            ),
        ))?;

        // Graphics pipeline (position + constant RGBA color, depth test LessEqual + write).
        let gfx_params = [RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];
        let gfx_sig = host.create_root_signature(&RootSignatureDesc::new(&gfx_params))?;
        let gfx_members: [Member; 4] = [(0, 1), (4, 1), (8, 1), (12, 1)];
        let vs_words = spirv::position(&gfx_members);
        let ps_words = spirv::constant_colour(&gfx_members);
        let v_elems = [VertexElement::new(0, 0, 0, VertexFormat::Float32x3)];
        let rt_states = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
        let mut depth_state = DepthState::disabled();
        depth_state.test = true;
        depth_state.write = true;
        depth_state.compare = gantry_host_api::descriptor::CompareOp::LessEqual;
        let gfx_pipe = host.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: gfx_sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&ps_words), "main"),
            vertices: &v_elems,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &rt_states,
            depth_format: Some(Format::D32FloatS8Uint),
            depth: depth_state,
            raster: RasterState::default(),
            sample_count: 1,
        })?;

        let color_tex = host.create_texture(&TextureDesc::texture_2d(
            SIDE,
            SIDE,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        let color_view = host.create_texture_view(&TextureViewDesc::level_zero(
            color_tex,
            Format::R8G8B8A8Unorm,
        ))?;
        let ds_tex = host.create_texture(&TextureDesc::texture_2d(
            SIDE,
            SIDE,
            Format::D32FloatS8Uint,
            TextureUsage {
                depth_stencil: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        ))?;
        let ds_view =
            host.create_texture_view(&TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint))?;

        // Readback buffer layout (at 256-byte blocks for row_pitch cleanliness):
        // - 0..256: color texture (8x8 * 4 = 256 B)
        // - 256..512: dispatch_indirect output (64 B)
        // - 512..768: query resolve buffer (2 occ + 2 ts = 32 B)
        // - 768..1024: depth plane readback after depth-only clear (8*4=32 B stride * 8 = 256 B)
        // - 1024..1280: stencil plane readback after depth-only clear (8*1 -> 64 B packed)
        // - 1280..1536: depth plane readback after stencil-only clear
        // - 1536..1792: stencil plane readback after stencil-only clear
        const READBACK_BYTES: u64 = 2048;
        let query_buf = host.create_buffer(&BufferDesc::new(
            64,
            BufferUsage {
                copy_dest: true,
                copy_source: true,
                ..BufferUsage::NONE
            },
        ))?;
        let query_addr = host.buffer_address(query_buf)?;
        let readback = host.create_buffer(
            &BufferDesc::new(READBACK_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
        )?;

        let features = *host.features();
        let occ_heap = if features.queries {
            Some(host.create_query_heap(&QueryHeapDesc::new(QueryKind::Occlusion, 2))?)
        } else {
            None
        };
        let ts_heap = if features.timestamps {
            Some(host.create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, 2))?)
        } else {
            None
        };

        // Step A (compute): generate indirect args in `indirect_buf`, barrier to IndirectArgument,
        // and execute `dispatch_indirect` reading `indirect_buf + 36` to copy `srv_buf` -> `dispatch_out`.
        let cmp = host.create_command_list(CommandListKind::Compute)?;
        host.begin_command_list(cmp)?;
        host.barriers(
            cmp,
            &[
                Barrier::buffer(srv_buf, Common, ShaderResource),
                Barrier::buffer(indirect_buf, Common, UnorderedAccess),
                Barrier::buffer(dispatch_out, Common, UnorderedAccess),
            ],
        )?;
        host.bind_compute_pipeline(cmp, compute_pipe)?;
        let bias = 0u32.wrapping_sub(SRC_BYTES as u32);
        host.set_root_constants(cmp, RootConstants::new(0, &[1, bias]))?;
        host.set_root_descriptor(
            cmp,
            RootDescriptor {
                parameter: 1,
                address: srv_addr,
                size: SRC_BYTES,
            },
        )?;
        host.set_root_descriptor(
            cmp,
            RootDescriptor {
                parameter: 2,
                address: indirect_addr,
                size: SRC_BYTES,
            },
        )?;
        host.dispatch(cmp, DispatchArgs::new(1, 1, 1))?;
        host.barriers(
            cmp,
            &[Barrier::buffer(
                indirect_buf,
                UnorderedAccess,
                IndirectArgument,
            )],
        )?;
        host.set_root_descriptor(
            cmp,
            RootDescriptor {
                parameter: 2,
                address: dispatch_out_addr,
                size: SRC_BYTES,
            },
        )?;
        host.dispatch_indirect(cmp, indirect_addr + 36)?;
        host.barriers(
            cmp,
            &[
                Barrier::buffer(dispatch_out, UnorderedAccess, CopySource),
                Barrier::buffer(readback, Common, CopyDest),
            ],
        )?;
        host.copy_buffer(
            cmp,
            &BufferCopy::new(BufferRange::new(dispatch_out, 0, SRC_BYTES), readback, 256),
        )?;
        host.end_command_list(cmp)?;

        let fence = host.create_fence(0)?;
        host.submit(&SubmitDesc::new(&[cmp]).signalling(fence, 1))?;
        host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

        // Step B (graphics):
        // - clear color + clear ds_tex to depth=0.75, stencil=0x5A
        // - selective depth-only clear to depth=0.6 (preserves stencil=0x5A!)
        // - copy depth + stencil to readback(768, 1024)
        // - selective stencil-only clear to stencil=0x3C (preserves depth=0.6!)
        // - copy depth + stencil to readback(1280, 1536)
        // - reset queries, timestamp 0
        // - render pass: draw_indirect (red tri z=0.5), begin occ 0 + draw_indexed_indirect (green quad z=0.25) + end occ 0,
        //   begin occ 1 + occluded tri (blue z=0.9 vs depth 0.5/0.25) + end occ 1
        // - timestamp 1, resolve queries, copy color target -> readback(0)
        let gfx = host.create_command_list(CommandListKind::Graphics)?;
        host.begin_command_list(gfx)?;
        host.barriers(
            gfx,
            &[
                Barrier::texture(
                    color_tex,
                    SubresourceRange::single(TextureAspect::Color),
                    Common,
                    RenderTarget,
                ),
                Barrier::texture(
                    ds_tex,
                    SubresourceRange::single(TextureAspect::DepthStencil),
                    Common,
                    DepthStencilWrite,
                ),
                Barrier::buffer(query_buf, Common, CopyDest),
            ],
        )?;
        host.clear_depth_stencil(gfx, ds_view, 0.75, 0x5A)?;
        // Selective depth-only clear: updates depth -> 0.625, preserves stencil = 0x5A.
        host.clear_depth_stencil_planes(gfx, ds_view, Some(0.625), None)?;
        host.barriers(
            gfx,
            &[Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                DepthStencilWrite,
                CopySource,
            )],
        )?;
        host.copy_texture_to_buffer(
            gfx,
            &rows(
                readback,
                768,
                SIDE * 4,
                at(ds_tex, TextureAspect::Depth, 0, 0, 0, 0),
                Extent3::texture_2d(SIDE, SIDE),
            ),
        )?;
        host.barriers(
            gfx,
            &[Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                CopySource,
                DepthStencilWrite,
            )],
        )?;
        // Selective stencil-only clear: updates stencil -> 0x3C, preserves depth = 0.625.
        host.clear_depth_stencil_planes(gfx, ds_view, None, Some(0x3C))?;
        host.clear_depth_stencil_planes(gfx, ds_view, None, None)?;
        host.barriers(
            gfx,
            &[Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                DepthStencilWrite,
                CopySource,
            )],
        )?;
        host.copy_texture_to_buffer(
            gfx,
            &rows(
                readback,
                1280,
                SIDE * 4,
                at(ds_tex, TextureAspect::Depth, 0, 0, 0, 0),
                Extent3::texture_2d(SIDE, SIDE),
            ),
        )?;
        host.barriers(
            gfx,
            &[Barrier::texture(
                ds_tex,
                SubresourceRange::single(TextureAspect::DepthStencil),
                CopySource,
                DepthStencilWrite,
            )],
        )?;

        if let Some(occ) = occ_heap {
            host.reset_queries(gfx, QueryRange::new(occ, 0, 2))?;
        }
        if let Some(ts) = ts_heap {
            host.reset_queries(gfx, QueryRange::new(ts, 0, 2))?;
            host.write_timestamp(gfx, ts, 0)?;
        }

        let colors = [ColorAttachment::clear(color_view, [0.0, 0.0, 0.0, 1.0])];
        let depth_att = DepthAttachment {
            view: ds_view,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::Store,
            stencil_load: LoadOp::Load,
            stencil_store: StoreOp::Store,
            clear_depth: 0.0,
            clear_stencil: 0,
            read_only: false,
            stencil_read_only: None,
        };
        host.begin_render_pass(gfx, &RenderPassDesc::color(&colors).with_depth(depth_att))?;
        host.bind_graphics_pipeline(gfx, gfx_pipe)?;
        host.set_viewports(gfx, &[Viewport::new(0.0, 0.0, SIDE as f32, SIDE as f32)])?;
        host.set_scissors(gfx, &[ScissorRect::new(0, 0, SIDE, SIDE)])?;
        host.set_vertex_buffers(
            gfx,
            0,
            &[VertexBufferView {
                buffer: v_buf,
                offset: 0,
                stride: 12,
                size: v_bytes.len() as u64,
            }],
        )?;
        host.set_index_buffer(
            gfx,
            IndexBufferView::whole(i_buf, i_bytes.len() as u64, IndexFormat::Uint16),
        )?;

        let rgba_bits = |r: f32, g: f32, b: f32, a: f32| -> [u32; 4] {
            [r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]
        };
        // Indirect draw: fullscreen red triangle at z = 0.5 (passes depth 0.625).
        host.set_root_constants(gfx, RootConstants::new(0, &rgba_bits(1.0, 0.0, 0.0, 1.0)))?;
        host.draw_indirect(gfx, IndirectArgs::draws(indirect_addr, 1))?;

        // Visible indexed indirect draw wrapped in occlusion query 0.
        if let Some(occ) = occ_heap {
            host.begin_query(gfx, occ, 0)?;
        }
        host.set_root_constants(gfx, RootConstants::new(0, &rgba_bits(0.0, 1.0, 0.0, 1.0)))?;
        let counted = host.draw_indexed_indirect(
            gfx,
            IndirectArgs::indexed_draws(indirect_addr + 16, 1).counted_by(indirect_addr + 48),
        );
        if matches!(counted, Err(GpuError::Unsupported("draw indirect count"))) {
            host.draw_indexed_indirect(gfx, IndirectArgs::indexed_draws(indirect_addr + 16, 1))?;
        } else {
            counted?;
        }
        if let Some(occ) = occ_heap {
            host.end_query(gfx, occ, 0)?;
        }

        // Occluded draw at z = 0.9 (> z = 0.5) wrapped in occlusion query 1.
        if let Some(occ) = occ_heap {
            host.begin_query(gfx, occ, 1)?;
        }
        host.set_root_constants(gfx, RootConstants::new(0, &rgba_bits(0.0, 0.0, 1.0, 1.0)))?;
        host.draw(
            gfx,
            gantry_host_api::command::DrawArgs {
                vertex_count: 3,
                first_vertex: 7,
                ..gantry_host_api::command::DrawArgs::new(3)
            },
        )?;
        if let Some(occ) = occ_heap {
            host.end_query(gfx, occ, 1)?;
        }
        host.end_render_pass(gfx)?;

        if let Some(ts) = ts_heap {
            host.write_timestamp(gfx, ts, 1)?;
        }
        if let Some(occ) = occ_heap {
            host.resolve_queries(gfx, QueryRange::new(occ, 0, 2), query_addr)?;
        }
        if let Some(ts) = ts_heap {
            host.resolve_queries(gfx, QueryRange::new(ts, 0, 2), query_addr + 16)?;
        }
        host.barriers(
            gfx,
            &[
                Barrier::texture(
                    color_tex,
                    SubresourceRange::single(TextureAspect::Color),
                    RenderTarget,
                    CopySource,
                ),
                Barrier::buffer(query_buf, CopyDest, CopySource),
            ],
        )?;
        host.copy_texture_to_buffer(
            gfx,
            &rows(
                readback,
                0,
                SIDE * 4,
                at(color_tex, TextureAspect::Color, 0, 0, 0, 0),
                Extent3::texture_2d(SIDE, SIDE),
            ),
        )?;
        host.copy_buffer(
            gfx,
            &BufferCopy::new(BufferRange::new(query_buf, 0, 32), readback, 512),
        )?;
        host.end_command_list(gfx)?;

        host.submit(&SubmitDesc::new(&[gfx]).signalling(fence, 2))?;
        host.wait_fence(fence, 2, Some(DEADLINE_NS))?;

        let rb = read_bytes(readback, READBACK_BYTES)?;

        // Verify dispatch_indirect output matches init_bytes verbatim.
        ensure!(
            rb[256..256 + init_bytes.len()] == init_bytes[..],
            "dispatch_indirect output mismatch"
        );

        // Verify pixels: top-left 4x4 (0..4, 0..4) is green [0, 255, 0, 255],
        // elsewhere is red [255, 0, 0, 255].
        for y in 0..SIDE {
            for x in 0..SIDE {
                let off = ((y * SIDE + x) * 4) as usize;
                let px = [rb[off], rb[off + 1], rb[off + 2], rb[off + 3]];
                let expected = if x < 4 && y < 4 {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                };
                ensure!(
                    px == expected,
                    "indirect draw pixel ({x},{y}) = {px:?}, expected {expected:?}"
                );
            }
        }

        // Verify selective depth-only clear updated depth=0.625, and stencil-only clear
        // plus `(None, None)` no-op preserved depth=0.625.
        for i in 0..(SIDE * SIDE) as usize {
            let d0 = f32::from_le_bytes([
                rb[768 + i * 4],
                rb[768 + i * 4 + 1],
                rb[768 + i * 4 + 2],
                rb[768 + i * 4 + 3],
            ]);
            let d1 = f32::from_le_bytes([
                rb[1280 + i * 4],
                rb[1280 + i * 4 + 1],
                rb[1280 + i * 4 + 2],
                rb[1280 + i * 4 + 3],
            ]);
            ensure!(d0 == 0.625, "depth-only clear texel {i} depth={d0}");
            ensure!(
                d1 == 0.625,
                "stencil-only clear texel {i} clobbered depth={d1}"
            );
        }

        // Verify occlusion and timestamp queries.
        let qword =
            |off: usize| -> u64 { u64::from_le_bytes(rb[off..off + 8].try_into().unwrap()) };
        let occ0 = qword(512);
        let occ1 = qword(520);
        let ts0 = qword(528);
        let ts1 = qword(536);
        if occ_heap.is_some() {
            ensure!(occ0 > 0, "visible occlusion query 0 returned {occ0}");
            ensure!(occ1 == 0, "occluded query 1 returned {occ1}");
        }
        if ts_heap.is_some() {
            ensure!(ts1 >= ts0, "timestamps went backward: {ts0} -> {ts1}");
        }

        host.wait_idle()?;
        if let Some(occ) = occ_heap {
            host.destroy_query_heap(occ);
        }
        if let Some(ts) = ts_heap {
            host.destroy_query_heap(ts);
        }
        host.destroy_fence(fence);
        host.destroy_command_list(gfx);
        host.destroy_command_list(cmp);
        host.destroy_buffer(readback);
        host.destroy_buffer(query_buf);
        host.destroy_texture_view(ds_view);
        host.destroy_texture(ds_tex);
        host.destroy_texture_view(color_view);
        host.destroy_texture(color_tex);
        host.destroy_graphics_pipeline(gfx_pipe);
        host.destroy_root_signature(gfx_sig);
        host.destroy_compute_pipeline(compute_pipe);
        host.destroy_root_signature(compute_sig);
        host.destroy_buffer(i_buf);
        host.destroy_buffer(v_buf);
        host.destroy_buffer(dispatch_out);
        host.destroy_buffer(indirect_buf);
        host.destroy_buffer(srv_buf);

        Ok(format!(
            "indirect draw/indexed/dispatch 8x8 exact | queries occ=({occ0},{occ1}) ts=({ts0}->{ts1}, {} Hz) | selective depth=0.625 stencil=0x3C",
            features.timestamp_frequency
        ))
    }
}
