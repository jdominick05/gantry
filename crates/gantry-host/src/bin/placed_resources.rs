//! RFC 0021: Placed resources & aliased GPU heaps proof on `VkHost`.
//!
//! Demonstrates:
//! 1. Querying `buffer_memory_requirements` and `texture_memory_requirements`.
//! 2. Allocating one `MemoryClass::Device` heap large enough to alias both a
//!    256-byte compute output buffer and a 64x64 `R8G8B8A8Unorm` render target
//!    at offset 0, plus `MemoryClass::Upload` and `MemoryClass::Readback` heaps
//!    holding placed staging buffers.
//! 3. Dispatching a hand-assembled GFX10.3 compute shader writing deterministic
//!    words into placed buffer A at offset 0, reading back and verifying every
//!    word.
//! 4. Aliasing placed 2D texture B at the exact same offset 0 of the Device
//!    heap, issuing a `global_barriers` aliasing dependency + layout transition
//!    `Undefined -> RenderTarget`, clearing B to a known RGBA colour, copying B
//!    to the placed Readback buffer, and verifying every pixel.
//! 5. Destroying the heap handles before the placed resources (`Arc<HeapBacking>`
//!    keeps `VkDeviceMemory` alive until all bound resources are destroyed),
//!    then destroying the resources with 0 Vulkan validation errors.
//!
//! `cargo run --release --bin placed_resources -- [--device N] [--validation]`

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, ColorAttachment, CommandListKind,
    DispatchArgs, Extent3, RenderPassDesc, RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu, MemoryHeapDesc};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

const THREADS: u32 = 64;
const BUF_BYTES: u64 = (THREADS * 4) as u64;
const TEX_W: u32 = 64;
const TEX_H: u32 = 64;
const TEX_BYTES: u64 = (TEX_W * TEX_H * 4) as u64;
const DEADLINE_NS: u64 = 5_000_000_000;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(context)
}

fn compile_write_tid_cs() -> Result<Vec<u32>> {
    // v_lshlrev_b32 v1, 2, v0              (byte offset = tid * 4)
    // v_add_nc_u32 v2, 16, v0              (value = tid + 16)
    // buffer_store_dword v2, v1, s[0:3], 0 offen
    // s_endpgm
    let words: [u32; 5] = [
        0x3402_0082,
        0x4A04_0090,
        0xE070_1000,
        0x8000_0201,
        0xBF81_0000,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&bytes, false, 8)?;
    let thread_val = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, val)| *val)
        .ok_or_else(|| anyhow!("v0 is not an input"))?;
    let io = Io {
        inputs: vec![(thread_val, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
    ];
    let module = emit_compute_root(&program, &io, &root_block, &bindings, [THREADS, 1, 1], 0)?;
    Ok(module.words)
}

fn run(context: Context) -> Result<()> {
    let name = context.name.clone();
    let host = VkHost::new(context)?;
    ensure!(
        host.features().placed_resources,
        "VkHost must report Features::placed_resources"
    );

    let buf_desc = BufferDesc::new(
        BUF_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    );
    let tex_desc = TextureDesc::texture_2d(
        TEX_W,
        TEX_H,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    );

    let buf_req = host.buffer_memory_requirements(&buf_desc)?;
    let tex_req = host.texture_memory_requirements(&tex_desc)?;
    let dev_size = buf_req.size.max(tex_req.size).max(64 * 1024);
    let dev_align = buf_req.alignment.max(tex_req.alignment);

    let dev_heap = host.create_heap(
        &MemoryHeapDesc::new(dev_size, MemoryClass::Device).with_alignment(dev_align),
    )?;
    let upload_heap = host.create_heap(&MemoryHeapDesc::new(64 * 1024, MemoryClass::Upload))?;
    let readback_heap = host.create_heap(&MemoryHeapDesc::new(64 * 1024, MemoryClass::Readback))?;

    let upload_buf = host.create_placed_buffer(
        upload_heap,
        0,
        &BufferDesc::new(256, BufferUsage::STAGING).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut map = host.map_buffer(upload_buf, 0, 256)?;
        map.write(0, &[0xA5u8; 256])?;
        host.unmap_buffer(map);
    }

    let readback_buf = host.create_placed_buffer(
        readback_heap,
        0,
        &BufferDesc::new(TEX_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    // 1. Placed compute output buffer A at offset 0 of `dev_heap`.
    let placed_buf = host.create_placed_buffer(dev_heap, 0, &buf_desc)?;
    let buf_addr = host.buffer_address(placed_buf)?;

    let sig = host.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Uav {
        shader_register: 0,
        register_space: 0,
    }]))?;
    let cs_words = compile_write_tid_cs()?;
    let pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&cs_words), "main"),
    ))?;

    let compute_list = host.create_command_list(CommandListKind::Compute)?;
    let gfx_list = host.create_command_list(CommandListKind::Graphics)?;
    host.begin_command_list(compute_list)?;
    host.barriers(
        compute_list,
        &[
            Barrier::buffer(
                placed_buf,
                ResourceState::Common,
                ResourceState::UnorderedAccess,
            ),
            Barrier::buffer(readback_buf, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    host.bind_compute_pipeline(compute_list, pipe)?;
    host.set_root_descriptor(
        compute_list,
        RootDescriptor {
            parameter: 0,
            address: buf_addr,
            size: BUF_BYTES,
        },
    )?;
    host.dispatch(compute_list, DispatchArgs::new(1, 1, 1))?;
    host.barriers(
        compute_list,
        &[Barrier::buffer(
            placed_buf,
            ResourceState::UnorderedAccess,
            ResourceState::CopySource,
        )],
    )?;
    host.copy_buffer(
        compute_list,
        &BufferCopy::new(BufferRange::new(placed_buf, 0, BUF_BYTES), readback_buf, 0),
    )?;
    host.end_command_list(compute_list)?;

    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[compute_list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut buf_out = [0u8; BUF_BYTES as usize];
    {
        let mut map = host.map_buffer(readback_buf, 0, BUF_BYTES)?;
        map.read(0, &mut buf_out)?;
        host.unmap_buffer(map);
    }
    for (i, chunk) in buf_out.chunks_exact(4).enumerate() {
        let got = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let expected = i as u32 + 16;
        ensure!(
            got == expected,
            "placed compute buffer[{i}] = {got}, expected {expected}"
        );
    }

    // 2. Placed 2D texture B aliased at the exact same offset 0 of `dev_heap`.
    let placed_tex = host.create_placed_texture(dev_heap, 0, &tex_desc)?;
    let tex_view = host.create_texture_view(&TextureViewDesc::level_zero(
        placed_tex,
        Format::R8G8B8A8Unorm,
    ))?;

    host.begin_command_list(gfx_list)?;
    // Aliasing dependency: ensure prior buffer reads/writes complete before
    // reinterpreting the same heap memory as an optimal render-target image.
    host.global_barriers(gfx_list, &[GlobalBarrier::FULL])?;
    host.barriers(
        gfx_list,
        &[Barrier::texture(
            placed_tex,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::Undefined,
            ResourceState::RenderTarget,
        )],
    )?;
    let clear_rgba = [0.25f32, 0.5, 0.75, 1.0];
    host.begin_render_pass(
        gfx_list,
        &RenderPassDesc::color(&[ColorAttachment::clear(tex_view, clear_rgba)]),
    )?;
    host.end_render_pass(gfx_list)?;
    host.barriers(
        gfx_list,
        &[Barrier::texture(
            placed_tex,
            SubresourceRange::single(TextureAspect::Color),
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )?;
    host.copy_texture_to_buffer(
        gfx_list,
        &BufferTextureCopy {
            buffer: readback_buf,
            buffer_offset: 0,
            row_pitch: TEX_W * 4,
            slice_pitch: TEX_BYTES as u32,
            texture: TextureSubresource::whole(placed_tex, TextureAspect::Color),
            extent: Extent3::new(TEX_W, TEX_H, 1),
        },
    )?;
    host.end_command_list(gfx_list)?;

    host.submit(&SubmitDesc::new(&[gfx_list]).signalling(fence, 2))?;
    host.wait_fence(fence, 2, Some(DEADLINE_NS))?;

    let mut tex_out = vec![0u8; TEX_BYTES as usize];
    {
        let mut map = host.map_buffer(readback_buf, 0, TEX_BYTES)?;
        map.read(0, &mut tex_out)?;
        host.unmap_buffer(map);
    }
    let expected_px = [64u8, 128, 191, 255];
    for (idx, px) in tex_out.chunks_exact(4).enumerate() {
        ensure!(
            px == expected_px,
            "aliased texture pixel {idx} = {px:?}, expected {expected_px:?}"
        );
    }

    // 3. Destroy heap handles BEFORE the placed resources to prove safe Arc<HeapBacking> lifetime.
    host.destroy_heap(dev_heap);
    host.destroy_heap(upload_heap);
    host.destroy_heap(readback_heap);
    ensure!(
        host.create_placed_buffer(dev_heap, 0, &buf_desc) == Err(GpuError::InvalidHandle),
        "destroyed HeapId must be rejected with InvalidHandle"
    );

    host.destroy_fence(fence);
    host.destroy_command_list(gfx_list);
    host.destroy_command_list(compute_list);
    host.destroy_compute_pipeline(pipe);
    host.destroy_root_signature(sig);
    host.destroy_texture_view(tex_view);
    host.destroy_texture(placed_tex);
    host.destroy_buffer(placed_buf);
    host.destroy_buffer(readback_buf);
    host.destroy_buffer(upload_buf);
    drop(host);

    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {name} | placed_resources: {THREADS}/{THREADS} compute dwords + {TEX_W}x{TEX_H} aliased RGBA8 exact (0 validation errors)"
    );
    Ok(())
}
