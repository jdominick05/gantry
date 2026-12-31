//! Sampling a freed or never-written slot of RFC 0005's fixed texture set
//! reads zero and keeps the Vulkan device alive without validation errors.
//!
//! Needs a Vulkan 1.3 device, like the conformance tests: without
//! `GANTRY_VKHOST_CONFORMANCE=1` it prints a `SKIPPED:` line and returns, and
//! `GANTRY_VKHOST_DEVICE=N` picks the device. The context has the validation
//! layer with synchronization validation on.

use gantry_host::context::{validation_errors, Context};
use gantry_host::texture::{
    TranslatedImageDescriptor, TranslatedSamplerDescriptor, FORMAT_RGBA8_UNORM,
};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, DispatchArgs, Extent3, Offset3, RootConstants,
    SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{AddressMode, Filter, SamplerDesc};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{BufferId, HostGpu};
use gfx10_spv::io::Io;
use gfx10_spv::spirv::emit_compute;

const ENABLE: &str = "GANTRY_VKHOST_CONFORMANCE";
const DEVICE: &str = "GANTRY_VKHOST_DEVICE";
const DEADLINE_NS: u64 = 10_000_000_000;
const SIZE: u32 = 4;
const TEXEL: [u8; 4] = [255, 128, 64, 255];
const TABLE_BYTES: u64 = 32 + 16;
const OUTPUT_BYTES: u64 = 16;

/// One-invocation GFX10 compute program:
/// - `s[0:1]`: GPU address of a plain buffer containing a 32-byte T# (+0) and
///   a 16-byte S# (+32) — not a descriptor heap, so heap scrubbing does not
///   zero the T# when the view is destroyed;
/// - `s[2:3]`: GPU address of the 16-byte output buffer (`[f32; 4]`).
///
/// Samples `(0.5, 0.5)` through the T# and S# and writes the four floats.
const PROGRAM: [u32; 21] = [
    0xF40C_0200, // s_load_dwordx8 s[8:15], s[0:1], null
    0xFA00_0000,
    0xF408_0400, // s_load_dwordx4 s[16:19], s[0:1], 32
    0xFA00_0020,
    0x7E0C_02FF, // v_mov_b32 v6, 0.5
    0x3F00_0000,
    0x7E0E_02FF, // v_mov_b32 v7, 0.5
    0x3F00_0000,
    0xF080_0F08, // image_sample v[8:11], v[6:7], s[8:15], s[16:19] dmask:0xf dim:2D
    0x0082_0806,
    0x7E0A_02FF, // v_mov_b32 v5, 0
    0x0000_0000,
    0xDC70_8000, // global_store_dword v5, v8, s[2:3]
    0x0002_0805,
    0xDC70_8004, // global_store_dword v5, v9, s[2:3] offset:4
    0x0002_0905,
    0xDC70_8008, // global_store_dword v5, v10, s[2:3] offset:8
    0x0002_0A05,
    0xDC70_800C, // global_store_dword v5, v11, s[2:3] offset:12
    0x0002_0B05,
    0xBF81_0000, // s_endpgm
];

fn write_buf(host: &dyn HostGpu, buffer: BufferId, bytes: &[u8]) {
    let mut map = host
        .map_buffer(buffer, 0, bytes.len() as u64)
        .expect("map upload buffer");
    map.write(0, bytes).expect("write upload buffer");
    host.unmap_buffer(map);
}

fn read_floats(host: &dyn HostGpu, buffer: BufferId) -> [f32; 4] {
    let mut bytes = [0u8; 16];
    let mut map = host.map_buffer(buffer, 0, 16).expect("map output buffer");
    map.read(0, &mut bytes).expect("read output buffer");
    host.unmap_buffer(map);
    [
        f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        f32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        f32::from_le_bytes(bytes[12..16].try_into().unwrap()),
    ]
}

fn write_table(host: &dyn HostGpu, table: BufferId, image_slot: u32, sampler_slot: u32) {
    let t_sharp = TranslatedImageDescriptor::new(image_slot, FORMAT_RGBA8_UNORM, SIZE, SIZE)
        .expect("translated T#");
    let s_sharp = TranslatedSamplerDescriptor::nearest_clamp(sampler_slot).expect("translated S#");
    let mut bytes = Vec::with_capacity(TABLE_BYTES as usize);
    for word in t_sharp.words() {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for word in s_sharp.words() {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    write_buf(host, table, &bytes);
}

fn sample_once(
    host: &VkHost,
    pipeline: gantry_host_api::ComputePipelineId,
    table_addr: u64,
    output: BufferId,
    output_addr: u64,
    fence: gantry_host_api::FenceId,
    signal_value: u64,
) -> [f32; 4] {
    write_buf(host, output, &[0xEE; OUTPUT_BYTES as usize]);
    let list = host
        .create_command_list(CommandListKind::Compute)
        .expect("compute command list");
    host.begin_command_list(list).expect("begin");
    host.barriers(
        list,
        &[Barrier::buffer(
            output,
            ResourceState::Common,
            ResourceState::UnorderedAccess,
        )],
    )
    .expect("barrier");
    host.bind_compute_pipeline(list, pipeline)
        .expect("bind compute pipeline");
    let constants = [
        table_addr as u32,
        (table_addr >> 32) as u32,
        output_addr as u32,
        (output_addr >> 32) as u32,
    ];
    host.set_root_constants(list, RootConstants::new(0, &constants))
        .expect("root constants");
    host.dispatch(list, DispatchArgs::new(1, 1, 1))
        .expect("dispatch");
    host.end_command_list(list).expect("end");
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, signal_value))
        .expect("submit");
    host.wait_fence(fence, signal_value, Some(DEADLINE_NS))
        .expect("wait fence");
    host.destroy_command_list(list);
    read_floats(host, output)
}

#[test]
fn sampling_a_freed_or_unwritten_slot_reads_zero_and_keeps_the_device_alive() {
    if std::env::var(ENABLE).as_deref() != Ok("1") {
        println!("SKIPPED: {ENABLE} is not 1; the stale slot test did not run");
        return;
    }
    let device = std::env::var(DEVICE).map_or(0, |index| {
        index
            .parse()
            .unwrap_or_else(|_| panic!("{DEVICE}={index:?} is not a device index"))
    });
    let before = validation_errors();
    {
        let context = Context::new(true, Some(device), None).expect("a headless Vulkan device");
        let host = VkHost::new(context).expect("a VkHost");
        if host.texture_binding_path().is_none() {
            println!("SKIPPED: device has no fixed texture set");
            return;
        }
        let null_descriptor = host.context().features.null_descriptor;
        let counts = host.texture_slot_counts().expect("slot counts");

        let code_bytes: Vec<u8> = PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = gfx10_spv::ir::build(&code_bytes, false, 32).expect("decode ISA");
        let io = Io {
            inputs: Vec::new(),
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute(&program, &io, 4, [1, 1, 1]).expect("emit SPIR-V");

        let params = [RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }];
        let signature = host
            .create_root_signature(&RootSignatureDesc::new(&params))
            .expect("root signature");
        let pipeline = host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                signature,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&module.words),
                    "main",
                ),
            ))
            .expect("compute pipeline");

        let format = Format::R8G8B8A8Unorm;
        let colour = SubresourceRange::single(TextureAspect::Color);
        let texture = host
            .create_texture(&TextureDesc::texture_2d(
                SIZE,
                SIZE,
                format,
                TextureUsage::SAMPLED,
            ))
            .expect("texture");
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))
            .expect("texture view");
        let upload = host
            .create_buffer(
                &BufferDesc::new(
                    u64::from(SIZE * SIZE * 4),
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("upload buffer");
        let texels: Vec<u8> = (0..SIZE * SIZE).flat_map(|_| TEXEL).collect();
        write_buf(&host, upload, &texels);

        let table = host
            .create_buffer(
                &BufferDesc::new(
                    TABLE_BYTES,
                    BufferUsage {
                        shader_read: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("table buffer");
        let output = host
            .create_buffer(
                &BufferDesc::new(
                    OUTPUT_BYTES,
                    BufferUsage {
                        unordered_access: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("output buffer");
        let table_addr = host.buffer_address(table).expect("table address");
        let output_addr = host.buffer_address(output).expect("output address");
        let fence = host.create_fence(0).expect("fence");

        // Upload the texture and transition it to ShaderResource.
        let init_list = host
            .create_command_list(CommandListKind::Compute)
            .expect("init list");
        host.begin_command_list(init_list).expect("begin init");
        host.barriers(
            init_list,
            &[Barrier::texture(
                texture,
                colour,
                ResourceState::Common,
                ResourceState::CopyDest,
            )],
        )
        .expect("barrier to copy dst");
        host.copy_buffer_to_texture(
            init_list,
            &BufferTextureCopy {
                buffer: upload,
                buffer_offset: 0,
                row_pitch: 4 * SIZE,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture,
                    subresource: colour,
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(SIZE, SIZE),
            },
        )
        .expect("copy to texture");
        host.barriers(
            init_list,
            &[Barrier::texture(
                texture,
                colour,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            )],
        )
        .expect("barrier to shader resource");
        host.end_command_list(init_list).expect("end init");
        host.submit(&SubmitDesc::new(&[init_list]).signalling(fence, 1))
            .expect("submit init");
        host.wait_fence(fence, 1, Some(DEADLINE_NS))
            .expect("wait init");
        host.destroy_command_list(init_list);
        host.destroy_buffer(upload);

        // Allocate the view's image slot and a nearest/clamp sampler slot.
        let image_slot = host.image_slot(view).expect("image slot");
        assert_ne!(image_slot, 0);
        let sampler_slot = host
            .acquire_sampler_slot(&SamplerDesc {
                filter: Filter::Nearest,
                address_u: AddressMode::Clamp,
                address_v: AddressMode::Clamp,
                address_w: AddressMode::Clamp,
                ..SamplerDesc::default()
            })
            .expect("sampler slot");
        assert_ne!(sampler_slot, 0);

        // 1. Live slot reads the uploaded non-zero texel.
        write_table(&host, table, image_slot, sampler_slot);
        let live = sample_once(&host, pipeline, table_addr, output, output_addr, fence, 2);
        let live_bytes = live.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
        assert_eq!(
            live_bytes, TEXEL,
            "live slot {image_slot} read {live:?}, expected {TEXEL:?}"
        );

        // 2. Destroy the view and texture, and wait idle so the slot is really
        // given back (overwritten with the harmless descriptor) and the
        // VkImageView/VkImage are destroyed.
        host.destroy_texture_view(view);
        host.destroy_texture(texture);
        host.wait_idle().expect("wait idle after destroy");

        // 3. Re-dispatch sampling the EXACT same raw slot (still in `table`):
        // must not lose the device and must return zero (Vulkan nullDescriptor
        // allows alpha 0.0 or 1.0; sentinel returns 0.0).
        let stale = sample_once(&host, pipeline, table_addr, output, output_addr, fence, 3);
        assert_eq!(
            &stale[0..3],
            &[0.0, 0.0, 0.0],
            "freed slot {image_slot} read {stale:?}, expected zero RGB"
        );
        if null_descriptor {
            assert!(
                stale[3] == 0.0 || stale[3] == 1.0,
                "freed slot {image_slot} alpha read {}, expected 0.0 or 1.0 under nullDescriptor",
                stale[3]
            );
        } else {
            assert_eq!(
                stale[3], 0.0,
                "freed slot {image_slot} alpha read {}, expected 0.0 from sentinel",
                stale[3]
            );
        }

        // 4. Also sample a never-written slot (if the set has at least 3 slots).
        if counts.images > image_slot + 1 {
            let unwritten_slot = image_slot + 1;
            write_table(&host, table, unwritten_slot, sampler_slot);
            let unwritten = sample_once(&host, pipeline, table_addr, output, output_addr, fence, 4);
            assert_eq!(
                &unwritten[0..3],
                &[0.0, 0.0, 0.0],
                "unwritten slot {unwritten_slot} read {unwritten:?}, expected zero RGB"
            );
            if null_descriptor {
                assert!(
                    unwritten[3] == 0.0 || unwritten[3] == 1.0,
                    "unwritten slot {unwritten_slot} alpha read {}, expected 0.0 or 1.0",
                    unwritten[3]
                );
            } else {
                assert_eq!(
                    unwritten[3], 0.0,
                    "unwritten slot {unwritten_slot} alpha read {}, expected 0.0",
                    unwritten[3]
                );
            }
        }

        // Device must still be alive.
        host.wait_idle().expect("device must remain alive");

        host.release_sampler_slot(sampler_slot);
        host.wait_idle().expect("final wait idle");
        host.destroy_fence(fence);
        host.destroy_compute_pipeline(pipeline);
        host.destroy_root_signature(signature);
        host.destroy_buffer(table);
        host.destroy_buffer(output);
    }
    assert_eq!(
        validation_errors() - before,
        0,
        "Vulkan validation errors during stale slot test"
    );
}
