//! Opt-in `BvhMode::StubMiss` GPU proof (`texload --bvh-stub`).
//!
//! Compiles one compute program containing both `image_bvh_intersect_ray`
//! (`a16 = 0`, full EXEC) and `image_bvh64_intersect_ray` (`a16 = 1`, narrowed
//! EXEC with sentinel prefill):
//! 1. Verifies default `emit_compute_root` (`BvhMode::Refuse`) refuses by exact
//!    opcode name `"image_bvh_intersect_ray"`.
//! 2. Verifies `emit_compute_root_with` under `BvhMode::StubMiss` emits zero
//!    RFC 0005 texture reflection and zero subgroup requirement.
//! 3. Runs 64 invocations on `VkHost` with `--validation` and checks all 512
//!    output dwords bit for bit: `[0xFFFF_FFFF; 4]` for every lane's
//!    `image_bvh_intersect_ray` result, `[0xFFFF_FFFF; 4]` on even lanes for
//!    `image_bvh64_intersect_ray`, and preserved sentinels
//!    `[0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]` on odd lanes.
//!
//! `crates/gfx10-spv/src/spirv/tests/bvh.rs` mirrors `BVH_STUB_WORDS`
//! word-for-word; change both.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootDescriptor, SubmitDesc,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_compute_root, emit_compute_root_with, BvhMode, EmitOptions, RootBlock, RootShape,
    SgprBinding,
};
use gfx10_spv::ShaderError;

const DEADLINE_NS: u64 = 10_000_000_000;
const LANES: u32 = 64;
const OUT_BYTES: u64 = LANES as u64 * 32;
const SENTINELS: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];

/// Hand-encoded wave32 compute shader mirrored in `spirv/tests/bvh.rs`:
///
/// ```text
/// s_buffer_load_dwordx4 s[8:11], s[4:7], null
/// v_mov_b32       v1, v0
/// v_mov_b32       v2..v11, 0
/// image_bvh_intersect_ray v[12:15], v[1:11], s[8:11] dmask:0xf unorm r128
/// v_mov_b32       v16..v19, SENTINELS[0..4]
/// s_mov_b64       s[12:13], exec
/// v_and_b32       v20, 1, v0
/// v_cmpx_eq_u32   0, v20
/// image_bvh64_intersect_ray v[16:19], v[1:9], s[8:11] dmask:0xf unorm r128 a16
/// s_mov_b64       exec, s[12:13]
/// v_lshlrev_b32   v21, 5, v0
/// buffer_store_dwordx4 v[12:15], v21, s[0:3], null offen
/// buffer_store_dwordx4 v[16:19], v21, s[0:3], null offen offset:16
/// s_endpgm
/// ```
const BVH_STUB_WORDS: [u32; 35] = [
    0xF428_0202,
    0xFA00_0000, // s_buffer_load_dwordx4 s[8:11], s[4:7], null
    0x7E02_0300, // v_mov_b32 v1, v0
    0x7E04_0280, // v_mov_b32 v2, 0
    0x7E06_0280, // v_mov_b32 v3, 0
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0A_0280, // v_mov_b32 v5, 0
    0x7E0C_0280, // v_mov_b32 v6, 0
    0x7E0E_0280, // v_mov_b32 v7, 0
    0x7E10_0280, // v_mov_b32 v8, 0
    0x7E12_0280, // v_mov_b32 v9, 0
    0x7E14_0280, // v_mov_b32 v10, 0
    0x7E16_0280, // v_mov_b32 v11, 0
    0xF198_9F01,
    0x0002_0C01, // image_bvh_intersect_ray v[12:15], v[1:11], s[8:11] dmask:0xf unorm r128
    0x7E20_02FF,
    SENTINELS[0], // v_mov_b32 v16, 0x1111_1111
    0x7E22_02FF,
    SENTINELS[1], // v_mov_b32 v17, 0x2222_2222
    0x7E24_02FF,
    SENTINELS[2], // v_mov_b32 v18, 0x3333_3333
    0x7E26_02FF,
    SENTINELS[3], // v_mov_b32 v19, 0x4444_4444
    0xBE8C_047E,  // s_mov_b64 s[12:13], exec
    0x3628_0081,  // v_and_b32 v20, 1, v0
    0x7DA4_2880,  // v_cmpx_eq_u32 0, v20
    0xF19C_9F01,
    0x4002_1001, // image_bvh64_intersect_ray v[16:19], v[1:9], s[8:11] dmask:0xf unorm r128 a16
    0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    0x342A_0085, // v_lshlrev_b32 v21, 5, v0
    0xE078_1000,
    0x7D00_0C15, // buffer_store_dwordx4 v[12:15], v21, s[0:3], null offen
    0xE078_1010,
    0x7D00_1015, // buffer_store_dwordx4 v[16:19], v21, s[0:3], null offen offset:16
    0xBF81_0000, // s_endpgm
];

pub fn run(context: Context) -> Result<()> {
    let device_name = context.name.clone();
    let code: Vec<u8> = BVH_STUB_WORDS
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let program = gfx10_spv::ir::build(&code, false, 24)?;
    let thread_id = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, value)| *value)
        .ok_or_else(|| anyhow!("program does not read v0"))?;
    let io = Io {
        inputs: vec![(thread_id, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Descriptor, RootShape::Descriptor], false)?;
    let mut bindings = Vec::new();
    bindings.extend((0..4).map(|d| (d as u8, SgprBinding::Descriptor { field: 0, dword: d })));
    bindings.extend((0..4).map(|d| (4 + d as u8, SgprBinding::Descriptor { field: 1, dword: d })));

    match emit_compute_root(&program, &io, &root, &bindings, [LANES, 1, 1], 0) {
        Err(ShaderError::Unsupported {
            what: "image_bvh_intersect_ray",
            ..
        }) => {}
        other => {
            return Err(anyhow!(
                "default emit_compute_root must refuse image_bvh_intersect_ray, got {other:?}"
            ));
        }
    }

    let module = emit_compute_root_with(
        &program,
        &io,
        &root,
        &bindings,
        [LANES, 1, 1],
        0,
        EmitOptions::default().with_bvh_mode(BvhMode::StubMiss),
    )?;
    ensure!(
        module.texture.is_none(),
        "StubMiss module must declare no RFC 0005 texture reflection"
    );
    ensure!(
        module.required_subgroup_size.is_none(),
        "StubMiss module must stay lane-local"
    );

    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
    let summary = run_on_host(&*host, &module.words)?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!("device: {device_name} | {summary}");
    Ok(())
}

fn run_on_host(host: &dyn HostGpu, spirv: &[u32]) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};

    let tsharp_words: [u32; 4] = [0x0000_1000, 0x0000_0000, 0x0000_0003, 0x8000_0000];
    let tsharp_bytes: Vec<u8> = tsharp_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tsharp_up = host.create_buffer(
        &BufferDesc::new(
            16,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut map = host.map_buffer(tsharp_up, 0, 16)?;
    map.write(0, &tsharp_bytes)?;
    host.unmap_buffer(map);

    let tsharp_buf = host.create_buffer(&BufferDesc::new(
        16,
        BufferUsage {
            shader_read: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let out_buf = host.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = host.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let sig = host.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
    ]))?;
    let pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(spirv), "main"),
    ))?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[
            Barrier::buffer(tsharp_buf, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(tsharp_up, 0, 16), tsharp_buf, 0),
    )?;
    host.barriers(
        list,
        &[Barrier::buffer(tsharp_buf, CopyDest, ShaderResource)],
    )?;
    host.bind_compute_pipeline(list, pipe)?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: host.buffer_address(out_buf)?,
            size: OUT_BYTES,
        },
    )?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 1,
            address: host.buffer_address(tsharp_buf)?,
            size: 16,
        },
    )?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    host.end_command_list(list)?;

    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    let mut rmap = host.map_buffer(readback, 0, OUT_BYTES)?;
    rmap.read(0, &mut raw)?;
    host.unmap_buffer(rmap);

    let words: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for lane in 0..LANES as usize {
        let base = lane * 8;
        let bvh32 = &words[base..base + 4];
        ensure!(
            bvh32 == [u32::MAX; 4],
            "lane {lane} bvh32 got {bvh32:08X?}, expected [0xFFFF_FFFF; 4]"
        );
        let bvh64 = &words[base + 4..base + 8];
        let want = if lane % 2 == 0 {
            [u32::MAX; 4]
        } else {
            SENTINELS
        };
        ensure!(
            bvh64 == want,
            "lane {lane} bvh64 a16 masked got {bvh64:08X?}, expected {want:08X?}"
        );
    }

    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_compute_pipeline(pipe);
    host.destroy_root_signature(sig);
    host.destroy_buffer(readback);
    host.destroy_buffer(out_buf);
    host.destroy_buffer(tsharp_buf);
    host.destroy_buffer(tsharp_up);

    Ok(format!(
        "bvh_stub ok: bvh32={LANES}/{LANES} a16_wide_masked={LANES}/{LANES} default_refusal=image_bvh_intersect_ray"
    ))
}
