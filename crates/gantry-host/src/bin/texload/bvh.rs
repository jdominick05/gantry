//! RFC 0017 BV2/BV3 GPU proof (`texload --bvh`): software `box16` + `box32` +
//! watertight `triangle` (`0..=3`, return modes `0` and `1`)
//! `image_bvh_intersect_ray` (A32 and A16), `image_bvh64_intersect_ray`
//! (wide + narrowed EXEC), and a 2-level synthetic BVH stack-walk shader
//! (5 boxes + 16 triangles) across 64-ray suites, verified bit for bit
//! against the RFC 0017 §5 pure-Rust model with zero Vulkan validation errors.
//!
//! All OOB `Size` test pointers stay strictly inside the allocated BVH buffer's
//! trailing poison granules so the proof is safe on Mesa lavapipe as well as
//! discrete GPUs (RFC 0017 §8.2).

#[path = "bvh_telemetry.rs"]
mod telemetry;
#[path = "bvh_walk.rs"]
mod walk;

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
    emit_compute_root_with, BvhFloatMode, BvhMode, BvhSpec, EmitOptions, RootBlock, RootShape,
    SgprBinding,
};
use std::collections::BTreeMap;

pub(super) struct BvhCli {
    pub(super) float_mode: BvhFloatMode,
    pub(super) bench: bool,
    pub(super) telemetry: bool,
}

pub(super) const DEADLINE_NS: u64 = 10_000_000_000;
pub(super) const LANES: u32 = 64;
const RAY_STRIDE: usize = 64; // 16 dwords per ray record
pub(super) const RAY_BUF_BYTES: u64 = (LANES as usize * RAY_STRIDE) as u64;
pub(super) const OUT_BYTES_16: u64 = LANES as u64 * 16;
const OUT_BYTES_32: u64 = LANES as u64 * 32;
const BVH_ALLOC_BYTES: u64 = 28 * 64 + 256;
const SENTINELS: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];

/// Hand-encoded wave32 compute shader for `image_bvh_intersect_ray` (A32):
/// - `s[0:3]` = root UAV output (`16` bytes/lane)
/// - `s[4:7]` = root SRV T# buffer (`16` bytes)
/// - `s[8:11]` = root SRV ray input (`64` bytes/lane: 11 addr dwords in `[0..11]`)
pub(super) const BVH32_A32_WORDS: [u32; 15] = [
    0xF428_0302,
    0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[4:7], null
    0x3402_0086, // v_lshlrev_b32 v1, 6, v0
    0xE038_1000,
    0x7D02_1001, // buffer_load_dwordx4 v[16:19], v1, s[8:11], null offen offset:0
    0xE038_1010,
    0x7D02_1401, // buffer_load_dwordx4 v[20:23], v1, s[8:11], null offen offset:16
    0xE038_1020,
    0x7D02_1801, // buffer_load_dwordx4 v[24:27], v1, s[8:11], null offen offset:32
    0xF198_9F01,
    0x0003_0C10, // image_bvh_intersect_ray v[12:15], v[16:26], s[12:15] dmask:0xf unorm r128
    0x3404_0084, // v_lshlrev_b32 v2, 4, v0
    0xE078_1000,
    0x7D00_0C02, // buffer_store_dwordx4 v[12:15], v2, s[0:3], null offen offset:0
    0xBF81_0000, // s_endpgm
];

/// Hand-encoded wave32 compute shader for `image_bvh_intersect_ray` (`A16 = 1`):
/// reads 8 addr dwords from `v[16:23]`.
const BVH32_A16_WORDS: [u32; 13] = [
    0xF428_0302,
    0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[4:7], null
    0x3402_0086, // v_lshlrev_b32 v1, 6, v0
    0xE038_1000,
    0x7D02_1001, // buffer_load_dwordx4 v[16:19], v1, s[8:11], null offen offset:0
    0xE038_1010,
    0x7D02_1401, // buffer_load_dwordx4 v[20:23], v1, s[8:11], null offen offset:16
    0xF198_9F01,
    0x4003_0C10, // image_bvh_intersect_ray v[12:15], v[16:23], s[12:15] dmask:0xf unorm r128 a16
    0x3404_0084, // v_lshlrev_b32 v2, 4, v0
    0xE078_1000,
    0x7D00_0C02, // buffer_store_dwordx4 v[12:15], v2, s[0:3], null offen offset:0
    0xBF81_0000, // s_endpgm
];

/// Hand-encoded wave32 compute shader for `image_bvh64_intersect_ray`:
/// runs full-EXEC wide query into `v[12:15]` and even-lane EXEC-masked wide
/// query into sentinel-prefilled `v[8:11]`, storing 32 bytes/lane.
const BVH64_WIDE_WORDS: [u32; 31] = [
    0xF428_0302,
    0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[4:7], null
    0x3402_0086, // v_lshlrev_b32 v1, 6, v0
    0xE038_1000,
    0x7D02_1001, // buffer_load_dwordx4 v[16:19], v1, s[8:11], null offen offset:0
    0xE038_1010,
    0x7D02_1401, // buffer_load_dwordx4 v[20:23], v1, s[8:11], null offen offset:16
    0xE038_1020,
    0x7D02_1801, // buffer_load_dwordx4 v[24:27], v1, s[8:11], null offen offset:32
    0xF19C_9F01,
    0x0003_0C10, // image_bvh64_intersect_ray v[12:15], v[16:27], s[12:15] dmask:0xf unorm r128
    0x7E10_02FF,
    SENTINELS[0], // v_mov_b32 v8, SENTINELS[0]
    0x7E12_02FF,
    SENTINELS[1], // v_mov_b32 v9, SENTINELS[1]
    0x7E14_02FF,
    SENTINELS[2], // v_mov_b32 v10, SENTINELS[2]
    0x7E16_02FF,
    SENTINELS[3], // v_mov_b32 v11, SENTINELS[3]
    0xBE90_047E,  // s_mov_b64 s[16:17], exec
    0x3606_0081,  // v_and_b32 v3, 1, v0
    0x7DA4_0680,  // v_cmpx_eq_u32 0, v3
    0xF19C_9F01,
    0x0003_0810, // image_bvh64_intersect_ray v[8:11], v[16:27], s[12:15] dmask:0xf unorm r128
    0xBEFE_0410, // s_mov_b64 exec, s[16:17]
    0x3404_0085, // v_lshlrev_b32 v2, 5, v0
    0xE078_1000,
    0x7D00_0C02, // buffer_store_dwordx4 v[12:15], v2, s[0:3], null offen offset:0
    0xE078_1010,
    0x7D00_0802, // buffer_store_dwordx4 v[8:11], v2, s[0:3], null offen offset:16
    0xBF81_0000, // s_endpgm
];

pub fn run(context: Context, cli: BvhCli) -> Result<()> {
    let device_name = context.name.clone();
    let spec = BvhSpec::rdna2_public_spec();
    let root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Descriptor,
        ],
        false,
    )?;
    let mut bindings = Vec::new();
    for f in 0..3usize {
        for d in 0..4u32 {
            bindings.push((
                (f * 4 + d as usize) as u8,
                SgprBinding::Descriptor { field: f, dword: d },
            ));
        }
    }

    let compile = |words: &[u32], float_mode: BvhFloatMode| -> Result<Vec<u32>> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let program = gfx10_spv::ir::build(&code, false, 32)?;
        let tid = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == Reg::V(0))
            .map(|(_, val)| *val)
            .ok_or_else(|| anyhow!("bvh shader does not read v0"))?;
        let io = Io {
            inputs: vec![(tid, Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let module = emit_compute_root_with(
            &program,
            &io,
            &root,
            &bindings,
            [LANES, 1, 1],
            0,
            EmitOptions::default()
                .with_bvh_mode(BvhMode::Software(spec))
                .with_bvh_float_mode(float_mode),
        )?;
        ensure!(
            module.texture.is_none(),
            "software BVH module must declare no RFC 0005 texture reflection"
        );
        ensure!(
            module.required_subgroup_size.is_none(),
            "software BVH module must stay lane-local"
        );
        Ok(module.words)
    };

    let host: Box<dyn HostGpu> = Box::new(VkHost::new(context)?);
    let features = host.features();
    let effective_float_mode = match cli.float_mode {
        BvhFloatMode::CheckedPortable => BvhFloatMode::CheckedPortable,
        BvhFloatMode::NativeFloatPreserve => {
            if features.shader_signed_zero_inf_nan_preserve_float32 {
                BvhFloatMode::NativeFloatPreserve
            } else {
                println!(
                    "SKIPPED: bvh native float mode: device lacks shaderSignedZeroInfNanPreserveFloat32; falling back to CheckedPortable"
                );
                BvhFloatMode::CheckedPortable
            }
        }
    };

    let spv_a32 = compile(&BVH32_A32_WORDS, effective_float_mode)?;
    let spv_a16 = compile(&BVH32_A16_WORDS, effective_float_mode)?;
    let spv_wide = compile(&BVH64_WIDE_WORDS, effective_float_mode)?;
    let walk_words = walk::build_walk_words();
    let spv_walk = compile(&walk_words, effective_float_mode)?;

    run_suite(
        &*host,
        spec,
        effective_float_mode,
        &spv_a32,
        &spv_a16,
        &spv_wide,
        &spv_walk,
    )?;

    if cli.telemetry {
        telemetry::run_telemetry_proof(&*host, &device_name, spec, effective_float_mode)?;
    }

    if cli.bench {
        if !features.timestamps || features.timestamp_frequency == 0 {
            println!("SKIPPED: bvh bench: device lacks GPU timestamp queries");
        } else {
            let bench_sig = host.create_root_signature(&RootSignatureDesc::new(&[
                RootParameter::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParameter::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParameter::Srv {
                    shader_register: 1,
                    register_space: 0,
                },
            ]))?;
            let spv_walk_checked = if effective_float_mode == BvhFloatMode::CheckedPortable {
                spv_walk.clone()
            } else {
                compile(&walk_words, BvhFloatMode::CheckedPortable)?
            };
            let (checked_batch_us, checked_disp_us) = walk::bench_walk(
                &*host,
                spec,
                BvhFloatMode::CheckedPortable,
                bench_sig,
                &spv_walk_checked,
            )?;
            if features.shader_signed_zero_inf_nan_preserve_float32 {
                let spv_walk_native = if effective_float_mode == BvhFloatMode::NativeFloatPreserve {
                    spv_walk.clone()
                } else {
                    compile(&walk_words, BvhFloatMode::NativeFloatPreserve)?
                };
                let (native_batch_us, native_disp_us) = walk::bench_walk(
                    &*host,
                    spec,
                    BvhFloatMode::NativeFloatPreserve,
                    bench_sig,
                    &spv_walk_native,
                )?;
                let ratio = if native_batch_us > 0.0 {
                    checked_batch_us / native_batch_us
                } else {
                    0.0
                };
                println!(
                    "device: {device_name} | bvh_bench (2-level walk, {LANES} lanes x {} dispatches, {} samples, warmup={}, freq={}Hz): checked_median={checked_batch_us:.2}us ({checked_disp_us:.3}us/dispatch) native_median={native_batch_us:.2}us ({native_disp_us:.3}us/dispatch) ratio={ratio:.2}x (informational)",
                    walk::BENCH_BATCH,
                    walk::BENCH_SAMPLES,
                    walk::BENCH_WARMUP,
                    features.timestamp_frequency,
                );
            } else {
                println!(
                    "SKIPPED: bvh bench native: device lacks shaderSignedZeroInfNanPreserveFloat32"
                );
                println!(
                    "device: {device_name} | bvh_bench (2-level walk, {LANES} lanes x {} dispatches, {} samples, warmup={}, freq={}Hz): checked_median={checked_batch_us:.2}us ({checked_disp_us:.3}us/dispatch) (informational)",
                    walk::BENCH_BATCH,
                    walk::BENCH_SAMPLES,
                    walk::BENCH_WARMUP,
                    features.timestamp_frequency,
                );
            }
            host.wait_idle()?;
            host.destroy_root_signature(bench_sig);
        }
    }
    drop(host);

    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    match effective_float_mode {
        BvhFloatMode::CheckedPortable => println!(
            "device: {device_name} | bvh model=rdna2_public_spec exact={LANES}/{LANES} a16={LANES}/{LANES} wide={LANES}/{LANES} walk={LANES}/{LANES} model_only=true"
        ),
        BvhFloatMode::NativeFloatPreserve => println!(
            "device: {device_name} | bvh model=rdna2_public_spec float_mode=native exact={LANES}/{LANES} a16={LANES}/{LANES} wide={LANES}/{LANES} walk={LANES}/{LANES} model_only=true"
        ),
    }
    Ok(())
}

fn run_suite(
    host: &dyn HostGpu,
    spec: BvhSpec,
    float_mode: BvhFloatMode,
    spv_a32: &[u32],
    spv_a16: &[u32],
    spv_wide: &[u32],
    spv_walk: &[u32],
) -> Result<()> {
    use ResourceState::{Common, CopyDest, ShaderResource};

    let bvh_buf = host.create_buffer(&BufferDesc::new(
        BVH_ALLOC_BYTES,
        BufferUsage {
            shader_read: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let raw_va = host.buffer_address(bvh_buf)?;
    let align_pad = (256 - (raw_va & 0xFF)) & 0xFF;
    let bvh_base = raw_va + align_pad;
    ensure!(
        bvh_base & 0xFF == 0,
        "BVH base address 0x{bvh_base:X} is not 256-byte aligned"
    );

    let (bvh_bytes, mem_map, nodes) = build_synthetic_bvh(bvh_base);
    ensure!(
        align_pad as usize + bvh_bytes.len() <= BVH_ALLOC_BYTES as usize,
        "BVH payload exceeds buffer"
    );
    let mut upload_bytes = vec![0x5Au8; BVH_ALLOC_BYTES as usize];
    upload_bytes[align_pad as usize..align_pad as usize + bvh_bytes.len()]
        .copy_from_slice(&bvh_bytes);

    let bvh_up = host.create_buffer(
        &BufferDesc::new(
            BVH_ALLOC_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut bmap = host.map_buffer(bvh_up, 0, BVH_ALLOC_BYTES)?;
    bmap.write(0, &upload_bytes)?;
    host.unmap_buffer(bmap);

    let init_list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(init_list)?;
    host.barriers(init_list, &[Barrier::buffer(bvh_buf, Common, CopyDest)])?;
    host.copy_buffer(
        init_list,
        &BufferCopy::new(BufferRange::new(bvh_up, 0, BVH_ALLOC_BYTES), bvh_buf, 0),
    )?;
    host.barriers(
        init_list,
        &[Barrier::buffer(bvh_buf, CopyDest, ShaderResource)],
    )?;
    host.end_command_list(init_list)?;
    let init_fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[init_list]).signalling(init_fence, 1))?;
    host.wait_fence(init_fence, 1, Some(DEADLINE_NS))?;

    let sig = host.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Srv {
            shader_register: 1,
            register_space: 0,
        },
    ]))?;
    let pipe_a32 = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(spv_a32), "main"),
    ))?;
    let pipe_a16 = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(spv_a16), "main"),
    ))?;
    let pipe_wide = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(spv_wide), "main"),
    ))?;

    // 1. A32 64-ray suite across sorted/unsorted, growth g=0/1/255, and triangle return modes 0 & 1.
    let rays_a32 = build_64_a32_rays(&nodes);
    for (label, tsharp) in [
        (
            "a32_sorted_g0_m0",
            make_tsharp(bvh_base, 19, 0, true, false, 8),
        ),
        (
            "a32_sorted_g0_m1",
            make_tsharp(bvh_base, 19, 0, true, true, 8),
        ),
        (
            "a32_unsorted_g0",
            make_tsharp(bvh_base, 19, 0, false, false, 8),
        ),
        (
            "a32_sorted_g1",
            make_tsharp(bvh_base, 19, 1, true, false, 8),
        ),
        (
            "a32_sorted_g255",
            make_tsharp(bvh_base, 19, 255, true, false, 8),
        ),
        ("a32_bad_type", make_tsharp(bvh_base, 19, 0, true, false, 4)),
    ] {
        let mut ray_words = vec![0u32; LANES as usize * 16];
        for (lane, &(ptr, ray)) in rays_a32.iter().enumerate() {
            let base = lane * 16;
            ray_words[base] = ptr as u32;
            ray_words[base + 1] = ray.extent;
            ray_words[base + 2..base + 5].copy_from_slice(&ray.orig);
            ray_words[base + 5..base + 8].copy_from_slice(&ray.dir);
            ray_words[base + 8..base + 11].copy_from_slice(&ray.inv);
        }
        let got = dispatch_and_readback(host, pipe_a32, tsharp, &ray_words, OUT_BYTES_16)?;
        for (lane, &(ptr, ray)) in rays_a32.iter().enumerate() {
            let actual = &got[lane * 4..lane * 4 + 4];
            ensure_matches_oracle(
                label, lane, ptr, actual, spec, float_mode, &mem_map, ray, tsharp,
            )?;
        }
    }

    // 2. A16 64-ray suite (all f16-exact directions & reciprocals, modes 0 & 1).
    let rays_a16 = build_64_a16_rays(&nodes);
    let mut a16_words = vec![0u32; LANES as usize * 16];
    for (lane, &(ptr, ray)) in rays_a16.iter().enumerate() {
        let base = lane * 16;
        a16_words[base] = ptr as u32;
        a16_words[base + 1] = ray.extent;
        a16_words[base + 2..base + 5].copy_from_slice(&ray.orig);
        let d = ray.dir.map(|b| f32_to_f16(f32::from_bits(b)));
        let iv = ray.inv.map(|b| f32_to_f16(f32::from_bits(b)));
        a16_words[base + 5] = u32::from(d[0]) | (u32::from(d[1]) << 16);
        a16_words[base + 6] = u32::from(d[2]) | (u32::from(iv[0]) << 16);
        a16_words[base + 7] = u32::from(iv[1]) | (u32::from(iv[2]) << 16);
    }
    for (label, tri_mode1) in [("a16_m0", false), ("a16_m1", true)] {
        let t_a16 = make_tsharp(bvh_base, 19, 0, true, tri_mode1, 8);
        let got_a16 = dispatch_and_readback(host, pipe_a16, t_a16, &a16_words, OUT_BYTES_16)?;
        for (lane, &(ptr, ray)) in rays_a16.iter().enumerate() {
            let actual = &got_a16[lane * 4..lane * 4 + 4];
            ensure_matches_oracle(
                label, lane, ptr, actual, spec, float_mode, &mem_map, ray, t_a16,
            )?;
        }
    }

    // 3. Wide 64-bit suite (base=0 absolute VA pointers + narrowed EXEC check, modes 0 & 1).
    let mut wide_words = vec![0u32; LANES as usize * 16];
    let mut wide_ptrs = Vec::with_capacity(LANES as usize);
    for (lane, &(ptr32, ray)) in rays_a32.iter().enumerate() {
        let ptr64 = (bvh_base >> 3) + ptr32;
        wide_ptrs.push(ptr64);
        let base = lane * 16;
        wide_words[base] = ptr64 as u32;
        wide_words[base + 1] = (ptr64 >> 32) as u32;
        wide_words[base + 2] = ray.extent;
        wide_words[base + 3..base + 6].copy_from_slice(&ray.orig);
        wide_words[base + 6..base + 9].copy_from_slice(&ray.dir);
        wide_words[base + 9..base + 12].copy_from_slice(&ray.inv);
    }
    for (label, tri_mode1) in [("wide64_m0", false), ("wide64_m1", true)] {
        let t_abs = make_tsharp(0, (bvh_base >> 6) + 19, 0, true, tri_mode1, 8);
        let got_wide = dispatch_and_readback(host, pipe_wide, t_abs, &wide_words, OUT_BYTES_32)?;
        for (lane, &(_, ray)) in rays_a32.iter().enumerate() {
            let ptr64 = wide_ptrs[lane];
            let base = lane * 8;
            let full = &got_wide[base..base + 4];
            ensure_matches_oracle(
                label, lane, ptr64, full, spec, float_mode, &mem_map, ray, t_abs,
            )?;
            let masked = &got_wide[base + 4..base + 8];
            if lane % 2 == 0 {
                ensure!(
                    masked == full,
                    "{label} masked even lane {lane}: got {masked:08X?}, expected {full:08X?}"
                );
            } else {
                ensure!(
                    masked == SENTINELS,
                    "{label} masked odd lane {lane}: got {masked:08X?}, expected {SENTINELS:08X?}"
                );
            }
        }
    }

    // 4. 2-level synthetic BVH stack-walk proof (5 boxes + 16 triangles, 64 rays).
    walk::run_walk_proof(host, spec, float_mode, sig, spv_walk)?;

    host.wait_idle()?;
    host.destroy_command_list(init_list);
    host.destroy_fence(init_fence);
    host.destroy_compute_pipeline(pipe_wide);
    host.destroy_compute_pipeline(pipe_a16);
    host.destroy_compute_pipeline(pipe_a32);
    host.destroy_root_signature(sig);
    host.destroy_buffer(bvh_buf);
    host.destroy_buffer(bvh_up);
    Ok(())
}

pub(super) fn dispatch_and_readback(
    host: &dyn HostGpu,
    pipe: gantry_host_api::handle::ComputePipelineId,
    tsharp: [u32; 4],
    ray_words: &[u32],
    out_bytes: u64,
) -> Result<Vec<u32>> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};

    let tsharp_bytes: Vec<u8> = tsharp.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ray_bytes: Vec<u8> = ray_words.iter().flat_map(|w| w.to_le_bytes()).collect();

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
    let mut tm = host.map_buffer(tsharp_up, 0, 16)?;
    tm.write(0, &tsharp_bytes)?;
    host.unmap_buffer(tm);

    let ray_up = host.create_buffer(
        &BufferDesc::new(
            RAY_BUF_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut rm = host.map_buffer(ray_up, 0, RAY_BUF_BYTES)?;
    rm.write(0, &ray_bytes)?;
    host.unmap_buffer(rm);

    let tsharp_buf = host.create_buffer(&BufferDesc::new(
        16,
        BufferUsage {
            shader_read: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let ray_buf = host.create_buffer(&BufferDesc::new(
        RAY_BUF_BYTES,
        BufferUsage {
            shader_read: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let out_buf = host.create_buffer(&BufferDesc::new(
        out_bytes,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = host.create_buffer(
        &BufferDesc::new(out_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[
            Barrier::buffer(tsharp_buf, Common, CopyDest),
            Barrier::buffer(ray_buf, Common, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(tsharp_up, 0, 16), tsharp_buf, 0),
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(ray_up, 0, RAY_BUF_BYTES), ray_buf, 0),
    )?;
    host.barriers(
        list,
        &[
            Barrier::buffer(tsharp_buf, CopyDest, ShaderResource),
            Barrier::buffer(ray_buf, CopyDest, ShaderResource),
        ],
    )?;
    host.bind_compute_pipeline(list, pipe)?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: host.buffer_address(out_buf)?,
            size: out_bytes,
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
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 2,
            address: host.buffer_address(ray_buf)?,
            size: RAY_BUF_BYTES,
        },
    )?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, out_bytes), readback, 0),
    )?;
    host.end_command_list(list)?;

    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; out_bytes as usize];
    let mut rmap = host.map_buffer(readback, 0, out_bytes)?;
    rmap.read(0, &mut raw)?;
    host.unmap_buffer(rmap);

    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_buffer(readback);
    host.destroy_buffer(out_buf);
    host.destroy_buffer(ray_buf);
    host.destroy_buffer(tsharp_buf);
    host.destroy_buffer(ray_up);
    host.destroy_buffer(tsharp_up);

    Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// ============================================================================
// Synthetic BVH nodes, 64-ray generators, and pure-Rust RFC 0017 §5 oracle.
// ============================================================================

struct Nodes {
    four: u64,
    rev: u64,
    tie: u64,
    tie_tricky: u64,
    special: u64,
    edge: u64,
    range: u64,
    b16: u64,
    b16_nan: u64,
    tri_quad: [u64; 4],
    tri_degen: u64,
    tri_nan: u64,
    tri_oblique: u64,
    oob_b32_straddle: u64,
    oob_b16_in_space: u64,
    oob_tri_in_space: u64,
    oob_b32_in_space: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Ray {
    pub(super) extent: u32,
    pub(super) orig: [u32; 3],
    pub(super) dir: [u32; 3],
    pub(super) inv: [u32; 3],
}

impl Ray {
    pub(super) fn new(extent: f32, orig: [f32; 3], dir: [f32; 3]) -> Self {
        Self::with_inv(
            extent,
            orig,
            dir,
            [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]],
        )
    }

    pub(super) fn with_inv(extent: f32, orig: [f32; 3], dir: [f32; 3], inv: [f32; 3]) -> Self {
        Self {
            extent: extent.to_bits(),
            orig: orig.map(f32::to_bits),
            dir: dir.map(f32::to_bits),
            inv: inv.map(f32::to_bits),
        }
    }
}

pub(super) fn make_tsharp(
    base_addr: u64,
    size_42: u64,
    grow: u8,
    sort: bool,
    tri_mode1: bool,
    ty: u8,
) -> [u32; 4] {
    let base_40 = base_addr >> 8;
    [
        base_40 as u32,
        (((base_40 >> 32) as u32) & 0xFF) | (u32::from(grow) << 23) | (u32::from(sort) << 31),
        size_42 as u32,
        (((size_42 >> 32) as u32) & 0x3FF)
            | (u32::from(tri_mode1) << 24)
            | (u32::from(ty & 0xF) << 28),
    ]
}

pub(super) fn f32_aabb(lo: [f32; 3], hi: [f32; 3]) -> ([u32; 3], [u32; 3]) {
    (lo.map(f32::to_bits), hi.map(f32::to_bits))
}

pub(super) fn f16_aabb(lo: [f32; 3], hi: [f32; 3]) -> ([u16; 3], [u16; 3]) {
    (lo.map(f32_to_f16), hi.map(f32_to_f16))
}

pub(super) fn put_box32(
    words: &mut [u32],
    gran: usize,
    children: [u32; 4],
    bounds: [([u32; 3], [u32; 3]); 4],
) -> u64 {
    let off = gran * 16;
    words[off..off + 4].copy_from_slice(&children);
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        let b = off + 4 + i * 6;
        words[b..b + 3].copy_from_slice(&lo);
        words[b + 3..b + 6].copy_from_slice(&hi);
    }
    words[off + 28..off + 32].fill(0);
    ((gran as u64) << 3) | 5
}

pub(super) fn put_box16(
    words: &mut [u32],
    gran: usize,
    children: [u32; 4],
    bounds: [([u16; 3], [u16; 3]); 4],
) -> u64 {
    let off = gran * 16;
    words[off..off + 4].copy_from_slice(&children);
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        let b = off + 4 + i * 3;
        words[b] = u32::from(lo[0]) | (u32::from(lo[1]) << 16);
        words[b + 1] = u32::from(lo[2]) | (u32::from(hi[0]) << 16);
        words[b + 2] = u32::from(hi[1]) | (u32::from(hi[2]) << 16);
    }
    ((gran as u64) << 3) | 4
}

pub(super) fn put_tri_node(
    words: &mut [u32],
    gran: usize,
    verts: [[u32; 3]; 5],
    tri_id: u32,
) -> [u64; 4] {
    let off = gran * 16;
    for (vi, v) in verts.iter().enumerate() {
        words[off + vi * 3..off + vi * 3 + 3].copy_from_slice(v);
    }
    words[off + 15] = tri_id;
    std::array::from_fn(|tag| ((gran as u64) << 3) | tag as u64)
}

fn build_synthetic_bvh(bvh_base: u64) -> (Vec<u8>, BTreeMap<u64, u32>, Nodes) {
    let mut words = vec![0x5A5A_5A5Au32; 28 * 16];

    let four = put_box32(
        &mut words,
        0,
        [0x8000_0105, 0xDEAD_BEE5, 0xCAFE_BAB5, 0x1234_5674],
        [
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
        ],
    );
    let rev = put_box32(
        &mut words,
        2,
        [0x1234_5674, 0xCAFE_BAB5, 0xDEAD_BEE5, 0x8000_0105],
        [
            f32_aabb([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
        ],
    );
    let tie = put_box32(
        &mut words,
        4,
        [0x1005, 0x2005, 0x3005, 0x4005],
        [
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 7.0]),
            f32_aabb([10.0, 10.0, 5.0], [11.0, 11.0, 7.0]),
            f32_aabb([-1.0, -1.0, 5.0], [1.0, 1.0, 8.0]),
            f32_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
        ],
    );
    let tie_tricky = put_box32(
        &mut words,
        6,
        [0xA005, 0xB005, 0xC005, 0xD005],
        [
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 12.0]),
            f32_aabb([-1.0, -1.0, 10.0], [1.0, 1.0, 13.0]),
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            f32_aabb([-1.0, -1.0, 20.0], [1.0, 1.0, 21.0]),
        ],
    );
    let special = put_box32(
        &mut words,
        8,
        [0x1115, u32::MAX, 0x3335, 0x4445],
        [
            f32_aabb([-1.0, -1.0, 3.0], [1.0, 1.0, 5.0]),
            f32_aabb([-100.0, -100.0, -100.0], [100.0, 100.0, 100.0]),
            (
                [0x7FC0_0001, 0, 0],
                [1.0f32.to_bits(), 1.0f32.to_bits(), 5.0f32.to_bits()],
            ),
            f32_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 6.0]),
        ],
    );
    let edge = put_box32(
        &mut words,
        10,
        [0x5005, 0x6005, 0x7005, 0x8005],
        [
            f32_aabb([f32::NEG_INFINITY, -1.0, 2.0], [f32::INFINITY, 1.0, 4.0]),
            f32_aabb([-1.0, -1.0, -5.0], [1.0, 1.0, -1.0]),
            f32_aabb([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]),
            f32_aabb([3.0, 7.0, 47.0], [4.0, 8.0, 47.0]),
        ],
    );
    let range = put_box32(
        &mut words,
        12,
        [0x9005, 0x9105, 0x9205, 0x9305],
        [
            f32_aabb(
                [-1.0, -1.0, f32::from_bits(0x5F80_0000)],
                [1.0, 1.0, f32::from_bits(0x6000_0000)],
            ),
            f32_aabb(
                [-1.0, -1.0, f32::from_bits(0x1F80_0000)],
                [1.0, 1.0, f32::from_bits(0x2000_0000)],
            ),
            f32_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, f32::from_bits(0x7E80_0000)]),
            (
                [0x0000_0001, 0x8000_0001, 0x0000_0001],
                [0x0000_0002, 0x0000_0002, 1.0f32.to_bits()],
            ),
        ],
    );
    let b16 = put_box16(
        &mut words,
        14,
        [0xB160, 0xB161, u32::MAX, 0xB163],
        [
            f16_aabb([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            f16_aabb([-1.0, -1.0, 2.0], [1.0, 1.0, 4.0]),
            f16_aabb([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]),
            (
                [0x0001, 0x8001, f32_to_f16(1.0)],
                [f32_to_f16(1.0), f32_to_f16(1.0), f32_to_f16(3.0)],
            ),
        ],
    );
    let b16_nan = put_box16(
        &mut words,
        15,
        [0xB170, 0xB171, u32::MAX, u32::MAX],
        [
            ([0x7E01, 0x0000, 0x0000], [0x3C00, 0x3C00, 0x4400]),
            f16_aabb([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            ([0; 3], [0; 3]),
            ([0; 3], [0; 3]),
        ],
    );

    let tri_quad = put_tri_node(
        &mut words,
        16,
        [
            [0.0f32, 0.0, 1.0].map(f32::to_bits),
            [2.0f32, 0.0, 1.0].map(f32::to_bits),
            [0.0f32, 2.0, 1.0].map(f32::to_bits),
            [2.0f32, 2.0, 1.0].map(f32::to_bits),
            [-2.0f32, 2.0, 1.0].map(f32::to_bits),
        ],
        0x0F_04_06_09,
    );
    let tri_degen = put_tri_node(
        &mut words,
        17,
        [
            [0.0f32, 0.0, 1.0].map(f32::to_bits),
            [1.0f32, 1.0, 1.0].map(f32::to_bits),
            [2.0f32, 2.0, 1.0].map(f32::to_bits),
            [0; 3],
            [0; 3],
        ],
        0x0909_0909,
    )[0];
    let tri_nan = put_tri_node(
        &mut words,
        18,
        [
            [0x7FC0_0001, 0, 1.0f32.to_bits()],
            [2.0f32.to_bits(), 0, 1.0f32.to_bits()],
            [0, 2.0f32.to_bits(), 1.0f32.to_bits()],
            [0; 3],
            [0; 3],
        ],
        0x1234_5678,
    )[0];
    let tri_oblique = put_tri_node(
        &mut words,
        19,
        [
            [3.0f32, 7.0, 47.0].map(f32::to_bits),
            [4.0f32, 7.0, 47.0].map(f32::to_bits),
            [3.0f32, 8.0, 47.0].map(f32::to_bits),
            [0; 3],
            [0; 3],
        ],
        0x0000_0009,
    )[0];

    let mut mem = BTreeMap::new();
    for (i, &w) in words.iter().enumerate() {
        mem.insert(bvh_base + (i * 4) as u64, w);
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let nodes = Nodes {
        four,
        rev,
        tie,
        tie_tricky,
        special,
        edge,
        range,
        b16,
        b16_nan,
        tri_quad,
        tri_degen,
        tri_nan,
        tri_oblique,
        oob_b32_straddle: (19u64 << 3) | 5,
        oob_b16_in_space: (20u64 << 3) | 4,
        oob_tri_in_space: (20u64 << 3) | 0,
        oob_b32_in_space: (22u64 << 3) | 5,
    };
    (bytes, mem, nodes)
}

fn build_64_a32_rays(n: &Nodes) -> Vec<(u64, Ray)> {
    let z = Ray::new(100.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let t2_key = ref_key(2.0f32.to_bits());
    let mut rays = vec![
        (n.four, z),
        (n.rev, z),
        (n.tie, z),
        (n.tie_tricky, z),
        (n.four, Ray::new(100.0, [5.0, 5.0, 0.0], [0.0, 0.0, 1.0])),
        (n.four, Ray::new(4.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (n.special, z),
        (n.special, Ray::new(100.0, [0.0, 0.0, 5.5], [1.0, 0.0, 0.0])),
        (n.four, Ray::new(100.0, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (n.four, Ray::new(100.0, [-1.5, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (
            n.four,
            Ray::with_inv(
                100.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NEG_INFINITY, f32::INFINITY, 1.0],
            ),
        ),
        (
            n.four,
            Ray::with_inv(
                100.0,
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NEG_INFINITY, f32::INFINITY, 1.0],
            ),
        ),
        (
            n.four,
            Ray::with_inv(
                10.0,
                [-1.0, -1.0, 2.0],
                [0.0, 0.0, 0.0],
                [f32::INFINITY, f32::INFINITY, f32::INFINITY],
            ),
        ),
        (n.four, Ray::new(f32::NAN, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (
            n.four,
            Ray::new(100.0, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.four,
            Ray::with_inv(
                100.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::NAN, 1.0, 1.0],
            ),
        ),
        (
            n.four,
            Ray::new(100.0, [f32::INFINITY, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (n.edge, Ray::new(10.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (
            n.four,
            Ray::new(f32::INFINITY, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (n.edge, Ray::new(-0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (
            n.edge,
            Ray::new(f32::from_bits(1), [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (n.edge, Ray::new(-1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])),
        (n.edge, Ray::new(2.0, [0.0, 0.0, 0.0], [3.0, 7.0, 47.0])), // tight box A=4
        (
            n.range,
            Ray::with_inv(
                f32::INFINITY,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::INFINITY, f32::INFINITY, f32::from_bits(0x5F00_0000)],
            ),
        ),
        (
            n.range,
            Ray::with_inv(
                10.0,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [f32::INFINITY, f32::INFINITY, f32::from_bits(0x2000_0000)],
            ),
        ),
        (
            n.range,
            Ray::new(
                f32::INFINITY,
                [f32::from_bits(1), f32::from_bits(0x8000_0001), 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        (n.b16, Ray::new(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0])),
        (n.b16_nan, z),
        // Growth gap boundaries around t=2.0 (delta = 4, 5, 6, 259, 260).
        (
            n.four,
            Ray::new(
                f32::from_bits((t2_key - 4) & 0x7FFF_FFFF),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        (
            n.four,
            Ray::new(
                f32::from_bits((t2_key - 5) & 0x7FFF_FFFF),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        (
            n.four,
            Ray::new(
                f32::from_bits((t2_key - 6) & 0x7FFF_FFFF),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        (
            n.four,
            Ray::new(
                f32::from_bits((t2_key - 259) & 0x7FFF_FFFF),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        (
            n.four,
            Ray::new(
                f32::from_bits((t2_key - 260) & 0x7FFF_FFFF),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ),
        ),
        // In-space OOB Size & out-of-scope user node types (return invalid [0xFFFF_FFFF; 4]).
        (n.oob_b32_straddle, z),
        (n.oob_b16_in_space, z),
        (n.oob_tri_in_space, z),
        (n.oob_b32_in_space, z),
        ((0u64 << 3) | 6, z),
        ((0u64 << 3) | 7, z),
        // Triangle nodes (tags 0..=3, front/back, shared edge, degenerate, T1/T2, +inf extent, oblique).
        (
            n.tri_quad[0],
            Ray::new(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[1],
            Ray::new(10.0, [1.5, 1.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[2],
            Ray::new(10.0, [0.5, 1.9, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[3],
            Ray::new(10.0, [-0.5, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[0],
            Ray::new(10.0, [0.5, 0.5, 2.0], [0.0, 0.0, -1.0]),
        ),
        (
            n.tri_quad[0],
            Ray::new(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[1],
            Ray::new(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[0],
            Ray::new(f32::INFINITY, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[0],
            Ray::new(0.5, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        ),
        (
            n.tri_quad[0],
            Ray::new(10.0, [0.5, 0.5, 1.0], [1.0, 0.0, 0.0]),
        ),
        (
            n.tri_degen,
            Ray::new(10.0, [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ),
        (n.tri_nan, Ray::new(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0])),
        (
            n.tri_quad[0],
            Ray::with_inv(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ),
        (
            n.tri_oblique,
            Ray::new(2.0, [0.0, 0.0, 0.0], [3.0, 7.0, 47.0]),
        ),
    ];
    // Fill remaining slots up to 64 with varied oblique rays across box32 & box16.
    let mut k = 0usize;
    while rays.len() < LANES as usize {
        let node = match k % 5 {
            0 => n.four,
            1 => n.rev,
            2 => n.tie,
            3 => n.b16,
            _ => n.special,
        };
        let ox = -0.8 + 0.07 * (k as f32);
        let oy = -0.6 + 0.05 * (k as f32);
        let ext = 2.5 + 0.5 * (k as f32);
        rays.push((node, Ray::new(ext, [ox, oy, 0.0], [0.125, -0.0625, 1.0])));
        k += 1;
    }
    rays
}

fn build_64_a16_rays(n: &Nodes) -> Vec<(u64, Ray)> {
    let mut rays = Vec::with_capacity(LANES as usize);
    let dirs_invs: [([f32; 3], [f32; 3]); 8] = [
        ([0.0, 0.0, 1.0], [f32::INFINITY, f32::INFINITY, 1.0]),
        ([0.5, 0.0, 1.0], [2.0, f32::INFINITY, 1.0]),
        ([0.25, -0.25, 1.0], [4.0, -4.0, 1.0]),
        ([0.0, 0.0, -1.0], [f32::INFINITY, f32::INFINITY, -1.0]),
        ([0.5, 0.5, 1.0], [2.0, 2.0, 1.0]),
        ([1.0, 0.0, 0.0], [1.0, f32::INFINITY, f32::INFINITY]),
        ([0.0, 0.0, 0.5], [f32::INFINITY, f32::INFINITY, 2.0]),
        ([0.0, 0.0, 2.0], [f32::INFINITY, f32::INFINITY, 0.5]),
    ];
    let nodes = [
        n.four,
        n.rev,
        n.tie,
        n.b16,
        n.tri_quad[0],
        n.tri_quad[1],
        n.tri_quad[2],
        n.oob_b16_in_space,
    ];
    for lane in 0..LANES as usize {
        let node = nodes[lane % nodes.len()];
        let (dir, inv) = dirs_invs[(lane / nodes.len()) % dirs_invs.len()];
        let ox = if lane % 3 == 0 { -0.5 } else { 0.25 };
        let oy = if lane % 4 == 0 { 0.5 } else { 0.0 };
        let ext = if lane % 7 == 0 { 5.0 } else { 20.0 };
        rays.push((node, Ray::with_inv(ext, [ox, oy, 0.0], dir, inv)));
    }
    rays
}

// --- Pure-Rust RFC 0017 §5 oracle ---

const ZERO_BITS: u32 = 0;
const NAN_BITS: u32 = 0x7FC0_0000;
const POS_INF: u32 = 0x7F80_0000;
const KEY_POS_ZERO: u32 = 0x8000_0000;
const KEY_POS_INF: u32 = 0xFF80_0000;

fn ref_is_nan(x: u32) -> bool {
    (x & 0x7FFF_FFFF) > POS_INF
}

fn ref_is_inf(x: u32) -> bool {
    (x & 0x7FFF_FFFF) == POS_INF
}

fn ref_is_zero(x: u32) -> bool {
    (x & 0x7F80_0000) == 0
}

fn ref_canon(x: u32) -> u32 {
    if ref_is_zero(x) {
        ZERO_BITS
    } else {
        x
    }
}

fn ref_key(c: u32) -> u32 {
    if (c & 0x8000_0000) != 0 {
        !c
    } else {
        c | 0x8000_0000
    }
}

fn ref_checked_add(a: u32, b: u32) -> u32 {
    if ref_is_nan(a) || ref_is_nan(b) {
        return NAN_BITS;
    }
    let (a_inf, b_inf) = (ref_is_inf(a), ref_is_inf(b));
    let (a_sign, b_sign) = (a & 0x8000_0000, b & 0x8000_0000);
    if a_inf && b_inf {
        return if a_sign == b_sign { a } else { NAN_BITS };
    }
    if a_inf {
        return a;
    }
    if b_inf {
        return b;
    }
    let (a_zero, b_zero) = (ref_is_zero(a), ref_is_zero(b));
    if a_zero && b_zero {
        return ZERO_BITS;
    }
    if a_zero {
        return b;
    }
    if b_zero {
        return a;
    }
    let (a_exp, b_exp) = ((a >> 23) & 0xFF, (b >> 23) & 0xFF);
    if a_exp >= 253 || b_exp >= 253 {
        let sign = if b_exp > a_exp { b_sign } else { a_sign };
        return sign | POS_INF;
    }
    ref_canon((f32::from_bits(a) + f32::from_bits(b)).to_bits())
}

fn ref_checked_sub(a: u32, b: u32) -> u32 {
    ref_checked_add(a, b ^ 0x8000_0000)
}

fn ref_checked_mul(a: u32, b: u32) -> u32 {
    if ref_is_nan(a) || ref_is_nan(b) {
        return NAN_BITS;
    }
    let (a_inf, b_inf) = (ref_is_inf(a), ref_is_inf(b));
    let (a_zero, b_zero) = (ref_is_zero(a), ref_is_zero(b));
    if (a_zero && b_inf) || (a_inf && b_zero) {
        return NAN_BITS;
    }
    let sign = (a ^ b) & 0x8000_0000;
    if a_inf || b_inf {
        return sign | POS_INF;
    }
    if a_zero || b_zero {
        return ZERO_BITS;
    }
    let exp_sum = ((a >> 23) & 0xFF) + ((b >> 23) & 0xFF);
    if exp_sum >= 381 {
        return sign | POS_INF;
    }
    if exp_sum <= 127 {
        return ZERO_BITS;
    }
    (f32::from_bits(a) * f32::from_bits(b)).to_bits()
}

fn ref_f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;
    if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000
        }
    } else if exp == 0 {
        if mant == 0 {
            sign
        } else {
            sign | (f32::from(mant) * f32::from_bits(0x3380_0000)).to_bits()
        }
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13)
    }
}

pub(super) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        return sign | (((mant | 0x0080_0000) >> (14 - e)) as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

fn ftz_bits(x: u32) -> u32 {
    if (x & 0x7F80_0000) == 0 {
        x & 0x8000_0000
    } else {
        x
    }
}

fn ref_fadd(mode: BvhFloatMode, ftz: bool, a: u32, b: u32) -> u32 {
    match mode {
        BvhFloatMode::CheckedPortable => ref_checked_add(a, b),
        BvhFloatMode::NativeFloatPreserve => {
            let (a, b) = if ftz {
                (ftz_bits(a), ftz_bits(b))
            } else {
                (a, b)
            };
            let out = (f32::from_bits(a) + f32::from_bits(b)).to_bits();
            if ftz {
                ftz_bits(out)
            } else {
                out
            }
        }
    }
}

fn ref_fsub(mode: BvhFloatMode, ftz: bool, a: u32, b: u32) -> u32 {
    match mode {
        BvhFloatMode::CheckedPortable => ref_checked_sub(a, b),
        BvhFloatMode::NativeFloatPreserve => {
            let (a, b) = if ftz {
                (ftz_bits(a), ftz_bits(b))
            } else {
                (a, b)
            };
            let out = (f32::from_bits(a) - f32::from_bits(b)).to_bits();
            if ftz {
                ftz_bits(out)
            } else {
                out
            }
        }
    }
}

fn ref_fmul(mode: BvhFloatMode, ftz: bool, a: u32, b: u32) -> u32 {
    match mode {
        BvhFloatMode::CheckedPortable => ref_checked_mul(a, b),
        BvhFloatMode::NativeFloatPreserve => {
            let (a, b) = if ftz {
                (ftz_bits(a), ftz_bits(b))
            } else {
                (a, b)
            };
            let out = (f32::from_bits(a) * f32::from_bits(b)).to_bits();
            if ftz {
                ftz_bits(out)
            } else {
                out
            }
        }
    }
}

fn ref_native_post(x: u32) -> u32 {
    let c = ref_canon(x);
    if ref_is_nan(c) {
        NAN_BITS
    } else {
        c
    }
}

/// Under Vulkan `SignedZeroInfNanPreserve 32` without `DenormPreserve` or
/// `DenormFlushToZero`, a device may legally flush f32 denormals (for example
/// AMD RDNA3) or preserve them (for example CPU / Lavapipe); accept either
/// exact IEEE 754 model in `NativeFloatPreserve`, while `CheckedPortable`
/// always requires one single bit-exact result.
#[allow(clippy::too_many_arguments)]
fn ensure_matches_oracle(
    label: &str,
    lane: usize,
    ptr: u64,
    actual: &[u32],
    spec: BvhSpec,
    mode: BvhFloatMode,
    mem: &BTreeMap<u64, u32>,
    ray: Ray,
    tsharp: [u32; 4],
) -> Result<()> {
    let want_preserve = ref_bvh_intersect(spec, mode, false, mem, ptr, ray, tsharp);
    match mode {
        BvhFloatMode::CheckedPortable => {
            ensure!(
                actual == want_preserve,
                "{label} lane {lane} ptr=0x{ptr:X}: got {actual:08X?}, expected {want_preserve:08X?}"
            );
        }
        BvhFloatMode::NativeFloatPreserve => {
            let want_ftz = ref_bvh_intersect(spec, mode, true, mem, ptr, ray, tsharp);
            ensure!(
                actual == want_preserve || actual == want_ftz,
                "{label} lane {lane} ptr=0x{ptr:X}: got {actual:08X?}, expected preserve={want_preserve:08X?} or ftz={want_ftz:08X?}"
            );
        }
    }
    Ok(())
}

fn ref_box_intersect(
    spec: BvhSpec,
    mode: BvhFloatMode,
    ftz: bool,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: Ray,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_addr = (u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32)) << 8;
    let grow = (tsharp[1] >> 23) & 0xFF;
    let sort_enable = (tsharp[1] >> 31) != 0;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);

    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    let is_box16 = ty == spec.box16_node_type.unwrap();
    let is_box32 = ty == spec.box_node_type.unwrap();
    if !is_box16 && !is_box32 {
        return invalid;
    }
    let granule = u64::from(spec.granule_bytes.unwrap());
    let node_size = u64::from(if is_box32 {
        spec.box_size.unwrap()
    } else {
        spec.box16_size.unwrap()
    });
    let gran_idx = ptr >> spec.index_shift.unwrap();
    let Some(last_idx) = gran_idx.checked_add(node_size / granule - 1) else {
        return invalid;
    };
    if last_idx > size_42 {
        return invalid;
    }
    let Some(node_addr) = base_addr.checked_add(gran_idx * granule) else {
        return invalid;
    };
    if node_addr
        .checked_add(node_size)
        .is_none_or(|e| e > (1u64 << 48))
    {
        return invalid;
    }

    let ray_bad = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&o| ref_is_nan(o) || ref_is_inf(o))
        || ray.inv.iter().any(|&iv| ref_is_nan(iv));
    let ext_key = ref_key(ref_canon(ray.extent));
    let steps = grow + spec.grow_allowance_steps.unwrap();
    let empty = spec.empty_child.unwrap();
    let miss_ptr = spec.miss_pointer.unwrap();

    let mut out_ptrs = [miss_ptr; 4];
    let mut out_keys = [u32::MAX; 4];
    for c in 0..4 {
        let c_off = if is_box32 {
            spec.box_child_offsets.unwrap()[c]
        } else {
            spec.box16_child_offsets.unwrap()[c]
        };
        let child_ptr = mem
            .get(&(node_addr + u64::from(c_off)))
            .copied()
            .unwrap_or(0);
        if child_ptr == empty {
            continue;
        }
        let bounds: [u32; 6] = if is_box32 {
            let bo = spec.box_bounds_offsets.unwrap()[c];
            std::array::from_fn(|k| {
                mem.get(&(node_addr + u64::from(bo + 4 * k as u32)))
                    .copied()
                    .unwrap_or(0)
            })
        } else {
            let bo = spec.box16_bounds_offsets.unwrap()[c];
            let w0 = mem.get(&(node_addr + u64::from(bo))).copied().unwrap_or(0);
            let w1 = mem
                .get(&(node_addr + u64::from(bo + 4)))
                .copied()
                .unwrap_or(0);
            let w2 = mem
                .get(&(node_addr + u64::from(bo + 8)))
                .copied()
                .unwrap_or(0);
            [
                ref_f16_to_f32_bits(w0 as u16),
                ref_f16_to_f32_bits((w0 >> 16) as u16),
                ref_f16_to_f32_bits(w1 as u16),
                ref_f16_to_f32_bits((w1 >> 16) as u16),
                ref_f16_to_f32_bits(w2 as u16),
                ref_f16_to_f32_bits((w2 >> 16) as u16),
            ]
        };
        let bounds_inverted =
            (0..3).any(|a| ref_key(ref_canon(bounds[a])) > ref_key(ref_canon(bounds[a + 3])));
        if ray_bad || bounds.iter().any(|&b| ref_is_nan(b)) || bounds_inverted {
            continue;
        }
        let mut tnear = KEY_POS_ZERO;
        let mut tfar = KEY_POS_INF;
        for a in 0..3 {
            let t0 = ref_fmul(
                mode,
                ftz,
                ref_fsub(mode, ftz, bounds[a], ray.orig[a]),
                ray.inv[a],
            );
            let t1 = ref_fmul(
                mode,
                ftz,
                ref_fsub(mode, ftz, bounds[a + 3], ray.orig[a]),
                ray.inv[a],
            );
            if ref_is_nan(t0) || ref_is_nan(t1) {
                continue;
            }
            let (k0, k1) = match mode {
                BvhFloatMode::CheckedPortable => (ref_key(t0), ref_key(t1)),
                BvhFloatMode::NativeFloatPreserve => {
                    (ref_key(ref_canon(t0)), ref_key(ref_canon(t1)))
                }
            };
            tnear = tnear.max(k0.min(k1));
            tfar = tfar.min(k0.max(k1));
        }
        let tnear_g = if tnear - KEY_POS_ZERO <= steps {
            KEY_POS_ZERO
        } else {
            tnear - steps
        };
        let tfar_g = if KEY_POS_INF - tfar <= steps {
            KEY_POS_INF
        } else {
            tfar + steps
        };
        if tnear_g <= tfar_g.min(ext_key) {
            out_ptrs[c] = child_ptr;
            out_keys[c] = tnear;
        }
    }
    if !sort_enable {
        return out_ptrs;
    }
    let mut pairs: [(u64, u32); 4] =
        std::array::from_fn(|i| ((u64::from(out_keys[i]) << 2) | (i as u64), out_ptrs[i]));
    for &(a, b) in &[(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
        if pairs[a].0 > pairs[b].0 {
            pairs.swap(a, b);
        }
    }
    pairs.map(|(_, p)| p)
}

pub(super) fn ref_tri_intersect(
    spec: BvhSpec,
    mode: BvhFloatMode,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: Ray,
    tsharp: [u32; 4],
) -> [u32; 4] {
    ref_tri_intersect_ftz(spec, mode, false, mem, ptr, ray, tsharp)
}

fn ref_tri_intersect_ftz(
    spec: BvhSpec,
    mode: BvhFloatMode,
    ftz: bool,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: Ray,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let invalid = spec.invalid.unwrap();
    if (tsharp[3] >> 28) != 8 {
        return invalid;
    }
    let base_addr = (u64::from(tsharp[0]) | (u64::from(tsharp[1] & 0xFF) << 32)) << 8;
    let size_42 = u64::from(tsharp[2]) | (u64::from(tsharp[3] & 0x3FF) << 32);
    let tri_mode1 = ((tsharp[3] >> 24) & 1) != 0;

    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    let tri_idx = ty.wrapping_sub(spec.tri_node_type.unwrap());
    if tri_idx >= 4 {
        return invalid;
    }
    let granule = u64::from(spec.granule_bytes.unwrap());
    let node_size = u64::from(spec.tri_size.unwrap());
    let gran_idx = ptr >> spec.index_shift.unwrap();
    let Some(last_idx) = gran_idx.checked_add(node_size / granule - 1) else {
        return invalid;
    };
    if last_idx > size_42 {
        return invalid;
    }
    let Some(node_addr) = base_addr.checked_add(gran_idx * granule) else {
        return invalid;
    };
    if node_addr
        .checked_add(node_size)
        .is_none_or(|e| e > (1u64 << 48))
    {
        return invalid;
    }

    let v_base = spec.tri_vertex_offsets.unwrap();
    let v_all = [
        v_base[0],
        v_base[1],
        v_base[2],
        v_base[2] + 12,
        v_base[2] + 24,
    ];
    let tri_offs = match tri_idx {
        0 => [v_all[0], v_all[1], v_all[2]],
        1 => [v_all[1], v_all[3], v_all[2]],
        2 => [v_all[2], v_all[3], v_all[4]],
        _ => [v_all[2], v_all[4], v_all[0]],
    };
    let load_v = |off: u32| -> [u32; 3] {
        std::array::from_fn(|a| {
            mem.get(&(node_addr + u64::from(off + 4 * a as u32)))
                .copied()
                .unwrap_or(0)
        })
    };
    let va = load_v(tri_offs[0]);
    let vb = load_v(tri_offs[1]);
    let vc = load_v(tri_offs[2]);
    let tri_id_word = mem
        .get(&(node_addr + u64::from(spec.tri_id_offset.unwrap())))
        .copied()
        .unwrap_or(0);

    let abs_d = ray.dir.map(|d| ref_canon(d) & 0x7FFF_FFFF);
    let mut kz = 0usize;
    if abs_d[1] > abs_d[kz] {
        kz = 1;
    }
    if abs_d[2] > abs_d[kz] {
        kz = 2;
    }
    let mut kx = (kz + 1) % 3;
    let mut ky = (kz + 2) % 3;
    if (ref_canon(ray.dir[kz]) & 0x8000_0000) != 0 {
        std::mem::swap(&mut kx, &mut ky);
    }

    let non_fin = |x: u32| (x & 0x7FFF_FFFF) >= POS_INF;
    let t12_bad = ref_is_nan(ray.extent)
        || ray.orig.iter().any(|&x| non_fin(x))
        || ray.dir.iter().any(|&x| non_fin(x))
        || va.iter().any(|&x| non_fin(x))
        || vb.iter().any(|&x| non_fin(x))
        || vc.iter().any(|&x| non_fin(x))
        || ref_is_zero(ray.dir[kz])
        || non_fin(ray.inv[kz])
        || ref_is_zero(ray.inv[kz]);
    if t12_bad {
        return if tri_mode1 {
            [0x7F80_0000, 0x3F80_0000, 0, 0]
        } else {
            [0; 4]
        };
    }

    let inv_z = ray.inv[kz];
    let sx = ref_fmul(mode, ftz, ray.dir[kx], inv_z);
    let sy = ref_fmul(mode, ftz, ray.dir[ky], inv_z);
    let shear = |v: [u32; 3]| -> [u32; 3] {
        let tx = ref_fsub(mode, ftz, v[kx], ray.orig[kx]);
        let ty = ref_fsub(mode, ftz, v[ky], ray.orig[ky]);
        let tz = ref_fsub(mode, ftz, v[kz], ray.orig[kz]);
        [
            ref_fsub(mode, ftz, tx, ref_fmul(mode, ftz, sx, tz)),
            ref_fsub(mode, ftz, ty, ref_fmul(mode, ftz, sy, tz)),
            ref_fmul(mode, ftz, inv_z, tz),
        ]
    };
    let mut a = shear(va);
    let mut b = shear(vb);
    let mut c = shear(vc);
    let xy_exp = |x: u32| (x & 0x7F80_0000) >> 23;
    let exp_m = xy_exp(a[0])
        .max(xy_exp(a[1]))
        .max(xy_exp(b[0]))
        .max(xy_exp(b[1]))
        .max(xy_exp(c[0]))
        .max(xy_exp(c[1]));
    if exp_m > 0 && exp_m < 97 {
        let shift_bits = (127 - exp_m) << 23;
        for v in [&mut a, &mut b, &mut c] {
            for coord in &mut v[..2] {
                if xy_exp(*coord) != 0 {
                    *coord = coord.wrapping_add(shift_bits);
                }
            }
        }
    }

    let u = ref_fsub(
        mode,
        ftz,
        ref_fmul(mode, ftz, b[0], c[1]),
        ref_fmul(mode, ftz, b[1], c[0]),
    );
    let v = ref_fsub(
        mode,
        ftz,
        ref_fmul(mode, ftz, c[0], a[1]),
        ref_fmul(mode, ftz, c[1], a[0]),
    );
    let w = ref_fsub(
        mode,
        ftz,
        ref_fmul(mode, ftz, a[0], b[1]),
        ref_fmul(mode, ftz, a[1], b[0]),
    );

    let t_denom_raw = ref_fadd(mode, ftz, ref_fadd(mode, ftz, u, v), w);
    let t_num_raw = ref_fadd(
        mode,
        ftz,
        ref_fadd(
            mode,
            ftz,
            ref_fmul(mode, ftz, u, a[2]),
            ref_fmul(mode, ftz, v, b[2]),
        ),
        ref_fmul(mode, ftz, w, c[2]),
    );
    let (u, v, w, t_denom, t_num) = match mode {
        BvhFloatMode::CheckedPortable => (u, v, w, t_denom_raw, t_num_raw),
        BvhFloatMode::NativeFloatPreserve => (
            ref_native_post(u),
            ref_native_post(v),
            ref_native_post(w),
            ref_native_post(t_denom_raw),
            ref_native_post(t_num_raw),
        ),
    };
    let ext_canon = ref_canon(ray.extent);
    let max_t_num_raw = ref_fmul(mode, ftz, ext_canon, t_denom & 0x7FFF_FFFF);
    let max_t_num = match mode {
        BvhFloatMode::CheckedPortable => max_t_num_raw,
        BvhFloatMode::NativeFloatPreserve => ref_canon(max_t_num_raw),
    };

    let is_fin = |x: u32| (x & 0x7FFF_FFFF) < POS_INF;
    let all_fin = is_fin(u)
        && is_fin(v)
        && is_fin(w)
        && is_fin(t_denom)
        && is_fin(t_num)
        && !ref_is_nan(max_t_num);
    let ge0 = |x: u32| (x & 0x8000_0000) == 0;
    let le0 = |x: u32| (x & 0x8000_0000) != 0 || x == 0;
    let edges_ok = (ge0(u) && ge0(v) && ge0(w)) || (le0(u) && le0(v) && le0(w));
    let denom_nz = t_denom != 0;
    let t_sign_ok = t_num == 0 || ((t_num & 0x8000_0000) == (t_denom & 0x8000_0000));
    let ext_nonneg = (ext_canon & 0x8000_0000) == 0;
    let dist_ok = ref_key(t_num & 0x7FFF_FFFF) <= ref_key(max_t_num);

    let hit = all_fin && edges_ok && denom_nz && t_sign_ok && ext_nonneg && dist_ok;
    if tri_mode1 {
        if !hit {
            return [0x7F80_0000, 0x3F80_0000, 0, 0];
        }
        let byte = (tri_id_word >> (8 * tri_idx)) & 0xFF;
        let sel = |src: u32| match src & 3 {
            0 => u,
            1 => v,
            2 => w,
            _ => 0,
        };
        [t_num, t_denom, sel(byte), sel(byte >> 2)]
    } else {
        [t_num, t_denom, tri_id_word, u32::from(hit)]
    }
}

fn ref_bvh_intersect(
    spec: BvhSpec,
    mode: BvhFloatMode,
    ftz: bool,
    mem: &BTreeMap<u64, u32>,
    ptr: u64,
    ray: Ray,
    tsharp: [u32; 4],
) -> [u32; 4] {
    let ty = ((ptr as u32) >> spec.type_shift.unwrap()) & spec.type_mask.unwrap();
    if ty == spec.box16_node_type.unwrap() || ty == spec.box_node_type.unwrap() {
        ref_box_intersect(spec, mode, ftz, mem, ptr, ray, tsharp)
    } else if ty.wrapping_sub(spec.tri_node_type.unwrap()) < 4 {
        ref_tri_intersect_ftz(spec, mode, ftz, mem, ptr, ray, tsharp)
    } else {
        spec.invalid.unwrap()
    }
}
