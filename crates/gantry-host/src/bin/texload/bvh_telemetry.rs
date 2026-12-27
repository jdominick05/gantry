//! Opt-in `BvhTelemetry` GPU proof (`texload --bvh --bvh-telemetry`, #218):
//! runs synthetic `box16`, `box32`, triangle hit/miss/NaN, invalid tag `6`/`7`,
//! OOB pointer, wrong T# type, and zero-BDA no-op rays with a zeroed `u32[8]`
//! atomic counter buffer, verifying exact readback counts against known
//! expectations with zero Vulkan validation errors.

use super::{
    f16_aabb, f32_aabb, make_tsharp, put_box16, put_box32, put_tri_node, Ray, BVH32_A32_WORDS,
    DEADLINE_NS, LANES, OUT_BYTES_16, RAY_BUF_BYTES,
};
use anyhow::{anyhow, ensure, Result};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootConstants, RootDescriptor,
    SubmitDesc,
};
use gantry_host_api::handle::{BufferId, ComputePipelineId};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{
    emit_compute_root_with, BvhFloatMode, BvhMode, BvhSpec, BvhTelemetry, EmitOptions, RootBlock,
    RootShape, SgprBinding,
};

const TELEM_BYTES: u64 = 32; // u32[8]
const TELEM_GRANULES: usize = 8;
const TELEM_ALLOC_BYTES: u64 = (TELEM_GRANULES * 64 + 256) as u64;

pub(super) fn run_telemetry_proof(
    host: &dyn HostGpu,
    device_name: &str,
    spec: BvhSpec,
    float_mode: BvhFloatMode,
) -> Result<()> {
    use ResourceState::{Common, CopyDest, ShaderResource, UnorderedAccess};

    let root = RootBlock::layout(
        &[
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Descriptor,
            RootShape::Constants(2),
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

    let code: Vec<u8> = BVH32_A32_WORDS
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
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

    let spv_default = emit_compute_root_with(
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
    let spv_off = emit_compute_root_with(
        &program,
        &io,
        &root,
        &bindings,
        [LANES, 1, 1],
        0,
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(spec))
            .with_bvh_float_mode(float_mode)
            .with_bvh_telemetry(BvhTelemetry::Off),
    )?;
    ensure!(
        spv_default.words == spv_off.words,
        "BvhTelemetry::Off must emit byte-identical SPIR-V"
    );

    let spv_on = emit_compute_root_with(
        &program,
        &io,
        &root,
        &bindings,
        [LANES, 1, 1],
        0,
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(spec))
            .with_bvh_float_mode(float_mode)
            .with_bvh_telemetry(BvhTelemetry::CountersAt {
                field: 3,
                lo_dword: 0,
            }),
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
        RootParameter::Srv {
            shader_register: 1,
            register_space: 0,
        },
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
    ]))?;
    let pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&spv_on.words),
            "main",
        ),
    ))?;

    // Synthetic BVH in device memory:
    //   granule 0: box16 (2 non-empty children: slot 0 hits, slot 2 misses; 2 empty u32::MAX)
    //   granule 2: box32 (3 non-empty children: slots 0 & 2 hit, slot 3 misses; 1 empty u32::MAX)
    //   granule 4: triangle node (tag 0 at z = 2.0)
    let mut words = vec![0x5A5A_5A5Au32; TELEM_GRANULES * 16];
    let b16_ptr = put_box16(
        &mut words,
        0,
        [0x105, u32::MAX, 0x205, u32::MAX],
        [
            f16_aabb([0.0, 0.0, 1.0], [1.0, 1.0, 2.0]),
            f16_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f16_aabb([5.0, 5.0, 1.0], [6.0, 6.0, 2.0]),
            f16_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ],
    );
    let b32_ptr = put_box32(
        &mut words,
        2,
        [0x100, u32::MAX, 0x200, 0x300],
        [
            f32_aabb([-1.0, -1.0, 1.0], [2.0, 2.0, 5.0]),
            f32_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f32_aabb([0.0, 0.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([9.0, 9.0, 1.0], [10.0, 10.0, 2.0]),
        ],
    );
    let tri_ptrs = put_tri_node(
        &mut words,
        4,
        [
            [0.0, 0.0, 2.0].map(f32::to_bits),
            [2.0, 0.0, 2.0].map(f32::to_bits),
            [0.0, 2.0, 2.0].map(f32::to_bits),
            [2.0, 2.0, 2.0].map(f32::to_bits),
            [0.0, 0.0, 0.0].map(f32::to_bits),
        ],
        0x42,
    );
    let bvh_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let bvh_buf = host.create_buffer(&BufferDesc::new(
        TELEM_ALLOC_BYTES,
        BufferUsage {
            shader_read: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let raw_va = host.buffer_address(bvh_buf)?;
    let align_pad = (256 - (raw_va & 0xFF)) & 0xFF;
    let bvh_base = raw_va + align_pad;
    let mut upload_bytes = vec![0x5Au8; TELEM_ALLOC_BYTES as usize];
    upload_bytes[align_pad as usize..align_pad as usize + bvh_bytes.len()]
        .copy_from_slice(&bvh_bytes);

    let bvh_up = host.create_buffer(
        &BufferDesc::new(
            TELEM_ALLOC_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut bmap = host.map_buffer(bvh_up, 0, TELEM_ALLOC_BYTES)?;
    bmap.write(0, &upload_bytes)?;
    host.unmap_buffer(bmap);

    let counter_buf = host.create_buffer(&BufferDesc::new(
        TELEM_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let counter_addr = host.buffer_address(counter_buf)?;

    let init_list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(init_list)?;
    host.barriers(
        init_list,
        &[
            Barrier::buffer(bvh_buf, Common, CopyDest),
            Barrier::buffer(counter_buf, Common, UnorderedAccess),
        ],
    )?;
    host.copy_buffer(
        init_list,
        &BufferCopy::new(BufferRange::new(bvh_up, 0, TELEM_ALLOC_BYTES), bvh_buf, 0),
    )?;
    host.barriers(
        init_list,
        &[Barrier::buffer(bvh_buf, CopyDest, ShaderResource)],
    )?;
    host.end_command_list(init_list)?;
    let init_fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[init_list]).signalling(init_fence, 1))?;
    host.wait_fence(init_fence, 1, Some(DEADLINE_NS))?;

    let ray_hit = Ray::new(10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let ray_miss = Ray::new(10.0, [10.0, 10.0, 0.0], [0.0, 0.0, 1.0]);
    let ray_nan = Ray::new(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let tsharp_ok = make_tsharp(bvh_base, (TELEM_GRANULES - 1) as u64, 0, true, false, 8);
    let tsharp_bad = make_tsharp(bvh_base, (TELEM_GRANULES - 1) as u64, 0, true, false, 4);

    // 64-lane mix with exact expected counters:
    //   lanes  0..8  (8):  box16 (2 non-empty, 1 hit)       -> box16+=16, box_hits+=8
    //   lanes  8..24 (16): box32 (3 non-empty, 2 hits)      -> box32+=48, box_hits+=32
    //   lanes 24..40 (16): tri hit                          -> tri_tests+=16, tri_hits+=16
    //   lanes 40..48 (8):  tri miss                         -> tri_tests+=8
    //   lanes 48..52 (4):  tri T1 NaN                       -> tri_tests+=4, tri_bad_or_degenerate+=4
    //   lanes 52..56 (4):  invalid tag 6                    -> invalid+=4
    //   lanes 56..60 (4):  invalid tag 7                    -> invalid+=4
    //   lanes 60..64 (4):  OOB pointer (past size_42)       -> invalid+=4
    // Total: [box16=16, box32=48, tri_tests=28, tri_hits=16, box_hits=40, invalid=12, tri_bad_or_degenerate=4, translate_invalid=0]
    let mut ray_words = vec![0u32; LANES as usize * 16];
    let oob_ptr = ((TELEM_GRANULES as u64) << 3) | 5;
    for lane in 0..LANES as usize {
        let (ptr, ray) = match lane {
            0..8 => (b16_ptr, ray_hit),
            8..24 => (b32_ptr, ray_hit),
            24..40 => (tri_ptrs[0], ray_hit),
            40..48 => (tri_ptrs[0], ray_miss),
            48..52 => (tri_ptrs[0], ray_nan),
            52..56 => (6u64, ray_hit),
            56..60 => (7u64, ray_hit),
            _ => (oob_ptr, ray_hit),
        };
        let base = lane * 16;
        ray_words[base] = ptr as u32;
        ray_words[base + 1] = ray.extent;
        ray_words[base + 2..base + 5].copy_from_slice(&ray.orig);
        ray_words[base + 5..base + 8].copy_from_slice(&ray.dir);
        ray_words[base + 8..base + 11].copy_from_slice(&ray.inv);
    }

    let (out_mix, counts_mix) =
        dispatch_telemetry(host, pipe, tsharp_ok, &ray_words, counter_buf, counter_addr)?;
    // Spot-check output hit/invalid words match expectations.
    ensure!(
        out_mix[0] == 0x105 && out_mix[1] == u32::MAX,
        "box16 result mismatch"
    );
    ensure!(
        out_mix[8 * 4] == 0x100 && out_mix[8 * 4 + 1] == 0x200,
        "box32 result mismatch"
    );
    ensure!(out_mix[24 * 4 + 3] == 1, "tri hit status mismatch");
    ensure!(out_mix[40 * 4 + 3] == 0, "tri miss status mismatch");
    ensure!(
        out_mix[52 * 4..52 * 4 + 4] == [u32::MAX; 4],
        "tag 6 must be invalid"
    );
    ensure!(
        out_mix[56 * 4..56 * 4 + 4] == [u32::MAX; 4],
        "tag 7 must be invalid"
    );
    ensure!(
        out_mix[60 * 4..60 * 4 + 4] == [u32::MAX; 4],
        "OOB must be invalid"
    );

    let expected_mix = [16u32, 48, 28, 16, 40, 12, 4, 0];
    ensure!(
        counts_mix == expected_mix,
        "bvh_telemetry mixed counters mismatch: got {counts_mix:?}, expected {expected_mix:?}"
    );

    // Wrong T# type (type=4): all 64 lanes reach invalid_blk -> invalid_nodes=64.
    let (out_bad, counts_bad) = dispatch_telemetry(
        host,
        pipe,
        tsharp_bad,
        &ray_words,
        counter_buf,
        counter_addr,
    )?;
    ensure!(
        out_bad.iter().all(|&w| w == u32::MAX),
        "bad T# type must return invalid on all lanes"
    );
    ensure!(
        counts_bad == [0, 0, 0, 0, 0, LANES, 0, 0],
        "bvh_telemetry bad T# counters mismatch: got {counts_bad:?}"
    );

    // Zero-BDA dispatch: results identical, counter buffer stays strictly zero.
    let (out_zero, counts_zero) =
        dispatch_telemetry(host, pipe, tsharp_ok, &ray_words, counter_buf, 0)?;
    ensure!(
        out_zero == out_mix,
        "zero-BDA dispatch must produce identical intersection results"
    );
    ensure!(
        counts_zero == [0; 8],
        "zero-BDA dispatch must leave counters zero, got {counts_zero:?}"
    );

    host.wait_idle()?;
    host.destroy_command_list(init_list);
    host.destroy_fence(init_fence);
    host.destroy_buffer(counter_buf);
    host.destroy_buffer(bvh_buf);
    host.destroy_buffer(bvh_up);
    host.destroy_compute_pipeline(pipe);
    host.destroy_root_signature(sig);

    println!(
        "device: {device_name} | bvh_telemetry box16={} box32={} tri_tests={} tri_hits={} box_hits={} invalid={} bad_tsharp={} zero_bda=ok tri_bad_or_degen={} translate_invalid={}",
        counts_mix[0],
        counts_mix[1],
        counts_mix[2],
        counts_mix[3],
        counts_mix[4],
        counts_mix[5],
        counts_bad[5],
        counts_mix[6],
        counts_mix[7],
    );
    Ok(())
}

fn dispatch_telemetry(
    host: &dyn HostGpu,
    pipe: ComputePipelineId,
    tsharp: [u32; 4],
    ray_words: &[u32],
    counter_buf: BufferId,
    push_telem_addr: u64,
) -> Result<(Vec<u32>, [u32; 8])> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};

    let tsharp_bytes: Vec<u8> = tsharp.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ray_bytes: Vec<u8> = ray_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let zero_bytes = [0u8; TELEM_BYTES as usize];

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

    let zero_up = host.create_buffer(
        &BufferDesc::new(
            TELEM_BYTES,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut zm = host.map_buffer(zero_up, 0, TELEM_BYTES)?;
    zm.write(0, &zero_bytes)?;
    host.unmap_buffer(zm);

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
        OUT_BYTES_16,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let out_rb = host.create_buffer(
        &BufferDesc::new(OUT_BYTES_16, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let cnt_rb = host.create_buffer(
        &BufferDesc::new(TELEM_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(list)?;
    host.barriers(
        list,
        &[
            Barrier::buffer(tsharp_buf, Common, CopyDest),
            Barrier::buffer(ray_buf, Common, CopyDest),
            Barrier::buffer(counter_buf, UnorderedAccess, CopyDest),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(out_rb, Common, CopyDest),
            Barrier::buffer(cnt_rb, Common, CopyDest),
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
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(zero_up, 0, TELEM_BYTES), counter_buf, 0),
    )?;
    host.barriers(
        list,
        &[
            Barrier::buffer(tsharp_buf, CopyDest, ShaderResource),
            Barrier::buffer(ray_buf, CopyDest, ShaderResource),
            Barrier::buffer(counter_buf, CopyDest, UnorderedAccess),
        ],
    )?;
    host.bind_compute_pipeline(list, pipe)?;
    host.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: host.buffer_address(out_buf)?,
            size: OUT_BYTES_16,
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
    host.set_root_constants(
        list,
        RootConstants::new(3, &[push_telem_addr as u32, (push_telem_addr >> 32) as u32]),
    )?;
    host.dispatch(list, DispatchArgs::new(1, 1, 1))?;
    host.barriers(
        list,
        &[
            Barrier::buffer(out_buf, UnorderedAccess, CopySource),
            Barrier::buffer(counter_buf, UnorderedAccess, CopySource),
        ],
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES_16), out_rb, 0),
    )?;
    host.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(counter_buf, 0, TELEM_BYTES), cnt_rb, 0),
    )?;
    host.barriers(
        list,
        &[Barrier::buffer(counter_buf, CopySource, UnorderedAccess)],
    )?;
    host.end_command_list(list)?;

    let fence = host.create_fence(0)?;
    host.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    host.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw_out = vec![0u8; OUT_BYTES_16 as usize];
    let mut om = host.map_buffer(out_rb, 0, OUT_BYTES_16)?;
    om.read(0, &mut raw_out)?;
    host.unmap_buffer(om);

    let mut raw_cnt = [0u8; TELEM_BYTES as usize];
    let mut cm = host.map_buffer(cnt_rb, 0, TELEM_BYTES)?;
    cm.read(0, &mut raw_cnt)?;
    host.unmap_buffer(cm);

    host.wait_idle()?;
    host.destroy_command_list(list);
    host.destroy_fence(fence);
    host.destroy_buffer(cnt_rb);
    host.destroy_buffer(out_rb);
    host.destroy_buffer(out_buf);
    host.destroy_buffer(ray_buf);
    host.destroy_buffer(tsharp_buf);
    host.destroy_buffer(zero_up);
    host.destroy_buffer(ray_up);
    host.destroy_buffer(tsharp_up);

    let out: Vec<u32> = raw_out
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let cnt: [u32; 8] = std::array::from_fn(|i| {
        u32::from_le_bytes([
            raw_cnt[i * 4],
            raw_cnt[i * 4 + 1],
            raw_cnt[i * 4 + 2],
            raw_cnt[i * 4 + 3],
        ])
    });
    Ok((out, cnt))
}
