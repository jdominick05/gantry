//! Opt-in `BvhTelemetry` GPU proof (`texload --bvh --bvh-telemetry`, #218, #235):
//! runs synthetic `box16`, `box32` (including inverted `[+65504, -65504]` and
//! `[+FLT_MAX, -FLT_MAX]` bounds, single-axis inverted bounds, NaN+inverted
//! bounds, degenerate `[+0.0, -0.0]` and point boxes, negative/parallel rays,
//! bad rays, and all four hit child-tag classes), triangle hit/miss/NaN,
//! invalid tag `6`/`7`, OOB pointer, wrong T# type, and zero-BDA no-op rays
//! with a zeroed `u32[16]` atomic counter buffer, verifying exact readback
//! counts on all 16 slots and both partition invariants with zero Vulkan
//! validation errors.
//!
//! The same rays then run with `CountersAndRaySamplesAt`: disarmed, armed,
//! armed again without clearing the records, and with a null address, checking
//! the decoded ray samples against the ray and node buffers. Last, sixteen
//! workgroups ask for slots at once, first come and then on a stride over four
//! dispatches, checking counts that hold in any execution order.

use super::{
    f16_aabb, f32_aabb, f32_to_f16, make_tsharp, put_box16, put_box32, put_tri_node, Ray,
    BVH32_A32_WORDS, DEADLINE_NS, LANES, OUT_BYTES_16, RAY_BUF_BYTES,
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
use gfx10_spv::spirv::bvh_samples;
use gfx10_spv::spirv::{
    emit_compute_root_with, BvhFloatMode, BvhMode, BvhSpec, BvhTelemetry, EmitOptions, RootBlock,
    RootShape, SgprBinding,
};

const TELEM_BYTES: u64 = 64; // u32[16]
const SAMPLE_BYTES: u64 = TELEM_BYTES + bvh_samples::REGION_BYTES as u64;
const SAMPLE_TAG: u32 = 0x5241_5953;
/// The box32 node type of the RDNA2 layout.
const BOX32_NODE_TYPE: u32 = 5;
/// Workgroups of one contended dispatch.
const GROUPS: u32 = 16;
const PER_DISPATCH: u32 = LANES * GROUPS;
const DISPATCHES: u32 = 4;
const TELEM_GRANULES: usize = 12;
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

    let spv_rays = emit_compute_root_with(
        &program,
        &io,
        &root,
        &bindings,
        [LANES, 1, 1],
        0,
        EmitOptions::default()
            .with_bvh_mode(BvhMode::Software(spec))
            .with_bvh_float_mode(float_mode)
            .with_bvh_telemetry(BvhTelemetry::CountersAndRaySamplesAt {
                field: 3,
                lo_dword: 0,
                sample_offset: TELEM_BYTES as u32,
                shader_tag: SAMPLE_TAG,
            }),
    )?;
    let ray_pipe = host.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&spv_rays.words),
            "main",
        ),
    ))?;

    // Synthetic BVH in device memory:
    //   granule 0:    box16 mix (3 non-empty: box hit, inst hit, slab miss; 1 empty u32::MAX)
    //   granule 1:    box16 inverted/degen/NaN (all-axis [+65504,-65504], X-inv, [+0,-0] degen, NaN)
    //   granule 2..3: box32 mix (4 non-empty: tri hit, box hit, other hit, slab miss)
    //   granule 4..5: box32 inverted/degen/NaN (all-axis [+FLT_MAX,-FLT_MAX], Z-inv, point, NaN+Y-inv)
    //   granule 6:    triangle node (tag 0 at z = 2.0)
    let mut words = vec![0x5A5A_5A5Au32; TELEM_GRANULES * 16];
    let b16_mix = put_box16(
        &mut words,
        0,
        [0x105, u32::MAX, 0x206, 0x305],
        [
            f16_aabb([0.0, 0.0, 1.0], [1.0, 1.0, 2.0]),
            f16_aabb([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f16_aabb([0.0, 0.0, 2.0], [1.0, 1.0, 3.0]),
            f16_aabb([5.0, 5.0, 1.0], [6.0, 6.0, 2.0]),
        ],
    );
    let b16_inv_edge = put_box16(
        &mut words,
        1,
        [0x404, 0x405, 0x400, 0x407],
        [
            f16_aabb([65504.0, 65504.0, 65504.0], [-65504.0, -65504.0, -65504.0]),
            f16_aabb([2.0, 0.0, 1.0], [-2.0, 1.0, 2.0]),
            (
                [0x0000, 0x0000, f32_to_f16(1.0)],
                [0x8000, 0x8000, f32_to_f16(2.0)],
            ),
            ([0x7E01, 0x0000, 0x0000], [0x3C00, 0x3C00, 0x4400]),
        ],
    );
    let b32_mix = put_box32(
        &mut words,
        2,
        [0x100, 0x204, 0x307, 0x405],
        [
            f32_aabb([-1.0, -1.0, 1.0], [2.0, 2.0, 5.0]),
            f32_aabb([0.0, 0.0, 2.0], [1.0, 1.0, 4.0]),
            f32_aabb([0.0, 0.0, 3.0], [1.0, 1.0, 5.0]),
            f32_aabb([9.0, 9.0, 1.0], [10.0, 10.0, 2.0]),
        ],
    );
    let b32_inv_edge = put_box32(
        &mut words,
        4,
        [0x505, 0x506, 0x506, 0x501],
        [
            f32_aabb(
                [f32::MAX, f32::MAX, f32::MAX],
                [-f32::MAX, -f32::MAX, -f32::MAX],
            ),
            f32_aabb([0.0, 0.0, 3.0], [1.0, 1.0, 1.0]),
            f32_aabb([0.5, 0.5, 2.0], [0.5, 0.5, 2.0]),
            (
                [0x7FC0_0001, 2.0f32.to_bits(), 1.0f32.to_bits()],
                [1.0f32.to_bits(), (-2.0f32).to_bits(), 2.0f32.to_bits()],
            ),
        ],
    );
    let tri_ptrs = put_tri_node(
        &mut words,
        6,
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
    let sample_buf = host.create_buffer(&BufferDesc::new(
        SAMPLE_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        },
    ))?;
    let sample_addr = host.buffer_address(sample_buf)?;

    let init_list = host.create_command_list(CommandListKind::Compute)?;
    host.begin_command_list(init_list)?;
    host.barriers(
        init_list,
        &[
            Barrier::buffer(bvh_buf, Common, CopyDest),
            Barrier::buffer(counter_buf, Common, UnorderedAccess),
            Barrier::buffer(sample_buf, Common, UnorderedAccess),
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
    let ray_par_neg = Ray::with_inv(
        10.0,
        [0.0, 0.0, 5.0],
        [0.0, 0.0, -1.0],
        [f32::INFINITY, f32::NEG_INFINITY, -1.0],
    );
    let ray_neg_pt = Ray::with_inv(
        10.0,
        [0.5, 0.5, 4.0],
        [0.0, 0.0, -1.0],
        [f32::INFINITY, f32::NEG_INFINITY, -1.0],
    );
    let ray_miss = Ray::new(10.0, [10.0, 10.0, 0.0], [0.0, 0.0, 1.0]);
    let ray_nan = Ray::new(f32::NAN, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    let tsharp_ok = make_tsharp(bvh_base, (TELEM_GRANULES - 1) as u64, 0, true, false, 8);
    let tsharp_bad = make_tsharp(bvh_base, (TELEM_GRANULES - 1) as u64, 0, true, false, 4);

    // 64-lane mix with exact expected u32[16] counters:
    //   lanes  0..8  (8): b16_mix + ray_hit        -> box16+=24, hits+=16 (box+=8, inst+=8), slab_miss+=8
    //   lanes  8..16 (8): b16_inv_edge + par_neg   -> box16+=32, hits+=8 (tri+=8), inv+=16, nan+=8
    //   lanes 16..24 (8): b32_mix + ray_hit        -> box32+=32, hits+=24 (tri+=8, box+=8, other+=8), slab_miss+=8
    //   lanes 24..32 (8): b32_inv_edge + neg_pt    -> box32+=32, hits+=8 (inst+=8), inv+=16, nan+=8
    //   lanes 32..36 (4): b32_mix + ray_nan        -> box32+=16, ray_bad+=16
    //   lanes 36..44 (8): tri hit                  -> tri_tests+=8, tri_hits+=8
    //   lanes 44..48 (4): tri miss                 -> tri_tests+=4
    //   lanes 48..52 (4): tri T1 NaN               -> tri_tests+=4, tri_bad_or_degenerate+=4
    //   lanes 52..56 (4): invalid tag 6            -> invalid+=4
    //   lanes 56..60 (4): invalid tag 7            -> invalid+=4
    //   lanes 60..64 (4): OOB pointer              -> invalid+=4
    let mut ray_words = vec![0u32; LANES as usize * 16];
    let oob_ptr = ((TELEM_GRANULES as u64) << 3) | 5;
    for lane in 0..LANES as usize {
        let (ptr, ray) = match lane {
            0..8 => (b16_mix, ray_hit),
            8..16 => (b16_inv_edge, ray_par_neg),
            16..24 => (b32_mix, ray_hit),
            24..32 => (b32_inv_edge, ray_neg_pt),
            32..36 => (b32_mix, ray_nan),
            36..44 => (tri_ptrs[0], ray_hit),
            44..48 => (tri_ptrs[0], ray_miss),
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

    let zeroed = [0u8; TELEM_BYTES as usize];
    let counters = Counters {
        buffer: counter_buf,
        address: counter_addr,
        init: &zeroed,
        bytes: TELEM_BYTES,
        groups: 1,
    };
    let (out_mix, raw_mix) = dispatch_telemetry(host, pipe, tsharp_ok, &ray_words, &counters)?;
    let counts_mix = counter_words(&raw_mix);
    // Spot-check output hit/rejected/invalid words match expectations.
    ensure!(
        out_mix[0..4] == [0x105, 0x206, u32::MAX, u32::MAX],
        "b16_mix result mismatch: {:08X?}",
        &out_mix[0..4]
    );
    ensure!(
        out_mix[8 * 4..8 * 4 + 4] == [0x400, u32::MAX, u32::MAX, u32::MAX],
        "b16_inv_edge result mismatch: {:08X?}",
        &out_mix[8 * 4..8 * 4 + 4]
    );
    ensure!(
        out_mix[16 * 4..16 * 4 + 4] == [0x100, 0x204, 0x307, u32::MAX],
        "b32_mix result mismatch: {:08X?}",
        &out_mix[16 * 4..16 * 4 + 4]
    );
    ensure!(
        out_mix[24 * 4..24 * 4 + 4] == [0x506, u32::MAX, u32::MAX, u32::MAX],
        "b32_inv_edge result mismatch: {:08X?}",
        &out_mix[24 * 4..24 * 4 + 4]
    );
    ensure!(
        out_mix[32 * 4..32 * 4 + 4] == [u32::MAX; 4],
        "b32_mix ray_nan must miss all children"
    );
    ensure!(out_mix[36 * 4 + 3] == 1, "tri hit status mismatch");
    ensure!(out_mix[44 * 4 + 3] == 0, "tri miss status mismatch");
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

    let expected_mix: [u32; 16] = [
        56, 80, 16, 8, 56, 12, 4, 0, // [0..8]
        32, 16, 16, 16, 8, 16, 16, 16, // [8..16]
    ];
    ensure!(
        counts_mix == expected_mix,
        "bvh_telemetry mixed counters mismatch: got {counts_mix:?}, expected {expected_mix:?}"
    );
    ensure!(
        counts_mix[4] + counts_mix[15] + counts_mix[8] + counts_mix[13] + counts_mix[14]
            == counts_mix[0] + counts_mix[1],
        "box outcome partition invariant failed"
    );
    ensure!(
        counts_mix[9] + counts_mix[10] + counts_mix[11] + counts_mix[12] == counts_mix[4],
        "box hit child-tag partition invariant failed"
    );

    // Wrong T# type (type=4): all 64 lanes reach invalid_blk -> invalid_nodes=64.
    let (out_bad, raw_bad) = dispatch_telemetry(host, pipe, tsharp_bad, &ray_words, &counters)?;
    let counts_bad = counter_words(&raw_bad);
    ensure!(
        out_bad.iter().all(|&w| w == u32::MAX),
        "bad T# type must return invalid on all lanes"
    );
    let mut expected_bad = [0u32; 16];
    expected_bad[5] = LANES;
    ensure!(
        counts_bad == expected_bad,
        "bvh_telemetry bad T# counters mismatch: got {counts_bad:?}"
    );

    // Zero-BDA dispatch: results identical, counter buffer stays strictly zero.
    let (out_zero, raw_zero) = dispatch_telemetry(
        host,
        pipe,
        tsharp_ok,
        &ray_words,
        &Counters {
            address: 0,
            ..counters
        },
    )?;
    let counts_zero = counter_words(&raw_zero);
    ensure!(
        out_zero == out_mix,
        "zero-BDA dispatch must produce identical intersection results"
    );
    ensure!(
        counts_zero == [0; 16],
        "zero-BDA dispatch must leave counters zero, got {counts_zero:?}"
    );

    // Ray samples. `init` is copied over the start of the buffer, so only the
    // first dispatch clears the records.
    let sample = |tsharp: [u32; 4], groups: u32, init: &[u8], address: u64| {
        dispatch_telemetry(
            host,
            ray_pipe,
            tsharp,
            &ray_words,
            &Counters {
                buffer: sample_buf,
                address,
                init,
                bytes: SAMPLE_BYTES,
                groups,
            },
        )
    };
    let armed = |generation: u32, rays: u32, stride: u32| -> Result<Vec<u8>> {
        let header = bvh_samples::header(generation, rays, stride)
            .ok_or_else(|| anyhow!("bad ray sample generation"))?;
        let mut init = vec![0u8; TELEM_BYTES as usize];
        init.extend(header.iter().flat_map(|w| w.to_le_bytes()));
        Ok(init)
    };
    let region = |raw: &[u8]| raw[TELEM_BYTES as usize..].to_vec();

    let cleared = vec![0u8; SAMPLE_BYTES as usize];
    let (out_off, raw) = sample(tsharp_ok, 1, &cleared, sample_addr)?;
    ensure!(
        out_off == out_mix,
        "disarmed sampling must not change results"
    );
    ensure!(
        counter_words(&raw) == expected_mix,
        "disarmed sampling counters"
    );
    ensure!(
        raw[TELEM_BYTES as usize..].iter().all(|&b| b == 0),
        "disarmed sampling must write nothing"
    );

    let mut sampled_steps = 0;
    for (generation, rays) in [(1u32, 4u32), (2, 2)] {
        let init = armed(generation, rays, 0)?;
        let (out, raw) = sample(tsharp_ok, 1, &init, sample_addr)?;
        ensure!(out == out_mix, "armed sampling must not change results");
        ensure!(
            counter_words(&raw) == expected_mix,
            "armed sampling counters"
        );
        ensure!(
            bvh_samples::asked_count(&region(&raw))? == LANES,
            "every lane asks once"
        );
        let decoded = bvh_samples::decode(&region(&raw), generation)?;
        ensure!(
            decoded.len() == rays as usize,
            "expected {rays} rays, got {}",
            decoded.len()
        );
        for sample in &decoded {
            ensure!(
                sample.torn.is_empty() && sample.steps.len() == 1,
                "one complete step per ray: {sample:?}"
            );
            let step = sample.steps[0];
            // Which lanes claim is not fixed; find one with these inputs.
            let lane = ray_words.chunks_exact(16).enumerate().find(|(lane, ray)| {
                let inputs = [step.origin, step.direction, step.inverse_direction]
                    .concat()
                    .into_iter()
                    .map(f32::to_bits);
                u64::from(ray[0]) == step.node_pointer
                    && ray[1] == step.extent.to_bits()
                    && inputs.eq(ray[2..11].iter().copied())
                    && out_mix[lane * 4..lane * 4 + 4] == step.result
            });
            ensure!(lane.is_some(), "no lane matches {step:?}");
            ensure!(
                step.shader_tag == SAMPLE_TAG && step.descriptor == tsharp_ok,
                "tag or descriptor mismatch: {step:?}"
            );
            if let (Some(address), Some(node)) = (step.resolved_address, step.node_words) {
                let at = ((address - bvh_base) / 4) as usize;
                // Box32 nodes are read whole, other types to the smallest size.
                let read = if step.node_type == BOX32_NODE_TYPE {
                    node.len()
                } else {
                    node.len() / 2
                };
                ensure!(
                    words[at..at + read] == node[..read] && node[read..].iter().all(|&w| w == 0),
                    "node words mismatch"
                );
            }
            sampled_steps += 1;
        }
    }
    let (_, raw) = sample(tsharp_ok, 1, &armed(3, 4, 0)?, 0)?;
    let kept = region(&raw);
    ensure!(
        bvh_samples::decode(&kept, 3)?.is_empty() && bvh_samples::asked_count(&kept)? == 0,
        "a null address must record and count nothing"
    );
    ensure!(
        bvh_samples::decode(&kept, 1)?.len() == 2 && bvh_samples::decode(&kept, 2)?.len() == 2,
        "older records stay until their slot is reused"
    );

    // Many workgroups ask at once. They all run the same rays, so the output
    // does not depend on their order, and neither do the counts below.
    let all_slots = |raw: &[u8], generation: u32| -> Result<Vec<bvh_samples::Step>> {
        let decoded = bvh_samples::decode(&region(raw), generation)?;
        ensure!(
            decoded.len() == bvh_samples::MAX_RAYS as usize,
            "expected every slot, got {}",
            decoded.len()
        );
        decoded
            .iter()
            .map(|sample| {
                ensure!(
                    sample.torn.is_empty() && sample.steps.len() == 1,
                    "one complete step per slot: {sample:?}"
                );
                Ok(sample.steps[0])
            })
            .collect()
    };
    let group_counts = expected_mix.map(|n| n * GROUPS);

    // First come: every invocation contends for the slots.
    let init = armed(4, bvh_samples::MAX_RAYS, 0)?;
    let (out, raw) = sample(tsharp_ok, GROUPS, &init, sample_addr)?;
    ensure!(out == out_mix, "contended sampling must not change results");
    ensure!(counter_words(&raw) == group_counts, "contended counters");
    ensure!(
        bvh_samples::asked_count(&region(&raw))? == PER_DISPATCH,
        "every invocation is counted"
    );
    all_slots(&raw, 4)?;

    // A stride that picks as many numbers as there are slots, so two rays in
    // one slot would leave another empty. The dispatches are fence separated,
    // so each takes the same share whichever invocations hold its numbers.
    // Word 1 bits 8..12 of the descriptor are unused; they mark the dispatch.
    let share = bvh_samples::MAX_RAYS / DISPATCHES;
    let marked = |dispatch: u32| {
        let mut tsharp = tsharp_ok;
        tsharp[1] |= dispatch << 8;
        tsharp
    };
    let mut init = armed(5, bvh_samples::MAX_RAYS, PER_DISPATCH / share)?;
    let mut raw = Vec::new();
    for dispatch in 0..DISPATCHES {
        let (out, read) = sample(marked(dispatch), GROUPS, &init, sample_addr)?;
        ensure!(out == out_mix, "strided sampling must not change results");
        ensure!(counter_words(&read) == group_counts, "strided counters");
        // Later dispatches clear the counters and keep the header.
        init.truncate(TELEM_BYTES as usize);
        raw = read;
    }
    let asked = bvh_samples::asked_count(&region(&raw))?;
    ensure!(
        asked == DISPATCHES * PER_DISPATCH,
        "asked {asked} invocations"
    );
    let steps = all_slots(&raw, 5)?;
    for dispatch in 0..DISPATCHES {
        let taken = steps
            .iter()
            .filter(|step| step.descriptor == marked(dispatch))
            .count();
        ensure!(
            taken == share as usize,
            "dispatch {dispatch} took {taken} slots"
        );
    }
    println!(
        "device: {device_name} | bvh_ray_samples steps={sampled_steps} rearm=ok stride=ok asked={asked}"
    );

    host.wait_idle()?;
    host.destroy_command_list(init_list);
    host.destroy_fence(init_fence);
    host.destroy_buffer(sample_buf);
    host.destroy_compute_pipeline(ray_pipe);
    host.destroy_buffer(counter_buf);
    host.destroy_buffer(bvh_buf);
    host.destroy_buffer(bvh_up);
    host.destroy_compute_pipeline(pipe);
    host.destroy_root_signature(sig);

    println!(
        "device: {device_name} | bvh_telemetry box16={} box32={} tri_tests={} tri_hits={} box_hits={} invalid={} bad_tsharp={} zero_bda=ok tri_bad_or_degen={} translate_invalid={} inv_rej={} hit_box={} hit_tri={} hit_inst={} hit_other={} nan_rej={} ray_bad_rej={} slab_miss={}",
        counts_mix[0],
        counts_mix[1],
        counts_mix[2],
        counts_mix[3],
        counts_mix[4],
        counts_mix[5],
        counts_bad[5],
        counts_mix[6],
        counts_mix[7],
        counts_mix[8],
        counts_mix[9],
        counts_mix[10],
        counts_mix[11],
        counts_mix[12],
        counts_mix[13],
        counts_mix[14],
        counts_mix[15],
    );
    Ok(())
}

/// The telemetry buffer of one dispatch of `groups` workgroups: `init` is
/// copied over its start, the shader gets `address`, and `bytes` are read back.
#[derive(Clone, Copy)]
struct Counters<'a> {
    buffer: BufferId,
    address: u64,
    init: &'a [u8],
    bytes: u64,
    groups: u32,
}

fn counter_words(raw: &[u8]) -> [u32; 16] {
    std::array::from_fn(|i| {
        u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]])
    })
}

fn dispatch_telemetry(
    host: &dyn HostGpu,
    pipe: ComputePipelineId,
    tsharp: [u32; 4],
    ray_words: &[u32],
    counters: &Counters<'_>,
) -> Result<(Vec<u32>, Vec<u8>)> {
    let Counters {
        buffer: counter_buf,
        address: push_telem_addr,
        init,
        bytes,
        groups,
    } = *counters;
    let init_bytes = init.len() as u64;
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

    let zero_up = host.create_buffer(
        &BufferDesc::new(
            init_bytes,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let mut zm = host.map_buffer(zero_up, 0, init_bytes)?;
    zm.write(0, init)?;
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
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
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
        &BufferCopy::new(BufferRange::new(zero_up, 0, init_bytes), counter_buf, 0),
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
    host.dispatch(list, DispatchArgs::new(groups, 1, 1))?;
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
        &BufferCopy::new(BufferRange::new(counter_buf, 0, bytes), cnt_rb, 0),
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

    let mut raw_cnt = vec![0u8; bytes as usize];
    let mut cm = host.map_buffer(cnt_rb, 0, bytes)?;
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
    Ok((out, raw_cnt))
}
