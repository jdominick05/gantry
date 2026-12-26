//! Clean-room synthetic factorial benchmark for `HelperInlinePolicy` (`#222`)
//! crossed with `F32DenormMode` (`Software` vs `HardwareFtz32`) across small,
//! medium, and large compute shaders exercising `v_mul_legacy_f32`, `v_mad_f32`,
//! and guarded `buffer_load_dword` / `buffer_store_dword`.
//!
//! For each `(size, denorm_mode, inline_policy)` cell it:
//! 1. Emits SPIR-V and records word count plus `OpFunction` / `DontInline` counts.
//! 2. Times `--runs N` (default 3) cold `vkCreateComputePipelines` calls with a
//!    freshly created empty `VkPipelineCache` and a distinct live per-run
//!    literal salt written to each lane's trailing dword (`offset: 124`) so
//!    driver-internal disk/process shader caches cannot serve a warm hit.
//! 3. Dispatches once on the device with a truncated output V# (`lanes 30..32`
//!    out of bounds) and checks every in-bounds lane (including the salt dword)
//!    bit-for-bit against an independent CPU reference while verifying OOB lanes
//!    stay untouched (`0xDEAD_BEEF`), proving guards remain enforced under
//!    every policy.
//!
//! `cargo run --release --bin inline_bench -- [--device N] [--validation] [--runs N]`

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::{validation_errors, Context};
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_with_options, EmitOptions, F32DenormMode, HelperInlinePolicy};
use std::time::Instant;

const LANES: usize = 32;
const STRIDE_BYTES: usize = 128; // 32 dwords per lane; covers mem_ops up to 32
const TOTAL_BYTES: u64 = (LANES * STRIDE_BYTES) as u64;
const OOB_LANES_VALID: usize = 30;
const SENTINEL: u32 = 0xDEAD_BEEF;
const MIN_NORMAL: u32 = 0x0080_0000;
const SIGN_BIT: u32 = 0x8000_0000;
const ABS_MASK: u32 = 0x7FFF_FFFF;

#[derive(Clone, Copy)]
struct BenchCase {
    name: &'static str,
    mem_ops: usize,
    alu_pairs: usize,
}

const CASES: [BenchCase; 3] = [
    // Low guarded-site density (<= 8): InlineEligible inlines all 5 helpers.
    BenchCase {
        name: "small",
        mem_ops: 2,
        alu_pairs: 4,
    },
    // High guarded-site density (> 8): InlineEligible inlines SmallBranchless
    // (flush_denormal, legacy_mul, mubuf_bounds) while keeping guarded_load/store DontInline.
    BenchCase {
        name: "medium",
        mem_ops: 12,
        alu_pairs: 16,
    },
    BenchCase {
        name: "large",
        mem_ops: 24,
        alu_pairs: 64,
    },
];

const fn v_mov_lit(vdst: u32) -> u32 {
    0x7E00_02FF | (vdst << 17)
}

const fn v_mul_legacy_f32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x07 << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn v_mad_f32(vdst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [
        0xD541_0000 | vdst,
        (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18),
    ]
}

const fn buffer_load_dword(vdst: u32, vaddr: u32, srsrc_lo: u32, offset: u16) -> [u32; 2] {
    [
        0xE030_1000 | ((offset as u32) & 0xFFF),
        (0x7D << 24) | ((srsrc_lo >> 2) << 16) | (vdst << 8) | vaddr,
    ]
}

const fn buffer_store_dword(vdata: u32, vaddr: u32, srsrc_lo: u32, offset: u16) -> [u32; 2] {
    [
        0xE070_1000 | ((offset as u32) & 0xFFF),
        (0x7D << 24) | ((srsrc_lo >> 2) << 16) | (vdata << 8) | vaddr,
    ]
}

fn ref_flush_denormal(bits: u32) -> u32 {
    if (bits & ABS_MASK) < MIN_NORMAL {
        bits & SIGN_BIT
    } else {
        bits
    }
}

fn ref_legacy_mul(a: u32, b: u32) -> u32 {
    let la = ref_flush_denormal(a);
    let rb = ref_flush_denormal(b);
    let prod = ref_flush_denormal((f32::from_bits(la) * f32::from_bits(rb)).to_bits());
    if (la & ABS_MASK) == 0 || (rb & ABS_MASK) == 0 {
        0
    } else {
        prod
    }
}

fn ref_mad_f32(a: u32, b: u32, c: u32) -> u32 {
    let fa = f32::from_bits(ref_flush_denormal(a));
    let fb = f32::from_bits(ref_flush_denormal(b));
    let fc = f32::from_bits(ref_flush_denormal(c));
    let prod = f32::from_bits(ref_flush_denormal((fa * fb).to_bits()));
    ref_flush_denormal((prod + fc).to_bits())
}

const SALT_DWORD_INDEX: usize = (STRIDE_BYTES / 4) - 1; // offset 124

fn build_shader(case: BenchCase, salt: u32) -> Result<gfx10_spv::ir::Program> {
    let mut cw = Vec::new();
    // v10 = tid * 128
    cw.push(0x3414_0087); // v_lshlrev_b32 v10, 7, v0
    cw.extend([v_mov_lit(3), 1.0f32.to_bits()]); // v3 = acc = 1.0
    cw.extend([v_mov_lit(4), 0.5f32.to_bits()]); // v4 = 0.5

    // Spread ALU pairs evenly across mem_ops while ensuring all alu_pairs run.
    let base_pairs = case.alu_pairs / case.mem_ops;
    let rem_pairs = case.alu_pairs % case.mem_ops;
    for i in 0..case.mem_ops {
        let off = (i * 4) as u16;
        cw.extend(buffer_load_dword(1, 10, 0, off));
        let iters = base_pairs + usize::from(i < rem_pairs);
        for _ in 0..iters {
            cw.push(v_mul_legacy_f32(3, 256 + 3, 1));
            cw.extend(v_mad_f32(3, 256 + 3, 256 + 4, 256 + 1));
        }
        cw.extend(buffer_store_dword(3, 10, 4, off));
    }
    // Live per-run salt store into trailing dword (offset 124) defeats driver-internal
    // shader caches across repeated runs and policies with identical helper hints.
    cw.extend([v_mov_lit(30), salt]);
    cw.extend(buffer_store_dword(30, 10, 4, (SALT_DWORD_INDEX * 4) as u16));
    cw.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = cw.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    Ok(program)
}

fn make_io(program: &gfx10_spv::ir::Program) -> Io {
    let tid = program
        .inputs
        .iter()
        .find(|(reg, _)| *reg == Reg::V(0))
        .map(|(_, val)| *val)
        .expect("v0 input");
    Io {
        inputs: vec![(tid, Input::ThreadIdInGroup(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn init_inputs() -> Vec<u32> {
    let mut words = vec![0u32; (TOTAL_BYTES / 4) as usize];
    for lane in 0..LANES {
        for i in 0..(STRIDE_BYTES / 4) {
            let val = if lane == 0 && i == 0 {
                0x0040_0000u32 // positive subnormal
            } else if lane == 1 && i == 0 {
                0x8040_0000u32 // negative subnormal
            } else {
                match (lane + i) % 4 {
                    0 => 1.0f32.to_bits(),
                    1 => 0.5f32.to_bits(),
                    2 => 1.5f32.to_bits(),
                    _ => 0.75f32.to_bits(),
                }
            };
            words[lane * (STRIDE_BYTES / 4) + i] = val;
        }
    }
    words
}

fn cpu_expected(case: BenchCase, inputs: &[u32]) -> Vec<u32> {
    let mut out = vec![SENTINEL; (TOTAL_BYTES / 4) as usize];
    let base_pairs = case.alu_pairs / case.mem_ops;
    let rem_pairs = case.alu_pairs % case.mem_ops;
    let half = 0.5f32.to_bits();
    for lane in 0..OOB_LANES_VALID {
        let mut acc = 1.0f32.to_bits();
        for i in 0..case.mem_ops {
            let v1 = inputs[lane * (STRIDE_BYTES / 4) + i];
            let iters = base_pairs + usize::from(i < rem_pairs);
            for _ in 0..iters {
                acc = ref_legacy_mul(acc, v1);
                acc = ref_mad_f32(acc, half, v1);
            }
            out[lane * (STRIDE_BYTES / 4) + i] = acc;
        }
    }
    out
}

fn count_fn_controls(words: &[u32]) -> (usize, usize) {
    let mut total = 0usize;
    let mut dont_inline = 0usize;
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xFFFF;
        if op == 54 && count == 5 {
            total += 1;
            if words[at + 3] == 2 {
                dont_inline += 1;
            }
        }
        at += count;
    }
    (total, dont_inline)
}

fn compile_cold_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spirv: &[u32],
) -> Result<(vk::Pipeline, f64)> {
    let cache =
        unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)?
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let t0 = Instant::now();
    let res = unsafe { device.create_compute_pipelines(cache, &[info], None) };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    unsafe {
        device.destroy_shader_module(module, None);
        device.destroy_pipeline_cache(cache, None);
    }
    let pipeline = res
        .map_err(|(_, e)| anyhow!("vkCreateComputePipelines failed: {e}"))?
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("vkCreateComputePipelines returned no pipeline"))?;
    Ok((pipeline, elapsed_ms))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|a| a == "--validation");
    let device_idx = args
        .windows(2)
        .find(|w| w[0] == "--device")
        .and_then(|w| w[1].parse::<usize>().ok());
    let runs = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse::<usize>().ok())
        .unwrap_or(3)
        .max(1);

    let context = Context::new(validation, device_idx, None)?;
    let device = &context.device;
    let props = unsafe { context.instance.get_physical_device_properties(context.pd) };
    let dev_name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let mut v12_props = vk::PhysicalDeviceVulkan12Properties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v12_props);
    unsafe {
        context
            .instance
            .get_physical_device_properties2(context.pd, &mut props2);
    }
    let hw_ftz_supported = v12_props.shader_denorm_flush_to_zero_float32 == vk::TRUE
        && v12_props.denorm_behavior_independence != vk::ShaderFloatControlsIndependence::NONE;
    println!(
        "device: {dev_name} | driver={:#x} | runs={runs} | hw_ftz32={hw_ftz_supported}",
        props.driver_version
    );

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

    let inputs = init_inputs();
    let input_bytes: Vec<u8> = inputs.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let sentinel_words = vec![SENTINEL; (TOTAL_BYTES / 4) as usize];
    let sentinel_bytes: Vec<u8> = sentinel_words
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect();

    let in_upload = allocator.create_buffer(
        TOTAL_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let out_upload = allocator.create_buffer(
        TOTAL_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Upload,
    )?;
    let in_buf = allocator.create_buffer(
        TOTAL_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Device,
    )?;
    let out_buf = allocator.create_buffer(
        TOTAL_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        TOTAL_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    unsafe {
        in_upload
            .allocation
            .write(&input_bytes)
            .ok_or_else(|| anyhow!("input upload not mapped"))?;
        out_upload
            .allocation
            .write(&sentinel_bytes)
            .ok_or_else(|| anyhow!("output upload not mapped"))?;
    }

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(32)];
    let pipe_layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges),
            None,
        )?
    };
    let push_words: [u32; 8] = [
        in_buf.address as u32,
        (in_buf.address >> 32) as u32,
        TOTAL_BYTES as u32,
        0,
        out_buf.address as u32,
        (out_buf.address >> 32) as u32,
        (OOB_LANES_VALID * STRIDE_BYTES) as u32, // truncate output V# to prove OOB store drops
        0,
    ];
    let push_bytes: Vec<u8> = push_words.iter().flat_map(|w| w.to_ne_bytes()).collect();

    println!(
        "{:<7} {:<14} {:<15} {:>6} {:>7} {:>9} {:>9} {:>9} {:<8}",
        "size", "denorm", "policy", "words", "fn/di", "med_ms", "min_ms", "max_ms", "check"
    );

    let policies = [
        ("DontInlineAll", HelperInlinePolicy::DontInlineAll),
        ("InlineEligible", HelperInlinePolicy::InlineEligible),
        ("InlineAll", HelperInlinePolicy::InlineAll),
    ];
    let denorm_modes = [
        ("Software", F32DenormMode::Software),
        ("HardwareFtz32", F32DenormMode::HardwareFtz32),
    ];

    let run_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u32)
        .unwrap_or(0xA5A5_5A5A);
    let mut salt_seq = 0u32;
    for case in CASES {
        let expected = cpu_expected(case, &inputs);
        for (denorm_name, denorm_mode) in denorm_modes {
            if denorm_mode == F32DenormMode::HardwareFtz32 && !hw_ftz_supported {
                println!(
                    "SKIPPED: {} HardwareFtz32 (shaderDenormFlushToZeroFloat32 unsupported)",
                    case.name
                );
                continue;
            }
            for (policy_name, policy) in policies {
                let opts = EmitOptions::default()
                    .with_f32_denorm_mode(denorm_mode)
                    .with_helper_inline_policy(policy);
                let mut times = Vec::with_capacity(runs);
                let mut last_pipeline = vk::Pipeline::null();
                let mut last_salt = 0u32;
                let mut last_words = 0usize;
                let mut last_fn = (0usize, 0usize);
                for r in 0..runs {
                    salt_seq = salt_seq.wrapping_add(1);
                    let salt = run_epoch ^ salt_seq.wrapping_mul(0x9E37_79B9);
                    let program = build_shader(case, salt)?;
                    let io = make_io(&program);
                    let spirv =
                        emit_compute_with_options(&program, &io, 8, [32, 1, 1], 0, opts.clone())?;
                    last_words = spirv.words.len();
                    last_fn = count_fn_controls(&spirv.words);
                    last_salt = salt;
                    let (pipe, ms) = compile_cold_pipeline(device, pipe_layout, &spirv.words)?;
                    times.push(ms);
                    if r + 1 == runs {
                        last_pipeline = pipe;
                    } else {
                        unsafe { device.destroy_pipeline(pipe, None) };
                    }
                }
                let (fn_total, fn_di) = last_fn;
                times.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times[times.len() / 2];
                let min_ms = times[0];
                let max_ms = times[times.len() - 1];

                // Dispatch & readback correctness + OOB guard check.
                let frame = frames.begin(device)?;
                let cmd = frame.cmd;
                unsafe {
                    device.cmd_copy_buffer(
                        cmd,
                        in_upload.buffer,
                        in_buf.buffer,
                        &[vk::BufferCopy::default().size(TOTAL_BYTES)],
                    );
                    device.cmd_copy_buffer(
                        cmd,
                        out_upload.buffer,
                        out_buf.buffer,
                        &[vk::BufferCopy::default().size(TOTAL_BYTES)],
                    );
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&[barrier(
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_WRITE,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                        )]),
                    );
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, last_pipeline);
                    device.cmd_push_constants(
                        cmd,
                        pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &push_bytes,
                    );
                    device.cmd_dispatch(cmd, 1, 1, 1);
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&[barrier(
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_WRITE,
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_READ,
                        )]),
                    );
                    device.cmd_copy_buffer(
                        cmd,
                        out_buf.buffer,
                        readback.buffer,
                        &[vk::BufferCopy::default().size(TOTAL_BYTES)],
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
                unsafe { device.destroy_pipeline(last_pipeline, None) };

                let raw = unsafe { readback.allocation.read(TOTAL_BYTES as usize) }
                    .ok_or_else(|| anyhow!("readback not mapped"))?;
                let got: Vec<u32> = raw
                    .chunks_exact(4)
                    .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                for lane in 0..LANES {
                    for i in 0..case.mem_ops {
                        let idx = lane * (STRIDE_BYTES / 4) + i;
                        ensure!(
                            got[idx] == expected[idx],
                            "{} {denorm_name} {policy_name} lane={lane} i={i}: got {:#010x}, expected {:#010x}",
                            case.name,
                            got[idx],
                            expected[idx]
                        );
                    }
                    let salt_idx = lane * (STRIDE_BYTES / 4) + SALT_DWORD_INDEX;
                    let expected_salt = if lane < OOB_LANES_VALID {
                        last_salt
                    } else {
                        SENTINEL
                    };
                    ensure!(
                        got[salt_idx] == expected_salt,
                        "{} {denorm_name} {policy_name} lane={lane} salt: got {:#010x}, expected {:#010x}",
                        case.name,
                        got[salt_idx],
                        expected_salt
                    );
                }
                println!(
                    "{:<7} {:<14} {:<15} {:>6} {:>3}/{:<3} {:>9.3} {:>9.3} {:>9.3} {:<8}",
                    case.name,
                    denorm_name,
                    policy_name,
                    last_words,
                    fn_total,
                    fn_di,
                    med_ms,
                    min_ms,
                    max_ms,
                    "ok"
                );
            }
        }
    }

    unsafe { device.destroy_pipeline_layout(pipe_layout, None) };
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(out_buf);
    allocator.destroy_buffer(in_buf);
    allocator.destroy_buffer(out_upload);
    allocator.destroy_buffer(in_upload);
    frames.destroy(device);
    let errs = validation_errors();
    ensure!(errs == 0, "expected 0 validation errors, got {errs}");
    println!("inline_bench: 0 validation errors");
    context.finish()
}
