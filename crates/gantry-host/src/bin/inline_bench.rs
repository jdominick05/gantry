//! Clean-room synthetic factorial benchmark for `HelperInlinePolicy` (`#222`)
//! crossed with `F32DenormMode` (`Software` vs `HardwareFtz32`) across small,
//! medium, large, and opt-in divergent XL (~250K words), XXL-500K (~500K
//! words), and XXL-1M (~1M words) compute shaders.
//!
//! For each `(size, denorm_mode, inline_policy)` cell it:
//! 1. Emits SPIR-V and records word count plus `OpFunction`, `DontInline`,
//!    `OpPhi`, `OpSelect`, and `OpFunctionCall` counts.
//! 2. Times `--runs N` (default 3) cold `vkCreateComputePipelines` calls with a
//!    freshly created empty `VkPipelineCache` and a distinct live per-run
//!    literal salt written to each lane's trailing dword (`offset: 124`) so
//!    driver-internal disk/process shader caches cannot serve a warm hit.
//! 3. Records process private/peak commit memory (`K32GetProcessMemoryInfo` on
//!    Windows, `/proc/self/status` on Linux, `0` elsewhere).
//! 4. Dispatches on the device with a truncated output V# (`lanes 30..32` out
//!    of bounds), measures median GPU execution time via `TIMESTAMP` queries
//!    when supported, and checks every in-bounds output dword (plus salt)
//!    bit-for-bit against an independent CPU reference while verifying OOB
//!    lanes stay untouched (`0xDEAD_BEEF`).
//!
//! `cargo run --release --bin inline_bench -- [--device N] [--validation] [--runs N] [--xl | --tier list]`

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::{validation_errors, Context, SubgroupOps};
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_with_options, EmitOptions, F32DenormMode, HelperInlinePolicy};
use std::time::Instant;

const LANES: usize = 32;
const STRIDE_DWORDS: usize = 32;
const STRIDE_BYTES: usize = STRIDE_DWORDS * 4; // 128 bytes/lane
const TOTAL_BYTES: u64 = (LANES * STRIDE_BYTES) as u64;
const OOB_LANES_VALID: usize = 30;
const SENTINEL: u32 = 0xDEAD_BEEF;
const SALT_DWORD_INDEX: usize = STRIDE_DWORDS - 1; // offset 124
const MIN_NORMAL: u32 = 0x0080_0000;
const SIGN_BIT: u32 = 0x8000_0000;
const ABS_MASK: u32 = 0x7FFF_FFFF;

const GPU_WARMUP: usize = 1;
const GPU_TIMED_RUNS: usize = 5;

const OP_PHI: u32 = 245;
const OP_SELECT: u32 = 169;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_CALL: u32 = 57;

#[derive(Clone, Copy)]
enum TierKind {
    Straight { mem_ops: usize, alu_pairs: usize },
    DivergentLadder { stages: usize },
}

#[derive(Clone, Copy)]
struct BenchCase {
    name: &'static str,
    kind: TierKind,
}

const ALL_CASES: [BenchCase; 6] = [
    // Low guarded-site density (<= 8): InlineEligible inlines all 5 helpers.
    BenchCase {
        name: "small",
        kind: TierKind::Straight {
            mem_ops: 2,
            alu_pairs: 4,
        },
    },
    // High guarded-site density (> 8): InlineEligible inlines SmallBranchless
    // (flush_denormal, legacy_mul, mubuf_bounds) while keeping guarded_load/store DontInline.
    BenchCase {
        name: "medium",
        kind: TierKind::Straight {
            mem_ops: 12,
            alu_pairs: 16,
        },
    },
    BenchCase {
        name: "large",
        kind: TierKind::Straight {
            mem_ops: 24,
            alu_pairs: 64,
        },
    },
    // Opt-in XL/XXL divergent control-flow ladder tiers (~250K / ~500K / ~1M SPIR-V words
    // under Software / DontInlineAll) with 8 live VGPR accumulators and nested EXEC guards.
    BenchCase {
        name: "xl",
        kind: TierKind::DivergentLadder { stages: 150 },
    },
    BenchCase {
        name: "xxl500k",
        kind: TierKind::DivergentLadder { stages: 300 },
    },
    BenchCase {
        name: "xxl1m",
        kind: TierKind::DivergentLadder { stages: 600 },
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

const fn v_cmp_gt_u32_vcc_imm(imm: u32, vsrc1: u32) -> u32 {
    0x7D88_0080 | (vsrc1 << 9) | (imm & 0x3F)
}

const fn v_and_b32_imm(vdst: u32, imm: u32, vsrc1: u32) -> u32 {
    0x3600_0080 | (vdst << 17) | (vsrc1 << 9) | (imm & 0x3F)
}

const S_AND_SAVEEXEC_B64_S12_VCC: u32 = 0xBE8C_246A;
const S_AND_SAVEEXEC_B64_S14_VCC: u32 = 0xBE8E_246A;
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C;
const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E;
const V_CMP_EQ_U32_VCC_0_V2: u32 = 0x7D84_0480;

fn patch_branch_execz(words: &mut [u32], branch_idx: usize, target_idx: usize) {
    let rel = (target_idx as i32) - ((branch_idx as i32) + 1);
    assert!(
        i16::try_from(rel).is_ok(),
        "branch offset overflow: {rel} dwords"
    );
    words[branch_idx] = 0xBF88_0000 | ((rel as i16 as u16) as u32);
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

fn outer_thresh(stage: usize) -> u32 {
    match stage % 6 {
        0 => 28,
        1 => 24,
        2 => 20,
        3 => 16,
        4 => 12,
        _ => 8,
    }
}

fn inner_mask(stage: usize) -> u32 {
    if stage % 2 == 0 {
        1
    } else {
        3
    }
}

fn build_shader(case: BenchCase, salt: u32) -> Result<gfx10_spv::ir::Program> {
    let mut cw = Vec::new();
    match case.kind {
        TierKind::Straight { mem_ops, alu_pairs } => {
            // v10 = tid * 128
            cw.push(0x3414_0087); // v_lshlrev_b32 v10, 7, v0
            cw.extend([v_mov_lit(3), 1.0f32.to_bits()]); // v3 = acc = 1.0
            cw.extend([v_mov_lit(4), 0.5f32.to_bits()]); // v4 = 0.5

            let base_pairs = alu_pairs / mem_ops;
            let rem_pairs = alu_pairs % mem_ops;
            for i in 0..mem_ops {
                let off = (i * 4) as u16;
                cw.extend(buffer_load_dword(1, 10, 0, off));
                let iters = base_pairs + usize::from(i < rem_pairs);
                for _ in 0..iters {
                    cw.push(v_mul_legacy_f32(3, 256 + 3, 1));
                    cw.extend(v_mad_f32(3, 256 + 3, 256 + 4, 256 + 1));
                }
                cw.extend(buffer_store_dword(3, 10, 4, off));
            }
            // Live per-run salt store into trailing dword (offset 124).
            cw.extend([v_mov_lit(30), salt]);
            cw.extend(buffer_store_dword(30, 10, 4, (SALT_DWORD_INDEX * 4) as u16));
        }
        TierKind::DivergentLadder { stages } => {
            // v20 = tid * 128 (keep v3..=v10 free as 8 live accumulator VGPRs).
            cw.push(0x3428_0087); // v_lshlrev_b32 v20, 7, v0
            cw.extend([v_mov_lit(11), 0.5f32.to_bits()]); // v11 = 0.5
            for r in 0..8u32 {
                let init = (1.0f32 + r as f32 * 0.125f32).to_bits();
                cw.extend([v_mov_lit(3 + r), init]);
            }

            for s in 0..stages {
                let thresh = outer_thresh(s);
                let mask = inner_mask(s);
                let load_off_a = ((s % 24) * 4) as u16;
                let load_off_b = (((s + 7) % 24) * 4) as u16;
                let store_slot_a = 8 + (s % 8);
                let store_slot_b = 16 + (s % 8);

                // Outer divergent guard: if (tid < thresh) { ... }
                cw.push(v_cmp_gt_u32_vcc_imm(thresh, 0));
                cw.push(S_AND_SAVEEXEC_B64_S12_VCC);
                let outer_br = cw.len();
                cw.push(0); // patched s_cbranch_execz -> after_stage

                cw.extend(buffer_load_dword(1, 20, 0, load_off_a));
                for k in 0..4u32 {
                    let acc = 3 + k;
                    let mix = 3 + ((k + 4) & 7);
                    cw.push(v_mul_legacy_f32(acc, 256 + acc, 1));
                    cw.extend(v_mad_f32(acc, 256 + acc, 256 + 11, 256 + mix));
                }
                cw.extend(buffer_store_dword(3, 20, 4, (store_slot_a * 4) as u16));

                // Nested divergent guard: if ((tid & mask) == 0) { ... }
                cw.push(v_and_b32_imm(2, mask, 0));
                cw.push(V_CMP_EQ_U32_VCC_0_V2);
                cw.push(S_AND_SAVEEXEC_B64_S14_VCC);
                let inner_br = cw.len();
                cw.push(0); // patched s_cbranch_execz -> inner_merge

                cw.extend(buffer_load_dword(1, 20, 0, load_off_b));
                for k in 0..4u32 {
                    let acc = 7 + k;
                    let mix = 3 + k;
                    cw.push(v_mul_legacy_f32(acc, 256 + acc, 1));
                    cw.extend(v_mad_f32(acc, 256 + acc, 256 + 11, 256 + mix));
                }
                cw.extend(buffer_store_dword(7, 20, 4, (store_slot_b * 4) as u16));

                let inner_merge = cw.len();
                patch_branch_execz(&mut cw, inner_br, inner_merge);
                cw.push(S_MOV_B64_EXEC_S14);

                for k in 0..2u32 {
                    let acc = 3 + ((s as u32 + k) & 7);
                    let mix = 3 + ((acc - 3 + 3) & 7);
                    cw.push(v_mul_legacy_f32(acc, 256 + acc, mix));
                    cw.extend(v_mad_f32(acc, 256 + acc, 256 + 11, 256 + 1));
                }

                let after_stage = cw.len();
                patch_branch_execz(&mut cw, outer_br, after_stage);
                cw.push(S_MOV_B64_EXEC_S12);
            }

            // Dump all 8 live accumulators to dwords 0..8 so none are dead-code eliminated.
            for r in 0..8u32 {
                cw.extend(buffer_store_dword(3 + r, 20, 4, (r * 4) as u16));
            }
            // Live per-run salt store into trailing dword (offset 124).
            cw.extend([v_mov_lit(30), salt]);
            cw.extend(buffer_store_dword(30, 20, 4, (SALT_DWORD_INDEX * 4) as u16));
        }
    }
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
        for i in 0..STRIDE_DWORDS {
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
            words[lane * STRIDE_DWORDS + i] = val;
        }
    }
    words
}

/// Returns `(expected_words, valid_mask_per_lane)` where `valid_mask_per_lane[i]`
/// marks dwords that must match `expected_words` (unwritten slots stay `SENTINEL`).
fn cpu_expected(case: BenchCase, inputs: &[u32], salt: u32) -> (Vec<u32>, Vec<bool>) {
    let mut out = vec![SENTINEL; (TOTAL_BYTES / 4) as usize];
    let mut checked = vec![false; (TOTAL_BYTES / 4) as usize];
    let half = 0.5f32.to_bits();
    match case.kind {
        TierKind::Straight { mem_ops, alu_pairs } => {
            let base_pairs = alu_pairs / mem_ops;
            let rem_pairs = alu_pairs % mem_ops;
            for lane in 0..LANES {
                if lane < OOB_LANES_VALID {
                    let mut acc = 1.0f32.to_bits();
                    for i in 0..mem_ops {
                        let v1 = inputs[lane * STRIDE_DWORDS + i];
                        let iters = base_pairs + usize::from(i < rem_pairs);
                        for _ in 0..iters {
                            acc = ref_legacy_mul(acc, v1);
                            acc = ref_mad_f32(acc, half, v1);
                        }
                        let idx = lane * STRIDE_DWORDS + i;
                        out[idx] = acc;
                        checked[idx] = true;
                    }
                    let salt_idx = lane * STRIDE_DWORDS + SALT_DWORD_INDEX;
                    out[salt_idx] = salt;
                    checked[salt_idx] = true;
                } else {
                    for slot in 0..STRIDE_DWORDS {
                        checked[lane * STRIDE_DWORDS + slot] = true;
                    }
                }
            }
        }
        TierKind::DivergentLadder { stages } => {
            for lane in 0..LANES {
                let mut acc = [0u32; 8];
                for r in 0..8usize {
                    acc[r] = (1.0f32 + r as f32 * 0.125f32).to_bits();
                }
                let mut last_loaded;
                let base = lane * STRIDE_DWORDS;
                for s in 0..stages {
                    let thresh = outer_thresh(s);
                    let mask = inner_mask(s);
                    let outer_on = (lane as u32) < thresh;
                    let inner_on = outer_on && ((lane as u32) & mask) == 0;
                    if outer_on {
                        last_loaded = inputs[base + (s % 24)];
                        for k in 0..4usize {
                            let mix = acc[(k + 4) & 7];
                            acc[k] = ref_legacy_mul(acc[k], last_loaded);
                            acc[k] = ref_mad_f32(acc[k], half, mix);
                        }
                        if lane < OOB_LANES_VALID {
                            let slot = 8 + (s % 8);
                            out[base + slot] = acc[0];
                            checked[base + slot] = true;
                        }
                        if inner_on {
                            last_loaded = inputs[base + ((s + 7) % 24)];
                            for k in 0..4usize {
                                let mix = acc[k];
                                acc[4 + k] = ref_legacy_mul(acc[4 + k], last_loaded);
                                acc[4 + k] = ref_mad_f32(acc[4 + k], half, mix);
                            }
                            if lane < OOB_LANES_VALID {
                                let slot = 16 + (s % 8);
                                out[base + slot] = acc[4];
                                checked[base + slot] = true;
                            }
                        }
                        for k in 0..2usize {
                            let idx = (s + k) & 7;
                            let mix = acc[(idx + 3) & 7];
                            acc[idx] = ref_legacy_mul(acc[idx], mix);
                            acc[idx] = ref_mad_f32(acc[idx], half, last_loaded);
                        }
                    }
                }
                if lane < OOB_LANES_VALID {
                    for r in 0..8usize {
                        out[base + r] = acc[r];
                        checked[base + r] = true;
                    }
                    out[base + SALT_DWORD_INDEX] = salt;
                    checked[base + SALT_DWORD_INDEX] = true;
                } else {
                    for slot in 0..STRIDE_DWORDS {
                        checked[base + slot] = true;
                    }
                }
            }
        }
    }
    (out, checked)
}

#[derive(Default)]
struct SpirvStats {
    words: usize,
    fn_total: usize,
    fn_di: usize,
    phi: usize,
    select: usize,
    call: usize,
}

fn spirv_stats(words: &[u32]) -> SpirvStats {
    let mut s = SpirvStats {
        words: words.len(),
        ..Default::default()
    };
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xFFFF;
        match op {
            OP_FUNCTION if count == 5 => {
                s.fn_total += 1;
                if words[at + 3] == 2 {
                    s.fn_di += 1;
                }
            }
            OP_PHI => s.phi += 1,
            OP_SELECT => s.select += 1,
            OP_FUNCTION_CALL => s.call += 1,
            _ => {}
        }
        at += count;
    }
    s
}

#[cfg(windows)]
fn process_memory_mb() -> (f64, f64) {
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }
    let mut counters = ProcessMemoryCountersEx {
        cb: core::mem::size_of::<ProcessMemoryCountersEx>() as u32,
        ..Default::default()
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok != 0 {
        const MIB: f64 = 1024.0 * 1024.0;
        (
            counters.private_usage as f64 / MIB,
            counters.peak_pagefile_usage as f64 / MIB,
        )
    } else {
        (0.0, 0.0)
    }
}

#[cfg(target_os = "linux")]
fn process_memory_mb() -> (f64, f64) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0);
    };
    let parse_kb = |key: &str| -> f64 {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|v| v.parse::<f64>().ok())
            .map(|kb| kb / 1024.0)
            .unwrap_or(0.0)
    };
    (parse_kb("VmRSS:"), parse_kb("VmPeak:"))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn process_memory_mb() -> (f64, f64) {
    (0.0, 0.0)
}

fn compile_cold_pipeline(
    context: &Context,
    layout: vk::PipelineLayout,
    spirv: &gfx10_spv::spirv::SpirvModule,
) -> Result<(vk::Pipeline, f64)> {
    let device = &context.device;
    let ops = SubgroupOps {
        ballot: spirv.uses_subgroup_ballot,
        shuffle: spirv.uses_subgroup_shuffle,
        arithmetic: spirv.uses_subgroup_arithmetic,
        broadcast_dynamic_id: false,
    };
    let subgroup_plan = spirv
        .required_subgroup_size
        .map(|size| context.compute_subgroup_size_plan_ops(size, ops))
        .transpose()?;
    let cache =
        unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };
    let module = unsafe {
        device.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(&spirv.words),
            None,
        )?
    };
    let mut required_size = subgroup_plan
        .and_then(gantry_host::context::SubgroupSizePlan::required_size_width)
        .map(|size| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(size)
        });
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if let Some(required_size) = required_size.as_mut() {
        stage = stage.push_next(required_size);
    }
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

fn parse_selected_cases(args: &[String]) -> Result<Vec<BenchCase>> {
    if let Some(pos) = args.iter().position(|a| a == "--tier") {
        let raw = args
            .get(pos + 1)
            .ok_or_else(|| anyhow!("--tier requires a comma-separated list"))?;
        if raw == "all" {
            return Ok(ALL_CASES.to_vec());
        }
        let mut out = Vec::new();
        for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let found = ALL_CASES
                .iter()
                .copied()
                .find(|c| c.name == token)
                .ok_or_else(|| anyhow!("unknown tier: {token}"))?;
            out.push(found);
        }
        ensure!(!out.is_empty(), "--tier matched no cases");
        return Ok(out);
    }
    if args.iter().any(|a| a == "--xl") {
        return Ok(ALL_CASES[3..].to_vec());
    }
    Ok(ALL_CASES[..3].to_vec())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|a| a == "--validation");
    let device_idx = args
        .windows(2)
        .find(|w| w[0] == "--device")
        .and_then(|w| w[1].parse::<usize>().ok());
    let runs_override = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse::<usize>().ok())
        .map(|n| n.max(1));
    let selected = parse_selected_cases(&args)?;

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
    let q_props = unsafe {
        context
            .instance
            .get_physical_device_queue_family_properties(context.pd)
    };
    let timestamp_period = props.limits.timestamp_period;
    let timestamps_ok = timestamp_period > 0.0
        && q_props
            .get(context.family as usize)
            .is_some_and(|q| q.timestamp_valid_bits > 0);
    println!(
        "device: {dev_name} | driver={:#x} | hw_ftz32={hw_ftz_supported} | timestamps={timestamps_ok}",
        props.driver_version
    );

    let query_pool = if timestamps_ok {
        Some(unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )?
        })
    } else {
        None
    };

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
        "{:<8} {:<14} {:<15} {:>7} {:>6} {:>7} {:>7} {:>7} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:<6}",
        "size",
        "denorm",
        "policy",
        "words",
        "fn/di",
        "phi",
        "sel",
        "call",
        "med_ms",
        "min_ms",
        "max_ms",
        "gpu_us",
        "dpriv_m",
        "peak_mb",
        "check"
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
    for case in selected {
        let runs = runs_override.unwrap_or(match case.kind {
            TierKind::Straight { .. } => 3,
            TierKind::DivergentLadder { .. } => 1,
        });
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
                let (priv_before, _) = process_memory_mb();
                let mut times = Vec::with_capacity(runs);
                let mut last_pipeline = vk::Pipeline::null();
                let mut last_salt = 0u32;
                let mut last_stats = SpirvStats::default();
                let mut max_peak_mb = 0.0f64;
                for r in 0..runs {
                    salt_seq = salt_seq.wrapping_add(1);
                    let salt = run_epoch ^ salt_seq.wrapping_mul(0x9E37_79B9);
                    let program = build_shader(case, salt)?;
                    let io = make_io(&program);
                    let spirv =
                        emit_compute_with_options(&program, &io, 8, [32, 1, 1], 0, opts.clone())?;
                    last_stats = spirv_stats(&spirv.words);
                    last_salt = salt;
                    let (pipe, ms) = compile_cold_pipeline(&context, pipe_layout, &spirv)?;
                    let (_, peak_now) = process_memory_mb();
                    if peak_now > max_peak_mb {
                        max_peak_mb = peak_now;
                    }
                    times.push(ms);
                    if r + 1 == runs {
                        last_pipeline = pipe;
                    } else {
                        unsafe { device.destroy_pipeline(pipe, None) };
                    }
                }
                let (priv_after, _) = process_memory_mb();
                let delta_priv_mb = priv_after - priv_before;
                times.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times[times.len() / 2];
                let min_ms = times[0];
                let max_ms = times[times.len() - 1];

                // Dispatch warmup + timed GPU runs + final readback/OOB check.
                let mut gpu_samples = Vec::new();
                let total_dispatches = if query_pool.is_some() {
                    GPU_WARMUP + GPU_TIMED_RUNS
                } else {
                    1
                };
                for d in 0..total_dispatches {
                    let is_last = d + 1 == total_dispatches;
                    let frame = frames.begin(device)?;
                    let cmd = frame.cmd;
                    unsafe {
                        if d == 0 || is_last {
                            device.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                                    vk::PipelineStageFlags2::COMPUTE_SHADER
                                        | vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::SHADER_READ
                                        | vk::AccessFlags2::SHADER_WRITE
                                        | vk::AccessFlags2::TRANSFER_READ
                                        | vk::AccessFlags2::TRANSFER_WRITE,
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                )]),
                            );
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
                        } else {
                            device.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                                    vk::AccessFlags2::SHADER_WRITE,
                                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                                )]),
                            );
                        }
                        if let Some(pool) = query_pool {
                            device.cmd_reset_query_pool(cmd, pool, 0, 2);
                            device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::TOP_OF_PIPE,
                                pool,
                                0,
                            );
                        }
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            last_pipeline,
                        );
                        device.cmd_push_constants(
                            cmd,
                            pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &push_bytes,
                        );
                        device.cmd_dispatch(cmd, 1, 1, 1);
                        if let Some(pool) = query_pool {
                            device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                pool,
                                1,
                            );
                        }
                        if is_last {
                            device.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                                    vk::PipelineStageFlags2::COMPUTE_SHADER
                                        | vk::PipelineStageFlags2::TRANSFER
                                        | vk::PipelineStageFlags2::HOST,
                                    vk::AccessFlags2::SHADER_WRITE
                                        | vk::AccessFlags2::TRANSFER_WRITE
                                        | vk::AccessFlags2::HOST_READ,
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_READ
                                        | vk::AccessFlags2::TRANSFER_WRITE,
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
                    }
                    let value = frames.submit(device, context.queue, &[], &[])?;
                    frames.timeline().wait(device, value)?;
                    if d >= GPU_WARMUP {
                        if let Some(pool) = query_pool {
                            let mut ticks = [0u64; 2];
                            unsafe {
                                device.get_query_pool_results(
                                    pool,
                                    0,
                                    &mut ticks,
                                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                                )?;
                            }
                            let delta = ticks[1].saturating_sub(ticks[0]);
                            gpu_samples.push(delta as f64 * timestamp_period as f64 / 1000.0);
                        }
                    }
                }
                unsafe { device.destroy_pipeline(last_pipeline, None) };

                let gpu_us = if gpu_samples.is_empty() {
                    0.0
                } else {
                    gpu_samples.sort_by(|a, b| a.total_cmp(b));
                    gpu_samples[gpu_samples.len() / 2]
                };

                let raw = unsafe { readback.allocation.read(TOTAL_BYTES as usize) }
                    .ok_or_else(|| anyhow!("readback not mapped"))?;
                let got: Vec<u32> = raw
                    .chunks_exact(4)
                    .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let (expected, checked) = cpu_expected(case, &inputs, last_salt);
                for idx in 0..got.len() {
                    if !checked[idx] {
                        continue;
                    }
                    let lane = idx / STRIDE_DWORDS;
                    let slot = idx % STRIDE_DWORDS;
                    ensure!(
                        got[idx] == expected[idx],
                        "{} {denorm_name} {policy_name} lane={lane} slot={slot}: got {:#010x}, expected {:#010x}",
                        case.name,
                        got[idx],
                        expected[idx]
                    );
                }
                println!(
                    "{:<8} {:<14} {:<15} {:>7} {:>2}/{:<3} {:>7} {:>7} {:>7} {:>9.3} {:>9.3} {:>9.3} {:>8.2} {:>+8.2} {:>8.1} {:<6}",
                    case.name,
                    denorm_name,
                    policy_name,
                    last_stats.words,
                    last_stats.fn_total,
                    last_stats.fn_di,
                    last_stats.phi,
                    last_stats.select,
                    last_stats.call,
                    med_ms,
                    min_ms,
                    max_ms,
                    gpu_us,
                    delta_priv_mb,
                    max_peak_mb,
                    "ok"
                );
            }
        }
    }

    if let Some(pool) = query_pool {
        unsafe { device.destroy_query_pool(pool, None) };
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
