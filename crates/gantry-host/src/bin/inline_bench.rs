//! Clean-room synthetic factorial benchmark for `HelperInlinePolicy` (`#222`)
//! crossed with `F32DenormMode` (`Software` vs `HardwareFtz32`) across small,
//! medium, large, and opt-in divergent XL (~250K words), XXL-500K (~500K
//! words), XXL-1M (~1M words), and corpus-representative (`corpus_rep`,
//! 600K-950K words) compute shaders.
//!
//! For each `(size, denorm_mode, inline_policy)` cell it:
//! 1. Emits SPIR-V and records word count plus `OpFunction`, `DontInline`,
//!    `OpPhi`, `OpSelect`, `OpBitcast`, `OpCopyObject`, and `OpFunctionCall`
//!    counts and per-100K-word densities.
//! 2. Times `--runs N` (default 3) cold `vkCreateComputePipelines` calls with a
//!    freshly created empty `VkPipelineCache` and a distinct live per-run
//!    literal salt written to each lane's trailing dword (`offset: 124`) so
//!    driver-internal disk/process shader caches cannot serve a warm hit.
//! 3. Records process private/peak commit memory (`K32GetProcessMemoryInfo` on
//!    Windows, `/proc/self/status` on Linux, `0` elsewhere). Passing `--isolate`
//!    spawns a fresh child process per `(tier, denorm, policy, trial)` so peak
//!    commit (`PeakPagefileUsage` / `VmPeak`) and working-set HWM are never
//!    contaminated by earlier cells.
//! 4. Dispatches on the device with a truncated output V# (`lanes 30..32` out
//!    of bounds), measures median GPU execution time via `TIMESTAMP` queries
//!    when supported, and checks every in-bounds output dword (plus salt)
//!    bit-for-bit against an independent CPU reference while verifying OOB
//!    lanes stay untouched (`0xDEAD_BEEF`).
//!
//! `cargo run --release --bin inline_bench -- [--device N] [--validation] [--runs N] [--isolate] [--only-denorm MODE] [--only-policy POL] [--dump-isa PATH] [--xl | --tier list]`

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
const OP_BITCAST: u32 = 124;
const OP_COPY_OBJECT: u32 = 83;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_CALL: u32 = 57;

const CORPUS_LIVE_REGS: usize = 24; // v3..=v26
const CORPUS_HALF_REG: u32 = 27;
const CORPUS_ONE_REG: u32 = 28;
const CORPUS_ADDR_REG: u32 = 29;
const CORPUS_SALT_REG: u32 = 30;
const CORPUS_STORE_SLOTS: usize = 7; // dwords 24..31 (31 is salt)

#[derive(Clone, Copy)]
enum TierKind {
    Straight { mem_ops: usize, alu_pairs: usize },
    DivergentLadder { stages: usize },
    CorpusRep { stages: usize, helper_every: usize },
}

#[derive(Clone, Copy)]
struct BenchCase {
    name: &'static str,
    kind: TierKind,
}

const ALL_CASES: [BenchCase; 7] = [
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
    // Opt-in corpus-representative tier tuned to match large real-world compute shaders
    // (600K-950K SPIR-V words under pre-SSA baseline 5d6d8f1 Software / DontInlineAll:
    // ~2,123 OpPhi, ~2,587 OpSelect, ~2,110 OpBitcast, ~1,079 OpFunctionCall per 100K words).
    BenchCase {
        name: "corpus_rep",
        kind: TierKind::CorpusRep {
            stages: 620,
            helper_every: 1,
        },
    },
];

const fn v_mov_lit(vdst: u32) -> u32 {
    0x7E00_02FF | (vdst << 17)
}

const fn v_add_f32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x03 << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn v_mul_f32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x08 << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn v_xor_b32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x1D << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn v_add_nc_u32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (0x25 << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn s_mov_b32_imm(sdst: u32, imm: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | (0x80 + (imm & 0x3F))
}

const fn s_add_u32_imm(sdst: u32, ssrc0: u32, imm: u32) -> u32 {
    0x8000_0000 | (sdst << 16) | ((0x80 + (imm & 0x3F)) << 8) | ssrc0
}

const fn s_xor_b32_imm(sdst: u32, ssrc0: u32, imm: u32) -> u32 {
    0x8900_0000 | (sdst << 16) | ((0x80 + (imm & 0x3F)) << 8) | ssrc0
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

fn corpus_init_bits(r: usize) -> u32 {
    (1.0f32 + r as f32 * 0.03125f32).to_bits()
}

fn corpus_bit_imm(r: usize) -> u32 {
    ((r & 3) + 1) as u32
}

fn build_shader_words(case: BenchCase, salt: u32) -> Vec<u32> {
    build_shader_cw(case, salt)
}

fn build_shader(case: BenchCase, salt: u32) -> Result<gfx10_spv::ir::Program> {
    let cw = build_shader_cw(case, salt);
    let code: Vec<u8> = cw.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    Ok(program)
}

fn build_shader_cw(case: BenchCase, salt: u32) -> Vec<u32> {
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
        TierKind::CorpusRep {
            stages,
            helper_every,
        } => {
            // v29 = tid * 128; v27 = 0.5; v28 = 1.0; s16 = scalar scratch;
            // v3..=v26 = 24 live accumulators.
            cw.push(0x3400_0087 | (CORPUS_ADDR_REG << 17)); // v_lshlrev_b32 v29, 7, v0
            cw.extend([v_mov_lit(CORPUS_HALF_REG), 0.5f32.to_bits()]);
            cw.extend([v_mov_lit(CORPUS_ONE_REG), 1.0f32.to_bits()]);
            cw.push(s_mov_b32_imm(16, 1));
            for r in 0..CORPUS_LIVE_REGS {
                cw.extend([v_mov_lit(3 + r as u32), corpus_init_bits(r)]);
            }

            for s in 0..stages {
                let thresh = outer_thresh(s);
                let do_helper = helper_every > 0 && s % helper_every == 0;
                let load_off = ((s % 24) * 4) as u16;
                let store_slot = 24 + (s % CORPUS_STORE_SLOTS);
                let store_reg = 3 + ((s % CORPUS_LIVE_REGS) as u32);

                // Divergent guard: if (tid < thresh) { ... }
                cw.push(v_cmp_gt_u32_vcc_imm(thresh, 0));
                cw.push(S_AND_SAVEEXEC_B64_S12_VCC);
                let outer_br = cw.len();
                cw.push(0); // patched s_cbranch_execz -> after_stage

                if do_helper {
                    cw.extend(buffer_load_dword(1, CORPUS_ADDR_REG, 0, load_off));
                }

                for k in 0..52u32 {
                    if k % 2 == 0 {
                        cw.push(s_add_u32_imm(16, 16, (k & 7) + 1));
                    } else {
                        cw.push(s_xor_b32_imm(16, 16, (k & 7) + 1));
                    }
                }

                for r in 0..CORPUS_LIVE_REGS {
                    let reg = 3 + r as u32;
                    if do_helper && (r == 0 || (r == 1 && s % 2 == 0)) {
                        // Sparse denormal-flushing legacy mul + mad (~1.5 pairs/stage) to match
                        // the real corpus OpFunctionCall density (~1,079 / 100K words).
                        cw.push(v_mul_legacy_f32(reg, 256 + reg, 1));
                        cw.extend(v_mad_f32(
                            reg,
                            256 + reg,
                            256 + CORPUS_HALF_REG,
                            256 + CORPUS_ONE_REG,
                        ));
                    } else if r < 5 {
                        // Self-bounding f32 pair keeps every lane in [1.0, 3.25] regardless of
                        // which subset of stages the divergent guard executes.
                        cw.push(v_mul_f32(reg, 256 + CORPUS_HALF_REG, reg));
                        cw.push(v_add_f32(reg, 256 + CORPUS_ONE_REG, reg));
                    } else if r < 18 {
                        cw.push(v_xor_b32(reg, 128 + corpus_bit_imm(r), reg));
                    } else {
                        cw.push(v_add_nc_u32(reg, 128 + corpus_bit_imm(r), reg));
                    }
                }

                if do_helper {
                    cw.extend(buffer_store_dword(
                        store_reg,
                        CORPUS_ADDR_REG,
                        4,
                        (store_slot * 4) as u16,
                    ));
                }

                let after_stage = cw.len();
                patch_branch_execz(&mut cw, outer_br, after_stage);
                cw.push(S_MOV_B64_EXEC_S12);
            }

            // Dump all 24 live accumulators to dwords 0..24 so none are dead-code eliminated.
            for r in 0..CORPUS_LIVE_REGS {
                cw.extend(buffer_store_dword(
                    3 + r as u32,
                    CORPUS_ADDR_REG,
                    4,
                    (r * 4) as u16,
                ));
            }
            // Live per-run salt store into trailing dword (offset 124).
            cw.extend([v_mov_lit(CORPUS_SALT_REG), salt]);
            cw.extend(buffer_store_dword(
                CORPUS_SALT_REG,
                CORPUS_ADDR_REG,
                4,
                (SALT_DWORD_INDEX * 4) as u16,
            ));
        }
    }
    cw.push(0xBF81_0000); // s_endpgm
    cw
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
        TierKind::CorpusRep {
            stages,
            helper_every,
        } => {
            let one = 1.0f32.to_bits();
            for lane in 0..LANES {
                let mut acc = [0u32; CORPUS_LIVE_REGS];
                for (r, slot) in acc.iter_mut().enumerate() {
                    *slot = corpus_init_bits(r);
                }
                let base = lane * STRIDE_DWORDS;
                for s in 0..stages {
                    let thresh = outer_thresh(s);
                    let outer_on = (lane as u32) < thresh;
                    if outer_on {
                        let do_helper = helper_every > 0 && s % helper_every == 0;
                        let loaded = if do_helper {
                            inputs[base + (s % 24)]
                        } else {
                            0
                        };
                        for (r, val) in acc.iter_mut().enumerate() {
                            if do_helper && (r == 0 || (r == 1 && s % 2 == 0)) {
                                *val = ref_legacy_mul(*val, loaded);
                                *val = ref_mad_f32(*val, half, one);
                            } else if r < 5 {
                                *val = (0.5f32 * f32::from_bits(*val)).to_bits();
                                *val = (1.0f32 + f32::from_bits(*val)).to_bits();
                            } else if r < 18 {
                                *val ^= corpus_bit_imm(r);
                            } else {
                                *val = val.wrapping_add(corpus_bit_imm(r));
                            }
                        }
                        if do_helper && lane < OOB_LANES_VALID {
                            let slot = 24 + (s % CORPUS_STORE_SLOTS);
                            out[base + slot] = acc[s % CORPUS_LIVE_REGS];
                            checked[base + slot] = true;
                        }
                    }
                }
                if lane < OOB_LANES_VALID {
                    for (r, &val) in acc.iter().enumerate() {
                        out[base + r] = val;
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

#[derive(Clone, Copy, Default)]
struct SpirvStats {
    words: usize,
    fn_total: usize,
    fn_di: usize,
    phi: usize,
    select: usize,
    bitcast: usize,
    copy_object: usize,
    call: usize,
}

impl SpirvStats {
    fn per_100k(self, count: usize) -> f64 {
        if self.words == 0 {
            0.0
        } else {
            count as f64 * 100_000.0 / self.words as f64
        }
    }
}

fn spirv_stats(words: &[u32]) -> SpirvStats {
    let mut s = SpirvStats {
        words: words.len(),
        ..Default::default()
    };
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 {
            break;
        }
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
            OP_BITCAST => s.bitcast += 1,
            OP_COPY_OBJECT => s.copy_object += 1,
            OP_FUNCTION_CALL => s.call += 1,
            _ => {}
        }
        at += count;
    }
    s
}

#[cfg(windows)]
fn process_memory_mb() -> (f64, f64, f64) {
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
            counters.peak_working_set_size as f64 / MIB,
        )
    } else {
        (0.0, 0.0, 0.0)
    }
}

#[cfg(target_os = "linux")]
fn process_memory_mb() -> (f64, f64, f64) {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return (0.0, 0.0, 0.0);
    };
    let parse_kb = |key: &str| -> f64 {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|v| v.parse::<f64>().ok())
            .map(|kb| kb / 1024.0)
            .unwrap_or(0.0)
    };
    (parse_kb("VmRSS:"), parse_kb("VmPeak:"), parse_kb("VmHWM:"))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn process_memory_mb() -> (f64, f64, f64) {
    (0.0, 0.0, 0.0)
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
        vote: spirv.uses_subgroup_vote,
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

fn parse_case(name: &str) -> Result<BenchCase> {
    ALL_CASES
        .iter()
        .copied()
        .find(|c| c.name == name)
        .ok_or_else(|| anyhow!("unknown tier: {name}"))
}

fn parse_denorm(name: &str) -> Result<(&'static str, F32DenormMode)> {
    match name {
        "Software" => Ok(("Software", F32DenormMode::Software)),
        "HardwareFtz32" => Ok(("HardwareFtz32", F32DenormMode::HardwareFtz32)),
        _ => Err(anyhow!("unknown denorm mode: {name}")),
    }
}

fn parse_policy(name: &str) -> Result<(&'static str, HelperInlinePolicy)> {
    match name {
        "DontInlineAll" => Ok(("DontInlineAll", HelperInlinePolicy::DontInlineAll)),
        "InlineEligible" => Ok(("InlineEligible", HelperInlinePolicy::InlineEligible)),
        "InlineAll" => Ok(("InlineAll", HelperInlinePolicy::InlineAll)),
        _ => Err(anyhow!("unknown inline policy: {name}")),
    }
}

fn parse_single_cell_spec(
    spec: &str,
) -> Result<(
    BenchCase,
    (&'static str, F32DenormMode),
    (&'static str, HelperInlinePolicy),
    usize,
)> {
    let mut parts = spec.split(':');
    let tier = parts
        .next()
        .ok_or_else(|| anyhow!("--single-cell requires tier:denorm:policy:trial"))?;
    let denorm = parts
        .next()
        .ok_or_else(|| anyhow!("--single-cell requires tier:denorm:policy:trial"))?;
    let policy = parts
        .next()
        .ok_or_else(|| anyhow!("--single-cell requires tier:denorm:policy:trial"))?;
    let trial = parts
        .next()
        .ok_or_else(|| anyhow!("--single-cell requires tier:denorm:policy:trial"))?
        .parse::<usize>()
        .map_err(|e| anyhow!("invalid trial index in --single-cell: {e}"))?;
    ensure!(
        parts.next().is_none(),
        "--single-cell has too many ':' fields: {spec}"
    );
    Ok((
        parse_case(tier)?,
        parse_denorm(denorm)?,
        parse_policy(policy)?,
        trial,
    ))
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
            out.push(parse_case(token)?);
        }
        ensure!(!out.is_empty(), "--tier matched no cases");
        return Ok(out);
    }
    if args.iter().any(|a| a == "--xl") {
        return Ok(ALL_CASES[3..6].to_vec());
    }
    Ok(ALL_CASES[..3].to_vec())
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

struct CellResult {
    skipped: bool,
    device_banner: String,
    stats: SpirvStats,
    compile_ms: f64,
    gpu_us: f64,
    peak_mb: f64,
    hwm_mb: f64,
    ok: bool,
}

fn parse_single_cell_line(stdout: &str) -> Result<CellResult> {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("SINGLE_CELL "))
        .ok_or_else(|| anyhow!("child process emitted no SINGLE_CELL line"))?;
    let mut device = String::new();
    let mut driver = String::new();
    let mut hw_ftz32 = String::new();
    let mut timestamps = String::new();
    let mut skipped = false;
    let mut stats = SpirvStats::default();
    let mut compile_ms = 0.0;
    let mut gpu_us = 0.0;
    let mut peak_mb = 0.0;
    let mut hwm_mb = 0.0;
    let mut ok = false;
    for tok in line.split_whitespace().skip(1) {
        let Some((k, v)) = tok.split_once('=') else {
            continue;
        };
        match k {
            "status" => skipped = v == "skipped",
            "device" => device = v.replace('_', " "),
            "driver" => driver = v.to_owned(),
            "hw_ftz32" => hw_ftz32 = v.to_owned(),
            "timestamps" => timestamps = v.to_owned(),
            "words" => stats.words = v.parse()?,
            "fn_total" => stats.fn_total = v.parse()?,
            "fn_di" => stats.fn_di = v.parse()?,
            "phi" => stats.phi = v.parse()?,
            "sel" => stats.select = v.parse()?,
            "bc" => stats.bitcast = v.parse()?,
            "copy" => stats.copy_object = v.parse()?,
            "call" => stats.call = v.parse()?,
            "compile_ms" => compile_ms = v.parse()?,
            "gpu_us" => gpu_us = v.parse()?,
            "peak_mb" => peak_mb = v.parse()?,
            "hwm_mb" => hwm_mb = v.parse()?,
            "check" => ok = v == "ok",
            _ => {}
        }
    }
    let device_banner = format!(
        "device: {device} | driver={driver} | hw_ftz32={hw_ftz32} | timestamps={timestamps}"
    );
    Ok(CellResult {
        skipped,
        device_banner,
        stats,
        compile_ms,
        gpu_us,
        peak_mb,
        hwm_mb,
        ok,
    })
}

fn print_table_header(isolated: bool) {
    if isolated {
        println!(
            "{:<10} {:<14} {:<15} {:>7} {:>6} {:>8} {:>8} {:>8} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:<6}",
            "size",
            "denorm",
            "policy",
            "words",
            "fn/di",
            "phi/100k",
            "sel/100k",
            "bc/100k",
            "call/100k",
            "med_ms",
            "min_ms",
            "max_ms",
            "gpu_us",
            "pk_med",
            "pk_max",
            "hwm_med",
            "check"
        );
    } else {
        println!(
            "{:<10} {:<14} {:<15} {:>7} {:>6} {:>8} {:>8} {:>8} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:<6}",
            "size",
            "denorm",
            "policy",
            "words",
            "fn/di",
            "phi/100k",
            "sel/100k",
            "bc/100k",
            "call/100k",
            "med_ms",
            "min_ms",
            "max_ms",
            "gpu_us",
            "dpriv_m",
            "peak_mb",
            "check"
        );
    }
}

struct DeviceHarness {
    dev_name: String,
    driver_version: u32,
    hw_ftz_supported: bool,
    timestamps_ok: bool,
    timestamp_period: f32,
    query_pool: Option<vk::QueryPool>,
    allocator: Allocator,
    frames: Frames,
    inputs: Vec<u32>,
    in_upload: gantry_host::resources::Buffer,
    out_upload: gantry_host::resources::Buffer,
    in_buf: gantry_host::resources::Buffer,
    out_buf: gantry_host::resources::Buffer,
    readback: gantry_host::resources::Buffer,
    pipe_layout: vk::PipelineLayout,
    push_bytes: Vec<u8>,
    /// Declared last so `allocator` drops (and frees cached empty blocks)
    /// before `Context`'s drop destroys the device.
    context: Context,
}

impl DeviceHarness {
    fn new(validation: bool, device_idx: Option<usize>) -> Result<Self> {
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
        let frames = Frames::new(device, context.family, 2)?;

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

        Ok(Self {
            context,
            dev_name,
            driver_version: props.driver_version,
            hw_ftz_supported,
            timestamps_ok,
            timestamp_period,
            query_pool,
            allocator,
            frames,
            inputs,
            in_upload,
            out_upload,
            in_buf,
            out_buf,
            readback,
            pipe_layout,
            push_bytes,
        })
    }

    fn dispatch_and_check(
        &mut self,
        case: BenchCase,
        denorm_name: &str,
        policy_name: &str,
        pipeline: vk::Pipeline,
        salt: u32,
    ) -> Result<f64> {
        let device = &self.context.device;
        let mut gpu_samples = Vec::new();
        let total_dispatches = if self.query_pool.is_some() {
            GPU_WARMUP + GPU_TIMED_RUNS
        } else {
            1
        };
        for d in 0..total_dispatches {
            let is_last = d + 1 == total_dispatches;
            let frame = self.frames.begin(device)?;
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
                        self.in_upload.buffer,
                        self.in_buf.buffer,
                        &[vk::BufferCopy::default().size(TOTAL_BYTES)],
                    );
                    device.cmd_copy_buffer(
                        cmd,
                        self.out_upload.buffer,
                        self.out_buf.buffer,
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
                if let Some(pool) = self.query_pool {
                    device.cmd_reset_query_pool(cmd, pool, 0, 2);
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                }
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_push_constants(
                    cmd,
                    self.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &self.push_bytes,
                );
                device.cmd_dispatch(cmd, 1, 1, 1);
                if let Some(pool) = self.query_pool {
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
                            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                        )]),
                    );
                    device.cmd_copy_buffer(
                        cmd,
                        self.out_buf.buffer,
                        self.readback.buffer,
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
            let value = self.frames.submit(device, self.context.queue, &[], &[])?;
            self.frames.timeline().wait(device, value)?;
            if d >= GPU_WARMUP {
                if let Some(pool) = self.query_pool {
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
                    gpu_samples.push(delta as f64 * self.timestamp_period as f64 / 1000.0);
                }
            }
        }

        let raw = unsafe { self.readback.allocation.read(TOTAL_BYTES as usize) }
            .ok_or_else(|| anyhow!("readback not mapped"))?;
        let got: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (expected, checked) = cpu_expected(case, &self.inputs, salt);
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
        Ok(median_f64(&mut gpu_samples))
    }

    fn finish(self) -> Result<()> {
        let device = &self.context.device;
        if let Some(pool) = self.query_pool {
            unsafe { device.destroy_query_pool(pool, None) };
        }
        unsafe { device.destroy_pipeline_layout(self.pipe_layout, None) };
        self.allocator.destroy_buffer(self.readback);
        self.allocator.destroy_buffer(self.out_buf);
        self.allocator.destroy_buffer(self.in_buf);
        self.allocator.destroy_buffer(self.out_upload);
        self.allocator.destroy_buffer(self.in_upload);
        self.frames.destroy(device);
        let errs = validation_errors();
        ensure!(errs == 0, "expected 0 validation errors, got {errs}");
        self.context.finish()
    }
}

fn run_single_cell(
    spec: &str,
    salt: u32,
    validation: bool,
    device_idx: Option<usize>,
) -> Result<()> {
    let (case, (denorm_name, denorm_mode), (policy_name, policy), trial) =
        parse_single_cell_spec(spec)?;
    let mut harness = DeviceHarness::new(validation, device_idx)?;
    let safe_dev = harness.dev_name.replace(' ', "_");
    if denorm_mode == F32DenormMode::HardwareFtz32 && !harness.hw_ftz_supported {
        println!(
            "SINGLE_CELL status=skipped tier={} denorm={denorm_name} policy={policy_name} trial={trial} device={safe_dev} driver={:#x} hw_ftz32=false timestamps={}",
            case.name, harness.driver_version, harness.timestamps_ok
        );
        return harness.finish();
    }

    let opts = EmitOptions::default()
        .with_f32_denorm_mode(denorm_mode)
        .with_helper_inline_policy(policy);
    let program = build_shader(case, salt)?;
    let io = make_io(&program);
    let spirv = emit_compute_with_options(&program, &io, 8, [32, 1, 1], 0, opts)?;
    let stats = spirv_stats(&spirv.words);
    let (pipe, compile_ms) = compile_cold_pipeline(&harness.context, harness.pipe_layout, &spirv)?;
    let gpu_us = harness.dispatch_and_check(case, denorm_name, policy_name, pipe, salt)?;
    unsafe { harness.context.device.destroy_pipeline(pipe, None) };
    let (priv_mb, peak_mb, hwm_mb) = process_memory_mb();
    let driver_version = harness.driver_version;
    let hw_ftz = harness.hw_ftz_supported;
    let timestamps_ok = harness.timestamps_ok;
    harness.finish()?;

    println!(
        "SINGLE_CELL status=ok tier={} denorm={denorm_name} policy={policy_name} trial={trial} device={safe_dev} driver={driver_version:#x} hw_ftz32={hw_ftz} timestamps={timestamps_ok} words={} fn_total={} fn_di={} phi={} sel={} bc={} copy={} call={} compile_ms={compile_ms:.4} gpu_us={gpu_us:.3} priv_mb={priv_mb:.2} peak_mb={peak_mb:.2} hwm_mb={hwm_mb:.2} check=ok val_errs=0",
        case.name,
        stats.words,
        stats.fn_total,
        stats.fn_di,
        stats.phi,
        stats.select,
        stats.bitcast,
        stats.copy_object,
        stats.call,
    );
    Ok(())
}

fn run_isolated_parent(
    selected: &[BenchCase],
    denorm_modes: &[(&'static str, F32DenormMode)],
    policies: &[(&'static str, HelperInlinePolicy)],
    runs_override: Option<usize>,
    validation: bool,
    device_idx: Option<usize>,
) -> Result<()> {
    let exe = std::env::current_exe()?;
    let run_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u32)
        .unwrap_or(0xA5A5_5A5A);
    let mut salt_seq = 0u32;
    let mut printed_header = false;
    let mut total_trials = 0usize;
    let mut passed_trials = 0usize;

    let runs = runs_override.unwrap_or(3);
    struct CellAccum {
        case: BenchCase,
        denorm_name: &'static str,
        policy_name: &'static str,
        compile_times: Vec<f64>,
        gpu_times: Vec<f64>,
        peaks: Vec<f64>,
        hwms: Vec<f64>,
        last_stats: SpirvStats,
        skipped: bool,
        all_ok: bool,
    }
    let mut cells: Vec<CellAccum> = Vec::new();
    for &case in selected {
        for &(denorm_name, _denorm_mode) in denorm_modes {
            for &(policy_name, _policy) in policies {
                cells.push(CellAccum {
                    case,
                    denorm_name,
                    policy_name,
                    compile_times: Vec::with_capacity(runs),
                    gpu_times: Vec::with_capacity(runs),
                    peaks: Vec::with_capacity(runs),
                    hwms: Vec::with_capacity(runs),
                    last_stats: SpirvStats::default(),
                    skipped: false,
                    all_ok: true,
                });
            }
        }
    }

    // Interleaved outer-loop order eliminates thermal/clock drift across configs.
    for trial in 0..runs {
        for cell in &mut cells {
            if cell.skipped {
                continue;
            }
            salt_seq = salt_seq.wrapping_add(1);
            let salt = run_epoch ^ salt_seq.wrapping_mul(0x9E37_79B9);
            let spec = format!(
                "{}:{}:{}:{trial}",
                cell.case.name, cell.denorm_name, cell.policy_name
            );
            let mut cmd = std::process::Command::new(&exe);
            cmd.arg("--single-cell")
                .arg(&spec)
                .arg("--salt")
                .arg(salt.to_string());
            if let Some(idx) = device_idx {
                cmd.arg("--device").arg(idx.to_string());
            }
            if validation {
                cmd.arg("--validation");
            }
            let output = cmd.output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            ensure!(
                output.status.success(),
                "isolated child {spec} failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
                output.status
            );
            let res = parse_single_cell_line(&stdout)?;
            if !printed_header {
                println!("{}", res.device_banner);
                print_table_header(true);
                printed_header = true;
            }
            if res.skipped {
                cell.skipped = true;
                continue;
            }
            total_trials += 1;
            if res.ok {
                passed_trials += 1;
            } else {
                cell.all_ok = false;
            }
            cell.last_stats = res.stats;
            cell.compile_times.push(res.compile_ms);
            cell.gpu_times.push(res.gpu_us);
            cell.peaks.push(res.peak_mb);
            cell.hwms.push(res.hwm_mb);
        }
    }

    for cell in &mut cells {
        if cell.skipped {
            println!(
                "SKIPPED: {} {} (shaderDenormFlushToZeroFloat32 unsupported)",
                cell.case.name, cell.denorm_name
            );
            continue;
        }
        let med_ms = median_f64(&mut cell.compile_times);
        let min_ms = cell.compile_times[0];
        let max_ms = cell.compile_times[cell.compile_times.len() - 1];
        let gpu_us = median_f64(&mut cell.gpu_times);
        let pk_med = median_f64(&mut cell.peaks);
        let pk_max = cell.peaks[cell.peaks.len() - 1];
        let hwm_med = median_f64(&mut cell.hwms);
        println!(
            "{:<10} {:<14} {:<15} {:>7} {:>2}/{:<3} {:>8.1} {:>8.1} {:>8.1} {:>9.1} {:>9.3} {:>9.3} {:>9.3} {:>8.2} {:>8.1} {:>8.1} {:>8.1} {:<6}",
            cell.case.name,
            cell.denorm_name,
            cell.policy_name,
            cell.last_stats.words,
            cell.last_stats.fn_total,
            cell.last_stats.fn_di,
            cell.last_stats.per_100k(cell.last_stats.phi),
            cell.last_stats.per_100k(cell.last_stats.select),
            cell.last_stats.per_100k(cell.last_stats.bitcast),
            cell.last_stats.per_100k(cell.last_stats.call),
            med_ms,
            min_ms,
            max_ms,
            gpu_us,
            pk_med,
            pk_max,
            hwm_med,
            if cell.all_ok { "ok" } else { "FAIL" }
        );
        ensure!(
            cell.all_ok,
            "isolated cell failed: {} {} {}",
            cell.case.name,
            cell.denorm_name,
            cell.policy_name
        );
    }
    println!(
        "inline_bench: {passed_trials}/{total_trials} isolated trials ok | 0 validation errors"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|a| a == "--validation");
    let isolate = args.iter().any(|a| a == "--isolate");
    let device_idx = args
        .windows(2)
        .find(|w| w[0] == "--device")
        .and_then(|w| w[1].parse::<usize>().ok());
    let runs_override = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse::<usize>().ok())
        .map(|n| n.max(1));
    let only_denorm = args
        .windows(2)
        .find(|w| w[0] == "--only-denorm")
        .map(|w| parse_denorm(&w[1]))
        .transpose()?;
    let only_policy = args
        .windows(2)
        .find(|w| w[0] == "--only-policy")
        .map(|w| parse_policy(&w[1]))
        .transpose()?;

    if let Some(pos) = args.iter().position(|a| a == "--dump-isa") {
        let path = args
            .get(pos + 1)
            .ok_or_else(|| anyhow!("--dump-isa requires an output path"))?;
        let salt = args
            .windows(2)
            .find(|w| w[0] == "--salt")
            .and_then(|w| w[1].parse::<u32>().ok())
            .unwrap_or(0xCAFE_BABE);
        let selected = parse_selected_cases(&args)?;
        ensure!(
            selected.len() == 1,
            "--dump-isa requires exactly one --tier"
        );
        let words = build_shader_words(selected[0], salt);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(path, &bytes)?;
        println!(
            "dumped {} ({} dwords, {} bytes, salt={salt:#010x}) -> {path}",
            selected[0].name,
            words.len(),
            bytes.len()
        );
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--single-cell") {
        let spec = args
            .get(pos + 1)
            .ok_or_else(|| anyhow!("--single-cell requires tier:denorm:policy:trial"))?;
        let salt = args
            .windows(2)
            .find(|w| w[0] == "--salt")
            .and_then(|w| w[1].parse::<u32>().ok())
            .unwrap_or(0xA5A5_5A5A);
        return run_single_cell(spec, salt, validation, device_idx);
    }

    let selected = parse_selected_cases(&args)?;
    let all_policies = [
        ("DontInlineAll", HelperInlinePolicy::DontInlineAll),
        ("InlineEligible", HelperInlinePolicy::InlineEligible),
        ("InlineAll", HelperInlinePolicy::InlineAll),
    ];
    let all_denorm_modes = [
        ("Software", F32DenormMode::Software),
        ("HardwareFtz32", F32DenormMode::HardwareFtz32),
    ];
    let policies: Vec<_> = match only_policy {
        Some(p) => vec![p],
        None => all_policies.to_vec(),
    };
    let denorm_modes: Vec<_> = match only_denorm {
        Some(d) => vec![d],
        None => all_denorm_modes.to_vec(),
    };

    if isolate {
        return run_isolated_parent(
            &selected,
            &denorm_modes,
            &policies,
            runs_override,
            validation,
            device_idx,
        );
    }

    let mut harness = DeviceHarness::new(validation, device_idx)?;
    println!(
        "device: {} | driver={:#x} | hw_ftz32={} | timestamps={}",
        harness.dev_name, harness.driver_version, harness.hw_ftz_supported, harness.timestamps_ok
    );
    print_table_header(false);

    let run_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u32)
        .unwrap_or(0xA5A5_5A5A);
    let mut salt_seq = 0u32;
    for case in selected {
        let runs = runs_override.unwrap_or(match case.kind {
            TierKind::Straight { .. } => 3,
            TierKind::DivergentLadder { .. } | TierKind::CorpusRep { .. } => 1,
        });
        for &(denorm_name, denorm_mode) in &denorm_modes {
            if denorm_mode == F32DenormMode::HardwareFtz32 && !harness.hw_ftz_supported {
                println!(
                    "SKIPPED: {} HardwareFtz32 (shaderDenormFlushToZeroFloat32 unsupported)",
                    case.name
                );
                continue;
            }
            for &(policy_name, policy) in &policies {
                let opts = EmitOptions::default()
                    .with_f32_denorm_mode(denorm_mode)
                    .with_helper_inline_policy(policy);
                let (priv_before, _, _) = process_memory_mb();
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
                    let (pipe, ms) =
                        compile_cold_pipeline(&harness.context, harness.pipe_layout, &spirv)?;
                    let (_, peak_now, _) = process_memory_mb();
                    if peak_now > max_peak_mb {
                        max_peak_mb = peak_now;
                    }
                    times.push(ms);
                    if r + 1 == runs {
                        last_pipeline = pipe;
                    } else {
                        unsafe { harness.context.device.destroy_pipeline(pipe, None) };
                    }
                }
                let (priv_after, _, _) = process_memory_mb();
                let delta_priv_mb = priv_after - priv_before;
                let med_ms = median_f64(&mut times);
                let min_ms = times[0];
                let max_ms = times[times.len() - 1];

                let gpu_us = harness.dispatch_and_check(
                    case,
                    denorm_name,
                    policy_name,
                    last_pipeline,
                    last_salt,
                )?;
                unsafe { harness.context.device.destroy_pipeline(last_pipeline, None) };

                println!(
                    "{:<10} {:<14} {:<15} {:>7} {:>2}/{:<3} {:>8.1} {:>8.1} {:>8.1} {:>9.1} {:>9.3} {:>9.3} {:>9.3} {:>8.2} {:>+8.2} {:>8.1} {:<6}",
                    case.name,
                    denorm_name,
                    policy_name,
                    last_stats.words,
                    last_stats.fn_total,
                    last_stats.fn_di,
                    last_stats.per_100k(last_stats.phi),
                    last_stats.per_100k(last_stats.select),
                    last_stats.per_100k(last_stats.bitcast),
                    last_stats.per_100k(last_stats.call),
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

    harness.finish()?;
    println!("inline_bench: 0 validation errors");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_stats_counts_bitcast_and_copy_object() {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 16, 0];
        // OpFunction (5 words, control = DontInline = 2)
        words.extend([5 << 16 | OP_FUNCTION, 1, 2, 2, 3]);
        // OpPhi (7 words)
        words.extend([7 << 16 | OP_PHI, 1, 4, 5, 6, 7, 8]);
        // OpSelect (6 words)
        words.extend([6 << 16 | OP_SELECT, 1, 9, 10, 11, 12]);
        // OpBitcast (4 words)
        words.extend([4 << 16 | OP_BITCAST, 1, 13, 14]);
        // OpCopyObject (4 words)
        words.extend([4 << 16 | OP_COPY_OBJECT, 1, 15, 13]);
        // OpFunctionCall (4 words)
        words.extend([4 << 16 | OP_FUNCTION_CALL, 1, 16, 2]);
        let stats = spirv_stats(&words);
        assert_eq!(stats.fn_total, 1);
        assert_eq!(stats.fn_di, 1);
        assert_eq!(stats.phi, 1);
        assert_eq!(stats.select, 1);
        assert_eq!(stats.bitcast, 1);
        assert_eq!(stats.copy_object, 1);
        assert_eq!(stats.call, 1);
    }

    #[test]
    fn parse_single_cell_roundtrip() {
        let (case, (dn, _), (pn, _), trial) =
            parse_single_cell_spec("corpus_rep:Software:DontInlineAll:2").unwrap();
        assert_eq!(case.name, "corpus_rep");
        assert_eq!(dn, "Software");
        assert_eq!(pn, "DontInlineAll");
        assert_eq!(trial, 2);

        let parsed = parse_single_cell_line(
            "noise\nSINGLE_CELL status=ok tier=corpus_rep denorm=Software policy=DontInlineAll trial=2 device=AMD_RX_7900_XTX driver=0x1 hw_ftz32=true timestamps=true words=750000 fn_total=6 fn_di=5 phi=15900 sel=19400 bc=15800 copy=1200 call=8100 compile_ms=123.45 gpu_us=9.87 priv_mb=200.5 peak_mb=450.2 hwm_mb=410.1 check=ok val_errs=0\n",
        )
        .unwrap();
        assert!(!parsed.skipped);
        assert!(parsed.ok);
        assert_eq!(parsed.stats.words, 750_000);
        assert_eq!(parsed.stats.phi, 15_900);
        assert_eq!(parsed.stats.bitcast, 15_800);
        assert_eq!(parsed.stats.copy_object, 1_200);
        assert!((parsed.peak_mb - 450.2).abs() < 1e-6);
        assert!((parsed.hwm_mb - 410.1).abs() < 1e-6);
    }

    #[test]
    fn corpus_rep_cpu_ref_stays_normal_and_checks_oob() {
        let case = parse_case("corpus_rep").unwrap();
        let inputs = init_inputs();
        let salt = 0x1234_5678;
        let (expected, checked) = cpu_expected(case, &inputs, salt);
        for lane in 0..LANES {
            for slot in 0..STRIDE_DWORDS {
                let idx = lane * STRIDE_DWORDS + slot;
                if lane >= OOB_LANES_VALID {
                    assert!(checked[idx]);
                    assert_eq!(expected[idx], SENTINEL);
                } else if slot < CORPUS_LIVE_REGS {
                    assert!(checked[idx]);
                    let val = f32::from_bits(expected[idx]);
                    assert!(
                        val.is_normal() && val > 0.0 && val < 8.0,
                        "lane={lane} slot={slot}: unexpected {val} ({:#010x})",
                        expected[idx]
                    );
                } else if slot == SALT_DWORD_INDEX {
                    assert!(checked[idx]);
                    assert_eq!(expected[idx], salt);
                }
            }
        }
    }

    #[test]
    fn corpus_rep_matches_target_density_band() {
        let case = parse_case("corpus_rep").unwrap();
        let program = build_shader(case, 0xCAFE_BABE).unwrap();
        let io = make_io(&program);
        let opts = EmitOptions::default()
            .with_f32_denorm_mode(F32DenormMode::Software)
            .with_helper_inline_policy(HelperInlinePolicy::DontInlineAll);
        let spirv = emit_compute_with_options(&program, &io, 8, [32, 1, 1], 0, opts).unwrap();
        let s = spirv_stats(&spirv.words);
        let phi_d = s.per_100k(s.phi);
        let sel_d = s.per_100k(s.select);
        let bc_d = s.per_100k(s.bitcast);
        let call_d = s.per_100k(s.call);
        let copy_d = s.per_100k(s.copy_object);
        eprintln!(
            "corpus_rep: words={} fn={}/{} phi={:.1}/100k sel={:.1}/100k bc={:.1}/100k call={:.1}/100k copy={:.1}/100k",
            s.words, s.fn_total, s.fn_di, phi_d, sel_d, bc_d, call_d, copy_d
        );
        assert!(
            (450_000..=950_000).contains(&s.words),
            "words={} out of 450K..950K",
            s.words
        );
        // Mark-from-roots pure DCE shrinks `corpus_rep` to ~492K words by removing dead
        // pure instructions, which raises per-100K densities of surviving control/call ops.
        assert!(
            (1_800.0..=3_400.0).contains(&phi_d),
            "phi/100k={phi_d:.1} out of 1800..3400"
        );
        assert!(
            (2_200.0..=3_400.0).contains(&sel_d),
            "sel/100k={sel_d:.1} out of 2200..3400"
        );
        // Pre-SSA baseline (`5d6d8f1`) emits 744,782 words with phi=2,164.3, sel=2,502.1,
        // bc=2,224.3, and call=1,089.3 per 100K words. Subsequent emission-level SSA passes
        // (`2a6ab9d`+) intentionally reduce OpBitcast (down to ~1,152.3/100k) and OpCopyObject,
        // so keep a wider lower bound on `bc_d` to prevent breaking on future compiler wins.
        assert!(
            (800.0..=2_450.0).contains(&bc_d),
            "bc/100k={bc_d:.1} out of 800..2450"
        );
        assert!(
            (900.0..=1_800.0).contains(&call_d),
            "call/100k={call_d:.1} out of 900..1800"
        );
    }
}
