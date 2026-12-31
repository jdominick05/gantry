//! S6b: VCC branches and wave reductions.
//!
//! Four threads run `v0 = lane * 4`. Each case is one hand-encoded console
//! program and one dispatch into a buffer filled with `0xCCCCCCCC`, so a store
//! a case must not perform leaves the fill visible:
//!
//! - V1 `vccnz`: `vcc = (8 > v0)` (lanes 0 and 1), `s_cbranch_vccnz` to an arm
//!   that writes 9; the wave takes it and every lane reads 9 -> `[9, 9, 9, 9]`;
//! - V2 `vccz`: the same mixed VCC, `s_cbranch_vccz` to an arm that writes 11;
//!   the non-empty wave does not take it and every lane writes 7
//!   -> `[7, 7, 7, 7]`;
//! - V3 `mbcnt`: the active-lane index below each lane, from
//!   `v_mbcnt_lo_u32_b32` and `v_mbcnt_hi_u32_b32` of `exec_lo`
//!   -> `[0, 1, 2, 3]`;
//! - V4 `readfirstlane`: lane 0's `v0 + 4` broadcast -> `[4, 4, 4, 4]`;
//! - V5 `readlane`: lane 2's `v0` broadcast -> `[8, 8, 8, 8]`;
//! - V6 `readfirstlane` under a narrowed EXEC: lanes 1, 2 and 3 are active and
//!   the first active lane's `v0 + 4` is 8 -> `[8, 8, 8, 8]`. A lowering that
//!   read literal lane 0 would broadcast 4;
//! - V7 `readfirstlane` with EXEC cleared: the ISA reads lane 0, so the
//!   restored wave stores 4 -> `[4, 4, 4, 4]`;
//! - V8 `writelane`: writes scalar `s4 = 55` into dynamic SGPR lane `s5 = 2`
//!   and inline `33` into lane `1` while EXEC is narrowed to lane 0 alone,
//!   proving EXEC-independent lane writes and `old(vdst)` preservation on
//!   untargeted lanes -> `[60, 33, 55, 63]`;
//! - V11 `readfirstlane` outlined: four `v_readfirstlane_b32` sites across
//!   full (4), lanes 1..3 (8), lanes 2..3 (12), and empty EXEC (4), summing
//!   into `s4` -> `[28, 28, 28, 28]` (triggers outlined helper emission with
//!   `OpGroupNonUniformAny`, `Ballot`, `FindLSB`, and `Broadcast`).
//!
//! Every module has a wave operation, so it emits `OpGroupNonUniformBallot`
//! (or a broadcast) and requests the exact wave width: 64 with `--wave64`,
//! else 32. The host refuses the pipeline if the device cannot provide that
//! width (RFC 0006 section 4.6). The four-thread readbacks are the same in both
//! widths.
//!
//! `cargo run --release --bin waveops -- [--device N] [--validation] [--wave64]`

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const THREADS: usize = 4;
const FILL: u32 = 0xCCCC_CCCC;

struct Case {
    name: &'static str,
    words: &'static [u32],
    expected: [u32; THREADS],
    wave_state: bool,
    expect_outlined_readfirstlane: bool,
}

const CASES: [Case; 11] = [
    Case {
        name: "V1 vccnz wave branch",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0287, // v_mov_b32 v1, 7
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBF87_0002, // s_cbranch_vccnz -> 24 (taken arm)
            0x7E02_0287, // 16: not taken: v_mov_b32 v1, 7
            0xBF82_0001, // 20: s_branch -> 28
            0x7E02_0289, // 24: taken: v_mov_b32 v1, 9
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
        expected: [9, 9, 9, 9],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V2 vccz wave branch",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_028B, // v_mov_b32 v1, 11
            0x7D88_0088, // v_cmp_gt_u32 vcc, 8, v0 (lanes 0, 1)
            0xBF86_0002, // s_cbranch_vccz -> 24 (empty-mask arm)
            0x7E02_0287, // 16: not taken: v_mov_b32 v1, 7
            0xBF82_0001, // 20: s_branch -> 28
            0x7E02_028B, // 24: empty-mask arm: v_mov_b32 v1, 11
            0xDC70_8000, // 28: global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // 36: s_endpgm
        ],
        expected: [7, 7, 7, 7],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V3 mbcnt",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, exec_lo, 0
            0x0001_007E,
            0xD766_0002, // v_mbcnt_hi_u32_b32 v2, exec_lo, v1
            0x0002_027E,
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: [0, 1, 2, 3],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V4 readfirstlane",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x4A02_0084, // v_add_nc_u32 v1, 4, v0 (4, 8, 12, 16)
            0x7E08_0501, // v_readfirstlane_b32 s4, v1 (lane 0)
            0x7E04_0204, // v_mov_b32 v2, s4
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: [4, 4, 4, 4],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V5 readlane",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x7E02_0300, // v_mov_b32 v1, v0
            0xD760_0004, // v_readlane_b32 s4, v1, 2
            0x0001_0501,
            0x7E04_0204, // v_mov_b32 v2, s4
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: [8, 8, 8, 8],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V6 readfirstlane narrowed",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x4A02_0084, // v_add_nc_u32 v1, 4, v0 (4, 8, 12, 16)
            0x7E04_0280, // v_mov_b32 v2, 0
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA8_0500, // v_cmpx_gt_u32 v0, v2 (lanes 1, 2, 3)
            0x7E08_0501, // v_readfirstlane_b32 s4, v1 (lane 1 = 8)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x7E04_0204, // v_mov_b32 v2, s4
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: [8, 8, 8, 8],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V7 readfirstlane empty EXEC",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x4A02_0084, // v_add_nc_u32 v1, 4, v0 (4, 8, 12, 16)
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7DA8_0080, // v_cmpx_gt_u32 0, v0 (clears EXEC)
            0x7E08_0501, // v_readfirstlane_b32 s4, v1 (lane 0 = 4)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x7E04_0204, // v_mov_b32 v2, s4
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: [4, 4, 4, 4],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V8 writelane",
        words: &[
            0x4A02_00BC, // v_add_nc_u32 v1, 60, v0 ([60, 61, 62, 63])
            0xBE84_03B7, // s_mov_b32 s4, 55
            0xBE85_0382, // s_mov_b32 s5, 2
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0 (lane 0 only)
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xD761_0001, // v_writelane_b32 v1, s4, s5 (writes lane 2 even though EXEC.2 == 0)
            0x0000_0A04,
            0xD761_0001, // v_writelane_b32 v1, 33, 1 (writes lane 1 even though EXEC.1 == 0)
            0x0001_02A1,
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: [60, 33, 55, 63],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V9 vcc scalar alu",
        words: &[
            0xBEEB_038A, // s_mov_b32 vcc_hi, 10
            0x806B_856B, // s_add_u32 vcc_hi, vcc_hi, 5 -> 15
            0xBEEA_0394, // s_mov_b32 vcc_lo, 20
            0x8004_6B6A, // s_add_u32 s4, vcc_lo, vcc_hi -> 35
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0x4A02_0004, // v_add_nc_u32 v1, s4, v0 -> 35 + lane*4
            0xDC70_8000, // global_store_dword v0, v1, s[0:1]
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ],
        expected: [35, 39, 43, 47],
        wave_state: false,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V10 vcc u32 mask cndmask",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0
            0xBEEA_0385, // s_mov_b32 vcc_lo, 5 (lanes 0, 2)
            0xBEEB_0380, // s_mov_b32 vcc_hi, 0
            0x7E02_028A, // v_mov_b32 v1, 10
            0x7E04_0294, // v_mov_b32 v2, 20
            0x0206_0501, // v_cndmask_b32 v3, v1, v2, vcc
            0xDC70_8000, // global_store_dword v0, v3, s[0:1]
            0x0000_0300,
            0xBF81_0000, // s_endpgm
        ],
        expected: [20, 10, 20, 10],
        wave_state: true,
        expect_outlined_readfirstlane: false,
    },
    Case {
        name: "V11 readfirstlane outlined",
        words: &[
            0x3400_0082, // v_lshlrev_b32 v0, 2, v0 (0, 4, 8, 12)
            0x4A02_0084, // v_add_nc_u32 v1, 4, v0 (4, 8, 12, 16)
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E06_0284, // v_mov_b32 v3, 4
            0xBE8C_047E, // s_mov_b64 s[12:13], exec
            0x7E08_0501, // v_readfirstlane_b32 s4, v1 (full EXEC -> lane 0 = 4)
            0x7DA8_0500, // v_cmpx_gt_u32 v0, v2 (lanes 1, 2, 3)
            0x7E0A_0501, // v_readfirstlane_b32 s5, v1 (lane 1 = 8)
            0x7DA8_0700, // v_cmpx_gt_u32 v0, v3 (lanes 2, 3)
            0x7E0C_0501, // v_readfirstlane_b32 s6, v1 (lane 2 = 12)
            0x7DA8_0080, // v_cmpx_gt_u32 0, v0 (empty EXEC)
            0x7E0E_0501, // v_readfirstlane_b32 s7, v1 (lane 0 = 4)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x8004_0504, // s_add_u32 s4, s4, s5 (12)
            0x8006_0706, // s_add_u32 s6, s6, s7 (16)
            0x8004_0604, // s_add_u32 s4, s4, s6 (28)
            0x7E04_0204, // v_mov_b32 v2, s4
            0xDC70_8000, // global_store_dword v0, v2, s[0:1]
            0x0000_0200,
            0xBF81_0000, // s_endpgm
        ],
        expected: [28, 28, 28, 28],
        wave_state: true,
        expect_outlined_readfirstlane: true,
    },
];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let validation = args.iter().any(|arg| arg == "--validation");
    let wave64 = args.iter().any(|arg| arg == "--wave64");
    let device = args
        .windows(2)
        .find(|window| window[0] == "--device")
        .and_then(|window| window[1].parse::<usize>().ok());

    let context = Context::new(validation, device, None)?;
    run(&context, wave64)?;
    context.finish()
}

fn run(context: &Context, wave64: bool) -> Result<()> {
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

    let size = (THREADS * 4) as u64;
    let fill =
        allocator.create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload)?;
    let target = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let fill_data: Vec<u8> = std::iter::repeat_n(FILL.to_ne_bytes(), THREADS)
        .flatten()
        .collect();
    unsafe { fill.allocation.write(&fill_data) }
        .ok_or_else(|| anyhow!("fill upload is not mapped"))?;

    for case in CASES {
        let code: Vec<u8> = case
            .words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let program = gfx10_spv::ir::build(&code, wave64, 256)?;
        let thread = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
            .map(|(_, value)| *value)
            .ok_or_else(|| anyhow!("{}: v0 is not an input", case.name))?;
        let io = gfx10_spv::io::Io {
            inputs: vec![(thread, gfx10_spv::io::Input::ThreadIdInGroup(0))],
            interps: Vec::new(),
            exports: Vec::new(),
            initialized_sgprs: None,
        };
        let spirv = gfx10_spv::spirv::emit_compute(&program, &io, 2, [THREADS as u32, 1, 1])?;
        let wanted = if wave64 { 64 } else { 32 };
        let want_size = if case.wave_state { Some(wanted) } else { None };
        if spirv.required_subgroup_size != want_size {
            return Err(anyhow!(
                "{}: required_subgroup_size mismatch: expected {:?}, got {:?}",
                case.name,
                want_size,
                spirv.required_subgroup_size
            ));
        }
        if !case.wave_state && spirv.uses_subgroup_ballot {
            return Err(anyhow!("{}: scalar vcc module must not ballot", case.name));
        }
        if case.expect_outlined_readfirstlane {
            let mut entry_fn = 0u32;
            let mut cur_fn = 0u32;
            let mut helper_any = false;
            let mut helper_bcast = false;
            let mut helper_fns = std::collections::HashSet::new();
            let mut rfl_calls = 0usize;
            let mut i = 5;
            while i < spirv.words.len() {
                let wc = (spirv.words[i] >> 16) as usize;
                let op = spirv.words[i] & 0xFFFF;
                if op == 15 {
                    entry_fn = spirv.words[i + 2];
                } else if op == 54 {
                    cur_fn = spirv.words[i + 2];
                } else if op == 56 {
                    cur_fn = 0;
                } else if op == 335 && cur_fn != 0 && cur_fn != entry_fn {
                    helper_any = true;
                    helper_fns.insert(cur_fn);
                } else if op == 337 && cur_fn != 0 && cur_fn != entry_fn {
                    helper_bcast = true;
                    helper_fns.insert(cur_fn);
                } else if op == 57 && helper_fns.contains(&spirv.words[i + 3]) {
                    rfl_calls += 1;
                }
                i += wc;
            }
            if !spirv.uses_subgroup_vote || !helper_any || !helper_bcast || rfl_calls < 4 {
                return Err(anyhow!(
                    "{}: expected outlined rfl helper with OpGroupNonUniformAny+Broadcast (uses_vote={}, helper_any={helper_any}, helper_bcast={helper_bcast}, rfl_calls={rfl_calls})",
                    case.name,
                    spirv.uses_subgroup_vote
                ));
            }
        }
        let pipeline = ComputePipeline::new(
            context,
            None,
            &spirv.words,
            8,
            context.limits.max_push_constants_size,
            spirv.required_subgroup_size,
            spirv.lds_array_bytes,
            false,
        )?;

        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(target.address as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&((target.address >> 32) as u32).to_ne_bytes());

        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        unsafe {
            device.cmd_copy_buffer(
                cmd,
                fill.buffer,
                target.buffer,
                &[vk::BufferCopy::default().size(size)],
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
        }
        pipeline.bind_only(device, cmd, &push)?;
        unsafe {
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
                target.buffer,
                readback.buffer,
                &[vk::BufferCopy::default().size(size)],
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

        let bytes = unsafe { readback.allocation.read(size as usize) }
            .ok_or_else(|| anyhow!("{}: readback is not mapped", case.name))?;
        let got: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if got != case.expected {
            return Err(anyhow!(
                "{} produced {got:?}, expected {:?}",
                case.name,
                case.expected
            ));
        }
        println!(
            "device: {} | {} stored {got:?} | timeline value {value}",
            context.name, case.name
        );

        pipeline.destroy(device);
    }

    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(target);
    allocator.destroy_buffer(fill);
    frames.destroy(device);
    Ok(())
}
