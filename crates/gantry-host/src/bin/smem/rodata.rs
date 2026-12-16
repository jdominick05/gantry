//! SW-C1: PC-relative `.rodata` SMEM loads (`smem --rodata`).
//!
//! Dispatches two compute pipelines containing embedded `.rodata` islands
//! appended past `s_endpgm`:
//! 1. Static folded `s_load_dword{,x2,x4,x8,x16}` (31 dwords, lowered directly
//!    to `OpConstant`s with zero `StorageClass::Private` variables).
//! 2. Dynamic `s_load_dwordx2` through `soffset` and dynamic
//!    `s_add_u32`/`s_addc_u32` (in-bounds, exact last dword, end-straddling
//!    zero-fill, OOB, negative `soffset`, and 32-bit wrap setting carry `hi=1`).
//!
//! Also verifies compile-time refusals for `"pc pointer write"`,
//! `"pc pointer read as data"`, and `"rodata aliases code"`.

use anyhow::{anyhow, Result};
use ash::vk;
use gantry_host::context::Context;
use gantry_host::pipeline::ComputePipeline;
use gantry_host::resources::{Allocator, MemoryKind};
use gantry_host::sync::{barrier, Frames};

const NULL: u32 = 125;

const STATIC_DATA: [u32; 31] = [
    0xCA00_0000,
    0xCA00_0001,
    0xCA00_0002,
    0xCA00_0003,
    0xCA00_0004,
    0xCA00_0005,
    0xCA00_0006,
    0xCA00_0007,
    0xCA00_0008,
    0xCA00_0009,
    0xCA00_000A,
    0xCA00_000B,
    0xCA00_000C,
    0xCA00_000D,
    0xCA00_000E,
    0xCA00_000F,
    0xCA00_0010,
    0xCA00_0011,
    0xCA00_0012,
    0xCA00_0013,
    0xCA00_0014,
    0xCA00_0015,
    0xCA00_0016,
    0xCA00_0017,
    0xCA00_0018,
    0xCA00_0019,
    0xCA00_001A,
    0xCA00_001B,
    0xCA00_001C,
    0xCA00_001D,
    0xCA00_001E,
];

const DYNAMIC_DATA: [u32; 8] = [
    0xA000_0000,
    0xA000_0001,
    0xA000_0002,
    0xA000_0003,
    0xA000_0004,
    0xA000_0005,
    0xA000_0006,
    0xA000_0007,
];

const VECTOR_DATA: [u32; 8] = [
    0x80F1_7F12,
    0x9080_4455,
    0xA000_0002,
    0xA000_0003,
    0xA000_0004,
    0xA000_0005,
    0xA000_0006,
    0xA000_0007,
];

const VECTOR_STRIDE_WORDS: usize = 16;

const fn s_getpc_b64(sdst: u32) -> u32 {
    0xBE80_1F00 | (sdst << 16)
}

const fn s_load(op: u32, sdata: u32, sbase: u32, soffset: u32, imm: i32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | ((imm as u32) & 0x001F_FFFF),
    ]
}

const fn global_store(vaddr: u32, vdata: u32, saddr: u32) -> [u32; 2] {
    [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
}

fn push_store_sequence(words: &mut Vec<u32>, src_start: u32, count: u32, out_start_idx: &mut u32) {
    for j in 0..count {
        words.push(0x7E00_02FF); // v_mov_b32 v0, <lit>
        words.push(4 * *out_start_idx);
        words.push(0x7E02_0200 | (src_start + j)); // v_mov_b32 v1, s<src>
        words.extend(global_store(0, 1, 0));
        *out_start_idx += 1;
    }
}

pub(crate) fn static_rodata_words() -> Vec<u32> {
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // off 0 -> pc4 = 4
    let pc4 = words.len() * 4;

    let specs = [(0u32, 1u32), (1, 2), (2, 4), (3, 8), (4, 16)];
    let mut load_fixups = Vec::new();
    let mut out_idx = 0u32;
    let mut data_byte = 0i32;
    for (op, count) in specs {
        let idx = words.len();
        words.extend(s_load(op, 16, 4, NULL, 0));
        load_fixups.push((idx + 1, data_byte));
        push_store_sequence(&mut words, 16, count, &mut out_idx);
        data_byte += 4 * count as i32;
    }
    words.push(0xBF81_0000); // s_endpgm
    let rodata_off = words.len() * 4;
    for (word_idx, rel) in load_fixups {
        let imm = (rodata_off as i32 - pc4 as i32) + rel;
        words[word_idx] = (NULL << 25) | ((imm as u32) & 0x001F_FFFF);
    }
    words.extend(STATIC_DATA);
    words
}

pub(crate) fn tail2_rodata_words() -> Vec<u32> {
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // off 0 -> pc4 = 4
    let pc4 = words.len() * 4;
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rodata_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
                             // Scaled add with 32-bit carry + affine dynamic-before-constant s_addk_i32/s_sub_i32.
    words.push(0x9788_0602); // s_lshl2_add_u32 s8, s2, s6
    words.push(0x8209_8007); // s_addc_u32 s9, s7, 0
    words.extend(s_load(0, 10, 8, NULL, 0)); // s10 = DATA[idx]
    words.push(0xB788_000C); // s_addk_i32 s8, 12
    words.push(0x8188_8408); // s_sub_i32 s8, s8, 4
    words.extend(s_load(0, 11, 8, NULL, 0)); // s11 = DATA[idx + 2]
                                             // Mask clearing of vsharp_flags + Ty::U32 vcc_lo scratch + s_cselect_b32/b64.
    words.extend([0x880D_FF07, 0x0008_0000]); // s_or_b32 s13, s7, 0x0008_0000
    words.extend([0x870D_FF0D, 0x0000_FFFF]); // s_and_b32 s13, s13, 0xFFFF
    words.push(0x806A_8C06); // s_add_u32 vcc_lo, s6, 12
    words.push(0x820D_800D); // s_addc_u32 s13, s13, 0
    words.push(0xBE8D_1D93); // s_bitset1_b32 s13, 19
    words.extend([0x8A0D_FF0D, 0xFFFF_0000]); // s_andn2_b32 s13, s13, 0xFFFF_0000
    words.push(0x800E_9406); // s_add_u32 s14, s6, 20
    words.push(0x820F_8007); // s_addc_u32 s15, s7, 0
    words.push(0x8010_8406); // s_add_u32 s16, s6, 4
    words.push(0x8211_8007); // s_addc_u32 s17, s7, 0
    words.push(0xB483_0000); // s_cmpk_eq_u32 s3, 0 (keep SCC intact across cselect pair!)
    words.push(0x850C_0E6A); // s_cselect_b32 s12, vcc_lo, s14
    words.extend(s_load(0, 12, 12, NULL, 0)); // s12 = DATA[3] if s3==0 else DATA[5]
    words.push(0x8590_0E10); // s_cselect_b64 s[16:17], s[16:17], s[14:15]
    words.extend(s_load(0, 13, 16, NULL, 0)); // s13 = DATA[1] if s3==0 else DATA[5]
    let mut out_idx = 0u32;
    push_store_sequence(&mut words, 10, 4, &mut out_idx);
    words.push(0xBF81_0000); // s_endpgm
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - pc4) as u32;
    words.extend(DYNAMIC_DATA);
    words
}

pub(crate) fn dynamic_rodata_words() -> Vec<u32> {
    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // off 0 -> pc4 = 4
    let pc4 = words.len() * 4;
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rodata_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0
    words.extend(s_load(1, 8, 6, 2, 0)); // s_load_dwordx2 s[8:9], s[6:7], s2 offset:0
    words.push(0x800A_0306); // s_add_u32 s10, s6, s3
    words.push(0x820B_8007); // s_addc_u32 s11, s7, 0
    words.extend(s_load(1, 12, 10, NULL, 0)); // s_load_dwordx2 s[12:13], s[10:11], null
    let mut out_idx = 0u32;
    push_store_sequence(&mut words, 8, 2, &mut out_idx);
    push_store_sequence(&mut words, 12, 2, &mut out_idx);
    words.push(0xBF81_0000); // s_endpgm
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - pc4) as u32;
    words.extend(DYNAMIC_DATA);
    words
}

fn compile_compute(
    words: &[u32],
    push_sgprs: u32,
) -> std::result::Result<gfx10_spv::spirv::SpirvModule, gfx10_spv::ShaderError> {
    compile_compute_local_x(words, push_sgprs, 1)
}

fn compile_compute_local_x(
    words: &[u32],
    push_sgprs: u32,
    local_x: u32,
) -> std::result::Result<gfx10_spv::spirv::SpirvModule, gfx10_spv::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 1)?;
    let mut inputs = Vec::new();
    if local_x > 1 {
        if let Some(&(_, tid)) = program
            .inputs
            .iter()
            .find(|(reg, _)| *reg == gfx10_spv::ir::Reg::V(0))
        {
            inputs.push((tid, gfx10_spv::io::Input::ThreadIdInGroup(0)));
        }
    }
    let io = gfx10_spv::io::Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    gfx10_spv::spirv::emit_compute(&program, &io, push_sgprs, [local_x, 1, 1])
}

pub(crate) fn vector_rodata_words() -> Vec<u32> {
    const fn s_buffer_load(op: u32, sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
        [
            0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
            (NULL << 25) | (offset & 0x001F_FFFF),
        ]
    }
    const fn global_load(op: u32, vdst: u32, addr: u32, saddr: u32, offset: i32) -> [u32; 2] {
        [
            0xDC00_8000 | (op << 18) | ((offset as u32) & 0x0FFF),
            (vdst << 24) | (saddr << 16) | addr,
        ]
    }

    let mut words = Vec::new();
    words.push(s_getpc_b64(4)); // off 0 -> pc4 = 4
    let pc4 = words.len() * 4;
    let add_lit_idx = words.len() + 1;
    words.extend([0x8006_FF04, 0]); // s_add_u32 s6, s4, <rodata_rel>
    words.push(0x8207_8005); // s_addc_u32 s7, s5, 0

    // Raw PC V# in s[8:11] (NUM_RECORDS = 28 bytes, OOB_SELECT = 0).
    words.extend([0xBE88_0306, 0xBE89_0307, 0xBE8A_039C, 0xBE8B_0380]);
    words.extend(s_buffer_load(0x08, 12, 8, 0)); // s12 = rodata[0]
    words.extend(s_buffer_load(0x08, 13, 8, 28)); // s13 = 0 (OOB)

    // Structured PC V# in s[16:19] (STRIDE = 8, NUM_RECORDS = 3, OOB_SELECT = 1).
    words.extend([
        0xBE90_0306,
        0x8811_FF07,
        0x0008_0000, // s_or_b32 s17, s7, 0x0008_0000
        0xBE92_0383, // NUM_RECORDS = 3
        0xBE93_03FF,
        0x1000_0000, // OOB_SELECT = 1
    ]);
    words.extend(s_buffer_load(0x09, 20, 16, 16)); // s[20:21] = rodata[4..6]
    words.extend(s_buffer_load(0x09, 22, 16, 24)); // s[22:23] = [0, 0] (OOB)

    // Per-lane global_load_dword via s[6:7] + v1 (tid * 4).
    words.push(0x3402_0082); // v_lshlrev_b32 v1, 2, v0
    words.extend(global_load(0x0C, 2, 1, 6, 0)); // v2 = rodata[tid]

    // Per-lane global_load_dwordx2 via v[4:5] = s[6:7] + tid * 8 (v_add_co_u32 + v_add_co_ci_u32).
    words.push(0x3406_0083); // v_lshlrev_b32 v3, 3, v0
    words.push(0x7E0C_0280); // v_mov_b32 v6, 0
    words.extend([0xD70F_6A04, (259 << 9) | 6]); // v_add_co_u32 v4, vcc, s6, v3
    words.push(0x500A_0C07); // v_add_co_ci_u32 v5, vcc, s7, v6
    words.extend(global_load(0x0D, 4, 4, NULL, 0)); // v[4:5] = rodata[2*tid .. +2]
    words.extend(global_load(0x0C, 7, 1, 6, 28)); // v7: tid=0 -> rodata[7], tid>0 -> 0

    // Per-lane subwords (byte 3 straddles dword0 -> dword1).
    words.extend(global_load(0x08, 8, 0, 6, 0)); // v8 = ubyte[tid]
    words.extend(global_load(0x09, 9, 0, 6, 0)); // v9 = sbyte[tid]
    words.extend(global_load(0x0A, 10, 0, 6, 3)); // v10 = ushort[tid + 3]
    words.extend(global_load(0x0B, 11, 0, 6, 3)); // v11 = sshort[tid + 3]

    // Narrowed EXEC sentinel preservation: lanes 0,1 load; lanes 2,3 keep 0xDEAD_BEEF.
    words.extend([0x7E18_02FF, 0xDEAD_BEEF]); // v_mov_b32 v12, 0xDEAD_BEEF
    words.push(0x7D88_0082); // v_cmp_gt_u32 vcc, 2, v0
    words.push(0xBE98_246A); // s_and_saveexec_b64 s[24:25], vcc
    words.extend(global_load(0x0C, 12, 1, 6, 0));
    words.push(0xBEFE_0418); // s_mov_b64 exec, s[24:25]

    // Store 15 results per lane at output + tid * 64.
    words.push(0x341C_0086); // v_lshlrev_b32 v14, 6, v0
    let scalar_srcs = [12u32, 13, 20, 21, 22, 23];
    for (slot, ssrc) in scalar_srcs.iter().enumerate() {
        words.push(0x7E1A_0200 | ssrc); // v_mov_b32 v13, s<ssrc>
        words.extend([0xDC70_8000 | (4 * slot as u32), (13 << 8) | 14]);
    }
    let vec_srcs = [2u32, 4, 5, 7, 8, 9, 10, 11, 12];
    for (idx, vsrc) in vec_srcs.iter().enumerate() {
        let slot = scalar_srcs.len() + idx;
        words.extend([0xDC70_8000 | (4 * slot as u32), (vsrc << 8) | 14]);
    }
    words.push(0xBF81_0000); // s_endpgm
    let rodata_off = words.len() * 4;
    words[add_lit_idx] = (rodata_off - pc4) as u32;
    words.extend(VECTOR_DATA);
    words
}

fn check_refusal(name: &str, words: &[u32], expected: &str) -> Result<()> {
    match compile_compute(words, 2) {
        Err(gfx10_spv::ShaderError::Unsupported { what, .. }) if what == expected => {
            println!("rodata refusal [{name}]: \"{what}\" [PASS]");
            Ok(())
        }
        Err(other) => Err(anyhow!("{name}: expected \"{expected}\", got {other:?}")),
        Ok(_) => Err(anyhow!("{name}: expected \"{expected}\", got Ok")),
    }
}

pub(super) fn run(context: &Context) -> Result<()> {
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

    let static_words = static_rodata_words();
    let static_spv = compile_compute(&static_words, 2)?;
    let static_pipeline = ComputePipeline::new(
        context,
        None,
        &static_spv.words,
        8,
        context.limits.max_push_constants_size,
        static_spv.required_subgroup_size,
        static_spv.lds_array_bytes,
        false,
    )?;

    let dynamic_words = dynamic_rodata_words();
    let dynamic_spv = compile_compute(&dynamic_words, 4)?;
    let dynamic_pipeline = ComputePipeline::new(
        context,
        None,
        &dynamic_spv.words,
        16,
        context.limits.max_push_constants_size,
        dynamic_spv.required_subgroup_size,
        dynamic_spv.lds_array_bytes,
        false,
    )?;

    let out_bytes = (STATIC_DATA.len() * 4) as u64;
    let output = allocator.create_buffer(
        out_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let readback = allocator.create_buffer(
        out_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;

    // Dispatch 1: static folded .rodata across all five SMEM load widths.
    let mut push8 = [0u8; 8];
    push8[0..4].copy_from_slice(&(output.address as u32).to_ne_bytes());
    push8[4..8].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());
    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    static_pipeline.bind_only(device, cmd, &push8)?;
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
            output.buffer,
            readback.buffer,
            &[vk::BufferCopy::default().size(out_bytes)],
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
    let static_val = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, static_val)?;
    let bytes = unsafe { readback.allocation.read(out_bytes as usize) }
        .ok_or_else(|| anyhow!("static readback is not mapped"))?;
    let static_got: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if static_got != STATIC_DATA {
        return Err(anyhow!(
            "smem --rodata static mismatch: got {static_got:?}, expected {STATIC_DATA:?}"
        ));
    }
    println!(
        "device: {} | smem --rodata static folded 31 dwords (x1/x2/x4/x8/x16) PASS | timeline value {static_val}",
        context.name
    );

    // Dispatches 2..5: dynamic soffset and s_add_u32/s_addc_u32 bounds & OOB.
    let dynamic_cases = [
        (
            0u32,
            4u32,
            [0xA000_0000, 0xA000_0001, 0xA000_0001, 0xA000_0002],
        ),
        (24, 28, [0xA000_0006, 0xA000_0007, 0xA000_0007, 0]),
        (28, 32, [0xA000_0007, 0, 0, 0]),
        (0xFFFF_FFFC, 0xFFFF_FFFC, [0, 0, 0, 0]),
    ];
    for &(soff, add_lo, expected) in &dynamic_cases {
        let mut push16 = [0u8; 16];
        push16[0..4].copy_from_slice(&(output.address as u32).to_ne_bytes());
        push16[4..8].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());
        push16[8..12].copy_from_slice(&soff.to_ne_bytes());
        push16[12..16].copy_from_slice(&add_lo.to_ne_bytes());
        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        dynamic_pipeline.bind_only(device, cmd, &push16)?;
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                )]),
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[
                    barrier(
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                    ),
                    barrier(
                        vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                        vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    ),
                ]),
            );
            device.cmd_copy_buffer(
                cmd,
                output.buffer,
                readback.buffer,
                &[vk::BufferCopy::default().size(16)],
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
        let val = frames.submit(device, context.queue, &[], &[])?;
        frames.timeline().wait(device, val)?;
        let bytes = unsafe { readback.allocation.read(16) }
            .ok_or_else(|| anyhow!("dynamic readback is not mapped"))?;
        let got: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if got != expected {
            return Err(anyhow!(
                "smem --rodata dynamic ({soff:#x}, {add_lo:#x}) got {got:?}, expected {expected:?}"
            ));
        }
    }
    println!(
        "device: {} | smem --rodata dynamic soffset + s_add_u32/s_addc_u32 (in-bounds/last/straddle/wrap-oob) PASS",
        context.name
    );

    // Dispatch 6 (SW-C2): s_buffer_load + global_load (saddr, 64-bit VGPR carry, subword cross-dword, narrowed EXEC).
    let vec_words = vector_rodata_words();
    let vec_spv = compile_compute_local_x(&vec_words, 2, 4)?;
    let vec_pipeline = ComputePipeline::new(
        context,
        None,
        &vec_spv.words,
        8,
        context.limits.max_push_constants_size,
        vec_spv.required_subgroup_size,
        vec_spv.lds_array_bytes,
        false,
    )?;
    let vec_bytes = (4 * VECTOR_STRIDE_WORDS * 4) as u64;
    let vec_output = allocator.create_buffer(
        vec_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryKind::Device,
    )?;
    let vec_readback = allocator.create_buffer(
        vec_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryKind::Readback,
    )?;
    let mut vec_push = [0u8; 8];
    vec_push[0..4].copy_from_slice(&(vec_output.address as u32).to_ne_bytes());
    vec_push[4..8].copy_from_slice(&((vec_output.address >> 32) as u32).to_ne_bytes());
    let frame = frames.begin(device)?;
    let cmd = frame.cmd;
    vec_pipeline.bind_only(device, cmd, &vec_push)?;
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
            vec_output.buffer,
            vec_readback.buffer,
            &[vk::BufferCopy::default().size(vec_bytes)],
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
    let vec_val = frames.submit(device, context.queue, &[], &[])?;
    frames.timeline().wait(device, vec_val)?;
    let vec_raw = unsafe { vec_readback.allocation.read(vec_bytes as usize) }
        .ok_or_else(|| anyhow!("vector rodata readback is not mapped"))?;
    let vec_got: Vec<u32> = vec_raw
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let expected_ub = [0x12u32, 0x7F, 0xF1, 0x80];
    let expected_sb = [0x12u32, 0x7F, 0xFFFF_FFF1, 0xFFFF_FF80];
    let expected_us = [0x5580u32, 0x4455, 0x8044, 0x9080];
    let expected_ss = [0x5580u32, 0x4455, 0xFFFF_8044, 0xFFFF_9080];
    for lane in 0..4usize {
        let base = lane * VECTOR_STRIDE_WORDS;
        let expected_lane = [
            VECTOR_DATA[0],
            0,
            VECTOR_DATA[4],
            VECTOR_DATA[5],
            0,
            0,
            VECTOR_DATA[lane],
            VECTOR_DATA[2 * lane],
            VECTOR_DATA[2 * lane + 1],
            if lane == 0 { VECTOR_DATA[7] } else { 0 },
            expected_ub[lane],
            expected_sb[lane],
            expected_us[lane],
            expected_ss[lane],
            if lane < 2 {
                VECTOR_DATA[lane]
            } else {
                0xDEAD_BEEF
            },
        ];
        if vec_got[base..base + 15] != expected_lane {
            return Err(anyhow!(
                "smem --rodata vector/sbuf lane {lane} got {:?}, expected {:?}",
                &vec_got[base..base + 15],
                expected_lane
            ));
        }
    }
    println!(
        "device: {} | smem --rodata s_buffer_load + global_load (saddr, 64-bit VGPR, subwords, narrowed EXEC) PASS | timeline value {vec_val}",
        context.name
    );

    // Dispatches 7..11: scaled s_lshl2_add_u32 + s_addc_u32, s_addk_i32/s_sub_i32,
    // s_and_b32/s_andn2_b32/s_bitset1_b32, vcc_lo scratch, and s_cselect_b{32,64}.
    let tail2_words = tail2_rodata_words();
    let tail2_spv = compile_compute(&tail2_words, 4)?;
    let tail2_pipeline = ComputePipeline::new(
        context,
        None,
        &tail2_spv.words,
        16,
        context.limits.max_push_constants_size,
        tail2_spv.required_subgroup_size,
        tail2_spv.lds_array_bytes,
        false,
    )?;
    let tail2_cases = [
        (
            0u32,
            0u32,
            [0xA000_0000, 0xA000_0002, 0xA000_0003, 0xA000_0001],
        ),
        (0, 1, [0xA000_0000, 0xA000_0002, 0xA000_0005, 0xA000_0005]),
        (5, 1, [0xA000_0005, 0xA000_0007, 0xA000_0005, 0xA000_0005]),
        (7, 0, [0xA000_0007, 0, 0xA000_0003, 0xA000_0001]),
        (0x4000_0000, 0, [0, 0, 0xA000_0003, 0xA000_0001]),
    ];
    for &(idx, cond, expected) in &tail2_cases {
        let mut push16 = [0u8; 16];
        push16[0..4].copy_from_slice(&(output.address as u32).to_ne_bytes());
        push16[4..8].copy_from_slice(&((output.address >> 32) as u32).to_ne_bytes());
        push16[8..12].copy_from_slice(&idx.to_ne_bytes());
        push16[12..16].copy_from_slice(&cond.to_ne_bytes());
        let frame = frames.begin(device)?;
        let cmd = frame.cmd;
        tail2_pipeline.bind_only(device, cmd, &push16)?;
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                )]),
            );
            device.cmd_dispatch(cmd, 1, 1, 1);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[
                    barrier(
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                    ),
                    barrier(
                        vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
                        vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    ),
                ]),
            );
            device.cmd_copy_buffer(
                cmd,
                output.buffer,
                readback.buffer,
                &[vk::BufferCopy::default().size(16)],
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
        let val = frames.submit(device, context.queue, &[], &[])?;
        frames.timeline().wait(device, val)?;
        let bytes = unsafe { readback.allocation.read(16) }
            .ok_or_else(|| anyhow!("tail2 readback is not mapped"))?;
        let got: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if got != expected {
            return Err(anyhow!(
                "smem --rodata tail2 ({idx:#x}, {cond}) got {got:?}, expected {expected:?}"
            ));
        }
    }
    println!(
        "device: {} | smem --rodata scaled/signed/mask-clear/vcc_lo/s_cselect PASS",
        context.name
    );

    // Mandatory refusal checks.
    check_refusal(
        "s_store_dword on pc pointer",
        &[
            s_getpc_b64(4),
            0xF440_0102, // s_store_dword s4, s[4:5], null offset:0
            NULL << 25,
            0xBF81_0000,
        ],
        "pc pointer write",
    )?;
    check_refusal(
        "global_store_dword on vgpr pc pointer",
        &[
            s_getpc_b64(4),
            0x7E00_0204, // v_mov_b32 v0, s4
            0x7E02_0205, // v_mov_b32 v1, s5
            0x7E04_0281, // v_mov_b32 v2, 1
            0xDC70_8000,
            (NULL << 16) | (2 << 8),
            0xBF81_0000,
        ],
        "pc pointer write",
    )?;
    check_refusal(
        "buffer_store_dword on pc V#",
        &[
            s_getpc_b64(4),
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBE87_0380, // s_mov_b32 s7, 0
            0x7E00_0280, // v_mov_b32 v0, 0
            0xE070_0000, // buffer_store_dword v0, off, s[4:7], null
            (NULL << 24) | (1 << 16),
            0xBF81_0000,
        ],
        "pc pointer write",
    )?;
    check_refusal(
        "v_mov_b32 reading pc pointer",
        &[s_getpc_b64(4), 0x7E00_0204, 0xBF81_0000],
        "pc pointer read as data",
    )?;
    check_refusal(
        "s_or_b32 corrupting pc V# low address bits",
        &[
            s_getpc_b64(4),
            0x8805_FF05,
            0x0000_FFFF, // s_or_b32 s5, s5, 0xFFFF
            0xBF81_0000,
        ],
        "pc pointer arithmetic",
    )?;
    check_refusal(
        "s_load_dword reading code bytes",
        &[s_getpc_b64(4), 0xF400_0202, NULL << 25, 0xBF81_0000],
        "rodata aliases code",
    )?;

    tail2_pipeline.destroy(device);
    vec_pipeline.destroy(device);
    allocator.destroy_buffer(vec_readback);
    allocator.destroy_buffer(vec_output);

    dynamic_pipeline.destroy(device);
    static_pipeline.destroy(device);
    allocator.destroy_buffer(readback);
    allocator.destroy_buffer(output);
    frames.destroy(device);
    Ok(())
}
