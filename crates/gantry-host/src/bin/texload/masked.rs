//! Lane-local compute device test (runs on lavapipe and hardware under
//! `texload --validation`) verifying:
//! 1. Partly active wave (half lanes off): off lanes preserve old VGPRs and
//!    never fault when their slot register holds `0x4363_1140`.
//! 2. Upper-bound check: active lanes with `slot = 0x4363_1140` return zero
//!    with zero validation errors.
//! 3. T# `word3` bit-31 type check: active lanes reading a `VkHost`
//!    `Descriptor::Buffer` record return zero with zero validation errors.
//! 4. V# `word3[31:30]` type check: vector buffer reads (`buffer_load_format_x`,
//!    `buffer_load_dword`, `tbuffer_load_format_x`, returning
//!    `buffer_atomic_add`) through a heap slot holding a `VkHost`
//!    `Descriptor::Texture` record return zero without faulting.

use anyhow::{anyhow, ensure, Result};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, Extent3, Offset3, RootDescriptor, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::Reg;
use gfx10_spv::spirv::{emit_compute_root, RootBlock, RootShape, SgprBinding};

const LANES_PER_GROUP: u32 = 32;
const GROUPS: u32 = 5;
const TOTAL_LANES: u32 = LANES_PER_GROUP * GROUPS;
const OUT_BYTES: u64 = (TOTAL_LANES as u64) * 16;
const CANARY_BYTES: u64 = 64;
const CANARY_WORD: u32 = 0xCAFE_BABE;
const GARBAGE_SLOT: u32 = 0x4363_1140;
const DEADLINE_NS: u64 = 5_000_000_000;

const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (src1 << 8) | src0
}

const fn s_cmp_eq_u32(src0: u32, src1: u32) -> u32 {
    0xBF06_0000 | (src1 << 8) | src0
}

const fn s_load_x8(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF40C_0000 | (sdata << 6) | (sbase >> 1),
        (125 << 25) | (offset & 0x1F_FFFF),
    ]
}

fn mov_v_lit(w: &mut Vec<u32>, vdst: u32, lit: u32) {
    w.extend([0x7E00_02FF | (vdst << 17), lit]);
}

/// Dispatched `(5, 1, 1)` x `[32, 1, 1]`:
/// - Group 0: valid T# (heap slot 0), half active (`v0 < 16`), half off.
/// - Group 1: ALL 32 lanes off (`v0 < 0`), `s8` overwritten with `0x4363_1140`
///   while `s11` keeps valid `word3` (`0x9000_0FAC`).
/// - Group 2: ALL 32 lanes active (`v0 < 32`), `s8` overwritten with
///   `0x4363_1140` (exercises upper-bound check `(slot - 1) < 65_535`).
/// - Group 3: ALL 32 lanes active (`v0 < 32`), `s11` replaced with `word3` (`0`)
///   from heap slot 1's `Descriptor::Buffer` record while `s8` keeps the valid
///   texture slot (isolates T# `word3` bit-31 type check against a real texel).
/// - Group 4: ALL 32 lanes active (`v0 < 32`), reads a mapped canary buffer
///   (`0xCAFE_BABE`) paired with heap slot 0's `Descriptor::Texture` `word3`
///   (`TYPE` bits 31:30 != 0) through `buffer_load_format_x`,
///   `buffer_load_dword`, `tbuffer_load_format_x`, and `buffer_atomic_add glc`
///   (exercises V# `word3[31:30] == 0` type check without relying on an
///   unmapped address behind the guard).
pub(crate) fn verify_masked_slot_guard(host: &VkHost) -> Result<String> {
    use ResourceState::{Common, CopyDest, CopySource, ShaderResource, UnorderedAccess};
    let gpu: &dyn HostGpu = host;

    let mut w: Vec<u32> = Vec::new();
    // s4 = TablePtr32 (2-slot SRV heap), s5 = GroupId(0) (0..3).
    w.extend([
        0xBE86_0304, // s_mov_b32 s6, s4
        0xBE87_0380, // s_mov_b32 s7, 0
    ]);
    // Load texture T# (slot 0) into s[8:15] and buffer V# (slot 1) into s[16:23].
    w.extend(s_load_x8(8, 6, 0));
    w.extend(s_load_x8(16, 6, 32));
    // Reverse-mismatch check (saved for Group 4): pair the mapped canary
    // buffer's base+size (s[16:18], filled with 0xCAFE_BABE) with the texture
    // record's word3 (s11, TYPE bits 31:30 != 0), setting FORMAT=32_UINT and
    // clearing ADD_TID_ENABLE so the shader stays lane-local and ONLY the
    // word3[31:30] type check rejects all four vector V# ops. Using a mapped
    // canary avoids llvmpipe (LLVM 20.1.2) speculative dereference faults on
    // near-zero unmapped addresses while failing loudly if any check is absent.
    w.extend([
        0xBE98_0310, // s_mov_b32 s24, s16 (canary base lo)
        0xBE99_0311, // s_mov_b32 s25, s17 (canary base hi)
        0xBE9A_0312, // s_mov_b32 s26, s18 (canary size)
        0x881B_FF0B, // s_or_b32 s27, s11, (20 << 12) (FORMAT = 32_UINT, keeps T# TYPE)
        20 << 12,
        0x871B_FF1B, // s_and_b32 s27, s27, 0xFF7F_FFFF (clear ADD_TID_ENABLE)
        0xFF7F_FFFF,
        0x7E18_0280, // v_mov_b32 v12, 0
        0xE000_1000, // buffer_load_format_x v10, v12, s[24:27], null offen
        0x7D06_0A0C,
        0xE030_1000, // buffer_load_dword v8, v12, s[24:27], null offen
        0x7D06_080C,
        0xE8A0_1000, // tbuffer_load_format_x v9, v12, s[24:27], null offen format:[32_UINT]
        0x7D06_090C,
        0x7E16_0287, // v_mov_b32 v11, 7
        0xE0C8_5000, // buffer_atomic_add v11, v12, s[24:27], null offen glc
        0x7D06_0B0C,
    ]);
    // Group 3 replaces T# word3 (s11) with the buffer record's word3 (s19 = 0)
    // while keeping the valid texture slot/extent in s[8:10] so the bit-31
    // type check is isolated and s8 stays in-range.
    w.push(s_cmp_eq_u32(5, 128 + 3)); // SCC = (group == 3)
    w.push(sop2(0x0A, 11, 19, 11)); // s_cselect_b32 s11, s19, s11
                                    // Groups 1 and 2 overwrite s8 (the slot) with GARBAGE_SLOT (0x4363_1140).
    w.extend([0xBE9C_03FF, GARBAGE_SLOT]); // s_mov_b32 s28, 0x4363_1140
    w.push(s_cmp_eq_u32(5, 128 + 1)); // SCC = (group == 1)
    w.push(sop2(0x0A, 8, 28, 8)); // s8 = (group == 1) ? 0x4363_1140 : s8
    w.push(s_cmp_eq_u32(5, 128 + 2)); // SCC = (group == 2)
    w.push(sop2(0x0A, 8, 28, 8)); // s8 = (group == 2) ? 0x4363_1140 : s8

    // Compute per-group active lane limit in s29:
    // group 0 -> 16, group 1 -> 0, group 2 -> 32, group 3 -> 32.
    w.push(0xBE9D_0380 + 32); // s_mov_b32 s29, 32
    w.push(s_cmp_eq_u32(5, 128)); // SCC = (group == 0)
    w.push(sop2(0x0A, 29, 128 + 16, 29)); // s29 = (group == 0) ? 16 : s29
    w.push(s_cmp_eq_u32(5, 128 + 1)); // SCC = (group == 1)
    w.push(sop2(0x0A, 29, 128, 29)); // s29 = (group == 1) ? 0 : s29

    // Coordinates (x = v0 & 1, y = (v0 >> 1) & 1) and sentinel destination v[4:7].
    w.extend([
        0x3602_0081, // v_and_b32 v1, 1, v0
        0x2C04_0081, // v_lshrrev_b32 v2, 1, v0
        0x3604_0481, // v_and_b32 v2, 1, v2
    ]);
    for k in 0..4u32 {
        mov_v_lit(&mut w, 4 + k, 0xDEAD_0000 | k);
    }

    // Narrow EXEC: active iff v0 < s29, then image_load 2D dmask:0xf, then restore EXEC.
    w.extend([
        0xBE9E_047E, // s_mov_b64 s[30:31], exec
        0x7DA8_001D, // v_cmpx_gt_u32 exec, s29, v0
        0xF000_0F08, // image_load v[4:7], v[1:2], s[8:15] dmask:0xf dim:2D
        0x0002_0401,
        0xBEFE_041E, // s_mov_b64 exec, s[30:31]
    ]);
    // Group 4 selects the four V#-on-T# results [v10, v8, v9, v11] into v[4:7].
    w.extend([
        0x7E1A_0205, // v_mov_b32 v13, s5 (group id)
        0x7D84_1A84, // v_cmp_eq_u32 vcc, 4, v13
        0x0208_1504, // v_cndmask_b32 v4, v4, v10, vcc
        0x020A_1105, // v_cndmask_b32 v5, v5, v8, vcc
        0x020C_1306, // v_cndmask_b32 v6, v6, v9, vcc
        0x020E_1707, // v_cndmask_b32 v7, v7, v11, vcc
    ]);

    // Output byte offset = ((group * 32) + v0) * 16.
    w.extend([
        0x8F1D_8505, // s_lshl_b32 s29, s5, 5   (group * 32)
        0x4A06_001D, // v_add_nc_u32 v3, s29, v0
        0x3406_0684, // v_lshlrev_b32 v3, 4, v3
        0xE078_1000, // buffer_store_dwordx4 v[4:7], v3, s[0:3], null offen
        0x7D00_0403,
        0xBF81_0000, // s_endpgm
    ]);

    let code: Vec<u8> = w.iter().flat_map(|word| word.to_le_bytes()).collect();
    let program = gfx10_spv::ir::build(&code, false, 64)?;
    let find_in = |reg: Reg| {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("masked slot guard shader missing input {reg:?}"))
    };
    let io = Io {
        inputs: vec![
            (find_in(Reg::V(0))?, Input::ThreadIdInGroup(0)),
            (find_in(Reg::S(5))?, Input::GroupId(0)),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root_block = RootBlock::layout(&[RootShape::Descriptor, RootShape::Table(1)], false)?;
    let bindings = [
        (0, SgprBinding::Descriptor { field: 0, dword: 0 }),
        (1, SgprBinding::Descriptor { field: 0, dword: 1 }),
        (2, SgprBinding::Descriptor { field: 0, dword: 2 }),
        (3, SgprBinding::Descriptor { field: 0, dword: 3 }),
        (4, SgprBinding::TablePtr32 { field: 1, range: 0 }),
    ];
    let module = emit_compute_root(
        &program,
        &io,
        &root_block,
        &bindings,
        [LANES_PER_GROUP, 1, 1],
        0,
    )?;
    ensure!(
        module.required_subgroup_size.is_none(),
        "masked slot guard shader must stay lane-local, got {:?}",
        module.required_subgroup_size
    );

    // 2x2 RGBA8 texture with 4 distinct texels.
    let texels: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let up_bytes: Vec<u8> = texels.iter().flatten().copied().collect();
    let upload = gpu.create_buffer(
        &BufferDesc::new(
            up_bytes.len() as u64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut m = gpu.map_buffer(upload, 0, up_bytes.len() as u64)?;
        m.write(0, &up_bytes)?;
        gpu.unmap_buffer(m);
    }

    let tex = gpu.create_texture(&TextureDesc::texture_2d(
        2,
        2,
        Format::R8G8B8A8Unorm,
        TextureUsage::SAMPLED,
    ))?;
    let tex_view = gpu.create_texture_view(&TextureViewDesc {
        texture: tex,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    })?;

    let canary_buf = gpu.create_buffer(
        &BufferDesc::new(
            CANARY_BYTES,
            BufferUsage {
                unordered_access: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let canary_bytes: Vec<u8> = [CANARY_WORD; (CANARY_BYTES / 4) as usize]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let mut m = gpu.map_buffer(canary_buf, 0, CANARY_BYTES)?;
        m.write(0, &canary_bytes)?;
        gpu.unmap_buffer(m);
    }

    let out_buf = gpu.create_buffer(&BufferDesc::new(
        OUT_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            ..BufferUsage::NONE
        },
    ))?;
    let readback = gpu.create_buffer(
        &BufferDesc::new(OUT_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    let srv_heap = gpu.create_descriptor_heap(&DescriptorHeapDesc::new(
        DescriptorKind::ShaderResourceView,
        2,
    ))?;
    let out_addr = gpu.buffer_address(out_buf)?;
    let canary_addr = gpu.buffer_address(canary_buf)?;
    gpu.write_descriptors(
        srv_heap,
        0,
        &[
            Descriptor::Texture(tex_view),
            Descriptor::Buffer(BufferView::raw(canary_addr, CANARY_BYTES)),
        ],
    )?;
    gpu.descriptors_written(DescriptorRange::new(srv_heap, 0, 2));

    let ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&[
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParameter::Table {
            shader_register: 0,
            register_space: 0,
            ranges: &ranges,
        },
    ]))?;
    let pipe = gpu.create_compute_pipeline(&ComputePipelineDesc::new(
        sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&module.words),
            "main",
        ),
    ))?;
    let list = gpu.create_command_list(CommandListKind::Compute)?;
    let all_color = SubresourceRange::whole(TextureAspect::Color, 1, 1);

    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(tex, all_color, Common, CopyDest),
            Barrier::buffer(canary_buf, Common, UnorderedAccess),
            Barrier::buffer(out_buf, Common, UnorderedAccess),
            Barrier::buffer(readback, Common, CopyDest),
        ],
    )?;
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: upload,
            buffer_offset: 0,
            row_pitch: 8,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: tex,
                subresource: SubresourceRange {
                    aspect: TextureAspect::Color,
                    base_mip: 0,
                    mip_count: 1,
                    base_layer: 0,
                    layer_count: 1,
                },
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(2, 2),
        },
    )?;
    gpu.barriers(
        list,
        &[Barrier::texture(tex, all_color, CopyDest, ShaderResource)],
    )?;
    gpu.bind_compute_pipeline(list, pipe)?;
    gpu.set_root_descriptor(
        list,
        RootDescriptor {
            parameter: 0,
            address: out_addr,
            size: OUT_BYTES,
        },
    )?;
    gpu.set_descriptor_table(
        list,
        DescriptorTable::new(1, &[DescriptorRange::new(srv_heap, 0, 2)]),
    )?;
    gpu.dispatch(list, DispatchArgs::new(GROUPS, 1, 1))?;
    gpu.barriers(
        list,
        &[Barrier::buffer(out_buf, UnorderedAccess, CopySource)],
    )?;
    gpu.copy_buffer(
        list,
        &BufferCopy::new(BufferRange::new(out_buf, 0, OUT_BYTES), readback, 0),
    )?;
    gpu.end_command_list(list)?;

    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;

    let mut raw = vec![0u8; OUT_BYTES as usize];
    let mut rmap = gpu.map_buffer(readback, 0, OUT_BYTES)?;
    rmap.read(0, &mut raw)?;
    gpu.unmap_buffer(rmap);
    let words: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for group in 0..GROUPS {
        for lane in 0..LANES_PER_GROUP {
            let idx = ((group * LANES_PER_GROUP + lane) * 4) as usize;
            let got = [words[idx], words[idx + 1], words[idx + 2], words[idx + 3]];
            match group {
                0 if lane < 16 => {
                    let x = lane & 1;
                    let y = (lane >> 1) & 1;
                    let want = texels[(y * 2 + x) as usize];
                    for ch in 0..4 {
                        let f = f32::from_bits(got[ch]);
                        let r = (f.clamp(0.0, 1.0) * 255.0).round() as u8;
                        ensure!(
                            r == want[ch],
                            "group 0 active lane {lane} ch {ch}: got {f} ({r}), want {}",
                            want[ch]
                        );
                    }
                }
                0 | 1 => {
                    let sentinel = [0xDEAD_0000, 0xDEAD_0001, 0xDEAD_0002, 0xDEAD_0003];
                    ensure!(
                        got == sentinel,
                        "group {group} off lane {lane}: got {got:#X?}, want sentinel {sentinel:#X?}"
                    );
                }
                2 | 3 | 4 => {
                    ensure!(
                        got == [0; 4],
                        "group {group} guarded lane {lane}: got {got:#X?}, want [0; 4]"
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    gpu.wait_idle()?;
    gpu.destroy_command_list(list);
    gpu.destroy_fence(fence);
    gpu.destroy_compute_pipeline(pipe);
    gpu.destroy_root_signature(sig);
    gpu.destroy_descriptor_heap(srv_heap);
    gpu.destroy_buffer(readback);
    gpu.destroy_buffer(out_buf);
    gpu.destroy_buffer(canary_buf);
    gpu.destroy_texture_view(tex_view);
    gpu.destroy_texture(tex);
    gpu.destroy_buffer(upload);

    Ok("masked slot guard (off-lane + oob + T#/V# mismatch rejected)".to_string())
}
