//! RFC 0007 section 6.6, `gfxstage --masked-sample` (issue #380): an
//! implicit-LOD sample under a narrowed, non-exact EXEC on a real device.
//!
//! The ISA does not define which lanes feed a quad's implicit derivatives
//! when some are EXEC-inactive; section 6.6 records the assumption that
//! inactive lanes in an active quad contribute their current coordinates.
//! This draw validates the lowering under that assumption; the
//! assumption itself is unverified (it rests on the compiler-WQM
//! rationale): in the generated SPIR-V the EXEC-masked lanes are ordinary
//! active Vulkan invocations, the driver derivatives all four lanes, no
//! GFX10 code runs, and the triangle launches no helper invocations. The
//! pixel program computes its coordinates inside a whole-quad bracket,
//! restores EXEC, keeps only the even-x pixels active with a `v_cmpx`, and
//! samples implicitly at `(0.5, px * 0.25)`. The texture coordinate varies
//! only with `px`, so the x-derivative — the whole of the computed LOD —
//! comes entirely from the masked odd lanes' coordinates in the lowering:
//! under the recorded assumption the LOD is 4 and the sample reads mip 1
//! (green). Odd-x pixels are killed and keep the clear value.

use anyhow::{ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{AddressMode, Filter, SamplerDesc};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, StaticSampler,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc, TextureViewDimension,
};
use gantry_host_api::{GpuError, HostGpu};
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{build, Program, Reg};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_fragment_root_with_options, emit_vertex_root, EmitOptions,
    ParamWidths, ReadOnlyResource, RootBlock, RootShape, SgprBinding, SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

use crate::f16io::{exp_inst, vintrp, vop1, DEADLINE_NS, S_ENDPGM};

const SIZE: u32 = 32;
const TEX: u32 = 64;
const PIXEL_BYTES: u32 = 16;
const CLEAR: f32 = -5.0;
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_branch(rel_dwords: i32) -> u32 {
    0xBF82_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_scc0(rel_dwords: i32) -> u32 {
    0xBF84_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E;
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E;
const S_AND_B64_EXEC_EXEC_S12: u32 = 0x87FE_0C7E;

fn code(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn input_of(program: &Program, reg: Reg) -> Result<gfx10_spv::ir::Value> {
    program
        .inputs
        .iter()
        .find(|(x, _)| *x == reg)
        .map(|(_, v)| *v)
        .ok_or_else(|| anyhow::anyhow!("missing program input {reg:?}"))
}

/// The vertex program: `v0`, `v1` the position (row 0), `v2`, `v3` the
/// pixel coordinate (row 1), passed through as parameter 0.
fn compile_vertex_with_dwords(dwords: u32) -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 4, 128), // v_mov_b32 v4, 0.0
        vop1(0x01, 5, 242), // v_mov_b32 v5, 1.0
    ];
    words.extend(exp_inst(12, 0xF, [0, 1, 4, 5], false, false));
    words.extend(exp_inst(32, 0x3, [2, 3, 0, 0], false, true));
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1)?;
    let io = Io {
        inputs: vec![
            (
                input_of(&program, Reg::V(0))?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(1))?,
                Input::Attribute { row: 0, channel: 1 },
            ),
            (
                input_of(&program, Reg::V(2))?,
                Input::Attribute { row: 1, channel: 0 },
            ),
            (
                input_of(&program, Reg::V(3))?,
                Input::Attribute { row: 1, channel: 1 },
            ),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(dwords)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..12)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &bindings,
        VertexOptions::default(),
    )?)
}

fn compile_vertex() -> Result<SpirvModule> {
    compile_vertex_with_dwords(16)
}

/// The pixel program: `px` from the interpolant inside a WQM bracket, the
/// sample coordinates `(0.5, px * 0.25)` written there too, EXEC restored,
/// even-x kept by the compare, then the implicit sample.
fn compile_fragment() -> Result<SpirvModule> {
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),  // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1),  // v_interp_p2_f32 v2, v1, attr0.x
        vop1(0x01, 4, 240),     // v_mov_b32 v4, 0.5
        vop1(0x07, 5, 256 + 2), // v_cvt_u32_f32 v5, v2
        vop2(0x1B, 12, 129, 5), // v_and_b32 v12, 1, v5 (px & 1)
        vop2(0x08, 5, 255, 2),  // v_mul_f32 v5, 0.25, v2
        0.25f32.to_bits(),
        S_AND_B64_EXEC_EXEC_S12,
        vopc(0xD2, 128, 12), // v_cmpx_eq_u32 0, v12: even x stays
    ];
    w.extend([
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0604,
    ]);
    w.extend(exp_inst(0, 0xF, [6, 7, 8, 9], false, true));
    w.push(S_ENDPGM);
    compile_fragment_words(&w)
}

/// Loop-preserved WQM (`#406`): `s_mov` saves entry EXEC, `s_wqm` widens,
/// loop body computes coordinates via `s_load_dword` + SOP in a no-EXEC-phi
/// block, brackets narrowing + implicit `image_sample` with `s_mov` save /
/// restore, and exits via `s_and` restore + export.
fn compile_loop_fragment() -> Result<SpirvModule> {
    let mut w = vec![
        sop1(0x04, 18, 126), // s_mov_b64 s[18:19], exec
        S_WQM_B64_EXEC_EXEC,
        sop1(0x03, 20, 128), // s_mov_b32 s20, 0
        vop1(0x01, 6, 255),
        CLEAR.to_bits(),
        vop1(0x01, 7, 255),
        CLEAR.to_bits(),
        vop1(0x01, 8, 255),
        CLEAR.to_bits(),
        vop1(0x01, 9, 255),
        CLEAR.to_bits(),
    ];
    let header_idx = w.len();
    w.push(0xBF0A_8114); // s_cmp_lt_u32 s20, 1
    let cbranch_idx = w.len();
    w.push(0); // placeholder s_cbranch_scc0 -> exit

    // No-EXEC-phi / no-EXEC-write block: scalar load + SOP + coords.
    w.extend([0xF400_0587, 0xFA00_0000]); // s_load_dword s22, s[14:15], null
    w.push(sop2(0x00, 23, 22, 128)); // s_add_u32 s23, s22, 0
    w.push(vintrp(0, 2, 0, 0, 0)); // v_interp_p1_f32 v2, v0, attr0.x
    w.push(vintrp(1, 2, 0, 0, 1)); // v_interp_p2_f32 v2, v1, attr0.x
    w.push(vop1(0x01, 4, 240)); // v_mov_b32 v4, 0.5
    w.push(vop1(0x07, 5, 256 + 2)); // v_cvt_u32_f32 v5, v2
    w.push(vop2(0x1B, 12, 129, 5)); // v_and_b32 v12, 1, v5
    w.push(vop2(0x08, 5, 23, 2)); // v_mul_f32 v5, s23, v2
    w.push(s_branch(0));

    w.push(S_MOV_B64_S12_EXEC);
    w.push(vopc(0xD2, 128, 12)); // v_cmpx_eq_u32 0, v12: even x stays
    w.extend([0xF080_0F08, 0x0040_0604]);
    w.push(sop1(0x04, 126, 12)); // s_mov_b64 exec, s[12:13]
    w.push(sop2(0x00, 20, 20, 129)); // s_add_u32 s20, s20, 1
    let back_idx = w.len();
    w.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = w.len();
    w[cbranch_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_idx as i32 + 1));

    w.push(sop2(0x0F, 126, 126, 18)); // s_and_b64 exec, exec, s[18:19]
    w.extend(exp_inst(0, 0xF, [6, 7, 8, 9], false, true));
    w.push(S_ENDPGM);
    compile_fragment_words(&w)
}

/// Slice 4 (`#468`): masked implicit `image_sample` with `Input::Position(0)`
/// (`FragCoord.x`), complementary `if/else` diamond inside WQM, `v_cndmask_b32`,
/// and read-only chained `image_sample` (`!has_image_writes`), preserving odd-x `CLEAR`.
/// Mirrored word-for-word in `spirv/tests/maskedsample.rs::demo_slice4_masked_fragment`.
fn compile_slice4_fragment() -> Result<SpirvModule> {
    let w = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        // `v2` = `Input::Position(0)` (`FragCoord.x = x + 0.5`).
        vop1(0x07, 5, 256 + 2),   // v_cvt_u32_f32 v5, v2
        vop2(0x1B, 12, 129, 5),   // v_and_b32 v12, 1, v5 (px & 1)
        0x7D84_1880,              // v_cmp_eq_u32 vcc, 0, v12 (even x -> true)
        sop1(0x24, 14, 106),      // s_and_saveexec_b64 s[14:15], vcc (M1 = even x)
        vop1(0x01, 4, 240),       // v4 = 0.5 (written only on M1 over OpUndef!)
        sop2(0x15, 126, 14, 126), // s_andn2_b64 exec, s[14:15], exec (M2 = odd x)
        vop1(0x01, 4, 240),       // v4 = 0.5 (promotes v4 to FULL!)
        sop1(0x04, 126, 14),      // s_mov_b64 exec, s[14:15] (reopen WqmWide)
        vop2(0x08, 10, 255, 2),   // v10 = 0.25 * v2
        0.25f32.to_bits(),
        vop2(0x01, 5, 256 + 10, 10), // v_cndmask_b32 v5, v10, v10, vcc
        // Chained read-only implicit `image_sample` under WqmWide -> `v10` faithful, fed into `v4`!
        0xF080_0108, // image_sample v10, v[4:5], s[0:7], s[8:11] dmask:0x1 dim:2D
        0x0040_0a04,
        vop2(0x04, 10, 256 + 10, 10), // v_sub_f32 v10, v10, v10 (= 0.0)
        vop2(0x03, 4, 256 + 4, 10),   // v_add_f32 v4, v4, v10 (depends on read-only sample!)
        S_AND_B64_EXEC_EXEC_S12,      // restore entry EXEC
        vopc(0xD2, 128, 12),          // v_cmpx_eq_u32 0, v12 (even x stays -> masked implicit!)
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0604,
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[0],
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[1],
        S_ENDPGM,
    ];
    let program = build(&code(&w), false, 1)?;
    let pos0 = input_of(&program, Reg::V(2))?;
    let io = Io {
        inputs: vec![(pos0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..16)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    Ok(emit_fragment_root(&program, &io, &root, &bindings)?)
}

/// Slice 4 (`#468`): masked `a16` 2D implicit `image_sample` with `v_cvt_f16_f32`
/// `LO` + `HI` packed coordinates (`(0.5, 0.25 * x)`).
/// Mirrored word-for-word in `spirv/tests/maskedsample.rs::demo_slice4_a16_fragment`.
fn compile_slice4_a16_fragment() -> Result<SpirvModule> {
    let w = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 5, 256 + 2), // v_cvt_u32_f32 v5, v2
        vop2(0x1B, 12, 129, 5), // v_and_b32 v12, 1, v5 (px & 1)
        vop1(0x01, 3, 240),     // v3 = 0.5f32
        vop2(0x08, 10, 255, 2), // v10 = 0.25 * px
        0.25f32.to_bits(),
        // Pack `(v3 -> f16 lo, v10 -> f16 hi)` into `v4` via `v_cvt_f16_f32`:
        vop1(0x0A, 4, 256 + 3), // v_cvt_f16_f32 v4, v3 (writes LO)
        0xD58A_4004,            // v_cvt_f16_f32 v4, v10 opsel[3]=1 (writes HI, preserves LO!)
        256 + 10,
        S_AND_B64_EXEC_EXEC_S12,
        vopc(0xD2, 128, 12), // v_cmpx_eq_u32 0, v12 (even x stays)
        0xF080_0F08,         // image_sample v[6:9], v4, s[0:7], s[8:11] dmask:0xf dim:2D a16:1
        0x4040_0604,
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[0],
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[1],
        S_ENDPGM,
    ];
    compile_fragment_words(&w)
}

/// PS-4 (`#506`): early `v_cmpx` discard (`E1`: `x <= 16 && (x & 3) != 2`) ->
/// `Q = s_wqm(E1)` -> `buffer_load_dword` + dependent `image_sample` + `v_add_f32`
/// under `Q` -> restore `E1` + second `v_cmpx` (`even x`) -> `image_sample_b`.
/// Mirrored word-for-word in `spirv/tests/maskedsample.rs::demo_ps4_masked_sample_fragment`.
fn compile_ps4_fragment() -> Result<SpirvModule> {
    let w = [
        sop1(0x04, 20, 126), // s_mov_b64 s[20:21], exec (entry EXEC)
        vop1(0x01, 6, 255),
        CLEAR.to_bits(),
        vop1(0x01, 7, 255),
        CLEAR.to_bits(),
        vop1(0x01, 8, 255),
        CLEAR.to_bits(),
        vop1(0x01, 9, 255),
        CLEAR.to_bits(),
        vop1(0x07, 11, 256 + 2),    // v_cvt_u32_f32 v11, v2 (px)
        vop2(0x1B, 12, 129, 11),    // v_and_b32 v12, 1, v11 (px & 1)
        vop2(0x1B, 13, 131, 11),    // v_and_b32 v13, 3, v11 (px & 3)
        vopc(0x14, 255, 2),         // v_cmpx_gt_f32 17.0, v2 (x <= 16)
        17.0f32.to_bits(),          // literal 17.0
        vopc(0xD5, 130, 13),        // v_cmpx_ne_u32 2, v13 ((x & 3) != 2)
        sop1(0x04, 22, 126),        // s_mov_b64 s[22:23], exec (save E1)
        S_WQM_B64_EXEC_EXEC,        // Q = s_wqm(E1)
        vop1(0x01, 15, 128),        // v_mov_b32 v15, 0
        0xE030_1000,                // buffer_load_dword v14, v15, s[16:19], null offen
        0x7D04_0E0F,                //
        vop1(0x01, 4, 240),         // v_mov_b32 v4, 0.5
        vop2(0x08, 5, 256 + 14, 2), // v_mul_f32 v5, v14, v2 (0.25 * FragCoord.x)
        0xF080_0108,                // image_sample v3, v[4:5], s[0:7], s[8:11] dmask:0x1 dim:2D
        0x0040_0304,                //
        vop2(0x03, 4, 256 + 4, 3),  // v_add_f32 v4, v4, v3 (0.5 + 0.0)
        sop2(0x0F, 126, 126, 22),   // s_and_b64 exec, exec, s[22:23] (restore E1)
        vopc(0xD2, 128, 12),        // v_cmpx_eq_u32 0, v12 (even x stays)
        0xF094_0F08, // image_sample_b v[6:9], v[3:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0603, //
        sop1(0x04, 126, 20), // s_mov_b64 exec, s[20:21] (restore entry EXEC)
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[0],
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[1],
        S_ENDPGM,
    ];
    let program = build(&code(&w), false, 1)?;
    let pos0 = input_of(&program, Reg::V(2))?;
    let io = Io {
        inputs: vec![(pos0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(20)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..20)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    Ok(emit_fragment_root(&program, &io, &root, &bindings)?)
}

/// `#534`: `SampledImagesDisjointFromStorageWrites` with `image_store` (2D
/// `R32Uint` storage image) alongside chained `image_sample` feeding masked
/// implicit `image_sample`. Default `EmitOptions::default()` refuses as
/// `"masked image sample helper lane"`, while opt-in
/// `SampledImagesDisjointFromStorageWrites` emits and runs cleanly.
/// Mirrored word-for-word in `spirv/tests/maskedsample.rs::demo_readonly_sampled_disjoint_fragment`.
fn compile_readonly_disjoint_fragment() -> Result<SpirvModule> {
    let w = [
        sop1(0x04, 28, 126), // s_mov_b64 s[28:29], exec (entry EXEC)
        vop1(0x01, 6, 255),
        CLEAR.to_bits(),
        vop1(0x01, 7, 255),
        CLEAR.to_bits(),
        vop1(0x01, 8, 255),
        CLEAR.to_bits(),
        vop1(0x01, 9, 255),
        CLEAR.to_bits(),
        S_WQM_B64_EXEC_EXEC,
        vop1(0x07, 5, 256 + 2),       // v_cvt_u32_f32 v5, v2 (px)
        vop2(0x1B, 12, 129, 5),       // v_and_b32 v12, 1, v5 (px & 1)
        vop1(0x01, 4, 240),           // v_mov_b32 v4, 0.5
        vop2(0x08, 5, 255, 2),        // v_mul_f32 v5, 0.25, v2
        0.25f32.to_bits(),            //
        0xF080_0108,                  // image_sample v10, v[4:5], s[0:7], s[8:11] dmask:0x1 dim:2D
        0x0040_0a04,                  //
        vop2(0x04, 10, 256 + 10, 10), // v_sub_f32 v10, v10, v10 (= 0.0)
        vop2(0x03, 4, 256 + 4, 10),   // v_add_f32 v4, v4, v10 (= 0.5)
        sop2(0x0F, 126, 126, 28),     // s_and_b64 exec, exec, s[28:29] (restore entry EXEC)
        vopc(0xD2, 128, 12),          // v_cmpx_eq_u32 0, v12 (even x stays)
        vop1(0x01, 13, 129),          // v_mov_b32 v13, 1 (UAV store value)
        vop1(0x07, 14, 256 + 2),      // v_cvt_u32_f32 v14, v2 (px)
        vop1(0x01, 15, 128),          // v_mov_b32 v15, 0 (y = 0)
        0xF020_0108,                  // image_store v13, v[14:15], s[20:27] dmask:0x1 dim:2D
        0x0005_0d0e,                  // rsrc = s[20:27] (20 >> 2 = 5)
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
        0x0040_0604, //
        sop1(0x04, 126, 28), // s_mov_b64 exec, s[28:29] (restore entry EXEC)
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[0],
        exp_inst(0, 0xF, [6, 7, 8, 9], false, true)[1],
        S_ENDPGM,
    ];
    let program = build(&code(&w), false, 1)?;
    let pos0 = input_of(&program, Reg::V(2))?;
    let io = Io {
        inputs: vec![(pos0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(28)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..28)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    match emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        EmitOptions::default(),
    ) {
        Err(ShaderError::Unsupported {
            what: "masked image sample helper lane",
            ..
        }) => {}
        other => anyhow::bail!(
            "readonly-disjoint shader without opt-in must refuse as 'masked image sample helper lane', got {:?}",
            other.map(|m| m.words.len())
        ),
    }
    let opts = EmitOptions::default()
        .with_readonly_resources([ReadOnlyResource::SampledImagesDisjointFromStorageWrites]);
    Ok(emit_fragment_root_with_options(
        &program,
        &io,
        &root,
        &bindings,
        &ParamWidths::default(),
        opts,
    )?)
}

fn compile_fragment_words(w: &[u32]) -> Result<SpirvModule> {
    let program = build(&code(w), false, 1)?;
    let mut inputs = Vec::new();
    for (reg, index) in [(0, 0), (1, 1)] {
        if let Some((_, value)) = program.inputs.iter().find(|(x, _)| *x == Reg::V(reg)) {
            inputs.push((
                *value,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index,
                },
            ));
        }
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(16)], true)?;
    let bindings: Vec<(u8, SgprBinding)> = (0..16)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    Ok(emit_fragment_root(&program, &io, &root, &bindings)?)
}

/// One drawable triangle in pixel coordinates over the 32x32 target.
fn draw_with_dwords(
    host: &VkHost,
    vs: &SpirvModule,
    fs: &SpirvModule,
    expected_slot: Option<u32>,
    sampler_slot: u32,
    sampler_desc: SamplerDesc,
    push_dwords: u32,
) -> Result<Result<Vec<[f32; 4]>, GpuError>> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let all_mips = SubresourceRange::whole(TextureAspect::Color, 2, 1);

    // The sampled texture: mip 0 all red, mip 1 all green.
    let tex = gpu.create_texture(
        &TextureDesc::texture_2d(
            TEX,
            TEX,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        )
        .with_mips(2),
    )?;
    let tex_view = gpu.create_texture_view(&TextureViewDesc {
        texture: tex,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 2,
        base_layer: 0,
        layer_count: 1,
    })?;
    let slot = host.image_slot(tex_view)?;
    ensure!(slot != 0, "image slot 0 is reserved for the sentinel");
    if let Some(expected) = expected_slot {
        ensure!(slot == expected, "image slot {slot}, expected {expected}");
    }
    let make_up = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let red: Vec<u8> = vec![255, 0, 0, 255]
        .into_iter()
        .cycle()
        .take((TEX * TEX * 4) as usize)
        .collect();
    let green: Vec<u8> = vec![0, 255, 0, 255]
        .into_iter()
        .cycle()
        .take(((TEX / 2) * (TEX / 2) * 4) as usize)
        .collect();
    let up0 = make_up(&red)?;
    let up1 = make_up(&green)?;

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: push_dwords,
    }];
    let statics = [StaticSampler {
        shader_register: 0,
        register_space: 0,
        desc: sampler_desc,
    }];
    let sig =
        gpu.create_root_signature(&RootSignatureDesc::new(&params).with_static_samplers(&statics))?;
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
    ];
    let targets = [RenderTargetState::new(format)];
    let pipeline = match gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }) {
        Ok(p) => p,
        Err(e) => {
            gpu.destroy_root_signature(sig);
            gpu.destroy_buffer(up1);
            gpu.destroy_buffer(up0);
            gpu.destroy_texture_view(tex_view);
            gpu.destroy_texture(tex);
            let _ = sampler_slot;
            return Ok(Err(e));
        }
    };

    let mut vbytes = Vec::new();
    for (px, py) in [(0.0f32, 0.0f32), (64.0, 0.0), (0.0, 64.0)] {
        let s = SIZE as f32 / 2.0;
        for f in [px / s - 1.0, py / s - 1.0, px, py] {
            vbytes.extend(f.to_le_bytes());
        }
    }
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }
    let scale_buf = gpu.create_buffer(
        &BufferDesc::new(
            4,
            BufferUsage {
                unordered_access: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(scale_buf, 0, 4)?;
        w.write(0, &0.25f32.to_bits().to_le_bytes())?;
        gpu.unmap_buffer(w);
    }
    let scale_addr = gpu.buffer_address(scale_buf)?;
    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let rt_view = gpu.create_texture_view(&TextureViewDesc::level_zero(rt, format))?;
    let bytes = u64::from(SIZE * SIZE * PIXEL_BYTES);
    let readback = gpu.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                tex,
                all_mips,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                rt,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
        ],
    )?;
    for (mip, buf, side) in [(0u32, up0, TEX), (1u32, up1, TEX / 2)] {
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 0,
                row_pitch: side * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(side, side),
            },
        )?;
    }
    gpu.barriers(
        list,
        &[Barrier::texture(
            tex,
            all_mips,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        )],
    )?;
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, [CLEAR; 4])]),
    )?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    let mut push = vec![0u32; push_dwords as usize];
    push[0] = slot;
    push[3] = 0x9000_0FAC;
    push[8] = sampler_slot;
    push[14] = scale_addr as u32;
    push[15] = (scale_addr >> 32) as u32;
    if push_dwords >= 20 {
        push[16] = scale_addr as u32;
        push[17] = ((scale_addr >> 32) as u32) & 0xFFFF;
        push[18] = 4;
        push[19] = 0;
    }
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 16,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(3))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: PIXEL_BYTES * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rt,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let mut raw = vec![0u8; bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, bytes)?;
        win.read(0, &mut raw)?;
        gpu.unmap_buffer(win);
    }
    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(scale_buf);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    gpu.destroy_buffer(up1);
    gpu.destroy_buffer(up0);
    gpu.destroy_texture_view(tex_view);
    gpu.destroy_texture(tex);
    let pixels = raw
        .chunks_exact(16)
        .map(|p| {
            let f = |i: usize| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
            [f(0), f(4), f(8), f(12)]
        })
        .collect();
    Ok(Ok(pixels))
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let device_index = device.unwrap_or(0);
    let host = VkHost::new(context)?;
    let vs = compile_vertex()?;
    let vs20 = compile_vertex_with_dwords(20)?;
    let vs28 = compile_vertex_with_dwords(28)?;
    let fs = compile_fragment()?;
    let fs_loop = compile_loop_fragment()?;
    let fs_slice4 = compile_slice4_fragment()?;
    let fs_a16 = compile_slice4_a16_fragment()?;
    let fs_ps4 = compile_ps4_fragment()?;
    let fs_ro = compile_readonly_disjoint_fragment()?;
    let sampler_desc = SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    // Reserve the slots the draw binds (the image slot is taken inside the
    // draw, where its view exists; the sampler slot is taken here).
    let sampler_slot = host.acquire_sampler_slot(&sampler_desc)?;
    // The draw creates its texture view first and must find slot 1: slot 0
    // is the host's sentinel, and nothing else has been handed out.
    let check_pixels = |pixels: &[[f32; 4]], label: &str| -> Result<()> {
        let mut even = 0u32;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let p = pixels[(y * SIZE + x) as usize];
                if x % 2 == 1 {
                    ensure!(
                        p == [CLEAR; 4],
                        "{label}: odd-x pixel ({x},{y}) is EXEC-masked and must keep the clear value: {p:?}"
                    );
                } else {
                    even += 1;
                    ensure!(
                        p == GREEN,
                        "{label}: even-x pixel ({x},{y}) read {p:?}, expected mip 1 green {GREEN:?} \
                         (the x-derivative comes only through the masked odd lanes)"
                    );
                }
            }
        }
        ensure!(even == SIZE * SIZE / 2, "{label}: even pixel count {even}");
        Ok(())
    };

    for (label, shader, expected_slot) in [
        ("masked-sample", &fs, Some(1u32)),
        ("masked-sample-loop", &fs_loop, None),
        ("masked-sample-slice4", &fs_slice4, None),
        ("masked-sample-a16", &fs_a16, None),
    ] {
        let result = draw_with_dwords(
            &host,
            &vs,
            shader,
            expected_slot,
            sampler_slot,
            sampler_desc,
            16,
        )?;
        let pixels = match result {
            Ok(p) => p,
            Err(GpuError::Unsupported(what)) => {
                println!(
                    "SKIPPED: masked-sample: the device lacks {what} (device {device_index}: {device_name})"
                );
                host.release_sampler_slot(sampler_slot);
                drop(host);
                ensure!(validation_errors() == 0, "validation errors");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        check_pixels(&pixels, label)?;
    }

    let ps4_result = draw_with_dwords(&host, &vs20, &fs_ps4, None, sampler_slot, sampler_desc, 20)?;
    let ps4_pixels = match ps4_result {
        Ok(p) => p,
        Err(GpuError::Unsupported(what)) => {
            println!(
                "SKIPPED: masked-sample-ps4: the device lacks {what} (device {device_index}: {device_name})"
            );
            host.release_sampler_slot(sampler_slot);
            drop(host);
            ensure!(validation_errors() == 0, "validation errors");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let mut ps4_live = 0u32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let p = ps4_pixels[(y * SIZE + x) as usize];
            if x < 17 && (x & 3) == 0 {
                ps4_live += 1;
                ensure!(
                    p == GREEN,
                    "masked-sample-ps4: live pixel ({x},{y}) read {p:?}, expected mip 1 green {GREEN:?}"
                );
            } else {
                ensure!(
                    p == [CLEAR; 4],
                    "masked-sample-ps4: masked pixel ({x},{y}) must keep clear value: {p:?}"
                );
            }
        }
    }
    ensure!(
        ps4_live == 5 * SIZE,
        "masked-sample-ps4: live pixel count {ps4_live}"
    );

    let (ro_pixels, ro_uav) = match draw_readonly_disjoint(
        &host,
        &vs28,
        &fs_ro,
        sampler_slot,
        sampler_desc,
    )? {
        Ok(res) => res,
        Err(GpuError::Unsupported(what)) => {
            println!(
                "SKIPPED: masked-sample-readonly: the device lacks {what} (device {device_index}: {device_name})"
            );
            host.release_sampler_slot(sampler_slot);
            drop(host);
            ensure!(validation_errors() == 0, "validation errors");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    check_pixels(&ro_pixels, "masked-sample-readonly")?;
    for x in 0..SIZE as usize {
        let want_uav = if x % 2 == 0 { 1u32 } else { 0u32 };
        ensure!(
            ro_uav[x] == want_uav,
            "masked-sample-readonly: uav[{x}, 0] got {}, expected {want_uav}",
            ro_uav[x]
        );
    }

    host.release_sampler_slot(sampler_slot);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | 5x{} even-x + {} PS-4 early-discard quad-WQM pixels read mip 1 (green) through derivatives over EXEC-masked lanes, masked pixels kept the clear value: masked implicit sample + loop WQM (#406) + Slice 4 (#468) + PS-4 (#506) + SampledImagesDisjointFromStorageWrites (#534) PASS",
        SIZE * SIZE / 2,
        ps4_live,
    );
    Ok(())
}

fn draw_readonly_disjoint(
    host: &VkHost,
    vs: &SpirvModule,
    fs: &SpirvModule,
    sampler_slot: u32,
    sampler_desc: SamplerDesc,
) -> Result<Result<(Vec<[f32; 4]>, Vec<u32>), GpuError>> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let all_mips = SubresourceRange::whole(TextureAspect::Color, 2, 1);

    let tex = gpu.create_texture(
        &TextureDesc::texture_2d(
            TEX,
            TEX,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        )
        .with_mips(2),
    )?;
    let tex_view = gpu.create_texture_view(&TextureViewDesc {
        texture: tex,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 2,
        base_layer: 0,
        layer_count: 1,
    })?;
    let slot = host.image_slot(tex_view)?;

    let uav_tex = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        1,
        Format::R32Uint,
        TextureUsage {
            unordered_access: true,
            copy_dest: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let uav_view =
        gpu.create_texture_view(&TextureViewDesc::level_zero(uav_tex, Format::R32Uint))?;
    let uav_slot = host.storage_image_slot(uav_view)?;

    let make_up = |bytes: &[u8]| -> Result<gantry_host_api::BufferId> {
        let buf = gpu.create_buffer(
            &BufferDesc::new(
                bytes.len() as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )?;
        let mut w = gpu.map_buffer(buf, 0, bytes.len() as u64)?;
        w.write(0, bytes)?;
        gpu.unmap_buffer(w);
        Ok(buf)
    };
    let red: Vec<u8> = vec![255, 0, 0, 255]
        .into_iter()
        .cycle()
        .take((TEX * TEX * 4) as usize)
        .collect();
    let green: Vec<u8> = vec![0, 255, 0, 255]
        .into_iter()
        .cycle()
        .take(((TEX / 2) * (TEX / 2) * 4) as usize)
        .collect();
    let zeros = vec![0u8; (SIZE * 4) as usize];
    let up0 = make_up(&red)?;
    let up1 = make_up(&green)?;
    let up_uav = make_up(&zeros)?;

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 28,
    }];
    let statics = [StaticSampler {
        shader_register: 0,
        register_space: 0,
        desc: sampler_desc,
    }];
    let sig =
        gpu.create_root_signature(&RootSignatureDesc::new(&params).with_static_samplers(&statics))?;
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
    ];
    let targets = [RenderTargetState::new(format)];
    let pipeline = match gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&fs.words), "main"),
        vertices: &elements,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }) {
        Ok(p) => p,
        Err(e) => {
            gpu.destroy_root_signature(sig);
            gpu.destroy_buffer(up_uav);
            gpu.destroy_buffer(up1);
            gpu.destroy_buffer(up0);
            gpu.destroy_texture_view(uav_view);
            gpu.destroy_texture(uav_tex);
            gpu.destroy_texture_view(tex_view);
            gpu.destroy_texture(tex);
            return Ok(Err(e));
        }
    };

    let mut vbytes = Vec::new();
    for (px, py) in [(0.0f32, 0.0f32), (64.0, 0.0), (0.0, 64.0)] {
        let s = SIZE as f32 / 2.0;
        for f in [px / s - 1.0, py / s - 1.0, px, py] {
            vbytes.extend(f.to_le_bytes());
        }
    }
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }
    let rt = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let rt_view = gpu.create_texture_view(&TextureViewDesc::level_zero(rt, format))?;
    let bytes = u64::from(SIZE * SIZE * PIXEL_BYTES);
    let readback = gpu.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let uav_readback = gpu.create_buffer(
        &BufferDesc::new(u64::from(SIZE * 4), BufferUsage::STAGING)
            .in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                tex,
                all_mips,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                uav_tex,
                colour,
                ResourceState::Common,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                rt,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            ),
        ],
    )?;
    for (mip, buf, side) in [(0u32, up0, TEX), (1u32, up1, TEX / 2)] {
        gpu.copy_buffer_to_texture(
            list,
            &BufferTextureCopy {
                buffer: buf,
                buffer_offset: 0,
                row_pitch: side * 4,
                slice_pitch: 0,
                texture: TextureSubresource {
                    texture: tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    },
                    offset: Offset3::new(0, 0, 0),
                },
                extent: Extent3::texture_2d(side, side),
            },
        )?;
    }
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_uav,
            buffer_offset: 0,
            row_pitch: SIZE * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: uav_tex,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, 1),
        },
    )?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                tex,
                all_mips,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                uav_tex,
                colour,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            ),
        ],
    )?;
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(rt_view, [CLEAR; 4])]),
    )?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    let mut push = [0u32; 28];
    push[0] = slot;
    push[3] = 0x9000_0FAC;
    push[8] = sampler_slot;
    push[20] = uav_slot;
    push[23] = 0x9000_0FAC;
    gpu.set_root_constants(list, RootConstants::new(0, &push))?;
    gpu.set_vertex_buffers(
        list,
        0,
        &[VertexBufferView {
            buffer: vbuf,
            offset: 0,
            stride: 16,
            size: vbytes.len() as u64,
        }],
    )?;
    gpu.draw(list, DrawArgs::new(3))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                rt,
                colour,
                ResourceState::RenderTarget,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                uav_tex,
                colour,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            ),
            Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
            Barrier::buffer(uav_readback, ResourceState::Common, ResourceState::CopyDest),
        ],
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: readback,
            buffer_offset: 0,
            row_pitch: PIXEL_BYTES * SIZE,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: rt,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, SIZE),
        },
    )?;
    gpu.copy_texture_to_buffer(
        list,
        &BufferTextureCopy {
            buffer: uav_readback,
            buffer_offset: 0,
            row_pitch: SIZE * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: uav_tex,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(SIZE, 1),
        },
    )?;
    gpu.end_command_list(list)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let mut raw = vec![0u8; bytes as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, bytes)?;
        win.read(0, &mut raw)?;
        gpu.unmap_buffer(win);
    }
    let mut uav_raw = vec![0u8; (SIZE * 4) as usize];
    {
        let mut win = gpu.map_buffer(uav_readback, 0, u64::from(SIZE * 4))?;
        win.read(0, &mut uav_raw)?;
        gpu.unmap_buffer(win);
    }
    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(uav_readback);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    gpu.destroy_buffer(up_uav);
    gpu.destroy_buffer(up1);
    gpu.destroy_buffer(up0);
    gpu.destroy_texture_view(uav_view);
    gpu.destroy_texture(uav_tex);
    gpu.destroy_texture_view(tex_view);
    gpu.destroy_texture(tex);
    let pixels = raw
        .chunks_exact(16)
        .map(|p| {
            let f = |i: usize| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
            [f(0), f(4), f(8), f(12)]
        })
        .collect();
    let uav = uav_raw
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    Ok(Ok((pixels, uav)))
}
