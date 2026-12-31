//! RFC 0007 section 6.5, `gfxstage --dpp-pixel`: a DPP `fi = 1` in the pixel
//! stage (issue #338).
//!
//! The pixel stage has no whole waves: a wave holds the quads the rasteriser
//! launched and nothing else, so a DPP source lane can be a helper lane of a
//! quad, a lane that EXEC has switched off, or a lane that was never launched.
//! The ISA gives `fi = 1` a defined value for the first two (the lane's
//! register: what the program wrote while EXEC enabled the lane) and none for
//! the third. The translator reads a `quad_perm` with quad operations, which
//! include helper lanes, and every other control with
//! `OpGroupNonUniformShuffle`, treating a lane the subgroup does not hold as out
//! of bounds so `bound_ctrl` decides what the destination keeps. Two draws
//! prove it, and none asserts a value the console leaves undefined; the
//! cross-quad Fragment read that used to be draw 3 is a refusal check now.
//!
//! **Draw 1, a source lane that EXEC has switched off.** A 32x32 target is
//! covered by one triangle; every pixel computes `val = y * 32 + x` as a float
//! from an interpolated pixel coordinate inside a WQM bracket (so a helper
//! lane holds it on the console too), restores EXEC, then `v_cmpx_eq_u32`
//! keeps only the even-x pixels. The odd-x pixels are killed (they stay lanes
//! of their quad). Every even-x pixel then reads lanes EXEC has disabled:
//!
//! ```text
//!   r = v_mov_b32_dpp val quad_perm:[3,2,1,0] fi:1 bound_ctrl:0   lane 3 - lane
//!   g = v_mov_b32_dpp val quad_perm:[3,2,1,0] fi:0 bound_ctrl:0   old 7.0
//!   b = v_mov_b32_dpp 1.0 quad_perm:[1,1,1,1] fi:1 bound_ctrl:1   quad lane 1
//!   a = v_mov_b32_dpp val quad_perm:[1,1,1,1] fi:1 bound_ctrl:0   quad lane 1
//! ```
//!
//! `r` is exactly the value of the quad's mirrored pixel (a non-uniform
//! `quad_perm`, so the place-in-quad select runs on the device) and `g` is 7.0
//! everywhere (`fi = 0` does not fetch a disabled lane and keeps the old
//! value). `a` is the value of quad lane 1 (the odd pixel of the top row of
//! the quad, switched off for even-x readers) and `b` reads that lane's 1.0
//! exactly.
//!
//! **Draw 2, a helper lane.** A triangle that covers the centre of exactly one
//! pixel launches one quad, so a wave of four lanes (a device may also put the
//! next quad in the subgroup). The program computes `val` inside a WQM bracket,
//! so the three helper lanes of the quad hold it on the console too, then
//! restores EXEC and reads:
//!
//! ```text
//!   r = v_mov_b32_dpp val quad_perm:[1,1,1,1] fi:1 bound_ctrl:0   lane 1 of the quad
//! ```
//!
//! Lane 1 of the quad is a helper lane (the lone pixel covers one of four), and
//! its value is read exactly.
//!
//! **The lane that was never launched is a refusal now.** The same lone
//! triangle with `row_shl:4 fi:1` reads and no WQM bracket refuses as
//! `dpp helper lane` under the minimal rule (a Fragment cross-quad `fi = 1`
//! read always refuses); `check_refusals` asserts it device-free.
//!
//! The refusals are device-free: a pixel program that can enable an unlaunched
//! lane (`s_not_b64 exec, exec`) before a `row_shl` with `fi = 1` is refused as
//! `dpp unlaunched lane`, the same read after `s_wqm_b64` as `dpp helper lane`,
//! and so is a `quad_perm` whose source was written only under the entry mask
//! (its last write is not under a WqmWide EXEC from exact operands).
//! `spirv/tests/dpp_partial.rs` in
//! `gfx10-spv` runs the programs word for word on an interpreter with real
//! partial subgroups.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{AddressMode, Filter, SamplerDesc};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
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
    ParamWidths, RootBlock, RootShape, SgprBinding, SpirvModule, VertexOptions,
};
use gfx10_spv::ShaderError;

use crate::f16io::{exp_inst, vintrp, vop1, DEADLINE_NS, S_ENDPGM};

/// The target is 32x32 and every pixel is four f32.
pub(crate) const SIZE: u32 = 32;
const PIXEL_BYTES: u32 = 16;
/// What a target holds where nothing was written.
const CLEAR: f32 = -5.0;
/// The destination's old value in the programs' `bound_ctrl:0` forms.
pub(crate) const OLD: f32 = 9.0;
/// The old value of the `fi = 0` form of draw 1.
pub(crate) const OLD_FI_ZERO: f32 = 7.0;
/// The pixel of draw 2's single-pixel triangle.
pub(crate) const LONE: (u32, u32) = (13, 9);
/// The pixel of draw 3's single-pixel right-triangle (quad lane 0; lanes 1..3 are helpers).
const RIGHT_TRIANGLE_PIXEL: (u32, u32) = (12, 8);
const LOAD_SENTINEL: f32 = 42.0;

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

/// The DPP word that follows a VOP1/VOP2 whose `src0` is 0xFA.
pub(crate) const fn dpp(ctrl: u32, bound_ctrl: bool, fi: bool, src: u32) -> u32 {
    0xFF << 24 | (bound_ctrl as u32) << 19 | (fi as u32) << 18 | ctrl << 8 | src
}

/// `v_mov_b32_dpp v<vdst>, v<src>`.
const fn mov_dpp(vdst: u32) -> u32 {
    vop1(0x01, vdst, 0xFA)
}

const QUAD_LANE_1: u32 = 0x055;
const QUAD_MIRROR: u32 = 0x01B; // quad_perm:[3,2,1,0]
const ROW_SHL_1: u32 = 0x101;
const ROW_SHL_4: u32 = 0x104;
const S_NOT_B64_EXEC_EXEC: u32 = 0xBEFE_087E; // s_not_b64 exec, exec
const S_WQM_B64_EXEC_EXEC: u32 = 0xBEFE_0A7E; // s_wqm_b64 exec, exec
const S_MOV_B64_S12_EXEC: u32 = 0xBE8C_047E; // s_mov_b64 s[12:13], exec
const S_MOV_B64_EXEC_S12: u32 = 0xBEFE_040C; // s_mov_b64 exec, s[12:13]
const S_MOV_B64_S14_EXEC: u32 = 0xBE8E_047E; // s_mov_b64 s[14:15], exec
const S_MOV_B64_EXEC_S14: u32 = 0xBEFE_040E; // s_mov_b64 exec, s[14:15]
const S_AND_B64_EXEC_EXEC_S12: u32 = 0x87FE_0C7E; // s_and_b64 exec, exec, s[12:13]

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_cbranch_execz(rel_dwords: i32) -> u32 {
    0xBF88_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_execnz(rel_dwords: i32) -> u32 {
    0xBF89_0000 | ((rel_dwords as u32) & 0xFFFF)
}

/// `v_interp_p1ll_f16 v<vdst>, v<vi>, attr<attr>.<chan>[.word]`.
const fn p1ll_f16(vdst: u32, attr: u32, chan: u32, word: u32, vi: u32) -> [u32; 2] {
    [
        0xD742_0000 | vdst,
        (attr | (chan << 6) | (word << 8)) | ((256 + vi) << 9),
    ]
}

/// `v_interp_p2_f16 v<vdst>, v<vj>, attr<attr>.<chan>[.word], v<vp1> [op_sel:[0,0,0,high]]`.
const fn p2_f16(
    vdst: u32,
    attr: u32,
    chan: u32,
    word: u32,
    vj: u32,
    vp1: u32,
    high: bool,
) -> [u32; 2] {
    [
        0xD75A_0000 | ((high as u32) << 14) | vdst,
        (attr | (chan << 6) | (word << 8)) | ((256 + vj) << 9) | ((256 + vp1) << 18),
    ]
}

fn code(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The vertex program: `v0`, `v1` the position (row 0), `v2`, `v3` the pixel
/// coordinate (row 1), passed through as parameter 0.
fn compile_vertex_with(root: &RootBlock) -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 4, 128), // v_mov_b32 v4, 0.0
        vop1(0x01, 5, 242), // v_mov_b32 v5, 1.0
    ];
    words.extend(exp_inst(12, 0xF, [0, 1, 4, 5], false, false));
    words.extend(exp_inst(32, 0x3, [2, 3, 0, 0], false, true));
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1)?;
    let input = |r: u8| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing program input v{r}"))
    };
    let io = Io {
        inputs: vec![
            (input(0)?, Input::Attribute { row: 0, channel: 0 }),
            (input(1)?, Input::Attribute { row: 0, channel: 1 }),
            (input(2)?, Input::Attribute { row: 1, channel: 0 }),
            (input(3)?, Input::Attribute { row: 1, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    Ok(emit_vertex_root(
        &program,
        &io,
        root,
        &[],
        VertexOptions::default(),
    )?)
}

fn compile_vertex() -> Result<SpirvModule> {
    let root = RootBlock::layout(&[], false)?;
    compile_vertex_with(&root)
}

/// `v6 = float(y * 32 + x)` from the interpolated pixel coordinate, and the
/// constants the DPP forms need: `v7`, `v8`, `v9`, `v10` the old values, `v11`
/// 1.0 for the existence probe.
fn prologue(old: [f32; 4]) -> Vec<u32> {
    let mut w = vec![
        vintrp(0, 2, 0, 0, 0), // v2 = x + 0.5 (attr0.x)
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0), // v3 = y + 0.5 (attr0.y)
        vintrp(1, 3, 0, 1, 1),
        vop1(0x07, 4, 256 + 2),    // v_cvt_u32_f32 v4, v2
        vop1(0x07, 5, 256 + 3),    // v_cvt_u32_f32 v5, v3
        vop2(0x1A, 5, 133, 5),     // v_lshlrev_b32 v5, 5, v5
        vop2(0x1C, 6, 256 + 5, 4), // v_or_b32 v6, v5, v4
        vop1(0x06, 6, 256 + 6),    // v_cvt_f32_u32 v6, v6
        vop1(0x01, 11, 242),       // v_mov_b32 v11, 1.0
    ];
    for (i, f) in old.into_iter().enumerate() {
        w.extend([vop1(0x01, 7 + i as u32, 255), f.to_bits()]);
    }
    w
}

/// Draw 1's pixel program: `val` computed inside a WQM bracket, EXEC
/// restored, then the even-x `v_cmpx` and the quad reads.
fn masked_source_words() -> Vec<u32> {
    let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
    w.extend(prologue([OLD, OLD_FI_ZERO, 0.0, OLD]));
    w.push(S_AND_B64_EXEC_EXEC_S12);
    w.extend([
        vop2(0x1B, 12, 129, 4), // v_and_b32 v12, 1, v4
        vopc(0xD2, 128, 12),    // v_cmpx_eq_u32 0, v12: even x stays
        mov_dpp(7),             // r: the mirrored lane, fi:1 bound_ctrl:0
        dpp(QUAD_MIRROR, false, true, 6),
        mov_dpp(8), // g: the mirrored lane, fi:0 bound_ctrl:0
        dpp(QUAD_MIRROR, false, false, 6),
        mov_dpp(9), // b: quad lane + 1 of 1.0, fi:1 bound_ctrl:1
        dpp(QUAD_LANE_1, true, true, 11),
        mov_dpp(10), // a: quad lane + 1 of val, fi:1 bound_ctrl:0
        dpp(QUAD_LANE_1, false, true, 6),
    ]);
    w.extend(exp_inst(0, 0xF, [7, 8, 9, 10], false, true));
    w
}

/// Draw 2's pixel program: `val` and the constants are written under the
/// widened EXEC of a WQM bracket, so a helper lane holds them, and the read
/// follows the restored mask. Only the `quad_perm` read is here: a cross-quad
/// read in a program that uses `s_wqm` is refused as `dpp helper lane`.
fn lone_quad_words() -> Vec<u32> {
    let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
    w.extend(prologue([OLD, 0.0, OLD, OLD]));
    w.push(S_AND_B64_EXEC_EXEC_S12);
    w.extend([
        mov_dpp(7), // r: quad lane 1, fi:1 bound_ctrl:0
        dpp(QUAD_LANE_1, false, true, 6),
    ]);
    w.extend(exp_inst(0, 0xF, [7, 8, 9, 10], false, true));
    w
}

/// Draw 3's pixel program (1-pixel right-triangle at `(12, 8)`):
/// 1. Entry-EXEC `global_load_dword` with `v[14:15]` written under entry EXEC
///    (holding `s[0:1]` on covered lane 0 and uninitialized on helpers 1..3 ->
///    zero GPU/VM fault!).
/// 2. WQM `s_cbranch_execz` where ONLY helper lane 1 (`(13, 8)`) satisfies
///    `px == 13 && py == 8` (`wqm(E) & P`): with `quad_any`, the branch enters,
///    helper lane 1 computes `v6 = 100.0 + v2` (`113.5`), and covered lane 0
///    reads it via `fi:1 quad_perm:[1,1,1,1]`.
/// Mirrored word-for-word in `spirv/tests/efem.rs::demo_lone_right_triangle_words`.
fn lone_right_triangle_words() -> Vec<u32> {
    let mut w = vec![
        vop1(0x01, 14, 0),
        vop1(0x01, 15, 1),
        0xDC30_8000,
        0x107D_000E,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        S_MOV_B64_S14_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),
        vop1(0x07, 4, 256 + 2),
        vop1(0x07, 5, 256 + 3),
        vop1(0x01, 6, 255),
        111.0f32.to_bits(),
        vop1(0x01, 7, 255),
        OLD.to_bits(),
        vop2(0x1D, 12, 128 + 13, 4),
        vop2(0x1D, 13, 128 + 8, 5),
        vop2(0x1C, 12, 256 + 12, 13),
        vopc(0xD2, 128, 12),
        s_cbranch_execz(3),
        S_MOV_B64_EXEC_S14,
        vop2(0x03, 6, 255, 2),
        100.0f32.to_bits(),
        S_MOV_B64_EXEC_S12,
        mov_dpp(7),
        dpp(QUAD_LANE_1, false, true, 6),
    ];
    w.extend(exp_inst(0, 0xF, [7, 16, 2, 3], false, true));
    w
}

/// Draw 4 (#468): 1-pixel right-triangle proving coupled Slice 4 expansions:
/// - #1: complementary `if/else` diamond inside WQM (`s_and_saveexec` / `s_andn2`)
/// - #2: `v_cndmask_b32` reading `HelperOff` compare `vcc` (`helper_faithful_mask`)
/// - #3: `v_interp_p2_f16` (`LO` + `HI`) -> `v_cvt_f32_f16` (`opsel=0` / `opsel=1`)
/// - #5: `fi = 1` `row_xmask:1`, `fi = 1` quad-local DPP8 (`[1,0,3,2,5,4,7,6]`),
///   and quad-mode `ds_swizzle_b32` (`0x8055`).
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_slice4_ops_words`.
fn slice4_ops_words() -> Vec<u32> {
    let mut w = vec![S_MOV_B64_S12_EXEC, S_WQM_B64_EXEC_EXEC];
    // #3 f16 LO + HI -> FULL: v_interp_p1ll_f16 -> p2(LO) -> p2(HI), then v_cvt_f32_f16
    w.extend(p1ll_f16(6, 0, 0, 0, 0));
    w.extend(p1ll_f16(18, 0, 0, 1, 0));
    w.extend(p2_f16(6, 0, 0, 0, 1, 6, false));
    w.extend(p2_f16(6, 0, 0, 1, 1, 18, true));
    w.extend([
        vop1(0x0B, 2, 256 + 6), // v2 = v_cvt_f32_f16 v6.lo (12.5 on 0,2; 13.5 on 1,3)
        0xD58B_0808,            // v8 = v_cvt_f32_f16 v6 opsel[0]=1 (8.5 on 0,1)
        256 + 6,
        vop2(0x03, 7, 256 + 2, 8), // v7 = v2 + v8 (21.0 on 0, 22.0 on 1)
        vop1(0x01, 3, 255),        // v3 = 10.0
        10.0f32.to_bits(),
        sop1(0x24, 14, 12), // s_and_saveexec_b64 s[14:15], s[12:13] -> HelperOff
        vop1(0x01, 3, 255), // v3 = 20.0 on lane 0, keeps 10.0 on helpers
        20.0f32.to_bits(),
        vopc(0x04, 255, 3), // v_cmp_gt_f32 vcc, 15.0, v3 (false on lane 0 & helpers!)
        15.0f32.to_bits(),
        S_MOV_B64_EXEC_S14,  // reopen WqmWide
        sop1(0x04, 16, 106), // s_mov_b64 s[16:17], vcc (saved HelperOff compare mask)
        vopc(0x04, 255, 2),  // v_cmp_gt_f32 vcc, 13.0, v2 (true on lanes 0,2; false on 1,3)
        13.0f32.to_bits(),
        sop1(0x24, 14, 106), // s_and_saveexec_b64 s[14:15], vcc (M1 = {0, 2})
        vop1(0x01, 4, 255),  // v4 = 66.0 (on M1, over OpUndef!)
        66.0f32.to_bits(),
        sop2(0x15, 126, 14, 126), // s_andn2_b64 exec, s[14:15], exec (M2 = {1, 3})
        vop1(0x01, 4, 255),       // v4 = 55.0 (promotes v4 to FULL!)
        55.0f32.to_bits(),
        S_MOV_B64_EXEC_S14, // reopen WqmWide
        // `v5 = v_cndmask_b32(v4, v3, vcc)` -> lane 0 (vcc=1): v3=20.0, lane 1 (vcc=0): v4=55.0
        vop2(0x01, 5, 256 + 4, 3),
        // `v12 = v_cndmask_b32_e64 v3, v4, s[16:17]` (HelperOff mask s[16:17], false everywhere -> lane 0=20, lane 1=10!)
        0xD501_000C,
        (256 + 3) | ((256 + 4) << 9) | (16 << 18),
        // #5 quad-mode ds_swizzle_b32 v11, v4 offset:0x8055 (quad_perm:[1,1,1,1] under WqmWide -> 55.0!)
        0xD8D4_8055,
        (11 << 24) | 4,
        S_MOV_B64_EXEC_S12, // restore HelperOff
        // R: fi:1 row_xmask:1 reading lane 1 of v5 (`55.0`)
        mov_dpp(9),
        dpp(0x161, false, true, 5),
        // G: fi:1 quad DPP8 [1,0,3,2,5,4,7,6] reading lane 1 of v7 (`22.0`)
        vop1(0x01, 10, 0xEA),
        7 | ((0o6745_2301u32) << 8),
        // A: fi:1 quad_perm:[1,1,1,1] reading lane 1 of v12 (`10.0` from HelperOff v_cndmask!)
        mov_dpp(13),
        dpp(QUAD_LANE_1, false, true, 12),
    ]);
    w.extend(exp_inst(0, 0xF, [9, 10, 11, 13], false, true));
    w
}

/// Vertex shader for Draw 5 with sloped `gl_Position.z = (px - 12.0) * 0.25` (`w = 1.0`).
fn compile_vertex_sloped_z() -> Result<SpirvModule> {
    let mut words = vec![
        0x0608_04FF, // v_add_f32 v4, -12.0, v2
        (-12.0f32).to_bits(),
        vop2(0x08, 4, 255, 4), // v_mul_f32 v4, 0.25, v4
        0.25f32.to_bits(),
        vop1(0x01, 5, 242), // v_mov_b32 v5, 1.0
    ];
    words.extend(exp_inst(12, 0xF, [0, 1, 4, 5], false, false));
    words.extend(exp_inst(32, 0x3, [2, 3, 0, 0], false, true));
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1)?;
    let input = |r: u8| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow!("missing vertex input v{r}"))
    };
    let io = Io {
        inputs: vec![
            (input(0)?, Input::Attribute { row: 0, channel: 0 }),
            (input(1)?, Input::Attribute { row: 0, channel: 1 }),
            (input(2)?, Input::Attribute { row: 1, channel: 0 }),
            (input(3)?, Input::Attribute { row: 1, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false)?;
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
    )?)
}

/// Draw 5 (#468): empirical 1-pixel check of `Input::Position(0,2,3)`,
/// `Input::FrontFace`, and opt-in `BaryCoordKHR` (`with_raw_barycentrics(true)`)
/// on helper lane 1 of `right_triangle()` `(12, 8)`.
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_slice4_inputs_words`.
fn slice4_inputs_words() -> Vec<u32> {
    let mut w = vec![
        // r = helper(Position(0) / FragCoord.x) -> 13.5
        mov_dpp(10),
        dpp(QUAD_LANE_1, false, true, 2),
        // g = helper(Position(2) / FragCoord.z) -> 0.375
        mov_dpp(11),
        dpp(QUAD_LANE_1, false, true, 3),
        // b = 10.0 * ((own FrontFace == helper FrontFace) ? 1 : 0) + helper(Position(3) / FragCoord.w) -> 11.0
        mov_dpp(12),
        dpp(QUAD_LANE_1, false, true, 4), // helper FrontFace (-1 or 0)
        vopc(0xC2, 256 + 4, 12),          // v_cmp_eq_u32 vcc, v4, v12 (own == helper)
        vop1(0x01, 14, 255),              // v14 = 10.0
        10.0f32.to_bits(),
        vop2(0x01, 13, 128, 14), // v_cndmask_b32 v13, 0, v14, vcc
        mov_dpp(15),
        dpp(QUAD_LANE_1, false, true, 6), // helper FragCoord.w (1.0)
        vop2(0x03, 13, 256 + 13, 15),     // b = 10.0 + 1.0 = 11.0
        // a = helper(opt-in BaryCoordKHR.y = v0) -> (13.5 - 12.1) / 0.85 = 1.6470588
        mov_dpp(14),
        dpp(QUAD_LANE_1, false, true, 0),
    ];
    w.extend(exp_inst(0, 0xF, [10, 11, 13, 14], false, true));
    w
}

fn emit_pixel_inputs(words: &[u32]) -> Result<SpirvModule, ShaderError> {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1).expect("hand-encoded program");
    let mut inputs = Vec::new();
    for (reg, input) in [
        (
            0,
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 0,
            },
        ),
        (
            1,
            Input::Barycentric {
                kind: Barycentric::PerspectiveCenter,
                index: 1,
            },
        ),
        (2, Input::Position(0)),
        (3, Input::Position(2)),
        (4, Input::FrontFace),
        (6, Input::Position(3)),
    ] {
        if let Some(&(_, v)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            inputs.push((v, input));
        }
    }
    let io = Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[], false).expect("empty root");
    let widths = ParamWidths::default().with_raw_barycentrics(true);
    emit_fragment_root_with_options(&program, &io, &root, &[], &widths, EmitOptions::default())
}

/// Draw 6 (#345, #469): 1-pixel right-triangle at `(12, 8)` proving quad-local
/// `fi = 0` DPP inside WQM via `OpGroupNonUniformQuadBroadcast` on both `src0`
/// and `exec_lane` (zero Ballot, zero Shuffle, `required_subgroup_size == None`):
/// - R: `quad_perm:[1,1,1,1] fi:0 bc:0` under `WqmWide` -> reads helper lane 1 (`13.5`)
/// - G: `v_add_f32_dpp row_xmask:1 fi:0 bc:1` over `OpUndef` under `WqmWide` -> `113.5`
/// - B: `dpp8:[1,0,3,2,7,6,5,4]` (`0xE9`, `fi:0`) under `WqmWide` -> `13.5`
/// - A: narrowed WQM (`px == 12`) `quad_perm:[1,1,1,1] fi:0 bc:0` -> helper lane 1
///   is masked off in `exec_lane`, so covered lane 0 keeps `77.0`.
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_fi0_wqm_words`.
fn fi0_wqm_words() -> Vec<u32> {
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(0x07, 4, 256 + 2),
        vop1(0x01, 3, 255),
        100.0f32.to_bits(),
        vop1(0x01, 7, 255),
        OLD.to_bits(),
        vop1(0x01, 9, 255),
        OLD.to_bits(),
        vop1(0x01, 10, 255),
        77.0f32.to_bits(),
        mov_dpp(7),
        dpp(QUAD_LANE_1, false, false, 2),
        vop2(0x03, 8, 0xFA, 3),
        dpp(0x161, true, false, 2),
        vop1(0x01, 9, 0xE9),
        2 | ((0o6745_2301u32) << 8),
        vopc(0xC2, 128 + 12, 4), // v_cmp_eq_u32 vcc, 12, v4 (true on 0,2; false on helper 1,3)
        sop1(0x24, 14, 106),     // s_and_saveexec_b64 s[14:15], vcc -> narrowed WQM {0, 2}
        mov_dpp(10),
        dpp(QUAD_LANE_1, false, false, 2), // helper lane 1 inactive in exec_lane -> keeps 77.0
        S_MOV_B64_EXEC_S12,
    ];
    w.extend(exp_inst(0, 0xF, [7, 8, 9, 10], false, true));
    w
}

const fn mimg_word0_op(opcode: u32, dim: u32, dmask: u32, unorm: bool) -> u32 {
    0xF000_0000 | (opcode << 18) | (dim << 3) | (dmask << 8) | if unorm { 1 << 12 } else { 0 }
}

const fn mimg_word1(vdata: u8, vaddr: u8, rsrc: u8, a16: bool) -> u32 {
    (vaddr as u32)
        | ((vdata as u32) << 8)
        | (((rsrc as u32) >> 2) << 16)
        | if a16 { 1 << 30 } else { 0 }
}

/// Draw 7 (#505 / PS-3): 1-pixel right-triangle proving `GetLod` exemption
/// from `!has_image_writes` (alongside `image_atomic_umin` on an `R32Uint` UAV),
/// narrowed quad-uniform `Q = s_wqm(E1)` scope propagation, and 2-step
/// quad-local `v_min_u32_dpp` (`dpp8`, `fi = 0`, `bc = 0`) reduction:
/// - R: 2-step quad min (`min(13, 14, 21, 22) = 13.0`)
/// - G: covered lane 0 pre-reduction `u32` (`13.0`)
/// - B: `image_get_lod.x` (`1.0` on 16x16 4-mip texture with `du/dx = 0.125`)
/// - A: `image_get_lod.y` (`1.0`)
/// - UAV texel `(0, 0)` updated by `image_atomic_umin` from `25` to `7`.
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_ps3_get_lod_umin_words`.
fn ps3_get_lod_umin_words() -> Vec<u32> {
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1), // v2 = px (12.5 / 13.5)
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),  // v3 = py (8.5 / 9.5)
        vop1(0x07, 4, 256 + 2), // v4 = u32(px) (12 / 13)
        vop1(0x07, 5, 256 + 3), // v5 = u32(py) (8 / 9)
        vop2(0x08, 6, 255, 2),
        0.125f32.to_bits(),      // v6 = u = 0.125 * px
        vop1(0x01, 7, 240),      // v7 = v = 0.5
        vop1(0x01, 8, 128),      // v8 = 0 (uav x)
        vop1(0x01, 9, 128),      // v9 = 0 (uav y)
        vop1(0x01, 10, 128 + 7), // v10 = 7 (umin value)
        S_MOV_B64_EXEC_S12,      // entry HelperOff EXEC (E0)
        // image_atomic_umin v10, v[8:9], s[16:23] dmask:0x1 dim:2D glc:0 -> sets has_image_writes
        mimg_word0_op(0x015, 1, 0x1, false),
        mimg_word1(10, 8, 16, false),
        vopc(0x14, 255, 2), // v_cmpx_gt_f32 exec, 20.0, v2 -> E1 ({0})
        20.0f32.to_bits(),
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC, // EXEC = Q = s_wqm(E1)
        vop1(0x01, 11, 255), // Q-scoped faithful old_dst = 99
        99u32,
        // image_get_lod v[14:15], v[6:7], s[0:7], s[8:11] dmask:0x3 dim:2D (exempt from !has_image_writes)
        mimg_word0_op(0x060, 1, 0x3, false),
        mimg_word1(14, 6, 0, false) | (2 << 21),
        vop1(0x07, 16, 256 + 14),     // v16 = u32(lod.x) = 1
        vop2(0x25, 17, 256 + 4, 16),  // v17 = px_u32 + 1 (13 / 14)
        vop2(0x27, 18, 128 + 8, 5),   // v18 = py_u32 - 8 (0 / 1)
        vop2(0x1A, 18, 128 + 3, 18),  // v18 <<= 3 (0 / 8)
        vop2(0x25, 17, 256 + 17, 18), // v17 = [13, 14, 21, 22]
        // Fold lane's own v17 into Q-scoped old_dst v11 = 99 before 2-step v_min_u32_dpp (dpp8, fi=0, bc=0)
        vop2(0x13, 11, 256 + 11, 17),
        vop2(0x13, 11, 0xE9, 17),
        17 | (0o6745_2301u32 << 8),
        vop2(0x13, 11, 0xE9, 11),
        11 | (0o5476_1032u32 << 8),
        vop1(0x06, 19, 256 + 11), // R = 13.0
        vop1(0x06, 20, 256 + 17), // G = 13.0
        S_MOV_B64_EXEC_S12,
    ];
    w.extend(exp_inst(0, 0xF, [19, 20, 14, 15], false, true));
    w
}

/// Draw 8 (#505 / PS-3): 1-pixel right-triangle proving `HalfLive` per-half DPP
/// demand (`v_interp_p2_f16` -> `v_mov_b32` -> `v_mov_b32_dpp` -> `v_sub_f16`,
/// `LO`-only and `HI`-only chains with unfaithful opposite halves), and
/// post-`v_cmpx` `Q = s_wqm(E1)` quad-uniform scope `fi = 1` `quad_perm`:
/// - R: LO-only (`13.5 - 12.5 = 1.0`)
/// - G: HI-only (`9.5 - 8.5 = 1.0`)
/// - B: Q-scoped `v_add_f32` read across helper via `fi:1 quad_perm:[1,0,3,2]` (`113.5`)
/// - A: Q-scoped `v_sub_f32` read across helper via `fi:1 quad_perm:[1,0,3,2]` (`100.0`).
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_ps3_half_q_dpp_words`.
fn ps3_half_q_dpp_words() -> Vec<u32> {
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),  // poison v6 under HelperOff (both halves unfaithful)
        vop1(0x01, 11, 128), // poison v11 under HelperOff (both halves unfaithful)
        S_WQM_B64_EXEC_EXEC,
    ];
    // LO-only chain: p1ll(v20) -> p2_f16(v6.lo) -> v_mov(v7, v6) -> quad_perm(v8, v7) -> v_sub_f16(v9, v8, v7)
    w.extend(p1ll_f16(20, 0, 0, 0, 0));
    w.extend(p2_f16(6, 0, 0, 0, 1, 20, false));
    w.extend([
        vop1(0x0B, 2, 256 + 6), // v2 = f32(v6.lo) = px (12.5 / 13.5)
        vop1(0x01, 7, 256 + 6),
        mov_dpp(8),
        dpp(0xB1, true, true, 7),
        vop2(0x33, 9, 256 + 8, 7),
        vop1(0x0B, 10, 256 + 9), // R = 1.0
    ]);
    // HI-only chain: p1ll(v21) -> p2_f16(v11.hi) -> v_mov(v12, v11) -> quad_perm(v13, v12) -> v_sub_f16(v14, v13.hi, v11.hi)
    w.extend(p1ll_f16(21, 0, 0, 1, 0));
    w.extend(p2_f16(11, 0, 0, 1, 1, 21, true));
    w.extend([
        vop1(0x01, 12, 256 + 11),
        mov_dpp(13),
        dpp(0x4E, true, true, 12),
        0xD533_180E, // v_sub_f16 v14, v13.hi, v11.hi (VOP3 opsel=0b0011)
        ((256 + 11) << 9) | (256 + 13),
        vop1(0x0B, 15, 256 + 14), // G = 1.0
        // Post-v_cmpx Q = s_wqm(E1) quad-uniform scope -> fi=1 quad_perm:[1,0,3,2]
        S_MOV_B64_EXEC_S12,
        vopc(0x14, 255, 2), // v_cmpx_gt_f32 exec, 20.0, v2 -> E1
        20.0f32.to_bits(),
        S_MOV_B64_S14_EXEC,
        S_WQM_B64_EXEC_EXEC, // EXEC = Q = s_wqm(E1)
        vop2(0x03, 16, 255, 2),
        100.0f32.to_bits(),          // v16 = v2 + 100.0 (Q-scoped)
        vop2(0x04, 17, 256 + 16, 2), // v17 = v16 - v2 = 100.0 (Q-scoped)
        S_MOV_B64_EXEC_S14,          // EXEC = E1 <= Q
        mov_dpp(18),
        dpp(0xB1, true, true, 16), // B = 113.5
        mov_dpp(19),
        dpp(0xB1, true, true, 17), // A = 100.0
    ]);
    w.extend(exp_inst(0, 0xF, [10, 15, 18, 19], false, true));
    w
}

/// Draw 9 (#539): 1-pixel right-triangle at `(12, 8)` proving:
/// - WQM waterfall `v_readfirstlane_b32` with helper-only second iteration (no GPU hang),
/// - Waterfall partition invariant (`v_next` reads post-loop across helpers via `quad_perm`),
/// - `s_not_b64` mask inversion into disjoint-scoped `v_cndmask_b32`, and
/// - `HelperOff` `v_readfirstlane_b32` reading covered lane 0.
/// Expected at `(12, 8)`: `[21.5, 22.5, 121.5, 20.5]`.
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_waterfall_readfirstlane_words`.
fn waterfall_readfirstlane_words() -> Vec<u32> {
    let mut w = vec![
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1), // v2 = px (12.5 / 13.5)
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),      // v3 = py (8.5 / 9.5)
        vop1(0x07, 4, 256 + 2),     // v4 = u32(px) (12 / 13)
        vop1(0x07, 5, 256 + 3),     // v5 = u32(py) (8 / 9)
        vop2(0x27, 4, 128 + 12, 4), // v4 = x_bit (0 on {0,2}, 1 on {1,3})
        vop2(0x27, 5, 128 + 8, 5),  // v5 = y_bit (0 on {0,1}, 1 on {2,3})
        vop2(0x1C, 6, 256 + 4, 5),  // v6 = key (0 on covered lane 0, 1 on helpers 1..3)
        vop1(0x06, 15, 256 + 4),    // v15 = f32(x_bit) (0.0 / 1.0)
        sop1(0x04, 16, 126),        // s[16:17] = W (WqmWide saved pre-loop)
    ];
    let loop_start = w.len();
    w.extend([
        vop1(0x02, 4, 256 + 6), // v_readfirstlane_b32 s4, v6 (iter 1: 0; iter 2: 1 on helpers!)
        vopc(0xC2, 4, 6),       // v_cmp_eq_u32_e32 vcc, s4, v6
        sop1(0x24, 14, 106),    // s_and_saveexec_b64 s[14:15], vcc
        vop1(0x06, 16, 4),      // v16 = f32(s4)
        vop2(0x03, 16, 256 + 16, 15), // v16 = f32(s4) + f32(x_bit)
        vop2(0x03, 7, 255, 16), // v7 = 20.5 + v16 -> [20.5, 22.5, 21.5, 22.5]
        20.5f32.to_bits(),
        sop2(0x15, 126, 14, 126), // s_andn2_b64 exec, s[14:15], exec
    ]);
    let rel = (loop_start as i32) - (w.len() as i32) - 1;
    w.extend([
        s_cbranch_execnz(rel),
        sop1(0x04, 126, 16), // s_mov_b64 exec, s[16:17] (restore WqmWide W)
        mov_dpp(8),          // R = quad_perm:[2,2,2,2] fi:1 of v7 = 21.5
        dpp(0xAA, false, true, 7),
        mov_dpp(9), // G = quad_perm:[1,1,1,1] fi:1 of v7 = 22.5
        dpp(QUAD_LANE_1, false, true, 7),
        vopc(0xC2, 128, 4),     // vcc = M1 = (x_bit == 0) = {0, 2}
        sop1(0x24, 18, 106),    // s_and_saveexec_b64 s[18:19], vcc
        vop2(0x03, 10, 255, 7), // v10 = 100.0 + v7 on M1 ({0: 120.5, 2: 121.5})
        100.0f32.to_bits(),
        sop2(0x15, 126, 18, 126), // EXEC = M2 = W & ~M1 = {1, 3}
        vop1(0x01, 11, 255),      // v11 = 50.0 on M2
        50.0f32.to_bits(),
        sop1(0x04, 126, 18), // restore EXEC = W
        sop1(0x08, 20, 106), // s_not_b64 s[20:21], vcc
        0xD501_000C,         // v_cndmask_b32_e64 v12, v10, v11, s[20:21]
        (256 + 10) | ((256 + 11) << 9) | (20 << 18),
        mov_dpp(13), // B = quad_perm:[2,2,2,2] fi:1 of v12 = 121.5
        dpp(0xAA, false, true, 12),
        S_MOV_B64_EXEC_S12,      // restore HelperOff EXEC
        vop1(0x02, 22, 256 + 7), // s22 = v_readfirstlane_b32(v7) = 20.5
        vop1(0x01, 14, 22),      // A = v14 = 20.5
    ]);
    w.extend(exp_inst(0, 0xF, [8, 9, 13, 14], false, true));
    w
}

/// Draw 10 (#544): 2-covered-pixel triangle at `(12, 8)` and `(13, 8)` (one
/// aligned 2x2 quad with covered lanes `{0, 1}` and helper lanes `{2, 3}`),
/// proving:
/// - Case A1 (`HelperOff`): `v_min_u32` `dpp8` + `row_xmask:8` +
///   `v_permlanex16_b32` + `v_readlane_b32` + `s_min_u32` under
///   `s_or_saveexec_b64 -1` (`min(22, 23) = 22.0`),
/// - Case A2 (`WqmWide`): `v_or_b32` `dpp8` + `row_xmask:8` + `v_permlanex16_b32`
///   + `v_readlane_b32` + `s_or_b32` broadcast into VGPR `v12`
///   (`20 | 21 | 21 | 22 = 23.0`, proving helper lane `(13, 9)` = `22` participates),
/// - `uses_subgroup_arithmetic && !uses_subgroup_shuffle && !uses_subgroup_ballot`.
/// Mirrored word-for-word in `spirv/tests/dpp_partial.rs::demo_wave_reduce_words`.
fn wave_reduce_demo_words() -> Vec<u32> {
    let mut w = vec![
        S_MOV_B64_S12_EXEC, // s[12:13] = HelperOff ({0, 1})
        S_WQM_B64_EXEC_EXEC,
        S_MOV_B64_S14_EXEC, // s[14:15] = WqmWide ({0, 1, 2, 3})
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1), // v2 = px
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),      // v3 = py
        vop1(0x07, 4, 256 + 2),     // v4 = u32(px) = [12, 13, 12, 13]
        vop1(0x07, 5, 256 + 3),     // v5 = u32(py) = [8, 8, 9, 9]
        vop2(0x25, 6, 256 + 4, 5),  // v6 = u32(px) + u32(py) = [20, 21, 21, 22] (WqmWide)
        S_MOV_B64_EXEC_S12,         // EXEC = HelperOff ({0, 1})
        vop2(0x25, 8, 128 + 10, 4), // v8 = 10 + u32(px) = [22, 23, helper, helper]
        // Reduction 1 (Case A1, HelperOff): v_min_u32 under s_or_saveexec_b64 -1
        sop1(0x25, 16, 0xC1), // s_or_saveexec_b64 s[16:17], -1
        0xD501_000A,          // v_cndmask_b32 v10, -1, v8, s[16:17]
        0xC1 | ((256 + 8) << 9) | (16 << 18),
        vop2(0x13, 10, 0xE9, 10), // dpp8 xor-1
        10 | (0o6745_2301u32 << 8),
        vop2(0x13, 10, 0xE9, 10), // dpp8 xor-2
        10 | (0o5476_1032u32 << 8),
        vop2(0x13, 10, 0xE9, 10), // dpp8 xor-4
        10 | (0o3210_7654u32 << 8),
        vop2(0x13, 10, 0xFA, 10), // row_xmask:8
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 10,
        0xD778_000B, // v_permlanex16_b32 v11, v10, 0, 0
        (256 + 10) | (128 << 9) | (128 << 18),
        vop2(0x13, 10, 256 + 11, 10), // v_min_u32 v10, v11, v10
        0xD760_0005,                  // v_readlane_b32 s5, v10, 0
        (128 << 9) | (256 + 10),
        0xD760_0006, // v_readlane_b32 s6, v10, 32
        ((128 + 32) << 9) | (256 + 10),
        sop2(0x07, 4, 5, 6), // s_min_u32 s4, s5, s6
        sop1(0x04, 126, 16), // s_mov_b64 exec, s[16:17]
        vop1(0x06, 9, 4),    // R = v9 = f32(s4) = 22.0
        // Reduction 2 (Case A2, WqmWide): v_or_b32 under s_or_saveexec_b64 -1
        S_MOV_B64_EXEC_S14,   // EXEC = WqmWide s[14:15]
        sop1(0x25, 18, 0xC1), // s_or_saveexec_b64 s[18:19], -1
        0xD501_000C,          // v_cndmask_b32 v12, 0, v6, s[18:19]
        0x80 | ((256 + 6) << 9) | (18 << 18),
        vop2(0x1C, 12, 0xE9, 12), // dpp8 xor-1
        12 | (0o6745_2301u32 << 8),
        vop2(0x1C, 12, 0xE9, 12), // dpp8 xor-2
        12 | (0o5476_1032u32 << 8),
        vop2(0x1C, 12, 0xE9, 12), // dpp8 xor-4
        12 | (0o3210_7654u32 << 8),
        vop2(0x1C, 12, 0xFA, 12), // row_xmask:8
        (0xF << 28) | (0xF << 24) | (0x168 << 8) | 12,
        0xD778_000D, // v_permlanex16_b32 v13, v12, 0, 0
        (256 + 12) | (128 << 9) | (128 << 18),
        vop2(0x1C, 12, 256 + 13, 12), // v_or_b32 v12, v13, v12
        0xD760_0005,                  // v_readlane_b32 s5, v12, 0
        (128 << 9) | (256 + 12),
        0xD760_0006, // v_readlane_b32 s6, v12, 32
        ((128 + 32) << 9) | (256 + 12),
        sop2(0x10, 5, 5, 6),      // s_or_b32 s5, s5, s6
        vop1(0x01, 12, 5),        // v_mov_b32 v12, s5
        sop1(0x04, 126, 18),      // s_mov_b64 exec, s[18:19]
        vop1(0x06, 14, 256 + 12), // G = v14 = f32(v12) = 23.0
        vop1(0x06, 15, 256 + 6),  // B = v15 = f32(v6) (20.0 / 21.0)
        vop1(0x06, 16, 256 + 4),  // A = v16 = f32(v4) (12.0 / 13.0)
        S_MOV_B64_EXEC_S12,       // restore HelperOff EXEC
    ];
    w.extend(exp_inst(0, 0xF, [9, 14, 15, 16], false, true));
    w.push(S_ENDPGM);
    w
}

/// The lone-pixel row program with no WQM bracket: a Fragment cross-quad
/// `fi = 1` read, refused as `dpp helper lane` under the minimal rule.
fn lone_row_words() -> Vec<u32> {
    let mut w = prologue([OLD, 0.0, OLD, OLD]);
    w.extend([
        mov_dpp(8), // g: the probe of lane + 4, fi:1 bound_ctrl:1
        dpp(ROW_SHL_4, true, true, 11),
        mov_dpp(9), // b: lane + 4, fi:1 bound_ctrl:1
        dpp(ROW_SHL_4, true, true, 6),
        mov_dpp(10), // a: lane + 4, fi:1 bound_ctrl:0
        dpp(ROW_SHL_4, false, true, 6),
    ]);
    w.extend(exp_inst(0, 0xF, [7, 8, 9, 10], false, true));
    w
}

/// `v0` and `v1` are the perspective-centre I and J.
fn io_for(program: &Program) -> Io {
    let mut inputs = Vec::new();
    for (reg, index) in [(0, 0), (1, 1)] {
        if let Some((_, value)) = program.inputs.iter().find(|(r, _)| *r == Reg::V(reg)) {
            let kind = Barycentric::PerspectiveCenter;
            inputs.push((*value, Input::Barycentric { kind, index }));
        }
    }
    Io {
        inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    }
}

fn emit_pixel_with(words: &[u32], wave64: bool) -> Result<SpirvModule, ShaderError> {
    let mut words = words.to_vec();
    if words.last() != Some(&S_ENDPGM) {
        words.push(S_ENDPGM);
    }
    let program = build(&code(&words), wave64, 1).expect("hand-encoded program");
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_fragment_root(&program, &io_for(&program), &root, &[])
}

pub(crate) fn emit_pixel(words: &[u32]) -> Result<SpirvModule, ShaderError> {
    emit_pixel_with(words, false)
}

fn emit_pixel_half_row0(words: &[u32]) -> Result<SpirvModule, ShaderError> {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1).expect("hand-encoded program");
    let root = RootBlock::layout(&[], false).expect("empty root");
    emit_fragment_root_with_options(
        &program,
        &io_for(&program),
        &root,
        &[],
        &ParamWidths::with_half_rows([0]),
        EmitOptions::default(),
    )
}

fn emit_pixel_root2(words: &[u32], root: &RootBlock) -> Result<SpirvModule, ShaderError> {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1).expect("hand-encoded program");
    let bindings = [
        (0, SgprBinding::Constant { field: 0, dword: 0 }),
        (1, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    emit_fragment_root(&program, &io_for(&program), root, &bindings)
}

fn emit_pixel_root24(words: &[u32], root: &RootBlock) -> Result<SpirvModule, ShaderError> {
    let mut words = words.to_vec();
    words.push(S_ENDPGM);
    let program = build(&code(&words), false, 1).expect("hand-encoded program");
    let bindings: Vec<(u8, SgprBinding)> = (0..24)
        .map(|i| (i as u8, SgprBinding::Constant { field: 0, dword: i }))
        .collect();
    emit_fragment_root(&program, &io_for(&program), root, &bindings)
}

/// Each refusal that needs no device, and the forms beside it that translate.
fn check_refusals() -> Result<usize> {
    fn what(r: Result<SpirvModule, ShaderError>) -> Result<Option<&'static str>> {
        match r {
            Err(ShaderError::Unsupported { what, .. }) => Ok(Some(what)),
            Err(e) => Err(anyhow!("expected a refusal or a module, got {e}")),
            Ok(_) => Ok(None),
        }
    }
    let program = |before: u32, ctrl: u32, fi: bool, rewrite: bool| {
        let mut words = prologue([OLD, OLD, OLD, 0.0]);
        // The WQM bracket the console writes: save EXEC, widen it to whole
        // quads, work, restore the saved mask.
        let wqm = before == S_WQM_B64_EXEC_EXEC;
        if wqm {
            words.push(S_MOV_B64_S12_EXEC);
        }
        words.push(before);
        if rewrite {
            // `v6` was written by the prologue under the entry mask and is
            // written again here under the wide (WQM) mask: the last write
            // overwrites it on the console's helper lane and in the
            // translation alike, so the quad read is helper-exact.
            words.push(vop1(0x01, 6, 244)); // v_mov_b32 v6, 2.0
        }
        words.extend([mov_dpp(7), dpp(ctrl, false, fi, 6)]);
        if wqm {
            words.push(S_AND_B64_EXEC_EXEC_S12);
        }
        words.extend(exp_inst(0, 0xF, [7, 7, 7, 7], false, true));
        what(emit_pixel(&words))
    };
    // EXEC inverted switches the unlaunched lanes on, and `s_wqm` the helper
    // lanes: a `fi = 1` read across quads then reads registers the translator
    // cannot give a lane the subgroup does not hold. A `quad_perm` stays within
    // a whole quad and is read with quad operations, which are exact for a
    // helper lane when the source value is the one written under the wide
    // mask (or was never written on the console's helper lane at all), and
    // `fi = 0` is decided by EXEC's own ballot.
    let mut refusals = 0;
    for (before, ctrl, fi, rewrite, want) in [
        (
            S_NOT_B64_EXEC_EXEC,
            ROW_SHL_1,
            true,
            false,
            Some("dpp unlaunched lane"),
        ),
        (
            S_WQM_B64_EXEC_EXEC,
            ROW_SHL_1,
            true,
            false,
            Some("dpp helper lane"),
        ),
        (S_WQM_B64_EXEC_EXEC, QUAD_LANE_1, true, true, None),
        (
            S_NOT_B64_EXEC_EXEC,
            QUAD_LANE_1,
            true,
            false,
            Some("dpp helper lane"),
        ),
        (
            S_WQM_B64_EXEC_EXEC,
            QUAD_LANE_1,
            true,
            false,
            Some("dpp helper lane"),
        ),
        // Cross-quad `fi = 0` under non-`HelperOff` (`Unsafe` inverted EXEC,
        // or `WqmWide`) refuses as `dpp helper lane` (#345, #469).
        (
            S_NOT_B64_EXEC_EXEC,
            ROW_SHL_1,
            false,
            false,
            Some("dpp helper lane"),
        ),
        (
            S_WQM_B64_EXEC_EXEC,
            ROW_SHL_1,
            false,
            false,
            Some("dpp helper lane"),
        ),
    ] {
        let got = program(before, ctrl, fi, rewrite)?;
        ensure!(got == want, "refusal {got:?}, expected {want:?}");
        refusals += usize::from(want.is_some());
    }
    // Standalone inverted EXEC export (no DPP) still refuses as `unlaunched lane side effect`.
    let inverted_export = [
        S_NOT_B64_EXEC_EXEC,
        vop1(0x01, 2, 242),
        exp_inst(0, 0xF, [2, 2, 2, 2], false, true)[0],
        exp_inst(0, 0xF, [2, 2, 2, 2], false, true)[1],
    ];
    match emit_pixel(&inverted_export) {
        Err(ShaderError::Unsupported {
            what: "unlaunched lane side effect",
            ..
        }) => refusals += 1,
        other => ensure!(
            false,
            "inverted export: expected unlaunched lane side effect, got {other:?}"
        ),
    }
    // The lone-pixel cross-quad program with no bracket refuses too: a
    // Fragment cross-quad `fi = 1` read always refuses under the minimal
    // rule (it was draw 3 before the rule was cut down).
    match emit_pixel(&lone_row_words()) {
        Err(ShaderError::Unsupported {
            what: "dpp helper lane",
            ..
        }) => refusals += 1,
        other => ensure!(
            false,
            "lone row program: expected dpp helper lane, got {other:?}"
        ),
    }
    // Slice 4 mandatory refusals (#468):
    // 1. `s_not_b64` unlaunched-all-ones `SCC` -> `s_cselect_b64` -> `v_cndmask_b32` -> `quad_perm`
    let s_not_mask = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 5, 242),
        vop1(0x01, 6, 244),
        S_AND_B64_EXEC_EXEC_S12,
        0xBE8E_087E, // s_not_b64 s[14:15], exec (enables unlaunched -> SCC unfaithful!)
        sop2(0x0B, 16, 128, 193), // s_cselect_b64 s[16:17], 0, -1 (reads SCC!)
        S_WQM_B64_EXEC_EXEC,
        0xD501_0007, // v_cndmask_b32 v7, v5, v6, s[16:17]
        (256 + 5) | ((256 + 6) << 9) | (16 << 18),
        S_AND_B64_EXEC_EXEC_S12,
        mov_dpp(8),
        dpp(QUAD_LANE_1, false, true, 7),
        exp_inst(0, 0xF, [8, 8, 8, 8], false, true)[0],
        exp_inst(0, 0xF, [8, 8, 8, 8], false, true)[1],
    ];
    // 2. Non-quad-local `row_xmask:4` (`0x164`) and cross-quad DPP8 (`dpp8:[4,0,1,2,3,4,5,6]`)
    let xmask4 = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 6, 242),
        S_AND_B64_EXEC_EXEC_S12,
        mov_dpp(7),
        dpp(0x164, false, true, 6),
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[1],
    ];
    let dpp8_cross = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 6, 242),
        S_AND_B64_EXEC_EXEC_S12,
        vop1(0x01, 7, 0xEA),
        6 | (0o6543_2104u32 << 8),
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[1],
    ];
    // Slice 5 / #345 / #469 mandatory `fi = 0` refusals (`"dpp helper lane"`):
    // 1. Cross-quad `fi = 0` `row_xmask:4` and cross-quad `fi = 0` DPP8 (`0xE9`) inside WQM.
    let fi0_xmask4_wqm = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 6, 242),
        mov_dpp(7),
        dpp(0x164, false, false, 6),
        S_AND_B64_EXEC_EXEC_S12,
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[1],
    ];
    let fi0_dpp8_cross_wqm = [
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        vop1(0x01, 6, 242),
        vop1(0x01, 7, 0xE9),
        6 | (0o6543_2104u32 << 8),
        S_AND_B64_EXEC_EXEC_S12,
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[1],
    ];
    // 2. Quad-local `fi = 0` DPP inside WQM with unfaithful `src0` (`v_mbcnt`).
    let fi0_quad_unfaithful_wqm = [
        0xD765_0005, // v_mbcnt_lo_u32_b32 v5, -1, 0
        0x0001_00C1,
        S_MOV_B64_S12_EXEC,
        S_WQM_B64_EXEC_EXEC,
        mov_dpp(7),
        dpp(QUAD_LANE_1, false, false, 5),
        S_AND_B64_EXEC_EXEC_S12,
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[0],
        exp_inst(0, 0xF, [7, 7, 7, 7], false, true)[1],
    ];
    for (label, words) in [
        ("s_not mask into v_cndmask", &s_not_mask[..]),
        ("row_xmask:4", &xmask4[..]),
        ("cross-quad dpp8", &dpp8_cross[..]),
        ("fi:0 row_xmask:4 in WQM", &fi0_xmask4_wqm[..]),
        ("fi:0 cross-quad dpp8 in WQM", &fi0_dpp8_cross_wqm[..]),
        (
            "fi:0 quad_perm unfaithful src0 in WQM",
            &fi0_quad_unfaithful_wqm[..],
        ),
    ] {
        match emit_pixel(words) {
            Err(ShaderError::Unsupported {
                what: "dpp helper lane",
                ..
            }) => refusals += 1,
            other => ensure!(false, "{label}: expected dpp helper lane, got {other:?}"),
        }
    }
    // PS-3 (#505) mandatory refusals (`"dpp helper lane"`):
    // 1. 32-bit consumer (`v_add_f32`) reading half-faithful DPP output (`LO`-only).
    let half_to_f32_consumer = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),
        S_WQM_B64_EXEC_EXEC,
        p1ll_f16(18, 0, 0, 0, 0)[0],
        p1ll_f16(18, 0, 0, 0, 0)[1],
        p2_f16(6, 0, 0, 0, 1, 18, false)[0],
        p2_f16(6, 0, 0, 0, 1, 18, false)[1],
        mov_dpp(7),
        dpp(0xB1, true, true, 6),
        vop2(0x03, 8, 256 + 7, 7),
        S_MOV_B64_EXEC_S12,
        exp_inst(0, 0xF, [8, 8, 8, 8], false, true)[0],
        exp_inst(0, 0xF, [8, 8, 8, 8], false, true)[1],
    ];
    // 2. Dead / no-export half-faithful DPP output (`HalfMask::NONE => FULL`).
    let dead_half_dpp = [
        S_MOV_B64_S12_EXEC,
        vop1(0x01, 6, 128),
        S_WQM_B64_EXEC_EXEC,
        p1ll_f16(18, 0, 0, 0, 0)[0],
        p1ll_f16(18, 0, 0, 0, 0)[1],
        p2_f16(6, 0, 0, 0, 1, 18, false)[0],
        p2_f16(6, 0, 0, 0, 1, 18, false)[1],
        mov_dpp(7),
        dpp(0xB1, true, true, 6),
        S_MOV_B64_EXEC_S12,
        vop1(0x01, 9, 242),
        exp_inst(0, 0xF, [9, 9, 9, 9], false, true)[0],
        exp_inst(0, 0xF, [9, 9, 9, 9], false, true)[1],
    ];
    for (label, words) in [
        ("32-bit consumer of LO-only DPP", &half_to_f32_consumer[..]),
        ("dead no-export LO-only DPP", &dead_half_dpp[..]),
    ] {
        match emit_pixel_half_row0(words) {
            Err(ShaderError::Unsupported {
                what: "dpp helper lane",
                ..
            }) => refusals += 1,
            other => ensure!(false, "{label}: expected dpp helper lane, got {other:?}"),
        }
    }
    Ok(refusals)
}

/// The value the programs compute for pixel `(x, y)`.
pub(crate) fn val(x: u32, y: u32) -> f32 {
    (y * 32 + x) as f32
}

struct Rendered {
    pixels: Vec<[f32; 4]>,
}

impl Rendered {
    fn at(&self, x: u32, y: u32) -> [f32; 4] {
        self.pixels[(y * SIZE + x) as usize]
    }
}

/// One vertex of the draws: the NDC position and the pixel coordinate it has.
fn vertex(px: f32, py: f32) -> [f32; 4] {
    let s = SIZE as f32 / 2.0;
    [px / s - 1.0, py / s - 1.0, px, py]
}

/// Draw `triangle` (pixel coordinates) with `fs` into a fresh target and read
/// it back.
fn draw(
    gpu: &dyn HostGpu,
    vs: &SpirvModule,
    fs: &SpirvModule,
    triangle: [(f32, f32); 3],
) -> Result<Result<Rendered, GpuError>> {
    draw_with(gpu, vs, fs, triangle, None)
}

fn draw_with(
    gpu: &dyn HostGpu,
    vs: &SpirvModule,
    fs: &SpirvModule,
    triangle: [(f32, f32); 3],
    push_constants: Option<&[u32]>,
) -> Result<Result<Rendered, GpuError>> {
    draw_with_subgroup(gpu, vs, fs, triangle, push_constants, None)
}

fn draw_with_subgroup(
    gpu: &dyn HostGpu,
    vs: &SpirvModule,
    fs: &SpirvModule,
    triangle: [(f32, f32); 3],
    push_constants: Option<&[u32]>,
    fs_subgroup_size: Option<u32>,
) -> Result<Result<Rendered, GpuError>> {
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let params = push_constants.map(|consts| {
        [RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: consts.len() as u32,
        }]
    });
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(
        params.as_ref().map_or(&[][..], |p| &p[..]),
    ))?;
    let elements = [
        VertexElement::new(0, 0, 0, VertexFormat::Float32x2),
        VertexElement::new(1, 0, 8, VertexFormat::Float32x2),
    ];
    let targets = [RenderTargetState::new(format)];
    let base = GraphicsPipelineDesc {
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
    };
    let pipe_res = if let Some(width) = fs_subgroup_size {
        gpu.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(base).with_fragment_subgroup_size(width),
        )
    } else {
        gpu.create_graphics_pipeline(&base)
    };
    let pipeline = match pipe_res {
        Ok(p) => p,
        Err(e) => {
            gpu.destroy_root_signature(sig);
            return Ok(Err(e));
        }
    };
    let mut vbytes = Vec::new();
    for (px, py) in triangle {
        for f in vertex(px, py) {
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
    let texture = gpu.create_texture(&TextureDesc::texture_2d(
        SIZE,
        SIZE,
        format,
        TextureUsage {
            render_target: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    ))?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
    let bytes = u64::from(SIZE * SIZE * PIXEL_BYTES);
    let readback = gpu.create_buffer(
        &BufferDesc::new(bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            texture,
            colour,
            ResourceState::Common,
            ResourceState::RenderTarget,
        )],
    )?;
    gpu.begin_render_pass(
        list,
        &RenderPassDesc::color(&[ColorAttachment::clear(view, [CLEAR; 4])]),
    )?;
    let side = SIZE as f32;
    gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    if let Some(consts) = push_constants {
        gpu.set_root_constants(list, RootConstants::new(0, consts))?;
    }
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
                texture,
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
                texture,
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
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(texture);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    let pixels = raw
        .chunks_exact(16)
        .map(|p| {
            let f = |i: usize| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
            [f(0), f(4), f(8), f(12)]
        })
        .collect();
    Ok(Ok(Rendered { pixels }))
}

fn draw_ps3_get_lod_umin(
    host: &VkHost,
    vs: &SpirvModule,
    fs: &SpirvModule,
    sampler_slot: u32,
) -> Result<Result<(Rendered, [u32; 16]), GpuError>> {
    let gpu: &dyn HostGpu = host;
    let format = Format::R32G32B32A32Float;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let all_mips = SubresourceRange::whole(TextureAspect::Color, 4, 1);

    let tex = gpu.create_texture(
        &TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        )
        .with_mips(4),
    )?;
    let tex_view = gpu.create_texture_view(&TextureViewDesc {
        texture: tex,
        dimension: TextureViewDimension::D2,
        format: Format::R8G8B8A8Unorm,
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 4,
        base_layer: 0,
        layer_count: 1,
    })?;
    let tex_slot = host.image_slot(tex_view)?;

    let uav_tex = gpu.create_texture(&TextureDesc::texture_2d(
        4,
        4,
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

    let up_uav = gpu.create_buffer(
        &BufferDesc::new(
            64,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    {
        let mut init_bytes = Vec::with_capacity(64);
        for _ in 0..16 {
            init_bytes.extend(25u32.to_le_bytes());
        }
        let mut w = gpu.map_buffer(up_uav, 0, 64)?;
        w.write(0, &init_bytes)?;
        gpu.unmap_buffer(w);
    }

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 24,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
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
            gpu.destroy_texture_view(uav_view);
            gpu.destroy_texture(uav_tex);
            gpu.destroy_texture_view(tex_view);
            gpu.destroy_texture(tex);
            return Ok(Err(e));
        }
    };

    let mut vbytes = Vec::new();
    for (px, py) in right_triangle() {
        for f in vertex(px, py) {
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
        &BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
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
                ResourceState::ShaderResource,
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
    gpu.copy_buffer_to_texture(
        list,
        &BufferTextureCopy {
            buffer: up_uav,
            buffer_offset: 0,
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: uav_tex,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(4, 4),
        },
    )?;
    gpu.barriers(
        list,
        &[Barrier::texture(
            uav_tex,
            colour,
            ResourceState::CopyDest,
            ResourceState::UnorderedAccess,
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
    let mut push = [0u32; 24];
    push[0] = tex_slot;
    push[3] = 0x9000_0FAC;
    push[8] = sampler_slot;
    push[16] = uav_slot;
    push[19] = 0x9000_0FAC;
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
            row_pitch: 16,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: uav_tex,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(4, 4),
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
    let mut uav_raw = [0u8; 64];
    {
        let mut win = gpu.map_buffer(uav_readback, 0, 64)?;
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
    let mut uav_words = [0u32; 16];
    for (i, chunk) in uav_raw.chunks_exact(4).enumerate() {
        uav_words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(Ok((Rendered { pixels }, uav_words)))
}

/// A triangle that covers the whole target.
const COVER: [(f32, f32); 3] = [(0.0, 0.0), (64.0, 0.0), (0.0, 64.0)];

/// A triangle that covers the centre of pixel `LONE` and no other centre.
fn lone() -> [(f32, f32); 3] {
    let (x, y) = (LONE.0 as f32, LONE.1 as f32);
    [(x + 0.1, y + 0.1), (x + 0.9, y + 0.1), (x + 0.5, y + 0.9)]
}

/// A 1-pixel right-triangle that covers only `RIGHT_TRIANGLE_PIXEL` (`(12, 8)`),
/// guaranteeing 1 covered pixel and 3 real hardware helper invocations in the 2x2 quad.
fn right_triangle() -> [(f32, f32); 3] {
    let (x, y) = (RIGHT_TRIANGLE_PIXEL.0 as f32, RIGHT_TRIANGLE_PIXEL.1 as f32);
    [(x + 0.1, y + 0.1), (x + 0.95, y + 0.1), (x + 0.1, y + 0.95)]
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let refusals = check_refusals()?;
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    let vs = compile_vertex()?;
    let root2 = RootBlock::layout(&[RootShape::Constants(2)], false)?;
    let vs_root2 = compile_vertex_with(&root2)?;
    let masked = emit_pixel(&masked_source_words())?;
    let lone_quad = emit_pixel(&lone_quad_words())?;
    let efem_tri = emit_pixel_root2(&lone_right_triangle_words(), &root2)?;
    let slice4_ops = emit_pixel_half_row0(&slice4_ops_words())?;
    let vs_sloped_z = compile_vertex_sloped_z()?;
    let slice4_inputs = emit_pixel_inputs(&slice4_inputs_words())?;
    let fi0_wqm = emit_pixel(&fi0_wqm_words())?;
    let root24 = RootBlock::layout(&[RootShape::Constants(24)], false)?;
    let vs_root24 = compile_vertex_with(&root24)?;
    let ps3_get_lod_umin = emit_pixel_root24(&ps3_get_lod_umin_words(), &root24)?;
    let ps3_half_q_dpp = emit_pixel_half_row0(&ps3_half_q_dpp_words())?;
    let waterfall_rf = emit_pixel(&waterfall_readfirstlane_words())?;
    let wave_reduce_fs = emit_pixel_with(&wave_reduce_demo_words(), true)?;
    ensure!(
        wave_reduce_fs.uses_subgroup_arithmetic
            && !wave_reduce_fs.uses_subgroup_shuffle
            && !wave_reduce_fs.uses_subgroup_ballot
            && wave_reduce_fs.required_subgroup_size == Some(64),
        "wave reduction demo should emit subgroup arithmetic at pinned wave64 without shuffle/ballot"
    );
    let sampler_desc = SamplerDesc {
        filter: Filter::Nearest,
        mip_filter: Filter::Nearest,
        address_u: AddressMode::Clamp,
        address_v: AddressMode::Clamp,
        address_w: AddressMode::Clamp,
        ..SamplerDesc::default()
    };
    let sampler_slot = host.acquire_sampler_slot(&sampler_desc)?;
    ensure!(
        !masked.uses_subgroup_ballot
            && !masked.uses_subgroup_shuffle
            && masked.required_subgroup_size.is_none(),
        "the masked-source module uses QuadBroadcast only (no Ballot, Shuffle, or required_subgroup_size)"
    );
    ensure!(
        !fi0_wqm.uses_subgroup_ballot
            && !fi0_wqm.uses_subgroup_shuffle
            && fi0_wqm.required_subgroup_size.is_none(),
        "the fi = 0 WQM quad-local module uses QuadBroadcast only (no Ballot, Shuffle, or required_subgroup_size)"
    );
    let gpu: &dyn HostGpu = &host;

    // A draw whose module needs a feature the device lacks (the demote
    // capability, or the subgroup operations) is skipped by name; the other
    // draws still run and still prove their reads.
    let mut skipped: Vec<String> = Vec::new();
    fn record_attempt<T>(
        skipped: &mut Vec<String>,
        device_name: &str,
        refusals: usize,
        name: &str,
        result: Result<T, GpuError>,
    ) -> Result<Option<T>> {
        match result {
            Ok(r) => Ok(Some(r)),
            Err(GpuError::Unsupported(
                what @ ("demote to helper invocation"
                | "subgroup operations"
                | "fragment shader barycentric"
                | "subgroup size"),
            )) => {
                skipped.push(format!("{name} ({what})"));
                println!(
                    "SKIPPED: dpp-pixel {name}: the pixel stage lacks {what} (device: {device_name}; {refusals} refusals by name)"
                );
                Ok(None)
            }
            Err(e) => Err(e.into()),
        }
    }
    let attempt = |skipped: &mut Vec<String>, name: &str, result: Result<Rendered, GpuError>| {
        record_attempt(skipped, &device_name, refusals, name, result)
    };

    // Draw 1: the source lane is switched off by EXEC.
    let first = attempt(&mut skipped, "draw 1", draw(gpu, &vs, &masked, COVER)?)?;
    let mut count = 0u32;
    if let Some(first) = &first {
        for y in 0..SIZE {
            for x in 0..SIZE {
                let p = first.at(x, y);
                if x % 2 == 1 {
                    ensure!(
                        p == [CLEAR; 4],
                        "odd-x pixel ({x},{y}) was killed and must keep the clear value: {p:?}"
                    );
                    continue;
                }
                // `quad_perm:[3,2,1,0]` reads the mirrored lane of the quad: a lane
                // EXEC switched off for the even-x pixels, read exactly by `fi = 1`.
                let lane = ((y & 1) << 1) | (x & 1);
                let mirrored = 3 - lane;
                let lane3 = val((x & !1) + (mirrored & 1), (y & !1) + (mirrored >> 1));
                ensure!(
                    p[0] == lane3,
                    "pixel ({x},{y}): fi:1 quad_perm:[3,2,1,0] read of the switched-off lane {mirrored} gave {}, expected {lane3}",
                    p[0]
                );
                ensure!(
                    p[1] == OLD_FI_ZERO,
                    "pixel ({x},{y}): fi:0 read of a switched-off lane gave {}, expected the old {OLD_FI_ZERO}",
                    p[1]
                );
                // Quad lane + 1 of an even lane is the odd neighbour EXEC
                // switched off: its 1.0 and its `val` read exactly.
                count += 1;
                ensure!(
                    p[2] == 1.0,
                    "pixel ({x},{y}): fi:1 quad_perm:[1,1,1,1] of 1.0 from the switched-off lane to the right gave {}",
                    p[2]
                );
                ensure!(
                    p[3] == val(x | 1, y & !1),
                    "pixel ({x},{y}): fi:1 quad_perm:[1,1,1,1] read of quad lane 1 gave {}, expected {}",
                    p[3],
                    val(x | 1, y & !1)
                );
            }
        }
        ensure!(count == SIZE * SIZE / 2, "pixel count");
    }

    let (lx, ly) = LONE;
    // Lane 1 of the quad is a helper lane that `s_wqm` enabled when `val` was
    // written, which quad operations include.
    let helper = val(lx | 1, ly & !1);

    // Draw 2: a helper lane written under WQM. Its `quad_perm` read is the
    // only one this program makes (a cross-quad read beside `s_wqm` refuses).
    let second = attempt(&mut skipped, "draw 2", draw(gpu, &vs, &lone_quad, lone())?)?;
    if let Some(second) = &second {
        let covered = second.at(lx, ly);
        for y in 0..SIZE {
            for x in 0..SIZE {
                if (x, y) != LONE {
                    ensure!(
                        second.at(x, y) == [CLEAR; 4],
                        "pixel ({x},{y}) was written by the lone triangle"
                    );
                }
            }
        }
        ensure!(
            covered[0] == helper,
            "quad lane 1 (a helper lane) read {}, expected {helper}",
            covered[0]
        );
    }

    // Draw 3: 1-pixel right-triangle at `(12, 8)` proving EFEM entry-EXEC
    // `global_load` with poisoned helper addresses and WQM `quad_any` on a
    // helper-only `s_cbranch_execz`.
    let load_buf = gpu.create_buffer(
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
        let mut w = gpu.map_buffer(load_buf, 0, 4)?;
        w.write(0, &LOAD_SENTINEL.to_le_bytes())?;
        gpu.unmap_buffer(w);
    }
    let load_addr = gpu.buffer_address(load_buf)?;
    let push = [load_addr as u32, (load_addr >> 32) as u32];
    let third = attempt(
        &mut skipped,
        "draw 3",
        draw_with(gpu, &vs_root2, &efem_tri, right_triangle(), Some(&push))?,
    )?;
    gpu.destroy_buffer(load_buf);
    if let Some(third) = &third {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        for y in 0..SIZE {
            for x in 0..SIZE {
                if (x, y) != RIGHT_TRIANGLE_PIXEL {
                    ensure!(
                        third.at(x, y) == [CLEAR; 4],
                        "pixel ({x},{y}) was written by the 1-pixel right-triangle"
                    );
                }
            }
        }
        let covered = third.at(rx, ry);
        ensure!(
            (covered[0] - 113.5).abs() < 0.05
                && covered[1] == LOAD_SENTINEL
                && (covered[2] - 12.5).abs() < 0.05
                && (covered[3] - 8.5).abs() < 0.05,
            "1-pixel right-triangle read {covered:?}, expected ~[113.5, {LOAD_SENTINEL}, 12.5, 8.5]"
        );
    }

    // Draw 4 (#468): diamond if/else + v_cndmask + f16 LO/HI + row_xmask:1 + quad DPP8 + ds_swizzle.
    let fourth = attempt(
        &mut skipped,
        "draw 4",
        draw(gpu, &vs, &slice4_ops, right_triangle())?,
    )?;
    if let Some(fourth) = &fourth {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        let p = fourth.at(rx, ry);
        ensure!(
            (p[0] - 55.0).abs() < 0.01
                && (p[1] - 22.0).abs() < 0.05
                && (p[2] - 55.0).abs() < 0.01
                && (p[3] - 10.0).abs() < 0.01,
            "draw 4 slice4 ops read {p:?}, expected [55.0, 22.0, 55.0, 10.0]"
        );
    }

    // Draw 5 (#468): empirical 1-pixel verification of FragCoord.x/z/w, FrontFace, opt-in BaryCoordKHR.
    let missing_bary = !host.features().fragment_shader_barycentric;
    let fifth = if missing_bary {
        println!(
            "SKIPPED: dpp-pixel draw 5: device {device_name} lacks VK_KHR_fragment_shader_barycentric ({refusals} refusals by name)"
        );
        None
    } else {
        attempt(
            &mut skipped,
            "draw 5",
            draw(gpu, &vs_sloped_z, &slice4_inputs, right_triangle())?,
        )?
    };
    if let Some(fifth) = &fifth {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        let p = fifth.at(rx, ry);
        let want_bary = (13.5f32 - 12.1) / 0.85;
        ensure!(
            (p[0] - 13.5).abs() < 0.05
                && (p[1] - 0.375).abs() < 0.01
                && (p[2] - 11.0).abs() < 0.05
                && (p[3] - want_bary).abs() < 0.02,
            "draw 5 hardware inputs helper read {p:?}, expected ~[13.5, 0.375, 11.0, {want_bary:.4}]"
        );
    }

    // Draw 6 (#345, #469): 1-pixel right-triangle proving quad-local `fi = 0` DPP
    // inside WQM (`quad_perm`, `row_xmask:1 bc:1`, quad DPP8, narrowed WQM fallback).
    let sixth = attempt(
        &mut skipped,
        "draw 6",
        draw(gpu, &vs, &fi0_wqm, right_triangle())?,
    )?;
    if missing_bary {
        skipped.push("draw 5 (fragment shader barycentric)".to_string());
    }
    if let Some(sixth) = &sixth {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        let p = sixth.at(rx, ry);
        ensure!(
            (p[0] - 13.5).abs() < 0.05
                && (p[1] - 113.5).abs() < 0.05
                && (p[2] - 13.5).abs() < 0.05
                && (p[3] - 77.0).abs() < 0.01,
            "draw 6 fi:0 WQM quad-local read {p:?}, expected ~[13.5, 113.5, 13.5, 77.0]"
        );
    }

    // Draw 7 (#505 / PS-3): 1-pixel right-triangle proving GetLod exemption alongside
    // image_atomic_umin, narrowed quad-uniform Q, and 2-step v_min_u32_dpp (dpp8 fi=0 bc=0).
    let seventh = record_attempt(
        &mut skipped,
        &device_name,
        refusals,
        "draw 7",
        draw_ps3_get_lod_umin(&host, &vs_root24, &ps3_get_lod_umin, sampler_slot)?,
    )?;
    if let Some((rt7, uav7)) = &seventh {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        for y in 0..SIZE {
            for x in 0..SIZE {
                if (x, y) != RIGHT_TRIANGLE_PIXEL {
                    ensure!(
                        rt7.at(x, y) == [CLEAR; 4],
                        "draw 7 non-covered pixel ({x},{y}) was written: {:?}",
                        rt7.at(x, y)
                    );
                }
            }
        }
        let p = rt7.at(rx, ry);
        ensure!(
            (p[0] - 13.0).abs() < 0.01
                && (p[1] - 13.0).abs() < 0.01
                && (p[2] - 1.0).abs() < 0.05
                && (p[3] - 1.0).abs() < 0.05,
            "draw 7 ps3 GetLod+umin+dpp8 read {p:?}, expected [13.0, 13.0, 1.0, 1.0]"
        );
        ensure!(
            uav7[0] == 7 && uav7[1..].iter().all(|&w| w == 25),
            "draw 7 UAV readback {uav7:?}, expected uav[0]==7 and rest 25"
        );
    }

    // Draw 8 (#505 / PS-3): 1-pixel right-triangle proving HalfLive LO-only and HI-only
    // DPP chains + post-v_cmpx Q = s_wqm(E1) quad-uniform fi=1 quad_perm.
    let eighth = attempt(
        &mut skipped,
        "draw 8",
        draw(gpu, &vs, &ps3_half_q_dpp, right_triangle())?,
    )?;
    if let Some(eighth) = &eighth {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        let p = eighth.at(rx, ry);
        ensure!(
            (p[0] - 1.0).abs() < 0.02
                && (p[1] - 1.0).abs() < 0.02
                && (p[2] - 113.5).abs() < 0.05
                && (p[3] - 100.0).abs() < 0.01,
            "draw 8 ps3 half+Q fi=1 read {p:?}, expected [1.0, 1.0, 113.5, 100.0]"
        );
    }

    // Draw 9 (#539): 1-pixel right-triangle proving WQM waterfall `v_readfirstlane_b32`
    // helper-only second iteration (no GPU hang), waterfall partition invariant,
    // `s_not_b64` + scoped `v_cndmask_b32`, and `HelperOff` `v_readfirstlane_b32`.
    let ninth = attempt(
        &mut skipped,
        "draw 9",
        draw(gpu, &vs, &waterfall_rf, right_triangle())?,
    )?;
    if let Some(ninth) = &ninth {
        let (rx, ry) = RIGHT_TRIANGLE_PIXEL;
        for y in 0..SIZE {
            for x in 0..SIZE {
                if (x, y) != RIGHT_TRIANGLE_PIXEL {
                    ensure!(
                        ninth.at(x, y) == [CLEAR; 4],
                        "draw 9 non-covered pixel ({x},{y}) was written: {:?}",
                        ninth.at(x, y)
                    );
                }
            }
        }
        let p = ninth.at(rx, ry);
        ensure!(
            (p[0] - 21.5).abs() < 0.05
                && (p[1] - 22.5).abs() < 0.05
                && (p[2] - 121.5).abs() < 0.05
                && (p[3] - 20.5).abs() < 0.05,
            "draw 9 waterfall readfirstlane read {p:?}, expected [21.5, 22.5, 121.5, 20.5]"
        );
    }

    // Draw 10 (#544): 2-covered-pixel quad exercising Case A1 (`v_min_u32`
    // under `HelperOff`) and Case A2 (`v_or_b32` under `WqmWide` including helper
    // lane `(13, 9)`).
    let wave_reduce_tri = [(12.1, 8.1), (14.9, 8.1), (12.1, 9.4)];
    let tenth = attempt(
        &mut skipped,
        "draw 10",
        draw_with_subgroup(
            gpu,
            &vs,
            &wave_reduce_fs,
            wave_reduce_tri,
            None,
            wave_reduce_fs.required_subgroup_size,
        )?,
    )?;
    if let Some(tenth) = &tenth {
        for y in 0..SIZE {
            for x in 0..SIZE {
                if (x, y) != (12, 8) && (x, y) != (13, 8) {
                    ensure!(
                        tenth.at(x, y) == [CLEAR; 4],
                        "draw 10 non-covered pixel ({x},{y}) was written: {:?}",
                        tenth.at(x, y)
                    );
                }
            }
        }
        let p0 = tenth.at(12, 8);
        let p1 = tenth.at(13, 8);
        ensure!(
            (p0[0] - 22.0).abs() < 0.05
                && (p0[1] - 23.0).abs() < 0.05
                && (p0[2] - 20.0).abs() < 0.05
                && (p0[3] - 12.0).abs() < 0.05,
            "draw 10 pixel (12,8) read {p0:?}, expected [22.0, 23.0, 20.0, 12.0]"
        );
        ensure!(
            (p1[0] - 22.0).abs() < 0.05
                && (p1[1] - 23.0).abs() < 0.05
                && (p1[2] - 21.0).abs() < 0.05
                && (p1[3] - 13.0).abs() < 0.05,
            "draw 10 pixel (13,8) read {p1:?}, expected [22.0, 23.0, 21.0, 13.0]"
        );
    }

    gpu.wait_idle()?;
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    let mut parts: Vec<String> = Vec::new();
    if first.is_some() {
        parts.push(format!(
            "draw 1: 512 even-x pixels read the switched-off mirrored lane of their quad exactly through fi:1 quad_perm:[3,2,1,0] (fi:0 kept the old {OLD_FI_ZERO} at all 512), and the switched-off lane to the right within the quad exactly through fi:1 quad_perm:[1,1,1,1]"
        ));
    }
    if second.is_some() {
        parts.push(format!(
            "draw 2: pixel ({lx},{ly}) read its helper quad lane, written under s_wqm, exactly ({helper})"
        ));
    }
    if third.is_some() {
        parts.push(format!(
            "draw 3: 1-pixel right-triangle at ({},{}) entered helper-only s_cbranch_execz via quad_any (113.5) and guarded entry-EXEC global_load ({LOAD_SENTINEL})",
            RIGHT_TRIANGLE_PIXEL.0, RIGHT_TRIANGLE_PIXEL.1
        ));
    }
    if fourth.is_some() {
        parts.push("draw 4: slice 4 diamond/cndmask/f16/row_xmask/quad-dpp8/ds_swizzle exact [55,22,55,10]".to_string());
    }
    if fifth.is_some() {
        parts.push("draw 5: empirical 1px FragCoord.xzw/FrontFace/opt-in BaryCoordKHR exact on helper lane 1".to_string());
    }
    if sixth.is_some() {
        parts.push("draw 6: fi:0 WQM quad_perm/row_xmask/DPP8/narrowed-fallback via QuadBroadcast exact [13.5,113.5,13.5,77]".to_string());
    }
    if seventh.is_some() {
        parts.push("draw 7: PS-3 GetLod exemption + image_atomic_umin(7) + Q-scoped 2-step v_min_u32_dpp exact [13,13,1,1]".to_string());
    }
    if eighth.is_some() {
        parts.push("draw 8: PS-3 HalfLive LO/HI DPP + post-v_cmpx Q=s_wqm(E1) fi:1 quad_perm exact [1,1,113.5,100]".to_string());
    }
    if ninth.is_some() {
        parts.push("draw 9: WQM waterfall v_readfirstlane helper-only iteration + partition + s_not v_cndmask + HelperOff readfirstlane exact [21.5,22.5,121.5,20.5]".to_string());
    }
    if tenth.is_some() {
        parts.push("draw 10: whole-wave v_min_u32 (Case A1) + v_or_b32 (Case A2) exact [22.0,23.0,20/21,12/13]".to_string());
    }
    let skipped_note = if skipped.is_empty() {
        String::new()
    } else {
        format!("; skipped: {}", skipped.join(", "))
    };
    println!(
        "device: {device_name} | gfxstage --dpp-pixel (RFC 0007 6.5) PASS | {}{skipped_note}, {refusals} refusals by name",
        parts.join(", ")
    );
    Ok(())
}
