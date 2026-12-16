//! `gfxstage --wqm-side`: exports and memory side effects under whole-quad
//! mode (#391), drawn whole-screen on an 8x8 target.
//!
//! The fragment program is the device form of
//! `spirv/tests/wqm_side.rs`'s programs (the words are duplicated there,
//! which runs them on the stage interpreter):
//!
//! ```text
//!   v_cmpx_gt_f32 3.0, v0        ; exact EXEC: FragCoord.x < 3.0 (24 lanes)
//!   s_mov_b64 s[12:13], exec ; s_wqm_b64 exec, exec
//!   global_store_dword v5, v3, s[0:1]        ; v3 = 0x11223344, offset 0
//!   global_atomic_add v5, v4, s[0:1]         ; v4 = 5, offset 4
//!   exp mrt0 (1, 0, 0, 1) done vm            ; under the widened EXEC
//! ```
//!
//! The store and the atomic are predicated on the exact (pre-widening)
//! EXEC and the done export demotes on it. The exact mask cuts a quad:
//! columns 0-2 (24 lanes) are exact, column 3's lanes are helpers the
//! widening enabled (32 widened lanes), so the left three pixel columns
//! export red and store/add, columns 3-7 keep the blue clear, and the
//! storage buffer reads back the stored dword and 24 atomic adds of 5
//! over its initial `0x10`. A full-screen triangle covers every pixel, so
//! a mismatch anywhere is a failure — in particular column 3 and the
//! atomic count both fail if the guard or the demote used the widened
//! mask. Where the device lacks `shaderDemoteToHelperInvocation` the
//! section is skipped by name.

use anyhow::{ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, VertexElement,
    VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::HostGpu;
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::{build, Reg};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_vertex_root, RootBlock, RootShape, SgprBinding, SpirvModule,
    VertexOptions,
};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;
const SIZE: u32 = 8;
const DEADLINE_NS: u64 = 10_000_000_000;
const CLEAR: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const CLEAR_BYTES: [u8; 4] = [0, 0, 255, 255];
const RED_BYTES: [u8; 4] = [255, 0, 0, 255];
const GREEN_BYTES: [u8; 4] = [0, 255, 0, 255];

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn s_branch(rel_dwords: i32) -> u32 {
    0xBF82_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_scc0(rel_dwords: i32) -> u32 {
    0xBF84_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn s_cbranch_execz(rel_dwords: i32) -> u32 {
    0xBF88_0000 | ((rel_dwords as u32) & 0xFFFF)
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn exp_inst(target: u32, en: u32, v: [u32; 4], done: bool, vm: bool) -> [u32; 2] {
    let w0 = 0xF800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | en;
    [w0, (v[3] << 24) | (v[2] << 16) | (v[1] << 8) | v[0]]
}

/// `global_store_dword vaddr_pair, vdata, s[saddr:saddr+1]`.
fn global_store(vaddr: u8, vdata: u8, saddr: u8) -> [u32; 2] {
    enc_global(0x01C, 0, vaddr, vdata, saddr, false)
}

/// `global_atomic_add vdst, vaddr_pair, vdata, s[saddr:saddr+1]`, no return.
fn global_atomic_add(vaddr: u8, vdata: u8, saddr: u8) -> [u32; 2] {
    enc_global(0x032, 0, vaddr, vdata, saddr, false)
}

fn enc_global(op: u32, vdst: u8, vaddr: u8, vdata: u8, saddr: u8, glc: bool) -> [u32; 2] {
    [
        0xDC00_0000 | ((op & 0x7F) << 18) | (u32::from(glc) << 16) | (2 << 14),
        (u32::from(vdst) << 24)
            | (u32::from(saddr) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

fn fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (EXEC: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (save exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vop1(0x01, 3, 255),           // v_mov_b32 v3, 0x11223344
        0x1122_3344,
        vop1(0x01, 4, 255), // v_mov_b32 v4, 5
        5,
        vop1(0x01, 5, 128), // v_mov_b32 v5, 0 (address offset)
    ];
    words.extend_from_slice(&global_store(5, 3, 0));
    words.push(vop1(0x01, 5, 255)); // v_mov_b32 v5, 4
    words.push(4);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.push(vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.push(vop1(0x01, 2, 128)); // v_mov_b32 v2, 0.0
    words.push(vop1(0x01, 7, 242)); // v_mov_b32 v7, 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 2, 7], true, true));
    words.push(S_ENDPGM);
    words
}

fn loop_fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 18, EXEC_LO),      // s_mov_b64 s[18:19], exec (save exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        sop1(0x03, 20, 128),          // s_mov_b32 s20, 0 (loop counter)
        vop1(0x01, 3, 255),           // v_mov_b32 v3, 0x11223344
        0x1122_3344,
        vop1(0x01, 4, 255), // v_mov_b32 v4, 5
        5,
    ];
    let header_idx = words.len();
    words.push(0xBF0A_8114); // s_cmp_lt_u32 s20, 1
    let cbranch_idx = words.len();
    words.push(0); // placeholder s_cbranch_scc0 -> exit

    // Loop body: store and atomic under the loop-header WQM EXEC, then
    // bracket an inner narrowing with s_mov_b64 save/restore.
    words.push(vop1(0x01, 5, 128)); // v_mov_b32 v5, 0
    words.extend_from_slice(&global_store(5, 3, 0));
    words.push(vop1(0x01, 5, 255)); // v_mov_b32 v5, 4
    words.push(4);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.push(sop1(0x04, 12, EXEC_LO)); // s_mov_b64 s[12:13], exec
    words.extend([vopc(0x14, 242, 0)]); // v_cmpx_gt_f32 1.0, v0 (inner narrowing)
    words.push(sop1(0x04, EXEC_LO, 12)); // s_mov_b64 exec, s[12:13] (restore)
    words.push(sop2(0x00, 20, 20, 129)); // s_add_u32 s20, s20, 1
    let back_idx = words.len();
    words.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = words.len();
    words[cbranch_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_idx as i32 + 1));

    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 18)); // s_and_b64 exec, exec, s[18:19]
    words.push(vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.push(vop1(0x01, 2, 128)); // v_mov_b32 v2, 0.0
    words.push(vop1(0x01, 7, 242)); // v_mov_b32 v7, 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 2, 7], true, true));
    words.push(S_ENDPGM);
    words
}

/// Narrowed-WQM `if/else` (`s_and_saveexec` + `s_andn2`) with direct
/// `global_store_dword`, non-returning `global_atomic_add`, and `exp mrt0 done`:
/// columns 0..2 are covered (`x < 3.0`), column 0 takes `then` (`x < 1.0`,
/// red, `cell[0]=0x11223344`, `cell[1]+=8*5`), columns 1..2 take `else` (green,
/// `cell[2]=0x55667788`, `cell[3]+=16*7`), and column 3 helpers stay demoted.
fn if_else_fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact E: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (w = wqm(E))
        vop1(0x01, 1, 128),           // v_mov_b32 v1, 0.0
        vop1(0x01, 2, 128),           // v_mov_b32 v2, 0.0
        vop1(0x01, 7, 242),           // v_mov_b32 v7, 1.0
        vop1(0x01, 8, 128),           // v_mov_b32 v8, 0.0
        vopc(0x04, 242, 0),           // v_cmp_gt_f32 vcc, 1.0, v0 (w & P: x < 1.0)
        sop1(0x24, 14, 106),          // s_and_saveexec_b64 s[14:15], vcc (then: w & P)
        vop1(0x01, 3, 255),
        0x1122_3344,
        vop1(0x01, 4, 255),
        5,
        vop1(0x01, 5, 128),
    ];
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 4]);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.extend([
        vop1(0x01, 1, 242),               // v1 = 1.0 (red)
        vop1(0x01, 2, 128),               // v2 = 0.0
        sop2(0x15, EXEC_LO, 14, EXEC_LO), // s_andn2_b64 exec, s[14:15], exec (else: w & ~(w & P))
        vop1(0x01, 3, 255),
        0x5566_7788,
        vop1(0x01, 4, 255),
        7,
        vop1(0x01, 5, 255),
        8,
    ]);
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 12]);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.extend([
        vop1(0x01, 1, 128),      // v1 = 0.0
        vop1(0x01, 2, 242),      // v2 = 1.0 (green)
        sop1(0x04, EXEC_LO, 14), // s_mov_b64 exec, s[14:15] (join: w)
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 8, 7], true, true));
    words.push(S_ENDPGM);
    words
}

/// `SIWholeQuadMode` live-mask discard (`s_andn2_b64 live, live, kill`) while
/// `EXEC` is widened, followed by exact restore (`s_and_b64 exec, exec, live`)
/// and a returning `global_atomic_add` (`glc = 1`).
fn whole_quad_discard_fragment_words() -> Vec<u32> {
    let mut words = vec![
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live = entry)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec
        vopc(0x03, 255, 0),           // v_cmp_le_f32 vcc, 3.0, v0 (kill: x >= 3.0)
        3.0f32.to_bits(),
        sop2(0x15, 12, 12, 106), // s_andn2_b64 s[12:13], s[12:13], vcc
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop1(0x01, 3, 255),      // v3 = 0x77 (initial old_dst)
        0x77,
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 128), // v5 = 0
    ];
    words.extend_from_slice(&enc_global(0x032, 3, 5, 4, 0, true));
    words.extend([vop1(0x01, 5, 255), 4]);
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 1, 242), vop1(0x01, 2, 128), vop1(0x01, 7, 242)]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 2, 7], true, true));
    words.push(S_ENDPGM);
    words
}

/// Wave32 `s_wqm_b32` via ordinary SGPR (`s_mov_b32 s12, exec_lo; s_wqm_b32 exec_lo, s12`),
/// direct `global_store_dword`, non-returning `global_atomic_add`, `s_and_b32` restore,
/// and `exp mrt0 done`.
fn wave32_wqm_fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x03, 12, EXEC_LO), // s_mov_b32 s12, exec_lo (save exact)
        sop1(0x09, EXEC_LO, 12), // s_wqm_b32 exec_lo, s12
        vop1(0x01, 3, 255),      // v3 = 0x11223344
        0x1122_3344,
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 128), // v5 = 0
    ];
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 4]);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.extend([
        sop2(0x0E, EXEC_LO, EXEC_LO, 12), // s_and_b32 exec_lo, exec_lo, s12
        vop1(0x01, 1, 242),
        vop1(0x01, 2, 128),
        vop1(0x01, 7, 242),
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 2, 7], true, true));
    words.push(S_ENDPGM);
    words
}

/// Pre-WQM discard (`x < 3.0`) + two sequential mid-WQM discards (`x < 2.0`,
/// `x < 1.0`) with `s_wqm` re-widenings + dead-wave `s_cbranch_execz -> exp null
/// done vm` + exact `s_and` restore + store + returning atomic + `exp mrt0 done`.
fn rewqm_execz_fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (pre-WQM E1: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live1 = E1)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W1 = s_wqm(E1))
        vopc(0x14, 255, 0),           // v_cmpx_gt_f32 2.0, v0 (mid-WQM #1: x < 2.0)
        2.0f32.to_bits(),
        sop2(0x0F, 12, 12, EXEC_LO), // s_and_b64 s[12:13], s[12:13], exec (live2)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W3 = RewidenedWqm(W2))
    ];
    let br_idx = words.len();
    words.push(0); // placeholder for s_cbranch_execz -> dead_wave
    words.extend([
        vopc(0x14, 242, 0),               // v_cmpx_gt_f32 1.0, v0 (mid-WQM #2: x < 1.0)
        sop2(0x0F, 12, 12, EXEC_LO),      // s_and_b64 s[12:13], s[12:13], exec (live3)
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec (W5 = RewidenedWqm(W4))
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop1(0x01, 3, 255),               // v3 = 0xAABB_CCDD
        0xAABB_CCDD,
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 128), // v5 = 0
    ]);
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 4]); // v5 = 4
    words.extend([vop1(0x01, 6, 255), 0x77]); // v6 = 0x77 (atomic old_dst)
    words.extend_from_slice(&enc_global(0x032, 6, 5, 4, 0, true)); // returning global_atomic_add
    words.extend([vop1(0x01, 5, 255), 8]); // v5 = 8
    words.extend_from_slice(&global_store(5, 6, 0));
    words.extend([
        vop1(0x01, 1, 128), // v1 = 0.0
        vop1(0x01, 2, 242), // v2 = 1.0 (green)
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 1, 7], true, true));
    words.push(S_ENDPGM);

    let dead_idx = words.len();
    words[br_idx] = s_cbranch_execz(dead_idx as i32 - (br_idx as i32 + 1));
    words.extend_from_slice(&exp_inst(9, 0, [0, 0, 0, 0], true, true));
    words.push(S_ENDPGM);
    words
}

/// Conditional WQM `if` arm + `s_or` join + dead-quad culling
/// (`s_and(wqm(E1), wqm(live2))` with `live2 <= E1`) + exact `s_and` restore.
fn cond_cull_wqm_fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (E1: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec (live1 = E1)
        vopc(0x04, 255, 0),      // v_cmp_gt_f32 vcc, 2.0, v0 (x < 2.0)
        2.0f32.to_bits(),
        sop1(0x24, 14, 106),              // s_and_saveexec_b64 s[14:15], vcc
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec (conditional WQM)
        sop2(0x11, EXEC_LO, EXEC_LO, 14), // s_or_b64 exec, exec, s[14:15] (join)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        sop1(0x0A, EXEC_LO, EXEC_LO),     // s_wqm_b64 exec, exec (W1 = wqm(E1))
        vopc(0x03, 255, 0),               // v_cmp_le_f32 vcc, 2.0, v0 (kill: x >= 2.0)
        2.0f32.to_bits(),
        sop2(0x15, 12, 12, 106), // s_andn2_b64 s[12:13], s[12:13], vcc (live2 <= E1)
        sop1(0x0A, 16, 12),      // s_wqm_b64 s[16:17], s[12:13] (wqm(live2))
        sop2(0x0F, EXEC_LO, EXEC_LO, 16), // s_and_b64 exec, exec, s[16:17] (dead-quad cull)
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop1(0x01, 3, 255),      // v3 = 0x1234_5678
        0x1234_5678,
        vop1(0x01, 4, 255), // v4 = 7
        7,
        vop1(0x01, 5, 128), // v5 = 0
    ];
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 4]);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.extend([
        vop1(0x01, 1, 242), // v1 = 1.0 (red)
        vop1(0x01, 2, 128), // v2 = 0.0
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 2, 7], true, true));
    words.push(S_ENDPGM);
    words
}

/// #521: SGPR-const `s_cselect_b64` mask phi + live-SCC `s_andn2_b64` under
/// WQM (`Unsafe` class `wqm_exec & !mask`) + `s_cmp_lg_u64` against `0`, then
/// exact restore + store (`0x5210_CAFE`) + atomic (`24 * 7`) + `exp mrt0 done`.
fn mask_scc_cselect_fragment_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (exact E: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO), // s_mov_b64 s[12:13], exec (save HelperOff exact)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (WqmWide)
        vop1(0x07, 9, 256),      // v_cvt_u32_f32 v9, v0 (trunc FragCoord.x)
        vop2(0x1B, 9, 129, 9),   // v_and_b32 v9, 1, v9 (x & 1)
        vopc(0xC2, 128, 9),      // v_cmp_eq_u32 vcc, 0, v9 (quad-local even x)
        sop2(0x0F, 14, EXEC_LO, 106), // s_and_b64 s[14:15], exec, vcc (clear wave32 hi)
        sop1(0x04, 6, 128),      // s_mov_b64 s[6:7], 0 (SGPR 0 arm)
        sop1(0x04, 8, 128),      // s_mov_b64 s[8:9], 0 (phi init)
        sop1(0x03, 20, 128),     // s_mov_b32 s20, 0 (loop counter)
        sop1(0x03, 21, 128),     // s_mov_b32 s21, 0 (pass flag = 0)
        vop1(0x01, 1, 128),      // v1 = 0.0 (fallback green R)
        vop1(0x01, 2, 242),      // v2 = 1.0 (fallback green G)
        vop1(0x01, 8, 128),      // v8 = 0.0 (B)
        vop1(0x01, 7, 242),      // v7 = 1.0 (A)
    ];
    let header_idx = words.len();
    words.push(sopc(0x0A, 20, 129)); // s_cmp_lt_u32 s20, 1
    let cbranch_loop_idx = words.len();
    words.push(0); // placeholder s_cbranch_scc0 -> loop exit

    words.extend([
        sopc(0x06, 20, 128),     // s_cmp_eq_u32 s20, 0
        sop2(0x0B, 8, 14, 6),    // s_cselect_b64 s[8:9], s[14:15], s[6:7]
        sop2(0x00, 20, 20, 129), // s_add_u32 s20, s20, 1
    ]);
    let back_idx = words.len();
    words.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = words.len();
    words[cbranch_loop_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_loop_idx as i32 + 1));

    words.push(sop2(0x15, 10, EXEC_LO, 8)); // s_andn2_b64 s[10:11], exec, s[8:9] (live SCC)
    let cbranch_scc_idx = words.len();
    words.push(0); // placeholder s_cbranch_scc0 -> join

    words.extend([
        sopc(0x13, 8, 128),       // s_cmp_lg_u64 s[8:9], 0
        sop2(0x0A, 21, 129, 128), // s_cselect_b32 s21, 1, 0
    ]);

    let join_idx = words.len();
    words[cbranch_scc_idx] = s_cbranch_scc0(join_idx as i32 - (cbranch_scc_idx as i32 + 1));

    words.push(sop2(0x0F, EXEC_LO, EXEC_LO, 12)); // s_and_b64 exec, exec, s[12:13] (exact)
    words.push(sopc(0x07, 21, 128)); // s_cmp_lg_u32 s21, 0
    let cbranch_store_idx = words.len();
    words.push(0); // placeholder s_cbranch_scc0 -> export

    words.extend([
        vop1(0x01, 3, 255),
        0x5210_CAFE,
        vop1(0x01, 4, 255),
        7,
        vop1(0x01, 5, 128),
    ]);
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([vop1(0x01, 5, 255), 4]);
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.extend([
        vop1(0x01, 1, 242), // v1 = 1.0 (red)
        vop1(0x01, 2, 128), // v2 = 0.0
    ]);

    let exp_idx = words.len();
    words[cbranch_store_idx] = s_cbranch_scc0(exp_idx as i32 - (cbranch_store_idx as i32 + 1));

    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 8, 7], true, true));
    words.push(S_ENDPGM);
    words
}

/// W2-A Draw 9: dominating `RewidenedChain([E1, V1])` direct store + dead-return
/// `glc=1` atomic + multi-hop `s_cbranch_execz -> s_branch -> s_mov exec, exec ->
/// exp null done vm`, followed by `NarrowedChain([E1, V1])` exact-only-read
/// `glc=1` atomic + exact restore + `v_add_nc_u32` + store + `exp mrt0 done`.
fn rewqm_chain_atomics_execz_hop_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (pre-WQM E1: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live1 = E1)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W1 = s_wqm(E1))
        vopc(0x14, 255, 0),           // v_cmpx_gt_f32 2.0, v0 (V1: x < 2.0)
        2.0f32.to_bits(),
        sop2(0x0F, 12, 12, EXEC_LO), // s_and_b64 s[12:13], s[12:13], exec (live2)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (W2 = RewidenedChain([E1, V1]))
    ];
    let br_idx = words.len();
    words.push(0); // placeholder for s_cbranch_execz -> dead_hop
    words.extend([
        vop1(0x01, 3, 255), // v3 = 0xA2A0_0001
        0xA2A0_0001,
        vop1(0x01, 5, 128), // v5 = 0 (offset 0)
    ]);
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([
        vop1(0x01, 4, 255), // v4 = 5
        5,
        vop1(0x01, 5, 255), // v5 = 4
        4,
        vop1(0x01, 6, 255), // v6 = 0xDEAD_BEEF (dead return)
        0xDEAD_BEEF,
    ]);
    words.extend_from_slice(&enc_global(0x032, 6, 5, 4, 0, true));
    words.extend([
        vopc(0x14, 242, 0), // v_cmpx_gt_f32 1.0, v0 (NarrowedChain([E1, V1]): x < 1.0)
        sop2(0x0F, 12, 12, EXEC_LO), // s_and_b64 s[12:13], s[12:13], exec (live3)
        vop1(0x01, 4, 255), // v4 = 3
        3,
        vop1(0x01, 5, 255), // v5 = 8
        8,
        vop1(0x01, 6, 255), // v6 = 0xDEAD_BEEF (old_dst)
        0xDEAD_BEEF,
    ]);
    words.extend_from_slice(&enc_global(0x032, 6, 5, 4, 0, true));
    words.extend([
        sop2(0x0F, EXEC_LO, EXEC_LO, 12), // s_and_b64 exec, exec, s[12:13] (exact restore)
        vop2(0x25, 7, 129, 6),            // v_add_nc_u32 v7, 1, v6
        vop1(0x01, 5, 255),               // v5 = 12
        12,
    ]);
    words.extend_from_slice(&global_store(5, 7, 0));
    words.extend([
        vop1(0x01, 1, 128), // v1 = 0.0
        vop1(0x01, 2, 242), // v2 = 1.0 (green)
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 1, 7], true, true));
    words.push(S_ENDPGM);

    let dead_hop_idx = words.len();
    words[br_idx] = s_cbranch_execz(dead_hop_idx as i32 - (br_idx as i32 + 1));
    words.push(sop1(0x03, 22, 128)); // s_mov_b32 s22, 0
    let hop_br_idx = words.len();
    words.push(0); // placeholder for s_branch -> dead_leaf
    let dead_leaf_idx = words.len();
    words[hop_br_idx] = s_branch(dead_leaf_idx as i32 - (hop_br_idx as i32 + 1));
    words.push(sop1(0x04, EXEC_LO, EXEC_LO)); // s_mov_b64 exec, exec (zero-preserving!)
    words.extend_from_slice(&exp_inst(9, 0, [0, 0, 0, 0], true, true));
    words.push(S_ENDPGM);
    words
}

/// W2-A Draw 10: co-phi `(exec_phi, live_phi)` loop dead-quad culling
/// (`exec_next = exec_phi & s_wqm(live_next)` with `live_next <= live_phi`),
/// direct `global_atomic_add` inside loop, and direct `global_store_dword` +
/// `exp mrt0 done` directly under `UntouchedWqm(live_phi)` with no restore.
fn cophi_cull_direct_exp_words() -> Vec<u32> {
    let mut words = vec![
        vopc(0x14, 255, 0), // v_cmpx_gt_f32 3.0, v0 (E0: x < 3.0)
        3.0f32.to_bits(),
        sop1(0x04, 12, EXEC_LO),      // s_mov_b64 s[12:13], exec (live0 = E0)
        sop1(0x0A, EXEC_LO, EXEC_LO), // s_wqm_b64 exec, exec (w0 = wqm(E0))
        sop1(0x03, 20, 128),          // s_mov_b32 s20, 0 (loop counter)
        vop1(0x01, 4, 255),           // v4 = 7
        7,
    ];
    let header_idx = words.len();
    words.push(sopc(0x0A, 20, 130)); // s_cmp_lt_u32 s20, 2
    let cbranch_idx = words.len();
    words.push(0); // placeholder s_cbranch_scc0 -> exit

    words.extend([vop1(0x01, 5, 255), 4]); // v5 = 4
    words.extend_from_slice(&global_atomic_add(5, 4, 0));
    words.extend([
        vopc(0x03, 255, 0), // v_cmp_le_f32 vcc, 2.0, v0 (kill x >= 2.0)
        2.0f32.to_bits(),
        sop2(0x15, 12, 12, 106), // s_andn2_b64 s[12:13], s[12:13], vcc
        sop1(0x0A, 14, 12),      // s_wqm_b64 s[14:15], s[12:13]
        sop2(0x0F, EXEC_LO, EXEC_LO, 14), // s_and_b64 exec, exec, s[14:15]
        sop2(0x00, 20, 20, 129), // s_add_u32 s20, s20, 1
    ]);
    let back_idx = words.len();
    words.push(s_branch(header_idx as i32 - (back_idx as i32 + 1)));

    let exit_idx = words.len();
    words[cbranch_idx] = s_cbranch_scc0(exit_idx as i32 - (cbranch_idx as i32 + 1));

    words.extend([
        vop1(0x01, 3, 255), // v3 = 0xC0F1_D00D
        0xC0F1_D00D,
        vop1(0x01, 5, 128), // v5 = 0
    ]);
    words.extend_from_slice(&global_store(5, 3, 0));
    words.extend([
        vop1(0x01, 1, 242), // v1 = 1.0 (red)
        vop1(0x01, 2, 128), // v2 = 0.0
        vop1(0x01, 7, 242), // v7 = 1.0
    ]);
    words.extend_from_slice(&exp_inst(0, 0xF, [1, 2, 2, 7], true, true));
    words.push(S_ENDPGM);
    words
}

fn compile_vertex() -> Result<SpirvModule> {
    let mut words = vec![
        vop1(0x01, 2, 128), // v_mov_b32 v2, 0.0
        vop1(0x01, 3, 242), // v_mov_b32 v3, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, [0, 1, 2, 3], true, false));
    words.push(S_ENDPGM);
    let code: Vec<u32> = words;
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&bytes, false, 1)?;
    let input = |r: u8| {
        program
            .inputs
            .iter()
            .find(|(x, _)| *x == Reg::V(r))
            .map(|(_, v)| *v)
            .ok_or_else(|| anyhow::anyhow!("missing program input v{r}"))
    };
    let io = Io {
        inputs: vec![
            (input(0)?, Input::Attribute { row: 0, channel: 0 }),
            (input(1)?, Input::Attribute { row: 0, channel: 1 }),
        ],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(2)], false)?;
    Ok(emit_vertex_root(
        &program,
        &io,
        &root,
        &[],
        VertexOptions::default(),
    )?)
}

fn compile_fragment(words: &[u32]) -> Result<SpirvModule> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = build(&code, false, 1)?;
    let v0 = program
        .inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|&(_, v)| v)
        .ok_or_else(|| anyhow::anyhow!("missing program input v0"))?;
    let io = Io {
        inputs: vec![(v0, Input::Position(0))],
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(2)], false)?;
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    Ok(emit_fragment_root(&program, &io, &root, &bindings)?)
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    if !host.context().features.shader_demote_to_helper_invocation {
        println!(
            "SKIPPED: gfxstage --wqm-side: device {device_name} lacks shaderDemoteToHelperInvocation"
        );
        drop(host);
        let errors = validation_errors();
        ensure!(errors == 0, "{errors} Vulkan validation error(s)");
        return Ok(());
    }
    let vs = compile_vertex()?;
    let fs = compile_fragment(&fragment_words())?;
    let fs_loop = compile_fragment(&loop_fragment_words())?;
    let fs_if_else = compile_fragment(&if_else_fragment_words())?;
    let fs_discard = compile_fragment(&whole_quad_discard_fragment_words())?;
    let fs_wave32 = compile_fragment(&wave32_wqm_fragment_words())?;
    let fs_rewqm_execz = compile_fragment(&rewqm_execz_fragment_words())?;
    let fs_cond_cull = compile_fragment(&cond_cull_wqm_fragment_words())?;
    let fs_mask_scc = compile_fragment(&mask_scc_cselect_fragment_words())?;
    let fs_rewqm_chain = compile_fragment(&rewqm_chain_atomics_execz_hop_words())?;
    let fs_cophi_cull = compile_fragment(&cophi_cull_direct_exp_words())?;
    let gpu: &dyn HostGpu = &host;
    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);

    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let elements = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets = [RenderTargetState::new(format)];
    let make_pipeline = |frag: &SpirvModule| {
        gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: sig,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs.words), "main"),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&frag.words),
                "main",
            ),
            vertices: &elements,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
    };
    let pipeline = make_pipeline(&fs)?;
    let pipeline_loop = make_pipeline(&fs_loop)?;
    let pipeline_if_else = make_pipeline(&fs_if_else)?;
    let pipeline_discard = make_pipeline(&fs_discard)?;
    let pipeline_wave32 = make_pipeline(&fs_wave32)?;
    let pipeline_rewqm_execz = make_pipeline(&fs_rewqm_execz)?;
    let pipeline_cond_cull = make_pipeline(&fs_cond_cull)?;
    let pipeline_mask_scc = make_pipeline(&fs_mask_scc)?;
    let pipeline_rewqm_chain = make_pipeline(&fs_rewqm_chain)?;
    let pipeline_cophi_cull = make_pipeline(&fs_cophi_cull)?;

    let verts: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
    let vbytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }

    // 4-dword storage buffer: resets before each draw so every draw checks
    // exact stores and exact atomic counts.
    let cells = gpu.create_buffer(
        &BufferDesc::new(
            16,
            BufferUsage {
                copy_source: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let cells_addr = gpu.buffer_address(cells)?;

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
    let target_bytes = u64::from(SIZE * SIZE * 4);
    let readback = gpu.create_buffer(
        &BufferDesc::new(target_bytes, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let fence = gpu.create_fence(0)?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let side = SIZE as f32;
    let mut seq = 0u64;

    let mut run_draw = |pipe, init_cells: [u32; 4], first: bool| -> Result<(Vec<u8>, [u32; 4])> {
        {
            let mut w = gpu.map_buffer(cells, 0, 16)?;
            for (idx, val) in init_cells.iter().enumerate() {
                w.write((idx * 4) as u64, &val.to_le_bytes())?;
            }
            gpu.unmap_buffer(w);
        }
        seq += 1;
        gpu.begin_command_list(list)?;
        let pre = if first {
            vec![Barrier::texture(
                texture,
                colour,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )]
        } else {
            vec![
                Barrier::texture(
                    texture,
                    colour,
                    ResourceState::CopySource,
                    ResourceState::RenderTarget,
                ),
                Barrier::buffer(readback, ResourceState::CopyDest, ResourceState::Common),
            ]
        };
        gpu.barriers(list, &pre)?;
        gpu.begin_render_pass(
            list,
            &RenderPassDesc::color(&[ColorAttachment::clear(view, CLEAR)]),
        )?;
        gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, side, side)])?;
        gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
        gpu.bind_graphics_pipeline(list, pipe)?;
        gpu.set_root_constants(
            list,
            RootConstants::new(0, &[cells_addr as u32, (cells_addr >> 32) as u32]),
        )?;
        gpu.set_vertex_buffers(
            list,
            0,
            &[VertexBufferView {
                buffer: vbuf,
                offset: 0,
                stride: 8,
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
                row_pitch: 4 * SIZE,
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
        gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, seq))?;
        gpu.wait_fence(fence, seq, Some(DEADLINE_NS))?;
        let mut bytes = vec![0u8; target_bytes as usize];
        {
            let mut win = gpu.map_buffer(readback, 0, target_bytes)?;
            win.read(0, &mut bytes)?;
            gpu.unmap_buffer(win);
        }
        let mut cell_bytes = [0u8; 16];
        {
            let mut win = gpu.map_buffer(cells, 0, 16)?;
            win.read(0, &mut cell_bytes)?;
            gpu.unmap_buffer(win);
        }
        let out_cells = [
            u32::from_le_bytes(cell_bytes[0..4].try_into().expect("dword")),
            u32::from_le_bytes(cell_bytes[4..8].try_into().expect("dword")),
            u32::from_le_bytes(cell_bytes[8..12].try_into().expect("dword")),
            u32::from_le_bytes(cell_bytes[12..16].try_into().expect("dword")),
        ];
        Ok((bytes, out_cells))
    };

    let check_red_cols0_to_2 = |label: &str, bytes: &[u8]| -> Result<u32> {
        let mut checked = 0u32;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let i = ((y * SIZE + x) * 4) as usize;
                let px = [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]];
                let expected = if x < 3 { RED_BYTES } else { CLEAR_BYTES };
                ensure!(
                    px == expected,
                    "{label} pixel ({x}, {y}): {px:?}, expected {expected:?}"
                );
                checked += 1;
            }
        }
        Ok(checked)
    };

    let (bytes1, cells1) = run_draw(pipeline, [0xDEAD_BEEF, 0x10, 0, 0], true)?;
    let pixels_checked = check_red_cols0_to_2("draw1", &bytes1)?;
    let (stored, atomic_sum) = (cells1[0], cells1[1]);
    ensure!(
        stored == 0x1122_3344,
        "stored dword {stored:#010x}, expected 0x11223344"
    );
    ensure!(
        atomic_sum == 0x10 + 5 * 24,
        "atomic dword {atomic_sum:#010x}, expected {}",
        0x10 + 5 * 24
    );

    // Draw 2 (#406): loop-preserved WQM with s_mov save/restore narrowing.
    let (bytes2, cells2) = run_draw(pipeline_loop, [0xDEAD_BEEF, 0x10, 0, 0], false)?;
    check_red_cols0_to_2("loop draw", &bytes2)?;
    let (loop_stored, loop_atomic_sum) = (cells2[0], cells2[1]);
    ensure!(
        loop_stored == 0x1122_3344,
        "loop stored dword {loop_stored:#010x}, expected 0x11223344"
    );
    ensure!(
        loop_atomic_sum == 0x10 + 5 * 24,
        "loop atomic dword {loop_atomic_sum:#010x}, expected {}",
        0x10 + 5 * 24
    );

    // Draw 3 (#436): narrowed-WQM if/else (s_and_saveexec + s_andn2).
    let (bytes3, cells3) = run_draw(
        pipeline_if_else,
        [0xDEAD_BEEF, 0x10, 0xDEAD_BEEF, 0x10],
        false,
    )?;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            let px = [bytes3[i], bytes3[i + 1], bytes3[i + 2], bytes3[i + 3]];
            let expected = if x == 0 {
                RED_BYTES
            } else if x < 3 {
                GREEN_BYTES
            } else {
                CLEAR_BYTES
            };
            ensure!(
                px == expected,
                "if/else draw pixel ({x}, {y}): {px:?}, expected {expected:?}"
            );
        }
    }
    ensure!(
        cells3[0] == 0x1122_3344 && cells3[1] == 0x10 + 5 * 8,
        "if/else then cells={cells3:?}"
    );
    ensure!(
        cells3[2] == 0x5566_7788 && cells3[3] == 0x10 + 7 * 16,
        "if/else else cells={cells3:?}"
    );

    // Draw 4 (#436): SIWholeQuadMode live-mask discard + exact restore + returning atomic.
    let (bytes4, cells4) = run_draw(pipeline_discard, [0x10, 0xDEAD_BEEF, 0, 0], false)?;
    check_red_cols0_to_2("discard draw", &bytes4)?;
    ensure!(
        cells4[0] == 0x10 + 5 * 24,
        "discard atomic sum {:#x}, expected {}",
        cells4[0],
        0x10 + 5 * 24
    );
    ensure!(
        cells4[1] >= 0x10 && cells4[1] < 0x10 + 5 * 24 && (cells4[1] - 0x10) % 5 == 0,
        "discard returning atomic old value {:#x} unexpected",
        cells4[1]
    );

    // Draw 5 (#436): wave32 s_wqm_b32 via ordinary SGPR + s_and_b32 restore.
    let (bytes5, cells5) = run_draw(pipeline_wave32, [0xDEAD_BEEF, 0x10, 0, 0], false)?;
    check_red_cols0_to_2("wave32 draw", &bytes5)?;
    ensure!(
        cells5[0] == 0x1122_3344 && cells5[1] == 0x10 + 5 * 24,
        "wave32 cells={cells5:?}"
    );

    // Draw 6 (#504): pre-WQM + 2x mid-WQM + re-WQM + dead-wave s_cbranch_execz
    // `exp null done vm` + exact restore + store + returning atomic + `exp mrt0 done`.
    let (bytes6, cells6) = run_draw(
        pipeline_rewqm_execz,
        [0xDEAD_BEEF, 0x10, 0xDEAD_BEEF, 0],
        false,
    )?;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            let px = [bytes6[i], bytes6[i + 1], bytes6[i + 2], bytes6[i + 3]];
            let expected = if x == 0 { GREEN_BYTES } else { CLEAR_BYTES };
            ensure!(
                px == expected,
                "rewqm_execz draw pixel ({x}, {y}): {px:?}, expected {expected:?}"
            );
        }
    }
    ensure!(
        cells6[0] == 0xAABB_CCDD,
        "rewqm_execz stored dword {:#010x}, expected 0xAABBCCDD",
        cells6[0]
    );
    ensure!(
        cells6[1] == 0x10 + 5 * 8,
        "rewqm_execz atomic sum {:#x}, expected {}",
        cells6[1],
        0x10 + 5 * 8
    );
    ensure!(
        cells6[2] >= 0x10 && cells6[2] < 0x10 + 5 * 8 && (cells6[2] - 0x10) % 5 == 0,
        "rewqm_execz returning atomic old value {:#x} unexpected",
        cells6[2]
    );

    // Draw 7 (#504): conditional WQM + s_or join + dead-quad culling.
    let (bytes7, cells7) = run_draw(pipeline_cond_cull, [0xDEAD_BEEF, 0x10, 0, 0], false)?;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            let px = [bytes7[i], bytes7[i + 1], bytes7[i + 2], bytes7[i + 3]];
            let expected = if x < 2 { RED_BYTES } else { CLEAR_BYTES };
            ensure!(
                px == expected,
                "cond_cull draw pixel ({x}, {y}): {px:?}, expected {expected:?}"
            );
        }
    }
    ensure!(
        cells7[0] == 0x1234_5678 && cells7[1] == 0x10 + 7 * 16,
        "cond_cull cells={cells7:?}"
    );

    // Draw 8 (#521): live-SCC s_andn2_b64 + SGPR-const s_cselect_b64 mask phi + s_cmp_lg_u64.
    let (bytes8, cells8) = run_draw(pipeline_mask_scc, [0xDEAD_BEEF, 0x10, 0, 0], false)?;
    check_red_cols0_to_2("mask_scc draw", &bytes8)?;
    ensure!(
        cells8[0] == 0x5210_CAFE && cells8[1] == 0x10 + 7 * 24,
        "mask_scc cells={cells8:?}"
    );

    // Draw 9 (#524 W2-A): dominating RewidenedChain direct store + dead-return glc=1 +
    // multi-hop s_cbranch_execz -> s_branch -> s_mov exec, exec -> exp null done vm +
    // NarrowedChain exact-only-read glc=1 atomic.
    let (bytes9, cells9) = run_draw(
        pipeline_rewqm_chain,
        [0xDEAD_BEEF, 0x10, 0x10, 0xDEAD_BEEF],
        false,
    )?;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            let px = [bytes9[i], bytes9[i + 1], bytes9[i + 2], bytes9[i + 3]];
            let expected = if x == 0 { GREEN_BYTES } else { CLEAR_BYTES };
            ensure!(
                px == expected,
                "rewqm_chain draw pixel ({x}, {y}): {px:?}, expected {expected:?}"
            );
        }
    }
    ensure!(
        cells9[0] == 0xA2A0_0001
            && cells9[1] == 0x10 + 5 * 16
            && cells9[2] == 0x10 + 3 * 8
            && cells9[3] >= 0x11
            && cells9[3] < 0x10 + 3 * 8
            && (cells9[3] - 0x11) % 3 == 0,
        "rewqm_chain cells={cells9:?}"
    );

    // Draw 10 (#524 W2-A): co-phi loop dead-quad culling + direct store/exp under UntouchedWqm.
    let (bytes10, cells10) = run_draw(pipeline_cophi_cull, [0xDEAD_BEEF, 0x10, 0, 0], false)?;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            let px = [bytes10[i], bytes10[i + 1], bytes10[i + 2], bytes10[i + 3]];
            let expected = if x < 2 { RED_BYTES } else { CLEAR_BYTES };
            ensure!(
                px == expected,
                "cophi_cull draw pixel ({x}, {y}): {px:?}, expected {expected:?}"
            );
        }
    }
    ensure!(
        cells10[0] == 0xC0F1_D00D && cells10[1] == 0x10 + 7 * 40,
        "cophi_cull cells={cells10:?}"
    );

    gpu.wait_idle()?;
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(texture);
    gpu.destroy_buffer(cells);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_graphics_pipeline(pipeline_cophi_cull);
    gpu.destroy_graphics_pipeline(pipeline_rewqm_chain);
    gpu.destroy_graphics_pipeline(pipeline_mask_scc);
    gpu.destroy_graphics_pipeline(pipeline_cond_cull);
    gpu.destroy_graphics_pipeline(pipeline_rewqm_execz);
    gpu.destroy_graphics_pipeline(pipeline_wave32);
    gpu.destroy_graphics_pipeline(pipeline_discard);
    gpu.destroy_graphics_pipeline(pipeline_if_else);
    gpu.destroy_graphics_pipeline(pipeline_loop);
    gpu.destroy_graphics_pipeline(pipeline);
    gpu.destroy_root_signature(sig);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --wqm-side (exp/store/atomic + loop WQM #406 + #436 if/else, discard, wave32 + #504 rewqm_execz, cond_cull + #521 mask_scc + #524 rewqm_chain, cophi_cull) PASS | {pixels_checked} pixels exact per draw: columns 0-2 red (if/else col0 red cols1-2 green, rewqm_execz/rewqm_chain col0 green, cond_cull/cophi_cull cols0-1 red, mask_scc cols0-2 red), rest clear; stored={stored:#010x} atomic_sum={atomic_sum:#x} loop_atomic_sum={loop_atomic_sum:#x} if_else={cells3:?} discard={cells4:?} wave32={cells5:?} rewqm_execz={cells6:?} cond_cull={cells7:?} mask_scc={cells8:?} rewqm_chain={cells9:?} cophi_cull={cells10:?}"
    );
    Ok(())
}
