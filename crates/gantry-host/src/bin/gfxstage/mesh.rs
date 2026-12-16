//! RFC 0014 S8a, `gfxstage --mesh`: a one-wave GFX10 mesh program translated
//! by `emit_mesh_root`, drawn through `VkHost`'s `create_mesh_pipeline` and
//! `draw_mesh_tasks`, paired with a GFX10 fragment program.
//!
//! The mesh program is one wave32 of 32 threads. Lane *n* exports vertex *n*
//! of a zig-zag strip (`x = 0.4 n - 1`, `y = +-0.75`, parameter 0 the colour
//! `(0.2 n, 0, 0, 1)`) and primitive *n*, the triangle of vertices
//! `(n, n + 1, n + 2)`:
//!
//! ```text
//!   s_mov_b32 m0, s0 ; s_sendmsg 9          ; V | P << 12 from a root constant
//!   v_mbcnt_lo_u32_b32 v1, -1, 0            ; the lane index
//!   ...                                     ; position and colour of vertex v1
//!   exp pos0 / exp param0                   ; every lane, under the counts
//!   v_cmp_eq_u32 vcc, s1, v1 ; v_cndmask    ; bit 31 for the lane named by s1
//!   v_cmpx_ne_u32 s2, v1                    ; the lane named by s2 exports nothing
//!   exp prim v14
//! ```
//!
//! The pixel program reads parameter 0 with a flat `v_interp_mov_f32` (the
//! provoking vertex, the triangle's first) and writes it to render target 0.
//! Seven draws of one pipeline, each against a 32x16 `R8G8B8A8Unorm` target
//! cleared to `(0, 0, 255, 0)`, vary the root constants and are compared with a
//! CPU edge-function reference (pixels whose centre is within 1e-3 of an edge
//! are not compared):
//!
//! - `V = 6, P = 4`: the four triangles, each its provoking vertex's colour;
//! - `V = 0, P = 4`: nothing is drawn (`P'` is forced to 0, section 5.4);
//! - `V = 6, P = 4` with lane 2 exporting bit 31: triangle 2 is clear;
//! - `V = 5, P = 4`: triangle 3 names vertex 5, at the count, and is clear;
//! - `V = 6, P = 4` with lane 1 not exporting: its slot stays `(0, 0, 0)`, clear;
//! - `V = 6, P = 2`: only triangles 0 and 1;
//! - `V = 100, P = 99`: the counts clamp to the declared 6 and 4 (draw 1).
//!
//! `spirv/tests/mesh.rs` in `gfx10-spv` runs this program word for word on an
//! interpreter (`the_demo_program_matches_a_model_of_the_strip`); change both.
//!
//! RFC 0014 S8b adds the join form of section 5.4: a 128-lane group, which is
//! two wave64s. The same strip is 128 vertices long (`x = 2 n / 127 - 1`,
//! colour `(2 n / 255, 0, 0, 1)`) and 126 triangles, so the triangles of lanes
//! 64 to 127 are the right half of a 128x16 target; the program computes the
//! thread index as `wave_index * 64 + lane` from `s3` and sends the allocation
//! request under `s_cmp_eq_u32 wave_index, c`:
//!
//! ```text
//!   s_bfe_u32 s4, s3, 0x40018 ; s_cmp_eq_u32 s4, c ; s_cbranch_scc0 over
//!   s_mov_b32 m0, s0 ; s_sendmsg 9          ; one wave sends, the join sets
//!   v_mbcnt_lo/hi v1 ; v_mov v17, s4 ; v_lshlrev v17, 6, v17 ; v_add_nc v1, v17, v1
//!   ...                                     ; the strip, as above
//! ```
//!
//! Both polarities run as two pipelines (`c = 0`, where thread zero's wave
//! sends, and `c = 1`, where it does not, which proves the publisher is the
//! sending wave's lane 0), each drawn for seven requests (all 126 triangles,
//! `V = 0`, bit 31 on lane 100, lane 70 silent, `V = 100`, `P = 60`, counts
//! above the maxima) and compared with the same edge-function reference. The
//! unit tests in `spirv/tests/mesh.rs` run both programs
//! (`the_join_demo_program_matches_a_model_of_the_wide_strip`); change both.
//!
//! #362 adds the late election of section 5.4: after a prefix diamond
//! (a thread-index compare against the runtime threshold in `s1` behind a
//! saved EXEC, `s_cbranch_execz` over a dummy move, EXEC restored -- at
//! threshold 200 a whole wave's EXEC is empty there and takes the arm)
//! the guard block computes the thread index, compares it equal to
//! a constant into EXEC and branches on empty EXEC to the join, so only
//! that constant's wave sends; the send block between it and the join holds
//! a channel-less `exp pos0` and one primitive export, replayed at the join
//! by the elected lane alone. The late program exports no primitive after
//! the join, so only triangle `elected` (0 and 70, five draws each) can
//! draw. Two further refusals by name join the count above. The late
//! pipelines pin subgroup size 64 through `create_mesh_pipeline_ex`
//! (the module is wave-state); a device that cannot give the mesh stage
//! that size refuses by name there and the late section reports
//! `SKIPPED:` instead of drawing, as `--mesh --wave-state` does.
//!
//! #378 adds the B form: the send block ends in `s_cbranch_vccnz` on
//! `VCC = EXEC & ~Q` to the join or falls through to an arm block holding
//! `s_barrier`, a channel-less `exp pos0` and the one `exp prim`; the
//! join restores EXEC and holds the program's own `s_barrier`. The gate
//! wave is the root constant in `s1`: gate true for the elected thread's
//! wave replays the arm primitive at the join (triangle `elected`
//! draws), gate false draws nothing. Two pipelines (`elected` 0 and 70),
//! five draws each in the two polarities, exact against the reference.

use anyhow::{anyhow, ensure, Result};
use gantry_host::context::{validation_errors, Context};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DispatchArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, MeshPipelineDesc, MeshPipelineDescEx, RasterState, RenderTargetState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu};
use gfx10_spv::io::{Input, Io};
use gfx10_spv::ir::{build, Reg};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_mesh_root, MeshOptions, MeshShape, MeshTopology, RootBlock, RootShape,
    SgprBinding, SpirvModule,
};
use gfx10_spv::ShaderError;

use crate::f16io::{exp_inst, vintrp, vop1, DEADLINE_NS, S_ENDPGM};

pub(super) const CLEAR: [u8; 4] = [0, 0, 255, 0];
const NONE: u32 = u32::MAX;
pub(super) const M0: u32 = 124;

/// A zig-zag strip the mesh program draws: `triangles` triangles of
/// `vertices` vertices over a `width` x `height` target. Vertex `n` is at
/// `x = step_x * n - 1` and `y = +-0.75`, and its colour is the f32
/// `step_c * n` as an 8-bit unorm red.
pub(super) struct Strip {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) vertices: u32,
    pub(super) triangles: u32,
    pub(super) step_x: f32,
    pub(super) step_c: f32,
}

/// S8a's strip: six vertices, four triangles, one wave32.
pub(super) const SMALL: Strip = Strip {
    width: 32,
    height: 16,
    vertices: 6,
    triangles: 4,
    step_x: 0.4,
    step_c: 0.2,
};

/// S8b's strip: 128 vertices, 126 triangles, two wave64s.
pub(super) const WIDE: Strip = Strip {
    width: 128,
    height: 16,
    vertices: 128,
    triangles: 126,
    step_x: 2.0 / 127.0,
    step_c: 2.0 / 255.0,
};

pub(super) const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

pub(super) const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

pub(super) const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

pub(super) fn shape() -> MeshShape {
    MeshShape {
        group_size: 32,
        max_vertices: SMALL.vertices,
        max_primitives: SMALL.triangles,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

/// S8b's shape: a group of two wave64s with 128 vertices and 128 primitives.
pub(super) fn wide_shape() -> MeshShape {
    MeshShape {
        group_size: 128,
        max_vertices: 128,
        max_primitives: 128,
        topology: MeshTopology::Triangles,
        lds_bytes: 0,
    }
}

/// The strip, from the send and the lane index (the prologue) on: every lane
/// exports its vertex, then its primitive. `v1` is the thread index.
fn strip_words(prologue: &[u32], strip: &Strip) -> Vec<u32> {
    strip_words_with(prologue, strip, 4)
}

/// `strip_words` with parameter 0's green channel read from `v<green>`: v4,
/// which holds zero, for the plain strip.
pub(super) fn strip_words_with(prologue: &[u32], strip: &Strip, green: u32) -> Vec<u32> {
    strip_words_from(prologue, strip, green, 257)
}

/// `strip_words_with` with the red channel taken from the integer operand
/// `red_from` (a VGPR as `256 + n`) instead of the thread index: the vertex
/// colour a program computed, as in `gfxstage --mesh --lds`.
pub(super) fn strip_words_from(
    prologue: &[u32],
    strip: &Strip,
    green: u32,
    red_from: u32,
) -> Vec<u32> {
    let mut w = prologue.to_vec();
    w.extend([
        vop1(6, 2, 257),    // v_cvt_f32_u32 v2, v1
        vop2(8, 2, 255, 2), // v_mul_f32 v2, step_x, v2
        strip.step_x.to_bits(),
        vop2(3, 2, 243, 2),  // v_add_f32 v2, -1.0, v2
        vop2(27, 3, 129, 1), // v_and_b32 v3, 1, v1
        vop1(6, 3, 259),     // v_cvt_f32_u32 v3, v3
        vop2(8, 3, 255, 3),  // v_mul_f32 v3, 1.5, v3
        1.5f32.to_bits(),
        vop2(3, 3, 255, 3), // v_add_f32 v3, -0.75, v3
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),      // v_mov_b32 v4, 0
        vop1(1, 8, 242),      // v_mov_b32 v8, 1.0
        vop1(6, 6, red_from), // v_cvt_f32_u32 v6, red_from
        vop2(8, 6, 255, 6),   // v_mul_f32 v6, step_c, v6
        strip.step_c.to_bits(),
    ]);
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    w.extend(exp_inst(32, 0xF, [6, green, 4, 8], false, false));
    w.extend([
        vop2(37, 9, 129, 1),        // v_add_nc_u32 v9, 1, v1
        vop2(26, 10, 138, 9),       // v_lshlrev_b32 v10, 10, v9
        vop2(37, 11, 130, 1),       // v_add_nc_u32 v11, 2, v1
        vop2(26, 12, 148, 11),      // v_lshlrev_b32 v12, 20, v11
        vop2(28, 13, 256 + 1, 10),  // v_or_b32 v13, v1, v10
        vop2(28, 14, 256 + 13, 12), // v_or_b32 v14, v13, v12
        vopc(0x82, 1, 1),           // v_cmp_eq_u32 vcc, s1, v1
        vop1(1, 16, 255),           // v_mov_b32 v16, 0x80000000
        0x8000_0000,
        vop2(1, 15, 128, 16),       // v_cndmask_b32 v15, 0, v16, vcc
        vop2(28, 14, 256 + 14, 15), // v_or_b32 v14, v14, v15
        vopc(0xD5, 2, 1),           // v_cmpx_ne_u32 s2, v1
    ]);
    w.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false, true));
    w.push(S_ENDPGM);
    w
}

/// The one-wave mesh program's machine words (`spirv/tests/mesh.rs` has the
/// same list).
pub(super) fn mesh_words() -> Vec<u32> {
    strip_words(
        &[
            sop1(3, M0, 0), // s_mov_b32 m0, s0
            0xBF90_0009,    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
            0xD765_0001,    // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
        ],
        &SMALL,
    )
}

pub(super) const S_CMP_EQ_U32: u32 = 6;
const S_CMP_LT_U32: u32 = 10;

/// The two-wave64 program (section 5.4's join form): the allocation request
/// under `s_cmp_<compare> wave_index, c`, then the strip with the thread index
/// `wave_index * 64 + lane`.
pub(super) fn join_words(compare: u32, c: u32) -> Vec<u32> {
    strip_words(&join_prologue(compare, c), &WIDE)
}

/// The join form up to the thread index in `v1`: the guard, the send, the
/// lane index and `wave_index * 64 + lane`.
pub(super) fn join_prologue(compare: u32, c: u32) -> Vec<u32> {
    vec![
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe_u32 s4, s3, lit
        0x0004_0018,                                             // bits 27:24
        0xBF00_0000 | (compare << 16) | ((128 + c) << 8) | 4,    // s_cmp_<op> s4, c
        0xBF84_0002,                                             // s_cbranch_scc0 over the send
        sop1(3, M0, 0),                                          // s_mov_b32 m0, s0
        0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        (257 << 9) | 193,
        vop1(1, 17, 4),           // v_mov_b32 v17, s4
        vop2(26, 17, 134, 17),    // v_lshlrev_b32 v17, 6, v17
        vop2(37, 1, 256 + 17, 1), // v_add_nc_u32 v1, v17, v1
    ]
}

/// The late-elected program (#362): the same wide strip, but the allocation
/// request is elected in a guard block after a thread-index prefix diamond,
/// not in the entry block. The guard computes the thread index in `v19`
/// (`wave << 6` plus the lane), compares it equal to `elected` into EXEC and
/// branches on empty EXEC to the join; the elected wave alone falls into
/// the send block, which holds a channel-less `exp pos0` and the single
/// primitive export of `v14` (triangle `thread, thread + 1, thread + 2`)
/// between the send and the join. The join restores EXEC and exports each
/// lane's vertex and parameter -- no primitive export after the join, so
/// triangle `elected` alone can draw, through the arm primitive the elected
/// lane exported before the join. `spirv/tests/mesh.rs` runs the same shape
/// on an interpreter (`a_late_guard_elects_exactly_one_wave_...`); change
/// both together.
pub(super) fn late_words_demo(elected: u32, arm_pos_en: u32, lane_cmp: bool) -> Vec<u32> {
    let mut w = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        (257 << 9) | 193,
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe_u32 s4, s3, lit
        0x0004_0018,
        0x8000_0000 | (30 << 23) | (5 << 16) | ((128 + 6) << 8) | 4, // s_lshl_b32 s5, s4, 6
        vop1(1, 17, 5),                                              // v_mov_b32 v17, s5
        vop2(37, 19, 256 + 17, 1), // v_add_nc_u32 v19, v17, v1 (the thread index)
        vopc(0xC4, 1, 19),         // v_cmp_gt_u32 vcc, s1, v19 (runtime threshold in s1)
        sop1(0x24, 12, 106),       // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001,               // s_cbranch_execz over the dummy (whole-wave empty)
        vop1(1, 15, 133),          // v_mov_b32 v15, 5
        sop1(4, 126, 12),          // s_mov_b64 exec, s[12:13] (restore, upstream of the guard)
        0xBF82_0000,               // s_branch to the guard block
        sop1(0x24, 20, 126),       // s_and_saveexec_b64 s[20:21], exec
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe_u32 s4, s3, lit
        0x0004_0018,
        0x8000_0000 | (30 << 23) | (5 << 16) | ((128 + 6) << 8) | 4, // s_lshl_b32 s5, s4, 6
        vop1(1, 17, 5),                                              // v_mov_b32 v17, s5
        vop2(37, 19, 256 + 17, 1),                                   // v_add_nc_u32 v19, v17, v1
        vop2(37, 9, 129, 19),                                        // v_add_nc_u32 v9, 1, v19
        vop2(26, 10, 138, 9),                                        // v_lshlrev_b32 v10, 10, v9
        vop2(37, 11, 130, 19),                                       // v_add_nc_u32 v11, 2, v19
        vop2(26, 12, 148, 11),                                       // v_lshlrev_b32 v12, 20, v11
        vop2(28, 13, 256 + 19, 10),                                  // v_or_b32 v13, v19, v10
        vop2(28, 14, 256 + 13, 12),                                  // v_or_b32 v14, v13, v12
    ];
    let cmp_reg = if lane_cmp { 1 } else { 19 };
    if elected <= 64 {
        w.push(vopc(0xD2, 128 + elected, cmp_reg)); // v_cmpx_eq_u32 elected, v<cmp_reg>
    } else {
        w.push(vopc(0xD2, 255, cmp_reg));
        w.push(elected);
    }
    w.push(0xBF88_0006); // s_cbranch_execz over the 6-word send block, to the join
    w.push(sop1(3, M0, 0)); // s_mov_b32 m0, s0
    w.push(0xBF90_0009); // s_sendmsg 9
    w.extend(exp_inst(12, arm_pos_en, [19, 19, 19, 19], false, false));
    w.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false, true));
    // The join: restore EXEC, thread index in v1, the strip's vertices.
    w.extend([
        sop1(4, 126, 20), // s_mov_b64 exec, s[20:21]
        vop1(1, 1, 256 + 19),
        vop1(6, 2, 257),
        vop2(8, 2, 255, 2),
        WIDE.step_x.to_bits(),
        vop2(3, 2, 243, 2),
        (-1.0f32).to_bits(),
        vop2(27, 3, 129, 1),
        vop1(6, 3, 259),
        vop2(8, 3, 255, 3),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 3),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop1(6, 6, 257),
        vop2(8, 6, 255, 6),
        WIDE.step_c.to_bits(),
    ]);
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    w.extend(exp_inst(32, 0xF, [6, 4, 4, 8], false, false));
    w.push(S_ENDPGM);
    w
}

const fn bsop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
}

const fn bvop3(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | vdst,
        src[2] << 18 | src[1] << 9 | src[0],
    ]
}

/// The B-form program (#378): the same wide strip with the arm barrier in
/// its own block. The entry computes the thread index (`v_lshl_add_u32`
/// of the extracted wave index), saves EXEC and builds the arm primitive
/// word of `v0`; the guard restores EXEC, takes the gate pair `Q` from
/// `wave == s1` (the gate wave root constant), saves EXEC again, and
/// elects `elected` into EXEC; the send block packs M0, forms
/// `VCC = EXEC & ~Q`, sends and branches on VCC to the join (gate false)
/// or falls through to `B` (gate true): `s_barrier`, a channel-less
/// `pos0`, the arm `prim`, and a jump to the join, which restores EXEC,
/// holds the program's own `s_barrier` and exports the strip. No
/// primitive export after the join, so only triangle `elected` can draw,
/// and only when the gate is true for its wave.
/// `spirv/tests/mesh.rs` runs the same shape on an interpreter
/// (`a_bform_arm_barrier_replays_only_under_the_gate_...`); change both.
pub(super) fn bform_words_demo(elected: u32) -> Vec<u32> {
    let mut w = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0xD766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
        (257 << 9) | 193,
        0x8000_0000 | (0x27 << 23) | (4 << 16) | (255 << 8) | 3, // s_bfe s4, s3
        0x0004_0018,
    ];
    w.extend(bvop3(0x346, 0, [4, 134, 257])); // v_lshl_add_u32 v0, s4, 6, v1
    w.extend([
        sop1(0x24, 20, 126),   // s_and_saveexec_b64 s[20:21], exec
        vop2(37, 9, 129, 0),   // v9 = 1 + v0
        vop2(26, 10, 138, 9),  // v10 = v9 << 10
        vop2(37, 11, 130, 0),  // v11 = 2 + v0
        vop2(26, 12, 148, 11), // v12 = v11 << 20
        vop2(28, 13, 256, 10), // v13 = v0 | v10
        vop2(28, 14, 269, 12), // v14 = v13 | v12
        bsop2(0x0E, 11, 0, 255),
        0xFFFF_F000,                            // s11 = s0 & ~0x3FF
        vop1(1, 18, 0),                         // v18 = s0 (count source)
        0xBF82_0000,                            // s_branch to the guard (next block)
        sop1(4, 126, 20),                       // guard: s_mov_b64 exec, s[20:21]
        bsop2(0x0E, 8, 4, 129),                 // s_and_b32 s8, s4, 1
        0xBF00_0000 | (6 << 16) | (1 << 8) | 8, // s_cmp_eq_u32 s8, s1 (the gate)
        bsop2(0x0B, 22, 126, 128),              // s_cselect_b64 Q, exec, 0
        sop1(4, 20, 126),                       // s_mov_b64 s[20:21], exec (Esave)
        vop1(2, 9, 275),                        // v_readfirstlane s9, v19 (count half)
    ]);
    // The count-half select (`v_cndmask v19, v18, v18, Q`), spliced in
    // before its `v_readfirstlane` consumer.
    w.insert(w.len() - 1, bvop3(0x101, 19, [274, 274, 22])[0]);
    w.insert(w.len() - 1, bvop3(0x101, 19, [274, 274, 22])[1]);
    if elected <= 64 {
        w.push(vopc(0xD2, 128 + elected, 0)); // v_cmpx_eq_u32 elected, v0
    } else {
        w.push(vopc(0xD2, 255, 0));
        w.push(elected);
    }
    w.push(0xBF88_000C); // s_cbranch_execz +12 over S and B, to the join
                         // S: pack M0, VCC = EXEC & ~Q, send, branch on VCC to the join.
    w.extend([
        bsop2(0x0E, 124, 9, 255),
        0x3FF,                     // s_and_b32 m0, s9, 0x3FF
        bsop2(0x10, 124, 124, 11), // s_or_b32 m0, m0, s11
        bsop2(0x15, 106, 126, 22), // s_andn2_b64 vcc, exec, Q
        0xBF90_0009,               // s_sendmsg 9
        0xBF87_0006,               // s_cbranch_vccnz +6 over B, to the join
    ]);
    // B: the arm barrier, a channel-less pos0, the arm prim, to the join.
    w.extend([
        0xBF8A_0000, // s_barrier
    ]);
    w.extend(exp_inst(12, 0, [19, 19, 19, 19], false, false));
    w.extend(exp_inst(20, 0x1, [14, 0, 0, 0], false, true));
    w.push(0xBF82_0000); // s_branch to the join (next block)
                         // J: restore EXEC, the program's own barrier, then the strip.
    w.extend([
        sop1(4, 126, 20), // s_mov_b64 exec, s[20:21]
        0xBF8A_0000,      // s_barrier
        vop1(1, 1, 256),  // v_mov_b32 v1, v0
        vop1(6, 2, 257),
        vop2(8, 2, 255, 2),
        WIDE.step_x.to_bits(),
        vop2(3, 2, 243, 2),
        (-1.0f32).to_bits(),
        vop2(27, 3, 129, 1),
        vop1(6, 3, 259),
        vop2(8, 3, 255, 3),
        1.5f32.to_bits(),
        vop2(3, 3, 255, 3),
        (-0.75f32).to_bits(),
        vop1(1, 4, 128),
        vop1(1, 8, 242),
        vop1(6, 6, 257),
        vop2(8, 6, 255, 6),
        WIDE.step_c.to_bits(),
    ]);
    w.extend(exp_inst(12, 0xF, [2, 3, 4, 8], false, false));
    w.extend(exp_inst(32, 0xF, [6, 4, 4, 8], false, false));
    w.push(S_ENDPGM);
    w
}

/// The B-form program's draws: triangle `elected` draws only when the
/// gate wave (`cull`, the root constant in `s1`) is its own wave and the
/// counts cover it; gate false draws nothing at all.
fn bform_cases(elected: u32) -> Vec<Case> {
    let wave = elected / 64;
    let mut cases = Vec::new();
    for (name, v, p, gate_wave, drawn) in [
        ("V128 P128 gate", 128u32, 128u32, wave, true),
        ("V128 P70 gate", 128, 70, wave, elected < 70),
        ("V70 P128 gate", 70, 128, wave, elected + 2 < 70),
        ("V128 P128 no-gate", 128, 128, 1 - wave, false),
        ("V0 P128 gate", 0, 128, wave, false),
    ] {
        let vv = v.min(WIDE.vertices);
        let pp = if vv == 0 { 0 } else { p.min(WIDE.vertices) };
        let drawn = if drawn && elected < pp && elected + 2 < vv {
            vec![elected]
        } else {
            Vec::new()
        };
        cases.push(Case {
            name,
            m0: m0(v, p),
            cull: gate_wave,
            skip: 0,
            drawn,
        });
    }
    cases
}

/// The late program's draws: triangle `elected` alone can draw, and only
/// when the arm primitive is in range (`elected < P'`, `elected + 2 < V'`).
/// The `cull` field carries the prefix diamond's runtime threshold (root
/// constant `s1`): 200 leaves every wave's EXEC empty there (the execz
/// arm over the dummy), 10 leaves lanes above it in both waves.
fn late_cases(elected: u32) -> Vec<Case> {
    [
        ("V128 P128 T200", 128, 128, 200),
        ("V70 P128 T10", 70, 128, 10),
        ("V128 P70 T10", 128, 70, 10),
        ("V0 P128 T10", 0, 128, 10),
        ("V3000 P3000 T200", 3000, 3000, 200),
    ]
    .iter()
    .map(|&(name, v, p, threshold)| {
        let vv = v.min(WIDE.vertices);
        let pp = if vv == 0 { 0 } else { p.min(WIDE.vertices) };
        let drawn = if elected < pp && elected + 2 < vv {
            vec![elected]
        } else {
            Vec::new()
        };
        Case {
            name,
            m0: m0(v, p),
            cull: threshold,
            skip: 0,
            drawn,
        }
    })
    .collect()
}

/// `v_interp_mov_f32 v0..v3, p0, attr0.0..3 ; exp mrt0 v0..v3 done`.
pub(super) fn pixel_words() -> Vec<u32> {
    let mut w: Vec<u32> = (0..4).map(|c| vintrp(2, c, 0, c, 2)).collect();
    w.extend(exp_inst(0, 0xF, [0, 1, 2, 3], false, true));
    w.push(S_ENDPGM);
    w
}

pub(super) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn root() -> Result<(RootBlock, [(u8, SgprBinding); 3])> {
    let root = RootBlock::layout(&[RootShape::Constants(3)], false)?;
    let binding = |dword| SgprBinding::Constant { field: 0, dword };
    Ok((root, [(0, binding(0)), (1, binding(1)), (2, binding(2))]))
}

pub(super) fn compile_mesh(
    words: &[u32],
    shape: MeshShape,
    wave64: bool,
) -> Result<SpirvModule, ShaderError> {
    let program = build(&bytes(words), wave64, 1)?;
    let mut io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    // A program that reads `s3` (the wave index, bits 27:24) says so.
    if let Some(&(_, value)) = program.inputs.iter().find(|(reg, _)| *reg == Reg::S(3)) {
        io.inputs.push((value, Input::MergedWaveInfo));
    }
    let (root, bindings) = root().map_err(|_| ShaderError::Malformed("root"))?;
    // The pipeline description says how the Y axis maps (RFC 0014 section
    // 5.5), as the vertex stage's demo does.
    emit_mesh_root(
        &program,
        &io,
        &root,
        &bindings,
        shape,
        MeshOptions { flip_y: true },
    )
}

pub(super) fn compile_pixel(constants: u32) -> Result<SpirvModule> {
    let program = build(&bytes(&pixel_words()), false, 1)?;
    let io = Io {
        inputs: Vec::new(),
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let root = RootBlock::layout(&[RootShape::Constants(constants)], false)?;
    Ok(emit_fragment_root(&program, &io, &root, &[])?)
}

/// Refusals of RFC 0014 section 6 that need no device, each by name.
fn check_refusals() -> Result<usize> {
    let refused = |words: &[u32], s: MeshShape, wave64: bool| match compile_mesh(words, s, wave64) {
        Err(ShaderError::Unsupported { what, .. }) => Ok(what),
        Err(e) => Err(anyhow!("expected a refusal, got {e}")),
        Ok(_) => Err(anyhow!("expected a refusal, got a module")),
    };
    let one = mesh_words();
    let join = join_words(S_CMP_EQ_U32, 0);
    let lane_late = late_words_demo(0, 0, true);
    let arm_pos_late = late_words_demo(70, 0xF, false);
    let cases = [
        // A group of two waves whose send is unconditional.
        (
            &one,
            MeshShape {
                group_size: 64,
                ..shape()
            },
            false,
            "mesh alloc request placement",
        ),
        // A send under a range (`wave_index < 0`... every wave below `c`).
        (
            &join_words(S_CMP_LT_U32, 1),
            wide_shape(),
            true,
            "mesh alloc request placement",
        ),
        // A wave the group does not have.
        (
            &join_words(S_CMP_EQ_U32, 2),
            wide_shape(),
            true,
            "mesh alloc request placement",
        ),
        (
            &one,
            MeshShape {
                topology: MeshTopology::Lines,
                ..shape()
            },
            false,
            "mesh output topology",
        ),
        (
            &join,
            MeshShape {
                max_vertices: 257,
                ..wide_shape()
            },
            true,
            "mesh output counts",
        ),
        // A late guard on the lane alone elects a lane in every wave.
        (
            &lane_late,
            wide_shape(),
            true,
            "mesh alloc request placement",
        ),
        // A channelled position export in the arm cannot be replayed.
        (&arm_pos_late, wide_shape(), true, "mesh arm export"),
    ];
    for (words, s, wave64, want) in cases {
        let got = refused(words, s, wave64)?;
        ensure!(got == want, "refusal {got:?}, expected {want:?}");
    }
    Ok(cases.len())
}

impl Strip {
    /// Console-space vertex `n` of the strip.
    fn vertex(&self, n: u32) -> (f64, f64) {
        let x = f64::from(self.step_x * n as f32 - 1.0);
        (x, if n % 2 == 1 { 0.75 } else { -0.75 })
    }

    /// The colour byte triangle `t`'s provoking vertex (vertex `t`) carries:
    /// the f32 `step_c t` as an 8-bit unorm.
    pub(super) fn red_byte(&self, t: u32) -> u8 {
        (f64::from(self.step_c * t as f32) * 255.0).round() as u8
    }

    /// The reference image: triangle `t` of `drawn` is `colour(t)`, every other
    /// pixel the clear colour, and a pixel whose centre is within 1e-3 of a
    /// drawn or undrawn triangle's edge is `None`.
    pub(super) fn reference_by(
        &self,
        drawn: &[u32],
        colour: impl Fn(u32) -> [u8; 4],
    ) -> Vec<Option<[u8; 4]>> {
        let mut image = Vec::new();
        for py in 0..self.height {
            for px in 0..self.width {
                let x = (f64::from(px) + 0.5) / f64::from(self.width) * 2.0 - 1.0;
                let y = 1.0 - (f64::from(py) + 0.5) / f64::from(self.height) * 2.0;
                let mut cell = Some(CLEAR);
                for t in 0..self.triangles {
                    let [a, b, c] = [self.vertex(t), self.vertex(t + 1), self.vertex(t + 2)];
                    let edge = |p: (f64, f64), q: (f64, f64)| {
                        let (dx, dy) = (q.0 - p.0, q.1 - p.1);
                        ((x - p.0) * dy - (y - p.1) * dx) / dx.hypot(dy)
                    };
                    let d = [edge(a, b), edge(b, c), edge(c, a)];
                    if d.iter().any(|v| v.abs() < 1e-3) {
                        cell = None;
                        break;
                    }
                    let inside = d.iter().all(|&v| v > 0.0) || d.iter().all(|&v| v < 0.0);
                    if inside && drawn.contains(&t) {
                        cell = Some(colour(t));
                    }
                }
                image.push(cell);
            }
        }
        image
    }
}

pub(super) struct Case {
    name: &'static str,
    m0: u32,
    cull: u32,
    skip: u32,
    /// The triangles that are drawn.
    drawn: Vec<u32>,
}

pub(super) const fn m0(vertices: u32, primitives: u32) -> u32 {
    vertices | primitives << 12
}

/// The triangles of a strip of `triangles` that a request draws: triangle `t`
/// needs `t < P'`, all three of its vertices below `V'`, and a lane that
/// exports it with neither bit 31 nor silence.
fn triangles(strip: &Strip, v: u32, p: u32, cull: u32, skip: u32) -> Vec<u32> {
    let v = v.min(strip.vertices);
    let p = if v == 0 { 0 } else { p.min(strip.vertices) };
    (0..strip.triangles)
        .filter(|&t| t < p && t + 2 < v && t != cull && t != skip)
        .collect()
}

pub(super) fn cases(strip: &Strip, specs: &[(&'static str, u32, u32, u32, u32)]) -> Vec<Case> {
    specs
        .iter()
        .map(|&(name, v, p, cull, skip)| Case {
            name,
            m0: m0(v, p),
            cull,
            skip,
            drawn: triangles(strip, v, p, cull, skip),
        })
        .collect()
}

pub(super) fn small_cases() -> Vec<Case> {
    cases(
        &SMALL,
        &[
            ("V6 P4", 6, 4, NONE, NONE),
            ("V0 P4", 0, 4, NONE, NONE),
            ("bit31 lane 2", 6, 4, 2, NONE),
            ("V5 P4", 5, 4, NONE, NONE),
            ("lane 1 silent", 6, 4, NONE, 1),
            ("V6 P2", 6, 2, NONE, NONE),
            ("V100 P99", 100, 99, NONE, NONE),
        ],
    )
}

pub(super) fn wide_cases() -> Vec<Case> {
    cases(
        &WIDE,
        &[
            ("V128 P128", 128, 128, NONE, NONE),
            ("V0 P128", 0, 128, NONE, NONE),
            ("bit31 lane 100", 128, 128, 100, NONE),
            ("lane 70 silent", 128, 128, NONE, 70),
            ("V100 P128", 100, 128, NONE, NONE),
            ("V128 P60", 128, 60, NONE, NONE),
            ("V3000 P3000", 3000, 3000, NONE, NONE),
        ],
    )
}

pub(super) fn draw(
    gpu: &dyn HostGpu,
    pipeline: gantry_host_api::GraphicsPipelineId,
    strip: &Strip,
    constants: &[u32],
) -> Result<Vec<u8>> {
    let (width, height) = (strip.width, strip.height);
    let format = Format::R8G8B8A8Unorm;
    let colour = SubresourceRange::single(TextureAspect::Color);
    let target = gpu.create_texture(
        &TextureDesc::texture_2d(
            width,
            height,
            format,
            TextureUsage {
                render_target: true,
                copy_source: true,
                ..TextureUsage::NONE
            },
        )
        .starting_in(ResourceState::RenderTarget),
    )?;
    let view = gpu.create_texture_view(&TextureViewDesc::level_zero(target, format))?;
    let size = u64::from(width * height * 4);
    let readback = gpu.create_buffer(
        &BufferDesc::new(size, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    gpu.begin_command_list(list)?;
    let clear = [ColorAttachment::clear(
        view,
        CLEAR.map(|c| f32::from(c) / 255.0),
    )];
    gpu.begin_render_pass(list, &RenderPassDesc::color(&clear))?;
    gpu.set_viewports(
        list,
        &[Viewport::new(0.0, 0.0, width as f32, height as f32)],
    )?;
    gpu.set_scissors(list, &[ScissorRect::new(0, 0, width, height)])?;
    gpu.bind_graphics_pipeline(list, pipeline)?;
    gpu.set_root_constants(list, RootConstants::new(0, constants))?;
    gpu.draw_mesh_tasks(list, DispatchArgs::new(1, 1, 1))?;
    gpu.end_render_pass(list)?;
    gpu.barriers(
        list,
        &[
            Barrier::texture(
                target,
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
            row_pitch: width * 4,
            slice_pitch: 0,
            texture: TextureSubresource {
                texture: target,
                subresource: colour,
                offset: Offset3::new(0, 0, 0),
            },
            extent: Extent3::texture_2d(width, height),
        },
    )?;
    gpu.end_command_list(list)?;
    let fence = gpu.create_fence(0)?;
    gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, 1))?;
    gpu.wait_fence(fence, 1, Some(DEADLINE_NS))?;
    let mut pixels = vec![0u8; size as usize];
    {
        let mut win = gpu.map_buffer(readback, 0, size)?;
        win.read(0, &mut pixels)?;
        gpu.unmap_buffer(win);
    }
    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(view);
    gpu.destroy_texture(target);
    Ok(pixels)
}

/// What one pipeline's draws compared.
pub(super) struct Tally {
    pub(super) compared: usize,
    /// Pixels covered by a drawn triangle in the first draw, and how many of
    /// them are in the right half of the target.
    pub(super) covered: usize,
    pub(super) covered_right: usize,
    pub(super) summary: Vec<String>,
}

/// Draw every case of `strip` with `pipeline` and compare each pixel whose
/// centre is clear of every edge with the reference.
fn check_draws(
    gpu: &dyn HostGpu,
    pipeline: gantry_host_api::GraphicsPipelineId,
    strip: &Strip,
    cases: &[Case],
) -> Result<Tally> {
    check_draws_by(gpu, pipeline, strip, cases, |t| {
        [strip.red_byte(t), 0, 0, 255]
    })
}

/// `check_draws` with the colour of triangle `t` given by `colour`.
pub(super) fn check_draws_by(
    gpu: &dyn HostGpu,
    pipeline: gantry_host_api::GraphicsPipelineId,
    strip: &Strip,
    cases: &[Case],
    colour: impl Fn(u32) -> [u8; 4],
) -> Result<Tally> {
    let mut tally = Tally {
        compared: 0,
        covered: 0,
        covered_right: 0,
        summary: Vec::new(),
    };
    for (n, case) in cases.iter().enumerate() {
        let got = draw(gpu, pipeline, strip, &[case.m0, case.cull, case.skip])?;
        let want = strip.reference_by(&case.drawn, &colour);
        let mut covered = 0;
        for (i, want) in want.iter().enumerate() {
            let Some(want) = want else { continue };
            let have: [u8; 4] = got[i * 4..i * 4 + 4].try_into()?;
            ensure!(
                have == *want,
                "{}: pixel ({}, {}) is {have:?}, expected {want:?}",
                case.name,
                i as u32 % strip.width,
                i as u32 / strip.width
            );
            tally.compared += 1;
            covered += usize::from(*want != CLEAR);
            if n == 0 && *want != CLEAR && (i as u32 % strip.width) >= strip.width / 2 {
                tally.covered_right += 1;
            }
        }
        ensure!(
            covered > 0 || case.drawn.is_empty(),
            "{}: no covered pixel was compared",
            case.name
        );
        if n == 0 {
            tally.covered = covered;
        }
        tally.summary.push(format!("{} {covered}", case.name));
    }
    Ok(tally)
}

pub(super) fn mesh_pipeline(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
    mesh: &SpirvModule,
    pixel: &SpirvModule,
) -> Result<gantry_host_api::GraphicsPipelineId> {
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    Ok(gpu.create_mesh_pipeline(&MeshPipelineDesc {
        root_signature: sig,
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&mesh.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&pixel.words),
            "main",
        ),
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?)
}

/// A mesh pipeline at an exact subgroup size (the late form is
/// wave-state), through `create_mesh_pipeline_ex`.
fn mesh_pipeline_sized(
    gpu: &dyn HostGpu,
    sig: gantry_host_api::RootSignatureId,
    mesh: &SpirvModule,
    pixel: &SpirvModule,
    size: u32,
) -> Result<gantry_host_api::GraphicsPipelineId, GpuError> {
    let targets = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = MeshPipelineDesc {
        root_signature: sig,
        task: None,
        mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&mesh.words), "main"),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&pixel.words),
            "main",
        ),
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    gpu.create_mesh_pipeline_ex(&MeshPipelineDescEx::new(base).with_subgroup_size(size))
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let refusals = check_refusals()?;
    let mesh = compile_mesh(&mesh_words(), shape(), false)?;
    let joins = [
        compile_mesh(&join_words(S_CMP_EQ_U32, 0), wide_shape(), true)?,
        compile_mesh(&join_words(S_CMP_EQ_U32, 1), wide_shape(), true)?,
    ];
    let lates = [
        compile_mesh(&late_words_demo(0, 0, false), wide_shape(), true)?,
        compile_mesh(&late_words_demo(70, 0, false), wide_shape(), true)?,
    ];
    let bforms = [
        compile_mesh(&bform_words_demo(0), wide_shape(), true)?,
        compile_mesh(&bform_words_demo(70), wide_shape(), true)?,
    ];
    let pixel = compile_pixel(3)?;
    if let Ok(dir) = std::env::var("GANTRY_SPV_DIR") {
        std::fs::create_dir_all(&dir)?;
        for (name, module) in [
            ("gfxstage_mesh", &mesh),
            ("gfxstage_mesh_join0", &joins[0]),
            ("gfxstage_mesh_join1", &joins[1]),
            ("gfxstage_mesh_late0", &lates[0]),
            ("gfxstage_mesh_late70", &lates[1]),
            ("gfxstage_mesh_bform0", &bforms[0]),
            ("gfxstage_mesh_bform70", &bforms[1]),
            ("gfxstage_mesh_pixel", &pixel),
        ] {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("{name}.spv")),
                bytes(&module.words),
            )?;
        }
    }
    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let host = VkHost::new(context)?;
    if !HostGpu::features(&host).mesh_shaders {
        println!("device: {device_name} | gfxstage --mesh SKIPPED: the device has no mesh shaders");
        return Ok(());
    }
    let gpu: &dyn HostGpu = &host;
    let params = [RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 3,
    }];
    let sig = gpu.create_root_signature(&RootSignatureDesc::new(&params))?;
    let small = mesh_pipeline(gpu, sig, &mesh, &pixel)?;
    let small_tally = check_draws(gpu, small, &SMALL, &small_cases())?;

    // S8b: both polarities of the join form, on a 128-lane group.
    let wide = wide_cases();
    let mut wide_compared = 0;
    let mut wide_summary = Vec::new();
    let mut right = Vec::new();
    for (c, module) in joins.iter().enumerate() {
        let pipeline = mesh_pipeline(gpu, sig, module, &pixel)?;
        let tally = check_draws(gpu, pipeline, &WIDE, &wide)?;
        ensure!(
            tally.covered_right > 0,
            "send in wave {c}: no triangle of lanes 64 to 127 was compared"
        );
        wide_compared += tally.compared;
        right.push(format!(
            "wave {c} sends: {} covered pixels, {} in lanes 64-127's half",
            tally.covered, tally.covered_right
        ));
        wide_summary.push(format!("wave {c} [{}]", tally.summary.join(", ")));
        gpu.wait_idle()?;
        gpu.destroy_graphics_pipeline(pipeline);
    }

    // #362: the late-elected send. Only the arm primitive's triangle can
    // draw, so a wrong wave publishing, a missing replay or a replay by
    // every lane each change the readback. The module is wave-state, so
    // its pipeline pins the exact subgroup size 64; a device that cannot
    // give the mesh stage that size (lavapipe) refuses it by name and the
    // section SKIPs, as `--mesh --wave-state` does.
    let mut late_compared = 0;
    let mut late_summary = Vec::new();
    let mut late_skipped = false;
    for (module, elected) in lates.iter().zip([0u32, 70]) {
        ensure!(
            module.required_subgroup_size == Some(64),
            "the late module asks for subgroup size {:?}, expected Some(64)",
            module.required_subgroup_size
        );
        let pipeline = match mesh_pipeline_sized(gpu, sig, module, &pixel, 64) {
            Ok(pipeline) => pipeline,
            Err(GpuError::Unsupported("mesh subgroup size" | "subgroup operations")) => {
                late_skipped = true;
                break;
            }
            Err(e) => return Err(e.into()),
        };
        let cases = late_cases(elected);
        let tally = check_draws_by(gpu, pipeline, &WIDE, &cases, |t| {
            [WIDE.red_byte(t), 0, 0, 255]
        })?;
        ensure!(
            tally.covered > 0,
            "elected {elected}: the arm primitive's triangle was not drawn"
        );
        late_compared += tally.compared;
        late_summary.push(format!("elected {elected} [{}]", tally.summary.join(", ")));
        gpu.wait_idle()?;
        gpu.destroy_graphics_pipeline(pipeline);
    }
    let late_segment = if late_skipped {
        "late-elected send SKIPPED: the device cannot give the mesh stage subgroup size 64 (create_mesh_pipeline_ex refused it by name)".to_string()
    } else {
        format!(
            "late-elected send (thread == 0 and == 70): {} draws, {late_compared} pixels equal the reference ({})",
            2 * late_cases(0).len(),
            late_summary.join("; ")
        )
    };

    // #378: the B form, whose arm barrier sits in its own block between
    // the send block's wave-uniform branch and the join. Both gate
    // polarities are drawn per elected thread (the gate wave is the
    // root constant in `s1`): gate true replays the arm primitive,
    // gate false draws nothing. Wave-state like the late form, so the
    // same sized-pipeline SKIPPED applies.
    let mut bform_compared = 0;
    let mut bform_summary = Vec::new();
    let mut bform_skipped = false;
    for (module, elected) in bforms.iter().zip([0u32, 70]) {
        ensure!(
            module.required_subgroup_size == Some(64),
            "the B-form module asks for subgroup size {:?}, expected Some(64)",
            module.required_subgroup_size
        );
        let pipeline = match mesh_pipeline_sized(gpu, sig, module, &pixel, 64) {
            Ok(pipeline) => pipeline,
            Err(GpuError::Unsupported("mesh subgroup size" | "subgroup operations")) => {
                bform_skipped = true;
                break;
            }
            Err(e) => return Err(e.into()),
        };
        let cases = bform_cases(elected);
        let tally = check_draws_by(gpu, pipeline, &WIDE, &cases, |t| {
            [WIDE.red_byte(t), 0, 0, 255]
        })?;
        ensure!(
            tally.covered > 0,
            "elected {elected}: the arm primitive's triangle was not drawn under the gate"
        );
        bform_compared += tally.compared;
        bform_summary.push(format!("elected {elected} [{}]", tally.summary.join(", ")));
        gpu.wait_idle()?;
        gpu.destroy_graphics_pipeline(pipeline);
    }
    let bform_segment = if bform_skipped {
        "B-form arm barrier SKIPPED: the device cannot give the mesh stage subgroup size 64 (create_mesh_pipeline_ex refused it by name)".to_string()
    } else {
        format!(
            "B-form arm barrier (thread == 0 and == 70, both gate polarities): {} draws, {bform_compared} pixels equal the reference ({})",
            2 * bform_cases(0).len(),
            bform_summary.join("; ")
        )
    };

    // RFC 0014 section 5.5 / RFC 0015 section 10.2: 16-bit parameter rows.
    let half = crate::meshhalf::run(gpu)?;
    let split = crate::f16split::run_mesh(gpu)?;

    gpu.wait_idle()?;
    gpu.destroy_graphics_pipeline(small);
    gpu.destroy_root_signature(sig);
    drop(host);
    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "device: {device_name} | gfxstage --mesh (RFC 0014 S8a, S8b, late election #362, B-form arm barrier #378, 16-bit parameters, #363 split half rows) PASS | one-wave mesh program: {} draws, {} pixels equal the edge-function reference (covered pixels per draw: {}) | 128-lane join form, send under wave_index == 0 and == 1: {} draws, {wide_compared} pixels equal the reference ({}; covered pixels per draw: {}), {refusals} refusals by name | {late_segment} | {bform_segment} | {half} | {split}",
        small_cases().len(),
        small_tally.compared,
        small_tally.summary.join(", "),
        2 * wide.len(),
        right.join("; "),
        wide_summary.join("; ")
    );
    Ok(())
}
