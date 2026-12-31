//! Graphics-stage integer mask and fragment `!HelperInvocation` GPU readback proof (#446).
//!
//! Every hand-encoded shader word array below is mirrored word-for-word in
//! `crates/gfx10-spv/src/spirv/tests/gfx_int_masks.rs`.

use anyhow::{anyhow, ensure, Result};
use ash::vk;
use gantry_host::context::{validation_errors, Context, SubgroupOps};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DrawArgs, Extent3, Offset3,
    RenderPassDesc, RootConstants, ScissorRect, SubmitDesc, TextureSubresource, VertexBufferView,
    Viewport,
};
use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::{GpuError, HostGpu};
use gfx10_spv::io::{Attribute, Barycentric, Input, Interp, Io};
use gfx10_spv::ir::{build, Program, Reg};
use gfx10_spv::spirv::{
    emit_fragment_root, emit_vertex_root, RootBlock, RootShape, SgprBinding, SpirvModule,
    VertexOptions,
};
use gfx10_spv::{ShaderError, Usage};

const SIZE: u32 = 64;
const ROW_BYTES: u32 = SIZE * 16;
const ROW_PITCH: u32 = (ROW_BYTES + 255) & !255;
const READBACK_BYTES: u64 = (ROW_PITCH * SIZE) as u64;
const DEADLINE_NS: u64 = 10_000_000_000;
const CLEAR_F32: [f32; 4] = [-1.0, -1.0, -1.0, -1.0];

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

#[rustfmt::skip]
const VS_POS_WORDS: [u32; 5] = [
    vop1(1, 2, 128),               // v_mov_b32 v2, 0
    vop1(1, 3, 242),               // v_mov_b32 v3, 1.0
    0xF800_08CF, 0x0302_0100,      // exp pos0 v0, v1, v2, v3 done
    S_ENDPGM,
];

#[rustfmt::skip]
const VS_INTMASK_WORDS: [u32; 10] = [
    vop1(1, 2, 128),                       // v_mov_b32 v2, 0
    vop1(1, 3, 242),                       // v_mov_b32 v3, 1.0
    0xD765_0004, (128 << 9) | EXEC_LO,     // v_mbcnt_lo_u32_b32 v4, exec_lo, 0
    vop1(0x06, 4, 260),                    // v_cvt_f32_u32 v4, v4
    0xF800_08CF, 0x0302_0100,              // exp pos0 v0, v1, v2, v3 done
    0xF800_020F, 0x0202_0204,              // exp param0 v4, v2, v2, v2
    S_ENDPGM,
];

#[rustfmt::skip]
const VS_W64_SPLIT_EXEC_WORDS: [u32; 13] = [
    vop1(1, 2, 128),                       // v_mov_b32 v2, 0
    vop1(1, 3, 242),                       // v_mov_b32 v3, 1.0
    vop1(1, 4, 128 + 5),                   // v4 = 5 on all 64 lanes
    sop1(0x04, 4, EXEC_LO),                // s[4:5] = exec
    sop1(0x03, EXEC_HI, 128),              // s_mov_b32 exec_hi, 0 (lo untouched)
    vop1(1, 4, 128 + 7),                   // v4 = 7 on lanes 0..31 (32..63 preserve 5!)
    sop1(0x04, EXEC_LO, 4),                // restore exec
    vop1(0x06, 4, 260),                    // v_cvt_f32_u32 v4, v4
    0xF800_08CF, 0x0302_0100,              // exp pos0 v0, v1, v2, v3 done
    0xF800_020F, 0x0202_0204,              // exp param0 v4, v2, v2, v2
    S_ENDPGM,
];

/// #528: Fragment wave32 sibling saveexec opcodes (`andn1`, `andn2`, `xor`) preserving
/// `HelperOff + Exact` and excluding helper lanes from edge draws (word-for-word in `gfx_int_masks.rs`).
#[rustfmt::skip]
const FS_SAVEEXEC_SIBLINGS_W32_WORDS: [u32; 20] = [
    sop1(0x04, 4, EXEC_LO),                // s_mov_b64 s[4:5], exec (HelperOff+Exact)
    sop1(0x0F, 6, 4),                      // s_bcnt1_i32_b32 s6, s4 (non-helper count)
    0xD765_0000, (128 << 9) | EXEC_LO,     // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    vop1(1, 1, 128),                       // v1 = 0
    vop1(1, 2, 128),                       // v2 = 0
    sop1(0x44, 8, 0),                      // s_andn1_saveexec_b32 s8, s0 -> !s0 & old (odd lanes)
    vop1(1, 1, 129),                       // v1 = 1 on !s0 & old
    sop1(0x3F, 10, 8),                     // s_andn2_saveexec_b32 s10, s8 -> old & !exec (s0 & old)
    sop1(0x3E, 10, 128),                   // s_xor_saveexec_b32 s10, 0 (identity under XOR)
    vop1(1, 2, 129),                       // v2 = 1 on s0 & old
    sop1(0x04, EXEC_LO, 4),                // restore HelperOff+Exact
    vop1(1, 3, 6),                         // v3 = s6
    vop1(0x06, 0, 256),
    vop1(0x06, 1, 257),
    vop1(0x06, 2, 258),
    vop1(0x06, 3, 259),
    0xF800_180F, 0x0302_0100,
    S_ENDPGM,
];

/// #528: Fragment wave64 sibling saveexec opcodes (`andn1`, `andn2`, `xor`) preserving
/// `HelperOff + Exact` and excluding helper lanes from edge draws (word-for-word in `gfx_int_masks.rs`).
#[rustfmt::skip]
const FS_SAVEEXEC_SIBLINGS_W64_WORDS: [u32; 22] = [
    sop1(0x04, 4, EXEC_LO),                // s_mov_b64 s[4:5], exec (HelperOff+Exact)
    sop1(0x10, 6, 4),                      // s_bcnt1_i32_b64 s6, s[4:5] (non-helper count)
    0xD765_0000, (128 << 9) | EXEC_LO,     // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    0xD766_0000, (256 << 9) | EXEC_HI,     // v_mbcnt_hi_u32_b32 v0, exec_hi, v0
    vop1(1, 1, 128),                       // v1 = 0
    vop1(1, 2, 128),                       // v2 = 0
    sop1(0x37, 8, 0),                      // s_andn1_saveexec_b64 s[8:9], s[0:1] -> !s0 & old
    vop1(1, 1, 129),                       // v1 = 1 on !s0 & old
    sop1(0x27, 10, 8),                     // s_andn2_saveexec_b64 s[10:11], s[8:9] -> old & !exec
    sop1(0x26, 10, 128),                   // s_xor_saveexec_b64 s[10:11], 0
    vop1(1, 2, 129),                       // v2 = 1 on s0 & old
    sop1(0x04, EXEC_LO, 4),                // restore HelperOff+Exact
    vop1(1, 3, 6),
    vop1(0x06, 0, 256),
    vop1(0x06, 1, 257),
    vop1(0x06, 2, 258),
    vop1(0x06, 3, 259),
    0xF800_180F, 0x0302_0100,
    S_ENDPGM,
];

#[rustfmt::skip]
const FS_PASS_WORDS: [u32; 6] = [
    0xC808_0000,              // v_interp_p1_f32 v2, v0, attr0.x
    0xC809_0001,              // v_interp_p2_f32 v2, v1, attr0.x
    vop1(1, 3, 242),          // v_mov_b32 v3, 1.0
    0xF800_180F, 0x0303_0302, // exp mrt0 v2, v3, v3, v3 done vm
    S_ENDPGM,
];

const VCC_HI: u32 = 107;

#[rustfmt::skip]
const FS_VCC_SCALAR_WORDS: [u32; 13] = [
    sop1(0x03, VCC_HI, 128 + 3),          // s_mov_b32 vcc_hi, 3
    sop1(0x03, VCC_LO, 128 + 5),          // s_mov_b32 vcc_lo, 5
    sop2(0x00, VCC_HI, VCC_HI, VCC_LO),   // s_add_u32 vcc_hi, vcc_hi, vcc_lo -> 8
    sop2(0x00, VCC_LO, VCC_LO, 128 + 12), // s_add_u32 vcc_lo, vcc_lo, 12 -> 17
    vop1(1, 0, VCC_HI),                   // v0 = 8
    vop1(1, 1, VCC_LO),                   // v1 = 17
    vop1(0x06, 0, 256),                   // v0 = 8.0
    vop1(0x06, 1, 257),                   // v1 = 17.0
    vop1(1, 2, 242),                      // v2 = 1.0
    vop1(1, 3, 242),                      // v3 = 1.0
    0xF800_180F, 0x0302_0100,             // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

#[rustfmt::skip]
const VS_VCC_SCALAR_WORDS: [u32; 11] = [
    vop1(1, 2, 128),                      // v2 = 0.0
    vop1(1, 3, 242),                      // v3 = 1.0
    sop1(0x03, VCC_HI, 128 + 9),          // s_mov_b32 vcc_hi, 9
    sop2(0x00, VCC_LO, VCC_HI, 128 + 3),  // s_add_u32 vcc_lo, vcc_hi, 3 -> 12
    vop1(1, 4, VCC_LO),                   // v4 = 12
    vop1(0x06, 4, 260),                   // v4 = 12.0
    0xF800_08CF, 0x0302_0100,             // exp pos0 v0, v1, v2, v3 done
    0xF800_020F, 0x0202_0204,             // exp param0 v4, v2, v2, v2
    S_ENDPGM,
];

#[rustfmt::skip]
const FS_VCC_MASK_WORDS: [u32; 14] = [
    sop1(0x03, VCC_LO, 0),                // s_mov_b32 vcc_lo, s0 (Ty::U32 root constant)
    0xD765_0000, (128 << 9) | EXEC_LO,    // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    vop1(1, 2, 128 + 10),                 // v2 = 10
    vop1(1, 3, 128 + 20),                 // v3 = 20
    0xD501_0001, (VCC_LO << 18) | (259 << 9) | 258, // v_cndmask_b32 v1, v2, v3, vcc
    vop1(0x06, 0, 256),                   // v0 = f32(lane)
    vop1(0x06, 1, 257),                   // v1 = f32(v1)
    vop1(1, 2, 242),                      // v2 = 1.0
    vop1(1, 3, 242),                      // v3 = 1.0
    0xF800_180F, 0x0302_0100,             // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

#[rustfmt::skip]
const FS_WAVE32_WORDS: [u32; 17] = [
    sop1(0x03, 4, EXEC_LO),                   // 0: s_mov_b32 s4, exec_lo
    sop1(0x0F, 5, 4),                         // 1: s_bcnt1_i32_b32 s5, s4
    sop2(0x0E, 6, EXEC_LO, 0),                // 2: s_and_b32 s6, exec_lo, s0 (live SCC)
    sop2(0x0A, 7, 129, 128),                  // 3: s_cselect_b32 s7, 1, 0
    0xD765_0000, (128 << 9) | EXEC_LO,        // 4..5: v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    0xD501_0001, (6 << 18) | (129 << 9) | 128,// 6..7: v_cndmask_b32 v1, 0, 1, s6
    vop1(1, 2, 5),                            // 8: v_mov_b32 v2, s5
    vop1(1, 3, 7),                            // 9: v_mov_b32 v3, s7
    vop1(0x06, 0, 256),                       // 10: v_cvt_f32_u32 v0, v0
    vop1(0x06, 1, 257),                       // 11: v_cvt_f32_u32 v1, v1
    vop1(0x06, 2, 258),                       // 12: v_cvt_f32_u32 v2, v2
    vop1(0x06, 3, 259),                       // 13: v_cvt_f32_u32 v3, v3
    0xF800_180F, 0x0302_0100,                 // 14..15: exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,                                 // 16
];

#[rustfmt::skip]
const FS_WAVE64_WORDS: [u32; 24] = [
    sop1(0x04, 4, EXEC_LO),                   // s_mov_b64 s[4:5], exec
    sop1(0x10, 6, 4),                         // s_bcnt1_i32_b64 s6, s[4:5]
    sop1(0x14, 7, 4),                         // s_ff1_i32_b64 s7, s[4:5]
    sopc(0x12, 4, 128),                       // s_cmp_eq_u64 s[4:5], 0
    sop2(0x0A, 12, 128 + 10, 128 + 20),       // s_cselect_b32 s12, 10, 20
    sop2(0x00, 12, 12, 7),                    // s_add_u32 s12, s12, s7
    sop2(0x0F, 8, 4, 0),                      // s_and_b64 s[8:9], s[4:5], s[0:1]
    0xD765_0000, (128 << 9) | EXEC_LO,        // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    0xD766_0000, (256 << 9) | EXEC_HI,        // v_mbcnt_hi_u32_b32 v0, exec_hi, v0
    vop1(1, 1, 128),                          // v_mov_b32 v1, 0
    sop1(0x24, 10, 8),                        // s_and_saveexec_b64 s[10:11], s[8:9]
    vop1(1, 1, 129),                          // v_mov_b32 v1, 1
    sop1(0x04, EXEC_LO, 10),                  // s_mov_b64 exec, s[10:11]
    vop1(1, 2, 6),                            // v_mov_b32 v2, s6
    vop1(1, 3, 12),                           // v_mov_b32 v3, s12
    vop1(0x06, 0, 256),                       // v_cvt_f32_u32 v0, v0
    vop1(0x06, 1, 257),                       // v_cvt_f32_u32 v1, v1
    vop1(0x06, 2, 258),                       // v_cvt_f32_u32 v2, v2
    vop1(0x06, 3, 259),                       // v_cvt_f32_u32 v3, v3
    0xF800_180F, 0x0302_0100,                 // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_HELPER_BALLOT_WQM: [u32; 7] = [
    sop1(0x09, EXEC_LO, EXEC_LO), // s_wqm_b32 exec_lo, exec_lo
    sop1(0x03, 4, EXEC_LO),       // s_mov_b32 s4, exec_lo (helper lanes live!)
    sop1(0x0F, 5, 4),             // s_bcnt1_i32_b32 s5, s4
    vop1(1, 0, 5),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_UNLAUNCHED_BALLOT: [u32; 6] = [
    sop2(0x11, 4, EXEC_LO, 0), // s_or_b64 s[4:5], exec, s[0:1] (unlaunched!)
    sop1(0x10, 6, 4),          // s_bcnt1_i32_b64 s6, s[4:5]
    vop1(1, 0, 6),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_SCC_AFTER_ARITH: [u32; 6] = [
    sop2(0x11, 4, EXEC_LO, 193), // s_or_b64 s[4:5], exec, -1
    0xBF84_0001,                 // s_cbranch_scc0 +1
    vop1(1, 0, 128),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

/// #491: Wave32 Fragment shader testing integer-pair `s_bfm_b64`, `s_bitset{0,1}_b64`,
/// and narrowing `s_and_b64 exec, exec, s[0:1]` with `HelperOff` restore before `exp`.
#[rustfmt::skip]
const FS_EXEC_INT_WORDS: [u32; 20] = [
    sop1(0x04, 4, EXEC_LO),            // s_mov_b64 s[4:5], exec (save HelperOff+Exact)
    sop1(0x0F, 6, 4),                  // s_bcnt1_i32_b32 s6, s4 (non-helper count)
    0xD765_0000, (128 << 9) | EXEC_LO, // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    vop1(1, 1, 128),                   // v1 = 0.0
    sop2(0x25, EXEC_LO, 132, 128),     // s_bfm_b64 exec, 4, 0 -> {0,1,2,3}
    sop1(0x1E, EXEC_LO, 132),          // s_bitset1_b64 exec, 4 -> {0,1,2,3,4}
    sop1(0x1C, EXEC_LO, 130),          // s_bitset0_b64 exec, 2 -> {0,1,3,4}
    vop1(1, 1, 242),                   // v1 = 1.0 on {0,1,3,4}
    sop1(0x04, EXEC_LO, 4),            // restore HelperOff+Exact exec
    vop1(1, 2, 128),                   // v2 = 0.0
    sop2(0x0F, EXEC_LO, EXEC_LO, 0),   // s_and_b64 exec, exec, s[0:1] (keeps HelperOff)
    vop1(1, 2, 242),                   // v2 = 1.0 on even lanes
    sop1(0x04, EXEC_LO, 4),            // restore HelperOff+Exact exec
    vop1(1, 3, 6),                     // v3 = s6
    vop1(0x06, 0, 256),                // v0 = f32(lane)
    vop1(0x06, 3, 259),                // v3 = f32(popcnt)
    0xF800_180F, 0x0302_0100,          // exp mrt0 v0, v1, v2, v3 done vm
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_EXEC_INT_UNLAUNCHED: [u32; 5] = [
    sop2(0x25, EXEC_LO, 132, 128), // s_bfm_b64 exec, 4, 0 -> Unknown unlaunched bits
    vop1(1, 0, 128),
    0xF800_180F, 0x0000_0000,      // exp mrt0 without restoring Exact/Zero EXEC
    S_ENDPGM,
];

#[rustfmt::skip]
const REFUSE_EXEC_INT_HELPER_BALLOT: [u32; 8] = [
    sop1(0x0A, 6, EXEC_LO),       // s_wqm_b64 s[6:7], exec (WqmWide, Zero unlaunched)
    sop2(0x0F, EXEC_LO, 6, 0),    // s_and_b64 exec, s[6:7], s[0:1] (Zero unlaunched, Unsafe helper)
    sop1(0x03, 4, EXEC_LO),       // s_mov_b32 s4, exec_lo
    sop1(0x0F, 5, 4),             // s_bcnt1_i32_b32 s5, s4 -> data ballot!
    vop1(1, 0, 5),
    0xF800_180F, 0x0000_0000,
    S_ENDPGM,
];

/// #503: Divergent-loop WQM break-mask phi initialized to `0` via `s_mov_b64`,
/// joining `Ty::Bool` (`s_and_b64 exec, vcc`) and `s_or_b64` across loop
/// iterations, with zero subgroup-size pinning (`required_subgroup_size == None`)
/// and zero `HelperInvocation` (exact copy in `spirv/tests/gfx_int_masks.rs`).
#[rustfmt::skip]
const FS_WQM_BREAK_PHI_WORDS: [u32; 25] = [
    sop1(0x04, 10, EXEC_LO),               //  0: s_mov_b64 s[10:11], exec (save HelperOff+Exact)
    sop1(0x0A, EXEC_LO, EXEC_LO),          //  1: s_wqm_b64 exec, exec (WqmWide)
    sop1(0x04, 4, 128),                    //  2: s_mov_b64 s[4:5], 0 (break mask = 0)
    sop1(0x03, 8, 128),                    //  3: s_mov_b32 s8, 0 (iter = 0)
    vop1(1, 2, 128),                       //  4: v_mov_b32 v2, 0.0
    vop1(1, 3, 128),                       //  5: v_mov_b32 v3, 0
    0x0604_04F2,                           //  6: v_add_f32 v2, 1.0, v2 (loop header)
    0x4A06_0681,                           //  7: v_add_nc_u32 v3, 1, v3
    vop1(0x06, 4, 256 + 3),                //  8: v_cvt_f32_u32 v4, v3
    vopc(0x01, 256, 4),                    //  9: v_cmp_lt_f32 vcc, v0, v4 (x < float(iter))
    sop2(0x0F, 6, EXEC_LO, VCC_LO),        // 10: s_and_b64 s[6:7], exec, vcc (breaking lanes)
    sopc(0x06, 8, 128),                    // 11: s_cmp_eq_u32 s8, 0
    0xBF84_0002,                           // 12: s_cbranch_scc0 +2 -> 15 (or)
    sop1(0x04, 4, 6),                      // 13: s_mov_b64 s[4:5], s[6:7] (Ty::Bool arm)
    0xBF82_0001,                           // 14: s_branch +1 -> 16 (andn2)
    sop2(0x11, 4, 4, 6),                   // 15: s_or_b64 s[4:5], s[4:5], s[6:7]
    sop2(0x15, EXEC_LO, EXEC_LO, 4),       // 16: s_andn2_b64 exec, exec, s[4:5]
    sop2(0x00, 8, 8, 129),                 // 17: s_add_u32 s8, s8, 1
    sopc(0x0A, 8, 128 + 4),                // 18: s_cmp_lt_u32 s8, 4
    0xBF85_0000 | ((-14i16 as u16) as u32),// 19: s_cbranch_scc1 -14 -> 6 (hdr)
    sop1(0x04, EXEC_LO, 10),               // 20: s_mov_b64 exec, s[10:11] (restore Exact)
    vop1(1, 3, 242),                       // 21: v_mov_b32 v3, 1.0
    0xF800_180F, 0x0303_0002,              // 22..23: exp mrt0 v2, v0, v3, v3 done vm
    S_ENDPGM,                              // 24
];

fn build_prog(words: &[u32], wave64: bool) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    build(&code, wave64, 16).expect("decode")
}

fn root2_layout() -> Result<(RootBlock, [(u8, SgprBinding); 2])> {
    let root = RootBlock::layout(&[RootShape::Constants(2)], false)?;
    let bindings = [
        (0u8, SgprBinding::Constant { field: 0, dword: 0 }),
        (1u8, SgprBinding::Constant { field: 0, dword: 1 }),
    ];
    Ok((root, bindings))
}

fn check_refusals() -> Result<usize> {
    let root0 = RootBlock::layout(&[], false)?;
    let (root2, bindings2) = root2_layout()?;
    let assert_refused =
        |res: Result<SpirvModule, ShaderError>, want: &'static str, label: &str| -> Result<()> {
            match res {
                Err(ShaderError::Unsupported { what, .. }) => {
                    ensure!(what == want, "{label}: expected {want:?}, got {what:?}");
                    Ok(())
                }
                other => Err(anyhow!(
                    "{label}: expected Unsupported({want:?}), got {other:?}"
                )),
            }
        };

    assert_refused(
        emit_fragment_root(
            &build_prog(&REFUSE_HELPER_BALLOT_WQM, false),
            &Io::default(),
            &root2,
            &bindings2,
        ),
        "helper lane mask ballot",
        "helper lane mask ballot under wqm",
    )?;
    assert_refused(
        emit_fragment_root(
            &build_prog(&REFUSE_UNLAUNCHED_BALLOT, true),
            &Io::default(),
            &root2,
            &bindings2,
        ),
        "unlaunched mask bits",
        "unlaunched mask bits ballot",
    )?;
    assert_refused(
        emit_fragment_root(
            &build_prog(&REFUSE_SCC_AFTER_ARITH, true),
            &Io::default(),
            &root2,
            &bindings2,
        ),
        "scc after arithmetic",
        "scc after arithmetic",
    )?;
    assert_refused(
        emit_fragment_root(
            &build_prog(&REFUSE_EXEC_INT_UNLAUNCHED, false),
            &Io::default(),
            &root2,
            &bindings2,
        ),
        "unlaunched lane side effect",
        "exec int write without restore before exp",
    )?;
    assert_refused(
        emit_fragment_root(
            &build_prog(&REFUSE_EXEC_INT_HELPER_BALLOT, false),
            &Io::default(),
            &root2,
            &bindings2,
        ),
        "helper lane mask ballot",
        "helper lane mask ballot after int exec write",
    )?;
    assert_refused(
        emit_fragment_root(
            &build_prog(&[sop1(0x03, EXEC_HI, 128), S_ENDPGM], true),
            &Io::default(),
            &root0,
            &[],
        ),
        "write to exec",
        "fragment wave64 split-half exec_hi refusal (#528)",
    )?;
    assert_refused(
        emit_fragment_root(
            &build_prog(&[sop1(0x3E, 4, EXEC_LO), S_ENDPGM], true),
            &Io::default(),
            &root0,
            &[],
        ),
        "wave64 saveexec b32",
        "fragment wave64 saveexec_b32 refusal (#528)",
    )?;

    // Invariant (#405/#427): pure-bool dead-SCC Fragment shader must stay unpinned & ballot-free.
    let pure_bool = [
        vop1(1, 0, 128),
        vopc(0x04, 240, 0),
        sop2(0x0F, 4, VCC_LO, 193),
        0xD501_0001,
        (4 << 18) | (129 << 9) | 128,
        0xF800_180F,
        0x0101_0101,
        S_ENDPGM,
    ];
    let m_pure = emit_fragment_root(&build_prog(&pure_bool, false), &Io::default(), &root0, &[])?;
    ensure!(
        m_pure.required_subgroup_size.is_none() && !m_pure.uses_subgroup_ballot,
        "pure bool shader must keep required_subgroup_size=None and zero ballots"
    );

    Ok(7)
}

fn px_to_ndc(px: f32, py: f32) -> [f32; 2] {
    [
        2.0 * px / (SIZE as f32) - 1.0,
        2.0 * py / (SIZE as f32) - 1.0,
    ]
}

pub fn run(device: Option<usize>, validation: bool) -> Result<()> {
    let refusals = check_refusals()?;

    let root0 = RootBlock::layout(&[], false)?;
    let (root2, bindings2) = root2_layout()?;
    let input_v = |prog: &Program, r: u8| {
        prog.inputs
            .iter()
            .find(|&&(reg, _)| reg == Reg::V(r))
            .map(|&(_, v)| v)
            .ok_or_else(|| anyhow!("missing input v{r}"))
    };

    let vs_pos_prog = build_prog(&VS_POS_WORDS, false);
    let vs_pos_io = Io {
        inputs: vec![
            (
                input_v(&vs_pos_prog, 0)?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_v(&vs_pos_prog, 1)?,
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let vs_pos = emit_vertex_root(
        &vs_pos_prog,
        &vs_pos_io,
        &root2,
        &[],
        VertexOptions::default(),
    )?;
    ensure!(vs_pos.required_subgroup_size.is_none());

    let vs_pos0 = emit_vertex_root(
        &vs_pos_prog,
        &vs_pos_io,
        &root0,
        &[],
        VertexOptions::default(),
    )?;
    ensure!(vs_pos0.required_subgroup_size.is_none());

    let vs_intmask_prog = build_prog(&VS_INTMASK_WORDS, false);
    let vs_intmask_io = Io {
        inputs: vec![
            (
                input_v(&vs_intmask_prog, 0)?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_v(&vs_intmask_prog, 1)?,
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let vs_intmask = emit_vertex_root(
        &vs_intmask_prog,
        &vs_intmask_io,
        &root0,
        &[],
        VertexOptions::default(),
    )?;
    ensure!(vs_intmask.required_subgroup_size == Some(32));

    let vs_w64_split_prog = build_prog(&VS_W64_SPLIT_EXEC_WORDS, true);
    let vs_w64_split_io = Io {
        inputs: vec![
            (
                input_v(&vs_w64_split_prog, 0)?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_v(&vs_w64_split_prog, 1)?,
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let vs_w64_split = emit_vertex_root(
        &vs_w64_split_prog,
        &vs_w64_split_io,
        &root0,
        &[],
        VertexOptions::default(),
    )?;
    ensure!(vs_w64_split.required_subgroup_size == Some(64));

    let fs_sib32 = emit_fragment_root(
        &build_prog(&FS_SAVEEXEC_SIBLINGS_W32_WORDS, false),
        &Io::default(),
        &root2,
        &bindings2,
    )?;
    ensure!(fs_sib32.required_subgroup_size == Some(32));

    let fs_sib64 = emit_fragment_root(
        &build_prog(&FS_SAVEEXEC_SIBLINGS_W64_WORDS, true),
        &Io::default(),
        &root2,
        &bindings2,
    )?;
    ensure!(fs_sib64.required_subgroup_size == Some(64));

    let fs_pass_prog = build_prog(&FS_PASS_WORDS, false);
    let fs_pass_io = Io {
        inputs: vec![
            (
                input_v(&fs_pass_prog, 0)?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 0,
                },
            ),
            (
                input_v(&fs_pass_prog, 1)?,
                Input::Barycentric {
                    kind: Barycentric::PerspectiveCenter,
                    index: 1,
                },
            ),
        ],
        interps: vec![(
            (0, 1),
            Interp::Interpolated {
                attribute: Attribute {
                    usage: Usage::Generic,
                    row: 0,
                    channel: 0,
                    high: false,
                },
                barycentric: Barycentric::PerspectiveCenter,
                first: vec![(0, 0)],
            },
        )],
        ..Default::default()
    };
    let fs_pass = emit_fragment_root(&fs_pass_prog, &fs_pass_io, &root0, &[])?;
    ensure!(fs_pass.required_subgroup_size.is_none());

    let fs32 = emit_fragment_root(
        &build_prog(&FS_WAVE32_WORDS, false),
        &Io::default(),
        &root2,
        &bindings2,
    )?;
    ensure!(fs32.required_subgroup_size == Some(32));
    ensure!(fs32.uses_subgroup_ballot);

    let fs64 = emit_fragment_root(
        &build_prog(&FS_WAVE64_WORDS, true),
        &Io::default(),
        &root2,
        &bindings2,
    )?;
    ensure!(fs64.required_subgroup_size == Some(64));
    ensure!(fs64.uses_subgroup_ballot);

    let fs_vcc_scalar = emit_fragment_root(
        &build_prog(&FS_VCC_SCALAR_WORDS, false),
        &Io::default(),
        &root0,
        &[],
    )?;
    ensure!(fs_vcc_scalar.required_subgroup_size.is_none());
    ensure!(!fs_vcc_scalar.uses_subgroup_ballot);

    let vs_vcc_scalar_prog = build_prog(&VS_VCC_SCALAR_WORDS, false);
    let vs_vcc_scalar_io = Io {
        inputs: vec![
            (
                input_v(&vs_vcc_scalar_prog, 0)?,
                Input::Attribute { row: 0, channel: 0 },
            ),
            (
                input_v(&vs_vcc_scalar_prog, 1)?,
                Input::Attribute { row: 0, channel: 1 },
            ),
        ],
        ..Default::default()
    };
    let vs_vcc_scalar = emit_vertex_root(
        &vs_vcc_scalar_prog,
        &vs_vcc_scalar_io,
        &root0,
        &[],
        VertexOptions::default(),
    )?;
    ensure!(vs_vcc_scalar.required_subgroup_size.is_none());
    ensure!(!vs_vcc_scalar.uses_subgroup_ballot);

    let fs_vcc_mask = emit_fragment_root(
        &build_prog(&FS_VCC_MASK_WORDS, false),
        &Io::default(),
        &root2,
        &bindings2,
    )?;
    ensure!(fs_vcc_mask.required_subgroup_size == Some(32));

    let fs_exec_int = emit_fragment_root(
        &build_prog(&FS_EXEC_INT_WORDS, false),
        &Io::default(),
        &root2,
        &bindings2,
    )?;
    ensure!(fs_exec_int.required_subgroup_size == Some(32));

    let fs_wqm_break_prog = build_prog(&FS_WQM_BREAK_PHI_WORDS, true);
    let fs_wqm_break_io = Io {
        inputs: vec![(input_v(&fs_wqm_break_prog, 0)?, Input::Position(0))],
        ..Default::default()
    };
    let fs_wqm_break = emit_fragment_root(&fs_wqm_break_prog, &fs_wqm_break_io, &root0, &[])?;
    ensure!(fs_wqm_break.required_subgroup_size.is_none());

    let context = Context::new(validation, device, None)?;
    let device_name = context.name.clone();
    let features = context.features;
    let host = VkHost::new(context)?;
    let gpu: &dyn HostGpu = &host;

    // RFC 0024's shared predicate: explicit stage control or exact
    // default-width fallback with the module's own subgroup operations.
    let module_ops = |module: &SpirvModule| SubgroupOps {
        ballot: module.uses_subgroup_ballot,
        shuffle: module.uses_subgroup_shuffle,
        arithmetic: module.uses_subgroup_arithmetic,
        vote: module.uses_subgroup_vote,
        broadcast_dynamic_id: false,
    };
    let stage_supports = |stage: vk::ShaderStageFlags, width: u32, ops: SubgroupOps| -> bool {
        features
            .subgroup_size_plan(width, stage, ops, false, None)
            .is_ok()
    };

    let format = Format::R32G32B32A32Float;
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
    let readback = gpu.create_buffer(
        &BufferDesc::new(READBACK_BYTES, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;

    // Vertices 0..3: single oversized fullscreen triangle covering [0..64)x[0..64) with zero interior diagonal edge cuts.
    // Vertices 3..6: 3-pixel corner triangle covering only (0,0), (1,0), (0,1); (1,1) is helper.
    let verts: [[f32; 2]; 6] = [
        [-1.0, -1.0],
        [5.0, -1.0],
        [-1.0, 5.0],
        px_to_ndc(-0.1, -0.1),
        px_to_ndc(2.3, -0.1),
        px_to_ndc(-0.1, 2.3),
    ];
    let vbytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let vbuf = gpu.create_buffer(
        &BufferDesc::new(vbytes.len() as u64, BufferUsage::VERTEX).in_memory(MemoryClass::Upload),
    )?;
    {
        let mut w = gpu.map_buffer(vbuf, 0, vbytes.len() as u64)?;
        w.write(0, &vbytes)?;
        gpu.unmap_buffer(w);
    }

    let sig0 = gpu.create_root_signature(&RootSignatureDesc::new(&[]))?;
    let sig2 = gpu.create_root_signature(&RootSignatureDesc::new(&[RootParameter::Constants {
        shader_register: 0,
        register_space: 0,
        dword_count: 2,
    }]))?;

    let elems = [VertexElement::new(0, 0, 0, VertexFormat::Float32x2)];
    let targets = [RenderTargetState::new(format)];

    let list = gpu.create_command_list(CommandListKind::Graphics)?;
    let fence = gpu.create_fence(0)?;
    let mut fence_value = 0u64;
    let color_range = SubresourceRange::single(TextureAspect::Color);

    let mut draw_and_read =
        |pipe, _sig, push: Option<&[u32]>, vstart: u32, vcount: u32| -> Result<Vec<[f32; 4]>> {
            let attach = [ColorAttachment::clear(rt_view, CLEAR_F32)];
            gpu.begin_command_list(list)?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(
                        rt,
                        color_range,
                        ResourceState::Common,
                        ResourceState::RenderTarget,
                    ),
                    Barrier::buffer(readback, ResourceState::Common, ResourceState::CopyDest),
                ],
            )?;
            gpu.begin_render_pass(list, &RenderPassDesc::color(&attach))?;
            gpu.bind_graphics_pipeline(list, pipe)?;
            if let Some(p) = push {
                gpu.set_root_constants(list, RootConstants::new(0, p))?;
            }
            gpu.set_viewports(list, &[Viewport::new(0.0, 0.0, SIZE as f32, SIZE as f32)])?;
            gpu.set_scissors(list, &[ScissorRect::new(0, 0, SIZE, SIZE)])?;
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
            gpu.draw(
                list,
                DrawArgs {
                    vertex_count: vcount,
                    instance_count: 1,
                    first_vertex: vstart,
                    first_instance: 0,
                },
            )?;
            gpu.end_render_pass(list)?;
            gpu.barriers(
                list,
                &[Barrier::texture(
                    rt,
                    color_range,
                    ResourceState::RenderTarget,
                    ResourceState::CopySource,
                )],
            )?;
            gpu.copy_texture_to_buffer(
                list,
                &BufferTextureCopy {
                    buffer: readback,
                    buffer_offset: 0,
                    row_pitch: ROW_PITCH,
                    slice_pitch: 0,
                    texture: TextureSubresource {
                        texture: rt,
                        subresource: color_range,
                        offset: Offset3::new(0, 0, 0),
                    },
                    extent: Extent3::texture_2d(SIZE, SIZE),
                },
            )?;
            gpu.barriers(
                list,
                &[
                    Barrier::texture(
                        rt,
                        color_range,
                        ResourceState::CopySource,
                        ResourceState::Common,
                    ),
                    Barrier::buffer(readback, ResourceState::CopyDest, ResourceState::Common),
                ],
            )?;
            gpu.end_command_list(list)?;
            fence_value += 1;
            gpu.submit(&SubmitDesc::new(&[list]).signalling(fence, fence_value))?;
            gpu.wait_fence(fence, fence_value, Some(DEADLINE_NS))?;

            let mut raw = vec![0u8; READBACK_BYTES as usize];
            let mut win = gpu.map_buffer(readback, 0, READBACK_BYTES)?;
            win.read(0, &mut raw)?;
            gpu.unmap_buffer(win);
            let mut pixels = Vec::with_capacity((SIZE * SIZE) as usize);
            for y in 0..SIZE as usize {
                let row = &raw[y * ROW_PITCH as usize..][..ROW_BYTES as usize];
                for ch in row.chunks_exact(16) {
                    pixels.push([
                        f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]),
                        f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]),
                        f32::from_le_bytes([ch[8], ch[9], ch[10], ch[11]]),
                        f32::from_le_bytes([ch[12], ch[13], ch[14], ch[15]]),
                    ]);
                }
            }
            Ok(pixels)
        };

    // 0. #503 WQM break-mask phi (no subgroup pinning; runs on llvmpipe and RDNA).
    let wqm_break_status = match gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig0,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_pos0.words),
            "main",
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs_wqm_break.words),
            "main",
        ),
        vertices: &elems,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    }) {
        Ok(pipe_break) => {
            let full_px = draw_and_read(pipe_break, sig0, None, 0, 3)?;
            for y in 0..SIZE as usize {
                for x in 0..SIZE as usize {
                    let px = full_px[y * SIZE as usize + x];
                    let want_iters = ((x + 1).min(4)) as f32;
                    let want_x = x as f32 + 0.5;
                    ensure!(
                        px == [want_iters, want_x, 1.0, 1.0],
                        "wqm break phi full ({x},{y}): got {px:?}, want [{want_iters}, {want_x}, 1.0, 1.0]"
                    );
                }
            }
            let edge_px = draw_and_read(pipe_break, sig0, None, 3, 3)?;
            for y in 0..SIZE as usize {
                for x in 0..SIZE as usize {
                    let px = edge_px[y * SIZE as usize + x];
                    let covered = (x, y) == (0, 0) || (x, y) == (1, 0) || (x, y) == (0, 1);
                    if covered {
                        let want_iters = (x + 1) as f32;
                        let want_x = x as f32 + 0.5;
                        ensure!(
                            px == [want_iters, want_x, 1.0, 1.0],
                            "wqm break phi edge ({x},{y}): got {px:?}"
                        );
                    } else {
                        ensure!(
                            px == CLEAR_F32,
                            "wqm break phi edge ({x},{y}) uncovered/helper wrote RT: {px:?}"
                        );
                    }
                }
            }
            gpu.destroy_graphics_pipeline(pipe_break);
            "wqm_break_phi=PASS"
        }
        Err(GpuError::Unsupported(
            what @ ("demote to helper invocation" | "subgroup operations"),
        )) => {
            println!("SKIPPED: gfxstage --int-mask wqm_break_phi: '{device_name}' lacks {what}");
            "wqm_break_phi=SKIPPED"
        }
        Err(e) => return Err(e.into()),
    };

    let base32 = GraphicsPipelineDesc {
        root_signature: sig2,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_pos.words),
            "main",
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs32.words),
            "main",
        ),
        vertices: &elems,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let pipe32 = match gpu.create_graphics_pipeline_ex(
        &GraphicsPipelineDescEx::new(base32).with_fragment_subgroup_size(32),
    ) {
        Ok(p) => p,
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            gpu.destroy_fence(fence);
            gpu.destroy_command_list(list);
            gpu.destroy_root_signature(sig2);
            gpu.destroy_root_signature(sig0);
            gpu.destroy_buffer(vbuf);
            gpu.destroy_buffer(readback);
            gpu.destroy_texture_view(rt_view);
            gpu.destroy_texture(rt);
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: gfxstage --int-mask: '{device_name}' lacks fragment size 32 pinning ({what}; {wqm_break_status}; {refusals} refusals PASS)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };

    let base64 = GraphicsPipelineDesc {
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs64.words),
            "main",
        ),
        ..base32
    };
    let pipe64 = match gpu.create_graphics_pipeline_ex(
        &GraphicsPipelineDescEx::new(base64).with_fragment_subgroup_size(64),
    ) {
        Ok(p) => p,
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            gpu.destroy_graphics_pipeline(pipe32);
            gpu.destroy_fence(fence);
            gpu.destroy_command_list(list);
            gpu.destroy_root_signature(sig2);
            gpu.destroy_root_signature(sig0);
            gpu.destroy_buffer(vbuf);
            gpu.destroy_buffer(readback);
            gpu.destroy_texture_view(rt_view);
            gpu.destroy_texture(rt);
            gpu.wait_idle()?;
            drop(host);
            let errors = validation_errors();
            ensure!(errors == 0, "{errors} Vulkan validation error(s)");
            println!(
                "SKIPPED: gfxstage --int-mask: '{device_name}' lacks fragment size 64 pinning ({what}; {wqm_break_status}; {refusals} refusals PASS)"
            );
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };

    // 1. Fragment Wave32 (`Some(32)`): full 64x64 + 3-pixel edge-quad triangle.
    let w32_full = draw_and_read(pipe32, sig2, Some(&[0x5555_5555, 0]), 0, 3)?;
    let mut seen32 = [false; 32];
    for (idx, px) in w32_full.iter().enumerate() {
        ensure!(
            px[0] >= 0.0 && px[0] < 32.0 && px[0].fract() == 0.0,
            "w32 full px {idx}: {px:?}"
        );
        let lane = px[0] as usize;
        seen32[lane] = true;
        let want_cnd = if lane & 1 == 0 { 1.0 } else { 0.0 };
        ensure!(px[1] == want_cnd, "w32 full lane {lane} cnd: {px:?}");
        ensure!(px[2] == 32.0, "w32 full popcnt != 32: {px:?}");
        ensure!(px[3] == 1.0, "w32 full live_scc != 1: {px:?}");
    }
    ensure!(
        seen32.iter().all(|&s| s),
        "w32 did not cover all 0..32 lanes"
    );

    let w32_edge = draw_and_read(pipe32, sig2, Some(&[0x5555_5555, 0]), 3, 3)?;
    for y in 0..SIZE as usize {
        for x in 0..SIZE as usize {
            let px = w32_edge[y * SIZE as usize + x];
            let covered = (x, y) == (0, 0) || (x, y) == (1, 0) || (x, y) == (0, 1);
            if covered {
                ensure!(px[0] >= 0.0 && px[0] < 32.0, "w32 edge ({x},{y}): {px:?}");
                ensure!(
                    px[2] == 3.0,
                    "w32 edge ({x},{y}) non-helper popcnt MUST be 3 (not 4): {px:?}"
                );
                ensure!(px[3] == 1.0, "w32 edge ({x},{y}) live_scc: {px:?}");
            } else {
                ensure!(
                    px == CLEAR_F32,
                    "w32 edge ({x},{y}) uncovered/helper wrote RT: {px:?}"
                );
            }
        }
    }

    // 2. Fragment Wave64 (`Some(64)`): full 64x64 + 3-pixel edge-quad triangle.
    let w64_full = draw_and_read(pipe64, sig2, Some(&[0xFFFF_FFFF, 0x5555_5555]), 0, 3)?;
    let mut seen64 = [false; 64];
    for (idx, px) in w64_full.iter().enumerate() {
        ensure!(
            px[0] >= 0.0 && px[0] < 64.0 && px[0].fract() == 0.0,
            "w64 full px {idx}: {px:?}"
        );
        let lane = px[0] as usize;
        seen64[lane] = true;
        let want_saveexec = if lane < 32 || (lane & 1 == 0) {
            1.0
        } else {
            0.0
        };
        ensure!(
            px[1] == want_saveexec,
            "w64 full lane {lane} s_and_saveexec_b64: {px:?}"
        );
        ensure!(px[2] == 64.0, "w64 full popcnt != 64: {px:?}");
        let ff1 = px[3] - 20.0;
        ensure!(
            ff1 >= 0.0 && ff1 <= px[0],
            "w64 full s_cmp_eq_u64+ff1: {px:?}"
        );
    }
    ensure!(
        seen64.iter().all(|&s| s),
        "w64 did not cover all 0..64 lanes"
    );

    let w64_edge = draw_and_read(pipe64, sig2, Some(&[0xFFFF_FFFF, 0x5555_5555]), 3, 3)?;
    for y in 0..SIZE as usize {
        for x in 0..SIZE as usize {
            let px = w64_edge[y * SIZE as usize + x];
            let covered = (x, y) == (0, 0) || (x, y) == (1, 0) || (x, y) == (0, 1);
            if covered {
                ensure!(px[0] >= 0.0 && px[0] < 64.0, "w64 edge ({x},{y}): {px:?}");
                ensure!(
                    px[2] == 3.0,
                    "w64 edge ({x},{y}) non-helper popcnt MUST be 3 (not 4): {px:?}"
                );
            } else {
                ensure!(
                    px == CLEAR_F32,
                    "w64 edge ({x},{y}) uncovered/helper wrote RT: {px:?}"
                );
            }
        }
    }

    // 3. Vertex pinning check (`Some(32)`): draw live if the shared predicate
    // accepts it, else verify the host refuses by name (`"subgroup size"` or
    // earlier module-check `"subgroup operations"`).
    let vs_base = GraphicsPipelineDesc {
        root_signature: sig0,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_intmask.words),
            "main",
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs_pass.words),
            "main",
        ),
        vertices: &elems,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let vs_res = gpu.create_graphics_pipeline_ex(
        &GraphicsPipelineDescEx::new(vs_base).with_vertex_subgroup_size(32),
    );
    let vs_ops = module_ops(&vs_intmask);
    let vs_expects_live = stage_supports(vk::ShaderStageFlags::VERTEX, 32, vs_ops);
    let vs_status = match vs_res {
        Ok(vpipe) => {
            ensure!(
                vs_expects_live,
                "host accepted VERTEX 32 although the shared subgroup-size predicate refused it"
            );
            let vpx = draw_and_read(vpipe, sig0, None, 0, 3)?;
            gpu.destroy_graphics_pipeline(vpipe);
            ensure!(
                vpx.iter()
                    .all(|px| px[0] >= 0.0 && px[0] < 32.0 && px[1] == 1.0),
                "vertex lane out of wave32 range: {:?}",
                vpx[0]
            );
            "vertex_32=LIVE_PASS".to_string()
        }
        // The host's module scan may refuse earlier for a missing subgroup
        // operation/feature (`subgroup operations`) or the shared size
        // predicate may refuse later (`subgroup size`). When the predicate
        // accepts the width, only a module-operation refusal is consistent.
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            ensure!(
                !vs_expects_live || what == "subgroup operations",
                "shared subgroup-size predicate accepts VERTEX 32, but the host refused it as {what:?}"
            );
            format!("vertex_32=Unsupported({what:?})")
        }
        Err(error) => return Err(error.into()),
    };
    let vs64_base = GraphicsPipelineDesc {
        root_signature: sig0,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_w64_split.words),
            "main",
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs_pass.words),
            "main",
        ),
        vertices: &elems,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    };
    let vs64_res = gpu.create_graphics_pipeline_ex(
        &GraphicsPipelineDescEx::new(vs64_base).with_vertex_subgroup_size(64),
    );
    let vs64_ops = module_ops(&vs_w64_split);
    let vs64_expects_live = stage_supports(vk::ShaderStageFlags::VERTEX, 64, vs64_ops);
    let vs64_status = match vs64_res {
        Ok(vpipe64) => {
            ensure!(
                vs64_expects_live,
                "host accepted VERTEX 64 although the shared subgroup-size predicate refused it"
            );
            let vpx64 = draw_and_read(vpipe64, sig0, None, 0, 3)?;
            gpu.destroy_graphics_pipeline(vpipe64);
            ensure!(
                vpx64.iter().all(|px| px[0] == 7.0 && px[1] == 1.0),
                "vertex wave64 split-exec mismatch: {:?}",
                vpx64[0]
            );
            "vertex_64=LIVE_PASS".to_string()
        }
        Err(GpuError::Unsupported(what @ ("subgroup size" | "subgroup operations"))) => {
            ensure!(
                !vs64_expects_live || what == "subgroup operations",
                "shared subgroup-size predicate accepts VERTEX 64, but the host refused it as {what:?}"
            );
            format!("vertex_64=Unsupported({what:?})")
        }
        Err(error) => return Err(error.into()),
    };

    gpu.destroy_graphics_pipeline(pipe64);
    gpu.destroy_graphics_pipeline(pipe32);

    // 4. Ordinary scalar vcc_lo/vcc_hi in VS and FS without subgroup size pinning (#486).
    let pipe_vcc_fs = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig0,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_pos0.words),
            "main",
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs_vcc_scalar.words),
            "main",
        ),
        vertices: &elems,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;
    let fs_vcc_px = draw_and_read(pipe_vcc_fs, sig0, None, 0, 3)?;
    ensure!(
        fs_vcc_px.iter().all(|px| *px == [8.0, 17.0, 1.0, 1.0]),
        "fs_vcc_scalar mismatch: {:?}",
        fs_vcc_px[0]
    );
    gpu.destroy_graphics_pipeline(pipe_vcc_fs);

    let pipe_vcc_vs = gpu.create_graphics_pipeline(&GraphicsPipelineDesc {
        root_signature: sig0,
        vertex: ShaderDesc::new(
            ShaderStage::Vertex,
            ShaderCode::Spirv(&vs_vcc_scalar.words),
            "main",
        ),
        fragment: ShaderDesc::new(
            ShaderStage::Fragment,
            ShaderCode::Spirv(&fs_pass.words),
            "main",
        ),
        vertices: &elems,
        topology: PrimitiveTopology::TriangleList,
        render_targets: &targets,
        depth_format: None,
        depth: DepthState::disabled(),
        raster: RasterState::default(),
        sample_count: 1,
    })?;
    let vs_vcc_px = draw_and_read(pipe_vcc_vs, sig0, None, 0, 3)?;
    ensure!(
        vs_vcc_px.iter().all(|px| px[0] == 12.0 && px[1] == 1.0),
        "vs_vcc_scalar mismatch: {:?}",
        vs_vcc_px[0]
    );
    gpu.destroy_graphics_pipeline(pipe_vcc_vs);

    let pipe_vcc_mask = gpu.create_graphics_pipeline_ex(
        &GraphicsPipelineDescEx::new(GraphicsPipelineDesc {
            root_signature: sig2,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vs_pos.words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fs_vcc_mask.words),
                "main",
            ),
            vertices: &elems,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .with_fragment_subgroup_size(32),
    )?;
    let fs_mask_px = draw_and_read(pipe_vcc_mask, sig2, Some(&[0x5, 0]), 0, 3)?;
    for px in &fs_mask_px {
        let lane = px[0] as u32;
        let want = if (0x5u32 >> lane) & 1 != 0 {
            20.0
        } else {
            10.0
        };
        ensure!(px[1] == want, "fs_vcc_mask lane {lane}: {px:?}");
    }
    gpu.destroy_graphics_pipeline(pipe_vcc_mask);

    let pipe_exec_int = gpu.create_graphics_pipeline_ex(
        &GraphicsPipelineDescEx::new(GraphicsPipelineDesc {
            root_signature: sig2,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vs_pos.words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&fs_exec_int.words),
                "main",
            ),
            vertices: &elems,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .with_fragment_subgroup_size(32),
    )?;
    let fs_exec_full = draw_and_read(pipe_exec_int, sig2, Some(&[0x5555_5555, 0]), 0, 3)?;
    for px in &fs_exec_full {
        let lane = px[0] as u32;
        let want_bfm = if matches!(lane, 0 | 1 | 3 | 4) {
            1.0
        } else {
            0.0
        };
        let want_even = if lane & 1 == 0 { 1.0 } else { 0.0 };
        ensure!(px[1] == want_bfm, "fs_exec_int lane {lane} bfm: {px:?}");
        ensure!(px[2] == want_even, "fs_exec_int lane {lane} and: {px:?}");
        ensure!(px[3] == 32.0, "fs_exec_int popcnt != 32: {px:?}");
    }
    let fs_exec_edge = draw_and_read(pipe_exec_int, sig2, Some(&[0x5555_5555, 0]), 3, 3)?;
    for y in 0..SIZE as usize {
        for x in 0..SIZE as usize {
            let px = fs_exec_edge[y * SIZE as usize + x];
            let covered = (x, y) == (0, 0) || (x, y) == (1, 0) || (x, y) == (0, 1);
            if covered {
                ensure!(
                    px[3] == 3.0,
                    "fs_exec_int edge ({x},{y}) non-helper popcnt MUST be 3: {px:?}"
                );
            } else {
                ensure!(
                    px == CLEAR_F32,
                    "fs_exec_int edge ({x},{y}) uncovered/helper wrote RT: {px:?}"
                );
            }
        }
    }
    gpu.destroy_graphics_pipeline(pipe_exec_int);

    // 5. #528 Fragment wave32 & wave64 sibling saveexec (`andn1`, `andn2`, `xor`).
    for (label, words, width, push_const) in [
        ("fs_sib32", &fs_sib32.words, 32usize, [0x5555_5555u32, 0u32]),
        (
            "fs_sib64",
            &fs_sib64.words,
            64usize,
            [0x5555_5555u32, 0xAAAA_AAAAu32],
        ),
    ] {
        let desc = GraphicsPipelineDesc {
            root_signature: sig2,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&vs_pos.words),
                "main",
            ),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(words), "main"),
            vertices: &elems,
            topology: PrimitiveTopology::TriangleList,
            render_targets: &targets,
            depth_format: None,
            depth: DepthState::disabled(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        let pipe = gpu.create_graphics_pipeline_ex(
            &GraphicsPipelineDescEx::new(desc).with_fragment_subgroup_size(width as u32),
        )?;
        let full = draw_and_read(pipe, sig2, Some(&push_const), 0, 3)?;
        for px in &full {
            let lane = px[0] as usize;
            let bit = if lane < 32 {
                (push_const[0] >> lane) & 1 != 0
            } else {
                (push_const[1] >> (lane - 32)) & 1 != 0
            };
            let want_v1 = if !bit { 1.0 } else { 0.0 };
            let want_v2 = if bit { 1.0 } else { 0.0 };
            ensure!(px[1] == want_v1, "{label} lane {lane} v1: {px:?}");
            ensure!(px[2] == want_v2, "{label} lane {lane} v2: {px:?}");
            ensure!(px[3] == width as f32, "{label} popcnt: {px:?}");
        }
        let edge = draw_and_read(pipe, sig2, Some(&push_const), 3, 3)?;
        for y in 0..SIZE as usize {
            for x in 0..SIZE as usize {
                let px = edge[y * SIZE as usize + x];
                let covered = (x, y) == (0, 0) || (x, y) == (1, 0) || (x, y) == (0, 1);
                if covered {
                    ensure!(
                        px[3] == 3.0,
                        "{label} edge ({x},{y}) non-helper popcnt MUST be 3: {px:?}"
                    );
                } else {
                    ensure!(
                        px == CLEAR_F32,
                        "{label} edge ({x},{y}) uncovered/helper wrote RT: {px:?}"
                    );
                }
            }
        }
        gpu.destroy_graphics_pipeline(pipe);
    }

    gpu.destroy_fence(fence);
    gpu.destroy_command_list(list);
    gpu.destroy_root_signature(sig2);
    gpu.destroy_root_signature(sig0);
    gpu.destroy_buffer(vbuf);
    gpu.destroy_buffer(readback);
    gpu.destroy_texture_view(rt_view);
    gpu.destroy_texture(rt);
    gpu.wait_idle()?;
    drop(host);

    let errors = validation_errors();
    ensure!(errors == 0, "{errors} Vulkan validation error(s)");
    println!(
        "gfxstage --int-mask PASS ({device_name}) | {wqm_break_status} frag_w32=32(edge=3) frag_w64=64(edge=3) fs_sib32=32 fs_sib64=64 {vs_status} {vs64_status} refusals={refusals} | validation errors: {errors}"
    );
    Ok(())
}
